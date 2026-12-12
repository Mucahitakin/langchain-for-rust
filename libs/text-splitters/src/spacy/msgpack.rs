//! Reading `srsly` msgpack data: maps keyed by `str` or `bytes`, and numpy
//! arrays as `srsly._msgpack_numpy.encode_numpy` writes them
//! (`{b"nd": True, b"type": "<f4", b"kind": b"", b"shape": [..], b"data": ..}`).

use std::path::Path;

use langchain_core::{Error, Result};
use rmpv::Value;

pub(super) fn config_error(msg: impl Into<String>) -> Error {
    Error::Config(msg.into())
}

/// `srsly.msgpack_loads(data)`.
pub(super) fn decode(data: &[u8]) -> Result<Value> {
    let mut reader = data;
    rmpv::decode::read_value(&mut reader)
        .map_err(|e| config_error(format!("invalid msgpack data: {e}")))
}

/// `srsly.read_msgpack(path)`.
pub(super) fn read(path: &Path) -> Result<Value> {
    let data = std::fs::read(path)
        .map_err(|e| config_error(format!("cannot read {}: {e}", path.display())))?;
    decode(&data)
}

/// The value of `key` in a msgpack map, whether the key was written as a
/// `str` or as `bytes`.
pub(super) fn get<'a>(value: &'a Value, key: &str) -> Option<&'a Value> {
    value.as_map()?.iter().find_map(|(k, v)| {
        let matches = match k {
            Value::String(s) => s.as_str() == Some(key),
            Value::Binary(b) => b.as_slice() == key.as_bytes(),
            _ => false,
        };
        matches.then_some(v)
    })
}

/// A `str` value (or UTF-8 `bytes`).
pub(super) fn as_str(value: &Value) -> Option<&str> {
    match value {
        Value::String(s) => s.as_str(),
        Value::Binary(b) => std::str::from_utf8(b).ok(),
        _ => None,
    }
}

/// A decoded numpy array.
#[derive(Debug, Clone)]
pub(super) struct NdArray {
    pub(super) shape: Vec<usize>,
    pub(super) data: Vec<f32>,
}

/// `decode_numpy` for a float32 array (`<f4`; `<f8` is narrowed as numpy's
/// `astype("float32")` does).
pub(super) fn ndarray_f32(value: &Value) -> Result<NdArray> {
    let bad = || config_error("expected a numpy float array in the msgpack data");
    if !get(value, "nd").and_then(Value::as_bool).unwrap_or(false) {
        return Err(bad());
    }
    let dtype = get(value, "type").and_then(as_str).ok_or_else(bad)?;
    let shape: Vec<usize> = get(value, "shape")
        .and_then(Value::as_array)
        .ok_or_else(bad)?
        .iter()
        .map(|d| d.as_u64().and_then(|d| usize::try_from(d).ok()))
        .collect::<Option<_>>()
        .ok_or_else(bad)?;
    let bytes = match get(value, "data").ok_or_else(bad)? {
        Value::Binary(b) => b.as_slice(),
        _ => return Err(bad()),
    };
    let n: usize = shape.iter().product();
    let data = match dtype {
        "<f4" | "=f4" | "|f4" => decode_floats::<4>(bytes, n, f32::from_le_bytes)?,
        #[allow(clippy::cast_possible_truncation)]
        "<f8" | "=f8" => decode_floats::<8>(bytes, n, |b| f64::from_le_bytes(b) as f32)?,
        other => return Err(config_error(format!("unsupported numpy dtype {other:?}"))),
    };
    Ok(NdArray { shape, data })
}

fn decode_floats<const N: usize>(
    bytes: &[u8],
    n: usize,
    conv: impl Fn([u8; N]) -> f32,
) -> Result<Vec<f32>> {
    if bytes.len() != n * N {
        return Err(config_error("numpy array data does not match its shape"));
    }
    Ok(bytes.as_chunks::<N>().0.iter().map(|&b| conv(b)).collect())
}

/// Reads a `.npy` file (`numpy.save`) of little-endian `float32`, as
/// `numpy.load` does for the vectors table.
pub(super) fn read_npy_f32(path: &Path) -> Result<NdArray> {
    let bytes = std::fs::read(path)
        .map_err(|e| config_error(format!("cannot read {}: {e}", path.display())))?;
    let bad = || config_error(format!("{} is not a float32 .npy file", path.display()));
    if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
        return Err(bad());
    }
    let (header_len, start) = match bytes[6] {
        1 => (usize::from(u16::from_le_bytes([bytes[8], bytes[9]])), 10),
        2 | 3 if bytes.len() >= 12 => {
            let len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
            (usize::try_from(len).map_err(|_| bad())?, 12)
        }
        _ => return Err(bad()),
    };
    let header = bytes.get(start..start + header_len).ok_or_else(bad)?;
    let header = std::str::from_utf8(header).map_err(|_| bad())?;
    if !header.contains("'descr': '<f4'") || header.contains("'fortran_order': True") {
        return Err(bad());
    }
    let shape_text = header
        .split("'shape': (")
        .nth(1)
        .and_then(|rest| rest.split(')').next())
        .ok_or_else(bad)?;
    let shape: Vec<usize> = shape_text
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse().map_err(|_| bad()))
        .collect::<Result<_>>()?;
    let n: usize = shape.iter().product();
    let data = decode_floats::<4>(&bytes[start + header_len..], n, f32::from_le_bytes)?;
    Ok(NdArray { shape, data })
}
