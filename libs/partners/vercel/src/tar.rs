//! Gzipped tar archives for `fs/write`, as Python's `tarfile` writes them
//! (PAX format, regular files, mode 0644 unless given).

use std::io::Write as _;

use flate2::Compression;
use flate2::write::GzEncoder;
use langchain_core::{Error, Result};

const BLOCK: usize = 512;

/// One file of the archive: path relative to the extraction directory.
pub(crate) struct Entry<'a> {
    pub(crate) name: String,
    pub(crate) data: &'a [u8],
    pub(crate) mode: u32,
}

fn octal(field: &mut [u8], value: u64) {
    // NUL-terminated, zero-padded octal, as tarfile's `itn` writes it.
    let width = field.len() - 1;
    let text = format!("{value:0width$o}");
    let bytes = text.as_bytes();
    let start = bytes.len().saturating_sub(width);
    field[..width].copy_from_slice(&bytes[start..]);
    field[width] = 0;
}

fn header(name: &[u8], size: u64, mode: u32, kind: u8) -> [u8; BLOCK] {
    let mut block = [0u8; BLOCK];
    let len = name.len().min(100);
    block[..len].copy_from_slice(&name[..len]);
    octal(&mut block[100..108], u64::from(mode));
    octal(&mut block[108..116], 0); // uid
    octal(&mut block[116..124], 0); // gid
    octal(&mut block[124..136], size);
    octal(&mut block[136..148], 0); // mtime
    block[148..156].copy_from_slice(b"        ");
    block[156] = kind;
    block[257..263].copy_from_slice(b"ustar\0");
    block[263..265].copy_from_slice(b"00");
    octal(&mut block[329..337], 0); // devmajor
    octal(&mut block[337..345], 0); // devminor
    let sum: u32 = block.iter().map(|b| u32::from(*b)).sum();
    let text = format!("{sum:06o}\0 ");
    block[148..156].copy_from_slice(text.as_bytes());
    block
}

fn pad(out: &mut Vec<u8>) {
    let rest = out.len() % BLOCK;
    if rest != 0 {
        out.resize(out.len() + BLOCK - rest, 0);
    }
}

/// A PAX record `"%d %s=%s\n"` whose length counts itself.
fn pax_record(key: &str, value: &str) -> String {
    let body = format!(" {key}={value}\n");
    let mut len = body.len() + 1;
    loop {
        let candidate = len.to_string().len() + body.len();
        if candidate == len {
            return format!("{len}{body}");
        }
        len = candidate;
    }
}

/// The uncompressed tar archive.
pub(crate) fn tar(entries: &[Entry<'_>]) -> Vec<u8> {
    let mut out = Vec::new();
    for entry in entries {
        let name = entry.name.as_bytes();
        if name.len() > 100 || !entry.name.is_ascii() {
            // Too long or not ASCII for the header: a PAX header carries it.
            let record = pax_record("path", &entry.name);
            let pax_name = "././@PaxHeader";
            out.extend_from_slice(&header(pax_name.as_bytes(), record.len() as u64, 0o644, b'x'));
            out.extend_from_slice(record.as_bytes());
            pad(&mut out);
        }
        out.extend_from_slice(&header(name, entry.data.len() as u64, entry.mode, b'0'));
        out.extend_from_slice(entry.data);
        pad(&mut out);
    }
    // Two zero blocks end the archive; tarfile pads to 20 blocks.
    out.resize(out.len() + 2 * BLOCK, 0);
    let record = 20 * BLOCK;
    let rest = out.len() % record;
    if rest != 0 {
        out.resize(out.len() + record - rest, 0);
    }
    out
}

/// The gzipped tar archive.
pub(crate) fn tar_gz(entries: &[Entry<'_>]) -> Result<Vec<u8>> {
    let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
    encoder
        .write_all(&tar(entries))
        .and_then(|()| encoder.finish())
        .map_err(|e| Error::InvalidInput(format!("could not compress files: {e}")))
}

/// `posixpath.normpath` of an absolute path, relative to `/`, as
/// `_build_tarball` computes the member names.
pub(crate) fn relative_to_root(path: &str) -> String {
    let mut parts: Vec<&str> = Vec::new();
    for part in path.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            part => parts.push(part),
        }
    }
    if parts.is_empty() { ".".into() } else { parts.join("/") }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reads the members back: (name, data, mode).
    fn members(archive: &[u8]) -> Vec<(String, Vec<u8>, u32)> {
        let mut out = Vec::new();
        let mut at = 0;
        let mut long: Option<String> = None;
        while at + BLOCK <= archive.len() && archive[at] != 0 {
            let block = &archive[at..at + BLOCK];
            let field = |range: std::ops::Range<usize>| {
                let text = std::str::from_utf8(&block[range]).unwrap();
                u64::from_str_radix(text.trim_end_matches('\0').trim(), 8).unwrap()
            };
            let size = field(124..136) as usize;
            let mode = field(100..108) as u32;
            let name_end = block[..100].iter().position(|b| *b == 0).unwrap_or(100);
            let name = String::from_utf8(block[..name_end].to_vec()).unwrap();
            let data = archive[at + BLOCK..at + BLOCK + size].to_vec();
            at += BLOCK + size.div_ceil(BLOCK) * BLOCK;
            if block[156] == b'x' {
                let text = String::from_utf8(data).unwrap();
                long = Some(text.split_once("path=").unwrap().1.trim_end().to_owned());
                continue;
            }
            out.push((long.take().unwrap_or(name), data, mode));
        }
        out
    }

    #[test]
    fn archives_files_like_tarfile() {
        let long = format!("{}/f.txt", "d".repeat(120));
        let entries = [
            Entry { name: "home/a.txt".into(), data: b"hello", mode: 0o644 },
            Entry { name: long.clone(), data: b"x", mode: 0o755 },
            Entry { name: "üñí".into(), data: b"", mode: 0o644 },
        ];
        let archive = tar(&entries);
        assert_eq!(archive.len() % (20 * BLOCK), 0);
        let read = members(&archive);
        assert_eq!(read[0], ("home/a.txt".into(), b"hello".to_vec(), 0o644));
        assert_eq!(read[1], (long, b"x".to_vec(), 0o755));
        assert_eq!(read[2].0, "üñí");
        assert!(!tar_gz(&entries).unwrap().is_empty());
    }

    #[test]
    fn records_count_their_own_length() {
        let record = pax_record("path", "abc");
        assert_eq!(record, "12 path=abc\n");
        assert_eq!(record.len(), 12);
        let record = pax_record("path", &"a".repeat(95));
        assert_eq!(record.len().to_string(), record.split(' ').next().unwrap());
    }

    #[test]
    fn normalizes_paths() {
        assert_eq!(relative_to_root("/home/./a/../b.txt"), "home/b.txt");
        assert_eq!(relative_to_root("//x"), "x");
    }
}
