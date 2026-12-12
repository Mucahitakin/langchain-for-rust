//! Text rendering that matches Python's, so prompts and error messages built
//! from values read exactly as LangChain's do.

use std::fmt::Write as _;

use serde::de::value::{MapAccessDeserializer, MapDeserializer, SeqDeserializer};
use serde::de::{IntoDeserializer, Visitor};
use serde::{Deserializer, Serialize, Serializer, ser};
use serde_json::Value;

/// Python's `repr()` of a string: single quotes unless the text contains a
/// single quote and no double quote, with backslash escapes for quotes,
/// backslashes, and unprintable characters.
pub fn repr_str(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') { '"' } else { '\'' };
    let mut out = String::with_capacity(text.len() + 2);
    out.push(quote);
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if !is_printable(c) => {
                let code = u32::from(c);
                let _ = if code <= 0xff {
                    write!(out, "\\x{code:02x}")
                } else if code <= 0xffff {
                    write!(out, "\\u{code:04x}")
                } else {
                    write!(out, "\\U{code:08x}")
                };
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// Whether Python prints the character as is in `repr()`; an approximation
/// of `str.isprintable` that covers control, separator, and format
/// characters.
fn is_printable(c: char) -> bool {
    if c == ' ' {
        return true;
    }
    !(c.is_control()
        || c.is_whitespace()
        || matches!(c, '\u{ad}' | '\u{200b}'..='\u{200f}' | '\u{2060}'..='\u{2064}' | '\u{feff}'))
}

/// Python's `repr()` of a float.
pub fn repr_float(value: f64) -> String {
    if value.is_nan() {
        return "nan".into();
    }
    if value.is_infinite() {
        return if value > 0.0 { "inf".into() } else { "-inf".into() };
    }
    let scientific = format!("{value:e}");
    let (mantissa, exponent) = scientific.split_once('e').unwrap_or((&scientific, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    if (-4..16).contains(&exponent) {
        format!("{value:?}")
    } else {
        let sign = if exponent < 0 { '-' } else { '+' };
        format!("{mantissa}e{sign}{:02}", exponent.abs())
    }
}

/// Python's `repr()` of the value a JSON document decodes to: `None`,
/// `True`, `'text'`, `[1, 2]`, `{'key': 'value'}`.
pub fn repr_value(value: &Value) -> String {
    let mut out = String::new();
    write_repr(&mut out, value);
    out
}

fn write_repr(out: &mut String, value: &Value) {
    if let Some(float) = non_finite_float(value) {
        out.push_str(&repr_float(float));
        return;
    }
    match value {
        Value::Null => out.push_str("None"),
        Value::Bool(true) => out.push_str("True"),
        Value::Bool(false) => out.push_str("False"),
        Value::Number(number) => write_number(out, number),
        Value::String(text) => out.push_str(&repr_str(text)),
        Value::Array(items) => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                write_repr(out, item);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (index, (key, item)) in map.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                out.push_str(&repr_str(key));
                out.push_str(": ");
                write_repr(out, item);
            }
            out.push('}');
        }
    }
}

/// The key of the one-entry object that stands for a float JSON numbers
/// cannot hold: `{"$python_float": "NaN"}`, `{"$python_float": "Infinity"}`
/// or `{"$python_float": "-Infinity"}`.
///
/// Python's `json` reads and writes `NaN`, `Infinity` and `-Infinity`; a
/// [`Value`] cannot hold such a float, so readers of Python's JSON give this
/// object instead, and the writers of Python's forms ([`json_dumps`],
/// [`repr_value`], `python_json_dumps`, MessagePack checkpoints) turn it
/// back into the float, so the value goes back to Python as it came.
pub const PYTHON_FLOAT_KEY: &str = "$python_float";

/// The JSON value of a float: a number, or for `NaN` and the infinities the
/// [`PYTHON_FLOAT_KEY`] object.
pub fn float_value(value: f64) -> Value {
    if let Some(number) = serde_json::Number::from_f64(value) {
        return Value::Number(number);
    }
    let token = if value.is_nan() {
        "NaN"
    } else if value > 0.0 {
        "Infinity"
    } else {
        "-Infinity"
    };
    let mut map = serde_json::Map::new();
    map.insert(PYTHON_FLOAT_KEY.into(), token.into());
    Value::Object(map)
}

/// The non-finite float a [`PYTHON_FLOAT_KEY`] object stands for.
pub fn non_finite_float(value: &Value) -> Option<f64> {
    let Value::Object(map) = value else { return None };
    if map.len() != 1 {
        return None;
    }
    match map.get(PYTHON_FLOAT_KEY)?.as_str()? {
        "NaN" => Some(f64::NAN),
        "Infinity" => Some(f64::INFINITY),
        "-Infinity" => Some(f64::NEG_INFINITY),
        _ => None,
    }
}

/// Whether `value` is a Python `dict`: an object that does not stand for a
/// float ([`PYTHON_FLOAT_KEY`]).
pub fn is_dict(value: &Value) -> bool {
    value.is_object() && non_finite_float(value).is_none()
}

/// `serde_json::from_value` that reads a [`PYTHON_FLOAT_KEY`] object as the
/// float where `T` wants one. A [`Value`] inside `T` keeps the object.
///
/// # Errors
///
/// The value does not fit `T`.
pub fn from_value<T: serde::de::DeserializeOwned>(value: Value) -> serde_json::Result<T> {
    if has_non_finite(&value) { T::deserialize(FloatAware(value)) } else { T::deserialize(value) }
}

/// Whether `value` holds a [`PYTHON_FLOAT_KEY`] object at any depth.
pub fn has_non_finite(value: &Value) -> bool {
    match value {
        Value::Array(items) => items.iter().any(has_non_finite),
        Value::Object(map) => non_finite_float(value).is_some() || map.values().any(has_non_finite),
        _ => false,
    }
}

/// `value` with `null` for every [`PYTHON_FLOAT_KEY`] object, as `orjson`
/// and pydantic's JSON mode write non-finite floats.
pub fn non_finite_to_null(value: Value) -> Value {
    if non_finite_float(&value).is_some() {
        return Value::Null;
    }
    match value {
        Value::Array(items) => items.into_iter().map(non_finite_to_null).collect(),
        Value::Object(map) => {
            map.into_iter().map(|(key, value)| (key, non_finite_to_null(value))).collect()
        }
        other => other,
    }
}

/// A [`Value`] whose [`PYTHON_FLOAT_KEY`] objects deserialize as floats.
struct FloatAware(Value);

impl<'de> IntoDeserializer<'de, serde_json::Error> for FloatAware {
    type Deserializer = Self;

    fn into_deserializer(self) -> Self {
        self
    }
}

type Fields = MapDeserializer<
    'static,
    std::iter::Map<serde_json::map::IntoIter, fn((String, Value)) -> (String, FloatAware)>,
    serde_json::Error,
>;

fn fields(map: serde_json::Map<String, Value>) -> Fields {
    let wrap: fn((String, Value)) -> (String, FloatAware) = |(key, value)| (key, FloatAware(value));
    MapDeserializer::new(map.into_iter().map(wrap))
}

impl<'de> Deserializer<'de> for FloatAware {
    type Error = serde_json::Error;

    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> serde_json::Result<V::Value> {
        match self.0 {
            Value::Array(items) => {
                let mut items = SeqDeserializer::new(items.into_iter().map(FloatAware));
                let value = visitor.visit_seq(&mut items)?;
                items.end()?;
                Ok(value)
            }
            Value::Object(map) => {
                let mut fields = fields(map);
                let value = visitor.visit_map(&mut fields)?;
                fields.end()?;
                Ok(value)
            }
            scalar => scalar.deserialize_any(visitor),
        }
    }

    fn deserialize_f64<V: Visitor<'de>>(self, visitor: V) -> serde_json::Result<V::Value> {
        match non_finite_float(&self.0) {
            Some(float) => visitor.visit_f64(float),
            None => self.0.deserialize_f64(visitor),
        }
    }

    fn deserialize_f32<V: Visitor<'de>>(self, visitor: V) -> serde_json::Result<V::Value> {
        self.deserialize_f64(visitor)
    }

    fn deserialize_option<V: Visitor<'de>>(self, visitor: V) -> serde_json::Result<V::Value> {
        if self.0.is_null() { visitor.visit_none() } else { visitor.visit_some(self) }
    }

    fn deserialize_newtype_struct<V: Visitor<'de>>(
        self,
        _: &'static str,
        visitor: V,
    ) -> serde_json::Result<V::Value> {
        visitor.visit_newtype_struct(self)
    }

    fn deserialize_enum<V: Visitor<'de>>(
        self,
        name: &'static str,
        variants: &'static [&'static str],
        visitor: V,
    ) -> serde_json::Result<V::Value> {
        match self.0 {
            Value::Object(map) => {
                MapAccessDeserializer::new(fields(map)).deserialize_enum(name, variants, visitor)
            }
            other => other.deserialize_enum(name, variants, visitor),
        }
    }

    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 char str string bytes
        byte_buf unit unit_struct seq tuple tuple_struct map struct identifier
        ignored_any
    }
}

/// `serde_json::to_value` that writes non-finite floats as
/// [`PYTHON_FLOAT_KEY`] objects instead of `null`; [`from_value`] reads them
/// back.
///
/// # Errors
///
/// `value` cannot be JSON.
pub fn to_value<T: Serialize>(value: T) -> serde_json::Result<Value> {
    value.serialize(FloatKeeping(serde_json::value::Serializer))
}

/// A serializer of JSON values that keeps non-finite floats.
struct FloatKeeping<S>(S);

/// A value inside another one, serialized with [`FloatKeeping`].
struct Kept<'a, T: ?Sized>(&'a T);

impl<T: Serialize + ?Sized> Serialize for Kept<'_, T> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.0.serialize(FloatKeeping(serializer))
    }
}

impl<S: Serializer> Serializer for FloatKeeping<S> {
    type Ok = S::Ok;
    type Error = S::Error;
    type SerializeSeq = FloatKeeping<S::SerializeSeq>;
    type SerializeTuple = FloatKeeping<S::SerializeTuple>;
    type SerializeTupleStruct = FloatKeeping<S::SerializeTupleStruct>;
    type SerializeTupleVariant = FloatKeeping<S::SerializeTupleVariant>;
    type SerializeMap = FloatKeeping<S::SerializeMap>;
    type SerializeStruct = FloatKeeping<S::SerializeStruct>;
    type SerializeStructVariant = FloatKeeping<S::SerializeStructVariant>;

    fn serialize_f64(self, value: f64) -> Result<S::Ok, S::Error> {
        if value.is_finite() {
            self.0.serialize_f64(value)
        } else {
            float_value(value).serialize(self.0)
        }
    }

    fn serialize_f32(self, value: f32) -> Result<S::Ok, S::Error> {
        if value.is_finite() {
            self.0.serialize_f32(value)
        } else {
            float_value(value.into()).serialize(self.0)
        }
    }

    fn serialize_bool(self, value: bool) -> Result<S::Ok, S::Error> {
        self.0.serialize_bool(value)
    }

    fn serialize_i8(self, value: i8) -> Result<S::Ok, S::Error> {
        self.0.serialize_i8(value)
    }

    fn serialize_i16(self, value: i16) -> Result<S::Ok, S::Error> {
        self.0.serialize_i16(value)
    }

    fn serialize_i32(self, value: i32) -> Result<S::Ok, S::Error> {
        self.0.serialize_i32(value)
    }

    fn serialize_i64(self, value: i64) -> Result<S::Ok, S::Error> {
        self.0.serialize_i64(value)
    }

    fn serialize_i128(self, value: i128) -> Result<S::Ok, S::Error> {
        self.0.serialize_i128(value)
    }

    fn serialize_u8(self, value: u8) -> Result<S::Ok, S::Error> {
        self.0.serialize_u8(value)
    }

    fn serialize_u16(self, value: u16) -> Result<S::Ok, S::Error> {
        self.0.serialize_u16(value)
    }

    fn serialize_u32(self, value: u32) -> Result<S::Ok, S::Error> {
        self.0.serialize_u32(value)
    }

    fn serialize_u64(self, value: u64) -> Result<S::Ok, S::Error> {
        self.0.serialize_u64(value)
    }

    fn serialize_u128(self, value: u128) -> Result<S::Ok, S::Error> {
        self.0.serialize_u128(value)
    }

    fn serialize_char(self, value: char) -> Result<S::Ok, S::Error> {
        self.0.serialize_char(value)
    }

    fn serialize_str(self, value: &str) -> Result<S::Ok, S::Error> {
        self.0.serialize_str(value)
    }

    fn serialize_bytes(self, value: &[u8]) -> Result<S::Ok, S::Error> {
        self.0.serialize_bytes(value)
    }

    fn serialize_none(self) -> Result<S::Ok, S::Error> {
        self.0.serialize_none()
    }

    fn serialize_some<T: Serialize + ?Sized>(self, value: &T) -> Result<S::Ok, S::Error> {
        self.0.serialize_some(&Kept(value))
    }

    fn serialize_unit(self) -> Result<S::Ok, S::Error> {
        self.0.serialize_unit()
    }

    fn serialize_unit_struct(self, name: &'static str) -> Result<S::Ok, S::Error> {
        self.0.serialize_unit_struct(name)
    }

    fn serialize_unit_variant(
        self,
        name: &'static str,
        index: u32,
        variant: &'static str,
    ) -> Result<S::Ok, S::Error> {
        self.0.serialize_unit_variant(name, index, variant)
    }

    fn serialize_newtype_struct<T: Serialize + ?Sized>(
        self,
        name: &'static str,
        value: &T,
    ) -> Result<S::Ok, S::Error> {
        self.0.serialize_newtype_struct(name, &Kept(value))
    }

    fn serialize_newtype_variant<T: Serialize + ?Sized>(
        self,
        name: &'static str,
        index: u32,
        variant: &'static str,
        value: &T,
    ) -> Result<S::Ok, S::Error> {
        self.0.serialize_newtype_variant(name, index, variant, &Kept(value))
    }

    fn serialize_seq(self, len: Option<usize>) -> Result<Self::SerializeSeq, S::Error> {
        self.0.serialize_seq(len).map(FloatKeeping)
    }

    fn serialize_tuple(self, len: usize) -> Result<Self::SerializeTuple, S::Error> {
        self.0.serialize_tuple(len).map(FloatKeeping)
    }

    fn serialize_tuple_struct(
        self,
        name: &'static str,
        len: usize,
    ) -> Result<Self::SerializeTupleStruct, S::Error> {
        self.0.serialize_tuple_struct(name, len).map(FloatKeeping)
    }

    fn serialize_tuple_variant(
        self,
        name: &'static str,
        index: u32,
        variant: &'static str,
        len: usize,
    ) -> Result<Self::SerializeTupleVariant, S::Error> {
        self.0.serialize_tuple_variant(name, index, variant, len).map(FloatKeeping)
    }

    fn serialize_map(self, len: Option<usize>) -> Result<Self::SerializeMap, S::Error> {
        self.0.serialize_map(len).map(FloatKeeping)
    }

    fn serialize_struct(
        self,
        name: &'static str,
        len: usize,
    ) -> Result<Self::SerializeStruct, S::Error> {
        self.0.serialize_struct(name, len).map(FloatKeeping)
    }

    fn serialize_struct_variant(
        self,
        name: &'static str,
        index: u32,
        variant: &'static str,
        len: usize,
    ) -> Result<Self::SerializeStructVariant, S::Error> {
        self.0.serialize_struct_variant(name, index, variant, len).map(FloatKeeping)
    }
}

impl<S: ser::SerializeSeq> ser::SerializeSeq for FloatKeeping<S> {
    type Ok = S::Ok;
    type Error = S::Error;

    fn serialize_element<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), S::Error> {
        self.0.serialize_element(&Kept(value))
    }

    fn end(self) -> Result<S::Ok, S::Error> {
        self.0.end()
    }
}

impl<S: ser::SerializeTuple> ser::SerializeTuple for FloatKeeping<S> {
    type Ok = S::Ok;
    type Error = S::Error;

    fn serialize_element<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), S::Error> {
        self.0.serialize_element(&Kept(value))
    }

    fn end(self) -> Result<S::Ok, S::Error> {
        self.0.end()
    }
}

impl<S: ser::SerializeTupleStruct> ser::SerializeTupleStruct for FloatKeeping<S> {
    type Ok = S::Ok;
    type Error = S::Error;

    fn serialize_field<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), S::Error> {
        self.0.serialize_field(&Kept(value))
    }

    fn end(self) -> Result<S::Ok, S::Error> {
        self.0.end()
    }
}

impl<S: ser::SerializeTupleVariant> ser::SerializeTupleVariant for FloatKeeping<S> {
    type Ok = S::Ok;
    type Error = S::Error;

    fn serialize_field<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), S::Error> {
        self.0.serialize_field(&Kept(value))
    }

    fn end(self) -> Result<S::Ok, S::Error> {
        self.0.end()
    }
}

impl<S: ser::SerializeStruct> ser::SerializeStruct for FloatKeeping<S> {
    type Ok = S::Ok;
    type Error = S::Error;

    fn serialize_field<T: Serialize + ?Sized>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), S::Error> {
        self.0.serialize_field(key, &Kept(value))
    }

    fn end(self) -> Result<S::Ok, S::Error> {
        self.0.end()
    }
}

impl<S: ser::SerializeStructVariant> ser::SerializeStructVariant for FloatKeeping<S> {
    type Ok = S::Ok;
    type Error = S::Error;

    fn serialize_field<T: Serialize + ?Sized>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), S::Error> {
        self.0.serialize_field(key, &Kept(value))
    }

    fn end(self) -> Result<S::Ok, S::Error> {
        self.0.end()
    }
}

impl<S: ser::SerializeMap> ser::SerializeMap for FloatKeeping<S> {
    type Ok = S::Ok;
    type Error = S::Error;

    fn serialize_key<T: Serialize + ?Sized>(&mut self, key: &T) -> Result<(), S::Error> {
        self.0.serialize_key(key)
    }

    fn serialize_value<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), S::Error> {
        self.0.serialize_value(&Kept(value))
    }

    fn end(self) -> Result<S::Ok, S::Error> {
        self.0.end()
    }
}

/// `json.dumps`'s token for a non-finite float.
pub(crate) fn json_float_token(value: f64) -> &'static str {
    if value.is_nan() {
        "NaN"
    } else if value > 0.0 {
        "Infinity"
    } else {
        "-Infinity"
    }
}

fn write_number(out: &mut String, number: &serde_json::Number) {
    if number.is_f64() {
        out.push_str(&repr_float(number.as_f64().unwrap_or_default()));
    } else {
        out.push_str(&number.to_string());
    }
}

/// Python's `str()` of the value a JSON document decodes to: a string as
/// it is, anything else as [`repr_value`].
pub fn str_value(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => repr_value(other),
    }
}

/// Python's truthiness of a JSON value (`bool(value)`): `null`, `false`,
/// zero, and empty strings, lists and objects are false.
pub fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// Python's `json.dumps(value, ensure_ascii=False)`: `", "` between items
/// and `": "` after keys. Keys keep the order of the map.
pub fn json_dumps(value: &Value) -> String {
    let mut out = String::new();
    write_json(&mut out, value);
    out
}

fn write_json(out: &mut String, value: &Value) {
    if let Some(float) = non_finite_float(value) {
        out.push_str(json_float_token(float));
        return;
    }
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(flag) => out.push_str(if *flag { "true" } else { "false" }),
        Value::Number(number) => write_number(out, number),
        Value::String(text) => out.push_str(&quote_json(text)),
        Value::Array(items) => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                write_json(out, item);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (index, (key, item)) in map.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                out.push_str(&quote_json(key));
                out.push_str(": ");
                write_json(out, item);
            }
            out.push('}');
        }
    }
}

fn quote_json(text: &str) -> String {
    serde_json::to_string(text).unwrap_or_else(|_| format!("\"{text}\""))
}

/// Python's `str()` of a list of strings, as in `f"{['a', 'b']}"`.
pub fn repr_str_list<S: AsRef<str>>(items: &[S]) -> String {
    let parts: Vec<String> = items.iter().map(|item| repr_str(item.as_ref())).collect();
    format!("[{}]", parts.join(", "))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn typed_values_get_non_finite_floats() {
        use std::collections::BTreeMap;

        #[derive(serde::Deserialize, PartialEq, Debug)]
        enum Kind {
            At { x: f64 },
            Plain,
        }
        #[derive(serde::Deserialize)]
        struct Args {
            a: f64,
            b: Option<f32>,
            c: Vec<f64>,
            d: Value,
            e: Kind,
            f: Kind,
            g: u8,
        }
        let inf = float_value(f64::INFINITY);
        let args: Args = from_value(serde_json::json!({
            "a": float_value(f64::NAN), "b": inf, "c": [1, inf], "d": {"x": inf},
            "e": {"At": {"x": inf}}, "f": "Plain", "g": 3,
        }))
        .unwrap();
        assert!(args.a.is_nan());
        assert_eq!((args.b, args.c, args.g), (Some(f32::INFINITY), vec![1.0, f64::INFINITY], 3));
        assert_eq!(args.d, serde_json::json!({"x": inf}));
        assert_eq!((args.e, args.f), (Kind::At { x: f64::INFINITY }, Kind::Plain));
        assert!(from_value::<u8>(inf.clone()).is_err());
        let typed = (1.5, vec![f64::INFINITY], Some(f32::NAN), BTreeMap::from([("k", f64::NAN)]));
        let nan = float_value(f64::NAN);
        assert_eq!(
            non_finite_to_null(serde_json::json!({"a": [nan, 1]})),
            serde_json::json!({"a": [null, 1]})
        );
        assert_eq!(to_value(&typed).unwrap(), serde_json::json!([1.5, [inf], nan, {"k": nan}]));
        assert!(!is_dict(&float_value(f64::NAN)) && is_dict(&serde_json::json!({})));
    }

    #[test]
    fn matches_python() {
        assert_eq!(repr_str("it's"), "\"it's\"");
        assert_eq!(repr_str("a\n'\"b"), "'a\\n\\'\"b'");
        assert_eq!(repr_str("\u{1}é"), "'\\x01é'");
        assert_eq!(repr_float(1.0), "1.0");
        assert_eq!(repr_float(1e16), "1e+16");
        assert_eq!(repr_float(0.00001), "1e-05");
        assert_eq!(repr_float(0.5), "0.5");
        let value = json!({"a": [1, 2.5, null, true], "b": "x"});
        assert_eq!(repr_value(&value), "{'a': [1, 2.5, None, True], 'b': 'x'}");
        assert_eq!(json_dumps(&value), "{\"a\": [1, 2.5, null, true], \"b\": \"x\"}");
        assert_eq!(repr_str_list(&["foo", "bar"]), "['foo', 'bar']");
    }
}
