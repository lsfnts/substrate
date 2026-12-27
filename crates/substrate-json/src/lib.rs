// Zero-dependency RFC 8259 JSON parser, serializer, and `Value` DOM powered by cascading runtime SIMD
// (`crate::simd::find_json_escape` + `crate::simd::skip_json_ws`: AVX-512BW -> AVX2 -> SSE2 -> SWAR).
// Replaces `serde_json` (zero proc-macros). Taken from bff-cli; `u8`, `BTreeMap`, `impl_to_json!` and
// `impl_json!` are lithify's.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fmt;
use std::io;
use std::ops::{Index, IndexMut};
use std::path::{Path, PathBuf};

use substrate_simd as simd;

pub mod stream;
pub use stream::{
    deserialize_from_slice, deserialize_from_str, deserialize_from_value, serialize_to_string,
    serialize_to_string_pretty, serialize_to_value, serialize_to_vec,
};

#[cfg(feature = "compat-serde")]
pub mod serde_bridge;

pub type Map<K, V> = BTreeMap<K, V>;

#[derive(Clone, Debug, PartialEq)]
pub enum Number {
    Int(i64),
    Uint(u64),
    Float(f64),
}

impl Number {
    #[inline]
    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            Number::Int(v) => Some(v),
            Number::Uint(v) => i64::try_from(v).ok(),
            Number::Float(_) => None,
        }
    }

    #[inline]
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Number::Int(v) => u64::try_from(v).ok(),
            Number::Uint(v) => Some(v),
            Number::Float(_) => None,
        }
    }

    #[inline]
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Number::Int(v) => Some(v as f64),
            Number::Uint(v) => Some(v as f64),
            Number::Float(v) => Some(v),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Null,
    Bool(bool),
    Number(Number),
    String(String),
    Array(Vec<Value>),
    Object(Map<String, Value>),
}

static NULL_VALUE: Value = Value::Null;

impl Value {
    #[inline]
    pub fn is_null(&self) -> bool {
        matches!(self, Value::Null)
    }

    #[inline]
    pub fn is_object(&self) -> bool {
        matches!(self, Value::Object(_))
    }

    #[inline]
    pub fn is_array(&self) -> bool {
        matches!(self, Value::Array(_))
    }

    #[inline]
    pub fn is_string(&self) -> bool {
        matches!(self, Value::String(_))
    }

    #[inline]
    pub fn is_boolean(&self) -> bool {
        matches!(self, Value::Bool(_))
    }

    #[inline]
    pub fn is_number(&self) -> bool {
        matches!(self, Value::Number(_))
    }

    #[inline]
    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Value::Bool(b) => Some(b),
            _ => None,
        }
    }

    #[inline]
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Value::Number(n) => n.as_i64(),
            _ => None,
        }
    }

    #[inline]
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Value::Number(n) => n.as_u64(),
            _ => None,
        }
    }

    #[inline]
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Number(n) => n.as_f64(),
            _ => None,
        }
    }

    #[inline]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    #[inline]
    pub fn as_array(&self) -> Option<&Vec<Value>> {
        match self {
            Value::Array(a) => Some(a),
            _ => None,
        }
    }

    #[inline]
    pub fn as_array_mut(&mut self) -> Option<&mut Vec<Value>> {
        match self {
            Value::Array(a) => Some(a),
            _ => None,
        }
    }

    #[inline]
    pub fn as_object(&self) -> Option<&Map<String, Value>> {
        match self {
            Value::Object(m) => Some(m),
            _ => None,
        }
    }

    #[inline]
    pub fn as_object_mut(&mut self) -> Option<&mut Map<String, Value>> {
        match self {
            Value::Object(m) => Some(m),
            _ => None,
        }
    }

    #[inline]
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.as_object()?.get(key)
    }

    #[inline]
    #[allow(dead_code)]
    pub fn get_mut(&mut self, key: &str) -> Option<&mut Value> {
        self.as_object_mut()?.get_mut(key)
    }
}

impl Index<&str> for Value {
    type Output = Value;
    fn index(&self, key: &str) -> &Self::Output {
        self.get(key).unwrap_or(&NULL_VALUE)
    }
}

impl Index<usize> for Value {
    type Output = Value;
    fn index(&self, idx: usize) -> &Self::Output {
        self.as_array().and_then(|a| a.get(idx)).unwrap_or(&NULL_VALUE)
    }
}

impl IndexMut<&str> for Value {
    fn index_mut(&mut self, key: &str) -> &mut Self::Output {
        if !matches!(self, Value::Object(_)) {
            *self = Value::Object(Map::new());
        }
        let Value::Object(map) = self else { unreachable!() };
        map.entry(key.to_owned()).or_insert(Value::Null)
    }
}

impl From<bool> for Value {
    fn from(b: bool) -> Self { Value::Bool(b) }
}
impl From<i32> for Value {
    fn from(n: i32) -> Self { Value::Number(Number::Int(n as i64)) }
}
impl From<i64> for Value {
    fn from(n: i64) -> Self { Value::Number(Number::Int(n)) }
}
impl From<u32> for Value {
    fn from(n: u32) -> Self { Value::Number(Number::Uint(n as u64)) }
}
impl From<u64> for Value {
    fn from(n: u64) -> Self { Value::Number(Number::Uint(n)) }
}
impl From<usize> for Value {
    fn from(n: usize) -> Self { Value::Number(Number::Uint(n as u64)) }
}
impl From<f64> for Value {
    fn from(n: f64) -> Self {
        if n.is_finite() { Value::Number(Number::Float(n)) } else { Value::Null }
    }
}
impl From<&str> for Value {
    fn from(s: &str) -> Self { Value::String(s.to_owned()) }
}
impl From<String> for Value {
    fn from(s: String) -> Self { Value::String(s) }
}
impl From<&String> for Value {
    fn from(s: &String) -> Self { Value::String(s.clone()) }
}
impl From<&Path> for Value {
    fn from(p: &Path) -> Self { Value::String(p.to_string_lossy().into_owned()) }
}
impl From<PathBuf> for Value {
    fn from(p: PathBuf) -> Self { Value::String(p.to_string_lossy().into_owned()) }
}
impl From<&PathBuf> for Value {
    fn from(p: &PathBuf) -> Self { Value::String(p.to_string_lossy().into_owned()) }
}
impl<T: Into<Value>> From<Vec<T>> for Value {
    fn from(v: Vec<T>) -> Self { Value::Array(v.into_iter().map(Into::into).collect()) }
}
impl<T: Into<Value> + Clone> From<&[T]> for Value {
    fn from(s: &[T]) -> Self { Value::Array(s.iter().cloned().map(Into::into).collect()) }
}
impl From<Map<String, Value>> for Value {
    fn from(m: Map<String, Value>) -> Self { Value::Object(m) }
}
impl<T: Into<Value>> From<Option<T>> for Value {
    fn from(o: Option<T>) -> Self {
        match o {
            Some(v) => v.into(),
            None => Value::Null,
        }
    }
}

// ============================================================================
// Traits & convenience functions mirroring `serde_json`
// ============================================================================

pub trait ToJson {
    fn to_json(&self) -> Value;
}

pub trait FromJson: Sized {
    fn from_json(v: Value) -> Result<Self, String>;
}

impl ToJson for Value {
    fn to_json(&self) -> Value { self.clone() }
}
impl FromJson for Value {
    fn from_json(v: Value) -> Result<Self, String> { Ok(v) }
}
impl ToJson for bool {
    fn to_json(&self) -> Value { Value::Bool(*self) }
}
impl FromJson for bool {
    fn from_json(v: Value) -> Result<Self, String> {
        v.as_bool().ok_or_else(|| "expected boolean".to_owned())
    }
}
impl ToJson for i32 {
    fn to_json(&self) -> Value { Value::Number(Number::Int(*self as i64)) }
}
impl FromJson for i32 {
    fn from_json(v: Value) -> Result<Self, String> {
        let n = v.as_i64().ok_or_else(|| "expected integer".to_owned())?;
        i32::try_from(n).map_err(|_| "integer out of i32 range".to_owned())
    }
}
impl ToJson for i64 {
    fn to_json(&self) -> Value { Value::Number(Number::Int(*self)) }
}
impl FromJson for i64 {
    fn from_json(v: Value) -> Result<Self, String> {
        v.as_i64().ok_or_else(|| "expected integer".to_owned())
    }
}
impl ToJson for u8 {
    fn to_json(&self) -> Value { Value::Number(Number::Uint(*self as u64)) }
}
impl FromJson for u8 {
    fn from_json(v: Value) -> Result<Self, String> {
        let n = v.as_u64().ok_or_else(|| "expected unsigned integer".to_owned())?;
        u8::try_from(n).map_err(|_| "integer out of u8 range".to_owned())
    }
}
impl ToJson for u32 {
    fn to_json(&self) -> Value { Value::Number(Number::Uint(*self as u64)) }
}
impl FromJson for u32 {
    fn from_json(v: Value) -> Result<Self, String> {
        let n = v.as_u64().ok_or_else(|| "expected unsigned integer".to_owned())?;
        u32::try_from(n).map_err(|_| "integer out of u32 range".to_owned())
    }
}
impl ToJson for u64 {
    fn to_json(&self) -> Value { Value::Number(Number::Uint(*self)) }
}
impl FromJson for u64 {
    fn from_json(v: Value) -> Result<Self, String> {
        v.as_u64().ok_or_else(|| "expected unsigned integer".to_owned())
    }
}
impl ToJson for usize {
    fn to_json(&self) -> Value { Value::Number(Number::Uint(*self as u64)) }
}
impl FromJson for usize {
    fn from_json(v: Value) -> Result<Self, String> {
        let n = v.as_u64().ok_or_else(|| "expected unsigned integer".to_owned())?;
        usize::try_from(n).map_err(|_| "integer out of usize range".to_owned())
    }
}
impl ToJson for f64 {
    fn to_json(&self) -> Value { Value::from(*self) }
}
impl FromJson for f64 {
    fn from_json(v: Value) -> Result<Self, String> {
        v.as_f64().ok_or_else(|| "expected number".to_owned())
    }
}
impl ToJson for str {
    fn to_json(&self) -> Value { Value::String(self.to_owned()) }
}
impl ToJson for &str {
    fn to_json(&self) -> Value { Value::String((*self).to_owned()) }
}
impl ToJson for String {
    fn to_json(&self) -> Value { Value::String(self.clone()) }
}
impl FromJson for String {
    fn from_json(v: Value) -> Result<Self, String> {
        match v {
            Value::String(s) => Ok(s),
            _ => Err("expected string".to_owned()),
        }
    }
}
impl<T: ToJson> ToJson for &T {
    fn to_json(&self) -> Value { (*self).to_json() }
}
impl<T: ToJson> ToJson for Option<T> {
    fn to_json(&self) -> Value {
        match self {
            Some(v) => v.to_json(),
            None => Value::Null,
        }
    }
}
impl<T: FromJson> FromJson for Option<T> {
    fn from_json(v: Value) -> Result<Self, String> {
        if v.is_null() { Ok(None) } else { T::from_json(v).map(Some) }
    }
}
impl<T: ToJson> ToJson for Vec<T> {
    fn to_json(&self) -> Value {
        Value::Array(self.iter().map(ToJson::to_json).collect())
    }
}
impl<T: FromJson> FromJson for Vec<T> {
    fn from_json(v: Value) -> Result<Self, String> {
        match v {
            Value::Array(arr) => arr.into_iter().map(T::from_json).collect(),
            _ => Err("expected array".to_owned()),
        }
    }
}
impl<T: ToJson> ToJson for VecDeque<T> {
    fn to_json(&self) -> Value {
        Value::Array(self.iter().map(ToJson::to_json).collect())
    }
}
impl<T: FromJson> FromJson for VecDeque<T> {
    fn from_json(v: Value) -> Result<Self, String> {
        match v {
            Value::Array(arr) => arr.into_iter().map(T::from_json).collect(),
            _ => Err("expected array".to_owned()),
        }
    }
}
impl<T: ToJson> ToJson for BTreeMap<String, T> {
    fn to_json(&self) -> Value {
        Value::Object(self.iter().map(|(k, v)| (k.clone(), v.to_json())).collect())
    }
}
impl<T: ToJson> ToJson for HashMap<String, T> {
    fn to_json(&self) -> Value {
        let mut m = Map::new();
        for (k, v) in self {
            m.insert(k.clone(), v.to_json());
        }
        Value::Object(m)
    }
}
impl<T: FromJson> FromJson for BTreeMap<String, T> {
    fn from_json(value: Value) -> Result<Self, String> {
        match value {
            Value::Object(map) => {
                let mut out = BTreeMap::new();
                for (k, v) in map {
                    out.insert(k, T::from_json(v)?);
                }
                Ok(out)
            }
            _ => Err("expected JSON object".to_owned()),
        }
    }
}

impl<A: ToJson, B: ToJson> ToJson for (A, B) {
    fn to_json(&self) -> Value {
        Value::Array(vec![self.0.to_json(), self.1.to_json()])
    }
}

impl<T: FromJson> FromJson for HashMap<String, T> {
    fn from_json(v: Value) -> Result<Self, String> {
        match v {
            Value::Object(map) => {
                let mut out = HashMap::with_capacity(map.len());
                for (k, val) in map {
                    out.insert(k, T::from_json(val)?);
                }
                Ok(out)
            }
            _ => Err("expected object".to_owned()),
        }
    }
}

pub fn from_str<T: FromJson>(s: &str) -> Result<T, String> {
    let val = parse_value(s.as_bytes())?;
    T::from_json(val)
}

pub fn from_slice<T: FromJson>(bytes: &[u8]) -> Result<T, String> {
    let val = parse_value(bytes)?;
    T::from_json(val)
}

pub fn from_value<T: FromJson>(v: Value) -> Result<T, String> {
    T::from_json(v)
}

#[allow(dead_code)]
pub fn to_value<T: ToJson>(v: T) -> Result<Value, String> {
    Ok(v.to_json())
}

pub fn to_string<T: ToJson + ?Sized>(v: &T) -> Result<String, String> {
    let mut out = String::with_capacity(128);
    write_compact(&v.to_json(), &mut out);
    Ok(out)
}

pub fn to_string_pretty<T: ToJson + ?Sized>(v: &T) -> Result<String, String> {
    let mut out = String::with_capacity(256);
    write_pretty(&v.to_json(), &mut out, 0);
    Ok(out)
}

pub fn to_vec<T: ToJson + ?Sized>(v: &T) -> Result<Vec<u8>, String> {
    Ok(to_string(v)?.into_bytes())
}

pub fn to_writer<W: io::Write, T: ToJson + ?Sized>(mut w: W, v: &T) -> io::Result<()> {
    let s = to_string(v).map_err(io::Error::other)?;
    w.write_all(s.as_bytes())
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut s = String::new();
        if f.alternate() {
            write_pretty(self, &mut s, 0);
        } else {
            write_compact(self, &mut s);
        }
        f.write_str(&s)
    }
}

// ============================================================================
// Helper extractors for concise manual FromJson implementations
// ============================================================================

pub fn take_field<T: FromJson>(map: &mut Map<String, Value>, key: &str) -> Result<Option<T>, String> {
    match map.remove(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => T::from_json(v).map(Some).map_err(|e| format!("field `{key}`: {e}")),
    }
}

pub fn take_field_or<T: FromJson>(map: &mut Map<String, Value>, key: &str, default: T) -> Result<T, String> {
    Ok(take_field(map, key)?.unwrap_or(default))
}

pub fn take_required<T: FromJson>(map: &mut Map<String, Value>, key: &str) -> Result<T, String> {
    match map.remove(key) {
        Some(v) => T::from_json(v).map_err(|e| format!("field `{key}`: {e}")),
        None => Err(format!("missing required field `{key}`")),
    }
}

pub fn take_alias<T: FromJson>(map: &mut Map<String, Value>, keys: &[&str]) -> Result<Option<T>, String> {
    for &k in keys {
        if let Some(v) = map.remove(k)
            && !v.is_null()
        {
            return T::from_json(v).map(Some).map_err(|e| format!("field `{k}`: {e}"));
        }
    }
    Ok(None)
}

pub fn expect_object(v: Value) -> Result<Map<String, Value>, String> {
    match v {
        Value::Object(m) => Ok(m),
        _ => Err("expected JSON object".to_owned()),
    }
}

/// `ToJson` for a struct. A field left out of the list doesn't compile.
#[macro_export]
macro_rules! impl_to_json {
    ($name:ident { $($field:ident),* $(,)? }) => {
        impl $crate::ToJson for $name {
            fn to_json(&self) -> $crate::Value {
                let Self { $($field),* } = self;
                let mut map = $crate::Map::new();
                $(map.insert(stringify!($field).to_owned(), $crate::ToJson::to_json($field));)*
                $crate::Value::Object(map)
            }
        }
    };
}


/// `ToJson` and `FromJson` for a struct. The fields after `default` may be
/// missing, as in what an older version wrote.
#[macro_export]
macro_rules! impl_json {
    ($name:ident { $($field:ident),* $(,)? } default { $($optional:ident),* $(,)? }) => {
        $crate::impl_to_json!($name { $($field,)* $($optional,)* });

        impl $crate::FromJson for $name {
            fn from_json(value: $crate::Value) -> Result<Self, String> {
                let mut map = $crate::expect_object(value)?;
                Ok(Self {
                    $($field: $crate::take_required(&mut map, stringify!($field))?,)*
                    $($optional: $crate::take_field(&mut map, stringify!($optional))?.unwrap_or_default(),)*
                })
            }
        }
    };
}


// ============================================================================
// Cascading-SIMD JSON Serializer
// ============================================================================

#[inline]
pub fn write_escaped_str(s: &str, out: &mut String) {
    substrate_serde::simd::write_escaped_json_str(s, out);
}

#[inline]
fn write_number(n: &Number, out: &mut String) {
    use std::fmt::Write;
    match *n {
        Number::Int(v) => substrate_serde::simd::write_i64(v, out),
        Number::Uint(v) => substrate_serde::simd::write_u64(v, out),
        Number::Float(v) => {
            if v.is_finite() {
                let _ = write!(out, "{v}");
            } else {
                out.push_str("null");
            }
        }
    }
}

fn write_compact(v: &Value, out: &mut String) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Number(n) => write_number(n, out),
        Value::String(s) => write_escaped_str(s, out),
        Value::Array(arr) => {
            out.push('[');
            for (idx, item) in arr.iter().enumerate() {
                if idx > 0 { out.push(','); }
                write_compact(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (idx, (k, val)) in map.iter().enumerate() {
                if idx > 0 { out.push(','); }
                write_escaped_str(k, out);
                out.push(':');
                write_compact(val, out);
            }
            out.push('}');
        }
    }
}

fn write_pretty(v: &Value, out: &mut String, indent: usize) {
    match v {
        Value::Array(arr) if !arr.is_empty() => {
            out.push_str("[\n");
            for (idx, item) in arr.iter().enumerate() {
                if idx > 0 { out.push_str(",\n"); }
                for _ in 0..indent + 2 { out.push(' '); }
                write_pretty(item, out, indent + 2);
            }
            out.push('\n');
            for _ in 0..indent { out.push(' '); }
            out.push(']');
        }
        Value::Object(map) if !map.is_empty() => {
            out.push_str("{\n");
            for (idx, (k, val)) in map.iter().enumerate() {
                if idx > 0 { out.push_str(",\n"); }
                for _ in 0..indent + 2 { out.push(' '); }
                write_escaped_str(k, out);
                out.push_str(": ");
                write_pretty(val, out, indent + 2);
            }
            out.push('\n');
            for _ in 0..indent { out.push(' '); }
            out.push('}');
        }
        _ => write_compact(v, out),
    }
}

// ============================================================================
// Cascading-SIMD RFC 8259 JSON Parser
// ============================================================================

struct Parser<'a> {
    src: &'a [u8],
    pos: usize,
    depth: usize,
}

const MAX_DEPTH: usize = 128;

impl<'a> Parser<'a> {
    fn new(src: &'a [u8]) -> Self {
        Self { src, pos: 0, depth: 0 }
    }

    #[inline]
    fn skip_ws(&mut self) {
        self.pos += simd::skip_json_ws(&self.src[self.pos..]);
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Result<Value, String> {
        self.skip_ws();
        let b = self.peek().ok_or_else(|| "unexpected EOF".to_owned())?;
        match b {
            b'n' => self.parse_literal(b"null", Value::Null),
            b't' => self.parse_literal(b"true", Value::Bool(true)),
            b'f' => self.parse_literal(b"false", Value::Bool(false)),
            b'"' => self.parse_string().map(Value::String),
            b'[' => self.parse_array(),
            b'{' => self.parse_object(),
            b'-' | b'0'..=b'9' => self.parse_number().map(Value::Number),
            _ => Err(format!("unexpected byte 0x{b:02x} at offset {}", self.pos)),
        }
    }

    fn parse_literal(&mut self, lit: &[u8], val: Value) -> Result<Value, String> {
        if self.src[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(format!("invalid literal at offset {}", self.pos))
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if self.peek() != Some(b'"') {
            return Err(format!("expected '\"' at offset {}", self.pos));
        }
        self.pos += 1;
        let mut out = String::new();
        loop {
            let off = simd::find_json_escape(&self.src[self.pos..])
                .ok_or_else(|| "unterminated JSON string".to_owned())?;
            if off > 0 {
                let chunk = std::str::from_utf8(&self.src[self.pos..self.pos + off])
                    .map_err(|_| "invalid UTF-8 in JSON string".to_owned())?;
                out.push_str(chunk);
                self.pos += off;
            }
            let b = self.src[self.pos];
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = *self.src.get(self.pos).ok_or_else(|| "EOF in escape".to_owned())?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\x08'),
                        b'f' => out.push('\x0C'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&code) {
                                if !self.src[self.pos..].starts_with(b"\\u") {
                                    return Err("missing low surrogate".to_owned());
                                }
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err("invalid low surrogate".to_owned());
                                }
                                let cp = 0x10000 + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                                let ch = char::from_u32(cp).ok_or_else(|| "invalid unicode scalar".to_owned())?;
                                out.push(ch);
                            } else {
                                let ch = char::from_u32(code as u32)
                                    .ok_or_else(|| "invalid unicode escape".to_owned())?;
                                out.push(ch);
                            }
                        }
                        _ => return Err(format!("invalid escape \\{}", esc as char)),
                    }
                }
                _ => return Err(format!("unescaped control byte 0x{b:02x} in string")),
            }
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.pos + 4 > self.src.len() {
            return Err("truncated \\uXXXX escape".to_owned());
        }
        let mut val = 0u16;
        for &b in &self.src[self.pos..self.pos + 4] {
            let d = match b {
                b'0'..=b'9' => (b - b'0') as u16,
                b'a'..=b'f' => (b - b'a' + 10) as u16,
                b'A'..=b'F' => (b - b'A' + 10) as u16,
                _ => return Err("invalid hex digit in \\uXXXX".to_owned()),
            };
            val = (val << 4) | d;
        }
        self.pos += 4;
        Ok(val)
    }

    fn parse_number(&mut self) -> Result<Number, String> {
        let start = self.pos;
        let neg = if self.peek() == Some(b'-') {
            self.pos += 1;
            true
        } else {
            false
        };
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(format!("invalid number at offset {start}")),
        }
        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(format!("invalid fractional number at offset {start}"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(format!("invalid exponent at offset {start}"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let raw = &self.src[start..self.pos];
        if is_float {
            let text = std::str::from_utf8(raw).unwrap();
            let f: f64 = text.parse().map_err(|_| format!("invalid float '{text}'"))?;
            Ok(Number::Float(f))
        } else if neg {
            if let Some(i) = substrate_serde::simd::parse_i64_fast(raw) {
                Ok(Number::Int(i))
            } else {
                let text = std::str::from_utf8(raw).unwrap();
                let f: f64 = text.parse().map_err(|_| format!("invalid number '{text}'"))?;
                Ok(Number::Float(f))
            }
        } else if let Some(u) = substrate_serde::simd::parse_u64_fast(raw) {
            Ok(Number::Uint(u))
        } else {
            let text = std::str::from_utf8(raw).unwrap();
            let f: f64 = text.parse().map_err(|_| format!("invalid number '{text}'"))?;
            Ok(Number::Float(f))
        }
    }

    fn parse_array(&mut self) -> Result<Value, String> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err("JSON nesting depth exceeded".to_owned());
        }
        self.pos += 1; // '['
        self.skip_ws();
        let mut out = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(Value::Array(out));
        }
        loop {
            out.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(Value::Array(out));
                }
                _ => return Err(format!("expected ',' or ']' at offset {}", self.pos)),
            }
        }
    }

    fn parse_object(&mut self) -> Result<Value, String> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err("JSON nesting depth exceeded".to_owned());
        }
        self.pos += 1; // '{'
        self.skip_ws();
        let mut map = Map::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(Value::Object(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(format!("expected ':' at offset {}", self.pos));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(Value::Object(map));
                }
                _ => return Err(format!("expected ',' or '}}' at offset {}", self.pos)),
            }
        }
    }
}

pub fn parse_value(bytes: &[u8]) -> Result<Value, String> {
    let mut p = Parser::new(bytes);
    let val = p.parse_value()?;
    p.skip_ws();
    if p.pos != p.src.len() {
        return Err(format!("trailing characters at offset {}", p.pos));
    }
    Ok(val)
}

impl ToJson for Path {
    fn to_json(&self) -> Value { Value::String(self.to_string_lossy().into_owned()) }
}
impl ToJson for PathBuf {
    fn to_json(&self) -> Value { Value::String(self.to_string_lossy().into_owned()) }
}
impl<T: ToJson> ToJson for [T] {
    fn to_json(&self) -> Value { Value::Array(self.iter().map(ToJson::to_json).collect()) }
}
impl<T: ToJson, const N: usize> ToJson for [T; N] {
    fn to_json(&self) -> Value { Value::Array(self.iter().map(ToJson::to_json).collect()) }
}
impl Default for Value {
    #[inline]
    fn default() -> Self {
        Value::Null
    }
}

impl IndexMut<usize> for Value {
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        match self {
            Value::Array(arr) => &mut arr[index],
            _ => panic!("cannot index non-array JSON value by usize"),
        }
    }
}

impl PartialEq<i32> for Value {
    fn eq(&self, other: &i32) -> bool { self.as_i64() == Some(*other as i64) }
}
impl PartialEq<i64> for Value {
    fn eq(&self, other: &i64) -> bool { self.as_i64() == Some(*other) }
}
impl PartialEq<u64> for Value {
    fn eq(&self, other: &u64) -> bool { self.as_u64() == Some(*other) }
}
impl PartialEq<bool> for Value {
    fn eq(&self, other: &bool) -> bool { self.as_bool() == Some(*other) }
}
impl PartialEq<str> for Value {
    fn eq(&self, other: &str) -> bool { self.as_str() == Some(other) }
}
impl PartialEq<&str> for Value {
    fn eq(&self, other: &&str) -> bool { self.as_str() == Some(*other) }
}

// TT-munching `json!` macro supporting `null`, booleans, nested arrays/objects, and arbitrary Rust expressions.
#[macro_export]
macro_rules! json_internal {
    (@array [$($elems:expr,)*]) => {
        vec![$($elems,)*]
    };
    (@array [$($elems:expr),*]) => {
        vec![$($elems),*]
    };
    (@array [$($elems:expr,)*] null $($rest:tt)*) => {
        $crate::json_internal!(@array [$($elems,)* $crate::Value::Null] $($rest)*)
    };
    (@array [$($elems:expr,)*] true $($rest:tt)*) => {
        $crate::json_internal!(@array [$($elems,)* $crate::Value::Bool(true)] $($rest)*)
    };
    (@array [$($elems:expr,)*] false $($rest:tt)*) => {
        $crate::json_internal!(@array [$($elems,)* $crate::Value::Bool(false)] $($rest)*)
    };
    (@array [$($elems:expr,)*] [$($array:tt)*] $($rest:tt)*) => {
        $crate::json_internal!(@array [$($elems,)* $crate::json!([$($array)*])] $($rest)*)
    };
    (@array [$($elems:expr,)*] {$($map:tt)*} $($rest:tt)*) => {
        $crate::json_internal!(@array [$($elems,)* $crate::json!({$($map)*})] $($rest)*)
    };
    (@array [$($elems:expr,)*] $next:expr, $($rest:tt)*) => {
        $crate::json_internal!(@array [$($elems,)* $crate::ToJson::to_json(&($next)),] $($rest)*)
    };
    (@array [$($elems:expr,)*] $last:expr) => {
        $crate::json_internal!(@array [$($elems,)* $crate::ToJson::to_json(&($last))])
    };
    (@array [$($elems:expr),*] , $($rest:tt)*) => {
        $crate::json_internal!(@array [$($elems,)*] $($rest)*)
    };

    (@object $obj:ident () () ()) => {};
    (@object $obj:ident [$($key:tt)+] ($value:expr) , $($rest:tt)*) => {
        let _ = $obj.insert(($($key)+).to_string(), $value);
        $crate::json_internal!(@object $obj () ($($rest)*) ($($rest)*));
    };
    (@object $obj:ident [$($key:tt)+] ($value:expr)) => {
        let _ = $obj.insert(($($key)+).to_string(), $value);
    };
    (@object $obj:ident ($($key:tt)+) (: null $($rest:tt)*) $copy:tt) => {
        $crate::json_internal!(@object $obj [$($key)+] ($crate::Value::Null) $($rest)*);
    };
    (@object $obj:ident ($($key:tt)+) (: true $($rest:tt)*) $copy:tt) => {
        $crate::json_internal!(@object $obj [$($key)+] ($crate::Value::Bool(true)) $($rest)*);
    };
    (@object $obj:ident ($($key:tt)+) (: false $($rest:tt)*) $copy:tt) => {
        $crate::json_internal!(@object $obj [$($key)+] ($crate::Value::Bool(false)) $($rest)*);
    };
    (@object $obj:ident ($($key:tt)+) (: [$($array:tt)*] $($rest:tt)*) $copy:tt) => {
        $crate::json_internal!(@object $obj [$($key)+] ($crate::json!([$($array)*])) $($rest)*);
    };
    (@object $obj:ident ($($key:tt)+) (: {$($map:tt)*} $($rest:tt)*) $copy:tt) => {
        $crate::json_internal!(@object $obj [$($key)+] ($crate::json!({$($map)*})) $($rest)*);
    };
    (@object $obj:ident ($($key:tt)+) (: $value:expr , $($rest:tt)*) $copy:tt) => {
        $crate::json_internal!(@object $obj [$($key)+] ($crate::ToJson::to_json(&($value))) , $($rest)*);
    };
    (@object $obj:ident ($($key:tt)+) (: $value:expr) $copy:tt) => {
        $crate::json_internal!(@object $obj [$($key)+] ($crate::ToJson::to_json(&($value))));
    };
    (@object $obj:ident ($($key:tt)*) ($tt:tt $($rest:tt)*) $copy:tt) => {
        $crate::json_internal!(@object $obj ($($key)* $tt) ($($rest)*) ($($rest)*));
    };
}

#[macro_export]
macro_rules! json {
    (null) => { $crate::Value::Null };
    (true) => { $crate::Value::Bool(true) };
    (false) => { $crate::Value::Bool(false) };
    ([]) => { $crate::Value::Array(Vec::new()) };
    ([ $($tt:tt)+ ]) => {
        $crate::Value::Array($crate::json_internal!(@array [] $($tt)+))
    };
    ({}) => { $crate::Value::Object($crate::Map::new()) };
    ({ $($tt:tt)+ }) => {{
        let mut _map = $crate::Map::new();
        $crate::json_internal!(@object _map () ($($tt)+) ($($tt)+));
        $crate::Value::Object(_map)
    }};
    ($other:expr) => {
        $crate::ToJson::to_json(&($other))
    };
}

#[allow(unused_imports)]


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrips_nested_unicode_and_simd_strings() {
        let long_clean = "a".repeat(200);
        let v = json!({
            "null": null,
            "ok": true,
            "neg": -42,
            "big": 123456789u64,
            "flt": 3.5,
            "clean": long_clean,
            "escaped": "line1\nline2\t\"quoted\"\\slash",
            "arr": [1, "two", false]
        });
        let compact = to_string(&v).unwrap();
        let parsed: Value = from_str(&compact).unwrap();
        assert_eq!(parsed["ok"].as_bool(), Some(true));
        assert_eq!(parsed["neg"].as_i64(), Some(-42));
        assert_eq!(parsed["big"].as_u64(), Some(123456789));
        assert_eq!(parsed["escaped"].as_str(), Some("line1\nline2\t\"quoted\"\\slash"));
        assert_eq!(parsed["arr"][1].as_str(), Some("two"));

        // Surrogate pair decoding (😀 = U+1F600 = \uD83D\uDE00)
        let emoji: Value = from_str(r#"{"e":"\uD83D\uDE00"}"#).unwrap();
        assert_eq!(emoji["e"].as_str(), Some("😀"));

        let pretty = to_string_pretty(&parsed).unwrap();
        let reparsed: Value = from_str(&pretty).unwrap();
        assert_eq!(reparsed, parsed);
        assert_eq!(format!("{parsed}"), compact);
        assert_eq!(format!("{parsed:#}"), pretty);
    }
}
