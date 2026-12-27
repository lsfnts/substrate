//! 100% pure Rust, zero-dependency TOML 1.0 parser and pretty serializer powered by
//! `substrate-serde` and `substrate-simd`.
//!
//! Replaces `toml`, `toml_parser`, `toml_writer`, `toml_datetime`, `winnow`, and `serde_spanned`.

#[cfg(feature = "compat-serde")]
pub mod serde_bridge;

use std::collections::BTreeMap;
use substrate_serde::simd::{parse_i64_fast, write_escaped_json_str, write_i64};
use substrate_serde::{
    Deserialize, Deserializer, Error, MapAccess, Result, SeqAccess, Serialize, SerializeMap,
    SerializeSeq, Serializer, Visitor,
};

pub type Table = BTreeMap<String, Value>;

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Null,
    String(String),
    Integer(i64),
    Float(f64),
    Boolean(bool),
    Array(Vec<Value>),
    Table(Table),
}

impl Value {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::String(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_integer(&self) -> Option<i64> {
        match self {
            Value::Integer(i) => Some(*i),
            _ => None,
        }
    }
    pub fn as_float(&self) -> Option<f64> {
        match self {
            Value::Float(f) => Some(*f),
            Value::Integer(i) => Some(*i as f64),
            _ => None,
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Boolean(b) => Some(*b),
            _ => None,
        }
    }
    pub fn as_array(&self) -> Option<&Vec<Value>> {
        match self {
            Value::Array(a) => Some(a),
            _ => None,
        }
    }
    pub fn as_table(&self) -> Option<&Table> {
        match self {
            Value::Table(t) => Some(t),
            _ => None,
        }
    }
}

// ============================================================================
// Public `substrate-serde` API
// ============================================================================

/// Parse a TOML 1.0 document into a [`Table`].
pub fn parse_table(input: &str) -> Result<Table> {
    let mut p = Parser::new(input);
    p.parse_document()
}

/// Deserialize any `substrate_serde::Deserialize` from a TOML string.
pub fn from_str<T: Deserialize>(s: &str) -> Result<T> {
    let tbl = parse_table(s)?;
    T::deserialize(ValueDeserializer(Value::Table(tbl)))
}

/// Serialize any `substrate_serde::Serialize` into a pretty-printed TOML string.
pub fn to_string_pretty<T: Serialize + ?Sized>(value: &T) -> Result<String> {
    let v = value.serialize(ValueSerializer)?;
    match v {
        Value::Table(t) => {
            let mut out = String::with_capacity(128);
            write_table(&t, &[], &mut out);
            Ok(out)
        }
        _ => Err(Error::custom("TOML root must be a table/struct")),
    }
}

/// Alias for [`to_string_pretty`].
pub fn to_string<T: Serialize + ?Sized>(value: &T) -> Result<String> {
    to_string_pretty(value)
}

// ============================================================================
// `substrate_serde::Serialize` & `Deserialize` for `Value`
// ============================================================================

impl Serialize for Value {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok> {
        match self {
            Value::Null => s.serialize_null(),
            Value::String(st) => s.serialize_str(st),
            Value::Integer(i) => s.serialize_i64(*i),
            Value::Float(f) => s.serialize_f64(*f),
            Value::Boolean(b) => s.serialize_bool(*b),
            Value::Array(arr) => {
                let mut seq = s.serialize_seq(Some(arr.len()))?;
                for e in arr {
                    seq.element(e)?;
                }
                seq.end()
            }
            Value::Table(tbl) => {
                let mut m = s.serialize_map(Some(tbl.len()))?;
                for (k, v) in tbl {
                    m.entry(k, v)?;
                }
                m.end()
            }
        }
    }
}

impl Deserialize for Value {
    fn deserialize<D: Deserializer>(d: D) -> Result<Self> {
        struct V;
        impl Visitor for V {
            type Value = Value;
            fn expecting(&self) -> &'static str { "any TOML value" }
            fn visit_null(self) -> Result<Value> { Ok(Value::Null) }
            fn visit_bool(self, v: bool) -> Result<Value> { Ok(Value::Boolean(v)) }
            fn visit_i64(self, v: i64) -> Result<Value> { Ok(Value::Integer(v)) }
            fn visit_u64(self, v: u64) -> Result<Value> {
                i64::try_from(v)
                    .map(Value::Integer)
                    .map_err(|_| Error::custom(format!("integer {v} exceeds TOML i64 range")))
            }
            fn visit_f64(self, v: f64) -> Result<Value> { Ok(Value::Float(v)) }
            fn visit_string(self, v: String) -> Result<Value> { Ok(Value::String(v)) }
            fn visit_seq<A: SeqAccess>(self, mut seq: A) -> Result<Value> {
                let mut out = Vec::new();
                while let Some(v) = seq.next_element()? {
                    out.push(v);
                }
                Ok(Value::Array(out))
            }
            fn visit_map<A: MapAccess>(self, mut map: A) -> Result<Value> {
                let mut out = Table::new();
                while let Some(k) = map.next_key()? {
                    out.insert(k, map.next_value()?);
                }
                Ok(Value::Table(out))
            }
        }
        d.deserialize_any(V)
    }
}

pub struct ValueSerializer;
pub struct ValueSeqSer(Vec<Value>);
pub struct ValueMapSer(Table);

impl SerializeSeq for ValueSeqSer {
    type Ok = Value;
    fn element<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<()> {
        let v = value.serialize(ValueSerializer)?;
        if !matches!(v, Value::Null) {
            self.0.push(v);
        }
        Ok(())
    }
    fn end(self) -> Result<Value> {
        Ok(Value::Array(self.0))
    }
}

impl SerializeMap for ValueMapSer {
    type Ok = Value;
    fn entry<V: Serialize + ?Sized>(&mut self, key: &str, value: &V) -> Result<()> {
        let v = value.serialize(ValueSerializer)?;
        // TOML omits `None` / null values.
        if !matches!(v, Value::Null) {
            self.0.insert(key.to_owned(), v);
        }
        Ok(())
    }
    fn end(self) -> Result<Value> {
        Ok(Value::Table(self.0))
    }
}

impl Serializer for ValueSerializer {
    type Ok = Value;
    type Seq = ValueSeqSer;
    type Map = ValueMapSer;

    fn serialize_null(self) -> Result<Value> { Ok(Value::Null) }
    fn serialize_bool(self, v: bool) -> Result<Value> { Ok(Value::Boolean(v)) }
    fn serialize_i64(self, v: i64) -> Result<Value> { Ok(Value::Integer(v)) }
    fn serialize_u64(self, v: u64) -> Result<Value> {
        i64::try_from(v)
            .map(Value::Integer)
            .map_err(|_| Error::custom(format!("integer {v} exceeds TOML i64 range")))
    }
    fn serialize_f64(self, v: f64) -> Result<Value> { Ok(Value::Float(v)) }
    fn serialize_str(self, v: &str) -> Result<Value> { Ok(Value::String(v.to_owned())) }
    fn serialize_seq(self, len: Option<usize>) -> Result<ValueSeqSer> {
        Ok(ValueSeqSer(Vec::with_capacity(len.unwrap_or(0))))
    }
    fn serialize_map(self, _: Option<usize>) -> Result<ValueMapSer> {
        Ok(ValueMapSer(Table::new()))
    }
}

pub struct ValueDeserializer(pub Value);

pub struct ValueSeqDe(std::vec::IntoIter<Value>);
impl SeqAccess for ValueSeqDe {
    fn next_element<T: Deserialize>(&mut self) -> Result<Option<T>> {
        match self.0.next() {
            Some(v) => T::deserialize(ValueDeserializer(v)).map(Some),
            None => Ok(None),
        }
    }
}

pub struct ValueMapDe {
    iter: std::collections::btree_map::IntoIter<String, Value>,
    val: Option<Value>,
}
impl MapAccess for ValueMapDe {
    fn next_key(&mut self) -> Result<Option<String>> {
        match self.iter.next() {
            Some((k, v)) => {
                self.val = Some(v);
                Ok(Some(k))
            }
            None => Ok(None),
        }
    }
    fn next_value<T: Deserialize>(&mut self) -> Result<T> {
        let v = self.val.take().ok_or_else(|| Error::custom("missing table value"))?;
        T::deserialize(ValueDeserializer(v))
    }
    fn skip_value(&mut self) -> Result<()> {
        let _ = self.val.take();
        Ok(())
    }
}

impl Deserializer for ValueDeserializer {
    type Seq = ValueSeqDe;
    type Map = ValueMapDe;

    fn deserialize_any<V: Visitor>(self, visitor: V) -> Result<V::Value> {
        match self.0 {
            Value::Null => visitor.visit_null(),
            Value::Boolean(b) => visitor.visit_bool(b),
            Value::Integer(i) => visitor.visit_i64(i),
            Value::Float(f) => visitor.visit_f64(f),
            Value::String(s) => visitor.visit_string(s),
            Value::Array(arr) => visitor.visit_seq(ValueSeqDe(arr.into_iter())),
            Value::Table(tbl) => visitor.visit_map(ValueMapDe { iter: tbl.into_iter(), val: None }),
        }
    }

    fn deserialize_option<T: Deserialize>(self) -> Result<Option<T>> {
        match self.0 {
            Value::Null => Ok(None),
            other => T::deserialize(ValueDeserializer(other)).map(Some),
        }
    }
}

// ============================================================================
// Pretty TOML 1.0 Writer (uses `substrate-serde::simd`)
// ============================================================================

fn is_bare_key(k: &str) -> bool {
    !k.is_empty() && k.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

fn write_key(k: &str, out: &mut String) {
    if is_bare_key(k) {
        out.push_str(k);
    } else {
        write_escaped_json_str(k, out);
    }
}

fn write_key_path(path: &[String], out: &mut String) {
    for (i, seg) in path.iter().enumerate() {
        if i > 0 {
            out.push('.');
        }
        write_key(seg, out);
    }
}

fn is_array_of_tables(arr: &[Value]) -> bool {
    !arr.is_empty() && arr.iter().all(|v| matches!(v, Value::Table(_)))
}

fn write_inline_value(v: &Value, out: &mut String) {
    match v {
        Value::Null => {}
        Value::String(s) => write_escaped_json_str(s, out),
        Value::Integer(i) => write_i64(*i, out),
        Value::Float(f) => {
            if f.is_nan() {
                out.push_str("nan");
            } else if f.is_infinite() {
                out.push_str(if f.is_sign_negative() { "-inf" } else { "inf" });
            } else {
                let s = f.to_string();
                out.push_str(&s);
                if !s.contains('.') && !s.contains('e') && !s.contains('E') {
                    out.push_str(".0");
                }
            }
        }
        Value::Boolean(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Array(arr) => {
            out.push('[');
            for (i, item) in arr.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_inline_value(item, out);
            }
            out.push(']');
        }
        Value::Table(tbl) => {
            out.push_str("{ ");
            for (i, (k, val)) in tbl.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_key(k, out);
                out.push_str(" = ");
                write_inline_value(val, out);
            }
            out.push_str(" }");
        }
    }
}

fn write_table(tbl: &Table, prefix: &[String], out: &mut String) {
    // 1. Direct scalar & non-AoT array keys first.
    for (k, v) in tbl {
        match v {
            Value::Null | Value::Table(_) => continue,
            Value::Array(arr) if is_array_of_tables(arr) => continue,
            _ => {
                write_key(k, out);
                out.push_str(" = ");
                write_inline_value(v, out);
                out.push('\n');
            }
        }
    }

    // 2. Sub-tables `[a.b]`
    for (k, v) in tbl {
        if let Value::Table(sub) = v {
            let mut path = prefix.to_vec();
            path.push(k.clone());
            // Emit header if it has direct keys, is empty, or has no AoT/subtables.
            let has_direct = sub.values().any(|sv| {
                !matches!(sv, Value::Null | Value::Table(_))
                    && !matches!(sv, Value::Array(a) if is_array_of_tables(a))
            });
            if has_direct || sub.is_empty() {
                if !out.is_empty() && !out.ends_with("\n\n") {
                    out.push('\n');
                }
                out.push('[');
                write_key_path(&path, out);
                out.push_str("]\n");
            }
            write_table(sub, &path, out);
        }
    }

    // 3. Array of tables `[[a.b]]`
    for (k, v) in tbl {
        if let Value::Array(arr) = v
            && is_array_of_tables(arr)
        {
            let mut path = prefix.to_vec();
            path.push(k.clone());
            for item in arr {
                if let Value::Table(sub) = item {
                    if !out.is_empty() && !out.ends_with("\n\n") {
                        out.push('\n');
                    }
                    out.push_str("[[");
                    write_key_path(&path, out);
                    out.push_str("]]\n");
                    write_table(sub, &path, out);
                }
            }
        }
    }
}

// ============================================================================
// TOML 1.0 Recursive-Descent Parser
// ============================================================================

struct Parser<'a> {
    src: &'a [u8],
    pos: usize,
    line: usize,
}

impl<'a> Parser<'a> {
    fn new(input: &'a str) -> Self {
        let mut src = input.as_bytes();
        // Strip UTF-8 BOM if present.
        if src.starts_with(&[0xEF, 0xBB, 0xBF]) {
            src = &src[3..];
        }
        Self { src, pos: 0, line: 1 }
    }

    fn err(&self, msg: impl std::fmt::Display) -> Error {
        Error::custom(format!("TOML line {}: {msg}", self.line))
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }

    #[inline]
    fn peek_at(&self, offset: usize) -> Option<u8> {
        self.src.get(self.pos + offset).copied()
    }

    #[inline]
    fn bump(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        if b == b'\n' {
            self.line += 1;
        }
        Some(b)
    }

    fn skip_inline_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t')) {
            self.pos += 1;
        }
    }

    fn skip_ws_and_comments(&mut self) {
        loop {
            while let Some(b) = self.peek() {
                match b {
                    b' ' | b'\t' | b'\r' => self.pos += 1,
                    b'\n' => {
                        self.pos += 1;
                        self.line += 1;
                    }
                    _ => break,
                }
            }
            if self.peek() == Some(b'#') {
                while let Some(b) = self.peek() {
                    if b == b'\n' {
                        break;
                    }
                    self.pos += 1;
                }
            } else {
                break;
            }
        }
    }

    fn expect_line_end(&mut self) -> Result<()> {
        self.skip_inline_ws();
        match self.peek() {
            None => Ok(()),
            Some(b'#') => {
                while let Some(b) = self.peek() {
                    if b == b'\n' {
                        self.bump();
                        break;
                    }
                    self.pos += 1;
                }
                Ok(())
            }
            Some(b'\n') => {
                self.bump();
                Ok(())
            }
            Some(b'\r') => {
                self.pos += 1;
                if self.peek() == Some(b'\n') {
                    self.bump();
                }
                Ok(())
            }
            Some(b) => Err(self.err(format!("unexpected character '{}' at end of line", b as char))),
        }
    }

    fn parse_document(&mut self) -> Result<Table> {
        let mut root = Table::new();
        let mut current_path: Vec<String> = Vec::new();
        let mut current_is_aot = false;

        loop {
            self.skip_ws_and_comments();
            let Some(b) = self.peek() else {
                break;
            };
            if b == b'[' {
                if self.peek_at(1) == Some(b'[') {
                    self.pos += 2;
                    let path = self.parse_key_path()?;
                    self.skip_inline_ws();
                    if self.peek() != Some(b']') || self.peek_at(1) != Some(b']') {
                        return Err(self.err("expected ']]'"));
                    }
                    self.pos += 2;
                    self.expect_line_end()?;
                    ensure_aot_entry(&mut root, &path).map_err(|m| self.err(m))?;
                    current_path = path;
                    current_is_aot = true;
                } else {
                    self.pos += 1;
                    let path = self.parse_key_path()?;
                    self.skip_inline_ws();
                    if self.peek() != Some(b']') {
                        return Err(self.err("expected ']'"));
                    }
                    self.pos += 1;
                    self.expect_line_end()?;
                    ensure_table_path(&mut root, &path).map_err(|m| self.err(m))?;
                    current_path = path;
                    current_is_aot = false;
                }
            } else {
                let key_path = self.parse_key_path()?;
                self.skip_inline_ws();
                if self.peek() != Some(b'=') {
                    return Err(self.err("expected '=' after key"));
                }
                self.pos += 1;
                self.skip_inline_ws();
                let val = self.parse_value()?;
                self.expect_line_end()?;
                let target = resolve_current_table_mut(&mut root, &current_path, current_is_aot)
                    .map_err(|m| self.err(m))?;
                insert_dotted(target, &key_path, val).map_err(|m| self.err(m))?;
            }
        }
        Ok(root)
    }

    fn parse_key_path(&mut self) -> Result<Vec<String>> {
        let mut segs = Vec::new();
        loop {
            self.skip_inline_ws();
            segs.push(self.parse_simple_key()?);
            self.skip_inline_ws();
            if self.peek() == Some(b'.') {
                self.pos += 1;
            } else {
                break;
            }
        }
        Ok(segs)
    }

    fn parse_simple_key(&mut self) -> Result<String> {
        match self.peek() {
            Some(b'"') => self.parse_basic_string(),
            Some(b'\'') => self.parse_literal_string(),
            Some(_) => {
                let start = self.pos;
                while let Some(b) = self.peek() {
                    if b.is_ascii_alphanumeric() || b == b'_' || b == b'-' {
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                if self.pos == start {
                    return Err(self.err("expected key"));
                }
                Ok(std::str::from_utf8(&self.src[start..self.pos])
                    .map_err(|_| self.err("invalid UTF-8 in key"))?
                    .to_owned())
            }
            None => Err(self.err("unexpected EOF while parsing key")),
        }
    }

    fn parse_value(&mut self) -> Result<Value> {
        let Some(b) = self.peek() else {
            return Err(self.err("unexpected EOF while parsing value"));
        };
        match b {
            b'"' => {
                if self.peek_at(1) == Some(b'"') && self.peek_at(2) == Some(b'"') {
                    self.parse_multiline_basic_string().map(Value::String)
                } else {
                    self.parse_basic_string().map(Value::String)
                }
            }
            b'\'' => {
                if self.peek_at(1) == Some(b'\'') && self.peek_at(2) == Some(b'\'') {
                    self.parse_multiline_literal_string().map(Value::String)
                } else {
                    self.parse_literal_string().map(Value::String)
                }
            }
            b'[' => self.parse_array(),
            b'{' => self.parse_inline_table(),
            _ => self.parse_scalar(),
        }
    }

    fn parse_basic_string(&mut self) -> Result<String> {
        self.pos += 1; // opening '"'
        let mut out = String::new();
        loop {
            let Some(b) = self.peek() else {
                return Err(self.err("unterminated basic string"));
            };
            match b {
                b'"' => {
                    self.pos += 1;
                    return Ok(out);
                }
                b'\n' | b'\r' => return Err(self.err("newline inside single-line basic string")),
                b'\\' => {
                    self.pos += 1;
                    self.parse_escape(&mut out)?;
                }
                _ => {
                    let start = self.pos;
                    if let Some(off) = substrate_simd::find_json_escape(&self.src[start..]) {
                        let s = std::str::from_utf8(&self.src[start..start + off])
                            .map_err(|_| self.err("invalid UTF-8 in string"))?;
                        out.push_str(s);
                        self.pos = start + off;
                    } else {
                        return Err(self.err("unterminated basic string"));
                    }
                }
            }
        }
    }

    fn parse_multiline_basic_string(&mut self) -> Result<String> {
        self.pos += 3; // opening """
        // Trim immediate newline after opening delimiter.
        if self.peek() == Some(b'\r') && self.peek_at(1) == Some(b'\n') {
            self.pos += 2;
            self.line += 1;
        } else if self.peek() == Some(b'\n') {
            self.pos += 1;
            self.line += 1;
        }
        let mut out = String::new();
        loop {
            let Some(b) = self.peek() else {
                return Err(self.err("unterminated multiline basic string"));
            };
            if b == b'"' && self.peek_at(1) == Some(b'"') && self.peek_at(2) == Some(b'"') {
                self.pos += 3;
                // Up to 2 extra quotes immediately before closing """ are literal quotes.
                while self.peek() == Some(b'"') {
                    out.push('"');
                    self.pos += 1;
                }
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                // Line-ending backslash trims all whitespace & newlines.
                let mut look = self.pos;
                while matches!(self.src.get(look), Some(b' ' | b'\t')) {
                    look += 1;
                }
                if matches!(self.src.get(look), Some(b'\n' | b'\r')) {
                    self.pos = look;
                    while let Some(wb) = self.peek() {
                        match wb {
                            b' ' | b'\t' | b'\r' => self.pos += 1,
                            b'\n' => {
                                self.pos += 1;
                                self.line += 1;
                            }
                            _ => break,
                        }
                    }
                } else {
                    self.parse_escape(&mut out)?;
                }
            } else {
                let start = self.pos;
                self.bump();
                while let Some(nb) = self.peek() {
                    if nb == b'"' || nb == b'\\' {
                        break;
                    }
                    self.bump();
                }
                let s = std::str::from_utf8(&self.src[start..self.pos])
                    .map_err(|_| self.err("invalid UTF-8 in multiline string"))?;
                out.push_str(s);
            }
        }
    }

    fn parse_escape(&mut self, out: &mut String) -> Result<()> {
        let Some(esc) = self.bump() else {
            return Err(self.err("unterminated escape sequence"));
        };
        match esc {
            b'b' => out.push('\u{0008}'),
            b't' => out.push('\t'),
            b'n' => out.push('\n'),
            b'f' => out.push('\u{000C}'),
            b'r' => out.push('\r'),
            b'"' => out.push('"'),
            b'\\' => out.push('\\'),
            b'u' => {
                let cp = self.parse_hex(4)?;
                let ch = char::from_u32(cp).ok_or_else(|| self.err("invalid \\uXXXX scalar"))?;
                out.push(ch);
            }
            b'U' => {
                let cp = self.parse_hex(8)?;
                let ch =
                    char::from_u32(cp).ok_or_else(|| self.err("invalid \\UXXXXXXXX scalar"))?;
                out.push(ch);
            }
            other => return Err(self.err(format!("invalid escape \\{}", other as char))),
        }
        Ok(())
    }

    fn parse_hex(&mut self, digits: usize) -> Result<u32> {
        if self.pos + digits > self.src.len() {
            return Err(self.err("truncated unicode escape"));
        }
        let mut val = 0u32;
        for &b in &self.src[self.pos..self.pos + digits] {
            let d = match b {
                b'0'..=b'9' => (b - b'0') as u32,
                b'a'..=b'f' => (b - b'a' + 10) as u32,
                b'A'..=b'F' => (b - b'A' + 10) as u32,
                _ => return Err(self.err("invalid hex digit in unicode escape")),
            };
            val = (val << 4) | d;
        }
        self.pos += digits;
        Ok(val)
    }

    fn parse_literal_string(&mut self) -> Result<String> {
        self.pos += 1; // opening '\''
        let start = self.pos;
        while let Some(b) = self.peek() {
            if b == b'\'' {
                let s = std::str::from_utf8(&self.src[start..self.pos])
                    .map_err(|_| self.err("invalid UTF-8 in literal string"))?;
                self.pos += 1;
                return Ok(s.to_owned());
            }
            if b == b'\n' || b == b'\r' {
                return Err(self.err("newline inside single-line literal string"));
            }
            self.pos += 1;
        }
        Err(self.err("unterminated literal string"))
    }

    fn parse_multiline_literal_string(&mut self) -> Result<String> {
        self.pos += 3; // opening '''
        if self.peek() == Some(b'\r') && self.peek_at(1) == Some(b'\n') {
            self.pos += 2;
            self.line += 1;
        } else if self.peek() == Some(b'\n') {
            self.pos += 1;
            self.line += 1;
        }
        let start = self.pos;
        loop {
            let Some(b) = self.peek() else {
                return Err(self.err("unterminated multiline literal string"));
            };
            if b == b'\'' && self.peek_at(1) == Some(b'\'') && self.peek_at(2) == Some(b'\'') {
                let mut end = self.pos;
                self.pos += 3;
                while self.peek() == Some(b'\'') {
                    end += 1;
                    self.pos += 1;
                }
                let s = std::str::from_utf8(&self.src[start..end])
                    .map_err(|_| self.err("invalid UTF-8 in multiline literal string"))?;
                return Ok(s.to_owned());
            }
            self.bump();
        }
    }

    fn parse_array(&mut self) -> Result<Value> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        loop {
            self.skip_ws_and_comments();
            if self.peek() == Some(b']') {
                self.pos += 1;
                return Ok(Value::Array(items));
            }
            items.push(self.parse_value()?);
            self.skip_ws_and_comments();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(Value::Array(items));
                }
                _ => return Err(self.err("expected ',' or ']' in array")),
            }
        }
    }

    fn parse_inline_table(&mut self) -> Result<Value> {
        self.pos += 1; // '{'
        let mut tbl = Table::new();
        loop {
            self.skip_inline_ws();
            if self.peek() == Some(b'}') {
                self.pos += 1;
                return Ok(Value::Table(tbl));
            }
            let key_path = self.parse_key_path()?;
            self.skip_inline_ws();
            if self.peek() != Some(b'=') {
                return Err(self.err("expected '=' in inline table"));
            }
            self.pos += 1;
            self.skip_inline_ws();
            let val = self.parse_value()?;
            insert_dotted(&mut tbl, &key_path, val).map_err(|m| self.err(m))?;
            self.skip_inline_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(Value::Table(tbl));
                }
                _ => return Err(self.err("expected ',' or '}' in inline table")),
            }
        }
    }

    fn parse_scalar(&mut self) -> Result<Value> {
        let start = self.pos;
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n' | b'#' | b',' | b']' | b'}') {
                break;
            }
            self.pos += 1;
        }
        let raw = std::str::from_utf8(&self.src[start..self.pos])
            .map_err(|_| self.err("invalid UTF-8 in value"))?;
        match raw {
            "true" => return Ok(Value::Boolean(true)),
            "false" => return Ok(Value::Boolean(false)),
            "inf" | "+inf" => return Ok(Value::Float(f64::INFINITY)),
            "-inf" => return Ok(Value::Float(f64::NEG_INFINITY)),
            "nan" | "+nan" | "-nan" => return Ok(Value::Float(f64::NAN)),
            "" => return Err(self.err("empty value")),
            _ => {}
        }

        // Strip numeric underscores for int/float parsing.
        let clean: std::borrow::Cow<'_, str> = if raw.contains('_') {
            std::borrow::Cow::Owned(raw.replace('_', ""))
        } else {
            std::borrow::Cow::Borrowed(raw)
        };

        // Hex / octal / binary integers.
        if let Some(hex) = clean.strip_prefix("0x") {
            let v = i64::from_str_radix(hex, 16)
                .map_err(|_| self.err(format!("invalid hex integer '{raw}'")))?;
            return Ok(Value::Integer(v));
        }
        if let Some(oct) = clean.strip_prefix("0o") {
            let v = i64::from_str_radix(oct, 8)
                .map_err(|_| self.err(format!("invalid octal integer '{raw}'")))?;
            return Ok(Value::Integer(v));
        }
        if let Some(bin) = clean.strip_prefix("0b") {
            let v = i64::from_str_radix(bin, 2)
                .map_err(|_| self.err(format!("invalid binary integer '{raw}'")))?;
            return Ok(Value::Integer(v));
        }

        // Fast decimal integer via `substrate-serde::simd::parse_i64_fast`.
        let dec_bytes = clean.strip_prefix('+').unwrap_or(&clean).as_bytes();
        if let Some(i) = parse_i64_fast(dec_bytes) {
            return Ok(Value::Integer(i));
        }

        // Float.
        if (clean.contains('.') || clean.contains('e') || clean.contains('E'))
            && let Ok(f) = clean.parse::<f64>()
        {
            return Ok(Value::Float(f));
        }

        // RFC 3339 datetime / local date / local time (preserve as String).
        if raw.len() >= 8 && raw.as_bytes()[0].is_ascii_digit() && (raw.contains('-') || raw.contains(':')) {
            return Ok(Value::String(raw.to_owned()));
        }

        Err(self.err(format!("invalid TOML value '{raw}'")))
    }
}

fn ensure_table_path(root: &mut Table, path: &[String]) -> std::result::Result<(), String> {
    let mut cur = root;
    for seg in path {
        let entry = cur.entry(seg.clone()).or_insert_with(|| Value::Table(Table::new()));
        match entry {
            Value::Table(t) => cur = t,
            Value::Array(arr) => match arr.last_mut() {
                Some(Value::Table(t)) => cur = t,
                _ => return Err(format!("'{seg}' is not a table")),
            },
            _ => return Err(format!("'{seg}' is already defined as a non-table")),
        }
    }
    Ok(())
}

fn ensure_aot_entry(root: &mut Table, path: &[String]) -> std::result::Result<(), String> {
    let Some((last, parents)) = path.split_last() else {
        return Err("empty [[array]] header".into());
    };
    let mut cur = root;
    for seg in parents {
        let entry = cur.entry(seg.clone()).or_insert_with(|| Value::Table(Table::new()));
        match entry {
            Value::Table(t) => cur = t,
            Value::Array(arr) => match arr.last_mut() {
                Some(Value::Table(t)) => cur = t,
                _ => return Err(format!("'{seg}' is not a table")),
            },
            _ => return Err(format!("'{seg}' is not a table")),
        }
    }
    let entry = cur.entry(last.clone()).or_insert_with(|| Value::Array(Vec::new()));
    match entry {
        Value::Array(arr) => {
            arr.push(Value::Table(Table::new()));
            Ok(())
        }
        _ => Err(format!("'{last}' is already defined as a non-array")),
    }
}

fn resolve_current_table_mut<'a>(
    root: &'a mut Table,
    path: &[String],
    is_aot: bool,
) -> std::result::Result<&'a mut Table, String> {
    if path.is_empty() {
        return Ok(root);
    }
    let mut cur = root;
    let last_idx = path.len() - 1;
    for (i, seg) in path.iter().enumerate() {
        let entry = cur
            .get_mut(seg)
            .ok_or_else(|| format!("internal: missing table segment '{seg}'"))?;
        match entry {
            Value::Table(t) => cur = t,
            Value::Array(arr) if i < last_idx || is_aot => match arr.last_mut() {
                Some(Value::Table(t)) => cur = t,
                _ => return Err(format!("'{seg}' is not a table array")),
            },
            _ => return Err(format!("'{seg}' is not a table")),
        }
    }
    Ok(cur)
}

fn insert_dotted(
    tbl: &mut Table,
    key_path: &[String],
    val: Value,
) -> std::result::Result<(), String> {
    let Some((last, parents)) = key_path.split_last() else {
        return Err("empty key".into());
    };
    let mut cur = tbl;
    for seg in parents {
        let entry = cur.entry(seg.clone()).or_insert_with(|| Value::Table(Table::new()));
        match entry {
            Value::Table(t) => cur = t,
            _ => return Err(format!("cannot index into non-table key '{seg}'")),
        }
    }
    if cur.contains_key(last) {
        return Err(format!("duplicate key '{last}'"));
    }
    cur.insert(last.clone(), val);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, PartialEq)]
    struct Item {
        name: String,
        count: u64,
    }
    substrate_serde::impl_serde!(Item { name, count });

    #[derive(Debug, PartialEq)]
    struct Doc {
        title: String,
        enabled: bool,
        items: Vec<Item>,
    }
    substrate_serde::impl_serde!(Doc { title, enabled } default { items });

    #[test]
    fn parses_and_roundtrips_toml_1_0() {
        let src = r#"
# Top comment
title = "Trowel Config"
enabled = true

[[items]]
name = 'literal\path'
count = 1_000

[[items]]
name = """
line1
line2"""
count = 0x10
"#;
        let doc: Doc = from_str(src).unwrap();
        assert_eq!(doc.title, "Trowel Config");
        assert!(doc.enabled);
        assert_eq!(doc.items.len(), 2);
        assert_eq!(doc.items[0].name, r"literal\path");
        assert_eq!(doc.items[0].count, 1000);
        assert_eq!(doc.items[1].name, "line1\nline2");
        assert_eq!(doc.items[1].count, 16);

        let pretty = to_string_pretty(&doc).unwrap();
        let reparsed: Doc = from_str(&pretty).unwrap();
        assert_eq!(reparsed, doc);
    }
}
