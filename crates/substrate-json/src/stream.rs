//! Streaming `substrate-serde` `Serializer` and `Deserializer` for JSON,
//! powered by `substrate-serde::simd` (`AVX-512BW -> AVX2 -> SSE2 -> SWAR` string escaping,
//! whitespace skipping, two-digit LUT integer formatting, and SWAR 8-digit integer parsing).

use crate::parse_value;
use substrate_serde::simd::{write_escaped_json_str, write_i64, write_u64};
use substrate_serde::{
    Deserialize, Deserializer, Error, MapAccess, Result, SeqAccess, Serialize, SerializeMap,
    SerializeSeq, Serializer, Visitor,
};

// ============================================================================
// Public Streaming API (for any `substrate_serde::Serialize` / `Deserialize`)
// ============================================================================

/// Serialize any `substrate_serde::Serialize` directly to a compact JSON string (zero DOM alloc).
pub fn serialize_to_string<T: Serialize + ?Sized>(value: &T) -> Result<String> {
    let mut out = String::with_capacity(64);
    value.serialize(JsonSerializer { out: &mut out, pretty: false, indent: 0 })?;
    Ok(out)
}

/// Serialize any `substrate_serde::Serialize` directly to a pretty-printed JSON string.
pub fn serialize_to_string_pretty<T: Serialize + ?Sized>(value: &T) -> Result<String> {
    let mut out = String::with_capacity(128);
    value.serialize(JsonSerializer { out: &mut out, pretty: true, indent: 0 })?;
    Ok(out)
}

/// Serialize any `substrate_serde::Serialize` directly to UTF-8 JSON bytes.
pub fn serialize_to_vec<T: Serialize + ?Sized>(value: &T) -> Result<Vec<u8>> {
    serialize_to_string(value).map(String::into_bytes)
}

/// Serialize any `substrate_serde::Serialize` into a [`Value`] DOM.
pub fn serialize_to_value<T: Serialize + ?Sized>(value: &T) -> Result<Value> {
    value.serialize(ValueSerializer)
}

/// Deserialize any `substrate_serde::Deserialize` from a JSON string.
pub fn deserialize_from_str<T: Deserialize>(s: &str) -> Result<T> {
    deserialize_from_slice(s.as_bytes())
}

/// Deserialize any `substrate_serde::Deserialize` from UTF-8 JSON bytes.
pub fn deserialize_from_slice<T: Deserialize>(bytes: &[u8]) -> Result<T> {
    let v = parse_value(bytes).map_err(Error)?;
    T::deserialize(ValueDeserializer(v))
}

/// Deserialize any `substrate_serde::Deserialize` from a [`Value`] DOM.
pub fn deserialize_from_value<T: Deserialize>(value: Value) -> Result<T> {
    T::deserialize(ValueDeserializer(value))
}

// Drop-in aliases for `substrate_json::stream::*` consumers.
pub use crate::{Map, Number, Value, ser_json as json};
pub use deserialize_from_slice as from_slice;
pub use deserialize_from_str as from_str;
pub use deserialize_from_value as from_value;
pub use serialize_to_string as to_string;
pub use serialize_to_string_pretty as to_string_pretty;
pub fn to_value<T: Serialize>(value: T) -> Result<Value> {
    serialize_to_value(&value)
}
pub use serialize_to_vec as to_vec;

#[doc(hidden)]
#[macro_export]
macro_rules! __ser_json_internal {
    (@array [$($elems:expr,)*]) => { vec![$($elems,)*] };
    (@array [$($elems:expr),*]) => { vec![$($elems),*] };
    (@array [$($elems:expr,)*] null $($rest:tt)*) => {
        $crate::__ser_json_internal!(@array [$($elems,)* $crate::Value::Null] $($rest)*)
    };
    (@array [$($elems:expr,)*] true $($rest:tt)*) => {
        $crate::__ser_json_internal!(@array [$($elems,)* $crate::Value::Bool(true)] $($rest)*)
    };
    (@array [$($elems:expr,)*] false $($rest:tt)*) => {
        $crate::__ser_json_internal!(@array [$($elems,)* $crate::Value::Bool(false)] $($rest)*)
    };
    (@array [$($elems:expr,)*] [$($array:tt)*] $($rest:tt)*) => {
        $crate::__ser_json_internal!(@array [$($elems,)* $crate::ser_json!([$($array)*])] $($rest)*)
    };
    (@array [$($elems:expr,)*] {$($map:tt)*} $($rest:tt)*) => {
        $crate::__ser_json_internal!(@array [$($elems,)* $crate::ser_json!({$($map)*})] $($rest)*)
    };
    (@array [$($elems:expr,)*] $next:expr, $($rest:tt)*) => {
        $crate::__ser_json_internal!(@array [$($elems,)* $crate::serialize_to_value(&($next)).unwrap(),] $($rest)*)
    };
    (@array [$($elems:expr,)*] $last:expr) => {
        $crate::__ser_json_internal!(@array [$($elems,)* $crate::serialize_to_value(&($last)).unwrap()])
    };
    (@array [$($elems:expr),*] , $($rest:tt)*) => {
        $crate::__ser_json_internal!(@array [$($elems,)*] $($rest)*)
    };

    (@object $obj:ident () () ()) => {};
    (@object $obj:ident [$($key:tt)+] ($value:expr) , $($rest:tt)*) => {
        let _ = $obj.insert(($($key)+).to_string(), $value);
        $crate::__ser_json_internal!(@object $obj () ($($rest)*) ($($rest)*));
    };
    (@object $obj:ident [$($key:tt)+] ($value:expr)) => {
        let _ = $obj.insert(($($key)+).to_string(), $value);
    };
    (@object $obj:ident ($($key:tt)+) (: null $($rest:tt)*) $copy:tt) => {
        $crate::__ser_json_internal!(@object $obj [$($key)+] ($crate::Value::Null) $($rest)*);
    };
    (@object $obj:ident ($($key:tt)+) (: true $($rest:tt)*) $copy:tt) => {
        $crate::__ser_json_internal!(@object $obj [$($key)+] ($crate::Value::Bool(true)) $($rest)*);
    };
    (@object $obj:ident ($($key:tt)+) (: false $($rest:tt)*) $copy:tt) => {
        $crate::__ser_json_internal!(@object $obj [$($key)+] ($crate::Value::Bool(false)) $($rest)*);
    };
    (@object $obj:ident ($($key:tt)+) (: [$($array:tt)*] $($rest:tt)*) $copy:tt) => {
        $crate::__ser_json_internal!(@object $obj [$($key)+] ($crate::ser_json!([$($array)*])) $($rest)*);
    };
    (@object $obj:ident ($($key:tt)+) (: {$($map:tt)*} $($rest:tt)*) $copy:tt) => {
        $crate::__ser_json_internal!(@object $obj [$($key)+] ($crate::ser_json!({$($map)*})) $($rest)*);
    };
    (@object $obj:ident ($($key:tt)+) (: $value:expr , $($rest:tt)*) $copy:tt) => {
        $crate::__ser_json_internal!(@object $obj [$($key)+] ($crate::serialize_to_value(&($value)).unwrap()) , $($rest)*);
    };
    (@object $obj:ident ($($key:tt)+) (: $value:expr) $copy:tt) => {
        $crate::__ser_json_internal!(@object $obj [$($key)+] ($crate::serialize_to_value(&($value)).unwrap()));
    };
    (@object $obj:ident ($($key:tt)*) ($tt:tt $($rest:tt)*) $copy:tt) => {
        $crate::__ser_json_internal!(@object $obj ($($key)* $tt) ($($rest)*) ($($rest)*));
    };
}

/// Constructs a `substrate_json::Value` from JSON literal syntax using `substrate_serde::Serialize`.
#[macro_export]
macro_rules! ser_json {
    (null) => { $crate::Value::Null };
    (true) => { $crate::Value::Bool(true) };
    (false) => { $crate::Value::Bool(false) };
    ([]) => { $crate::Value::Array(Vec::new()) };
    ([ $($tt:tt)+ ]) => {
        $crate::Value::Array($crate::__ser_json_internal!(@array [] $($tt)+))
    };
    ({}) => { $crate::Value::Object($crate::Map::new()) };
    ({ $($tt:tt)+ }) => {{
        let mut _map = $crate::Map::new();
        $crate::__ser_json_internal!(@object _map () ($($tt)+) ($($tt)+));
        $crate::Value::Object(_map)
    }};
    ($other:expr) => {
        $crate::serialize_to_value(&($other)).unwrap()
    };
}

// ============================================================================
// `substrate_serde::Serialize` & `Deserialize` for `Value`
// ============================================================================

impl Serialize for Value {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok> {
        match self {
            Value::Null => s.serialize_null(),
            Value::Bool(b) => s.serialize_bool(*b),
            Value::Number(Number::Int(i)) => s.serialize_i64(*i),
            Value::Number(Number::Uint(u)) => s.serialize_u64(*u),
            Value::Number(Number::Float(f)) => s.serialize_f64(*f),
            Value::String(st) => s.serialize_str(st),
            Value::Array(arr) => {
                let mut seq = s.serialize_seq(Some(arr.len()))?;
                for e in arr {
                    seq.element(e)?;
                }
                seq.end()
            }
            Value::Object(map) => {
                let mut m = s.serialize_map(Some(map.len()))?;
                for (k, v) in map {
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
            fn expecting(&self) -> &'static str { "any JSON value" }
            fn visit_null(self) -> Result<Value> { Ok(Value::Null) }
            fn visit_bool(self, v: bool) -> Result<Value> { Ok(Value::Bool(v)) }
            fn visit_i64(self, v: i64) -> Result<Value> { Ok(Value::Number(Number::Int(v))) }
            fn visit_u64(self, v: u64) -> Result<Value> { Ok(Value::Number(Number::Uint(v))) }
            fn visit_f64(self, v: f64) -> Result<Value> { Ok(Value::Number(Number::Float(v))) }
            fn visit_string(self, v: String) -> Result<Value> { Ok(Value::String(v)) }
            fn visit_seq<A: SeqAccess>(self, mut seq: A) -> Result<Value> {
                let mut out = Vec::new();
                while let Some(v) = seq.next_element()? {
                    out.push(v);
                }
                Ok(Value::Array(out))
            }
            fn visit_map<A: MapAccess>(self, mut map: A) -> Result<Value> {
                let mut out = Map::new();
                while let Some(k) = map.next_key()? {
                    out.insert(k, map.next_value()?);
                }
                Ok(Value::Object(out))
            }
        }
        d.deserialize_any(V)
    }
}

// ============================================================================
// Direct Streaming SIMD `JsonSerializer` (Zero DOM Allocation)
// ============================================================================

pub struct JsonSerializer<'a> {
    out: &'a mut String,
    pretty: bool,
    indent: usize,
}

#[inline]
fn push_indent(out: &mut String, indent: usize) {
    for _ in 0..indent {
        out.push_str("  ");
    }
}

impl<'a> Serializer for JsonSerializer<'a> {
    type Ok = ();
    type Seq = JsonSeqSer<'a>;
    type Map = JsonMapSer<'a>;

    #[inline]
    fn serialize_null(self) -> Result<()> {
        self.out.push_str("null");
        Ok(())
    }

    #[inline]
    fn serialize_bool(self, v: bool) -> Result<()> {
        self.out.push_str(if v { "true" } else { "false" });
        Ok(())
    }

    #[inline]
    fn serialize_i64(self, v: i64) -> Result<()> {
        write_i64(v, self.out);
        Ok(())
    }

    #[inline]
    fn serialize_u64(self, v: u64) -> Result<()> {
        write_u64(v, self.out);
        Ok(())
    }

    #[inline]
    fn serialize_f64(self, v: f64) -> Result<()> {
        if v.is_finite() {
            let s = v.to_string();
            self.out.push_str(&s);
        } else {
            self.out.push_str("null");
        }
        Ok(())
    }

    #[inline]
    fn serialize_str(self, v: &str) -> Result<()> {
        write_escaped_json_str(v, self.out);
        Ok(())
    }

    fn serialize_seq(self, _len: Option<usize>) -> Result<JsonSeqSer<'a>> {
        self.out.push('[');
        Ok(JsonSeqSer { out: self.out, pretty: self.pretty, indent: self.indent, count: 0 })
    }

    fn serialize_map(self, _len: Option<usize>) -> Result<JsonMapSer<'a>> {
        self.out.push('{');
        Ok(JsonMapSer { out: self.out, pretty: self.pretty, indent: self.indent, count: 0 })
    }
}

pub struct JsonSeqSer<'a> {
    out: &'a mut String,
    pretty: bool,
    indent: usize,
    count: usize,
}

impl SerializeSeq for JsonSeqSer<'_> {
    type Ok = ();

    fn element<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<()> {
        if self.count > 0 {
            self.out.push(',');
        }
        if self.pretty {
            self.out.push('\n');
            push_indent(self.out, self.indent + 1);
        }
        self.count += 1;
        value.serialize(JsonSerializer {
            out: self.out,
            pretty: self.pretty,
            indent: self.indent + 1,
        })
    }

    fn end(self) -> Result<()> {
        if self.pretty && self.count > 0 {
            self.out.push('\n');
            push_indent(self.out, self.indent);
        }
        self.out.push(']');
        Ok(())
    }
}

pub struct JsonMapSer<'a> {
    out: &'a mut String,
    pretty: bool,
    indent: usize,
    count: usize,
}

impl SerializeMap for JsonMapSer<'_> {
    type Ok = ();

    fn entry<V: Serialize + ?Sized>(&mut self, key: &str, value: &V) -> Result<()> {
        if self.count > 0 {
            self.out.push(',');
        }
        if self.pretty {
            self.out.push('\n');
            push_indent(self.out, self.indent + 1);
        }
        self.count += 1;
        write_escaped_json_str(key, self.out);
        self.out.push_str(if self.pretty { ": " } else { ":" });
        value.serialize(JsonSerializer {
            out: self.out,
            pretty: self.pretty,
            indent: self.indent + 1,
        })
    }

    fn end(self) -> Result<()> {
        if self.pretty && self.count > 0 {
            self.out.push('\n');
            push_indent(self.out, self.indent);
        }
        self.out.push('}');
        Ok(())
    }
}

// ============================================================================
// `ValueSerializer` & `ValueDeserializer`
// ============================================================================

pub struct ValueSerializer;
pub struct ValueSeqSer(Vec<Value>);
pub struct ValueMapSer(Map<String, Value>);

impl SerializeSeq for ValueSeqSer {
    type Ok = Value;
    fn element<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<()> {
        self.0.push(value.serialize(ValueSerializer)?);
        Ok(())
    }
    fn end(self) -> Result<Value> {
        Ok(Value::Array(self.0))
    }
}

impl SerializeMap for ValueMapSer {
    type Ok = Value;
    fn entry<V: Serialize + ?Sized>(&mut self, key: &str, value: &V) -> Result<()> {
        self.0.insert(key.to_owned(), value.serialize(ValueSerializer)?);
        Ok(())
    }
    fn end(self) -> Result<Value> {
        Ok(Value::Object(self.0))
    }
}

impl Serializer for ValueSerializer {
    type Ok = Value;
    type Seq = ValueSeqSer;
    type Map = ValueMapSer;

    fn serialize_null(self) -> Result<Value> { Ok(Value::Null) }
    fn serialize_bool(self, v: bool) -> Result<Value> { Ok(Value::Bool(v)) }
    fn serialize_i64(self, v: i64) -> Result<Value> { Ok(Value::Number(Number::Int(v))) }
    fn serialize_u64(self, v: u64) -> Result<Value> { Ok(Value::Number(Number::Uint(v))) }
    fn serialize_f64(self, v: f64) -> Result<Value> {
        if v.is_finite() { Ok(Value::Number(Number::Float(v))) } else { Ok(Value::Null) }
    }
    fn serialize_str(self, v: &str) -> Result<Value> { Ok(Value::String(v.to_owned())) }
    fn serialize_seq(self, len: Option<usize>) -> Result<ValueSeqSer> {
        Ok(ValueSeqSer(Vec::with_capacity(len.unwrap_or(0))))
    }
    fn serialize_map(self, _: Option<usize>) -> Result<ValueMapSer> {
        Ok(ValueMapSer(Map::new()))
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
        let v = self.val.take().ok_or_else(|| Error::custom("missing map value"))?;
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
            Value::Bool(b) => visitor.visit_bool(b),
            Value::Number(Number::Int(i)) => visitor.visit_i64(i),
            Value::Number(Number::Uint(u)) => visitor.visit_u64(u),
            Value::Number(Number::Float(f)) => visitor.visit_f64(f),
            Value::String(s) => visitor.visit_string(s),
            Value::Array(arr) => visitor.visit_seq(ValueSeqDe(arr.into_iter())),
            Value::Object(map) => visitor.visit_map(ValueMapDe { iter: map.into_iter(), val: None }),
        }
    }

    fn deserialize_option<T: Deserialize>(self) -> Result<Option<T>> {
        match self.0 {
            Value::Null => Ok(None),
            other => T::deserialize(ValueDeserializer(other)).map(Some),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, PartialEq)]
    struct Record {
        name: String,
        count: u64,
        tags: Vec<String>,
        note: Option<String>,
    }

    substrate_serde::impl_serde!(Record { name, count } default { tags, note });

    #[test]
    fn streaming_roundtrip_via_substrate_serde() {
        #[derive(Debug, PartialEq, substrate_serde::Serialize, substrate_serde::Deserialize)]
        #[serde(rename_all = "camelCase")]
        struct Derived {
            user_name: String,
            #[serde(default)]
            retries: u32,
            #[serde(skip_serializing_if = "Option::is_none")]
            note: Option<String>,
        }

        let d = Derived { user_name: "luis".into(), retries: 3, note: None };
        let j = serialize_to_string(&d).unwrap();
        assert_eq!(j, r#"{"userName":"luis","retries":3}"#);
        let d2: Derived = deserialize_from_str(r#"{"userName":"luis"}"#).unwrap();
        assert_eq!(d2, Derived { user_name: "luis".into(), retries: 0, note: None });

        let rec = Record {
            name: "trowel\n\"fast\"".into(),
            count: 987_654_321,
            tags: vec!["simd".into(), "zero-dep".into()],
            note: None,
        };
        let s = serialize_to_string(&rec).unwrap();
        let parsed: Record = deserialize_from_str(&s).unwrap();
        assert_eq!(parsed, rec);

        // Missing optional fields default cleanly.
        let minimal: Record = deserialize_from_str(r#"{"name":"x","count":1}"#).unwrap();
        assert_eq!(minimal.tags, Vec::<String>::new());
        assert_eq!(minimal.note, None);
    }
}
