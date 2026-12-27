//! Thin compatibility facade (`features = ["compat-serde"]`) forwarding legacy
//! `serde::Serialize` / `serde::Deserialize` types through `substrate-serde::compat`
//! and `substrate-toml`.

pub use crate::{Table, Value};
pub use substrate_serde::{Error, Result};

use crate::{ValueDeserializer, parse_table, to_string_pretty as toml_to_string_pretty};
use substrate_serde::compat::serde;
use substrate_serde::compat::{SerdeRef, deserialize_serde};

pub fn from_str<T: serde::de::DeserializeOwned>(s: &str) -> Result<T> {
    let tbl = parse_table(s)?;
    deserialize_serde(ValueDeserializer(Value::Table(tbl)))
}

pub fn to_string_pretty<T: serde::Serialize + ?Sized>(value: &T) -> Result<String> {
    toml_to_string_pretty(&SerdeRef(value))
}

pub fn to_string<T: serde::Serialize + ?Sized>(value: &T) -> Result<String> {
    to_string_pretty(value)
}

impl serde::Serialize for Value {
    fn serialize<S: serde::ser::Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::{SerializeMap, SerializeSeq};
        match self {
            Value::Null => s.serialize_unit(),
            Value::String(st) => s.serialize_str(st),
            Value::Integer(i) => s.serialize_i64(*i),
            Value::Float(f) => s.serialize_f64(*f),
            Value::Boolean(b) => s.serialize_bool(*b),
            Value::Array(arr) => {
                let mut seq = s.serialize_seq(Some(arr.len()))?;
                for e in arr {
                    seq.serialize_element(e)?;
                }
                seq.end()
            }
            Value::Table(tbl) => {
                let mut m = s.serialize_map(Some(tbl.len()))?;
                for (k, v) in tbl {
                    m.serialize_entry(k, v)?;
                }
                m.end()
            }
        }
    }
}

impl<'de> serde::Deserialize<'de> for Value {
    fn deserialize<D: serde::de::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        use serde::de::{MapAccess, SeqAccess, Visitor};
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Value;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("any TOML value")
            }
            fn visit_bool<E>(self, v: bool) -> std::result::Result<Value, E> { Ok(Value::Boolean(v)) }
            fn visit_i64<E>(self, v: i64) -> std::result::Result<Value, E> { Ok(Value::Integer(v)) }
            fn visit_u64<E: serde::de::Error>(self, v: u64) -> std::result::Result<Value, E> {
                i64::try_from(v).map(Value::Integer).map_err(serde::de::Error::custom)
            }
            fn visit_f64<E>(self, v: f64) -> std::result::Result<Value, E> { Ok(Value::Float(v)) }
            fn visit_str<E: serde::de::Error>(self, v: &str) -> std::result::Result<Value, E> { Ok(Value::String(v.to_owned())) }
            fn visit_string<E>(self, v: String) -> std::result::Result<Value, E> { Ok(Value::String(v)) }
            fn visit_none<E>(self) -> std::result::Result<Value, E> { Ok(Value::Null) }
            fn visit_unit<E>(self) -> std::result::Result<Value, E> { Ok(Value::Null) }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> std::result::Result<Value, A::Error> {
                let mut out = Vec::new();
                while let Some(e) = seq.next_element()? {
                    out.push(e);
                }
                Ok(Value::Array(out))
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> std::result::Result<Value, A::Error> {
                let mut out = Table::new();
                while let Some((k, v)) = map.next_entry()? {
                    out.insert(k, v);
                }
                Ok(Value::Table(out))
            }
        }
        d.deserialize_any(V)
    }
}
