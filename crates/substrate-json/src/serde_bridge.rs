//! Thin compatibility facade (`features = ["compat-serde"]`) forwarding legacy
//! `serde::Serialize` / `serde::Deserialize` types through `substrate-serde::compat`
//! and `substrate-json::stream` (powered by `substrate-simd`).

pub use crate::{Map, Number, Value, serde_json as json};
pub use substrate_serde::{Error, Result};

use crate::stream::{
    ValueDeserializer, deserialize_from_slice, deserialize_from_str, serialize_to_string,
    serialize_to_string_pretty, serialize_to_value, serialize_to_vec,
};
use substrate_serde::compat::serde;
use substrate_serde::compat::{SerdeRef, deserialize_serde};

pub fn to_value<T: serde::Serialize>(value: T) -> Result<Value> {
    serialize_to_value(&SerdeRef(&value))
}

pub fn from_value<T: serde::de::DeserializeOwned>(value: Value) -> Result<T> {
    deserialize_serde(ValueDeserializer(value))
}

pub fn to_string<T: serde::Serialize + ?Sized>(value: &T) -> Result<String> {
    serialize_to_string(&SerdeRef(value))
}

pub fn to_string_pretty<T: serde::Serialize + ?Sized>(value: &T) -> Result<String> {
    serialize_to_string_pretty(&SerdeRef(value))
}

pub fn to_vec<T: serde::Serialize + ?Sized>(value: &T) -> Result<Vec<u8>> {
    serialize_to_vec(&SerdeRef(value))
}

pub fn from_str<T: serde::de::DeserializeOwned>(s: &str) -> Result<T> {
    let v: Value = deserialize_from_str(s)?;
    deserialize_serde(ValueDeserializer(v))
}

pub fn from_slice<T: serde::de::DeserializeOwned>(bytes: &[u8]) -> Result<T> {
    let v: Value = deserialize_from_slice(bytes)?;
    deserialize_serde(ValueDeserializer(v))
}

// Allow `Value` itself to serialize/deserialize in legacy serde structs.
impl serde::Serialize for Value {
    fn serialize<S: serde::ser::Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::{SerializeMap, SerializeSeq};
        match self {
            Value::Null => s.serialize_unit(),
            Value::Bool(b) => s.serialize_bool(*b),
            Value::Number(Number::Int(i)) => s.serialize_i64(*i),
            Value::Number(Number::Uint(u)) => s.serialize_u64(*u),
            Value::Number(Number::Float(f)) => s.serialize_f64(*f),
            Value::String(st) => s.serialize_str(st),
            Value::Array(arr) => {
                let mut seq = s.serialize_seq(Some(arr.len()))?;
                for elem in arr {
                    seq.serialize_element(elem)?;
                }
                seq.end()
            }
            Value::Object(map) => {
                let mut m = s.serialize_map(Some(map.len()))?;
                for (k, v) in map {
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
                f.write_str("any valid JSON value")
            }
            fn visit_bool<E>(self, v: bool) -> std::result::Result<Value, E> { Ok(Value::Bool(v)) }
            fn visit_i64<E>(self, v: i64) -> std::result::Result<Value, E> { Ok(Value::Number(Number::Int(v))) }
            fn visit_u64<E>(self, v: u64) -> std::result::Result<Value, E> { Ok(Value::Number(Number::Uint(v))) }
            fn visit_f64<E>(self, v: f64) -> std::result::Result<Value, E> { Ok(Value::Number(Number::Float(v))) }
            fn visit_str<E: serde::de::Error>(self, v: &str) -> std::result::Result<Value, E> { Ok(Value::String(v.to_owned())) }
            fn visit_string<E>(self, v: String) -> std::result::Result<Value, E> { Ok(Value::String(v)) }
            fn visit_none<E>(self) -> std::result::Result<Value, E> { Ok(Value::Null) }
            fn visit_unit<E>(self) -> std::result::Result<Value, E> { Ok(Value::Null) }
            fn visit_some<D: serde::de::Deserializer<'de>>(self, d: D) -> std::result::Result<Value, D::Error> {
                serde::Deserialize::deserialize(d)
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> std::result::Result<Value, A::Error> {
                let mut out = Vec::new();
                while let Some(elem) = seq.next_element()? {
                    out.push(elem);
                }
                Ok(Value::Array(out))
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> std::result::Result<Value, A::Error> {
                let mut out = Map::new();
                while let Some((k, v)) = map.next_entry()? {
                    out.insert(k, v);
                }
                Ok(Value::Object(out))
            }
        }
        d.deserialize_any(V)
    }
}

#[doc(hidden)]
#[macro_export]
macro_rules! __serde_json_internal {
    (@array [$($elems:expr,)*]) => { vec![$($elems,)*] };
    (@array [$($elems:expr),*]) => { vec![$($elems),*] };
    (@array [$($elems:expr,)*] null $($rest:tt)*) => {
        $crate::__serde_json_internal!(@array [$($elems,)* $crate::Value::Null] $($rest)*)
    };
    (@array [$($elems:expr,)*] true $($rest:tt)*) => {
        $crate::__serde_json_internal!(@array [$($elems,)* $crate::Value::Bool(true)] $($rest)*)
    };
    (@array [$($elems:expr,)*] false $($rest:tt)*) => {
        $crate::__serde_json_internal!(@array [$($elems,)* $crate::Value::Bool(false)] $($rest)*)
    };
    (@array [$($elems:expr,)*] [$($array:tt)*] $($rest:tt)*) => {
        $crate::__serde_json_internal!(@array [$($elems,)* $crate::serde_json!([$($array)*])] $($rest)*)
    };
    (@array [$($elems:expr,)*] {$($map:tt)*} $($rest:tt)*) => {
        $crate::__serde_json_internal!(@array [$($elems,)* $crate::serde_json!({$($map)*})] $($rest)*)
    };
    (@array [$($elems:expr,)*] $next:expr, $($rest:tt)*) => {
        $crate::__serde_json_internal!(@array [$($elems,)* $crate::serde_bridge::to_value(&($next)).unwrap(),] $($rest)*)
    };
    (@array [$($elems:expr,)*] $last:expr) => {
        $crate::__serde_json_internal!(@array [$($elems,)* $crate::serde_bridge::to_value(&($last)).unwrap()])
    };
    (@array [$($elems:expr),*] , $($rest:tt)*) => {
        $crate::__serde_json_internal!(@array [$($elems,)*] $($rest)*)
    };

    (@object $obj:ident () () ()) => {};
    (@object $obj:ident [$($key:tt)+] ($value:expr) , $($rest:tt)*) => {
        let _ = $obj.insert(($($key)+).to_string(), $value);
        $crate::__serde_json_internal!(@object $obj () ($($rest)*) ($($rest)*));
    };
    (@object $obj:ident [$($key:tt)+] ($value:expr)) => {
        let _ = $obj.insert(($($key)+).to_string(), $value);
    };
    (@object $obj:ident ($($key:tt)+) (: null $($rest:tt)*) $copy:tt) => {
        $crate::__serde_json_internal!(@object $obj [$($key)+] ($crate::Value::Null) $($rest)*);
    };
    (@object $obj:ident ($($key:tt)+) (: true $($rest:tt)*) $copy:tt) => {
        $crate::__serde_json_internal!(@object $obj [$($key)+] ($crate::Value::Bool(true)) $($rest)*);
    };
    (@object $obj:ident ($($key:tt)+) (: false $($rest:tt)*) $copy:tt) => {
        $crate::__serde_json_internal!(@object $obj [$($key)+] ($crate::Value::Bool(false)) $($rest)*);
    };
    (@object $obj:ident ($($key:tt)+) (: [$($array:tt)*] $($rest:tt)*) $copy:tt) => {
        $crate::__serde_json_internal!(@object $obj [$($key)+] ($crate::serde_json!([$($array)*])) $($rest)*);
    };
    (@object $obj:ident ($($key:tt)+) (: {$($map:tt)*} $($rest:tt)*) $copy:tt) => {
        $crate::__serde_json_internal!(@object $obj [$($key)+] ($crate::serde_json!({$($map)*})) $($rest)*);
    };
    (@object $obj:ident ($($key:tt)+) (: $value:expr , $($rest:tt)*) $copy:tt) => {
        $crate::__serde_json_internal!(@object $obj [$($key)+] ($crate::serde_bridge::to_value(&($value)).unwrap()) , $($rest)*);
    };
    (@object $obj:ident ($($key:tt)+) (: $value:expr) $copy:tt) => {
        $crate::__serde_json_internal!(@object $obj [$($key)+] ($crate::serde_bridge::to_value(&($value)).unwrap()));
    };
    (@object $obj:ident ($($key:tt)*) ($tt:tt $($rest:tt)*) $copy:tt) => {
        $crate::__serde_json_internal!(@object $obj ($($key)* $tt) ($($rest)*) ($($rest)*));
    };
}

#[macro_export]
macro_rules! serde_json {
    (null) => { $crate::Value::Null };
    (true) => { $crate::Value::Bool(true) };
    (false) => { $crate::Value::Bool(false) };
    ([]) => { $crate::Value::Array(Vec::new()) };
    ([ $($tt:tt)+ ]) => {
        $crate::Value::Array($crate::__serde_json_internal!(@array [] $($tt)+))
    };
    ({}) => { $crate::Value::Object($crate::Map::new()) };
    ({ $($tt:tt)+ }) => {{
        let mut _map = $crate::Map::new();
        $crate::__serde_json_internal!(@object _map () ($($tt)+) ($($tt)+));
        $crate::Value::Object(_map)
    }};
    ($other:expr) => {
        $crate::serde_bridge::to_value(&($other)).unwrap()
    };
}
