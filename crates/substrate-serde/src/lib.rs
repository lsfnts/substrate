//! Zero-dependency serialization and deserialization framework optimized with `substrate-simd`.
//!
//! Replaces `serde` + `serde_derive` (zero proc-macros by default) with:
//! - Format-agnostic streaming `Serialize` / `Deserialize` / `Serializer` / `Deserializer` traits
//! - SIMD-accelerated string escaping, whitespace skipping, two-digit LUT integer formatting,
//!   and SWAR 8-digit integer parsing in [`simd`]
//! - Zero-proc-macro declarative macros: [`impl_serialize!`], [`impl_deserialize!`], [`impl_serde!`]

pub mod simd;

#[cfg(feature = "derive")]
pub use substrate_serde_derive::{Deserialize, Serialize};

#[cfg(feature = "compat-serde")]
pub mod compat;

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::fmt;
use std::hash::{BuildHasher, Hash};
use std::path::{Path, PathBuf};

// ============================================================================
// Error
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(pub String);

impl Error {
    #[inline]
    pub fn custom(msg: impl fmt::Display) -> Self {
        Self(msg.to_string())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

impl From<String> for Error {
    fn from(s: String) -> Self {
        Self(s)
    }
}

impl From<&str> for Error {
    fn from(s: &str) -> Self {
        Self(s.to_owned())
    }
}

pub type Result<T> = std::result::Result<T, Error>;

// ============================================================================
// Core Serialization Traits
// ============================================================================

pub trait Serialize {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok>;
}

pub trait Serializer: Sized {
    type Ok;
    type Seq: SerializeSeq<Ok = Self::Ok>;
    type Map: SerializeMap<Ok = Self::Ok>;

    fn serialize_null(self) -> Result<Self::Ok>;
    fn serialize_bool(self, v: bool) -> Result<Self::Ok>;
    fn serialize_i64(self, v: i64) -> Result<Self::Ok>;
    fn serialize_u64(self, v: u64) -> Result<Self::Ok>;
    fn serialize_f64(self, v: f64) -> Result<Self::Ok>;
    fn serialize_str(self, v: &str) -> Result<Self::Ok>;
    fn serialize_seq(self, len: Option<usize>) -> Result<Self::Seq>;
    fn serialize_map(self, len: Option<usize>) -> Result<Self::Map>;
}

pub trait SerializeSeq {
    type Ok;
    fn element<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<()>;
    fn end(self) -> Result<Self::Ok>;
}

pub trait SerializeMap {
    type Ok;
    fn entry<V: Serialize + ?Sized>(&mut self, key: &str, value: &V) -> Result<()>;
    fn end(self) -> Result<Self::Ok>;
}

// ============================================================================
// Core Deserialization Traits
// ============================================================================

pub trait Deserialize: Sized {
    fn deserialize<D: Deserializer>(deserializer: D) -> Result<Self>;
}

pub trait Deserializer: Sized {
    type Seq: SeqAccess;
    type Map: MapAccess;

    fn deserialize_any<V: Visitor>(self, visitor: V) -> Result<V::Value>;
    fn deserialize_option<T: Deserialize>(self) -> Result<Option<T>>;
}

pub trait SeqAccess {
    fn next_element<T: Deserialize>(&mut self) -> Result<Option<T>>;
}

pub trait MapAccess {
    fn next_key(&mut self) -> Result<Option<String>>;
    fn next_value<T: Deserialize>(&mut self) -> Result<T>;
    fn skip_value(&mut self) -> Result<()>;
}

pub trait Visitor: Sized {
    type Value;

    fn expecting(&self) -> &'static str;

    fn visit_null(self) -> Result<Self::Value> {
        Err(Error::custom(format!("expected {}, got null", self.expecting())))
    }
    fn visit_bool(self, _v: bool) -> Result<Self::Value> {
        Err(Error::custom(format!("expected {}, got bool", self.expecting())))
    }
    fn visit_i64(self, _v: i64) -> Result<Self::Value> {
        Err(Error::custom(format!("expected {}, got integer", self.expecting())))
    }
    fn visit_u64(self, v: u64) -> Result<Self::Value> {
        if let Ok(i) = i64::try_from(v) {
            self.visit_i64(i)
        } else {
            Err(Error::custom(format!("expected {}, got u64 {v}", self.expecting())))
        }
    }
    fn visit_f64(self, _v: f64) -> Result<Self::Value> {
        Err(Error::custom(format!("expected {}, got float", self.expecting())))
    }
    fn visit_str(self, v: &str) -> Result<Self::Value> {
        self.visit_string(v.to_owned())
    }
    fn visit_string(self, _v: String) -> Result<Self::Value> {
        Err(Error::custom(format!("expected {}, got string", self.expecting())))
    }
    fn visit_seq<A: SeqAccess>(self, _seq: A) -> Result<Self::Value> {
        Err(Error::custom(format!("expected {}, got sequence", self.expecting())))
    }
    fn visit_map<A: MapAccess>(self, _map: A) -> Result<Self::Value> {
        Err(Error::custom(format!("expected {}, got map", self.expecting())))
    }
}

// ============================================================================
// Standard Library Serialize Implementations
// ============================================================================

impl Serialize for () {
    #[inline]
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok> {
        s.serialize_null()
    }
}
impl Serialize for bool {
    #[inline]
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok> {
        s.serialize_bool(*self)
    }
}
impl Serialize for i8 {
    #[inline]
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok> {
        s.serialize_i64(*self as i64)
    }
}
impl Serialize for i16 {
    #[inline]
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok> {
        s.serialize_i64(*self as i64)
    }
}
impl Serialize for i32 {
    #[inline]
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok> {
        s.serialize_i64(*self as i64)
    }
}
impl Serialize for i64 {
    #[inline]
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok> {
        s.serialize_i64(*self)
    }
}
impl Serialize for isize {
    #[inline]
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok> {
        s.serialize_i64(*self as i64)
    }
}
impl Serialize for u8 {
    #[inline]
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok> {
        s.serialize_u64(*self as u64)
    }
}
impl Serialize for u16 {
    #[inline]
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok> {
        s.serialize_u64(*self as u64)
    }
}
impl Serialize for u32 {
    #[inline]
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok> {
        s.serialize_u64(*self as u64)
    }
}
impl Serialize for u64 {
    #[inline]
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok> {
        s.serialize_u64(*self)
    }
}
impl Serialize for usize {
    #[inline]
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok> {
        s.serialize_u64(*self as u64)
    }
}
impl Serialize for f32 {
    #[inline]
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok> {
        s.serialize_f64(*self as f64)
    }
}
impl Serialize for f64 {
    #[inline]
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok> {
        s.serialize_f64(*self)
    }
}
impl Serialize for char {
    #[inline]
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok> {
        let mut buf = [0u8; 4];
        s.serialize_str(self.encode_utf8(&mut buf))
    }
}
impl Serialize for str {
    #[inline]
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok> {
        s.serialize_str(self)
    }
}
impl Serialize for String {
    #[inline]
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok> {
        s.serialize_str(self)
    }
}
impl Serialize for Path {
    #[inline]
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok> {
        s.serialize_str(&self.to_string_lossy())
    }
}
impl Serialize for PathBuf {
    #[inline]
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok> {
        s.serialize_str(&self.to_string_lossy())
    }
}
impl<T: Serialize + ?Sized> Serialize for &T {
    #[inline]
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok> {
        (**self).serialize(s)
    }
}
impl<T: Serialize + ?Sized> Serialize for Box<T> {
    #[inline]
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok> {
        (**self).serialize(s)
    }
}
impl<T: ToOwned + Serialize + ?Sized> Serialize for Cow<'_, T> {
    #[inline]
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok> {
        self.as_ref().serialize(s)
    }
}
impl<T: Serialize> Serialize for Option<T> {
    #[inline]
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok> {
        match self {
            Some(v) => v.serialize(s),
            None => s.serialize_null(),
        }
    }
}
impl<T: Serialize> Serialize for [T] {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok> {
        let mut seq = s.serialize_seq(Some(self.len()))?;
        for item in self {
            seq.element(item)?;
        }
        seq.end()
    }
}
impl<T: Serialize, const N: usize> Serialize for [T; N] {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok> {
        self.as_slice().serialize(s)
    }
}
impl<T: Serialize> Serialize for Vec<T> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok> {
        self.as_slice().serialize(s)
    }
}
impl<T: Serialize> Serialize for VecDeque<T> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok> {
        let mut seq = s.serialize_seq(Some(self.len()))?;
        for item in self {
            seq.element(item)?;
        }
        seq.end()
    }
}
impl<T: Serialize> Serialize for BTreeSet<T> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok> {
        let mut seq = s.serialize_seq(Some(self.len()))?;
        for item in self {
            seq.element(item)?;
        }
        seq.end()
    }
}
impl<T: Serialize, H> Serialize for HashSet<T, H> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok> {
        let mut seq = s.serialize_seq(Some(self.len()))?;
        for item in self {
            seq.element(item)?;
        }
        seq.end()
    }
}
impl<V: Serialize> Serialize for BTreeMap<String, V> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok> {
        let mut map = s.serialize_map(Some(self.len()))?;
        for (k, v) in self {
            map.entry(k, v)?;
        }
        map.end()
    }
}
impl<V: Serialize, H> Serialize for HashMap<String, V, H> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok> {
        let mut map = s.serialize_map(Some(self.len()))?;
        for (k, v) in self {
            map.entry(k, v)?;
        }
        map.end()
    }
}
impl<A: Serialize, B: Serialize> Serialize for (A, B) {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok> {
        let mut seq = s.serialize_seq(Some(2))?;
        seq.element(&self.0)?;
        seq.element(&self.1)?;
        seq.end()
    }
}

// ============================================================================
// Standard Library Deserialize Implementations
// ============================================================================

impl Deserialize for () {
    fn deserialize<D: Deserializer>(d: D) -> Result<Self> {
        struct V;
        impl Visitor for V {
            type Value = ();
            fn expecting(&self) -> &'static str { "unit/null" }
            fn visit_null(self) -> Result<()> { Ok(()) }
        }
        d.deserialize_any(V)
    }
}

impl Deserialize for bool {
    fn deserialize<D: Deserializer>(d: D) -> Result<Self> {
        struct V;
        impl Visitor for V {
            type Value = bool;
            fn expecting(&self) -> &'static str { "bool" }
            fn visit_bool(self, v: bool) -> Result<bool> { Ok(v) }
        }
        d.deserialize_any(V)
    }
}

impl Deserialize for i64 {
    fn deserialize<D: Deserializer>(d: D) -> Result<Self> {
        struct V;
        impl Visitor for V {
            type Value = i64;
            fn expecting(&self) -> &'static str { "i64" }
            fn visit_i64(self, v: i64) -> Result<i64> { Ok(v) }
        }
        d.deserialize_any(V)
    }
}

impl Deserialize for u64 {
    fn deserialize<D: Deserializer>(d: D) -> Result<Self> {
        struct V;
        impl Visitor for V {
            type Value = u64;
            fn expecting(&self) -> &'static str { "u64" }
            fn visit_u64(self, v: u64) -> Result<u64> { Ok(v) }
            fn visit_i64(self, v: i64) -> Result<u64> {
                u64::try_from(v).map_err(|_| Error::custom(format!("negative integer {v} for u64")))
            }
        }
        d.deserialize_any(V)
    }
}

macro_rules! impl_de_int {
    ($($ty:ty => $base:ty),* $(,)?) => {
        $(
            impl Deserialize for $ty {
                fn deserialize<D: Deserializer>(d: D) -> Result<Self> {
                    let v = <$base>::deserialize(d)?;
                    <$ty>::try_from(v).map_err(|_| Error::custom(format!("integer {v} out of range for {}", stringify!($ty))))
                }
            }
        )*
    };
}
impl_de_int!(i8 => i64, i16 => i64, i32 => i64, isize => i64, u8 => u64, u16 => u64, u32 => u64, usize => u64);

impl Deserialize for f64 {
    fn deserialize<D: Deserializer>(d: D) -> Result<Self> {
        struct V;
        impl Visitor for V {
            type Value = f64;
            fn expecting(&self) -> &'static str { "f64" }
            fn visit_f64(self, v: f64) -> Result<f64> { Ok(v) }
            fn visit_i64(self, v: i64) -> Result<f64> { Ok(v as f64) }
            fn visit_u64(self, v: u64) -> Result<f64> { Ok(v as f64) }
        }
        d.deserialize_any(V)
    }
}

impl Deserialize for f32 {
    fn deserialize<D: Deserializer>(d: D) -> Result<Self> {
        Ok(f64::deserialize(d)? as f32)
    }
}

impl Deserialize for String {
    fn deserialize<D: Deserializer>(d: D) -> Result<Self> {
        struct V;
        impl Visitor for V {
            type Value = String;
            fn expecting(&self) -> &'static str { "string" }
            fn visit_string(self, v: String) -> Result<String> { Ok(v) }
        }
        d.deserialize_any(V)
    }
}

impl Deserialize for PathBuf {
    fn deserialize<D: Deserializer>(d: D) -> Result<Self> {
        Ok(PathBuf::from(String::deserialize(d)?))
    }
}

impl<T: Deserialize> Deserialize for Option<T> {
    fn deserialize<D: Deserializer>(d: D) -> Result<Self> {
        d.deserialize_option()
    }
}

impl<T: Deserialize, const N: usize> Deserialize for [T; N] {
    fn deserialize<D: Deserializer>(d: D) -> Result<Self> {
        let v = Vec::<T>::deserialize(d)?;
        let len = v.len();
        v.try_into()
            .map_err(|_| Error::custom(format!("expected array of length {N}, got {len}")))
    }
}

impl<T: Deserialize> Deserialize for Vec<T> {
    fn deserialize<D: Deserializer>(d: D) -> Result<Self> {
        struct V<T>(std::marker::PhantomData<T>);
        impl<T: Deserialize> Visitor for V<T> {
            type Value = Vec<T>;
            fn expecting(&self) -> &'static str { "sequence" }
            fn visit_seq<A: SeqAccess>(self, mut seq: A) -> Result<Vec<T>> {
                let mut out = Vec::new();
                while let Some(v) = seq.next_element()? {
                    out.push(v);
                }
                Ok(out)
            }
        }
        d.deserialize_any(V(std::marker::PhantomData))
    }
}

impl<T: Deserialize> Deserialize for VecDeque<T> {
    fn deserialize<D: Deserializer>(d: D) -> Result<Self> {
        Ok(Vec::<T>::deserialize(d)?.into())
    }
}

impl<T: Deserialize + Ord> Deserialize for BTreeSet<T> {
    fn deserialize<D: Deserializer>(d: D) -> Result<Self> {
        Ok(Vec::<T>::deserialize(d)?.into_iter().collect())
    }
}

impl<T: Deserialize + Eq + Hash, H: BuildHasher + Default> Deserialize for HashSet<T, H> {
    fn deserialize<D: Deserializer>(d: D) -> Result<Self> {
        Ok(Vec::<T>::deserialize(d)?.into_iter().collect())
    }
}

impl<V: Deserialize> Deserialize for BTreeMap<String, V> {
    fn deserialize<D: Deserializer>(d: D) -> Result<Self> {
        struct Vis<V>(std::marker::PhantomData<V>);
        impl<V: Deserialize> Visitor for Vis<V> {
            type Value = BTreeMap<String, V>;
            fn expecting(&self) -> &'static str { "map" }
            fn visit_map<A: MapAccess>(self, mut map: A) -> Result<BTreeMap<String, V>> {
                let mut out = BTreeMap::new();
                while let Some(k) = map.next_key()? {
                    out.insert(k, map.next_value()?);
                }
                Ok(out)
            }
        }
        d.deserialize_any(Vis(std::marker::PhantomData))
    }
}

impl<V: Deserialize, H: BuildHasher + Default> Deserialize for HashMap<String, V, H> {
    fn deserialize<D: Deserializer>(d: D) -> Result<Self> {
        struct Vis<V, H>(std::marker::PhantomData<(V, H)>);
        impl<V: Deserialize, H: BuildHasher + Default> Visitor for Vis<V, H> {
            type Value = HashMap<String, V, H>;
            fn expecting(&self) -> &'static str { "map" }
            fn visit_map<A: MapAccess>(self, mut map: A) -> Result<HashMap<String, V, H>> {
                let mut out = HashMap::default();
                while let Some(k) = map.next_key()? {
                    out.insert(k, map.next_value()?);
                }
                Ok(out)
            }
        }
        d.deserialize_any(Vis(std::marker::PhantomData))
    }
}

// ============================================================================
// Zero-Proc-Macro Declarative Derive Macros
// ============================================================================

/// Generates `substrate_serde::Serialize` for a struct. Every field listed is serialized.
#[macro_export]
macro_rules! impl_serialize {
    ($name:ident { $($field:ident),* $(,)? }) => {
        impl $crate::Serialize for $name {
            fn serialize<S: $crate::Serializer>(&self, serializer: S) -> $crate::Result<S::Ok> {
                use $crate::SerializeMap as _;
                let Self { $($field),* } = self;
                let mut map = serializer.serialize_map(::core::option::Option::None)?;
                $(map.entry(stringify!($field), $field)?;)*
                map.end()
            }
        }
    };
}

/// Generates `substrate_serde::Deserialize` for a struct.
/// Fields in `default { ... }` fall back to `Default::default()` when missing.
#[macro_export]
macro_rules! impl_deserialize {
    ($name:ident { $($field:ident),* $(,)? } $(default { $($opt:ident),* $(,)? })?) => {
        impl $crate::Deserialize for $name {
            fn deserialize<D: $crate::Deserializer>(deserializer: D) -> $crate::Result<Self> {
                struct _Visitor;
                impl $crate::Visitor for _Visitor {
                    type Value = $name;
                    fn expecting(&self) -> &'static str { stringify!($name) }
                    fn visit_map<A: $crate::MapAccess>(self, mut map: A) -> $crate::Result<$name> {
                        $(let mut $field = ::core::option::Option::None;)*
                        $($(let mut $opt = ::core::option::Option::None;)*)?
                        while let ::core::option::Option::Some(k) = map.next_key()? {
                            match k.as_str() {
                                $(stringify!($field) => { $field = ::core::option::Option::Some(map.next_value()?); })*
                                $($(stringify!($opt) => { $opt = ::core::option::Option::Some(map.next_value()?); })*)?
                                _ => map.skip_value()?,
                            }
                        }
                        ::core::result::Result::Ok($name {
                            $($field: $field.ok_or_else(|| $crate::Error::custom(concat!("missing required field '", stringify!($field), "'")))?,)*
                            $($($opt: $opt.unwrap_or_default(),)*)?
                        })
                    }
                }
                deserializer.deserialize_any(_Visitor)
            }
        }
    };
}

/// Generates both `Serialize` and `Deserialize` for a struct.
#[macro_export]
macro_rules! impl_serde {
    ($name:ident { $($field:ident),* $(,)? }) => {
        $crate::impl_serialize!($name { $($field),* });
        $crate::impl_deserialize!($name { $($field),* });
    };
    ($name:ident { $($field:ident),* $(,)? } default { $($opt:ident),* $(,)? }) => {
        $crate::impl_serialize!($name { $($field,)* $($opt),* });
        $crate::impl_deserialize!($name { $($field),* } default { $($opt),* });
    };
}
