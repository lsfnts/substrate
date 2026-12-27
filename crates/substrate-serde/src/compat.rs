//! Optional bridge (`features = ["compat-serde"]`) allowing legacy `serde::Serialize` and
//! `serde::Deserialize` types to run through any `substrate-serde` `Serializer` / `Deserializer`.
//!
//! Default features of `substrate-serde` have zero external dependencies.

pub use ::serde;

use crate::{
    Deserialize as SubDe, Deserializer as SubDeserializer, Error as SubError, MapAccess as SubMapAccess,
    SeqAccess as SubSeqAccess, Serialize as SubSer, SerializeMap as SubSerMap,
    SerializeSeq as SubSerSeq, Serializer as SubSerializer, Visitor as SubVisitor,
};
use ::serde::de::{self, DeserializeSeed, MapAccess, SeqAccess, VariantAccess, Visitor};
use ::serde::ser::{
    self, Serialize, SerializeMap, SerializeSeq, SerializeStruct, SerializeStructVariant,
    SerializeTuple, SerializeTupleStruct, SerializeTupleVariant,
};
use std::collections::BTreeMap;
use std::fmt;

impl ser::Error for SubError {
    fn custom<T: fmt::Display>(msg: T) -> Self {
        SubError(msg.to_string())
    }
}

impl de::Error for SubError {
    fn custom<T: fmt::Display>(msg: T) -> Self {
        SubError(msg.to_string())
    }
}

/// Wrapper that adapts any `serde::Serialize` to `substrate_serde::Serialize`.
pub struct SerdeRef<'a, T: ?Sized>(pub &'a T);

impl<T: Serialize + ?Sized> SubSer for SerdeRef<'_, T> {
    #[inline]
    fn serialize<S: SubSerializer>(&self, serializer: S) -> crate::Result<S::Ok> {
        self.0.serialize(SerdeAdapter(serializer))
    }
}

/// Deserialize any `serde::de::DeserializeOwned` from a `substrate_serde::Deserializer`.
pub fn deserialize_serde<T: de::DeserializeOwned, D: SubDeserializer>(d: D) -> crate::Result<T> {
    let dom = Dom::deserialize(d)?;
    T::deserialize(dom)
}

// ============================================================================
// Direct Streaming `serde::Serializer` -> `substrate_serde::Serializer`
// ============================================================================

struct SerdeAdapter<S>(S);

impl<S: SubSerializer> ser::Serializer for SerdeAdapter<S> {
    type Ok = S::Ok;
    type Error = SubError;
    type SerializeSeq = SeqAdapter<S::Seq>;
    type SerializeTuple = SeqAdapter<S::Seq>;
    type SerializeTupleStruct = SeqAdapter<S::Seq>;
    type SerializeTupleVariant = TupleVariantAdapter<S>;
    type SerializeMap = MapAdapter<S::Map>;
    type SerializeStruct = StructAdapter<S::Map>;
    type SerializeStructVariant = StructVariantAdapter<S>;

    fn serialize_bool(self, v: bool) -> crate::Result<S::Ok> { self.0.serialize_bool(v) }
    fn serialize_i8(self, v: i8) -> crate::Result<S::Ok> { self.0.serialize_i64(v as i64) }
    fn serialize_i16(self, v: i16) -> crate::Result<S::Ok> { self.0.serialize_i64(v as i64) }
    fn serialize_i32(self, v: i32) -> crate::Result<S::Ok> { self.0.serialize_i64(v as i64) }
    fn serialize_i64(self, v: i64) -> crate::Result<S::Ok> { self.0.serialize_i64(v) }
    fn serialize_u8(self, v: u8) -> crate::Result<S::Ok> { self.0.serialize_u64(v as u64) }
    fn serialize_u16(self, v: u16) -> crate::Result<S::Ok> { self.0.serialize_u64(v as u64) }
    fn serialize_u32(self, v: u32) -> crate::Result<S::Ok> { self.0.serialize_u64(v as u64) }
    fn serialize_u64(self, v: u64) -> crate::Result<S::Ok> { self.0.serialize_u64(v) }
    fn serialize_f32(self, v: f32) -> crate::Result<S::Ok> { self.serialize_f64(v as f64) }
    fn serialize_f64(self, v: f64) -> crate::Result<S::Ok> {
        if v.is_finite() { self.0.serialize_f64(v) } else { self.0.serialize_null() }
    }
    fn serialize_char(self, v: char) -> crate::Result<S::Ok> {
        let mut buf = [0u8; 4];
        self.0.serialize_str(v.encode_utf8(&mut buf))
    }
    fn serialize_str(self, v: &str) -> crate::Result<S::Ok> { self.0.serialize_str(v) }
    fn serialize_bytes(self, v: &[u8]) -> crate::Result<S::Ok> {
        let mut seq = self.0.serialize_seq(Some(v.len()))?;
        for &b in v {
            seq.element(&b)?;
        }
        seq.end()
    }
    fn serialize_none(self) -> crate::Result<S::Ok> { self.0.serialize_null() }
    fn serialize_some<T: Serialize + ?Sized>(self, v: &T) -> crate::Result<S::Ok> { v.serialize(self) }
    fn serialize_unit(self) -> crate::Result<S::Ok> { self.0.serialize_null() }
    fn serialize_unit_struct(self, _: &'static str) -> crate::Result<S::Ok> { self.0.serialize_null() }
    fn serialize_unit_variant(self, _: &'static str, _: u32, variant: &'static str) -> crate::Result<S::Ok> {
        self.0.serialize_str(variant)
    }
    fn serialize_newtype_struct<T: Serialize + ?Sized>(self, _: &'static str, v: &T) -> crate::Result<S::Ok> {
        v.serialize(self)
    }
    fn serialize_newtype_variant<T: Serialize + ?Sized>(
        self, _: &'static str, _: u32, variant: &'static str, v: &T,
    ) -> crate::Result<S::Ok> {
        let mut map = self.0.serialize_map(Some(1))?;
        map.entry(variant, &SerdeRef(v))?;
        map.end()
    }
    fn serialize_seq(self, len: Option<usize>) -> crate::Result<Self::SerializeSeq> {
        Ok(SeqAdapter(self.0.serialize_seq(len)?))
    }
    fn serialize_tuple(self, len: usize) -> crate::Result<Self::SerializeTuple> {
        Ok(SeqAdapter(self.0.serialize_seq(Some(len))?))
    }
    fn serialize_tuple_struct(self, _: &'static str, len: usize) -> crate::Result<Self::SerializeTupleStruct> {
        Ok(SeqAdapter(self.0.serialize_seq(Some(len))?))
    }
    fn serialize_tuple_variant(
        self, _: &'static str, _: u32, variant: &'static str, len: usize,
    ) -> crate::Result<Self::SerializeTupleVariant> {
        Ok(TupleVariantAdapter { ser: self.0, variant, items: Vec::with_capacity(len) })
    }
    fn serialize_map(self, len: Option<usize>) -> crate::Result<Self::SerializeMap> {
        Ok(MapAdapter { map: self.0.serialize_map(len)?, next_key: None })
    }
    fn serialize_struct(self, _: &'static str, len: usize) -> crate::Result<Self::SerializeStruct> {
        Ok(StructAdapter(self.0.serialize_map(Some(len))?))
    }
    fn serialize_struct_variant(
        self, _: &'static str, _: u32, variant: &'static str, _: usize,
    ) -> crate::Result<Self::SerializeStructVariant> {
        Ok(StructVariantAdapter { ser: self.0, variant, fields: BTreeMap::new() })
    }
}

struct SeqAdapter<Q>(Q);
impl<Q: SubSerSeq> SerializeSeq for SeqAdapter<Q> {
    type Ok = Q::Ok;
    type Error = SubError;
    fn serialize_element<T: Serialize + ?Sized>(&mut self, v: &T) -> crate::Result<()> {
        self.0.element(&SerdeRef(v))
    }
    fn end(self) -> crate::Result<Q::Ok> { self.0.end() }
}
impl<Q: SubSerSeq> SerializeTuple for SeqAdapter<Q> {
    type Ok = Q::Ok;
    type Error = SubError;
    fn serialize_element<T: Serialize + ?Sized>(&mut self, v: &T) -> crate::Result<()> {
        self.0.element(&SerdeRef(v))
    }
    fn end(self) -> crate::Result<Q::Ok> { self.0.end() }
}
impl<Q: SubSerSeq> SerializeTupleStruct for SeqAdapter<Q> {
    type Ok = Q::Ok;
    type Error = SubError;
    fn serialize_field<T: Serialize + ?Sized>(&mut self, v: &T) -> crate::Result<()> {
        self.0.element(&SerdeRef(v))
    }
    fn end(self) -> crate::Result<Q::Ok> { self.0.end() }
}

struct MapAdapter<M> { map: M, next_key: Option<String> }
impl<M: SubSerMap> SerializeMap for MapAdapter<M> {
    type Ok = M::Ok;
    type Error = SubError;
    fn serialize_key<T: Serialize + ?Sized>(&mut self, key: &T) -> crate::Result<()> {
        let dom = key.serialize(SerdeAdapter(DomSerializer))?;
        match dom {
            Dom::Str(s) => { self.next_key = Some(s); Ok(()) }
            Dom::Int(i) => { self.next_key = Some(i.to_string()); Ok(()) }
            Dom::Uint(u) => { self.next_key = Some(u.to_string()); Ok(()) }
            _ => Err(SubError::custom("map key must be string or integer")),
        }
    }
    fn serialize_value<T: Serialize + ?Sized>(&mut self, v: &T) -> crate::Result<()> {
        let k = self.next_key.take().ok_or_else(|| SubError::custom("serialize_value before serialize_key"))?;
        self.map.entry(&k, &SerdeRef(v))
    }
    fn end(self) -> crate::Result<M::Ok> { self.map.end() }
}

struct StructAdapter<M>(M);
impl<M: SubSerMap> SerializeStruct for StructAdapter<M> {
    type Ok = M::Ok;
    type Error = SubError;
    fn serialize_field<T: Serialize + ?Sized>(&mut self, key: &'static str, v: &T) -> crate::Result<()> {
        self.0.entry(key, &SerdeRef(v))
    }
    fn end(self) -> crate::Result<M::Ok> { self.0.end() }
}

struct TupleVariantAdapter<S> { ser: S, variant: &'static str, items: Vec<Dom> }
impl<S: SubSerializer> SerializeTupleVariant for TupleVariantAdapter<S> {
    type Ok = S::Ok;
    type Error = SubError;
    fn serialize_field<T: Serialize + ?Sized>(&mut self, v: &T) -> crate::Result<()> {
        self.items.push(v.serialize(SerdeAdapter(DomSerializer))?);
        Ok(())
    }
    fn end(self) -> crate::Result<S::Ok> {
        let mut map = self.ser.serialize_map(Some(1))?;
        map.entry(self.variant, &Dom::Seq(self.items))?;
        map.end()
    }
}

struct StructVariantAdapter<S> { ser: S, variant: &'static str, fields: BTreeMap<String, Dom> }
impl<S: SubSerializer> SerializeStructVariant for StructVariantAdapter<S> {
    type Ok = S::Ok;
    type Error = SubError;
    fn serialize_field<T: Serialize + ?Sized>(&mut self, key: &'static str, v: &T) -> crate::Result<()> {
        self.fields.insert(key.to_owned(), v.serialize(SerdeAdapter(DomSerializer))?);
        Ok(())
    }
    fn end(self) -> crate::Result<S::Ok> {
        let mut map = self.ser.serialize_map(Some(1))?;
        map.entry(self.variant, &Dom::Map(self.fields))?;
        map.end()
    }
}

// ============================================================================
// Lightweight Internal DOM for `serde::Deserialize` + Tagged Variants
// ============================================================================

#[derive(Debug, Clone)]
enum Dom {
    Null,
    Bool(bool),
    Int(i64),
    Uint(u64),
    Float(f64),
    Str(String),
    Seq(Vec<Dom>),
    Map(BTreeMap<String, Dom>),
}

impl SubSer for Dom {
    fn serialize<S: SubSerializer>(&self, s: S) -> crate::Result<S::Ok> {
        match self {
            Dom::Null => s.serialize_null(),
            Dom::Bool(b) => s.serialize_bool(*b),
            Dom::Int(i) => s.serialize_i64(*i),
            Dom::Uint(u) => s.serialize_u64(*u),
            Dom::Float(f) => s.serialize_f64(*f),
            Dom::Str(st) => s.serialize_str(st),
            Dom::Seq(arr) => {
                let mut seq = s.serialize_seq(Some(arr.len()))?;
                for e in arr { seq.element(e)?; }
                seq.end()
            }
            Dom::Map(m) => {
                let mut map = s.serialize_map(Some(m.len()))?;
                for (k, v) in m { map.entry(k, v)?; }
                map.end()
            }
        }
    }
}

impl SubDe for Dom {
    fn deserialize<D: SubDeserializer>(d: D) -> crate::Result<Self> {
        struct V;
        impl SubVisitor for V {
            type Value = Dom;
            fn expecting(&self) -> &'static str { "any value" }
            fn visit_null(self) -> crate::Result<Dom> { Ok(Dom::Null) }
            fn visit_bool(self, v: bool) -> crate::Result<Dom> { Ok(Dom::Bool(v)) }
            fn visit_i64(self, v: i64) -> crate::Result<Dom> { Ok(Dom::Int(v)) }
            fn visit_u64(self, v: u64) -> crate::Result<Dom> { Ok(Dom::Uint(v)) }
            fn visit_f64(self, v: f64) -> crate::Result<Dom> { Ok(Dom::Float(v)) }
            fn visit_string(self, v: String) -> crate::Result<Dom> { Ok(Dom::Str(v)) }
            fn visit_seq<A: SubSeqAccess>(self, mut seq: A) -> crate::Result<Dom> {
                let mut out = Vec::new();
                while let Some(v) = seq.next_element()? { out.push(v); }
                Ok(Dom::Seq(out))
            }
            fn visit_map<A: SubMapAccess>(self, mut map: A) -> crate::Result<Dom> {
                let mut out = BTreeMap::new();
                while let Some(k) = map.next_key()? { out.insert(k, map.next_value()?); }
                Ok(Dom::Map(out))
            }
        }
        d.deserialize_any(V)
    }
}

struct DomSerializer;
struct DomSeq(Vec<Dom>);
struct DomMap(BTreeMap<String, Dom>);
impl SubSerSeq for DomSeq {
    type Ok = Dom;
    fn element<T: SubSer + ?Sized>(&mut self, v: &T) -> crate::Result<()> {
        self.0.push(v.serialize(DomSerializer)?);
        Ok(())
    }
    fn end(self) -> crate::Result<Dom> { Ok(Dom::Seq(self.0)) }
}
impl SubSerMap for DomMap {
    type Ok = Dom;
    fn entry<V: SubSer + ?Sized>(&mut self, k: &str, v: &V) -> crate::Result<()> {
        self.0.insert(k.to_owned(), v.serialize(DomSerializer)?);
        Ok(())
    }
    fn end(self) -> crate::Result<Dom> { Ok(Dom::Map(self.0)) }
}
impl SubSerializer for DomSerializer {
    type Ok = Dom;
    type Seq = DomSeq;
    type Map = DomMap;
    fn serialize_null(self) -> crate::Result<Dom> { Ok(Dom::Null) }
    fn serialize_bool(self, v: bool) -> crate::Result<Dom> { Ok(Dom::Bool(v)) }
    fn serialize_i64(self, v: i64) -> crate::Result<Dom> { Ok(Dom::Int(v)) }
    fn serialize_u64(self, v: u64) -> crate::Result<Dom> { Ok(Dom::Uint(v)) }
    fn serialize_f64(self, v: f64) -> crate::Result<Dom> { Ok(Dom::Float(v)) }
    fn serialize_str(self, v: &str) -> crate::Result<Dom> { Ok(Dom::Str(v.to_owned())) }
    fn serialize_seq(self, len: Option<usize>) -> crate::Result<DomSeq> { Ok(DomSeq(Vec::with_capacity(len.unwrap_or(0)))) }
    fn serialize_map(self, _: Option<usize>) -> crate::Result<DomMap> { Ok(DomMap(BTreeMap::new())) }
}

impl<'de> de::Deserializer<'de> for Dom {
    type Error = SubError;
    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> crate::Result<V::Value> {
        match self {
            Dom::Null => visitor.visit_unit(),
            Dom::Bool(b) => visitor.visit_bool(b),
            Dom::Int(i) => visitor.visit_i64(i),
            Dom::Uint(u) => visitor.visit_u64(u),
            Dom::Float(f) => visitor.visit_f64(f),
            Dom::Str(s) => visitor.visit_string(s),
            Dom::Seq(arr) => visitor.visit_seq(DomSeqDe(arr.into_iter())),
            Dom::Map(m) => visitor.visit_map(DomMapDe { iter: m.into_iter(), val: None }),
        }
    }
    fn deserialize_option<V: Visitor<'de>>(self, visitor: V) -> crate::Result<V::Value> {
        match self {
            Dom::Null => visitor.visit_none(),
            other => visitor.visit_some(other),
        }
    }
    fn deserialize_newtype_struct<V: Visitor<'de>>(self, _: &'static str, visitor: V) -> crate::Result<V::Value> {
        visitor.visit_newtype_struct(self)
    }
    fn deserialize_enum<V: Visitor<'de>>(self, _: &'static str, _: &'static [&'static str], visitor: V) -> crate::Result<V::Value> {
        match self {
            Dom::Str(s) => visitor.visit_enum(DomEnumDe { variant: s, val: None }),
            Dom::Map(mut m) if m.len() == 1 => {
                let (k, v) = m.pop_first().unwrap();
                visitor.visit_enum(DomEnumDe { variant: k, val: Some(v) })
            }
            other => Err(SubError::custom(format!("expected enum, got {other:?}"))),
        }
    }
    fn deserialize_ignored_any<V: Visitor<'de>>(self, visitor: V) -> crate::Result<V::Value> {
        visitor.visit_unit()
    }
    ::serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
        bytes byte_buf unit unit_struct seq tuple tuple_struct map struct identifier
    }
}

struct DomSeqDe(std::vec::IntoIter<Dom>);
impl<'de> SeqAccess<'de> for DomSeqDe {
    type Error = SubError;
    fn next_element_seed<T: DeserializeSeed<'de>>(&mut self, seed: T) -> crate::Result<Option<T::Value>> {
        match self.0.next() {
            Some(v) => seed.deserialize(v).map(Some),
            None => Ok(None),
        }
    }
}

struct DomMapDe { iter: std::collections::btree_map::IntoIter<String, Dom>, val: Option<Dom> }
impl<'de> MapAccess<'de> for DomMapDe {
    type Error = SubError;
    fn next_key_seed<K: DeserializeSeed<'de>>(&mut self, seed: K) -> crate::Result<Option<K::Value>> {
        match self.iter.next() {
            Some((k, v)) => { self.val = Some(v); seed.deserialize(Dom::Str(k)).map(Some) }
            None => Ok(None),
        }
    }
    fn next_value_seed<V: DeserializeSeed<'de>>(&mut self, seed: V) -> crate::Result<V::Value> {
        seed.deserialize(self.val.take().ok_or_else(|| SubError::custom("missing map value"))?)
    }
}

struct DomEnumDe { variant: String, val: Option<Dom> }
impl<'de> de::EnumAccess<'de> for DomEnumDe {
    type Error = SubError;
    type Variant = DomVariantDe;
    fn variant_seed<V: DeserializeSeed<'de>>(self, seed: V) -> crate::Result<(V::Value, DomVariantDe)> {
        Ok((seed.deserialize(Dom::Str(self.variant))?, DomVariantDe(self.val)))
    }
}
struct DomVariantDe(Option<Dom>);
impl<'de> VariantAccess<'de> for DomVariantDe {
    type Error = SubError;
    fn unit_variant(self) -> crate::Result<()> {
        match self.0 {
            None | Some(Dom::Null) => Ok(()),
            Some(other) => Err(SubError::custom(format!("expected unit variant, got {other:?}"))),
        }
    }
    fn newtype_variant_seed<T: DeserializeSeed<'de>>(self, seed: T) -> crate::Result<T::Value> {
        seed.deserialize(self.0.ok_or_else(|| SubError::custom("missing newtype variant"))?)
    }
    fn tuple_variant<V: Visitor<'de>>(self, _: usize, visitor: V) -> crate::Result<V::Value> {
        de::Deserializer::deserialize_seq(self.0.ok_or_else(|| SubError::custom("missing tuple variant"))?, visitor)
    }
    fn struct_variant<V: Visitor<'de>>(self, _: &'static [&'static str], visitor: V) -> crate::Result<V::Value> {
        de::Deserializer::deserialize_map(self.0.ok_or_else(|| SubError::custom("missing struct variant"))?, visitor)
    }
}
