//! Zero-dependency pure `proc_macro` derive for `substrate-serde`.
//!
//! No `syn`, no `quote`, no `proc-macro2`, no `unicode-ident`.

extern crate proc_macro;

use proc_macro::{Delimiter, Group, TokenStream, TokenTree};
use std::fmt::Write;

#[proc_macro_derive(Serialize, attributes(serde))]
pub fn derive_serialize(input: TokenStream) -> TokenStream {
    match parse_item(input).and_then(|item| gen_serialize(&item)) {
        Ok(code) => code.parse().unwrap_or_else(|e| compile_err(&format!("codegen parse error: {e}\n{code}"))),
        Err(msg) => compile_err(&msg),
    }
}

#[proc_macro_derive(Deserialize, attributes(serde))]
pub fn derive_deserialize(input: TokenStream) -> TokenStream {
    match parse_item(input).and_then(|item| gen_deserialize(&item)) {
        Ok(code) => code.parse().unwrap_or_else(|e| compile_err(&format!("codegen parse error: {e}\n{code}"))),
        Err(msg) => compile_err(&msg),
    }
}

fn compile_err(msg: &str) -> TokenStream {
    let escaped = msg.replace('\\', "\\\\").replace('"', "\\\"");
    format!("compile_error!(\"{escaped}\");").parse().unwrap()
}

// ============================================================================
// AST
// ============================================================================

#[derive(Default)]
struct ContainerAttrs {
    default_all: bool,
    deny_unknown_fields: bool,
    rename_all: Option<String>,
    tag: Option<String>,
}

#[derive(Default)]
struct FieldAttrs {
    default: bool,
    default_fn: Option<String>,
    skip_serializing_if: Option<String>,
    rename: Option<String>,
    with: Option<String>,
}

struct Field {
    name: Option<String>,
    ty: String,
    attrs: FieldAttrs,
}

enum VariantKind {
    Unit,
    Tuple(Vec<Field>),
    Struct(Vec<Field>),
}

struct Variant {
    name: String,
    attrs: FieldAttrs,
    kind: VariantKind,
}

enum ItemKind {
    StructNamed(Vec<Field>),
    StructTuple(Vec<Field>),
    StructUnit,
    Enum(Vec<Variant>),
}

struct Item {
    name: String,
    impl_generics: String,
    ty_generics: String,
    where_clause: String,
    attrs: ContainerAttrs,
    kind: ItemKind,
}

// ============================================================================
// TokenStream Parser
// ============================================================================

struct Cursor {
    tokens: Vec<TokenTree>,
    pos: usize,
}

impl Cursor {
    fn new(ts: TokenStream) -> Self {
        Self { tokens: ts.into_iter().collect(), pos: 0 }
    }
    fn peek(&self) -> Option<&TokenTree> {
        self.tokens.get(self.pos)
    }
    fn next(&mut self) -> Option<TokenTree> {
        if self.pos < self.tokens.len() {
            let t = self.tokens[self.pos].clone();
            self.pos += 1;
            Some(t)
        } else {
            None
        }
    }
    fn is_punct(&self, ch: char) -> bool {
        matches!(self.peek(), Some(TokenTree::Punct(p)) if p.as_char() == ch)
    }
    fn is_ident(&self, s: &str) -> bool {
        matches!(self.peek(), Some(TokenTree::Ident(id)) if id.to_string() == s)
    }
}

fn parse_attrs_raw(cur: &mut Cursor) -> Vec<Group> {
    let mut serde_groups = Vec::new();
    while cur.is_punct('#') {
        cur.next();
        if let Some(TokenTree::Group(g)) = cur.next()
            && g.delimiter() == Delimiter::Bracket
        {
            let mut inner = Cursor::new(g.stream());
            if inner.is_ident("serde") {
                inner.next();
                if let Some(TokenTree::Group(arg)) = inner.next()
                    && arg.delimiter() == Delimiter::Parenthesis
                {
                    serde_groups.push(arg);
                }
            }
        }
    }
    serde_groups
}

fn unquote_lit(s: &str) -> String {
    let s = s.trim();
    if s.starts_with('"') && s.ends_with('"') && s.len() >= 2 {
        s[1..s.len() - 1].replace("\\\"", "\"").replace("\\\\", "\\")
    } else {
        s.to_owned()
    }
}

fn parse_kv_list(groups: Vec<Group>) -> Vec<(String, Option<String>)> {
    let mut out = Vec::new();
    for g in groups {
        let mut c = Cursor::new(g.stream());
        while let Some(tok) = c.next() {
            if let TokenTree::Ident(id) = tok {
                let key = id.to_string();
                let val = if c.is_punct('=') {
                    c.next();
                    c.next().map(|v| unquote_lit(&v.to_string()))
                } else {
                    None
                };
                out.push((key, val));
                if c.is_punct(',') {
                    c.next();
                }
            }
        }
    }
    out
}

fn parse_container_attrs(groups: Vec<Group>) -> ContainerAttrs {
    let mut a = ContainerAttrs::default();
    for (k, v) in parse_kv_list(groups) {
        match k.as_str() {
            "default" => a.default_all = true,
            "deny_unknown_fields" => a.deny_unknown_fields = true,
            "rename_all" => a.rename_all = v,
            "tag" => a.tag = v,
            _ => {}
        }
    }
    a
}

fn parse_field_attrs(groups: Vec<Group>) -> FieldAttrs {
    let mut a = FieldAttrs::default();
    for (k, v) in parse_kv_list(groups) {
        match k.as_str() {
            "default" => {
                a.default = true;
                if v.is_some() {
                    a.default_fn = v;
                }
            }
            "skip_serializing_if" => a.skip_serializing_if = v,
            "rename" => a.rename = v,
            "with" => a.with = v,
            _ => {}
        }
    }
    a
}

fn skip_vis(cur: &mut Cursor) {
    if cur.is_ident("pub") {
        cur.next();
        if matches!(cur.peek(), Some(TokenTree::Group(g)) if g.delimiter() == Delimiter::Parenthesis)
        {
            cur.next();
        }
    }
}

fn parse_generics(cur: &mut Cursor) -> (String, String) {
    if !cur.is_punct('<') {
        return (String::new(), String::new());
    }
    cur.next(); // '<'
    let mut depth = 1usize;
    let mut raw_params = Vec::new();
    let mut current = Vec::new();
    while let Some(tok) = cur.next() {
        match &tok {
            TokenTree::Punct(p) if p.as_char() == '<' => {
                depth += 1;
                current.push(tok);
            }
            TokenTree::Punct(p) if p.as_char() == '>' => {
                depth -= 1;
                if depth == 0 {
                    if !current.is_empty() {
                        raw_params.push(current);
                    }
                    break;
                }
                current.push(tok);
            }
            TokenTree::Punct(p) if p.as_char() == ',' && depth == 1 => {
                if !current.is_empty() {
                    raw_params.push(std::mem::take(&mut current));
                }
            }
            _ => current.push(tok),
        }
    }
    let mut impl_parts = Vec::new();
    let mut ty_parts = Vec::new();
    for param in raw_params {
        // Impl param: strip `= Default` if present at depth 0.
        let mut impl_str = String::new();
        let mut d = 0usize;
        for t in &param {
            if let TokenTree::Punct(p) = t {
                if p.as_char() == '<' { d += 1; }
                else if p.as_char() == '>' { d = d.saturating_sub(1); }
                else if p.as_char() == '=' && d == 0 { break; }
            }
            let _ = write!(impl_str, "{t}");
            if !matches!(t, TokenTree::Punct(p) if p.as_char() == '\'') {
                impl_str.push(' ');
            }
        }
        impl_parts.push(impl_str.trim().to_owned());

        // Ty param: lifetime `'a`, or `const N`, or type ident `T`.
        if param.len() >= 2
            && matches!(&param[0], TokenTree::Punct(p) if p.as_char() == '\'')
        {
            ty_parts.push(format!("'{}", param[1]));
        } else if param.len() >= 2 && param[0].to_string() == "const" {
            ty_parts.push(param[1].to_string());
        } else if let Some(first) = param.first() {
            ty_parts.push(first.to_string());
        }
    }
    (format!("<{}>", impl_parts.join(", ")), format!("<{}>", ty_parts.join(", ")))
}

fn parse_where_clause(cur: &mut Cursor) -> String {
    if !cur.is_ident("where") {
        return String::new();
    }
    let mut out = String::new();
    while let Some(tok) = cur.peek() {
        match tok {
            TokenTree::Group(g) if g.delimiter() == Delimiter::Brace => break,
            TokenTree::Punct(p) if p.as_char() == ';' => break,
            _ => {
                let t = cur.next().unwrap();
                let _ = write!(out, "{t} ");
            }
        }
    }
    out
}

fn collect_type_until_comma(cur: &mut Cursor) -> String {
    let mut out = String::new();
    let mut depth = 0usize;
    while let Some(tok) = cur.peek() {
        match tok {
            TokenTree::Punct(p) if p.as_char() == '<' => {
                depth += 1;
                let t = cur.next().unwrap();
                let _ = write!(out, "{t}");
            }
            TokenTree::Punct(p) if p.as_char() == '>' => {
                depth = depth.saturating_sub(1);
                let t = cur.next().unwrap();
                let _ = write!(out, "{t}");
            }
            TokenTree::Punct(p) if p.as_char() == ',' && depth == 0 => {
                cur.next();
                break;
            }
            _ => {
                let t = cur.next().unwrap();
                if !out.is_empty() && !matches!(&t, TokenTree::Punct(p) if matches!(p.as_char(), ':' | '>' | ',')) {
                    out.push(' ');
                }
                let _ = write!(out, "{t}");
            }
        }
    }
    out.trim().to_owned()
}

fn parse_named_fields(ts: TokenStream) -> Result<Vec<Field>, String> {
    let mut cur = Cursor::new(ts);
    let mut fields = Vec::new();
    while cur.peek().is_some() {
        let attrs = parse_field_attrs(parse_attrs_raw(&mut cur));
        skip_vis(&mut cur);
        let Some(TokenTree::Ident(id)) = cur.next() else {
            return Err("expected field identifier".into());
        };
        if !cur.is_punct(':') {
            return Err(format!("expected ':' after field {id}"));
        }
        cur.next();
        let ty = collect_type_until_comma(&mut cur);
        fields.push(Field { name: Some(id.to_string()), ty, attrs });
    }
    Ok(fields)
}

fn parse_tuple_fields(ts: TokenStream) -> Vec<Field> {
    let mut cur = Cursor::new(ts);
    let mut fields = Vec::new();
    while cur.peek().is_some() {
        let attrs = parse_field_attrs(parse_attrs_raw(&mut cur));
        skip_vis(&mut cur);
        let ty = collect_type_until_comma(&mut cur);
        if !ty.is_empty() {
            fields.push(Field { name: None, ty, attrs });
        }
    }
    fields
}

fn parse_enum_variants(ts: TokenStream) -> Result<Vec<Variant>, String> {
    let mut cur = Cursor::new(ts);
    let mut variants = Vec::new();
    while cur.peek().is_some() {
        let attrs = parse_field_attrs(parse_attrs_raw(&mut cur));
        let Some(TokenTree::Ident(id)) = cur.next() else {
            return Err("expected enum variant identifier".into());
        };
        let kind = match cur.peek() {
            Some(TokenTree::Group(g)) if g.delimiter() == Delimiter::Brace => {
                let Some(TokenTree::Group(g)) = cur.next() else { unreachable!() };
                VariantKind::Struct(parse_named_fields(g.stream())?)
            }
            Some(TokenTree::Group(g)) if g.delimiter() == Delimiter::Parenthesis => {
                let Some(TokenTree::Group(g)) = cur.next() else { unreachable!() };
                VariantKind::Tuple(parse_tuple_fields(g.stream()))
            }
            _ => VariantKind::Unit,
        };
        // Skip optional discriminant `= expr`.
        if cur.is_punct('=') {
            while cur.peek().is_some() && !cur.is_punct(',') {
                cur.next();
            }
        }
        if cur.is_punct(',') {
            cur.next();
        }
        variants.push(Variant { name: id.to_string(), attrs, kind });
    }
    Ok(variants)
}

fn parse_item(input: TokenStream) -> Result<Item, String> {
    let mut cur = Cursor::new(input);
    let attrs = parse_container_attrs(parse_attrs_raw(&mut cur));
    skip_vis(&mut cur);
    let kw = match cur.next() {
        Some(TokenTree::Ident(id)) => id.to_string(),
        _ => return Err("expected `struct` or `enum`".into()),
    };
    let name = match cur.next() {
        Some(TokenTree::Ident(id)) => id.to_string(),
        _ => return Err("expected type name".into()),
    };
    let (impl_generics, ty_generics) = parse_generics(&mut cur);
    let mut where_clause = parse_where_clause(&mut cur);

    let kind = match kw.as_str() {
        "struct" => match cur.peek() {
            Some(TokenTree::Group(g)) if g.delimiter() == Delimiter::Brace => {
                let Some(TokenTree::Group(g)) = cur.next() else { unreachable!() };
                ItemKind::StructNamed(parse_named_fields(g.stream())?)
            }
            Some(TokenTree::Group(g)) if g.delimiter() == Delimiter::Parenthesis => {
                let Some(TokenTree::Group(g)) = cur.next() else { unreachable!() };
                let fields = parse_tuple_fields(g.stream());
                let w2 = parse_where_clause(&mut cur);
                if !w2.is_empty() {
                    where_clause = w2;
                }
                ItemKind::StructTuple(fields)
            }
            _ => ItemKind::StructUnit,
        },
        "enum" => {
            let Some(TokenTree::Group(g)) = cur.next() else {
                return Err("expected enum body".into());
            };
            ItemKind::Enum(parse_enum_variants(g.stream())?)
        }
        other => return Err(format!("unsupported item `{other}`")),
    };

    Ok(Item { name, impl_generics, ty_generics, where_clause, attrs, kind })
}

// ============================================================================
// Name Casing Helpers
// ============================================================================

fn apply_rename_all(name: &str, rule: Option<&str>) -> String {
    let clean = name.strip_prefix("r#").unwrap_or(name);
    let Some(rule) = rule else {
        return clean.to_owned();
    };
    match rule {
        "lowercase" => clean.to_ascii_lowercase(),
        "UPPERCASE" => clean.to_ascii_uppercase(),
        "snake_case" => {
            let mut out = String::new();
            for (i, ch) in clean.chars().enumerate() {
                if ch.is_ascii_uppercase() {
                    if i > 0 && !out.ends_with('_') {
                        out.push('_');
                    }
                    out.push(ch.to_ascii_lowercase());
                } else {
                    out.push(ch);
                }
            }
            out
        }
        "kebab-case" => apply_rename_all(clean, Some("snake_case")).replace('_', "-"),
        "camelCase" => {
            let mut out = String::new();
            let mut up = false;
            for ch in clean.chars() {
                if ch == '_' {
                    up = true;
                } else if up {
                    out.push(ch.to_ascii_uppercase());
                    up = false;
                } else {
                    out.push(ch);
                }
            }
            out
        }
        "PascalCase" => {
            let mut out = String::new();
            let mut up = true;
            for ch in clean.chars() {
                if ch == '_' {
                    up = true;
                } else if up {
                    out.push(ch.to_ascii_uppercase());
                    up = false;
                } else {
                    out.push(ch);
                }
            }
            out
        }
        _ => clean.to_owned(),
    }
}

fn wire_name(ident: &str, field_rename: Option<&str>, rename_all: Option<&str>) -> String {
    if let Some(r) = field_rename {
        r.to_owned()
    } else {
        apply_rename_all(ident, rename_all)
    }
}

fn is_option_type(ty: &str) -> bool {
    let compact: String = ty.chars().filter(|c| !c.is_whitespace()).collect();
    compact.starts_with("Option<")
        || compact.starts_with("std::option::Option<")
        || compact.starts_with("core::option::Option<")
}

// ============================================================================
// Code Generation: `Serialize`
// ============================================================================

fn gen_field_ser_expr(val_expr: &str, f: &Field) -> String {
    if let Some(w) = &f.attrs.with {
        format!(
            "{{ struct __With<'__w>(&'__w ({ty})); \
             impl<'__w> ::substrate_serde::Serialize for __With<'__w> {{ \
                 fn serialize<__S: ::substrate_serde::Serializer>(&self, __s: __S) -> ::substrate_serde::Result<__S::Ok> {{ \
                     {w}::serialize(self.0, __s) \
                 }} \
             }} __With({val_expr}) }}",
            ty = f.ty
        )
    } else {
        val_expr.to_owned()
    }
}

fn gen_serialize(item: &Item) -> Result<String, String> {
    let name = &item.name;
    let ig = &item.impl_generics;
    let tg = &item.ty_generics;
    let wc = &item.where_clause;
    let ra = item.attrs.rename_all.as_deref();

    let body = match &item.kind {
        ItemKind::StructUnit => "::substrate_serde::Serializer::serialize_null(__s)".into(),
        ItemKind::StructTuple(fields) if fields.len() == 1 => {
            let expr = gen_field_ser_expr("&self.0", &fields[0]);
            format!("::substrate_serde::Serialize::serialize(&({expr}), __s)")
        }
        ItemKind::StructTuple(fields) => {
            let mut b = format!(
                "let mut __seq = ::substrate_serde::Serializer::serialize_seq(__s, Some({}))?;\n",
                fields.len()
            );
            for (i, f) in fields.iter().enumerate() {
                let expr = gen_field_ser_expr(&format!("&self.{i}"), f);
                let _ = writeln!(b, "::substrate_serde::SerializeSeq::element(&mut __seq, &({expr}))?;");
            }
            b.push_str("::substrate_serde::SerializeSeq::end(__seq)");
            b
        }
        ItemKind::StructNamed(fields) => {
            let mut b = String::from(
                "let mut __map = ::substrate_serde::Serializer::serialize_map(__s, None)?;\n",
            );
            for f in fields {
                let ident = f.name.as_deref().unwrap();
                let key = wire_name(ident, f.attrs.rename.as_deref(), ra);
                let val_expr = gen_field_ser_expr(&format!("&self.{ident}"), f);
                if let Some(skip_fn) = &f.attrs.skip_serializing_if {
                    let _ = writeln!(
                        b,
                        "if !({skip_fn})(&self.{ident}) {{ ::substrate_serde::SerializeMap::entry(&mut __map, \"{key}\", &({val_expr}))?; }}"
                    );
                } else {
                    let _ = writeln!(
                        b,
                        "::substrate_serde::SerializeMap::entry(&mut __map, \"{key}\", &({val_expr}))?;"
                    );
                }
            }
            b.push_str("::substrate_serde::SerializeMap::end(__map)");
            b
        }
        ItemKind::Enum(variants) => {
            let mut b = String::from("match self {\n");
            for v in variants {
                let vident = &v.name;
                let vkey = wire_name(vident, v.attrs.rename.as_deref(), ra);
                if let Some(tag) = &item.attrs.tag {
                    match &v.kind {
                        VariantKind::Unit => {
                            let _ = writeln!(
                                b,
                                "Self::{vident} => {{ let mut __m = ::substrate_serde::Serializer::serialize_map(__s, Some(1))?; ::substrate_serde::SerializeMap::entry(&mut __m, \"{tag}\", &\"{vkey}\")?; ::substrate_serde::SerializeMap::end(__m) }}"
                            );
                        }
                        VariantKind::Struct(fields) => {
                            let binds: Vec<&str> = fields.iter().map(|f| f.name.as_deref().unwrap()).collect();
                            let _ = writeln!(b, "Self::{vident} {{ {} }} => {{", binds.join(", "));
                            let _ = writeln!(b, "let mut __m = ::substrate_serde::Serializer::serialize_map(__s, None)?;");
                            let _ = writeln!(b, "::substrate_serde::SerializeMap::entry(&mut __m, \"{tag}\", &\"{vkey}\")?;");
                            for f in fields {
                                let fid = f.name.as_deref().unwrap();
                                let fkey = wire_name(fid, f.attrs.rename.as_deref(), None);
                                let expr = gen_field_ser_expr(fid, f);
                                if let Some(skip_fn) = &f.attrs.skip_serializing_if {
                                    let _ = writeln!(b, "if !({skip_fn})({fid}) {{ ::substrate_serde::SerializeMap::entry(&mut __m, \"{fkey}\", &({expr}))?; }}");
                                } else {
                                    let _ = writeln!(b, "::substrate_serde::SerializeMap::entry(&mut __m, \"{fkey}\", &({expr}))?;");
                                }
                            }
                            b.push_str("::substrate_serde::SerializeMap::end(__m)\n}\n");
                        }
                        VariantKind::Tuple(_) => {
                            return Err(format!("internally tagged tuple variant `{vident}` is not supported"));
                        }
                    }
                } else {
                    match &v.kind {
                        VariantKind::Unit => {
                            let _ = writeln!(b, "Self::{vident} => ::substrate_serde::Serializer::serialize_str(__s, \"{vkey}\"),");
                        }
                        VariantKind::Tuple(fields) if fields.len() == 1 => {
                            let expr = gen_field_ser_expr("__v0", &fields[0]);
                            let _ = writeln!(
                                b,
                                "Self::{vident}(__v0) => {{ let mut __m = ::substrate_serde::Serializer::serialize_map(__s, Some(1))?; ::substrate_serde::SerializeMap::entry(&mut __m, \"{vkey}\", &({expr}))?; ::substrate_serde::SerializeMap::end(__m) }}"
                            );
                        }
                        VariantKind::Tuple(fields) => {
                            let binds: Vec<String> = (0..fields.len()).map(|i| format!("__v{i}")).collect();
                            let _ = writeln!(b, "Self::{vident}({}) => {{", binds.join(", "));
                            let _ = writeln!(b, "struct __TupleSer<'__a>({tys});", tys = fields.iter().map(|f| format!("&'__a ({})", f.ty)).collect::<Vec<_>>().join(", "));
                            let _ = writeln!(b, "impl<'__a> ::substrate_serde::Serialize for __TupleSer<'__a> {{ fn serialize<__S2: ::substrate_serde::Serializer>(&self, __s2: __S2) -> ::substrate_serde::Result<__S2::Ok> {{ let mut __q = ::substrate_serde::Serializer::serialize_seq(__s2, Some({}))?;", fields.len());
                            for i in 0..fields.len() {
                                let _ = writeln!(b, "::substrate_serde::SerializeSeq::element(&mut __q, self.{i})?;");
                            }
                            let _ = writeln!(b, "::substrate_serde::SerializeSeq::end(__q) }} }}");
                            let _ = writeln!(b, "let mut __m = ::substrate_serde::Serializer::serialize_map(__s, Some(1))?; ::substrate_serde::SerializeMap::entry(&mut __m, \"{vkey}\", &__TupleSer({}))?; ::substrate_serde::SerializeMap::end(__m) }}", binds.join(", "));
                        }
                        VariantKind::Struct(fields) => {
                            let binds: Vec<&str> = fields.iter().map(|f| f.name.as_deref().unwrap()).collect();
                            let _ = writeln!(b, "Self::{vident} {{ {} }} => {{", binds.join(", "));
                            let _ = writeln!(b, "struct __StructSer<'__a> {{ {} }}", fields.iter().map(|f| format!("{}: &'__a ({})", f.name.as_deref().unwrap(), f.ty)).collect::<Vec<_>>().join(", "));
                            let _ = writeln!(b, "impl<'__a> ::substrate_serde::Serialize for __StructSer<'__a> {{ fn serialize<__S2: ::substrate_serde::Serializer>(&self, __s2: __S2) -> ::substrate_serde::Result<__S2::Ok> {{ let mut __m2 = ::substrate_serde::Serializer::serialize_map(__s2, None)?;");
                            for f in fields {
                                let fid = f.name.as_deref().unwrap();
                                let fkey = wire_name(fid, f.attrs.rename.as_deref(), None);
                                let _ = writeln!(b, "::substrate_serde::SerializeMap::entry(&mut __m2, \"{fkey}\", self.{fid})?;");
                            }
                            let _ = writeln!(b, "::substrate_serde::SerializeMap::end(__m2) }} }}");
                            let _ = writeln!(b, "let mut __m = ::substrate_serde::Serializer::serialize_map(__s, Some(1))?; ::substrate_serde::SerializeMap::entry(&mut __m, \"{vkey}\", &__StructSer {{ {} }})?; ::substrate_serde::SerializeMap::end(__m) }}", binds.join(", "));
                        }
                    }
                }
            }
            b.push('}');
            b
        }
    };

    Ok(format!(
        "impl{ig} ::substrate_serde::Serialize for {name}{tg} {wc} {{\n    fn serialize<__S: ::substrate_serde::Serializer>(&self, __s: __S) -> ::substrate_serde::Result<__S::Ok> {{\n        {body}\n    }}\n}}"
    ))
}

// ============================================================================
// Code Generation: `Deserialize`
// ============================================================================

fn gen_field_de_stmt(f: &Field, var: &str) -> String {
    if let Some(w) = &f.attrs.with {
        format!(
            "{{ struct __With({ty}); \
             impl ::substrate_serde::Deserialize for __With {{ \
                 fn deserialize<__D2: ::substrate_serde::Deserializer>(__d2: __D2) -> ::substrate_serde::Result<Self> {{ \
                     {w}::deserialize(__d2).map(Self) \
                 }} \
             }} {var} = Some(::substrate_serde::MapAccess::next_value::<__With>(&mut __map)?.0); }}",
            ty = f.ty
        )
    } else {
        format!("{var} = Some(::substrate_serde::MapAccess::next_value(&mut __map)?);")
    }
}

fn gen_deserialize(item: &Item) -> Result<String, String> {
    let name = &item.name;
    let ig = &item.impl_generics;
    let tg = &item.ty_generics;
    let wc = &item.where_clause;
    let ra = item.attrs.rename_all.as_deref();

    let body = match &item.kind {
        ItemKind::StructUnit => format!(
            "struct __V;\nimpl ::substrate_serde::Visitor for __V {{\n    type Value = {name};\n    fn expecting(&self) -> &'static str {{ \"{name}\" }}\n    fn visit_null(self) -> ::substrate_serde::Result<{name}> {{ Ok({name}) }}\n}}\n::substrate_serde::Deserializer::deserialize_any(__d, __V)"
        ),
        ItemKind::StructTuple(fields) if fields.len() == 1 => {
            format!("Ok({name}(::substrate_serde::Deserialize::deserialize(__d)?))")
        }
        ItemKind::StructTuple(fields) => {
            let mut b = format!(
                "struct __V;\nimpl ::substrate_serde::Visitor for __V {{\n    type Value = {name}{tg};\n    fn expecting(&self) -> &'static str {{ \"{name}\" }}\n    fn visit_seq<__A: ::substrate_serde::SeqAccess>(self, mut __seq: __A) -> ::substrate_serde::Result<{name}{tg}> {{\n"
            );
            for i in 0..fields.len() {
                let _ = writeln!(b, "let __f{i} = ::substrate_serde::SeqAccess::next_element(&mut __seq)?.ok_or_else(|| ::substrate_serde::Error::custom(\"missing tuple element {i}\"))?;");
            }
            let args: Vec<String> = (0..fields.len()).map(|i| format!("__f{i}")).collect();
            let _ = writeln!(b, "Ok({name}({}))\n    }}\n}}\n::substrate_serde::Deserializer::deserialize_any(__d, __V)", args.join(", "));
            b
        }
        ItemKind::StructNamed(fields) => {
            let mut b = format!(
                "struct __V;\nimpl ::substrate_serde::Visitor for __V {{\n    type Value = {name}{tg};\n    fn expecting(&self) -> &'static str {{ \"{name}\" }}\n    fn visit_map<__A: ::substrate_serde::MapAccess>(self, mut __map: __A) -> ::substrate_serde::Result<{name}{tg}> {{\n"
            );
            for (i, f) in fields.iter().enumerate() {
                let _ = writeln!(b, "let mut __f{i}: Option<{}> = None;", f.ty);
            }
            b.push_str("while let Some(__k) = ::substrate_serde::MapAccess::next_key(&mut __map)? {\nmatch __k.as_str() {\n");
            for (i, f) in fields.iter().enumerate() {
                let ident = f.name.as_deref().unwrap();
                let key = wire_name(ident, f.attrs.rename.as_deref(), ra);
                let stmt = gen_field_de_stmt(f, &format!("__f{i}"));
                let _ = writeln!(b, "\"{key}\" => {{ {stmt} }}");
            }
            if item.attrs.deny_unknown_fields {
                b.push_str("_ => return Err(::substrate_serde::Error::custom(format!(\"unknown field `{__k}`\"))),\n");
            } else {
                b.push_str("_ => ::substrate_serde::MapAccess::skip_value(&mut __map)?,\n");
            }
            b.push_str("}\n}\n");
            if item.attrs.default_all {
                let _ = writeln!(b, "let __base = <{name}{tg} as ::core::default::Default>::default();");
            }
            let _ = writeln!(b, "Ok({name} {{");
            for (i, f) in fields.iter().enumerate() {
                let ident = f.name.as_deref().unwrap();
                let key = wire_name(ident, f.attrs.rename.as_deref(), ra);
                let val = if let Some(def_fn) = &f.attrs.default_fn {
                    format!("__f{i}.unwrap_or_else({def_fn})")
                } else if f.attrs.default {
                    format!("__f{i}.unwrap_or_default()")
                } else if item.attrs.default_all {
                    format!("__f{i}.unwrap_or(__base.{ident})")
                } else if is_option_type(&f.ty) {
                    format!("__f{i}.unwrap_or(None)")
                } else {
                    format!("__f{i}.ok_or_else(|| ::substrate_serde::Error::custom(\"missing field `{key}`\"))?")
                };
                let _ = writeln!(b, "{ident}: {val},");
            }
            b.push_str("})\n    }\n}\n::substrate_serde::Deserializer::deserialize_any(__d, __V)");
            b
        }
        ItemKind::Enum(variants) => {
            let mut b = format!(
                "struct __V;\nimpl ::substrate_serde::Visitor for __V {{\n    type Value = {name}{tg};\n    fn expecting(&self) -> &'static str {{ \"{name}\" }}\n"
            );
            // Unit variants via string.
            b.push_str("    fn visit_string(self, __s: String) -> ::substrate_serde::Result<Self::Value> {\n        match __s.as_str() {\n");
            for v in variants {
                if matches!(v.kind, VariantKind::Unit) {
                    let vident = &v.name;
                    let vkey = wire_name(vident, v.attrs.rename.as_deref(), ra);
                    let _ = writeln!(b, "            \"{vkey}\" => Ok({name}::{vident}),");
                }
            }
            b.push_str("            __other => Err(::substrate_serde::Error::custom(format!(\"unknown variant `{__other}`\"))),\n        }\n    }\n");

            // Externally-tagged variants via single-entry map `{ "Variant": payload }`.
            b.push_str("    fn visit_map<__A: ::substrate_serde::MapAccess>(self, mut __map: __A) -> ::substrate_serde::Result<Self::Value> {\n");
            b.push_str("        let Some(__vk) = ::substrate_serde::MapAccess::next_key(&mut __map)? else { return Err(::substrate_serde::Error::custom(\"expected enum variant key\")); };\n");
            b.push_str("        let __res = match __vk.as_str() {\n");
            for v in variants {
                let vident = &v.name;
                let vkey = wire_name(vident, v.attrs.rename.as_deref(), ra);
                match &v.kind {
                    VariantKind::Unit => {
                        let _ = writeln!(b, "            \"{vkey}\" => {{ let (): () = ::substrate_serde::MapAccess::next_value(&mut __map)?; {name}::{vident} }}");
                    }
                    VariantKind::Tuple(fields) if fields.len() == 1 => {
                        let _ = writeln!(b, "            \"{vkey}\" => {name}::{vident}(::substrate_serde::MapAccess::next_value(&mut __map)?),");
                    }
                    VariantKind::Tuple(fields) => {
                        let mut inner = String::from("{ struct __Tv; impl ::substrate_serde::Visitor for __Tv { type Value = (");
                        for f in fields {
                            let _ = write!(inner, "{},", f.ty);
                        }
                        inner.push_str("); fn expecting(&self) -> &'static str { \"tuple variant\" } fn visit_seq<__Q: ::substrate_serde::SeqAccess>(self, mut __q: __Q) -> ::substrate_serde::Result<Self::Value> { Ok((");
                        for i in 0..fields.len() {
                            let _ = write!(inner, "::substrate_serde::SeqAccess::next_element(&mut __q)?.ok_or_else(|| ::substrate_serde::Error::custom(\"missing tuple element {i}\"))?,");
                        }
                        inner.push_str(")) } } struct __Tw(");
                        for f in fields {
                            let _ = write!(inner, "{},", f.ty);
                        }
                        inner.push_str("); impl ::substrate_serde::Deserialize for __Tw { fn deserialize<__D2: ::substrate_serde::Deserializer>(__d2: __D2) -> ::substrate_serde::Result<Self> { let __t = ::substrate_serde::Deserializer::deserialize_any(__d2, __Tv)?; Ok(__Tw(");
                        for i in 0..fields.len() {
                            let _ = write!(inner, "__t.{i},");
                        }
                        inner.push_str(")) } } let __w: __Tw = ::substrate_serde::MapAccess::next_value(&mut __map)?; ");
                        let _ = write!(inner, "{name}::{vident}(");
                        for i in 0..fields.len() {
                            let _ = write!(inner, "__w.{i},");
                        }
                        inner.push_str(") }");
                        let _ = writeln!(b, "            \"{vkey}\" => {inner},");
                    }
                    VariantKind::Struct(fields) => {
                        let mut inner = String::from("{ struct __Sv; impl ::substrate_serde::Visitor for __Sv { type Value = ");
                        let _ = write!(inner, "{name}{tg}; fn expecting(&self) -> &'static str {{ \"{vident}\" }} fn visit_map<__M2: ::substrate_serde::MapAccess>(self, mut __m2: __M2) -> ::substrate_serde::Result<Self::Value> {{ ");
                        for (i, f) in fields.iter().enumerate() {
                            let _ = write!(inner, "let mut __f{i}: Option<{}> = None; ", f.ty);
                        }
                        inner.push_str("while let Some(__fk) = ::substrate_serde::MapAccess::next_key(&mut __m2)? { match __fk.as_str() { ");
                        for (i, f) in fields.iter().enumerate() {
                            let fid = f.name.as_deref().unwrap();
                            let fkey = wire_name(fid, f.attrs.rename.as_deref(), None);
                            let _ = write!(inner, "\"{fkey}\" => {{ __f{i} = Some(::substrate_serde::MapAccess::next_value(&mut __m2)?); }} ");
                        }
                        if item.attrs.deny_unknown_fields {
                            inner.push_str("_ => return Err(::substrate_serde::Error::custom(format!(\"unknown field `{__fk}`\"))), } } Ok(");
                        } else {
                            inner.push_str("_ => ::substrate_serde::MapAccess::skip_value(&mut __m2)?, } } Ok(");
                        }
                        let _ = write!(inner, "{name}::{vident} {{ ");
                        for (i, f) in fields.iter().enumerate() {
                            let fid = f.name.as_deref().unwrap();
                            let fkey = wire_name(fid, f.attrs.rename.as_deref(), None);
                            let val = if let Some(def_fn) = &f.attrs.default_fn {
                                format!("__f{i}.unwrap_or_else({def_fn})")
                            } else if f.attrs.default {
                                format!("__f{i}.unwrap_or_default()")
                            } else if is_option_type(&f.ty) {
                                format!("__f{i}.unwrap_or(None)")
                            } else {
                                format!("__f{i}.ok_or_else(|| ::substrate_serde::Error::custom(\"missing field `{fkey}`\"))?")
                            };
                            let _ = write!(inner, "{fid}: {val}, ");
                        }
                        inner.push_str("}) } } struct __Sw(");
                        let _ = write!(inner, "{name}{tg}); impl ::substrate_serde::Deserialize for __Sw {{ fn deserialize<__D2: ::substrate_serde::Deserializer>(__d2: __D2) -> ::substrate_serde::Result<Self> {{ ::substrate_serde::Deserializer::deserialize_any(__d2, __Sv).map(Self) }} }} ::substrate_serde::MapAccess::next_value::<__Sw>(&mut __map)?.0 }}");
                        let _ = writeln!(b, "            \"{vkey}\" => {inner},");
                    }
                }
            }
            b.push_str("            __other => return Err(::substrate_serde::Error::custom(format!(\"unknown variant `{__other}`\"))),\n        };\n        if ::substrate_serde::MapAccess::next_key(&mut __map)?.is_some() { return Err(::substrate_serde::Error::custom(\"expected single-entry enum map\")); }\n        Ok(__res)\n    }\n}\n::substrate_serde::Deserializer::deserialize_any(__d, __V)");
            b
        }
    };

    Ok(format!(
        "impl{ig} ::substrate_serde::Deserialize for {name}{tg} {wc} {{\n    fn deserialize<__D: ::substrate_serde::Deserializer>(__d: __D) -> ::substrate_serde::Result<Self> {{\n        {body}\n    }}\n}}"
    ))
}
