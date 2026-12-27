//! Zero-dependency pure `proc_macro` derive for `substrate-clap`.
//!
//! No `syn`, no `quote`, no `proc-macro2`, no `heck`.

extern crate proc_macro;

use proc_macro::{Delimiter, Group, TokenStream, TokenTree};
use std::fmt::Write;

#[proc_macro_derive(Parser, attributes(command, arg))]
pub fn derive_parser(input: TokenStream) -> TokenStream {
    match parse_struct(input).and_then(|s| gen_parser(&s)) {
        Ok(code) => code.parse().unwrap_or_else(|e| compile_err(&format!("Parser codegen error: {e}\n{code}"))),
        Err(msg) => compile_err(&msg),
    }
}

#[proc_macro_derive(Args, attributes(command, arg))]
pub fn derive_args(input: TokenStream) -> TokenStream {
    match parse_struct(input).and_then(|s| gen_args(&s)) {
        Ok(code) => code.parse().unwrap_or_else(|e| compile_err(&format!("Args codegen error: {e}\n{code}"))),
        Err(msg) => compile_err(&msg),
    }
}

#[proc_macro_derive(Subcommand, attributes(command, arg))]
pub fn derive_subcommand(input: TokenStream) -> TokenStream {
    match parse_enum(input).and_then(|e| gen_subcommand(&e)) {
        Ok(code) => code.parse().unwrap_or_else(|e| compile_err(&format!("Subcommand codegen error: {e}\n{code}"))),
        Err(msg) => compile_err(&msg),
    }
}

#[proc_macro_derive(ValueEnum, attributes(value))]
pub fn derive_value_enum(input: TokenStream) -> TokenStream {
    match parse_enum(input).and_then(|e| gen_value_enum(&e)) {
        Ok(code) => code.parse().unwrap_or_else(|e| compile_err(&format!("ValueEnum codegen error: {e}\n{code}"))),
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
struct CmdAttrs {
    name: Option<String>,
    version: bool,
    about: Option<String>,
    doc: String,
    is_subcommand: bool,
    is_flatten: bool,
}

#[derive(Default)]
struct ArgAttrs {
    long: Option<Option<String>>,  // None = not long, Some(None) = default kebab, Some(Some(name))
    short: Option<Option<char>>,   // None = not short, Some(None) = first char, Some(Some(ch))
    default_value: Option<String>,
    default_value_t: Option<String>,
    value_enum: bool,
    value_name: Option<String>,
    conflicts_with: Vec<String>,
    required: bool,
    trailing_var_arg: bool,
    allow_hyphen_values: bool,
    doc: String,
    is_subcommand: bool,
    is_flatten: bool,
}

struct Field {
    ident: String,
    ty: String,
    attrs: ArgAttrs,
}

struct StructDef {
    vis: String,
    name: String,
    cmd: CmdAttrs,
    fields: Vec<Field>,
}

enum VariantBody {
    Unit,
    Struct(Vec<Field>),
    Tuple(Vec<String>),
}

struct VariantDef {
    name: String,
    doc: String,
    body: VariantBody,
}

struct EnumDef {
    name: String,
    variants: Vec<VariantDef>,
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

fn unquote(s: &str) -> String {
    let s = s.trim();
    if s.starts_with('"') && s.ends_with('"') && s.len() >= 2 {
        s[1..s.len() - 1]
            .replace("\\\"", "\"")
            .replace("\\'", "'")
            .replace("\\\\", "\\")
    } else if s.starts_with('\'') && s.ends_with('\'') && s.len() >= 2 {
        s[1..s.len() - 1].to_owned()
    } else {
        s.to_owned()
    }
}

fn collect_expr_until_comma(cur: &mut Cursor) -> String {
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
                let _ = write!(out, "{t}");
            }
        }
    }
    out.trim().to_owned()
}

fn parse_meta_items(g: &Group) -> Vec<(String, Option<String>)> {
    let mut c = Cursor::new(g.stream());
    let mut out = Vec::new();
    while let Some(tok) = c.next() {
        if let TokenTree::Ident(id) = tok {
            let key = id.to_string();
            let val = if c.is_punct('=') {
                c.next();
                Some(collect_expr_until_comma(&mut c))
            } else {
                if c.is_punct(',') {
                    c.next();
                }
                None
            };
            out.push((key, val));
        }
    }
    out
}

fn parse_raw_attrs(cur: &mut Cursor) -> (CmdAttrs, ArgAttrs) {
    let mut cmd = CmdAttrs::default();
    let mut arg = ArgAttrs::default();
    let mut doc_lines = Vec::new();

    while cur.is_punct('#') {
        cur.next();
        if let Some(TokenTree::Group(g)) = cur.next()
            && g.delimiter() == Delimiter::Bracket
        {
            let mut inner = Cursor::new(g.stream());
            if inner.is_ident("doc") {
                inner.next();
                if inner.is_punct('=') {
                    inner.next();
                    if let Some(lit) = inner.next() {
                        doc_lines.push(unquote(&lit.to_string()).trim().to_owned());
                    }
                }
            } else if inner.is_ident("command") {
                inner.next();
                if let Some(TokenTree::Group(cg)) = inner.next() {
                    for (k, v) in parse_meta_items(&cg) {
                        match k.as_str() {
                            "name" => cmd.name = v.map(|s| unquote(&s)),
                            "version" => cmd.version = true,
                            "about" => cmd.about = v.map(|s| unquote(&s)),
                            "subcommand" => {
                                cmd.is_subcommand = true;
                                arg.is_subcommand = true;
                            }
                            "flatten" => {
                                cmd.is_flatten = true;
                                arg.is_flatten = true;
                            }
                            _ => {}
                        }
                    }
                }
            } else if inner.is_ident("arg") {
                inner.next();
                if let Some(TokenTree::Group(ag)) = inner.next() {
                    for (k, v) in parse_meta_items(&ag) {
                        match k.as_str() {
                            "long" => arg.long = Some(v.map(|s| unquote(&s))),
                            "short" => {
                                arg.short = Some(v.and_then(|s| unquote(&s).chars().next()));
                            }
                            "default_value" => arg.default_value = v.map(|s| unquote(&s)),
                            "default_value_t" => arg.default_value_t = v,
                            "value_enum" => arg.value_enum = true,
                            "value_name" => arg.value_name = v.map(|s| unquote(&s)),
                            "conflicts_with" => {
                                if let Some(s) = v {
                                    arg.conflicts_with.push(unquote(&s));
                                }
                            }
                            "required" => arg.required = v.as_deref() != Some("false"),
                            "trailing_var_arg" => {
                                arg.trailing_var_arg = v.as_deref() != Some("false");
                            }
                            "allow_hyphen_values" => {
                                arg.allow_hyphen_values = v.as_deref() != Some("false");
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
    }
    let doc = doc_lines.join(" ");
    cmd.doc = doc.clone();
    arg.doc = doc;
    (cmd, arg)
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

fn parse_named_fields(ts: TokenStream) -> Result<Vec<Field>, String> {
    let mut cur = Cursor::new(ts);
    let mut fields = Vec::new();
    while cur.peek().is_some() {
        let (_cmd, attrs) = parse_raw_attrs(&mut cur);
        skip_vis(&mut cur);
        let Some(TokenTree::Ident(id)) = cur.next() else {
            return Err("expected field identifier".into());
        };
        if !cur.is_punct(':') {
            return Err(format!("expected ':' after field {id}"));
        }
        cur.next();
        let ty = collect_expr_until_comma(&mut cur);
        fields.push(Field { ident: id.to_string(), ty, attrs });
    }
    Ok(fields)
}

fn parse_vis(cur: &mut Cursor) -> String {
    if cur.is_ident("pub") {
        let mut s = cur.next().unwrap().to_string();
        if matches!(cur.peek(), Some(TokenTree::Group(g)) if g.delimiter() == Delimiter::Parenthesis)
        {
            s.push_str(&cur.next().unwrap().to_string());
        }
        s.push(' ');
        s
    } else {
        String::new()
    }
}

fn parse_struct(input: TokenStream) -> Result<StructDef, String> {
    let mut cur = Cursor::new(input);
    let (cmd, _) = parse_raw_attrs(&mut cur);
    let vis = parse_vis(&mut cur);
    if !cur.is_ident("struct") {
        return Err("expected `struct`".into());
    }
    cur.next();
    let Some(TokenTree::Ident(name)) = cur.next() else {
        return Err("expected struct name".into());
    };
    let fields = match cur.next() {
        Some(TokenTree::Group(g)) if g.delimiter() == Delimiter::Brace => {
            parse_named_fields(g.stream())?
        }
        _ => Vec::new(),
    };
    Ok(StructDef { vis, name: name.to_string(), cmd, fields })
}

fn parse_enum(input: TokenStream) -> Result<EnumDef, String> {
    let mut cur = Cursor::new(input);
    let _ = parse_raw_attrs(&mut cur);
    skip_vis(&mut cur);
    if !cur.is_ident("enum") {
        return Err("expected `enum`".into());
    }
    cur.next();
    let Some(TokenTree::Ident(name)) = cur.next() else {
        return Err("expected enum name".into());
    };
    let Some(TokenTree::Group(g)) = cur.next() else {
        return Err("expected enum body".into());
    };
    let mut vcur = Cursor::new(g.stream());
    let mut variants = Vec::new();
    while vcur.peek().is_some() {
        let (vcmd, _) = parse_raw_attrs(&mut vcur);
        let Some(TokenTree::Ident(vid)) = vcur.next() else {
            return Err("expected variant identifier".into());
        };
        let body = match vcur.peek() {
            Some(TokenTree::Group(bg)) if bg.delimiter() == Delimiter::Brace => {
                let Some(TokenTree::Group(bg)) = vcur.next() else { unreachable!() };
                VariantBody::Struct(parse_named_fields(bg.stream())?)
            }
            Some(TokenTree::Group(bg)) if bg.delimiter() == Delimiter::Parenthesis => {
                let Some(TokenTree::Group(bg)) = vcur.next() else { unreachable!() };
                let mut tcur = Cursor::new(bg.stream());
                let mut tys = Vec::new();
                while tcur.peek().is_some() {
                    let _ = parse_raw_attrs(&mut tcur);
                    let ty = collect_expr_until_comma(&mut tcur);
                    if !ty.is_empty() {
                        tys.push(ty);
                    }
                }
                VariantBody::Tuple(tys)
            }
            _ => VariantBody::Unit,
        };
        if vcur.is_punct(',') {
            vcur.next();
        }
        variants.push(VariantDef { name: vid.to_string(), doc: vcmd.doc, body });
    }
    Ok(EnumDef { name: name.to_string(), variants })
}

// ============================================================================
// Type & Naming Helpers
// ============================================================================

fn to_kebab(s: &str) -> String {
    let clean = s.strip_prefix("r#").unwrap_or(s);
    let mut out = String::new();
    for (i, ch) in clean.chars().enumerate() {
        if ch == '_' {
            out.push('-');
        } else if ch.is_ascii_uppercase() {
            if i > 0 && !out.ends_with('-') {
                out.push('-');
            }
            out.push(ch.to_ascii_lowercase());
        } else {
            out.push(ch);
        }
    }
    out
}

enum FieldTyKind<'a> {
    Bool,
    Option(&'a str),
    Vec(&'a str),
    Scalar(&'a str),
}

fn classify_ty(ty: &str) -> FieldTyKind<'_> {
    let t = ty.trim();
    if t == "bool" {
        return FieldTyKind::Bool;
    }
    if let Some(rest) = t.strip_prefix("Option<").and_then(|s| s.strip_suffix('>')) {
        return FieldTyKind::Option(rest.trim());
    }
    if let Some(rest) = t.strip_prefix("Vec<").and_then(|s| s.strip_suffix('>')) {
        return FieldTyKind::Vec(rest.trim());
    }
    FieldTyKind::Scalar(t)
}

fn long_name(f: &Field) -> Option<String> {
    match &f.attrs.long {
        None => None,
        Some(Some(custom)) => Some(custom.clone()),
        Some(None) => Some(to_kebab(&f.ident)),
    }
}

fn short_char(f: &Field) -> Option<char> {
    match f.attrs.short {
        None => None,
        Some(Some(c)) => Some(c),
        Some(None) => f.ident.chars().next(),
    }
}

fn is_flag(f: &Field) -> bool {
    f.attrs.long.is_some() || f.attrs.short.is_some()
}

fn parse_val_expr(inner_ty: &str, is_enum: bool, val_var: &str) -> String {
    if is_enum {
        format!("<{inner_ty} as ::substrate_clap::ValueEnum>::from_str_value({val_var})?")
    } else {
        format!("<{inner_ty} as ::substrate_clap::FromArgValue>::from_arg_value({val_var})?")
    }
}

fn escape_str(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

// ============================================================================
// Codegen: `ValueEnum`
// ============================================================================

fn gen_value_enum(e: &EnumDef) -> Result<String, String> {
    let name = &e.name;
    let mut arms = String::new();
    let mut vals = Vec::new();
    for v in &e.variants {
        let k = to_kebab(&v.name);
        vals.push(format!("\"{k}\""));
        let _ = writeln!(arms, "            \"{k}\" => Ok(Self::{}),", v.name);
    }
    let vals_list = vals.join(", ");
    Ok(format!(
        "impl ::substrate_clap::ValueEnum for {name} {{\n\
         \x20   fn from_str_value(__s: &str) -> ::substrate_clap::Result<Self> {{\n\
         \x20       match __s.to_ascii_lowercase().as_str() {{\n\
         {arms}\
         \x20           _ => Err(::substrate_clap::Error::invalid(format!(\"invalid value '{{__s}}'; possible values: {{}}\", Self::possible_values().join(\", \")))),\n\
         \x20       }}\n\
         \x20   }}\n\
         \x20   fn possible_values() -> &'static [&'static str] {{\n\
         \x20       &[{vals_list}]\n\
         \x20   }}\n\
         }}"
    ))
}

// ============================================================================
// Shared Field-Set Builder Codegen (for `Args` & `Subcommand` Struct Variants)
// ============================================================================

struct BuilderCode {
    builder_struct: String,
    new_init: String,
    try_long_arms: String,
    try_short_arms: String,
    try_pos_body: String,
    finish_body: String,
    help_body: String,
    flag_names: Vec<String>,
}

fn gen_fields_builder(fields: &[Field], output_ctor: &str) -> BuilderCode {
    let mut builder_fields = String::new();
    let mut new_inits = String::new();
    let mut try_long_arms = String::new();
    let mut try_short_arms = String::new();
    let mut flatten_long = String::new();
    let mut flatten_short = String::new();
    let mut pos_arms = String::new();
    let mut flatten_pos = String::new();
    let mut conflict_checks = String::new();
    let mut finish_fields = String::new();
    let mut help_lines = String::new();
    let mut flag_names = Vec::new();

    for (idx, f) in fields.iter().enumerate() {
        let fid = &f.ident;
        if f.attrs.is_flatten {
            let _ = writeln!(builder_fields, "    __flat_{idx}: <{} as ::substrate_clap::Args>::Builder,", f.ty);
            let _ = writeln!(new_inits, "    __flat_{idx}: <<{} as ::substrate_clap::Args>::Builder as ::substrate_clap::ArgsBuilder>::new_builder(),", f.ty);
            let _ = writeln!(flatten_long, "if ::substrate_clap::ArgsBuilder::try_long(&mut self.__flat_{idx}, __name, __inline, __cur)? {{ return Ok(true); }}");
            let _ = writeln!(flatten_short, "if ::substrate_clap::ArgsBuilder::try_short(&mut self.__flat_{idx}, __ch, __inline, __cur)? {{ return Ok(true); }}");
            let _ = writeln!(flatten_pos, "if ::substrate_clap::ArgsBuilder::try_positional(&mut self.__flat_{idx}, __val, __cur)? {{ return Ok(true); }}");
            let _ = writeln!(finish_fields, "    {fid}: ::substrate_clap::ArgsBuilder::finish(self.__flat_{idx}, __ctx)?,");
            let _ = writeln!(help_lines, "<<{} as ::substrate_clap::Args>::Builder as ::substrate_clap::ArgsBuilder>::append_help(__out);", f.ty);
            continue;
        }

        let kind = classify_ty(&f.ty);
        match kind {
            FieldTyKind::Bool => {
                let _ = writeln!(builder_fields, "    __f_{idx}: bool,");
                let _ = writeln!(new_inits, "    __f_{idx}: false,");
            }
            FieldTyKind::Option(inner) => {
                let _ = writeln!(builder_fields, "    __f_{idx}: Option<{inner}>,");
                let _ = writeln!(new_inits, "    __f_{idx}: None,");
            }
            FieldTyKind::Vec(inner) => {
                let _ = writeln!(builder_fields, "    __f_{idx}: Vec<{inner}>,");
                let _ = writeln!(new_inits, "    __f_{idx}: Vec::new(),");
            }
            FieldTyKind::Scalar(inner) => {
                let _ = writeln!(builder_fields, "    __f_{idx}: Option<{inner}>,");
                let _ = writeln!(new_inits, "    __f_{idx}: None,");
            }
        }

        if is_flag(f) {
            let lname = long_name(f);
            let sname = short_char(f);
            let display_flag = match (&lname, sname) {
                (Some(l), Some(s)) => format!("-{s}, --{l}"),
                (Some(l), None) => format!("--{l}"),
                (None, Some(s)) => format!("-{s}"),
                (None, None) => unreachable!(),
            };
            if let Some(ref l) = lname {
                flag_names.push(format!("\"{l}\""));
            }
            let line = escape_str(&format!("  {display_flag:<24} {}\n", f.attrs.doc));
            let _ = writeln!(help_lines, "__out.push_str(\"{line}\");");

            let assign_stmt = match kind {
                FieldTyKind::Bool => format!(
                    "self.__f_{idx} = match __inline {{ Some(__v) => <bool as ::substrate_clap::FromArgValue>::from_arg_value(__v)?, None => true }};"
                ),
                FieldTyKind::Option(inner) | FieldTyKind::Scalar(inner) => {
                    let pv = parse_val_expr(inner, f.attrs.value_enum, "__raw");
                    format!("let __raw = __cur.take_value(\"{display_flag}\", __inline)?; self.__f_{idx} = Some({pv});")
                }
                FieldTyKind::Vec(inner) => {
                    let pv = parse_val_expr(inner, f.attrs.value_enum, "__raw");
                    format!("let __raw = __cur.take_value(\"{display_flag}\", __inline)?; self.__f_{idx}.push({pv});")
                }
            };

            if let Some(l) = lname {
                let _ = writeln!(try_long_arms, "            \"{l}\" => {{ {assign_stmt} return Ok(true); }}");
            }
            if let Some(s) = sname {
                let _ = writeln!(try_short_arms, "            '{s}' => {{ {assign_stmt} return Ok(true); }}");
            }
        } else {
            // Positional argument
            let vname = f.attrs.value_name.clone().unwrap_or_else(|| f.ident.to_uppercase());
            let line = escape_str(&format!("  {:<24} {}\n", format!("<{vname}>"), f.attrs.doc));
            let _ = writeln!(help_lines, "__out.push_str(\"{line}\");");

            match kind {
                FieldTyKind::Option(inner) | FieldTyKind::Scalar(inner) => {
                    let pv = parse_val_expr(inner, f.attrs.value_enum, "__val");
                    let _ = writeln!(pos_arms, "if self.__f_{idx}.is_none() {{ self.__f_{idx} = Some({pv}); return Ok(true); }}");
                }
                FieldTyKind::Vec(inner) => {
                    let pv = parse_val_expr(inner, f.attrs.value_enum, "__val");
                    if f.attrs.trailing_var_arg {
                        let pv_item = parse_val_expr(inner, f.attrs.value_enum, "&__item");
                        let _ = writeln!(
                            pos_arms,
                            "self.__f_{idx}.push({pv}); for __item in __cur.drain_rest() {{ self.__f_{idx}.push({pv_item}); }} return Ok(true);"
                        );
                    } else {
                        let _ = writeln!(pos_arms, "self.__f_{idx}.push({pv}); return Ok(true);");
                    }
                }
                FieldTyKind::Bool => {
                    let _ = writeln!(pos_arms, "self.__f_{idx} = <bool as ::substrate_clap::FromArgValue>::from_arg_value(__val)?; return Ok(true);");
                }
            }
        }

        // Conflicts
        for other in &f.attrs.conflicts_with {
            if let Some((oidx, of)) = fields.iter().enumerate().find(|(_, x)| &x.ident == other) {
                let self_set = match kind {
                    FieldTyKind::Bool => format!("self.__f_{idx}"),
                    FieldTyKind::Vec(_) => format!("!self.__f_{idx}.is_empty()"),
                    _ => format!("self.__f_{idx}.is_some()"),
                };
                let other_set = match classify_ty(&of.ty) {
                    FieldTyKind::Bool => format!("self.__f_{oidx}"),
                    FieldTyKind::Vec(_) => format!("!self.__f_{oidx}.is_empty()"),
                    _ => format!("self.__f_{oidx}.is_some()"),
                };
                let _ = writeln!(
                    conflict_checks,
                    "if ({self_set}) && ({other_set}) {{ return Err(::substrate_clap::Error::conflict(\"the argument '--{}' cannot be used with '--{}'\")); }}",
                    to_kebab(fid),
                    to_kebab(other)
                );
            }
        }

        // Finish extraction
        let finish_expr = match kind {
            FieldTyKind::Bool => format!("self.__f_{idx}"),
            FieldTyKind::Option(_) => format!("self.__f_{idx}"),
            FieldTyKind::Vec(_) => {
                if f.attrs.required {
                    format!("if self.__f_{idx}.is_empty() {{ return Err(::substrate_clap::Error::missing(\"the following required arguments were not provided: <{}>\")); }} else {{ self.__f_{idx} }}", f.ident.to_uppercase())
                } else {
                    format!("self.__f_{idx}")
                }
            }
            FieldTyKind::Scalar(inner) => {
                if let Some(def_t) = &f.attrs.default_value_t {
                    format!("self.__f_{idx}.unwrap_or_else(|| {def_t})")
                } else if let Some(def_s) = &f.attrs.default_value {
                    let pv = parse_val_expr(inner, f.attrs.value_enum, &format!("\"{def_s}\""));
                    format!("match self.__f_{idx} {{ Some(__v) => __v, None => {pv} }}")
                } else {
                    let req_name = long_name(f).map(|l| format!("--{l}")).unwrap_or_else(|| format!("<{}>", f.ident.to_uppercase()));
                    format!("self.__f_{idx}.ok_or_else(|| ::substrate_clap::Error::missing(\"the following required arguments were not provided: {req_name}\"))?")
                }
            }
        };
        let _ = writeln!(finish_fields, "    {fid}: {finish_expr},");
    }

    let try_long_full = format!(
        "match __name {{\n{try_long_arms}            _ => {{ {flatten_long} Ok(false) }}\n        }}"
    );
    let try_short_full = format!(
        "match __ch {{\n{try_short_arms}            _ => {{ {flatten_short} Ok(false) }}\n        }}"
    );
    let try_pos_full = format!("#[allow(unreachable_code)] {{ {flatten_pos}\n{pos_arms}\nOk(false) }}");
    let finish_full = format!("{conflict_checks}\nOk({output_ctor} {{\n{finish_fields}}})");

    BuilderCode {
        builder_struct: builder_fields,
        new_init: new_inits,
        try_long_arms: try_long_full,
        try_short_arms: try_short_full,
        try_pos_body: try_pos_full,
        finish_body: finish_full,
        help_body: help_lines,
        flag_names,
    }
}

// ============================================================================
// Codegen: `Args`
// ============================================================================

fn gen_args(s: &StructDef) -> Result<String, String> {
    let name = &s.name;
    let bname = format!("__SubstrateClapBuilder_{name}");
    let bc = gen_fields_builder(&s.fields, name);
    let flags_lit = bc.flag_names.join(", ");
    let vis = &s.vis;
    Ok(format!(
        "#[doc(hidden)]\n#[allow(non_camel_case_types)]\n{vis}struct {bname} {{\n{bf}}}\n\
         impl ::substrate_clap::ArgsBuilder for {bname} {{\n\
         \x20   type Output = {name};\n\
         \x20   fn new_builder() -> Self {{ Self {{\n{ni}    }} }}\n\
         \x20   fn try_long(&mut self, __name: &str, __inline: Option<&str>, __cur: &mut ::substrate_clap::ArgCursor<'_>) -> ::substrate_clap::Result<bool> {{\n        {tl}\n    }}\n\
         \x20   fn try_short(&mut self, __ch: char, __inline: Option<&str>, __cur: &mut ::substrate_clap::ArgCursor<'_>) -> ::substrate_clap::Result<bool> {{\n        {ts}\n    }}\n\
         \x20   fn try_positional(&mut self, __val: &str, __cur: &mut ::substrate_clap::ArgCursor<'_>) -> ::substrate_clap::Result<bool> {{\n        {tp}\n    }}\n\
         \x20   fn finish(self, __ctx: &str) -> ::substrate_clap::Result<{name}> {{\n        let _ = __ctx;\n        {fin}\n    }}\n\
         \x20   fn append_help(__out: &mut String) {{\n        let _ = __out;\n        {hp}\n    }}\n\
         \x20   fn flag_names() -> &'static [&'static str] {{ &[{flags_lit}] }}\n\
         }}\n\
         impl ::substrate_clap::Args for {name} {{ type Builder = {bname}; }}",
        bf = bc.builder_struct,
        ni = bc.new_init,
        tl = bc.try_long_arms,
        ts = bc.try_short_arms,
        tp = bc.try_pos_body,
        fin = bc.finish_body,
        hp = bc.help_body,
    ))
}

// ============================================================================
// Codegen: `Parser`
// ============================================================================

fn gen_parser(s: &StructDef) -> Result<String, String> {
    let name = &s.name;
    let prog = s.cmd.name.clone().unwrap_or_else(|| to_kebab(name));
    let about = escape_str(s.cmd.about.as_deref().unwrap_or(&s.cmd.doc));
    let sub_field = s.fields.iter().find(|f| f.attrs.is_subcommand);

    if let Some(sf) = sub_field {
        let sf_ident = &sf.ident;
        let sf_ty = &sf.ty;
        let ver_check = if s.cmd.version {
            format!("if __first == \"--version\" || __first == \"-V\" {{ return Err(::substrate_clap::Error::version(format!(\"{prog} {{}}\\n\", env!(\"CARGO_PKG_VERSION\")))); }}")
        } else {
            String::new()
        };
        Ok(format!(
            "impl ::substrate_clap::Parser for {name} {{\n\
             \x20   fn try_parse_from<__I, __T>(__iter: __I) -> ::substrate_clap::Result<Self>\n\
             \x20   where __I: IntoIterator<Item = __T>, __T: Into<String>\n\
             \x20   {{\n\
             \x20       let __all: Vec<String> = __iter.into_iter().map(Into::into).collect();\n\
             \x20       let __slice = if __all.len() > 1 {{ &__all[1..] }} else {{ &[] }};\n\
             \x20       let mut __cur = ::substrate_clap::ArgCursor::new(__slice);\n\
             \x20       let Some(__first) = __cur.peek() else {{ return Err(::substrate_clap::Error::help(Self::help_text())); }};\n\
             \x20       if __first == \"--help\" || __first == \"-h\" {{ return Err(::substrate_clap::Error::help(Self::help_text())); }}\n\
             \x20       {ver_check}\n\
             \x20       if __first == \"help\" {{\n\
             \x20           __cur.next();\n\
             \x20           if let Some(__sub) = __cur.next() {{\n\
             \x20               if let Some(__h) = <{sf_ty} as ::substrate_clap::Subcommand>::help_for(__sub, \"{prog}\") {{\n\
             \x20                   return Err(::substrate_clap::Error::help(__h));\n\
             \x20               }}\n\
             \x20           }}\n\
             \x20           return Err(::substrate_clap::Error::help(Self::help_text()));\n\
             \x20       }}\n\
             \x20       let __cmd = <{sf_ty} as ::substrate_clap::Subcommand>::parse_subcommand(&mut __cur, \"{prog}\")?;\n\
             \x20       Ok(Self {{ {sf_ident}: __cmd }})\n\
             \x20   }}\n\
             \x20   fn help_text() -> String {{\n\
             \x20       let mut __out = String::new();\n\
             \x20       if !\"{about}\".is_empty() {{ __out.push_str(\"{about}\\n\\n\"); }}\n\
             \x20       __out.push_str(\"Usage: {prog} <COMMAND>\\n\\nCommands:\\n\");\n\
             \x20       <{sf_ty} as ::substrate_clap::Subcommand>::append_subcommands_help(&mut __out);\n\
             \x20       __out.push_str(\"  help                     Print this message or the help of the given subcommand(s)\\n\");\n\
             \x20       __out.push_str(\"\\nOptions:\\n  -h, --help               Print help\\n\");\n\
             \x20       if {has_ver} {{ __out.push_str(\"  -V, --version            Print version\\n\"); }}\n\
             \x20       __out\n\
             \x20   }}\n\
             }}",
            has_ver = s.cmd.version
        ))
    } else {
        let args_impl = gen_args(s)?;
        Ok(format!(
            "{args_impl}\n\
             impl ::substrate_clap::Parser for {name} {{\n\
             \x20   fn try_parse_from<__I, __T>(__iter: __I) -> ::substrate_clap::Result<Self>\n\
             \x20   where __I: IntoIterator<Item = __T>, __T: Into<String>\n\
             \x20   {{\n\
             \x20       let __all: Vec<String> = __iter.into_iter().map(Into::into).collect();\n\
             \x20       let __slice = if __all.len() > 1 {{ &__all[1..] }} else {{ &[] }};\n\
             \x20       let mut __cur = ::substrate_clap::ArgCursor::new(__slice);\n\
             \x20       <Self as ::substrate_clap::Args>::parse_args(&mut __cur, \"{prog}\", Self::help_text)\n\
             \x20   }}\n\
             \x20   fn help_text() -> String {{\n\
             \x20       let mut __out = String::new();\n\
             \x20       if !\"{about}\".is_empty() {{ __out.push_str(\"{about}\\n\\n\"); }}\n\
             \x20       __out.push_str(\"Usage: {prog} [OPTIONS]\\n\\nOptions:\\n\");\n\
             \x20       <<Self as ::substrate_clap::Args>::Builder as ::substrate_clap::ArgsBuilder>::append_help(&mut __out);\n\
             \x20       __out.push_str(\"  -h, --help               Print help\\n\");\n\
             \x20       __out\n\
             \x20   }}\n\
             }}"
        ))
    }
}

// ============================================================================
// Codegen: `Subcommand`
// ============================================================================

fn gen_subcommand(e: &EnumDef) -> Result<String, String> {
    let name = &e.name;
    let mut parse_arms = String::new();
    let mut help_list = String::new();
    let mut help_for_arms = String::new();
    let mut sub_names = Vec::new();

    for (vidx, v) in e.variants.iter().enumerate() {
        let vname = &v.name;
        let cmd_name = to_kebab(vname);
        let doc_esc = escape_str(&v.doc);
        sub_names.push(format!("\"{cmd_name}\""));
        let line = escape_str(&format!("  {cmd_name:<24} {}\n", v.doc));
        let _ = writeln!(help_list, "__out.push_str(\"{line}\");");

        match &v.body {
            VariantBody::Unit => {
                let _ = writeln!(
                    parse_arms,
                    "\"{cmd_name}\" => {{\n\
                     \x20   if let Some(__a) = __cur.next_arg() {{\n\
                     \x20       if !__cur.after_double_dash() && (__a == \"--help\" || __a == \"-h\") {{\n\
                     \x20           return Err(::substrate_clap::Error::help(Self::help_for(\"{cmd_name}\", __parent).unwrap_or_default()));\n\
                     \x20       }}\n\
                     \x20       return Err(::substrate_clap::unknown_arg_error(__a, &[], &format!(\"{{__parent}} {cmd_name}\")));\n\
                     \x20   }}\n\
                     \x20   Ok(Self::{vname})\n\
                     }},"
                );
                let _ = writeln!(
                    help_for_arms,
                    "\"{cmd_name}\" => Some(format!(\"{doc_esc}\\n\\nUsage: {{__parent}} {cmd_name}\\n\")),"
                );
            }
            VariantBody::Struct(fields) => {
                // Check if this variant wraps a nested `#[command(subcommand)]`
                if fields.len() == 1 && fields[0].attrs.is_subcommand {
                    let fid = &fields[0].ident;
                    let fty = &fields[0].ty;
                    let _ = writeln!(
                        parse_arms,
                        "\"{cmd_name}\" => {{\n\
                         \x20   let __ctx = format!(\"{{__parent}} {cmd_name}\");\n\
                         \x20   if matches!(__cur.peek(), None | Some(\"--help\") | Some(\"-h\")) {{\n\
                         \x20       return Err(::substrate_clap::Error::help(Self::help_for(\"{cmd_name}\", __parent).unwrap_or_default()));\n\
                         \x20   }}\n\
                         \x20   let __inner = <{fty} as ::substrate_clap::Subcommand>::parse_subcommand(__cur, &__ctx)?;\n\
                         \x20   Ok(Self::{vname} {{ {fid}: __inner }})\n\
                         }},"
                    );
                    let _ = writeln!(
                        help_for_arms,
                        "\"{cmd_name}\" => {{\n\
                         \x20   let mut __out = String::new();\n\
                         \x20   if !\"{doc_esc}\".is_empty() {{ __out.push_str(\"{doc_esc}\\n\\n\"); }}\n\
                         \x20   __out.push_str(&format!(\"Usage: {{__parent}} {cmd_name} <COMMAND>\\n\\nCommands:\\n\"));\n\
                         \x20   <{fty} as ::substrate_clap::Subcommand>::append_subcommands_help(&mut __out);\n\
                         \x20   Some(__out)\n\
                         }},"
                    );
                } else {
                    let bname = format!("__SubB_{vidx}");
                    let bc = gen_fields_builder(fields, &format!("{name}::{vname}"));
                    let flags_lit = bc.flag_names.join(", ");
                    let _ = writeln!(
                        parse_arms,
                        "\"{cmd_name}\" => {{\n\
                         \x20   struct {bname} {{\n{bf}    }}\n\
                         \x20   impl ::substrate_clap::ArgsBuilder for {bname} {{\n\
                         \x20       type Output = {name};\n\
                         \x20       fn new_builder() -> Self {{ Self {{\n{ni}        }} }}\n\
                         \x20       fn try_long(&mut self, __name: &str, __inline: Option<&str>, __cur: &mut ::substrate_clap::ArgCursor<'_>) -> ::substrate_clap::Result<bool> {{\n            {tl}\n        }}\n\
                         \x20       fn try_short(&mut self, __ch: char, __inline: Option<&str>, __cur: &mut ::substrate_clap::ArgCursor<'_>) -> ::substrate_clap::Result<bool> {{\n            {ts}\n        }}\n\
                         \x20       fn try_positional(&mut self, __val: &str, __cur: &mut ::substrate_clap::ArgCursor<'_>) -> ::substrate_clap::Result<bool> {{\n            {tp}\n        }}\n\
                         \x20       fn finish(self, __ctx: &str) -> ::substrate_clap::Result<{name}> {{\n            let _ = __ctx;\n            {fin}\n        }}\n\
                         \x20       fn append_help(__out: &mut String) {{ let _ = __out; {hp} }}\n\
                         \x20       fn flag_names() -> &'static [&'static str] {{ &[{flags_lit}] }}\n\
                         \x20   }}\n\
                         \x20   let __ctx = format!(\"{{__parent}} {cmd_name}\");\n\
                         \x20   struct __Wrap({name});\n\
                         \x20   impl ::substrate_clap::ArgsBuilder for {bname}_W {{ type Output = __Wrap; fn new_builder() -> Self {{ Self({bname}::new_builder()) }} fn try_long(&mut self, a: &str, b: Option<&str>, c: &mut ::substrate_clap::ArgCursor<'_>) -> ::substrate_clap::Result<bool> {{ self.0.try_long(a, b, c) }} fn try_short(&mut self, a: char, b: Option<&str>, c: &mut ::substrate_clap::ArgCursor<'_>) -> ::substrate_clap::Result<bool> {{ self.0.try_short(a, b, c) }} fn try_positional(&mut self, a: &str, c: &mut ::substrate_clap::ArgCursor<'_>) -> ::substrate_clap::Result<bool> {{ self.0.try_positional(a, c) }} fn finish(self, x: &str) -> ::substrate_clap::Result<__Wrap> {{ self.0.finish(x).map(__Wrap) }} fn append_help(o: &mut String) {{ {bname}::append_help(o) }} fn flag_names() -> &'static [&'static str] {{ {bname}::flag_names() }} }}\n\
                         \x20   struct {bname}_W({bname});\n\
                         \x20   impl ::substrate_clap::Args for __Wrap {{ type Builder = {bname}_W; }}\n\
                         \x20   <__Wrap as ::substrate_clap::Args>::parse_args(__cur, &__ctx, || Self::help_for(\"{cmd_name}\", __parent).unwrap_or_default()).map(|w| w.0)\n\
                         }},",
                        bf = bc.builder_struct,
                        ni = bc.new_init,
                        tl = bc.try_long_arms,
                        ts = bc.try_short_arms,
                        tp = bc.try_pos_body,
                        fin = bc.finish_body,
                        hp = bc.help_body,
                    );
                    let _ = writeln!(
                        help_for_arms,
                        "\"{cmd_name}\" => {{\n\
                         \x20   let mut __out_buf = String::new();\n\
                         \x20   if !\"{doc_esc}\".is_empty() {{ __out_buf.push_str(\"{doc_esc}\\n\\n\"); }}\n\
                         \x20   __out_buf.push_str(&format!(\"Usage: {{__parent}} {cmd_name} [OPTIONS]\\n\\nArguments & Options:\\n\"));\n\
                         \x20   let __out = &mut __out_buf;\n\
                         \x20   {hp}\n\
                         \x20   __out_buf.push_str(\"  -h, --help               Print help\\n\");\n\
                         \x20   Some(__out_buf)\n\
                         }},",
                        hp = bc.help_body,
                    );
                }
            }
            VariantBody::Tuple(tys) if tys.len() == 1 => {
                let fty = &tys[0];
                let _ = writeln!(
                    parse_arms,
                    "\"{cmd_name}\" => {{\n\
                     \x20   let __ctx = format!(\"{{__parent}} {cmd_name}\");\n\
                     \x20   let __inner = <{fty} as ::substrate_clap::Args>::parse_args(__cur, &__ctx, || Self::help_for(\"{cmd_name}\", __parent).unwrap_or_default())?;\n\
                     \x20   Ok(Self::{vname}(__inner))\n\
                     }},"
                );
                let _ = writeln!(
                    help_for_arms,
                    "\"{cmd_name}\" => {{\n\
                     \x20   let mut __out = String::new();\n\
                     \x20   if !\"{doc_esc}\".is_empty() {{ __out.push_str(\"{doc_esc}\\n\\n\"); }}\n\
                     \x20   __out.push_str(&format!(\"Usage: {{__parent}} {cmd_name} [OPTIONS]\\n\\n\"));\n\
                     \x20   <<{fty} as ::substrate_clap::Args>::Builder as ::substrate_clap::ArgsBuilder>::append_help(&mut __out);\n\
                     \x20   Some(__out)\n\
                     }},"
                );
            }
            VariantBody::Tuple(_) => {
                return Err(format!("multi-field tuple subcommand variant `{vname}` is not supported"));
            }
        }
    }

    let names_lit = sub_names.join(", ");
    Ok(format!(
        "impl ::substrate_clap::Subcommand for {name} {{\n\
         \x20   fn parse_subcommand(__cur: &mut ::substrate_clap::ArgCursor<'_>, __parent: &str) -> ::substrate_clap::Result<Self> {{\n\
         \x20       let Some(__sub) = __cur.next() else {{\n\
         \x20           return Err(::substrate_clap::Error::missing(format!(\"a subcommand is required; run '{{__parent}} --help'\")));\n\
         \x20       }};\n\
         \x20       if __sub == \"--help\" || __sub == \"-h\" {{\n\
         \x20           let mut __out = format!(\"Usage: {{__parent}} <COMMAND>\\n\\nCommands:\\n\");\n\
         \x20           Self::append_subcommands_help(&mut __out);\n\
         \x20           return Err(::substrate_clap::Error::help(__out));\n\
         \x20       }}\n\
         \x20       match __sub {{\n\
         {parse_arms}\
         \x20           __other => Err(::substrate_clap::unknown_arg_error(__other, Self::subcommand_names(), __parent)),\n\
         \x20       }}\n\
         \x20   }}\n\
         \x20   fn append_subcommands_help(__out: &mut String) {{\n\
         {help_list}\
         \x20   }}\n\
         \x20   fn help_for(__sub: &str, __parent: &str) -> Option<String> {{\n\
         \x20       match __sub {{\n\
         {help_for_arms}\
         \x20           _ => None,\n\
         \x20       }}\n\
         \x20   }}\n\
         \x20   fn subcommand_names() -> &'static [&'static str] {{ &[{names_lit}] }}\n\
         }}"
    ))
}
