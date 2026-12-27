//! Zero-dependency, zero-proc-macro declarative `Display` + `Error` + `From` generator.
//!
//! Replaces `thiserror` without pulling in `syn`, `quote`, or `proc-macro2`.
//!
//! # Example
//! ```
//! substrate_error::define_error! {
//!     pub enum MyError {
//!         #[msg("registry error at {path}: {message}")]
//!         Registry { path: String, message: String },
//!         #[msg("not supported: {0}")]
//!         Unsupported(&'static str),
//!         #[msg("timed out")]
//!         Timeout,
//!         #[from]
//!         Io(std::io::Error),
//!     }
//! }
//! ```

#![forbid(unsafe_code)]

#[macro_export]
macro_rules! define_error {
    (
        $(#[$enum_meta:meta])*
        $vis:vis enum $name:ident {
            $($body:tt)*
        }
    ) => {
        $crate::__define_error_munch!(
            [$($enum_meta)*] [$vis] [$name] [f]
            variants []
            display []
            source []
            from []
            rest { $($body)* }
        );
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! __define_error_munch {
    // Base case: emit enum, Display, Error, and From impls.
    (
        [$($em:meta)*] [$vis:vis] [$name:ident] [$f:ident]
        variants [ $($variants:tt)* ]
        display  [ $($display:tt)* ]
        source   [ $($source:tt)* ]
        from     [ $($from:tt)* ]
        rest     {}
    ) => {
        $(#[$em])*
        #[derive(Debug)]
        $vis enum $name {
            $($variants)*
        }

        impl ::core::fmt::Display for $name {
            fn fmt(&self, $f: &mut ::core::fmt::Formatter<'_>) -> ::core::fmt::Result {
                match self {
                    $($display)*
                }
            }
        }

        impl ::std::error::Error for $name {
            fn source(&self) -> ::core::option::Option<&(dyn ::std::error::Error + 'static)> {
                #[allow(unreachable_patterns)]
                match self {
                    $($source)*
                    _ => ::core::option::Option::None,
                }
            }
        }

        $($from)*
    };

    // #[from] #[msg("...")] Variant(Ty)
    (
        [$($em:meta)*] [$vis:vis] [$name:ident] [$f:ident]
        variants [ $($variants:tt)* ]
        display  [ $($display:tt)* ]
        source   [ $($source:tt)* ]
        from     [ $($from:tt)* ]
        rest     { #[from] #[msg($fmt:literal)] $v:ident ( $ty:ty ) $(, $($rest:tt)*)? }
    ) => {
        $crate::__define_error_munch!(
            [$($em)*] [$vis] [$name] [$f]
            variants [ $($variants)* $v($ty), ]
            display  [ $($display)* $name::$v(_0) => ::core::write!($f, $fmt, _0), ]
            source   [ $($source)* $name::$v(e) => ::core::option::Option::Some(e), ]
            from     [ $($from)* impl ::core::convert::From<$ty> for $name { fn from(e: $ty) -> Self { $name::$v(e) } } ]
            rest     { $($($rest)*)? }
        );
    };

    // #[from] Variant(Ty) — transparent Display + source() + From<Ty>
    (
        [$($em:meta)*] [$vis:vis] [$name:ident] [$f:ident]
        variants [ $($variants:tt)* ]
        display  [ $($display:tt)* ]
        source   [ $($source:tt)* ]
        from     [ $($from:tt)* ]
        rest     { #[from] $v:ident ( $ty:ty ) $(, $($rest:tt)*)? }
    ) => {
        $crate::__define_error_munch!(
            [$($em)*] [$vis] [$name] [$f]
            variants [ $($variants)* $v($ty), ]
            display  [ $($display)* $name::$v(e) => ::core::fmt::Display::fmt(e, $f), ]
            source   [ $($source)* $name::$v(e) => ::core::option::Option::Some(e), ]
            from     [ $($from)* impl ::core::convert::From<$ty> for $name { fn from(e: $ty) -> Self { $name::$v(e) } } ]
            rest     { $($($rest)*)? }
        );
    };

    // #[msg("...")] Variant { field: Ty, ... }
    (
        [$($em:meta)*] [$vis:vis] [$name:ident] [$f:ident]
        variants [ $($variants:tt)* ]
        display  [ $($display:tt)* ]
        source   [ $($source:tt)* ]
        from     [ $($from:tt)* ]
        rest     { #[msg($fmt:literal)] $v:ident { $($field:ident : $fty:ty),* $(,)? } $(, $($rest:tt)*)? }
    ) => {
        $crate::__define_error_munch!(
            [$($em)*] [$vis] [$name] [$f]
            variants [ $($variants)* $v { $($field: $fty),* }, ]
            display  [ $($display)* $name::$v { $($field),* } => ::core::write!($f, $fmt), ]
            source   [ $($source)* ]
            from     [ $($from)* ]
            rest     { $($($rest)*)? }
        );
    };

    // #[msg("...")] Variant(Ty)
    (
        [$($em:meta)*] [$vis:vis] [$name:ident] [$f:ident]
        variants [ $($variants:tt)* ]
        display  [ $($display:tt)* ]
        source   [ $($source:tt)* ]
        from     [ $($from:tt)* ]
        rest     { #[msg($fmt:literal)] $v:ident ( $ty:ty ) $(, $($rest:tt)*)? }
    ) => {
        $crate::__define_error_munch!(
            [$($em)*] [$vis] [$name] [$f]
            variants [ $($variants)* $v($ty), ]
            display  [ $($display)* $name::$v(_0) => ::core::write!($f, $fmt, _0), ]
            source   [ $($source)* ]
            from     [ $($from)* ]
            rest     { $($($rest)*)? }
        );
    };

    // #[msg("...")] Variant
    (
        [$($em:meta)*] [$vis:vis] [$name:ident] [$f:ident]
        variants [ $($variants:tt)* ]
        display  [ $($display:tt)* ]
        source   [ $($source:tt)* ]
        from     [ $($from:tt)* ]
        rest     { #[msg($fmt:literal)] $v:ident $(, $($rest:tt)*)? }
    ) => {
        $crate::__define_error_munch!(
            [$($em)*] [$vis] [$name] [$f]
            variants [ $($variants)* $v, ]
            display  [ $($display)* $name::$v => ::core::fmt::Formatter::write_str($f, $fmt), ]
            source   [ $($source)* ]
            from     [ $($from)* ]
            rest     { $($($rest)*)? }
        );
    };
}

#[cfg(test)]
mod tests {
    use std::error::Error as _;

    define_error! {
        pub enum SampleError {
            #[msg("at {path}: {message}")]
            At { path: String, message: String },
            #[msg("bad value: {0}")]
            Bad(&'static str),
            #[msg("timed out")]
            Timeout,
            #[from]
            Io(std::io::Error),
        }
    }

    #[test]
    fn formats_and_chains_sources() {
        let e = SampleError::At { path: "a/b".into(), message: "denied".into() };
        assert_eq!(e.to_string(), "at a/b: denied");
        assert!(e.source().is_none());

        assert_eq!(SampleError::Bad("x").to_string(), "bad value: x");
        assert_eq!(SampleError::Timeout.to_string(), "timed out");

        let io_err = std::io::Error::new(std::io::ErrorKind::NotFound, "missing");
        let wrapped: SampleError = io_err.into();
        assert!(wrapped.to_string().contains("missing"));
        assert!(wrapped.source().is_some());
    }
}
