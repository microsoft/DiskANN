/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! # Loading Records from Disk
//!
//! This module mirrors the [`super::save`] side. User types implement [`Load`] (or, for
//! primitive-like leaves, [`Loadable`]) and obtain an [`Object`] / [`Context`] from which
//! they extract individual fields and side-car artifacts.
//!
//! Implement [`Loader`] to supply runtime settings or resources for a versioned
//! record. Implement [`ValueLoader`] directly for other values, such as scalars and arrays.
//!
//! The generic entry point is `load`; `load_from_disk` (available under the `disk`
//! feature) is the disk-backed convenience wrapper that reads a manifest and dispatches
//! into the user type's [`Load`] impl.
//!
//! # Reading Records
//!
//! The [`load_fields!`](crate::load_fields) macro is the idiomatic way to extract a fixed
//! set of named fields from an [`Object`] into local bindings. It mirrors the structure
//! of [`save_fields!`](crate::save_fields).
//!
//! # Version Dispatch
//!
//! [`Load`] and [`Loader`] declare the version of the current object. A match
//! calls `load`; a mismatch calls `load_legacy`, which returns
//! [`error::Kind::UnknownVersion`] unless overridden. Children dispatch independently.
//!
//! # Recoverable vs. Critical Errors
//!
//! Load errors are tagged as recoverable or critical. Probing call sites that try
//! multiple loaders should only retry when [`Error::is_recoverable`] returns `true`. See
//! [`error::Kind::is_recoverable`] for the classification.

pub mod error;
pub use error::{Error, Result};

mod context;
pub(crate) use context::LoadContext;
pub use context::{Context, Object, Reader};

use std::marker::PhantomData;

#[cfg(feature = "disk")]
use std::path::Path;

use crate::{Version, save};

/// Deserialize a `T` from `context`.
///
/// This is the generic entry point: it asks `context` for its root value and threads a
/// [`Context`] borrowing `context` through `T`'s [`Loadable::load`] impl.
/// `load_from_disk` is the disk-backed convenience wrapper available under the `disk`
/// feature.
///
/// # Errors
///
/// Returns [`Error`] if the context cannot produce a root value or if `T`'s loader fails.
pub(crate) fn load<'a, T>(context: &'a dyn LoadContext) -> Result<T>
where
    T: Loadable<'a>,
{
    load_with(context, PhantomData::<T>)
}

/// Load the root value using caller-supplied settings or resources.
pub(crate) fn load_with<'a, L>(context: &'a dyn LoadContext, loader: L) -> Result<L::Value>
where
    L: ValueLoader<'a>,
{
    let value = context.value()?;
    loader.load(Context::new(context, value))
}

/// Reload a value from an in-memory context.
///
/// The result may borrow from `context`; keep the context alive for as long as those
/// borrows are used. The in-memory save never serializes the manifest through JSON.
///
/// # Errors
///
/// Returns [`Error`] if `context` cannot produce its root value or if `T`'s loader
/// fails.
pub fn load_from_memory<'a, T>(context: &'a crate::MemoryContext) -> Result<T>
where
    T: Loadable<'a>,
{
    load(context)
}

/// Reload a value from an in-memory context using caller-supplied settings or resources.
///
/// The result may borrow either from `context` or from resources owned by the loader.
///
/// # Errors
///
/// Returns [`Error`] if `context` cannot produce its root value or if the loader fails.
pub fn load_from_memory_with<'a, L>(
    context: &'a crate::MemoryContext,
    loader: L,
) -> Result<L::Value>
where
    L: ValueLoader<'a>,
{
    load_with(context, loader)
}

/// Reload a value previously written by [`save::save_to_disk`].
///
/// `metadata` is the manifest JSON path produced by the saver, and `dir` is the
/// directory holding any side-car artifacts.
///
/// # Errors
///
/// Returns [`Error`] if the manifest is missing or malformed, if a referenced artifact is
/// missing, or if a user [`Load`] impl fails (e.g. due to a version mismatch with no
/// upgrade path).
#[cfg(feature = "disk")]
pub fn load_from_disk<T>(metadata: &Path, dir: &Path) -> Result<T>
where
    T: for<'a> Loadable<'a>,
{
    let context = crate::backend::disk::DiskLoadContext::new(metadata, dir)?;
    load(&context)
}

/// Reload a saved value using caller-supplied settings or resources.
///
/// NOTE:: The loader must work for any metadata lifetime: the result cannot borrow from
/// the disk context (dropped before returning), but may borrow resources
/// supplied by the caller (which need not be `'static`).
///
/// # Errors
///
/// Returns the same manifest and artifact errors as [`load_from_disk`], or any error
/// returned by the loader.
#[cfg(feature = "disk")]
pub fn load_from_disk_with<L, T>(metadata: &Path, dir: &Path, loader: L) -> Result<T>
where
    L: for<'a> ValueLoader<'a, Value = T>,
{
    let context = crate::backend::disk::DiskLoadContext::new(metadata, dir)?;
    load_with(&context, loader)
}

/// Reconstruct a value using caller-supplied settings or resources.
///
/// For versioned records, implement [`Loader`] instead to get automatic
/// dispatch and a `ValueLoader` implementation.
pub trait ValueLoader<'a>: Sized {
    /// The value produced by this loader.
    type Value;

    /// Load from the supplied context, consuming this loader.
    fn load(self, context: Context<'a>) -> Result<Self::Value>;
}

/// The runtime counterpart of [`Load`]. Each loader owns its object's version,
/// independently of its parent and children.
pub trait Loader<'a>: Sized {
    /// The value produced by this loader.
    type Value;

    /// The schema version handled by [`Self::load`].
    const VERSION: Version;

    /// Reconstruct a record matching [`Self::VERSION`].
    fn load(self, object: Object<'a>) -> Result<Self::Value>;

    /// Handle a different version, rejecting unsupported versions by default.
    fn load_legacy(self, _: Object<'a>) -> Result<Self::Value> {
        Err(error::Kind::UnknownVersion.into())
    }
}

impl<'a, L: Loader<'a>> ValueLoader<'a> for L {
    type Value = L::Value;

    fn load(self, context: Context<'a>) -> Result<Self::Value> {
        let object = context.as_object().ok_or(error::Kind::TypeMismatch)?;
        if object.version() == L::VERSION {
            Loader::load(self, object)
        } else {
            self.load_legacy(object)
        }
    }
}

/// Load a [`Loadable`] type through [`ValueLoader`] without runtime settings.
impl<'a, T> ValueLoader<'a> for PhantomData<T>
where
    T: Loadable<'a>,
{
    type Value = T;

    fn load(self, context: Context<'a>) -> Result<Self::Value> {
        T::load(context)
    }
}

/// Implemented by user types that can be reloaded from a versioned [`Object`].
///
/// This is the symmetric counterpart to [`super::save::Save`]. Implementations describe
/// how to reconstruct `Self` from the manifest representation, and how to upgrade
/// records written by older schemas via [`Self::load_legacy`].
///
/// # Enums
///
/// Use [`Object::variant`] to dispatch on the tag and load its payload. Loading a
/// payload as `()` checks that it is null.
pub trait Load<'a>: Sized {
    /// The schema version this impl was written against.
    ///
    /// Compared with the manifest's version to choose between [`Self::load`] and
    /// [`Self::load_legacy`].
    const VERSION: Version;

    /// Reconstruct `Self` from an object whose `$version` matches [`Self::VERSION`].
    fn load(object: Object<'a>) -> Result<Self>;

    /// Reconstruct `Self` from an object whose `$version` does *not* match
    /// [`Self::VERSION`].
    ///
    /// Implementations may either upgrade the older record or refuse with
    /// [`error::Kind::UnknownVersion`] when no upgrade is possible.
    fn load_legacy(_: Object<'a>) -> Result<Self> {
        Err(error::Kind::UnknownVersion.into())
    }
}

/// Implemented by any value that can be deserialized from a [`Context`].
///
/// This is the bottom of the trait hierarchy and is implemented for the same set of
/// primitive-like types as [`super::save::Saveable`]. Most user types should implement
/// [`Load`] (which gets a [`Loadable`] impl for free via the blanket below) rather than
/// [`Loadable`] directly. A type whose shared load path lives in a [`Loader`] can
/// instead implement this trait directly by delegating to that loader with defaults.
pub trait Loadable<'a>: Sized {
    /// Deserialize `Self` from a [`Context`].
    fn load(context: Context<'a>) -> Result<Self>;
}

struct StaticLoader<T>(PhantomData<T>);

impl<'a, T: Load<'a>> Loader<'a> for StaticLoader<T> {
    type Value = T;
    const VERSION: Version = T::VERSION;

    fn load(self, object: Object<'a>) -> Result<T> {
        T::load(object)
    }

    fn load_legacy(self, object: Object<'a>) -> Result<T> {
        T::load_legacy(object)
    }
}

impl<'a, T: Load<'a>> Loadable<'a> for T {
    fn load(context: Context<'a>) -> Result<Self> {
        ValueLoader::load(StaticLoader::<T>(PhantomData), context)
    }
}

////////////
// Macros //
////////////

/// Extract a fixed set of named fields from an [`Object`] into local bindings.
///
/// Each name in the list becomes a `let` binding of the same name. An optional `: T`
/// suffix selects the [`Loadable`] target type; without it, type inference picks the
/// type from the surrounding context. Errors include the field name and retain their
/// original recoverability.
///
/// ```
/// # use diskann_record::{load, save};
/// # fn fields(object: load::Object<'_>) -> load::Result<(usize, String, save::Handle)> {
/// diskann_record::load_fields!(object, [
///     dim: usize,
///     label,                       // type inferred
///     vectors: save::Handle,
/// ]);
/// # Ok((dim, label, vectors))
/// # }
/// ```
#[macro_export]
macro_rules! load_fields {
    ($object:ident, [$($field:ident $(: $ty:ty)?),+ $(,)?]) => {
        $(
            let $field $(: $ty)? = $object.field(stringify!($field)).map_err(|err| {
                err.context(concat!("while deserializing field \"", stringify!($field), "\""))
            })?;
        )+
    };
}

///////////////
// Bootstrap //
///////////////

impl<'a> Loadable<'a> for &'a str {
    fn load(context: Context<'a>) -> Result<Self> {
        context
            .as_str()
            .ok_or_else(|| error::Kind::TypeMismatch.into())
    }
}

impl Loadable<'_> for String {
    fn load(context: Context<'_>) -> Result<Self> {
        context.load::<&str>().map(|s| s.into())
    }
}

impl Loadable<'_> for save::Handle {
    fn load(context: Context<'_>) -> Result<Self> {
        context
            .as_handle()
            .cloned()
            .ok_or_else(|| error::Kind::TypeMismatch.into())
    }
}

impl Loadable<'_> for () {
    fn load(context: Context<'_>) -> Result<Self> {
        context
            .is_null()
            .then_some(())
            .ok_or_else(|| error::Kind::TypeMismatch.into())
    }
}

impl Loadable<'_> for bool {
    fn load(context: Context<'_>) -> Result<Self> {
        context
            .as_bool()
            .ok_or_else(|| error::Kind::TypeMismatch.into())
    }
}

impl<'a, T> Loadable<'a> for Option<T>
where
    T: Loadable<'a>,
{
    fn load(context: Context<'a>) -> Result<Self> {
        if context.is_null() {
            Ok(None)
        } else {
            T::load(context).map(Some)
        }
    }
}

impl<'a, T> Loadable<'a> for Vec<T>
where
    T: Loadable<'a>,
{
    fn load(context: Context<'a>) -> Result<Self> {
        match context.as_array() {
            Some(array) => array.iter().map(T::load).collect(),
            None => Err((error::Kind::TypeMismatch).into()),
        }
    }
}

impl<'a, T: Loadable<'a>, U: Loadable<'a>> Loadable<'a> for (T, U) {
    fn load(context: Context<'a>) -> Result<Self> {
        let array = context.as_array().ok_or(error::Kind::TypeMismatch)?;
        if array.len() != 2 {
            return Err(error::Kind::TypeMismatch.into());
        }
        let mut values = array.iter();
        Ok((
            values.next().ok_or(error::Kind::TypeMismatch)?.load()?,
            values.next().ok_or(error::Kind::TypeMismatch)?.load()?,
        ))
    }
}

macro_rules! load_number {
    ($T:ty) => {
        impl Loadable<'_> for $T {
            fn load(context: Context<'_>) -> Result<Self> {
                match context.as_number() {
                    Some(n) => n.try_into().map_err(|_| error::Kind::NumberOutOfRange.into()),
                    None => Err((error::Kind::TypeMismatch).into()),
                }
            }
        }
    };
    ($($Ts:ty),+ $(,)?) => {
        $(load_number!($Ts);)+
    }
}

load_number!(u8, u16, u32, u64, usize, i8, i16, i32, i64, isize, f32, f64);

// NonZero* primitives are loaded by deserializing the inner numeric type and then
// validating it is non-zero. A zero value produces a `NumberOutOfRange` light error.
macro_rules! load_nonzero {
    ($T:ty, $Inner:ty) => {
        impl Loadable<'_> for $T {
            fn load(context: Context<'_>) -> Result<Self> {
                let inner: $Inner = context.load()?;
                <$T>::new(inner).ok_or_else(|| error::Kind::NumberOutOfRange.into())
            }
        }
    };
}

load_nonzero!(std::num::NonZeroU16, u16);
load_nonzero!(std::num::NonZeroU32, u32);
load_nonzero!(std::num::NonZeroU64, u64);
load_nonzero!(std::num::NonZeroUsize, usize);
