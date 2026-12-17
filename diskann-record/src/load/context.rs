/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Load-side context, object, array, and side-car reader.
//!
//! [`Context`] is the cheap, clonable handle threaded through every
//! [`super::Load::load`] / [`super::Loadable::load`] impl. From a [`Context`], loaders
//! ask:
//!
//! * [`Context::as_object`] / [`Object::field`] for nested records.
//! * [`Context::as_array`] / [`Array::iter`] for sequences.
//! * [`Context::as_str`] / [`Context::as_number`] / [`Context::as_bool`] / [`Context::is_null`] for scalars.
//! * [`Object::read`] for side-car artifacts referenced by a
//!   [`save::Handle`].
//!
//! [`Reader`] implements [`std::io::Read`] and [`std::io::Seek`] over a side-car
//! artifact, regardless of the provider's backing store.

use std::io::{BufReader, Seek, SeekFrom};

use crate::{
    Number, Version,
    load::{Loadable, Result, ValueLoader, error},
    save,
};

/// The backing store for a load operation.
///
/// A `LoadContext` supplies the root manifest [`save::Value`] ([`LoadContext::value`])
/// and resolves side-car artifacts referenced by handles ([`LoadContext::read`]). The
/// concrete implementations live under `crate::backend`: a disk-backed context (under
/// the `disk` feature) and an in-memory context. Alternative implementations (e.g. a
/// virtual filesystem) can be supplied for testing.
///
/// The [`load`](super::load) entry point and [`Context`] / [`Object`] / `Array`
/// borrow this as an object-safe `&dyn LoadContext`, keeping the load tree independent
/// of the concrete backend type.
pub(crate) trait LoadContext {
    /// The root value of the manifest.
    ///
    /// # Errors
    ///
    /// Returns [`Error`](crate::load::Error) if the root value cannot be produced.
    fn value(&self) -> Result<&save::Value<'_>>;

    /// Open the side-car artifact identified by `key` for reading.
    ///
    /// # Errors
    ///
    /// Returns [`error::Kind::MissingFile`] if the file is not registered with this
    /// context or if `key` escapes the manifest directory.
    fn read(&self, key: &str) -> Result<Reader<'_>>;
}

/// The backend-specific half of a [`Reader`].
///
/// Each [`LoadContext`] implementation supplies its own `ReaderInner` (e.g. an in-memory
/// cursor or an on-disk file). The blanket impl covers any type that is both
/// [`std::io::Read`] and [`std::io::Seek`].
pub(crate) trait ReaderInner: std::io::Read + std::io::Seek {}

impl<T> ReaderInner for T where T: std::io::Read + std::io::Seek {}

/// A borrowed reader over a side-car artifact.
///
/// Produced by [`Object::read`]. Implements [`std::io::Read`] and [`std::io::Seek`] over
/// whatever backing store the `LoadContext` provides, so non-file-backed providers
/// (like an in-memory byte buffer) can supply an arbitrary seekable reader.
pub struct Reader<'a> {
    io: BufReader<Box<dyn ReaderInner + 'a>>,
}

impl<'a> Reader<'a> {
    /// Build a reader over an arbitrary borrowed [`ReaderInner`] source.
    ///
    /// Used by [`LoadContext`] implementations to expose a side-car artifact backed by a
    /// file or an in-memory [`std::io::Cursor`].
    pub(crate) fn new<T>(io: T) -> Self
    where
        T: ReaderInner + 'a,
    {
        Self {
            io: BufReader::new(Box::new(io)),
        }
    }
}

impl std::io::Read for Reader<'_> {
    // Required method
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.io.read(buf)
    }

    // Provided methods
    fn read_vectored(&mut self, bufs: &mut [std::io::IoSliceMut<'_>]) -> std::io::Result<usize> {
        self.io.read_vectored(bufs)
    }
    fn read_to_end(&mut self, buf: &mut Vec<u8>) -> std::io::Result<usize> {
        self.io.read_to_end(buf)
    }
    fn read_to_string(&mut self, buf: &mut String) -> std::io::Result<usize> {
        self.io.read_to_string(buf)
    }
    fn read_exact(&mut self, buf: &mut [u8]) -> std::io::Result<()> {
        self.io.read_exact(buf)
    }
}

impl std::io::Seek for Reader<'_> {
    fn seek(&mut self, pos: std::io::SeekFrom) -> std::io::Result<u64> {
        self.io.seek(pos)
    }
    fn rewind(&mut self) -> std::io::Result<()> {
        self.io.rewind()
    }
    fn stream_position(&mut self) -> std::io::Result<u64> {
        self.io.stream_position()
    }
    fn seek_relative(&mut self, offset: i64) -> std::io::Result<()> {
        self.io.seek_relative(offset)
    }
}

///////////////////////
// User facing types //
///////////////////////

/// A cheap, clonable handle threaded through every load impl.
///
/// Loaders use the `as_*` accessors to peek at the underlying [`save::Value`] kind
/// (e.g. [`Context::as_object`], [`Context::as_array`], [`Context::as_str`]) and
/// [`Context::load`] to recursively deserialize a nested value into a concrete type.
#[derive(Clone)]
pub struct Context<'a> {
    inner: &'a dyn LoadContext,
    value: &'a save::Value<'a>,
}

impl<'a> Context<'a> {
    pub(super) fn new(inner: &'a dyn LoadContext, value: &'a save::Value<'a>) -> Self {
        Self { inner, value }
    }

    fn context(&self) -> &'a dyn LoadContext {
        self.inner
    }

    /// Recursively deserialize the underlying value into a `T`.
    ///
    /// Equivalent to calling `T::load(self.clone())`. Use this from inner loaders that
    /// want to delegate to another [`Loadable`].
    pub fn load<T>(&self) -> Result<T>
    where
        T: Loadable<'a>,
    {
        T::load(self.clone())
    }

    /// Deserialize this value using caller-supplied settings or resources.
    ///
    /// The result may borrow from this context for `'a`; errors from the
    /// loader are propagated unchanged.
    pub fn load_with<L>(&self, loader: L) -> Result<L::Value>
    where
        L: ValueLoader<'a>,
    {
        loader.load(self.clone())
    }

    /// Returns `Some(Object)` if the value is a versioned object, else `None`.
    pub fn as_object(&self) -> Option<Object<'a>> {
        match self.value {
            save::Value::Object(versioned) => {
                let object = Object {
                    inner: self.inner,
                    record: versioned.record(),
                    version: versioned.version(),
                };
                Some(object)
            }
            _ => None,
        }
    }

    /// Returns `Some(s)` if the value is a string, else `None`.
    pub fn as_str(&self) -> Option<&'a str> {
        match self.value {
            save::Value::String(s) => Some(s),
            _ => None,
        }
    }

    /// Returns `Some(Array)` if the value is an array, else `None`.
    pub fn as_array(&self) -> Option<Array<'a>> {
        match self.value {
            save::Value::Array(array) => Some(Array::new(self.context(), array)),
            _ => None,
        }
    }

    /// Returns `Some(Number)` if the value is numeric, else `None`.
    ///
    /// Use the conversion methods on [`Number`] (e.g. `as_u32`, `as_i64`) to narrow to
    /// the target Rust type; out-of-range conversions return `None` and should be
    /// surfaced as [`error::Kind::NumberOutOfRange`].
    pub fn as_number(&self) -> Option<Number> {
        match self.value {
            save::Value::Number(number) => Some(*number),
            _ => None,
        }
    }

    /// Returns `Some(b)` if the value is a boolean, else `None`.
    pub fn as_bool(&self) -> Option<bool> {
        match self.value {
            save::Value::Bool(value) => Some(*value),
            _ => None,
        }
    }

    /// Returns `true` if the value is null.
    ///
    /// Used by [`Loadable`] impls for [`Option<T>`] to detect the absent variant.
    pub fn is_null(&self) -> bool {
        matches!(self.value, save::Value::Null)
    }

    pub(crate) fn as_handle(&self) -> Option<&save::Handle> {
        match self.value {
            save::Value::Handle(handle) => Some(handle),
            _ => None,
        }
    }
}

/// A versioned record reached through [`Context::as_object`].
///
/// `Object` is the entry point for record-based deserialization: it exposes the schema
/// version via [`Object::version`], the user keys via [`Object::keys`], typed field
/// extraction via [`Object::field`] (and the [`load_fields!`](crate::load_fields)
/// macro), and side-car artifact access via [`Object::read`].
pub struct Object<'a> {
    inner: &'a dyn LoadContext,
    record: &'a save::Record<'a>,
    version: Version,
}

impl<'a> Object<'a> {
    /// The schema [`Version`] recorded in the manifest for this object.
    pub fn version(&self) -> Version {
        self.version
    }

    /// Iterate over the user keys of this record. Reserved keys (`$version`,
    /// `$handle`) are tracked separately and never appear here.
    pub fn keys(&self) -> save::Keys<'_, 'a> {
        self.record.keys()
    }

    /// Number of user keys in this record.
    pub fn len(&self) -> usize {
        self.record.len()
    }

    /// Whether this record has no user keys.
    pub fn is_empty(&self) -> bool {
        self.record.is_empty()
    }

    /// Return the sole user key of this record, used by enum loaders to dispatch
    /// to a variant arm. Errors with a recoverable [`error::Kind::TypeMismatch`]
    /// if the record has zero or multiple user keys (i.e. the wire shape does
    /// not look like an enum).
    pub fn single_key(&self) -> Result<&str> {
        let mut keys = self.record.keys();
        let Some(first) = keys.next() else {
            return Err(error::Kind::TypeMismatch.into());
        };
        if keys.next().is_some() {
            return Err(error::Kind::TypeMismatch.into());
        }
        Ok(first)
    }

    /// Read the tag and payload of a single-key enum record. Returns the same
    /// shape errors as [`Self::single_key`].
    pub fn variant(&self) -> Result<(&str, Context<'a>)> {
        let tag = self.single_key()?;
        Ok((tag, self.child(tag)?))
    }

    /// Descend into the raw [`Context`] for `key`, without imposing a type.
    /// Useful for enum variants whose payload is itself an [`Object`], an array,
    /// or any other [`save::Value`]. Returns [`error::Kind::MissingField`] when
    /// the key is absent.
    pub fn child(&self, key: &str) -> Result<Context<'a>> {
        match self.record.get(key) {
            Some(value) => Ok(Context::new(self.context(), value)),
            None => Err(error::Kind::MissingField.into()),
        }
    }

    /// Extract the value under `key` and deserialize it into a `T`.
    ///
    /// This is the typed counterpart to [`Object::child`] and the primitive used by the
    /// [`load_fields!`](crate::load_fields) macro.
    ///
    /// # Errors
    ///
    /// Returns [`error::Kind::MissingField`] if the key is absent. Errors raised by
    /// `T::load` (e.g. [`error::Kind::TypeMismatch`]) are propagated unchanged.
    pub fn field<T>(&self, key: &str) -> Result<T>
    where
        T: Loadable<'a>,
    {
        self.child(key)?.load()
    }

    /// Deserialize the field under `key` using caller-supplied settings or resources.
    ///
    /// # Errors
    ///
    /// Returns [`error::Kind::MissingField`] if the key is absent; errors from the
    /// loader are propagated unchanged.
    pub fn field_with<L>(&self, key: &str, loader: L) -> Result<L::Value>
    where
        L: ValueLoader<'a>,
    {
        self.child(key)?.load_with(loader)
    }

    /// Open the side-car artifact identified by `handle` for reading.
    ///
    /// The handle must have been previously written through the matching
    /// [`save::Context::write`](super::save::Context::write) call and embedded in this
    /// record. Returns [`error::Kind::MissingFile`] if the file is not registered in the
    /// manifest or if the handle attempts to escape the manifest directory.
    pub fn read(&self, handle: &save::Handle) -> Result<Reader<'_>> {
        self.inner.read(handle.as_str())
    }

    /// Open the artifact referenced by the handle stored under `key`.
    ///
    /// # Errors
    ///
    /// Returns [`error::Kind::MissingField`] for an absent field and [`error::Kind::TypeMismatch`]
    /// for a non-handle value. Errors from [`Self::read`] are propagated unchanged.
    pub fn read_field(&self, key: &str) -> Result<Reader<'_>> {
        let field = self.child(key)?;
        self.read(field.as_handle().ok_or(error::Kind::TypeMismatch)?)
    }

    /// Open a field's artifact only if its total length is `expected_bytes`.
    /// On success, the reader is positioned at byte zero; no payload is read.
    ///
    /// # Errors
    ///
    /// In addition to [`Self::read_field`] errors, a length mismatch or a failed seek
    /// (including rewind) is a critical error.
    pub fn read_field_exact(&self, key: &str, expected_bytes: u64) -> Result<Reader<'_>> {
        let mut reader = self.read_field(key)?;
        let actual = reader.seek(SeekFrom::End(0))?;
        if actual != expected_bytes {
            return Err(error::Error::message(format!(
                "{key} artifact has {actual} bytes, expected {expected_bytes}"
            )));
        }
        reader.rewind()?;
        Ok(reader)
    }

    fn context(&self) -> &'a dyn LoadContext {
        self.inner
    }
}

/// A homogeneous sequence of values reached through [`Context::as_array`].
///
/// Backed by a borrowed `&[Value]`. Use [`Array::iter`] to walk the elements; each
/// item is yielded as a [`Context`] that can be further deserialized via
/// [`Context::load`].
pub struct Array<'a> {
    inner: &'a dyn LoadContext,
    array: &'a [save::Value<'a>],
}

impl<'a> Array<'a> {
    fn new(inner: &'a dyn LoadContext, array: &'a [save::Value<'a>]) -> Self {
        Self { inner, array }
    }

    /// Number of elements in the array.
    pub fn len(&self) -> usize {
        self.array.len()
    }

    /// Returns `true` if the array is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Iterate over the elements, each as a [`Context`] ready for further deserialization.
    pub fn iter(&self) -> Iter<'a> {
        Iter::new(self.context(), self.array.iter())
    }

    fn context(&self) -> &'a dyn LoadContext {
        self.inner
    }
}

/// Iterator returned by [`Array::iter`].
pub struct Iter<'a> {
    inner: &'a dyn LoadContext,
    iter: std::slice::Iter<'a, save::Value<'a>>,
}

impl<'a> Iter<'a> {
    fn new(inner: &'a dyn LoadContext, iter: std::slice::Iter<'a, save::Value<'a>>) -> Self {
        Self { inner, iter }
    }
}

impl<'a> Iterator for Iter<'a> {
    type Item = Context<'a>;
    fn next(&mut self) -> Option<Self::Item> {
        self.iter
            .next()
            .map(|value| Context::new(self.inner, value))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.iter.size_hint()
    }
}

impl ExactSizeIterator for Iter<'_> {}

#[cfg(test)]
mod tests {
    use std::marker::PhantomData;

    use super::*;

    #[test]
    fn tuple_round_trips_and_rejects_wrong_lengths() {
        let value = (u64::MAX, "external-id".to_owned());
        let memory = save::save_to_memory(&value).unwrap();
        let restored: (u64, String) = crate::load::load_from_memory(&memory).unwrap();
        assert_eq!(restored, value);

        for values in [vec![], vec![1u32], vec![1, 2, 3]] {
            let memory = save::save_to_memory(&values).unwrap();
            let error = crate::load::load_from_memory::<(u32, u32)>(&memory).unwrap_err();
            assert!(error.is_recoverable());
            assert!(
                error
                    .to_string()
                    .contains(error::Kind::TypeMismatch.as_str())
            );
        }
    }

    /// Minimal [`LoadContext`] used to anchor a [`Context`] in tests; the `Object`
    /// methods under test never touch the context's `value` / `read` operations.
    struct TestContext;

    #[test]
    fn load_fields_preserves_error_kind_and_names_the_field() {
        fn decode(object: Object<'_>) -> crate::load::Result<(u8, u8)> {
            crate::load_fields!(object, [first: u8, second]);
            Ok((first, second))
        }

        let mut record = save::Record::empty();
        record.insert("first", 256u32).unwrap();
        let value = record.into_value(crate::Version::new(0, 1));
        let object = Context::new(&TestContext, &value).as_object().unwrap();
        let err = decode(object).unwrap_err();
        assert!(!err.is_recoverable());
        assert!(
            err.to_string()
                .contains("while deserializing field \"first\"")
        );
        assert!(
            err.to_string()
                .contains(error::Kind::NumberOutOfRange.as_str())
        );

        let mut record = save::Record::empty();
        record.insert("first", 1u32).unwrap();
        let value = record.into_value(crate::Version::new(0, 1));
        let object = Context::new(&TestContext, &value).as_object().unwrap();
        let err = decode(object).unwrap_err();
        assert!(err.is_recoverable());
        assert!(
            err.to_string()
                .contains("while deserializing field \"second\"")
        );
        assert!(err.to_string().contains(error::Kind::MissingField.as_str()));
    }

    #[test]
    fn object_loaders_dispatch_each_node_independently() {
        use crate::load::Loader;

        struct Parent;
        struct Child(String);

        impl Loader<'_> for Parent {
            type Value = String;
            const VERSION: Version = Version::new(1, 0);

            fn load(self, object: Object<'_>) -> Result<String> {
                object.field_with("child", Child("prefix:".into()))
            }
        }

        impl Loader<'_> for Child {
            type Value = String;
            const VERSION: Version = Version::new(2, 0);

            fn load(self, object: Object<'_>) -> Result<String> {
                Ok(self.0 + object.field::<&str>("name")?)
            }

            fn load_legacy(self, object: Object<'_>) -> Result<String> {
                if object.version() != Version::new(1, 0) {
                    return Err(error::Kind::UnknownVersion.into());
                }
                Ok(self.0 + object.field::<&str>("old_name")?)
            }
        }

        for (version, field) in [(Child::VERSION, "name"), (Version::new(1, 0), "old_name")] {
            let mut child = save::Record::empty();
            child.insert(field, "value").unwrap();
            let mut record = save::Record::empty();
            record.insert("child", child.into_value(version)).unwrap();
            let value = record.into_value(Parent::VERSION);
            let context = Context::new(&TestContext, &value);
            assert_eq!(context.load_with(Parent).unwrap(), "prefix:value");
        }

        let mut record = save::Record::empty();
        record.insert("child", 1u32).unwrap();
        let value = record.into_value(Child::VERSION);
        let context = Context::new(&TestContext, &value);
        assert!(!context.load_with(Parent).unwrap_err().is_recoverable());
        let scalar = context.as_object().unwrap().child("child").unwrap();
        assert!(scalar.load_with(Parent).unwrap_err().is_recoverable());
    }

    #[test]
    fn variant_requires_one_tag_and_a_typed_payload() {
        assert!(save::Record::variant("$reserved", ()).is_err());
        let version = Version::new(0, 1);
        let mut multiple = save::Record::variant("All", ()).unwrap();
        multiple.insert("None", ()).unwrap();
        for record in [save::Record::empty(), multiple] {
            let value = record.into_value(version);
            let object = Context::new(&TestContext, &value).as_object().unwrap();
            assert!(object.variant().err().unwrap().is_recoverable());
        }

        let value = save::Record::variant("Max", 3u32)
            .unwrap()
            .into_value(version);
        let object = Context::new(&TestContext, &value).as_object().unwrap();
        let (tag, payload) = object.variant().unwrap();
        assert_eq!(tag, "Max");
        assert_eq!(payload.load::<u32>().unwrap(), 3);
        assert!(payload.load::<()>().unwrap_err().is_recoverable());
    }

    impl LoadContext for TestContext {
        fn value(&self) -> Result<&save::Value<'_>> {
            unimplemented!("not exercised by Object accessor tests")
        }

        fn read(&self, _key: &str) -> Result<Reader<'_>> {
            unimplemented!("not exercised by Object accessor tests")
        }
    }

    // Test: A loader that appends loaded strings to a vector.
    struct Append<'r>(&'r mut Vec<String>);

    impl ValueLoader<'_> for Append<'_> {
        type Value = ();

        fn load(self, context: Context<'_>) -> Result<Self::Value> {
            self.0.push(context.load()?);
            Ok(())
        }
    }

    struct Fail(error::Error);

    impl ValueLoader<'_> for Fail {
        type Value = ();

        fn load(self, _: Context<'_>) -> Result<Self::Value> {
            Err(self.0)
        }
    }

    #[test]
    fn loaders_fill_existing_values_from_context_and_fields() {
        let mut record = save::Record::empty();
        record
            .insert("name", save::Value::String("example".into()))
            .unwrap();
        let value = record.into_value(Version::new(1, 0));
        let inner = TestContext;
        let object = Context::new(&inner, &value).as_object().unwrap();
        let mut names = Vec::new();

        object.field_with("name", Append(&mut names)).unwrap();
        let child = object.child("name").unwrap();
        child.load_with(Append(&mut names)).unwrap();
        let name: &str = child.load_with(PhantomData).unwrap();
        assert_eq!(name, "example");
        assert_eq!(names, ["example", "example"]);

        let err = object
            .field_with("missing", Append(&mut names))
            .unwrap_err();
        let kind = std::error::Error::source(&err)
            .unwrap()
            .downcast_ref::<error::Kind>();
        assert!(matches!(kind, Some(error::Kind::MissingField)));
        assert!(err.is_recoverable());
        assert_eq!(names.len(), 2);
    }

    #[test]
    fn loader_errors_are_propagated_unchanged() {
        let mut record = save::Record::empty();
        record.insert("field", save::Value::Null).unwrap();
        let value = record.into_value(Version::new(1, 0));
        let inner = TestContext;
        let context = Context::new(&inner, &value);
        let object = context.as_object().unwrap();

        for kind in [error::Kind::TypeMismatch, error::Kind::MissingFile] {
            let errors = [
                context.load_with(Fail(kind.into())).unwrap_err(),
                object.field_with("field", Fail(kind.into())).unwrap_err(),
            ];
            for err in errors {
                let actual = std::error::Error::source(&err)
                    .unwrap()
                    .downcast_ref::<error::Kind>()
                    .unwrap();
                assert_eq!(actual.as_str(), kind.as_str());
                assert_eq!(err.is_recoverable(), kind.is_recoverable());
            }
        }
    }

    #[test]
    fn ordinary_loading_uses_default_loader() {
        struct Text(String);

        #[derive(Default)]
        struct TextLoader {
            prefix: String,
        }

        impl ValueLoader<'_> for TextLoader {
            type Value = Text;

            fn load(mut self, context: Context<'_>) -> Result<Self::Value> {
                self.prefix.push_str(context.load::<&str>()?);
                Ok(Text(self.prefix))
            }
        }

        impl Loadable<'_> for Text {
            fn load(context: Context<'_>) -> Result<Self> {
                ValueLoader::load(TextLoader::default(), context)
            }
        }

        let value = save::Value::String("example".into());
        let inner = TestContext;
        let context = Context::new(&inner, &value);

        let ordinary: Text = context.load().unwrap();
        let adapted = context.load_with(PhantomData::<Text>).unwrap();
        let custom = context
            .load_with(TextLoader {
                prefix: "custom ".to_owned(),
            })
            .unwrap();

        assert_eq!(ordinary.0, "example");
        assert_eq!(adapted.0, ordinary.0);
        assert_eq!(custom.0, "custom example");
    }

    #[test]
    fn object_reports_populated_keys() {
        let mut record = save::Record::empty();
        record.insert("alpha", save::Value::Null).unwrap();
        record.insert("beta", save::Value::Bool(true)).unwrap();
        let value = record.into_value(Version::new(1, 0));

        let inner = TestContext;
        let object = Context::new(&inner, &value)
            .as_object()
            .expect("a versioned object value must yield an Object");

        assert_eq!(object.len(), 2);
        assert!(!object.is_empty());
        let mut keys: Vec<&str> = object.keys().collect();
        keys.sort_unstable();
        assert_eq!(keys, ["alpha", "beta"]);
    }

    #[test]
    fn object_reports_empty_record() {
        let value = save::Record::empty().into_value(Version::new(1, 0));

        let inner = TestContext;
        let object = Context::new(&inner, &value)
            .as_object()
            .expect("a versioned object value must yield an Object");

        assert_eq!(object.len(), 0);
        assert!(object.is_empty());
        assert_eq!(object.keys().count(), 0);
    }
}
