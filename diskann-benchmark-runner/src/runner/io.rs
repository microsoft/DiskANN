/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//--------//
// Source //
//--------//

/// Where structured JSON is loaded from.
#[derive(Debug)]
#[non_exhaustive]
pub enum Source<'a> {
    /// Load from a file.
    File(&'a std::path::Path),
    /// Use an already loaded value.
    Value(&'a serde_json::Value),
}

impl Source<'_> {
    /// An internal `Clone` method to avoid committing to `Clone` on the public enum.
    pub(crate) fn internal_clone(&self) -> Self {
        match self {
            Self::File(path) => Self::File(path),
            Self::Value(value) => Self::Value(value),
        }
    }

    /// Attempt to load and deserialize from this source.
    pub(crate) fn load<T>(&self) -> anyhow::Result<T>
    where
        T: for<'a> serde::Deserialize<'a>,
    {
        match self {
            Self::File(path) => crate::internal::load_from_disk(path),
            Self::Value(value) => crate::internal::from_value(value),
        }
    }

    /// Return a diagnostic to help when there's an error.
    ///
    /// For files, this prints "file \"file/name\"". For values, this prints "direct value".
    pub(crate) fn diagnostic(&self) -> Diagnostic<'_> {
        match self {
            Self::File(path) => Diagnostic::File(path.display()),
            Self::Value(_) => Diagnostic::Value,
        }
    }
}

/// Describes a [`Source`] in error messages.
pub(crate) enum Diagnostic<'a> {
    File(std::path::Display<'a>),
    Value,
}

impl std::fmt::Display for Diagnostic<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::File(display) => write!(f, "file \"{}\"", display),
            Self::Value => f.write_str("direct value"),
        }
    }
}

//------//
// Sink //
//------//

/// Where structured results are written.
#[derive(Debug)]
#[non_exhaustive]
pub enum Sink<'a> {
    /// Discard. Results are only available in memory.
    Null,
    /// Write to this file, replacing any existing contents.
    File(&'a std::path::Path),
}

impl Sink<'_> {
    /// An internal `Clone` method to avoid committing to `Clone` on the public enum.
    pub(crate) fn internal_clone(&self) -> Self {
        match self {
            Self::Null => Self::Null,
            Self::File(path) => Self::File(path),
        }
    }
}
