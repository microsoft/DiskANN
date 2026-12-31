/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::future::Future;

use super::{StorageReadProvider, StorageWriteProvider};

/// A general trait for saving `self` to disk.
///
/// The generic parameter `T` is used to allow types to require arbitrary associated
/// metadata in order to successfully save themselves.
///
/// Additionally, types may overload the auxiliary state to customize semantics.
///
/// See also: [`LoadWith`].
pub trait SaveWith<T> {
    /// The return type upon successful saving. This is often (but is not required to be)
    /// the number of bytes written to disk.
    type Ok: Send;

    /// The error type if serialization is unsuccessful.
    type Error: std::error::Error + Send;

    /// Safe `self` to disk using `provider` for IO-related needs. Argument `auxiliary`
    /// can be arbitrary metadata required for a successful operation, such as file paths.
    fn save_with<P>(
        &self,
        provider: &P,
        auxiliary: &T,
    ) -> impl Future<Output = Result<Self::Ok, Self::Error>> + Send
    where
        P: StorageWriteProvider;
}

/// A general trait for loading `self` from disk.
///
/// The generic parameter `T` is used to allow types to require arbitrary associated
/// metadata in order to successfully load themselves.
///
/// Additionally, types may overload the auxiliary state to customize semantics.
///
/// See also: [`SaveWith`].
pub trait LoadWith<T>: Sized {
    /// The error type if deserialization is unsuccessful.
    type Error: std::error::Error + Send;

    /// Load `self` form disk using `provider` for IO-related needs. Argument `auxiliary`
    /// can be arbitrary metadata required for a successful operation, such as file paths.
    fn load_with<P>(
        provider: &P,
        auxiliary: &T,
    ) -> impl Future<Output = Result<Self, Self::Error>> + Send
    where
        P: StorageReadProvider;
}
