/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Callback outputs shared by query-local scoring accessors and post-processors.

use crate::ANNResult;

/// A score or a fallible score accepted by the scoring adapters.
///
/// Existing callbacks can return `f32` (or `Option<f32>` for retention).
/// Metadata providers that can fail should return the corresponding [`ANNResult`]
/// instead. An error aborts the search; it is not treated as missing metadata.
pub trait IntoScore<T> {
    /// Convert a callback output without discarding a scoring error.
    ///
    /// # Errors
    ///
    /// Preserves an error returned by a fallible callback.
    fn into_score(self) -> ANNResult<T>;
}

impl IntoScore<f32> for f32 {
    fn into_score(self) -> ANNResult<f32> {
        Ok(self)
    }
}

impl IntoScore<Option<f32>> for Option<f32> {
    fn into_score(self) -> ANNResult<Option<f32>> {
        Ok(self)
    }
}

impl<T> IntoScore<T> for ANNResult<T> {
    fn into_score(self) -> ANNResult<T> {
        self
    }
}
