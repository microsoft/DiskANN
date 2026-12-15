/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! A reference provider for the IVF index and its test cases.

pub use super::provider;

#[cfg(test)]
mod cases;

#[cfg(test)]
#[track_caller]
pub(super) fn assert_fails<T: std::fmt::Debug, E: std::fmt::Display>(
    result: Result<T, E>,
    expected: &str,
) {
    diskann_utils::assert_contains!(result.unwrap_err().to_string(), expected);
}
