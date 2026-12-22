/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Concurrency configuration.

// Main driver
mod lifecycle;

pub use lifecycle::Config;
pub(crate) use lifecycle::{Exclusive, Layout, Lifecycle, Store};

// Unconditional
pub(crate) mod packed;
pub(crate) mod slots;

// Quantization
#[cfg(any(feature = "quantization", feature = "integration-test"))]
pub(super) mod intrusive;

#[cfg(feature = "quantization")]
pub(crate) mod cons;

#[cfg(feature = "quantization")]
pub(crate) mod optional;

#[cfg(any(test, feature = "quantization", feature = "integration-test"))]
pub(crate) mod simple;

// Integration Test
#[cfg(any(test, feature = "integration-test"))]
pub(crate) mod checked;
