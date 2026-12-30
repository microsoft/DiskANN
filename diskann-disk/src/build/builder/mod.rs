/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Disk index builders and related functionality.
mod backend;
mod build;
pub(crate) mod core;

mod inmem_builder;

#[cfg(feature = "pipnn")]
pub(super) mod pipnn;

#[cfg(test)]
mod tests;

pub use build::DiskIndexBuilder;
