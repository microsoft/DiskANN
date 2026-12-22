/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Disk index builders and related functionality.
pub mod backend;
pub mod build;
pub(crate) mod core;

mod inmem_builder;

#[cfg(feature = "pipnn")]
pub mod pipnn;

#[cfg(test)]
mod tests;
