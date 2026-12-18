/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! A moderately functional utility for making simple benchmarking CLI applications.

pub mod benchmark;
mod checker;
mod features;
mod internal;
mod jobs;
mod result;

// NOTE: If this module becomes public, revisit the `Results` reexport in `testing`.
mod runner;

pub mod app;
pub mod files;
pub mod input;
pub mod output;
pub mod registry;
pub mod report;
pub mod utils;

pub use app::App;
pub use benchmark::Benchmark;
pub use checker::Checker;
pub use features::Features;
pub use input::Input;
pub use output::Output;
pub use registry::{Registry, RegistryError};
pub use result::Checkpoint;

#[cfg(any(test, feature = "test-app"))]
pub mod test;

#[cfg(any(test, feature = "testing"))]
#[doc(hidden)]
pub mod testing;

#[cfg(any(test, feature = "ux-tools"))]
#[doc(hidden)]
pub mod ux;
