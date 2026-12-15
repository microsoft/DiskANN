/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

pub mod index;
pub mod provider;
pub mod region;
pub mod split;
pub mod traits;

#[cfg(any(test, feature = "testing"))]
pub mod test;

pub use index::{
    Config, ConfigError, InsertStats, ReassignCount, SearchStats, insert_batch, search,
};
