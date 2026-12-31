/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Single-vector query preparation and scoring.

mod factory;
mod kernel;
mod prepared;

pub use factory::{DimTooLarge, build_minmax_query};
pub use prepared::MinMaxQuery;

/// A prepared query for 8-bit MinMax rows.
pub type MinMax8Query = MinMaxQuery<8>;
