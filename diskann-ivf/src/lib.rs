/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Online, in-memory inverted-file (IVF) indexing for DiskANN.

mod ids;
pub mod partition;
pub mod store;

pub use ids::{ListId, PointId};
