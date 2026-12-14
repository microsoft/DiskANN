/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use diskann_benchmark_runner::{self as dbr};

mod benchmark;

mod full;
mod quantized;

mod common;

/// The [`diskann_inmem::Index`] used throughout inmem benchmarks.
type Index<R> = diskann_inmem::Index<R, u32>;

//--------------//
// Registration //
//--------------//

pub(crate) fn register_benchmarks(registry: &mut dbr::Registry) -> anyhow::Result<()> {
    full::register_benchmarks(registry)?;
    quantized::register_benchmarks(registry)?;
    Ok(())
}
