/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use diskann_benchmark_runner::Registry;

#[cfg(feature = "bftree")]
mod bftree;

#[cfg(feature = "inmem2")]
mod inmem2;

pub(crate) fn register_benchmarks(registry: &mut Registry) -> anyhow::Result<()> {
    #[cfg(feature = "inmem2")]
    inmem2::register_benchmarks(registry)?;

    #[cfg(not(feature = "inmem2"))]
    {
        let features = diskann_benchmark_runner::Features::new("inmem2");

        let benches = [
            (
                "inmem2-fp-bigann-stream",
                "Streaming runs using `diskann-inmem`",
            ),
            (
                "inmem2-fp-static",
                "Index build and search using `diskann-inmem` (full precison)",
            ),
            (
                "inmem2-fp-search",
                "Load and search a full-precision index using `diskann-inmem`",
            ),
            (
                "inmem2-pq-static",
                "Index build and search using `diskann-inmem` (product quantization)",
            ),
            (
                "inmem2-sphq-static",
                "Index build and search using `diskann-inmem` (spherical quantization)",
            ),
            (
                "inmem2-scq-static",
                "Index build and search using `diskann-inmem` (scalar quantization)",
            ),
        ];

        for (tag, bench) in benches {
            registry.register_gated(tag, "inmem2", features.clone(), bench)?;
        }
    }

    #[cfg(feature = "bftree")]
    bftree::register_benchmarks(registry)?;

    #[cfg(not(feature = "bftree"))]
    {
        let features = diskann_benchmark_runner::Features::new("bftree");

        let benches = [
            (
                "graph-index-build-bftree-full-precision",
                "BFTree powered graph index build and search",
            ),
            (
                "graph-index-stream-bftree-full-precision",
                "BFTree powered graph index streaming",
            ),
            (
                "graph-index-build-bftree-spherical-quantization",
                "BFTree powered graph index build and search with spherical (RabitQ) quantization",
            ),
            (
                "graph-index-stream-bftree-spherical-quantization",
                "BFTree powered graph index streaming with spherical (RabitQ) quantization",
            ),
        ];

        for (tag, bench) in benches {
            registry.register_gated(tag, "graph-bftree", features.clone(), bench)?;
        }
    }

    Ok(())
}
