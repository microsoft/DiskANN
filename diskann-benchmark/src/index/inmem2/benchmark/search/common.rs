/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use diskann::utils::IntoUsize;
use diskann_benchmark_core as dbc;
use diskann_benchmark_runner::{self as dbr, utils::MicroSeconds};

//----------//
// Counters //
//----------//

#[derive(Debug, Clone, Copy)]
pub(in crate::index::inmem2) struct Counters {
    cmps: usize,
    hops: usize,
}

impl Counters {
    pub(super) fn new(stats: &diskann::graph::algorithms::SearchStats) -> Self {
        Self {
            cmps: stats.cmps.into_usize(),
            hops: stats.hops.into_usize(),
        }
    }

    pub(super) fn average_all(results: &[dbc::search::SearchResults<u32, Self>]) -> (f64, f64) {
        let cmps = dbc::utils::average_all(
            results
                .iter()
                .flat_map(|r| r.output().iter().map(|o| o.cmps)),
        );

        let hops = dbc::utils::average_all(
            results
                .iter()
                .flat_map(|r| r.output().iter().map(|o| o.hops)),
        );

        (cmps, hops)
    }
}

//-----------------//
// RepetitionStats //
//-----------------//

#[derive(Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct RepetitionStats {
    qps: f64,
    end_to_end_latency: MicroSeconds,
    mean_latency: f64,
    p90_latency: MicroSeconds,
    p99_latency: MicroSeconds,
}

impl RepetitionStats {
    pub(super) fn new<T>(result: &mut dbc::search::SearchResults<u32, T>) -> anyhow::Result<Self> {
        let percentiles = dbr::utils::percentiles::compute_percentiles(result.latencies_mut())?;
        let end_to_end_latency = result.end_to_end_latency();
        let qps = (result.latencies().len() as f64) / end_to_end_latency.as_seconds();
        Ok(Self {
            qps,
            end_to_end_latency,
            mean_latency: percentiles.mean,
            p90_latency: percentiles.p90,
            p99_latency: percentiles.p99,
        })
    }

    pub(super) fn qps(&self) -> f64 {
        self.qps
    }

    pub(super) fn summarize<'a, Itr>(
        itr: Itr,
        computation: Computation,
        scratch: Option<&mut Vec<f64>>,
    ) -> Summary
    where
        Itr: IntoIterator<Item = &'a Self>,
    {
        let scratch = match scratch {
            Some(s) => s,
            None => &mut Vec::new(),
        };

        match computation {
            Computation::QueriesPerSecond => {
                scratch.clear();
                scratch.extend(itr.into_iter().map(|r| r.qps));
                Summary {
                    mean: dbr::utils::percentiles::mean(scratch).ok(),
                    max: dbr::utils::percentiles::max_f64(scratch).ok(),
                    units: "",
                }
            }
            Computation::MeanLatency => {
                scratch.clear();
                scratch.extend(itr.into_iter().map(|r| r.mean_latency));
                Summary {
                    mean: dbr::utils::percentiles::mean(scratch).ok(),
                    max: dbr::utils::percentiles::max_f64(scratch).ok(),
                    units: "us",
                }
            }
            Computation::P99Latency => {
                scratch.clear();
                scratch.extend(itr.into_iter().map(|r| r.p99_latency.as_f64()));
                Summary {
                    mean: dbr::utils::percentiles::mean(scratch).ok(),
                    max: dbr::utils::percentiles::max_f64(scratch).ok(),
                    units: "us",
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) enum Computation {
    QueriesPerSecond,
    MeanLatency,
    P99Latency,
}

#[derive(Debug)]
pub(super) struct Summary {
    mean: Option<f64>,
    max: Option<f64>,
    units: &'static str,
}

impl std::fmt::Display for Summary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        use crate::utils::MaybeDisplay;

        write!(
            f,
            "{:.1}{} ({:.1}{})",
            MaybeDisplay(self.mean, "missing"),
            self.units,
            MaybeDisplay(self.max, "missing"),
            self.units,
        )
    }
}
