/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Tools for setting up and runing [`diskann::graph::search::filtered::multihop`] filtered
//! search.

use std::{io::Write, num::NonZeroUsize};

use anyhow::Context;
use bit_set::BitSet;
use diskann::{graph, utils::IntoUsize, ANNResult};
use diskann_benchmark_core::{self as dbc};
use diskann_benchmark_runner::{
    self as dbr,
    files::InputFile,
    report::{
        tolerance::{FmtSpec, MaxAbsoluteDecrease, MaxRelativeDecrease},
        Check, Report,
    },
    utils::{nonempty, NonEmpty, RequiredOption},
};
use diskann_inmem::{self as di};
use diskann_utils::views::rowmajor::{self, Matrix};

use crate::{
    index::inmem2::{
        self,
        benchmark::search::{
            common::{Computation, Counters, RepetitionStats},
            filtered,
        },
        common::{FromRawWith, RegressionCheck, RegressionOptions},
        Index,
    },
    utils::nz,
};

pub(in crate::index::inmem2) mod dto {
    use super::*;
    use serde::{Deserialize, Serialize};

    #[derive(Debug, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub(super) struct Sweep {
        pub(super) search_n: NonZeroUsize,
        pub(super) max_two_hop_candidates: RequiredOption<NonZeroUsize>,
        pub(super) search_l: NonEmpty<NonZeroUsize>,
        pub(super) recall_k: NonZeroUsize,
    }

    #[derive(Debug, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub(in crate::index::inmem2) struct Multihop {
        pub(super) queries: InputFile,
        pub(super) labels: filtered::dto::Labels,
        pub(super) groundtruth: InputFile,
        pub(super) reps: NonZeroUsize,
        pub(super) num_threads: NonEmpty<NonZeroUsize>,
        pub(super) runs: NonEmpty<Sweep>,
    }

    impl Multihop {
        pub(in crate::index::inmem2) fn example() -> Self {
            nz!(REPS = 5);
            nz!(NUM_THREADS = 8);
            nz!(SEARCH_N = 10);
            nz!(RECALL_K = 10);

            let search_l: NonEmpty<_> = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
                .map(|v| NonZeroUsize::new(v).expect("it's not zero"))
                .into();

            Self {
                queries: InputFile::new("path/to/queries"),
                labels: filtered::dto::Labels::example(),
                groundtruth: InputFile::new("path/to/groundtruth"),
                reps: REPS,
                num_threads: [NUM_THREADS].into(),
                runs: [Sweep {
                    search_n: SEARCH_N,
                    max_two_hop_candidates: NonZeroUsize::new(16).into(),
                    search_l,
                    recall_k: RECALL_K,
                }]
                .into(),
            }
        }
    }

    // Tolerance //
    inmem2::benchmark::search::dto_tolerance!();
}

/// Parameters for a single instance of multihop-filtered search.
#[derive(Debug, Clone)]
pub(in crate::index::inmem2) struct Parameters {
    multihop: graph::search::filtered::MultihopFilterSearch,
    num_neighbors: NonZeroUsize,
    recall_k: NonZeroUsize,
}

impl Parameters {
    /// Flatten all values within a [`dto::Sweep`] into an ordered sequence of [`Self`] and
    /// provide each instance to `f`.
    fn flatten<F>(raw: &dto::Sweep, mut f: F) -> anyhow::Result<()>
    where
        F: FnMut(Self),
    {
        let dto::Sweep {
            search_n,
            max_two_hop_candidates,
            search_l,
            recall_k,
        } = raw;

        anyhow::ensure!(
            recall_k <= search_n,
            "recall_k ({}) must be less than or equal to search_n ({})",
            *recall_k,
            *search_n
        );

        for &search_l in search_l {
            anyhow::ensure!(
                search_l >= *search_n,
                "search_l ({}) must be greater than or equal to search_n ({})",
                search_l,
                *search_n,
            );

            let knn = graph::search::Knn::new(search_l.get(), None)?;
            let multihop = graph::search::filtered::MultihopFilterSearch::new(
                knn,
                max_two_hop_candidates.into_inner(),
            );

            f(Self {
                multihop,
                num_neighbors: *search_n,
                recall_k: *recall_k,
            });
        }

        Ok(())
    }
}

/// A flattened and validated list of parameters for a range of multihop-filtered searches.
#[derive(Debug)]
pub(in crate::index::inmem2) struct Plan {
    sweep: Vec<dbc::search::Run<Parameters>>,
}

impl Plan {
    fn new(
        reps: NonZeroUsize,
        num_threads: nonempty::Slice<'_, NonZeroUsize>,
        runs: nonempty::Slice<'_, dto::Sweep>,
    ) -> anyhow::Result<Self> {
        let mut sweep = Vec::new();

        for &threads in num_threads {
            for (position, run) in runs.iter().enumerate() {
                let context = || format!("On run {} of {}", position + 1, runs.len());
                Parameters::flatten(run, |parameters| {
                    sweep.push(dbc::search::Run::new(
                        parameters,
                        dbc::search::Setup {
                            threads,
                            tasks: threads,
                            reps,
                        },
                    ))
                })
                .with_context(context)?;
            }
        }

        Ok(Self { sweep })
    }

    /// Run all searches on the pre-computed [`di::index::Filtered`].
    pub(in crate::index::inmem2) fn search(
        &self,
        filtered: &mut [di::index::Filtered<'_, u32>],
        groundtruth: &dyn dbc::recall::Rows<u32>,
        output: Option<&mut dyn dbr::Output>,
    ) -> anyhow::Result<Stats> {
        anyhow::ensure!(
            filtered.len() == groundtruth.nrows(),
            "query/groundtruth row mismatch: queries = {}, groundtruth = {}",
            filtered.len(),
            groundtruth.nrows(),
        );

        let raw = dbc::search::sync::search_all(
            Searcher { filtered },
            self.sweep.iter().cloned(),
            Aggregator::new(groundtruth),
        )?;

        let stats = Stats(raw);
        if let Some(mut output) = output {
            writeln!(output, "-- Filtered Multihop  --\n{}", stats)?;
        }

        Ok(stats)
    }
}

impl std::fmt::Display for Plan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        use crate::utils::MaybeDisplay;

        let header = [
            "Threads",
            "Tasks",
            "Reps",
            "Search L",
            "Recall K",
            "Search N",
            "Beam Width",
            "Max 2-hop",
        ];

        let mut table = dbr::utils::fmt::Table::new(header, self.sweep.len());

        for (i, run) in self.sweep.iter().enumerate() {
            let setup = run.setup();
            let Parameters {
                multihop,
                num_neighbors,
                recall_k,
            } = run.parameters();
            let mut row = table.row(i);
            row.insert(setup.threads, 0);
            row.insert(setup.tasks, 1);
            row.insert(setup.reps, 2);
            row.insert(multihop.knn().l_value(), 3);
            row.insert(*recall_k, 4);
            row.insert(*num_neighbors, 5);
            row.insert(multihop.knn().beam_width(), 6);
            row.insert(MaybeDisplay(multihop.max_two_hop_candidates(), "none"), 7);
        }

        write!(f, "{}", table)
    }
}

////////////
// Search //
////////////

/// Our search time does not include the time needed to build the filtered searches. This
/// lets us more accurately measure the performance of filtered search without this additional
/// overhead.
///
/// TODO: The time needed to generate [`di::index::Filtered`] should still be reported somewhere.
#[derive(Debug)]
struct Searcher<'a, 'b> {
    filtered: &'a mut [di::index::Filtered<'b, u32>],
}

impl dbc::search::sync::Search for Searcher<'_, '_> {
    type Id = u32;
    type Parameters = Parameters;
    type Output = Counters;

    fn num_queries(&self) -> usize {
        self.filtered.len()
    }

    fn id_count(&self, parameters: &Parameters) -> dbc::search::IdCount {
        dbc::search::IdCount::Fixed(parameters.num_neighbors)
    }

    fn search<B>(
        &mut self,
        parameters: &Parameters,
        buffer: &mut B,
        index: usize,
    ) -> ANNResult<Counters>
    where
        B: diskann::graph::SearchOutputBuffer<u32> + Send,
    {
        let stats = self.filtered[index].multihop_filtered(parameters.multihop.clone(), buffer)?;
        Ok(Counters::new(&stats))
    }

    fn split_at(self, mid: usize) -> ANNResult<(Self, Self)> {
        let (lo, hi) = self.filtered.split_at_mut(mid);
        let lo = Self { filtered: lo };
        let hi = Self { filtered: hi };
        Ok((lo, hi))
    }
}

impl<'b> dbc::search::sync::MakeSearch for Searcher<'_, 'b> {
    type Id = u32;
    type Parameters = Parameters;
    type Output = Counters;

    type Search<'a>
        = Searcher<'a, 'b>
    where
        Self: 'a;

    fn make_search(&mut self) -> Searcher<'_, 'b> {
        Searcher {
            filtered: self.filtered,
        }
    }
}

//////////////
// Multihop //
//////////////

/// A prepared multihop-filtered search with queries and groundtruth on disk.
#[derive(Debug)]
pub(in crate::index::inmem2) struct Multihop {
    queries: InputFile,
    groundtruth: InputFile,
    labels: filtered::Labels,
    plan: Plan,
}

impl Multihop {
    fn queries<T>(&self) -> anyhow::Result<rowmajor::Owned<T>>
    where
        T: bytemuck::Pod,
    {
        crate::utils::datafiles::load_dataset(crate::utils::datafiles::BinFile(&self.queries))
    }

    fn groundtruth(&self) -> anyhow::Result<Vec<Vec<u32>>> {
        crate::utils::datafiles::load_range_groundtruth(&self.groundtruth)
    }

    fn bitmaps(&self) -> anyhow::Result<Vec<BitSet>> {
        self.labels.bitmaps()
    }

    pub(in crate::index::inmem2) fn search<T, R>(
        &self,
        index: &Index<R>,
        output: Option<&mut dyn dbr::Output>,
    ) -> anyhow::Result<Stats>
    where
        T: bytemuck::Pod + Sync,
        R: for<'a> di::repr::Search<Query<'a> = &'a [T]>,
    {
        let queries = self.queries::<T>()?;
        let groundtruth = self.groundtruth()?;
        let bitmaps = self.bitmaps()?;

        anyhow::ensure!(
            queries.nrows() == bitmaps.len(),
            "number of query vectors ({}) does not match number of query labels ({})",
            queries.nrows(),
            bitmaps.len(),
        );

        // Create the filtered queries.
        let read = index.read()?;
        let mut filtered = std::iter::zip(queries.rows(), bitmaps.iter())
            .map(|(query, bitmap)| -> anyhow::Result<_> {
                Ok(read.filtered(query, |id| bitmap.contains(id.into_usize()))?)
            })
            .collect::<anyhow::Result<Vec<di::index::Filtered<'_, _>>>>()?;

        self.plan.search(&mut filtered, &groundtruth, output)
    }
}

impl std::fmt::Display for Multihop {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self {
            queries,
            groundtruth,
            labels,
            plan,
        } = self;

        let mut kv = dbr::utils::fmt::KeyValue::new();
        kv.push("queries", queries);
        kv.push("groundtruth", groundtruth);
        kv.push("labels", labels);
        kv.push("plan", plan);

        kv.fmt(f)
    }
}

impl FromRawWith for Multihop {
    type Raw = dto::Multihop;

    fn from_raw_with(
        raw: &dto::Multihop,
        mut checker: Option<&mut dbr::Checker>,
    ) -> anyhow::Result<Self> {
        let dto::Multihop {
            queries,
            labels,
            groundtruth,
            reps,
            num_threads,
            runs,
        } = raw;

        let mut queries = queries.clone();
        let mut groundtruth = groundtruth.clone();
        if let Some(checker) = checker.as_mut() {
            queries.resolve(checker)?;
            groundtruth.resolve(checker)?;
        }

        let labels = filtered::Labels::from_raw_with(labels, checker)?;

        let plan = Plan::new(
            *reps,
            num_threads.as_nonempty_slice(),
            runs.as_nonempty_slice(),
        )?;

        Ok(Self {
            queries,
            groundtruth,
            labels,
            plan,
        })
    }
}

///////////
// Stats //
///////////

#[derive(Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::index::inmem2) struct Stats(Vec<RunStats>);

impl std::fmt::Display for Stats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        format_stats_table(f, &self.0)
    }
}

fn format_stats_table(f: &mut dyn std::fmt::Write, stats: &[RunStats]) -> std::fmt::Result {
    use crate::utils::MaybeDisplay;

    if stats.is_empty() {
        return Ok(());
    }

    let header = &[
        "Ls",
        "Recall K",
        "Search N",
        "Max 2-hop",
        "Avg cmps",
        "Avg hops",
        "QPS - mean(max)",
        "Avg Latency",
        "p99 Latency",
        "Recall",
        "Threads",
        "Tasks",
        "Beam Width",
    ];

    let mut table = dbr::utils::fmt::Table::new(header, stats.len());
    stats.iter().enumerate().for_each(|(i, r)| {
        let mut row = table.row(i);

        let mut buf = Vec::<f64>::new();

        row.insert(r.search_l, 0);
        row.insert(r.recall_k, 1);
        row.insert(r.search_n, 2);
        row.insert(MaybeDisplay(r.max_two_hop_candidates, "none"), 3);
        row.insert(r.mean_cmps, 4);
        row.insert(r.mean_hops, 5);

        row.insert(
            RepetitionStats::summarize(
                r.reps.iter(),
                Computation::QueriesPerSecond,
                Some(&mut buf),
            ),
            6,
        );

        row.insert(
            RepetitionStats::summarize(r.reps.iter(), Computation::MeanLatency, Some(&mut buf)),
            7,
        );

        row.insert(
            RepetitionStats::summarize(r.reps.iter(), Computation::P99Latency, Some(&mut buf)),
            8,
        );

        row.insert(format!("{:.3}", r.recall.average), 9);
        row.insert(r.num_threads, 10);
        row.insert(r.num_tasks, 11);
        row.insert(r.beam_width, 12);
    });

    write!(f, "{}", table)
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::index::inmem2) struct RunStats {
    num_threads: usize,
    num_tasks: usize,
    // Knn config
    search_n: usize,
    search_l: usize,
    beam_width: usize,
    recall_k: usize,
    // Multihop
    max_two_hop_candidates: Option<NonZeroUsize>,
    // Perf
    reps: Vec<RepetitionStats>,
    // Recall
    recall: crate::utils::recall::RecallMetrics,
    // Stats
    mean_cmps: f64,
    mean_hops: f64,
}

pub(super) struct Aggregator<'a> {
    groundtruth: &'a dyn dbc::recall::Rows<u32>,
}

impl<'a> Aggregator<'a> {
    pub(super) fn new(groundtruth: &'a dyn dbc::recall::Rows<u32>) -> Self {
        Self { groundtruth }
    }
}

impl dbc::search::Aggregate<Parameters, u32, Counters> for Aggregator<'_> {
    type Output = RunStats;

    fn aggregate(
        &mut self,
        run: dbc::search::Run<Parameters>,
        mut results: Vec<dbc::search::SearchResults<u32, Counters>>,
    ) -> anyhow::Result<RunStats> {
        let dbc::search::Setup {
            threads,
            tasks,
            reps: _,
        } = run.setup();
        let Parameters {
            multihop,
            num_neighbors,
            recall_k,
        } = run.parameters();

        // Compute the recall using just the first result.
        let recall = match results.first() {
            Some(first) => dbc::recall::knn(
                self.groundtruth,
                None,
                first.ids().as_rows(),
                recall_k.get(),
                num_neighbors.get(),
                dbc::recall::GroundTruthMode::Flexible,
            )?,
            None => anyhow::bail!("Results must be non-empty"),
        };

        let reps: Vec<_> = results
            .iter_mut()
            .map(RepetitionStats::new)
            .collect::<anyhow::Result<_>>()?;

        let (mean_cmps, mean_hops) = Counters::average_all(&results);

        Ok(RunStats {
            num_threads: threads.get(),
            num_tasks: tasks.get(),
            search_n: num_neighbors.get(),
            search_l: multihop.knn().l_value().get(),
            beam_width: multihop.knn().beam_width().get(),
            recall_k: recall_k.get(),
            max_two_hop_candidates: multihop.max_two_hop_candidates(),
            reps,
            recall: crate::utils::recall::RecallMetrics::from(&recall),
            mean_cmps,
            mean_hops,
        })
    }
}

//------------//
// Regression //
//------------//

#[derive(Debug)]
pub(in crate::index::inmem2) struct Tolerance {
    qps: MaxRelativeDecrease,
    recall: MaxAbsoluteDecrease,
}

impl Tolerance {
    pub(in crate::index::inmem2) fn from_raw(raw: &dto::Tolerance) -> Self {
        let dto::Tolerance { qps, recall } = *raw;
        Self { qps, recall }
    }
}

impl RegressionCheck<Stats> for Tolerance {
    fn regression_check(&self, old: &Stats, new: &Stats, options: RegressionOptions) -> Report {
        let RegressionOptions { timed } = options;
        let Stats(old) = old;
        let Stats(new) = new;

        if old.len() != new.len() {
            return Report::error(format_args!(
                "mismatch number of runs - old = {}, new = {}",
                old.len(),
                new.len(),
            ));
        }

        let Self {
            qps,
            recall: recall_tolerance,
        } = self;
        let qps_spec = FmtSpec::new().with_precision(0);
        let recall_spec = FmtSpec::new().with_precision(4);

        let headers = [
            "L",
            "K",
            "N",
            "Threads",
            "Tasks",
            "Beam Width",
            "Queries",
            "Max 2-hop",
            "QPS (max)",
            "Recall",
        ];
        let mut table = Report::table(headers);
        for (old, new) in std::iter::zip(old.iter(), new.iter()) {
            let RunStats {
                num_threads,
                num_tasks,
                search_n,
                search_l,
                beam_width,
                recall_k,
                max_two_hop_candidates,
                reps,
                recall,
                mean_cmps: _,
                mean_hops: _,
            } = new;

            let crate::utils::recall::RecallMetrics {
                recall_k: _,
                recall_n: _,
                num_queries,
                average,
            } = recall;

            let mut row = table.new_row();
            row.push(Check::equal(old.search_l, *search_l));
            row.push(Check::equal(old.recall_k, *recall_k));
            row.push(Check::equal(old.search_n, *search_n));
            row.push(Check::equal(old.num_threads, *num_threads));
            row.push(Check::equal(old.num_tasks, *num_tasks));
            row.push(Check::equal(old.beam_width, *beam_width));
            row.push(Check::equal(old.recall.num_queries, *num_queries));
            row.push(Check::options_equal(
                old.max_two_hop_candidates,
                *max_two_hop_candidates,
            ));

            if old.reps.is_empty() {
                row.push(Check::error("no repetitions found for the previous run"));
            } else if reps.is_empty() {
                row.push(Check::error("no repetitions found for the current run"));
            } else if !timed {
                row.push(Check::info("skipped"));
            } else {
                let old_qps = old.reps.iter().fold(0.0f64, |max, s| max.max(s.qps()));
                let new_qps = reps.iter().fold(0.0f64, |max, s| max.max(s.qps()));
                row.push(Check::higher_is_better(qps, old_qps, new_qps, qps_spec));
            }

            row.push(Check::higher_is_better(
                recall_tolerance,
                old.recall.average,
                *average,
                recall_spec,
            ));

            table.push_row(row).unwrap();
        }

        table.finish()
    }
}
