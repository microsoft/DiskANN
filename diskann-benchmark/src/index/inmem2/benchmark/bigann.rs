/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Support for BigANN style runbooks.
//!
//! This is currently limited to full-precision data due to unfortunate trait interactions
//! within [`diskann`].
//!
//! Suggested workflow is to use [`Streaming`] to load up a whole runbook, including all
//! build a parameters, groundtruth files, and search parameters.
//!
//! [`Streaming::engine`] is use to create an [`Engine`], which is a wrapper around an index
//! containing the necessary machinery for build steps, search steps, and deletion steps.
//!
//! [`Streaming::runner`] creates a [`Runner`], which actually executes the runbook steps
//! and aggregates the results. Provide the [`Engine`] to [`Runner::run`] for fun and profit.

use std::{
    io::Write,
    num::NonZeroUsize,
    path::{Path, PathBuf},
    sync::Arc,
};

use diskann::ANNResult;
use diskann_benchmark_core::{
    self as dbc,
    build::ids::{ToId, ToIdSized},
    streaming::{executors::bigann, Executor},
};
use diskann_benchmark_runner::{
    self as dbr,
    files::InputFile,
    utils::{
        datatype::{AsDataType, DataType},
        fmt::KeyValue,
        percentiles, MicroSeconds,
    },
};
use diskann_inmem::{self as di};
use diskann_utils::views::rowmajor::{self, Matrix};
use diskann_vector::{self as dv};
use serde::{Deserialize, Serialize};

use crate::{
    index::inmem2::{self, common::FromRawWith, Index},
    utils::SimilarityMeasure,
};

pub(in crate::index::inmem2) mod dto {
    use super::*;

    use serde::{Deserialize, Serialize};

    #[derive(Debug, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub(super) struct RunBook {
        pub(super) runbook: InputFile,
        pub(super) dataset: String,
        pub(super) data: InputFile,
        pub(super) data_type: DataType,
        pub(super) distance: SimilarityMeasure,
        pub(super) queries: InputFile,
        pub(super) groundtruth: String,
    }

    impl RunBook {
        fn example() -> Self {
            Self {
                runbook: InputFile::new("path/to/runbook.yaml"),
                dataset: String::from("name-of-dataset-in-runbook"),
                groundtruth: String::from("directory/for/groundtruth/files"),
                data: InputFile::new("path/to/data"),
                data_type: DataType::Float32,
                queries: InputFile::new("path/to/queries"),
                distance: SimilarityMeasure::SquaredL2,
            }
        }
    }

    #[derive(Debug, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub(in crate::index::inmem2) struct Streaming {
        pub(super) build: inmem2::benchmark::build::dto::Config,
        pub(super) search: inmem2::benchmark::search::knn::dto::StreamingKnn,
        pub(super) runbook: RunBook,
    }

    impl Streaming {
        pub(in crate::index::inmem2) fn example() -> Self {
            Self {
                build: inmem2::benchmark::build::dto::Config::example(),
                search: inmem2::benchmark::search::knn::dto::StreamingKnn::example(),
                runbook: RunBook::example(),
            }
        }
    }
}

#[derive(Debug)]
struct RunBook {
    runbook: bigann::RunBook,
    data: inmem2::common::Data,
    queries: InputFile,

    // This is kept for display purposes.
    runbook_path: InputFile,
    dataset: String,
}

impl FromRawWith for RunBook {
    type Raw = dto::RunBook;

    fn from_raw_with(
        raw: &dto::RunBook,
        checker: Option<&mut dbr::Checker>,
    ) -> anyhow::Result<Self> {
        let dto::RunBook {
            runbook,
            dataset,
            data,
            data_type,
            distance,
            queries,
            groundtruth,
        } = raw;

        let mut runbook_path = runbook.clone();
        let mut data = data.clone();
        let mut queries = queries.clone();

        let runbook = if let Some(checker) = checker {
            runbook_path.resolve(checker)?;
            data.resolve(checker)?;
            queries.resolve(checker)?;

            let groundtruth = checker.find_input_dir(groundtruth.as_ref())?;

            bigann::RunBook::load(
                &runbook_path,
                dataset,
                &mut bigann::ScanDirectory::new(&groundtruth)?,
            )?
        } else {
            // If we're running in a context without a checker, then simply replicate the
            // groundtruth directory everywhere.
            //
            // Running without a checker is generally only done as a sniff test, so we aren't
            // too worried about entering an invalid state.
            struct Copy<'a>(&'a Path);
            impl bigann::FindGroundtruth for Copy<'_> {
                fn find_groundtruth(&mut self, _stage: usize) -> anyhow::Result<PathBuf> {
                    Ok(self.0.to_owned())
                }
            }

            bigann::RunBook::load(&runbook_path, dataset, &mut Copy(groundtruth.as_ref()))?
        };

        Ok(Self {
            runbook,
            data: inmem2::common::Data::new(*data_type, data, (*distance).into()),
            queries,
            runbook_path,
            dataset: dataset.clone(),
        })
    }
}

impl std::fmt::Display for RunBook {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut kv = dbr::utils::fmt::KeyValue::new();
        let path = self.runbook_path.display();
        kv.push("runbook", &path);
        kv.push("dataset", &self.dataset);

        let max_points = self.runbook.max_points();
        let max_tag = self.runbook.max_tag();
        let num_stages = self.runbook.len();

        kv.push("num_stages", &num_stages);
        kv.push("max_active_points", &max_points);
        if let Some(ref max_tag) = max_tag {
            kv.push("max_tag", max_tag);
        }

        write!(f, "{}", kv)
    }
}

/// A parsed BigANN style runbook with:
///
/// * Index build parameters.
/// * Index search parameters for all search points.
/// * Runbook with data, queries, and groundtruth.
#[derive(Debug)]
pub(in crate::index::inmem2) struct Streaming {
    build: inmem2::benchmark::build::Config,
    search: inmem2::benchmark::search::knn::Plan,
    runbook: RunBook,
}

impl Streaming {
    /// Return the [`dv::distance::Metric`] used by the underlying dataset.
    pub(in crate::index::inmem2) fn distance(&self) -> dv::distance::Metric {
        self.runbook.data.distance()
    }

    /// Return the [`DataType`] of the full-precision data.
    pub(in crate::index::inmem2) fn data_type(&self) -> DataType {
        self.runbook.data.data_type()
    }

    /// Return the maximum degree for index build.
    pub(in crate::index::inmem2) fn max_degree(&self) -> usize {
        self.build.max_degree()
    }

    /// Return the maximun number of active points in the runbook.
    pub(in crate::index::inmem2) fn max_points(&self) -> usize {
        self.runbook.runbook.max_points()
    }

    /// Load the backing dataset.
    ///
    /// This method errors if `T` is not the correct datatype.
    pub(in crate::index::inmem2) fn load_data<T>(
        &self,
        output: Option<&mut dyn dbr::Output>,
    ) -> anyhow::Result<rowmajor::Owned<T>>
    where
        T: AsDataType + bytemuck::Pod,
    {
        self.runbook.data.load(output)
    }

    fn load_queries_arc<T>(&self) -> anyhow::Result<Arc<rowmajor::Owned<T>>>
    where
        T: bytemuck::Pod,
    {
        crate::utils::datafiles::load_dataset(crate::utils::datafiles::BinFile(
            &self.runbook.queries,
        ))
        .map(Arc::new)
    }

    /// Create an [`Engine`] for the build, delete, and search steps.
    pub(in crate::index::inmem2) fn engine<C>(
        &self,
        repr_config: C,
    ) -> anyhow::Result<Engine<'_, C::Representation>>
    where
        C: di::repr::RepresentationConfig,
    {
        let build = self.build.engine(repr_config)?;
        let num_threads = self.build.num_threads();

        Ok(Engine {
            build,
            num_threads,
            search: &self.search,
        })
    }

    /// Create a [`Runner`] for executing the runbook steps.
    pub(in crate::index::inmem2) fn runner<T>(
        &self,
        data: rowmajor::Owned<T>,
    ) -> anyhow::Result<Runner<T>>
    where
        T: bytemuck::Pod,
    {
        let queries = self.load_queries_arc::<T>()?;
        Ok(Runner {
            data,
            queries,
            runbook: self.runbook.runbook.clone(),
        })
    }
}

impl FromRawWith for Streaming {
    type Raw = dto::Streaming;
    fn from_raw_with(
        raw: &dto::Streaming,
        checker: Option<&mut dbr::Checker>,
    ) -> anyhow::Result<Self> {
        let dto::Streaming {
            runbook,
            build,
            search,
        } = raw;

        let runbook = RunBook::from_raw_with(runbook, checker)?;
        let build = inmem2::benchmark::build::Config::from_raw(build, runbook.data.distance())?;
        let search = inmem2::benchmark::search::knn::Plan::from_streaming(search)?;

        Ok(Self {
            runbook,
            build,
            search,
        })
    }
}

impl std::fmt::Display for Streaming {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self {
            build,
            search,
            runbook,
        } = self;

        let mut kv = dbr::utils::fmt::KeyValue::new();

        kv.push("runbook", runbook);
        kv.push("build", build);
        kv.push("search", search);
        kv.fmt(f)
    }
}

/// A runbook executor.
#[derive(Debug)]
pub(in crate::index::inmem2) struct Runner<T> {
    data: rowmajor::Owned<T>,
    queries: Arc<rowmajor::Owned<T>>,
    runbook: bigann::RunBook,
}

impl<T> Runner<T> {
    /// Execute all steps of the runbook on [`Engine`].
    pub(in crate::index::inmem2) fn run(
        mut self,
        engine: Engine<'_, di::repr::Full<T>>,
        mut output: &mut dyn dbr::Output,
    ) -> anyhow::Result<Stats>
    where
        T: di::repr::FullPrecision,
    {
        let load_groundtruth = |path: &Path| -> anyhow::Result<Box<dyn dbc::recall::Rows<u32>>> {
            let gt = crate::utils::datafiles::load_groundtruth(
                crate::utils::datafiles::BinFile(path),
                None,
            )?;

            Ok(Box::new(gt))
        };

        let mut stream = bigann::WithData::new(engine, self.data, self.queries, load_groundtruth);

        let mut steps = Vec::new();
        let stages = self.runbook.len();
        let mut i = 1;
        Executor::run_with(
            &mut self.runbook,
            &mut stream,
            |o: Step| -> anyhow::Result<()> {
                if !o.is_maintain() {
                    let message = format!("Finished stage {} of {}: {}", i, stages, o.kind());
                    write!(output, "{}", crate::utils::SmallBanner(&message))?;
                    writeln!(output, "{}", o)?;
                    i += 1;
                }
                steps.push(o);
                Ok(())
            },
        )?;

        Ok(Stats(steps))
    }
}

/// A wrapper around an index, providing;
///
/// * A tokio runtime to use for all build operations.
/// * Parameters for the search phases.
#[derive(Debug)]
pub(in crate::index::inmem2) struct Engine<'a, R> {
    build: inmem2::benchmark::build::Engine<R>,
    num_threads: NonZeroUsize,
    search: &'a inmem2::benchmark::search::knn::Plan,
}

impl<R> Engine<'_, R> {
    fn delete_inner(&mut self, ids: std::ops::Range<u32>) -> anyhow::Result<DeleteStats>
    where
        R: di::repr::Insert,
    {
        let runner = Delete {
            index: self.build.index(),
            ids: dbc::build::ids::Range::new(ids),
        };

        let r = self.build.runtime().install(|| {
            dbc::build::sync::build(
                &runner,
                dbc::build::Parallelism::fixed(Some(diskann::utils::ONE), self.num_threads),
            )
        })?;

        // TODO: Time reclamation.
        let start = std::time::Instant::now();
        self.build.index().try_reclaim_all();
        let delete_time = MicroSeconds::from(start.elapsed());

        DeleteStats::new(r, delete_time)
    }

    fn insert_inner<T>(
        &mut self,
        data: rowmajor::Ref<'_, T>,
        ids: std::ops::Range<u32>,
    ) -> anyhow::Result<inmem2::benchmark::build::Stats>
    where
        R: for<'a> di::repr::Insert<Vector<'a> = &'a [T]>,
        T: Clone + std::fmt::Debug + Send + Sync + 'static,
    {
        self.build
            .build_for(Arc::new(data.to_rowmajor_owned()), ids, None)
    }
}

//----------//
// Builders //
//----------//

#[derive(Debug)]
struct Delete<'a, R> {
    index: &'a Index<R>,
    ids: dbc::build::ids::Range<u32>,
}

impl<R> dbc::build::sync::Build for Delete<'_, R>
where
    R: di::repr::Insert,
{
    type Output = ();

    fn num_data(&self) -> usize {
        self.ids.len()
    }

    fn build(&self, range: std::ops::Range<usize>) -> ANNResult<()> {
        let write = self.index.write()?;
        for position in range {
            let id = self.ids.to_id(position)?;
            write.delete(&id)?
        }
        Ok(())
    }
}

impl<T> dbc::streaming::Stream<bigann::DataArgs<T, u32>> for Engine<'_, di::repr::Full<T>>
where
    T: di::repr::FullPrecision,
{
    type Output = Step;

    fn search(
        &mut self,
        (queries, groundtruth): (Arc<rowmajor::Owned<T>>, &dyn dbc::recall::Rows<u32>),
    ) -> anyhow::Result<Self::Output> {
        let stats = self
            .search
            .search(self.build.index(), queries.as_view(), groundtruth, None)?;

        Ok(Step::Search(stats))
    }

    fn insert(
        &mut self,
        (data, ids): (rowmajor::Ref<'_, T>, std::ops::Range<usize>),
    ) -> anyhow::Result<Self::Output> {
        let ids = ids.start as u32..ids.end as u32;
        let stats = self.insert_inner(data, ids)?;
        Ok(Step::Insert(stats))
    }

    fn delete(&mut self, ids: std::ops::Range<usize>) -> anyhow::Result<Self::Output> {
        let stats = self.delete_inner(ids.start as u32..ids.end as u32)?;
        Ok(Step::Delete(stats))
    }

    fn replace(
        &mut self,
        (data, ids): (rowmajor::Ref<'_, T>, std::ops::Range<usize>),
    ) -> anyhow::Result<Self::Output> {
        let ids = ids.start as u32..ids.end as u32;
        let delete = self.delete_inner(ids.clone())?;
        let insert = self.insert_inner(data, ids)?;
        Ok(Step::Replace { delete, insert })
    }

    fn maintain(&mut self, _: ()) -> anyhow::Result<Self::Output> {
        Ok(Step::Maintain)
    }

    fn needs_maintenance(&mut self) -> bool {
        false
    }
}

///////////
// Stats //
///////////

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::index::inmem2) struct DeleteStats {
    items: usize,
    delete_time: MicroSeconds,
    delete_latencies: percentiles::Percentiles<MicroSeconds>,
    reclaim_time: MicroSeconds,
}

impl DeleteStats {
    fn new(
        delete: dbc::build::BuildResults<()>,
        reclaim_time: MicroSeconds,
    ) -> anyhow::Result<Self> {
        let delete_time = delete.end_to_end_latency();

        let mut latencies = Vec::new();
        let mut items = 0;
        delete.take_output().into_iter().for_each(|r| {
            items += r.batchsize();
            latencies.push(r.latency);
        });

        Ok(Self {
            items,
            delete_time,
            delete_latencies: dbr::utils::percentiles::compute_percentiles(&mut latencies)?,
            reclaim_time,
        })
    }

    fn total_time(&self) -> MicroSeconds {
        self.delete_time + self.reclaim_time
    }

    fn latencies(&self) -> &percentiles::Percentiles<MicroSeconds> {
        &self.delete_latencies
    }
}

impl std::fmt::Display for DeleteStats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self {
            items,
            delete_time,
            delete_latencies,
            reclaim_time,
        } = self;

        let mut kv = dbr::utils::fmt::KeyValue::new();

        kv.push_eager("Delete time", format_args!("{}s", delete_time.as_seconds()));
        kv.push_eager(
            "Reclaim time",
            format_args!("{}s", reclaim_time.as_seconds()),
        );
        kv.push("Vectors Deleted", items);

        let mut latencies = dbr::utils::fmt::KeyValue::new();
        latencies.push_eager("average", format_args!("{:.3}us", delete_latencies.mean));
        latencies.push("p90", &delete_latencies.p90);
        latencies.push("p99", &delete_latencies.p99);

        kv.push("Deletion Latencies", &latencies);

        write!(f, "{}", kv)
    }
}

/// Statistics reported for each step in a streaming pipeline.
#[derive(Debug, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub(in crate::index::inmem2) enum Step {
    Search(inmem2::benchmark::search::knn::Stats),
    Insert(inmem2::benchmark::build::Stats),
    Replace {
        delete: DeleteStats,
        insert: inmem2::benchmark::build::Stats,
    },
    Delete(DeleteStats),
    Maintain,
}

impl Step {
    fn is_search(&self) -> bool {
        matches!(self, Self::Search(_))
    }

    fn is_maintain(&self) -> bool {
        matches!(self, Self::Maintain)
    }

    fn kind(&self) -> &'static str {
        match self {
            Self::Search(_) => "search",
            Self::Insert(_) => "insert",
            Self::Replace { .. } => "replace",
            Self::Delete(_) => "delete",
            Self::Maintain => "maintain",
        }
    }
}

impl std::fmt::Display for Step {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Search(stats) => {
                write!(f, "{}", stats)
            }
            Self::Insert(stats) => {
                write!(f, "{}", stats)
            }
            Self::Replace { delete, insert } => {
                let mut kv = KeyValue::new();
                kv.push("delete", delete);
                kv.push("insert", insert);
                kv.fmt(f)
            }
            Self::Delete(stats) => {
                write!(f, "{}", stats)
            }
            Self::Maintain => Ok(()),
        }
    }
}

#[derive(Debug, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub(in crate::index::inmem2) struct Stats(Vec<Step>);

impl std::fmt::Display for Stats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let steps = &self.0;

        let search_steps = steps.iter().filter(|step| step.is_search()).count();

        let other_rows: usize = steps
            .iter()
            .map(|s| match s {
                Step::Search(_) | Step::Maintain => 0,
                Step::Insert(_) | Step::Delete(_) => 1,
                Step::Replace { .. } => 2,
            })
            .sum();

        if other_rows != 0 {
            let header = [
                "Stage",
                "Operation",
                "Total Time (s)",
                "Mean Latency (us)",
                "P90 Latency",
                "P99 Latency",
            ];

            let mut table = dbr::utils::fmt::Table::new(header, other_rows);
            let mut row = 0;
            let mut stage: usize = 0;

            fn write_step(
                row: &mut dbr::utils::fmt::Row<'_>,
                stage: usize,
                kind: &'static str,
                total_time: MicroSeconds,
                latencies: &percentiles::Percentiles<MicroSeconds>,
            ) {
                row.insert(stage, 0);
                row.insert(kind, 1);
                row.insert(total_time.as_seconds(), 2);
                row.insert(format!("{:.1}us", latencies.mean), 3);
                row.insert(latencies.p90, 4);
                row.insert(latencies.p99, 5);
            }

            for s in steps.iter() {
                match s {
                    // Search stats are formatted later.
                    Step::Search(_) => {
                        stage += 1;
                        continue;
                    }
                    Step::Insert(step) => {
                        let mut r = table.row(row);
                        write_step(&mut r, stage, "insert", step.total_time(), step.latencies());
                        row += 1;
                        stage += 1;
                    }
                    Step::Replace { delete, insert } => {
                        let mut r = table.row(row);
                        write_step(
                            &mut r,
                            stage,
                            "replace-delete",
                            delete.total_time(),
                            delete.latencies(),
                        );
                        row += 1;

                        let mut r = table.row(row);
                        write_step(
                            &mut r,
                            stage,
                            "replace-insert",
                            insert.total_time(),
                            insert.latencies(),
                        );
                        row += 1;
                        stage += 1;
                    }
                    Step::Delete(step) => {
                        let mut r = table.row(row);
                        write_step(&mut r, stage, "delete", step.total_time(), step.latencies());
                        row += 1;
                        stage += 1;
                    }
                    Step::Maintain => {}
                }
            }

            table.fmt(f)?;
            writeln!(f)?;
        }

        // Write out the search results.
        if search_steps != 0 {
            let mut stage = 0;
            for s in steps.iter() {
                if let Step::Search(step) = s {
                    writeln!(f, "Search Stage {}", stage)?;
                    writeln!(f, "{}", step)?;
                }

                if !s.is_maintain() {
                    stage += 1;
                }
            }
        }

        Ok(())
    }
}
