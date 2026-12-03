/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::{
    io::Write,
    marker::PhantomData,
    path::{Path, PathBuf},
    sync::Arc,
};

use diskann_benchmark_runner::{
    self as dbr,
    report::Finished,
    utils::{datatype::AsDataType, fmt::Quote},
};
use diskann_inmem as di;
use diskann_record::{load, save, Version};
use diskann_utils::views::rowmajor::Matrix;

use crate::{
    index::inmem2::{self, common::FromRawWith},
    utils::match_data_type,
};

pub(super) fn register_benchmarks(registry: &mut dbr::Registry) -> anyhow::Result<()> {
    registry.register_regression("inmem2-f32", RunBuildAndSearch(PhantomData::<f32>))?;
    registry.register_regression("inmem2-f16", RunBuildAndSearch(PhantomData::<half::f16>))?;
    registry.register_regression("inmem2-u8", RunBuildAndSearch(PhantomData::<u8>))?;
    registry.register_regression("inmem2-i8", RunBuildAndSearch(PhantomData::<i8>))?;

    registry.register("inmem2-fp-search", RunLoadAndSearch)?;
    registry.register("inmem2-f32-stream", RunStream::<f32>::new())?;
    Ok(())
}

//-----//
// DTO //
//-----//

mod dto {
    use super::*;

    use serde::{Deserialize, Serialize};

    #[derive(Debug, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub(super) struct BuildAndSearch {
        pub(super) data: inmem2::common::dto::Data,
        pub(super) build: inmem2::benchmark::build::dto::Config,
        pub(super) search: inmem2::benchmark::knn::dto::Knn,
        pub(super) save_path: Option<PathBuf>,
    }

    impl BuildAndSearch {
        pub(super) fn example() -> Self {
            Self {
                data: inmem2::common::dto::Data::example(),
                build: inmem2::benchmark::build::dto::Config::example(),
                search: inmem2::benchmark::knn::dto::Knn::example(),
                save_path: None,
            }
        }
    }

    #[derive(Debug, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub(super) struct LoadAndSearch {
        pub(super) load_path: dbr::files::InputFile,
        pub(super) capacity: Option<usize>,
        pub(super) search: inmem2::benchmark::knn::dto::Knn,
    }

    impl LoadAndSearch {
        pub(super) fn example() -> Self {
            Self {
                load_path: dbr::files::InputFile::new("path/to/metadata.json"),
                capacity: None,
                search: inmem2::benchmark::knn::dto::Knn::example(),
            }
        }
    }
}

//-------------------//
// Build and Search  //
//-------------------//

#[derive(Debug)]
struct BuildAndSearch {
    data: inmem2::common::Data,
    build: inmem2::benchmark::build::Config,
    search: inmem2::benchmark::knn::Knn,
    save_path: Option<PathBuf>,
    // The raw input.
    raw: serde_json::Value,
}

impl FromRawWith for BuildAndSearch {
    type Raw = dto::BuildAndSearch;

    fn from_raw_with(
        raw: &dto::BuildAndSearch,
        mut checker: Option<&mut dbr::Checker>,
    ) -> anyhow::Result<Self> {
        let dto::BuildAndSearch {
            data,
            build,
            search,
            save_path,
        } = raw;

        let data = inmem2::common::Data::from_raw_with(data, checker.as_deref_mut())?;
        let build = inmem2::benchmark::build::Config::from_raw(build, data.distance())?;
        let save_path = if let Some(save_path) = save_path {
            let filename = save_path
                .file_name()
                .ok_or_else(|| anyhow::anyhow!("save_path must name a manifest file"))?;
            Some(match checker.as_deref_mut() {
                Some(checker) => checker.register_output(save_path.parent())?.join(filename),
                None => save_path.clone(),
            })
        } else {
            None
        };
        let search = inmem2::benchmark::knn::Knn::from_raw_with(search, checker)?;

        Ok(Self {
            data,
            build,
            search,
            save_path,
            raw: serde_json::to_value(raw)?,
        })
    }
}

impl std::fmt::Display for BuildAndSearch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self {
            data,
            build,
            search,
            save_path,
            raw: _,
        } = self;
        let mut kv = dbr::utils::fmt::KeyValue::new();
        kv.push("data", &data);
        kv.push("build", &build);
        kv.push("search", &search);
        if let Some(path) = save_path {
            kv.push_eager("save_path", path.display());
        }
        write!(f, "{}", kv)
    }
}

impl dbr::Input for BuildAndSearch {
    type Raw = dto::BuildAndSearch;
    fn tag() -> &'static str {
        "inmem2-fp-static"
    }

    fn from_raw(raw: Self::Raw, checker: &mut dbr::Checker) -> anyhow::Result<Self> {
        Self::from_raw_with(&raw, Some(checker))
    }

    fn serialize(&self) -> anyhow::Result<serde_json::Value> {
        Ok(self.raw.clone())
    }

    fn example() -> Self::Raw {
        Self::Raw::example()
    }
}

struct IndexCheckpoint<'a, T: di::repr::FullPrecision>(&'a inmem2::Index<di::repr::Full<T>>);

const CHECKPOINT_VERSION: Version = Version::new(0, 1);

impl<T: di::repr::FullPrecision + AsDataType> save::Save for IndexCheckpoint<'_, T> {
    const VERSION: Version = CHECKPOINT_VERSION;

    fn save(&self, context: save::Context<'_>) -> save::Result<save::Record<'_>> {
        let config = &self.0.config;
        let provider = self.0.provider();
        let mut record = diskann_record::save_fields!(context, [config, provider]);
        record.insert("data_type", T::DATA_TYPE.as_str())?;
        Ok(record)
    }
}

fn manifest_dir(path: &Path) -> &Path {
    path.parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}

fn save_index<T: di::repr::FullPrecision + AsDataType>(
    index: &inmem2::Index<di::repr::Full<T>>,
    path: &Path,
) -> anyhow::Result<()> {
    save::save_to_disk(&IndexCheckpoint(index), manifest_dir(path), path)?;
    Ok(())
}

#[derive(Debug)]
struct RunBuildAndSearch<T>(PhantomData<T>);

impl<T> dbr::Benchmark for RunBuildAndSearch<T>
where
    T: di::repr::FullPrecision + diskann::graph::SampleableForStart + AsDataType,
{
    type Input = BuildAndSearch;
    type Output = inmem2::benchmark::BuildAndSearchStats;

    fn try_match(
        &self,
        input: &BuildAndSearch,
        context: &dbr::benchmark::MatchContext,
    ) -> dbr::benchmark::Score {
        let mut score = context.success(0);
        match_data_type::<T>(&mut score, input.data.data_type());
        score
    }

    fn description(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "full-precision static build and search with data type {}",
            Quote(T::DATA_TYPE)
        )?;

        Ok(())
    }

    fn run(
        &self,
        input: &BuildAndSearch,
        _checkpoint: dbr::Checkpoint<'_>,
        mut output: &mut dyn dbr::Output,
    ) -> anyhow::Result<Self::Output> {
        writeln!(output, "{}\n", input)?;

        // Load data.
        let data = input.data.load_arc::<T>(Some(output))?;

        // Compute the medoid of the dataset as the single start point.
        let start = diskann::graph::StartPointStrategy::Medoid.compute(data.as_view())?;
        let config = di::repr::Full::config(
            di::num::Capacity::new(data.nrows()),
            di::num::MaxDegree::new(input.build.max_degree()),
            input.data.distance(),
            start,
        )?;

        let provider = di::Provider::<_, u32>::new(config)?;
        let engine = input.build.engine(provider)?;
        let build = engine.build(data, Some(output))?;
        if let Some(path) = &input.save_path {
            save_index(engine.index(), path)?;
            writeln!(output, "Saved index to {}", path.display())?;
        }
        let search = input
            .search
            .search::<T, _>(engine.index().clone(), Some(output))?;

        Ok(Self::Output { build, search })
    }
}

impl<T> dbr::benchmark::Regression for RunBuildAndSearch<T>
where
    T: di::repr::FullPrecision + diskann::graph::SampleableForStart + AsDataType,
{
    type Tolerances = inmem2::benchmark::Tolerance;
    type Pass = Finished;
    type Fail = Finished;

    fn check(
        &self,
        tolerances: &Self::Tolerances,
        _input: &Self::Input,
        before: &Self::Output,
        after: &Self::Output,
    ) -> anyhow::Result<dbr::benchmark::PassFail<Finished, Finished>> {
        Ok(tolerances.check(before, after).pass_fail())
    }
}

//-------------//
// Load/Search //
//-------------//

#[derive(Debug)]
struct LoadAndSearch {
    load_path: dbr::files::InputFile,
    capacity: Option<usize>,
    search: inmem2::benchmark::knn::Knn,
    raw: serde_json::Value,
}

impl FromRawWith for LoadAndSearch {
    type Raw = dto::LoadAndSearch;

    fn from_raw_with(
        raw: &Self::Raw,
        mut checker: Option<&mut dbr::Checker>,
    ) -> anyhow::Result<Self> {
        let mut load_path = raw.load_path.clone();
        if let Some(checker) = checker.as_deref_mut() {
            load_path.resolve(checker)?;
        }
        let search = inmem2::benchmark::knn::Knn::from_raw_with(&raw.search, checker)?;
        Ok(Self {
            load_path,
            capacity: raw.capacity,
            search,
            raw: serde_json::to_value(raw)?,
        })
    }
}

impl std::fmt::Display for LoadAndSearch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut kv = dbr::utils::fmt::KeyValue::new();
        kv.push("load_path", &self.load_path);
        if let Some(capacity) = &self.capacity {
            kv.push("capacity", capacity);
        }
        kv.push("search", &self.search);
        write!(f, "{}", kv)
    }
}

impl dbr::Input for LoadAndSearch {
    type Raw = dto::LoadAndSearch;

    fn tag() -> &'static str {
        "inmem2-fp-search"
    }

    fn from_raw(raw: Self::Raw, checker: &mut dbr::Checker) -> anyhow::Result<Self> {
        Self::from_raw_with(&raw, Some(checker))
    }

    fn serialize(&self) -> anyhow::Result<serde_json::Value> {
        Ok(self.raw.clone())
    }

    fn example() -> Self::Raw {
        Self::Raw::example()
    }
}

struct LoadIndex {
    capacity: Option<usize>,
}

enum LoadedIndex {
    F32(Arc<inmem2::Index<di::repr::Full<f32>>>),
    F16(Arc<inmem2::Index<di::repr::Full<half::f16>>>),
    U8(Arc<inmem2::Index<di::repr::Full<u8>>>),
    I8(Arc<inmem2::Index<di::repr::Full<i8>>>),
}

impl LoadIndex {
    fn load_typed<T: di::repr::FullPrecision>(
        self,
        object: load::Object<'_>,
    ) -> load::Result<Arc<inmem2::Index<di::repr::Full<T>>>> {
        let config: diskann::graph::Config = object.field("config")?;
        let mut loader = di::repr::full::Loader::new();
        if let Some(capacity) = self.capacity {
            loader = loader.capacity(di::num::Capacity::new(capacity));
        }
        let provider = object.field_with("provider", di::provider::Loader::new(loader))?;
        if config.max_degree().get() > provider.max_degree().value() {
            return Err(load::Error::message(
                "graph max_degree exceeds provider capacity for neighbors",
            ));
        }
        Ok(Arc::new(inmem2::Index::new(config, provider, None)))
    }
}

impl<'a> load::Loader<'a> for LoadIndex {
    type Value = LoadedIndex;

    fn load(self, context: load::Context<'a>) -> load::Result<Self::Value> {
        let object = context.as_object().ok_or(load::error::Kind::TypeMismatch)?;
        if object.version() != CHECKPOINT_VERSION {
            return Err(load::error::Kind::UnknownVersion.into());
        }
        match object.field::<&str>("data_type")? {
            "float32" => self.load_typed(object).map(LoadedIndex::F32),
            "float16" => self.load_typed(object).map(LoadedIndex::F16),
            "uint8" => self.load_typed(object).map(LoadedIndex::U8),
            "int8" => self.load_typed(object).map(LoadedIndex::I8),
            other => Err(load::Error::message(format!(
                "unsupported checkpoint data_type: {other}"
            ))),
        }
    }
}

#[derive(Debug)]
struct RunLoadAndSearch;

impl dbr::Benchmark for RunLoadAndSearch {
    type Input = LoadAndSearch;
    type Output = inmem2::benchmark::knn::Stats;

    fn try_match(
        &self,
        _input: &Self::Input,
        context: &dbr::benchmark::MatchContext,
    ) -> dbr::benchmark::Score {
        context.success(0)
    }

    fn description(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "load and search a saved full-precision index")
    }

    fn run(
        &self,
        input: &Self::Input,
        _checkpoint: dbr::Checkpoint<'_>,
        mut output: &mut dyn dbr::Output,
    ) -> anyhow::Result<Self::Output> {
        writeln!(output, "{}\n", input)?;
        let start = std::time::Instant::now();
        let index = diskann_record::load::load_from_disk_with(
            &input.load_path,
            manifest_dir(&input.load_path),
            LoadIndex {
                capacity: input.capacity,
            },
        )?;
        writeln!(
            output,
            "Finished loading index in {:.3} seconds\n",
            start.elapsed().as_secs_f64(),
        )?;
        match index {
            LoadedIndex::F32(index) => input.search.search(index, Some(output)),
            LoadedIndex::F16(index) => input.search.search(index, Some(output)),
            LoadedIndex::U8(index) => input.search.search(index, Some(output)),
            LoadedIndex::I8(index) => input.search.search(index, Some(output)),
        }
    }
}

//-----------//
// Streaming //
//-----------//

#[derive(Debug)]
struct Stream {
    stream: inmem2::benchmark::bigann::Streaming,
    // The raw input.
    raw: serde_json::Value,
}

impl std::fmt::Display for Stream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.stream.fmt(f)
    }
}

impl dbr::Input for Stream {
    type Raw = inmem2::benchmark::bigann::dto::Streaming;
    fn tag() -> &'static str {
        "inmem2-fp-bigann-stream"
    }

    fn from_raw(raw: Self::Raw, checker: &mut dbr::Checker) -> anyhow::Result<Self> {
        let stream = inmem2::benchmark::bigann::Streaming::from_raw_with(&raw, Some(checker))?;
        Ok(Self {
            stream,
            raw: serde_json::to_value(raw)?,
        })
    }

    fn serialize(&self) -> anyhow::Result<serde_json::Value> {
        Ok(self.raw.clone())
    }

    fn example() -> Self::Raw {
        Self::Raw::example()
    }
}

#[derive(Debug)]
struct RunStream<T>(std::marker::PhantomData<T>);

impl<T> RunStream<T> {
    fn new() -> Self {
        Self(std::marker::PhantomData)
    }
}

impl<T> dbr::Benchmark for RunStream<T>
where
    T: di::repr::FullPrecision + diskann::graph::SampleableForStart + AsDataType,
{
    type Input = Stream;
    type Output = inmem2::benchmark::bigann::Stats;

    fn try_match(
        &self,
        input: &Stream,
        context: &dbr::benchmark::MatchContext,
    ) -> dbr::benchmark::Score {
        let mut score = context.success(0);
        match_data_type::<T>(&mut score, input.stream.data_type());
        score
    }

    fn description(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "full-precision streaming with data type {}",
            Quote(T::DATA_TYPE)
        )?;

        Ok(())
    }

    fn run(
        &self,
        input: &Stream,
        _checkpoint: dbr::Checkpoint<'_>,
        mut output: &mut dyn dbr::Output,
    ) -> anyhow::Result<Self::Output> {
        writeln!(output, "{}\n", input)?;

        let Stream { stream, raw: _ } = input;

        // Load data.
        let data = stream.load_data::<T>(Some(output))?;

        // Compute the medoid of the dataset as the single start point.
        let start = diskann::graph::StartPointStrategy::Medoid.compute(data.as_view())?;
        let config = di::repr::Full::config(
            di::num::Capacity::new(stream.max_points()),
            di::num::MaxDegree::new(stream.max_degree()),
            stream.distance(),
            start,
        )?;

        let provider = di::Provider::<_, u32>::new(config)?;
        let engine = stream.engine(provider)?;
        let runner = stream.runner(data)?;
        let stats = runner.run(engine, output)?;

        writeln!(output, "{}", stats)?;
        Ok(stats)
    }
}

///////////
// tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;
    use diskann::graph::config::{Builder, MaxDegree, PruneKind};

    fn sample_index<T: di::repr::FullPrecision>(element: T) -> inmem2::Index<di::repr::Full<T>> {
        use diskann_utils::views::rowmajor::Owned;
        use diskann_vector::distance::Metric;

        let provider = di::Provider::new(
            di::repr::Full::config(
                di::num::Capacity::new(0),
                di::num::MaxDegree::new(24),
                Metric::L2,
                Owned::row_vector(Box::new([element])),
            )
            .unwrap(),
        )
        .unwrap();
        let mut builder = Builder::new(16, MaxDegree::new(24), 50, PruneKind::TriangleInequality);
        builder
            .alpha(1.75)
            .max_backedges(8)
            .saturate_after_prune(true);
        inmem2::Index::new(builder.build().unwrap(), provider, None)
    }

    #[test]
    fn checkpoint_dispatches_by_element_type() {
        fn reload<T: di::repr::FullPrecision + AsDataType>(element: T) -> LoadedIndex {
            let memory = save::save_to_memory(&IndexCheckpoint(&sample_index(element))).unwrap();
            load::load_from_memory_with(&memory, LoadIndex { capacity: None }).unwrap()
        }

        assert!(matches!(reload(0.0f32), LoadedIndex::F32(_)));
        assert!(matches!(reload(half::f16::ZERO), LoadedIndex::F16(_)));
        assert!(matches!(reload(0u8), LoadedIndex::U8(_)));
        assert!(matches!(reload(0i8), LoadedIndex::I8(_)));
    }

    #[test]
    fn checkpoint_restores_graph_config() {
        let mut index = sample_index(0.0f32);
        let dir = tempfile::tempdir().unwrap();
        let manifest = dir.path().join("metadata.json");
        save_index(&index, &manifest).unwrap();
        let loader = || LoadIndex { capacity: Some(4) };
        let LoadedIndex::F32(restored) =
            load::load_from_disk_with(&manifest, dir.path(), loader()).unwrap()
        else {
            panic!("expected a float32 checkpoint");
        };
        assert_eq!(restored.config, index.config);
        assert_eq!(restored.provider().capacity(), di::num::Capacity::new(4));

        index.config = Builder::new(16, MaxDegree::new(25), 50, PruneKind::TriangleInequality)
            .build()
            .unwrap();
        let memory = save::save_to_memory(&IndexCheckpoint(&index)).unwrap();
        let err = load::load_from_memory_with(&memory, loader())
            .err()
            .unwrap();
        assert!(!err.is_recoverable());
        assert!(err.to_string().contains("max_degree"));
    }

    #[test]
    fn unsupported_checkpoint_type_is_rejected_before_loading_the_index() {
        struct Unsupported;
        impl save::Save for Unsupported {
            const VERSION: Version = CHECKPOINT_VERSION;

            fn save(&self, _: save::Context<'_>) -> save::Result<save::Record<'_>> {
                let mut record = save::Record::empty();
                record.insert("data_type", "float64")?;
                Ok(record)
            }
        }
        let memory = save::save_to_memory(&Unsupported).unwrap();
        let err = load::load_from_memory_with(&memory, LoadIndex { capacity: None })
            .err()
            .unwrap();
        assert!(err
            .to_string()
            .contains("unsupported checkpoint data_type: float64"));
        assert!(!err.is_recoverable());
    }

    #[test]
    fn test_example_parses() {
        assert!(BuildAndSearch::from_raw_with(&dto::BuildAndSearch::example(), None).is_ok());
        assert!(LoadAndSearch::from_raw_with(&dto::LoadAndSearch::example(), None).is_ok());
    }

    #[test]
    fn inmem2_save_and_load_search_integration() -> anyhow::Result<()> {
        use crate::tests::run_example_job;

        let temp = tempfile::tempdir()?;
        let manifest = temp.path().join("index.json");
        let built = run_example_job::<RunBuildAndSearch<f32>>("inmem2.json", |job| {
            job.save_path = Some(manifest.clone());
        })?;
        let restored = run_example_job::<RunLoadAndSearch>("inmem2-search.json", |job| {
            job.load_path = dbr::files::InputFile::new(manifest);
        })?;
        let expected: Vec<_> = built.search.average_recalls().collect();
        assert!(
            expected.last().is_some_and(|&recall| recall > 0.9),
            "SIFT build recall: {expected:?}"
        );
        assert_eq!(restored.average_recalls().collect::<Vec<_>>(), expected);
        Ok(())
    }
}
