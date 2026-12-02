/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::{
    io::Write,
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
    registry.register_regression(
        "inmem2-f32",
        RunBuildSearchAndSave::<f32>::new(Some(save_index)),
    )?;
    // Persistence only for f32; f16 and u8 can come in a future PR with other save impls
    registry.register_regression("inmem2-f16", RunBuildSearchAndSave::<half::f16>::new(None))?;
    registry.register_regression("inmem2-u8", RunBuildSearchAndSave::<u8>::new(None))?;

    registry.register("inmem2-f32-search", RunLoadAndSearch)?;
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
    pub(super) struct BuildSearchAndSave {
        pub(super) data: inmem2::common::dto::Data,
        pub(super) build: inmem2::benchmark::build::dto::Config,
        pub(super) search: inmem2::benchmark::knn::dto::Knn,
        pub(super) save_path: PathBuf,
    }

    impl BuildSearchAndSave {
        pub(super) fn example() -> Self {
            Self {
                data: inmem2::common::dto::Data::example(),
                build: inmem2::benchmark::build::dto::Config::example(),
                search: inmem2::benchmark::knn::dto::Knn::example(),
                save_path: PathBuf::new(),
            }
        }
    }

    #[derive(Debug, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub(super) struct LoadAndSearch {
        pub(super) load_path: dbr::files::InputFile,
        #[serde(default, skip_serializing_if = "Option::is_none")]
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
// Build/Search/Save //
//-------------------//

#[derive(Debug)]
struct BuildSearchAndSave {
    data: inmem2::common::Data,
    build: inmem2::benchmark::build::Config,
    search: inmem2::benchmark::knn::Knn,
    save_path: PathBuf,
    // The raw input.
    raw: serde_json::Value,
}

impl FromRawWith for BuildSearchAndSave {
    type Raw = dto::BuildSearchAndSave;

    fn from_raw_with(
        raw: &dto::BuildSearchAndSave,
        mut checker: Option<&mut dbr::Checker>,
    ) -> anyhow::Result<Self> {
        let dto::BuildSearchAndSave {
            data,
            build,
            search,
            save_path,
        } = raw;

        let data = inmem2::common::Data::from_raw_with(data, checker.as_deref_mut())?;
        let build = inmem2::benchmark::build::Config::from_raw(build, data.distance())?;
        let save_path = if save_path.as_os_str().is_empty() {
            PathBuf::new()
        } else {
            anyhow::ensure!(
                data.data_type() == dbr::utils::datatype::DataType::Float32,
                "inmem2 persistence currently supports only float32 vectors",
            );
            let filename = save_path
                .file_name()
                .ok_or_else(|| anyhow::anyhow!("save_path must name a manifest file"))?;
            match checker.as_deref_mut() {
                Some(checker) => checker.register_output(save_path.parent())?.join(filename),
                None => save_path.clone(),
            }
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

impl std::fmt::Display for BuildSearchAndSave {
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
        let formatted_save_path = save_path.display();
        if !save_path.as_os_str().is_empty() {
            kv.push("save_path", &formatted_save_path);
        }
        write!(f, "{}", kv)
    }
}

impl dbr::Input for BuildSearchAndSave {
    type Raw = dto::BuildSearchAndSave;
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

type SaveIndex<T> = fn(&inmem2::Index<di::repr::Full<T>>, &Path) -> anyhow::Result<()>;

struct IndexCheckpoint<'a>(&'a inmem2::Index<di::repr::Full<f32>>);

impl save::Save for IndexCheckpoint<'_> {
    const VERSION: Version = Version::new(0, 1);

    fn save(&self, context: save::Context<'_>) -> save::Result<save::Record<'_>> {
        let config = &self.0.config;
        let provider = self.0.provider();
        Ok(diskann_record::save_fields!(context, [config, provider]))
    }
}

fn manifest_dir(path: &Path) -> &Path {
    path.parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}

fn save_index(index: &inmem2::Index<di::repr::Full<f32>>, path: &Path) -> anyhow::Result<()> {
    save::save_to_disk(&IndexCheckpoint(index), manifest_dir(path), path)?;
    Ok(())
}

#[derive(Debug)]
struct RunBuildSearchAndSave<T: di::repr::FullPrecision> {
    save: Option<SaveIndex<T>>,
}

impl<T: di::repr::FullPrecision> RunBuildSearchAndSave<T> {
    fn new(save: Option<SaveIndex<T>>) -> Self {
        Self { save }
    }
}

impl<T> dbr::Benchmark for RunBuildSearchAndSave<T>
where
    T: di::repr::FullPrecision + diskann::graph::SampleableForStart + AsDataType,
{
    type Input = BuildSearchAndSave;
    type Output = inmem2::benchmark::BuildAndSearchStats;

    fn try_match(
        &self,
        input: &BuildSearchAndSave,
        context: &dbr::benchmark::MatchContext,
    ) -> dbr::benchmark::Score {
        let mut score = context.success(0);
        match_data_type::<T>(&mut score, input.data.data_type());
        score
    }

    fn description(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "full-precision static build+search+save with data type {}",
            Quote(T::DATA_TYPE)
        )?;

        Ok(())
    }

    fn run(
        &self,
        input: &BuildSearchAndSave,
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
        if !input.save_path.as_os_str().is_empty() {
            let save = self
                .save
                .ok_or_else(|| anyhow::anyhow!("saving this data type is not supported"))?;
            save(engine.index(), &input.save_path)?;
            writeln!(output, "Saved index to {}", input.save_path.display())?;
        }
        let search = input
            .search
            .search::<T, _>(engine.index().clone(), Some(output))?;

        Ok(Self::Output { build, search })
    }
}

impl<T> dbr::benchmark::Regression for RunBuildSearchAndSave<T>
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

impl<'a> load::Loader<'a> for LoadIndex {
    type Value = inmem2::Index<di::repr::Full<f32>>;

    fn load(self, context: load::Context<'a>) -> load::Result<Self::Value> {
        let object = context.as_object().ok_or(load::error::Kind::TypeMismatch)?;
        if object.version() != <IndexCheckpoint<'_> as save::Save>::VERSION {
            return Err(load::error::Kind::UnknownVersion.into());
        }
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
        Ok(diskann::graph::DiskANNIndex::new(config, provider, None))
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
        writeln!(f, "load and search a saved full-precision float32 index")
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
        input.search.search::<f32, _>(Arc::new(index), Some(output))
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

    #[test]
    fn checkpoint_restores_graph_config() {
        use diskann::graph::config::{Builder, MaxDegree, PruneKind};
        use diskann_utils::views::rowmajor::Owned;
        use diskann_vector::distance::Metric;

        let provider = di::Provider::new(
            di::repr::Full::config(
                di::num::Capacity::new(0),
                di::num::MaxDegree::new(24),
                Metric::L2,
                Owned::row_vector(Box::new([0.0f32])),
            )
            .unwrap(),
        )
        .unwrap();
        let mut builder = Builder::new(16, MaxDegree::new(24), 50, PruneKind::TriangleInequality);
        builder
            .alpha(1.75)
            .max_backedges(8)
            .saturate_after_prune(true);
        let mut index = inmem2::Index::new(builder.build().unwrap(), provider, None);
        let dir = tempfile::tempdir().unwrap();
        let manifest = dir.path().join("metadata.json");
        save_index(&index, &manifest).unwrap();
        let loader = || LoadIndex { capacity: Some(4) };
        let restored = load::load_from_disk_with(&manifest, dir.path(), loader()).unwrap();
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
    fn test_example_parses() {
        assert!(
            BuildSearchAndSave::from_raw_with(&dto::BuildSearchAndSave::example(), None,).is_ok()
        );
        assert!(LoadAndSearch::from_raw_with(&dto::LoadAndSearch::example(), None).is_ok());
        let example: serde_json::Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/example/inmem2-search.json",
        )))
        .unwrap();
        let raw = serde_json::from_value(example["jobs"][0]["content"].clone()).unwrap();
        assert!(LoadAndSearch::from_raw_with(&raw, None).is_ok());
    }

    #[test]
    fn test_save_path_is_required_and_float32_only() {
        let mut json = serde_json::to_value(dto::BuildSearchAndSave::example()).unwrap();
        assert_eq!(json["save_path"], "");

        let mut missing = json.clone();
        missing.as_object_mut().unwrap().remove("save_path");
        assert!(serde_json::from_value::<dto::BuildSearchAndSave>(missing).is_err());

        for data_type in [
            dbr::utils::datatype::DataType::Float16,
            dbr::utils::datatype::DataType::UInt8,
        ] {
            json["data"]["data_type"] = serde_json::to_value(data_type).unwrap();
            let raw = serde_json::from_value(json.clone()).unwrap();
            assert!(BuildSearchAndSave::from_raw_with(&raw, None).is_ok());

            json["save_path"] = serde_json::json!("index.json");
            let raw = serde_json::from_value(json.clone()).unwrap();
            assert!(BuildSearchAndSave::from_raw_with(&raw, None).is_err());
            json["save_path"] = serde_json::json!("");
        }
    }
}
