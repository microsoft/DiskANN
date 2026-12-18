/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Command-line benchmarks for DiskANN.

mod disk_index;
mod exhaustive;
mod filters;
mod flat;
mod index;
mod inputs;
mod multi_vector;
mod utils;

use diskann_benchmark_runner as dbr;

fn main() -> Result<(), anyhow::Error> {
    let cli = Cli::parse();
    let mut output = dbr::output::default();
    cli.run(&mut output)
}

fn registry() -> anyhow::Result<dbr::Registry> {
    let mut registry = dbr::Registry::new();
    exhaustive::register_benchmarks(&mut registry)?;
    disk_index::register_benchmarks(&mut registry)?;
    flat::register_benchmarks(&mut registry)?;
    index::register_benchmarks(&mut registry)?;
    filters::register_benchmarks(&mut registry)?;
    multi_vector::register_benchmarks(&mut registry)?;
    Ok(registry)
}

/// The top-level CLI for the benchmark binary.
///
/// We have some additional arguments on top of [`dbr::App`] for performance warnings.
#[derive(Debug, clap::Parser)]
struct Cli {
    /// Suppress compilation target related performance warnings.
    #[arg(long, action)]
    quiet: bool,

    #[command(flatten)]
    app: dbr::App,
}

// This controls printing of a banner warning if the benchmark tool is compiled for the
// `x86-64` target CPU instead of `x86-64-v3`. The former will likely lead to misleading
// performance, but is Rust's default when building for `x86-64` and can thus be a common
// source of performance confusion.
//
// The diagnostic can be suppressed by passing the `--quiet` flag.
impl Cli {
    fn parse() -> Self {
        <Self as clap::Parser>::parse()
    }

    fn run(&self, output: &mut dyn dbr::Output) -> anyhow::Result<()> {
        self.check_target(output)?;

        // Collect benchmarks.
        self.app.run(&registry()?, output)
    }

    #[cfg(test)]
    fn from_commands(commands: dbr::app::Commands, quiet: bool) -> Self {
        Self {
            quiet,
            app: dbr::App::from_commands(commands),
        }
    }

    #[cfg(target_arch = "x86_64")]
    fn check_target(&self, mut output: &mut dyn dbr::Output) -> anyhow::Result<()> {
        use diskann_wide::Architecture;
        use std::io::Write;

        // The trick we use here is to inspect the compile-time architecture of `diskann-wide`.
        //
        // If the `x86_64::V3` architecture is reachable from `diskann_wide::ARCH`, then we know
        // that most of the optimizations we care about should be present.
        if !self.quiet
            && diskann_wide::arch::Current::level() < diskann_wide::arch::x86_64::V3::level()
        {
            let message = r#"
WARNING

> This application was compiled without AVX2 support.
> It is recommended to set the target CPU to at least
> `x86-64-v3` for best performance.
>
> This can be done by using the environment variable
>     RUSTFLAGS="-Ctarget-cpu=x86-64-v3"
> before compiling this binary with Cargo.
>
> This warning can be suppressed by passing the `--quiet` flag
> before any of the documented commands.
"#;
            writeln!(output, "{}", message)?;
        }

        Ok(())
    }

    #[cfg(target_arch = "aarch64")]
    fn check_target(&self, mut output: &mut dyn dbr::Output) -> anyhow::Result<()> {
        use std::io::Write;
        if !self.quiet {
            let message = r#"
WARNING

> Support for AArch64 has not yet been optimized.
>
> Performance may not be representative.
>
> This warning can be suppressed by passing the `--quiet` flag
> before any of the documented commands.
"#;
            writeln!(output, "{}", message)?;
        }

        Ok(())
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    fn check_target(&self, mut _output: &mut dyn dbr::Output) -> anyhow::Result<()> {
        Ok(())
    }
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;

    use std::path::Path;

    use diskann_benchmark_runner::{app::Commands, output::Memory, testing::run_example};
    use diskann_utils::assert_contains;

    #[cfg(any(feature = "disk-index", feature = "bftree"))]
    fn load_from_file<T>(path: &std::path::Path) -> T
    where
        T: for<'a> serde::Deserialize<'a>,
    {
        let file = std::fs::File::open(path).unwrap();
        let reader = std::io::BufReader::new(file);
        serde_json::from_reader(reader).unwrap()
    }

    #[cfg(any(feature = "disk-index", feature = "bftree"))]
    fn value_from_file(path: &std::path::Path) -> serde_json::Value {
        load_from_file(path)
    }

    // The directory containing the benchmark executable.
    fn project_directory() -> std::path::PathBuf {
        env!("CARGO_MANIFEST_DIR").into()
    }

    // The directory containing example inputs.
    fn example_directory() -> std::path::PathBuf {
        project_directory().join("example")
    }

    // The directory containing test tolerances and baselines
    #[cfg(feature = "inmem2")]
    fn test_directory() -> std::path::PathBuf {
        project_directory().join("test")
    }

    // The directories containing input data in the example inputs.
    fn root_directory() -> std::path::PathBuf {
        project_directory().parent().unwrap().to_path_buf()
    }

    #[cfg(feature = "disk-index")]
    fn prefix_output_directory(raw: &mut serde_json::Value, root: &std::path::Path) {
        let directory = match raw.get("output_directory") {
            None | Some(serde_json::Value::Null) => root.to_path_buf(),
            Some(serde_json::Value::String(directory)) => root.join(directory),
            Some(value) => panic!("Expected a String or null for output_directory - got {value}"),
        };
        raw["output_directory"] = directory.to_str().unwrap().into();
    }

    /// Run the test pointed to by `path` and the expected success. This will parse the
    /// benchmark input at `path` and run the associated benchmarks.
    ///
    /// The intention is for use of feature gated benchmarks. If `should_succeed == false`,
    /// then we check that the benchmark fails and that the error message contains the
    /// associated feature.
    ///
    /// Otherwise, we assert that it succeeds and that at least one benchmark was actually
    /// executed.
    fn gated_test(path: &Path, should_succeed: bool, feature: &str) {
        let registry = registry().unwrap();
        let results = run_example(&registry, path, &root_directory());
        check_results(results, should_succeed, feature);
    }

    fn check_results(
        result: anyhow::Result<dbr::testing::Results>,
        expected_success: bool,
        feature: &str,
    ) {
        match result {
            Ok(results) => {
                if expected_success {
                    assert!(!results.is_empty(), "empty benchmarks should not be run");
                } else {
                    panic!("test for feature {feature} succeeded when success was not expected");
                }
            }
            Err(err) => {
                if expected_success {
                    panic!("test for feature {feature} failed unexpectedly\n\n{err:#}");
                } else {
                    // Ensure that the formatted error message contains the requested feature.
                    assert_contains!(format!("{err:#}"), format!("\"{feature}\""));
                }
            }
        }
    }

    /////////////////////////
    //    Flat Search      //
    /////////////////////////

    #[test]
    fn flat_search_integration() {
        let results = run_example(
            &registry().unwrap(),
            &example_directory().join("flat-index.json"),
            &root_directory(),
        )
        .unwrap();

        assert!(!results.is_empty());
    }

    ////////////////////////////
    //     BF-Tree Index      //
    ////////////////////////////

    #[test]
    fn graph_index_bftree_integration() {
        gated_test(
            &example_directory().join("graph-index-bftree.json"),
            cfg!(feature = "bftree"),
            "bftree",
        );
    }

    #[test]
    fn graph_index_bftree_spherical_integration() {
        gated_test(
            &example_directory().join("graph-index-bftree-spherical.json"),
            cfg!(feature = "bftree"),
            "bftree",
        );
    }

    #[test]
    fn graph_index_bftree_stream_integration() {
        gated_test(
            &example_directory().join("graph-index-bftree-stream.json"),
            cfg!(feature = "bftree"),
            "bftree",
        );
    }

    #[test]
    #[cfg(feature = "bftree")]
    fn graph_index_bftree_save_load_roundtrip() {
        let raw = value_from_file(&example_directory().join("graph-index-bftree.json"));
        let (_tempdir, save_path) = run_bftree_save_roundtrip(raw);

        // Verify the saved index can be loaded back.
        use diskann_bftree::{BfTreeProvider, NoStore};
        use diskann_providers::storage::{FileStorageProvider, LoadWith};

        let rt = tokio::runtime::Runtime::new().unwrap();
        let _loaded: BfTreeProvider<f32, NoStore> = rt
            .block_on(<BfTreeProvider<f32, NoStore>>::load_with(
                &FileStorageProvider,
                &save_path.to_str().unwrap().to_owned(),
            ))
            .expect("saved full-precision bftree index should load back");
    }

    #[test]
    #[cfg(feature = "bftree")]
    fn graph_index_bftree_spherical_save_load_roundtrip() {
        let raw = value_from_file(&example_directory().join("graph-index-bftree-spherical.json"));
        let (_tempdir, save_path) = run_bftree_save_roundtrip(raw);

        // Verify the saved index can be loaded back.
        use diskann_bftree::{quant::QuantVectorProvider, BfTreeProvider};
        use diskann_providers::storage::{FileStorageProvider, LoadWith};

        let rt = tokio::runtime::Runtime::new().unwrap();
        let _loaded: BfTreeProvider<f32, QuantVectorProvider> = rt
            .block_on(<BfTreeProvider<f32, QuantVectorProvider>>::load_with(
                &FileStorageProvider,
                &save_path.to_str().unwrap().to_owned(),
            ))
            .expect("saved spherical bftree index should load back");
    }

    /// Run a bftree benchmark with `save_path` injected into the build config.
    ///
    /// Returns [`tempfile::TempDir`] to keep the temporary directory alive in the caller's
    /// context.
    #[cfg(feature = "bftree")]
    fn run_bftree_save_roundtrip(
        mut raw: serde_json::Value,
    ) -> (tempfile::TempDir, std::path::PathBuf) {
        let tempdir = tempfile::tempdir().unwrap();
        let save_prefix = tempdir.path().join("bftree_roundtrip");
        let save_prefix_str = save_prefix.to_str().unwrap();
        raw["jobs"][0]["content"]["build"]["save_path"] =
            serde_json::Value::String(save_prefix_str.to_string());

        // Enable snapshots on each store config so save_with can snapshot the trees.
        let content = &mut raw["jobs"][0]["content"];
        for key in ["vector_store_config", "neighbor_store_config"] {
            if let Some(cfg) = content[key].as_object_mut() {
                cfg.insert("use_snapshot".into(), serde_json::Value::Bool(true));
            }
        }
        if let Some(cfg) = content.get_mut("quant_store_config") {
            if let Some(obj) = cfg.as_object_mut() {
                obj.insert("use_snapshot".into(), serde_json::Value::Bool(true));
            }
        }

        dbr::testing::run_value(&registry().unwrap(), &raw, &root_directory()).unwrap();
        (tempdir, save_prefix)
    }

    //---------------//
    // diskann-inmem //
    //---------------//

    #[test]
    #[cfg(feature = "inmem2")]
    fn inmem_regression() {
        let test_dir = test_directory().join("graph");
        dbr::testing::run_regression(
            &registry().unwrap(),
            &example_directory().join("inmem2.json"),
            &test_dir.join("inmem2-tolerance.json"),
            &test_dir.join("inmem2-baseline.json"),
            &root_directory(),
        )
        .unwrap();
    }

    #[test]
    fn inmem_integration() {
        let paths = [example_directory().join("inmem2-stream-small.json")];

        for path in paths {
            gated_test(&path, cfg!(feature = "inmem2"), "inmem2");
        }
    }

    ////////////////////////////
    //  MinMax Quantization   //
    ////////////////////////////

    #[test]
    fn minmax_quantization_integration() {
        gated_test(
            &example_directory().join("minmax-exhaustive.json"),
            cfg!(feature = "minmax-quantization"),
            "minmax-quantization",
        );
    }

    ////////////////////////////
    // Spherical Quantization //
    ////////////////////////////

    #[test]
    fn spherical_quantization_intergration() {
        gated_test(
            &example_directory().join("spherical-exhaustive.json"),
            cfg!(feature = "spherical-quantization"),
            "spherical-quantization",
        );
    }

    ///////////////////
    // Filter Search //
    ///////////////////

    #[test]
    fn label_index_integration() {
        let results = run_example(
            &registry().unwrap(),
            &example_directory().join("metadata-index.json"),
            &root_directory(),
        )
        .unwrap();

        assert!(!results.is_empty());
    }

    /// Filtered disk search end-to-end: drives the disk-index backend through
    /// `disk-index-filter.json`
    #[test]
    #[cfg(feature = "disk-index")]
    fn disk_index_filter_integration() {
        let mut raw = value_from_file(&example_directory().join("disk-index-filter.json"));
        let tempdir = tempfile::tempdir().unwrap();
        prefix_output_directory(&mut raw, tempdir.path());

        std::fs::create_dir_all(raw["output_directory"].as_str().unwrap()).unwrap();

        let results = dbr::testing::run_value(&registry().unwrap(), &raw, &root_directory())
            .expect("disk-index-filter run failed");

        assert_eq!(
            results.len(),
            2,
            "expected both graph and flat search results"
        );
    }

    //////////////////////////
    // Product Quantization //
    //////////////////////////

    #[test]
    fn product_quantization_intergration() {
        gated_test(
            &example_directory().join("product-exhaustive.json"),
            cfg!(feature = "product-quantization"),
            "product-quantization",
        );
    }

    ///////////////////
    // Multi-Vector  //
    ///////////////////

    #[test]
    fn multi_vector_integration() {
        gated_test(
            &example_directory().join("multi-vector.json"),
            cfg!(feature = "multi-vector"),
            "multi-vector",
        );
    }

    #[test]
    #[cfg(feature = "multi-vector")]
    fn multi_vector_check_verify() {
        let input_path = example_directory().join("multi-vector.json");
        let tolerance_path = project_directory()
            .join("perf_test_inputs")
            .join("multi-vector-tolerance.json");

        let command = Commands::Check(dbr::app::Check::Verify {
            tolerances: tolerance_path,
            input_file: input_path,
        });

        let cli = Cli::from_commands(command, true);
        let mut output = Memory::new();
        cli.run(&mut output).unwrap();
        println!(
            "output = {}",
            String::from_utf8(output.into_inner()).unwrap()
        );
    }

    #[test]
    fn quiet_suppresses_check_target_warning() {
        let cli = Cli::from_commands(Commands::Skeleton, true);
        let mut output = Memory::new();
        cli.check_target(&mut output).unwrap();
        assert!(output.into_inner().is_empty());
    }

    // Smoke test: `check_target` should succeed regardless of the `--quiet` flag or the
    // compile-time architecture level. We intentionally do not assert on the output content
    // because whether a warning is emitted depends on the target CPU the tests were compiled
    // for.
    #[test]
    fn check_target_smoke_test() {
        let cli = Cli::from_commands(Commands::Skeleton, false);
        let mut output = Memory::new();
        cli.check_target(&mut output).unwrap();
    }
}
