/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Utilities for running `diskann-benchmark-runner` based examples and regression tests
//! in crate level tests.
//!
//! The suggested workflow is to have example JSONs checked-in to the repository and to use
//! [`run_example`] or [`run_value`] to ensure that the examples run and complete as expected.
//!
//! Unlike the CLI, these helpers:
//!
//! * Allow running in debug builds.
//! * Keep results in memory and do not write result or checkpoint files. Benchmarks may
//!   still write their own artifacts (e.g., to `output_directory`).
//! * Capture benchmark output, attaching it to the returned error on failure.
//!
//! ## Baseline Tests and Generation
//!
//! A more advanced version of the smoke tests that simply involve running the benchmark is
//! to validate the results of a run with a previously generated baseline using this crate's
//! [regression](crate::benchmark::Regression) checks.
//!
//! The helper [`run_regression`] helps a lot here. Refer to that function's documentation.

use std::path::Path;

use anyhow::Context;
use diskann_utils::testing::{diskann_test_env_hint, should_overwrite_baselines};

use crate::{
    Output, Registry,
    output::Memory,
    runner::{Run, Sink, Source, check},
};

// Reexport `runner::Results`.
//
// If changing this reexport, update the note in `lib.rs`.
pub use crate::runner::Results;

/// Run an example workload located at `input` against the benchmarks in `registry`.
///
/// Relative search directories are resolved against `search_root`.
pub fn run_example(
    registry: &Registry,
    input: &Path,
    search_root: &Path,
) -> anyhow::Result<Results> {
    run_example_inner(registry, Source::File(input), search_root)
}

/// Run an example workload in `input` against the benchmarks in `registry`.
///
/// This is used in situations where benchmark tests want to pre-process their input before
/// execution.
///
/// Relative search directories are resolved against `search_root`.
pub fn run_value(
    registry: &Registry,
    input: &serde_json::Value,
    search_root: &Path,
) -> anyhow::Result<Results> {
    run_example_inner(registry, Source::Value(input), search_root)
}

fn run_example_inner(
    registry: &Registry,
    source: Source<'_>,
    search_root: &Path,
) -> anyhow::Result<Results> {
    let mut memory = Memory::new();
    Run::new(source, Sink::Null, true)
        .with_search_root(search_root)
        .run(registry, &mut memory)
        .map_err(|err| with_output(err, "Benchmark run failed", memory))
}

/// Run a benchmark and compare its results with a `baseline`, or regenerate the baseline.
///
/// Baseline regeneration is determined by [`should_overwrite_baselines`], so this
/// automatically applies the DiskANN workspace's convention with `DISKANN_TEST=overwrite`.
///
/// When regenerating, the fresh results are first checked against themselves using
/// `tolerance`. The baseline is only replaced if this check succeeds; otherwise, any
/// existing baseline is left untouched.
///
/// Relative search directories are resolved against `search_root`. If it is absolute, its
/// path prefix is removed from matching strings in fresh results before comparison or saving.
///
/// # Errors
///
/// Returns an error if:
///
/// * Not regenerating and `baseline` does not exist. The error includes a hint for how to
///   regenerate it.
/// * The benchmark run fails or produces no results.
/// * The regression check fails or reports a regression.
/// * Writing the regenerated baseline fails.
///
/// Benchmark and check errors include their captured output.
pub fn run_regression(
    registry: &Registry,
    input: &Path,
    tolerance: &Path,
    baseline: &Path,
    search_root: &Path,
) -> anyhow::Result<()> {
    run_regression_inner(
        registry,
        input,
        tolerance,
        baseline,
        search_root,
        should_overwrite_baselines(),
    )
}

fn run_regression_inner(
    registry: &Registry,
    input: &Path,
    tolerance: &Path,
    baseline: &Path,
    search_root: &Path,
    regenerate: bool,
) -> anyhow::Result<()> {
    if !regenerate && !baseline.exists() {
        anyhow::bail!(
            "missing baseline {} - this can likely be regenerated with {}",
            baseline.display(),
            diskann_test_env_hint(),
        );
    }

    // Run the benchmark, capturing its output in `memory`. Results are kept in memory and
    // not written to a file.
    let mut memory = Memory::new();
    let results = match Run::new(Source::File(input), Sink::Null, true)
        .with_search_root(search_root)
        .run(registry, &mut memory)
    {
        Ok(results) => results,
        Err(err) => return Err(with_output(err, "Benchmark run failed", memory)),
    };
    anyhow::ensure!(
        !results.is_empty(),
        "no benchmark results for {}",
        input.display()
    );
    let mut results = results.into_value();

    crate::ux::scrub_all(&mut results, search_root, "");

    // If we're regenerating, then compare the fresh results with themselves.
    //
    // Poorly implemented tolerance checks will fail, so we can catch them a bit earlier.
    let before = if regenerate {
        Source::Value(&results)
    } else {
        Source::File(baseline)
    };

    // Separate benchmark output from check output in error messages.
    memory.sink().write_all(b"\n\n")?;

    // Run the regression check!
    check::Run::new(
        Source::File(tolerance),
        Source::File(input),
        before,
        Source::Value(&results),
        Sink::Null,
    )
    .with_search_root(search_root)
    .run(registry, &mut memory)
    .map_err(|err| with_output(err, "Regression check failed", memory))?;

    // Save!
    if regenerate {
        crate::result::atomic_save(baseline, &results)
            .with_context(|| format!("failed to regenerate baseline {}", baseline.display()))?;
    }

    Ok(())
}

fn with_output(err: anyhow::Error, stage: &str, memory: Memory) -> anyhow::Error {
    let bytes = memory.into_inner();
    if bytes.is_empty() {
        err.context(stage.to_owned())
    } else {
        err.context(format!("{stage}\n\n{}", String::from_utf8_lossy(&bytes)))
    }
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    //! The tests here reuse the crate level UX tests and verify that we get the same
    //! results as are expected there.
    //!
    //! For the regression tests and baseline generation, we set up temporary directories
    //! with the various success and failure situations.

    use super::*;

    use std::{fs, path::PathBuf};

    use diskann_utils::assert_contains;

    use crate::test::{TestConfig, register_benchmarks};

    fn regression_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/regression")
    }

    fn fixture(name: &str, file: &str) -> PathBuf {
        regression_root().join(name).join(file)
    }

    fn registry() -> Registry {
        let mut registry = Registry::new();
        register_benchmarks(&mut registry, &TestConfig::new()).unwrap();
        registry
    }

    fn read_json(path: &Path) -> serde_json::Value {
        serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
    }

    /// Test that standard example runs match checked-in results.
    #[test]
    fn run_example_and_value_return_fixture_results() {
        let input_path = fixture("check-run-pass-0", "input.json");
        let expected = read_json(&fixture("check-run-pass-0", "output.json"));
        let input = read_json(&input_path);
        let registry = registry();

        let from_file = run_example(&registry, &input_path, Path::new(".")).unwrap();
        let from_value = run_value(&registry, &input, Path::new(".")).unwrap();

        assert_eq!(from_file.into_value(), expected);
        assert_eq!(from_value.into_value(), expected);
    }

    #[test]
    fn regression_compares_passing_and_failing_fixtures() {
        let registry = registry();
        let root = regression_root();

        // Passing run should succeed.
        let pass = root.join("check-run-pass-0");
        run_regression_inner(
            &registry,
            &pass.join("input.json"),
            &pass.join("tolerances.json"),
            &pass.join("output.json"),
            &pass,
            false,
        )
        .unwrap();

        // Failing run should fail.
        let fail = root.join("check-run-fail-0");
        let err = run_regression_inner(
            &registry,
            &fail.join("input.json"),
            &fail.join("tolerances.json"),
            &fail.join("output.json"),
            &fail,
            false,
        )
        .unwrap_err();

        // The CLI prints the check output followed by the error, which should match the
        // captured output attached to the error followed by its cause.
        let expected = fs::read_to_string(fail.join("stdout.txt")).unwrap();
        let message = format!("{err}{}", err.root_cause());
        assert!(message.starts_with("Regression check failed"), "{message}");
        assert!(message.ends_with(&expected), "{message}");
        assert!(message.contains("hello: int8\n\nCheck 1 of 2"), "{message}");
    }

    #[test]
    fn missing_baseline_includes_regeneration_hint() {
        let dir = tempfile::tempdir().unwrap();
        let fixture = regression_root().join("check-run-pass-0");
        let baseline = dir.path().join("missing-baseline.json");

        let err = run_regression_inner(
            &registry(),
            &fixture.join("input.json"),
            &fixture.join("tolerances.json"),
            &baseline,
            &fixture,
            false,
        )
        .unwrap_err();

        let message = format!("{err:#}");
        assert_contains!(message, "missing baseline");
        assert_contains!(message, "DISKANN_TEST=overwrite");
    }

    #[test]
    fn regeneration_writes_results_that_can_be_compared() {
        let dir = tempfile::tempdir().unwrap();
        let fixture = regression_root().join("check-run-pass-0");
        let baseline = dir.path().join("baseline.json");
        let registry = registry();

        run_regression_inner(
            &registry,
            &fixture.join("input.json"),
            &fixture.join("tolerances.json"),
            &baseline,
            &fixture,
            true,
        )
        .unwrap();

        assert_eq!(
            read_json(&baseline),
            read_json(&fixture.join("output.json")),
            "a baseline file should have been generated and it should match the expected output",
        );

        // Rerunning against the newly generated baseline should succeed.
        run_regression_inner(
            &registry,
            &fixture.join("input.json"),
            &fixture.join("tolerances.json"),
            &baseline,
            &fixture,
            false,
        )
        .unwrap();
    }

    #[test]
    fn regression_rejects_empty_results_without_replacing_baseline() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("input.json");
        let tolerance = dir.path().join("tolerances.json");
        let baseline = dir.path().join("baseline.json");
        fs::write(&input, crate::jobs::Jobs::example().unwrap()).unwrap();
        fs::write(&tolerance, crate::internal::regression::Raw::example()).unwrap();
        fs::write(&baseline, "previous baseline").unwrap();

        for regenerate in [false, true] {
            let err = run_regression_inner(
                &Registry::new(),
                &input,
                &tolerance,
                &baseline,
                dir.path(),
                regenerate,
            )
            .unwrap_err();
            assert_contains!(format!("{err:#}"), "no benchmark results");
        }
        assert_eq!(fs::read_to_string(&baseline).unwrap(), "previous baseline");
    }

    #[test]
    fn failed_regeneration_leaves_existing_baseline_untouched() {
        let dir = tempfile::tempdir().unwrap();
        let fixture = regression_root().join("check-run-fail-0");
        let baseline = dir.path().join("baseline.json");
        fs::write(&baseline, "previous baseline").unwrap();

        let err = run_regression_inner(
            &registry(),
            &fixture.join("input.json"),
            &fixture.join("tolerances.json"),
            &baseline,
            &fixture,
            true,
        )
        .unwrap_err();
        assert_contains!(format!("{err:#}"), "Regression check failed");
        assert_eq!(fs::read_to_string(&baseline).unwrap(), "previous baseline");
    }
}
