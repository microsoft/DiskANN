/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::path::Path;

use anyhow::Context;
use diskann_utils::testing::{diskann_test_env_hint, should_overwrite_baselines};

use crate::{
    Registry,
    output::Memory,
    runner::{Results, Run, Sink, Source, check},
};

pub fn run_example(
    registry: &Registry,
    input: &Path,
    search_root: &Path,
) -> anyhow::Result<Results> {
    run_example_inner(registry, Source::File(input), search_root)
}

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

/// Run a benchmark and compare its results with a baseline, or regenerate the baseline.
///
/// Relative search directories are resolved against `search_root`, which is scrubbed from
/// fresh results before comparison. With `DISKANN_TEST=overwrite`, the scrubbed results
/// are checked against themselves before replacing the baseline.
/// Benchmark and comparison errors include their captured output.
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

    let mut memory = Memory::new();
    let mut results = match Run::new(Source::File(input), Sink::Null, true)
        .with_search_root(search_root)
        .run(registry, &mut memory)
    {
        Ok(results) => results.into_value(),
        Err(err) => return Err(with_output(err, "Benchmark run failed", memory)),
    };

    crate::ux::scrub_all(&mut results, search_root, "");
    let before = if regenerate {
        Source::Value(&results)
    } else {
        Source::File(baseline)
    };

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
    use super::*;
    use std::fs;

    // TODO: Use generated input/tolerance skeletons instead of hard-coded JSON while
    // retaining the assertion that a failed check leaves the baseline untouched.
    #[test]
    fn regeneration_checks_before_replacing_baseline() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let input = root.join("input.json");
        let tolerance = root.join("tolerances.json");
        let baseline = root.join("baseline.json");
        fs::write(&input, r#"{"search_directories":[],"jobs":[]}"#).unwrap();
        fs::write(&baseline, "previous baseline").unwrap();

        let registry = Registry::new();
        let regenerate =
            || run_regression_inner(&registry, &input, &tolerance, &baseline, root, true);

        let err = regenerate().unwrap_err();
        assert!(format!("{err:#}").contains("tolerances.json"));
        assert_eq!(fs::read_to_string(&baseline).unwrap(), "previous baseline");

        fs::write(&tolerance, r#"{"checks":[]}"#).unwrap();
        regenerate().unwrap();
        assert_eq!(fs::read_to_string(&baseline).unwrap(), "[]");
    }
}
