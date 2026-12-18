/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::path::Path;

use anyhow::Context;

use crate::{
    Registry,
    output::Memory,
    runner::{Run, Sink, Source, check},
};

pub fn run_example(registry: &Registry, input: &Path, search_root: &Path) -> anyhow::Result<()> {
    let mut memory = Memory::new();
    Run::new(Source::File(input), Sink::Null, true)
        .with_search_root(search_root)
        .run(registry, &mut memory)
        .map_err(|err| with_output(err, "Benchmark run failed", memory))?;

    Ok(())
}

/// Run a benchmark and compare its results with a baseline, or regenerate the baseline.
///
/// Relative search directories are resolved against `search_root`. In regeneration mode,
/// the scrubbed candidate is checked against the fresh results before replacing the baseline.
/// Benchmark and comparison errors include their captured output.
pub fn run_regression(
    registry: &Registry,
    input: &Path,
    tolerance: &Path,
    baseline: &Path,
    search_root: &Path,
    regenerate: bool,
) -> anyhow::Result<()> {
    let mut memory = Memory::new();
    let results = match Run::new(Source::File(input), Sink::Null, true)
        .with_search_root(search_root)
        .run(registry, &mut memory)
    {
        Ok(results) => results.into_value(),
        Err(err) => return Err(with_output(err, "Benchmark run failed", memory)),
    };

    let regenerated = regenerate.then(|| {
        let mut candidate = results.clone();
        crate::ux::scrub_all(&mut candidate, search_root, "");
        candidate
    });
    let before = match &regenerated {
        Some(candidate) => Source::Value(candidate),
        None => Source::File(baseline),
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

    if let Some(candidate) = regenerated {
        crate::result::atomic_save(baseline, &candidate)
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    // TODO: Once diskann-inmem uses this helper, replace the hard-coded JSON with the
    // runner's generated input/tolerance skeletons and keep the failed-check/no-overwrite
    // assertion. we create a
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
        let regenerate = || run_regression(&registry, &input, &tolerance, &baseline, root, true);

        let err = regenerate().unwrap_err();
        assert!(format!("{err:#}").contains("tolerances.json"));
        assert_eq!(fs::read_to_string(&baseline).unwrap(), "previous baseline");

        fs::write(&tolerance, r#"{"checks":[]}"#).unwrap();
        regenerate().unwrap();
        assert_eq!(fs::read_to_string(&baseline).unwrap(), "[]");
    }
}
