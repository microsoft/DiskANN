/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Command implementations behind [`crate::App`].
//!
//! Unlike the CLI, these operate on [`Source`]s and [`Sink`]s, allowing inputs and results
//! to stay in memory. This is what the `testing` helpers build on.

use std::{io::Write, path::Path};

pub mod check;
mod io;

pub(crate) use io::{Sink, Source};

//---------//
// Results //
//---------//

/// The results of a benchmark run, one entry per job in input order.
#[derive(Debug)]
pub struct Results(Vec<crate::result::RawResult>);

impl Results {
    fn new() -> Self {
        Self(Vec::new())
    }

    fn push(&mut self, raw: crate::result::RawResult) {
        self.0.push(raw)
    }

    fn for_checkpoint(&self) -> &[crate::result::RawResult] {
        &self.0
    }

    /// Return the number of results.
    #[cfg(any(test, feature = "testing"))]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Return `true` only if `self.len() == 0`.
    #[cfg(any(test, feature = "testing"))]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Convert to the same JSON written to an output file by the CLI.
    #[cfg(any(test, feature = "testing"))]
    pub fn into_value(self) -> serde_json::Value {
        // NOTE: This needs to be kept in-sync with the Checkpoint's serialization so that
        // saving the returned `serde_json::Value` produces the same result as a checkpointed
        // values.
        serde_json::Value::Array(
            self.0
                .into_iter()
                .map(|raw| {
                    serde_json::json!({
                        "input": raw.input,
                        "results": raw.results,
                    })
                })
                .collect(),
        )
    }
}

//--------//
// Inputs //
//--------//

/// List the kind of input formats available for ingestion.
#[derive(Debug)]
pub(crate) struct Inputs<'a> {
    inner: InputInner<'a>,
}

impl<'a> Inputs<'a> {
    /// Print the registered inputs.
    ///
    /// If `all == true`, then print all inputs including those that are feature gated will
    /// be printed.
    pub(crate) fn print(all: bool) -> Self {
        Self {
            inner: InputInner::Print { all },
        }
    }

    /// Describe the documentation for the requested input.
    pub(crate) fn describe(input: &'a str) -> Self {
        Self {
            inner: InputInner::Describe(input),
        }
    }

    /// Run the job.
    pub(crate) fn run(
        self,
        registry: &crate::Registry,
        mut output: &mut dyn crate::Output,
    ) -> anyhow::Result<()> {
        use crate::{internal::visibility::Filter, jobs};

        match self.inner {
            InputInner::Print { all } => {
                // The algorithm below does a number of things. It:
                //
                // 1. Gathers all registered inputs.
                // 2. Filters out inputs by visibility (but notes if any *were* filtered out)
                // 3. Sorts and displays the inputs.
                // 4. Notifies the user if additional unprinted inputs remain.
                writeln!(output, "Available input kinds are listed below:")?;

                let mut has_hidden = false;
                let filter = if all {
                    Filter::All
                } else {
                    Filter::OnlyAvailable
                };

                let mut inputs: Vec<_> = registry
                    .inputs()
                    .filter(|i| {
                        let vis = i.visibility();
                        if !vis.is_available() {
                            has_hidden = true;
                        }

                        filter.matches(&vis)
                    })
                    .collect();

                inputs.sort_by(|a, b| crate::input::internal::order(a, b));

                for i in inputs.iter() {
                    writeln!(output, "    {}", i.display())?;
                }

                // If we did not print all inputs and there are hidden inputs - inform the user.
                let should_notify_of_hidden = !all && has_hidden;
                if should_notify_of_hidden {
                    writeln!(
                        output,
                        "\nOne or more inputs are hidden, use \"inputs --all\" to list all inputs"
                    )?;
                }
            }
            InputInner::Describe(describe) => {
                if let Some(input) = registry.input(describe) {
                    let repr = jobs::Unprocessed::format_input(input)?;
                    writeln!(
                        output,
                        "The example JSON representation for \"{}\" is:",
                        describe
                    )?;
                    writeln!(output, "{}", serde_json::to_string_pretty(&repr)?)?;
                    return Ok(());
                } else {
                    writeln!(output, "No input found for \"{}\"", describe)?;
                }
            }
        }

        Ok(())
    }
}

#[derive(Debug)]
enum InputInner<'a> {
    Print { all: bool },
    Describe(&'a str),
}

//------------//
// Benchmarks //
//------------//

/// List the availble benchmarks.
#[derive(Debug)]
pub(crate) struct Benchmarks {
    all: bool,
}

impl Benchmarks {
    /// Print the registered inputs.
    ///
    /// If `all == true`, then print all inputs including those that are feature gated will
    /// be printed.
    pub(crate) fn print(all: bool) -> Self {
        Self { all }
    }

    /// Run the job.
    pub(crate) fn run(
        self,
        registry: &crate::Registry,
        mut output: &mut dyn crate::Output,
    ) -> anyhow::Result<()> {
        use crate::{internal::visibility::Filter, utils::fmt::Indent};

        let Self { all } = self;

        writeln!(output, "Registered Benchmarks:")?;

        let mut has_hidden = false;
        let filter = if all {
            Filter::All
        } else {
            Filter::OnlyAvailable
        };

        let mut benchmarks: Vec<_> = registry
            .benchmarks()
            .iter()
            .filter(|b| {
                let vis = b.visibility();
                if !vis.is_available() {
                    has_hidden = true;
                }

                filter.matches(&vis)
            })
            .collect();

        benchmarks.sort_by(crate::registry::RegisteredBenchmark::order);

        for b in benchmarks {
            writeln!(output, "{}", Indent::new(&b.display().to_string(), 4))?;
        }

        // If we did not print all inputs and there are hidden inputs - inform the user.
        let should_notify_of_hidden = !all && has_hidden;
        if should_notify_of_hidden {
            writeln!(
                output,
                "\nOne or more benchmarks are hidden, use \"benchmarks --all\" to list all benchmarks"
            )?;
        }

        Ok(())
    }
}

//----------//
// Skeleton //
//----------//

/// Print an example benchmark input file.
#[derive(Debug)]
pub(crate) struct Skeleton;

impl Skeleton {
    pub(crate) fn run(self, mut stream: &mut dyn crate::Output) -> anyhow::Result<()> {
        writeln!(stream, "Skeleton input file:")?;
        writeln!(stream, "{}", crate::jobs::Jobs::example()?)?;
        Ok(())
    }
}

//-----//
// Run //
//-----//

/// Run all jobs in a benchmark input.
#[derive(Debug)]
pub(crate) struct Run<'a> {
    input: Source<'a>,
    output: Sink<'a>,
    search_root: Option<&'a Path>,
    allow_debug: bool,
}

impl<'a> Run<'a> {
    /// Results are checkpointed to `output` after each job. If `allow_debug` is `false`,
    /// running (but not dry-running) in a debug build is an error.
    pub(crate) fn new(input: Source<'a>, output: Sink<'a>, allow_debug: bool) -> Self {
        Self {
            input,
            output,
            search_root: None,
            allow_debug,
        }
    }

    /// Resolve relative `search_directories` entries against `root`.
    ///
    /// Absolute entries, search order, and `output_directory` are unchanged.
    #[cfg(feature = "testing")]
    pub(crate) fn with_search_root(mut self, root: &'a Path) -> Self {
        self.search_root = Some(root);
        self
    }

    /// Run every job, writing progress and benchmark output to `stream`.
    ///
    /// All jobs are parsed and matched against `registry` before any are run.
    pub(crate) fn run(
        self,
        registry: &crate::Registry,
        mut stream: &mut dyn crate::Output,
    ) -> anyhow::Result<Results> {
        use crate::{
            Checkpoint,
            jobs::{self, Jobs},
            utils::fmt::Banner,
        };

        let Self {
            input,
            output,
            search_root,
            allow_debug,
        } = self;

        // Parse and validate the input.
        let run = Jobs::load(input, search_root, registry)?;
        preflight(&run, registry, stream)?;

        // Check for debug mode before running benchmarks.
        check_debug_mode(allow_debug)?;

        // The collection of output results for each run.
        let mut results = Results::new();

        // Now - we've verified the integrity of all the jobs we want to run and that
        // each job can match an associated benchmark.
        //
        // All that's left is to actually run the benchmarks.
        //
        // We incrementally build the partial results as each run completes.
        // First, we serialize all the inputs to ensure that if there is a serialization
        // error, this is thrown before we waste anyone's time.
        let jobs = run.jobs();
        let serialized = jobs
            .iter()
            .map(|job| {
                Ok(serde_json::to_value(jobs::Unprocessed::new(
                    job.tag().into(),
                    job.serialize()?,
                ))?)
            })
            .collect::<anyhow::Result<Vec<_>>>()?;

        for (i, (job, input)) in std::iter::zip(jobs.iter(), serialized).enumerate() {
            let prefix: &str = if i != 0 { "\n\n" } else { "" };
            writeln!(
                stream,
                "{}{}",
                prefix,
                Banner::new(&format!("Running Job {} of {}", i + 1, jobs.len()))
            )?;

            // Run the specified job.
            let checkpoint =
                Checkpoint::new(results.for_checkpoint(), &input, output.internal_clone());
            let r = registry.call(job, checkpoint, stream)?;

            // Collect the results
            results.push(crate::result::RawResult::new(input, r));

            // Save everything.
            match output.internal_clone() {
                Sink::Null => {}
                Sink::File(path) => crate::result::atomic_save(path, results.for_checkpoint())?,
            }
        }

        Ok(results)
    }

    /// Parse and match all jobs without running them. Nothing is written to `output`.
    pub(crate) fn dry_run(
        self,
        registry: &crate::Registry,
        mut stream: &mut dyn crate::Output,
    ) -> anyhow::Result<()> {
        use crate::jobs::Jobs;

        let Self {
            input,
            output: _,
            search_root,
            allow_debug: _,
        } = self;

        // Parse and validate the input.
        let run = Jobs::load(input, search_root, registry)?;
        preflight(&run, registry, stream)?;

        writeln!(
            stream,
            "Success - skipping running benchmarks because \"--dry-run\" was used."
        )?;

        Ok(())
    }
}

/// Ensure every job matches a benchmark, writing mismatch diagnostics to `stream` if not.
fn preflight(
    run: &crate::jobs::Jobs,
    registry: &crate::Registry,
    mut stream: &mut dyn crate::Output,
) -> anyhow::Result<()> {
    // Check if we have a match for each benchmark.
    for job in run.jobs().iter() {
        const MAX_METHODS: usize = 3;
        if let Err(mismatches) = registry.debug(job, MAX_METHODS) {
            let repr = serde_json::to_string_pretty(&job.serialize()?)?;

            writeln!(
                stream,
                "Could not find a match for the following input:\n\n{}\n",
                repr
            )?;
            writeln!(stream, "{}", mismatches)?;

            return Err(anyhow::Error::msg(
                "could not find a benchmark for all inputs",
            ));
        }
    }

    Ok(())
}

/// Check if we're running in debug mode and error if not allowed.
fn check_debug_mode(allow_debug: bool) -> anyhow::Result<()> {
    // Unit tests are treated as debug mode to ensure consistent behavior across builds.
    if cfg!(any(test, debug_assertions)) && !allow_debug {
        anyhow::bail!(
            "Benchmarking in debug mode produces misleading performance results.\n\
             Please compile in release mode or use the --allow-debug flag to bypass this check."
        );
    }
    Ok(())
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;

    use serde_json::json;

    use crate::{Checkpoint, result::RawResult};

    // Checkpointing a partial result and then completing the job with that same result must
    // produce identical JSON. This keeps intermediate checkpoints and the returned `Results`
    // from drifting apart.
    #[test]
    fn checkpoint_agrees_with_results() {
        let inputs = [json!({"a": 1}), json!({"b": [2, 3]}), json!(null)];
        let outputs = [json!("first"), json!({"nested": true}), json!([1, 2])];

        let mut results = Results::new();
        for (input, output) in std::iter::zip(inputs, outputs) {
            let snapshot = Checkpoint::new(results.for_checkpoint(), &input, Sink::Null)
                .snapshot(&output)
                .unwrap();

            results.push(RawResult::new(input, output));
            assert_eq!(
                snapshot,
                serde_json::to_value(results.for_checkpoint()).unwrap()
            );
        }

        let expected = serde_json::to_value(results.for_checkpoint()).unwrap();
        let value = results.into_value();
        assert_eq!(value, expected);
        assert_eq!(value.as_array().unwrap().len(), 3);
        assert_eq!(RawResult::load(Source::Value(&value)).unwrap().len(), 3);
    }
}
