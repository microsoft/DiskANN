/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::{io::Write, path::Path};

use crate::{
    internal,
    runner::{Sink, Source},
};

//----------//
// Skeleton //
//----------//

/// Print an example tolerance file.
#[derive(Debug)]
pub(crate) struct Skeleton;

impl Skeleton {
    pub(crate) fn run(self, mut stream: &mut dyn crate::Output) -> anyhow::Result<()> {
        let message = "Skeleton tolerance file.\n\n\
                       Each tolerance is paired with an input that is structurally\n\
                       matched with an entry in the corresponding `--input-file`.\n\n\
                       This allow a single tolerance entry to be applied to multiple\n\
                       benchmark runs as long as this structural mapping is unambiguous.\n";

        writeln!(stream, "{}", message)?;
        writeln!(stream, "{}", internal::regression::Raw::example())?;
        Ok(())
    }
}

//------------//
// Tolerances //
//------------//

/// List the registered tolerance kinds, or describe a single kind.
#[derive(Debug)]
pub(crate) struct Tolerances<'a> {
    inner: TolerancesInner<'a>,
}

impl<'a> Tolerances<'a> {
    pub(crate) fn print() -> Self {
        Self {
            inner: TolerancesInner::Print,
        }
    }

    pub(crate) fn describe(tolerance: &'a str) -> Self {
        Self {
            inner: TolerancesInner::Describe(tolerance),
        }
    }

    /// Run the job.
    pub(crate) fn run(
        self,
        registry: &crate::Registry,
        mut output: &mut dyn crate::Output,
    ) -> anyhow::Result<()> {
        use crate::jobs;

        let tolerances = registry.tolerances();

        match self.inner {
            TolerancesInner::Print => {
                writeln!(output, "Available tolerance kinds are listed below.")?;

                // Print the registered tolerance files in alphabetical order.
                let mut keys: Vec<_> = tolerances.keys().collect();
                keys.sort();
                for k in keys {
                    // This access should not panic - we just obtained all the keys.
                    let registered = &tolerances[k];
                    writeln!(output, "    {}", registered.tolerance.tag())?;
                    for pair in registered.regressions.iter() {
                        writeln!(
                            output,
                            "    - \"{}\" => \"{}\"",
                            pair.input_tag(),
                            pair.name(),
                        )?;
                    }
                }
                Ok(())
            }
            TolerancesInner::Describe(name) => match tolerances.get(name) {
                Some(registered) => {
                    let repr = internal::regression::RawInner::new(
                        jobs::Unprocessed::new(
                            "".to_string(),
                            serde_json::Value::Object(Default::default()),
                        ),
                        jobs::Unprocessed::format_input(&registered.tolerance)?,
                    );

                    write!(
                        output,
                        "The example JSON representation for \"{}\" is shown below.\n\
                             Populate the \"input\" field with a compatible benchmark input.\n\
                             Matching will be performed by partial structural map on the input.\n\n",
                        name
                    )?;
                    writeln!(output, "{}", serde_json::to_string_pretty(&repr)?)?;
                    Ok(())
                }
                None => {
                    writeln!(output, "No tolerance input found for \"{}\"", name)?;
                    Ok(())
                }
            },
        }
    }
}

#[derive(Debug)]
enum TolerancesInner<'a> {
    Print,
    Describe(&'a str),
}

//--------//
// Verify //
//--------//

/// Verify that a tolerance file parses and unambiguously matches the jobs in an input,
/// without running any checks.
#[derive(Debug)]
pub(crate) struct Verify<'a> {
    /// Source for the tolerances JSON.
    tolerances: Source<'a>,
    /// Source for the benchmark input JSON.
    input: Source<'a>,
    /// Prefix for the `search_directories` in `input`.
    search_root: Option<&'a Path>,
}

impl<'a> Verify<'a> {
    /// Create a new [`Verify`].
    pub(crate) fn new(
        tolerances: Source<'a>,
        input: Source<'a>,
        search_root: Option<&'a Path>,
    ) -> Self {
        Self {
            tolerances,
            input,
            search_root,
        }
    }

    /// Run the job.
    pub(crate) fn run(self, registry: &crate::Registry) -> anyhow::Result<()> {
        let Self {
            tolerances,
            input,
            search_root,
        } = self;
        let _ = internal::regression::Checks::new(tolerances, input, search_root, registry)?;
        Ok(())
    }
}

//-----//
// Run //
//-----//

/// Check `after` results against `before` using tolerances matched to the jobs in `input`.
#[derive(Debug)]
pub(crate) struct Run<'a> {
    /// Source for the tolerances JSON.
    tolerances: Source<'a>,
    /// Source for the benchmark input JSON.
    input: Source<'a>,
    /// Prefix for the `search_directories` in `input`.
    search_root: Option<&'a Path>,
    /// Source for the generate results that serve as the baseline.
    before: Source<'a>,
    /// Source for the generate results that are compared against the baseline.
    after: Source<'a>,
    /// Where to send output.
    output: Sink<'a>,
}

impl<'a> Run<'a> {
    // Create a new [`Run`].
    pub(crate) fn new(
        tolerances: Source<'a>,
        input: Source<'a>,
        before: Source<'a>,
        after: Source<'a>,
        output: Sink<'a>,
    ) -> Self {
        Self {
            tolerances,
            input,
            search_root: None,
            before,
            after,
            output,
        }
    }

    /// Resolve relative `search_directories` entries in the benchmark input against `root`.
    ///
    /// Absolute entries, search order, and `output_directory` are unchanged.
    #[cfg(any(test, feature = "testing"))]
    pub(crate) fn with_search_root(mut self, root: &'a Path) -> Self {
        self.search_root = Some(root);
        self
    }

    /// Run all checks, writing their outcomes to `stream` and a JSON report to `output`.
    ///
    /// The report is written even if checks fail. Returns an error if any check fails
    /// or errors.
    pub(crate) fn run(
        self,
        registry: &crate::Registry,
        stream: &mut dyn crate::Output,
    ) -> anyhow::Result<()> {
        let Self {
            tolerances,
            input,
            search_root,
            before,
            after,
            output,
        } = self;

        let checks = internal::regression::Checks::new(tolerances, input, search_root, registry)?;

        let jobs = checks.jobs(before, after)?;
        jobs.run(stream, output)?;
        Ok(())
    }
}
