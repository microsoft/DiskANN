/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::{io::Write, path::Path};

use crate::{
    internal,
    runner::{Sink, Source},
};

//-----//
// Run //
//-----//

#[derive(Debug)]
pub struct Run<'a> {
    tolerances: Source<'a>,
    input: Source<'a>,
    search_root: Option<&'a Path>,
    before: Source<'a>,
    after: Source<'a>,
    output: Sink<'a>,
}

impl<'a> Run<'a> {
    pub fn new(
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
    pub fn with_search_root(mut self, root: &'a Path) -> Self {
        self.search_root = Some(root);
        self
    }

    pub fn run(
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

//------------//
// Tolerances //
//------------//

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

#[derive(Debug)]
pub(crate) struct Verify<'a> {
    tolerances: Source<'a>,
    input: Source<'a>,
    search_root: Option<&'a Path>,
}

impl<'a> Verify<'a> {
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
