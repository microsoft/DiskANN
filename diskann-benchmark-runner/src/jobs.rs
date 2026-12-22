/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::path::{Path, PathBuf};

use anyhow::Context;
use serde::{Deserialize, Serialize};

use crate::{Registry, checker::Checker, input, runner::Source};

#[derive(Debug)]
pub(crate) struct Jobs {
    /// The benchmark jobs to execute.
    jobs: Vec<input::internal::Any>,
}

impl Jobs {
    /// Return the jobs associated with this benchmark run.
    pub(crate) fn jobs(&self) -> &[input::internal::Any] {
        &self.jobs
    }

    /// Consume `self`, returning the contained list of jobs.
    pub(crate) fn into_inner(self) -> Vec<input::internal::Any> {
        self.jobs
    }

    /// Load `self` from a serialized JSON representation at `source`.
    ///
    /// If `search_root` is provided, relative entries in `search_directories` will be
    /// resolved against it.
    ///
    /// In addition to deserializing the on-disk representation, the method also runs
    /// the post-load validation of the requested runs, including:
    ///
    /// * Resolution of input files.
    pub(crate) fn load(
        source: Source<'_>,
        search_root: Option<&Path>,
        registry: &Registry,
    ) -> anyhow::Result<Self> {
        Self::parse(&Partial::load(source)?, search_root, registry)
    }

    /// Parse `self` from a [`Partial`].
    ///
    /// This method also performs validation checks on the parsed inputs.
    pub(crate) fn parse(
        partial: &Partial,
        search_root: Option<&Path>,
        registry: &Registry,
    ) -> anyhow::Result<Self> {
        let mut checker = partial.checker(search_root);

        let num_jobs = partial.jobs.len();
        let jobs: anyhow::Result<Vec<input::internal::Any>> = partial
            .jobs
            .iter()
            .enumerate()
            .map(|(i, unprocessed)| {
                let context = || {
                    format!(
                        "while processing input {} of {}",
                        i.wrapping_add(1),
                        num_jobs
                    )
                };

                let input = registry
                    .input(&unprocessed.tag)
                    .ok_or_else(|| {
                        anyhow::anyhow!("Unrecognized input tag: \"{}\"", unprocessed.tag)
                    })
                    .with_context(context)?;

                input
                    .try_deserialize(&unprocessed.content, &mut checker)
                    .with_context(context)
            })
            .collect();

        Ok(Self { jobs: jobs? })
    }

    /// Dump an example of `self` as a JSON string.
    pub(crate) fn example() -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(&Partial {
            search_directories: vec!["directory/a".into(), "directory/b".into()],
            output_directory: None,
            jobs: Vec::new(),
        })
    }
}

// The naming of these fields is to maintain backwards compatibility with an earlier version
// of the benchmark binary.
#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct Unprocessed {
    #[serde(rename = "type")]
    pub(crate) tag: String,
    pub(crate) content: serde_json::Value,
}

impl Unprocessed {
    pub(crate) fn new(tag: String, content: serde_json::Value) -> Self {
        Self { tag, content }
    }

    pub(crate) fn format_input(example: &input::internal::Input) -> anyhow::Result<Self> {
        let tag = example.tag().to_string();
        Ok(Self {
            tag,
            content: example.example()?,
        })
    }
}

/// A partially loaded input file.
///
/// To reach this point, we require at least the structure of the input JSON to be correct
/// and parseable. However, we have not yet mapped the raw JSON of any of the registered inputs.
#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct Partial {
    /// Directories to search for input files.
    search_directories: Vec<String>,
    /// Directory to search for/write output files
    output_directory: Option<String>,
    jobs: Vec<Unprocessed>,
}

impl Partial {
    /// Load `self` from a serialized JSON representation at `source` without post-load
    /// validation.
    pub(crate) fn load(source: Source<'_>) -> anyhow::Result<Self> {
        source.load()
    }

    pub(crate) fn jobs(&self) -> &[Unprocessed] {
        &self.jobs
    }

    fn checker(&self, search_root: Option<&Path>) -> Checker {
        let search_directories = self
            .search_directories
            .iter()
            .map(|dir| {
                let dir = Path::new(dir);
                match search_root {
                    Some(root) if dir.is_relative() => root.join(dir),
                    _ => dir.to_path_buf(),
                }
            })
            .collect();

        Checker::new(
            search_directories,
            self.output_directory.as_ref().map(PathBuf::from),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn search_root_prefixes_only_relative_search_directories() {
        let base = Path::new(env!("CARGO_MANIFEST_DIR"));
        let absolute = base.join("absolute");
        let root = base.join("root");
        let partial = Partial {
            search_directories: vec![
                "first".into(),
                absolute.to_str().unwrap().into(),
                "last".into(),
            ],
            output_directory: Some("output".into()),
            jobs: Vec::new(),
        };

        let rooted = partial.checker(Some(&root));
        assert_eq!(
            rooted.search_directories(),
            [root.join("first"), absolute.clone(), root.join("last")]
        );
        assert_eq!(rooted.output_directory(), Some(&PathBuf::from("output")));

        let unrooted = partial.checker(None);
        assert_eq!(
            unrooted.search_directories(),
            [PathBuf::from("first"), absolute, PathBuf::from("last")]
        );
    }
}
