/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use diskann_benchmark_runner::{self as dbr, report::Report};

use crate::index::inmem2::common::{RegressionCheck, RegressionOptions};

pub(in crate::index::inmem2) mod bigann;
pub(in crate::index::inmem2) mod build;
pub(in crate::index::inmem2) mod search;

/// Measurements shared by the static build-and-search benchmarks.
///
/// Build statistics cover insertion, excluding data loading and quantizer training.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::index::inmem2) struct BuildAndSearchStats {
    pub(in crate::index::inmem2) build: build::Stats,
    pub(in crate::index::inmem2) search: Vec<search::Results>,
}

mod dto {
    use super::*;

    #[derive(Debug, serde::Serialize, serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    pub(in crate::index::inmem2) struct Tolerance {
        pub(super) build: build::dto::Tolerance,
        pub(super) searches: Vec<search::dto::Tolerance>,
        pub(super) timed: bool,
    }

    impl Tolerance {
        pub(in crate::index::inmem2) fn example() -> Self {
            Self {
                build: build::dto::Tolerance::example(),
                searches: search::dto::Tolerance::examples(),
                timed: true,
            }
        }
    }
}

#[derive(Debug)]
pub(in crate::index::inmem2) struct Tolerance {
    build: build::Tolerance,
    searches: Vec<search::Tolerance>,
    options: RegressionOptions,
    // Used for serialization.
    raw: dto::Tolerance,
}

impl Tolerance {
    pub(in crate::index::inmem2) fn check(
        &self,
        old: &BuildAndSearchStats,
        new: &BuildAndSearchStats,
    ) -> Report {
        let Self {
            build,
            searches,
            options,
            raw: _,
        } = self;

        let mut builder = Report::builder();
        builder.push(
            "build",
            build.regression_check(&old.build, &new.build, *options),
        );
        builder.push(
            "search",
            searches.regression_check(&old.search, &new.search, *options),
        );

        builder.finish()
    }
}

impl dbr::Input for Tolerance {
    type Raw = dto::Tolerance;

    fn tag() -> &'static str {
        "inmem2-build-and-search-tolerance"
    }

    fn from_raw(raw: dto::Tolerance, _checker: &mut dbr::Checker) -> anyhow::Result<Self> {
        let dto::Tolerance {
            build,
            searches,
            timed,
        } = &raw;
        Ok(Self {
            build: build::Tolerance::from_raw(build),
            searches: searches.iter().map(search::Tolerance::from_raw).collect(),
            options: RegressionOptions { timed: *timed },
            raw,
        })
    }

    fn serialize(&self) -> anyhow::Result<serde_json::Value> {
        Ok(serde_json::to_value(&self.raw)?)
    }

    fn example() -> Self::Raw {
        dto::Tolerance::example()
    }
}
