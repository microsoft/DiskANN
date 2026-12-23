/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use diskann_benchmark_runner::{self as dbr, report::Report};
use serde::{Deserialize, Serialize};

use crate::index::inmem2::common::{FromRawWith, RegressionCheck, RegressionOptions};

// shared search utilities.
mod common;

pub(in crate::index::inmem2) mod filtered;
pub(in crate::index::inmem2) mod knn;

pub(in crate::index::inmem2) mod dto {
    use super::*;

    //--------//
    // Search //
    //--------//

    #[derive(Debug, Serialize, Deserialize)]
    #[serde(rename_all = "kebab-case")]
    pub(in crate::index::inmem2) enum Search {
        Knn(knn::dto::Knn),
        FilteredInline(filtered::inline::dto::Inline),
        FilteredMultihop(filtered::multihop::dto::Multihop),
    }

    impl Search {
        pub(in crate::index::inmem2) fn examples() -> Vec<Self> {
            vec![
                Self::Knn(knn::dto::Knn::example()),
                Self::FilteredInline(filtered::inline::dto::Inline::example()),
                Self::FilteredMultihop(filtered::multihop::dto::Multihop::example()),
            ]
        }
    }

    //-----------//
    // Tolerance //
    //-----------//

    #[derive(Debug, Serialize, Deserialize)]
    #[serde(rename_all = "kebab-case")]
    pub(in crate::index::inmem2) enum Tolerance {
        Knn(knn::dto::Tolerance),
        FilteredInline(filtered::inline::dto::Tolerance),
        FilteredMultihop(filtered::multihop::dto::Tolerance),
    }

    impl Tolerance {
        pub(in crate::index::inmem2) fn examples() -> Vec<Self> {
            vec![
                Self::Knn(knn::dto::Tolerance::example()),
                Self::FilteredInline(filtered::inline::dto::Tolerance::example()),
                Self::FilteredMultihop(filtered::multihop::dto::Tolerance::example()),
            ]
        }
    }
}

/// Used to provide enum conversion from a new-type variant.
macro_rules! from {
    ($T:ty => $enum:ident :: $variant:ident) => {
        impl From<$T> for $enum {
            fn from(stats: $T) -> Self {
                $enum::$variant(stats)
            }
        }
    };
}

/// Unified `as_str` lowering for search enums.
macro_rules! as_str {
    () => {
        pub(in crate::index::inmem2) fn as_str(&self) -> &'static str {
            match self {
                Self::Knn(_) => "knn",
                Self::FilteredInline(_) => "filtered-inline",
                Self::FilteredMultihop(_) => "filtered-multihop",
            }
        }
    };
}

/// Unified `dto::Tolerance` implementation for searches.
macro_rules! dto_tolerance {
    () => {
        #[derive(Debug, Clone, Copy, Serialize, Deserialize)]
        #[serde(deny_unknown_fields)]
        pub(in crate::index::inmem2) struct Tolerance {
            /// The amount of decrease in QPS that is acceptable.
            pub(super) qps: diskann_benchmark_runner::report::tolerance::MaxRelativeDecrease,
            /// The amount of decrease in recall that is acceptable.
            pub(super) recall: diskann_benchmark_runner::report::tolerance::MaxAbsoluteDecrease,
        }

        impl Tolerance {
            pub(in crate::index::inmem2) fn example() -> Self {
                use diskann_benchmark_runner::report::tolerance::{
                    MaxAbsoluteDecrease, MaxRelativeDecrease,
                };

                const QPS: MaxRelativeDecrease = MaxRelativeDecrease::new(0.05).unwrap();
                const RECALL: MaxAbsoluteDecrease =
                    MaxAbsoluteDecrease::try_from_f64(0.01).unwrap();

                Self {
                    qps: QPS,
                    recall: RECALL,
                }
            }
        }
    };
}

// Make useable by search implementations.
use dto_tolerance;

//--------//
// Search //
//--------//

/// All supported search operations.
#[derive(Debug)]
pub(in crate::index::inmem2) enum Search {
    Knn(knn::Knn),
    FilteredInline(filtered::inline::Inline),
    FilteredMultihop(filtered::multihop::Multihop),
}

impl std::fmt::Display for Search {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut kv = dbr::utils::fmt::KeyValue::new();
        match self {
            Self::Knn(knn) => kv.push("knn", knn),
            Self::FilteredInline(inline) => kv.push("filtered inline", inline),
            Self::FilteredMultihop(multihop) => kv.push("filtered multihop", multihop),
        }
        kv.fmt(f)
    }
}

impl FromRawWith for Search {
    type Raw = dto::Search;

    fn from_raw_with(raw: &Self::Raw, checker: Option<&mut dbr::Checker>) -> anyhow::Result<Self> {
        let this = match raw {
            dto::Search::Knn(knn) => Self::Knn(knn::Knn::from_raw_with(knn, checker)?),
            dto::Search::FilteredInline(inline) => {
                Self::FilteredInline(filtered::inline::Inline::from_raw_with(inline, checker)?)
            }
            dto::Search::FilteredMultihop(multihop) => Self::FilteredMultihop(
                filtered::multihop::Multihop::from_raw_with(multihop, checker)?,
            ),
        };

        Ok(this)
    }
}

from!(knn::Knn => Search::Knn);
from!(filtered::inline::Inline => Search::FilteredInline);
from!(filtered::multihop::Multihop => Search::FilteredMultihop);

//---------//
// Results //
//---------//

/// Roll-up of statistics for any of the supported search modes.
#[derive(Debug, Serialize, Deserialize)]
pub(in crate::index::inmem2) enum Results {
    Knn(knn::Stats),
    FilteredInline(filtered::inline::Stats),
    FilteredMultihop(filtered::multihop::Stats),
}

impl Results {
    as_str!();
}

impl std::fmt::Display for Results {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Knn(knn) => {
                writeln!(f, "-- KNN --")?;
                knn.fmt(f)
            }
            Self::FilteredInline(inline) => {
                writeln!(f, "-- Filtered Inline --")?;
                inline.fmt(f)
            }
            Self::FilteredMultihop(multihop) => {
                writeln!(f, "-- Filtered Multihop --")?;
                multihop.fmt(f)
            }
        }
    }
}

from!(knn::Stats => Results::Knn);
from!(filtered::inline::Stats => Results::FilteredInline);
from!(filtered::multihop::Stats => Results::FilteredMultihop);

//-----------//
// Tolerance //
//-----------//

/// Tolerance configuration for supported searches.
#[derive(Debug)]
pub(in crate::index::inmem2) enum Tolerance {
    Knn(knn::Tolerance),
    FilteredInline(filtered::inline::Tolerance),
    FilteredMultihop(filtered::multihop::Tolerance),
}

impl Tolerance {
    as_str!();
}

impl Tolerance {
    pub(in crate::index::inmem2) fn from_raw(raw: &dto::Tolerance) -> Self {
        match raw {
            dto::Tolerance::Knn(knn) => knn::Tolerance::from_raw(knn).into(),
            dto::Tolerance::FilteredInline(inline) => {
                filtered::inline::Tolerance::from_raw(inline).into()
            }
            dto::Tolerance::FilteredMultihop(multihop) => {
                filtered::multihop::Tolerance::from_raw(multihop).into()
            }
        }
    }
}

from!(knn::Tolerance => Tolerance::Knn);
from!(filtered::inline::Tolerance => Tolerance::FilteredInline);
from!(filtered::multihop::Tolerance => Tolerance::FilteredMultihop);

impl RegressionCheck<Results> for Tolerance {
    /// Perform a regression check against `old` and `new`.
    ///
    /// This requires that `self`, `old`, and `new` all belong to the same family of search
    /// (Knn, inline filtered, etc.) and will generate an errored report otherwise.
    fn regression_check(&self, old: &Results, new: &Results, options: RegressionOptions) -> Report {
        match (self, old, new) {
            (Self::Knn(check), Results::Knn(old), Results::Knn(new)) => {
                check.regression_check(old, new, options)
            }
            (
                Self::FilteredInline(check),
                Results::FilteredInline(old),
                Results::FilteredInline(new),
            ) => check.regression_check(old, new, options),
            (
                Self::FilteredMultihop(check),
                Results::FilteredMultihop(old),
                Results::FilteredMultihop(new),
            ) => check.regression_check(old, new, options),
            (_, _, _) => Report::error(format!(
                "tolerance/old/new mismatch: {}/{}/{}",
                self.as_str(),
                old.as_str(),
                new.as_str()
            )),
        }
    }
}
