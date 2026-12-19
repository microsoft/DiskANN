/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use bit_set::BitSet;
use diskann_benchmark_runner::{self as dbr, files::InputFile};

use crate::index::inmem2::common::FromRawWith;

pub(in crate::index::inmem2) mod inline;
pub(in crate::index::inmem2) mod multihop;

//------------------//
// Predicate Loader //
//------------------//

pub(in crate::index::inmem2) mod dto {
    use super::*;

    use serde::{Deserialize, Serialize};

    #[derive(Debug, Serialize, Deserialize)]
    pub(in crate::index::inmem2) struct Labels {
        pub(super) queries: InputFile,
        pub(super) data: InputFile,
    }

    impl Labels {
        pub(super) fn example() -> Self {
            Self {
                queries: InputFile::new("path/to/query/predicates.jsonl"),
                data: InputFile::new("path/to/data/labels.jsonl"),
            }
        }
    }
}

/// Paths to the data and query labels in `diskann-label-filter`'s JSONL format.
#[derive(Debug)]
struct Labels {
    queries: InputFile,
    data: InputFile,
}

impl Labels {
    fn bitmaps(&self) -> anyhow::Result<Vec<BitSet>> {
        crate::utils::filters::generate_bitmaps(&self.queries, &self.data)
    }
}

impl std::fmt::Display for Labels {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self { queries, data } = self;

        let mut kv = dbr::utils::fmt::KeyValue::new();
        kv.push("queries", &queries);
        kv.push("data", &data);
        kv.fmt(f)
    }
}

impl FromRawWith for Labels {
    type Raw = dto::Labels;
    fn from_raw_with(raw: &Self::Raw, checker: Option<&mut dbr::Checker>) -> anyhow::Result<Self> {
        let dto::Labels { queries, data } = raw;

        let mut queries = queries.clone();
        let mut data = data.clone();

        if let Some(checker) = checker {
            queries.resolve(checker)?;
            data.resolve(checker)?;
        }

        Ok(Self { queries, data })
    }
}
