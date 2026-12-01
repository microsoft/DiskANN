/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! A built-in helper for benchmarking paged beta-filtered search.
//!
//! Unlike single-shot search, paged search iteratively fetches batches of graph candidates
//! and applies a per-query label predicate to each page. The loop stops when:
//!
//! * `search_n` filtered results have been accumulated,
//! * `max_pages` pages have been fetched, or
//! * a page comes back empty (the graph search is exhausted).

use std::{num::NonZeroUsize, sync::Arc};

use diskann::{
    ANNResult,
    graph::{self, ext::labeled, glue},
    provider,
};
use diskann_benchmark_runner::utils::{MicroSeconds, percentiles};
use diskann_utils::{future::AsyncFriendly, views::Matrix};

use crate::{
    recall,
    recall::GroundTruthMode,
    search::{self, Search},
    utils,
};

/// Parameters controlling a single paged beta-filtered search run.
#[derive(Debug, Clone, Copy)]
pub struct PagedBetaParams {
    /// Search list size (L) used for the initial traversal.
    pub l_value: usize,
    /// Number of candidates to request per page via `next_page`.
    /// Must be `<= l_value`.
    pub page_size: usize,
    /// Maximum number of pages to fetch per query.
    pub max_pages: usize,
    /// Target number of filtered results to collect per query.
    /// Search stops early once this many results pass the predicate.
    pub search_n: usize,
}

/// A built-in helper for benchmarking paged beta-filtered nearest-neighbor search.
///
/// For each query the searcher:
/// 1. Creates a [`diskann::graph::search::PagedSearch`] handle using the per-query strategy.
/// 2. Iterates pages, post-filters each page's candidates against a per-query label predicate.
/// 3. Accumulates results until `parameters.search_n` passing neighbors are found,
///    `parameters.max_pages` pages have been fetched, or a page comes back empty.
///
/// `S` is the per-query search strategy type (typically a `BetaFilter`-wrapped strategy).
/// `labels` provides the per-query predicate used to filter paged results.
#[derive(Debug)]
pub struct PagedBetaFilter<DP, T, S>
where
    DP: provider::DataProvider,
{
    index: Arc<graph::DiskANNIndex<DP>>,
    queries: Arc<Matrix<T>>,
    /// Per-query search strategies — one entry per row in `queries`.
    strategies: Vec<S>,
    /// Per-query label predicates used to post-filter paged results.
    labels: Arc<[Arc<dyn labeled::QueryLabelProvider<DP::InternalId>>]>,
    /// Optional per-query extra start point IDs (groundtruth file format: N×K matrix of u32).
    /// Set via [`PagedBetaFilter::set_start_points`].
    per_query_start_ids: std::sync::OnceLock<Arc<Matrix<u32>>>,
}

impl<DP, T, S> PagedBetaFilter<DP, T, S>
where
    DP: provider::DataProvider,
{
    /// Construct a new [`PagedBetaFilter`] searcher.
    ///
    /// Both `strategies` and `labels` must have exactly one entry per row in `queries`.
    ///
    /// # Errors
    ///
    /// Returns an error if `strategies.len() != queries.nrows()` or
    /// `labels.len() != queries.nrows()`.
    pub fn new(
        index: Arc<graph::DiskANNIndex<DP>>,
        queries: Arc<Matrix<T>>,
        strategies: Vec<S>,
        labels: Arc<[Arc<dyn labeled::QueryLabelProvider<DP::InternalId>>]>,
    ) -> anyhow::Result<Arc<Self>> {
        if strategies.len() != queries.nrows() {
            return Err(anyhow::anyhow!(
                "Number of strategies ({}) must equal the number of queries ({})",
                strategies.len(),
                queries.nrows()
            ));
        }
        if labels.len() != queries.nrows() {
            return Err(anyhow::anyhow!(
                "Number of label providers ({}) must equal the number of queries ({})",
                labels.len(),
                queries.nrows()
            ));
        }
        Ok(Arc::new(Self {
            index,
            queries,
            strategies,
            labels,
            per_query_start_ids: std::sync::OnceLock::new(),
        }))
    }

    /// Configure optional per-query extra start point IDs.
    ///
    /// Row `i` of `start_ids` contains the extra start point IDs for query `i`.
    /// May be called at most once; subsequent calls are silently ignored.
    pub fn set_start_points(&self, start_ids: Arc<Matrix<u32>>) {
        let _ = self.per_query_start_ids.set(start_ids);
    }
}

impl<DP, T, S> Search for PagedBetaFilter<DP, T, S>
where
    DP: provider::DataProvider<Context: Default, ExternalId: search::Id>,
    DP::InternalId: From<u32>,
    S: for<'a> glue::SearchStrategy<'a, DP, &'a [T], SearchAccessor: glue::SearchAccessor>
        + AsyncFriendly,
    T: AsyncFriendly + Clone,
    DP::ExternalId: From<DP::InternalId>,
{
    type Id = DP::ExternalId;
    type Parameters = PagedBetaParams;
    type Output = super::knn::Metrics;

    fn num_queries(&self) -> usize {
        self.queries.nrows()
    }

    fn id_count(&self, parameters: &Self::Parameters) -> search::IdCount {
        search::IdCount::Dynamic(NonZeroUsize::new(parameters.search_n))
    }

    async fn search<O>(
        &self,
        parameters: &Self::Parameters,
        buffer: &mut O,
        query_index: usize,
    ) -> ANNResult<Self::Output>
    where
        O: graph::SearchOutputBuffer<DP::ExternalId> + Send,
    {
        let context = DP::Context::default();
        let strategy = &self.strategies[query_index];
        let labels = &self.labels[query_index];

        let extra_ids: Option<Vec<DP::InternalId>> = self
            .per_query_start_ids
            .get()
            .map(|m| m.row(query_index).iter().copied().map(Into::into).collect())
            .filter(|v: &Vec<DP::InternalId>| !v.is_empty());

        let mut paged = match &extra_ids {
            Some(ids) => {
                self.index
                    .paged_search_with_init_ids(
                        strategy,
                        &context,
                        self.queries.row(query_index),
                        parameters.l_value,
                        Some(ids),
                    )
                    .await?
            }
            None => {
                self.index
                    .paged_search(strategy, &context, self.queries.row(query_index), parameters.l_value)
                    .await?
            }
        };

        let mut found = 0usize;

        'pages: for _ in 0..parameters.max_pages {
            if found >= parameters.search_n {
                break;
            }
            let page = paged.next_page(parameters.page_size).await?;;
            if page.is_empty() {
                break;
            }
            for neighbor in &page {
                if labels.is_match(*neighbor.id()) {
                    buffer.push(
                        DP::ExternalId::from(*neighbor.id()),
                        neighbor.distance(),
                    );
                    found += 1;
                    if found >= parameters.search_n {
                        break 'pages;
                    }
                }
            }
        }

        Ok(super::knn::Metrics {
            comparisons: 0,
            hops: 0,
        })
    }
}

///////////////
// Aggregator //
///////////////

/// Aggregated summary of a single paged beta-filtered search run.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Summary {
    /// The [`search::Setup`] used for this run.
    pub setup: search::Setup,
    /// The [`PagedBetaParams`] used for this run.
    pub parameters: PagedBetaParams,
    /// End-to-end latency per repetition.
    pub end_to_end_latencies: Vec<MicroSeconds>,
    /// Average per-query latency per repetition.
    pub mean_latencies: Vec<f64>,
    /// 90th-percentile per-query latency per repetition.
    pub p90_latencies: Vec<MicroSeconds>,
    /// 99th-percentile per-query latency per repetition.
    pub p99_latencies: Vec<MicroSeconds>,
    /// Recall metrics computed from the first repetition.
    pub recall: recall::RecallMetrics,
}

/// A [`search::Aggregate`] for paged beta-filtered search.
pub struct Aggregator<'a, I> {
    groundtruth: &'a dyn crate::recall::Rows<I>,
    recall_k: usize,
    groundtruth_mode: GroundTruthMode,
}

impl<'a, I> Aggregator<'a, I> {
    /// Construct a new [`Aggregator`].
    pub fn new(
        groundtruth: &'a dyn crate::recall::Rows<I>,
        recall_k: usize,
        groundtruth_mode: GroundTruthMode,
    ) -> Self {
        Self {
            groundtruth,
            recall_k,
            groundtruth_mode,
        }
    }
}

impl<I> search::Aggregate<PagedBetaParams, I, super::knn::Metrics> for Aggregator<'_, I>
where
    I: crate::recall::RecallCompatible,
{
    type Output = Summary;

    fn aggregate(
        &mut self,
        run: search::Run<PagedBetaParams>,
        mut results: Vec<search::SearchResults<I, super::knn::Metrics>>,
    ) -> anyhow::Result<Summary> {
        let recall = match results.first() {
            Some(first) => crate::recall::knn(
                self.groundtruth,
                None,
                first.ids().as_rows(),
                self.recall_k,
                run.parameters().search_n,
                self.groundtruth_mode,
            )?,
            None => anyhow::bail!("Results must be non-empty"),
        };

        let mut mean_latencies = Vec::with_capacity(results.len());
        let mut p90_latencies = Vec::with_capacity(results.len());
        let mut p99_latencies = Vec::with_capacity(results.len());

        results.iter_mut().for_each(|r| {
            match percentiles::compute_percentiles(r.latencies_mut()) {
                Ok(values) => {
                    let percentiles::Percentiles { mean, p90, p99, .. } = values;
                    mean_latencies.push(mean);
                    p90_latencies.push(p90);
                    p99_latencies.push(p99);
                }
                Err(_) => {
                    let zero = MicroSeconds::new(0);
                    mean_latencies.push(0.0);
                    p90_latencies.push(zero);
                    p99_latencies.push(zero);
                }
            }
        });

        Ok(Summary {
            setup: run.setup().clone(),
            parameters: *run.parameters(),
            end_to_end_latencies: results.iter().map(|r| r.end_to_end_latency()).collect(),
            mean_latencies,
            p90_latencies,
            p99_latencies,
            recall,
        })
    }
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;
    use std::sync::Arc;

    use super::*;
    use crate::search;
    use diskann::graph::{ext::labeled::QueryLabelProvider, test::provider};
    use diskann_utils::views::Matrix;

    // Accepts every ID.
    #[derive(Debug)]
    struct AcceptAll;
    impl QueryLabelProvider<u32> for AcceptAll {
        fn is_match(&self, _id: u32) -> bool {
            true
        }
    }

    #[test]
    fn test_paged_beta_filter_basic() {
        let index = search::graph::test_grid_provider();

        let mut queries = Matrix::new(0.0f32, 2, index.provider().dim());
        queries.row_mut(0).copy_from_slice(&[0.0, 0.0, 0.0, 0.0]);
        queries.row_mut(1).copy_from_slice(&[4.0, 4.0, 4.0, 4.0]);
        let queries = Arc::new(queries);

        let base_strategy = provider::Strategy::new();
        let strategies: Vec<_> = (0..queries.nrows())
            .map(|_| base_strategy.clone())
            .collect();
        let labels: Arc<[_]> = (0..queries.nrows())
            .map(|_| -> Arc<dyn QueryLabelProvider<u32>> { Arc::new(AcceptAll) })
            .collect();

        let searcher =
            PagedBetaFilter::new(index, queries.clone(), strategies, labels).unwrap();

        let rt = crate::tokio::runtime(1).unwrap();
        let results = search::search(
            searcher,
            PagedBetaParams {
                l_value: 10,
                page_size: 5,
                max_pages: 3,
                search_n: 5,
            },
            NonZeroUsize::new(1).unwrap(),
            &rt,
        )
        .unwrap();

        assert_eq!(results.len(), queries.nrows());
    }

    #[test]
    fn test_paged_beta_filter_error_mismatch() {
        let index = search::graph::test_grid_provider();
        let queries = Arc::new(Matrix::new(0.0f32, 2, index.provider().dim()));
        let base_strategy = provider::Strategy::new();

        // Only one strategy for two queries — should error.
        let strategies = vec![base_strategy];
        let labels: Arc<[_]> = (0..queries.nrows())
            .map(|_| -> Arc<dyn QueryLabelProvider<u32>> { Arc::new(AcceptAll) })
            .collect();

        let err = PagedBetaFilter::new(index, queries, strategies, labels).unwrap_err();
        assert!(
            err.to_string().contains("1") && err.to_string().contains("2"),
            "expected mismatch message, got: {}",
            err
        );
    }
}

