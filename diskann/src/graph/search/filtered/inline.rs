/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Inline label-filtered search with optional adaptive-L sizing.

use diskann_utils::future::SendFuture;
use thiserror::Error;

use crate::{
    ANNResult, Id, convert_error,
    error::IntoANNResult,
    graph::{
        algorithms::{self, SearchStats},
        glue::{self, FilteredAccessor, SearchPostProcess},
        search::{
            FilteredSearch, Knn,
            record::{NoopSearchRecord, SearchRecord},
            scratch::SearchScratch,
        },
        search_output_buffer::SearchOutputBuffer,
    },
    neighbor::{self, Neighbor},
};

/// Error type for [`Knn`] parameter validation.
/// Because no scaling of results can occur with match rate
/// greater than 10%, at least 10 samples must be seen before
/// adaptive L can be applied.
#[derive(Debug, Error)]
pub enum AdaptiveLSearchError {
    #[error("adaptive L scale factor must be >= 1.0")]
    ScaleFactorLessThanOne,
    #[error("sample count must be >= 10")]
    SampleCountLessThanTen,
}

convert_error!(AdaptiveLSearchError);

/// Adaptive L for inline filtered search.
///
/// This is parameterized by two values:
///
/// * `sample_count`: The number of items to visit before approximating filter selectivity.
///   Setting this higher provides a more accurate estimate, but if set too high this threshold
///   will not be reached.
///
/// * `scale_factor`: Max search window multiplier for highly selective filters.
///
/// When in doubt, use the default values:
/// ```
/// use diskann::graph::search::filtered::AdaptiveL;
/// let defaults = AdaptiveL::default();
/// assert_eq!(defaults.sample_count(), 1000);
/// assert_eq!(defaults.scale_factor(), 16.0);
/// ```
#[derive(Debug, Clone)]
pub struct AdaptiveL {
    sample_count: usize,
    scale_factor: f64,
}

impl AdaptiveL {
    /// Create a new adaptive L.
    pub fn new(sample_count: usize, scale_factor: f64) -> Result<Self, AdaptiveLSearchError> {
        if scale_factor < 1.0 {
            return Err(AdaptiveLSearchError::ScaleFactorLessThanOne);
        }
        if sample_count < 10 {
            return Err(AdaptiveLSearchError::SampleCountLessThanTen);
        }
        Ok(Self {
            sample_count,
            scale_factor,
        })
    }

    /// Return the sample count.
    pub fn sample_count(&self) -> usize {
        self.sample_count
    }

    /// Return the scale factor.
    pub fn scale_factor(&self) -> f64 {
        self.scale_factor
    }
}

impl Default for AdaptiveL {
    fn default() -> Self {
        Self {
            sample_count: 1000,
            scale_factor: 16.0,
        }
    }
}

/// Inline filtered search: a standard k-NN search with an additional step
/// of keeping track of all results satisfying the query predicate, and
/// returning only those that meet the criteria.
///
/// An additional option for better performance on low specificity scenarios
/// is the use of the adaptive L algorithm. After visiting a set number of nodes,
/// and estimating the specificity of the filter from that sample, `l_search` is
/// scaled up in the following manner. If the sample contains no matching nodes,
/// the sample size is doubled and adaptive L is recomputed. Once a sample contains
/// a match, adaptive L is not recomputed again.
///   specificity ≥ 50%    → 1× L (no change, most nodes match)
///   10% ≤ specificity < 50% → 2× L
///   specificity < 10%    → log-scale: 2^(-log10(specificity))
///     specificity = 10%  (100/1000) → 2× L
///     specificity = 1%   (10/1000)  → 4× L
///     specificity = 0.1% (1/1000)   → 8× L
///   and so on up to a pre-set maximum multiplier
#[derive(Debug, Clone)]
pub struct InlineFilterSearch {
    /// Base graph search parameters.
    pub inner: Knn,
    /// Adaptive L for the search.
    pub adaptive_l: Option<AdaptiveL>,
}

impl InlineFilterSearch {
    /// Create new inline filter search parameters.
    pub fn new(inner: Knn, adaptive_l: Option<AdaptiveL>) -> Self {
        Self { inner, adaptive_l }
    }
}

impl<I> FilteredSearch<I> for InlineFilterSearch
where
    I: Id,
{
    type Output = SearchStats;

    fn filtered_search<A, O, PP, OB>(
        self,
        accessor: &mut A,
        processor: PP,
        output: &mut OB,
    ) -> impl SendFuture<ANNResult<Self::Output>>
    where
        A: FilteredAccessor<Id = I>,
        O: Send,
        PP: SearchPostProcess<A, O> + Send,
        OB: SearchOutputBuffer<O> + Send + ?Sized,
    {
        async move {
            let num_starting_points = accessor.num_starting_points().await?;
            let max_degree = algorithms::max_degree_from_hint(accessor.max_degree_hint());

            let mut scratch = algorithms::search_scratch(
                max_degree,
                self.inner.l_value().get(),
                num_starting_points,
            );

            let Ret {
                cmps,
                hops,
                matched_results,
            } = inline_filter_search_internal(
                max_degree.get(),
                &self.inner,
                accessor,
                &mut scratch,
                &mut NoopSearchRecord::new(),
                self.adaptive_l,
            )
            .await?;

            let result_count = processor
                .post_process(
                    accessor,
                    matched_results.into_iter().take(self.inner.l_value().get()),
                    output,
                )
                .await
                .into_ann_result()?;

            let stats = SearchStats {
                cmps,
                hops,
                range_search_second_round: false,
                result_count: result_count as u32,
            };

            Ok(stats)
        }
    }
}

#[derive(Debug)]
pub(crate) struct Ret<I> {
    pub(crate) cmps: u32,
    pub(crate) hops: u32,
    pub(crate) matched_results: Vec<Neighbor<I>>,
}

pub(crate) async fn inline_filter_search_internal<I, A, SR>(
    max_degree_with_slack: usize,
    search_params: &Knn,
    accessor: &mut A,
    scratch: &mut SearchScratch<I>,
    search_record: &mut SR,
    adaptive_l: Option<AdaptiveL>,
) -> ANNResult<Ret<I>>
where
    I: Id,
    A: FilteredAccessor<Id = I>,
    SR: SearchRecord<I> + ?Sized,
{
    let beam_width = search_params.beam_width().get();
    let original_l_search = search_params.l_value().get();

    // Matched results tracked separately — scratch.best contains all nodes
    // for greedy navigation, matched_results contains only filter-matching nodes.
    let mut matched_results = Vec::new();

    accessor
        .start_point_distances(|id, distance| {
            scratch.visited.insert(id.into_inner());
            scratch
                .best
                .insert(Neighbor::new(id.into_inner(), distance));

            if let glue::Decision::Accept(id) = id {
                matched_results.push(Neighbor::new(id.into_inner(), distance));
            }
        })
        .await?;

    // Pre-allocate with good capacity to avoid repeated allocations
    let mut one_hop_neighbors = Vec::with_capacity(max_degree_with_slack);

    let mut sample_visited: usize = 0;
    let mut sample_matched: usize = 0;
    let mut next_adaptive_l_sample = adaptive_l.as_ref().map(|value| value.sample_count);

    loop {
        // Check termination conditions
        if accessor.terminate_early() {
            break;
        }

        scratch.beam_nodes.clear();
        one_hop_neighbors.clear();

        // Fill beam from scratch.best (all nodes participate in navigation)
        while scratch.beam_nodes.len() < beam_width {
            let Some(closest_node) = scratch.best.closest_notvisited() else {
                break;
            };
            search_record.record(closest_node, scratch.hops, scratch.cmps);
            scratch.beam_nodes.push(*closest_node.id());
        }

        // Exit if no nodes to process
        if scratch.beam_nodes.is_empty() {
            break;
        }

        // compute distances from query to one-hop neighbors, and mark them visited
        accessor
            .expand_beam_filtered(
                scratch.beam_nodes.iter().copied(),
                glue::NotInMut::new(&mut scratch.visited),
                |decision, distance| {
                    // Process one-hop neighbors based on on_visit() decision
                    if let glue::Decision::Accept(id) = decision {
                        // matched nodes also go into matched_results for final output.
                        matched_results.push(Neighbor::new(id.into_inner(), distance));
                        sample_matched += 1;
                    }
                    one_hop_neighbors.push(Neighbor::new(decision.into_inner(), distance));
                },
            )
            .await?;

        scratch.cmps += one_hop_neighbors.len() as u32;
        sample_visited += one_hop_neighbors.len();
        // All nodes go into scratch.best for navigation,
        scratch.best.batch_insert(&mut one_hop_neighbors);
        scratch.hops += scratch.beam_nodes.len() as u32;

        // Estimate specificity at N samples. If none match, retry at 2N, 4N, 8N,
        // and so on; otherwise, keep the current adaptive L for the search.
        if let Some(adaptive_l) = adaptive_l.as_ref()
            && let Some(next_sample) = next_adaptive_l_sample
            && sample_visited >= next_sample
        {
            let new_l = compute_adaptive_l(
                original_l_search,
                sample_visited,
                sample_matched,
                adaptive_l.scale_factor,
            );
            if new_l > scratch.best.search_l() {
                scratch.resize(new_l);
            }

            next_adaptive_l_sample = next_adaptive_l_sample_threshold(next_sample, sample_matched);
        }
    }

    matched_results.sort_unstable_by(neighbor::ord::fast_distance);

    Ok(Ret {
        cmps: scratch.cmps,
        hops: scratch.hops,
        matched_results,
    })
}

fn next_adaptive_l_sample_threshold(current_sample: usize, matched: usize) -> Option<usize> {
    if matched == 0 {
        current_sample.checked_mul(2)
    } else {
        None
    }
}

/// Compute adaptive L based on observed specificity.
///
/// Piecewise scaling:
///   specificity ≥ 50%   → 1× L (no change, most nodes match)
///   10% ≤ specificity < 50%  → 2× L
///   specificity < 10%   → log-scale: 2^(-log10(specificity))
///     specificity = 0.01 (1%)    → 4× L
///     specificity = 0.001 (0.1%) → 8× L
///   0 matches in sample → estimate specificity as `1 / visited`
///
/// Clamped to [1×, max_multiplier] range.
fn compute_adaptive_l(base_l: usize, visited: usize, matched: usize, max_multiplier: f64) -> usize {
    if visited == 0 {
        return (base_l as f64 * max_multiplier) as usize;
    }

    let specificity = if matched == 0 {
        1.0 / visited as f64
    } else {
        matched as f64 / visited as f64
    };
    let multiplier = if specificity >= 0.5 {
        // ≥50% specificity: no scaling needed
        1.0
    } else if specificity >= 0.1 {
        // 10%-50%: use 2× L
        2.0
    } else {
        // Below 10%: log-scale from 2× upward
        // specificity=0.1 → 2×, specificity=0.01 → 4×, specificity=0.001 → 8×
        let neg_log10 = -specificity.log10(); // 0.1→1, 0.01→2, 0.001→3
        2.0_f64.powf(neg_log10) // 2^1=2, 2^2=4, 2^3=8
    };

    let multiplier = multiplier.clamp(1.0, max_multiplier);
    (base_l as f64 * multiplier) as usize
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_logarithmic_result(actual: usize, expected: usize) {
        assert!(
            actual.abs_diff(expected) <= 1,
            "logarithmic result {actual} is not within +/-1 of {expected}",
        );
    }

    #[test]
    fn test_adaptive_l_validation() {
        // Valid
        assert!(AdaptiveL::new(1000, 1.0).is_ok());
        assert!(AdaptiveL::new(1000, 2.0).is_ok());

        // Invalid: scale factor < 1.0
        assert!(matches!(
            AdaptiveL::new(1000, 0.99),
            Err(AdaptiveLSearchError::ScaleFactorLessThanOne)
        ));

        // Invalid: sample count < 10
        assert!(matches!(
            AdaptiveL::new(9, 1.5),
            Err(AdaptiveLSearchError::SampleCountLessThanTen)
        ));
    }

    #[test]
    fn test_adaptive_l_sample_thresholds_double_only_without_matches() {
        let sample_count = 100;

        let second_sample = next_adaptive_l_sample_threshold(sample_count, 0).unwrap();
        let third_sample = next_adaptive_l_sample_threshold(second_sample, 0).unwrap();
        let fourth_sample = next_adaptive_l_sample_threshold(third_sample, 0).unwrap();

        assert_eq!(
            [sample_count, second_sample, third_sample, fourth_sample],
            [100, 200, 400, 800]
        );
        assert_eq!(next_adaptive_l_sample_threshold(sample_count, 1), None);
        assert_eq!(next_adaptive_l_sample_threshold(usize::MAX, 0), None);
    }

    #[test]
    fn test_compute_adaptive_l_piecewise_regions() {
        let base_l = 100;
        let max_multiplier = 16.0;

        // >= 50% specificity => 1x
        assert_eq!(compute_adaptive_l(base_l, 1000, 500, max_multiplier), 100);
        assert_eq!(compute_adaptive_l(base_l, 1000, 900, max_multiplier), 100);

        // 10% to <50% specificity => 2x
        assert_eq!(compute_adaptive_l(base_l, 1000, 100, max_multiplier), 200);
        assert_eq!(compute_adaptive_l(base_l, 1000, 499, max_multiplier), 200);

        // <10% specificity => log scaling (0.01 => 4x, 0.001 => 8x)
        assert_logarithmic_result(compute_adaptive_l(base_l, 1000, 10, max_multiplier), 400);
        assert_logarithmic_result(compute_adaptive_l(base_l, 1000, 1, max_multiplier), 800);
    }

    #[test]
    fn test_compute_adaptive_l_zero_matches_uses_inverse_visited() {
        let base_l = 100;
        let max_multiplier = 16.0;

        assert_logarithmic_result(compute_adaptive_l(base_l, 100, 0, max_multiplier), 400);
        assert_logarithmic_result(compute_adaptive_l(base_l, 1000, 0, max_multiplier), 800);
        assert_eq!(compute_adaptive_l(base_l, 0, 0, max_multiplier), 1600);
    }

    #[test]
    fn test_compute_adaptive_l_respects_max_multiplier() {
        let base_l = 100;

        // 0.1% would be 8x, but clamp to 4x.
        assert_eq!(compute_adaptive_l(base_l, 1000, 1, 4.0), 400);

        // 1% would be 4x, but clamp to 1.5x.
        assert_eq!(compute_adaptive_l(base_l, 1000, 10, 1.5), 150);
    }
}
