/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Provider-independent [PiPNN](https://arxiv.org/html/2602.21247v1) graph construction.
//!
//! PiPNN builds a graph without graph search, in three steps. A leaf is a small
//! cluster of at most `c_max` points; the build selects neighbors only inside
//! leaves.
//!
//! 1. The dataset is split into overlapping leaves.
//! 2. Each point selects its `leaf_k` nearest neighbors inside each of its
//!    leaves. The selected pairs form one candidate list per point. With
//!    [`HashPruneConfig`], they go into one bounded reservoir per point
//!    instead, which keeps at most `l_max` candidates and at most one for each
//!    direction hash.
//! 3. Each list that is longer than the graph degree is pruned with Vamana
//!    RobustPrune. Without `final_prune`, a HashPrune build keeps the nearest
//!    reservoir entries instead.
//!
//! Describe the rows with [`Rows`] or your own [`Dataset`], set the parameters
//! with [`Config::builder`], and call [`build_graph`]:
//!
//! ```
//! use std::num::NonZeroUsize;
//!
//! use diskann::graph::pipnn::{self, Rows};
//! use diskann_utils::views::rowmajor;
//! use diskann_vector::distance::Metric;
//!
//! let points: Vec<f32> = (0..64).map(|i| i as f32).collect();
//! let data = rowmajor::Ref::try_from_data(points.as_slice(), 32, 2).unwrap();
//! let rows = Rows::new(data, Metric::L2);
//! let config = pipnn::Config::builder(NonZeroUsize::new(8).unwrap())
//!     .build()
//!     .unwrap();
//!
//! let graph = pipnn::build_graph(&rows, &config).unwrap();
//! assert_eq!(graph.len(), 32);
//! ```
//!
//! The build links dataset points only. It does not select start points,
//! quantize, serialize, or search the graph.

// Implementation notes.
//
// `build_graph` reads rows through the `inner::Dataset` trait object of a
// `Backend`, and the partition and leaf kernels through the `Kernels` trait
// object that the backend selects once for the metric and the running CPU. The
// element type, architecture and metric stay behind these objects, so the steps
// compile once. A leaf job consumes the IDs of its leaf. Candidate extraction
// starts after all the leaf jobs finish and releases each group as it goes.

mod dataset;
mod finalization;
mod hash_prune;
mod kernels;
mod leaf_build;
mod leaf_kernel;
mod leaf_metric;
mod lsh;
mod partition_kernel;
mod partition_metric;
mod partitioning;
mod simd;
mod topk;

use std::{
    num::{NonZeroU16, NonZeroUsize},
    time::Instant,
};

use crate::{
    ANNError, ANNResult,
    graph::{AdjacencyList, config},
    tracked_debug,
};

pub use self::dataset::{Backend, Dataset, Element, IntoBackend, Rows};

/// Squared Euclidean distance.
pub(super) struct L2;
/// Cosine distance, `1 - cos(x, y)`, for vectors of any norm.
pub(super) struct Cosine;
/// Cosine distance for unit vectors, computed from the dot product only.
pub(super) struct CosineNormalized;
/// Negated inner product: a larger dot product is nearer.
pub(super) struct InnerProduct;

/// Convert one dot product and two vector norms to cosine distance.
///
/// A norm below `√f32::MIN_POSITIVE` counts as zero and gives distance 1 for any
/// dot value, NaN included. Below this cutoff, the product of two norms can
/// underflow. The similarity is clamped to `[-1, 1]` to remove rounding error.
/// When neither norm is below the cutoff, a NaN dot or norm gives a NaN distance.
#[inline(always)]
fn cosine_distance(dot: f32, source_norm: f32, target_norm: f32) -> f32 {
    if source_norm < f32::MIN_POSITIVE.sqrt() || target_norm < f32::MIN_POSITIVE.sqrt() {
        1.0
    } else {
        1.0 - (dot / (source_norm * target_norm)).clamp(-1.0, 1.0)
    }
}

/// Return an error if a kernel output does not have one row per input point.
///
/// The top-k functions check this shape only in debug builds. The kernel entry
/// points check it first, so a bad output shape is an error in every build.
fn check_output_rows(points: usize, rows: usize) -> ANNResult<()> {
    if rows == points {
        Ok(())
    } else {
        Err(ANNError::message(format!(
            "invalid kernel output row count {rows} for {points} points"
        )))
    }
}

#[cfg(test)]
mod cosine_distance_tests {
    use super::cosine_distance;
    use rstest::rstest;

    #[rstest]
    #[case::same_direction(6.0, 2.0, 3.0, 0.0)]
    #[case::opposite_directions(-6.0, 2.0, 3.0, 2.0)]
    #[case::orthogonal(0.0, 2.0, 3.0, 1.0)]
    #[case::positive_similarity(3.0, 2.0, 3.0, 0.5)]
    #[case::negative_similarity(-3.0, 2.0, 3.0, 1.5)]
    fn distance_is_one_minus_the_dot_divided_by_both_norms(
        #[case] dot: f32,
        #[case] source_norm: f32,
        #[case] target_norm: f32,
        #[case] expected: f32,
    ) {
        assert_eq!(cosine_distance(dot, source_norm, target_norm), expected);
    }

    #[rstest]
    #[case::above_one(1.0 + f32::EPSILON, 0.0)]
    #[case::below_minus_one(-1.0 - f32::EPSILON, 2.0)]
    fn rounding_outside_the_similarity_range_is_clamped(
        #[case] similarity: f32,
        #[case] expected: f32,
    ) {
        assert_eq!(cosine_distance(similarity, 1.0, 1.0), expected);
    }

    #[rstest]
    #[case::zero(0.0)]
    #[case::below_cutoff(f32::from_bits(f32::MIN_POSITIVE.sqrt().to_bits() - 1))]
    fn a_norm_below_the_cutoff_gives_distance_one_for_any_dot(#[case] small_norm: f32) {
        // A NaN dot must not change the result, and either norm can be the small one.
        for dot in [0.75, f32::NAN] {
            for (source_norm, target_norm) in [(small_norm, 1.0), (1.0, small_norm)] {
                assert_eq!(
                    cosine_distance(dot, source_norm, target_norm),
                    1.0,
                    "dot={dot}, norms=({source_norm:e}, {target_norm:e})"
                );
            }
        }
    }

    #[rstest]
    #[case::source(true)]
    #[case::target(false)]
    fn a_norm_at_the_cutoff_still_contributes_similarity(#[case] source_at_cutoff: bool) {
        let norm = f32::MIN_POSITIVE.sqrt();
        let (source_norm, target_norm) = if source_at_cutoff {
            (norm, 1.0)
        } else {
            (1.0, norm)
        };

        assert_eq!(cosine_distance(norm / 4.0, source_norm, target_norm), 0.75);
    }

    #[rstest]
    #[case::dot(f32::NAN, 2.0, 3.0)]
    #[case::source_norm(1.0, f32::NAN, 3.0)]
    #[case::target_norm(1.0, 2.0, f32::NAN)]
    fn nan_propagates_when_neither_norm_is_below_the_cutoff(
        #[case] dot: f32,
        #[case] source_norm: f32,
        #[case] target_norm: f32,
    ) {
        assert!(cosine_distance(dot, source_norm, target_norm).is_nan());
    }
}

/// Error for invalid PiPNN parameters.
#[derive(Debug, PartialEq, thiserror::Error)]
pub enum ConfigError {
    #[error("p_samp ({0}) must be in (0, 1]")]
    SamplingFraction(f64),
    #[error("fanout must not be empty")]
    EmptyFanout,
    #[error(
        "max_depth ({max_depth}) must be at least the number of fanout levels ({fanout_levels})"
    )]
    MaxDepth {
        max_depth: usize,
        fanout_levels: usize,
    },
    #[error("max_leaders ({0}) must be at least 2")]
    MaxLeaders(usize),
    #[error("num_hash_planes ({0}) must be in [1, {max}]", max = lsh::MAX_PLANES)]
    HashPlanes(usize),
    #[error("l_max ({0}) must be in [1, {max}]", max = hash_prune::MAX_RESERVOIR_LEN)]
    ReservoirLength(usize),
    #[error(
        "HashPrune capacity min(l_max={l_max}, hash buckets={hash_buckets}) must be at least \
         the graph degree ({degree})"
    )]
    HashPruneCapacity {
        l_max: usize,
        hash_buckets: usize,
        degree: usize,
    },
}

crate::convert_error!(ConfigError);

/// Options for merging PiPNN candidates by direction instead of by neighbor ID.
///
/// A reservoir keeps at most `l_max` candidates, at most one for each
/// direction hash of `num_hash_planes` random hyperplanes, and keeps the
/// nearer candidate of a hash collision. Distances truncate to bfloat16. A tie
/// keeps the earlier edge, so parallel builds can select different neighbors.
/// [`Dataset::gather`] must return the same vector each time a point appears
/// in a leaf. Otherwise the same edge can receive different hashes.
///
/// With `final_prune`, RobustPrune ranks overfull lists by dataset distance.
/// Without it, each point keeps its nearest entries by truncated distance,
/// breaking ties by neighbor ID. [`Builder::build`] checks that the graph
/// degree does not exceed `l_max` or the number of possible hashes.
#[derive(Clone, Debug, PartialEq)]
pub struct HashPruneConfig {
    /// Number of random hyperplanes in the direction hash, in `[1, 16]`.
    pub num_hash_planes: usize,
    /// Maximum number of candidates in a reservoir, in `[1, 255]`.
    pub l_max: usize,
    /// Run RobustPrune on the reservoirs. Without it, each point keeps its
    /// nearest reservoir entries up to the degree.
    pub final_prune: bool,
}

impl HashPruneConfig {
    /// A reservoir cannot hold more candidates than it has distinct hashes.
    fn capacity(&self) -> usize {
        self.l_max.min(1 << self.num_hash_planes)
    }

    /// Check that a reservoir can hold the requested graph degree.
    fn validate(&self, degree: usize) -> Result<(), ConfigError> {
        if !(1..=lsh::MAX_PLANES).contains(&self.num_hash_planes) {
            return Err(ConfigError::HashPlanes(self.num_hash_planes));
        }
        if !(1..=hash_prune::MAX_RESERVOIR_LEN).contains(&self.l_max) {
            return Err(ConfigError::ReservoirLength(self.l_max));
        }
        if self.capacity() < degree {
            return Err(ConfigError::HashPruneCapacity {
                l_max: self.l_max,
                hash_buckets: 1 << self.num_hash_planes,
                degree,
            });
        }
        Ok(())
    }
}

/// Error for a dataset that a build cannot start from.
#[derive(Debug, PartialEq, thiserror::Error)]
pub enum DatasetError {
    #[error("PiPNN requires at least one data point")]
    NoPoints,
    #[error("PiPNN requires at least one data dimension")]
    NoDimensions,
    #[error("PiPNN dataset point count ({0}) exceeds the u32 graph ID limit")]
    TooManyPoints(usize),
}

crate::convert_error!(DatasetError);

/// PiPNN build parameters: how the dataset is split into leaves, how many
/// neighbors each point selects in a leaf, and how final pruning cuts the
/// candidate lists. The metric is part of the [`Dataset`].
///
/// Create it with [`Config::builder`], which checks the parameters. The default
/// configuration is `c_max = 512`, `p_samp = 0.005`,
/// `max_leaders = 1000`, `fanout = [10, 3]`, `max_depth = 30` and `leaf_k = 2`.
/// Each point then joins about 30 leaves, the product of the fanout values.
/// Larger `c_max`, fanout values and `leaf_k` all give each point more or
/// nearer candidates, which raises recall and makes the build slower.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    partition: PartitionConfig,
    leaf_k: NonZeroUsize,
    hash_prune: Option<HashPruneConfig>,
    prune: PruneConfig,
}

/// The parameters that the partition step reads.
#[derive(Clone, Debug, PartialEq)]
struct PartitionConfig {
    c_max: NonZeroUsize,
    p_samp: f64,
    max_leaders: NonZeroUsize,
    fanout: Vec<NonZeroUsize>,
    max_depth: NonZeroUsize,
    seed: u64,
}

/// The parameters that final pruning reads.
#[derive(Clone, Debug, PartialEq)]
struct PruneConfig {
    degree: NonZeroUsize,
    alpha: f32,
    max_occlusion_size: NonZeroU16,
}

impl Config {
    /// Start a configuration that prunes each point to `degree` neighbors.
    pub fn builder(degree: NonZeroUsize) -> Builder {
        Builder::new(degree)
    }

    /// Maximum number of points in a leaf.
    pub fn c_max(&self) -> NonZeroUsize {
        self.partition.c_max
    }

    /// Fraction of the points of a cluster that a split samples as leaders.
    pub fn p_samp(&self) -> f64 {
        self.partition.p_samp
    }

    /// Maximum number of leaders in one split.
    pub fn max_leaders(&self) -> NonZeroUsize {
        self.partition.max_leaders
    }

    /// Number of nearest leaders that each point joins, for each split level.
    pub fn fanout(&self) -> &[NonZeroUsize] {
        &self.partition.fanout
    }

    /// Maximum number of split levels.
    pub fn max_depth(&self) -> NonZeroUsize {
        self.partition.max_depth
    }

    /// Seed of leader sampling. A build with the same seed and data samples
    /// the same leaves, so a caller can log it to repeat a build.
    pub fn seed(&self) -> u64 {
        self.partition.seed
    }

    /// Number of nearest neighbors that each point selects inside a leaf.
    pub fn leaf_k(&self) -> NonZeroUsize {
        self.leaf_k
    }

    /// HashPrune policy, or `None` for the direct merge of the leaf pairs.
    pub fn hash_prune(&self) -> Option<&HashPruneConfig> {
        self.hash_prune.as_ref()
    }

    /// Number of neighbors that final pruning keeps for each point.
    pub fn degree(&self) -> NonZeroUsize {
        self.prune.degree
    }

    /// RobustPrune alpha of final pruning.
    pub fn alpha(&self) -> f32 {
        self.prune.alpha
    }

    /// Number of nearest candidates that final pruning considers for one point.
    pub fn max_occlusion_size(&self) -> NonZeroU16 {
        self.prune.max_occlusion_size
    }
}

/// Default parameters of [`Builder::new`].
mod defaults {
    use std::num::NonZeroUsize;

    pub(super) const C_MAX: NonZeroUsize = NonZeroUsize::new(512).unwrap();
    pub(super) const P_SAMP: f64 = 0.005;
    pub(super) const MAX_LEADERS: NonZeroUsize = NonZeroUsize::new(1000).unwrap();
    pub(super) const FANOUT: [NonZeroUsize; 2] = [
        NonZeroUsize::new(10).unwrap(),
        NonZeroUsize::new(3).unwrap(),
    ];
    pub(super) const MAX_DEPTH: NonZeroUsize = NonZeroUsize::new(30).unwrap();
    pub(super) const LEAF_K: NonZeroUsize = NonZeroUsize::new(2).unwrap();
}

/// Builder for [`Config`].
///
/// Each parameter has a default except the degree. [`Builder::build`] rejects
/// parameters that the field types do not constrain.
#[derive(Clone, Debug)]
pub struct Builder {
    degree: NonZeroUsize,
    c_max: NonZeroUsize,
    p_samp: f64,
    max_leaders: NonZeroUsize,
    fanout: Vec<NonZeroUsize>,
    max_depth: NonZeroUsize,
    leaf_k: NonZeroUsize,
    seed: Option<u64>,
    hash_prune: Option<HashPruneConfig>,
    alpha: f32,
    max_occlusion_size: NonZeroU16,
}

impl Builder {
    /// Start from the defaults for `degree`.
    pub fn new(degree: NonZeroUsize) -> Self {
        Self {
            degree,
            c_max: defaults::C_MAX,
            p_samp: defaults::P_SAMP,
            max_leaders: defaults::MAX_LEADERS,
            fanout: defaults::FANOUT.to_vec(),
            max_depth: defaults::MAX_DEPTH,
            leaf_k: defaults::LEAF_K,
            seed: None,
            hash_prune: None,
            alpha: config::defaults::ALPHA,
            max_occlusion_size: config::defaults::MAX_OCCLUSION_SIZE,
        }
    }

    /// Start from the prune policy of `graph`: its pruned degree, alpha and
    /// occlusion size. PiPNN reads no other part of the graph configuration.
    pub fn from_graph(graph: &config::Config) -> Self {
        Self::new(graph.pruned_degree())
            .alpha(graph.alpha())
            .max_occlusion_size(graph.max_occlusion_size_u16())
    }

    /// Maximum number of points in a leaf. A larger leaf holds more of the true
    /// neighbors of its points, so the selected neighbors are nearer. The leaf
    /// distance work grows with the square of the leaf size.
    pub fn c_max(mut self, c_max: NonZeroUsize) -> Self {
        self.c_max = c_max;
        self
    }

    /// Fraction of the points of a cluster that a split samples as leaders, in
    /// `(0, 1]`. More leaders give smaller children and fewer split levels, but
    /// each split costs `points x leaders x dimensions` multiply-adds. A split
    /// samples at least 2 and at most `max_leaders` leaders.
    pub fn p_samp(mut self, p_samp: f64) -> Self {
        self.p_samp = p_samp;
        self
    }

    /// Maximum number of leaders in one split, at least 2. A split costs
    /// `points x leaders x dimensions` multiply-adds, so the cap bounds the
    /// first splits of a large dataset, where `p_samp` alone samples many
    /// leaders: 10M points at `p_samp = 0.005` would give 50,000. The PiPNN
    /// paper uses about 1,000.
    pub fn max_leaders(mut self, max_leaders: NonZeroUsize) -> Self {
        self.max_leaders = max_leaders;
        self
    }

    /// Number of nearest leaders that each point joins, for each split level.
    /// Levels after this schedule use one leader. The schedule must not be empty.
    /// Larger values make leaves overlap more, so each point gets candidates
    /// from more leaves. The number of leaves and the leaf build time grow with
    /// the product of the values.
    /// Put larger values first: a large first fanout sends each point to more
    /// distinct regions of the dataset and gives more distinct candidates.
    pub fn fanout(mut self, fanout: Vec<NonZeroUsize>) -> Self {
        self.fanout = fanout;
        self
    }

    /// Maximum number of split levels. A cluster that is still larger than
    /// `c_max` after `max_depth` splits is cut into equal leaves in point
    /// order, and the build logs a warning with the number of points it cut.
    /// Such leaves group points arbitrarily, which can lower recall. The value
    /// must be at least the number of `fanout` levels.
    pub fn max_depth(mut self, max_depth: NonZeroUsize) -> Self {
        self.max_depth = max_depth;
        self
    }

    /// Number of nearest neighbors that each point selects inside a leaf. Each
    /// selected pair adds a candidate in both directions. A larger value gives
    /// more candidates and makes final pruning slower.
    pub fn leaf_k(mut self, leaf_k: NonZeroUsize) -> Self {
        self.leaf_k = leaf_k;
        self
    }

    /// Seed of leader sampling. The same seed gives the same leaves. Without
    /// a seed, [`Builder::build`] draws one at random, so each configuration
    /// samples new leaves.
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    /// Merge the leaf pairs into bounded HashPrune reservoirs instead of
    /// unbounded candidate lists. See [`HashPruneConfig`].
    pub fn hash_prune(mut self, config: HashPruneConfig) -> Self {
        self.hash_prune = Some(config);
        self
    }

    /// RobustPrune alpha of final pruning. A larger alpha occludes fewer
    /// candidates and keeps longer edges.
    pub fn alpha(mut self, alpha: f32) -> Self {
        self.alpha = alpha;
        self
    }

    /// Number of nearest candidates that final pruning considers for one point,
    /// as Vamana does. RobustPrune addresses candidates with `u16` positions.
    pub fn max_occlusion_size(mut self, max_occlusion_size: NonZeroU16) -> Self {
        self.max_occlusion_size = max_occlusion_size;
        self
    }

    /// Check the parameters that the field types do not constrain and return
    /// the configuration.
    pub fn build(self) -> Result<Config, ConfigError> {
        if !(0.0 < self.p_samp && self.p_samp <= 1.0) {
            return Err(ConfigError::SamplingFraction(self.p_samp));
        }
        if self.fanout.is_empty() {
            return Err(ConfigError::EmptyFanout);
        }
        if self.max_depth.get() < self.fanout.len() {
            return Err(ConfigError::MaxDepth {
                max_depth: self.max_depth.get(),
                fanout_levels: self.fanout.len(),
            });
        }
        if self.max_leaders.get() < 2 {
            return Err(ConfigError::MaxLeaders(self.max_leaders.get()));
        }
        if let Some(hash_prune) = &self.hash_prune {
            hash_prune.validate(self.degree.get())?;
        }
        Ok(Config {
            partition: PartitionConfig {
                c_max: self.c_max,
                p_samp: self.p_samp,
                max_leaders: self.max_leaders,
                fanout: self.fanout,
                max_depth: self.max_depth,
                seed: self.seed.unwrap_or_else(rand::random),
            },
            leaf_k: self.leaf_k,
            hash_prune: self.hash_prune,
            prune: PruneConfig {
                degree: self.degree,
                alpha: self.alpha,
                max_occlusion_size: self.max_occlusion_size,
            },
        })
    }
}

/// Build one adjacency list for each row of `data`.
///
/// `data` is a reference to a [`Dataset`], or a [`Backend`]. Row `i` of the
/// result lists the neighbors of row `i`, at most [`Config::degree`] of them.
///
/// The build runs as Rayon jobs in the thread pool of the caller: the pool of
/// an enclosing `ThreadPool::install`, or else the global pool.
///
/// # Errors
///
/// Returns [`DatasetError`] if the dataset has no rows, no dimensions, or more
/// than `u32::MAX` rows, and an error from [`Dataset::gather`] if a row cannot
/// be converted.
pub fn build_graph<'a>(
    data: impl IntoBackend<'a>,
    config: &Config,
) -> ANNResult<Vec<AdjacencyList<u32>>> {
    build(data.into_backend(), config)
}

/// The body of [`build_graph`], compiled once.
fn build(backend: Backend<'_>, config: &Config) -> ANNResult<Vec<AdjacencyList<u32>>> {
    let data = backend.dataset();
    if data.nrows() == 0 {
        return Err(DatasetError::NoPoints.into());
    }
    if data.dimensions() == 0 {
        return Err(DatasetError::NoDimensions.into());
    }
    if data.nrows() > u32::MAX as usize {
        return Err(DatasetError::TooManyPoints(data.nrows()).into());
    }
    let kernels = data.kernels();
    let start = Instant::now();
    let merge = match config.hash_prune() {
        None => leaf_build::Merge::direct(data.nrows()),
        Some(policy) => leaf_build::Merge::HashPrune(hash_prune::HashPrune::new(data, policy)?),
    };
    let buffers = leaf_build::LeafBufferPool::new((), 0, None);
    partitioning::partition(data, &*kernels, &config.partition, |leaves| {
        merge.add_leaves(data, &*kernels, leaves, config.leaf_k.get(), &buffers)
    })?;
    drop(buffers);
    tracked_debug!("PiPNN partition and leaf build in {:.2?}", start.elapsed());

    if config
        .hash_prune()
        .is_some_and(|policy| !policy.final_prune)
    {
        return Ok(merge.into_lists(Some(config.degree().get())));
    }
    let candidates = merge.into_lists(None);
    // Final pruning cuts each candidate list in place.
    let start = Instant::now();
    let graph = finalization::prune_overfull(candidates, data, &config.prune);
    tracked_debug!("PiPNN final pruning in {:.2?}", start.elapsed());
    Ok(graph)
}

#[cfg(test)]
mod test_support {
    use std::collections::BTreeSet;

    use super::simd::Simd;
    use diskann_vector::distance::Metric;

    /// Return the directed edges `(source, target)` of `rows`, where row `i`
    /// lists the neighbors of point `i`. A repeated edge panics, so tests that
    /// compare edge sets still catch duplicate candidates.
    pub(super) fn edges(rows: &[Vec<u32>]) -> BTreeSet<(u32, u32)> {
        let mut edges = BTreeSet::new();
        for (source, row) in rows.iter().enumerate() {
            for &target in row {
                assert!(
                    edges.insert((source as u32, target)),
                    "repeated edge {source} -> {target}"
                );
            }
        }
        edges
    }

    /// Return both directions of each undirected pair.
    pub(super) fn both_directions<const N: usize>(pairs: [(u32, u32); N]) -> BTreeSet<(u32, u32)> {
        pairs
            .into_iter()
            .flat_map(|(a, b)| [(a, b), (b, a)])
            .collect()
    }

    pub(super) fn nz(value: usize) -> std::num::NonZeroUsize {
        std::num::NonZeroUsize::new(value).unwrap()
    }

    #[test]
    #[should_panic(expected = "repeated edge 0 -> 1")]
    fn a_repeated_edge_panics() {
        // Point 0 repeats point 1; an edge-set comparison must reject the repeat.
        edges(&[vec![1, 1], vec![]]);
    }

    /// A test body that runs once for each architecture.
    pub(super) trait ArchCheck {
        fn check<A: Simd>(&self, arch: A);
    }

    /// Run `test` with `Scalar` and with each SIMD architecture that this CPU supports.
    ///
    /// The emulated `Scalar` lanes always run. `V3` runs on AVX2 hardware, `V4` runs
    /// on AVX-512 hardware or under Miri, and `Neon` runs on aarch64. Production
    /// selects one of these architectures at run time, so each one needs its own run.
    pub(super) fn for_each_arch(test: &impl ArchCheck) {
        test.check(diskann_wide::arch::Scalar);
        #[cfg(target_arch = "x86_64")]
        {
            use diskann_wide::arch::x86_64::{V3, V4};
            if let Some(arch) = V3::new_checked() {
                test.check(arch);
            }
            if let Some(arch) = V4::new_checked_miri() {
                test.check(arch);
            }
        }
        #[cfg(target_arch = "aarch64")]
        if let Some(arch) = diskann_wide::arch::aarch64::Neon::new_checked() {
            test.check(arch);
        }
    }

    /// Return the largest error between a kernel distance and [`distance`] for
    /// [`dense_points`] inputs.
    ///
    /// L2 and inner product are exact for these inputs. Cosine rounds only in square
    /// roots and division. Normalized cosine also rounds each normalized coordinate,
    /// so its bound grows with the dimension.
    pub(super) fn dense_tolerance(metric: Metric, dimensions: usize) -> f64 {
        match metric {
            Metric::L2 | Metric::InnerProduct => 0.0,
            Metric::Cosine => 16.0 * f64::from(f32::EPSILON),
            Metric::CosineNormalized => {
                // gamma = n*u / (1 - n*u) bounds product and reduction rounding.
                let roundoff = dimensions as f64 * f64::from(f32::EPSILON);
                roundoff / (1.0 - roundoff)
            }
        }
    }

    pub(super) fn dense_points(rows: usize, dimensions: usize, seed: u64) -> Vec<f32> {
        use rand::{Rng, SeedableRng, rngs::StdRng};

        // Multiples of 1/8 keep unnormalized products exact at the tested sizes.
        let mut rng = StdRng::seed_from_u64(seed);
        let mut values: Vec<_> = (0..rows * dimensions)
            .map(|_| rng.random_range(-16..=16) as f32 / 8.0)
            .collect();
        for (point, row) in values.chunks_exact_mut(dimensions).enumerate() {
            // A substantial final coordinate makes an omitted dimension visible
            // even after normalization. It also guarantees nonzero norms.
            row[dimensions - 1] = 8.0 + (point % 7) as f32;
        }
        values
    }

    // These scalar definitions match the DiskANN metric distances. They use the
    // actual f32 inputs with f64 arithmetic. Callers supply finite vectors with
    // nonzero norms. L2 includes the point norm.
    pub(super) fn distance(metric: Metric, point: &[f32], target: &[f32]) -> f64 {
        let dot = |x: &[f32], y: &[f32]| {
            x.iter()
                .zip(y)
                .map(|(&x, &y)| f64::from(x) * f64::from(y))
                .sum::<f64>()
        };
        match metric {
            Metric::L2 => point
                .iter()
                .zip(target)
                .map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2))
                .sum(),
            Metric::InnerProduct => -dot(point, target),
            Metric::CosineNormalized => 1.0 - dot(point, target),
            Metric::Cosine => {
                let norm = |row: &[f32]| dot(row, row).sqrt();
                1.0 - (dot(point, target) / (norm(point) * norm(target))).clamp(-1.0, 1.0)
            }
        }
    }

    pub(super) fn normalize(values: &mut [f32], dimensions: usize) {
        for row in values.chunks_exact_mut(dimensions) {
            let norm = row
                .iter()
                .map(|&x| f64::from(x).powi(2))
                .sum::<f64>()
                .sqrt();
            for value in row {
                *value = (f64::from(*value) / norm) as f32;
            }
        }
    }

    // Put the second coordinate in the last dimension so omitting a tail changes ranking.
    pub(super) fn packed_points(
        coordinates: &[[f32; 2]],
        dimensions: usize,
        unit_norm: bool,
    ) -> Vec<f32> {
        let mut values = vec![0.0; coordinates.len() * dimensions];
        for (row, &[x, y]) in values.chunks_exact_mut(dimensions).zip(coordinates) {
            row[0] = x;
            row[dimensions - 1] = y;
        }
        if unit_norm {
            normalize(&mut values, dimensions);
        }
        values
    }

    #[test]
    fn dense_fixtures_are_deterministic_and_nonzero_in_the_last_dimension() {
        let values = dense_points(3, 17, 1287);

        assert_eq!(values, dense_points(3, 17, 1287));
        assert_eq!(values.len(), 3 * 17);
        assert_ne!(&values[..17], &values[17..34]);
        assert_eq!([values[16], values[33], values[50]], [8.0, 9.0, 10.0]);
        assert!(values[..16].iter().filter(|&&x| x != 0.0).count() > 8);
    }

    #[rstest::rstest]
    #[case::squared_l2(Metric::L2, 18.0)]
    #[case::negative_dot(Metric::InnerProduct, -2.0)]
    #[case::one_minus_dot(Metric::CosineNormalized, -1.0)]
    #[case::cosine(Metric::Cosine, 0.7830695421813438)]
    fn scalar_reference_matches_hand_calculated_distances(
        #[case] metric: Metric,
        #[case] expected: f64,
    ) {
        // [1, 2] and [4, -1]: squared difference 18, dot 2, squared norms 5 and 17.
        assert!((distance(metric, &[1.0, 2.0], &[4.0, -1.0]) - expected).abs() < 1.0e-14);
    }

    #[test]
    fn normalized_packed_points_put_the_second_coordinate_last() {
        let actual = packed_points(&[[3.0, 4.0], [0.0, -2.0]], 3, true);
        assert_eq!(actual, [0.6, 0.0, 0.8, 0.0, 0.0, -1.0]);
        assert_eq!(
            distance(Metric::CosineNormalized, &actual[..3], &actual[3..]),
            1.0 + f64::from(0.8_f32)
        );
    }
}

#[cfg(test)]
mod construction_tests {
    use super::*;
    use crate::{
        graph::{DiskANNIndex, config, search::Knn, test::provider as test_provider},
        neighbor::{BackInserter, Neighbor},
        test::tokio::current_thread_runtime,
    };
    use diskann_utils::{
        io::read_bin,
        sampling::medoid::ComputeMedoid,
        test_data_root,
        views::rowmajor::{self, Matrix},
    };
    use diskann_vector::DistanceFunction;
    use diskann_vector::distance::{DistanceProvider, Metric};
    use half::f16;
    use std::fs::File;
    use test_support::{both_directions, edges, nz};

    const SIFT: &str = "sift/siftsmall_learn_256pts.fbin";
    const SIFT_NORMALIZED: &str = "sift/siftsmall_learn_256pts_normalized.fbin";

    /// Every point is a leader (`p_samp = 1.0`), so leader sampling picks the
    /// same set for any seed. Alpha one prunes to degree 2 under L2.
    fn partition_policy() -> Builder {
        Config::builder(nz(2))
            .c_max(nz(4))
            .p_samp(1.0)
            .max_leaders(nz(1000))
            .fanout(vec![nz(2)])
            .max_depth(nz(10))
            .leaf_k(nz(1))
            .seed(1290)
            .alpha(1.0)
    }

    fn load_sift(file: &str) -> rowmajor::Owned<f32> {
        read_bin::<f32>(&mut File::open(test_data_root().join(file)).unwrap()).unwrap()
    }

    /// Degree 16 with the default alpha. PiPNN does not read the build search
    /// list size.
    fn sift_graph(metric: Metric) -> config::Config {
        let degree = 16;
        let l_build = 64;
        config::Builder::new(
            degree,
            config::MaxDegree::default_slack(),
            l_build,
            metric.into(),
        )
        .build()
        .unwrap()
    }

    /// Degree 16 with the default alpha, like [`sift_graph`]. 256 x 0.05 = 12.8
    /// rounds up to 13 leaders, so the fanout-10 level runs and the leaves overlap.
    fn sift_pipnn_config() -> Config {
        Config::builder(nz(16))
            .c_max(nz(64))
            .p_samp(0.05)
            .max_leaders(nz(1000))
            .fanout(vec![nz(10), nz(3)])
            .max_depth(nz(10))
            .leaf_k(nz(2))
            .seed(1290)
            .build()
            .unwrap()
    }

    /// Load `data` and its PiPNN graph into the test provider. One start node
    /// points to the medoid, as the disk path starts at the medoid; the provider
    /// leaves start nodes out of search results.
    fn searchable_index(
        data: rowmajor::Ref<'_, f32>,
        graph: config::Config,
        metric: Metric,
        adjacency: Vec<AdjacencyList<u32>>,
    ) -> DiskANNIndex<test_provider::Provider> {
        let medoid = f32::compute_medoid(data);
        let medoid_id = data.rows().position(|row| row == medoid).unwrap();
        let start_id = data.nrows() as u32;
        let degree = graph.pruned_degree().get();
        let provider_config = test_provider::Config::new(
            metric,
            degree,
            test_provider::StartPoint::new(start_id, data.row(medoid_id).to_vec()),
        )
        .unwrap();
        let start_neighbors = AdjacencyList::from_iter_untrusted([medoid_id as u32]);
        let points = data
            .rows()
            .zip(adjacency)
            .enumerate()
            .map(|(id, (row, neighbors))| (id as u32, row.to_vec(), neighbors));
        let provider = test_provider::Provider::new_from(
            provider_config,
            [(start_id, start_neighbors)],
            points,
        )
        .unwrap();
        DiskANNIndex::new(graph, provider, None)
    }

    /// Assert that a search for each point of `data` returns its ten nearest
    /// distances, in order. An exact top 1 for every point also shows that
    /// every point is reachable from the start node.
    fn assert_exact_top_10(
        index: &DiskANNIndex<test_provider::Provider>,
        data: rowmajor::Ref<'_, f32>,
        metric: Metric,
        case: &str,
    ) {
        let search_l = 32;
        let top_k = 10;
        let point_count = data.nrows();
        let dimensions = data.ncols();
        let runtime = current_thread_runtime();
        let distance = f32::distance_comparer(metric, Some(dimensions));
        let mut mismatches = 0;
        let mut example = String::new();

        for (query_id, query) in data.rows().enumerate() {
            let mut expected: Vec<f32> = data
                .rows()
                .map(|point| distance.evaluate_similarity(query, point))
                .collect();
            expected.sort_unstable_by(f32::total_cmp);
            expected.truncate(top_k);
            let mut neighbors = vec![Neighbor::<u32>::default(); top_k];
            let stats = runtime
                .block_on(index.search(
                    Knn::new_default(search_l).unwrap(),
                    &test_provider::Strategy::new(),
                    &test_provider::Context::new(),
                    query,
                    &mut BackInserter::new(neighbors.as_mut_slice()),
                ))
                .unwrap();
            let actual: Vec<f32> = neighbors
                .iter()
                .take(stats.result_count as usize)
                .map(|neighbor| *neighbor.distance())
                .collect();
            // Equal distances can have different IDs, so compare distances in order.
            if actual != expected {
                mismatches += 1;
                if mismatches == 1 {
                    example = format!("query {query_id}: expected {expected:?}, actual {actual:?}");
                }
            }
        }

        assert_eq!(
            mismatches, 0,
            "{case}: {mismatches}/{point_count} queries differ; first: {example}"
        );
    }

    /// Build the graph of `build_data` under `metric`, index the `f32` rows of
    /// `reference` with it, and assert the exact top 10 of every reference row.
    fn assert_build_finds_exact_top_10<T: Element>(
        build_data: rowmajor::Ref<'_, T>,
        reference: rowmajor::Ref<'_, f32>,
        metric: Metric,
        case: &str,
    ) {
        let config = sift_pipnn_config();

        let adjacency = build_graph(&Rows::new(build_data, metric), &config).unwrap();

        let index = searchable_index(reference, sift_graph(metric), metric, adjacency);
        assert_exact_top_10(&index, reference, metric, case);
    }

    #[test]
    fn invalid_sampling_fractions_are_rejected() {
        // Fractions outside (0, 1] cannot select a valid sample of leaders.
        for p_samp in [
            0.0,
            -0.5,
            1.0 + f64::EPSILON,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            let error = partition_policy().p_samp(p_samp).build().unwrap_err();

            assert!(
                matches!(error, ConfigError::SamplingFraction(value) if value.to_bits() == p_samp.to_bits()),
                "p_samp {p_samp}: {error}"
            );
        }
    }

    #[test]
    fn sampling_fraction_endpoints_are_accepted() {
        // The smallest positive fraction and the inclusive upper bound are valid.
        let smallest_positive = f64::from_bits(1);
        for p_samp in [smallest_positive, 1.0] {
            let config = partition_policy().p_samp(p_samp).build();

            assert!(config.is_ok(), "p_samp {p_samp}: {config:?}");
        }
    }

    #[test]
    fn a_given_seed_is_kept_and_a_missing_seed_is_drawn() {
        let degree = nz(2);
        let seed = 1290;

        let given = Config::builder(degree).seed(seed).build().unwrap();
        let drawn = Config::builder(degree).build().unwrap();
        let drawn_again = Config::builder(degree).build().unwrap();

        assert_eq!(given.seed(), seed);
        assert_ne!(drawn.seed(), drawn_again.seed());
    }

    #[test]
    fn hash_prune_parameters_must_hold_the_graph_degree() {
        for (num_hash_planes, l_max, degree, expected) in [
            (0, 64, 2, Err(ConfigError::HashPlanes(0))),
            (17, 64, 2, Err(ConfigError::HashPlanes(17))),
            (8, 0, 2, Err(ConfigError::ReservoirLength(0))),
            (8, 256, 2, Err(ConfigError::ReservoirLength(256))),
            (16, 255, 2, Ok(())),
            (8, 64, 64, Ok(())),
            (
                8,
                63,
                64,
                Err(ConfigError::HashPruneCapacity {
                    l_max: 63,
                    hash_buckets: 256,
                    degree: 64,
                }),
            ),
            (1, 64, 2, Ok(())),
            (
                1,
                64,
                3,
                Err(ConfigError::HashPruneCapacity {
                    l_max: 64,
                    hash_buckets: 2,
                    degree: 3,
                }),
            ),
        ] {
            let config = HashPruneConfig {
                num_hash_planes,
                l_max,
                final_prune: true,
            };

            let actual = Config::builder(nz(degree))
                .hash_prune(config)
                .build()
                .map(|_| ());

            assert_eq!(
                actual, expected,
                "planes={num_hash_planes}, l_max={l_max}, degree={degree}"
            );
        }
    }

    #[test]
    fn hash_prune_keeps_the_nearest_neighbor_in_each_direction() {
        // On a line, the two directions from a point have complementary hashes,
        // so each reservoir keeps the nearest point on each side. Degree two
        // keeps both.
        let values = [-3.0_f32, 0.0, 1.0];
        let dimensions = 1;
        let data = rowmajor::Ref::try_from_data(&values[..], values.len(), dimensions).unwrap();
        let degree = 2;
        for (n_threads, final_prune) in [(1, true), (4, true), (4, false)] {
            let config = Config::builder(nz(degree))
                .c_max(nz(3))
                .p_samp(1.0)
                .fanout(vec![nz(1)])
                .max_depth(nz(10))
                .leaf_k(nz(2))
                .seed(1290)
                .alpha(1.0)
                .hash_prune(HashPruneConfig {
                    num_hash_planes: 8,
                    l_max: 16,
                    final_prune,
                })
                .build()
                .unwrap();
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(n_threads)
                .build()
                .unwrap();

            let actual = pool
                .install(|| build_graph(&Rows::new(data, Metric::L2), &config))
                .unwrap();

            let actual: Vec<Vec<u32>> = actual.into_iter().map(Vec::from).collect();
            assert_eq!(
                edges(&actual),
                both_directions([(0, 1), (1, 2)]),
                "{n_threads} threads, final_prune={final_prune}"
            );
        }
    }

    #[test]
    fn hash_prune_ranks_a_shared_direction_by_the_leaf_metric() {
        fn closest<T: Element>(points: &[T], metric: Metric) -> u32 {
            let data = rowmajor::Ref::try_from_data(points, 3, 2).unwrap();
            let config = Config::builder(nz(1))
                .leaf_k(nz(2))
                .hash_prune(HashPruneConfig {
                    num_hash_planes: 8,
                    l_max: 2,
                    final_prune: false,
                })
                .build()
                .unwrap();

            let graph = build_graph(&Rows::new(data, metric), &config).unwrap();

            graph[0][0]
        }

        // From (1, 0) the two displacements are (1, 1) and (2, 2).
        // Point 1 is closer in L2 and angle. Point 2 has the larger dot
        // product, so it wins under inner product with a negative score.
        let points = [1_u8, 0, 2, 1, 3, 2];
        assert_eq!(closest(&points, Metric::L2), 1);
        assert_eq!(closest(&points.map(|x| x as i8), Metric::InnerProduct), 2);
        assert_eq!(
            closest(&points.map(|x| f16::from_f32(x as f32)), Metric::Cosine),
            1
        );

        // Unit vectors: point 1 is opposite to point 0, point 2 is orthogonal.
        let unit = [1.0_f32, 0.0, -1.0, 0.0, 0.0, 1.0];
        assert_eq!(closest(&unit, Metric::CosineNormalized), 2);
    }

    #[test]
    fn final_pruning_recomputes_distances_instead_of_ranking_the_truncated_keys() {
        // Point 0 sees points 1 and 2 in opposite directions. Both squared
        // distances truncate to 1 in bfloat16, but point 2 is strictly closer.
        let values = [0.0_f32, -1.001, 1.0];
        let data = rowmajor::Ref::try_from_data(&values[..], values.len(), 1).unwrap();
        let rows = Rows::new(data, Metric::L2);
        for (final_prune, expected) in [(false, 1), (true, 2)] {
            let config = Config::builder(nz(1))
                .hash_prune(HashPruneConfig {
                    num_hash_planes: 8,
                    l_max: 2,
                    final_prune,
                })
                .build()
                .unwrap();

            let graph = build_graph(&rows, &config).unwrap();

            assert_eq!(&*graph[0], &[expected], "final_prune={final_prune}");
        }
    }

    #[test]
    fn an_empty_fanout_is_rejected() {
        // An empty fanout list has no first level.
        let actual = partition_policy().fanout(vec![]).build();

        assert_eq!(actual, Err(ConfigError::EmptyFanout));
    }

    #[test]
    fn a_leader_cap_below_two_is_rejected() {
        // A split needs two leaders.
        let actual = partition_policy().max_leaders(nz(1)).build();

        assert_eq!(actual, Err(ConfigError::MaxLeaders(1)));
    }

    #[test]
    fn a_max_depth_below_the_fanout_levels_is_rejected() {
        // Two fanout levels cannot fit within one split level.
        let actual = partition_policy()
            .fanout(vec![nz(10), nz(3)])
            .max_depth(nz(1))
            .build();

        assert_eq!(
            actual,
            Err(ConfigError::MaxDepth {
                max_depth: 1,
                fanout_levels: 2
            })
        );
    }

    #[test]
    fn a_builder_from_a_graph_copies_its_prune_policy() {
        // Values that differ from the PiPNN defaults, so a default would fail.
        let degree = 7;
        let alpha = 1.5;
        let max_occlusion_size = 300;
        let l_build = 64;
        let graph = config::Builder::new_with(
            degree,
            config::MaxDegree::same(),
            l_build,
            Metric::L2.into(),
            |b| {
                b.alpha(alpha).max_occlusion_size(max_occlusion_size);
            },
        )
        .build()
        .unwrap();

        let config = Builder::from_graph(&graph).build().unwrap();

        assert_eq!(config.degree(), nz(degree));
        assert_eq!(config.alpha(), alpha);
        assert_eq!(
            config.max_occlusion_size(),
            NonZeroU16::new(max_occlusion_size as u16).unwrap()
        );
    }

    #[test]
    fn an_empty_dataset_axis_is_rejected_before_building() {
        // Each shape has one empty axis; validation must reject it before a kernel runs.
        let config = partition_policy().build().unwrap();

        for (rows, columns, expected) in [
            (0, 2, DatasetError::NoPoints),
            (2, 0, DatasetError::NoDimensions),
        ] {
            let data = rowmajor::Ref::try_from_data(&[] as &[f32], rows, columns).unwrap();
            let rows = Rows::new(data, Metric::L2);

            let error = build_graph(&rows, &config).unwrap_err();

            assert_eq!(
                error.downcast_ref::<DatasetError>(),
                Some(&expected),
                "{error}"
            );
        }
    }

    #[test]
    fn every_point_finds_its_exact_top_10_for_each_metric() {
        // Raw SIFT rows serve L2 and cosine. Normalized cosine and inner product
        // need unit vectors, so they use the normalized file.
        for (metric, file) in [
            (Metric::L2, SIFT),
            (Metric::Cosine, SIFT),
            (Metric::CosineNormalized, SIFT_NORMALIZED),
            (Metric::InnerProduct, SIFT_NORMALIZED),
        ] {
            let data = load_sift(file);

            assert_build_finds_exact_top_10(
                data.as_view(),
                data.as_view(),
                metric,
                &format!("{metric:?}"),
            );
        }
    }

    #[test]
    fn every_point_finds_its_exact_top_10_for_each_vector_type() {
        // The f32 rows run in the metric test. These bounds make f16 and u8
        // conversion exact, so every build must find the same distances against
        // the original f32 rows.
        let data = load_sift(SIFT);
        assert!(
            data.as_slice()
                .iter()
                .all(|&value| value.fract() == 0.0 && (0.0..=255.0).contains(&value)),
            "raw SIFT values must be integers in 0..=255 for exact f16 and u8 conversion"
        );
        let half = data.map(|&value| f16::from_f32(value));
        let unsigned = data.map(|&value| value as u8);
        // i8 uses every value minus 128; a shift keeps every L2 distance.
        let shift = 128.0;
        let shifted = data.map(|&value| value - shift);
        let signed = shifted.map(|&value| value as i8);
        let metric = Metric::L2;

        assert_build_finds_exact_top_10(half.as_view(), data.as_view(), metric, "f16");
        assert_build_finds_exact_top_10(unsigned.as_view(), data.as_view(), metric, "u8");
        assert_build_finds_exact_top_10(signed.as_view(), shifted.as_view(), metric, "i8");
    }
}
