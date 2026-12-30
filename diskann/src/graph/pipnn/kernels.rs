/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! The graph passes global point IDs to one set of operations per build.
//! The floating-point implementation selects the metric and CPU once.
//! Each split shares its leader coordinates across the assignment stripes.

use std::marker::PhantomData;

use crate::{ANNResult, graph::AdjacencyList};
use diskann_utils::{
    object_pool::{AsPooled, ObjectPool},
    views::rowmajor::{self, Matrix, MatrixMut},
};
use diskann_vector::distance::Metric;
use diskann_wide::arch::{self, Target};
use rayon::prelude::*;

use super::{
    Cosine, CosineNormalized, Dataset, InnerProduct, L2, PruneConfig, finalization,
    leaf_kernel::{LeafKernelWorkspace, select_leaf_neighbors},
    leaf_metric::LeafMetric,
    partition_kernel::{PartitionKernelWorkspace, assign_leaders},
    partition_metric::PartitionMetric,
    simd::Simd,
    topk::Candidate,
};

/// A leaf ranker owns the scratch for one Rayon job. Keep the same
/// distance buffer on that worker until it finishes the job.
pub(super) type LeafRanker<'a> =
    dyn FnMut(&[u32], rowmajor::Mut<'_, Candidate>) -> ANNResult<()> + 'a;

/// Both rankings fill every output slot. Unrankable points leave empty slots.
/// A leader position refers to the sampled order. A neighbor position refers
/// to the order of point IDs in the leaf.
pub(super) trait Kernels: Sync {
    fn assign_leaders(
        &self,
        ids: &[u32],
        leaders: &[u32],
        output: rowmajor::Mut<'_, u32>,
    ) -> ANNResult<()>;

    fn leaf_ranker(&self) -> Box<LeafRanker<'_>>;

    /// Consume the ranking workspaces so their allocations need not overlap
    /// the candidate distance matrices used by final pruning.
    fn prune(
        self: Box<Self>,
        candidates: Vec<AdjacencyList<u32>>,
        config: &PruneConfig,
    ) -> ANNResult<Vec<AdjacencyList<u32>>>;
}

/// Number of points in one assignment stripe. Short stripes repeat the fixed
/// cost of a kernel call, and tall stripes overflow the last-level cache once
/// every worker holds one. The height does not follow the detected cache size,
/// because a virtual machine reports a last-level cache that other tenants
/// share.
#[cfg(not(test))]
pub(super) const ASSIGNMENT_STRIPE_POINTS: usize = 256;
/// Unit tests use short stripes, so a few points fill several stripes and a tail.
#[cfg(test)]
pub(super) const ASSIGNMENT_STRIPE_POINTS: usize = 8;

/// A stripe owns its output rows. Their order determines the seed-dependent
/// sampling order in the next split, independent of the number of workers.
pub(super) fn assign_stripes(
    ids: &[u32],
    mut output: rowmajor::Mut<'_, u32>,
    assign: impl Fn(&[u32], rowmajor::Mut<'_, u32>) -> ANNResult<()> + Sync,
) -> ANNResult<()> {
    super::check_output_rows(ids.len(), output.nrows())?;
    output
        .par_window_iter_mut(ASSIGNMENT_STRIPE_POINTS)
        .zip(ids.par_chunks(ASSIGNMENT_STRIPE_POINTS))
        .try_for_each(|(rows, ids)| assign(ids, rows))
}

// Each job holds an exclusive lease, not the pool lock, while it ranks points.
// Stripes and leaves can reuse the same coordinate storage. Neither reads
// coordinates from a previous lease.
#[derive(Default)]
struct Scratch {
    points: rowmajor::Resizable<f32>,
    partition: PartitionKernelWorkspace,
    leaf: LeafKernelWorkspace,
}

impl AsPooled<()> for Scratch {
    fn create(_: ()) -> Self {
        Self::default()
    }

    fn modify(&mut self, _: ()) {
        // Each kernel overwrites its active rows before ranking.
    }
}

/// The view covers only the requested IDs. A failed gather returns no view.
fn gather_rows<'a>(
    data: &dyn Dataset,
    ids: &[u32],
    points: &'a mut rowmajor::Resizable<f32>,
) -> ANNResult<rowmajor::Ref<'a, f32>> {
    points.resize(ids.len(), data.dimensions())?;
    data.gather(ids, points.as_view_mut())?;
    Ok(points.as_view())
}

pub(super) fn select(data: &dyn Dataset) -> Box<dyn Kernels + '_> {
    arch::dispatch_no_features(Select(data))
}

struct Select<'a>(&'a dyn Dataset);

impl<'a, A: Simd> Target<A, Box<dyn Kernels + 'a>> for Select<'a> {
    fn run(self, arch: A) -> Box<dyn Kernels + 'a> {
        fn boxed<A: Simd, M: LeafMetric + PartitionMetric>(
            arch: A,
            data: &dyn Dataset,
        ) -> Box<dyn Kernels + '_> {
            Box::new(Float::<A, M> {
                data,
                arch,
                metric: PhantomData,
                scratch: ObjectPool::with_capacity(None),
            })
        }
        match self.0.metric() {
            Metric::L2 => boxed::<A, L2>(arch, self.0),
            Metric::Cosine => boxed::<A, Cosine>(arch, self.0),
            Metric::CosineNormalized => boxed::<A, CosineNormalized>(arch, self.0),
            Metric::InnerProduct => boxed::<A, InnerProduct>(arch, self.0),
        }
    }
}

struct Float<'a, A, M> {
    data: &'a dyn Dataset,
    arch: A,
    metric: PhantomData<M>,
    scratch: ObjectPool<Scratch>,
}

impl<A: Simd, M: LeafMetric + PartitionMetric> Kernels for Float<'_, A, M> {
    fn assign_leaders(
        &self,
        ids: &[u32],
        leader_ids: &[u32],
        output: rowmajor::Mut<'_, u32>,
    ) -> ANNResult<()> {
        let mut values = rowmajor::Resizable::new();
        let leaders = M::create_leaders(gather_rows(self.data, leader_ids, &mut values)?);
        assign_stripes(ids, output, |stripe, output| {
            let mut scratch = self.scratch.get_ref(());
            let Scratch {
                points, partition, ..
            } = &mut *scratch;
            let points = gather_rows(self.data, stripe, points)?;
            assign_leaders::<A, M>(self.arch, points, &leaders, output, partition)
        })
    }

    fn leaf_ranker(&self) -> Box<LeafRanker<'_>> {
        let mut scratch = self.scratch.get_ref(());
        Box::new(move |ids, output| {
            let Scratch { points, leaf, .. } = &mut *scratch;
            let points = gather_rows(self.data, ids, points)?;
            select_leaf_neighbors::<A, M>(self.arch, points, output, leaf)
        })
    }

    fn prune(
        self: Box<Self>,
        candidates: Vec<AdjacencyList<u32>>,
        config: &PruneConfig,
    ) -> ANNResult<Vec<AdjacencyList<u32>>> {
        let data = self.data;
        drop(self);
        finalization::prune_with(candidates, config, || data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::pipnn::Rows;

    #[test]
    fn reused_stripe_buffers_do_not_carry_points() {
        let x = [100.0_f32, 0.0, 8.0, 10.0, 2.0];
        let rows = Rows::new(rowmajor::Ref::column_vector(&x), Metric::L2);
        let kernels = select(&rows);
        // The leaders are at 0, 10 and 100. The first stripe starts at 2 and 8.
        // In the shorter stripe the points at 100 and 10 must replace those rows.
        let leaders = [1, 3, 0];
        let mut first = rowmajor::Owned::from_element(5, 2, 0);
        let mut second = rowmajor::Owned::from_element(2, 2, 0);

        kernels
            .assign_leaders(&[4, 2, 0, 3, 1], &leaders, first.as_view_mut())
            .unwrap();
        kernels
            .assign_leaders(&[0, 3], &leaders, second.as_view_mut())
            .unwrap();

        assert_eq!(second.row(0), [2, 1]);
        assert_eq!(second.row(1), [1, 0]);
    }

    #[test]
    fn a_short_assignment_matrix_cannot_drop_the_last_point() {
        let mut output = rowmajor::Owned::from_element(1, 1, 0);
        let error = assign_stripes(&[5, 6], output.as_view_mut(), |_, _| {
            unreachable!("shape validation must precede stripe assignment")
        })
        .unwrap_err();
        assert!(error.to_string().contains("1 for 2 points"), "{error}");
    }

    #[rstest::rstest]
    #[case::l2(Metric::L2, 3)]
    #[case::inner_product(Metric::InnerProduct, 2)]
    #[case::cosine(Metric::Cosine, 1)]
    #[case::normalized_cosine(Metric::CosineNormalized, 2)]
    fn selected_kernels_rank_with_their_metric(#[case] metric: Metric, #[case] nearest: u32) {
        // From point 0, point 3 is closest, point 2 has the largest dot, and
        // point 1 has the smallest angle. Non-unit rows distinguish the
        // normalized cosine shortcut from ordinary cosine in this dispatch test.
        let x = [[1.0_f32, 0.0], [1.2, 0.3], [5.0, 2.0], [0.95, 0.3]];
        let points = rowmajor::Ref::try_from_data(x.as_flattened(), x.len(), 2).unwrap();
        let rows = Rows::new(points, metric);
        let kernels = select(&rows);
        let mut neighbors = rowmajor::Owned::from_element(x.len(), 1, Candidate::EMPTY);
        let mut assignments = rowmajor::Owned::from_element(1, 1, 0);

        let mut rank = kernels.leaf_ranker();
        rank(&[0, 1, 2, 3], neighbors.as_view_mut()).unwrap();
        kernels
            .assign_leaders(&[0], &[1, 2, 3], assignments.as_view_mut())
            .unwrap();

        assert_eq!(neighbors.row(0)[0].local_idx, nearest);
        assert_eq!(assignments.row(0), [nearest - 1]);
    }
}
