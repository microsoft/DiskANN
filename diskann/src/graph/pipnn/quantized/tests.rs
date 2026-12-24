/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use diskann_quantization::minmax::{DataMutRef, DataRef, MinMaxCompensation};
use diskann_utils::views::rowmajor::{self, Matrix, MatrixMut};
use diskann_vector::distance::Metric;
use diskann_wide::arch::Scalar;
use rstest::rstest;

use super::*;
use crate::graph::{
    internal::SortedNeighbors,
    pipnn::{
        Config, Rows, build_graph,
        finalization::Distances,
        test_support::nz,
        topk::{Candidate, UNASSIGNED},
    },
};

// The raw product alone cannot recover a point. Rows repeat their codes but
// have different offsets and scales. Small integers make every L2 score exact.
const DIM: usize = 5;
fn records(n: usize) -> rowmajor::Owned<u8> {
    let len = DataRef::<4>::canonical_bytes(DIM);
    let mut rows = rowmajor::Owned::from_element(n, len + 3, 0xff);
    for (i, bytes) in rows.rows_mut().enumerate() {
        let mut row = DataMutRef::<4>::from_canonical_front_mut(&mut bytes[..len], DIM).unwrap();
        let a = (i % 3 + 1) as f32;
        let b = (i % 7) as f32 - 4.;
        let mut n = 0.;
        let mut norm_squared = 0.;
        for j in 0..DIM {
            let code = (i + j * 7) % 11;
            row.vector_mut().set(j, code as i64).unwrap();
            n += a * code as f32;
            norm_squared += (a * code as f32 + b).powi(2);
        }
        row.set_meta(MinMaxCompensation {
            dim: DIM as u32,
            a,
            b,
            n,
            norm_squared,
        });
    }
    rows
}

fn distance(x: u32, y: u32) -> f32 {
    let coordinate = |id: u32, j| {
        let i = id as usize;
        (((i + 7 * j) % 11) * (i % 3 + 1) + i % 7) as f32 - 4.
    };
    (0..DIM)
        .map(|j| (coordinate(x, j) - coordinate(y, j)).powi(2))
        .sum()
}

fn nearest(source: u32, ids: &[u32], exclude: Option<usize>) -> Vec<Candidate> {
    let mut values: Vec<_> = ids
        .iter()
        .enumerate()
        .filter(|(i, _)| Some(*i) != exclude)
        .map(|(pos, &id)| Candidate::new(pos as u32, distance(source, id)))
        .collect();
    // A stable sort retains the earlier input position for every tie.
    values.sort_by(|l, r| l.distance.total_cmp(&r.distance));
    values
}

#[test]
fn a_short_output_cannot_silently_exclude_a_point() {
    let data = records(3);
    let rows = &QuantizedRows::from_minmax::<4>(data.as_view(), Metric::L2).unwrap();
    let kernels = rows.kernels();
    let mut assignments = rowmajor::Owned::from_element(1, 1, UNASSIGNED);
    let mut neighbors = rowmajor::Owned::from_element(1, 2, Candidate::EMPTY);
    assert!(
        kernels
            .assign_leaders(&[1, 0], &[2], assignments.as_view_mut())
            .is_err()
    );
    let mut rank = kernels.leaf_ranker();
    assert!(rank(&[1, 0], neighbors.as_view_mut()).is_err());
}

#[test]
fn leader_columns_follow_sample_order_across_stripes() {
    let data = records(250);
    let rows = &QuantizedRows::from_minmax::<4>(data.as_view(), Metric::L2).unwrap();
    let kernels = rows.kernels();
    // 231 is the period of the complete record. IDs 237 and 6 tie, and a
    // closer leader later in the list can displace both by one rank.
    let leaders = [237, 6, 2, 11, 21, 13, 119, 14, 201, 3, 8, 40, 33];
    let points: Vec<u32> = (0..73).rev().collect();
    for fanout in [1, 3, 10, 11] {
        let mut ids = rowmajor::Owned::from_element(points.len(), fanout, UNASSIGNED);
        kernels
            .assign_leaders(&points, &leaders, ids.as_view_mut())
            .unwrap();
        for (&source, row) in points.iter().zip(ids.rows()) {
            let expected = nearest(source, &leaders, None);
            assert!(
                row.iter()
                    .copied()
                    .eq(expected.iter().take(fanout).map(|n| n.local_idx)),
                "source={source}, fanout={fanout}"
            );
        }
    }
}

#[rstest]
#[case::single(1)]
#[case::two(2)]
#[case::three(3)]
#[case::dynamic(7)]
fn symmetric_selection_uses_leaf_positions_and_clears_tails(#[case] k: usize) {
    let data = records(515);
    let rows = &QuantizedRows::from_minmax::<4>(data.as_view(), Metric::L2).unwrap();
    let kernels = rows.kernels();

    let mut rank = kernels.leaf_ranker();
    // Cross the strip, SIMD and four-panel boundaries. The descending
    // mapping prevents a global ID from passing as a local position.
    for n in [65, 6, 17, 5, 3, 2, 7, 16, 63, 64, 13] {
        let ids: Vec<_> = (0..n as u32).map(|i| 504 - i * 7).collect();
        let mut actual = rowmajor::Owned::from_element(n, k, Candidate::new(9, -1.));
        rank(&ids, actual.as_view_mut()).unwrap();
        for (i, row) in actual.rows().enumerate() {
            let mut expected = nearest(ids[i], &ids, Some(i));
            expected.resize(k, Candidate::EMPTY);
            assert_eq!(row, expected, "n={n}, k={k}, position={i}");
        }
    }
}

#[test]
fn candidate_matrix_and_large_list_lookup_use_sorted_positions() {
    let data = records(515);
    let rows = QuantizedRows::from_minmax::<4>(data.as_view(), Metric::L2).unwrap();
    let Scoring::MinMax(scoring) = &rows.scoring else {
        unreachable!()
    };
    let mut work = pruning::Pruner::new(
        Scalar::new(),
        rows.codes,
        scoring,
        PruneKind::TriangleInequality,
    );
    let ids: Vec<_> = (0..514).rev().collect();
    let mut ranked = Vec::new();
    work.source_distances(514, &ids, &mut ranked).unwrap();
    // The partial last panel must not publish padding as source candidates.
    assert_eq!(ranked.len(), ids.len());
    for (&id, neighbor) in ids.iter().zip(&ranked) {
        assert_eq!(*neighbor.id(), id);
        assert_eq!(*neighbor.distance(), distance(514, id));
    }
    // Reuse one workspace across the matrix cutoff and strip boundaries.
    // An upper-triangle read could return scores left by a larger matrix.
    for limit in [513, 512, 97, 48, 25, 24, 23, 1] {
        let sorted = SortedNeighbors::new(&mut ranked, limit);
        let pair = work.pairs(sorted).unwrap();
        for i in 0..limit {
            for j in [0, i, (i * 5 + 3) % limit] {
                let expected = distance(*sorted[i].id(), *sorted[j].id());
                assert_eq!(pair(i, j), expected, "limit={limit}, pair=({i}, {j})");
                assert_eq!(pair(j, i), expected, "limit={limit}, pair=({j}, {i})");
            }
        }
    }
}

#[test]
fn borrowed_minmax_preserves_scalar_neighbors_and_row_ids() {
    let data = records(31);
    let rows = QuantizedRows::from_minmax::<4>(data.as_view(), Metric::L2).unwrap();
    let vectors = rowmajor::Owned::from_fn(31, DIM, |index| {
        let i = index.row;
        (((i + 7 * index.col) % 11) * (i % 3 + 1) + i % 7) as f32 - 4.
    });
    let source = Rows::new(vectors.as_view(), Metric::L2);
    let config = Config::builder(nz(3))
        .leaf_k(nz(6))
        .seed(42)
        .build()
        .unwrap();
    rows.validate_source(&source).unwrap();
    assert_eq!(
        build_graph(&rows, &config).unwrap(),
        build_graph(&source, &config).unwrap()
    );
}

#[rstest]
#[case::row_count(2, DIM, Metric::L2)]
#[case::input_dimension(3, DIM + 1, Metric::L2)]
#[case::metric(3, DIM, Metric::InnerProduct)]
fn mismatched_source_is_rejected(#[case] count: usize, #[case] dim: usize, #[case] metric: Metric) {
    let data = records(3);
    let rows = QuantizedRows::from_minmax::<4>(data.as_view(), Metric::L2).unwrap();
    let values = rowmajor::Owned::from_element(count, dim, 0.0f32);
    assert!(
        rows.validate_source(&Rows::new(values.as_view(), metric))
            .is_err()
    );
}
