/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use diskann_utils::views::rowmajor::{self, Matrix, MatrixMut};
use diskann_vector::{PureDistanceFunction, distance::SquaredL2};
use rand::{Rng, distr::Open01};

use super::{INITIAL_CLUSTER_MASS, MAX_SQUARED_NORM, checked_squared_norm};

// Measured in mini-batch updates.
pub(super) const REVIVAL_CHECK_INTERVAL: usize = 5;
pub(super) const REVIVAL_DISABLED_MAX_DIMENSION: usize = 2;
const REVIVAL_MASS_FRACTION: f64 = 0.1;
const SPLIT_PERTURBATION: f32 = 1e-4;

pub(super) fn revive_underused_clusters<'a>(
    mut centers: rowmajor::Mut<'_, f32>,
    masses: &mut [f64],
    batch: impl Iterator<Item = (&'a [f32], f32)> + Clone,
    rng: &mut (impl Rng + ?Sized),
) -> usize {
    let threshold = REVIVAL_MASS_FRACTION * masses.iter().sum::<f64>() / masses.len() as f64;
    let underused: Vec<_> = masses
        .iter()
        .enumerate()
        .filter_map(|(i, &m)| (m < threshold).then_some(i))
        .collect();
    if underused.is_empty() {
        return 0;
    }
    // Gumbel top-k samples donors in proportion to mass, without replacement.
    let mut donors: Vec<_> = masses
        .iter()
        .enumerate()
        .filter(|&(_, &m)| m >= threshold && m > 0.0)
        .map(|(i, &m)| {
            let uniform: f64 = rng.sample(Open01);
            (m.ln() - (-uniform.ln()).ln(), i)
        })
        .collect();
    donors.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut candidates = vec![0.0; centers.ncols() * 2];
    let (source_candidate, target_candidate) = candidates.split_at_mut(centers.ncols());
    let mut revived = 0;
    for (target, (_, source)) in underused.into_iter().zip(donors) {
        for (coordinate, &value) in centers.row(source).iter().enumerate() {
            let delta = if coordinate.is_multiple_of(2) {
                SPLIT_PERTURBATION
            } else {
                -SPLIT_PERTURBATION
            };
            source_candidate[coordinate] = value * (1.0 - delta);
            target_candidate[coordinate] = value * (1.0 + delta);
        }
        if bound_split(source_candidate, target_candidate) {
            centers.row_mut(source).copy_from_slice(source_candidate);
            centers.row_mut(target).copy_from_slice(target_candidate);
            let half_mass = masses[source] * 0.5;
            masses[source] = half_mass;
            masses[target] = half_mass;
        } else if let Some(row) = select_reseed(centers.as_view(), batch.clone()) {
            centers.row_mut(target).copy_from_slice(row);
            masses[target] = INITIAL_CLUSTER_MASS;
        } else {
            continue;
        }
        revived += 1;
    }
    revived
}

fn bound_split(first: &mut [f32], second: &mut [f32]) -> bool {
    let fits = |center: &[f32]| checked_squared_norm(center).is_ok();
    if !fits(first) || !fits(second) {
        // Move both sides inward together to preserve the direction of the split.
        let squared_norm =
            |center: &[f32]| center.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
        let max_norm = squared_norm(first).max(squared_norm(second));
        let scale = (f64::from(MAX_SQUARED_NORM) / max_norm).sqrt().min(1.0)
            * f64::from(1.0_f32.next_down());
        for value in first.iter_mut().chain(second.iter_mut()) {
            *value = (f64::from(*value) * scale) as f32;
        }
        if !fits(first) || !fits(second) {
            return false;
        }
    }
    let separation: f32 = SquaredL2::evaluate(&*first, &*second);
    separation > 0.0
}

fn select_reseed<'a>(
    centers: rowmajor::Ref<'_, f32>,
    batch: impl Iterator<Item = (&'a [f32], f32)>,
) -> Option<&'a [f32]> {
    let mut best_row = None;
    let mut best_residual = 0.0_f32;
    for (row, norm) in batch {
        // The assignment kernel can round away residuals at the scale of the row norm.
        let threshold = best_residual.max(f32::EPSILON * norm);
        let residual = centers.rows().try_fold(f32::INFINITY, |nearest, center| {
            let distance: f32 = SquaredL2::evaluate(row, center);
            (distance > threshold).then_some(nearest.min(distance))
        });
        if let Some(residual) = residual {
            best_row = Some(row);
            best_residual = residual;
        }
    }
    best_row
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{SeedableRng, rngs::StdRng};

    fn assert_near(got: f64, expected: f64, tolerance: f64) {
        assert!(
            (got - expected).abs() <= tolerance,
            "expected {expected}, got {got}, tolerance {tolerance}"
        );
    }

    #[test]
    fn revival_uses_distinct_donors_and_conserves_active_mass() {
        let mut centers = rowmajor::Owned::from_fn(5, 3, |rc| (10 * rc.row + rc.col + 1) as f32);
        let original = centers.clone();
        let mut masses = vec![8.0, 4.0, 0.0, 0.0, 0.0];
        assert_eq!(
            revive_underused_clusters(
                centers.as_view_mut(),
                &mut masses,
                std::iter::empty(),
                &mut StdRng::seed_from_u64(11)
            ),
            2
        );
        assert_eq!(&masses[..2], &[4.0, 2.0]);
        assert_eq!(masses.iter().sum::<f64>(), 12.0);
        assert_eq!(masses[4], 0.0);
        assert_eq!(centers.row(4), original.row(4));
        assert!((masses[2] == 4.0 && masses[3] == 2.0) || (masses[2] == 2.0 && masses[3] == 4.0));
        for (target, &mass) in masses.iter().enumerate().take(4).skip(2) {
            let source = if mass == 4.0 { 0 } else { 1 };
            for coordinate in 0..3 {
                assert_near(
                    f64::from(centers.row(source)[coordinate])
                        + f64::from(centers.row(target)[coordinate]),
                    2.0 * f64::from(original.row(source)[coordinate]),
                    4e-6,
                );
            }
        }
    }
    #[test]
    fn revival_skips_zero_centers_when_all_samples_are_represented() {
        let mut centers = rowmajor::Owned::from_element(2, 3, 0.0);
        let mut masses = vec![2.0, 0.0];
        let row = [0.0; 3];
        assert_eq!(
            revive_underused_clusters(
                centers.as_view_mut(),
                &mut masses,
                std::iter::once((row.as_slice(), 0.0)),
                &mut StdRng::seed_from_u64(1)
            ),
            0
        );
        assert_eq!(masses, [2.0, 0.0]);
        assert_eq!(centers.as_slice(), &[0.0; 6]);
    }
}
