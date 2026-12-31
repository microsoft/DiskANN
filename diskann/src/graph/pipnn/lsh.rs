/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Locality-sensitive hashing of edge directions.
//!
//! A sketch holds a point's projections on random hyperplanes. The signs of
//! the differences between two sketches give the direction hash of their edge.
//! Overlapping leaves reuse a table of half-precision projections. A tie in
//! this table needs the original vectors, which the leaf job already has.

use crate::ANNResult;
use diskann_utils::views::rowmajor::{self, Matrix, MatrixMut};
use diskann_wide::{SIMDPartialEq, SIMDPartialOrd, SIMDVector};
use half::{f16, slice::HalfFloatSliceExt};
use rand::{Rng, SeedableRng, rngs::StdRng};
use rand_distr::StandardNormal;
use rayon::prelude::*;

use super::{dataset::inner::Dataset, simd::Simd};

/// A direction hash has one bit per plane.
pub(super) const MAX_PLANES: usize = u16::BITS as usize;
pub(super) type Sketch = [f32; MAX_PLANES];

/// Gather a small batch at a time, not a second copy of the dataset as f32.
const BATCH_SIZE: usize = 256;

#[derive(Debug)]
pub(super) struct Sketches {
    planes: rowmajor::Owned<f32>,
    projections: rowmajor::Owned<f16>,
    active: u16,
}

impl Sketches {
    pub(super) fn new(data: &dyn Dataset, count: usize, seed: u64) -> ANNResult<Self> {
        let mut rng = StdRng::seed_from_u64(seed);
        // Draw one plane at a time. Adding a plane does not change earlier ones.
        let planes = rowmajor::Owned::try_from_fn(count, data.dimensions(), |_| {
            rng.sample::<f32, _>(StandardNormal)
        })?;
        let mut projections = rowmajor::Owned::try_from_element(data.nrows(), count, f16::ZERO)?;
        projections
            .par_window_iter_mut(BATCH_SIZE)
            .enumerate()
            .try_for_each_init(
                || (rowmajor::Resizable::new(), Vec::new()),
                |(points, ids), (batch, mut output)| {
                    let first = batch * BATCH_SIZE;
                    ids.clear();
                    ids.extend((first..first + output.nrows()).map(|i| i as u32));
                    points.resize(output.nrows(), data.dimensions())?;
                    data.gather(ids, points.as_view_mut())?;
                    for (row, point) in output.rows_mut().zip(points.as_view().rows()) {
                        for (value, plane) in row.iter_mut().zip(planes.rows()) {
                            *value = f16::from_f32(projection(point, plane));
                        }
                    }
                    Ok::<_, crate::ANNError>(())
                },
            )?;
        Ok(Self {
            planes,
            projections,
            active: u16::MAX >> (MAX_PLANES - count),
        })
    }

    /// Expand each sketch once per leaf. Only active lanes contribute bits.
    pub(super) fn gather(&self, ids: &[u32], output: &mut Vec<Sketch>) {
        output.resize(ids.len(), [0.0; MAX_PLANES]);
        for (&id, sketch) in ids.iter().zip(output) {
            let values = self.projections.row(id as usize);
            values.convert_to_f32_slice(&mut sketch[..values.len()]);
        }
    }

    /// Distinct f16 bins preserve the order of the two f32 projections. Equal
    /// bins can hide a difference, even when both values rounded to infinity
    /// or zero. Recompute only these bits, in the original summation order.
    #[inline]
    pub(super) fn relative_hash<A: Simd>(
        &self,
        arch: A,
        points: rowmajor::Ref<'_, f32>,
        sketches: &[Sketch],
        from: usize,
        to: usize,
    ) -> u16 {
        let source = A::Vector::from_array(arch, sketches[from]);
        let target = A::Vector::from_array(arch, sketches[to]);
        let mut bits = A::active_lanes(target.gt_simd(source)) as u16 & self.active;
        let mut ties = A::active_lanes(target.eq_simd(source)) as u16 & self.active;
        // An unordered comparison sets neither mask. A true zero difference
        // sets the bit in both directions, including signed zero.
        while ties != 0 {
            let index = ties.trailing_zeros() as usize;
            ties &= ties - 1;
            let plane = self.planes.row(index);
            let delta = projection(points.row(to), plane) - projection(points.row(from), plane);
            bits |= u16::from(delta >= 0.0) << index;
        }
        bits
    }
}

#[inline]
fn projection(point: &[f32], plane: &[f32]) -> f32 {
    point.iter().zip(plane).map(|(x, h)| x * h).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::pipnn::{
        Dataset as _, Rows,
        simd::Simd,
        test_support::{ArchCheck, for_each_arch},
    };
    use diskann_vector::distance::Metric;

    #[test]
    fn sketches_follow_the_seeded_planes_across_batch_boundaries() {
        // Read the tail and the first two batches out of order. Repeat a
        // point to check that a leaf can reuse the sketch of another leaf.
        let rows = 2 * BATCH_SIZE + 1;
        let ids = [(rows - 1) as u32, 0, BATCH_SIZE as u32, 1, 0];
        let mut output = Vec::new();
        for (dimensions, count) in [(1, 1), (7, 8), (8, 9), (9, 7), (15, 15), (16, 16), (17, 12)] {
            let points = rowmajor::Owned::from_fn(rows, dimensions, |index| {
                (index.row + index.col) as f32 / rows as f32
            });
            let data = Rows::new(points.as_view(), Metric::L2);
            let seed = 7;
            let mut rng = StdRng::seed_from_u64(seed);
            let planes: Vec<f32> = (0..dimensions * count)
                .map(|_| rng.sample(StandardNormal))
                .collect();
            let sketches = Sketches::new(data.backend().dataset(), count, seed).unwrap();

            sketches.gather(&ids, &mut output);

            assert_eq!(output.len(), ids.len());
            for (&id, sketch) in ids.iter().zip(&output) {
                let point = points.row(id as usize);
                let expected: Vec<_> = planes
                    .chunks_exact(dimensions)
                    .map(|plane| {
                        let dot = point.iter().zip(plane).map(|(x, h)| x * h).sum::<f32>();
                        f16::from_f32(dot).to_f32()
                    })
                    .collect();
                assert_eq!(
                    &sketch[..count],
                    expected,
                    "id={id}, dims={dimensions}, planes={count}"
                );
            }
        }
    }

    #[test]
    fn equal_half_precision_bins_use_the_original_direction() {
        struct Check;
        impl ArchCheck for Check {
            fn check<A: Simd>(&self, arch: A) {
                // A single weight of one makes both projections equal to the
                // inputs. The first three cases collapse distinct values to
                // one finite value, infinity, and zero respectively.
                for data in [
                    [1.0001, 1.0],
                    [1.0e6, 2.0e6],
                    [1.0e-10, -1.0e-10],
                    [-0.0, 0.0],
                    [2.0, 2.0],
                    [f32::NAN, 1.0],
                    [1.0, -f32::NAN],
                    [f32::INFINITY, f32::INFINITY],
                    [f32::NEG_INFINITY, f32::NEG_INFINITY],
                ] {
                    let points = rowmajor::Ref::try_from_data(&data[..], 2, 1).unwrap();
                    let sketches = Sketches {
                        planes: rowmajor::Owned::from_element(1, 1, 1.0),
                        projections: rowmajor::Owned::from_fn(2, 1, |index| {
                            f16::from_f32(data[index.row])
                        }),
                        active: 1,
                    };
                    // Stale inactive lanes must not contribute direction bits.
                    let mut local = vec![[0.0; MAX_PLANES], [1.0; MAX_PLANES]];
                    sketches.gather(&[0, 1], &mut local);

                    let forward = sketches.relative_hash(arch, points, &local, 0, 1);
                    let reverse = sketches.relative_hash(arch, points, &local, 1, 0);

                    assert_eq!(forward, u16::from(data[1] - data[0] >= 0.0), "{data:?}");
                    assert_eq!(reverse, u16::from(data[0] - data[1] >= 0.0), "{data:?}");
                }
            }
        }
        for_each_arch(&Check);
    }

    #[test]
    fn the_hash_includes_only_active_planes_on_every_architecture() {
        struct Check;
        impl ArchCheck for Check {
            fn check<A: Simd>(&self, arch: A) {
                // Odd planes point forward. Even planes point backward.
                let weights: Sketch = std::array::from_fn(|i| if i % 2 == 0 { -1.0 } else { 1.0 });
                // The first pair has distinct f16 projections. For the second
                // pair all lanes tie, so each bit needs its own plane again.
                for values in [[0.0_f32, 1.0], [1.0, 1.0001]] {
                    let points = rowmajor::Ref::try_from_data(&values[..], 2, 1).unwrap();
                    for count in 1..=MAX_PLANES {
                        let tables = Sketches {
                            planes: rowmajor::Owned::from_fn(count, 1, |index| weights[index.row]),
                            projections: rowmajor::Owned::from_fn(2, count, |index| {
                                f16::from_f32(values[index.row] * weights[index.col])
                            }),
                            active: u16::MAX >> (MAX_PLANES - count),
                        };
                        let mut local = Vec::new();
                        tables.gather(&[0, 1], &mut local);

                        let active = ((1u32 << count) - 1) as u16;
                        assert_eq!(
                            tables.relative_hash(arch, points, &local, 0, 1),
                            0xaaaa & active,
                            "points={values:?}, planes={count}"
                        );
                        assert_eq!(
                            tables.relative_hash(arch, points, &local, 1, 0),
                            0x5555 & active,
                            "points={values:?}, planes={count}"
                        );
                    }
                }
            }
        }
        for_each_arch(&Check);
    }
}
