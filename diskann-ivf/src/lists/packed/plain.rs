/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! List maintenance on plain rows, whose stored units are their coordinates.

use std::ops::Deref;

use diskann_linalg::Transpose;
use diskann_utils::views::rowmajor::{self, Matrix, MatrixMut};
use diskann_vector::{conversion::CastFromSlice, norm::FastL2NormSquared, Norm};
use half::f16;

use super::PackedLists;
use crate::{
    clustering::{Centers, KMeans},
    lists::{format::RowFormat, AssignList, Fit, ListError, Plain},
    ListId, PointId,
};

/// Either a borrowed value or an owned one. The owned value is boxed so that `T` may be
/// unsized, such as a slice.
pub enum MaybeOwned<'a, T: ?Sized> {
    Owned(Box<T>),
    Borrowed(&'a T),
}

impl<T: ?Sized> Deref for MaybeOwned<'_, T> {
    type Target = T;

    fn deref(&self) -> &T {
        match self {
            Self::Owned(owned) => owned,
            Self::Borrowed(borrowed) => borrowed,
        }
    }
}

/// A plain unit that the matrix product reads as `f32`.
pub trait AsF32: Copy {
    /// Borrow `units` if they are `f32`, and widen a copy otherwise.
    fn as_f32(units: &[Self]) -> MaybeOwned<'_, [f32]>;
}

impl AsF32 for f32 {
    fn as_f32(units: &[f32]) -> MaybeOwned<'_, [f32]> {
        MaybeOwned::Borrowed(units)
    }
}

impl AsF32 for f16 {
    fn as_f32(units: &[f16]) -> MaybeOwned<'_, [f32]> {
        let mut widened = vec![0.0; units.len()];
        widened.as_mut_slice().cast_from_slice(units);
        MaybeOwned::Owned(widened.into_boxed_slice())
    }
}

impl Fit for PackedLists<Plain<f32>> {
    fn fit_centers(&self, list: ListId, kmeans: &KMeans) -> Result<Centers, ListError> {
        let rows = self.lists.get(list)?.as_matrix()?;
        Ok(kmeans.fit(rows)?)
    }
}

impl Fit for PackedLists<Plain<f16>> {
    fn fit_centers(&self, list: ListId, kmeans: &KMeans) -> Result<Centers, ListError> {
        let rows = self.lists.get(list)?.as_matrix()?;
        let mut widened = rowmajor::Owned::try_from_element(rows.nrows(), rows.ncols(), 0.0)?;
        widened.as_mut_slice().cast_from_slice(rows.as_slice());
        Ok(kmeans.fit(widened.as_view())?)
    }
}

impl<T> AssignList for PackedLists<Plain<T>>
where
    T: AsF32,
    Plain<T>: RowFormat<Unit = T>,
{
    fn assign_list(&self, list: ListId, centers: &Centers) -> Result<Vec<Vec<PointId>>, ListError> {
        let list = self.lists.get(list)?;
        let rows = list.as_matrix()?;
        let centers = centers.as_matrix();

        if centers.ncols() != rows.ncols() {
            return Err(ListError::DimensionMismatch {
                expected: rows.ncols(),
                actual: centers.ncols(),
            });
        }

        // `|x - c|^2 = |x|^2 + |c|^2 - 2<x, c>`, and a member's own norm is the same for every
        // center, so `|c|^2 - 2<x, c>` ranks them. One product computes every `-2<x, c>`.
        let mut products = rowmajor::Owned::try_from_element(rows.nrows(), centers.nrows(), 0.0)?;

        diskann_linalg::sgemm(
            Transpose::None,
            Transpose::Ordinary,
            rows.nrows(),
            centers.nrows(),
            rows.ncols(),
            -2.0,
            &T::as_f32(rows.as_slice()),
            centers.as_slice(),
            None,
            products.as_mut_slice(),
        )
        .map_err(ListError::storage)?;

        let norms: Vec<f32> = centers
            .rows()
            .map(|center| FastL2NormSquared.evaluate(center))
            .collect();

        let mut groups = vec![Vec::new(); centers.nrows()];
        for (&id, row) in list.ids().iter().zip(products.rows()) {
            // Only a strictly lower score replaces the best, so the first of equal scores wins.
            let (nearest, _) = std::iter::zip(row, &norms).enumerate().fold(
                (0, f32::INFINITY),
                |best, (i, (product, norm))| {
                    let score = norm + product;
                    if score < best.1 {
                        (i, score)
                    } else {
                        best
                    }
                },
            );
            groups
                .get_mut(nearest)
                .ok_or(ListError::Inconsistent(id))?
                .push(id);
        }
        Ok(groups)
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use rand::{rngs::StdRng, Rng, SeedableRng};

    use super::*;
    use crate::lists::{PostingLists, RoutedInsert};

    const LIST: ListId = ListId::new(0);

    /// Small-integer coordinates make every score exact and ties common, so assignment must
    /// agree with direct squared distances, and the first of equally near centers must win.
    #[test]
    fn members_join_the_first_of_their_nearest_centers() -> Result<(), ListError> {
        let seed = 0x6a09_e667_f3bc_c908;
        let mut rng = StdRng::seed_from_u64(seed);
        let mut sample = |len: usize| -> Vec<f32> {
            (0..len)
                .map(|_| f32::from(rng.random_range(-3i8..=3)))
                .collect()
        };
        let ids: Vec<PointId> = (0..20).map(PointId::new).collect();
        let destinations = [LIST; 20];
        for dim in [1, 4] {
            let mut lists = PackedLists::new(Plain::<f32>::new(NonZeroUsize::new(dim).unwrap()));
            lists.create_list(LIST)?;
            let rows = sample(ids.len() * dim);
            let view = rowmajor::Ref::try_from_data(rows.as_slice(), ids.len(), dim).unwrap();
            lists.insert(&RoutedInsert::try_new(&ids, view, &destinations)?)?;

            for count in [1, 2, 5] {
                let ctx = format!("seed {seed:#x}, dim {dim}, {count} centers");
                let values = rowmajor::Owned::try_from_data(sample(count * dim).into(), count, dim);
                let centers = Centers::new(values.unwrap()).unwrap();
                let mut expected = vec![Vec::new(); count];
                for (&id, row) in ids.iter().zip(rows.chunks_exact(dim)) {
                    let distances: Vec<f32> = centers
                        .rows()
                        .map(|center| {
                            std::iter::zip(center, row)
                                .map(|(c, x)| (c - x).powi(2))
                                .sum()
                        })
                        .collect();
                    let min = distances.iter().copied().fold(f32::INFINITY, f32::min);
                    expected[distances.iter().position(|&d| d == min).unwrap()].push(id);
                }
                assert_eq!(lists.assign_list(LIST, &centers)?, expected, "{ctx}");
            }
        }
        Ok(())
    }

    #[test]
    fn assigning_f16_rows_preserves_center_precision() -> Result<(), ListError> {
        let mut lists = PackedLists::new(Plain::<f16>::new(NonZeroUsize::MIN));
        lists.create_list(LIST)?;
        let ids = [9, 2, 4].map(PointId::new);
        let rows = [2048.0, 2050.0, 2048.0].map(f16::from_f32);
        let destinations = [LIST; 3];
        let batch =
            RoutedInsert::try_new(&ids, rowmajor::Ref::column_vector(&rows), &destinations)?;
        lists.insert(&batch)?;

        // All three centers would round to 2048 in f16.
        let centers = Centers::new(rowmajor::Owned::column_vector(Box::new([
            2048.75, 2048.25, 2048.25,
        ])))
        .unwrap();
        assert_eq!(
            lists.assign_list(LIST, &centers)?,
            [vec![ids[1]], vec![ids[0], ids[2]], vec![]]
        );
        Ok(())
    }
}
