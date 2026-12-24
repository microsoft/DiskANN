/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! List maintenance on plain rows, whose stored units are their coordinates.

use diskann::{ANNError, ANNResult, Id};
use diskann_linalg::Transpose;
use diskann_utils::views::rowmajor::{self, Matrix, MatrixMut};
use diskann_vector::{norm::FastL2NormSquared, Norm};

use super::Packed;
use crate::{
    clustering::{Centers, KMeans},
    lists::{format::Format, AssignList, Fit, Plain},
    AsF32, ListId,
};

impl<T, I> Fit for Packed<Plain<T>, I>
where
    T: AsF32,
    I: Id,
    Plain<T>: Format<Unit = T>,
{
    fn fit(&self, list: ListId, kmeans: &KMeans) -> ANNResult<Centers> {
        let rows = self.lists.live(list).as_matrix()?;
        let widened = T::as_f32(rows.as_slice());
        let rows = rowmajor::Ref::try_from_data(&widened, rows.nrows(), rows.ncols())?;
        Ok(kmeans.fit(rows)?)
    }
}

impl<T, I> AssignList for Packed<Plain<T>, I>
where
    T: AsF32,
    I: Id,
    Plain<T>: Format<Unit = T>,
{
    fn assign_list(&self, list: ListId, centers: &Centers) -> ANNResult<Vec<Vec<I>>> {
        let list = self.lists.live(list);
        let rows = list.as_matrix()?;
        let centers = centers.as_matrix();

        // `|x - c|^2 = |x|^2 + |c|^2 - 2<x, c>`, and `products` holds `-2<x, c>` for each member
        // and center. `|x|^2` is the same for every center, so it doesn't affect which is nearest.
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
        .map_err(ANNError::new)?;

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
            groups[nearest].push(id);
        }
        Ok(groups)
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use half::f16;
    use rand::{rngs::StdRng, Rng, SeedableRng};

    use super::*;
    use crate::lists::{Postings, RoutedBatch};

    const LIST: ListId = ListId::new(0);

    /// Small-integer coordinates make every score exact and ties common, so assignment must
    /// agree with direct squared distances, and the first of equally near centers must win.
    #[test]
    fn members_join_the_first_of_their_nearest_centers() -> ANNResult<()> {
        let seed = 0x6a09_e667_f3bc_c908;
        let mut rng = StdRng::seed_from_u64(seed);
        let mut sample = |len: usize| -> Vec<f32> {
            (0..len)
                .map(|_| f32::from(rng.random_range(-3i8..=3)))
                .collect()
        };
        let ids: Vec<u32> = (0..20).collect();
        let destinations = [LIST; 20];
        for dim in [1, 4] {
            let mut lists = Packed::new(Plain::<f32>::new(NonZeroUsize::new(dim).unwrap()));
            lists.create_list(LIST)?;
            let rows = sample(ids.len() * dim);
            let view = rowmajor::Ref::try_from_data(rows.as_slice(), ids.len(), dim).unwrap();
            lists.insert(&RoutedBatch::new(&ids, view, &destinations))?;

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
    fn assigning_f16_rows_preserves_center_precision() -> ANNResult<()> {
        let mut lists = Packed::new(Plain::<f16>::new(NonZeroUsize::MIN));
        lists.create_list(LIST)?;
        let ids = [9u32, 2, 4];
        let rows = [2048.0, 2050.0, 2048.0].map(f16::from_f32);
        let destinations = [LIST; 3];
        let batch = RoutedBatch::new(&ids, rowmajor::Ref::column_vector(&rows), &destinations);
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
