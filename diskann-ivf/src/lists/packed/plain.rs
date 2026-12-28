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
    use half::f16;
    use rand::{rngs::StdRng, SeedableRng};

    use super::*;
    use crate::{
        lists::{Postings, RoutedBatch},
        test::{centers, nearest, rows, size, small_integers, with_lists},
    };

    const LIST: ListId = ListId::new(0);

    /// `LIST`, holding row `i` of `data` as `ids[i]`.
    fn one_list<T: AsF32 + Default>(ids: &[u32], data: &[T], dim: usize) -> Packed<Plain<T>> {
        let mut lists = with_lists(Packed::new(Plain::new(size(dim))), &[LIST]);
        let to = vec![LIST; ids.len()];
        let batch = RoutedBatch::new(ids, rows(data, dim), &to);
        lists.insert(&batch).unwrap();
        lists
    }

    /// Small-integer coordinates make every score exact and ties common, so assignment must
    /// agree with direct squared distances, and the first of equally near centers must win.
    #[test]
    fn members_join_the_first_of_their_nearest_centers() {
        const SEED: u64 = 0x6a09_e667_f3bc_c908;
        let mut rng = StdRng::seed_from_u64(SEED);
        let ids: Vec<u32> = (0..20).collect();
        for dim in [1, 4] {
            let data: Vec<f32> = small_integers(&mut rng, ids.len() * dim);
            let lists = one_list(&ids, &data, dim);

            for count in [1, 2, 5] {
                let centers = centers(small_integers(&mut rng, count * dim), dim);
                let mut expected = vec![Vec::new(); count];
                for (&id, row) in ids.iter().zip(data.chunks_exact(dim)) {
                    expected[nearest(centers.rows(), row)].push(id);
                }
                let groups = lists.assign_list(LIST, &centers).unwrap();
                assert_eq!(
                    groups, expected,
                    "seed {SEED:#x}, dim {dim}, {count} centers"
                );
            }
        }
    }

    #[test]
    fn assigning_f16_rows_preserves_center_precision() {
        let data = [2048.0, 2050.0, 2048.0].map(f16::from_f32);
        let lists = one_list(&[9, 2, 4], &data, 1);

        // All three centers would round to 2048 in f16.
        let centers = centers(vec![2048.75, 2048.25, 2048.25], 1);
        let groups = lists.assign_list(LIST, &centers).unwrap();
        assert_eq!(groups, [vec![2], vec![9, 4], vec![]]);
    }
}
