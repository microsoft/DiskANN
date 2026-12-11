/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! List maintenance on plain rows, whose stored units are their coordinates.

use diskann_utils::views::rowmajor::{self, Matrix, MatrixMut};
use diskann_vector::{conversion::CastFromSlice, distance::SquaredL2, PureDistanceFunction};
use half::f16;

use super::PackedLists;
use crate::{
    clustering::{Centers, KMeans},
    lists::{format::RowFormat, AssignList, Fit, ListError, Plain},
    ListId, PointId,
};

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
    T: Copy,
    Plain<T>: RowFormat<Unit = T>,
    SquaredL2: for<'a, 'b> PureDistanceFunction<&'a [f32], &'b [T], f32>,
{
    fn assign_list(&self, list: ListId, centers: &Centers) -> Result<Vec<Vec<PointId>>, ListError> {
        let list = self.lists.get(list)?;
        let rows = list.as_matrix()?;
        if centers.dim() != rows.ncols() {
            return Err(ListError::DimensionMismatch {
                expected: rows.ncols(),
                actual: centers.dim(),
            });
        }

        let mut groups = vec![Vec::new(); centers.rows().len()];
        for (&id, row) in list.ids().iter().zip(rows.rows()) {
            groups
                .get_mut(centers.nearest(row))
                .ok_or(ListError::Inconsistent(id))?
                .push(id);
        }
        Ok(groups)
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use super::*;
    use crate::lists::{PostingLists, RoutedInsert};

    #[test]
    fn assigning_f16_rows_preserves_center_precision() -> Result<(), ListError> {
        let mut lists = PackedLists::new(Plain::<f16>::new(NonZeroUsize::MIN));
        let list = ListId::new(0);
        lists.create_list(list)?;
        let ids = [9, 2, 4].map(PointId::new);
        let rows = [2048.0, 2050.0, 2048.0].map(f16::from_f32);
        let destinations = [list; 3];
        let batch =
            RoutedInsert::try_new(&ids, rowmajor::Ref::column_vector(&rows), &destinations)?;
        lists.insert(batch)?;

        // All three centers would round to 2048 in f16.
        let centers = Centers::new(rowmajor::Owned::column_vector(Box::new([
            2048.75, 2048.25, 2048.25,
        ])))
        .unwrap();
        assert_eq!(
            lists.assign_list(list, &centers)?,
            [vec![ids[1]], vec![ids[0], ids[2]], vec![]]
        );
        Ok(())
    }
}
