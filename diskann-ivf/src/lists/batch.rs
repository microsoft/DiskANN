/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::collections::{BTreeMap, HashSet};

use diskann_utils::views::rowmajor::{self, Matrix};
use thiserror::Error;

use crate::{ListId, PointId};

/// Errors from [`RoutedInsert::try_new`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum RoutedInsertError {
    #[error("expected one destination per point: {ids} IDs, {destinations} destinations")]
    DestinationCountMismatch { ids: usize, destinations: usize },
    #[error("expected one row per point: {ids} IDs, {rows} rows")]
    RowCountMismatch { ids: usize, rows: usize },
    #[error(transparent)]
    RepeatedPoint(#[from] RepeatedPoint),
}

diskann::convert_error!(RoutedInsertError);

/// A batch names a point more than once. [`Moves::try_new`] returns it alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[error("{0:?} appears more than once in the batch")]
pub struct RepeatedPoint(pub PointId);

diskann::convert_error!(RepeatedPoint);

/// A borrowed insert batch: distinct point IDs, each with one row and one destination.
///
/// Construction checks everything that depends only on the batch, and counts the points bound
/// for each list. The posting lists check the rest against their own state: the row width,
/// IDs that are already live, and destinations that are not.
#[derive(Debug)]
pub struct RoutedInsert<'a, E> {
    ids: &'a [PointId],
    rows: rowmajor::Ref<'a, E>,
    destinations: &'a [ListId],
    arrivals: BTreeMap<ListId, usize>,
}

impl<'a, E> RoutedInsert<'a, E> {
    /// # Errors
    /// The number of rows or destinations differs from the number of point IDs, or an ID
    /// repeats.
    pub fn try_new(
        ids: &'a [PointId],
        rows: rowmajor::Ref<'a, E>,
        destinations: &'a [ListId],
    ) -> Result<Self, RoutedInsertError> {
        if destinations.len() != ids.len() {
            return Err(RoutedInsertError::DestinationCountMismatch {
                ids: ids.len(),
                destinations: destinations.len(),
            });
        }
        if rows.nrows() != ids.len() {
            return Err(RoutedInsertError::RowCountMismatch {
                ids: ids.len(),
                rows: rows.nrows(),
            });
        }
        let arrivals = count_arrivals(std::iter::zip(
            ids.iter().copied(),
            destinations.iter().copied(),
        ))?;
        Ok(Self {
            ids,
            rows,
            destinations,
            arrivals,
        })
    }

    pub fn rows(&self) -> rowmajor::Ref<'a, E> {
        self.rows
    }

    /// Each point and its destination, in row order.
    pub fn routes(&self) -> impl ExactSizeIterator<Item = (PointId, ListId)> + '_ {
        self.ids
            .iter()
            .copied()
            .zip(self.destinations.iter().copied())
    }

    /// Each destination and the number of points bound for it, in `ListId` order.
    pub fn arrivals(&self) -> impl ExactSizeIterator<Item = (ListId, usize)> + '_ {
        self.arrivals.iter().map(|(&list, &count)| (list, count))
    }
}

/// Members assigned to one destination, in the order they should move.
#[derive(Debug)]
pub struct MovesTo {
    pub to: ListId,
    pub points: Vec<PointId>,
}

/// A reassignment batch: groups of points, distinct across the whole batch, and their
/// destinations.
///
/// Construction counts the points bound for each destination. A point that is already at its
/// destination counts too, so the counts bound the arrivals from above. The posting lists
/// check the rest against their own state: points that are not live, and destinations with
/// points that are not live.
#[derive(Debug)]
pub struct Moves {
    groups: Vec<MovesTo>,
    arrivals: BTreeMap<ListId, usize>,
}

impl Moves {
    /// # Errors
    /// A point appears more than once across the groups.
    pub fn try_new(groups: Vec<MovesTo>) -> Result<Self, RepeatedPoint> {
        let arrivals = count_arrivals(routes(&groups))?;
        Ok(Self { groups, arrivals })
    }

    /// Each point and its destination, in group and point order.
    pub fn routes(&self) -> impl Iterator<Item = (PointId, ListId)> + '_ {
        routes(&self.groups)
    }

    /// Each destination and the number of points bound for it, in `ListId` order. An empty
    /// group adds no destination.
    pub fn arrivals(&self) -> impl ExactSizeIterator<Item = (ListId, usize)> + '_ {
        self.arrivals.iter().map(|(&list, &count)| (list, count))
    }
}

fn routes(groups: &[MovesTo]) -> impl Iterator<Item = (PointId, ListId)> + '_ {
    groups
        .iter()
        .flat_map(|group| group.points.iter().map(move |&id| (id, group.to)))
}

/// Check that no point repeats, and count the points bound for each list.
fn count_arrivals(
    routes: impl Iterator<Item = (PointId, ListId)>,
) -> Result<BTreeMap<ListId, usize>, RepeatedPoint> {
    let mut seen = HashSet::with_capacity(routes.size_hint().0);
    let mut arrivals = BTreeMap::new();
    for (id, to) in routes {
        if !seen.insert(id) {
            return Err(RepeatedPoint(id));
        }
        *arrivals.entry(to).or_default() += 1;
    }
    Ok(arrivals)
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use super::*;

    #[test]
    fn insert_shape_checks_destinations_then_rows() {
        let ids = [PointId::new(1)];
        let rows = rowmajor::Ref::column_vector(&[1.0, 2.0]);
        assert_matches!(
            RoutedInsert::try_new(&ids, rows, &[]),
            Err(RoutedInsertError::DestinationCountMismatch {
                ids: 1,
                destinations: 0
            })
        );
        assert_matches!(
            RoutedInsert::try_new(&ids, rows, &[ListId::new(0)]),
            Err(RoutedInsertError::RowCountMismatch { ids: 1, rows: 2 })
        );
    }

    #[test]
    fn an_insert_has_distinct_ids_and_counts_its_arrivals() {
        let [low, high] = [2, 7].map(ListId::new);
        let rows = rowmajor::Ref::column_vector(&[1.0, 2.0, 3.0]);
        let destinations = [high, low, high];
        let ids = [4, 9, 6].map(PointId::new);
        let batch = RoutedInsert::try_new(&ids, rows, &destinations).unwrap();
        assert_eq!(batch.arrivals().collect::<Vec<_>>(), [(low, 1), (high, 2)]);

        let ids = [4, 9, 4].map(PointId::new);
        assert_matches!(
            RoutedInsert::try_new(&ids, rows, &destinations),
            Err(RoutedInsertError::RepeatedPoint(RepeatedPoint(id))) if id == ids[0]
        );
    }

    #[test]
    fn moves_have_distinct_points_and_count_their_arrivals() {
        let [low, high, gone] = [2, 7, 9].map(ListId::new);
        let group = |to, ids: &[u32]| MovesTo {
            to,
            points: ids.iter().copied().map(PointId::new).collect(),
        };
        let moves = Moves::try_new(vec![
            group(high, &[4]),
            group(gone, &[]),
            group(low, &[9]),
            group(high, &[6]),
        ])
        .unwrap();
        assert_eq!(moves.arrivals().collect::<Vec<_>>(), [(low, 1), (high, 2)]);
        let routes = [(4, high), (9, low), (6, high)].map(|(id, to)| (PointId::new(id), to));
        assert_eq!(moves.routes().collect::<Vec<_>>(), routes);

        assert_matches!(
            Moves::try_new(vec![group(high, &[4]), group(low, &[9, 4])]),
            Err(RepeatedPoint(id)) if id == PointId::new(4)
        );
    }
}
