/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::collections::BTreeMap;

use diskann::Id;
use diskann_utils::views::rowmajor::{self, Matrix};

use crate::ListId;

/// A borrowed insert batch: distinct point IDs, each with one row and one destination.
#[derive(Debug)]
pub struct RoutedBatch<'a, I, E> {
    /// The points to insert.
    ids: &'a [I],
    /// The row of each point.
    rows: rowmajor::Ref<'a, E>,
    /// The destination list of each point.
    destinations: &'a [ListId],
    /// The number of points bound for each destination list.
    arrivals_by_list: BTreeMap<ListId, usize>,
}

impl<'a, I: Id, E> RoutedBatch<'a, I, E> {
    /// Construct a new [`RoutedBatch`] in which point `ids[i]` has row `i` of `rows` and
    /// destination `destinations[i]`.
    ///
    /// # Preconditions
    ///
    /// `ids` must be distinct. This is not checked.
    ///
    /// # Panics
    ///
    /// Panics if `rows` or `destinations` does not match `ids` in length.
    pub fn new(ids: &'a [I], rows: rowmajor::Ref<'a, E>, destinations: &'a [ListId]) -> Self {
        assert_eq!(rows.nrows(), ids.len(), "every point needs one row");
        assert_eq!(
            destinations.len(),
            ids.len(),
            "every point needs one destination"
        );
        let mut arrivals_by_list = BTreeMap::new();
        for &list in destinations {
            *arrivals_by_list.entry(list).or_default() += 1;
        }
        Self {
            ids,
            rows,
            destinations,
            arrivals_by_list,
        }
    }

    /// Return the rows, in the order of [`Self::routes`].
    pub fn rows(&self) -> rowmajor::Ref<'a, E> {
        self.rows
    }

    /// Return each point and its destination, in row order.
    pub fn routes(&self) -> impl ExactSizeIterator<Item = (I, ListId)> + '_ {
        self.ids
            .iter()
            .copied()
            .zip(self.destinations.iter().copied())
    }

    /// Return each destination and the number of points bound for it, in [`ListId`] order.
    pub fn arrivals_by_list(&self) -> impl ExactSizeIterator<Item = (ListId, usize)> + '_ {
        self.arrivals_by_list
            .iter()
            .map(|(&list, &count)| (list, count))
    }
}

/// The points that move to one destination.
#[derive(Debug)]
pub struct MovesTo<I> {
    /// The destination list.
    pub to: ListId,
    /// The points to move.
    pub points: Vec<I>,
}

/// A reassignment batch: groups of points, distinct across the whole batch, and their
/// destinations.
#[derive(Debug)]
pub struct Moves<I> {
    /// The points to move, grouped by destination.
    groups: Vec<MovesTo<I>>,
    /// The number of points bound for each destination list.
    arrivals_by_list: BTreeMap<ListId, usize>,
}

impl<I: Id> Moves<I> {
    /// Construct a new [`Moves`] from `groups`.
    ///
    /// # Preconditions
    ///
    /// Points must be distinct across all groups. This is not checked.
    pub fn new(groups: Vec<MovesTo<I>>) -> Self {
        let mut arrivals_by_list = BTreeMap::new();
        for group in groups.iter().filter(|group| !group.points.is_empty()) {
            *arrivals_by_list.entry(group.to).or_default() += group.points.len();
        }
        Self {
            groups,
            arrivals_by_list,
        }
    }

    /// Return each point and its destination, in no particular order.
    pub fn routes(&self) -> impl Iterator<Item = (I, ListId)> + '_ {
        self.groups
            .iter()
            .flat_map(|group| group.points.iter().map(move |&id| (id, group.to)))
    }

    /// Return each destination and the number of points bound for it, in [`ListId`] order. An
    /// empty group adds no destination.
    pub fn arrivals_by_list(&self) -> impl ExactSizeIterator<Item = (ListId, usize)> + '_ {
        self.arrivals_by_list
            .iter()
            .map(|(&list, &count)| (list, count))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_insert_counts_its_arrivals() {
        let [low, high] = [2, 7].map(ListId::new);
        let rows = rowmajor::Ref::column_vector(&[1.0, 2.0, 3.0]);
        let destinations = [high, low, high];
        let batch = RoutedBatch::new(&[4u32, 9, 6], rows, &destinations);
        assert_eq!(
            batch.arrivals_by_list().collect::<Vec<_>>(),
            [(low, 1), (high, 2)]
        );
    }

    #[test]
    fn moves_count_their_arrivals() {
        let [low, high, gone] = [2, 7, 9].map(ListId::new);
        let group = |to, ids: &[u32]| MovesTo {
            to,
            points: ids.to_vec(),
        };
        let moves = Moves::new(vec![
            group(high, &[4]),
            group(gone, &[]),
            group(low, &[9]),
            group(high, &[6]),
        ]);
        assert_eq!(
            moves.arrivals_by_list().collect::<Vec<_>>(),
            [(low, 1), (high, 2)]
        );
        let mut routes: Vec<_> = moves.routes().collect();
        routes.sort_unstable();
        assert_eq!(routes, [(4u32, high), (6, high), (9, low)]);
    }
}
