/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use super::*;
use crate::graph::search::record::VisitedSearchRecord;

/// The accessor has room for one vertex even when the requested beam is wider.
#[derive(Default)]
struct OneSlot {
    submitted: Vec<u32>,
    deferred: bool,
    pending: Option<u32>,
    limit: Option<usize>,
    stalled: bool,
}

impl crate::HasId for OneSlot {
    type Id = u32;
}

impl SearchAccessor for OneSlot {
    async fn starting_points(&mut self) -> ANNResult<Vec<u32>> {
        Ok(vec![0])
    }

    async fn start_point_distances<F>(&mut self, mut f: F) -> ANNResult<()>
    where
        F: FnMut(u32, f32) + Send,
    {
        f(0, 0.0);
        Ok(())
    }

    async fn expand_beam<I, P, F>(&mut self, mut ids: I, mut pred: P, mut f: F) -> ANNResult<()>
    where
        I: Iterator<Item = u32> + Send,
        P: glue::HybridPredicate<u32> + Send + Sync,
        F: FnMut(u32, f32) + Send,
    {
        if self.stalled {
            return Ok(());
        }
        let id = if let Some(id) = self.pending.take() {
            if self.terminate_early() {
                assert_eq!(
                    ids.next(),
                    None,
                    "only completions are allowed at the limit"
                );
            }
            id
        } else {
            let id = ids.next().unwrap();
            self.submitted.push(id);
            if self.deferred {
                self.pending = Some(id);
                return Ok(());
            }
            id
        };
        let edges: &[(u32, f32)] = match id {
            0 => &[(1, 1.0), (2, 3.0)],
            1 => &[(3, 2.0)],
            _ => &[],
        };
        for &(neighbor, distance) in edges {
            if pred.eval_mut(&neighbor) {
                f(neighbor, distance);
            }
        }
        Ok(())
    }

    fn has_pending(&self) -> bool {
        self.pending.is_some()
    }

    fn terminate_early(&mut self) -> bool {
        self.limit == Some(self.submitted.len())
    }
}

#[tokio::test]
async fn partial_beam_keeps_unconsumed_candidates_in_priority_order() {
    let mut accessor = OneSlot::default();
    let width = NonZeroUsize::new(4).unwrap();
    let mut scratch = search_scratch(width, 4, 0);
    let mut record = VisitedSearchRecord::default();
    let stats = search(&mut accessor, width, &mut scratch, &mut record)
        .await
        .unwrap();

    // Expanding 1 discovers 3, which should be visited before the still unconsumed 2.
    assert_eq!(accessor.submitted, [0, 1, 3, 2]);
    assert_eq!(record.ids().collect::<Vec<_>>(), accessor.submitted);
    assert_eq!((stats.hops, stats.cmps), (4, 4));
}

#[tokio::test]
async fn pending_reads_can_restart_an_empty_frontier() {
    let mut accessor = OneSlot {
        deferred: true,
        ..Default::default()
    };
    let width = NonZeroUsize::new(4).unwrap();
    let mut scratch = search_scratch(width, 4, 0);
    let mut record = VisitedSearchRecord::default();
    let stats = search(&mut accessor, width, &mut scratch, &mut record)
        .await
        .unwrap();

    assert_eq!(accessor.submitted, [0, 1, 3, 2]);
    assert_eq!(record.ids().collect::<Vec<_>>(), accessor.submitted);
    assert_eq!((stats.hops, stats.cmps), (4, 4));
    assert!(!accessor.has_pending());
}

#[tokio::test]
async fn early_termination_finishes_pending_work_without_consuming_more_candidates() {
    let mut accessor = OneSlot {
        deferred: true,
        limit: Some(2),
        ..Default::default()
    };
    let width = NonZeroUsize::new(4).unwrap();
    let mut scratch = search_scratch(width, 4, 0);
    let mut record = VisitedSearchRecord::default();
    let stats = search(&mut accessor, width, &mut scratch, &mut record)
        .await
        .unwrap();

    assert_eq!(accessor.submitted, [0, 1]);
    assert_eq!(record.ids().collect::<Vec<_>>(), accessor.submitted);
    assert_eq!((stats.hops, stats.cmps), (2, 4));
    assert!(!accessor.has_pending());
    assert_eq!(*scratch.best.closest_notvisited().unwrap().id(), 3);
}

#[tokio::test]
async fn no_progress_without_pending_work_is_an_error() {
    let mut accessor = OneSlot {
        stalled: true,
        ..Default::default()
    };
    let width = NonZeroUsize::MIN;
    let mut scratch = search_scratch(width, 1, 0);
    let mut record = VisitedSearchRecord::default();
    assert!(
        search(&mut accessor, width, &mut scratch, &mut record)
            .await
            .is_err()
    );
    assert!(record.visited.is_empty());
}
