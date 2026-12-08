/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Partition behavior through its public API, with a store that records every notification
//! and can be made to reject writes.

use std::{
    cell::Cell,
    collections::{HashMap, HashSet},
    rc::Rc,
};

use diskann::{ANNError, ANNResult};
use diskann_ivf::{
    partition::{Partition, PartitionError},
    store::{Placement, Relocation, VectorStore},
    ListId, PointId,
};
use diskann_utils::views::rowmajor::{self, Matrix, MatrixMut};

const A: ListId = ListId::new(5);
const B: ListId = ListId::new(17);
const C: ListId = ListId::new(200);
const D: ListId = ListId::new(7);

/// Mutating store calls allowed before the store rejects writes; `None` means unlimited.
/// Shared with the test because the partition lends out its store only immutably.
type WriteBudget = Rc<Cell<Option<usize>>>;

/// One scalar per point. Track placements independently to catch stale or missing notifications.
#[derive(Debug, Default)]
struct TestStore {
    lists: HashSet<ListId>,
    rows: HashMap<PointId, (ListId, f32)>,
    writes_left: WriteBudget,
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
enum TestStoreError {
    #[error("test store rejected write")]
    WriteRejected,
    #[error("wrong fitting scratch shape")]
    FitShape,
    #[error("test store has no row for {0:?}")]
    MissingRow(PointId),
}

diskann::convert_error!(TestStoreError);

impl TestStore {
    fn check_write(&self) -> Result<(), TestStoreError> {
        match self.writes_left.get() {
            Some(0) => Err(TestStoreError::WriteRejected),
            Some(left) => {
                self.writes_left.set(Some(left - 1));
                Ok(())
            }
            None => Ok(()),
        }
    }
}

impl VectorStore for TestStore {
    type Element = f32;
    type Error = TestStoreError;

    fn logical_dim(&self) -> usize {
        1
    }

    fn create_list(&mut self, list: ListId) -> Result<(), Self::Error> {
        self.check_write()?;
        assert!(self.lists.insert(list));
        Ok(())
    }

    fn retire_empty_list(&mut self, list: ListId) -> Result<(), Self::Error> {
        self.check_write()?;
        assert!(self.rows.values().all(|&(source, _)| source != list));
        assert!(self.lists.remove(&list));
        Ok(())
    }

    fn insert(&mut self, point: Placement, row: &[f32]) -> Result<(), Self::Error> {
        self.check_write()?;
        let &[value] = row else {
            panic!("the partition passed a row of {} values", row.len());
        };
        let list = point.list();
        assert!(self.lists.contains(&list));
        assert!(self.rows.insert(point.id(), (list, value)).is_none());
        Ok(())
    }

    fn relocate(&mut self, change: Relocation) -> Result<(), Self::Error> {
        self.check_write()?;
        let from = change.source();
        let to = change.destination();
        assert_ne!(from, to);
        assert!(self.lists.contains(&to));
        let (source, _) = self.rows.get_mut(&change.id()).unwrap();
        assert_eq!(*source, from);
        *source = to;
        Ok(())
    }

    fn remove(&mut self, point: Placement) -> Result<(), Self::Error> {
        self.check_write()?;
        assert_eq!(self.rows.remove(&point.id()).unwrap().0, point.list());
        Ok(())
    }

    fn read_for_fit(
        &self,
        points: &[Placement],
        mut out: rowmajor::Mut<'_, f32>,
    ) -> Result<(), Self::Error> {
        if out.nrows() != points.len() || out.ncols() != self.logical_dim() {
            return Err(TestStoreError::FitShape);
        }
        for (p, value) in points.iter().zip(out.as_mut_slice()) {
            let id = p.id();
            let &(source, stored) = self.rows.get(&id).ok_or(TestStoreError::MissingRow(id))?;
            assert_eq!(p.list(), source);
            *value = stored;
        }
        Ok(())
    }
}

/// One single-value row per point.
fn col(values: &[f32]) -> rowmajor::Ref<'_, f32> {
    rowmajor::Ref::column_vector(values)
}

fn populated() -> ANNResult<(Partition<TestStore>, WriteBudget)> {
    let budget = WriteBudget::default();
    let mut p = Partition::new(TestStore {
        writes_left: budget.clone(),
        ..TestStore::default()
    });
    p.create_list(A)?;
    p.create_list(B)?;
    p.insert_routed(
        &[42, 9, 13, 18].map(PointId::new),
        col(&[1.0, 2.0, 3.0, 4.0]),
        &[A, A, A, B],
    )?;
    Ok((p, budget))
}

/// The partition and the store agree on which lists are live and where every point lives.
fn check_membership(p: &Partition<TestStore>) {
    let store = p.store();
    for list in [A, B, C, D] {
        assert_eq!(p.members(list).is_some(), store.lists.contains(&list));
    }
    let mut seen = HashSet::new();
    for &list in &store.lists {
        for &id in p.members(list).unwrap() {
            assert!(seen.insert(id));
            assert!(p.contains(list, id));
            assert_eq!(store.rows[&id].0, list);
        }
    }
    assert_eq!(seen.len(), store.rows.len());
}

#[test]
fn move_then_delete_uses_current_slots() -> ANNResult<()> {
    let (mut p, _) = populated()?;
    let [first, stay, last, other] = [42, 9, 13, 18].map(PointId::new);
    // Removing `first` swaps `last` into its slot; `last` is itself moved by this batch.
    p.reassign(&[(first, B), (stay, A), (last, B), (other, A)])?;
    check_membership(&p);
    assert!(p.contains(B, first) && p.contains(B, last));
    assert!(p.contains(A, stay) && p.contains(A, other));

    let mut fit = [0.0; 2];
    p.store().read_for_fit(
        &[Placement::new(other, A), Placement::new(first, B)],
        rowmajor::Mut::column_vector(&mut fit),
    )?;
    assert_eq!(fit, [4.0, 1.0]);

    // A stale slot after the moves would make this delete report `Inconsistent`.
    let touched = p.delete_batch(&[first, stay, first, last])?;
    assert_eq!(touched.len(), 2);
    assert!(touched.contains(&A) && touched.contains(&B));
    check_membership(&p);
    assert_eq!(p.members(A), Some([other].as_slice()));
    assert_eq!(p.members(B), Some([].as_slice()));
    assert!(p.list_of(first).is_none());
    p.retire_empty_list(B)?;
    assert!(p.members(B).is_none());
    assert!(p.delete_batch(&[first]).is_err());
    p.insert_routed(&[first], col(&[8.0]), &[A])?;
    check_membership(&p);
    assert_eq!(p.store().rows[&first], (A, 8.0));
    Ok(())
}

#[test]
fn direct_fitting_reads_return_the_store_error() -> ANNResult<()> {
    let (p, _) = populated()?;
    let id = PointId::new(100);
    let mut scratch = [0.0];
    let result = p.store().read_for_fit(
        &[Placement::new(id, A)],
        rowmajor::Mut::column_vector(&mut scratch),
    );
    assert_eq!(result, Err(TestStoreError::MissingRow(id)));
    Ok(())
}

#[test]
fn invalid_batches_publish_nothing() -> ANNResult<()> {
    use PartitionError::*;

    let (mut p, _) = populated()?;
    let live = PointId::new(42);
    let fresh = PointId::new(100);
    let before = p.store().rows.clone();
    assert!(matches!(
        p.insert_routed(&[fresh], col(&[5.0]), &[]),
        Err(DestinationCountMismatch {
            ids: 1,
            destinations: 0
        })
    ));
    assert!(matches!(
        p.insert_routed(&[], col(&[5.0]), &[]),
        Err(RowCountMismatch { ids: 0, rows: 1 })
    ));
    assert!(matches!(
        p.insert_routed(&[fresh], rowmajor::Ref::row_vector(&[5.0, 6.0]), &[A]),
        Err(DimensionMismatch {
            expected: 1,
            actual: 2
        })
    ));
    assert!(
        matches!(p.insert_routed(&[fresh, fresh], col(&[5.0, 6.0]), &[A, B]), Err(DuplicateInsert(id)) if id == fresh)
    );
    assert!(
        matches!(p.insert_routed(&[fresh, live], col(&[5.0, 6.0]), &[A, B]), Err(PointAlreadyPresent(id)) if id == live)
    );
    assert!(matches!(
        p.insert_routed(&[fresh], col(&[5.0]), &[C]),
        Err(UnknownList(C))
    ));

    assert!(matches!(p.reassign(&[(live, B), (fresh, B)]), Err(UnknownPoint(id)) if id == fresh));
    assert!(
        matches!(p.reassign(&[(live, B), (live, A)]), Err(RepeatedReassignment(id)) if id == live)
    );
    assert!(matches!(p.reassign(&[(live, C)]), Err(UnknownList(C))));
    assert!(matches!(p.delete_batch(&[live, fresh]), Err(UnknownPoint(id)) if id == fresh));
    assert!(matches!(
        p.retire_empty_list(A),
        Err(ListNotEmpty {
            list: A,
            members: 3
        })
    ));
    let err: ANNError = p.retire_empty_list(C).unwrap_err().into();
    assert!(matches!(
        err.downcast_ref::<PartitionError>(),
        Some(UnknownList(C))
    ));
    assert!(matches!(p.create_list(A), Err(ListAlreadyExists(A))));

    p.insert_routed(&[], col(&[]), &[])?;
    assert!(p.delete_batch(&[])?.is_empty());
    assert_eq!(p.store().rows, before);
    check_membership(&p);
    Ok(())
}

#[test]
fn store_errors_do_not_publish_membership_and_can_be_retried() -> ANNResult<()> {
    let (mut p, budget) = populated()?;
    let id = PointId::new(42);
    let fresh = PointId::new(77);
    p.create_list(C)?;
    let before = p.store().rows.clone();
    budget.set(Some(0));
    // A same-list move does not require the store even when it would reject a write.
    p.reassign(&[(id, A)])?;
    let err: ANNError = p.reassign(&[(id, B)]).unwrap_err().into();
    assert_eq!(
        err.downcast_ref::<TestStoreError>(),
        Some(&TestStoreError::WriteRejected)
    );
    assert!(p.insert_routed(&[fresh], col(&[5.0]), &[C]).is_err());
    assert!(p.delete_batch(&[id]).is_err());
    assert!(matches!(
        p.retire_empty_list(C),
        Err(PartitionError::Store { applied: 0, .. })
    ));
    assert!(matches!(
        p.create_list(D),
        Err(PartitionError::Store { applied: 0, .. })
    ));
    assert_eq!(p.store().rows, before);
    check_membership(&p);

    budget.set(None);
    p.reassign(&[(id, B)])?;
    p.delete_batch(&[id])?;
    p.retire_empty_list(C)?;
    check_membership(&p);
    Ok(())
}

#[test]
fn store_failures_keep_the_applied_prefix() -> ANNResult<()> {
    use PartitionError::Store;

    let (mut p, budget) = populated()?;
    let [first, stay, last] = [42, 9, 13].map(PointId::new);
    let [x, y, z] = [7, 8, 11].map(PointId::new);

    // The second insert is rejected: `x` stays, and nothing after it is attempted.
    budget.set(Some(1));
    let result = p.insert_routed(&[x, y, z], col(&[7.0, 8.0, 11.0]), &[B, B, B]);
    assert!(matches!(result, Err(Store { applied: 1, .. })));
    assert!(p.contains(B, x));
    assert!(p.list_of(y).is_none() && p.list_of(z).is_none());
    check_membership(&p);

    // A same-list move takes effect without a store call; the second real move is rejected.
    budget.set(Some(1));
    let result = p.reassign(&[(first, A), (stay, B), (last, B)]);
    assert!(matches!(result, Err(Store { applied: 2, .. })));
    assert!(p.contains(A, first) && p.contains(B, stay) && p.contains(A, last));
    check_membership(&p);

    // A repeated ID counts toward `applied` without a second removal.
    budget.set(Some(1));
    let result = p.delete_batch(&[x, x, first]);
    assert!(matches!(result, Err(Store { applied: 2, .. })));
    assert!(p.list_of(x).is_none() && p.contains(A, first));
    check_membership(&p);

    // Retrying only the unapplied suffix completes each batch.
    budget.set(None);
    p.insert_routed(&[y, z], col(&[8.0, 11.0]), &[B, B])?;
    p.reassign(&[(last, B)])?;
    p.delete_batch(&[first])?;
    assert!(p.contains(B, y) && p.contains(B, last) && p.list_of(first).is_none());
    check_membership(&p);
    Ok(())
}
