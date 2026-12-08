/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use half::f16;

use super::*;
use crate::store::{format::sealed::Sealed, LengthMismatch, Plain};

type PlainError = FlatStoreError<LengthMismatch>;

const LIST: ListId = ListId::new(0);

fn placements(ids: &[u32]) -> Vec<Placement> {
    ids.iter()
        .map(|&id| Placement::new(PointId::new(id), LIST))
        .collect()
}

/// Insert one row of `data` per ID, stopping at the first failure.
fn insert<F: RowFormat>(
    store: &mut FlatStore<F>,
    ids: &[u32],
    data: &[F::Element],
) -> Result<(), FlatStoreError<F::Error>> {
    let rows = rowmajor::Ref::try_from_data(data, ids.len(), store.logical_dim()).unwrap();
    for (point, row) in placements(ids).into_iter().zip(rows.rows()) {
        store.insert(point, row)?;
    }
    Ok(())
}

fn remove<F: RowFormat>(
    store: &mut FlatStore<F>,
    ids: &[u32],
) -> Result<(), FlatStoreError<F::Error>> {
    placements(ids)
        .into_iter()
        .try_for_each(|point| store.remove(point))
}

/// The fitting coordinates of `ids`, concatenated.
fn read<F: RowFormat>(
    store: &FlatStore<F>,
    ids: &[u32],
) -> Result<Vec<f32>, FlatStoreError<F::Error>> {
    let dim = store.logical_dim();
    let mut out = vec![0.0; ids.len() * dim];
    let view = rowmajor::Mut::try_from_data(out.as_mut_slice(), ids.len(), dim).unwrap();
    store.read_for_fit(&placements(ids), view)?;
    Ok(out)
}

/// Every slot belongs to one live point or is free exactly once, and `rows` holds them all.
fn check_slots<F: RowFormat>(store: &FlatStore<F>) {
    let count = store.slot_of.len() + store.free_slots.len();
    assert_eq!(store.rows.len(), count * store.format.slot_width());
    let mut slots: Vec<usize> = store
        .slot_of
        .values()
        .chain(&store.free_slots)
        .copied()
        .collect();
    slots.sort_unstable();
    assert!(slots.into_iter().eq(0..count));
}

/// The store holds exactly the points in `live`, each with its inserted row.
fn check_live(store: &FlatStore<Plain<f32>>, live: &HashMap<u32, [f32; 2]>) {
    check_slots(store);
    assert_eq!(store.slot_of.len(), live.len());
    let ids: Vec<u32> = live.keys().copied().collect();
    let expected: Vec<f32> = ids.iter().flat_map(|id| live[id]).collect();
    assert_eq!(read(store, &ids).unwrap(), expected);
}

#[test]
fn freed_slots_are_reused_without_moving_live_rows() -> Result<(), PlainError> {
    let mut store = FlatStore::new(Plain::<f32>::new(2));
    let mut live = HashMap::from([(1, [1.0, 1.5]), (2, [2.0, 2.5]), (3, [3.0, 3.5])]);
    insert(&mut store, &[1, 2, 3], &[1.0, 1.5, 2.0, 2.5, 3.0, 3.5])?;
    check_live(&store, &live);

    remove(&mut store, &[2])?;
    live.remove(&2);
    check_live(&store, &live);

    // Point 4 takes the freed slot, so only point 5 grows the store.
    insert(&mut store, &[4, 5], &[4.0, 4.5, 5.0, 5.5])?;
    live.extend([(4, [4.0, 4.5]), (5, [5.0, 5.5])]);
    assert_eq!(store.rows.len(), 4 * 2);
    check_live(&store, &live);

    remove(&mut store, &[1, 5])?;
    insert(&mut store, &[6], &[6.0, 6.5])?;
    live.remove(&1);
    live.remove(&5);
    live.insert(6, [6.0, 6.5]);
    assert_eq!(store.rows.len(), 4 * 2);
    check_live(&store, &live);
    Ok(())
}

/// Writes `f32` rows, then rejects any row containing NaN, leaving the partial write behind.
#[derive(Debug)]
struct RejectNan;

#[derive(Debug, PartialEq, thiserror::Error)]
#[error("row contains NaN")]
struct NanRow;

impl Sealed for RejectNan {}

impl RowFormat for RejectNan {
    type Element = f32;
    type Unit = f32;
    type Error = NanRow;

    fn logical_dim(&self) -> usize {
        2
    }

    fn slot_width(&self) -> usize {
        2
    }

    fn write_row(&self, row: &[f32], slot: &mut [f32]) -> Result<(), NanRow> {
        slot.copy_from_slice(row);
        if row.iter().any(|x| x.is_nan()) {
            Err(NanRow)
        } else {
            Ok(())
        }
    }

    fn read_for_fit(&self, slot: &[f32], out: &mut [f32]) -> Result<(), NanRow> {
        out.copy_from_slice(slot);
        Ok(())
    }
}

#[test]
fn failed_writes_publish_nothing_and_keep_free_slots() {
    use FlatStoreError::{Format, UnknownPoint};

    let mut store = FlatStore::new(RejectNan);
    insert(&mut store, &[1, 2], &[1.0, 1.0, 2.0, 2.0]).unwrap();
    remove(&mut store, &[1]).unwrap();
    let rows = store.rows.len();

    // A failed write into the free slot leaves it free.
    assert!(matches!(
        insert(&mut store, &[3], &[f32::NAN, 3.0]),
        Err(Format(NanRow))
    ));
    assert_eq!(store.free_slots, [0]);
    assert_eq!(store.rows.len(), rows);
    assert!(matches!(read(&store, &[3]), Err(UnknownPoint(_))));

    // A retry reuses that slot. A failed write into an appended slot is truncated.
    insert(&mut store, &[3], &[3.0, 3.0]).unwrap();
    assert_eq!(store.slot_of[&PointId::new(3)], 0);
    assert!(matches!(
        insert(&mut store, &[4], &[f32::NAN, 4.0]),
        Err(Format(NanRow))
    ));
    assert_eq!(store.rows.len(), rows);
    assert!(matches!(read(&store, &[4]), Err(UnknownPoint(_))));

    assert_eq!(read(&store, &[3, 2]).unwrap(), [3.0, 3.0, 2.0, 2.0]);
    check_slots(&store);
}

#[test]
fn invalid_calls_change_nothing() {
    use FlatStoreError::*;

    let mut store = FlatStore::new(Plain::<f32>::new(2));
    insert(&mut store, &[1, 2], &[1.0, 1.0, 2.0, 2.0]).unwrap();
    let id = PointId::new;
    let point = |value| Placement::new(id(value), LIST);

    assert!(matches!(
        store.insert(point(3), &[0.0; 3]),
        Err(Dimension {
            expected: 2,
            actual: 3
        })
    ));
    assert!(matches!(store.insert(point(1), &[0.0; 2]), Err(AlreadyStored(p)) if p == id(1)));
    assert!(matches!(store.remove(point(9)), Err(UnknownPoint(p)) if p == id(9)));

    let mut out = [0.0; 3];
    assert!(matches!(
        store.read_for_fit(&placements(&[1]), rowmajor::Mut::row_vector(&mut out)),
        Err(Dimension {
            expected: 2,
            actual: 3
        })
    ));
    assert!(matches!(
        store.read_for_fit(
            &placements(&[1, 2]),
            rowmajor::Mut::row_vector(&mut out[..2])
        ),
        Err(RowCount {
            expected: 2,
            actual: 1
        })
    ));
    assert!(matches!(read(&store, &[1, 9]), Err(UnknownPoint(p)) if p == id(9)));

    assert!(store.free_slots.is_empty());
    assert_eq!(read(&store, &[1, 2]).unwrap(), [1.0, 1.0, 2.0, 2.0]);
    check_slots(&store);
}

#[test]
fn f16_rows_widen_on_fitting_reads() -> Result<(), PlainError> {
    let mut store = FlatStore::new(Plain::<f16>::new(2));
    insert(
        &mut store,
        &[7, 8],
        &[0.5, -1.25, 3.0, 0.0].map(f16::from_f32),
    )?;
    assert_eq!(read(&store, &[8, 7])?, [3.0, 0.0, 0.5, -1.25]);
    Ok(())
}

#[test]
fn zero_width_slots_are_still_tracked() -> Result<(), PlainError> {
    let mut store = FlatStore::new(Plain::<f32>::new(0));
    insert(&mut store, &[1, 2], &[])?;
    remove(&mut store, &[1])?;
    insert(&mut store, &[3], &[])?;
    check_slots(&store);
    assert_eq!(store.slot_of[&PointId::new(3)], 0);
    assert!(read(&store, &[2, 3])?.is_empty());
    assert!(matches!(
        read(&store, &[1]),
        Err(FlatStoreError::UnknownPoint(_))
    ));
    Ok(())
}

#[test]
fn broken_bookkeeping_is_reported_instead_of_panicking() -> Result<(), PlainError> {
    let mut store = FlatStore::new(Plain::<f32>::new(2));
    insert(&mut store, &[1], &[1.0, 1.0])?;
    let id = PointId::new(1);
    // Point the slot lookup past the end of the stored rows.
    store.slot_of.insert(id, 99);
    assert!(matches!(read(&store, &[1]), Err(FlatStoreError::Inconsistent(p)) if p == id));
    Ok(())
}
