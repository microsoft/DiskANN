/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Exercise the pre-migration API from a downstream crate.

#![expect(
    deprecated,
    reason = "these callers intentionally use the original public API"
)]

use diskann_quantization::multi_vector::{
    BlockTransposed, BlockTransposedMut, BlockTransposedRef, block_transposed,
};
use diskann_utils::{
    Reborrow,
    views::rowmajor::{self, Matrix, MatrixMut},
};

#[test]
fn packed_rows_still_yield_values_and_borrow_the_original_storage() {
    fn storage<'a>(view: BlockTransposedRef<'a, u8, 2, 2>) -> &'a [u8] {
        view.as_slice()
    }

    let input = rowmajor::Ref::try_from_data(&[1u8, 2, 3, 4, 5, 6, 7, 8, 9], 3, 3).unwrap();
    let mut packed = BlockTransposed::<u8, 2, 2>::try_from_matrix_view(input).unwrap();
    let mut view: BlockTransposedMut<'_, u8, 2, 2> = packed.as_view_mut();
    assert_eq!((view.nrows(), view.ncols()), (3, 3));
    assert_eq!((view.padded_nrows(), view.padded_ncols()), (4, 4));
    view.get_row_mut(2).unwrap().set(1, 42);
    assert_eq!(view.get_element(2, 1), 42);
    assert_eq!(packed[(2, 1)], 42);
    let row: block_transposed::Row<'_, u8, 2, 2> = packed.get_row(2).unwrap();
    assert_eq!(row.len(), 3);
    assert!(!row.is_empty());
    assert_eq!(row[1], 42);
    assert_eq!(row.get(3), None);
    let values: block_transposed::RowIter<'_, u8, 2, 2> = row.iter();
    assert!(values.eq([7, 42, 9]));
    assert_eq!(
        storage(packed.reborrow()),
        &[1, 2, 4, 5, 3, 0, 6, 0, 7, 42, 0, 0, 9, 0, 0, 0]
    );
    assert_eq!(packed.as_ptr().align_offset(64), 0);
}

#[test]
fn packed_block_views_borrow_the_same_full_and_partial_blocks() {
    fn tail<'a>(view: BlockTransposedRef<'a, u8, 2>) -> rowmajor::Ref<'a, u8> {
        view.remainder_block().unwrap()
    }

    let input = rowmajor::Ref::try_from_data(&[1u8, 2, 3, 4, 5, 6], 3, 2).unwrap();
    let mut packed = BlockTransposed::<u8, 2>::try_from_strided(input.into()).unwrap();
    assert_eq!(packed.full_blocks(), 1);
    assert_eq!(packed.num_blocks(), 2);
    assert_eq!(packed.remainder(), 1);
    packed.block_mut(0).row_mut(1)[0] = 12;
    packed
        .as_view_mut()
        .remainder_block_mut()
        .unwrap()
        .row_mut(0)[0] = 15;
    assert_eq!(packed.as_view().block(0).as_slice(), &[1, 3, 12, 4]);
    let last = tail(packed.as_view());
    assert_eq!(last.as_slice(), &[15, 0, 6, 0]);
    // SAFETY: The second physical block is the padded tail.
    assert_eq!(unsafe { packed.block_ptr_unchecked(1) }, last.as_ptr());
    assert_eq!(packed.get_element(2, 0), 15);
    assert!(BlockTransposed::<f32, 2>::try_new(usize::MAX, 1).is_err());
}

#[test]
fn legacy_views_share_the_owners_padded_storage() {
    type Packed = BlockTransposed<i32, 4, 2>;
    let mut packed = Packed::try_new(1, 3).unwrap();
    let ptr = packed.as_ptr();
    let mut view = packed.as_view_mut();
    view.as_mut_slice()[8] = 17;
    let shared = view.as_view();
    assert_eq!(shared.as_ptr(), ptr);
    assert_eq!((shared.group_size(), shared.pack_size()), (4, 2));
    assert_eq!(shared.padded_nrows(), Packed::const_group_size());
    assert_eq!(shared.get_row(0).unwrap()[2], 17);
    assert!(shared.get_row(1).is_none());
    assert_eq!(packed.as_slice()[8], 17);
}
