/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use diskann_utils::views::block_transposed::{self, BlockTransposedMut};

// Verify that `block_transposed::Mut` is invariant in its element type `T`.
fn bad<'long, 'short, 'a>(
    v: block_transposed::Mut<'a, &'long u8, 4, 2>,
) -> block_transposed::Mut<'a, &'short u8, 4, 2>
where
    'long: 'short,
{
    v
}

fn main() {
    let b = 0u8;
    let mut m = block_transposed::Owned::<&u8, 4, 2>::try_from_element(4, 3, &b).unwrap();
    let _ = bad(m.as_view_mut());
}
