/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use diskann_utils::views::block_transposed::{self, BlockTransposed, BlockTransposedMut};

fn main() {
    let mut matrix = block_transposed::Owned::<f32, 4, 2>::try_new(5, 3).unwrap();
    let mut view = matrix.as_view_mut();
    let shared = view.as_view().into_slice();
    view.get_row_mut(0).unwrap().set(0, 1.0);
    println!("{shared:?}");
}
