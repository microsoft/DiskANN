/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use diskann_utils::views::block_transposed::{self, BlockTransposed};

fn escape<'a>() -> block_transposed::Ref<'a, f32, 4, 2> {
    let matrix = block_transposed::Owned::try_new(5, 3).unwrap();
    matrix.as_view()
}

fn main() {
    let _ = escape();
}
