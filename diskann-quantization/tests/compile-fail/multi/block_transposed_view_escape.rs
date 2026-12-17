/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use diskann_quantization::multi_vector::{BlockTransposed, BlockTransposedRef};

fn escape<'a>() -> BlockTransposedRef<'a, f32, 4, 2> {
    let matrix = BlockTransposed::try_new(5, 3).unwrap();
    matrix.as_view()
}

fn main() {
    let _ = escape();
}
