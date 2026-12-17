/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use diskann_quantization::multi_vector::BlockTransposed;

fn main() {
    let mut matrix = BlockTransposed::<f32, 4, 2>::try_new(5, 3).unwrap();
    let mut view = matrix.as_view_mut();
    let shared = view.as_view().as_slice();
    view.get_row_mut(0).unwrap().set(0, 1.0);
    println!("{shared:?}");
}
