/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Operations on slices.

/// Insert `value` into a sorted, fixed-length slice, replacing its last element.
///
/// `is_less` must use the same ordering as the slice. The value is inserted after
/// existing equivalent elements. Returns the new last element.
///
/// Callers maintaining a bounded selection must first check that `value` is
/// strictly less than the last element; this function does not reject values.
///
/// # Panics
///
/// Panics if `values` is empty.
#[inline(always)]
pub fn insert_sorted<T: Copy>(
    values: &mut [T],
    value: T,
    mut is_less: impl FnMut(&T, &T) -> bool,
) -> T {
    let last = values.len() - 1;
    let mut slot = last;
    while slot > 0 && is_less(&value, &values[slot - 1]) {
        values[slot] = values[slot - 1];
        slot -= 1;
    }
    values[slot] = value;
    values[last]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn insertion_preserves_equivalent_elements_and_returns_the_new_cutoff() {
        let mut values = [(f32::INFINITY, 0); 3];
        let less = |a: &(f32, u32), b: &(f32, u32)| a.0 < b.0;
        assert_eq!(insert_sorted(&mut values, (-0.0, 5), less).0, f32::INFINITY);
        insert_sorted(values.as_mut_slice(), (0.0, 6), less);
        assert_eq!(insert_sorted(&mut values, (-1.0, 7), less), (0.0, 6));
        assert_eq!(values, [(-1.0, 7), (-0.0, 5), (0.0, 6)]);
        assert_eq!(values[1].0.to_bits(), (-0.0f32).to_bits());
        assert_eq!(values[2].0.to_bits(), 0.0f32.to_bits());
    }

    #[test]
    fn insertion_supports_descending_order_and_single_element_selections() {
        let mut values = [8, 5, 1];
        assert_eq!(insert_sorted(&mut values, 6, |a, b| a > b), 5);
        assert_eq!(values, [8, 6, 5]);
        let mut single = [1];
        assert_eq!(insert_sorted(&mut single, 2, |a, b| a > b), 2);
        assert_eq!(single, [2]);
    }
}
