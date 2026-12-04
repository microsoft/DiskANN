/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Operations on slices.

/// Insert `value` into a sorted, fixed-length slice, replacing its last element.
///
/// `is_less` must use the same ordering as the slice. The value is inserted after
/// existing equivalent elements. Does nothing if `values` is empty.
///
/// Callers maintaining a bounded selection must first check that `value` is
/// strictly less than the last element; this function does not reject values.
#[inline(always)]
pub fn insert_sorted<T: Copy>(values: &mut [T], value: T, mut is_less: impl FnMut(&T, &T) -> bool) {
    let Some((mut target, prefix)) = values.split_last_mut() else {
        return;
    };
    for prev in prefix.iter_mut().rev() {
        if !is_less(&value, prev) {
            break;
        }
        *target = *prev;
        target = prev;
    }
    *target = value;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn insertion_preserves_equivalent_elements_and_updates_the_cutoff() {
        let mut values = [(f32::INFINITY, 0); 3];
        let less = |a: &(f32, u32), b: &(f32, u32)| a.0 < b.0;
        insert_sorted(&mut values, (-0.0, 5), less);
        assert_eq!(values.last().unwrap().0, f32::INFINITY);
        insert_sorted(values.as_mut_slice(), (0.0, 6), less);
        insert_sorted(&mut values, (-1.0, 7), less);
        assert_eq!(*values.last().unwrap(), (0.0, 6));
        assert_eq!(values, [(-1.0, 7), (-0.0, 5), (0.0, 6)]);
        assert_eq!(values[1].0.to_bits(), (-0.0f32).to_bits());
        assert_eq!(values[2].0.to_bits(), 0.0f32.to_bits());
    }

    #[test]
    fn insertion_supports_descending_order_single_element_and_empty_slices() {
        let mut values = [8, 5, 1];
        insert_sorted(&mut values, 6, |a, b| a > b);
        assert_eq!(values, [8, 6, 5]);
        let mut single = [1];
        insert_sorted(&mut single, 2, |a, b| a > b);
        assert_eq!(single, [2]);
        let mut empty: [i32; 0] = [];
        insert_sorted(&mut empty, 9, |a, b| a < b);
        assert_eq!(empty, []);
    }
}
