/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::{
    fmt,
    num::NonZeroUsize,
    ops::{Deref, DerefMut},
};

use serde::{Deserialize, Deserializer, Serialize};

/// A collection of items that is guaranteed to be non-empty.
///
/// Deserializes from a non-empty sequence and serializes as an ordinary sequence.
///
/// ```
/// use diskann_benchmark_runner::utils::NonEmpty;
///
/// let mut values = NonEmpty::try_from(vec![3, 1, 2])?;
/// values.sort();
/// assert_eq!(values.as_slice(), &[1, 2, 3]);
/// assert_eq!(values.nonzero_len().get(), 3);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// Infallible conversion from non-empty arrays is supported as well.
///
/// ```
/// use diskann_benchmark_runner::utils::NonEmpty;
///
/// let mut values = NonEmpty::from([3, 1, 2]);
/// values.sort();
/// assert_eq!(values.as_slice(), &[1, 2, 3]);
/// assert_eq!(values.nonzero_len().get(), 3);
/// ```
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(transparent)]
pub struct NonEmpty<T>(Vec<T>);

impl<T> NonEmpty<T> {
    /// Construct a new [`NonEmpty`] containing just `value`.
    pub fn new(value: T) -> Self {
        Self(vec![value])
    }

    /// Add `value` to the end of the collection.
    pub fn push(&mut self, value: T) {
        self.0.push(value)
    }

    /// Consume `self`, returning the wrapped collection as a [`Vec`].
    pub fn into_vec(self) -> Vec<T> {
        self.0
    }

    /// View the contents as a slice.
    pub fn as_slice(&self) -> &[T] {
        &self.0
    }

    /// Borrow the contents without losing the non-empty guarantee.
    pub fn as_nonempty_slice(&self) -> Slice<'_, T> {
        Slice(&self.0)
    }

    /// View the contents as a mutable slice.
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.0
    }

    /// Return the length of the container.
    pub fn nonzero_len(&self) -> NonZeroUsize {
        self.as_nonempty_slice().nonzero_len()
    }
}

impl<T> TryFrom<Vec<T>> for NonEmpty<T> {
    type Error = Empty<T>;

    /// Returns the original vector wrapped in [`Empty`] if it is empty.
    fn try_from(value: Vec<T>) -> Result<Self, Self::Error> {
        if value.is_empty() {
            Err(Empty(value))
        } else {
            Ok(Self(value))
        }
    }
}

impl<T> Deref for NonEmpty<T> {
    type Target = [T];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl<T> DerefMut for NonEmpty<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.as_mut_slice()
    }
}

impl<T> IntoIterator for NonEmpty<T> {
    type Item = T;
    type IntoIter = std::vec::IntoIter<T>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.into_iter()
    }
}

impl<'a, T> IntoIterator for &'a NonEmpty<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

impl<'a, T> IntoIterator for &'a mut NonEmpty<T> {
    type Item = &'a mut T;
    type IntoIter = std::slice::IterMut<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.as_mut_slice().iter_mut()
    }
}

impl<'de, T> Deserialize<'de> for NonEmpty<T>
where
    T: Deserialize<'de>,
{
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        Self::try_from(Vec::<T>::deserialize(deserializer)?).map_err(serde::de::Error::custom)
    }
}

/// An empty vector rejected by [`NonEmpty::try_from`], retaining its allocation.
pub struct Empty<T>(Vec<T>);

impl<T> Empty<T> {
    /// Consumre `self`, returning the wrapped [`Vec`] from the failed construction.
    pub fn into_vec(self) -> Vec<T> {
        self.0
    }
}

impl<T> fmt::Debug for Empty<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Empty").finish_non_exhaustive()
    }
}

impl<T> fmt::Display for Empty<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("expected a non-empty sequence")
    }
}

impl<T> std::error::Error for Empty<T> {}

//-------//
// Slice //
//-------//

/// A borrowed slice with length at least one.
///
/// Converting a non-empty array reference or borrowing a [`NonEmpty`] is infallible.
/// Other slices are checked by [`Slice::try_from`].
///
/// ```
/// use diskann_benchmark_runner::utils::nonempty::Slice;
///
/// let values = [1, 2, 3];
/// let view = Slice::from(&values);
/// assert_eq!(view.into_iter().sum::<u32>(), 6);
/// assert_eq!(view.nonzero_len().get(), 3);
/// ```
///
/// Empty arrays cannot be converted infallibly:
///
/// ```compile_fail
/// use diskann_benchmark_runner::utils::nonempty::Slice;
///
/// let view = Slice::from(&[] as &[u32; 0]);
/// ```
#[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Slice<'a, T>(&'a [T]);

impl<'a, T> Slice<'a, T> {
    /// Return the underlying slice with its original borrow lifetime.
    pub fn as_slice(self) -> &'a [T] {
        self.0
    }

    /// Return the length of the slice.
    #[expect(clippy::expect_used, reason = "Constructors enforce non-emptiness.")]
    pub fn nonzero_len(self) -> NonZeroUsize {
        NonZeroUsize::new(self.0.len()).expect("Slice always contains at least one element")
    }
}

impl<T> Copy for Slice<'_, T> {}

impl<T> Clone for Slice<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, T> From<&'a NonEmpty<T>> for Slice<'a, T> {
    fn from(value: &'a NonEmpty<T>) -> Self {
        value.as_nonempty_slice()
    }
}

impl<'a, T> TryFrom<&'a [T]> for Slice<'a, T> {
    type Error = EmptySlice;

    fn try_from(value: &'a [T]) -> Result<Self, Self::Error> {
        if value.is_empty() {
            Err(EmptySlice)
        } else {
            Ok(Self(value))
        }
    }
}

impl<T> Deref for Slice<'_, T> {
    type Target = [T];

    fn deref(&self) -> &Self::Target {
        self.0
    }
}

impl<'a, T> IntoIterator for Slice<'a, T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }
}

impl<'a, T> IntoIterator for &Slice<'a, T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }
}

/// An empty slice rejected by [`Slice::try_from`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("expected a non-empty sequence")]
pub struct EmptySlice;

//--------------------//
// Fixed Sized Arrays //
//--------------------//

macro_rules! from_array {
    ($N:literal) => {
        impl<T> From<[T; $N]> for NonEmpty<T> {
            fn from(array: [T; $N]) -> Self {
                Self(array.into())
            }
        }

        impl<'a, T> From<&'a [T; $N]> for Slice<'a, T> {
            fn from(array: &'a [T; $N]) -> Self {
                Self(array)
            }
        }
    };
    ($($N:literal),+) => {
        $(from_array!($N);)+
    }
}

from_array!(1, 2, 3, 4, 5, 6, 7, 8, 9, 10);

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn empty_conversion_retains_allocation() {
        let values = Vec::<u32>::with_capacity(8);
        let pointer = values.as_ptr();
        let capacity = values.capacity();

        let error = NonEmpty::try_from(values).unwrap_err();
        assert_eq!(error.to_string(), "expected a non-empty sequence");
        let values = error.into_vec();
        assert!(values.is_empty());
        assert_eq!(values.as_ptr(), pointer);
        assert_eq!(values.capacity(), capacity);
    }

    #[test]
    fn nonempty_conversion_retains_allocation() {
        let values = vec![1, 2, 3];
        let pointer = values.as_ptr();
        let capacity = values.capacity();

        let values = NonEmpty::try_from(values).unwrap().into_vec();
        assert_eq!(values, [1, 2, 3]);
        assert_eq!(values.as_ptr(), pointer);
        assert_eq!(values.capacity(), capacity);
    }

    #[test]
    fn error_propagates_through_anyhow_without_element_debug() -> anyhow::Result<()> {
        struct Element(u32);

        fn convert(values: Vec<Element>) -> anyhow::Result<NonEmpty<Element>> {
            Ok(NonEmpty::try_from(values)?)
        }

        let values = Vec::<Element>::with_capacity(8);
        let pointer = values.as_ptr();
        let capacity = values.capacity();
        let error = match convert(values) {
            Ok(_) => anyhow::bail!("empty conversion unexpectedly succeeded"),
            Err(error) => error,
        };
        assert_eq!(error.to_string(), "expected a non-empty sequence");
        let mut values = error.downcast::<Empty<Element>>()?.into_vec();
        assert_eq!(values.as_ptr(), pointer);
        assert_eq!(values.capacity(), capacity);
        values.push(Element(42));
        assert_eq!(convert(values)?[0].0, 42);
        Ok(())
    }

    #[test]
    fn serde_rejects_empty_sequence() {
        let error = serde_json::from_value::<NonEmpty<u32>>(json!([])).unwrap_err();
        assert!(error.to_string().contains("expected a non-empty sequence"));
    }

    #[test]
    fn serde_round_trip() {
        for value in [json!([42]), json!([1, 2, 3])] {
            let values: NonEmpty<u32> = serde_json::from_value(value.clone()).unwrap();
            assert_eq!(serde_json::to_value(values).unwrap(), value);
        }
    }

    #[test]
    fn serde_requires_nonempty_field() {
        #[derive(Debug, Deserialize)]
        struct Input {
            values: NonEmpty<u32>,
        }

        let error = serde_json::from_value::<Input>(json!({})).unwrap_err();
        assert!(error.to_string().contains("missing field `values`"));
        let error = serde_json::from_value::<Input>(json!({ "values": [] })).unwrap_err();
        assert!(error.to_string().contains("expected a non-empty sequence"));
        let input: Input = serde_json::from_value(json!({ "values": [42] })).unwrap();
        assert_eq!(input.values.as_slice(), &[42]);
    }

    #[test]
    fn mutation_and_iteration_preserve_nonemptiness() {
        let mut singleton = NonEmpty::new(String::from("a"));
        singleton[0].push('b');
        assert_eq!(singleton.nonzero_len().get(), 1);
        assert_eq!(singleton.into_iter().collect::<Vec<_>>(), ["ab"]);

        let mut values = NonEmpty::try_from(vec![3, 1, 2]).unwrap();
        values.sort();
        for value in &mut values {
            *value *= 2;
        }
        assert_eq!(
            (&values).into_iter().copied().collect::<Vec<_>>(),
            [2, 4, 6]
        );
        assert_eq!(values.nonzero_len().get(), 3);
        assert_eq!(values.into_iter().collect::<Vec<_>>(), [2, 4, 6]);
    }

    #[test]
    fn slice_borrows_arrays_without_element_copy_or_clone() {
        struct Element(u32);

        let values = [Element(1), Element(2)];
        let view = Slice::from(&values);
        assert_eq!(view.as_slice().as_ptr(), values.as_ptr());
        assert_eq!(view.nonzero_len().get(), 2);
        assert_eq!(view[1].0, 2);
        assert_eq!(view.into_iter().map(|value| value.0).sum::<u32>(), 3);
        assert_eq!((&view).into_iter().map(|value| value.0).sum::<u32>(), 3);
        assert_eq!(view.into_iter().map(|value| value.0).sum::<u32>(), 3);
    }

    #[test]
    fn slice_borrows_nonempty_collection() {
        fn underlying<T>(view: Slice<'_, T>) -> &[T] {
            view.as_slice()
        }

        let values = NonEmpty::from([String::from("a"), String::from("b")]);
        let view = values.as_nonempty_slice();
        let converted = Slice::from(&values);
        assert_eq!(view, converted);
        assert_eq!(underlying(view).as_ptr(), values.as_slice().as_ptr());
        assert_eq!(
            view.iter().map(String::as_str).collect::<Vec<_>>(),
            ["a", "b"]
        );
    }

    #[test]
    fn slice_validates_borrowed_input() -> anyhow::Result<()> {
        fn convert<'a>(values: &[&'a str]) -> anyhow::Result<&'a str> {
            let view = Slice::try_from(values)?;
            Ok(view[0])
        }

        let error = Slice::<u32>::try_from([].as_slice()).unwrap_err();
        assert_eq!(error.to_string(), "expected a non-empty sequence");
        let error = convert(&[]).unwrap_err();
        assert!(error.downcast_ref::<EmptySlice>().is_some());

        let value = String::from("borrowed");
        let values = [value.as_str()];
        let view = Slice::try_from(values.as_slice())?;
        assert_eq!(view.as_slice().as_ptr(), values.as_ptr());
        assert_eq!(convert(&values)?, "borrowed");
        Ok(())
    }
}
