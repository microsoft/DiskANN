/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! A polyfill for the standard library's `DropGuard`, which can be used once the MSRV
//! becomes 1.100.

use std::{
    mem::ManuallyDrop,
    ops::{Deref, DerefMut},
};

/// Wrap a value and run a closure when dropped.
///
/// This is useful for quickly creating destructors inline.
pub(crate) struct DropGuard<T, F>
where
    F: FnOnce(T),
{
    inner: ManuallyDrop<T>,
    f: ManuallyDrop<F>,
}

impl<T, F> DropGuard<T, F>
where
    F: FnOnce(T),
{
    /// Create a new instance of `DropGuard`.
    #[must_use]
    pub const fn new(inner: T, f: F) -> Self {
        Self {
            inner: ManuallyDrop::new(inner),
            f: ManuallyDrop::new(f),
        }
    }

    /// Consumes the `DropGuard`, returning the wrapped value.
    ///
    /// This will not execute the closure. It is typically preferred to call
    /// this function instead of `mem::forget` because it will return the stored
    /// value and drop variables captured by the closure instead of leaking their
    /// owned resources.
    #[inline]
    pub fn dismiss(guard: Self) -> T {
        // First we ensure that dropping the guard will not trigger
        // its destructor
        let mut guard = ManuallyDrop::new(guard);

        // Next we manually read the stored value from the guard.
        //
        // SAFETY: this is safe because we've taken ownership of the guard.
        let value = unsafe { ManuallyDrop::take(&mut guard.inner) };

        // Finally we drop the stored closure. We do this *after* having read
        // the value, so that even if the closure's `drop` function panics,
        // unwinding still tries to drop the value.
        //
        // SAFETY: this is safe because we've taken ownership of the guard.
        unsafe { ManuallyDrop::drop(&mut guard.f) };
        value
    }
}

impl<T, F> Deref for DropGuard<T, F>
where
    F: FnOnce(T),
{
    type Target = T;

    fn deref(&self) -> &T {
        &self.inner
    }
}

impl<T, F> DerefMut for DropGuard<T, F>
where
    F: FnOnce(T),
{
    fn deref_mut(&mut self) -> &mut T {
        &mut self.inner
    }
}

impl<T, F> Drop for DropGuard<T, F>
where
    F: FnOnce(T),
{
    fn drop(&mut self) {
        // SAFETY: `DropGuard` is in the process of being dropped.
        let inner = unsafe { ManuallyDrop::take(&mut self.inner) };

        // SAFETY: `DropGuard` is in the process of being dropped.
        let f = unsafe { ManuallyDrop::take(&mut self.f) };

        f(inner);
    }
}

impl<T, F> std::fmt::Debug for DropGuard<T, F>
where
    T: std::fmt::Debug,
    F: FnOnce(T),
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&**self, f)
    }
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drop_guard_drop() {
        let mut on_drop = None;
        {
            let mut guard = DropGuard::new(String::from("hello"), |s| on_drop = Some(s));
            assert_eq!(&**guard, "hello");
            assert_eq!(
                format!("{:?}", guard),
                format!("{:?}", String::from("hello"))
            );
            guard.push_str(" world");

            assert_eq!(&**guard, "hello world");
        }

        assert_eq!(on_drop.unwrap(), "hello world");
    }

    #[test]
    fn drop_guard_dismiss() {
        let mut on_drop = None;
        {
            let mut guard = DropGuard::new(String::from("hello"), |s| on_drop = Some(s));
            guard.push_str(" world");

            assert_eq!(&**guard, "hello world");
            let s = DropGuard::dismiss(guard);

            assert_eq!(s, "hello world");
        }

        assert!(on_drop.is_none());
    }
}
