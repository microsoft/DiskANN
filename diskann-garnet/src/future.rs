/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::{
    future::Future,
    pin::pin,
    task::{Context, Poll, Waker},
};

/// Call [`std::future::Future::poll`] once on `future` and return the result.
///
/// This can be used within this crate since the in-memory index is entirely synchronous
/// and `diskann` does not introduce its own asynchronisity.
///
/// # Panics
///
/// Panics if the single poll does not return [`std::task::Poll::Ready`].
pub(crate) fn poll_once<F>(future: F) -> F::Output
where
    F: Future,
{
    let mut cx = Context::from_waker(Waker::noop());
    match pin!(future).poll(&mut cx) {
        Poll::Ready(v) => v,
        Poll::Pending => panic!("a non-synchronous future was polled"),
    }
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn returns_ready_output() {
        let value = String::from("ready");
        let mut polled = false;

        let output = poll_once(async {
            polled = true;
            value.as_str()
        });

        assert_eq!(output, "ready");
        assert!(polled);
    }

    #[test]
    #[should_panic(expected = "a non-synchronous future was polled")]
    fn panics_on_pending_without_repolling() {
        let mut polls = 0;

        poll_once(std::future::poll_fn(|_| {
            polls += 1;
            assert_eq!(polls, 1, "future must only be polled once");
            Poll::<()>::Pending
        }));
    }
}
