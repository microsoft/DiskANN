/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

////////////////
// SendFuture //
////////////////

/// A simplified type alias for `Future<Output = T> + Send`.
pub trait SendFuture<T>: core::future::Future<Output = T> + Send {}
impl<T, U> SendFuture<T> for U where U: core::future::Future<Output = T> + Send {}

///////////////////
// AsyncFriendly //
///////////////////

/// The bounds `Send + Sync + 'static` are often required by type parameters to make Futures
/// `Send + Sync + 'static`.
///
/// This trait bundles these into a single super-trait for convenience.
pub trait AsyncFriendly: Send + Sync + 'static {}
impl<T> AsyncFriendly for T where T: Send + Sync + 'static {}

////////////////
// AssertSend //
////////////////

/// If your future is not `Send` enough, try this.
///
/// Async functions (i.e., those with the keyword async) rely on type inference to
/// automatically derive `Send` and `Sync` bounds for the returned `Future`s. Unfortunately,
/// `rustc` seems to throw away quite a bit of information when building large futures like
/// we have in `diskann_async`, which can result in large futures failing to be `Send`
/// due to the bound on an inner `Future` being forgotten.
///
/// The [`AssertSend`] is a hack that helps `rustc` realize that interior `Future`s are
/// indeed `Send` and helps when proving the auto trait for larger `Future`s.
///
/// This is mainly helpful when async functions take closures.
pub trait AssertSend: core::future::Future {
    fn send(self) -> impl core::future::Future<Output = Self::Output> + Send
    where
        Self: Sized + Send,
    {
        self
    }
}

impl<T: core::future::Future> AssertSend for T {}

///////////
// boxit //
///////////

/// Type erase the provided future by boxing it.
///
/// This can potentially help with compilation time and future size bloat by factoring out
/// pieces of larger futures into opaque chunks.
pub fn boxit<'a, T>(
    fut: impl core::future::Future<Output = T> + Send + 'a,
) -> core::pin::Pin<Box<dyn core::future::Future<Output = T> + Send + 'a>> {
    Box::pin(fut)
}

///////////
// ready //
///////////

/// Evaluate `f` immediately and wrap its result in a [`std::future::Ready`].
#[inline]
pub fn ready<F, R>(f: F) -> std::future::Ready<R>
where
    F: FnOnce() -> R,
{
    std::future::ready(f())
}

//////////////////////
// poll_synchronous //
//////////////////////

/// Call [`std::future::Future::poll`] once on `future` with a no-op waker and return its
/// output.
///
/// This is intended for futures that are known to complete on their first poll, such as
/// `diskann` algorithms driven by providers whose accessors never suspend.
///
/// # Panics
///
/// Panics if the single poll returns [`std::task::Poll::Pending`].
#[inline]
#[track_caller]
#[expect(
    clippy::panic,
    reason = "this function is documented to panic on invalid futures"
)]
pub fn poll_synchronous<F>(future: F) -> F::Output
where
    F: std::future::Future,
{
    let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
    match std::future::Future::poll(std::pin::pin!(future), &mut cx) {
        std::task::Poll::Ready(v) => v,
        std::task::Poll::Pending => {
            std::hint::cold_path();
            panic!("a future returned `Pending` from `poll_synchronous`");
        }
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

        let output = poll_synchronous(async {
            polled = true;
            value.as_str()
        });

        assert_eq!(output, "ready");
        assert!(polled);
    }

    #[test]
    #[should_panic(expected = "a future returned `Pending` from `poll_synchronous`")]
    fn panics_on_pending_without_repolling() {
        let mut polls = 0;

        poll_synchronous(std::future::poll_fn(|_| {
            polls += 1;
            assert_eq!(polls, 1, "future must only be polled once");
            std::task::Poll::<()>::Pending
        }));
    }
}
