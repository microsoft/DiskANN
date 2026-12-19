/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::sync::Arc;

use parking_lot::{Condvar, Mutex};

/// A simple single-producer, multi-consumer one-shot channel.
pub(crate) fn channel() -> (Sender, Receiver) {
    let sender = Sender::new();
    let receiver = sender.receiver();
    (sender, receiver)
}

#[derive(Debug)]
struct Channel {
    is_finished: Mutex<bool>,
    cv: Condvar,
}

/// The [`Sender`] side of a channel.
///
/// The channel is closed either when the `Sender` is dropped of explicitly closed via
/// [`Sender::finish`].
#[derive(Debug)]
pub(crate) struct Sender {
    channel: Arc<Channel>,
}

impl Sender {
    /// Create a new [`Sender`].
    pub(crate) fn new() -> Self {
        let channel = Channel {
            is_finished: Mutex::new(false),
            cv: Condvar::new(),
        };

        Self {
            channel: Arc::new(channel),
        }
    }

    /// Return a [`Receiver`] linked with this [`Sender`].
    ///
    /// All such receivers and be used to wait until this sender is closed.
    pub(crate) fn receiver(&self) -> Receiver {
        Receiver {
            channel: self.channel.clone(),
        }
    }

    /// Mark the sender as closed, alerting all receivers.
    pub(crate) fn finish(self) {
        // implemented in `Drop`.
    }

    /// Provide a best-guess at the number of waiting receivers.
    #[cfg(test)]
    pub(crate) fn estimate_number_of_receivers(&self) -> usize {
        // Subtract one for `self`.
        Arc::strong_count(&self.channel).saturating_sub(1)
    }
}

impl Drop for Sender {
    fn drop(&mut self) {
        *self.channel.is_finished.lock() = true;
        self.channel.cv.notify_all();
    }
}

/// A receiver to wait until a [`Sender`] is closed.
#[derive(Debug)]
pub(crate) struct Receiver {
    channel: Arc<Channel>,
}

impl Receiver {
    /// Block until this receiver's [`Sender`] is closed.
    ///
    /// If the sender is already closed, this function returns immediately.
    pub(crate) fn wait(self) {
        self.channel
            .cv
            .wait_while(&mut self.channel.is_finished.lock(), |is_finished| {
                !*is_finished
            })
    }
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn test_channel() {
        let (sender, receiver) = channel();
        let waiting = AtomicUsize::new(0);

        // Spawn a bunch of waiting threads and wait until most are ready.
        std::thread::scope(|s| {
            for _ in 0..10 {
                let receiver = sender.receiver();
                let waiting = &waiting;
                s.spawn(move || {
                    waiting.fetch_add(1, Ordering::Relaxed);
                    receiver.wait()
                });
            }

            while waiting.load(Ordering::Relaxed) < 5 {
                std::thread::yield_now();
            }

            sender.finish();
        });

        // Reaching this point means all spawned threads have completed, so all got woken
        // successfully.
        //
        // Make sure that waiting on a receiver to a finished channel returns.
        receiver.wait();
    }
}
