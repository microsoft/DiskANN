/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Where the index runs work that can proceed in parallel.

#[cfg(feature = "rayon")]
use rayon::iter::{IntoParallelRefIterator, ParallelIterator};

/// Where the index plans list maintenance: on the calling thread, or across a thread pool.
/// Planning only reads the index; every change is committed on the calling thread.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Parallelism {
    /// On the calling thread.
    #[default]
    Sequential,
    /// On Rayon's current thread pool. To choose a pool, make the index call inside the pool's
    /// `install`.
    #[cfg(feature = "rayon")]
    Rayon,
}

impl Parallelism {
    /// Apply `f` to every item and return the results in item order, or the error of the first
    /// failing item in that order.
    pub(crate) fn try_map<I, T, E, F>(self, items: &[I], f: F) -> Result<Vec<T>, E>
    where
        I: Sync,
        T: Send,
        E: Send,
        F: Fn(&I) -> Result<T, E> + Sync + Send,
    {
        match self {
            Self::Sequential => items.iter().map(f).collect(),
            #[cfg(feature = "rayon")]
            Self::Rayon => {
                // Collect every result first: collecting into a `Result` directly would report
                // whichever error Rayon met first, not the first in item order.
                let results: Vec<_> = items.par_iter().map(f).collect();
                results.into_iter().collect()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{thread, time::Duration};

    use super::*;

    const EVERY: &[Parallelism] = &[
        Parallelism::Sequential,
        #[cfg(feature = "rayon")]
        Parallelism::Rayon,
    ];

    #[test]
    fn results_keep_item_order() {
        let items: Vec<usize> = (0..100).collect();
        for &parallelism in EVERY {
            let squares = parallelism.try_map(&items, |&i| Ok::<_, ()>(i * i));
            let expected = items.iter().map(|i| i * i).collect();
            assert_eq!(squares, Ok(expected), "{parallelism:?}");
        }
    }

    #[test]
    fn the_first_failure_in_item_order_is_reported() {
        // Item 5 is slow to fail, so under Rayon items 17 and 40 fail first; item 5's error is
        // still the one reported.
        let items: Vec<usize> = (0..100).collect();
        for &parallelism in EVERY {
            let result = parallelism.try_map(&items, |&i| match i {
                5 => {
                    thread::sleep(Duration::from_millis(20));
                    Err(i)
                }
                17 | 40 => Err(i),
                _ => Ok(i),
            });
            assert_eq!(result, Err(5), "{parallelism:?}");
        }
    }
}
