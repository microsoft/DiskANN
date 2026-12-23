/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Where the index runs work that can proceed in parallel.

use std::num::NonZeroUsize;

use diskann_utils::views::rowmajor::{self, Matrix};
#[cfg(feature = "rayon")]
use rayon::iter::{IntoParallelIterator, ParallelIterator};

/// Where the index routes rows and plans list maintenance: on the calling thread, or across a
/// thread pool. Both only read the index; every change is committed on the calling thread.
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
    /// Apply `f` to each index in `0..n` and return the results in index order, or the error of
    /// the first failing index.
    pub(crate) fn try_map<T, E, F>(self, n: usize, f: F) -> Result<Vec<T>, E>
    where
        T: Send,
        E: Send,
        F: Fn(usize) -> Result<T, E> + Sync + Send,
    {
        match self {
            Self::Sequential => (0..n).map(f).collect(),
            #[cfg(feature = "rayon")]
            Self::Rayon => {
                // Collect every result first: collecting into a `Result` directly would report
                // whichever error Rayon met first, not the first in index order.
                let results: Vec<_> = (0..n).into_par_iter().map(f).collect();
                results.into_iter().collect()
            }
        }
    }

    /// Divide `rows` into consecutive windows of `size` rows, the last possibly shorter, and apply
    /// `f` to each. Return the concatenated results in row order, or the error of the first
    /// failing window.
    ///
    /// No window is empty, so `f` is never called if there are no rows. `f` may return any number
    /// of results for a window.
    pub(crate) fn try_map_windows<I, T, E, F>(
        self,
        rows: rowmajor::Ref<'_, I>,
        size: NonZeroUsize,
        f: F,
    ) -> Result<Vec<T>, E>
    where
        I: Sync,
        T: Send,
        E: Send,
        F: Fn(rowmajor::Ref<'_, I>) -> Result<Vec<T>, E> + Sync + Send,
    {
        let windows: Vec<_> = match self {
            Self::Sequential => rows.window_iter(size).map(f).collect::<Result<_, _>>(),
            #[cfg(feature = "rayon")]
            Self::Rayon => {
                // As in `try_map`, collect every result first to report the first error in order.
                let results: Vec<_> = rows.par_window_iter(size.get()).map(f).collect();
                results.into_iter().collect()
            }
        }?;

        Ok(windows.into_iter().flatten().collect())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::{thread, time::Duration};

    use super::*;

    /// Every variant, for tests that must hold wherever the work runs.
    pub(crate) const EVERY: &[Parallelism] = &[
        Parallelism::Sequential,
        #[cfg(feature = "rayon")]
        Parallelism::Rayon,
    ];

    #[test]
    fn results_keep_index_order() {
        for &parallelism in EVERY {
            let squares = parallelism.try_map(100, |i| Ok::<_, ()>(i * i));
            let expected = (0..100).map(|i| i * i).collect();
            assert_eq!(squares, Ok(expected), "{parallelism:?}");
        }
    }

    #[test]
    fn windows_cover_every_row_once_in_order() {
        let size = NonZeroUsize::new(4).unwrap();
        for &parallelism in EVERY {
            for n in [0, 1, 4, 5, 8, 11] {
                let data: Vec<usize> = (0..n).collect();
                let rows = rowmajor::Ref::column_vector(&data);
                // Pair each row with its window's length: all are full but the last.
                let got = parallelism.try_map_windows(rows, size, |window| {
                    let len = window.nrows();
                    Ok::<_, ()>(window.rows().map(|row| (row[0], len)).collect())
                });
                let full = n - n % 4;
                let expected = (0..n)
                    .map(|i| (i, if i < full { 4 } else { n % 4 }))
                    .collect();
                assert_eq!(got, Ok(expected), "{parallelism:?}, n = {n}");
            }
        }
    }

    #[test]
    fn the_first_failure_in_index_order_is_reported() {
        // Index 5 is slow to fail, so under Rayon indices 17 and 40 fail first; index 5's error
        // is still the one reported.
        for &parallelism in EVERY {
            let result = parallelism.try_map(100, |i| match i {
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
