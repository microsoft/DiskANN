/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//--------------//
// Degree Stats //
//--------------//

/// Aggregate statistics about the degrees of nodes in a graph.
/// ```
/// use diskann::graph::stats::DegreeStats;
///
/// // Statistics can be constructed from iterators over `usize`.
/// let mut stats: DegreeStats = [1, 2, 3].into_iter().collect();
///
/// // They can also be built incrementally.
/// let mut other = DegreeStats::default();
/// other.extend([4, 5, 6].into_iter());
/// other.push(7);
///
/// // Finally, stats can be merged to support parallel accumulation.
/// stats.merge(&other);
///
/// assert_eq!(stats.maximum(), 7);
/// assert_eq!(stats.minimum(), 1);
/// assert_eq!(stats.sum(), 28);
/// assert_eq!(stats.count(), 7);
/// assert_eq!(stats.average(), 4.0);
/// assert_eq!(stats.count_less_than_two(), 1);
/// assert_eq!(stats.count_empty(), 0);
/// ```
#[derive(Debug, Clone)]
pub struct DegreeStats {
    /// The maximum adjacency list length.
    maximum: usize,
    /// The minimum adjacency list length.
    minimum: usize,
    /// The total number of edges observed.
    sum: usize,
    /// The total number of adjacency lists observed.
    count: usize,
    /// Counts for adjacency lists of length 0, 1, and 2
    histogram: [usize; 3],
}

impl DegreeStats {
    /// Construct a new stats with all values at their default.
    pub fn new() -> Self {
        Self {
            maximum: 0,
            minimum: usize::MAX,
            sum: 0,
            count: 0,
            histogram: [0; 3],
        }
    }

    /// Return the maximum value seen so far.
    ///
    /// Returns 0 if no values have been observed (`self.count() == 0`).
    pub fn maximum(&self) -> usize {
        self.maximum
    }

    /// Return the minimum value seen so far.
    ///
    /// Returns 0 if no values have been observed (`self.count() == 0`).
    pub fn minimum(&self) -> usize {
        if self.count() == 0 { 0 } else { self.minimum }
    }

    /// Return the sum of all values seen.
    ///
    /// This statistic saturates at `usize::MAX`.
    pub fn sum(&self) -> usize {
        self.sum
    }

    /// Return the number of values seen.
    ///
    /// This statistic saturates at `usize::MAX`.
    pub fn count(&self) -> usize {
        self.count
    }

    /// Return the average of values seen.
    ///
    /// Floating point conversion and division of [`Self::sum`] and [`Self::count`]. As such,
    /// this should be considered "best effort" with regards to numerical accuracy.
    /// If either counter saturates, this may no longer represent the actual average.
    ///
    /// Returns 0.0 if no values have been observed.
    pub fn average(&self) -> f64 {
        if self.count() == 0 {
            0.0
        } else {
            (self.sum as f64) / (self.count as f64)
        }
    }

    /// Return the number of values seen with a value less than 2.
    ///
    /// This statistic saturates at `usize::MAX`.
    pub fn count_less_than_two(&self) -> usize {
        self.histogram
            .into_iter()
            .take(2)
            .fold(0, |sum, i| sum.saturating_add(i))
    }

    /// Return the number of times 0 was observed.
    ///
    /// This statistic saturates at `usize::MAX`.
    pub fn count_empty(&self) -> usize {
        self.histogram[0]
    }

    /// Record `degree` to the rolling statistics.
    pub fn push(&mut self, degree: usize) {
        let Self {
            maximum,
            minimum,
            sum,
            count,
            histogram,
        } = self;

        *maximum = (*maximum).max(degree);
        *minimum = (*minimum).min(degree);
        *sum = (*sum).saturating_add(degree);
        *count = (*count).saturating_add(1);

        match degree {
            0 => histogram[0] = histogram[0].saturating_add(1),
            1 => histogram[1] = histogram[1].saturating_add(1),
            2 => histogram[2] = histogram[2].saturating_add(1),
            _ => {}
        }
    }

    /// Merge the statistics in `other` with `self`.
    pub fn merge(&mut self, other: &DegreeStats) {
        let Self {
            maximum,
            minimum,
            sum,
            count,
            histogram,
        } = self;

        (*maximum) = (*maximum).max(other.maximum);
        (*minimum) = (*minimum).min(other.minimum);
        (*sum) = (*sum).saturating_add(other.sum);
        (*count) = (*count).saturating_add(other.count);

        std::iter::zip(histogram.iter_mut(), other.histogram.iter())
            .for_each(|(s, o)| (*s) = (*s).saturating_add(*o));
    }
}

impl Default for DegreeStats {
    fn default() -> Self {
        Self::new()
    }
}

impl Extend<usize> for DegreeStats {
    fn extend<I>(&mut self, iter: I)
    where
        I: IntoIterator<Item = usize>,
    {
        iter.into_iter().for_each(|count| self.push(count))
    }
}

impl FromIterator<usize> for DegreeStats {
    fn from_iter<I>(iter: I) -> Self
    where
        I: IntoIterator<Item = usize>,
    {
        let mut me = Self::default();
        me.extend(iter);
        me
    }
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug)]
    struct Splat {
        maximum: usize,
        minimum: usize,
        sum: usize,
        count: usize,
        average: f64,
        count_less_than_two: usize,
        count_empty: usize,
    }

    impl Splat {
        fn new(stats: &DegreeStats) -> Self {
            Self {
                maximum: stats.maximum(),
                minimum: stats.minimum(),
                sum: stats.sum(),
                count: stats.count(),
                average: stats.average(),
                count_less_than_two: stats.count_less_than_two(),
                count_empty: stats.count_empty(),
            }
        }

        fn check(&self, stats: &DegreeStats) {
            let Self {
                maximum,
                minimum,
                sum,
                count,
                average,
                count_less_than_two,
                count_empty,
            } = self;

            let other = Self::new(stats);

            assert_eq!(*maximum, other.maximum);
            assert_eq!(*minimum, other.minimum);
            assert_eq!(*sum, other.sum);
            assert_eq!(*count, other.count);
            assert_eq!(*average, other.average);
            assert_eq!(*count_less_than_two, other.count_less_than_two);
            assert_eq!(*count_empty, other.count_empty);
        }
    }

    #[test]
    fn test_defaults() {
        let mut stats = DegreeStats::default();

        Splat {
            maximum: 0,
            minimum: 0,
            sum: 0,
            count: 0,
            average: 0.0,
            count_less_than_two: 0,
            count_empty: 0,
        }
        .check(&stats);

        stats.push(10);

        Splat {
            maximum: 10,
            minimum: 10,
            sum: 10,
            count: 1,
            average: 10.0,
            count_less_than_two: 0,
            count_empty: 0,
        }
        .check(&stats);
    }

    #[test]
    fn test_push() {
        let mut stats = DegreeStats::new();
        for degree in [2, 4, 4, 1] {
            stats.push(degree);
        }

        Splat {
            maximum: 4,
            minimum: 1,
            sum: 11,
            count: 4,
            average: 2.75,
            count_less_than_two: 1,
            count_empty: 0,
        }
        .check(&stats);

        stats.push(0);
        stats.push(0);

        Splat {
            maximum: 4,
            minimum: 0,
            sum: 11,
            count: 6,
            average: 11.0 / 6.0,
            count_less_than_two: 3,
            count_empty: 2,
        }
        .check(&stats);
    }

    #[test]
    fn test_extend_and_collect() {
        let mut stats: DegreeStats = [5, 2].into_iter().collect();
        stats.extend([0, 1, 2, 8]);

        let expected = Splat {
            maximum: 8,
            minimum: 0,
            sum: 18,
            count: 6,
            average: 3.0,
            count_less_than_two: 2,
            count_empty: 1,
        };
        expected.check(&stats);

        stats.extend([]);
        expected.check(&stats);
    }

    #[test]
    fn test_merge_empty() {
        let inputs: &[&[usize]] = &[&[], &[0, 2, 7], &[usize::MAX]];
        for degrees in inputs {
            let stats: DegreeStats = degrees.iter().copied().collect();
            let expected = Splat::new(&stats);

            let mut empty = DegreeStats::new();
            empty.merge(&stats);
            expected.check(&empty);

            let mut populated = stats;
            populated.merge(&DegreeStats::new());
            expected.check(&populated);
        }
    }

    #[test]
    fn test_merge_partitions() {
        let degrees = [9, 1, 0, 2, 4, 0, 1, 7];
        let expected = Splat {
            maximum: 9,
            minimum: 0,
            sum: 24,
            count: 8,
            average: 3.0,
            count_less_than_two: 4,
            count_empty: 2,
        };

        for split in 0..=degrees.len() {
            let mut left: DegreeStats = degrees[..split].iter().copied().collect();
            let right = degrees[split..].iter().copied().collect();
            left.merge(&right);
            expected.check(&left);
        }
    }

    #[test]
    fn test_sum_saturation() {
        let mut pushed = DegreeStats::new();
        pushed.push(usize::MAX);
        assert_eq!(pushed.minimum(), usize::MAX);
        pushed.extend([1, 0, 2]);

        let mut merged: DegreeStats = [usize::MAX].into_iter().collect();
        merged.merge(&[1, 0, 2].into_iter().collect());

        let expected = Splat {
            maximum: usize::MAX,
            minimum: 0,
            sum: usize::MAX,
            count: 4,
            average: usize::MAX as f64 / 4.0,
            count_less_than_two: 2,
            count_empty: 1,
        };
        expected.check(&pushed);
        expected.check(&merged);
    }

    #[test]
    fn test_counter_saturation() {
        let mut stats: DegreeStats = [0, 1, 2].into_iter().collect();
        for _ in 0..usize::BITS {
            let other = stats.clone();
            stats.merge(&other);
        }

        let expected = Splat {
            maximum: 2,
            minimum: 0,
            sum: usize::MAX,
            count: usize::MAX,
            average: 1.0,
            count_less_than_two: usize::MAX,
            count_empty: usize::MAX,
        };
        expected.check(&stats);

        for degree in 0..=2 {
            stats.push(degree);
            expected.check(&stats);
        }
    }
}
