/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! A synchronous, Rayon-based version of [`crate::search`].
//!
//! A large difference between this and the asynchronous API is the execution model.
//! The searcher is passed by value and partitioned across multiple threads with
//! [`Search::split_at`]. Each partition is searched through a mutable reference, which allows,
//! amongst other things, in-place operation on mutable slices.
//!
//! Additionally, `Search` is not required to be `'static`.

use std::num::NonZeroUsize;

use diskann::{ANNResult, graph, utils::async_tools};
use diskann_benchmark_runner::utils::MicroSeconds;
use diskann_utils::{
    future::AsyncFriendly,
    views::rowmajor::{self, MatrixMut},
};
use rayon::iter::{IntoParallelRefMutIterator, ParallelIterator};

use crate::{
    internal,
    search::{
        Aggregate, Id, IdCount, Run, SearchResults,
        api::{BatchResultsInner, SearchResultsInner},
        ids::{Bounded, ResultIdsInner},
    },
};

/// The core search API for approximate nearest neighbor searches.
///
/// This uses a model where queries are stored internally and identified by their
/// index. Queries are numbered from `0` to `N-1` where `N = Search::num_queries()`
/// is the total number of queries.
///
/// This trait is used in conjunction with [`search`] and [`search_all`]. See the
/// documentation of those methods for more details.
pub trait Search: Send + Sized {
    /// The identifier for the type returned by search. These are canonically the
    /// unique IDs associated with indexed vectors.
    type Id: Id;

    /// Custom input search parameters.
    type Parameters: Sync + Clone;

    /// Custom output parameters. This augments the standard metrics collected by
    /// [`search`] and allows implementation-specific data to be returned.
    type Output: AsyncFriendly;

    /// The number of queries that can be searched. The machinery in [`search`] and
    /// [`search_all`] will invoke [`Search::search`] for each index in `0..N` where
    /// `N` is the returned value of this method.
    fn num_queries(&self) -> usize;

    /// Provide a hint for the number of IDs returned for each query. This is used to
    /// optimize internal buffer allocations.
    fn id_count(&self, parameters: &Self::Parameters) -> IdCount;

    /// Perform a search for the query identified by `index` using `parameters`. The
    /// results must be written into `buffer`. Customized output is returned.
    fn search<O>(
        &mut self,
        parameters: &Self::Parameters,
        buffer: &mut O,
        index: usize,
    ) -> ANNResult<Self::Output>
    where
        O: graph::SearchOutputBuffer<Self::Id> + Send;

    /// Divide the searcher into two at an index.
    ///
    /// The first will search over the queries in positions `[0, mid)` (excluding `mid`
    /// itself) and the second will contain all queries in positions
    /// `[mid, self.num_queries())` (excluding `num_queries` itself).
    ///
    /// Both returned searches should keep the same query order and number their queries
    /// beginning at 0. Either may be empty.
    ///
    /// It may be assumed that `mid <= self.num_queries()`.
    fn split_at(self, mid: usize) -> ANNResult<(Self, Self)>;
}

/// Construct a [`Search`] to be further partitioned for multi-threaded work.
///
/// This is used in the grouped search methods [`search_all`] and [`search_all_with`].
pub trait MakeSearch {
    /// See: [`Search::Id`].
    type Id: Id;

    /// See: [`Search::Parameters`].
    type Parameters: Sync + Clone;

    /// See: [`Search::Output`].
    type Output: AsyncFriendly;

    /// The type of the [`Search`] created.
    type Search<'a>: Search<Id = Self::Id, Parameters = Self::Parameters, Output = Self::Output>
    where
        Self: 'a;

    /// Create a new [`Search`].
    ///
    /// Each time this is called, the yielded searcher should be ready to search the full
    /// workload again so that multiple repetitions of search yield meaningful results.
    fn make_search(&mut self) -> Self::Search<'_>;
}

///////////////
// Interface //
///////////////

/// Perform a search using the provided [`Search`]. Argument `parameters` will be provided
/// to each invocation of [`Search::search`]. The search will be parallelized into `ntasks`
/// tasks and run in the enclosing [`rayon::ThreadPool`]. Use [`rayon::ThreadPool::install`]
/// to select a pool, otherwise the global threadpool will be used.
///
/// The returned results will have querywise correspondence with the original queries as
/// described in the documentation of [`SearchResults`].
///
/// Partitioning via [`Search::split_at`] is not timed.
///
/// # See Also
///
/// [`search_all`], [`search_all_with`].
pub fn search<S>(
    search: S,
    parameters: &S::Parameters,
    ntasks: NonZeroUsize,
) -> anyhow::Result<SearchResults<S::Id, S::Output>>
where
    S: Search,
{
    // Partition the searcher.
    let mut current = search;
    let mut searchers = Vec::new();
    for range in async_tools::PartitionIter::new(current.num_queries(), ntasks) {
        let (first, rest) = current.split_at(range.len())?;
        searchers.push(Bundle::new(first, parameters));
        current = rest;
    }

    // Run search over the partitions.
    let mut inner: Vec<_> = searchers
        .iter_mut()
        .map(|x| -> &mut dyn SearchInner<S::Id> { x })
        .collect();

    let results = search_inner(&mut inner)?;
    Ok(SearchResults::new(results))
}

/// Perform [batch search](crate::search#batch-execution) on searchers generated by `factory`
/// with `parameters`. Each search point is run sequentially in its own [`rayon::ThreadPool`].
/// Each [`Search`] yielded may mutably borrow state from `factory`. A new searcher is
/// created for each repetition.
///
/// # See Also
///
/// [`search`], [`search_all_with`].
pub fn search_all<S, Itr, A>(
    factory: S,
    parameters: Itr,
    aggregator: A,
) -> anyhow::Result<Vec<A::Output>>
where
    S: MakeSearch,
    Itr: IntoIterator<Item = Run<S::Parameters>>,
    A: Aggregate<S::Parameters, S::Id, S::Output>,
{
    search_all_with(factory, parameters, aggregator, identity)
}

fn identity<T>(x: T) -> T {
    x
}

/// Perform [batch search](crate::search#batch-execution) on searchers generated by `factory`
/// with `parameters`. Each search point is run sequentially in its own [`rayon::ThreadPool`].
/// Each [`Search`] yielded may mutably borrow state from `factory`. A new searcher is
/// created for each repetition.
///
/// Each [`rayon::ThreadPoolBuilder`] will be provided to `on_builder` before construction.
/// The thread count will already be initialized from the corresponding [`Run`].
///
/// # See Also
///
/// [`search`], [`search_all`].
pub fn search_all_with<S, Itr, A>(
    mut factory: S,
    parameters: Itr,
    mut aggregator: A,
    mut on_builder: impl FnMut(rayon::ThreadPoolBuilder) -> rayon::ThreadPoolBuilder,
) -> anyhow::Result<Vec<A::Output>>
where
    S: MakeSearch,
    Itr: IntoIterator<Item = Run<S::Parameters>>,
    A: Aggregate<S::Parameters, S::Id, S::Output>,
{
    let mut output = Vec::new();
    for run in parameters {
        let pool = crate::rayon::runtime_with(run.setup().threads, &mut on_builder)?;

        let reps: usize = run.setup().reps.into();
        let raw = (0..reps)
            .map(|_| -> anyhow::Result<_> {
                let searcher = factory.make_search();
                let parameters = run.parameters();
                let num_tasks = run.setup().tasks;

                pool.install(move || search(searcher, parameters, num_tasks))
            })
            .collect::<anyhow::Result<Vec<_>>>()?;

        output.push(aggregator.aggregate(run, raw)?);
    }

    Ok(output)
}

///////////
// Inner //
///////////

/// The inner search method is only parameterized by the ID type to minimize monomorphization.
fn search_inner<I>(search: &mut [&mut dyn SearchInner<I>]) -> anyhow::Result<BatchResultsInner<I>>
where
    I: Id,
{
    let start = std::time::Instant::now();
    let task_results = search
        .par_iter_mut()
        .map(|s| -> anyhow::Result<_> { Ok(s.search_batch()?) })
        .collect::<anyhow::Result<_>>()?;

    let end_to_end_latency: MicroSeconds = start.elapsed().into();
    Ok(BatchResultsInner::new(end_to_end_latency, task_results))
}

trait SearchInner<I>: Send
where
    I: Id,
{
    fn search_batch(&mut self) -> ANNResult<SearchResultsInner<I>>;
}

#[derive(Debug)]
struct Bundle<'a, T>
where
    T: Search,
{
    search: T,
    parameters: &'a T::Parameters,
}

impl<'a, T> Bundle<'a, T>
where
    T: Search,
{
    fn new(search: T, parameters: &'a T::Parameters) -> Self {
        Self { search, parameters }
    }

    fn search_batch_fixed(
        &mut self,
        num_ids: NonZeroUsize,
    ) -> ANNResult<SearchResultsInner<T::Id>> {
        let len = self.search.num_queries();
        let mut lengths = Vec::with_capacity(len);
        let mut ids = rowmajor::Owned::try_from_fn(len, num_ids.into(), |_| T::Id::default())?;

        let mut latencies = Vec::<MicroSeconds>::with_capacity(len);
        let mut outputs = Vec::<T::Output>::with_capacity(len);

        for (position, ids) in ids.rows_mut().enumerate() {
            let mut buffer = internal::buffer::Buffer::slice(ids);

            let start = std::time::Instant::now();
            let output = self.search.search(self.parameters, &mut buffer, position)?;
            lengths.push(buffer.current_len());

            latencies.push(start.elapsed().into());
            outputs.push(output);
        }

        Ok(SearchResultsInner::new_sync::<T>(
            ResultIdsInner::Fixed(Bounded::new(ids, lengths)),
            latencies,
            outputs,
        ))
    }

    fn search_batch_dynamic(
        &mut self,
        hint: Option<NonZeroUsize>,
    ) -> ANNResult<SearchResultsInner<T::Id>> {
        let len = self.search.num_queries();

        let mut ids = Vec::with_capacity(len);
        let mut latencies = Vec::<MicroSeconds>::with_capacity(len);
        let mut outputs = Vec::<T::Output>::with_capacity(len);

        let hint = hint.map(|i| i.into()).unwrap_or(0);

        for position in 0..len {
            let mut these_ids = Vec::with_capacity(hint);
            let mut buffer = internal::buffer::Buffer::vector(&mut these_ids);

            let start = std::time::Instant::now();
            let output = self.search.search(self.parameters, &mut buffer, position)?;
            latencies.push(start.elapsed().into());

            ids.push(these_ids);
            outputs.push(output);
        }

        Ok(SearchResultsInner::new_sync::<T>(
            ResultIdsInner::Dynamic(ids),
            latencies,
            outputs,
        ))
    }
}

impl<S> SearchInner<S::Id> for Bundle<'_, S>
where
    S: Search,
{
    fn search_batch(&mut self) -> ANNResult<SearchResultsInner<S::Id>> {
        match self.search.id_count(self.parameters) {
            IdCount::Fixed(num_ids) => self.search_batch_fixed(num_ids),
            IdCount::Dynamic(hint) => self.search_batch_dynamic(hint),
        }
    }
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;

    use std::marker::PhantomData;

    use diskann::neighbor::Neighbor;

    use crate::search::Setup;

    fn hash(x: usize) -> usize {
        use std::hash::{Hash, Hasher};

        let mut hasher = std::hash::DefaultHasher::new();
        x.hash(&mut hasher);
        hasher.finish() as usize
    }

    const DYNAMIC_UNBOUNDED_LIMIT: usize = 10;

    fn count_upper_bound(count: IdCount) -> usize {
        match count {
            IdCount::Fixed(value) => value.get(),
            IdCount::Dynamic(_) => DYNAMIC_UNBOUNDED_LIMIT,
        }
    }

    // Create a vector of the number of IDs to populate for each query.
    fn make_counts(count: IdCount, num_queries: usize) -> Vec<usize> {
        match count {
            IdCount::Fixed(fixed) => vec![fixed.get(); num_queries],
            IdCount::Dynamic(_) => (0..num_queries)
                .map(|q| hash(q) % DYNAMIC_UNBOUNDED_LIMIT)
                .collect(),
        }
    }

    #[derive(Debug)]
    struct Searcher<'a> {
        // The number of times a particular slot has been visited.
        calls: &'a mut [usize],
        // The number of items to return.
        counts: &'a [usize],
        // The IdCount to return.
        id_count: IdCount,
        // The base query index.
        //
        // This is used to ensure that queries are uniquely identified.
        start: usize,

        _not_send: PhantomData<std::cell::Cell<()>>,
    }

    impl<'a> Searcher<'a> {
        fn new(calls: &'a mut [usize], counts: &'a [usize], id_count: IdCount) -> Self {
            let upper_bound = count_upper_bound(id_count);
            assert!(counts.iter().all(|&c| c <= upper_bound));
            Self::new_split(calls, counts, id_count, 0)
        }

        fn new_split(
            calls: &'a mut [usize],
            counts: &'a [usize],
            id_count: IdCount,
            start: usize,
        ) -> Self {
            Self {
                calls,
                counts,
                id_count,
                start,
                _not_send: PhantomData,
            }
        }
    }

    impl Search for Searcher<'_> {
        type Id = usize;
        type Parameters = usize;
        type Output = usize;

        fn num_queries(&self) -> usize {
            self.counts.len()
        }

        fn id_count(&self, _: &usize) -> IdCount {
            self.id_count
        }

        fn search<O>(
            &mut self,
            base: &usize,
            buffer: &mut O,
            index: usize,
        ) -> ANNResult<Self::Output>
        where
            O: graph::SearchOutputBuffer<Self::Id> + Send,
        {
            let count = self.counts[index];
            let set = buffer.extend(
                (0..count).map(|i| Neighbor::new(i + self.start + index + *base, i as f32)),
            );
            assert_eq!(set, count);
            self.calls[index] += 1;
            Ok(self.start + index + *base)
        }

        fn split_at(self, mid: usize) -> ANNResult<(Self, Self)> {
            let (calls_lo, calls_hi) = self.calls.split_at_mut(mid);
            let (counts_lo, counts_hi) = self.counts.split_at(mid);

            Ok((
                Self::new_split(calls_lo, counts_lo, self.id_count, self.start),
                Self::new_split(calls_hi, counts_hi, self.id_count, self.start + mid),
            ))
        }
    }

    #[derive(Debug)]
    struct Maker<'a> {
        calls: &'a mut [usize],
        counts: &'a [usize],
        id_count: IdCount,
    }

    impl<'a> Maker<'a> {
        fn new(calls: &'a mut [usize], counts: &'a [usize], id_count: IdCount) -> Self {
            Self {
                calls,
                counts,
                id_count,
            }
        }
    }

    impl MakeSearch for Maker<'_> {
        type Id = usize;
        type Parameters = usize;
        type Output = usize;
        type Search<'a>
            = Searcher<'a>
        where
            Self: 'a;

        fn make_search(&mut self) -> Self::Search<'_> {
            Searcher::new(self.calls, self.counts, self.id_count)
        }
    }

    fn check_calls(calls: &[usize], expected: usize) {
        for (i, calls) in calls.iter().enumerate() {
            assert_eq!(*calls, expected, "calls mismatch at index {}", i);
        }
    }

    fn check_results(counts: &[usize], base: usize, mut results: SearchResults<usize, usize>) {
        let num_queries = counts.len();

        assert_eq!(results.latencies().len(), num_queries);
        assert_eq!(results.latencies_mut().len(), num_queries);

        let rows = results.ids().as_rows();
        assert_eq!(rows.nrows(), num_queries);
        for (i, count) in counts.iter().enumerate() {
            let row = rows.row(i);
            assert_eq!(row.len(), *count, "incorrect length for output row {}", i);

            for (j, id) in row.iter().enumerate() {
                assert_eq!(
                    *id,
                    i + j + base,
                    "mismatch for query {} at position {}",
                    i,
                    j
                );
            }
        }

        let expected: Vec<_> = (0..num_queries).map(|q| q + base).collect();

        assert_eq!(results.output(), expected);

        let output = results.take_output();
        assert_eq!(output, expected);
    }

    // This test sweeps across a wide variety of threads, tasks, and behavior.
    //
    // We use hashing to generate deterministic but non-uniform results.
    #[test]
    fn test_search() {
        for num_queries in [3, 4, 5] {
            for num_threads in 1..6 {
                let pool = crate::rayon::runtime(NonZeroUsize::new(num_threads).unwrap()).unwrap();

                for num_tasks in 1..6 {
                    let num_tasks = NonZeroUsize::new(num_tasks).unwrap();
                    for id_count in [
                        IdCount::Fixed(NonZeroUsize::new(3).unwrap()),
                        IdCount::Dynamic(Some(NonZeroUsize::new(4).unwrap())),
                        IdCount::Dynamic(None),
                    ] {
                        let mut calls = vec![0usize; num_queries];
                        let counts = make_counts(id_count, num_queries);
                        let base = 7;

                        let results = pool
                            .install(|| {
                                search(
                                    Searcher::new(&mut calls, &counts, id_count),
                                    &base,
                                    num_tasks,
                                )
                            })
                            .unwrap();

                        check_calls(&calls, 1);
                        check_results(&counts, base, results);
                    }
                }
            }
        }
    }

    #[derive(Debug)]
    struct Aggregator<'a> {
        // The expected number of results per-query.
        counts: &'a [usize],
        // The runs that have been executed.
        //
        // We make sure they happen in iteration order.
        runs: &'a mut Vec<(usize, Setup)>,
    }

    impl<'a> Aggregator<'a> {
        fn new(counts: &'a [usize], runs: &'a mut Vec<(usize, Setup)>) -> Self {
            Self { counts, runs }
        }
    }

    impl Aggregate<usize, usize, usize> for Aggregator<'_> {
        type Output = (usize, Setup);

        fn aggregate(
            &mut self,
            run: Run<usize>,
            results: Vec<SearchResults<usize, usize>>,
        ) -> anyhow::Result<Self::Output> {
            assert_eq!(
                results.len(),
                run.setup().reps.get(),
                "the incorrect number of results was returned",
            );

            let base = *run.parameters();

            for result in results {
                check_results(self.counts, base, result);
            }

            self.runs.push((base, run.setup().clone()));
            Ok((base, run.setup().clone()))
        }
    }

    #[test]
    fn test_search_all() {
        let counts = [
            IdCount::Fixed(NonZeroUsize::new(3).unwrap()),
            IdCount::Dynamic(Some(NonZeroUsize::new(4).unwrap())),
            IdCount::Dynamic(None),
        ];

        let bases = [1, 7, 11];

        let reps = NonZeroUsize::new(2).unwrap();

        for id_count in counts {
            for num_queries in [3, 4, 5] {
                let mut expected = Vec::new();

                let iter: Vec<_> = itertools::iproduct!((1..6), (1..6), bases)
                    .map(|(threads, tasks, parameters)| {
                        let setup = Setup {
                            threads: NonZeroUsize::new(threads).unwrap(),
                            tasks: NonZeroUsize::new(tasks).unwrap(),
                            reps,
                        };

                        expected.push((parameters, setup.clone()));
                        Run::new(parameters, setup)
                    })
                    .collect();

                // `search_all`
                {
                    let mut aggregate = Vec::new();
                    let mut calls = vec![0usize; num_queries];
                    let counts = make_counts(id_count, num_queries);

                    let aggregator = Aggregator::new(&counts, &mut aggregate);

                    let results = search_all(
                        Maker::new(&mut calls, &counts, id_count),
                        iter.iter().cloned(),
                        aggregator,
                    )
                    .unwrap();

                    assert_eq!(results, expected);
                    assert_eq!(aggregate, expected);

                    check_calls(&calls, expected.len() * reps.get());
                }

                // `search_all_with`
                {
                    let mut aggregate = Vec::new();
                    let mut calls = vec![0usize; num_queries];
                    let counts = make_counts(id_count, num_queries);

                    let aggregator = Aggregator::new(&counts, &mut aggregate);

                    let mut builder_calls = 0usize;
                    let results = search_all_with(
                        Maker::new(&mut calls, &counts, id_count),
                        iter,
                        aggregator,
                        |b| {
                            builder_calls += 1;
                            b
                        },
                    )
                    .unwrap();

                    assert_eq!(results, expected);
                    assert_eq!(aggregate, expected);
                    assert_eq!(builder_calls, expected.len());

                    check_calls(&calls, expected.len() * reps.get());
                }
            }
        }
    }
}
