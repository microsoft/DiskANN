# Algorithm Overhaul

|                   |                   |
|-------------------|-------------------|
| **Authors**       | Mark Hildebrand   |
| **Contributors**  |                   |
| **Created**       | 2026-12-07        |
| **Updated**       | 2026-12-07        |

This PR embarks on a rather dramatic overhaul of our algorithm implementations. The core
themes of these changes are:

* The `diskann` crate should focus solely on algorithms and not provide "hooks" for lifecycle
  operations. In practice, these hooks are of limited use.
* Make algorithms easier to document in isolation.
* Reduce the number of dependencies required to invoke algorithms.

## Motivation

### Background

The architecture of DiskANN is something that happened incrementally, bridging older code
to new functionality. Much of the motivation behind the strategy/data-provider
based design was to bridge a testing gap with a database integration that otherwise lacked
independent testing capabilities. It was easier to use a "proof by similarity" for correctness
when access operations were simple calls like `get_vector`, `get_adjacency`, `compute_distance`, etc.
that could be tested in isolation. However, over time, it became apparent that such fine-grained
operations were insufficient - integrations needed coarser-grained operations for efficiency.
For example, in-memory indexes and Garnet can take advantage of prefetching operations, but
these only work when it is known ahead of time that a batch of data will be fetched.

Prefetching is not the only such operation. For the disk index, fetching just a single vector
is not an efficient operation. It only works on batches of vectors at a time.

Eventually, the scope of these increasingly complicated traits collapsed into `SearchAccessor`
(see [1067](https://github.com/microsoft/DiskANN/pull/1067)).

We are at the point where once again, the `DataProvider`/`Strategy` abstractions are causing
unnecessary complexity and are getting in the way of correct code. We will start with some
case studies supporting this claim.

#### Case Study: `Search`

All that search *really* needs is a [`SearchAccessor`](https://github.com/microsoft/DiskANN/blob/ad437bde67b37c6ff3a4cbb7b75e4fc322620a45/diskann/src/graph/glue.rs#L112-L254).
That is it. However, to currently use search, users need to implement:

* A [`DataProvider`](https://github.com/microsoft/DiskANN/blob/ad437bde67b37c6ff3a4cbb7b75e4fc322620a45/diskann/src/provider.rs#L122-L145).
* An [`ExecutionContext`](https://github.com/microsoft/DiskANN/blob/ad437bde67b37c6ff3a4cbb7b75e4fc322620a45/diskann/src/provider.rs#L67-L92).
* A `SearchAccessor`.
* A [`SearchStrategy`](https://github.com/microsoft/DiskANN/blob/ad437bde67b37c6ff3a4cbb7b75e4fc322620a45/diskann/src/graph/glue.rs#L575-L598) (with all its generic parameters, which cause no end of lifetime woes).
* Maybe a [`SearchPostProcess`](https://github.com/microsoft/DiskANN/blob/ad437bde67b37c6ff3a4cbb7b75e4fc322620a45/diskann/src/graph/glue.rs#L657-L679).

And then, they need to wrap it inside a [`DiskANNIndex`](https://github.com/microsoft/DiskANN/blob/ad437bde67b37c6ff3a4cbb7b75e4fc322620a45/diskann/src/graph/index.rs#L58-L66)
(with its inconvenient `DataProvider` structural bound) along with a
[`Config`](https://github.com/microsoft/DiskANN/blob/ad437bde67b37c6ff3a4cbb7b75e4fc322620a45/diskann/src/graph/config/mod.rs#L178-L216)
that incidentally is not used at all for search (outside of retrieving the maximum degree).

With the way these traits interact, it is currently
[extremely difficult](https://github.com/microsoft/DiskANN/blob/ad437bde67b37c6ff3a4cbb7b75e4fc322620a45/diskann-inmem/src/provider/mod.rs#L1057-L1102)
to simply pass a pre-built accessor to search.

* It cannot be passed in the `SearchStrategy` because strategies are taken by reference.
* It cannot be passed in the `query` because the query needs to be `Copy`.

Even the linked workaround requires an intermediate `FilteredAccessorRef` to kind of work.

For `diskann-inmem`, this makes it difficult or impossible to provide pre-acquired epoch
guards since doing so would require the use of the `Strategy` argument to hold such a guard.
If we expect the user to supply the `Strategy` arguments, this introduces a problem where
we now have to teach the user how to safely acquire one of these *and* deal with the
possibility that they provide one from a different `Provider`. If we want to handle this
internally, we still need to bring online the whole `DiskANNIndex` and work around its poor
API when we should just be able to use a `SearchAccessor` directly.

The in-memory index is not the only one with this problem. The disk index also requires a
surprisingly complicated dance to build its final accessor.

**Point**: Search should just require a `SearchAccessor`. And maybe a `SearchPostProcess`.

#### Case Study: `Insert`

In a concurrent context, insertion is surprisingly subtle. In an ideal world, an index would
receive an id/data pair, find room internally for this id/data pair, run the insertion
algorithm, and be done. When multiple threads and deletions are involved, there's more to
consider: insertion probably should also protect its `id/data` pair from concurrent deletion
or insertion until insertion is complete.

Our current mechanism for insert is:

* A `SearchAccessor` and [`PruneAccessor`](https://github.com/microsoft/DiskANN/blob/ad437bde67b37c6ff3a4cbb7b75e4fc322620a45/diskann/src/graph/glue.rs#L838-L919).
* An [`InsertStrategy`](https://github.com/microsoft/DiskANN/blob/ad437bde67b37c6ff3a4cbb7b75e4fc322620a45/diskann/src/graph/glue.rs#L921-L949).
* [`SetElement`](https://github.com/microsoft/DiskANN/blob/ad437bde67b37c6ff3a4cbb7b75e4fc322620a45/diskann/src/provider.rs#L261-L283)
  and an associated [`Guard`](https://github.com/microsoft/DiskANN/blob/ad437bde67b37c6ff3a4cbb7b75e4fc322620a45/diskann/src/provider.rs#L285-L308).

There are several issues with this:

`SetElement` does not take any meaningful external context (yes it takes an `ExecutionContext`,
but that's a very roundabout and inconvenient mechanism). In the case of `diskann-inmem`, we
would like inserts to be done while under some kind of write guard. The lack of any external
context means that its `set_element` currently exists outside of the EBR context, making
consistent snapshotting impossible. We could acquire a new guard internally, but that is wasteful.

The `Guard` trait is borderline impossible to use because of its `'static` requirement.
As such, it cannot simply borrow from the parent `DataProvider`, instead requiring it to be
embedded in an `Arc` to have any usability. The `'static` requirement, in turn, comes
from [`multi_insert`](https://github.com/microsoft/DiskANN/blob/ad437bde67b37c6ff3a4cbb7b75e4fc322620a45/diskann/src/graph/index.rs#L812-L818)
which attempts to use `tokio` to parallelize the calls to `SetElement`, which is quite
wasteful for implementations where `SetElement` is a no-op.

Even if these issues were addressed, that wouldn't solve all our problems. The Garnet integration
[has an additional](https://github.com/microsoft/DiskANN/blob/ad437bde67b37c6ff3a4cbb7b75e4fc322620a45/diskann-garnet/src/dyn_index.rs#L139)
guard for ID registration.

I don't think the answer here is more interacting traits to puzzle through. If we were able
to solve this issue, actually reasoning about the various lifetime and protection guards
would be intractable.

I propose we don't even try at the library level.

**Point**: If we make `diskann` focused on just implementing the algorithms and delegate
lifecycle responsibilities to the integration index, then the library gets simpler, the
integration can more easily do the correct thing without abstractions getting in the way,
and reasoning about lifecycles gets easier.

#### Case Study: Inplace Delete

Our [inplace delete](https://github.com/microsoft/DiskANN/blob/ad437bde67b37c6ff3a4cbb7b75e4fc322620a45/diskann/src/graph/index.rs#L1524-L1534)
algorithm currently has three discovery modes: one-hop, two-hop-and-one-hop, and visited-and-top-k.
The first two do not require the deleted vector to be present while the last one does.
This is incompatible with [many integrations](https://github.com/microsoft/DiskANN/blob/ad437bde67b37c6ff3a4cbb7b75e4fc322620a45/diskann-bftree/src/provider.rs#L471)
but is nevertheless still featured [prominently](https://github.com/microsoft/DiskANN/blob/ad437bde67b37c6ff3a4cbb7b75e4fc322620a45/diskann/src/graph/glue.rs#L1086-L1152)
in the `InplaceDeleteStrategy` trait.

**Point**: Our current design forces integrations to stub out behavior they cannot implement
rather than making it impossible to exercise those code paths in the first place.

#### Case Study: Batch Operations

Batch operations like [`multi_insert`](https://github.com/microsoft/DiskANN/blob/ad437bde67b37c6ff3a4cbb7b75e4fc322620a45/diskann/src/graph/index.rs#L812-L823)
and [`multi_inplace_delete`](https://github.com/microsoft/DiskANN/blob/ad437bde67b37c6ff3a4cbb7b75e4fc322620a45/diskann/src/graph/index.rs#L1335-L1350)
exacerbate these issues with even more complex trait gymnastics, forced use of `tokio`, and
limited control over item lifecycles.

**Point**: Right now, `DiskANNIndex` serves as both the algorithmic implementation and the
"public" interface to these algorithms and in doing so, it makes both of these harder to
reason about.

## Proposal

An extensive redesign of interfaces to make the `diskann` crate focused on implementing
algorithms, delegating "index management" problems to user integrations that are best suited
to address such problems. This will result in the `diskann` crate looking like a sandwich:
```
  User Index API
        |
        | Calls into
        |
        V
diskann algorithms
        |
        | Implemented using
        |
        V
   User-implemented
   accessor traits
```
I argue that `diskann` is *already* being used this way with the disk index, `diskann-garnet`,
database integrations, and soon-to-be `diskann-inmem` already building abstractions on top
of `DiskANNIndex` to get the required behavior.

I propose we just make that easier.

### Search

Our `Search` trait currently looks like
```rust
pub trait Search<'a, DP, S, T>
where
    DP: DataProvider,
    S: graph::glue::SearchStrategy<'a, DP, T>,
{
    type Output;
    fn search<O, PP, OB>(
        self,
        index: &'a DiskANNIndex<DP>,
        strategy: &'a S,
        processor: PP,
        context: &'a DP::Context,
        query: T,
        output: &mut OB,
    ) -> impl SendFuture<ANNResult<Self::Output>>
    where
        O: Send,
        PP: graph::glue::SearchPostProcess<S::SearchAccessor, T, O> + Send + Sync,
        OB: graph::search_output_buffer::SearchOutputBuffer<O> + Send + ?Sized;
}
```
Long term, I propose we make it look more like
```rust
pub trait Search<P>: HasId {
    type Output;
    fn search<A, O, PP, OB>(
        &mut self,
        accessor: &mut A,
        parameters: P,
        processor: PP,
        output: &mut OB,
    ) -> impl SendFuture<ANNResult<Self::Output>>
    where
        A: SearchAccessor<Id = Self::Id>,
        O: Send,
        PP: SearchPostProcess<A, O> + Send,
        OB: SearchOutputBuffer<O> + Send + ?Sized;
}
```
where the implementer is the workspace (e.g., search scratch) used for search.
This is simpler, only requires the user to implement `SearchAccessor`/`SearchPostProcess`,
and enables explicit workspace caching that is not possible today.

The PR to which this RFC is attached does this partially as
```rust
pub trait Search<I> {
    type Output;
    fn search<A, O, PP, OB>(
        self,
        accessor: &mut A,
        processor: PP,
        output: &mut OB,
    ) -> impl SendFuture<ANNResult<Self::Output>>
    where
        A: SearchAccessor<Id = I>,
        O: Send,
        PP: SearchPostProcess<A, O> + Send,
        OB: SearchOutputBuffer<O> + Send + ?Sized;
}
```
since workspaces are not currently compatible with the temporary compatibility layer.

A separate `FilteredSearch` trait will be used for filtered search.

**Open Question**: It would be nice to drop the post-processor and output arguments as well.
Implementing `Search` with the necessary `Workspace` provides a means by which the search
results can be retrieved without needing to be piped directly into the output. I'm not sure,
though, if this incremental improvement is worth it.

### Insert

Move insert from
```rust
impl<DP> DiskANNIndex<DP>
where
    DP: DataProvider,
{
    pub fn insert<'a, S, T>(
        &'a self,
        strategy: &'a S,
        context: &'a DP::Context,
        id: &DP::ExternalId,
        vector: T,
    ) -> impl SendFuture<ANNResult<()>>
    where
        S: InsertStrategy<'a, DP, T>,
        DP: SetElement<T>,
        T: Copy + Send,
}
```
to
```rust
// This replaces `InsertStrategy`
pub trait Access: HasId + Send {
    type SearchAccessor<'a>: SearchAccessor<Id = Self::Id>
    where
        Self: 'a;

    type PruneAccessor<'a>: PruneAccessor<Id = Self::Id>
    where
        Self: 'a;

    fn search_accessor(&mut self) -> impl std::borrow::BorrowMut<Self::SearchAccessor<'_>> + Send;
    fn prune_accessor(&mut self) -> impl std::borrow::BorrowMut<Self::PruneAccessor<'_>> + Send;
}

// Generic entry
pub fn insert<A>(accessor: &mut A, config: &Config, id: A::Id) -> impl SendFuture<ANNResult<()>>
where
    A: Access,
{
    async move { Workspace::new().run(accessor, config, id).await }
}

// Reusable workspace
#[derive(Debug)]
pub struct Workspace<I>
where
    I: VectorId,
{
    search: SearchScratch<I>,
    prune: prune::Scratch<I>,
    additional: Vec<I>,
}

impl<I> Workspace<I>
where
    I: VectorId,
{
    pub fn run<A>(
        &mut self,
        accessor: &mut A,
        config: &Config,
        id: A::Id,
    ) -> impl SendFuture<ANNResult<()>>
    where
        A: Access<Id = I>,
}
```
This would just be the pure insert algorithm without any `SetElement` or other such machinations.

#### Others

Similar treatment would be done for:

* [`Consolidate`](https://github.com/microsoft/DiskANN/blob/ad437bde67b37c6ff3a4cbb7b75e4fc322620a45/diskann/src/graph/index.rs#L1816-L1824).
* [`Inplace Delete`](https://github.com/microsoft/DiskANN/blob/ad437bde67b37c6ff3a4cbb7b75e4fc322620a45/diskann/src/graph/index.rs#L1524-L1534):
  For this integration, the three discovery modes would be three separate algorithms.
  Integrations can select which ones they want to support, solving the incompatible "visited-and-top-k" problem.
* [`Multi-Insert`](https://github.com/microsoft/DiskANN/blob/ad437bde67b37c6ff3a4cbb7b75e4fc322620a45/diskann/src/graph/index.rs#L812-L823).
* [`Multi-Inplace Delete`](https://github.com/microsoft/DiskANN/blob/ad437bde67b37c6ff3a4cbb7b75e4fc322620a45/diskann/src/graph/index.rs#L1335-L1350).

For the batch algorithms, it would similarly be useful to provide enough user-facing
infrastructure to allow them to be implemented with executors other than `tokio`.

A "standard" implementation will still be provided, preserving the current behavior.

# Review Order and Change Summary

## `diskann`

### Removed

The following types and traits have been removed (or moved to `diskann/src/graph/compat.rs`):

* `DiskANNIndex` (struct): No longer the public API nor the algorithm implementation.
* `ExecutionContext` (trait)
* `DefaultContext` (struct)
* `DataProvider` (trait)
* `SetElement` (trait): No longer needed - index integrations manage this themselves.
* `Guard` (trait)
* `NoopGuard` (struct)
* `Delete` (trait) - Custom methods for `algorithms/inplace_delete.rs` and
  `algorithms/consolidate.rs` are used instead.
* `ElementStatus` (enum)
* `DefaultAccessor` (trait)
* `SearchStrategy` (trait)
* `InsertStrategy` (trait)
* `PruneStrategy` (trait)
* `MultiInsertStrategy` (trait)
* `InplaceDeleteStrategy` (trait)

### `HasId`

The all-important `HasId` trait has been moved from `src/provider.rs` to `src/id.rs` and
is now a top-level export.

### Algorithms

The first step is the refactoring of the `DiskANNIndex` algorithms. This distributes the inherent
methods on `DiskANNIndex` to algorithm-specific free functions with scratch spaces. A summary
of the migrated locations is below:

| `DiskANNIndex` method             | New                                                   |
|-----------------------------------|-------------------------------------------------------|
| `search_scratch`                  | `algorithms/mod.rs` (`search`)                        |
| `estimate_visited_set_capacity`   | `algorithms/mod.rs` (`estimate_visited_set_capacity`) |
| `insert`                          | `algorithms/insert.rs`                                |
| `multi_insert`                    | `algorithms/batch/insert.rs`                          |
| `is_any_neighbor_deleted`         | removed                                               |
| `drop_adj_list`                   | `NeighborAccessorMut::clear`                          |
| `get_undeleted_neighbors`         | Bespoke methods for the new consolidate/inplace delete|
| `return_refs_to_deleted_vertex`   | `algorithms/inplace_delete.rs`                        |
| `multi_inplace_delete`            | `algorithms/batch/inplace_delete.rs`                  |
| `inplace_delete`                  | `algorithms/inplace_delete.rs`                        |
| `drop_deleted_neighbors`          | removed                                               |
| `consolidate_vector`              | `algorithms/consolidate.rs`                           |
| `search`/`search_with`            | removed                                               |
| `paged_search`                    | `PagedSearch::new`                                    |
| `count_reachable_nodes`           | `algorithms/measure.rs`                               |
| `get_degree_stats`                | removed - replaced with `graph::stats::DegreeStats`   |
| `prune_range`                     | `algorithms/insert.rs`                                |

Rationale for removed items:

* `is_any_neighbor_deleted`: Currently not used by any algorithm.
* `get_undeleted_neighbors`: Custom `Access` methods for consolidate/delete.
* `drop_deleted_neighbors`: Trivial algorithm.
* `search`/`search_with`: Routed through the `Search`/`FilteredSearch` traits instead.
* `get_degree_stats`: Requires a magic iterator over the internal ID space. Replaced with
  an iterator-compatible `DegreeStats` since user code can iterate over itself more easily.

### Search

The `search/` directory has also been reorganized in anticipation of workspace-driven searches.
The idea behind these moves is to make it easier to name all the workspaces `Workspace` with
their module path identifying their use (e.g., `search::filtered::inline::Workspace`).
Paths are all relative to `diskann/src/graph/search/`.

| `Search/FilteredSearch`       | New                   |
|-------------------------------|-----------------------|
| `diverse_search.rs`           | `diverse.rs`          |
| `filtered_range_search.rs`    | `filtered/range.rs`   |
| `inline_filter_search.rs`     | `filtered/inline.rs`  |
| `knn_search.rs`               | `knn.rs`              |
| `multihop_filter_search.rs`   | `filtered/multihop.rs`|
| `paged.rs`                    | `paged.rs` (unmoved)  |
| `range_search.rs`             | `range.rs`            |

With this, the post-processing traits have been updated. The signature for `SearchPostProcess`
is now
```rust
pub trait SearchPostProcess<A, O = <A as HasId>::Id>
where
    A: HasId,
{
    type Error: StandardError;

    fn post_process<I, B>(
        &self,
        accessor: &mut A,
        candidates: I,
        output: &mut B,
    ) -> impl std::future::Future<Output = Result<usize, Self::Error>> + Send
    where
        I: Iterator<Item = Neighbor<A::Id>> + Send,
        B: SearchOutputBuffer<O> + Send + ?Sized;
}
```
The main change is that the `query` argument is dropped. Callers that need the query
should bundle it with their `accessor`. Similarly, with the "strategies" dropped, the
`DefaultPostProcessor` trait is now implemented by the `SearchAccessor`:
```rust
pub trait DefaultPostProcessor<O>: HasId + Sized
where
    O: Send,
{
    type Processor: SearchPostProcess<Self, O> + Send + Sync;
    fn default_post_processor(&self) -> Self::Processor;
}
```

### Compat

After this PR, we plan to deprecate the old in-memory index. Preserving the old index through
this PR is necessary to ensure coverage of the new algorithm implementation. As such, migrating
the old index to the new format is a waste of time. To that end, a compatibility layer in
`diskann/src/graph/compat.rs` will be used to temporarily keep the `DataProvider`/`Strategy`
API as an interface to the new methods. It's this compatibility layer that prevents us from
moving to a workspace-driven approach for search.

The plan for removing the `compat` module is as follows:

* Land PR #1627, using the `compat` API to check the overhauled algorithms.
* Delete the old in-memory index (by far the largest user of the `compat` interface).
* Determine what to do with `diskann-bftree`: Update it to the new API or remove it.
* Remove the `compat` module.

### Test Index

The test provider is upgraded to a test `Index` with full control over the lifecycle of
inserts and deletes.

### File Audit

In `src/`

* `error/ranked.rs`: Remove stale reference to `DataProvider`.
* `flat/test/harness.rs`: Update `HasId` and use of `SearchPostProcess`.
* `flat/test/provider.rs`: Remove implementations of `DataProvider` and `ExecutionContext`.
* `flat/index.rs`: Remove `query` argument from `knn_search` due to post-processing change.
* `flat/strategy.rs`: Update import for `HasId`.
* `graph/algorithms/batch/inplace_delete.rs`: Building blocks and "standard" implementation
  for batch inplace delete.
* `graph/algorithms/batch/insert.rs`: Building blocks and "standard" implementation for
  batch insertions.
* `graph/algorithms/consolidate.rs`: Replacement for consolidate.
* `graph/algorithms/inplace_delete.rs`: Replacement for inplace delete.
* `graph/algorithms/insert.rs`: Replacement for insert.
* `graph/algorithms/measure.rs`: Replacement for reachability analysis.
* `graph/algorithms/mod.rs`: New home for `SearchStats` and the internal `search` method.
* `graph/ext/labeled.rs`: Remove the `Filtered` search strategy and provide a way of
  constructing the `FilteredAccessor` directly.
* `graph/internal/backedge.rs`: Implement `FromIterator` for `BackedgeBuffer`. This is used
  in the replacement implementations of the batch algorithms.
* `graph/internal/prune.rs`: Relax `VectorId` structural bounds.
* `graph/pipnn/mod.rs`: Update to use the new test `Index`.
* `graph/search/filtered/inline.rs`: Update to use `FilteredSearch`.
* `graph/search/filtered/multihop.rs`: Update to use `FilteredSearch`. In addition, the
  maximum number of two-hop candidates is now an algorithm parameter, rather than derived
  from the maximum degree.
* `graph/search/filtered/range.rs`: Update to use `FilteredSearch`.
* `graph/search/diverse.rs`: Update to the new `Search`.
* `graph/search/knn.rs`: Update to the new `Search`.
* `graph/search/mod.rs`: New `Search` and `FilteredSearch` traits.
* `graph/search/paged.rs`: Provide a way of constructing `Paged` directly.
* `graph/search/range.rs`: Update to the new `Search`.
* `graph/search/record.rs`: Relax trait bounds on `SearchRecord`. Add `VisitedRef` to borrow
  externally supplied record state.
* `graph/search/scratch.rs`: Remove unused constructors and reduce visibility. The `scratch` module
  was already `pub(crate)`, so the reduced visibility shouldn't affect anything.
* `graph/test/cases/consolidate.rs`: Update from test `Provider` to test `Index`. Add a buggy
  `Consolidate` implementation to test "race condition" handling.
* `graph/test/cases/*`: Update to test `Index`. For batch operations, track task spawn count
  instead of `ExecutionContext` clones and spawns.
* `graph/test/index/accessors.rs`: The home for the search and prune accessors for the test index.
* `graph/test/index/alg.rs`: Implementations of the new algorithm "access" traits.
* `graph/test/index/mod.rs`: Upgrade of the old `Provider` to a full `Index`.
* `graph/adjacencylist.rs`: Add a bunch of new methods for manipulating adjacency lists.
  These are used by the new algorithm implementations. Additionally, add an `Empty` type
  constructible from `AdjacencyList::as_empty` that marks at a type level that adjacency
  lists are cleared on API boundaries.
* `graph/compat.rs`: Compatibility interface (largely AI-generated).
* `graph/glue.rs`: Remove the strategies and make this the new home for `NeighborAccessor`
  and `NeighborAccessorMut`.
* `graph/stats.rs`: New home for `DegreeStats`.
* `neighbor/diverse_priority_queue.rs`: Update `HasId` bound.
* `neighbor/mod.rs`: Update docs.
* `utils/async_tools.rs`: Remove `DynamicBalancer` and `ArcChunk` in favor of `utils/balancer.rs`.
  This is used in the batch algorithms.
* `utils/balancer.rs`: Lightweight dynamic load balancer for parallel operations.
* `utils/boolean.rs`: A small `Bool` that works like a `bool`, but is tagged `#[must_use]`.
* `id.rs`: New home for `HasId`.
* `tokio.rs`: `tokio` utils for the new batch algorithms.

In `test/`

* Clone and spawn counts: The `Spawn` implementation is no longer cloned, so there is no need
  to track the number of clones. In addition, the implementation architecture of batch insert
  has changed to reduce the number of task spawns. So a decrease in "spawns" is expected.
* Decreases in `get_vector` counts occur for cases that insert the entire batch with limited
  intra-batch parallelism. This is because the new batch-insert algorithm properly maintains
  the batch overlay through bootstrap.

## `diskann-inmem`

The main change here involves moving from a `Provider` to a full `Index`. This is where many
of the architectural benefits of the new algorithm approach start to be realized. The index
has more control over inserts, deletes, and propagating epoch guards.

In addition, since the `Index` is now the public interface for indexing, all methods except
for the batch-insert testing methods can be made synchronous without a runtime. This is a huge
ergonomic advantage for users.

Further, the `repr::Representation` family of traits is split into two levels: a public
"marker" trait and a private implementation trait. While this triggers the `private_bounds`
lint, I think that is acceptable. These traits are used to enable functionality on `Index`
and are not meant to be used directly. Making the implementations private allows us to hide
implementation details more easily.

**NOTE**: Recovery mechanisms for insertions and deletions, along with protection against
deletion during insertion, are not implemented. This work is intentionally left as a
follow-up since it requires changing the concurrency machinery of `diskann-inmem` and is
best left to its own PR.

* `src/repr/mod.rs`: Update to the new public marker + private implementation split.
* `src/repr/*`: Update implementations to the new trait split.
* `src/index/mod.rs`: The new public in-memory `Index` struct. Please read through the
  interface. It's much easier to understand how to use the `Index` than it was to use the old
  `Provider`/`DiskANNIndex` split. And while this `Index` could have been implemented using
  a hidden `DiskANNIndex` internally - the implementation would be far less ergonomic.
* `src/index/accessors.rs`: The search and prune accessors.
* `src/index/builtins.rs`: Bridges to the `tokio`-based "standard" implementation of batch insert.
* `src/index/buildonly.rs`: `Index`-based implementation of the old build-only `Provider`.

Updating the integration test suite is straightforward, particularly with almost all methods
now synchronous instead of asynchronous.

Updates to the baselines consist of manually adding the maximum number of two-hop candidates
for the "multihop" filtered algorithm.

Known follow-ups:

- [ ] Restore the ability to use all three inplace-delete algorithms.
- [ ] Properly protect insertions and deletions and include appropriate error rollbacks.
- [ ] Propagate acquired epoch guards more thoroughly from `Read`/`Write` into accessors.
- [ ] Move internal-to-external ID translation behind the EBR boundary.
- [ ] Configuration: unify graph configuration with other configuration parameters,
  particularly with respect to the maximum degree.
- [ ] Insertion rollback and ID protection during inserts and deletes.
- [ ] Document behavior when an error happens after deletion ID unmapping.
- [ ] Reject empty start-point sets in full-precision configuration.
- [ ] Proper builtin-batch ID verification and rollback.

## `diskann-providers`

**Inmem Index**: Minimal updates to bridge the old in-memory index to the `compat` API. The
most intrusive change is bundling the query with the quantized accessors for reranking.

**Beta Filter**: Provide a constructor for `BetaAccessor` for use without the `SearchStrategy`.

**Wrapped Async**: Remove `src/index/wrapped_async.rs`. There is no longer an index to wrap.
This also removes the `noawait` implementation for paged search. The biggest loss is the
type-erased paged search wrapper. Please reach out if this is still needed.

## `diskann-label-filter`

Remove inline beta-filter and everything it pulls in. This decision is made for a number of
reasons:

* As far as I know - no one is using this code.
* The model of wrapping a `DataProvider` and `Strategy` will cease to work after this PR.
  I argue that this model never really worked beyond a toy implementation: real implementations
  want fusion and more control over contained elements.
* As such, trying to maintain this code in a working state does not seem worth the investment.

All the code that gets removed here is a result of the cascading `unused_code` lints that
get triggered once `EncodedDocumentAccessor` and its callers are removed.

## `diskann-disk`

This consists of two parts.

### Build

Move over to the new `diskann_inmem::Index`. This change is pretty easy. With this change,
the builder can become fully synchronous and drop its dependency on `tokio` and instead use
`rayon` like the `pipnn` build. That is left to a future PR.

### Search

Strip out all the `DataProvider` machinery and construct the search accessors directly.
I feel that further simplification is possible: there are a lot of interacting structs in this
piece of code. That is deferred to future work.

**Possible Regression**: With this change, the scratch space for graph search is no longer
pooled in an `ObjectPool` and there is not yet a way to restore that functionality. Once
search moves over to being workspace-driven, we will be able to restore pooling.

## `diskann-garnet`

Update to the new API:

* `provider.rs`: Make `provider` a proper index, which requires bundling a `tokio` runtime
  and a graph `Config`. `diskann-garnet` can **almost** be made fully synchronous, but
  `GarnetProvider::reserve_external_id` actually suspends on a `Future`. If this moved to a
  condition variable and mutex, then the runtime could be dropped.

  For the rest of the changes, I tried to keep the code as close as possible to its original
  source location to reduce diff noise.

* `dyn_index.rs`: Move key aspects of the data lifecycle up into the `dyn_index` implementation.
  In my opinion, it becomes much easier to reason about what is protected and for what
  duration. Making `diskann-garnet` fully synchronous would likely simplify more.

## `diskann-bftree`

Minimal updates to the `compat` API.

## `diskann-benchmark-core`

Temporarily migrate the provided `graph` implementation to the compat API. Since the test
`Index` no longer works for these tests, this PR also removes the tests for these layers. When the
compat API is removed, these provided implementations will be removed as well. So the
temporary loss of coverage is not too bad.

## `diskann-benchmark`

Update benchmarks.

* `disk_index/`: Remove the `num_threads` argument since it was only used for search scratch
  caching, which this PR removes for future replacement.
* `flat/`: Remove `query` argument to `knn_search`.
* `index/bftree/`: Update to `compat` API.
* `index/{inmem/, benchmark.rs, build.rs}`: Update to `compat` API.
* `index/inmem2/`: Switch to `rayon` and the synchronous `diskann-benchmark-core` API for
  everything except batch insert.

# Known Follow-ups

- **Batch Deletion**: How does deletion interact with candidate discovery? Should batch items
  be deleted first so they cannot show up as candidates? How does that interact with
  subsequent inserts?

  Additionally, investigate the scope of the protection needed for internal IDs during a batch
  delete.

- Optimize streaming deletion in `diskann-inmem`.
- Introduce explicit, reusable search workspaces (requires `compat` deletion).
- Overhaul scratch storage - split fixed and resizable versions.
- Redesign pruning for better optimization and encapsulation.
- Address the existing concurrent read-modify-write prune race.
- Prune saturation can reintroduce candidates unavailable from the pruning view.

# Validation

Formal, larger-scale validation is in progress.
