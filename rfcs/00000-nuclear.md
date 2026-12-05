# RFC Title

<!-- Replace "RFC Title" with a short, descriptive title for your proposal. -->

<!--
  This template is a recommended starting point. Feel free to add, remove, or
  reorganize sections to best convey your proposal.
-->

| | |
|---|---|
| **Authors** | Your Name |
| **Contributors** | <!-- Others who contributed to this RFC --> |
| **Created** | YYYY-MM-DD |
| **Updated** | YYYY-MM-DD |

## Summary

<!-- One paragraph describing the proposal at a high level. What are you building and why? -->

## Motivation

### Background

The architecture of DiskANN is something that happened incrementally, bridging older code
to new functionality incrementally.
Much of the motivation behind the strategy/data-provider based design was to bridge a testing gap with a database integration that otherwise lacked independent testing capabilities.
It was easier to use a "proof by similarity" for correctness when access operations were a simple `get_vector`, `get_adjacency`, `compute_distance` etc. that could be tested in isolation.
However over time, it became apparent that such fine-grained operations were insufficient - integrations needed coarser grained operations for efficient.
For example, in-memory indexes and Garnet can take advantage of prefetching operations, but these only work when it is known ahead of time a batch of data will be fetched.

Prefetching is not the only such operation.
For the disk index, fetching just a single vector is not an efficient operation.
It only works on batches of vectors at a time.

Eventually, the scope ever increasingly complicated traits collapsed into the `SearchAccessr` (see [1067](https://github.com/microsoft/DiskANN/pull/1067)).

We are at the point where once again, the `DataProvider`/`Strategy` abstractions are causing unnecessary complexity and are getting in the way of correct code.
We will start with some case studies supporting this claim.

#### Case Study: `Search`

All that search *really* needs is a [`SearchAccessor`](https://github.com/microsoft/DiskANN/blob/ad437bde67b37c6ff3a4cbb7b75e4fc322620a45/diskann/src/graph/glue.rs#L112-L254).
That is it.
However to currently use search, users need to implement:

* A [`DataProvider`](https://github.com/microsoft/DiskANN/blob/ad437bde67b37c6ff3a4cbb7b75e4fc322620a45/diskann/src/provider.rs#L122-L145).
* An [`ExecutionContext`](https://github.com/microsoft/DiskANN/blob/ad437bde67b37c6ff3a4cbb7b75e4fc322620a45/diskann/src/provider.rs#L67-L92)
* A `SearchAccessor`.
* A [`SeachStrategy`](https://github.com/microsoft/DiskANN/blob/ad437bde67b37c6ff3a4cbb7b75e4fc322620a45/diskann/src/graph/glue.rs#L575-L598) (with all its generic parameters which cause no end to lifetime woes).
* Maybe a [`SearchPostProcess`](https://github.com/microsoft/DiskANN/blob/ad437bde67b37c6ff3a4cbb7b75e4fc322620a45/diskann/src/graph/glue.rs#L657-L679)

And then, they need to wrap it inside a [`DiskANNIndex`](https://github.com/microsoft/DiskANN/blob/ad437bde67b37c6ff3a4cbb7b75e4fc322620a45/diskann/src/graph/index.rs#L58-L66) (with its inconvenient `DataProvider` structural bound) along with a [`Config`](https://github.com/microsoft/DiskANN/blob/ad437bde67b37c6ff3a4cbb7b75e4fc322620a45/diskann/src/graph/config/mod.rs#L178-L216) that incidentally is not used at all for search.

With the way these traits interact, it is currently [extremely difficult](https://github.com/microsoft/DiskANN/blob/ad437bde67b37c6ff3a4cbb7b75e4fc322620a45/diskann-inmem/src/provider/mod.rs#L1057-L1102) to simply pass a pre-built accessor to search.

* It cannot be passed in the `SearchStrategy` because strategies are taken by reference.
* It cannot be passed in the `query` because they need to be `Copy`.

Even the linked workaround requires an intermediate `FilteredAccessorRef` to kind of work.

For `diskann-inmem`, this makes it difficult or impossible to provide pre-acquired epoch guards since doing so would require the use of the `Strategy` argument to hold such a guard.
If we expect the user to supply the `Strategy` arguments, this introduces a problem where we now have to teach the user how to safely acquire one of these *and* deal with the possibility that they provide one from a different `Provider`.
If we want to handle this internally, we still need to bring online the whole `DiskANNIndex` and work around its poor API when we should just be able to use a `SearchAccessor` directly.

The in-memory index is not the only one with this problem.
The disk index also requires a surprisingly complicated dance to build its final accessor as well.

**Point**: Search should just require a `SearchAccessor`. And maybe a `SearchPostProcessor`.

#### Case Study: `Insert`

In a concurrent context, insertion is surprisingly subtle.
In an ideal world, an index would receive an id/data pair, find room internally for this id/data pair, run the insertion algorithm, and be done.
When multiple threads and deletions are involved, there's more to consider: insertion probably should also protect it's `id/data` pair from concurrent deletion or insertion until insert is complete.

Our current mechanism for insert is:

* A `SearchAccessor` and [`PruneAccessor`](https://github.com/microsoft/DiskANN/blob/ad437bde67b37c6ff3a4cbb7b75e4fc322620a45/diskann/src/graph/glue.rs#L838-L919).
* An [`InsertStrategy`](https://github.com/microsoft/DiskANN/blob/ad437bde67b37c6ff3a4cbb7b75e4fc322620a45/diskann/src/graph/glue.rs#L921-L949).
* [`SetElement`](https://github.com/microsoft/DiskANN/blob/ad437bde67b37c6ff3a4cbb7b75e4fc322620a45/diskann/src/provider.rs#L261-L283) and an associated [`Guard`](https://github.com/microsoft/DiskANN/blob/ad437bde67b37c6ff3a4cbb7b75e4fc322620a45/diskann/src/provider.rs#L285-L308).

There are several issues with this:

`SetElement` does not take any meaningful external context (yes it takes an `ExecutionContext`, but that's a very roundabout and inconvenient mechanism).
In the case of `diskann-inmem`, we would like inserts to be done while under some kind of write guard.
The lack of any external context means that its `set_element` currently exists outside of the EBR context, making consistent snapshotting impossible.
We could acquire new guard internally, but that is wasteful.

The `Guard` trait is borderline impossible to use because of its `'static` requirement.
As such, it cannot simply borrow from the parent `DataProvider`, instead requiring it to be embedded in an `Arc` to have have any usability.
The `'static` requirement, in turn, comes from [`multi_insert`](https://github.com/microsoft/DiskANN/blob/ad437bde67b37c6ff3a4cbb7b75e4fc322620a45/diskann/src/graph/index.rs#L812-L818) which attempts to use `tokio` to parallelize the calls to `SetElement`, which is quite wasteful for implementations where `SetElement` is a noop.

Even if these issues were addressed, it doesn't solve all our problems.
The Garnet integration [has an additional](https://github.com/microsoft/DiskANN/blob/ad437bde67b37c6ff3a4cbb7b75e4fc322620a45/diskann-garnet/src/dyn_index.rs#L139) guard for ID registration.

I don't think the answer here is more interacting traits to puzzle through.
If we were able to solve this issue, actually reasoning about the various lifetime and protection guards would be intractable.

I propose we don't even try at the library level.

**Point**: If we make `diskann` focused on just implementing the algorithms and delegate lifecycle responsibilities to the caller, then the library gets simpler, the caller can more easily do the correct thing without abstractions getting in the way, and reasoning about lifecycles gets easier.

### Case Study: Inplace Delete

Our [inplace delete](https://github.com/microsoft/DiskANN/blob/ad437bde67b37c6ff3a4cbb7b75e4fc322620a45/diskann/src/graph/index.rs#L1524-L1534) algorithm currently has three discovery modes: one-hop, two-hop-and-one-hop, and visited-and-top-k.
The first two do not require the deleted vector to be present while the last one does.
This is incompatible with [many integrations](https://github.com/microsoft/DiskANN/blob/ad437bde67b37c6ff3a4cbb7b75e4fc322620a45/diskann-bftree/src/provider.rs#L471) but is nevertheless still featured [prominently](https://github.com/microsoft/DiskANN/blob/ad437bde67b37c6ff3a4cbb7b75e4fc322620a45/diskann/src/graph/glue.rs#L1086-L1152) in the `InplaceDeleteStrategy` trait.

**Point**: Our current design forces integration to stub-out behavior they cannot implement rather than making it impossible to exercise those code-paths in the first place.

#### Case Study: Batch Operations

Batch operations like [`multi_insert`](https://github.com/microsoft/DiskANN/blob/ad437bde67b37c6ff3a4cbb7b75e4fc322620a45/diskann/src/graph/index.rs#L812-L823) and [`multi_inplace_delete`](https://github.com/microsoft/DiskANN/blob/ad437bde67b37c6ff3a4cbb7b75e4fc322620a45/diskann/src/graph/index.rs#L1335-L1350) exacerbate these issues with even more complex trait gymnastics, forced use of `tokio`, and limited control over item lifecycles.

**Point**: Right now, `DiskANNIndex` serves as both the algorithmic implementation and the "public" interface to these algorithms and in doing so, it makes both of these harder to reason about.

## Proposal

An extensive redesign of interfaces to make the `diskann` crate focused on implementing algorithms, delegating "index management" problems to user integrations that are best suited to address such problems.
This will result in the `diskann` crate looking like a sandwich:
```
  User Index API
        |
        | Calls into
        |
        V
diskann algorithms
        |
        | Implemeneted using
        |
        V
   User implemented
   accessor traits
```
i argue that `diskann` is *already* being used this way with the disk index, `diskann-garnet`, database integrations, and soon-to-be `diskann-inmem` already building abstractions on top of `DiskANNIndex` to get the required behavior.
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
where the implementer is the workspace (e.g. search scratch) used for search.
This is simpler, only requires the user to implement `SearchAccessor`/`SearchPostProcessor`, and enables explicit workspace caching that is not possible today.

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
Implementing `Search` with the necessary `Workspace` provides a means by which the search results can be retrieved without needing to be piped directly into the output.
I'm not sure, though, if this incremental improvement is worth it.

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
To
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
pub fn insert<A>(accessor: &mut A, id: A::Id, config: &Config) -> impl SendFuture<ANNResult<()>>
where
    A: Access,
{
    async move { Workspace::new().run(accessor, id, config).await }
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
    I: vectorId,
{
    pub fn run<A>(
        &mut self,
        accessor: &mut A,
        id: A::Id,
        config: &Config,
    ) -> impl SendFuture<ANNResult<()>>
    where
        A: Access<Id = I>,
}
```
This would just be the pure insert algorithm without any `SetElement` or other such machinations.

#### Others

Similar treatment would be done for:

* [`Consolidate`](https://github.com/microsoft/DiskANN/blob/ad437bde67b37c6ff3a4cbb7b75e4fc322620a45/diskann/src/graph/index.rs#L1816-L1824):
* [`Inplace Delete`](https://github.com/microsoft/DiskANN/blob/ad437bde67b37c6ff3a4cbb7b75e4fc322620a45/diskann/src/graph/index.rs#L1524-L1534):
  For this integration, the three discovery modes would be three separate algorithms.
  User code that integrates can select which they want to support, solving the incompatible "visited-and-top-k" problem.
* [`Multi-Insert`](https://github.com/microsoft/DiskANN/blob/ad437bde67b37c6ff3a4cbb7b75e4fc322620a45/diskann/src/graph/index.rs#L1524-L1534).
* [`Multi-Inplace Delete`](https://github.com/microsoft/DiskANN/blob/ad437bde67b37c6ff3a4cbb7b75e4fc322620a45/diskann/src/graph/index.rs#L1335-L1350).

For the batch algorithms, it would similarly be useful to provide enough user facing infrastructure to allow them to be implemented with executors other than `tokio`.
A "standard" implementation will still be provided preserving the current behavior.

#### `diskann`

The following show where the public `DiskANN` index methods get moved to.

| `DiskANNIndex` method             | New                                                   |
|-----------------------------------|-------------------------------------------------------|
| `insert`                          | `graph/algorithms/insert.rs`                          |
| `multi_insert`                    | `graph/algorithms/batch/insert.rs`                    |
| `is_any_neigbor_deleted`          | removed                                               |
| `drop_adj_list `                  | `NeighborAccessorMut::clear`                          |
| `get_undeleted_neighbors`         | Bespoke methods for the new consolidate/inplace delete|
| `return_refs_to_deleted_vertex`   | `graph/algorithms/inplace_delete.rs`                  |
| `multi_inplace_delete`            | `graph/algorithms/batch/inplace_delete.rs`            |
| `inplace_delete`                  | `graph/algorithms/inplace_delete.rs`                  |
| `drop_deleted_neighbors`          | removed                                               |
| `consolidate_vector`              | `graph/algorithms/consolidate.rs`                     |
| `search`/`search_with`            | removed                                               |
| `paged_search`                    | `PagedSearch::new`                                    |
| `count_reachable_nodes`           | `graph/algorithms/measure.rs`                         |
| `get_degree_stats`                | removed - replaced with `graph::stats::DegreeStats`   |
| `prune_range`                     | `graph/algorithms/insert.rs`                          |

Rationale for removed items:

* `is_any_neighbor_deleted`: Currently not used by any algorithm.
* `get_undeleted_neighbors`: Custom `Access` methods for consolidate/delete.
* `drop_deleted_neighbors`: Trivial algorithm.
* `search`/`search_with`: Routed through the `Search`/`FilteredSearch` traits instead.
* `get_degree_stats`: Requires a magic iterator over the internal ID space. Replaced with
  an iterator compatible `DegreeStats` since user code can iterate over itself more easily.

While we're at it, let's reorganize where the search file are located in anticipate of to workspace driven searches.
The idea behind these moves is to make it easier to name all the workspaces `Workspace` with their module path identifying their use.
Paths are all relative to `diskann/src/graph/search/`.

| `Search/FilteredSearch`       | New                   |
|-------------------------------|-----------------------|
| `diverse_search.rs`           | `diverse.rs`          |
| `filtered_range_search.rs`    | `filtered/range.rs`   |
| `inline_filter_search.rs`     | `filtered/inline.rs`  |
| `knn_search.rs`               | `knn.rs`              |
| `multihop_filter_search.rs`   | `filtered/multihop.rs`|
| `paged.rs`                    | `paged.rs` (unmoved)  |
| `range_search.rs`             | `range`               |

**Compatibility Layer**: After this PR, we plan to deprecate the old in-memory index.
Preserving the old index through this PR is necessary to ensure coverage of the new algorithm implementation.
As such, migrating the old index to the new format is a waste of time.
To that end, a compatibility layer in `diskann/src/graph/compat.rs` will be used to temporarily keep the `DataProvider`/`Strategy` API as an interface to the new methods.
It's this compatibility layer that prevents us from moving to a workspace driven approach for search.

**Test Provider**: The test provider is upgraded to a test `Index` with now full control over the lifecycle of inserts and deletes.

#### `diskann-inmeem`

The old `diskann-inmem/src/provider/*` is replaced with `diskann-inmem/src/index/*` and `Provider` is replaced with a full `Index`.
Like the test index this has more direct control over the lifecycle of insertions and deletions, though making these implementations robust is deferred to a future PR.
In addition, the interface for the `Index` is now much easier to understand.

Known bits of followup:

- [ ] Reconcile graph degree limits with representation storage capacity in inmem index construction.
- [ ] Add insertion rollback after mapping/data publication and define deletion failure behavior after unmapping/retirement, including accessor/guard failures.
- [ ] Validate builtin batch vector/ID lengths before publishing any entries, and define batch rollback behavior.
- [ ] Protect concurrent deletion/reinsertion of the same external ID.
- [ ] Complete full-representation `VisitedAndTopK` support.
- [ ] General performance optimizations now that epoch read/write guards are easier to inject.

#### `diskann-provider`

Minimal changes needed to migrate to the compatibility interface.

This PR also drops `wrapped_async.rs` as there is no longer an index to wrap.

#### `diskann-disk`

Drop `DataProvider` and strategies and instead use the search accessor directly.
Update use of `diskann-inmem` from `DiskANNIndex<diskann_inmem::provider::buildonly::Provider<...>>` to `diskann_inmem::index::buildonly::Index<...>`.

#### `diskann-labelfilter`

Completely drop support for `InlineBetaFilter` and all the machinery that was dedicated solely to that implementation.
Filter nesting like this is largely incompatible with the new architecture, and I argue had dubious composability to begin with.
As we are moving away from beta-filtering and the labelfilter crate in general, it's easier to drop this code than maintain it.

#### `diskann-benchmark-core`

Drop the tests for the `DataProvider`/`Strategy` compatibility layers since the test index no longer implements any of these traits.
The compatibility will be removed shortly and with it, the specific bridges in `diskann-benchmark-core`.

#### `diskann-garnet`

Update to the new interface.
This requires storing a `tokio::runtime::Runtime` and a `diskann::graph::Config` in the `GarnetProvider`, but is otherwise a fairly neutral change.
After this PR, the one true suspension point in `diskann-garnet` can be removed, removing the need for an async executor altogether.

#### `diskann-bftree`

Minimal updates to the compatibility API.

#### `diskann-benchmark`

Updates in response to the upstream crates. The largest of which is `diskann-inmem`.


## Proposal

### Bugs Identified

### TODO List

Outstanding landing work and explicit follow-ups are tracked in
[Nuclear migration TODOs](00000-nuclear-todos.md). The file list below is a
historical review inventory, not the current completion checklist.

Cargo.toml
src/lib.rs *
src/id.rs *
src/tokio.rs *
src/utils/mod.rs *
src/utils/async_tools.rs *
src/utils/balancer.rs *
src/utils/boolean.rs *
src/neighbor/diverse_priority_queue.rs *
src/flat/index.rs *
src/flat/strategy.rs *
src/flat/test/harness.rs *
src/flat/test/provider.rs *

Graph capabilities and infrastructure

src/graph/mod.rs *
src/graph/adjacencylist.rs *
src/graph/glue.rs
src/graph/compat.rs *
src/graph/stats.rs
src/graph/internal/backedge.rs *
src/graph/internal/prune.rs *
src/graph/ext/mod.rs *
src/graph/ext/labeled.rs *
src/graph/pipnn/mod.rs *

Algorithms

src/graph/algorithms/mod.rs
src/graph/algorithms/insert.rs *
src/graph/algorithms/inplace_delete.rs *
src/graph/algorithms/consolidate.rs *
src/graph/algorithms/measure.rs *
src/graph/algorithms/batch/mod.rs *
src/graph/algorithms/batch/insert.rs
src/graph/algorithms/batch/inplace_delete.rs

Search

src/graph/search/mod.rs
src/graph/search/knn_search.rs
src/graph/search/range_search.rs
src/graph/search/filtered_range_search.rs
src/graph/search/inline_filter_search.rs
src/graph/search/multihop_filter_search.rs
src/graph/search/diverse_search.rs
src/graph/search/paged.rs
src/graph/search/record.rs
src/graph/search/scratch.rs

Test infrastructure and cases

src/graph/test/mod.rs
src/graph/test/index/mod.rs          (renamed from test/provider.rs)
src/graph/test/index/accessors.rs
src/graph/test/cases/consolidate.rs
src/graph/test/cases/filtered_range_search.rs
src/graph/test/cases/grid_insert.rs
src/graph/test/cases/grid_search.rs
src/graph/test/cases/helpers.rs
src/graph/test/cases/index.rs
src/graph/test/cases/inline.rs
src/graph/test/cases/inplace_delete.rs
src/graph/test/cases/multihop.rs
src/graph/test/cases/paged_search.rs
src/graph/test/cases/range_search.rs

Deleted

src/provider.rs
src/graph/index.rs
src/graph/misc.rs

Generated baselines—all under test/generated/graph/test/cases/grid_insert/:

insert_1_100_batch_100/ibc_all.json
insert_1_100_batch_100/ibc_none.json
insert_1_100_single/ibc_none.json
insert_3_5_batch_125/ibc_all.json
insert_3_5_batch_125/ibc_max_4.json
insert_3_5_batch_125/ibc_none.json
insert_3_5_batch_25/ibc_all.json
insert_3_5_batch_25/ibc_none.json
insert_3_5_single/ibc_none.json
insert_4_4_batch_25/ibc_all.json
insert_4_4_batch_25/ibc_none.json
insert_4_4_batch_256/ibc_all.json
insert_4_4_batch_256/ibc_max_4.json
insert_4_4_batch_256/ibc_none.json
insert_4_4_single/ibc_none.json

<!-- The core technical proposal. Include:
     - Type definitions (structs, traits, type aliases)
     - API signatures
     - Module structure
     - Algorithms / pseudocode where helpful

     Use Rust code blocks for type/API definitions. -->

## Trade-offs

<!-- Describe the key design trade-offs and alternative approaches considered.
     For each alternative, explain what it is, its pros/cons, and why it was
     not chosen (or under what conditions it might be preferred). -->

## Benchmark Results

<!-- If applicable, include performance measurements.
     State the configuration (hardware, dataset, parameters) and present results in tables. -->

## Future Work

<!-- Items explicitly deferred from this RFC. Use a checkbox list. -->

- [ ] Future item one
- [ ] Future item two

## References

<!-- Links to papers, prior art, related issues, or PRs. -->

1. [Reference title](URL)
