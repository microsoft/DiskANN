# Online in-memory IVF index

This design covers an online inverted-file (IVF) index that maintains and searches posting lists in memory. A static builder and disk-backed search are out of scope. The [Graph IVF online implementation](https://github.com/microsoft/DiskANN/blob/90cb5cafc75199d407873141b3029610e33f653d/diskann-graphivf/src/online.rs) is a reference, not the specification.

The [agreed behavior](#agreed-behavior) is the contract. The [component reviews](#component-reviews) record agreed sketches and open decisions. The [proposed module layout](#proposed-module-layout) shows where those responsibilities live.

## Agreed behavior

### Data and ownership

- **Points.** Each posting list stores the caller-supplied IDs (`PointId`) of its members. A point keeps its ID when it moves. The algorithm assigns each live point to one list; the storage layer need not enforce uniqueness across lists independently.
- **Vectors.** The index owns inserted vectors. The first iteration supports `f32`, `f16`, and MinMax; spherical quantization is out of scope for v1. Every point's stored representation is fixed at insertion. For quantized rows, the codes and quantizer state suffice without the original vector. Moving a point preserves its codes and their interpretation, so its score for the same query and metric does not change.
- **Centroids.** The index owns the `f32` centroids and their `ListId`s. It starts with supplied seed centroids (for example, a few initial input rows). In v1, a centroid's coordinates are immutable for its live `ListId`, and retired IDs are not reused.
- **Routing.** Find the nearest or top-k eligible centroids for a vector or an existing list's centroid, with a predicate on list IDs. Start with a flat scan that a graph router can replace without changing the IVF algorithm.

### Batch mutations

Inserts and deletes are batched to amortize list maintenance. All fitting, routing, and reassignment during mutations use L2. Search cannot overlap a mutation.

Duplicate insert IDs and missing delete IDs are errors. A handled error may leave part of a batch applied. Each completed step must leave the lists and point lookup in agreement about the live vectors, and the router in agreement with the live centroids. If an error occurs, report which point changes were applied separately from any unfinished maintenance. Maintenance must be retryable without reinserting or redeleting those points. Recovery from process failure is out of scope.

Split and merge thresholds trigger one maintenance pass per user batch; they are not size bounds. A degenerate split or a merge that overfills a survivor is a valid outcome, not a maintenance failure. Do not recursively split or merge just to enforce a threshold.

#### Insert, split, and reassign

1. Route each incoming `(PointId, vector)` to its nearest centroid. Let `S` be the touched lists whose post-insert size is `>= split_threshold`.
2. For each parent in `S`, fit k-means on its members to obtain the target number of children (usually two). Initially assign each member to its nearest child of that parent.
3. For each new child `c`, find its `reassign_neighbors` nearest eligible centroids, excluding the parents in `S`. Children from the same or another split in this batch may be neighbors.
4. Build candidate destinations in both directions: each child can send points to its neighbors, and each neighbor can send points to any child that selected it. For each affected list, assign its points to the closest candidate, including the option to stay in their current list.

#### Delete and merge

1. Mark the requested point IDs deleted in their lists. Let `S` be the touched lists whose remaining live size is `< merge_threshold`.
2. For each list in `S`, use its **existing centroid** to find up to `merge_neighbors` nearest surviving centroids. Exclude every list in `S`.
3. Move each remaining live point to its nearest eligible destination, then retire the source list and centroid. If there is no eligible destination, keep the source list and centroid; the requested deletions still take effect.

### Search and correctness

Each query chooses its metric (L2, cosine, or inner product), the number of lists to probe (`nprobe`), and the number of hits (`k`). Use that metric both to select centroids and to score live points in the selected lists. Return up to `k` original point IDs with their distances. The same index serves all three metrics without rebuilding or re-encoding.

**Full-probe check:** Probing every live list must produce the same top-k as scoring every live point directly with the same metric and stored representation, including after splits, merges, and deletes. Allow for ties and numerical tolerance. For quantized data, the reference is a scan of the codes with their quantizer state; recall against original `f32` vectors measures quantization quality instead.

## Component reviews

Review these contracts in order. For each round, walk through one operation and one failure case, agree on the smallest API that supports them, then check the box. A check means design agreement, not implementation; unchecked sketches are proposals.

### 1. Partition

- [x] ID-only posting lists, reverse lookup by point ID, and the partition API below.

The index chooses destinations; only the partition changes membership. Its sole generic parameter is the vector store. It owns neither centroids nor split/merge policy.

```rust,ignore
struct Partition<P: VectorStore> {
    lists: HashMap<ListId, PostingList>,
    locations: HashMap<PointId, Location>,
    vectors: P,
}

struct PostingList { ids: Vec<PointId> }
struct Location { list: ListId, slot: usize }
```

**Membership invariant:** Every live ID has a private `Location` with read-only `list()` and `slot()` accessors, and every entry's ID maps back to that exact list and slot. Insert appends; when `swap_remove` moves the last member into the gap, that member inherits the removed point's location. This gives expected amortized O(1) insert, membership check, and removal without a per-list hash set. Slots and list order are private; callers plan moves by point ID, never by slot.

**API sketch** (signatures only; `P::Vectors<'a>` is the store's input batch type):

```rust,ignore
impl<P: VectorStore> Partition<P> {
    fn new(empty_store: P) -> Self;
    fn create_list(&mut self, list: ListId) -> Result<(), PartitionError>;
    fn retire_empty_list(&mut self, list: ListId) -> Result<(), PartitionError>;

    fn members(&self, list: ListId) -> Option<&[PointId]>;
    fn list_of(&self, id: PointId) -> Option<ListId>;
    fn contains(&self, list: ListId, id: PointId) -> bool;

    fn insert_routed(&mut self, ids: &[PointId], vectors: P::Vectors<'_>,
                     destinations: &[ListId]) -> Result<(), PartitionError>;
    fn reassign(&mut self, moves: &[(PointId, ListId)]) -> Result<(), PartitionError>;
    fn delete_batch(&mut self, ids: &[PointId]) -> Result<Vec<ListId>, PartitionError>;

    fn store(&self) -> &P;
}
```

- **Errors:** Partition callers can match [membership errors](src/partition.rs) by variant and inspect the offending IDs or counts. For a backend failure, the partition converts the store's error into `ANNError` once and returns `PartitionError::Store` without adding context. Propagating that variant to the index forwards the same `ANNError` rather than wrapping it again. `PartitionError::Inconsistent` instead means the partition's own bookkeeping is broken: a bug, not bad input. It can surface after the store applied the call, so it is not retryable.
- **List lifecycle:** The index supplies list IDs; the partition does not allocate or recycle them. `members` distinguishes an empty live list (`Some(&[])`) from an unknown or retired list (`None`). Retirement rejects a nonempty list.
- **Batch operations:** `insert_routed` takes one row and destination per ID. `reassign` takes one destination per point: repeated IDs are rejected, and staying in the same list is a no-op. A delete batch is a set: repeating a present ID in one call deletes it once; deleting it in a later call is an error. On success, `delete_batch` returns the distinct lists touched so the index can check for underflow.
- **Store boundary:** The partition notifies the store when lists open or retire. Inserts and deletes carry a placement `(id, list)`; moves carry a relocation `(id, from, to)`. A flat store ignores moves; a list-packed store may relocate an encoded row without re-encoding it. For search, the index gets live IDs from `members(list)` and uses `store()` for read-only access to the store's `SearchAccessor`.

**Move and failure example:** Move `42` from `A = [42, 9]` to an empty B. Point `9` now occupies `(A, 0)`, and `42` occupies `(B, 0)`, so a later delete of `42` finds B directly. If B does not exist or the store cannot prepare the relocation, `42` stays in A. Validate and reserve bookkeeping before publishing the move: earlier steps in a batch may stand, but a handled error must not leave the store and membership disagreeing about a point.

### 2. VectorStore

- [x] Build-only store API, logical dimension, and per-call mutation guarantees.

Construct [placement and relocation records](src/store/mod.rs) with `Placement::new(id, list)` and `Relocation::new(id, from, to)`. Read their IDs through accessors; callers do not depend on the field layout.

```rust,ignore
trait VectorStore {
    type Vectors<'a>;
    type Error: diskann::error::StandardError;

    fn logical_dim(&self) -> usize;
    fn create_list(&mut self, list: ListId) -> Result<(), Self::Error>;
    fn retire_empty_list(&mut self, list: ListId) -> Result<(), Self::Error>;

    fn insert(
        &mut self,
        placements: &[Placement],
        vectors: Self::Vectors<'_>,
    ) -> Result<(), Self::Error>;
    fn relocate(&mut self, moves: &[Relocation]) -> Result<(), Self::Error>;
    fn remove(&mut self, points: &[Placement]) -> Result<(), Self::Error>;

    fn read_for_fit(
        &self,
        points: &[Placement],
        out: rowmajor::Mut<'_, f32>,
    ) -> Result<(), Self::Error>;
}
```

- **Error type:** Each implementation chooses one error type for its fallible operations. Direct callers, including fitting reads, can match that type without downcasting. A backend can also choose `ANNError`; the partition's error type does not depend on the backend.
- **Insert:** `Vectors<'a>` is the store's input batch type, not necessarily a matrix. The [centroid router](#4-centroidrouter) has already borrowed this batch and chosen its destinations. `placements[i]` identifies row `i` and its list. After a successful insert the store owns the row contents; it needs neither a row visitor nor a routing callback.
- **Relocate:** An ID-keyed store can ignore moves. A list-packed store may move the existing encoded row and its metadata, but must not re-encode it.
- **Read for fitting:** `read_for_fit` reads stored points, not incoming rows. The caller supplies `points.len()` rows and `logical_dim()` columns of scratch space. Output row `i` holds the coordinates of `points[i]` in centroid space; quantized coordinates may be approximate. The index also uses `logical_dim()` to check an independently constructed store against its seed centroids.
- **Failure guarantee:** Each mutating store call is all-or-nothing. For example, if encoding the second row of an insert fails, neither row from that call becomes visible. The partition reserves its bookkeeping before the call and publishes the membership changes on success. A user batch may span several store calls; earlier successful calls need not be rolled back.

#### V1 storage: one flat store, two row formats

- [x] Implement `VectorStore` once for `FlatStore<F>`, with `Plain<T>` and `MinMaxRows<BITS>` as the v1 formats.

As in the [in-memory representation layer](../diskann-inmem/src/repr/mod.rs), separate slot management from how a row is written. The IVF store needs no graph adjacency.

```rust,ignore
struct FlatStore<F: RowFormat> {
    format: F,
    rows: Vec<F::Unit>,
    slot_of: HashMap<PointId, usize>,
    free_slots: Vec<usize>,
}

trait RowFormat {
    type Unit: Copy + Default;
    type Vectors<'a>;

    fn logical_dim(&self) -> usize;
    fn slot_width(&self) -> usize;
    fn validate_batch(&self, src: &Self::Vectors<'_>, expected_rows: usize) -> ANNResult<()>;
    fn write_row(&self, src: &Self::Vectors<'_>, i: usize, dst: &mut [Self::Unit]) -> ANNResult<()>;
    fn read_for_fit(&self, src: &[Self::Unit], dst: &mut [f32]) -> ANNResult<()>;
}
```

`RowFormat` is private. The store forwards its input batch type to `F::Vectors<'a>`; the format validates the batch and interprets individual rows, but never sees point IDs, list IDs, or the free list.

**Slot invariant:** For a fixed width `w = format.slot_width()` measured in `F::Unit`s, slot `s` occupies `rows[s * w .. (s + 1) * w]`. Between calls, each slot in `rows` is either mapped to one live point or appears exactly once in `free_slots`. A store slot is independent of the point's offset in its posting list: creating or retiring an empty list and reassigning a point require no work in `FlatStore`.

| Row format | Slot contents | Write and read for fitting |
| --- | --- | --- |
| `Plain<f32>` | `logical_dim` units of `f32` | Copy in and copy out. |
| `Plain<f16>` | `logical_dim` units of `f16` | Copy in and widen into the caller's `f32` scratch. Both plain formats share the `Plain<T>` implementation and can use the [existing scalar conversions](../diskann/src/utils/vector_repr.rs). |
| `MinMaxRows<BITS>` | `u8` units; `Data::<BITS>::canonical_bytes(quantizer.output_dim())` | Encode the packed codes **and** compensation metadata into the [canonical row](../diskann-quantization/src/meta/vector.rs). Use the identity transform in v1 so [MinMax decompression](../diskann-quantization/src/minmax/vectors.rs) writes fitting coordinates in centroid space. |

**Shared batch operations:**

1. **Insert:** Validate row count, dimensions, and IDs (including duplicates). Reserve capacity in `rows` and `slot_of`. Plan slots from the free list first, appending only what is needed; do not pop those free entries yet. Write into the unpublished slots. Once every row succeeds, consume the chosen free entries and publish the ID mappings. On failure, truncate `rows` to its original length: writes into previously free slots remain invisible, and no live row was overwritten.
2. **Delete:** Resolve and validate the whole set of removals and reserve free-list capacity before erasing mappings. Recycle each removed slot once; surviving rows do not shift.
3. **Read for fitting:** Validate the output shape once, gather slots by point ID in placement order, and delegate only the per-row decode to the format.

**Rollback test case:** Start with one free slot and insert two points. The first uses the free slot, the second needs an appended slot, and encoding the second fails. Neither new ID may be visible, the live rows must be unchanged, and the next insert must still be able to reuse the original free slot.

#### Search stays separate

A searchable store also implements `SearchAccessor`; build-only code needs no such bound. It prepares a scorer once per query and emits `(PointId, distance)` once per supplied live ID, in any order. The index combines results across lists.

- [ ] Settle the separate `SearchAccessor` signatures for query preparation and list scanning.

### 3. CentroidTable

- [x] `FlatCentroids` owns the live centroid table and implements routing over it. The index never has to synchronize two separately mutable objects.

```rust,ignore
struct FlatCentroids {
    values: rowmajor::Resizable<f32>,
    row_to_id: Vec<ListId>,
    id_to_row: HashMap<ListId, usize>,
    next_id: ListId,
}
```

**Layout:** The first `row_to_id.len()` matrix rows are live, and `id_to_row[row_to_id[r]] == r` for every live row `r`. A flat scan reads only that prefix; lookup by ID uses the reverse map. Spare or prepared rows are not routable. The seed width is checked against the vector store's `logical_dim()` at construction; thereafter `values.ncols()` supplies the width internally. There is no separate dimension field or public router `dim()` getter.

**Growth and retirement:** Preparing an addition checks `next_id` for exhaustion, reserves space in both mappings, and fills the next unpublished matrix row, growing the matrix if needed. Publishing installs the mappings; abandoning the preparation can leave spare capacity. Publishing a prepared retirement moves the last live row into the hole, fixes its mapping, and shortens the live prefix. Physical rows can be reused; `ListId`s remain monotonic.

**Matrix dependency (separate PR):** This uses a planned `resize_rows_preserving(new_rows)` on [`rowmajor::Resizable`](../diskann-utils/src/views/rowmajor.rs), not the existing scratch `resize`. It must preserve the column count (even at zero rows) and the first `min(old_rows, new_rows)` rows, including across reallocation; an invalid shape leaves the matrix unchanged. Fill new rows before publishing their IDs. Implementing this helper is outside the IVF work.

### 4. CentroidRouter

- [x] Build-side centroid lifecycle and list-neighbor lookup (`CentroidRouter`), plus insertion routing for a supported input batch (`AssignBatch<B>`).

```rust,ignore
trait PreparedCentroidChange {
    fn id(&self) -> ListId;
    fn publish(self);
}

trait CentroidRouter {
    type Prepared<'a>: PreparedCentroidChange where Self: 'a;

    fn get(&self, id: ListId) -> Option<&[f32]>;
    fn iter_live(&self) -> impl ExactSizeIterator<Item = (ListId, &[f32])> + '_;

    fn prepare_add(&mut self, center: &[f32]) -> ANNResult<Self::Prepared<'_>>;
    fn prepare_retire(&mut self, id: ListId) -> ANNResult<Self::Prepared<'_>>;

    fn nearest_lists(
        &self,
        anchor: ListId,
        count: usize,
        eligible: impl Fn(ListId) -> bool,
    ) -> ANNResult<Vec<ListId>>;
}

trait AssignBatch<B: ?Sized>: CentroidRouter {
    fn assign_batch(&self, vectors: &B) -> ANNResult<Vec<ListId>>;
}
```

**Lifecycle:** Preparation borrows the router and completes all fallible work without changing which IDs are live. Dropping an unpublished guard leaves the live centroids unchanged; `publish(self)` commits without allocation or failure. A future graph router must prepare its edge changes under the same contract. No caller-visible `sync` or in-place centroid `update` is needed. The index uses this guard for [pair publication](#pair-publication).

**Maintenance:** `nearest_lists` returns up to `count` distinct eligible live IDs, excluding the anchor itself, nearest first under L2. `FlatCentroids` computes the ranking exactly. A split uses a newly added child as the anchor and excludes the splitting parents. A merge uses the existing underfull centroid *before retirement* and excludes the merge set. The predicate filters destinations, not the anchor. An unknown or retired anchor is an error; no eligible destination is a successful empty result. This finds candidate lists; reassignment still compares each member point against those candidates.

**Insertion:** Only `insert_batch` needs `C: AssignBatch<P::Vectors<'a>>`. The assigner borrows the store's opaque batch and returns one live `ListId` per row in input order, using L2. A nonempty batch with no live centroids is an error. On success `destinations[i]` belongs to `ids[i]`; the index forwards the same batch without unpacking it:

```rust,ignore
let destinations = self.centroids.assign_batch(&vectors)?;
self.partition.insert_routed(ids, vectors, &destinations)?;
```

**Search stays separate:** Probing centroids with an arbitrary query vector and a caller-selected metric is a search-side operation, not a build-side `nearest_lists` overload. A full probe can use `iter_live()` rather than depend on approximate routing.

### 5. IvfIndex

**Draft public API:** Keep insert, split, reassignment, and merge in one index. `C` is the single centroid component. Search takes a logical `f32` query regardless of storage format; its search-side centroid probing bound is not yet specified.

```rust,ignore
struct IvfIndex<P: VectorStore, C = FlatCentroids> {
    partition: Partition<P>,
    centroids: C,
    config: IvfConfig,  // split and merge policy, not a query metric
}

struct SearchParams { k: usize, nprobe: usize, metric: Metric }

impl<P: VectorStore, C: CentroidRouter> IvfIndex<P, C> {
    pub fn with_seeds(config: IvfConfig, store: P, centroids: C, seeds: rowmajor::Ref<'_, f32>) -> ANNResult<Self>;
    pub fn insert_batch<'a>(&mut self, ids: &[PointId], vectors: P::Vectors<'a>) -> ANNResult<()>
    where C: AssignBatch<P::Vectors<'a>>;
    pub fn delete_batch(&mut self, ids: &[PointId]) -> ANNResult<()>;
    pub fn search(&self, query: &[f32], params: SearchParams) -> ANNResult<Vec<Neighbor<PointId>>>
    where P: SearchAccessor;
}
```

- [ ] Finalize the public signatures and types for reporting applied point changes and resuming unfinished maintenance. Settle the returned inner-product score convention (proposed: negative dot product so smaller is better).

#### Pair publication

The smallest unit the index publishes is **one centroid and its posting list**. Whenever an index operation returns, including on error, a `ListId` is routable if and only if its posting list exists. Use these private helpers for seeds and split children, and for retiring emptied split parents and merge victims:

```rust,ignore
impl<P: VectorStore, C: CentroidRouter> IvfIndex<P, C> {
    fn open_pair(&mut self, center: &[f32]) -> ANNResult<ListId> {
        let pending = self.centroids.prepare_add(center)?;
        let id = pending.id();
        self.partition.create_list(id)?;
        pending.publish();
        Ok(id)
    }

    fn retire_pair(&mut self, id: ListId) -> ANNResult<()> {
        let pending = self.centroids.prepare_retire(id)?;
        self.partition.retire_empty_list(id)?;
        pending.publish();
        Ok(())
    }
}
```

The partition call is the **last fallible step**: it already coordinates list membership with the vector store. If it fails, `?` drops the guard. On an open failure neither side is live; on a retirement failure both remain live. After partition success, exclusive mutation prevents a search from observing the interval before `publish()`. Neither the partition nor the store needs another guard or a compensating rollback call.

Atomicity is per pair, not per split or merge. If opening child B succeeds and opening child C fails, B remains a valid empty pair, C is absent, and the parent still owns its members. Retain B's ID in the maintenance plan: resume at C, then select neighborhoods after all children are open. Likewise, if retirement fails after the points have moved, retry retirement without replaying the moves or deletes.

## Proposed module layout

Organize by responsibility, with interchangeable implementations next to their contracts. This is the intended layout as the phases land, not a list of files to create up front.

```text
src/
  lib.rs                 Public entry points and re-exports
  ids.rs                 PointId and ListId
  partition.rs           Posting lists, reverse lookup, and membership changes
  store/
    mod.rs               VectorStore, Placement, Relocation
    flat.rs              FlatStore: slots, ID lookup, and atomic batch writes
    format/
      mod.rs             Private RowFormat contract
      plain.rs           Plain<T> for f32 and f16
      minmax.rs          MinMax encoding and fitting reads
  centroids/
    mod.rs               CentroidRouter and AssignBatch<B>
    flat.rs              FlatCentroids: dense table and exact routing
  clustering/
    mod.rs               Fitting boundary: point coordinates in, child centers out
    kmeans.rs            First fitter
  search.rs              SearchParams and query-only contracts, including SearchAccessor
  index/
    mod.rs               IvfIndex, IvfConfig, and seeded construction
    insert.rs            Route inserts; decide splits and plan reassignment
    delete.rs            Remove points; decide merges and plan survivor moves
    query.rs             Probe centroids, scan live members, select top-k
```

Three boundaries keep extensions local:

- **Routing is not clustering.** A future `centroids/graph.rs` implements centroid lifecycle, filtered lookup, and batch assignment as one backend. The index never synchronizes graph edges. A new fitter instead goes in `clustering/`: it works on the `f32` rows returned by `read_for_fit`, without allocating list IDs or moving points. The index decides **when** to split; the fitter decides **where** the child centers go.
- **Encoding is not layout.** A new fixed-width encoding belongs beside `format/minmax.rs` and reuses `FlatStore`. A backend that physically packs rows by list belongs beside `store/flat.rs` and implements `VectorStore`. Neither changes `Partition`. If a backend introduces a new input batch type, the chosen centroid backend must support `AssignBatch` for that type; the index still passes the batch through unopened.
- **Search is not a build requirement.** `search.rs` owns the query-only contracts, not concrete backends. Searchable stores and centroid backends supply their implementations; `index/query.rs` composes them. `Partition` owns membership, not scanning or top-k.

Expose the index and caller-facing configuration through the crate root and keep backend contracts available through their domain modules. Keep posting-list internals, slot offsets, and `RowFormat` private. Start Phase 1 with `ids.rs`, `partition.rs`, and `store/mod.rs`, with a failure-injecting store local to the partition tests. Add other modules and dependencies only when their first implementation lands.

## Implementation conventions

- Follow the [core provider contracts](../diskann/src/provider.rs): require a capability only on the operation that uses it. Do not unpack a store's opaque batch or require search for a build-only operation.
- Use [typed IDs and sizes](../diskann-inmem/src/num.rs) to distinguish caller identities, list identities, and physical offsets. The first implementation uses distinct `u32` newtypes for point and list IDs; offsets stay private.
- Follow the [in-memory provider's publication order](../diskann-inmem/src/provider/mod.rs): validate and reserve, call the fallible backend, then publish the bookkeeping without another fallible step. Borrow state rather than exposing mutable maps or adding locks where `&mut self` already excludes readers.
- Give a component's expected validation failures concrete types, as in the [in-memory ID map](../diskann-inmem/src/ids.rs). Convert to [`ANNError`](../diskann/src/error/ann_error.rs) at algorithm boundaries with caller tracking; preserve the original cause of store failures. Report a broken private invariant as a distinct error rather than panicking.
- As in the [in-memory representation tests](../diskann-inmem/src/repr/test/mod.rs), compare observable state with an independent reference. Include a handled failure followed by a retry, not just a successful build.
- If an agreed contract cannot support an operation, stop at the failing case, identify the contract and the change it needs, and review it before proceeding. Do not add a fallback or a mutable accessor just to get past it.
