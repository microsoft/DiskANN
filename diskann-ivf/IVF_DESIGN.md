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

**API sketch** (signatures only):

```rust,ignore
impl<P: VectorStore> Partition<P> {
    fn new(empty_store: P) -> Self;
    fn create_list(&mut self, list: ListId) -> Result<(), PartitionError>;
    fn retire_empty_list(&mut self, list: ListId) -> Result<(), PartitionError>;

    fn members(&self, list: ListId) -> Option<&[PointId]>;
    fn list_of(&self, id: PointId) -> Option<ListId>;
    fn contains(&self, list: ListId, id: PointId) -> bool;

    fn fit_centers(&self, list: ListId, kmeans: &KMeans) -> Result<Centers, PartitionError>;
    fn group_by_nearest(&self, list: ListId, centers: &Centers)
        -> Result<Vec<Vec<PointId>>, PartitionError>;

    fn insert_routed(&mut self, ids: &[PointId], rows: rowmajor::Ref<'_, P::Element>,
                     destinations: &[ListId]) -> Result<(), PartitionError>;
    fn reassign(&mut self, moves: &[(PointId, ListId)]) -> Result<(), PartitionError>;
    fn delete_batch(&mut self, ids: &[PointId]) -> Result<Vec<ListId>, PartitionError>;

    fn store(&self) -> &P;
}
```

- **Errors:** Partition callers can match [membership errors](src/partition.rs) by variant and inspect the offending IDs or counts. For a backend failure, the partition converts the store's error into `ANNError` once and returns `PartitionError::Store { applied, source }` without adding context. Propagating that variant to the index forwards the same `ANNError` rather than wrapping it again, so read `applied` first. `PartitionError::Inconsistent` instead means the partition's own bookkeeping is broken: a bug, not bad input. It can surface after the store applied the call, so it is not retryable.
- **List lifecycle:** The index supplies list IDs; the partition does not allocate or recycle them. `members` distinguishes an empty live list (`Some(&[])`) from an unknown or retired list (`None`). Retirement rejects a nonempty list.
- **List computations:** `fit_centers` and `group_by_nearest` pass a list's exact members to the store, which [computes over its own rows](#2-vectorstore). `group_by_nearest` turns the store's center index for each member into one group per center, in member order, so the index pairs groups with their destinations by position instead of indexing. An unknown list is `UnknownList`, a store failure is `Store { applied: 0 }`, and a store answer that does not match the members or the centers is `NearestMismatch`, a bug in the store.
- **Batch operations:** `insert_routed` takes one row and destination per ID. `reassign` takes one destination per point: repeated IDs are rejected, and staying in the same list is a no-op. A delete batch is a set: repeating a present ID in one call deletes it once; deleting it in a later call is an error. On success, `delete_batch` returns the distinct lists touched so the index can check for underflow.
- **Partial batches:** The partition validates and reserves for the whole batch first, including the row count and width for `insert_routed`, so invalid input publishes nothing. It then makes one store call per point and publishes each change after the store accepts it. If the store fails, the first `applied` input entries stay in effect and nothing is rolled back. A same-list move or a repeated delete ID takes effect without a store call.
- **Store boundary:** The partition notifies the store when lists open or retire. Each store call carries one point: inserts and deletes carry a placement `(id, list)`; moves carry a relocation `(id, from, to)`. A flat store ignores moves; a list-packed store may relocate an encoded row without re-encoding it. For search, the index gets live IDs from `members(list)` and uses `store()` for read-only access to the store's `SearchAccessor`.

**Move and failure example:** Move `42` from `A = [42, 9]` to an empty B. Point `9` now occupies `(A, 0)`, and `42` occupies `(B, 0)`, so a later delete of `42` finds B directly. If B does not exist or the store cannot prepare the relocation, `42` stays in A. Validate and reserve bookkeeping before publishing the move: earlier steps in a batch may stand, but a handled error must not leave the store and membership disagreeing about a point.

### 2. VectorStore

- [x] Build-only store API, logical dimension, per-point mutation guarantees, and the computations over stored rows that list maintenance needs.

Construct [placement, relocation, and member records](src/store/mod.rs) with `Placement::new(id, list)`, `Relocation::new(id, from, to)`, and `Members::new(list, ids)`. Read their IDs through accessors; callers do not depend on the field layout.

```rust,ignore
trait VectorStore {
    type Element;
    type Error: diskann::error::StandardError;

    fn logical_dim(&self) -> NonZeroUsize;
    fn create_list(&mut self, list: ListId) -> Result<(), Self::Error>;
    fn retire_empty_list(&mut self, list: ListId) -> Result<(), Self::Error>;

    fn insert(&mut self, point: Placement, row: &[Self::Element]) -> Result<(), Self::Error>;
    fn relocate(&mut self, change: Relocation) -> Result<(), Self::Error>;
    fn remove(&mut self, point: Placement) -> Result<(), Self::Error>;

    fn fit_centers(&self, members: Members<'_>, kmeans: &KMeans) -> Result<Centers, Self::Error>;
    fn nearest_centers(&self, members: Members<'_>, centers: &Centers)
        -> Result<Vec<usize>, Self::Error>;
}
```

- **Error type:** Each implementation chooses one error type for its fallible operations. Direct callers, including callers of the computations, can match that type without downcasting. A backend can also choose `ANNError`; the partition's error type does not depend on the backend.
- **Insert:** One call stores one routed row of `logical_dim()` elements under `point`, which names its list. The [centroid router](#4-centroidrouter) has already chosen the list. After a successful insert the store owns the row's contents.
- **Relocate:** An ID-keyed store can ignore moves. A list-packed store may move the existing encoded row and its metadata, but must not re-encode it.
- **Computations over stored rows:** Rows never leave the store. `fit_centers` fits k-means to a list's rows, taken in member order. `nearest_centers` returns the index of each member's nearest center, in member order, as [`Centers::nearest`](#5-clustering) chooses it. The index passes in list IDs and a few centers, fitted or borrowed from the router, and gets back only centers and indices. Because each store implements both, each can specialize: `FlatStore` decodes one row at a time to compare it with the centers and decodes a whole list only to fit it; a store that keeps a list's rows together could fit them in place; a store that keeps rows encoded could compare the codes with the centers directly, approximately. The index also uses `logical_dim()` to check an independently constructed store against its seed centroids.
- **Failure guarantee:** Each mutating store call changes one point and is all-or-nothing: if encoding a row fails, that point is not stored. Batch validation and partial-batch reporting belong to the [partition](#1-partition), which reserves its bookkeeping before each call and publishes the change after it succeeds.

Alternatives considered: reading a list's rows out of the store and assigning them in the router (`read_for_fit`, `Partition::read_list`, and the router's `AssignAmong`) copied the large side, a list's rows, to compare it with a few centroids, and left no store a way to specialize. Moving whole splits and reassignments into the store would instead repeat the store-independent orchestration, publishing pairs and ordering commits, in every store. The hooks are on the store type rather than on `Partition<S>` because another crate cannot implement this crate's traits for `Partition<TheirStore>`.

#### Input representation

- [x] Each store declares one input element type, and rows arrive as `&[Self::Element]`. Revisit when adding quantized stores such as MinMax.

Because the store takes one point per call, the partition splits the caller's batch into rows and checks its shape, so it must know the batch's structure. Three options were compared:

| | (a) `type Element` (chosen) | (b′) `Insert<E>` | (b) `Insert<V>` + `Batch` |
| --- | --- | --- | --- |
| Store input | `insert(point, &[Self::Element])` | One `Insert<E>` impl per accepted element; `insert(point, &[E])` | One `Insert<V>` impl per accepted input; `insert(point, V)` |
| Caller's batch | `rowmajor::Ref<'_, P::Element>` | `rowmajor::Ref<'_, E>` | Any `B: Batch` whose `B::Row` the store accepts |
| Input types per store | One | Several element types | Anything a batch yields |
| Inputs that are not dense rows | No | No | Yes: multi-vector, sparse, or pre-encoded |
| Up-front shape check | Partition compares rows and columns | Same as (a) | Needs a store `check` hook and a second pass over the rows |
| Router key | `Assign<E>` | `Assign<E>` | `Assign<B>` |

- **(a)** needs no lifetime-parameterized associated types or higher-ranked bounds. A format's input `Element` and storage `Unit` are already independent, so "`f32` in, `f16` stored" is just another format.
- **(b′)** makes the element a trait parameter so one store can accept several element types. For example, MinMax could encode `f16` rows as well as `f32` rows, because its `compress_into` accepts any `T: Into<f32>`. It costs one trait and `P: Insert<E>` bounds on the insert paths; the partition still checks shapes directly.
- **(b)** follows `diskann-inmem`'s overloadable [`Set<T>`](../diskann-inmem/src/repr/mod.rs), whose own comments call its insert bounds unnecessarily complicated. Its literal shape, with rows borrowed from the batch (`type Row<'a>` and `P: for<'r> Insert<B::Row<'r>>`), does not compile (E0277). Tying the row lifetime to the batch's data instead (`type Row = &'a [T]`, through `rowmajor::Ref::into_slice`) does.

When adding a quantized format, choose (b′) if a store should accept more than one input element type, and (b) only if non-dense inputs are planned.

#### V1 storage: one flat store, two row formats

- [x] Implement `VectorStore` once for `FlatStore<F>`, with `Plain<T>` and `MinMaxRows<BITS>` as the v1 formats.

As in the [in-memory representation layer](../diskann-inmem/src/repr/mod.rs), separate slot management from how a row is written. The IVF store needs no graph adjacency.

```rust,ignore
struct FlatStore<F: RowFormat> {
    format: F,
    slots: Slots<F::Unit>,
    scratch: Vec<F::Unit>,  // one encoded row
}

struct Slots<U> {
    rows: SlotRows<U>,
    slot_of: HashMap<PointId, usize>,
    free_slots: Vec<usize>,
}

struct SlotRows<U> { units: Vec<U>, width: usize, len: usize }

trait RowFormat: Sealed {
    type Element;
    type Unit: Copy + Default;
    type Error: std::error::Error + Send + Sync + 'static;

    fn logical_dim(&self) -> NonZeroUsize;
    fn slot_width(&self) -> usize;
    fn write_row(&self, row: &[Self::Element], slot: &mut [Self::Unit]) -> Result<(), Self::Error>;
    fn decode(&self, slot: &[Self::Unit], out: &mut [f32]) -> Result<(), Self::Error>;
}
```

`FlatStore<F>` stores one row of `F::Element` per insert. It checks the row's length and has the [format](src/store/format/mod.rs) encode it into one slot's worth of units; the format never sees point IDs, list IDs, or the free list. `RowFormat` is sealed rather than private because the store's public `Element` type names `F::Element`, and a private trait there does not compile. Callers can use the formats but cannot name or implement the trait. Each format has its own low-level error type, which need not convert to `ANNError`. [`FlatStoreError<E>`](src/store/flat/mod.rs) carries it unchanged alongside the store's own validation errors and converts to `ANNError` as a whole. A rejected call leaves the stored rows unchanged; broken slot bookkeeping is reported as `Inconsistent`, a bug rather than bad input.

**Slot management:** [`Slots<U>`](src/store/flat/slots.rs) owns which point holds which slot and where each slot's units live; it stores already-encoded rows and never sees a format. `FlatStore` is left with shape checks and format calls, and never handles a slot number. Inside `Slots`, `SlotRows<U>` does the slot arithmetic and stores the slot count explicitly.

**Slot invariant:** For a fixed width `w = format.slot_width()` measured in `F::Unit`s, slot `s` occupies `units[s * w .. (s + 1) * w]`. Between calls, each of the `len` slots is either mapped to one live point or appears exactly once in `free_slots`. Storing `len` means zero-width rows need no special case. A store slot is independent of the point's offset in its posting list: creating or retiring an empty list and reassigning a point require no work in `FlatStore`.

| Row format | Slot contents | Write and decode |
| --- | --- | --- |
| `Plain<f32>` | `logical_dim` units of `f32` | Copy in and copy out. |
| `Plain<f16>` | `logical_dim` units of `f16` | Copy in and widen into the caller's `f32` scratch with the [SIMD slice conversion](../diskann-vector/src/conversion.rs). |
| `MinMaxRows<BITS>` | `u8` units; `Data::<BITS>::canonical_bytes(quantizer.output_dim())` | Encode the packed codes **and** compensation metadata into the [canonical row](../diskann-quantization/src/meta/vector.rs). Use the identity transform in v1 so [MinMax decompression](../diskann-quantization/src/minmax/vectors.rs) decodes coordinates in centroid space. |

Each plain element type implements `RowFormat` directly rather than through `diskann`'s `VectorRepr`, which is slated for removal. One macro generates both implementations; they differ only in how a slot widens to `f32`. A plain format fails only if a row, slot, or output slice has the wrong length. Because the store sizes every slice, that indicates a bug, and the format reports it instead of panicking. The plain formats land first; MinMax follows as another format without changes to `FlatStore`.

**Operations:**

1. **Insert:** Check the row's length and encode it into `scratch`. Then `Slots` checks that the point is new and reserves one mapping, plus room for a slot if none is free. Only then does it copy the encoded row into the most recently freed slot or append one, pop the reused free entry, and publish the mapping; none of these steps can fail. A row the format rejects never reaches `Slots`, so nothing needs to be rolled back.
2. **Delete:** Reserve one free-list entry before erasing the mapping, then recycle the slot; surviving rows do not shift. An unknown point is an error.
3. **Computations:** Look up each member's slot and have the format decode it. `nearest_centers` checks the centers' width once and decodes one row at a time into a one-row scratch; `fit_centers` decodes the list into one matrix for k-means.

- [x] Encode into scratch, then commit. Every fallible step precedes the first change, so a failed insert needs no undo.

This costs one row copy per insert, which is small next to routing the row against every centroid. The alternative was a `diskann-inmem`-style guard, like its slot [`Exclusive`](../diskann-inmem/src/store/mod.rs): reserve a slot, let the format write in place, then `publish()`, with `Drop` removing an appended slot. It avoids the copy but adds a guard type, a `Drop` implementation, and undo cases for reused and appended slots. Keeping the slot map and the row table in one `Slots` type, rather than two types coordinated by `FlatStore`, gives the slot invariant a single owner. `SlotRows` is local rather than built on `rowmajor::Resizable`.

**Rollback test cases:** A rejected encoding leaves `Slots` unchanged, whether the row would have reused a free slot or appended one, and the failed ID never becomes visible. Plain rows cannot fail once the length is checked, so the store's unit tests use a failing format of their own. `Slots` is tested directly for slot reuse, zero-width rows, and calls it rejects before changing anything.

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
    next_id: Option<ListId>, // `None` once every ID has been issued
}
```

**Layout:** The first `row_to_id.len()` matrix rows are live, and `id_to_row[row_to_id[r]] == r` for every live row `r`. A flat scan reads only that prefix; lookup by ID uses the reverse map. Spare or prepared rows are not routable. [`FlatCentroids::new(dim)`](src/centroids/flat.rs) starts from an empty `0 × dim` table, so `values.ncols()` supplies the width internally; there is no separate dimension field or public router `dim()` getter. The index checks the seeds against the store's `logical_dim()` and requires an empty router, so a router built for another width rejects the first seed.

**IDs:** List IDs are issued in increasing order from 0, and an ID is used up only when its addition is published: an abandoned addition offers the same ID again. A published ID is never reused. Once `u32::MAX` has been issued, additions fail with `IdsExhausted`.

**Growth and retirement:** Preparing an addition checks the center's width, takes `next_id`, reserves one entry in each mapping, and writes the center into the first spare row, appending a zeroed row if none is left. Publishing installs the mappings and advances `next_id`; abandoning the preparation leaves at most a spare row. Preparing a retirement checks every row that publishing touches. Publishing moves the last live centroid into the hole, fixes its mapping, and shortens the live prefix. Physical rows can be reused; `ListId`s remain monotonic. The prepared change needs no `Drop` implementation, because an abandoned change has nothing to undo.

**Matrix growth:** Grow the table with [`Resizable::expand_rows_with`](../diskann-utils/src/views/rowmajor.rs) (#1625), not the scratch `resize`. It appends rows and preserves the column count and every existing row; an invalid shape leaves the matrix unchanged. Because it only appends, the table never shrinks: a retired row stays in the matrix as spare capacity, and the next addition refills a spare row before growing. Unlike the crate's `try_reserve` calls, growth cannot report an allocation failure; it aborts, like `Vec::push`.

### 4. CentroidRouter

- [x] Build-side centroid lifecycle, list-neighbor lookup, and gathering the centroids of named lists (`CentroidRouter`), plus routing rows to their nearest live list (`Assign<E>`).

```rust,ignore
trait CentroidChange {
    fn id(&self) -> ListId;
    fn publish(self);
}

trait CentroidRouter {
    type Error: StandardError;
    type Prepared<'a>: CentroidChange where Self: 'a;

    fn get(&self, id: ListId) -> Option<&[f32]>;
    fn iter_live(&self) -> impl ExactSizeIterator<Item = (ListId, &[f32])> + '_;
    fn gather(&self, lists: &[ListId]) -> Result<Centers, Self::Error>;

    fn prepare_add(&mut self, center: &[f32]) -> Result<Self::Prepared<'_>, Self::Error>;
    fn prepare_retire(&mut self, id: ListId) -> Result<Self::Prepared<'_>, Self::Error>;

    fn nearest_lists(
        &self,
        anchor: ListId,
        count: usize,
        eligible: impl Fn(ListId) -> bool,
    ) -> Result<Vec<ListId>, Self::Error>;
}

trait Assign<E>: CentroidRouter {
    fn assign(&self, rows: rowmajor::Ref<'_, E>) -> Result<Vec<ListId>, Self::Error>;
}
```

**Errors:** As with `VectorStore`, each router chooses one concrete error type, so direct callers can match it without downcasting. [`FlatCentroidsError`](src/centroids/flat.rs) converts to `ANNError` as a whole.

**Lifecycle:** Preparation borrows the router and completes all fallible work without changing which IDs are live. Dropping an unpublished change leaves the live centroids unchanged; `publish(self)` commits without allocation or failure. A future graph router must prepare its edge changes under the same contract. No caller-visible `sync` or in-place centroid `update` is needed. The index uses these changes for [pair publication](#pair-publication).

**Ranking:** Routers rank by squared L2, using `diskann_vector`'s `SquaredL2`, and compare distances with `f32::total_cmp`, so ranking never panics. Inputs are not checked for NaN or infinity. Of equally near lists, `nearest_lists` and `assign` prefer the smaller `ListId`. A fixed order keeps results independent of physical rows, which retirement reorders.

**Maintenance:** `nearest_lists` returns up to `count` distinct eligible live IDs, excluding the anchor itself, nearest first. `FlatCentroids` computes the ranking exactly. A split uses each new child as an anchor; a merge uses the existing underfull centroid *before retirement* and excludes the merge set. The predicate filters destinations, not the anchor. An unknown or retired anchor is an error; no eligible destination is a successful empty result. This finds candidate lists. `gather` then copies their centroids, in order, into [`Centers`](#5-clustering), and the store compares each member's row with them; an unknown list or an empty request is an error.

**Routing:** `assign` routes new points to the nearest live list, one `ListId` per row, in row order; a router that doesn't scan every list, such as a future graph router, may answer approximately. An empty batch gets an empty result; rows with no live list are an error. Only `insert_batch` needs `C: Assign<P::Element>`; maintenance needs only `CentroidRouter`. On success `destinations[i]` belongs to `ids[i]`, and the index passes the same rows to the partition:

```rust,ignore
let destinations = self.centroids.assign(rows).into_ann_result()?;
self.partition.insert_routed(ids, rows, &destinations)?;
```

`FlatCentroids` implements `Assign<E>` once, for every `E` that `SquaredL2` can compare with an `f32` centroid: today `f32` and `f16`. The kernel converts `f16` as it goes, so rows aren't widened into scratch first, and a store whose element type the kernel doesn't support fails to compile at `insert_batch`. `assign` scans the live centroids and breaks ties by `ListId` as it compares, so it needs no sorted copy.

Alternatives considered: an `AssignAmong<E>` operation reassigned rows among lists that the caller named. It needed a store's rows copied out to the router, and a graph router has nothing to offer when comparing rows with a few named centroids; the store now makes that comparison over its own rows, with the centroids from `gather`. Earlier still, one `Assign<E>` took its candidates as `Among::{Live, Lists}`, which put two contracts behind one signature. A prepared candidate set, like a search accessor, adds two traits for reuse across calls that our flows don't need yet.

**Search stays separate:** Probing centroids with an arbitrary query vector and a caller-selected metric is a search-side operation, not a build-side `nearest_lists` overload. A full probe can use `iter_live()` rather than depend on approximate routing.

### 5. Clustering

- [x] `Centers` holds one or more centers and chooses each row's nearest; one concrete fitter, `KMeans`, fits the children of a list that splits. A fitter trait waits for a second fitter.

```rust,ignore
struct Centers { values: rowmajor::Owned<f32> } // at least one row

impl Centers {
    fn new(values: rowmajor::Owned<f32>) -> Option<Self>; // `None` without rows
    fn dim(&self) -> usize;
    fn rows(&self) -> impl ExactSizeIterator<Item = &[f32]>;
    fn nearest<T>(&self, row: &[T]) -> usize;
}

struct KMeans { k: NonZeroUsize, iterations: usize }

impl KMeans {
    const fn new(k: NonZeroUsize, iterations: usize) -> Self;
    const fn k(&self) -> NonZeroUsize;
    fn fit(&self, rows: rowmajor::Ref<'_, f32>) -> Result<Centers, KMeansError>;
}
```

**Centers:** A split's fitted children and the centroids that a router [gathers](#4-centroidrouter) are both `Centers`. A `Centers` is never empty, so `nearest` always has an answer and no store needs an error for missing centers. `nearest` is the one nearest-center rule for splits, reassignment, and merges: squared L2, with the first of equally near centers winning. It is generic over the row element, so a store that holds `f16` rows can compare them without widening.

**Fitting:** The first `k` rows seed the centers, and [`lloyds`](../diskann-quantization/src/algorithms/kmeans/lloyds.rs) refines them for exactly `iterations` rounds; with none, the seeds are the centers. `fit` keeps only the centers: Lloyd's own assignments predate its last update, and each member's child comes from the store's `nearest_centers`. Fitting is deterministic and needs no random generator.

**Degenerate fits:** A center that a round leaves without rows moves to the origin. Repeated seeds therefore restart a center at the origin, and a list of identical rows keeps them all in one child and leaves the others empty. Both are valid splits.

**Errors:** [`KMeansError`](src/clustering.rs) reports fewer rows than `k` and Lloyd's packing failure, and converts to `ANNError` as a whole. The index can't reach the first: `IvfConfig` requires `2 <= k <= split_threshold`, and only lists of at least `split_threshold` points split.

**Index use:** The [split configuration](#6-ivfindex) holds the `KMeans` value. The store fits a splitting parent's rows and finds each member's nearest child, both from `&self`, so parents can be planned in parallel. Committing opens one child per center, in center order, and moves each group of members to its child.

Alternatives considered: k-means++ seeding needs a random generator per parent and fails when a list has fewer distinct rows than `k`. A seeding or assignment policy parameter, as in #1187, adds generics with no second policy to choose. Returning each row's nearest center from `fit` repeated the nearest-center rule that stores already apply.

### 6. IvfIndex

- [x] Seeded construction, batched inserts that split and reassign, and batched deletes that merge. `C` is the single centroid component.

```rust,ignore
struct IvfIndex<P, C = FlatCentroids> {
    partition: Partition<P>,
    centroids: C,
    config: IvfConfig,
}

struct IvfConfig { split: SplitConfig, merge: MergeConfig }
struct SplitConfig {
    pub threshold: NonZeroUsize,
    pub kmeans: KMeans,
    pub reassign_neighbors: Option<NonZeroUsize>,
}
struct MergeConfig { pub threshold: NonZeroUsize, pub neighbors: NonZeroUsize }

impl<P: VectorStore, C: CentroidRouter> IvfIndex<P, C> {
    pub fn with_seeds(config: IvfConfig, store: P, centroids: C, seeds: rowmajor::Ref<'_, f32>)
        -> ANNResult<Self>;
}

impl<P: VectorStore + Sync, C: CentroidRouter + Sync> IvfIndex<P, C> {
    pub fn insert_batch(
        &mut self,
        ids: &[PointId],
        rows: rowmajor::Ref<'_, P::Element>,
        parallelism: Parallelism,
    ) -> ANNResult<()>
    where C: Assign<P::Element>;
    pub fn delete_batch(&mut self, ids: &[PointId], parallelism: Parallelism) -> ANNResult<()>;
}
```

**Configuration:** `IvfConfig::new(split, merge)` checks only that a split fits at least two children and that the split threshold leaves a row for each. A builder like `diskann`'s graph `Config` can replace it later. `with_seeds` requires an empty router and seeds as wide as the store's rows, and opens one list per seed.

**Rounds:** Each maintenance round plans its changes from `&self`, in parallel under `Parallelism::Rayon`, then commits the plans in `ListId` order from `&mut self`. The router searches centroids, the partition's store computes over rows, and the index decides what changes:

1. **Split:** After routing and inserting a batch, each touched list with at least `split.threshold` members is a parent. Planning fits the parent's children and groups its members by nearest child. Committing opens a pair per child, moves each group to its child, and retires the parent.
2. **Reassign:** Unless `split.reassign_neighbors` is `None`, each new child chooses that many nearest lists, and each child and each list it chose are linked in both directions. Each linked list's members are compared with its own centroid first, then its links in `ListId` order: a child's members may move to the lists it chose, and a chosen list's members to the children that chose it. Listing a list first keeps a member in place on a tie. All moves commit as one `reassign`.
3. **Merge:** After a delete batch, each touched list with fewer than `merge.threshold` members finds its `merge.neighbors` nearest lists outside that set. Its members move to their nearest neighbor, and it retires. A list with no eligible neighbor stays.

Reassignment and merges share one step: gather the candidate lists' centroids from the router, group the list's members by nearest candidate in the store, and pair each group with its candidate.

**Parallelism:** Each `insert_batch` and `delete_batch` call takes a `Parallelism`, which changes where its maintenance is planned but never what the index does, so it is an argument rather than configuration. `Parallelism::Sequential`, the default, plans on the calling thread. `Parallelism::Rayon`, behind the default `rayon` feature, plans on Rayon's current pool; make the index call inside a pool's `install` to choose one. Because planning shares `&self` across threads, `insert_batch` and `delete_batch` require `P: Sync` and `C: Sync` whichever variant runs, as `diskann-quantization` does. Planning is deterministic: a failure reports the first failing item in item order, and both variants produce the same index.

**Errors:** `insert_batch` and `delete_batch` propagate the failing step's error with `?`, adding no context: router errors convert with `into_ann_result`, and partition errors convert through `From`, so the error names the list or point that failed. An invalid batch changes nothing; otherwise the steps before the failure stay applied, and each committed step leaves the router and the partition in agreement.

- [ ] Report applied point changes separately from unfinished maintenance, and make maintenance resumable, as the [agreed behavior](#batch-mutations) asks.
- [ ] Search: settle the search-side centroid probing bound and the returned inner-product score convention (proposed: negative dot product so smaller is better). Search takes a logical `f32` query regardless of storage format: `search(&self, query: &[f32], params: SearchParams { k, nprobe, metric })` where `P: SearchAccessor`.

#### Pair publication

The smallest unit the index publishes is **one centroid and its posting list**. Whenever an index operation returns, including on error, a `ListId` is routable if and only if its posting list exists. Use these private helpers for seeds and split children, and for retiring emptied split parents and merge victims:

```rust,ignore
impl<P: VectorStore, C: CentroidRouter> IvfIndex<P, C> {
    fn open_pair(&mut self, center: &[f32]) -> ANNResult<ListId> {
        let pending = self.centroids.prepare_add(center).into_ann_result()?;
        let id = pending.id();
        self.partition.create_list(id)?;
        pending.publish();
        Ok(id)
    }

    fn retire_pair(&mut self, id: ListId) -> ANNResult<()> {
        let pending = self.centroids.prepare_retire(id).into_ann_result()?;
        self.partition.retire_empty_list(id)?;
        pending.publish();
        Ok(())
    }
}
```

The partition call is the **last fallible step**: it already coordinates list membership with the vector store. If it fails, `?` drops the guard. On an open failure neither side is live; on a retirement failure both remain live. After partition success, exclusive mutation prevents a search from observing the interval before `publish()`. Neither the partition nor the store needs another guard or a compensating rollback call.

Atomicity is per pair, not per split or merge. If opening child B succeeds and opening child C fails, B remains a valid empty pair, C is absent, and the parent still owns its members. Likewise, if retirement fails after the points have moved, the parent remains as an empty live list.

## Proposed module layout

Organize by responsibility, with interchangeable implementations next to their contracts. This is the intended layout as the phases land, not a list of files to create up front.

```text
src/
  lib.rs                 Public entry points and re-exports
  ids.rs                 PointId and ListId
  parallel.rs            Parallelism, and the ordered map that plans maintenance
  partition.rs           Posting lists, reverse lookup, membership changes, and list computations
  store/
    mod.rs               VectorStore, Placement, Relocation, Members
    flat/
      mod.rs             FlatStore: shape checks, per-point format calls, and row computations
      slots.rs           Slots: slot ownership, row layout, and atomic per-point changes
    format/
      mod.rs             Sealed RowFormat contract
      plain.rs           Plain<T> for f32 and f16
      minmax.rs          MinMax encoding and decoding
  centroids/
    mod.rs               CentroidRouter and Assign<E>
    flat.rs              FlatCentroids: dense table and exact routing
  clustering.rs          Centers, and KMeans: Lloyd's algorithm seeded with a list's first rows
  search.rs              SearchParams and query-only contracts, including SearchAccessor
  index/
    mod.rs               IvfIndex, seeded construction, pair publication, and shared planning
    config.rs            IvfConfig, SplitConfig, and MergeConfig
    insert.rs            Route inserts; split full lists and reassign around the children
    delete.rs            Remove points; merge underfull lists into their neighbors
    query.rs             Probe centroids, scan live members, select top-k
tests/
  common/
    mod.rs               Seeded element sampling shared by the test targets
  partition/
    main.rs              Partition behavior through its public API
    harness.rs           Reference model and the shared checker
    scenarios.rs         Generic scenarios, run on every real store configuration
    test_store.rs        A store double that asserts notifications and injects failures
  index/
    main.rs              Index behavior through its public API
    harness.rs           The index's invariants, checked after every step
    scenarios.rs         Random batches on every real store configuration, sequential and Rayon
    cases.rs             Small scenarios worked out by hand, including failed maintenance
    faulty.rs            A store wrapper that fails one chosen call
```

Three boundaries keep extensions local:

- **Routing is not clustering.** A future `centroids/graph.rs` implements centroid lifecycle, filtered lookup, and batch assignment as one backend. The index never synchronizes graph edges. Fitting instead lives in `clustering.rs`: `KMeans` works on the `f32` rows that a store decodes in `fit_centers`, without allocating list IDs or moving points, and a second fitter would turn the module into a directory with a shared contract. The index decides **when** to split; the fitter decides **where** the child centers go.
- **Encoding is not layout.** A new fixed-width encoding belongs beside `format/minmax.rs` and reuses `FlatStore`. A backend that physically packs rows by list belongs beside `store/flat/`, implements `VectorStore`, and can specialize the computations over its rows. Neither changes `Partition`. A store with a new input element type needs a centroid backend that supports `Assign` for that element; inputs that are not dense rows need the [input representation](#input-representation) revisited.
- **Search is not a build requirement.** `search.rs` owns the query-only contracts, not concrete backends. Searchable stores and centroid backends supply their implementations; `index/query.rs` composes them. `Partition` owns membership, not scanning or top-k.

Expose the index and caller-facing configuration through the crate root and keep backend contracts available through their domain modules. Keep posting-list internals and slot offsets private, and seal `RowFormat`. Start Phase 1 with `ids.rs`, `partition.rs`, and `store/mod.rs`, with a failure-injecting store in the partition integration tests. Add other modules and dependencies only when their first implementation lands.

## Implementation conventions

- Follow the [core provider contracts](../diskann/src/provider.rs): require a capability only on the operation that uses it. Do not require search for a build-only operation.
- Use [typed IDs and sizes](../diskann-inmem/src/num.rs) to distinguish caller identities, list identities, and physical offsets. The first implementation uses distinct `u32` newtypes for point and list IDs; offsets stay private.
- Use `NonZeroUsize` for every size that must be positive: row dimensions (`Plain::new`, `RowFormat::logical_dim`, `VectorStore::logical_dim`, `FlatCentroids::new`), `KMeans::k`, the split threshold, and the merge threshold and neighbor count. Where turning a feature off is a real choice, make it explicit with `Option<NonZeroUsize>`: `split.reassign_neighbors` is `None` for no reassignment. Keep `usize` where zero is an ordinary value: Lloyd's `iterations` (keep the seeds) and the `count` of `nearest_lists` (no neighbors). Internal counts and offsets, slot widths, and the sizes that errors report stay `usize`.
- Follow the [in-memory provider's publication order](../diskann-inmem/src/provider/mod.rs): validate and reserve, call the fallible backend, then publish the bookkeeping without another fallible step. Borrow state rather than exposing mutable maps or adding locks where `&mut self` already excludes readers.
- Give a component's expected validation failures concrete types, as in the [in-memory ID map](../diskann-inmem/src/ids.rs). Convert to [`ANNError`](../diskann/src/error/ann_error.rs) at algorithm boundaries with caller tracking; preserve the original cause of store failures. Report a broken private invariant as a distinct error rather than panicking.
- Keep error plumbing minimal: propagate with `?` and add no context. Let `#[from]` and `convert_error!` do conversions; convert an associated `Error` type with one `into_ann_result()`, as `diskann`'s graph index does, and wrap a store failure with one `map_err(PartitionError::store(applied))`.
- If an agreed contract cannot support an operation, stop at the failing case, identify the contract and the change it needs, and review it before proceeding. Do not add a fallback or a mutable accessor just to get past it.

### Testing

These rules follow the in-memory provider's tests, such as [`repr/full.rs`](../diskann-inmem/src/repr/full.rs) and its [reference model](../diskann-inmem/src/repr/test/mod.rs).

- **Where tests live.** Test one component in an inline `#[cfg(test)] mod tests` in its module, even when the test uses only public methods; these tests may also inspect private state or implement sealed traits. Put multi-step scenarios through the public API under `tests/`, one target per `src` module, using a directory with `main.rs` when a target needs several files.
- **Write each behavior once.** Make a scenario generic over what varies and run it for each configuration, including degenerate shapes the code supports, such as one-coordinate rows. Integration tests can't name the sealed `RowFormat`, so they are generic over the store (`S: VectorStore`) and receive a constructed one. A macro that expands every scenario for each configuration keeps the configurations from drifting apart; covering `f16` or a new store is one line.
- **Check against an independent reference.** Keep the expected state in a simple model, update it alongside the system, and after every step check everything a caller can observe through one shared checker. Compute expected values without the code under test, for example by widening `f16` with `half` rather than the store's SIMD conversion. Read stored rows back through the computations over them: fitting one center per member with no iterations returns the rows. Where an exact reference would repeat the algorithm, as for the index, check its invariants after every step and work small cases out by hand.
- **Make runs reproducible and failures specific.** Generate data through a small per-element trait, shared in `tests/common`, from a `StdRng` with a fixed seed. Pass a context naming the configuration, seed, and step into shared checkers, and include it in every assertion message.
- **Cover failures, not just success.** Include a rejected or failed call followed by a retry. Match errors by variant with `assert_matches!`.
