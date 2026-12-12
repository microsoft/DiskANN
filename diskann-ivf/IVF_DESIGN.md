# Online in-memory IVF index

This design covers an online inverted-file (IVF) index that maintains and searches posting lists in memory. A static builder and disk-backed search are out of scope. The [Graph IVF online implementation](https://github.com/microsoft/DiskANN/blob/90cb5cafc75199d407873141b3029610e33f653d/diskann-graphivf/src/online.rs) is a reference, not the specification.

The [agreed behavior](#agreed-behavior) is the contract. The [component reviews](#component-reviews) record agreed sketches and open decisions. The [proposed module layout](#proposed-module-layout) shows where those responsibilities live.

## Agreed behavior

### Data and ownership

- **Points.** Each posting list stores the caller-supplied IDs of its members, of the ID type that the lists declare through `diskann`'s `HasId`: `u32` or `u64`. A point keeps its ID when it moves. The algorithm assigns each live point to one list; the posting lists reject an ID that is already live.
- **Vectors.** The index owns inserted vectors. The first iteration supports `f32`, `f16`, and MinMax; spherical quantization is out of scope for v1. Every point's stored representation is fixed at insertion. For quantized rows, the codes and quantizer state suffice without the original vector. Moving a point preserves its codes and their interpretation, so its score for the same query and metric does not change.
- **Centroids.** The index owns the `f32` centroids and their `ListId`s. It starts with supplied seed centroids (for example, a few initial input rows). In v1, a centroid's coordinates are immutable for its live `ListId`, and retired IDs are not reused.
- **Routing.** Find the nearest or top-k eligible centroids for a vector or an existing list's centroid, with a predicate on list IDs. Start with a flat scan that a graph router can replace without changing the IVF algorithm.

### Batch mutations

Inserts and deletes are batched to amortize list maintenance. All fitting, routing, and reassignment during mutations use L2. Search cannot overlap a mutation.

Duplicate insert IDs and missing delete IDs are errors. A handled error may leave part of a batch applied. Each completed step must leave the lists and point lookup in agreement about the live vectors, and the router in agreement with the live centroids. If an error occurs, report whether the batch's point changes were applied, separately from maintenance that failed. Failed maintenance is not retried; a later batch that reaches the same lists repeats it. Recovery from process failure is out of scope.

Split and merge thresholds trigger one maintenance pass per user batch; they are not size bounds. A degenerate split or a merge that overfills a survivor is a valid outcome, not a maintenance failure. Do not recursively split or merge just to enforce a threshold.

#### Insert, split, and reassign

1. Route each incoming `(id, vector)` to its nearest centroid. Let `S` be the touched lists whose post-insert size is `>= split_threshold`.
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

### 1. Postings

- [x] `Postings` owns membership and stored rows. Two independent capabilities compute over those rows: `Fit` for fitting split centers and `AssignList` for assigning members to supplied centers.

The index chooses destinations; only the posting lists change membership. They own neither centroids nor split/merge policy.

```rust,ignore
trait Postings: HasId {
    type Element;

    fn dim(&self) -> NonZeroUsize;
    fn is_empty(&self) -> bool;
    fn members(&self, list: ListId) -> Option<&[Self::Id]>;
    fn list_of(&self, id: Self::Id) -> Option<ListId>;

    fn create_list(&mut self, list: ListId) -> Result<(), ListError<Self::Id>>;
    fn retire_list(&mut self, list: ListId) -> Result<(), ListError<Self::Id>>;

    fn insert(&mut self, batch: &RoutedBatch<'_, Self::Id, Self::Element>)
        -> Result<(), ListError<Self::Id>>;
    fn reassign(&mut self, moves: &Moves<Self::Id>) -> Result<(), ListError<Self::Id>>;
    fn delete(&mut self, ids: &[Self::Id]) -> Result<Vec<ListId>, ListError<Self::Id>>;
}

trait Fit: Postings {
    fn fit(&self, list: ListId, kmeans: &KMeans) -> Result<Centers, ListError<Self::Id>>;
}

trait AssignList: Postings {
    fn assign_list(&self, list: ListId, centers: &Centers)
        -> Result<Vec<Vec<Self::Id>>, ListError<Self::Id>>;
}

struct MovesTo<I> { pub to: ListId, pub points: Vec<I> }
struct Moves<I> { /* groups, and counts per destination; built by `Moves::try_new` */ }
```

- **Point IDs:** The lists store the caller's point IDs unchanged, as their `HasId::Id`. Each list holds its members, and the lists find a point by its ID, so no dense internal ID space is needed. `ListError`, `RoutedBatch`, and `Moves` are generic over the ID type; list IDs stay a `u32` newtype that the router issues.
- **All or nothing:** A call that returns an error changes nothing, so a caller never has to ask which part of a batch was applied. The exception is `ListError::Inconsistent`, which reports broken bookkeeping: a bug, not bad input. Discard the lists after one.
- **Errors:** Every implementation reports the same [`ListError`](src/lists/mod.rs), so callers match validation failures by variant without downcasting, and the index propagates them with a bare `?`. The batch constructors check no list state, so they report a malformed batch with their own errors, [`RoutedBatchError` and `RepeatedPoint`](src/lists/batch.rs), before any list sees it. An implementation's own failure, such as a row format rejecting a row, travels in `ListError::Storage` as an `ANNError`; converting a `ListError` to `ANNError` forwards it unchanged.
- **Growth:** A call that adds points or lists reserves room for them before its first change, and reports a failure to reserve as `ListError::Reserve` rather than aborting.
- **List lifecycle:** The index supplies list IDs; the lists never issue or recycle them. `members` distinguishes an empty live list (`Some(&[])`) from an unknown or retired list (`None`). Retirement rejects a nonempty list. `with_seeds` uses `is_empty` to require lists that hold nothing.
- **Insert and delete:** `RoutedBatch::try_new` borrows the inputs and proves everything that depends only on them: one row and one destination per ID, and no repeated ID. It also counts the points bound for each destination, so `arrivals` gives the lists that the batch touches, in `ListId` order, without asking the lists. The lists check only their own state: the row width, that no ID is already live, and that every destination is live. `insert` takes the batch by reference and returns nothing; the index selects split candidates from the batch's arrivals. Delete treats its IDs as a set: repeating a live ID deletes it once; an unknown ID rejects the batch. Its touched lists depend on where the points live, so `delete` returns them, sorted by `ListId`.
- **Reassign:** `Moves::try_new` takes assignment's point groups with their destination IDs, rejects a point repeated anywhere in the batch, and counts the points bound for each destination. An empty group adds no destination, so it needs none to be live. As for inserts, the lists check only their own state: every point is live, and every destination with points is live. The whole batch applies in group and point order; several groups may share a destination. A point already at its destination stays, but it still counts, so the counts bound the arrivals from above. The index leaves out each list's own group, whose members stay, so its counts are exact. One private check, shared with `RoutedBatch`, rejects repeated points and counts arrivals.
- **Member order:** Member order is unspecified and may change with any mutation, so callers plan moves by point ID. The computations take a list's rows in the order that `members` lists them.
- **Computations over stored rows:** Rows never leave the lists. `Fit::fit` fits k-means in member order. `assign_list` returns one group per supplied center, including empty groups. Members stay in member order within each group; of centers at the same computed distance, the first wins. The computed distance may round differently from a direct squared-L2 computation, for example when one matrix product computes them all. The index pairs groups with destination IDs by position; assignment itself moves nothing. A format can implement either computation without choosing the other's representation or algorithm.

Alternatives considered: a `Partition<P: VectorStore>` owned membership and forwarded every change, one point per call, to a vector store that owned the rows: opening and retiring lists, inserts, moves, and removals. Every store had to accept that stream, and a store that kept its rows by list had to mirror membership that the partition already kept. Behind one trait, each implementation keeps exactly the bookkeeping its layout needs. A future implementation may repeat some ID bookkeeping; that buys a smaller interface and a free choice of layout. Reporting per-point progress instead of all-or-nothing calls, as the partition's `Store { applied }` error did, barely simplifies an implementation and moves the complexity to its callers and tests. Reading a list's rows out and assigning them in the router (`read_for_fit`, `Partition::read_list`, and the router's `AssignAmong`) copied the large side, a list's rows, to compare it with a few centroids, and left no layout a way to specialize. Moving whole splits and reassignments into the lists would instead repeat the layout-independent orchestration, publishing pairs and ordering commits, in every implementation.

### 2. Packed

- [x] Implement `Postings` once for `Packed<F, I>`, which keeps each list's encoded rows together, in member order, with `Plain<T>` and `MinMaxRows<BITS>` as the v1 row formats.

```rust,ignore
struct Packed<F: Format, I: VectorId = u32> {
    format: F,
    lists: Lists<F::Unit, I>,
    locations: HashMap<I, Location>,
}

struct Lists<U, I> {
    lists: HashMap<ListId, List<U, I>>,
}

struct List<U, I> {
    ids: Vec<I>,
    units: Vec<U>,  // row i holds `width` units and encodes ids[i]
    width: NonZeroUsize,
}

struct Location { list: ListId, offset: usize }
```

**Layout invariant:** Every live point has one `Location`, and its list's `ids[offset]` is that point. `Lists` owns lookup, creation, retirement, and reservation by list ID. `Packed` keeps each point's location in sync with its row through two operations: `attach` appends a row and records its location, and `detach` swap-removes a row and repairs the offset of the member that fills the gap. Insert appends. Removal moves the list's last member, its ID and its row, into the gap, and that member inherits the removed point's offset. This gives expected amortized O(1) insert, membership check, and removal without a per-list hash set. Offsets are private.

**Move example:** Move `42` from `A = [42, 9]` to an empty `B`. Point `9` and its row now occupy `(A, 0)`, and `42` and its row occupy `(B, 0)`, so a later delete of `42` finds `B` directly. A move copies the encoded row as it is; it never decodes or re-encodes it, so a point's score does not change when it moves.

**Operations:** Each call checks everything that can fail, encodes new rows, and reserves room for every change before its first change, so committing neither fails nor allocates.

1. **Insert:** Check the row width and that no ID is already live. Reserve the batch's arrivals in each destination, which fails for one that isn't live, and room in the location map; then encode the whole batch into scratch. Only then append each encoded row and record its location. A row that the format rejects changes nothing.
2. **Reassign:** Check that every point is live, and reserve the batch's arrivals in each destination, which fails for one that isn't live. Each move then looks up the point's current offset, since an earlier move may have changed it, copies its encoded row into a one-row buffer, detaches it, and attaches it to the destination, overwriting its location in place. A point already at its destination is skipped. The buffer costs one extra row copy per move and lets a move reuse insert's `attach` and delete's `detach`. Appending straight from the source list avoids that copy but needs both lists borrowed at once and a separate transfer path.
3. **Delete:** Validate every ID and record its source list. Then forget each location and detach its row. A repeated ID no longer has a location and needs no second removal.

**Computations:** The [plain implementations](src/lists/packed/plain.rs) borrow the packed units as a matrix with one row per member. One fitting implementation serves both plain types: it borrows `f32` rows and widens `f16` rows once, because k-means takes `f32`. One assignment implementation serves both plain types. It scores a whole list against every center with one matrix product, [`sgemm`](../diskann-linalg/src/lib.rs): since `|x - c|^2 = |x|^2 + |c|^2 - 2<x, c>` and a member's own norm is the same for every center, adding each center's squared norm, from `diskann_vector`'s `FastL2NormSquared`, to the product's `-2<x, c>` ranks the centers. `f32` rows feed the product directly, and `f16` rows are widened into scratch first. A quantized format can instead decode for fitting and score its codes directly for assignment.

- [x] Score a list's members against all candidate centers with one matrix product.

The product replaces a loop that compared each member with each center through `SquaredL2`, one row pair at a time, which needed no scratch and widened `f16` coordinates as it went. The product is faster for large lists but rounds differently: subtracting large norms loses precision when rows are far from the origin relative to their spread, so nearly equal centers can rank differently from a direct computation. Assignment only needs a nearest center, not the exact one; the [router](#4-router) still computes direct distances.

- [x] Pack rows by list: moving a point copies its encoded row.

The earlier flat store kept each row in one slot from insert to delete, which needed a slot allocator: a slot per point, a free list, and slot reuse. Packing rows by list folds a row's position into the `Location` that membership already keeps, at the cost of copying one row per move and per removal, which is small next to comparing rows with centers. A list's rows are also contiguous, for fitting a splitting list now and scanning a probed list later. The layout is private to `Packed`; another layout implements `Postings` beside it.

- [x] Encode into scratch, then commit. Every fallible step precedes the first change, so a failed call needs no undo.

This costs one row copy per insert, which is small next to routing the row against every centroid. The alternative was a `diskann-inmem`-style guard, like its slot [`Exclusive`](../diskann-inmem/src/store/mod.rs): let the format write in place, then `publish()`, with `Drop` undoing an unpublished append. It avoids the copy but adds a guard type, a `Drop` implementation, and undo cases.

- [x] Reserve persistent growth fallibly; allocate per-call scratch normally.

Before the first change, each list's members and rows grow through `try_reserve_exact` by a quarter of their capacity, or to what the change needs if that is more, and the location map grows through `try_reserve`. Running out of memory is `ListError::Reserve` and changes nothing. Doubling, `Vec`'s own growth, can leave a list half empty after it grows; a quarter keeps it at least four-fifths full, for a few more copies of each row. Per-call scratch, such as the encoded batch, the widened `f16` rows for k-means, the row that moves copy through, and the sets that detect repeated IDs, allocates normally; a matrix too large to describe is `ListError::TooLarge`.

**Rollback test cases:** A rejected encoding leaves the lists unchanged, and the rejected IDs never become visible. Plain rows cannot fail once their length is checked, so the unit tests use a failing format of their own. `List` is tested directly for rows that follow their members through removals and for a removal at the wrong offset, which it reports as `Inconsistent` rather than panicking; `Lists` is tested for growth by a quarter and for an impossible reservation. A location past the end of its list is `Inconsistent` for both a delete and a move.

#### Row formats

```rust,ignore
trait Format: Sealed {
    type Element;
    type Unit: Copy + Default;
    type Error: std::error::Error + Send + Sync + 'static;

    fn logical_dim(&self) -> NonZeroUsize;
    fn width(&self) -> NonZeroUsize;
    fn write_row(&self, row: &[Self::Element], encoded: &mut [Self::Unit])
        -> Result<(), Self::Error>;
}
```

As in the [in-memory representation layer](../diskann-inmem/src/repr/mod.rs), separate how a row is encoded from where it is kept. The lists check each row's length and size every slice; the [format](src/lists/format/mod.rs) never sees point IDs or list IDs. `Format` is sealed rather than private because the lists' public `Element` type names `F::Element`, and a private trait there does not compile. Callers can use the formats but cannot name or implement the trait. Each format has its own low-level error type, which need not convert to `ANNError`; the lists carry it in `ListError::Storage`.

| Row format | Encoded row | Write |
| --- | --- | --- |
| `Plain<T>` (`f32` or `f16`) | `logical_dim` units of `T` | Copy the input row unchanged. |
| `MinMaxRows<BITS>` | `u8` units; `Data::<BITS>::canonical_bytes(quantizer.output_dim())` | Encode the packed codes **and** compensation metadata into the [canonical row](../diskann-quantization/src/meta/vector.rs). Use the identity transform in v1 so [MinMax decompression](../diskann-quantization/src/minmax/vectors.rs) decodes coordinates in centroid space. |

The two plain formats share one checked slice copy. A wrong input or destination length is an error, not a panic. `Format` does not require conversion to `f32`: `Fit` and `AssignList` work on the stored units and convert only when their algorithm needs it.

#### Input representation

- [x] Each implementation declares one input element type, and a batch's rows arrive as `rowmajor::Ref<'_, Self::Element>`. Revisit when adding quantized formats such as MinMax.

The lists take a whole batch per call. Three input representations were compared:

| | (a) `type Element` (chosen) | (b′) `Insert<E>` | (b) `Insert<B>` + `Batch` |
| --- | --- | --- | --- |
| Lists input | `insert(&RoutedBatch<'_, Self::Id, Self::Element>)` | One `Insert<E>` impl per accepted element; `insert(&RoutedBatch<'_, Self::Id, E>)` | One `Insert<B>` impl per accepted batch type; `insert(ids, B, destinations)` |
| Caller's batch | `rowmajor::Ref<'_, L::Element>` | `rowmajor::Ref<'_, E>` | Any `B: Batch` that the lists accept |
| Input types per implementation | One | Several element types | Anything a batch yields |
| Inputs that are not dense rows | No | No | Yes: multi-vector, sparse, or pre-encoded |
| Up-front shape check | `RoutedBatch` checks counts and repeated IDs; lists check width | Same as (a) | Needs a shape hook on `Batch` |
| Router key | `Assign<E>` | `Assign<E>` | `Assign<B>` |

- **(a)** needs no lifetime-parameterized associated types or higher-ranked bounds. A format's input `Element` and storage `Unit` are already independent, so "`f32` in, `f16` stored" is just another format.
- **(b′)** makes the element a trait parameter so one implementation can accept several element types. For example, MinMax could encode `f16` rows as well as `f32` rows, because its `compress_into` accepts any `T: Into<f32>`. It costs one trait and `L: Insert<E>` bounds on the insert paths; the lists still check shapes directly.
- **(b)** follows `diskann-inmem`'s overloadable [`Set<T>`](../diskann-inmem/src/repr/mod.rs), whose own comments call its insert bounds unnecessarily complicated. While the store took one row per call, its rows had to be borrowed from the batch (`type Row<'a>` and `P: for<'r> Insert<B::Row<'r>>`), which does not compile (E0277); a call that takes the whole batch needs no row type.

When adding a quantized format, choose (b′) if one implementation should accept more than one input element type, and (b) only if non-dense inputs are planned.

#### Search stays separate

Searchable lists also implement `SearchAccessor`; build-only code needs no such bound. It prepares a scorer once per query and emits `(Self::Id, distance)` once per member of each probed list, in any order. The index combines results across lists.

- [ ] Settle the separate `SearchAccessor` signatures for query preparation and list scanning.

### 3. CentroidTable

- [x] `Flat` owns the live centroid table and implements routing over it. The index never has to synchronize two separately mutable objects.

```rust,ignore
struct Flat {
    values: rowmajor::Resizable<f32>,
    row_to_id: Vec<ListId>,
    id_to_row: HashMap<ListId, usize>,
    next_id: Option<ListId>, // `None` once every ID has been issued
}
```

**Layout:** The first `row_to_id.len()` matrix rows are live, and `id_to_row[row_to_id[r]] == r` for every live row `r`. A flat scan reads only that prefix; lookup by ID uses the reverse map. Spare or prepared rows are not routable. [`Flat::new(dim)`](src/centroids/flat.rs) starts from an empty `0 × dim` table, so `values.ncols()` supplies the width internally; there is no separate dimension field or public router `dim()` getter. The index checks the seeds against the lists' `dim()` and requires an empty router, so a router built for another width rejects the first seed.

**IDs:** List IDs are issued in increasing order from 0, and an ID is used up only when its addition is published: an abandoned addition offers the same ID again. A published ID is never reused. Once `u32::MAX` has been issued, additions fail with `IdsExhausted`.

**Growth and retirement:** Preparing an addition checks the center's width, takes `next_id`, reserves one entry in each mapping, and writes the center into the first spare row, appending a zeroed row if none is left. Publishing installs the mappings and advances `next_id`; abandoning the preparation leaves at most a spare row. Preparing a retirement checks every row that publishing touches. Publishing moves the last live centroid into the hole, fixes its mapping, and shortens the live prefix. Physical rows can be reused; `ListId`s remain monotonic. The prepared change needs no `Drop` implementation, because an abandoned change has nothing to undo.

**Matrix growth:** Grow the table with [`Resizable::expand_rows_with`](../diskann-utils/src/views/rowmajor.rs) (#1625), not the scratch `resize`. It appends rows and preserves the column count and every existing row; an invalid shape leaves the matrix unchanged. Because it only appends, the table never shrinks: a retired row stays in the matrix as spare capacity, and the next addition refills a spare row before growing. Unlike the crate's `try_reserve` calls, growth cannot report an allocation failure; it aborts, like `Vec::push`.

### 4. Router

- [x] Build-side centroid lifecycle, list-neighbor lookup, and gathering the centroids of named lists (`Router`), plus routing rows to their nearest live list (`Assign<E>`).

```rust,ignore
trait Change {
    fn id(&self) -> ListId;
    fn publish(self);
}

trait Router {
    type Error: StandardError;
    type Change<'a>: Change where Self: 'a;

    fn get(&self, id: ListId) -> Option<&[f32]>;
    fn iter_live(&self) -> impl ExactSizeIterator<Item = (ListId, &[f32])> + '_;
    fn gather(&self, lists: &[ListId]) -> Result<Centers, Self::Error>;

    fn add(&mut self, center: &[f32]) -> Result<Self::Change<'_>, Self::Error>;
    fn retire(&mut self, id: ListId) -> Result<Self::Change<'_>, Self::Error>;

    fn nearest_lists(
        &self,
        anchor: ListId,
        count: usize,
        eligible: impl Fn(ListId) -> bool,
    ) -> Result<Vec<ListId>, Self::Error>;
}

trait Assign<E>: Router {
    fn assign(&self, rows: rowmajor::Ref<'_, E>) -> Result<Vec<ListId>, Self::Error>;
}
```

**Errors:** Each router chooses one concrete error type, so direct callers can match it without downcasting. [`FlatError`](src/centroids/flat.rs) converts to `ANNError` as a whole.

**Lifecycle:** Preparation borrows the router and completes all fallible work without changing which IDs are live. Dropping an unpublished change leaves the live centroids unchanged; `publish(self)` commits without allocation or failure. A future graph router must prepare its edge changes under the same contract. No caller-visible `sync` or in-place centroid `update` is needed. The index uses these changes for [pair publication](#pair-publication).

**Ranking:** Routers rank by squared L2, using `diskann_vector`'s `SquaredL2`, and compare distances with `f32::total_cmp`, so ranking never panics. Inputs are not checked for NaN or infinity. Of equally near lists, `nearest_lists` and `assign` prefer the smaller `ListId`. A fixed order keeps results independent of physical rows, which retirement reorders.

**Maintenance:** `nearest_lists` returns up to `count` distinct eligible live IDs, excluding the anchor itself, nearest first. `Flat` computes the ranking exactly. A split uses each new child as an anchor; a merge uses the existing underfull centroid *before retirement* and excludes the merge set. The predicate filters destinations, not the anchor. An unknown or retired anchor is an error; no eligible destination is a successful empty result. This finds candidate lists. `gather` then copies their centroids, in order, into [`Centers`](#5-clustering), and the posting lists compare each member's row with them; an unknown list or an empty request is an error.

**Routing:** `assign` routes new points to the nearest live list, one `ListId` per row, in row order; a router that doesn't scan every list, such as a future graph router, may answer approximately. An empty batch gets an empty result; rows with no live list are an error. Only `insert_batch` needs `C: Assign<L::Element>`; maintenance needs only `Router`. On success `destinations[i]` belongs to `ids[i]`, and the index passes the same rows to the posting lists:

```rust,ignore
let destinations = self.centroids.assign(rows).into_ann_result()?;
let batch = RoutedBatch::try_new(ids, rows, &destinations)?;
self.lists.insert(&batch)?;
```

`Flat` implements `Assign<E>` once, for every `E` that `SquaredL2` can compare with an `f32` centroid: today `f32` and `f16`. The kernel converts `f16` as it goes, so rows aren't widened into scratch first, and lists whose element type the kernel doesn't support fail to compile at `insert_batch`. `assign` scans the live centroids and breaks ties by `ListId` as it compares, so it needs no sorted copy.

Alternatives considered: an `AssignAmong<E>` operation reassigned rows among lists that the caller named. It needed a list's rows copied out to the router, and a graph router has nothing to offer when comparing rows with a few named centroids; the posting lists now make that comparison over their own rows, with the centroids from `gather`. Earlier still, one `Assign<E>` took its candidates as `Among::{Live, Lists}`, which put two contracts behind one signature. A prepared candidate set, like a search accessor, adds two traits for reuse across calls that our flows don't need yet.

**Search stays separate:** Probing centroids with an arbitrary query vector and a caller-selected metric is a search-side operation, not a build-side `nearest_lists` overload. A full probe can use `iter_live()` rather than depend on approximate routing.

### 5. Clustering

- [x] `Centers` holds one or more centers, which the posting lists score their members against; one concrete fitter, `KMeans`, fits the children of a list that splits. A fitter trait waits for a second fitter.

```rust,ignore
struct Centers { values: rowmajor::Owned<f32> } // at least one row

impl Centers {
    fn new(values: rowmajor::Owned<f32>) -> Option<Self>; // `None` without rows
    fn dim(&self) -> usize;
    fn rows(&self) -> impl ExactSizeIterator<Item = &[f32]>;
    fn as_matrix(&self) -> rowmajor::Ref<'_, f32>;
}

struct KMeans { k: NonZeroUsize, iterations: usize }

impl KMeans {
    const fn new(k: NonZeroUsize, iterations: usize) -> Self;
    const fn k(&self) -> NonZeroUsize;
    fn fit(&self, rows: rowmajor::Ref<'_, f32>) -> Result<Centers, KMeansError>;
}
```

**Centers:** A split's fitted children and the centroids that a router [gathers](#4-router) are both `Centers`. A `Centers` is never empty, so every member has a nearest center and the posting lists need no error for missing centers. `Centers` does not rank rows itself: each list format scores its own rows against `as_matrix`, by squared L2 with the first of equally scored centers winning, so the plain formats can score a whole list with [one matrix product](#2-packed). This is the one nearest-center rule for splits, reassignment, and merges. An earlier `Centers::nearest` ranked one row at a time.

**Fitting:** The first `k` rows seed the centers, and [`lloyds`](../diskann-quantization/src/algorithms/kmeans/lloyds.rs) refines them for exactly `iterations` rounds; with none, the seeds are the centers. `fit` keeps only the centers: Lloyd's own assignments predate its last update, so `assign_list` assigns members to the final centers. Fitting is deterministic and needs no random generator.

**Degenerate fits:** A center that a round leaves without rows moves to the origin. Repeated seeds therefore restart a center at the origin, and a list of identical rows keeps them all in one child and leaves the others empty. Both are valid splits.

**Errors:** [`KMeansError`](src/clustering.rs) reports fewer rows than `k` and Lloyd's packing failure, and converts to `ANNError` as a whole. The index can't reach the first: `Config` requires `2 <= k <= split_threshold`, and only lists of at least `split_threshold` points split.

**Index use:** The [split configuration](#6-ivfindex) holds the `KMeans` value. The posting lists fit a splitting parent's rows and group its members by nearest child, both from `&self`, so parents can be planned in parallel. Committing opens one child per center, in center order, and moves each group of members to its child.

Alternatives considered: k-means++ seeding needs a random generator per parent and fails when a list has fewer distinct rows than `k`. A seeding or assignment policy parameter, as in #1187, adds generics with no second policy to choose. Returning each row's nearest center from `fit` repeated the nearest-center rule that the posting lists already apply.

### 6. IVFIndex

- [x] Seeded construction, batched inserts that split and reassign, and batched deletes that merge. `C` is the single centroid component.

```rust,ignore
struct IVFIndex<L, C = Flat> {
    lists: L,
    centroids: C,
    config: Config,
}

struct Config { split: SplitConfig, merge: MergeConfig }
struct SplitConfig {
    pub threshold: NonZeroUsize,
    pub kmeans: KMeans,
    pub reassign_neighbors: Option<NonZeroUsize>,
}
struct MergeConfig { pub threshold: NonZeroUsize, pub neighbors: NonZeroUsize }

impl<L: Postings, C: Router> IVFIndex<L, C> {
    pub fn with_seeds(config: Config, lists: L, centroids: C, seeds: rowmajor::Ref<'_, f32>)
        -> ANNResult<Self>;
}

impl<L: Fit + AssignList + Sync, C: Router + Sync> IVFIndex<L, C> {
    pub fn insert_batch(
        &mut self,
        ids: &[L::Id],
        rows: rowmajor::Ref<'_, L::Element>,
        parallelism: Parallelism,
    ) -> Result<(), BatchError>
    where C: Assign<L::Element>;
}

impl<L: AssignList + Sync, C: Router + Sync> IVFIndex<L, C> {
    pub fn delete_batch(&mut self, ids: &[L::Id], parallelism: Parallelism)
        -> Result<(), BatchError>;
}
```

**Configuration:** Build a `Config` with [`config::Builder`](src/index/config.rs), modeled on `diskann`'s graph-config builder. Every parameter is a required argument of `Builder::new`, with no defaults: the split threshold, k-means, the reassignment neighbors (`None` for none), and the merge threshold and neighbors. Counts are plain `usize`, and `build` reports a zero count as `ConfigError::Zero` with its name, then checks that a split fits at least two children and that the split threshold leaves a row for each. `Config::new(split, merge)` makes the same checks on the public `SplitConfig` and `MergeConfig`. `with_seeds` requires an empty router, empty lists, and seeds as wide as the lists' rows, and opens one list per seed.

**Rounds:** Each maintenance round plans its changes from `&self`, in parallel under `Parallelism::Rayon`, then commits the plans in `ListId` order from `&mut self`. The router searches centroids, the posting lists compute over their rows, and the index decides what changes:

1. **Split:** After routing and inserting a batch, each touched list with at least `split.threshold` members is a parent. Planning fits the parent's children and groups its members by nearest child. Committing opens every child, including those with no members, binds the groups to those new IDs, and makes one `reassign` call before retiring the parent.
2. **Reassign:** Unless `split.reassign_neighbors` is `None`, each new child chooses that many nearest lists, and each child and each list it chose are linked in both directions. Each linked list's members are compared with its own centroid first, then its links in `ListId` order: a child's members may move to the lists it chose, and a chosen list's members to the children that chose it. Listing a list first keeps a member in place on a tie. All moves commit as one `reassign`.
3. **Merge:** After a delete batch, each touched list with fewer than `merge.threshold` members finds its `merge.neighbors` nearest lists outside that set. Its members move to their nearest neighbor, and it retires. A list with no eligible neighbor stays.

Reassignment and merges share one step: gather the candidate lists' centroids from the router, group the list's members by nearest candidate in the posting lists, and pair each group with its candidate. The group for the list itself is left out: its members stay, and counting them would reserve room in their own list for points that never arrive.

**Parallelism:** Each `insert_batch` and `delete_batch` call takes a `Parallelism`, which changes where its maintenance is planned but never what the index does, so it is an argument rather than configuration. `Parallelism::Sequential`, the default, plans on the calling thread. `Parallelism::Rayon`, behind the default `rayon` feature, plans on Rayon's current pool; make the index call inside a pool's `install` to choose one. Because planning shares `&self` across threads, `insert_batch` and `delete_batch` require `L: Sync` and `C: Sync` whichever variant runs, as `diskann-quantization` does. Planning is deterministic: a failure reports the first failing item in item order, and both variants produce the same index.

**Errors:** `insert_batch` and `delete_batch` return a `BatchError` that says what the failed batch changed. `Rejected`: nothing; the batch can be corrected and retried. `Unfinished`: the batch's points changed, and maintenance stopped at the failing step; the steps before it stay applied. `Broken`: the posting lists reported `Inconsistent`, a bug; discard the index. Each batch classifies errors at one boundary: a failure before its points change is `Rejected`, and one after is `Unfinished`. Within a batch, errors propagate with `?` and no added context: router errors convert with `into_ann_result`, and list errors convert through `From`, so the cause names the list or point that failed. `From<BatchError> for ANNError` forwards the cause with the variant's message as context. Each committed step leaves the router and the posting lists in agreement, and each step is all-or-nothing: a split's moves and a merge's moves are one `reassign` call each, and a split that cannot open all its children or move its members retires the children it opened. Failed maintenance is not retried: a list that failed to split splits when a later insert reaches it, a list that failed to merge merges when a later delete touches it, and a failed reassignment is skipped.

- [x] Report applied point changes separately from failed maintenance, as the [agreed behavior](#batch-mutations) asks.
- [ ] Search: settle the search-side centroid probing bound and the returned inner-product score convention (proposed: negative dot product so smaller is better). Search takes a logical `f32` query regardless of storage format: `search(&self, query: &[f32], params: SearchParams { k, nprobe, metric })` where `L: SearchAccessor`.

#### Pair publication

The smallest unit the index publishes is **one centroid and its posting list**. Whenever an index operation returns, including on error, a `ListId` is routable if and only if its posting list exists. Use these private helpers for seeds and split children, and for retiring emptied split parents and merge victims:

```rust,ignore
impl<L: Postings, C: Router> IVFIndex<L, C> {
    fn open_pair(&mut self, center: &[f32]) -> ANNResult<ListId> {
        let pending = self.centroids.add(center).into_ann_result()?;
        let id = pending.id();
        self.lists.create_list(id)?;
        pending.publish();
        Ok(id)
    }

    fn retire_pair(&mut self, id: ListId) -> ANNResult<()> {
        let pending = self.centroids.retire(id).into_ann_result()?;
        self.lists.retire_list(id)?;
        pending.publish();
        Ok(())
    }
}
```

The call to the lists is the **last fallible step**. If it fails, `?` drops the guard. On an open failure neither side is live; on a retirement failure both remain live. After the lists succeed, exclusive mutation prevents a search from observing the interval before `publish()`. The lists need no guard or compensating rollback call.

Pairs are atomic, and so are splits. If opening child B succeeds and opening child C fails, or the members fail to move, B retires again, C is absent, and the parent still owns its members. If retirement fails after the points have moved, which takes broken bookkeeping, the parent remains as an empty live list.

## Proposed module layout

Organize by responsibility, with interchangeable implementations next to their contracts. This is the intended layout as the phases land, not a list of files to create up front.

```text
src/
  lib.rs                 Public entry points and re-exports
  ids.rs                 ListId
  parallel.rs            Parallelism, and the ordered map that plans maintenance
  lists/
    mod.rs               Postings, Fit, AssignList, and ListError
    batch.rs             Checked batches, borrowed inserts and moves grouped by destination, and their errors
    packed/
      mod.rs             Packed: batch validation, and attach and detach with point locations
      list.rs            Lists: lookup and lifecycle by ID; List: members and their packed rows
      plain.rs           Fit and AssignList for plain f32 and f16 rows
    format/
      mod.rs             Sealed Format contract
      plain.rs           Plain<T> for f32 and f16
      minmax.rs          MinMax encoding and decoding
  centroids/
    mod.rs               Router and Assign<E>
    flat.rs              Flat: dense table and exact routing
  clustering.rs          Centers; KMeans: Lloyd's algorithm seeded with a list's first rows; and DimensionMismatch
  search.rs              SearchParams and query-only contracts, including SearchAccessor
  index/
    mod.rs               IVFIndex, BatchError, seeded construction, pair publication, and shared planning
    config.rs            Config, its Builder, SplitConfig, and MergeConfig
    insert.rs            Route inserts; split full lists and reassign around the children
    delete.rs            Remove points; merge underfull lists into their neighbors
    query.rs             Probe centroids, scan live members, select top-k
tests/
  common/
    mod.rs               Seeded element and row sampling, point IDs, numbered steps, and the lists configurations, shared by the test targets
  lists/
    main.rs              Posting-list behavior through the public API
    harness.rs           Reference model and the shared checker
    scenarios.rs         Generic scenarios, run on every real lists configuration
  index/
    main.rs              Index behavior through its public API
    harness.rs           The index's invariants, checked after every step
    scenarios.rs         Random batches on every real lists configuration, sequential and Rayon
    cases.rs             Small scenarios worked out by hand, including failed maintenance
    faulty.rs            A lists wrapper that fails one chosen call
```

Three boundaries keep extensions local:

- **Routing is not clustering.** A future `centroids/graph.rs` implements centroid lifecycle, filtered lookup, and batch assignment as one backend. The index never synchronizes graph edges. `Fit` supplies the stored rows to `KMeans` in `clustering.rs`, borrowing or converting them as the format requires. The index decides **when** to split; k-means decides **where** the child centers go.
- **Encoding is not layout.** A new fixed-width encoding belongs beside `format/minmax.rs` and reuses `Packed`. Another layout, such as rows kept in slots or on disk, belongs beside `lists/packed/`, implements `Postings` with its own bookkeeping, and can specialize the computations over its rows. Neither changes the index. Lists with a new input element type need a centroid backend that supports `Assign` for that element; inputs that are not dense rows need the [input representation](#input-representation) revisited.
- **Search is not a build requirement.** `search.rs` owns the query-only contracts, not concrete backends. Searchable lists and centroid backends supply their implementations; `index/query.rs` composes them. The posting lists own membership and rows, not top-k.

Expose the index and its `Config` through the crate root, with the rest of the configuration (`Builder`, `SplitConfig`, `MergeConfig`, and `ConfigError`) in the public `config` module, as `diskann` does for its graph config. Keep backend contracts available through their domain modules. Keep list internals and offsets private, and seal `Format`; its `LengthMismatch` reports a bug, not bad input, so it isn't exported. Add other modules and dependencies only when their first implementation lands.

## Implementation conventions

- Follow the [core provider contracts](../diskann/src/provider.rs): require a capability only on the operation that uses it. Do not require search for a build-only operation.
- Use [typed IDs and sizes](../diskann-inmem/src/num.rs) to distinguish caller identities, list identities, and physical offsets. Point IDs are the caller's own, of the lists' `HasId::Id` type; list IDs are a `u32` newtype; offsets stay private.
- Use `NonZeroUsize` for every size that must be positive: row dimensions and widths (`Plain::new`, `Format::logical_dim` and `width`, `Postings::dim`, `Flat::new`), `KMeans::k`, the split threshold, and the merge threshold and neighbor count. Where turning a feature off is a real choice, make it explicit with `Option<NonZeroUsize>`: `split.reassign_neighbors` is `None` for no reassignment. Keep `usize` where zero is an ordinary value: Lloyd's `iterations` (keep the seeds) and the `count` of `nearest_lists` (no neighbors). Internal counts and offsets, and the sizes that errors report, stay `usize`.
- Follow the [in-memory provider's publication order](../diskann-inmem/src/provider/mod.rs): validate and reserve, do the fallible work, such as encoding rows, then publish without another fallible step. Borrow state rather than exposing mutable maps or adding locks where `&mut self` already excludes readers.
- Give a component's expected validation failures concrete types, as in the [in-memory ID map](../diskann-inmem/src/ids.rs). Every component reports a row or center of the wrong width as the shared [`DimensionMismatch`](src/clustering.rs), wrapped transparently in its own error type. It lives beside `Centers` because the lists, the router, and the index all depend on that module. Convert to [`ANNError`](../diskann/src/error/ann_error.rs) at algorithm boundaries with caller tracking; preserve the original cause of storage failures. Report bookkeeping that disagrees across structures, such as a point's location and its list's members, as a distinct error rather than panicking. A precondition that the caller guarantees by construction, such as the width of a row it encoded, is a debug assertion.
- Keep error plumbing minimal: propagate with `?` and add no context. Let `#[from]` and `convert_error!` do conversions; convert an associated `Error` type with one `into_ann_result()`, as `diskann`'s graph index does. The posting lists share one error type, so the index propagates their errors with a bare `?`, and the lists wrap a format failure with one `map_err(ListError::storage)`.
- If an agreed contract cannot support an operation, stop at the failing case, identify the contract and the change it needs, and review it before proceeding. Do not add a fallback or a mutable accessor just to get past it.

### Testing

These rules follow the in-memory provider's tests, such as [`repr/full.rs`](../diskann-inmem/src/repr/full.rs) and its [reference model](../diskann-inmem/src/repr/test/mod.rs).

- **Where tests live.** Test one component in an inline `#[cfg(test)] mod tests` in its module, even when the test uses only public methods; these tests may also inspect private state or implement sealed traits. Put multi-step scenarios through the public API under `tests/`, one target per `src` module, using a directory with `main.rs` when a target needs several files.
- **Write each behavior once.** Make a scenario generic over what varies and run it for each configuration, including degenerate shapes the code supports, such as one-coordinate rows. Integration tests can't name the sealed `Format`, so they receive constructed lists and name the capabilities they exercise (`Fit + AssignList` for full maintenance). A macro that expands every scenario for each configuration keeps the configurations from drifting apart; covering `f16`, `u64` point IDs, or a new implementation is one line. Scenarios name points by small numbers, and the shared `TestId` trait maps them to each ID type; `u64` IDs lie above `u32::MAX`, so an implementation that truncates an ID fails.
- **Check against an independent reference.** Keep the expected state in a simple model, update it alongside the system, and after every step check everything a caller can observe through one shared checker. Compute expected values without the code under test, for example by widening `f16` with `half` rather than the fitting path's SIMD conversion. Read stored rows back through the computations over them: fitting one center per member with no iterations returns the rows. Where an exact reference would repeat the algorithm, as for the index, check its invariants after every step and work small cases out by hand.
- **Make runs reproducible and failures specific.** Generate data through a small per-element trait, shared in `tests/common`, from a `StdRng` with a fixed seed. Sample coordinates from a coarse grid, multiples of 1/64, so that sums and products of a few coordinates are exact in `f32` in any order: then a matrix product ranks centers exactly as direct squared distances do, and equal rows tie exactly. Pass a context naming the configuration, seed, and step into shared checkers, and include it in every assertion message.
- **Cover failures, not just success.** Check that a rejected call changes nothing, and follow it with a retry. Match errors by variant with `assert_matches!`.
