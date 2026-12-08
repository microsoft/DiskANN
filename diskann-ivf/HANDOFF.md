# diskann-ivf handoff

Context for continuing the online IVF work in a new session. Read this file, then [IVF_DESIGN.md](IVF_DESIGN.md), which is the authoritative design record. Delete this file before the branch merges.

**Snapshot:** branch `u/adkrishnan/ivf-inmem`, based on `origin/main` at `ad437bde`, with two commits: the crate and partition (`3a2bce5e`), then the flat store, per-point store calls, and this file. The working tree was clean when this was written.

**Resume prompt:** "Read `diskann-ivf/HANDOFF.md` and `diskann-ivf/IVF_DESIGN.md`, then continue with the next step in the handoff."

## Goal

Build `diskann-ivf`, a new Tier 3 workspace crate with an **online, in-memory inverted-file (IVF) index**: batched inserts and deletes, list splits and merges, and search. The `diskann-graphivf` crate on `origin/u/adkrishnan/graph-ivf` (tip `90cb5caf`) is a reference, not a specification.

v1 scope:

- Online only: no static builder or disk-backed search.
- A flat (exact) centroid router behind an abstraction that a graph router can replace later.
- Deletes merge underfull lists into neighboring lists, mirroring insert-time splits.
- `f32` and `f16` vectors now; MinMax quantization next; spherical quantization is out of scope.

## Working agreements

- Don't commit until the user asks. The user reviews each diff first.
- Record design decisions in `IVF_DESIGN.md` together with the code that implements them.
- Keep designs minimal and consistent with `diskann` and `diskann-inmem`. Flag design problems instead of adding workarounds or escape hatches.
- No `expect`, `unwrap`, or panicking indexing in production code. Report a broken internal invariant as an `Inconsistent` error variant.
- Errors are focused `thiserror` types per component. Row-format errors stay low-level and don't convert to `ANNError`; the store's error converts as a whole; the partition forwards the store's `ANNError` without wrapping it again.
- Don't use `diskann::utils::VectorRepr`; it is slated for removal. Use `diskann_vector::conversion::CastFromSlice` for `f16`/`f32` slice casts.
- Tooling: PowerShell on Windows. Use the `grep` tool; there is no `rg` tool. Bare `cargo test` skips this crate, so always pass `--package diskann-ivf`.

## Decisions made

The design doc has the full rationale; these are the load-bearing choices.

**Algorithms** ([Agreed behavior](IVF_DESIGN.md#agreed-behavior)):

- Insert: route each point by L2 to its nearest centroid; split touched lists with size `>= split_threshold` using k-means (usually two children); reassign through each child's `reassign_neighbors`.
- Delete: remove points; for touched lists below `merge_threshold`, move survivors to the nearest of `merge_neighbors` centroids (anchored on the existing centroid), then retire the list. With no eligible destination, keep the list.
- All mutation-time routing and fitting use L2. Each query chooses its metric (L2, cosine, or inner product).
- Thresholds trigger one maintenance pass per batch; they are not size bounds. Degenerate splits and overfull survivors are acceptable.
- A handled error may leave part of a user batch applied. Report applied changes separately from unfinished maintenance, and make maintenance resumable.
- A centroid and its posting list are published together (`open_pair`/`retire_pair`, [Pair publication](IVF_DESIGN.md#pair-publication)). `ListId`s are monotonic and never reused.

**Partition** ([§1](IVF_DESIGN.md#1-partition)):

- ID-only posting lists (`HashMap<ListId, PostingList { ids }>`), a reverse map `HashMap<PointId, Location { list, slot }>`, and `swap_remove` removal; the displaced point inherits the removed point's location.
- Batch API: `insert_routed`, `reassign`, `delete_batch`. Each validates and reserves for the whole batch first, including row count and width for inserts, so invalid input publishes nothing.
- One store call per point; each change is published after the store accepts it. A store failure returns `PartitionError::Store { applied, source }`: the first `applied` input entries stay in effect and nothing is rolled back. List operations report `applied: 0`.
- `reassign` rejects repeated IDs and treats a same-list move as a no-op. A delete batch is a set: a repeated ID is removed once, and deleting an already-deleted point is an error.

**Vector store** ([§2](IVF_DESIGN.md#2-vectorstore)):

- `VectorStore` mutations are **per point**: `insert(point, &[Self::Element])`, `relocate(change)`, `remove(point)`. Each call is all-or-nothing. `read_for_fit` stays batched and writes into a `rowmajor::Mut<f32>`.
- Input representation is **option (a)**: each store declares one `type Element`, and callers pass `rowmajor::Ref<'_, P::Element>` batches. Options (b′) (`Insert<E>`, several element types per store) and (b) (`Insert<V>` plus a `Batch` trait, like `diskann-inmem`'s `Set<T>`) are recorded in [Input representation](IVF_DESIGN.md#input-representation). Revisit them when adding MinMax.

**Flat store and formats** ([V1 storage](IVF_DESIGN.md#v1-storage-one-flat-store-two-row-formats)):

- `FlatStore<F: RowFormat>` keeps `rows: Vec<F::Unit>`, `slot_of: HashMap<PointId, usize>`, and `free_slots: Vec<usize>`. The slot count is `slot_of.len() + free_slots.len()`, so zero-width rows need no special case.
- Insert reuses the most recently freed slot or appends one. A failed write truncates `rows` to its previous length; a reused slot stays free. List hooks and `relocate` do nothing.
- `RowFormat` is a **sealed public trait in a private module**. A crate-private trait fails with E0446 because `FlatStore`'s public `Element` type names `F::Element`. The sealing module is `pub(super)` so store tests can implement failing formats.
- `Plain<T>`: the `plain_format!` macro implements `RowFormat` directly for `f32` (copy) and `f16` (widen with `CastFromSlice`). Size mismatches return `LengthMismatch`, a bug rather than bad input, instead of panicking.
- `FlatStoreError<E>` carries the format's error unchanged and converts to `ANNError` as a whole.
- MinMax (`MinMaxRows<BITS>`, later): `u8` units holding the canonical row (codes plus compensation), the identity transform, and construction from `dim` and `grid_scale`.

**Centroids, router, and index** (designed, not implemented; [§3–5](IVF_DESIGN.md#3-centroidtable)):

- `FlatCentroids` owns a `rowmajor::Resizable<f32>` table with `row_to_id`, `id_to_row`, and `next_id`. It implements `CentroidRouter` with `prepare_add`/`prepare_retire` guards (`PreparedCentroidChange::{id, publish}`), `get`, `iter_live`, and `nearest_lists(anchor, count, eligible)`.
- Insertion routing is `AssignBatch<E>::assign_batch(&self, rows: rowmajor::Ref<'_, E>) -> ANNResult<Vec<ListId>>`. The index passes the same rows to the router and then to `insert_routed`.
- Draft `IvfIndex<P, C = FlatCentroids>` API: `with_seeds`, `insert_batch(ids, rows) where C: AssignBatch<P::Element>`, `delete_batch`, and `search(query: &[f32], SearchParams { k, nprobe, metric }) where P: SearchAccessor`.

## Implementation status

| Piece | Status |
| --- | --- |
| Crate scaffold, IDs, partition (original batched store contract) | Committed in `3a2bce5e` |
| `RowFormat`, `Plain<f32>`, `Plain<f16>` | Committed in the second commit |
| `FlatStore` | Committed in the second commit |
| Per-point `VectorStore`; partition with an applied-prefix error | Committed in the second commit |
| Partition running on the real `FlatStore` (store plan step 3) | Not started |
| `FlatCentroids`, `CentroidRouter`, `AssignBatch` | Designed; blocked on `resize_rows_preserving` |
| Clustering (k-means fitter) | Boundary named in the doc; not designed in detail |
| `IvfIndex` inserts and splits, deletes and merges | Drafted in the doc; not started |
| Search and `SearchAccessor` | Open design item |
| MinMax format | Designed in the doc; deferred |

## Files

Committed in `3a2bce5e`:

- [`../Cargo.toml`](../Cargo.toml): workspace member `"diskann-ivf"` under `# Algorithms` (line 16) and `diskann-ivf = { path = "diskann-ivf", version = "0.63.0" }` (line 64).
- [`../AGENTS.md`](../AGENTS.md): Tier 3 entry (line 55).
- `../Cargo.lock`, `Cargo.toml`, `IVF_DESIGN.md`, `src/lib.rs`, `src/ids.rs`, `src/partition.rs`, `src/partition/tests.rs`, `src/store/mod.rs`.

Second commit (flat store and per-point store calls):

- Modified: `../Cargo.lock` (adds `diskann-vector` and `half` to this crate), `Cargo.toml` (same dependencies), `IVF_DESIGN.md`, `src/partition.rs`, `src/partition/tests.rs`, `src/store/mod.rs`.
- New: `src/store/flat.rs`, `src/store/flat/tests.rs`, `src/store/format/mod.rs`, `src/store/format/plain.rs`, and this file.

Investigated for reference (not changed):

- `diskann-inmem`: `src/repr/mod.rs` (`Set<T>` at 130, `Insert` at 183), `src/repr/full.rs:479` (`Set<&[T]> for Full<T>`), `src/repr/quantized/mod.rs:682`, `src/provider/mod.rs:362` (`SetElement<T>` impl), `src/ids.rs`, `src/num.rs`, and the `src/store/` slot code.
- `diskann`: `src/provider.rs:262` (`SetElement<T>`), `src/error/mod.rs:12` (`StandardError`, which requires `Into<ANNError>`), `src/error/ann_error.rs:241` (`convert_error!`), `src/error/ann_error.rs:422` (`IntoANNResult`), and `src/utils/vector_repr.rs` (`VectorRepr`; don't use).
- `diskann-utils/src/views/rowmajor.rs`: `Matrix` at 59 (`nrows`, `ncols`, `rows`, `get_row`), `MatrixMut` at 378, `Resizable` at 1127 (only scratch `resize` and `resize_with`), `Ref` at 1278 (`into_slice` at 1308), `Mut` at 1395.
- `diskann-vector/src/conversion.rs:21`: `CastFromSlice`; it panics on a length mismatch, so check lengths first.
- `diskann-quantization`:
  - `src/minmax/quantizer.rs`: `MinMaxQuantizer::new(transform, grid_scale)` at 81; `CompressInto` at 338 returns `InputContainsNaN` and panics on a dimension mismatch.
  - `src/minmax/vectors.rs:163`: `decompress_into` returns `DecompressError`.
  - `src/meta/vector.rs`: the canonical row checks length only and reads its metadata unaligned.
- `rfcs/README.md` (recommends an RFC for a new workspace crate) and `.github/PUBLISH_CRATES.md`.

## Code map

- `src/ids.rs`: `PointId` (9) and `ListId` (24), `u32` newtypes with `new` and `value`.
- `src/partition.rs`:
  - Errors: `PartitionError` (22) and `From<PartitionError> for ANNError` (55), which forwards the `Store` source.
  - Types: `Partition<P>` (98).
  - List operations: `create_list` (118), `retire_empty_list` (135).
  - Batch operations: `insert_routed` (176), `reassign` (235), `delete_batch` (276).
  - Private helpers: `reserve_destinations` (303), `append` (321), `unlink` (333), which repairs the displaced slot.
- `src/partition/tests.rs`: `TestStore` (16) with a `writes_left` failure budget, `col` (117), `populated` (121), and `check_membership` (133). Tests start at 149, 182, 195, 208, 272, and 302; the last is `store_failures_keep_the_applied_prefix`.
- `src/store/mod.rs`: module declarations and re-exports (8–15), `Placement` (21), `Relocation` (42), `VectorStore` (71).
- `src/store/format/mod.rs`: `pub(super) mod sealed` (15), `RowFormat` (24), `LengthMismatch` (51).
- `src/store/format/plain.rs`: `Plain<T>` (17), `plain_format!` (33), invocations (67–68), tests from 71.
- `src/store/flat.rs`:
  - Errors: `FlatStoreError<E>` (23) and its `From` impl for `ANNError` (42).
  - Store: `FlatStore<F>` (57), `new` (68), private `write` (78), `slot_units` (94).
  - `VectorStore` impl (99): `insert` (117), `remove` (160), `read_for_fit` (171).
- `src/store/flat/tests.rs`: helpers (15–77), `RejectNan` test format (107), tests at 79, 144, 176, 220, 232, and 248.

## Commands and results

Run from the repository root:

```powershell
cargo fmt --package diskann-ivf --check
# clean
cargo clippy --locked --offline --package diskann-ivf --all-targets --no-deps -- -D warnings
# clean
cargo test --locked --offline --package diskann-ivf
# 15 passed: 6 partition, 6 flat store, 3 plain format
$env:RUSTDOCFLAGS='-D warnings'; cargo doc --locked --offline --no-deps --package diskann-ivf
# clean
```

- After changing dependencies, run Clippy or a build once without `--locked` to update `Cargo.lock`. This was done when `diskann-vector` and `half` were added.
- Not run locally: workspace-wide Clippy or tests, and `cargo publish --workspace --dry-run`, which CI runs when `Cargo.toml` changes. Cross-architecture checks aren't needed; the crate has no intrinsics.

Experiments in throwaway crates (under `%TEMP%`, deleted afterward):

1. A crate-private `RowFormat` failed with E0446 and the `private_bounds` lint. A sealed public trait in a private module compiled cleanly.
2. With the old `type Vectors<'a> = rowmajor::Ref<'a, F::Element>`, `Element` needed `'static` (E0309). This no longer matters after the switch to `type Element`.
3. Option (b) with `type Row<'a>` and `P: for<'r> Insert<B::Row<'r>>` failed with E0277. Rows that borrow the batch's data (`type Row = &'a [T]`) compiled. Letting one store accept several input types broke inference of the store type (E0282/E0283) until the type was named.

## Unresolved problems

1. `SearchAccessor` signatures are open (checkbox in IVF_DESIGN.md §2, "Search stays separate").
2. Index reporting is open (checkbox in §5): public types for applied point changes and resumable maintenance. After a partial delete, the index still needs the lists those removals touched. The inner-product score convention is also unsettled; negative dot product is proposed.
3. `rowmajor::Resizable::resize_rows_preserving` doesn't exist yet. The user plans it as a separate PR, and `FlatCentroids` depends on it.
4. RFC: `rfcs/README.md` recommends an RFC for a new workspace crate. Undecided.
5. Store plan step 3 (the partition on the real `FlatStore`) isn't written.
6. Packaging: the crate readme is `IVF_DESIGN.md`, whose repository-relative links won't resolve on crates.io. This file would also be packaged; delete it before merging.

## Next steps

1. Store plan step 3: add a test in `src/partition/tests.rs` that runs `Partition<FlatStore<Plain<f32>>>` through an insert, a reassignment, a delete, a rejected batch, and a retry. Check membership with `members` and `list_of`, and stored vectors with `store().read_for_fit`.
2. Centroids (§3–4): confirm whether `resize_rows_preserving` has landed. Then add `src/centroids/mod.rs` (`CentroidRouter`, `PreparedCentroidChange`, `AssignBatch<E>`) and `src/centroids/flat.rs` (`FlatCentroids`). Implement `AssignBatch<f32>` and `AssignBatch<f16>`, widening `f16` rows with `CastFromSlice` before L2.
3. Clustering: design the fitting boundary in `src/clustering/` (point coordinates from `read_for_fit` in, child centers out). Check whether a Tier 1 or Tier 2 crate, such as `diskann-quantization`, already has a reusable k-means.
4. Index (§5): settle the reporting types first, then implement `with_seeds`, `insert_batch` with splits, `delete_batch` with merges, and `open_pair`/`retire_pair`.
5. Search: settle `SearchAccessor`, implement probing and top-k, and add the full-probe correctness test.
6. MinMax: add `src/store/format/minmax.rs` and the `diskann-quantization` dependency, and revisit the input-representation options.
