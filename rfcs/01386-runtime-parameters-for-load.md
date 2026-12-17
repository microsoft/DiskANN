# Runtime Parameters for Load

| | |
|---|---|
| **Authors** | Suhas Jayaram Subramanya (suhasjs) |
| **Contributors** | |
| **Created** | 2026-09-08 |
| **Updated** | 2026-12-16 |

## Summary

Let callers pass settings and resources when loading saved data with `diskann-record`. Keep loading without these extra inputs unchanged. Both paths use the same code to read the saved data. The design is inspired by Serde's [`DeserializeSeed`](https://docs.rs/serde/latest/serde/de/trait.DeserializeSeed.html).

## Motivation

**Want**: A saved in-memory index should contain its live nodes and frozen start points (fixed search entry points), not empty slots or state used to manage concurrent access. A caller loading 100,000 saved nodes might want room for one million. That capacity is a choice made when loading and should not be part of the saved index data.

The existing `Load` API receives only saved data. A loader supplies the extra inputs: capacity, shared resources, storage, or an existing value to fill. Different loaders can produce the same type; that type does not have to declare which settings they accept.

[`diskann_inmem::Index`](../diskann-inmem/src/index/mod.rs) is the motivating use case. Its [full-precision configuration](../diskann-inmem/src/repr/full.rs) combines data that should be saved, such as the distance metric and start points, with runtime settings like capacity and concurrency.

## The `Loader` trait

Runtime loading mirrors ordinary loading. `Loader` is the counterpart of `Load` for versioned objects. Every `Loader` automatically implements `ValueLoader`, the counterpart of `Loadable` for arbitrary values.

```rust
pub trait ValueLoader<'a>: Sized {
    type Value;

    fn load(self, context: Context<'a>) -> Result<Self::Value>;
}

pub trait Loader<'a>: Sized {
    type Value;
    const VERSION: Version;

    fn load(self, object: Object<'a>) -> Result<Self::Value>;

    fn load_legacy(self, _: Object<'a>) -> Result<Self::Value> {
        Err(error::Kind::UnknownVersion.into())
    }
}
```

`load` takes ownership of the loader, so it can pass storage to the result or write into an existing value. `Value` need not implement `Load`; a loader that fills an existing value may return `()`. `PhantomData<T>` implements `ValueLoader` where `T: Loadable<'a>` by calling `Loadable::load`, so ordinary loading works with the new API too.

### Sharing the Load Path

Put decoding, validation, and construction in the loader. When all required runtime inputs have meaningful defaults, implement `Loadable` for the result by delegating to a default loader:

```text
(ordinary) Loadable -> default loader ---------+
(custom)   Loader with supplied inputs -------+-> decode, validate, allocate, restore
```

This shares the entire load path without a separate saved-data type. Implement `Loadable` directly for this adapter, not `Load`: `Loadable::load` receives a `Context`, while `Load::load` receives an `Object`. Do not implement both, since `Load` already provides a blanket `Loadable` implementation.

`Loader` does not require `Default`, and its result need not implement either `Load` or `Loadable`. If loading requires caller-owned storage, a query scratch pool, or other resources without meaningful defaults, require an explicit loader instead of offering ordinary loading.

A loader can read small metadata first, resolve runtime settings, and stream large artifacts directly into final storage. It need not keep a second full copy in memory. Resources supplied by the caller are independent of the metadata lifetime `'a`; any metadata references must remain within that lifetime.

### Loading Nested Values

Add `*_with*` helpers that accept a loader:

```rust
impl<'a> Context<'a> {
    pub fn load_with<L: ValueLoader<'a>>(&self, loader: L) -> Result<L::Value> {
        loader.load(self.clone())
    }
}

impl<'a> Object<'a> {
    pub fn field_with<L: ValueLoader<'a>>(&self, key: &str, loader: L) -> Result<L::Value> {
        self.child(key)?.load_with(loader)
    }
}
```

When loading a field, pass a loader with the settings or resources that field needs. Fields that need no extra inputs can use ordinary `field` calls. Existing `load`, `field`, `load_fields!`, and support for basic types and collections can stay unchanged.

Settings are not passed automatically through `Option<T>` or `Vec<T>`. Callers handle each present value or element with a loader, passing shared resources again as needed. Loaders do not have to support copying or cloning.

### Versions and Errors

Each object owns its schema version. For both `Load` and `Loader`, `diskann-record` compares the current object's version with the implementation's `VERSION`. A match calls `load`; a mismatch calls `load_legacy`, which rejects unknown versions by default. An error from `load` never triggers a retry through `load_legacy`.

To support a migration, override `load_legacy` on the affected component and use `object.version()` to select supported formats. Both hooks receive the same runtime inputs. Neither the current decoder nor the parent needs to change. Caller settings must not change how saved fields are interpreted.

Use the existing load error types and categories. Invalid settings, corrupt data, and reported memory-allocation failures are critical errors, not reasons to try another format. This proposal does not add error handling to allocations that lack it today. Retrying a recoverable error requires a new loader and unchanged or reset external state; loading into an existing value may leave it partly changed on failure.

## Sketch for In-Mem 2.0

For `Index<Full<T>, I>`, where `T: FullPrecision`, vectors use raw little-endian bytes and external IDs use `diskann-record`'s existing `Saveable` and `Loadable` implementations. The index loader defaults to `u32` external IDs; internal graph IDs remain `u32`. Instrumentation counters are omitted from the record and initialized afresh on load.

| Saved data | Supplied or rebuilt when loading |
|---|---|
| Live and frozen counts, vector dimension | Capacity for writable slots |
| Graph configuration, element type, metric and neighbor capacity | Store concurrency, default prefetch settings |
| Live and frozen vectors, nbr lists | Slot state, free-slot lists, reader tracking, and locks |
| External IDs in compacted live-slot order | Two-way ID map and fresh counters |

### Loading

The [index record](../diskann-inmem/src/index/persist.rs) has four independently versioned children: `config`, `layout`, `representation`, and `mapping`. `index::Loader<L, I = u32>` loads graph configuration and layout with `field`. It passes the layout to the representation loader via `field_with`. That loader validates the element type and artifact sizes, applies the requested capacity, and restores the representation. The mapping loader receives the same layout and the restored representation's actual ID limit. The index checks that the graph's maximum degree fits the representation, just as it does for a new index.

```rust
use diskann_inmem::{num::Capacity, index, repr::full};

let loader = index::Loader::<_, u64>::new(
    full::Loader::<f32>::new().capacity(Capacity::new(1_000)),
);
```

Standalone `Full` records contain only `layout` and `representation`, using the same child serializers as an index. The full-precision payload requires `element_type` so the loader can reject mismatches even when two types have the same width. The benchmark wraps a complete index in a separately versioned record whose tag selects the typed loader.

Only the compacted ID map is persisted. Its `external_ids` array has one entry for each saved slot outside the frozen range, in increasing slot order. Loading rejects duplicate external IDs and a count that disagrees with the layout.

The caller must use the same ID type on both sides. For a custom ID, a successful round trip must preserve equality. Rust's trait bounds establish that encoding and decoding exist, not that they are inverses. 
One case where this might cause an issue: `Some(None)` and `None` both encode as `null`, which means that decoding cannot distinguish between the two. This impl throws an error for `Some(None)` at encoding time to prevent ambiguity.

`capacity: None` is a policy, not a capacity chosen before loading. After reading the saved live-node count `N` and frozen-point count `F`, resolve writable capacity `C` to the supplied value or `N`. Check `C >= N`, that `F + C` fits `IdLimit`, and allocation sizes before allocating the index. Other defaults use `store::Config::default()` and `Full`'s default prefetch settings. Ordinary `Loadable` delegates to this same loader with defaults.

### Saved ID Layout

Let `F` be the frozen-point range length, `N` the live-node count, and `C` the requested writable capacity, with `C >= N`. The in-memory frozen range may be relocated with `locate_start_point_ids_at`. Saving scans retained representation slots in physical ID order and compacts deleted holes without forcing frozen points to the prefix.

Let `S` be the number of retained live nodes before the original frozen range. The saved frozen range is `[S, S + F)`, and the shared `layout` record persists `S` as `frozen_start`:

| Kind | Saved IDs | Restored IDs |
|---|---|---|
| Frozen points | `[S, S + F)` | `[S, S + F)` |
| Live nodes | `[0, S)` and `[S + F, F + N)` | `[0, S)` and `[S + F, F + N)` |
| Spare writable slots | Not saved | `[F + N, F + C)` |

`frozen_start` is required. Increasing capacity only adds empty slots after the dense saved prefix, so saved graph IDs do not need another remap on load. The store restores each slot by ID and starts minting new IDs after the populated prefix, independently of the allocator's normal acquisition order.

Compaction and graph-row encoding/validation remain independent of vector layout and are tested against full-precision and quantized stores, including reranking. The ID map owns serialization of a borrowed compacted view; this view reuses the representation's remapping without copying the whole map. There is no separate per-ID codec trait. Quantizer state and vector payload encoding remain representation-specific; this does not define a complete quantized persistence format.

### Compacting deleted slots

Saving compacts gaps left by deletions. Callers must pause mutations and release write guards before saving.

Consolidation after deletions is optional. Saving drops edges to deleted slots from both live and frozen rows, preserving the order of the surviving neighbors.

1. The snapshot scans readable store slots in physical ID order, verifies that all frozen slots are retained, and assigns each retained slot its dense saved ID. This produces the compacted frozen range and the temporary `old ID -> new ID` map.
2. The representation builds its snapshot from its own store and frozen range. The [compaction](../diskann-inmem/src/persist.rs) holds writer exclusion while the snapshot writes vectors and graph rows in saved-ID order with remapped edges.
3. `IdMap` validates and serializes its compacted view using the same remapping. The index uses `save_fields!` to compose config, layout, representation, and mapping while the snapshot keeps writer exclusion alive.

Writable capacity is not persisted. The ID-map loader sizes the map from the restored representation's runtime limit; the record does not store a second ID limit or per-entry internal IDs.