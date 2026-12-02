# Runtime Parameters for Load

| | |
|---|---|
| **Authors** | Suhas Jayaram Subramanya (suhasjs) |
| **Contributors** | |
| **Created** | 2026-09-08 |
| **Updated** | 2026-11-03 |

## Summary

Let callers pass settings and resources when loading saved data with `diskann-record`. Keep loading without these extra inputs unchanged. Both paths use the same code to read the saved data. The design is inspired by Serde's [`DeserializeSeed`](https://docs.rs/serde/latest/serde/de/trait.DeserializeSeed.html).

## Motivation

**Want**: A saved in-memory index should contain its live nodes and frozen start points (fixed search entry points), not empty slots or state used to manage concurrent access. A caller loading 100,000 saved nodes might want room for one million. That capacity is a choice made when loading and should not be part of the saved index data.

The existing `Load` API receives only saved data. A loader supplies the extra inputs: capacity, shared resources, storage, or an existing value to fill. Different loaders can produce the same type; that type does not have to declare which settings they accept.

[`diskann-inmem::Provider`](../diskann-inmem/src/provider.rs) is the motivating use case. Its [full-precision configuration](../diskann-inmem/src/repr/full.rs) combines data that should be saved, such as the distance metric and start points, with load-time settings like capacity, concurrency, and prefetching. Since it has no save/load support today, this proposal intends to add that support with caller-supplied settings.

## The `Loader` trait

Keep `Load` and `Loadable` unchanged and add a `Loader` trait. The code below sketches the proposed API.

```rust
pub trait Loader<'a>: Sized {
    type Value;

    fn load(self, context: Context<'a>) -> Result<Self::Value>;
}
```

`load` takes ownership of the loader, so it can pass storage to the result or write into an existing value. `Value` need not implement `Load`; a loader that fills an existing value may return `()`. Implement `Loader` for `PhantomData<T>` where `T: Loadable<'a>` by calling `Loadable::load`, so ordinary loading works with the new API too.

### Sharing the Load Path

Put decoding, version handling, validation, and construction in the loader. When all required runtime inputs have meaningful defaults, implement `Loadable` for the result by delegating to a default loader:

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
    pub fn load_with<L: Loader<'a>>(&self, loader: L) -> Result<L::Value> {
        loader.load(self.clone())
    }
}

impl<'a> Object<'a> {
    pub fn field_with<L: Loader<'a>>(&self, key: &str, loader: L) -> Result<L::Value> {
        self.child(key)?.load_with(loader)
    }
}
```

When loading a field, pass a loader with the settings or resources that field needs. Fields that need no extra inputs can use ordinary `field` calls. Existing `load`, `field`, `load_fields!`, and support for basic types and collections can stay unchanged.

Settings are not passed automatically through `Option<T>` or `Vec<T>`. Callers handle each present value or element with a loader, passing shared resources again as needed. Loaders do not have to support copying or cloning.

### Versions and Errors

`Loader` does not receive automatic version dispatch. A loader reading a versioned object directly must check its shape and `Object::version()`, handle supported older formats, and validate saved data as well as runtime settings. Nested values loaded through `context.load::<T>()` or ordinary `field` calls retain their existing checks and version handling. Caller settings must not change how saved fields are interpreted.

Use the existing load error types and categories. Invalid settings, corrupt data, and reported memory-allocation failures are critical errors, not reasons to try another format. This proposal does not add error handling to allocations that lack it today. Retrying a recoverable error requires a new loader and unchanged or reset external state; loading into an existing value may leave it partly changed on failure.

## Sketch for In-Mem 2.0

For `Provider<Full<T>, I>`, where `T: FullPrecision`, vectors use raw little-endian bytes and external IDs use `diskann-record`'s existing `Saveable` and `Loadable` implementations. The external ID type defaults to `u32`; internal graph IDs remain `u32`. The provider composes independently versioned representation and ID-map records rather than flattening their fields. Instrumentation counters are runtime-only: they are omitted from the record and initialized afresh on load.

| Saved data | Supplied or rebuilt when loading |
|---|---|
| Live and frozen counts, vector dimension | Capacity for writable slots |
| Distance metric and max nbrs per node | Store concurrency, prefetch settings |
| Live and frozen vectors, nbr lists | Slot state, free-slot lists, reader tracking, and locks |
| External IDs in compacted live-slot order | Two-way ID map and fresh counters |

### Loading

The provider record has three children: `layout`, `representation`, and `mapping`. `provider::Loader<L, I = u32>` loads `layout` once and passes it to the representation loader via `field_with`. That loader applies the requested capacity, validates its own payload, and returns the restored representation. The provider then loads `mapping` via `field_with`, using the same saved layout and the representation's actual ID limit. It does not inspect either child's fields or supply their schema versions.

```rust
use diskann_inmem::{num::Capacity, provider, repr::full};

let loader = provider::Loader::<_, u64>::new(
    full::Loader::<f32>::new().capacity(Capacity::new(1_000)),
);
```

Standalone `Full` records contain `layout` and `representation`, using the same child serializers as a provider but without a mapping. Only the compacted ID map is persisted. Its `external_ids` array has one entry for each saved slot outside the frozen range, in increasing slot order. Loading rejects duplicate external IDs and a count that disagrees with the layout. Each child checks its own version; older experimental checkpoints must be regenerated.

`capacity: None` is a policy, not a capacity chosen before loading. After reading the saved live-node count `N` and frozen-point count `F`, resolve writable capacity `C` to the supplied value or `N`. Check `C >= N`, that `F + C` fits `IdLimit`, and allocation sizes before allocating the provider. Other defaults use `store::Config::default()` and `Full`'s default prefetch settings. Ordinary `Loadable` delegates to this same loader with defaults.

### Saved ID Layout

Let `F` be the frozen-point range length, `N` the live-node count, and `C` the requested writable capacity, with `C >= N`. The in-memory frozen range may be relocated with `locate_start_point_ids_at`. Saving scans retained representation slots in physical ID order and compacts deleted holes without forcing frozen points to the prefix.

Let `S` be the number of retained live nodes before the original frozen range. The saved frozen range is `[S, S + F)`, and the shared `layout` record persists `S` as `frozen_start`:

| Kind | Saved IDs | Restored IDs |
|---|---|---|
| Frozen points | `[S, S + F)` | `[S, S + F)` |
| Live nodes | `[0, S)` and `[S + F, F + N)` | `[0, S)` and `[S + F, F + N)` |
| Spare writable slots | Not saved | `[F + N, F + C)` |

`frozen_start` is required. Increasing capacity only adds empty slots after the dense saved prefix, so saved graph IDs do not need another remap on load.

Compaction and graph-row encoding/validation remain independent of vector layout and are tested against full-precision and quantized stores, including reranking. The ID map owns serialization of a borrowed compacted view; this view reuses the representation's remapping without copying the whole map. There is no separate per-ID codec trait. Quantizer state and vector payload encoding remain representation-specific; this does not define a complete quantized persistence format.
    
### Taking care of 'holes'

The save path for in-mem 2.0 is a little more involved because the live ID space can contain 'holes' from deletions. So, on `Save`, live nodes must be compacted (**writes must be paused here**): 

After deletions, run `DiskANNIndex::consolidate_vector` on live nodes and frozen start points before saving. Saving rejects any edge from a retained row to an omitted slot instead of silently dropping it: deleted rows can contain the replacement neighbors needed to preserve paths to live nodes, and cannot be recovered after loading.

1. The `Representation` scans readable slots in physical ID order, verifies that all frozen slots are retained, and assigns each retained slot its dense saved ID. This produces the compacted frozen range and the temporary `old ID -> new ID` map; the provider does not decide where frozen points are placed.
2. The representation's snapshot owns writer exclusion and implements `Save`, writing vectors and graph rows in saved-ID order with remapped edges.
3. `IdMap` validates and serializes its compacted view using the same remapping. The provider uses `save_fields!` to compose layout, representation, and mapping while the snapshot keeps writer exclusion alive.

Writable capacity is not persisted. The ID-map loader sizes the map from the restored representation's runtime limit; the record does not store a second ID limit or per-entry internal IDs.