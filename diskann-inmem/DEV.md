# Dev Docs

## Testing

Fully testing this crate requires enabling the `integration-test` feature.
The suggested command is
```
cargo test --package diskann-inmem --all-features
```
or
```
cargo nextest run --package diskann-inmem --all-features
```

Baseline files are used to track index build and search parameters. These can be generated
for new tests, or regenerated for existing tests, using the `DISKANN_TEST=overwrite` environment
variable:
```
DISKANN_TEST=overwrite cargo test -p diskann-inmem --all-features \
  --bin integration-test -- tests::graph_index_full_f32 --exact
```

## Documentation

`diskann-inmem` uses `docsrs` to automatically tag items with their required features.
To build and preview the public docs, use the following command:
```
RUSTDOCFLAGS="--cfg docsrs -D rustdoc::all" cargo +nightly doc \
    --package diskann-inmem \
    --no-deps \
    --all-features
```
To build private docs, use this:
```
RUSTDOCFLAGS="--cfg docsrs -D rustdoc::all" cargo +nightly doc \
    --package diskann-inmem \
    --no-deps \
    --all-features \
    --document-private-items
```
