/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Repack an existing saved graph-IVF index into a different on-disk list
//! layout (`single_file`, `per_cluster`, or `merged_blobs:<max_bytes>`) without
//! re-clustering, preserving centroids, centroid graph, and cluster memberships
//! byte-for-byte.
//!
//! ```text
//! cargo run --release -p diskann-graphivf --example repack_graphivf -- \
//!     <src_prefix> <dst_prefix> <single_file|per_cluster|merged_blobs[:max_bytes]>
//! ```

use std::path::Path;

use diskann_graphivf::{repack_index, repack_index_spatial, ListStorage, DEFAULT_MAX_BLOB_BYTES};

const USAGE: &str =
    "usage: repack_graphivf <src_prefix> <dst_prefix> <single_file|per_cluster|merged_blobs[:max_bytes]> [--spatial]";

fn parse_storage(spec: &str) -> Result<ListStorage, String> {
    if spec == "single_file" {
        Ok(ListStorage::SingleFile)
    } else if spec == "per_cluster" {
        Ok(ListStorage::PerCluster)
    } else if spec == "merged_blobs" {
        Ok(ListStorage::MergedBlobs {
            max_blob_bytes: DEFAULT_MAX_BLOB_BYTES,
        })
    } else if let Some(rest) = spec.strip_prefix("merged_blobs:") {
        let max_blob_bytes: u64 = rest
            .parse()
            .map_err(|_| format!("invalid max_blob_bytes: {rest}"))?;
        Ok(ListStorage::MergedBlobs { max_blob_bytes })
    } else {
        Err(format!("unknown layout {spec:?}; {USAGE}"))
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let src = args.next().ok_or(USAGE)?;
    let dst = args.next().ok_or(USAGE)?;
    let spec = args.next().ok_or(USAGE)?;
    let spatial = match args.next().as_deref() {
        Some("--spatial") => true,
        None => false,
        Some(other) => return Err(format!("unknown flag {other:?}; {USAGE}").into()),
    };
    let storage = parse_storage(&spec)?;

    let start = std::time::Instant::now();
    if spatial {
        repack_index_spatial(Path::new(&src), Path::new(&dst), storage)?;
    } else {
        repack_index(Path::new(&src), Path::new(&dst), storage)?;
    }
    println!(
        "Repacked {src} -> {dst} ({storage:?}, spatial={spatial}) in {:.3}s",
        start.elapsed().as_secs_f64()
    );
    Ok(())
}
