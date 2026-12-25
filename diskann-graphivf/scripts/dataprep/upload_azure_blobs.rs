/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! High-concurrency uploader for Graph-IVF blob directories to Azure Blob
//! Storage using the official `azure_storage_blob` + `azure_identity` SDK.
//!
//! ```text
//! cargo run --release -p diskann-graphivf --example upload_azure_blobs -- \
//!     <local_blobs_dir> <https://account.blob.core.windows.net/container/prefix> [concurrency]
//! ```

use std::{
    path::PathBuf,
    sync::{
        atomic::{AtomicU64, AtomicUsize, Ordering},
        Arc,
    },
    time::Instant,
};

use azure_core::{http::Url, Bytes};
use azure_identity::ManagedIdentityCredential;
use azure_storage_blob::BlobContainerClient;
use diskann_graphivf::azure_hashed_blob_name;
use futures_util::stream::{self, StreamExt};

const USAGE: &str =
    "usage: upload_azure_blobs <local_blobs_dir> <azure_base_url[#hash_prefix]> [concurrency]";

#[tokio::main(flavor = "multi_thread", worker_threads = 16)]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let local_dir = PathBuf::from(args.next().ok_or(USAGE)?);
    let spec = args.next().ok_or(USAGE)?;
    let concurrency: usize = args.next().map(|s| s.parse()).transpose()?.unwrap_or(128);

    let (container_str, hash_prefix) = match spec.split_once('#') {
        Some((base, p)) if !p.trim_matches('/').is_empty() => (
            base.trim_end_matches('/').to_string(),
            Some(p.trim_matches('/').to_string()),
        ),
        _ => (spec.trim_end_matches('/').to_string(), None),
    };
    let url = Url::parse(&container_str)?;
    let cred = ManagedIdentityCredential::new(None)?;
    let container = Arc::new(BlobContainerClient::new(url, Some(cred), None)?);

    let mut files: Vec<(String, PathBuf)> = Vec::new();
    for entry in std::fs::read_dir(&local_dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_file() {
            let raw_name = entry.file_name().to_string_lossy().into_owned();
            let remote_name = match &hash_prefix {
                Some(p) => azure_hashed_blob_name(p, &raw_name),
                None => raw_name,
            };
            files.push((remote_name, path));
        }
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));
    let total = files.len();
    println!(
        "Uploading {total} blobs from {} -> {spec} (concurrency={concurrency})",
        local_dir.display()
    );

    let t0 = Instant::now();
    let done = Arc::new(AtomicUsize::new(0));
    let total_bytes = Arc::new(AtomicU64::new(0));

    let results: Vec<Result<(), String>> = stream::iter(files)
        .map(|(name, path)| {
            let container = Arc::clone(&container);
            let done = Arc::clone(&done);
            let total_bytes = Arc::clone(&total_bytes);
            async move {
                let data = tokio::fs::read(&path)
                    .await
                    .map_err(|e| format!("read {}: {e}", path.display()))?;
                let len = data.len() as u64;
                let blob = container.blob_client(&name);
                blob.upload(Bytes::from(data).into(), None)
                    .await
                    .map_err(|e| format!("upload {name}: {e}"))?;
                total_bytes.fetch_add(len, Ordering::Relaxed);
                let n = done.fetch_add(1, Ordering::Relaxed) + 1;
                if n.is_multiple_of(10_000) || n == total {
                    let secs = t0.elapsed().as_secs_f64().max(1e-6);
                    let mib = total_bytes.load(Ordering::Relaxed) as f64 / (1024.0 * 1024.0);
                    println!(
                        "  progress: {n}/{total} ({:.1} MiB, {:.1} MiB/s, {:.0} blobs/s)",
                        mib,
                        mib / secs,
                        n as f64 / secs
                    );
                }
                Ok(())
            }
        })
        .buffer_unordered(concurrency)
        .collect()
        .await;

    for r in results {
        r.map_err(std::io::Error::other)?;
    }

    let secs = t0.elapsed().as_secs_f64();
    let mib = total_bytes.load(Ordering::Relaxed) as f64 / (1024.0 * 1024.0);
    println!(
        "Uploaded {total} blobs ({mib:.1} MiB) in {secs:.2}s ({:.1} MiB/s)",
        mib / secs.max(1e-6)
    );
    Ok(())
}
