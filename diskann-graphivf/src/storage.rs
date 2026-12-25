/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! On-disk layout for the inverted lists and the index metadata.
//!
//! Four files are written next to a user-supplied path prefix:
//!
//! * `<prefix>.graphivf_lists` — the inverted lists. For every cluster, in
//!   ascending cluster-id order, the bytes are `[ids: u32 x count][vectors:
//!   T x dim x count]`, packed back-to-back with no per-list padding. The
//!   whole file is zero-padded up to a 4096-byte multiple so that sector-aligned
//!   reads never run past the end of the file.
//! * `<prefix>.graphivf_meta` — a compact header plus the per-cluster point
//!   counts. Byte offsets are recomputed from the counts on load.
//! * `<prefix>.graphivf_centroids.fbin` — the centroid matrix, always `f32`.
//! * `<prefix>.graphivf_graph` — the centroid graph's adjacency, written
//!   whenever the index was built with one. Absent for an exact-routed build,
//!   which never constructs a graph; the metadata says which of the two applies
//!   so a load never has to probe the filesystem to find out.
//!
//! Because every list is variable length, a read for cluster `c` reads the
//! smallest 4096-aligned byte window that fully contains the list and indexes
//! into it; this avoids wasting disk space on padding when lists are tiny (the
//! expected regime, with only tens of points per centroid).

use std::{
    fs::{self, File},
    io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use diskann::utils::VectorRepr;
use diskann_utils::io::write_bin;
use diskann_utils::views::MatrixView;

use crate::{
    centroids::GraphSnapshot,
    index::{with_suffix, CENTROIDS_SUFFIX, GRAPH_SUFFIX, LISTS_SUFFIX, META_SUFFIX},
    params::{GraphParams, ListStorage, Metric},
    GraphIvfError, Result,
};

/// Sector alignment used for all disk reads (matches `A4096`).
pub(crate) const ALIGN: u64 = 4096;

/// Directory suffix holding multi-blob inverted-list files (`PerCluster` /
/// `MergedBlobs`).
pub(crate) const BLOBS_SUFFIX: &str = ".graphivf_blobs";

/// Sentinel `blob_id` for an empty cluster that has no backing blob file.
pub(crate) const NO_BLOB: u32 = u32::MAX;

/// Alignment of each cluster record's start within the list file. Keeping every
/// record start a multiple of 4 keeps the leading `u32` ids 4-byte aligned (and
/// the trailing vectors aligned for any element type of size <= 4) regardless of
/// the stored vector format. For `f32` lists this padding is always zero.
const RECORD_ALIGN: u64 = 4;

const MAGIC: u32 = 0x4756_4947; // "GIVF" little-endian

/// Current metadata version, written by every save.
///
/// * Version 1 recorded only the centroid graph's recipe.
/// * Version 2 added `has_graph`.
/// * Version 3 added multi-blob storage layout (`SingleFile`, `PerCluster`,
///   `MergedBlobs`) with per-cluster `(blob_id, offset)` tables.
const VERSION: u32 = 3;

const STORAGE_TAG_SINGLE: u32 = 0;
const STORAGE_TAG_PER_CLUSTER: u32 = 1;
const STORAGE_TAG_MERGED: u32 = 2;

/// Oldest metadata version still readable.
const MIN_VERSION: u32 = 1;

const GRAPH_MAGIC: u32 = 0x4752_4947; // "GIRG" little-endian
const GRAPH_VERSION: u32 = 1;

/// Assignment sentinel for a corpus row that is not in the index — either never
/// inserted or since deleted. [`write_lists_stored`] skips these rows, so a
/// build that does not cover the whole corpus still writes a well-formed index.
pub(crate) const NOT_INDEXED: u32 = u32::MAX;

/// Bytes of a cluster's list actually occupied by its ids and vectors (no
/// trailing record padding): `count` u32 ids followed by `count * dim`
/// components of `element_size` bytes each.
fn used_bytes(count: usize, dim: usize, element_size: usize) -> u64 {
    (count * (4 + dim * element_size)) as u64
}

/// On-disk stride of a cluster's list: [`used_bytes`] rounded up to
/// [`RECORD_ALIGN`] so the next cluster starts aligned.
fn record_bytes(count: usize, dim: usize, element_size: usize) -> u64 {
    align_up(used_bytes(count, dim, element_size), RECORD_ALIGN)
}

fn align_down(value: u64, align: u64) -> u64 {
    value - (value % align)
}

fn align_up(value: u64, align: u64) -> u64 {
    align_down(value + align - 1, align)
}

/// Describes where every cluster lives in the list file and how the index was
/// built (so the centroid graph can be rebuilt on load).
#[derive(Debug, Clone)]
pub(crate) struct Layout {
    pub dim: usize,
    pub metric: Metric,
    /// Size in bytes of one stored vector component (`size_of::<T>()`). Persisted
    /// so a load can sanity-check the requested element type against what was
    /// written. This is a size check, not a full type check (it does not
    /// distinguish equally sized types such as `i8` and `u8`).
    pub element_size: usize,
    pub num_points: u64,
    pub graph: GraphParams,
    /// Whether the centroid graph was saved alongside the index.
    ///
    /// `false` when the index was built with exact routing, and so has no graph,
    /// or when it predates graph persistence. Recorded rather than inferred from
    /// whether the file happens to exist, so that a missing graph file is a
    /// detectable fault instead of a silent rebuild.
    pub has_graph: bool,
    /// Physical layout of the inverted lists on disk.
    pub storage: ListStorage,
    /// Total number of blob files backing this index (`1` for `SingleFile`).
    pub num_blobs: u32,
    /// Number of points in each cluster, indexed by cluster id.
    pub counts: Vec<u32>,
    /// Blob file index owning each cluster, or [`NO_BLOB`] for an empty cluster
    /// in a multi-blob layout.
    pub blob_ids: Vec<u32>,
    /// Byte offset of each cluster inside its owning blob file.
    pub offsets: Vec<u64>,
}

impl Layout {
    pub(crate) fn num_clusters(&self) -> usize {
        self.counts.len()
    }

    pub(crate) fn total_entries(&self) -> u64 {
        self.counts.iter().map(|&c| c as u64).sum()
    }

    pub(crate) fn has_duplicates(&self) -> bool {
        self.total_entries() > self.num_points
    }

    /// Construct a [`ListStorage::SingleFile`] layout from `counts`, deriving
    /// prefix-sum `offsets` automatically.
    #[cfg(test)]
    pub(crate) fn single_file(
        dim: usize,
        metric: Metric,
        element_size: usize,
        num_points: u64,
        graph: GraphParams,
        has_graph: bool,
        counts: Vec<u32>,
    ) -> Self {
        let num_clusters = counts.len();
        let offsets = compute_offsets(&counts, dim, element_size);
        Self {
            dim,
            metric,
            element_size,
            num_points,
            graph,
            has_graph,
            storage: ListStorage::SingleFile,
            num_blobs: 1,
            counts,
            blob_ids: vec![0; num_clusters],
            offsets,
        }
    }
}

/// Resolve the ordered list of on-disk blob file paths for `layout`.
pub(crate) fn blob_paths(prefix: &Path, layout: &Layout) -> Vec<PathBuf> {
    match layout.storage {
        ListStorage::SingleFile => vec![with_suffix(prefix, LISTS_SUFFIX)],
        ListStorage::PerCluster => {
            let dir = with_suffix(prefix, BLOBS_SUFFIX);
            (0..layout.num_blobs)
                .map(|b| dir.join(format!("c_{b:06}.blob")))
                .collect()
        }
        ListStorage::MergedBlobs { .. } => {
            let dir = with_suffix(prefix, BLOBS_SUFFIX);
            (0..layout.num_blobs)
                .map(|b| dir.join(format!("b_{b:06}.blob")))
                .collect()
        }
    }
}

/// Resolve the ordered list of bare blob file names (without directory prefix)
/// for remote object-store backends such as Azure Blob Storage.
pub(crate) fn blob_file_names(prefix: &Path, layout: &Layout) -> Vec<String> {
    match layout.storage {
        ListStorage::SingleFile => {
            let path = with_suffix(prefix, LISTS_SUFFIX);
            let name = path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| "lists.graphivf_lists".to_string());
            vec![name]
        }
        ListStorage::PerCluster => (0..layout.num_blobs)
            .map(|b| format!("c_{b:06}.blob"))
            .collect(),
        ListStorage::MergedBlobs { .. } => (0..layout.num_blobs)
            .map(|b| format!("b_{b:06}.blob"))
            .collect(),
    }
}

/// The 4096-aligned read window for a single cluster.
#[cfg(test)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct ClusterWindow {
    /// Sector-aligned start offset to read from.
    pub aligned_start: u64,
    /// Sector-aligned length to read (multiple of [`ALIGN`]).
    pub aligned_len: usize,
    /// Offset of the cluster's first byte within the read buffer.
    pub inner_offset: usize,
    /// Number of points in the cluster.
    pub count: usize,
}

/// One probed cluster's byte location inside its parent [`PlannedRead`]'s
/// buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ClusterSlice {
    /// Byte offset of this cluster's `[ids][vectors]` inside the read buffer.
    pub inner_offset: usize,
    /// Number of points in this cluster.
    pub count: usize,
}

/// Upper bound on one coalesced read span (4 MiB) so single-file coalesced
/// reads stay well below Linux `MAX_RW_COUNT` and preserve NVMe concurrency.
pub(crate) const MAX_COALESCED_READ_BYTES: u64 = 4 * 1024 * 1024;

/// One 4096-aligned read against a single blob file, covering one or more
/// probed clusters (with any unprobed clusters in the gap skipped after read).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlannedRead {
    pub blob_id: u32,
    pub aligned_start: u64,
    pub aligned_len: usize,
    /// Minimum bytes required to cover every probed cluster in this read
    /// (`last_raw_end - aligned_start`). Allows EOF clamping on legacy
    /// 512-byte-padded v1/v2 files while still catching truncated reads.
    pub min_bytes: usize,
    /// Starting index inside the flat `slices` buffer.
    pub slice_start: usize,
    /// Number of probed clusters extracted from this read.
    pub slice_count: usize,
}

/// Scratch entry used while sorting probed clusters by `(blob_id, raw_start)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ProbeEntry {
    blob_id: u32,
    raw_start: u64,
    raw_end: u64,
    count: usize,
}

/// Aggregate byte and list counts for one planned read batch.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ReadPlanSummary {
    pub total_bytes: usize,
    pub useful_bytes: u64,
    pub gap_bytes: u64,
    pub lists_read: u64,
}

/// Plan 4096-aligned disk reads for `cluster_ids`, coalescing adjacent probed
/// clusters within the **same** blob file whenever the raw byte gap between
/// them is at most `coalesce_gap_bytes`.
#[cfg(test)]
pub(crate) fn plan_reads(
    layout: &Layout,
    cluster_ids: &[u32],
    coalesce_gap_bytes: u64,
    reads_out: &mut Vec<PlannedRead>,
    slices_out: &mut Vec<ClusterSlice>,
    entries_scratch: &mut Vec<ProbeEntry>,
) -> ReadPlanSummary {
    plan_reads_aligned(
        layout,
        cluster_ids,
        coalesce_gap_bytes,
        ALIGN,
        MAX_COALESCED_READ_BYTES,
        reads_out,
        slices_out,
        entries_scratch,
    )
}

/// Plan `read_align`-aligned reads for `cluster_ids`, coalescing adjacent
/// probed clusters within the **same** blob file whenever the raw byte gap
/// between them is at most `coalesce_gap_bytes` and the merged read span does
/// not exceed `max_coalesced_bytes`.
///
/// Local/NFS `O_DIRECT` passes `read_align = ALIGN` (4096 bytes) and
/// `max_coalesced_bytes = 4 MiB`; remote HTTP Range GET backends (Azure Blob)
/// pass `read_align = 4` and `max_coalesced_bytes = 256 KiB` to avoid 4 KiB
/// padding waste and multi-MiB single-stream stragglers.
///
/// Any unprobed clusters sitting inside a merged gap are read and discarded
/// (they are omitted from `slices_out`). When `coalesce_gap_bytes == 0`, each
/// non-empty cluster becomes its own read (except strictly overlapping sectors).
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_reads_aligned(
    layout: &Layout,
    cluster_ids: &[u32],
    coalesce_gap_bytes: u64,
    read_align: u64,
    max_coalesced_bytes: u64,
    reads_out: &mut Vec<PlannedRead>,
    slices_out: &mut Vec<ClusterSlice>,
    entries_scratch: &mut Vec<ProbeEntry>,
) -> ReadPlanSummary {
    debug_assert!(read_align >= 1);
    reads_out.clear();
    slices_out.clear();
    entries_scratch.clear();

    for &cid in cluster_ids {
        let c = cid as usize;
        let count = layout.counts[c] as usize;
        if count == 0 {
            continue;
        }
        let blob_id = layout.blob_ids[c];
        if blob_id == NO_BLOB {
            continue;
        }
        let raw_start = layout.offsets[c];
        let used = used_bytes(count, layout.dim, layout.element_size);
        entries_scratch.push(ProbeEntry {
            blob_id,
            raw_start,
            raw_end: raw_start + used,
            count,
        });
    }

    if entries_scratch.is_empty() {
        return ReadPlanSummary::default();
    }

    entries_scratch.sort_unstable_by_key(|e| (e.blob_id, e.raw_start));
    entries_scratch.dedup_by_key(|e| (e.blob_id, e.raw_start));

    let mut summary = ReadPlanSummary::default();
    let first = entries_scratch[0];
    let mut g_blob = first.blob_id;
    let mut g_aligned_start = align_down(first.raw_start, read_align);
    let mut g_aligned_end = align_up(first.raw_end, read_align);
    let mut g_last_raw_end = first.raw_end;
    let mut g_slice_start = 0usize;
    let mut g_slice_count = 1usize;

    slices_out.push(ClusterSlice {
        inner_offset: (first.raw_start - g_aligned_start) as usize,
        count: first.count,
    });
    summary.useful_bytes += first.raw_end - first.raw_start;
    summary.lists_read += 1;

    for &e in &entries_scratch[1..] {
        summary.useful_bytes += e.raw_end - e.raw_start;
        summary.lists_read += 1;

        let gap = e.raw_start.saturating_sub(g_last_raw_end);
        let merged_aligned_end = g_aligned_end.max(align_up(e.raw_end, read_align));
        let merged_span = merged_aligned_end - g_aligned_start;
        let same_sector_overlap = align_down(e.raw_start, read_align) < g_aligned_end;
        let can_coalesce = e.blob_id == g_blob
            && merged_span <= max_coalesced_bytes
            && (same_sector_overlap || (coalesce_gap_bytes > 0 && gap <= coalesce_gap_bytes));

        if can_coalesce {
            summary.gap_bytes += gap;
            g_aligned_end = merged_aligned_end;
            g_last_raw_end = g_last_raw_end.max(e.raw_end);
            slices_out.push(ClusterSlice {
                inner_offset: (e.raw_start - g_aligned_start) as usize,
                count: e.count,
            });
            g_slice_count += 1;
        } else {
            let aligned_len = (g_aligned_end - g_aligned_start) as usize;
            let min_bytes = (g_last_raw_end - g_aligned_start) as usize;
            summary.total_bytes += aligned_len;
            reads_out.push(PlannedRead {
                blob_id: g_blob,
                aligned_start: g_aligned_start,
                aligned_len,
                min_bytes,
                slice_start: g_slice_start,
                slice_count: g_slice_count,
            });

            g_blob = e.blob_id;
            g_aligned_start = align_down(e.raw_start, read_align);
            g_aligned_end = align_up(e.raw_end, read_align);
            g_last_raw_end = e.raw_end;
            g_slice_start = slices_out.len();
            g_slice_count = 1;
            slices_out.push(ClusterSlice {
                inner_offset: (e.raw_start - g_aligned_start) as usize,
                count: e.count,
            });
        }
    }

    let aligned_len = (g_aligned_end - g_aligned_start) as usize;
    let min_bytes = (g_last_raw_end - g_aligned_start) as usize;
    summary.total_bytes += aligned_len;
    reads_out.push(PlannedRead {
        blob_id: g_blob,
        aligned_start: g_aligned_start,
        aligned_len,
        min_bytes,
        slice_start: g_slice_start,
        slice_count: g_slice_count,
    });

    summary
}

/// Borrow the ids and (flattened) vectors of one [`ClusterSlice`] out of its
/// parent read buffer.
pub(crate) fn parse_cluster_slice<'a, T: VectorRepr>(
    buf: &'a [u8],
    slice: &ClusterSlice,
    dim: usize,
) -> (&'a [u32], &'a [T]) {
    let count = slice.count;
    let ids_start = slice.inner_offset;
    let ids_end = ids_start + count * 4;
    let ids: &[u32] = bytemuck::cast_slice(&buf[ids_start..ids_end]);
    let vec_end = ids_end + count * dim * std::mem::size_of::<T>();
    let vectors: &[T] = bytemuck::cast_slice(&buf[ids_end..vec_end]);
    (ids, vectors)
}

fn compute_offsets(counts: &[u32], dim: usize, element_size: usize) -> Vec<u64> {
    let mut offsets = Vec::with_capacity(counts.len() + 1);
    let mut acc = 0u64;
    for &c in counts {
        offsets.push(acc);
        acc += record_bytes(c as usize, dim, element_size);
    }
    offsets.push(acc);
    offsets
}

/// Compute the sector-aligned read window for cluster `c`.
#[cfg(test)]
pub(crate) fn cluster_window(layout: &Layout, c: usize) -> ClusterWindow {
    let count = layout.counts[c] as usize;
    let start = layout.offsets[c];
    let len = used_bytes(count, layout.dim, layout.element_size);
    let aligned_start = align_down(start, ALIGN);
    let aligned_end = align_up(start + len, ALIGN);
    ClusterWindow {
        aligned_start,
        aligned_len: (aligned_end - aligned_start) as usize,
        inner_offset: (start - aligned_start) as usize,
        count,
    }
}

/// Borrow the ids and (flattened) vectors of a cluster out of a read buffer.
///
/// The returned vector slice has `count * dim` elements of type `T` in row-major
/// order. `T` must match the element type the lists were written with.
#[cfg(test)]
pub(crate) fn parse_cluster<'a, T: VectorRepr>(
    buf: &'a [u8],
    window: &ClusterWindow,
    dim: usize,
) -> (&'a [u32], &'a [T]) {
    let count = window.count;
    let ids_start = window.inner_offset;
    let ids_end = ids_start + count * 4;
    let ids: &[u32] = bytemuck::cast_slice(&buf[ids_start..ids_end]);
    let vec_end = ids_end + count * dim * std::mem::size_of::<T>();
    let vectors: &[T] = bytemuck::cast_slice(&buf[ids_end..vec_end]);
    (ids, vectors)
}

/// Write the inverted lists to `path` encoding vectors as `T`, returning the
/// per-cluster counts and the derived byte offsets.
///
/// `assignments[p]` is the centroid id that corpus point `p` was assigned to.
/// Input vectors are always `f32` and are encoded to `T` via
/// [`num_traits::FromPrimitive::from_f32`].
#[cfg(test)]
pub(crate) fn write_lists<T: VectorRepr>(
    path: &Path,
    data: MatrixView<'_, f32>,
    assignments: &[u32],
    num_clusters: usize,
) -> Result<(Vec<u32>, Vec<u64>)> {
    let dim = data.ncols();
    let elem_size = std::mem::size_of::<T>();

    let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); num_clusters];
    for (pid, &c) in assignments.iter().enumerate() {
        buckets[c as usize].push(pid as u32);
    }
    let counts: Vec<u32> = buckets.iter().map(|b| b.len() as u32).collect();
    let offsets = compute_offsets(&counts, dim, elem_size);

    let mut writer = BufWriter::new(File::create(path)?);
    let mut written: u64 = 0;
    let mut encoded: Vec<T> = Vec::with_capacity(dim);
    for bucket in &buckets {
        writer.write_all(bytemuck::cast_slice(bucket))?;
        for &pid in bucket {
            encoded.clear();
            for &v in data.row(pid as usize) {
                encoded.push(T::from_f32(v).ok_or_else(|| {
                    GraphIvfError::invalid("corpus value not representable in target vector type")
                })?);
            }
            writer.write_all(bytemuck::cast_slice(&encoded))?;
        }
        // Pad the record up to RECORD_ALIGN so the next cluster starts aligned.
        let used = used_bytes(bucket.len(), dim, elem_size);
        let rec_pad = (align_up(used, RECORD_ALIGN) - used) as usize;
        if rec_pad > 0 {
            writer.write_all(&[0u8; RECORD_ALIGN as usize][..rec_pad])?;
        }
        written += record_bytes(bucket.len(), dim, elem_size);
    }

    let pad = (align_up(written, ALIGN) - written) as usize;
    if pad > 0 {
        writer.write_all(&vec![0u8; pad])?;
    }
    writer.flush()?;

    Ok((counts, offsets))
}

/// Like [`write_lists`], but the vectors are already stored in the target
/// representation `T` and are copied verbatim instead of being encoded from
/// `f32`.
///
/// Each row of `data` is one stored vector of `data.ncols()` `T` elements (for
/// whole-vector quantized formats this is the canonical width, e.g. 404 for
/// 8-bit MinMax at dimension 384, not the logical dimension). This is the
/// counterpart used when the corpus is supplied pre-compressed.
///
/// Rows whose assignment is [`NOT_INDEXED`] are skipped, which is how an online
/// build flushes a corpus some of whose points were deleted or never inserted.
/// The ids written into each list are the original row indices either way, so a
/// partial index still refers to points by their corpus position.
#[cfg(test)]
pub(crate) fn write_lists_stored<T: VectorRepr>(
    path: &Path,
    data: MatrixView<'_, T>,
    assignments: &[u32],
    num_clusters: usize,
) -> Result<(Vec<u32>, Vec<u64>)> {
    let dim = data.ncols();
    let elem_size = std::mem::size_of::<T>();

    let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); num_clusters];
    for (pid, &c) in assignments.iter().enumerate() {
        if c == NOT_INDEXED {
            continue;
        }
        buckets[c as usize].push(pid as u32);
    }
    let counts: Vec<u32> = buckets.iter().map(|b| b.len() as u32).collect();
    let offsets = compute_offsets(&counts, dim, elem_size);

    let mut writer = BufWriter::new(File::create(path)?);
    let mut written: u64 = 0;
    for bucket in &buckets {
        writer.write_all(bytemuck::cast_slice(bucket))?;
        for &pid in bucket {
            writer.write_all(bytemuck::cast_slice(data.row(pid as usize)))?;
        }
        // Pad the record up to RECORD_ALIGN so the next cluster starts aligned.
        let used = used_bytes(bucket.len(), dim, elem_size);
        let rec_pad = (align_up(used, RECORD_ALIGN) - used) as usize;
        if rec_pad > 0 {
            writer.write_all(&[0u8; RECORD_ALIGN as usize][..rec_pad])?;
        }
        written += record_bytes(bucket.len(), dim, elem_size);
    }

    let pad = (align_up(written, ALIGN) - written) as usize;
    if pad > 0 {
        writer.write_all(&vec![0u8; pad])?;
    }
    writer.flush()?;

    Ok((counts, offsets))
}

/// Result of writing inverted lists under a chosen [`ListStorage`] layout.
pub(crate) struct WrittenLists {
    pub counts: Vec<u32>,
    pub blob_ids: Vec<u32>,
    pub offsets: Vec<u64>,
    pub num_blobs: u32,
}

fn reset_blobs_dir(prefix: &Path) -> Result<PathBuf> {
    let dir = with_suffix(prefix, BLOBS_SUFFIX);
    if dir.exists() {
        fs::remove_dir_all(&dir)?;
    }
    fs::create_dir_all(&dir)?;
    Ok(dir)
}

fn pad_file_to_align(writer: &mut BufWriter<File>, written: u64) -> Result<()> {
    let pad = (align_up(written, ALIGN) - written) as usize;
    if pad > 0 {
        writer.write_all(&vec![0u8; pad])?;
    }
    writer.flush()?;
    Ok(())
}

/// Write pre-encoded inverted lists under the requested [`ListStorage`] layout,
/// packing `MergedBlobs` in `pack_order` when supplied (or ascending cluster id
/// order when `None`).
pub(crate) fn write_lists_stored_with_storage<T: VectorRepr>(
    prefix: &Path,
    data: MatrixView<'_, T>,
    assignments: &[u32],
    num_clusters: usize,
    storage: ListStorage,
    pack_order: Option<&[u32]>,
) -> Result<WrittenLists> {
    let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); num_clusters];
    for (pid, &c) in assignments.iter().enumerate() {
        if c == NOT_INDEXED {
            continue;
        }
        buckets[c as usize].push(pid as u32);
    }
    write_lists_stored_from_buckets_with_storage::<T>(prefix, data, &buckets, storage, pack_order)
}

pub(crate) fn write_lists_from_buckets_with_storage<T: VectorRepr>(
    prefix: &Path,
    data: MatrixView<'_, f32>,
    buckets: &[Vec<u32>],
    storage: ListStorage,
    pack_order: Option<&[u32]>,
) -> Result<WrittenLists> {
    let dim = data.ncols();
    let mut encoded: Vec<T> = Vec::with_capacity(dim);
    write_buckets_impl::<T, _>(prefix, dim, buckets, storage, pack_order, |writer, pid| {
        encoded.clear();
        for &v in data.row(pid as usize) {
            encoded.push(T::from_f32(v).ok_or_else(|| {
                GraphIvfError::invalid("corpus value not representable in target vector type")
            })?);
        }
        writer.write_all(bytemuck::cast_slice(&encoded))?;
        Ok(())
    })
}

pub(crate) fn write_lists_stored_from_buckets_with_storage<T: VectorRepr>(
    prefix: &Path,
    data: MatrixView<'_, T>,
    buckets: &[Vec<u32>],
    storage: ListStorage,
    pack_order: Option<&[u32]>,
) -> Result<WrittenLists> {
    let dim = data.ncols();
    write_buckets_impl::<T, _>(prefix, dim, buckets, storage, pack_order, |writer, pid| {
        writer.write_all(bytemuck::cast_slice(data.row(pid as usize)))?;
        Ok(())
    })
}

fn write_buckets_impl<T: VectorRepr, F>(
    prefix: &Path,
    dim: usize,
    buckets: &[Vec<u32>],
    storage: ListStorage,
    pack_order: Option<&[u32]>,
    mut write_row: F,
) -> Result<WrittenLists>
where
    F: FnMut(&mut BufWriter<File>, u32) -> Result<()>,
{
    storage.validate()?;
    let num_clusters = buckets.len();
    let elem_size = std::mem::size_of::<T>();
    match storage {
        ListStorage::SingleFile => {
            let path = with_suffix(prefix, LISTS_SUFFIX);
            let counts: Vec<u32> = buckets.iter().map(|b| b.len() as u32).collect();
            let offsets = compute_offsets(&counts, dim, elem_size);
            let mut writer = BufWriter::new(File::create(path)?);
            let mut written: u64 = 0;
            for bucket in buckets {
                writer.write_all(bytemuck::cast_slice(bucket))?;
                for &pid in bucket {
                    write_row(&mut writer, pid)?;
                }
                let used = used_bytes(bucket.len(), dim, elem_size);
                let rec_pad = (align_up(used, RECORD_ALIGN) - used) as usize;
                if rec_pad > 0 {
                    writer.write_all(&[0u8; RECORD_ALIGN as usize][..rec_pad])?;
                }
                written += record_bytes(bucket.len(), dim, elem_size);
            }
            pad_file_to_align(&mut writer, written)?;
            Ok(WrittenLists {
                counts,
                blob_ids: vec![0; num_clusters],
                offsets,
                num_blobs: 1,
            })
        }
        ListStorage::PerCluster => {
            let dir = reset_blobs_dir(prefix)?;
            let mut counts = Vec::with_capacity(num_clusters);
            let mut blob_ids = vec![NO_BLOB; num_clusters];
            let offsets = vec![0u64; num_clusters];
            let mut next_blob = 0u32;

            for (c, bucket) in buckets.iter().enumerate() {
                counts.push(bucket.len() as u32);
                if bucket.is_empty() {
                    continue;
                }
                let bid = next_blob;
                next_blob += 1;
                blob_ids[c] = bid;

                let path = dir.join(format!("c_{bid:06}.blob"));
                let mut writer = BufWriter::new(File::create(path)?);
                writer.write_all(bytemuck::cast_slice(bucket))?;
                for &pid in bucket {
                    write_row(&mut writer, pid)?;
                }
                let used = used_bytes(bucket.len(), dim, elem_size);
                pad_file_to_align(&mut writer, used)?;
            }

            Ok(WrittenLists {
                counts,
                blob_ids,
                offsets,
                num_blobs: next_blob,
            })
        }
        ListStorage::MergedBlobs { max_blob_bytes } => {
            let dir = reset_blobs_dir(prefix)?;
            let counts: Vec<u32> = buckets.iter().map(|b| b.len() as u32).collect();
            let mut blob_ids = vec![NO_BLOB; num_clusters];
            let mut offsets = vec![0u64; num_clusters];

            let mut cur_writer: Option<BufWriter<File>> = None;
            let mut cur_blob_id = 0u32;
            let mut cur_written = 0u64;
            let mut num_blobs = 0u32;

            let default_order: Vec<u32>;
            let order: &[u32] = match pack_order {
                Some(ord) if ord.len() == num_clusters => ord,
                _ => {
                    default_order = (0..num_clusters as u32).collect();
                    &default_order
                }
            };

            for &cid in order {
                let c = cid as usize;
                let bucket = &buckets[c];
                if bucket.is_empty() {
                    continue;
                }

                let used = used_bytes(bucket.len(), dim, elem_size);
                let rec = record_bytes(bucket.len(), dim, elem_size);

                if cur_writer.is_some()
                    && cur_written > 0
                    && align_up(cur_written + rec, ALIGN) > max_blob_bytes
                {
                    if let Some(mut w) = cur_writer.take() {
                        pad_file_to_align(&mut w, cur_written)?;
                    }
                    cur_blob_id += 1;
                    cur_written = 0;
                }

                if cur_writer.is_none() {
                    let path = dir.join(format!("b_{cur_blob_id:06}.blob"));
                    cur_writer = Some(BufWriter::new(File::create(path)?));
                    num_blobs = cur_blob_id + 1;
                }

                blob_ids[c] = cur_blob_id;
                offsets[c] = cur_written;

                let writer = cur_writer.as_mut().expect("blob writer opened");
                writer.write_all(bytemuck::cast_slice(bucket))?;
                for &pid in bucket {
                    write_row(writer, pid)?;
                }
                let rec_pad = (rec - used) as usize;
                if rec_pad > 0 {
                    writer.write_all(&[0u8; RECORD_ALIGN as usize][..rec_pad])?;
                }
                cur_written += rec;
            }

            if let Some(mut w) = cur_writer.take() {
                pad_file_to_align(&mut w, cur_written)?;
            }

            Ok(WrittenLists {
                counts,
                blob_ids,
                offsets,
                num_blobs,
            })
        }
    }
}

fn canonical_prefix_key(prefix: &Path) -> Option<(PathBuf, std::ffi::OsString)> {
    let parent = match prefix.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let canon_parent = fs::canonicalize(parent).ok()?;
    let name = prefix.file_name()?.to_os_string();
    Some((canon_parent, name))
}

/// Compute a 1D spatial ordering of `0..num_clusters` by greedy nearest-neighbor
/// DFS directly from an in-memory centroid matrix and graph snapshot.
pub(crate) fn spatial_order_from_graph(
    centroids: MatrixView<'_, f32>,
    graph: &GraphSnapshot,
) -> Vec<u32> {
    let k = centroids.nrows();
    if k <= 1 || graph.num_centroids() != k {
        return (0..k as u32).collect();
    }

    let mut visited = vec![false; k];
    let mut order = Vec::with_capacity(k);
    let mut stack = Vec::with_capacity(k);
    let mut next_seed = 0usize;

    let seed0 = graph
        .start
        .first()
        .copied()
        .filter(|&id| (id as usize) < k)
        .unwrap_or(0) as usize;
    visited[seed0] = true;
    order.push(seed0 as u32);
    stack.push(seed0);

    while order.len() < k {
        let mut advanced = false;
        while let Some(&u) = stack.last() {
            let row_u = centroids.row(u);
            let mut best: Option<(usize, f32)> = None;
            for &nbr in &graph.adjacency[u] {
                let v = nbr as usize;
                if v < k && !visited[v] {
                    let d = crate::cluster::sq_l2(row_u, centroids.row(v));
                    if best.is_none_or(|(_, bd)| d < bd) {
                        best = Some((v, d));
                    }
                }
            }
            if let Some((v, _)) = best {
                visited[v] = true;
                order.push(v as u32);
                stack.push(v);
                advanced = true;
                break;
            }
            stack.pop();
        }
        if !advanced {
            while next_seed < k && visited[next_seed] {
                next_seed += 1;
            }
            if next_seed < k {
                visited[next_seed] = true;
                order.push(next_seed as u32);
                stack.push(next_seed);
            }
        }
    }

    order
}

/// Compute a 1D spatial ordering of `0..num_clusters` by greedy nearest-neighbor
/// DFS over the persisted centroid graph (falling back to natural id order if no
/// graph is present).
fn spatial_cluster_order(src_prefix: &Path, src_layout: &Layout) -> Result<Vec<u32>> {
    let k = src_layout.num_clusters();
    if k <= 1 || !src_layout.has_graph {
        return Ok((0..k as u32).collect());
    }

    let centroids: diskann_utils::views::Matrix<f32> =
        diskann_utils::io::read_bin(&mut File::open(with_suffix(src_prefix, CENTROIDS_SUFFIX))?)
            .map_err(|e| GraphIvfError::malformed(e.to_string()))?;
    if centroids.nrows() != k {
        return Err(GraphIvfError::malformed(format!(
            "centroid matrix rows ({}) != layout num_clusters ({k})",
            centroids.nrows()
        )));
    }
    let graph = read_graph(&with_suffix(src_prefix, GRAPH_SUFFIX))?;
    if graph.num_centroids() != k {
        return Err(GraphIvfError::malformed(format!(
            "centroid graph nodes ({}) != layout num_clusters ({k})",
            graph.num_centroids()
        )));
    }

    Ok(spatial_order_from_graph(centroids.as_view(), &graph))
}

/// Repack an existing saved index at `src_prefix` into `dst_prefix` using a
/// different [`ListStorage`] layout while preserving the exact centroids,
/// centroid graph, and cluster memberships byte-for-byte.
pub fn repack_index(src_prefix: &Path, dst_prefix: &Path, target: ListStorage) -> Result<()> {
    repack_index_ordered(src_prefix, dst_prefix, target, false)
}

/// Like [`repack_index`], but packs clusters in spatial locality order (greedy
/// nearest-neighbor DFS over the centroid graph) instead of ascending cluster
/// id order, keeping centroid ids and recall bit-for-bit identical.
pub fn repack_index_spatial(
    src_prefix: &Path,
    dst_prefix: &Path,
    target: ListStorage,
) -> Result<()> {
    repack_index_ordered(src_prefix, dst_prefix, target, true)
}

fn repack_index_ordered(
    src_prefix: &Path,
    dst_prefix: &Path,
    target: ListStorage,
    spatial: bool,
) -> Result<()> {
    target.validate()?;
    if src_prefix == dst_prefix
        || canonical_prefix_key(src_prefix)
            .zip(canonical_prefix_key(dst_prefix))
            .is_some_and(|(a, b)| a == b)
    {
        return Err(GraphIvfError::invalid(
            "repack_index requires distinct src_prefix and dst_prefix",
        ));
    }
    let src_layout = read_metadata(&with_suffix(src_prefix, META_SUFFIX))?;
    let pack_order: Vec<u32> = if spatial {
        spatial_cluster_order(src_prefix, &src_layout)?
    } else {
        (0..src_layout.num_clusters() as u32).collect()
    };

    fs::copy(
        with_suffix(src_prefix, CENTROIDS_SUFFIX),
        with_suffix(dst_prefix, CENTROIDS_SUFFIX),
    )?;
    if src_layout.has_graph {
        fs::copy(
            with_suffix(src_prefix, GRAPH_SUFFIX),
            with_suffix(dst_prefix, GRAPH_SUFFIX),
        )?;
    }

    let src_paths = blob_paths(src_prefix, &src_layout);
    let mut cached_src: Option<(u32, File)> = None;
    let mut read_cluster_raw =
        |blob_id: u32, offset: u64, len: usize, buf: &mut Vec<u8>| -> Result<()> {
            buf.resize(len, 0);
            let need_open = cached_src.as_ref().is_none_or(|(id, _)| *id != blob_id);
            if need_open {
                let f = File::open(&src_paths[blob_id as usize])?;
                cached_src = Some((blob_id, f));
            }
            let (_, file) = cached_src.as_mut().expect("source blob open");
            file.seek(SeekFrom::Start(offset))?;
            file.read_exact(buf)?;
            Ok(())
        };

    let num_clusters = src_layout.num_clusters();
    let dim = src_layout.dim;
    let elem_size = src_layout.element_size;
    let mut raw_buf = Vec::new();

    let (blob_ids, offsets, num_blobs) = match target {
        ListStorage::SingleFile => {
            let mut writer = BufWriter::new(File::create(with_suffix(dst_prefix, LISTS_SUFFIX))?);
            let mut written = 0u64;
            for c in 0..num_clusters {
                let count = src_layout.counts[c] as usize;
                if count == 0 {
                    continue;
                }
                let used = used_bytes(count, dim, elem_size);
                let rec = record_bytes(count, dim, elem_size);
                read_cluster_raw(
                    src_layout.blob_ids[c],
                    src_layout.offsets[c],
                    used as usize,
                    &mut raw_buf,
                )?;
                writer.write_all(&raw_buf)?;
                let rec_pad = (rec - used) as usize;
                if rec_pad > 0 {
                    writer.write_all(&[0u8; RECORD_ALIGN as usize][..rec_pad])?;
                }
                written += rec;
            }
            pad_file_to_align(&mut writer, written)?;
            let offsets = compute_offsets(&src_layout.counts, dim, elem_size);
            (vec![0; num_clusters], offsets, 1)
        }
        ListStorage::PerCluster => {
            let dir = reset_blobs_dir(dst_prefix)?;
            let mut blob_ids = vec![NO_BLOB; num_clusters];
            let offsets = vec![0u64; num_clusters];
            let mut next_blob = 0u32;
            for (c, blob_slot) in blob_ids.iter_mut().enumerate() {
                let count = src_layout.counts[c] as usize;
                if count == 0 {
                    continue;
                }
                let used = used_bytes(count, dim, elem_size);
                read_cluster_raw(
                    src_layout.blob_ids[c],
                    src_layout.offsets[c],
                    used as usize,
                    &mut raw_buf,
                )?;
                let bid = next_blob;
                next_blob += 1;
                *blob_slot = bid;
                let mut writer =
                    BufWriter::new(File::create(dir.join(format!("c_{bid:06}.blob")))?);
                writer.write_all(&raw_buf)?;
                pad_file_to_align(&mut writer, used)?;
            }
            (blob_ids, offsets, next_blob)
        }
        ListStorage::MergedBlobs { max_blob_bytes } => {
            let dir = reset_blobs_dir(dst_prefix)?;
            let mut blob_ids = vec![NO_BLOB; num_clusters];
            let mut offsets = vec![0u64; num_clusters];
            let mut cur_writer: Option<BufWriter<File>> = None;
            let mut cur_blob_id = 0u32;
            let mut cur_written = 0u64;
            let mut num_blobs = 0u32;

            for &cid in &pack_order {
                let c = cid as usize;
                let count = src_layout.counts[c] as usize;
                if count == 0 {
                    continue;
                }
                let used = used_bytes(count, dim, elem_size);
                let rec = record_bytes(count, dim, elem_size);
                read_cluster_raw(
                    src_layout.blob_ids[c],
                    src_layout.offsets[c],
                    used as usize,
                    &mut raw_buf,
                )?;

                if cur_writer.is_some()
                    && cur_written > 0
                    && align_up(cur_written + rec, ALIGN) > max_blob_bytes
                {
                    if let Some(mut w) = cur_writer.take() {
                        pad_file_to_align(&mut w, cur_written)?;
                    }
                    cur_blob_id += 1;
                    cur_written = 0;
                }

                if cur_writer.is_none() {
                    let path = dir.join(format!("b_{cur_blob_id:06}.blob"));
                    cur_writer = Some(BufWriter::new(File::create(path)?));
                    num_blobs = cur_blob_id + 1;
                }

                blob_ids[c] = cur_blob_id;
                offsets[c] = cur_written;

                let writer = cur_writer.as_mut().expect("blob writer opened");
                writer.write_all(&raw_buf)?;
                let rec_pad = (rec - used) as usize;
                if rec_pad > 0 {
                    writer.write_all(&[0u8; RECORD_ALIGN as usize][..rec_pad])?;
                }
                cur_written += rec;
            }

            if let Some(mut w) = cur_writer.take() {
                pad_file_to_align(&mut w, cur_written)?;
            }
            (blob_ids, offsets, num_blobs)
        }
    };

    let dst_layout = Layout {
        dim: src_layout.dim,
        metric: src_layout.metric,
        element_size: src_layout.element_size,
        num_points: src_layout.num_points,
        graph: src_layout.graph,
        has_graph: src_layout.has_graph,
        storage: target,
        num_blobs,
        counts: src_layout.counts,
        blob_ids,
        offsets,
    };
    write_metadata(&with_suffix(dst_prefix, META_SUFFIX), &dst_layout)?;
    Ok(())
}

/// Write the centroid matrix (always `f32`) to `path` in the `.fbin` format.
///
/// Shared by the batch build and the online-clusterer flush so both persist
/// centroids identically.
pub(crate) fn write_centroids(path: &Path, centroids: MatrixView<'_, f32>) -> Result<()> {
    let mut file = File::create(path)?;
    write_bin(centroids, &mut file).map_err(|e| GraphIvfError::malformed(e.to_string()))?;
    Ok(())
}

/// Serialize the index metadata to `path`.
pub(crate) fn write_metadata(path: &Path, layout: &Layout) -> Result<()> {
    let mut w = BufWriter::new(File::create(path)?);
    w.write_u32::<LittleEndian>(MAGIC)?;
    w.write_u32::<LittleEndian>(VERSION)?;
    w.write_u32::<LittleEndian>(layout.metric.as_u8() as u32)?;
    w.write_u32::<LittleEndian>(layout.element_size as u32)?;
    w.write_u32::<LittleEndian>(layout.dim as u32)?;
    w.write_u64::<LittleEndian>(layout.num_points)?;
    w.write_u64::<LittleEndian>(layout.num_clusters() as u64)?;
    w.write_u32::<LittleEndian>(layout.graph.degree as u32)?;
    w.write_u32::<LittleEndian>(layout.graph.l_build as u32)?;
    w.write_f32::<LittleEndian>(layout.graph.slack)?;
    w.write_f32::<LittleEndian>(layout.graph.alpha)?;
    w.write_u32::<LittleEndian>(layout.has_graph as u32)?;
    w.write_all(bytemuck::cast_slice(&layout.counts))?;

    let (storage_tag, max_blob_bytes) = match layout.storage {
        ListStorage::SingleFile => (STORAGE_TAG_SINGLE, 0u64),
        ListStorage::PerCluster => (STORAGE_TAG_PER_CLUSTER, 0u64),
        ListStorage::MergedBlobs { max_blob_bytes } => (STORAGE_TAG_MERGED, max_blob_bytes),
    };
    w.write_u32::<LittleEndian>(storage_tag)?;
    w.write_u64::<LittleEndian>(max_blob_bytes)?;
    w.write_u32::<LittleEndian>(layout.num_blobs)?;
    if storage_tag != STORAGE_TAG_SINGLE {
        w.write_all(bytemuck::cast_slice(&layout.blob_ids))?;
        w.write_all(bytemuck::cast_slice(
            &layout.offsets[..layout.num_clusters()],
        ))?;
    }
    w.flush()?;
    Ok(())
}

/// Read the index metadata from `path` and reconstruct the [`Layout`].
pub(crate) fn read_metadata(path: &Path) -> Result<Layout> {
    let mut r = BufReader::new(File::open(path)?);
    let magic = r.read_u32::<LittleEndian>()?;
    if magic != MAGIC {
        return Err(GraphIvfError::malformed("bad metadata magic"));
    }
    let version = r.read_u32::<LittleEndian>()?;
    if !(MIN_VERSION..=VERSION).contains(&version) {
        return Err(GraphIvfError::malformed(format!(
            "unsupported metadata version {version}"
        )));
    }
    let metric = Metric::from_u8(r.read_u32::<LittleEndian>()? as u8)
        .ok_or_else(|| GraphIvfError::malformed("unknown metric"))?;
    let element_size = r.read_u32::<LittleEndian>()? as usize;
    let dim = r.read_u32::<LittleEndian>()? as usize;
    let num_points = r.read_u64::<LittleEndian>()?;
    let num_clusters = r.read_u64::<LittleEndian>()? as usize;
    let graph = GraphParams {
        degree: r.read_u32::<LittleEndian>()? as usize,
        l_build: r.read_u32::<LittleEndian>()? as usize,
        slack: r.read_f32::<LittleEndian>()?,
        alpha: r.read_f32::<LittleEndian>()?,
    };

    // Version 1 never persisted a graph, so the field is absent and a rebuild is
    // the only option.
    let has_graph = if version >= 2 {
        match r.read_u32::<LittleEndian>()? {
            0 => false,
            1 => true,
            other => {
                return Err(GraphIvfError::malformed(format!(
                    "invalid centroid graph flag {other}"
                )))
            }
        }
    } else {
        false
    };

    let mut counts = vec![0u32; num_clusters];
    r.read_exact(bytemuck::cast_slice_mut(&mut counts))?;

    let (storage, num_blobs, blob_ids, offsets) = if version >= 3 {
        let storage_tag = r.read_u32::<LittleEndian>()?;
        let max_blob_bytes = r.read_u64::<LittleEndian>()?;
        let num_blobs = r.read_u32::<LittleEndian>()?;
        match storage_tag {
            STORAGE_TAG_SINGLE => {
                let offsets = compute_offsets(&counts, dim, element_size);
                (ListStorage::SingleFile, 1, vec![0; num_clusters], offsets)
            }
            STORAGE_TAG_PER_CLUSTER => {
                let mut blob_ids = vec![0u32; num_clusters];
                let mut offsets = vec![0u64; num_clusters];
                r.read_exact(bytemuck::cast_slice_mut(&mut blob_ids))?;
                r.read_exact(bytemuck::cast_slice_mut(&mut offsets))?;
                (ListStorage::PerCluster, num_blobs, blob_ids, offsets)
            }
            STORAGE_TAG_MERGED => {
                let mut blob_ids = vec![0u32; num_clusters];
                let mut offsets = vec![0u64; num_clusters];
                r.read_exact(bytemuck::cast_slice_mut(&mut blob_ids))?;
                r.read_exact(bytemuck::cast_slice_mut(&mut offsets))?;
                (
                    ListStorage::MergedBlobs { max_blob_bytes },
                    num_blobs,
                    blob_ids,
                    offsets,
                )
            }
            other => {
                return Err(GraphIvfError::malformed(format!(
                    "unknown list storage tag {other}"
                )))
            }
        }
    } else {
        let offsets = compute_offsets(&counts, dim, element_size);
        (ListStorage::SingleFile, 1, vec![0; num_clusters], offsets)
    };

    for (c, (&cnt, &bid)) in counts.iter().zip(blob_ids.iter()).enumerate() {
        if cnt > 0 && (bid == NO_BLOB || bid >= num_blobs) {
            return Err(GraphIvfError::malformed(format!(
                "cluster {c} has {cnt} points but invalid blob_id {bid} (num_blobs={num_blobs})"
            )));
        }
    }

    Ok(Layout {
        dim,
        metric,
        element_size,
        num_points,
        graph,
        has_graph,
        storage,
        num_blobs,
        counts,
        blob_ids,
        offsets,
    })
}

/// Write a centroid graph's adjacency to `path`.
pub(crate) fn write_graph(path: &Path, snapshot: &GraphSnapshot) -> Result<()> {
    let mut w = BufWriter::new(File::create(path)?);
    w.write_u32::<LittleEndian>(GRAPH_MAGIC)?;
    w.write_u32::<LittleEndian>(GRAPH_VERSION)?;
    w.write_u64::<LittleEndian>(snapshot.num_centroids() as u64)?;

    write_edges(&mut w, &snapshot.start)?;
    for neighbors in &snapshot.adjacency {
        write_edges(&mut w, neighbors)?;
    }
    w.flush()?;
    Ok(())
}

fn write_edges(w: &mut impl Write, edges: &[u32]) -> Result<()> {
    w.write_u32::<LittleEndian>(edges.len() as u32)?;
    w.write_all(bytemuck::cast_slice(edges))?;
    Ok(())
}

/// Read a centroid graph's adjacency from `path`.
///
/// # Errors
///
/// Returns an error if the file is not a centroid graph, was written by a newer
/// version, or declares an adjacency list longer than the node count allows.
pub(crate) fn read_graph(path: &Path) -> Result<GraphSnapshot> {
    let mut r = BufReader::new(File::open(path)?);
    let magic = r.read_u32::<LittleEndian>()?;
    if magic != GRAPH_MAGIC {
        return Err(GraphIvfError::malformed("bad centroid graph magic"));
    }
    let version = r.read_u32::<LittleEndian>()?;
    if version != GRAPH_VERSION {
        return Err(GraphIvfError::malformed(format!(
            "unsupported centroid graph version {version}"
        )));
    }
    let num_centroids = r.read_u64::<LittleEndian>()? as usize;

    // A node cannot have more distinct out-edges than there are nodes to point
    // at, start point included. Bounding each list by that keeps a corrupt
    // length from turning into a huge allocation.
    let max_edges = num_centroids + 1;
    let start = read_edges(&mut r, max_edges)?;
    let adjacency = (0..num_centroids)
        .map(|_| read_edges(&mut r, max_edges))
        .collect::<Result<Vec<_>>>()?;

    Ok(GraphSnapshot { adjacency, start })
}

fn read_edges(r: &mut impl Read, max_edges: usize) -> Result<Vec<u32>> {
    let len = r.read_u32::<LittleEndian>()? as usize;
    if len > max_edges {
        return Err(GraphIvfError::malformed(format!(
            "centroid graph adjacency list of length {len} exceeds the {max_edges} nodes available"
        )));
    }
    let mut edges = vec![0u32; len];
    r.read_exact(bytemuck::cast_slice_mut(&mut edges))?;
    Ok(edges)
}

#[cfg(test)]
mod tests {
    use super::*;
    use diskann_utils::views::Matrix;
    use diskann_vector::Half;
    use std::fs;

    const F32_SZ: usize = 4;
    const F16_SZ: usize = 2;

    #[test]
    fn record_bytes_counts_ids_and_vectors() {
        // 3 points x dim 4 (f32): 3 u32 ids + 3*4 f32 = 12 + 48 = 60 bytes.
        assert_eq!(record_bytes(3, 4, F32_SZ), 60);
        assert_eq!(record_bytes(0, 4, F32_SZ), 0);
        assert_eq!(record_bytes(1, 1, F32_SZ), 8);
    }

    #[test]
    fn record_bytes_pads_f16_to_four() {
        // 1 point x dim 3 (f16): 4 (id) + 3*2 = 10 used, padded up to 12.
        assert_eq!(used_bytes(1, 3, F16_SZ), 10);
        assert_eq!(record_bytes(1, 3, F16_SZ), 12);
        // Even used length needs no padding.
        assert_eq!(used_bytes(1, 4, F16_SZ), 12);
        assert_eq!(record_bytes(1, 4, F16_SZ), 12);
        // Every record start stays a multiple of 4.
        for count in 0..8 {
            for dim in 1..8 {
                assert_eq!(record_bytes(count, dim, F16_SZ) % RECORD_ALIGN, 0);
            }
        }
    }

    #[test]
    fn align_helpers_round_to_sector() {
        assert_eq!(align_down(0, ALIGN), 0);
        assert_eq!(align_down(4095, ALIGN), 0);
        assert_eq!(align_down(4096, ALIGN), 4096);
        assert_eq!(align_down(8193, ALIGN), 8192);

        assert_eq!(align_up(0, ALIGN), 0);
        assert_eq!(align_up(1, ALIGN), 4096);
        assert_eq!(align_up(4096, ALIGN), 4096);
        assert_eq!(align_up(4097, ALIGN), 8192);
    }

    #[test]
    fn compute_offsets_is_prefix_sum() {
        let counts = [2u32, 0, 3];
        let dim = 4;
        let offsets = compute_offsets(&counts, dim, F32_SZ);
        // offsets has num_clusters + 1 entries.
        assert_eq!(offsets.len(), 4);
        assert_eq!(offsets[0], 0);
        assert_eq!(offsets[1], record_bytes(2, dim, F32_SZ));
        // Empty cluster does not advance the offset.
        assert_eq!(offsets[2], record_bytes(2, dim, F32_SZ));
        assert_eq!(
            offsets[3],
            record_bytes(2, dim, F32_SZ) + record_bytes(3, dim, F32_SZ)
        );
    }

    #[test]
    fn cluster_window_is_sector_aligned_and_contains_list() {
        let dim = 4;
        let counts = vec![2u32, 100, 1];
        let layout = Layout::single_file(
            dim,
            Metric::L2,
            F32_SZ,
            103,
            GraphParams::default(),
            false,
            counts.clone(),
        );

        for (c, &cnt) in counts.iter().enumerate() {
            let w = cluster_window(&layout, c);
            // Window start and length are sector-aligned.
            assert_eq!(w.aligned_start % ALIGN, 0);
            assert_eq!(w.aligned_len as u64 % ALIGN, 0);
            assert_eq!(w.count, cnt as usize);

            let start = layout.offsets[c];
            let len = used_bytes(cnt as usize, dim, F32_SZ);
            // The aligned window fully contains the cluster's bytes.
            assert!(w.aligned_start <= start);
            assert_eq!(w.inner_offset as u64, start - w.aligned_start);
            assert!(w.aligned_start + w.aligned_len as u64 >= start + len);
        }
    }

    #[test]
    fn cluster_window_handles_empty_cluster() {
        let dim = 8;
        let counts = vec![0u32];
        let layout = Layout::single_file(
            dim,
            Metric::L2,
            F32_SZ,
            0,
            GraphParams::default(),
            false,
            counts,
        );
        let w = cluster_window(&layout, 0);
        assert_eq!(w.count, 0);
        assert_eq!(w.aligned_len, 0);
        assert_eq!(w.inner_offset, 0);
    }

    /// Build a tiny corpus and round-trip it through `write_lists` +
    /// `parse_cluster`, reading the on-disk bytes back exactly as the searcher
    /// would (smallest enclosing sector-aligned window per cluster).
    #[test]
    fn write_then_parse_round_trips_lists() {
        let dim = 3;
        let num_points = 5;
        // Rows are easy to recognize: point p has all components == p.
        let mut raw = vec![0.0f32; num_points * dim];
        for p in 0..num_points {
            for d in 0..dim {
                raw[p * dim + d] = p as f32;
            }
        }
        let matrix = Matrix::try_from(raw.into_boxed_slice(), num_points, dim).unwrap();

        // Cluster 0: points 0, 3; cluster 1: empty; cluster 2: points 1, 2, 4.
        let assignments = [0u32, 2, 2, 0, 2];
        let num_clusters = 3;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("lists.bin");
        let (counts, offsets) =
            write_lists::<f32>(&path, matrix.as_view(), &assignments, num_clusters).unwrap();
        assert_eq!(counts, vec![2, 0, 3]);

        let layout = Layout::single_file(
            dim,
            Metric::L2,
            F32_SZ,
            num_points as u64,
            GraphParams::default(),
            false,
            counts,
        );
        assert_eq!(layout.offsets, offsets);

        // File is padded to a sector multiple.
        let bytes = fs::read(&path).unwrap();
        assert_eq!(bytes.len() as u64 % ALIGN, 0);

        // Expected membership per cluster.
        let expected: [Vec<u32>; 3] = [vec![0, 3], vec![], vec![1, 2, 4]];
        for (c, want) in expected.iter().enumerate() {
            let w = cluster_window(&layout, c);
            if w.count == 0 {
                assert!(want.is_empty());
                continue;
            }
            let slice = &bytes[w.aligned_start as usize..w.aligned_start as usize + w.aligned_len];
            let (ids, vectors) = parse_cluster::<f32>(slice, &w, dim);
            assert_eq!(ids, want.as_slice());
            // Each stored vector equals its point id broadcast across dims.
            for (vec, &id) in vectors.chunks_exact(dim).zip(ids.iter()) {
                assert!(vec.iter().all(|&x| x == id as f32));
            }
        }
    }

    /// Same round-trip for f16 lists, where odd-length records exercise the
    /// 4-byte record padding and the ids must stay 4-byte aligned.
    #[test]
    fn write_then_parse_round_trips_f16_lists() {
        let dim = 3; // odd dim => 10-byte records, padded to 12.
        let num_points = 5;
        let mut raw = vec![0.0f32; num_points * dim];
        for p in 0..num_points {
            for d in 0..dim {
                raw[p * dim + d] = p as f32;
            }
        }
        let matrix = Matrix::try_from(raw.into_boxed_slice(), num_points, dim).unwrap();
        let assignments = [0u32, 2, 2, 0, 2];
        let num_clusters = 3;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("lists_f16.bin");
        let (counts, offsets) =
            write_lists::<Half>(&path, matrix.as_view(), &assignments, num_clusters).unwrap();
        assert_eq!(counts, vec![2, 0, 3]);

        let layout = Layout::single_file(
            dim,
            Metric::L2,
            F16_SZ,
            num_points as u64,
            GraphParams::default(),
            false,
            counts,
        );
        assert_eq!(layout.offsets, offsets);

        let bytes = fs::read(&path).unwrap();
        assert_eq!(bytes.len() as u64 % ALIGN, 0);

        let expected: [Vec<u32>; 3] = [vec![0, 3], vec![], vec![1, 2, 4]];
        for (c, want) in expected.iter().enumerate() {
            let w = cluster_window(&layout, c);
            if w.count == 0 {
                continue;
            }
            // Record start (and thus the ids) must be 4-byte aligned.
            assert_eq!(layout.offsets[c] % RECORD_ALIGN, 0);
            let slice = &bytes[w.aligned_start as usize..w.aligned_start as usize + w.aligned_len];
            let (ids, vectors) = parse_cluster::<Half>(slice, &w, dim);
            assert_eq!(ids, want.as_slice());
            for (vec, &id) in vectors.chunks_exact(dim).zip(ids.iter()) {
                assert!(vec.iter().all(|&x| x.to_f32() == id as f32));
            }
        }
    }

    #[test]
    fn metadata_round_trips() {
        let dim = 7;
        let counts = vec![3u32, 0, 5, 1];
        let layout = Layout::single_file(
            dim,
            Metric::Cosine,
            F16_SZ,
            9,
            GraphParams {
                degree: 40,
                slack: 1.5,
                l_build: 96,
                alpha: 1.3,
            },
            true,
            counts.clone(),
        );

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("meta.bin");
        write_metadata(&path, &layout).unwrap();
        let loaded = read_metadata(&path).unwrap();

        assert_eq!(loaded.dim, dim);
        assert_eq!(loaded.metric, Metric::Cosine);
        assert_eq!(loaded.element_size, F16_SZ);
        assert_eq!(loaded.num_points, 9);
        assert_eq!(loaded.counts, counts);
        assert_eq!(loaded.num_clusters(), 4);
        assert_eq!(loaded.graph.degree, 40);
        assert_eq!(loaded.graph.l_build, 96);
        assert_eq!(loaded.graph.slack, 1.5);
        assert_eq!(loaded.graph.alpha, 1.3);
        assert!(loaded.has_graph);
        // Offsets are recomputed identically from the persisted counts.
        assert_eq!(loaded.offsets, compute_offsets(&counts, dim, F16_SZ));
    }

    /// An index saved without a centroid graph must say so, rather than leaving
    /// a load to guess from whether a file happens to exist.
    #[test]
    fn metadata_records_absent_graph() {
        let counts = vec![1u32];
        let layout = Layout::single_file(
            2,
            Metric::L2,
            F32_SZ,
            1,
            GraphParams::default(),
            false,
            counts,
        );

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("meta.bin");
        write_metadata(&path, &layout).unwrap();
        assert!(!read_metadata(&path).unwrap().has_graph);
    }

    /// Metadata written before graph persistence existed still loads, and takes
    /// the rebuild path because it records no graph.
    #[test]
    fn version_1_metadata_still_loads() {
        let counts = [2u32, 1];
        let dim = 3;
        let mut raw = Vec::new();
        raw.write_u32::<LittleEndian>(MAGIC).unwrap();
        raw.write_u32::<LittleEndian>(1).unwrap(); // version 1
        raw.write_u32::<LittleEndian>(Metric::L2.as_u8() as u32)
            .unwrap();
        raw.write_u32::<LittleEndian>(F32_SZ as u32).unwrap();
        raw.write_u32::<LittleEndian>(dim as u32).unwrap();
        raw.write_u64::<LittleEndian>(3).unwrap();
        raw.write_u64::<LittleEndian>(counts.len() as u64).unwrap();
        raw.write_u32::<LittleEndian>(32).unwrap(); // degree
        raw.write_u32::<LittleEndian>(64).unwrap(); // l_build
        raw.write_f32::<LittleEndian>(1.2).unwrap(); // slack
        raw.write_f32::<LittleEndian>(1.2).unwrap(); // alpha
        raw.write_all(bytemuck::cast_slice(&counts)).unwrap();

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("meta_v1.bin");
        fs::write(&path, &raw).unwrap();

        let loaded = read_metadata(&path).unwrap();
        assert!(!loaded.has_graph);
        assert_eq!(loaded.graph.degree, 32);
        assert_eq!(loaded.graph.l_build, 64);
        assert_eq!(loaded.counts, counts);
    }

    /// Adjacency and the start point's edges both have to survive a round trip,
    /// or a restored graph is not the graph that was saved.
    #[test]
    fn graph_round_trips() {
        let snapshot = GraphSnapshot {
            adjacency: vec![vec![1, 2], vec![], vec![0, 1, u32::MAX]],
            start: vec![2, 0],
        };

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("graph.bin");
        write_graph(&path, &snapshot).unwrap();

        assert_eq!(read_graph(&path).unwrap(), snapshot);
    }

    /// A truncated or corrupt adjacency length must be rejected rather than
    /// turned into a huge allocation.
    #[test]
    fn graph_rejects_oversized_adjacency() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("graph_bad.bin");

        let mut raw = Vec::new();
        raw.write_u32::<LittleEndian>(GRAPH_MAGIC).unwrap();
        raw.write_u32::<LittleEndian>(GRAPH_VERSION).unwrap();
        raw.write_u64::<LittleEndian>(2).unwrap(); // two centroids
        raw.write_u32::<LittleEndian>(9999).unwrap(); // start point degree
        fs::write(&path, &raw).unwrap();

        assert!(read_graph(&path).is_err());
    }

    #[test]
    fn read_metadata_rejects_bad_magic() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bad.bin");
        fs::write(&path, [0u8; 64]).unwrap();
        assert!(read_metadata(&path).is_err());
    }

    /// Exact coalescing contract:
    /// In one blob: A (32 KiB), B (32 KiB), C (32 KiB), D (128 KiB), E (32 KiB).
    /// Probing [A, C, E] with coalesce_gap_bytes = 64 KiB must:
    /// - coalesce A and C (gap = 32 KiB <= 64 KiB), skipping B;
    /// - keep E separate (gap = 128 KiB > 64 KiB).
    #[test]
    fn plan_reads_coalesces_32k_gap_and_splits_128k_gap() {
        // Each point = 4B id + 255*4B f32 = 1024B = 1 KiB.
        let dim = 255;
        let counts = vec![32u32, 32, 32, 128, 32]; // A, B, C, D, E in KiB
        let offsets = vec![0, 32 * 1024, 64 * 1024, 96 * 1024, 224 * 1024];
        let layout = Layout {
            dim,
            metric: Metric::L2,
            element_size: F32_SZ,
            num_points: 256,
            graph: GraphParams::default(),
            has_graph: false,
            storage: ListStorage::MergedBlobs {
                max_blob_bytes: 4 * 1024 * 1024,
            },
            num_blobs: 1,
            counts,
            blob_ids: vec![0, 0, 0, 0, 0],
            offsets,
        };

        let mut reads = Vec::new();
        let mut slices = Vec::new();
        let mut scratch = Vec::new();
        // Probe out of order to verify sorting by (blob_id, offset).
        let summary = plan_reads(
            &layout,
            &[4, 0, 2],
            64 * 1024,
            &mut reads,
            &mut slices,
            &mut scratch,
        );

        assert_eq!(reads.len(), 2);
        // Read 0: A + skipped B + C => [0, 96 KiB), slices for A and C only.
        assert_eq!(reads[0].blob_id, 0);
        assert_eq!(reads[0].aligned_start, 0);
        assert_eq!(reads[0].aligned_len, 96 * 1024);
        assert_eq!(reads[0].slice_count, 2);
        let s0 = &slices[reads[0].slice_start..reads[0].slice_start + reads[0].slice_count];
        assert_eq!(
            s0[0],
            ClusterSlice {
                inner_offset: 0,
                count: 32
            }
        );
        assert_eq!(
            s0[1],
            ClusterSlice {
                inner_offset: 64 * 1024,
                count: 32
            }
        );

        // Read 1: E alone => [224 KiB, 256 KiB).
        assert_eq!(reads[1].blob_id, 0);
        assert_eq!(reads[1].aligned_start, 224 * 1024);
        assert_eq!(reads[1].aligned_len, 32 * 1024);
        assert_eq!(reads[1].slice_count, 1);
        let s1 = &slices[reads[1].slice_start..reads[1].slice_start + reads[1].slice_count];
        assert_eq!(
            s1[0],
            ClusterSlice {
                inner_offset: 0,
                count: 32
            }
        );

        assert_eq!(summary.lists_read, 3);
        assert_eq!(summary.useful_bytes, 96 * 1024);
        assert_eq!(summary.gap_bytes, 32 * 1024);
        assert_eq!(summary.total_bytes, 128 * 1024);
    }

    #[test]
    fn plan_reads_never_coalesces_across_different_blobs() {
        let dim = 255; // 1 KiB/pt
        let layout = Layout {
            dim,
            metric: Metric::L2,
            element_size: F32_SZ,
            num_points: 64,
            graph: GraphParams::default(),
            has_graph: false,
            storage: ListStorage::PerCluster,
            num_blobs: 2,
            counts: vec![32, 32],
            blob_ids: vec![0, 1],
            offsets: vec![0, 0],
        };

        let mut reads = Vec::new();
        let mut slices = Vec::new();
        let mut scratch = Vec::new();
        let summary = plan_reads(
            &layout,
            &[0, 1],
            64 * 1024,
            &mut reads,
            &mut slices,
            &mut scratch,
        );
        assert_eq!(reads.len(), 2);
        assert_eq!(summary.gap_bytes, 0);
    }

    #[test]
    fn per_cluster_and_merged_blobs_round_trip_and_repack() {
        // 511 f32 dims + 4B id = 2048B (2 KiB) per point; 1 point per cluster
        // => 2 clusters fit into one 4096B blob, 3rd spills to blob 1.
        let dim = 511;
        let num_points = 3;
        let mut raw = vec![0.0f32; num_points * dim];
        for p in 0..num_points {
            for d in 0..dim {
                raw[p * dim + d] = (p * 10 + d) as f32;
            }
        }
        let matrix = Matrix::try_from(raw.into_boxed_slice(), num_points, dim).unwrap();
        // 4 clusters, cluster 1 empty; each non-empty cluster is 2048B.
        let assignments = [0u32, 2, 3];
        let dir = tempfile::tempdir().unwrap();

        // Write PerCluster directly.
        let p_per = dir.path().join("idx_per");
        write_centroids(&with_suffix(&p_per, CENTROIDS_SUFFIX), matrix.as_view()).unwrap();
        let written = write_lists_stored_with_storage::<f32>(
            &p_per,
            matrix.as_view(),
            &assignments,
            4,
            ListStorage::PerCluster,
            None,
        )
        .unwrap();
        assert_eq!(written.num_blobs, 3);
        assert_eq!(written.blob_ids, vec![0, NO_BLOB, 1, 2]);
        let layout_per = Layout {
            dim,
            metric: Metric::L2,
            element_size: F32_SZ,
            num_points: num_points as u64,
            graph: GraphParams::default(),
            has_graph: false,
            storage: ListStorage::PerCluster,
            num_blobs: written.num_blobs,
            counts: written.counts,
            blob_ids: written.blob_ids,
            offsets: written.offsets,
        };
        write_metadata(&with_suffix(&p_per, META_SUFFIX), &layout_per).unwrap();
        let loaded_per = read_metadata(&with_suffix(&p_per, META_SUFFIX)).unwrap();
        assert_eq!(loaded_per.storage, ListStorage::PerCluster);
        assert_eq!(loaded_per.blob_ids, vec![0, NO_BLOB, 1, 2]);

        // Repack PerCluster -> MergedBlobs with max_blob_bytes = 4096 (fits 2 clusters per blob).
        let p_merged = dir.path().join("idx_merged");
        repack_index(
            &p_per,
            &p_merged,
            ListStorage::MergedBlobs {
                max_blob_bytes: 4096,
            },
        )
        .unwrap();
        let loaded_merged = read_metadata(&with_suffix(&p_merged, META_SUFFIX)).unwrap();
        assert_eq!(loaded_merged.num_blobs, 2);
        assert_eq!(loaded_merged.blob_ids, vec![0, NO_BLOB, 0, 1]);
        assert_eq!(loaded_merged.offsets, vec![0, 0, 2048, 0]);

        // Every blob file must be 4096-aligned and <= max_blob_bytes.
        for path in blob_paths(&p_merged, &loaded_merged) {
            let len = fs::metadata(&path).unwrap().len();
            assert_eq!(len % ALIGN, 0);
            assert!(len <= 4096);
        }

        // In-place repack with identical src and dst must be rejected before
        // touching any files.
        assert!(repack_index(&p_per, &p_per, ListStorage::PerCluster).is_err());
    }
}
