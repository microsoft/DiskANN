/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Multi-file direct I/O reader for inverted-list blobs.
//!
//! On Linux every blob file is opened with `O_DIRECT` (bypassing the OS page
//! cache) and reads across one or more blob files are driven by a sliding-window
//! `io_uring` pipeline:
//!
//! * `SINGLE_ISSUER` + `DEFER_TASKRUN` (with graceful fallback on older kernels)
//!   avoids cross-CPU task_work interrupts and ring locks.
//! * `register_files` binds every blob descriptor to a fixed index so each SQE
//!   skips per-I/O `fget`/`fput` reference counting.
//! * `register_buffers` pre-pins the reusable 4096-aligned scratch buffer so
//!   `ReadFixed` skips per-I/O `pin_user_pages`.
//! * Sliding-window submission keeps up to `QUEUE_DEPTH` (256) I/Os continuously
//!   in flight and invokes the caller's callback as each CQE completes,
//!   overlapping CPU distance scoring with remaining SSD reads on the same
//!   single query thread.

use std::{
    fs::File,
    io,
    marker::PhantomData,
    mem::ManuallyDrop,
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};

use diskann_quantization::alloc::{AlignedAllocator, Poly};

use crate::{
    azure_blob_io::{AzureBlobReader, AzureBlobStore, AZURE_MAX_COALESCED_BYTES, AZURE_READ_ALIGN},
    storage::{PlannedRead, ALIGN, MAX_COALESCED_READ_BYTES},
    GraphIvfError, Result,
};

/// Maximum concurrent I/Os kept in flight in the `io_uring` sliding window.
#[cfg(target_os = "linux")]
const QUEUE_DEPTH: usize = 256;

/// Completion-queue size (2x SQ depth so completions never overflow).
#[cfg(target_os = "linux")]
const CQ_ENTRIES: u32 = (QUEUE_DEPTH as u32) * 2;

/// Minimum newly-queued SQEs before kicking the kernel eagerly prior to scoring.
/// Below this threshold (when the NVMe queue is already nearly full), the next
/// `submit_and_wait(1)` submits them in a single combined syscall.
#[cfg(target_os = "linux")]
const EAGER_SUBMIT_MIN_PUSHED: usize = 16;

/// Linux kernel per-iovec cap for `IORING_REGISTER_BUFFERS` (1 GiB).
#[cfg(target_os = "linux")]
const MAX_REGISTERED_BUF_BYTES: usize = 1 << 30;

/// Minimum initial/grown scratch capacity (4 MiB) to avoid frequent buffer
/// re-registration across queries.
const MIN_SCRATCH_BYTES: usize = 4 * 1024 * 1024;

/// Detailed timing breakdown of one [`BlobReader::read_streaming`] call.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct StreamingIoStats {
    pub alloc_buf: Duration,
    pub io_submit: Duration,
    pub io_wait: Duration,
    pub io_complete: Duration,
    pub io_wall: Duration,
    pub score: Duration,
    pub io_batches: u64,
    pub bytes_read: u64,
}

/// Shared, read-only handle over all local direct-I/O blob files.
pub(crate) struct LocalBlobStore {
    files: Vec<File>,
}

/// Shared, read-only handle over inverted-list blobs (local/NFS `O_DIRECT` or
/// remote Azure Blob Storage via the official Azure Rust SDK).
pub(crate) enum BlobStore {
    Local(Arc<LocalBlobStore>),
    Azure(Arc<AzureBlobStore>),
}

impl BlobStore {
    /// Open every local/NFS blob file in `paths` for direct (unbuffered on Linux) reads.
    pub(crate) fn open(paths: &[PathBuf]) -> Result<Arc<Self>> {
        let mut files = Vec::with_capacity(paths.len());
        for path in paths {
            files.push(open_direct(path)?);
        }
        Ok(Arc::new(Self::Local(Arc::new(LocalBlobStore { files }))))
    }

    /// Connect to an Azure Blob Storage prefix (using VM Managed Identity) for
    /// uncached HTTP Range GET reads.
    pub(crate) fn open_azure(base_url: &str, blob_names: Vec<String>) -> Result<Arc<Self>> {
        let store = AzureBlobStore::open(base_url, blob_names)?;
        Ok(Arc::new(Self::Azure(store)))
    }

    pub(crate) fn reader(self: &Arc<Self>) -> Result<BlobReader> {
        match self.as_ref() {
            Self::Local(local) => Ok(BlobReader::Local(Box::new(LocalBlobReader::new(
                Arc::clone(local),
            )?))),
            Self::Azure(azure) => Ok(BlobReader::Azure(azure.reader())),
        }
    }
}

/// Per-searcher blob reader (either local/NFS `io_uring` `O_DIRECT` or Azure
/// Blob Storage async Range GET).
pub(crate) enum BlobReader {
    Local(Box<LocalBlobReader>),
    Azure(AzureBlobReader),
}

impl BlobReader {
    /// Required byte alignment for planned reads on this backend.
    pub(crate) fn read_align(&self) -> u64 {
        match self {
            Self::Local(_) => ALIGN,
            Self::Azure(_) => AZURE_READ_ALIGN,
        }
    }

    /// Maximum byte span of a single coalesced read on this backend.
    pub(crate) fn max_coalesced_bytes(&self) -> u64 {
        match self {
            Self::Local(_) => MAX_COALESCED_READ_BYTES,
            Self::Azure(_) => AZURE_MAX_COALESCED_BYTES,
        }
    }

    pub(crate) fn read_streaming<F>(
        &mut self,
        planned_reads: &[PlannedRead],
        on_complete: F,
    ) -> Result<StreamingIoStats>
    where
        F: FnMut(usize, &[u8]),
    {
        match self {
            Self::Local(r) => r.read_streaming(planned_reads, on_complete),
            Self::Azure(r) => r.read_streaming(planned_reads, on_complete),
        }
    }
}

#[cfg(target_os = "linux")]
fn open_direct(path: &PathBuf) -> Result<File> {
    use std::{fs::OpenOptions, os::unix::fs::OpenOptionsExt};
    OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECT)
        .open(path)
        .map_err(Into::into)
}

#[cfg(not(target_os = "linux"))]
fn open_direct(path: &PathBuf) -> Result<File> {
    File::open(path).map_err(Into::into)
}

#[cfg(target_os = "linux")]
fn build_ring() -> Result<io_uring::IoUring> {
    // Prefer SINGLE_ISSUER + DEFER_TASKRUN (Linux 6.1+): zero cross-CPU IPIs,
    // completions processed synchronously inside `io_uring_enter`.
    if let Ok(ring) = io_uring::IoUring::builder()
        .setup_single_issuer()
        .setup_defer_taskrun()
        .setup_cqsize(CQ_ENTRIES)
        .build(QUEUE_DEPTH as u32)
    {
        return Ok(ring);
    }
    // Fallback for Linux 6.0: SINGLE_ISSUER + COOP_TASKRUN.
    if let Ok(ring) = io_uring::IoUring::builder()
        .setup_single_issuer()
        .setup_coop_taskrun()
        .setup_cqsize(CQ_ENTRIES)
        .build(QUEUE_DEPTH as u32)
    {
        return Ok(ring);
    }
    // Portable Linux fallback.
    io_uring::IoUring::builder()
        .setup_cqsize(CQ_ENTRIES)
        .build(QUEUE_DEPTH as u32)
        .map_err(Into::into)
}

#[cfg(target_os = "linux")]
fn submit_and_wait_retry(ring: &io_uring::IoUring, want: usize) -> io::Result<usize> {
    loop {
        match ring.submit_and_wait(want) {
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            other => return other,
        }
    }
}

#[cfg(target_os = "linux")]
fn submit_retry(ring: &io_uring::IoUring) -> io::Result<usize> {
    loop {
        match ring.submit() {
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            other => return other,
        }
    }
}

/// Per-searcher direct I/O reader backed by a sliding-window `io_uring` on
/// Linux.
///
/// `!Send` because `SINGLE_ISSUER` / `DEFER_TASKRUN` binds the ring permanently
/// to the OS thread that created it.
///
/// Field drop order is safety-critical: `ring` MUST be declared before both
/// `scratch` and `store` so the kernel tears down registered buffers/files
/// before either memory or file descriptors are released.
pub(crate) struct LocalBlobReader {
    #[cfg(target_os = "linux")]
    ring: io_uring::IoUring,
    #[cfg(target_os = "linux")]
    files_registered: bool,
    #[cfg(target_os = "linux")]
    buf_registered: bool,
    /// Set if an unrecoverable `io_uring_enter` failure leaves kernel DMA
    /// potentially in flight; prevents any future reuse or deallocation of
    /// `scratch`.
    #[cfg(target_os = "linux")]
    poisoned: bool,
    /// Reusable 4096-byte aligned DMA buffer, grown on demand and registered
    /// with `io_uring` as fixed buffer index `0` when supported.
    scratch: ManuallyDrop<Poly<[u8], AlignedAllocator>>,
    /// Reusable per-read byte offsets within `scratch`.
    buf_offsets: Vec<usize>,
    /// Reusable list of completed read indices harvested per `submit_and_wait`
    /// cycle, so the CQE ring borrow is released before refilling SQEs or
    /// scoring.
    #[cfg(target_os = "linux")]
    ready: Vec<(usize, i32)>,
    /// Reusable queue of read indices that completed with `-EINTR` and must be
    /// resubmitted.
    #[cfg(target_os = "linux")]
    retry_queue: Vec<usize>,
    store: Arc<LocalBlobStore>,
    /// Opt out of `Send`/`Sync` to uphold `IORING_SETUP_SINGLE_ISSUER`.
    _not_send: PhantomData<*const ()>,
}

impl Drop for LocalBlobReader {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        {
            if self.poisoned {
                // Kernel DMA may still target `scratch`; leak it rather than
                // risk a use-after-free.
                return;
            }
            if self.buf_registered {
                let _ = self.ring.submitter().unregister_buffers();
                self.buf_registered = false;
            }
        }
        // SAFETY: Either non-Linux or `!self.poisoned` with zero in-flight I/Os
        // and any fixed buffer unregistered above. `self.scratch` is dropped
        // exactly once here.
        unsafe {
            ManuallyDrop::drop(&mut self.scratch);
        }
    }
}

/// Drop guard ensuring that if an error or panic unwinds while `io_uring` reads
/// are still in flight, every outstanding DMA request is reaped before
/// `scratch` can be reused or freed. If draining fails with a non-retryable
/// kernel error, it poisons `BlobReader` so `scratch` is leaked rather than freed.
#[cfg(target_os = "linux")]
struct InFlightGuard<'a> {
    ring: &'a mut io_uring::IoUring,
    poisoned: &'a mut bool,
    in_flight: usize,
}

#[cfg(target_os = "linux")]
impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        while self.in_flight > 0 {
            if submit_and_wait_retry(self.ring, 1).is_err() {
                *self.poisoned = true;
                break;
            }
            let reaped = self.ring.completion().count();
            self.in_flight = self.in_flight.saturating_sub(reaped);
        }
    }
}

impl LocalBlobReader {
    fn new(store: Arc<LocalBlobStore>) -> Result<Self> {
        let scratch = Poly::<[u8], AlignedAllocator>::broadcast(0u8, 0, AlignedAllocator::A4096)
            .map_err(|e| GraphIvfError::invalid(format!("aligned allocation failed: {e:?}")))?;

        #[cfg(target_os = "linux")]
        let (ring, files_registered) = {
            use std::os::fd::AsRawFd;
            let ring = build_ring()?;
            let registered = if !store.files.is_empty() {
                let raw_fds: Vec<i32> = store.files.iter().map(AsRawFd::as_raw_fd).collect();
                ring.submitter().register_files(&raw_fds).is_ok()
            } else {
                false
            };
            (ring, registered)
        };

        let mut reader = Self {
            #[cfg(target_os = "linux")]
            ring,
            #[cfg(target_os = "linux")]
            files_registered,
            #[cfg(target_os = "linux")]
            buf_registered: false,
            #[cfg(target_os = "linux")]
            poisoned: false,
            scratch: ManuallyDrop::new(scratch),
            buf_offsets: Vec::new(),
            #[cfg(target_os = "linux")]
            ready: Vec::with_capacity(QUEUE_DEPTH),
            #[cfg(target_os = "linux")]
            retry_queue: Vec::new(),
            store,
            _not_send: PhantomData,
        };
        // Pre-allocate and pin the initial 4 MiB DMA buffer outside timed
        // queries so even the first query avoids buffer setup when <= 4 MiB.
        reader.ensure_scratch(MIN_SCRATCH_BYTES)?;
        Ok(reader)
    }

    /// Ensure `self.scratch` holds at least `needed` bytes (4096-aligned) and
    /// register it with `io_uring` as fixed buffer `0` when within kernel limits.
    fn ensure_scratch(&mut self, needed: usize) -> Result<()> {
        if self.scratch.len() >= needed {
            return Ok(());
        }

        #[cfg(target_os = "linux")]
        if self.buf_registered {
            self.ring.submitter().unregister_buffers()?;
            self.buf_registered = false;
        }

        let align = ALIGN as usize;
        let grown = needed
            .next_power_of_two()
            .max(MIN_SCRATCH_BYTES)
            .div_ceil(align)
            * align;

        let new_buf =
            Poly::<[u8], AlignedAllocator>::broadcast(0u8, grown, AlignedAllocator::A4096)
                .map_err(|e| GraphIvfError::invalid(format!("aligned allocation failed: {e:?}")))?;
        let old = std::mem::replace(&mut *self.scratch, new_buf);
        drop(old);

        #[cfg(target_os = "linux")]
        if grown <= MAX_REGISTERED_BUF_BYTES {
            let iov = libc::iovec {
                iov_base: self.scratch.as_mut_ptr().cast(),
                iov_len: grown,
            };
            // SAFETY: No I/O is in flight; `self.scratch` stays pinned at this
            // address until explicitly unregistered in `ensure_scratch` or `Drop`,
            // and `ring` is dropped before `scratch`.
            if unsafe { self.ring.submitter().register_buffers(&[iov]) }.is_ok() {
                self.buf_registered = true;
            }
        }

        Ok(())
    }

    /// Execute all `planned_reads` via a sliding-window direct I/O pipeline and
    /// invoke `on_complete(read_idx, bytes)` as each read completes, overlapping
    /// CPU work with remaining disk I/Os on the same thread.
    pub(crate) fn read_streaming<F>(
        &mut self,
        planned_reads: &[PlannedRead],
        mut on_complete: F,
    ) -> Result<StreamingIoStats>
    where
        F: FnMut(usize, &[u8]),
    {
        #[cfg(target_os = "linux")]
        if self.poisoned {
            return Err(GraphIvfError::Poisoned(
                "io_uring reader poisoned after unrecoverable in-flight error".into(),
            ));
        }

        if planned_reads.is_empty() {
            return Ok(StreamingIoStats::default());
        }

        let align = ALIGN as usize;
        let alloc_start = Instant::now();
        self.buf_offsets.clear();
        self.buf_offsets.reserve(planned_reads.len());
        let mut total_bytes = 0usize;
        for req in planned_reads {
            if (req.blob_id as usize) >= self.store.files.len() {
                return Err(GraphIvfError::invalid(format!(
                    "blob id {} out of range ({} blobs open)",
                    req.blob_id,
                    self.store.files.len()
                )));
            }
            if req.aligned_start % ALIGN != 0 || req.aligned_len % align != 0 {
                return Err(GraphIvfError::invalid(format!(
                    "unaligned planned read: offset={}, len={} (require {ALIGN}-byte alignment)",
                    req.aligned_start, req.aligned_len
                )));
            }
            self.buf_offsets.push(total_bytes);
            total_bytes = total_bytes
                .checked_add(req.aligned_len)
                .ok_or_else(|| GraphIvfError::invalid("total planned read bytes overflow usize"))?;
        }
        if total_bytes == 0 {
            return Ok(StreamingIoStats::default());
        }
        self.ensure_scratch(total_bytes)?;
        let alloc_buf = alloc_start.elapsed();

        let mut stats = self.read_streaming_impl(planned_reads, &mut on_complete)?;
        stats.alloc_buf = alloc_buf;
        Ok(stats)
    }

    #[cfg(target_os = "linux")]
    fn read_streaming_impl<F>(
        &mut self,
        planned_reads: &[PlannedRead],
        on_complete: &mut F,
    ) -> Result<StreamingIoStats>
    where
        F: FnMut(usize, &[u8]),
    {
        use std::os::fd::AsRawFd;

        let total = planned_reads.len();
        let scratch_len = self.scratch.len();
        let base_ptr = self.scratch.as_mut_ptr();
        let files_registered = self.files_registered;
        let buf_registered = self.buf_registered;
        let files = &self.store.files;
        let buf_offsets = &self.buf_offsets;
        let ready = &mut self.ready;
        let retry_queue = &mut self.retry_queue;
        retry_queue.clear();

        let mut stats = StreamingIoStats::default();
        let mut next_submit = 0usize;
        let mut first_err: Option<GraphIvfError> = None;

        let push_sqe = |ring: &mut io_uring::IoUring, idx: usize| -> Result<()> {
            let req = &planned_reads[idx];
            let len = u32::try_from(req.aligned_len).map_err(|_| {
                GraphIvfError::invalid(format!("read length {} exceeds u32::MAX", req.aligned_len))
            })?;
            let end = buf_offsets[idx]
                .checked_add(req.aligned_len)
                .ok_or_else(|| GraphIvfError::invalid("scratch buffer offset overflow"))?;
            if end > scratch_len {
                return Err(GraphIvfError::invalid(
                    "planned read exceeds scratch buffer allocation",
                ));
            }
            // SAFETY: Checked above that `buf_offsets[idx] + req.aligned_len <= scratch_len`,
            // and all planned reads own strictly disjoint sub-ranges of `scratch`.
            let dst_ptr = unsafe { base_ptr.add(buf_offsets[idx]) };

            let sqe = match (files_registered, buf_registered) {
                (true, true) => io_uring::opcode::ReadFixed::new(
                    io_uring::types::Fixed(req.blob_id),
                    dst_ptr,
                    len,
                    0,
                )
                .offset(req.aligned_start)
                .build()
                .user_data(idx as u64),
                (false, true) => {
                    let fd = files[req.blob_id as usize].as_raw_fd();
                    io_uring::opcode::ReadFixed::new(io_uring::types::Fd(fd), dst_ptr, len, 0)
                        .offset(req.aligned_start)
                        .build()
                        .user_data(idx as u64)
                }
                (true, false) => {
                    io_uring::opcode::Read::new(io_uring::types::Fixed(req.blob_id), dst_ptr, len)
                        .offset(req.aligned_start)
                        .build()
                        .user_data(idx as u64)
                }
                (false, false) => {
                    let fd = files[req.blob_id as usize].as_raw_fd();
                    io_uring::opcode::Read::new(io_uring::types::Fd(fd), dst_ptr, len)
                        .offset(req.aligned_start)
                        .build()
                        .user_data(idx as u64)
                }
            };

            // SAFETY: `in_flight < QUEUE_DEPTH == SQ capacity`, `dst_ptr..dst_ptr+len`
            // is disjoint from every other in-flight read and remains valid until
            // its CQE is reaped (guaranteed even on unwind by `InFlightGuard`), and
            // the fd is owned by `self.store`.
            unsafe {
                ring.submission().push(&sqe).map_err(|e| {
                    GraphIvfError::invalid(format!("io_uring submission queue full: {e}"))
                })?;
            }
            Ok(())
        };

        let mut guard = InFlightGuard {
            ring: &mut self.ring,
            poisoned: &mut self.poisoned,
            in_flight: 0,
        };

        let io_wall_start = Instant::now();
        let mut t = io_wall_start;
        let mut last_cqe_time = io_wall_start;

        // Prime the sliding window up to QUEUE_DEPTH.
        while next_submit < total && guard.in_flight < QUEUE_DEPTH {
            if let Err(err) = push_sqe(guard.ring, next_submit) {
                first_err = Some(err);
                break;
            }
            next_submit += 1;
            guard.in_flight += 1;
        }
        let now = Instant::now();
        stats.io_submit += now.saturating_duration_since(t);
        t = now;

        while guard.in_flight > 0 || (first_err.is_none() && !retry_queue.is_empty()) {
            // Submit any newly pushed SQEs and wait for at least 1 completion
            // (retrying EINTR so signals never abort in-flight DMA).
            if guard.in_flight > 0 {
                submit_and_wait_retry(guard.ring, 1)?;
                let after_wait = Instant::now();
                stats.io_wait += after_wait.saturating_duration_since(t);
                stats.io_batches += 1;

                // Harvest every ready CQE into `ready` before refilling or scoring.
                ready.clear();
                for cqe in guard.ring.completion() {
                    ready.push((cqe.user_data() as usize, cqe.result()));
                }
                guard.in_flight = guard.in_flight.saturating_sub(ready.len());
                let after_complete = Instant::now();
                last_cqe_time = after_complete;
                stats.io_complete += after_complete.saturating_duration_since(after_wait);
                t = after_complete;
            } else {
                ready.clear();
            }

            // Refill the NVMe queue BEFORE CPU scoring. Only issue an eager
            // `submit()` syscall when enough SQEs accumulated or queue depth
            // dropped below half; otherwise the next `submit_and_wait(1)` submits
            // them in one combined syscall.
            if first_err.is_none() && (next_submit < total || !retry_queue.is_empty()) {
                let mut pushed = 0usize;
                while let Some(idx) = retry_queue.pop() {
                    if guard.in_flight >= QUEUE_DEPTH {
                        retry_queue.push(idx);
                        break;
                    }
                    if let Err(err) = push_sqe(guard.ring, idx) {
                        first_err = Some(err);
                        break;
                    }
                    guard.in_flight += 1;
                    pushed += 1;
                }
                while first_err.is_none() && next_submit < total && guard.in_flight < QUEUE_DEPTH {
                    if let Err(err) = push_sqe(guard.ring, next_submit) {
                        first_err = Some(err);
                        break;
                    }
                    next_submit += 1;
                    guard.in_flight += 1;
                    pushed += 1;
                }
                if pushed >= EAGER_SUBMIT_MIN_PUSHED
                    || (pushed > 0 && guard.in_flight < QUEUE_DEPTH / 2)
                {
                    submit_retry(guard.ring)?;
                }
                let after_refill = Instant::now();
                stats.io_submit += after_refill.saturating_duration_since(t);
                t = after_refill;
            }

            // Validate completions and score completed reads on CPU while the
            // remaining reads are in flight on the SSD.
            for &(idx, res) in ready.iter() {
                let req = &planned_reads[idx];
                if res == -libc::EINTR {
                    if first_err.is_none() {
                        retry_queue.push(idx);
                    }
                    continue;
                }
                if res < 0 {
                    if first_err.is_none() {
                        first_err = Some(std::io::Error::from_raw_os_error(-res).into());
                    }
                    continue;
                }
                let got = res as usize;
                if got < req.min_bytes {
                    if first_err.is_none() {
                        first_err = Some(GraphIvfError::invalid(format!(
                            "short direct read on blob {}: need at least {} bytes, got {got}",
                            req.blob_id, req.min_bytes
                        )));
                    }
                    continue;
                }
                stats.bytes_read += got as u64;
                if first_err.is_none() {
                    // SAFETY: The kernel has completed writing `got` bytes
                    // (`got <= req.aligned_len`) into this disjoint slice
                    // (CQE reaped above) and no other read aliases it.
                    let slice = unsafe {
                        std::slice::from_raw_parts(
                            base_ptr.add(buf_offsets[idx]),
                            got.min(req.aligned_len),
                        )
                    };
                    on_complete(idx, slice);
                }
            }
            let after_score = Instant::now();
            stats.score += after_score.saturating_duration_since(t);
            t = after_score;
        }

        stats.io_wall = last_cqe_time.saturating_duration_since(io_wall_start);
        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(stats)
    }

    #[cfg(not(target_os = "linux"))]
    fn read_streaming_impl<F>(
        &mut self,
        planned_reads: &[PlannedRead],
        on_complete: &mut F,
    ) -> Result<StreamingIoStats>
    where
        F: FnMut(usize, &[u8]),
    {
        let mut stats = StreamingIoStats::default();
        let io_wall_start = Instant::now();
        let mut last_io_end = io_wall_start;
        for (idx, req) in planned_reads.iter().enumerate() {
            let off = self.buf_offsets[idx];
            let buf = &mut self.scratch[off..off + req.aligned_len];
            let file = &self.store.files[req.blob_id as usize];

            let wait_start = Instant::now();
            let got = pread_at(file, req.aligned_start, buf, req.min_bytes)?;
            let after_read = Instant::now();
            last_io_end = after_read;
            stats.io_wait += after_read.saturating_duration_since(wait_start);
            stats.io_batches += 1;
            stats.bytes_read += got as u64;

            on_complete(idx, &buf[..got]);
            stats.score += after_read.elapsed();
        }
        stats.io_wall = last_io_end.saturating_duration_since(io_wall_start);
        Ok(stats)
    }
}

#[cfg(all(unix, not(target_os = "linux")))]
fn pread_at(file: &File, offset: u64, buf: &mut [u8], min_bytes: usize) -> Result<usize> {
    use std::os::unix::fs::FileExt;
    let mut done = 0usize;
    while done < buf.len() {
        match file.read_at(&mut buf[done..], offset + done as u64) {
            Ok(0) => break,
            Ok(n) => done += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e.into()),
        }
    }
    if done < min_bytes {
        return Err(GraphIvfError::invalid(format!(
            "short read: need at least {min_bytes} bytes, got {done}"
        )));
    }
    Ok(done)
}

#[cfg(windows)]
fn pread_at(file: &File, offset: u64, buf: &mut [u8], min_bytes: usize) -> Result<usize> {
    use std::os::windows::fs::FileExt;
    let mut done = 0usize;
    while done < buf.len() {
        let n = file.seek_read(&mut buf[done..], offset + done as u64)?;
        if n == 0 {
            break;
        }
        done += n;
    }
    if done < min_bytes {
        return Err(GraphIvfError::invalid(format!(
            "short read: need at least {min_bytes} bytes, got {done}"
        )));
    }
    Ok(done)
}
