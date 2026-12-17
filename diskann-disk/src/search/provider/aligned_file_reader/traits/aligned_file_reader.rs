/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use diskann::ANNResult;

use crate::search::provider::aligned_file_reader::{AlignedRead, aligned_read::Alignment};

pub trait AlignedFileReader: Send + Sync {
    /// Alignment requirement applied to every `AlignedRead<u8, Self::Alignment>`
    /// passed to [`Self::read`]. All three constraints — buffer pointer,
    /// buffer length, and disk offset — are checked against this value at
    /// `AlignedRead::new` time.
    ///
    /// Direct-I/O readers (O_DIRECT, `FILE_FLAG_NO_BUFFERING`) set this to the
    /// device sector size (typically 512 bytes); buffered readers use `A1`.
    /// The caller is responsible for generating offsets and buffers that
    /// satisfy this alignment — `DiskSectorGraph`, for example, requires its
    /// `block_size` to be a multiple of `Self::Alignment::VALUE`.
    type Alignment: Alignment;

    /// Read the data from the file by sending concurrent io requests in batches.
    fn read(&mut self, read_requests: &mut [AlignedRead<u8, Self::Alignment>]) -> ANNResult<()>;

    /// Enqueue a single asynchronous read into `slot_id` without waiting for completion.
    ///
    /// Call [`Self::flush_submissions`] after queuing one or more reads to ensure the kernel
    /// starts executing them, then call [`Self::wait_any`] to reap completions one at a time.
    ///
    /// # Safety
    ///
    /// * `buf` must be valid for writes of `len` bytes and aligned to `Self::Alignment::VALUE`.
    /// * `offset` and `len` must be multiples of `Self::Alignment::VALUE`.
    /// * The memory region `[buf, buf + len)` must remain live, unmoved, and unaliased until
    ///   [`Self::wait_any`] returns `slot_id`.
    /// * `slot_id` must not already be in flight and must be less than the reader's concurrency
    ///   capacity (`MAX_IO_CONCURRENCY`).
    unsafe fn submit_read(
        &mut self,
        slot_id: usize,
        offset: u64,
        buf: *mut u8,
        len: usize,
    ) -> ANNResult<()>;

    /// Flush any queued reads submitted via [`Self::submit_read`] to the underlying OS queue.
    ///
    /// Readers whose `submit_read` already submits immediately (such as Windows `ReadFile`)
    /// may leave this as a no-op.
    fn flush_submissions(&mut self) -> ANNResult<()> {
        Ok(())
    }

    /// Block until at least one in-flight read submitted via [`Self::submit_read`] completes,
    /// returning its `slot_id`.
    fn wait_any(&mut self) -> ANNResult<usize>;
}
