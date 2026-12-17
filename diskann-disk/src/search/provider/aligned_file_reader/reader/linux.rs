/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */
use std::{
    fs::OpenOptions,
    os::{fd::AsRawFd, unix::fs::OpenOptionsExt},
};

use diskann::{ANNError, ANNResult};
use io_uring::IoUring;
use libc;

use crate::{
    error::{ErrorKind, diskann_error},
    search::provider::aligned_file_reader::{
        A512, AlignedRead, platform::IOContext, traits::AlignedFileReader,
    },
};

pub const MAX_IO_CONCURRENCY: usize = 128;

pub struct LinuxAlignedFileReader {
    io_context: IOContext,
}

/// AlignedFileReader for Linux.  When you modify this class run the benchmarks to make sure
/// we don't regress on runtime.
///
/// # Run this before making code your change
/// cargo bench --bench bench_main -p diskann -- --save-baseline prior_to_change
///
/// # Run this after making your code change to generate comparison metrics
/// cargo bench --bench bench_main -p diskann -- --baseline prior_to_change
impl LinuxAlignedFileReader {
    pub fn new(fname: &str) -> ANNResult<Self> {
        // Open file as read-only
        // Apply the `O_DIRECT` flag to bypass the kernel page cache.
        // See: https://man7.org/linux/man-pages/man2/open.2.html
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECT)
            .open(fname)?;

        let ring = IoUring::new(MAX_IO_CONCURRENCY as u32)?;
        let fd = file.as_raw_fd();
        ring.submitter().register_files(std::slice::from_ref(&fd))?;
        let io_context = IOContext::new(file, ring);

        Ok(LinuxAlignedFileReader { io_context })
    }

    fn submit_aligned_read(
        aligned_read: &mut AlignedRead<u8, A512>,
        ring: &mut IoUring,
        identifier: u64,
    ) -> Result<(), ANNError> {
        let buf = aligned_read.aligned_buf_mut();
        // SAFETY: `AlignedRead` guarantees alignment and the caller keeps `buf` live until
        // the corresponding CQE is reaped in `read`.
        unsafe {
            Self::push_read_sqe(
                ring,
                identifier,
                aligned_read.offset(),
                buf.as_mut_ptr(),
                buf.len(),
            )
        }
    }

    unsafe fn push_read_sqe(
        ring: &mut IoUring,
        identifier: u64,
        offset: u64,
        buf: *mut u8,
        len: usize,
    ) -> Result<(), ANNError> {
        let len_u32 = u32::try_from(len).map_err(|_| {
            diskann_error!(ErrorKind::IndexError, "read length {len} exceeds u32::MAX")
        })?;
        let read = io_uring::opcode::Read::new(
            // 0 represents the file descriptor that was registered with the ring via `register_files()` method.
            io_uring::types::Fixed(0),
            buf,
            len_u32,
        )
        .offset(offset)
        .build()
        .user_data(identifier);

        // SAFETY: Caller guarantees `[buf, buf + len)` stays live and unaliased until the CQE
        // with `user_data == identifier` is reaped, and `ring` has SQE capacity.
        unsafe {
            ring.submission()
                .push(&read)
                .map_err(|e| diskann_error!(ErrorKind::IndexError, e))?
        };
        Ok(())
    }
}

impl AlignedFileReader for LinuxAlignedFileReader {
    /// O_DIRECT requires the buffer pointer to be aligned to the device sector
    /// size in memory (512 bytes on typical Linux block devices).
    type Alignment = A512;

    // Read the data from the file by sending concurrent io requests in batches.
    fn read(&mut self, read_requests: &mut [AlignedRead<u8, A512>]) -> ANNResult<()> {
        let n_requests = read_requests.len();
        let n_batches = n_requests.div_ceil(MAX_IO_CONCURRENCY);

        let ring = &mut self.io_context.ring;

        for batch_idx in 0..n_batches {
            // batch_size is the number of requests to submit, not the size of the request.
            let batch_start = MAX_IO_CONCURRENCY * batch_idx;
            let batch_size = std::cmp::min(n_requests - batch_start, MAX_IO_CONCURRENCY);

            for j in 0..batch_size {
                let read_id = j + batch_start;
                let aligned_read = &mut read_requests[read_id];
                Self::submit_aligned_read(aligned_read, ring, read_id as u64)?;
            }

            // Wait for the batch to complete.
            ring.submit_and_wait(batch_size)?;

            // N.B.: Flushing the completion queue appears to be important for proper
            // operation.
            // Flush the completion queue.
            for cqe in ring.completion() {
                if cqe.result() < 0 {
                    return Err(std::io::Error::from_raw_os_error(-cqe.result()).into());
                }
            }
        }

        Ok(())
    }

    unsafe fn submit_read(
        &mut self,
        slot_id: usize,
        offset: u64,
        buf: *mut u8,
        len: usize,
    ) -> ANNResult<()> {
        if slot_id >= MAX_IO_CONCURRENCY {
            return Err(diskann_error!(
                ErrorKind::IndexError,
                "slot_id {slot_id} exceeds MAX_IO_CONCURRENCY ({MAX_IO_CONCURRENCY})"
            ));
        }
        // SAFETY: Upheld by the `AlignedFileReader::submit_read` trait contract.
        unsafe { Self::push_read_sqe(&mut self.io_context.ring, slot_id as u64, offset, buf, len) }
    }

    fn flush_submissions(&mut self) -> ANNResult<()> {
        let ring = &mut self.io_context.ring;
        if !ring.submission().is_empty() {
            ring.submit()?;
        }
        Ok(())
    }

    fn wait_any(&mut self) -> ANNResult<usize> {
        let ring = &mut self.io_context.ring;
        // Fast path: reap an already-completed CQE without an extra syscall, while still
        // submitting any pending SQEs so the drive stays saturated.
        if !ring.submission().is_empty() {
            ring.submit()?;
        }
        let cqe = if let Some(cqe) = ring.completion().next() {
            cqe
        } else {
            ring.submit_and_wait(1)?;
            ring.completion().next().ok_or_else(|| {
                diskann_error!(
                    ErrorKind::IndexError,
                    "io_uring submit_and_wait(1) returned without a CQE"
                )
            })?
        };
        if cqe.result() < 0 {
            return Err(std::io::Error::from_raw_os_error(-cqe.result()).into());
        }
        Ok(cqe.user_data() as usize)
    }
}

#[cfg(test)]
mod tests {
    use std::{
        cmp::max,
        fs::File,
        io::{BufReader, Read, Seek, SeekFrom},
    };

    use bincode::deserialize_from;
    use serde::{Deserialize, Serialize};

    use super::*;
    use diskann_quantization::alloc::{AlignedAllocator, Poly};
    pub const TEST_INDEX_PATH: &str = "../test_data/disk_index_misc/disk_index_siftsmall_learn_256pts_R4_L50_A1.2_aligned_reader_test.index";
    pub const TRUTH_NODE_DATA_PATH: &str =
        "../test_data/disk_index_misc/disk_index_node_data_aligned_reader_truth.bin";
    const DEFAULT_DISK_SECTOR_LEN: usize = 4096;

    #[derive(Debug, Serialize, Deserialize)]
    struct NodeData {
        num_neighbors: u32,
        coordinates: Vec<f32>,
        neighbors: Vec<u32>,
    }

    impl PartialEq for NodeData {
        fn eq(&self, other: &Self) -> bool {
            self.num_neighbors == other.num_neighbors
                && self.coordinates == other.coordinates
                && self.neighbors == other.neighbors
        }
    }

    #[test]
    fn test_new_aligned_file_reader() {
        // Replace "test_file_path" with actual file path
        let result = LinuxAlignedFileReader::new(TEST_INDEX_PATH);
        assert!(result.is_ok());
    }

    #[test]
    fn test_read() {
        let mut reader = LinuxAlignedFileReader::new(TEST_INDEX_PATH).unwrap();

        let read_length = 512; // adjust according to your logic
        let num_read = 10;
        let mut aligned_mem =
            Poly::broadcast(0u8, read_length * num_read, AlignedAllocator::A512).unwrap();

        // create and add AlignedReads to the vector
        let mut mem_slices: Vec<&mut [u8]> = aligned_mem.chunks_mut(read_length).collect();

        let mut aligned_reads: Vec<AlignedRead<'_, u8, A512>> = mem_slices
            .iter_mut()
            .enumerate()
            .map(|(i, slice)| {
                let offset = (i * read_length) as u64;
                AlignedRead::new(offset, slice).unwrap()
            })
            .collect();

        let result = reader.read(&mut aligned_reads);
        assert!(result.is_ok());

        // Assert that the actual data is correct.
        let mut file = File::open(TEST_INDEX_PATH).unwrap();
        for current_read in aligned_reads {
            let mut expected = vec![0; current_read.aligned_buf().len()];
            file.seek(SeekFrom::Start(current_read.offset())).unwrap();
            file.read_exact(&mut expected).unwrap();

            assert_eq!(
                expected,
                current_read.aligned_buf(),
                "aligned_buf did not contain the expected data"
            );
        }
    }

    /// BUG: io-uring submit_and_wait waits for a cumulative number of items to be completed, not
    /// just the current batch.  This causes the LinuxAlignedFileReader.read method to return
    /// before the final batches have been completely read.  The purpose of this test is to
    /// force many batches to be queued for read and ensure that all are read when the
    /// LinuxAlignedFileReader.read method returns.
    #[test]
    fn many_batches_all_should_have_data() {
        let mut reader = LinuxAlignedFileReader::new(TEST_INDEX_PATH).unwrap();

        let read_length = 512;
        let num_read = MAX_IO_CONCURRENCY * 100; // The LinuxAlignedFileReader batches reads according to MAX_IO_CONCURRENCY.  Make sure we have many batches to handle.
        let mut aligned_mem =
            Poly::broadcast(0u8, read_length * num_read, AlignedAllocator::A512).unwrap();

        // create and add AlignedReads to the vector
        let mut mem_slices: Vec<&mut [u8]> = aligned_mem.chunks_mut(read_length).collect();

        // Read the same data from disk over and over again.  We guarantee that it is not all zeros.
        let mut aligned_reads: Vec<AlignedRead<'_, u8, A512>> = mem_slices
            .iter_mut()
            .map(|slice| AlignedRead::new(0, slice).unwrap())
            .collect();

        let result = reader.read(&mut aligned_reads);

        // Make sure read completed successfully
        assert!(result.is_ok());

        // If we find any AlignedRead objects that are empty then the reader never read them
        // from disk.
        assert!(
            !aligned_reads.iter().any(aligned_read_buffer_is_empty),
            "Found uninitialized data that should have been read from disk"
        );
    }

    /// Return True if the AlignedRead value is empty or False if the AlignedRead value is not empty.
    fn aligned_read_buffer_is_empty(read: &AlignedRead<'_, u8, A512>) -> bool {
        let max_value = read.aligned_buf().iter().fold(0, |acc, &x| max(acc, x));

        // If max_value is zero then this aligned read was not completed.  Data was not
        // read from disk because all values in memory are zero.
        max_value == 0
    }

    #[test]
    fn test_read_disk_index_by_sector() {
        let mut reader = LinuxAlignedFileReader::new(TEST_INDEX_PATH).unwrap();

        let read_length = 512; // adjust according to your logic
        let num_sector = 10;
        let mut aligned_mem =
            Poly::broadcast(0u8, read_length * num_sector, AlignedAllocator::A512).unwrap();

        // Each slice will be used as the buffer for a read request of a sector.
        let mut mem_slices: Vec<&mut [u8]> = aligned_mem.chunks_mut(read_length).collect();

        let mut aligned_reads: Vec<AlignedRead<'_, u8, A512>> = mem_slices
            .iter_mut()
            .enumerate()
            .map(|(sector_id, slice)| {
                let offset = (sector_id * read_length) as u64;
                AlignedRead::new(offset, slice).unwrap()
            })
            .collect();

        let result = reader.read(&mut aligned_reads);
        assert!(result.is_ok());

        aligned_reads.iter().for_each(|read| {
            assert_eq!(read.aligned_buf().len(), 512);
        });

        let disk_layout_meta = reconstruct_disk_meta(aligned_reads[0].aligned_buf_mut());
        assert!(disk_layout_meta.len() > 9);

        let dims = disk_layout_meta[1];
        let num_pts = disk_layout_meta[0];
        let node_len = disk_layout_meta[3];
        let max_num_nodes_per_sector = disk_layout_meta[4];

        assert!(node_len * max_num_nodes_per_sector < DEFAULT_DISK_SECTOR_LEN as u64);

        let num_nbrs_start = (dims as usize) * std::mem::size_of::<f32>();
        let nbrs_buf_start = num_nbrs_start + std::mem::size_of::<u32>();

        let mut node_data_array = Vec::with_capacity(max_num_nodes_per_sector as usize * 9);

        // Only validate the first 9 sectors with graph nodes.
        (1..9).for_each(|sector_id| {
            let sector_data = &mem_slices[sector_id];
            for node_data in sector_data.chunks_exact(node_len as usize) {
                // Extract coordinates data from the start of the node_data
                let coordinates_end = (dims as usize) * std::mem::size_of::<f32>();
                let coordinates = node_data[0..coordinates_end]
                    .chunks_exact(std::mem::size_of::<f32>())
                    .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
                    .collect();

                // Extract number of neighbors from the node_data
                let neighbors_num = u32::from_le_bytes(
                    node_data[num_nbrs_start..nbrs_buf_start]
                        .try_into()
                        .unwrap(),
                );

                let nbors_buf_end =
                    nbrs_buf_start + (neighbors_num as usize) * std::mem::size_of::<u32>();

                // Extract neighbors from the node data.
                let mut neighbors = Vec::new();
                for nbors_data in node_data[nbrs_buf_start..nbors_buf_end]
                    .chunks_exact(std::mem::size_of::<u32>())
                {
                    let nbors_id = u32::from_le_bytes(nbors_data.try_into().unwrap());
                    assert!(nbors_id < num_pts as u32);
                    neighbors.push(nbors_id);
                }

                // Create NodeData struct and push it to the node_data_array
                node_data_array.push(NodeData {
                    num_neighbors: neighbors_num,
                    coordinates,
                    neighbors,
                });
            }
        });

        // Compare that each node read from the disk index are expected.
        let node_data_truth_file = File::open(TRUTH_NODE_DATA_PATH).unwrap();
        let reader = BufReader::new(node_data_truth_file);

        let node_data_vec: Vec<NodeData> = deserialize_from(reader).unwrap();
        for (node_from_node_data_file, node_from_disk_index) in
            node_data_vec.iter().zip(node_data_array.iter())
        {
            // Verify that the NodeData from the file is equal to the NodeData in node_data_array
            assert_eq!(node_from_node_data_file, node_from_disk_index);
        }
    }

    #[test]
    fn test_read_fail_invalid_file() {
        let reader = LinuxAlignedFileReader::new("/invalid_path");
        assert!(reader.is_err());
    }

    #[test]
    fn test_read_no_requests() {
        let mut reader = LinuxAlignedFileReader::new(TEST_INDEX_PATH).unwrap();

        let result = reader.read(&mut []);
        assert!(result.is_ok());
    }

    #[test]
    fn test_pipelined_submit_and_wait_any() {
        let mut reader = LinuxAlignedFileReader::new(TEST_INDEX_PATH).unwrap();
        let read_length = DEFAULT_DISK_SECTOR_LEN;
        let num_slots = 6;
        let mut aligned_mem =
            Poly::broadcast(0u8, read_length * num_slots, AlignedAllocator::A512).unwrap();

        for slot in 0..num_slots {
            let offset = (slot * read_length) as u64;
            let buf_ptr = unsafe { aligned_mem.as_mut_ptr().add(slot * read_length) };
            // SAFETY: `aligned_mem` is 512-byte aligned, each slot is disjoint, and
            // `aligned_mem` stays live until all `num_slots` completions are reaped below.
            unsafe {
                reader
                    .submit_read(slot, offset, buf_ptr, read_length)
                    .unwrap();
            }
        }
        reader.flush_submissions().unwrap();

        let mut seen = vec![false; num_slots];
        for _ in 0..num_slots {
            let done_slot = reader.wait_any().unwrap();
            assert!(
                !seen[done_slot],
                "duplicate completion for slot {done_slot}"
            );
            seen[done_slot] = true;
        }
        assert!(seen.into_iter().all(|v| v));

        let mut file = File::open(TEST_INDEX_PATH).unwrap();
        for slot in 0..num_slots {
            let mut expected = vec![0u8; read_length];
            file.seek(SeekFrom::Start((slot * read_length) as u64))
                .unwrap();
            file.read_exact(&mut expected).unwrap();
            assert_eq!(
                expected.as_slice(),
                &aligned_mem[slot * read_length..(slot + 1) * read_length],
                "pipelined read mismatch at slot {slot}"
            );
        }
    }

    fn reconstruct_disk_meta(buffer: &[u8]) -> Vec<u64> {
        let size_of_u64 = std::mem::size_of::<u64>();

        let num_values = buffer.len() / size_of_u64;
        let mut disk_layout_meta = Vec::with_capacity(num_values);
        let meta_data = &buffer[8..];

        for chunk in meta_data.chunks_exact(size_of_u64) {
            let value = u64::from_le_bytes(chunk.try_into().unwrap());
            disk_layout_meta.push(value);
        }

        disk_layout_meta
    }
}
