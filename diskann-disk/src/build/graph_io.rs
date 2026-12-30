/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Shared medoid selection and intermediate graph serialization for disk builds.

use std::io::{Seek, Write};

use diskann::{ANNResult, utils::VectorRepr};
use diskann_providers::{
    storage::StorageReadProvider,
    utils::{MAX_MEDOID_SAMPLE_SIZE, create_rnd_from_optional_seed, find_medoid_with_sampling},
};

pub(super) fn start_point_from_medoid<T, P>(
    path: &str,
    random_seed: Option<u64>,
    reader: &P,
) -> ANNResult<(Vec<T>, u32)>
where
    T: VectorRepr,
    P: StorageReadProvider,
{
    let mut rng = create_rnd_from_optional_seed(random_seed);
    let (medoid, medoid_id) =
        find_medoid_with_sampling::<T, _>(path, reader, MAX_MEDOID_SAMPLE_SIZE, &mut rng)?;

    Ok((medoid, u32::try_from(medoid_id)?))
}

/// Write packed adjacency lists in the disk builder's intermediate graph format.
///
/// Preserves all rows, including empty lists, without validating graph completeness.
/// `start_point` is a dataset ID; no phantom-point rewriting is performed.
/// The writer must be positioned at the beginning of the output.
pub(super) fn write_graph<W, I, R>(rows: I, writer: W, start_point: u32) -> std::io::Result<u64>
where
    W: Write + Seek,
    I: IntoIterator<Item = std::io::Result<R>>,
    R: AsRef<[u32]>,
{
    let mut out = std::io::BufWriter::new(writer);
    let mut index_size = 24u64;
    let mut max_degree = 0u32;

    out.write_all(&index_size.to_le_bytes())?;
    out.write_all(&max_degree.to_le_bytes())?;
    out.write_all(&start_point.to_le_bytes())?;
    out.write_all(&0u64.to_le_bytes())?;

    for row in rows {
        let row = row?;
        let neighbors = row.as_ref();
        let degree = u32::try_from(neighbors.len())
            .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidData, error))?;
        out.write_all(&degree.to_le_bytes())?;
        for neighbor in neighbors {
            out.write_all(&neighbor.to_le_bytes())?;
        }

        max_degree = max_degree.max(degree);
        index_size += (1 + u64::from(degree)) * size_of::<u32>() as u64;
    }

    out.seek(std::io::SeekFrom::Start(0))?;
    out.write_all(&index_size.to_le_bytes())?;
    out.write_all(&max_degree.to_le_bytes())?;
    out.flush()?;
    Ok(index_size)
}
