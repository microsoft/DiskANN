/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use diskann::ANNResult;
use diskann_utils::views::rowmajor::Matrix;

use crate::model;

pub fn train_pq(
    data: diskann_utils::views::rowmajor::Ref<f32>,
    num_pq_chunks: usize,
    rng: &mut dyn rand::RngCore,
    pool: crate::utils::RayonThreadPoolRef<'_>,
) -> ANNResult<model::pq::FixedChunkPQTable> {
    let dim = data.ncols();
    let pivot_args = model::GeneratePivotArguments::new(
        data.nrows(),
        data.ncols(),
        model::pq::NUM_PQ_CENTROIDS,
        num_pq_chunks,
        5,
    )?;
    let mut offsets = vec![0; num_pq_chunks + 1];
    let mut full_pivot_data = vec![0.0; model::pq::NUM_PQ_CENTROIDS * dim];

    model::pq::generate_pq_pivots_from_membuf(
        &pivot_args,
        data.as_slice(),
        &mut offsets,
        &mut full_pivot_data,
        rng,
        &mut (false),
        pool,
    )?;

    model::pq::FixedChunkPQTable::new(dim, full_pivot_data.into(), offsets.into())
}
