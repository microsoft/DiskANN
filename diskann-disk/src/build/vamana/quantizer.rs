/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Disk index quantizer implementation.

use std::num::NonZeroUsize;

use diskann::{ANNError, ANNResult, utils::VectorRepr};
use diskann_inmem::repr::quantized;
use diskann_providers::storage::{StorageReadProvider, StorageWriteProvider};
use diskann_providers::{
    model::{MAX_PQ_TRAINING_SET_SIZE, pq::train_pq},
    storage::{PQStorage, SQStorage},
    utils::{
        BridgeErr, PQPathNames, create_rnd_from_optional_seed, create_thread_pool, gen_random_slice,
    },
};
use diskann_quantization::{
    algorithms::transforms::{TargetDim, TransformKind},
    alloc::GlobalAllocator,
    scalar::train::ScalarQuantizationParameters,
    spherical::{PreScale, SphericalQuantizer, SupportedMetric, iface},
};
use diskann_utils::views::rowmajor;
use tracing::info;

use crate::{
    build::{BuildConfig, Quantization, SphericalBits},
    error::{ErrorKind, diskann_error},
};

pub(in crate::build) enum TrainedQuantizer {
    Product {
        quantizer: quantized::product::Product,
        cache_capacity: Option<NonZeroUsize>,
    },
    Scalar1Bit(quantized::scalar::Scalar<1>),
    Spherical1Bit(quantized::spherical::Spherical<iface::Impl<1>>),
}

impl TrainedQuantizer {
    pub(super) fn for_graph(&self) -> quantized::Backend {
        match self {
            // Share the trained tables, but give each graph its own distance table cache.
            Self::Product {
                quantizer,
                cache_capacity,
            } => quantized::Backend::new(quantizer.share(*cache_capacity)),
            Self::Scalar1Bit(q) => quantized::Backend::new(q.clone()),
            Self::Spherical1Bit(q) => quantized::Backend::new(q.clone()),
        }
    }

    /// Train and persist PQ/SQ quantizers once for all shards.
    pub(in crate::build) fn train<T, StorageProvider>(
        quantization: Quantization,
        config: &BuildConfig,
        num_points: usize,
        data_path: &str,
        index_path_prefix: &str,
        storage_provider: &StorageProvider,
    ) -> ANNResult<Self>
    where
        T: VectorRepr,
        StorageProvider: StorageReadProvider + StorageWriteProvider,
    {
        let p_val = MAX_PQ_TRAINING_SET_SIZE / (num_points as f64);
        let sample = || -> ANNResult<_> {
            let mut rnd = create_rnd_from_optional_seed(config.seed);
            let (data, nrows, ncols) =
                gen_random_slice::<T, _>(data_path, p_val, storage_provider, &mut rnd)?;
            Ok((data, nrows, ncols, rnd))
        };

        match quantization {
            Quantization::PQ { num_chunks } => {
                let (train_data, train_size, train_dim, mut rnd) = sample()?;
                let train_data = rowmajor::Ref::try_from_data(&train_data, train_size, train_dim)
                    .bridge_err()?;
                let table = train_pq(
                    train_data,
                    num_chunks.get(),
                    &mut rnd,
                    create_thread_pool(config.num_threads)?.as_ref(),
                )?;
                // The compressed data path and pivots path are derived from the index prefix.
                // are different than the ones used in quant vector generation.
                let pq_paths = PQPathNames::new(index_path_prefix);
                let pq_build_storage =
                    PQStorage::new(&pq_paths.pivots, &pq_paths.compressed_data, None);
                pq_build_storage.write_pivot_data(
                    table.get_pq_table(),
                    None,
                    table.get_chunk_offsets(),
                    table.get_num_centers(),
                    table.get_dim(),
                    storage_provider,
                )?;

                let quantizer = quantized::product::Product::new(
                    table.into_table(),
                    config.metric.into(),
                    None,
                )?;

                Ok(Self::Product {
                    quantizer,
                    cache_capacity: NonZeroUsize::new(config.num_threads),
                })
            }
            Quantization::SQ {
                nbits,
                standard_deviation,
            } => {
                if nbits != 1 {
                    return Err(diskann_error!(
                        ErrorKind::IndexConfigError("quantization"),
                        "SQ quantization is only supported for 1 bit",
                    ));
                }
                let (train_data, train_size, train_dim, _) = sample()?;
                let train_data = rowmajor::Ref::try_from_data(&train_data, train_size, train_dim)
                    .bridge_err()?;
                let quantizer_params = if let Some(std_dev) = standard_deviation {
                    ScalarQuantizationParameters::new(std_dev)
                } else {
                    ScalarQuantizationParameters::default()
                };
                let quantizer = quantizer_params.train(train_data);

                info!("Now quantizer is trained and saving to file");
                let sq_storage = SQStorage::new(index_path_prefix);
                sq_storage.save_quantizer(&quantizer, storage_provider)?;

                Ok(Self::Scalar1Bit(quantized::scalar::Scalar::<1>::new(
                    quantizer,
                    config.metric.try_into()?,
                )))
            }
            Quantization::Spherical(SphericalBits::One) => {
                let metric: SupportedMetric = config.metric.try_into().map_err(ANNError::new)?;
                let (train_data, train_size, train_dim, mut rnd) = sample()?;
                let train_data = rowmajor::Ref::try_from_data(&train_data, train_size, train_dim)
                    .bridge_err()?;
                let quantizer = SphericalQuantizer::train(
                    train_data,
                    TransformKind::DoubleHadamard {
                        target_dim: TargetDim::Natural,
                    },
                    metric,
                    PreScale::ReciprocalMeanNorm,
                    &mut rnd,
                    GlobalAllocator,
                )
                .map_err(|err| ANNError::new(err).context("Failed to train spherical quantizer"))?;

                let quantizer = quantized::spherical::Spherical::new(
                    quantizer.as_quantizer_impl::<1>().map_err(ANNError::new)?,
                );

                Ok(Self::Spherical1Bit(quantizer))
            }
        }
    }
}
