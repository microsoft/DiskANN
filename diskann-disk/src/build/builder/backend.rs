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
    common::MinMaxElement,
    model::{MAX_PQ_TRAINING_SET_SIZE, pq::train_pq},
    storage::{PQStorage, SQStorage},
    utils::{BridgeErr, PQPathNames, create_thread_pool, gen_random_slice},
};
use diskann_quantization::{
    algorithms::transforms::{TargetDim, TransformKind},
    alloc::GlobalAllocator,
    scalar::train::ScalarQuantizationParameters,
    spherical::{PreScale, SphericalQuantizer, SupportedMetric, iface},
};
use diskann_utils::views::rowmajor;
use diskann_vector::distance::Metric;
use tracing::info;

use crate::{
    QuantizationType, SphericalBits,
    build::builder::inmem_builder::{GraphInput, InmemRunner},
    build::configuration::CommonBuildConfig,
    error::{ErrorKind, diskann_error},
};

/// Element types supported by the disk Vamana builder.
///
/// `f32`, [`half::f16`], `u8`, and `i8` support all variants of [`QuantizationType`].
/// [`MinMaxElement`] supports all variants except [`QuantizationType::FP`].
#[expect(private_bounds)]
pub trait BuildElement: VectorRepr + Sealed {}

impl<T: Sealed> BuildElement for T {}

pub(super) trait Sealed: VectorRepr {
    type Backend;

    fn backend(quantizer: Option<QuantizedBackend>, metric: Metric) -> ANNResult<Self::Backend>;

    fn build_graph<P>(
        runner: &InmemRunner<'_, Self, P>,
        input: GraphInput<'_, Self, P>,
    ) -> ANNResult<()>
    where
        P: StorageReadProvider<Reader: Send> + StorageWriteProvider;
}

pub(super) enum FullOrQuantized {
    Full(Metric),
    Quantized(QuantizedBackend),
}

pub(super) enum QuantizedBackend {
    Product {
        quantizer: quantized::product::Product,
        cache_capacity: Option<NonZeroUsize>,
    },
    Scalar1Bit(quantized::scalar::Scalar<1>),
    Spherical1Bit(quantized::spherical::Spherical<iface::Impl<1>>),
}

impl QuantizedBackend {
    pub(super) fn for_build(&self) -> quantized::Backend {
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
}

macro_rules! full_precision {
    ($t:ty) => {
        impl Sealed for $t {
            type Backend = FullOrQuantized;

            fn backend(
                quantizer: Option<QuantizedBackend>,
                metric: Metric,
            ) -> ANNResult<Self::Backend> {
                Ok(match quantizer {
                    Some(q) => FullOrQuantized::Quantized(q),
                    None => FullOrQuantized::Full(metric),
                })
            }

            fn build_graph<P>(
                runner: &InmemRunner<'_, Self, P>,
                input: GraphInput<'_, Self, P>,
            ) -> ANNResult<()>
            where
                P: StorageReadProvider<Reader: Send> + StorageWriteProvider,
            {
                match runner.backend {
                    FullOrQuantized::Full(metric) => runner.full(*metric, input),
                    FullOrQuantized::Quantized(q) => runner.quantized(q, input),
                }
            }
        }
    };
    ($($ts:ty),+ $(,)?) => {
        $(full_precision!($ts);)+
    };
}

full_precision!(f32, half::f16, u8, i8);

impl<const N: usize> Sealed for MinMaxElement<N>
where
    Self: VectorRepr,
{
    type Backend = QuantizedBackend;

    fn backend(quantizer: Option<QuantizedBackend>, _: Metric) -> ANNResult<Self::Backend> {
        quantizer.ok_or_else(|| {
            diskann_error!(
                ErrorKind::IndexError,
                "full-precision builds are not supported for minmax-{}",
                N
            )
        })
    }

    fn build_graph<P>(
        runner: &InmemRunner<'_, Self, P>,
        input: GraphInput<'_, Self, P>,
    ) -> ANNResult<()>
    where
        P: StorageReadProvider<Reader: Send> + StorageWriteProvider,
    {
        runner.quantized(runner.backend, input)
    }
}

///////////
// Train //
///////////

/// Train once for all shards. PQ and SQ also persist their training output.
///
/// Returns `None` if `quantization` is [`QuantizationType::FP`].
pub(super) fn train_quantizer<T, StorageProvider>(
    quantization: &QuantizationType,
    config: &CommonBuildConfig,
    num_points: usize,
    data_path: &str,
    index_path_prefix: &str,
    storage_provider: &StorageProvider,
) -> ANNResult<Option<QuantizedBackend>>
where
    T: VectorRepr,
    StorageProvider: StorageReadProvider + StorageWriteProvider,
{
    let p_val = MAX_PQ_TRAINING_SET_SIZE / (num_points as f64);
    match *quantization {
        QuantizationType::FP => Ok(None),
        QuantizationType::PQ { num_chunks } => {
            let table = {
                //generate pq pivots.
                let mut rnd =
                    diskann_providers::utils::create_rnd_provider_from_optional_seed(config.seed)
                        .create_rnd();
                let (train_data, train_size, train_dim) =
                    gen_random_slice::<T, _>(data_path, p_val, storage_provider, &mut rnd)?;
                train_pq(
                    rowmajor::Ref::try_from_data(&train_data, train_size, train_dim)
                        .bridge_err()?,
                    num_chunks,
                    &mut rnd,
                    create_thread_pool(config.num_threads)?.as_ref(),
                )?
            };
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

            let quantizer =
                quantized::product::Product::new(table.into_table(), config.metric.into(), None)?;

            Ok(Some(QuantizedBackend::Product {
                quantizer,
                cache_capacity: NonZeroUsize::new(config.num_threads),
            }))
        }
        QuantizationType::SQ {
            nbits,
            standard_deviation,
        } => {
            if nbits != 1 {
                return Err(diskann_error!(
                    ErrorKind::IndexConfigError("quantization"),
                    "SQ quantization is only supported for 1 bit",
                ));
            }
            let rng = diskann_providers::utils::create_rnd_provider_from_optional_seed(config.seed);
            let (train_data_vector, train_size, train_dim) = gen_random_slice::<T, _>(
                data_path,
                p_val,
                storage_provider,
                &mut rng.create_rnd(),
            )?;

            let quantizer_params = if let Some(std_dev) = standard_deviation {
                ScalarQuantizationParameters::new(std_dev)
            } else {
                ScalarQuantizationParameters::default()
            };

            let quantizer = quantizer_params.train(
                rowmajor::Ref::try_from_data(&train_data_vector, train_size, train_dim)
                    .bridge_err()?,
            );

            info!("Now quantizer is trained and saving to file");
            let sq_storage = SQStorage::new(index_path_prefix);
            sq_storage.save_quantizer(&quantizer, storage_provider)?;

            let quantizer =
                quantized::scalar::Scalar::<1>::new(quantizer, config.metric.try_into()?);

            Ok(Some(QuantizedBackend::Scalar1Bit(quantizer)))
        }
        QuantizationType::Spherical(SphericalBits::One) => {
            let metric: SupportedMetric = config.metric.try_into().map_err(ANNError::new)?;
            let rng = diskann_providers::utils::create_rnd_provider_from_optional_seed(config.seed);
            let mut rnd = rng.create_rnd();
            let (train_data, train_size, train_dim) =
                gen_random_slice::<T, _>(data_path, p_val, storage_provider, &mut rnd)?;
            let train_data =
                rowmajor::Ref::try_from_data(&train_data, train_size, train_dim).bridge_err()?;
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

            Ok(Some(QuantizedBackend::Spherical1Bit(quantizer)))
        }
    }
}
