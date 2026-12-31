/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Disk index quantizer implementation.

use std::num::NonZeroUsize;

use diskann::{ANNError, ANNResult, utils::VectorRepr};
use diskann_inmem::{self as di, repr::quantized};
use diskann_providers::{
    common::MinMaxElement,
    model::{MAX_PQ_TRAINING_SET_SIZE, NUM_PQ_CENTROIDS},
    storage::StorageReadProvider,
    utils::{BridgeErr, create_rnd_from_optional_seed, create_thread_pool, gen_random_slice},
};
use diskann_quantization::{
    Parallelism,
    algorithms::transforms::{TargetDim, TransformKind},
    alloc::GlobalAllocator,
    cancel::DontCancel,
    product::{
        BasicTable,
        train::{LightPQTrainingParameters, TrainQuantizer},
    },
    random::StdRngBuilder,
    scalar::train::ScalarQuantizationParameters,
    spherical::{PreScale, SphericalQuantizer, SupportedMetric},
    views::ChunkOffsets,
};
use diskann_utils::views::rowmajor::{self, Matrix};
use rand::Rng;

use crate::{
    QuantizationType, SphericalBits,
    build::builder::inmem_builder::{self, CreateBuilder},
    build::configuration::CommonBuildConfig,
    error::{ErrorKind, diskann_error},
};

/// Backend build compatibility for "full precision" element types.
///
/// # Support Matrix
///
/// * The types [`f32`], [`half::f16`], [`u8`], and [`i8`] support all variants of
///   [`QuantizationType`].
///
/// * [`MinMaxElement`] supports all variants of [`QuantizationType`] except for
///   [`QuantizationType::FP`]. This makes [`MinMaxElement`] suitable as a **source** for
///   index builds, but not a native type for index builds.
///
/// Training vectors are read from `data_path` with `Self` as the element type.
pub trait BuildElement: std::fmt::Debug + Sized + Send + Sync + 'static {
    fn backend<P>(
        quantization: &QuantizationType,
        config: &CommonBuildConfig,
        num_points: usize,
        data_path: &str,
        storage_provider: &P,
    ) -> ANNResult<Backend<Self>>
    where
        P: StorageReadProvider;
}

/// An opaque backend for creating in-memory index builders.
#[derive(Debug)]
pub struct Backend<T> {
    factory: Box<dyn CreateBuilder<T>>,
}

impl<T> Backend<T> {
    /// Construct a new [`Backend`] using [`BuildElement`].
    pub fn new<P>(
        quantization: &QuantizationType,
        config: &CommonBuildConfig,
        num_points: usize,
        data_path: &str,
        storage_provider: &P,
    ) -> ANNResult<Self>
    where
        T: BuildElement,
        P: StorageReadProvider,
    {
        T::backend(
            quantization,
            config,
            num_points,
            data_path,
            storage_provider,
        )
    }

    /// Construct an [`inmem_builder::InmemIndexBuilder`] from the configuration with the
    /// requested start point.
    pub(super) fn builder(
        &self,
        graph: diskann::graph::Config,
        provider: inmem_builder::Config,
        start: inmem_builder::StartPoint<T>,
    ) -> ANNResult<Box<dyn inmem_builder::InmemIndexBuilder<T>>>
    where
        T: 'static,
    {
        self.factory.create_builder(graph, provider, start)
    }

    fn from_factory<U>(factory: U) -> Self
    where
        U: CreateBuilder<T>,
    {
        Self {
            factory: Box::new(factory),
        }
    }
}

//----------------//
// Full Precision //
//----------------//

macro_rules! full_precision {
    ($T:ty) => {
        impl BuildElement for $T {
            fn backend<P>(
                quantization: &QuantizationType,
                config: &CommonBuildConfig,
                num_points: usize,
                data_path: &str,
                storage_provider: &P,
            ) -> ANNResult<Backend<$T>>
            where
                P: StorageReadProvider {
                full_precision::<$T, _>(
                    quantization,
                    config,
                    num_points,
                    data_path,
                    storage_provider,
                )
            }
        }
    };
    ($($Ts:ty),+ $(,)?) => {
        $(full_precision!($Ts);)+
    };
}

full_precision!(f32, half::f16, u8, i8);

fn full_precision<T, P>(
    quantization: &QuantizationType,
    config: &CommonBuildConfig,
    num_points: usize,
    data_path: &str,
    storage_provider: &P,
) -> ANNResult<Backend<T>>
where
    T: VectorRepr + di::repr::FullPrecision,
    P: StorageReadProvider,
{
    match train_quantizer::<T, _>(
        quantization,
        config,
        num_points,
        data_path,
        storage_provider,
    )? {
        Some(backend) => Ok(backend),
        None => Ok(Backend::from_factory(inmem_builder::FullPrecision::new(
            config.metric,
        ))),
    }
}

//--------//
// MinMax //
//--------//

impl<const N: usize> BuildElement for MinMaxElement<N>
where
    Self: VectorRepr,
{
    fn backend<P>(
        quantization: &QuantizationType,
        config: &CommonBuildConfig,
        num_points: usize,
        data_path: &str,
        storage_provider: &P,
    ) -> ANNResult<Backend<Self>>
    where
        P: StorageReadProvider,
    {
        match train_quantizer::<Self, _>(
            quantization,
            config,
            num_points,
            data_path,
            storage_provider,
        )? {
            Some(backend) => Ok(backend),
            None => Err(diskann_error!(
                ErrorKind::IndexError,
                "full-precision builds are not supported for minmax-{}",
                N
            )),
        }
    }
}

//----------//
// Adaptors //
//----------//

// Here, we take advantage of [`quantized::spherical::Spherical`] being cloneable to create
// a new [`quantized::Backend`].
impl<Q> inmem_builder::QuantizedBackend for quantized::spherical::Spherical<Q>
where
    quantized::spherical::Spherical<Q>:
        quantized::IntoBackend + std::fmt::Debug + Send + Sync + 'static,
{
    fn quantized_backend(&self) -> quantized::Backend {
        <Self as quantized::IntoBackend>::into_backend(self.clone())
    }
}

// Here, we take advantage of [`quantized::scalar::Scalar`] being cloneable to create
// a new [`quantized::Backend`].
impl<const N: usize> inmem_builder::QuantizedBackend for quantized::scalar::Scalar<N>
where
    quantized::scalar::Scalar<N>: quantized::IntoBackend,
{
    fn quantized_backend(&self) -> quantized::Backend {
        <Self as quantized::IntoBackend>::into_backend(self.clone())
    }
}

/// A custom wrapper for [`quantized::product::Product`] that externally tracks the cache
/// capacity to avoid the initial allocation in the other-wise unused base
/// [`inmem_builder::QuantizedBackend`].
#[derive(Debug)]
struct Product {
    quantizer: quantized::product::Product,
    // The number of distance tables to reserve space for.
    //
    // Should be sized to the expected number of threads.
    cache_capacity: Option<NonZeroUsize>,
}

impl Product {
    fn new(quantizer: quantized::product::Product, cache_capacity: Option<NonZeroUsize>) -> Self {
        Self {
            quantizer,
            cache_capacity,
        }
    }
}

// Create a new [`quantized::product::Product`] with its own distance table cache.
//
// The size of the cache is derived from the original struct.
impl inmem_builder::QuantizedBackend for Product {
    fn quantized_backend(&self) -> quantized::Backend {
        <_ as quantized::IntoBackend>::into_backend(self.quantizer.share(self.cache_capacity))
    }
}

///////////
// Train //
///////////

/// Train the requested quantizer and package into a [`quantized::Backend`].
///
/// Returns `None` if `quantization` is [`QuantizationType::FP`].
fn train_quantizer<T, StorageProvider>(
    quantization: &QuantizationType,
    config: &CommonBuildConfig,
    num_points: usize,
    data_path: &str,
    storage_provider: &StorageProvider,
) -> ANNResult<Option<Backend<T>>>
where
    T: VectorRepr,
    StorageProvider: StorageReadProvider,
{
    let p_val = MAX_PQ_TRAINING_SET_SIZE / (num_points as f64);
    match *quantization {
        QuantizationType::FP => Ok(None),
        QuantizationType::PQ { num_chunks } => {
            let mut rnd = create_rnd_from_optional_seed(config.seed);
            let (train_data, train_size, train_dim) =
                gen_random_slice::<T, _>(data_path, p_val, storage_provider, &mut rnd)?;
            let train_data =
                rowmajor::Ref::try_from_data(&train_data, train_size, train_dim).bridge_err()?;
            let table = train_pq(train_data, num_chunks, config.num_threads, rnd.random())?;
            let quantizer = quantized::product::Product::new(table, config.metric.into(), None)?;
            let backend = Product::new(quantizer, NonZeroUsize::new(config.num_threads));
            Ok(Some(Backend::from_factory(inmem_builder::Quantized::new(
                backend,
            ))))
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

            let quantizer =
                quantized::scalar::Scalar::<1>::new(quantizer, config.metric.try_into()?);

            Ok(Some(Backend::from_factory(inmem_builder::Quantized::new(
                quantizer,
            ))))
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

            Ok(Some(Backend::from_factory(inmem_builder::Quantized::new(
                quantizer,
            ))))
        }
    }
}

fn train_pq(
    data: rowmajor::Ref<'_, f32>,
    num_chunks: usize,
    num_threads: usize,
    seed: u64,
) -> ANNResult<BasicTable> {
    let dim = NonZeroUsize::new(data.ncols()).ok_or_else(|| {
        diskann_error!(
            ErrorKind::IndexConfigError("quantization"),
            "vector dimension must be non-zero",
        )
    })?;
    let num_chunks = NonZeroUsize::new(num_chunks).ok_or_else(|| {
        diskann_error!(
            ErrorKind::IndexConfigError("quantization"),
            "PQ chunk count must be non-zero",
        )
    })?;
    let offsets = ChunkOffsets::partition(dim, num_chunks).map_err(ANNError::new)?;
    let trainer = LightPQTrainingParameters::new(NUM_PQ_CENTROIDS, 5);
    let rng_builder = StdRngBuilder::new(seed);

    create_thread_pool(num_threads)?.install(|| {
        trainer
            .train(
                data,
                offsets.as_view(),
                Parallelism::Rayon,
                &rng_builder,
                &DontCancel,
            )
            .map_err(ANNError::new)
    })
}
