/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Rows of a PiPNN build.
//!
//! The public [`Dataset`] supplies coordinates and pair distances. Its backend
//! selects the operations that use them. Graph construction passes point IDs
//! to these operations and does not depend on the coordinate type.

use std::fmt::Debug;

use super::{
    DatasetError,
    kernels::{self, Kernels},
};
use crate::ANNResult;
use diskann_utils::views::rowmajor::{self, Matrix, MatrixMut};
use diskann_vector::{
    DistanceFunction,
    conversion::SliceCast,
    distance::{Distance, DistanceProvider, Metric},
};
use diskann_wide::{
    Architecture,
    arch::{self, Target2, Target3},
};
use half::f16;

/// The rows of a PiPNN build.
///
/// [`Rows`] implements it for a row-major matrix of an [`Element`] type.
/// Implement it directly for rows that are stored another way. Pass it to
/// [`build_graph`](super::build_graph) with [`Dataset::backend`].
pub trait Dataset: Debug + Sync {
    /// Number of rows.
    fn nrows(&self) -> usize;

    /// Number of `f32` values in each row that [`Dataset::gather`] writes.
    fn dimensions(&self) -> usize;

    /// The metric used by [`Self::distance`] on the gathered coordinates.
    /// Report `CosineNormalized` only when these coordinates have unit norm.
    fn metric(&self) -> Metric;

    /// Write rows `ids` as `f32` values, one row of `output` for each ID.
    ///
    /// # Errors
    ///
    /// Returns an error if a row cannot be converted.
    ///
    /// # Panics
    ///
    /// May panic if an ID is not below [`Dataset::nrows`], or if `output` does
    /// not have `ids.len()` rows of [`Dataset::dimensions`] values.
    fn gather(&self, ids: &[u32], output: rowmajor::Mut<'_, f32>) -> ANNResult<()>;

    /// Distance between rows `source` and `target` under [`Dataset::metric`].
    ///
    /// It must equal the distance that a search over the built graph uses.
    ///
    /// # Panics
    ///
    /// May panic if `source` or `target` is not below [`Dataset::nrows`].
    fn distance(&self, source: u32, target: u32) -> f32;

    /// Prepare the dataset for [`build_graph`](super::build_graph).
    fn backend(&self) -> Backend<'_> {
        Backend::new(Borrowed(self))
    }
}

/// Types that [`build_graph`](super::build_graph) builds from.
///
/// Pass a [`Dataset`] reference, a [`Backend`], or a `QuantizedRows`
/// reference with the `pipnn-quantized` feature.
pub trait IntoBackend<'a> {
    /// Prepare the rows for [`build_graph`](super::build_graph).
    fn into_backend(self) -> Backend<'a>;
}

impl<'a, D> IntoBackend<'a> for &'a D
where
    D: Dataset + ?Sized,
{
    fn into_backend(self) -> Backend<'a> {
        self.backend()
    }
}

impl<'a> IntoBackend<'a> for Backend<'a> {
    fn into_backend(self) -> Backend<'a> {
        self
    }
}

/// Rows prepared for [`build_graph`](super::build_graph).
///
/// Create this with [`Dataset::backend`] or from validated quantized rows.
#[derive(Debug)]
pub struct Backend<'a> {
    pub(super) input: Box<dyn BuildInput + 'a>,
}

impl<'a> Backend<'a> {
    pub(super) fn new(input: impl BuildInput + 'a) -> Self {
        Self {
            input: Box::new(input),
        }
    }
}

/// The build schedules point IDs. The input supplies ranking and pruning
/// operations, not a metric that the scheduler must interpret.
pub(super) trait BuildInput: Debug + Sync {
    /// Check the ID range and dimensions before allocating graph storage.
    fn point_count(&self) -> ANNResult<usize>;
    fn kernels(&self) -> Box<dyn Kernels + '_>;
}

// A Dataset may itself be unsized. Box its reference, not the rows, so
// Dataset::backend also works on a trait object without a Self: Sized bound.
#[derive(Debug)]
struct Borrowed<'a, D: ?Sized>(&'a D);

impl<D: Dataset + ?Sized> BuildInput for Borrowed<'_, D> {
    fn point_count(&self) -> ANNResult<usize> {
        let count = self.0.nrows();
        if count == 0 {
            return Err(DatasetError::NoPoints.into());
        }
        if self.0.dimensions() == 0 {
            return Err(DatasetError::NoDimensions.into());
        }
        if count > u32::MAX as usize {
            return Err(DatasetError::TooManyPoints(count).into());
        }
        Ok(count)
    }

    fn kernels(&self) -> Box<dyn Kernels + '_> {
        kernels::select(self)
    }
}

impl<D: Dataset + ?Sized> Dataset for Borrowed<'_, D> {
    fn nrows(&self) -> usize {
        self.0.nrows()
    }

    fn dimensions(&self) -> usize {
        self.0.dimensions()
    }

    fn gather(&self, ids: &[u32], output: rowmajor::Mut<'_, f32>) -> ANNResult<()> {
        self.0.gather(ids, output)
    }

    fn distance(&self, source: u32, target: u32) -> f32 {
        self.0.distance(source, target)
    }

    fn metric(&self) -> Metric {
        self.0.metric()
    }

    // Do not wrap this adapter again when called through a dataset object.
    fn backend(&self) -> Backend<'_> {
        self.0.backend()
    }
}

/// Scalar element types supported by [`Rows`]: `f32`, [`half::f16`], `u8`, and `i8`.
///
/// Non-scalar or compressed representations should implement [`Dataset`]
/// directly with upfront layout validation.
pub trait Element: Copy + Debug + DistanceProvider<Self> + Send + Sync + 'static {
    /// Whether [`DistanceProvider`] uses the unit-norm shortcut for this type.
    /// For integer coordinates, search computes ordinary cosine instead.
    const SUPPORTS_NORMALIZED_COSINE: bool = true;

    /// Convert rows `ids` from `data` into `f32`, writing one row into `output` for each ID.
    fn gather(data: rowmajor::Ref<'_, Self>, ids: &[u32], output: rowmajor::Mut<'_, f32>);
}

// The baseline x86-64 target has SSE2 instructions that convert `u8` and `i8`
// to `f32`, so the compiler vectorizes this loop for any target.
fn gather_into<T: Copy + Into<f32>>(
    data: rowmajor::Ref<'_, T>,
    ids: &[u32],
    mut output: rowmajor::Mut<'_, f32>,
) {
    for (&id, destination) in ids.iter().zip(output.rows_mut()) {
        for (slot, &value) in destination.iter_mut().zip(data.row(id as usize)) {
            *slot = value.into();
        }
    }
}

impl Element for f32 {
    fn gather(data: rowmajor::Ref<'_, Self>, ids: &[u32], mut output: rowmajor::Mut<'_, f32>) {
        for (&id, destination) in ids.iter().zip(output.rows_mut()) {
            destination.copy_from_slice(data.row(id as usize));
        }
    }
}

impl Element for u8 {
    const SUPPORTS_NORMALIZED_COSINE: bool = false;

    fn gather(data: rowmajor::Ref<'_, Self>, ids: &[u32], output: rowmajor::Mut<'_, f32>) {
        gather_into(data, ids, output);
    }
}

impl Element for i8 {
    const SUPPORTS_NORMALIZED_COSINE: bool = false;

    fn gather(data: rowmajor::Ref<'_, Self>, ids: &[u32], output: rowmajor::Mut<'_, f32>) {
        gather_into(data, ids, output);
    }
}

// `f16` conversion selects the FP16 instructions of the running CPU. The
// baseline x86-64 target has no `f16` conversion instruction; F16C starts at
// `x86-64-v3`. A crate that depends on `diskann` does not inherit this
// repository's `x86-64-v3` target flag, so a conversion compiled for the build
// target would run in software, many times slower. `gather` dispatches once for
// the whole batch, so the selection stays out of the row loop.
impl Element for f16 {
    fn gather(data: rowmajor::Ref<'_, Self>, ids: &[u32], output: rowmajor::Mut<'_, f32>) {
        arch::dispatch3(GatherFp16, data, ids, output);
    }
}

/// Converts `f16` rows with the FP16 instructions of architecture `A`.
struct GatherFp16;

impl<A> Target3<A, (), rowmajor::Ref<'_, f16>, &[u32], rowmajor::Mut<'_, f32>> for GatherFp16
where
    A: Architecture,
    for<'a, 'b> SliceCast<f32, f16>: Target2<A, (), &'a mut [f32], &'b [f16]>,
{
    #[inline(always)]
    fn run(
        self,
        arch: A,
        data: rowmajor::Ref<'_, f16>,
        ids: &[u32],
        mut output: rowmajor::Mut<'_, f32>,
    ) {
        for (&id, destination) in ids.iter().zip(output.rows_mut()) {
            SliceCast::<f32, f16>::new().run(arch, destination, data.row(id as usize));
        }
    }
}

/// A row-major matrix of a scalar [`Element`] type as a [`Dataset`].
#[derive(Debug)]
pub struct Rows<'a, T: Element> {
    data: rowmajor::Ref<'a, T>,
    metric: Metric,
    distance: Distance<T, T>,
}

impl<'a, T: Element> Rows<'a, T> {
    /// Use `data` as the rows of a build for search under `metric`.
    /// As in search, `CosineNormalized` means `Cosine` for `u8` and `i8`.
    pub fn new(data: rowmajor::Ref<'a, T>, metric: Metric) -> Self {
        let metric = match metric {
            Metric::CosineNormalized if !T::SUPPORTS_NORMALIZED_COSINE => Metric::Cosine,
            metric => metric,
        };
        Self {
            data,
            metric,
            distance: T::distance_comparer(metric, Some(data.ncols())),
        }
    }
}

impl<T: Element> Dataset for Rows<'_, T> {
    fn nrows(&self) -> usize {
        self.data.nrows()
    }

    fn dimensions(&self) -> usize {
        self.data.ncols()
    }

    fn metric(&self) -> Metric {
        self.metric
    }

    fn gather(&self, ids: &[u32], output: rowmajor::Mut<'_, f32>) -> ANNResult<()> {
        T::gather(self.data, ids, output);
        Ok(())
    }

    fn distance(&self, source: u32, target: u32) -> f32 {
        self.distance.evaluate_similarity(
            self.data.row(source as usize),
            self.data.row(target as usize),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn integer_cosine_ranks_by_angle_even_with_the_normalized_hint() {
        fn check<T: Element>(values: &[T]) {
            // From (1, 0), (2, 0) has the same angle but (3, 4) has a larger dot.
            let data = rowmajor::Ref::try_from_data(values, 3, 2).unwrap();
            let rows = Rows::new(data, Metric::CosineNormalized);
            assert_eq!(rows.metric(), Metric::Cosine);
            assert!(rows.distance(0, 1) < rows.distance(0, 2));
        }
        check(&[1_u8, 0, 2, 0, 3, 4]);
        check(&[1_i8, 0, 2, 0, 3, 4]);
        let unit = rowmajor::Ref::row_vector(&[1.0_f32, 0.0]);
        let rows = Rows::new(unit, Metric::CosineNormalized);
        assert_eq!(rows.metric(), Metric::CosineNormalized);
    }

    #[test]
    fn gathered_rows_follow_requested_ids() {
        // The IDs are out of order and repeat a row.
        let ids = [2, 0, 2];

        fn check<T: Element>(rows: [[T; 2]; 3], ids: [u32; 3], expected: [[f32; 2]; 3]) {
            let row_count = rows.len();
            let dimensions = rows[0].len();
            let output_rows = ids.len();
            let data =
                rowmajor::Ref::try_from_data(rows.as_flattened(), row_count, dimensions).unwrap();
            let mut output = [[f32::NAN; 2]; 3];

            T::gather(
                data,
                &ids,
                rowmajor::Mut::try_from_data(output.as_flattened_mut(), output_rows, dimensions)
                    .unwrap(),
            );

            assert_eq!(output, expected, "{}", std::any::type_name::<T>());
        }

        let signed = [[1.5, -2.0], [7.0, 4.0], [0.5, 9.0]];
        let signed_expected = [[0.5, 9.0], [1.5, -2.0], [0.5, 9.0]];
        check(signed, ids, signed_expected);
        // f16 takes its batch path; the other types take the default path.
        check(
            signed.map(|row| row.map(f16::from_f32)),
            ids,
            signed_expected,
        );
        check(
            [[1_i8, -2], [7, 4], [-5, 9]],
            ids,
            [[-5.0, 9.0], [1.0, -2.0], [-5.0, 9.0]],
        );
        check(
            [[1_u8, 2], [7, 4], [5, 9]],
            ids,
            [[5.0, 9.0], [1.0, 2.0], [5.0, 9.0]],
        );
    }
}
