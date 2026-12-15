/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Optional, one-time preparation of owned quantized rows before graph construction.

use std::num::NonZeroUsize;

use diskann_quantization::{
    CompressInto, CompressIntoWith,
    algorithms::{
        Transform,
        transforms::{NullTransform, TargetDim, TransformKind},
    },
    alloc::{GlobalAllocator, ScopedAllocator},
    bits::{MutBitSlice, Representation, Unsigned},
    integer::MAX_K,
    minmax::{self, MinMaxQuantizer},
    num::POSITIVE_ONE_F32,
    spherical::{self, PreScale, SphericalQuantizer, SupportedMetric},
};
use diskann_utils::views::rowmajor::{self, Matrix, MatrixMut};
use diskann_vector::distance::Metric;
use rand::{SeedableRng, rngs::StdRng, seq::index};
use rayon::prelude::*;

use super::{
    QuantizedRows,
    input::{check_point_count, dimension_too_large, unsupported_width},
    score::{SphericalPoint, SphericalSetup},
};
use crate::{
    ANNError, ANNResult,
    graph::pipnn::{Dataset, DatasetError},
};

const TRAINING_ROWS: usize = 100_000;
const SCALE_ROWS: usize = 10_000;
const MAX_BATCH_ROWS: usize = 256;

impl QuantizedRows<'static> {
    /// Train a spherical quantizer and encode the dataset at 1, 2, 4 or 8 bits.
    ///
    /// `seed` controls the sample of up to 100,000 rows and the double Hadamard
    /// transform. Multi-bit codes share the mean scale of the first 10,000
    /// sampled rows, or all sampled rows if fewer. If all these rows are
    /// centroids, use per-row scales. Both cosine metrics produce cosine records.
    ///
    /// # Errors
    ///
    /// Rejects unsupported widths, empty or oversized datasets, nonfinite values,
    /// and failures to gather, train or encode, including metadata overflow.
    pub fn encode_spherical<const B: usize>(data: &dyn Dataset, seed: u64) -> ANNResult<Self> {
        let source = Source::new(data)?;
        match B {
            1 => source.signs(seed),
            2 => source.lattice::<2>(seed),
            4 => source.lattice::<4>(seed),
            8 => source.lattice::<8>(seed),
            _ => Err(unsupported_width(B)),
        }
    }

    /// Encode the dataset with 1-, 2-, 4- or 8-bit MinMax codes.
    ///
    /// Use the identity transform and unit grid scale. MinMax keeps the dataset
    /// metric and does not normalize the input rows.
    ///
    /// # Errors
    ///
    /// Rejects unsupported widths, empty or oversized datasets, nonfinite values,
    /// and failures to gather or encode the rows.
    pub fn encode_minmax<const B: usize>(data: &dyn Dataset) -> ANNResult<Self> {
        let source = Source::new(data)?;
        match B {
            1 => source.minmax::<1>(),
            2 => source.minmax::<2>(),
            4 => source.minmax::<4>(),
            8 => source.minmax::<8>(),
            _ => Err(unsupported_width(B)),
        }
    }
}

struct Source<'a> {
    data: &'a dyn Dataset,
    rows: usize,
    dim: NonZeroUsize,
    batch: usize,
}

impl<'a> Source<'a> {
    fn new(data: &'a dyn Dataset) -> ANNResult<Self> {
        let rows = data.nrows();
        check_point_count(rows)?;
        let dim = NonZeroUsize::new(data.dimensions()).ok_or(DatasetError::NoDimensions)?;
        // Both transforms keep the input dimension. Enforce the integer dot
        // product bound before allocating the training sample or any records.
        if dim.get() > MAX_K {
            return Err(dimension_too_large(dim.get()));
        }
        // Bound each job's gather scratch by one maximum-width row of floats.
        let batch = MAX_BATCH_ROWS.min(MAX_K / dim.get());
        Ok(Self {
            data,
            rows,
            dim,
            batch,
        })
    }

    fn gather(&self, ids: &[u32], mut points: rowmajor::Mut<'_, f32>) -> ANNResult<()> {
        self.data.gather(ids, points.as_view_mut())?;
        if let Some(i) = points.as_slice().iter().position(|x| !x.is_finite()) {
            return Err(ANNError::message(format!(
                "nonfinite value in PiPNN dataset row {}",
                ids[i / self.dim.get()]
            )));
        }
        Ok(())
    }

    fn gather_window(
        &self,
        start: usize,
        count: usize,
        ids: &mut Vec<u32>,
        points: &mut rowmajor::Resizable<f32>,
    ) -> ANNResult<()> {
        ids.clear();
        ids.extend((start..start + count).map(|id| id as u32));
        points.resize(count, self.dim.get())?;
        self.gather(ids, points.as_view_mut())
    }

    fn records(
        &self,
        stride: usize,
        encode: impl Fn(&[f32], &mut [u8]) -> ANNResult<()> + Sync,
    ) -> ANNResult<rowmajor::Owned<u8>> {
        // MinMax needs zeroes in the unused high bits of a partial byte.
        let mut records = rowmajor::Owned::try_from_element(self.rows, stride, 0u8)?;
        // Each Rayon job owns disjoint output rows and reuses its ID and
        // conversion buffers. The window position fixes the global row IDs.
        records
            .par_window_iter_mut(self.batch)
            .enumerate()
            .try_for_each_init(
                || (Vec::new(), rowmajor::Resizable::new()),
                |(ids, points), (window, mut output)| -> ANNResult<()> {
                    let start = window * self.batch;
                    self.gather_window(start, output.nrows(), ids, points)?;
                    for (offset, (row, record)) in points.rows().zip(output.rows_mut()).enumerate()
                    {
                        encode(row, record).map_err(|err| {
                            err.context(format!("encoding PiPNN row {}", start + offset))
                        })?;
                    }
                    Ok(())
                },
            )?;
        Ok(records)
    }

    fn train(&self, seed: u64) -> ANNResult<(SphericalQuantizer, rowmajor::Owned<f32>)> {
        let mut rng = StdRng::seed_from_u64(seed);
        // Preserve the sampled order even when every point fits in the sample.
        // The transform consumes the same RNG stream after sampling.
        let ids = index::sample(&mut rng, self.rows, self.rows.min(TRAINING_ROWS))
            .into_iter()
            .map(u32::try_from)
            .collect::<Result<Vec<_>, _>>()?;
        let mut sample = rowmajor::Owned::try_from_element(ids.len(), self.dim.get(), 0.0f32)?;
        sample
            .par_window_iter_mut(self.batch)
            .zip(ids.par_chunks(self.batch))
            .try_for_each(|(points, ids)| self.gather(ids, points))?;
        let metric = match self.data.metric() {
            Metric::L2 => SupportedMetric::SquaredL2,
            Metric::InnerProduct => SupportedMetric::InnerProduct,
            Metric::Cosine | Metric::CosineNormalized => SupportedMetric::Cosine,
        };
        let quantizer = SphericalQuantizer::train(
            sample.as_view(),
            TransformKind::DoubleHadamard {
                target_dim: TargetDim::Natural,
            },
            metric,
            PreScale::ReciprocalMeanNorm,
            &mut rng,
            GlobalAllocator,
        )
        .map_err(ANNError::new)?;
        Ok((quantizer, sample))
    }

    fn spherical<const B: usize>(
        &self,
        quantizer: &SphericalQuantizer,
        encode: impl Fn(&[f32], spherical::DataMut<'_, B>) -> Result<(), spherical::CompressionError>
        + Sync,
    ) -> ANNResult<QuantizedRows<'static>>
    where
        Unsigned: Representation<B>,
    {
        let dim = quantizer.output_dim();
        let stride = spherical::DataRef::<B>::slice_bytes(dim);
        let setup = SphericalSetup::new(quantizer, B)?;
        // Each row starts at zero. The encoder leaves centroid payloads and
        // unused high bits unchanged.
        let mut codes = rowmajor::Owned::try_from_element(self.rows, stride, 0u8)?;
        let mut terms = Vec::new();
        terms.try_reserve_exact(self.rows).map_err(ANNError::new)?;
        terms.resize(self.rows, SphericalPoint::default());

        // Each job owns the same range of IDs in both outputs. Only the
        // correction needs the metadata, so keep it out of the code matrix.
        codes
            .par_window_iter_mut(self.batch)
            .zip_eq(terms.par_chunks_mut(self.batch))
            .enumerate()
            .try_for_each_init(
                || (Vec::new(), rowmajor::Resizable::new()),
                |(ids, points), (window, (mut output, terms))| -> ANNResult<()> {
                    let start = window * self.batch;
                    self.gather_window(start, output.nrows(), ids, points)?;
                    for (index, ((row, dst), term)) in
                        points.rows().zip(output.rows_mut()).zip(terms).enumerate()
                    {
                        let bits = MutBitSlice::new(dst, dim).map_err(ANNError::new)?;
                        let mut meta = spherical::DataMeta::default();
                        let into = spherical::DataMut::<B>::new(bits, &mut meta);
                        encode(row, into).map_err(|err| {
                            ANNError::new(err)
                                .context(format!("encoding PiPNN row {}", start + index))
                        })?;
                        // Compression already sums the codes and checks the u16
                        // limit. There is no need to scan the payload again.
                        *term = setup.point(meta).map_err(|err| {
                            err.context(format!("invalid quantized point {}", start + index))
                        })?;
                    }
                    Ok(())
                },
            )?;
        QuantizedRows::from_dense_spherical::<B>(codes, dim, setup.finish(terms))
    }

    fn signs(&self, seed: u64) -> ANNResult<QuantizedRows<'static>> {
        let (quantizer, _) = self.train(seed)?;
        self.spherical::<1>(&quantizer, |row, into| {
            quantizer.compress_into_with(row, into, ScopedAllocator::global())
        })
    }

    fn lattice<const B: usize>(&self, seed: u64) -> ANNResult<QuantizedRows<'static>>
    where
        Unsigned: Representation<B>,
        for<'r, 'w> SphericalQuantizer: CompressIntoWith<
                &'r [f32],
                spherical::DataMut<'w, B>,
                ScopedAllocator<'static>,
                Error = spherical::CompressionError,
            >,
    {
        let (quantizer, sample) = self.train(seed)?;
        // Sum in sample order so worker scheduling cannot change a rounded code.
        let scales = sample
            .par_rows()
            .take(SCALE_ROWS)
            .map(|row| quantizer.optimal_scale::<B>(row, ScopedAllocator::global()))
            .collect::<Result<Vec<_>, _>>()
            .map_err(ANNError::new)?;
        let scale =
            (scales.iter().copied().map(f64::from).sum::<f64>() / scales.len() as f64) as f32;
        drop(sample);

        self.spherical::<B>(&quantizer, |row, into| {
            // A prefix of centroids supplies no direction. Use ordinary encoding
            // in that case because later rows need not be centroids.
            if scale == 0.0 {
                quantizer.compress_into_with(row, into, ScopedAllocator::global())
            } else {
                quantizer.compress_at_scale(row, into, scale, ScopedAllocator::global())
            }
        })
    }

    fn minmax<const B: usize>(&self) -> ANNResult<QuantizedRows<'static>>
    where
        Unsigned: Representation<B>,
    {
        let quantizer = MinMaxQuantizer::new(
            Transform::Null(NullTransform::new(self.dim)),
            POSITIVE_ONE_F32,
        );
        let dim = quantizer.output_dim();
        let records = self.records(minmax::DataRef::<B>::canonical_bytes(dim), |row, record| {
            let into = minmax::DataMutRef::<B>::from_canonical_front_mut(record, dim)
                .map_err(ANNError::new)?;
            quantizer.compress_into(row, into).map_err(ANNError::new)?;
            Ok(())
        })?;
        QuantizedRows::from_owned_minmax::<B>(records, self.data.metric())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::pipnn::Rows;

    #[test]
    fn minmax_keeps_row_ids_and_normalized_cosine_across_a_short_final_batch() {
        let values = rowmajor::Owned::from_fn(MAX_BATCH_ROWS + 1, 3, |p| {
            f32::from((p.col == p.row % 3) as u8)
        });
        let data = Rows::new(values.as_view(), Metric::CosineNormalized);
        let rows = QuantizedRows::encode_minmax::<4>(&data).unwrap();
        assert_eq!(rows.metric(), Metric::CosineNormalized);
        assert_eq!((rows.nrows(), rows.dimensions()), (MAX_BATCH_ROWS + 1, 3));
        // MinMax maps one to 15. The first coordinate occupies the low nibble.
        assert_eq!(rows.codes.row(0), [0x0f, 0]);
        assert_eq!(rows.codes.row(2), [0, 0x0f]);
        assert_eq!(rows.codes.row(MAX_BATCH_ROWS as u32), [0xf0, 0]);
    }

    fn check_dense<const B: usize>(transform: TransformKind)
    where
        Unsigned: Representation<B>,
        for<'r, 'w> SphericalQuantizer: CompressIntoWith<
                &'r [f32],
                spherical::DataMut<'w, B>,
                ScopedAllocator<'static>,
                Error = spherical::CompressionError,
            >,
    {
        use super::super::{pruning::Pruner, score::Scoring};
        use crate::graph::{config::PruneKind, pipnn::finalization::Distances};
        use diskann_quantization::alloc::Poly;
        use diskann_wide::arch::Scalar;

        // The centroid follows a nonzero row in the same job. The last
        // point sits alone in a second window.
        let values = rowmajor::Owned::from_fn(MAX_BATCH_ROWS + 1, 5, |rc| {
            if rc.row == 1 {
                0.0
            } else {
                ((rc.row + 3 * rc.col) % 17 + 1) as f32
            }
        });
        let data = Rows::new(values.as_view(), Metric::L2);
        let q = SphericalQuantizer::generate(
            Poly::broadcast(0.0, data.dimensions(), GlobalAllocator).unwrap(),
            1.0,
            transform,
            SupportedMetric::SquaredL2,
            None,
            &mut StdRng::seed_from_u64(42),
            GlobalAllocator,
        )
        .unwrap();
        let dim = q.output_dim();
        let dense = Source::new(&data)
            .unwrap()
            .spherical::<B>(&q, |row, into| {
                q.compress_into_with(row, into, ScopedAllocator::global())
            })
            .unwrap();
        assert_eq!(dense.source_dimensions(), data.dimensions());
        assert_eq!(dense.dimensions(), dim);
        dense.validate_source(&data).unwrap();
        assert!(dense.codes.row(0).iter().any(|&b| b != 0));
        assert!(dense.codes.row(1).iter().all(|&b| b == 0));

        // Independently compress into fresh canonical rows with extra stride.
        // Poison the ignored centroid payload and the bytes after every row.
        let len = spherical::DataRef::<B>::canonical_bytes(dim);
        let mut records = rowmajor::Owned::from_element(values.nrows(), len + 3, 0xa5);
        for (id, (record, input)) in records.rows_mut().zip(values.rows()).enumerate() {
            if id != 1 {
                record[..len].fill(0);
            }
            let into =
                spherical::DataMut::<B>::from_canonical_front_mut(&mut record[..len], dim).unwrap();
            q.compress_into_with(input, into, ScopedAllocator::global())
                .unwrap();
        }
        let borrowed = QuantizedRows::from_spherical::<B>(records.as_view(), &q).unwrap();
        assert!(borrowed.codes.row(1).iter().all(|&b| b == 0xa5));
        for id in (0..values.nrows() as u32).filter(|&id| id != 1) {
            assert_eq!(dense.codes.row(id), borrowed.codes.row(id), "id={id}");
        }

        // Probe noncontiguous and repeated IDs on both sides of the batch boundary.
        let lookup = |rows: &QuantizedRows<'_>| {
            let Scoring::Spherical(terms) = &rows.scoring else {
                unreachable!()
            };
            let mut work = Pruner::new(
                Scalar::new(),
                rows.codes.matrix(),
                terms,
                PruneKind::TriangleInequality,
            );
            let mut scores = Vec::new();
            work.source_distances(256, &[17, 1, 255, 0, 17], &mut scores)
                .unwrap();
            scores
                .iter()
                .map(|n| (*n.id(), n.distance().to_bits()))
                .collect::<Vec<_>>()
        };
        assert_eq!(lookup(&dense), lookup(&borrowed));
    }

    #[rstest::rstest]
    #[case::binary(check_dense::<1>, TransformKind::Null)]
    #[case::two_bit(check_dense::<2>, TransformKind::Null)]
    #[case::nibbles(check_dense::<4>, TransformKind::Null)]
    #[case::bytes(check_dense::<8>, TransformKind::Null)]
    #[case::source_dimension(check_dense::<4>, TransformKind::PaddingHadamard { target_dim: TargetDim::Natural })]
    fn compact_rows_match_borrowed_canonical_records(
        #[case] check: fn(TransformKind),
        #[case] transform: TransformKind,
    ) {
        check(transform);
    }

    #[test]
    fn spherical_centroids_have_zero_payload_at_every_width() {
        let values = [1.0f32, 0.0, 0.0];
        let data = Rows::new(rowmajor::Ref::row_vector(&values), Metric::L2);
        for rows in [
            QuantizedRows::encode_spherical::<1>(&data, 0),
            QuantizedRows::encode_spherical::<2>(&data, 0),
            QuantizedRows::encode_spherical::<4>(&data, 0),
            QuantizedRows::encode_spherical::<8>(&data, 0),
        ] {
            let rows = rows.unwrap();
            assert_eq!(rows.metric(), Metric::L2);
            assert!(rows.codes.row(0).iter().all(|&byte| byte == 0));
        }
    }

    #[test]
    fn spherical_rows_share_the_mean_directional_scale() {
        // The pairs center on zero. In two dimensions double Hadamard only
        // changes signs and axis order. For two-bit codes the axis direction
        // selects scale 1 and the (3/5, 4/5) direction selects about 5/3.
        let values = [[5.0f32, 0.0], [-5.0, 0.0], [3.0, 4.0], [-3.0, -4.0]];
        let data = Rows::new(
            rowmajor::Ref::try_from_data(values.as_flattened(), 4, 2).unwrap(),
            Metric::InnerProduct,
        );
        let rows = QuantizedRows::encode_spherical::<2>(&data, 17).unwrap();
        assert_eq!(rows.metric(), Metric::InnerProduct);

        // At the mean scale (about 4/3), only 4/5 crosses the outer-code
        // threshold. A per-row search would select two outer codes.
        let packed = rows.codes.row(2)[0];
        let inner = |code: u8| matches!(code, 1 | 2);
        assert_ne!(inner(packed & 3), inner((packed >> 2) & 3));
    }

    #[test]
    fn repeated_seed_reproduces_spherical_codes() {
        let values = rowmajor::Owned::from_fn(8, 8, |p| f32::from((p.row == p.col) as u8));
        let data = Rows::new(values.as_view(), Metric::CosineNormalized);
        let first = QuantizedRows::encode_spherical::<4>(&data, 0).unwrap();
        let repeat = QuantizedRows::encode_spherical::<4>(&data, 0).unwrap();
        let other = QuantizedRows::encode_spherical::<4>(&data, u64::MAX).unwrap();
        assert_eq!(first.metric(), Metric::Cosine);
        first.validate_source(&data).unwrap();
        for id in 0..8 {
            assert_eq!(first.codes.row(id), repeat.codes.row(id));
        }
        assert!((0..8).any(|id| first.codes.row(id) != other.codes.row(id)));
    }

    #[test]
    fn unsupported_widths_return_errors_instead_of_instantiating_a_codec() {
        let data = Rows::new(rowmajor::Ref::row_vector(&[1.0f32]), Metric::L2);
        assert!(QuantizedRows::encode_spherical::<3>(&data, 0).is_err());
        assert!(QuantizedRows::encode_minmax::<0>(&data).is_err());
    }

    #[test]
    fn both_encoders_reject_zero_dimensions_before_gathering() {
        let data = Rows::new(
            rowmajor::Ref::try_from_data(&[] as &[f32], 1, 0).unwrap(),
            Metric::L2,
        );
        for error in [
            QuantizedRows::encode_spherical::<4>(&data, 1).unwrap_err(),
            QuantizedRows::encode_minmax::<4>(&data).unwrap_err(),
        ] {
            assert_eq!(
                error.downcast_ref::<DatasetError>(),
                Some(&DatasetError::NoDimensions)
            );
        }
    }

    #[rstest::rstest]
    fn nonfinite_values_identify_the_original_row(
        #[values(f32::NAN, f32::INFINITY, f32::NEG_INFINITY)] value: f32,
    ) {
        let values = [1.0f32, value];
        let data = Rows::new(rowmajor::Ref::column_vector(&values), Metric::InnerProduct);
        for error in [
            QuantizedRows::encode_spherical::<2>(&data, 0).unwrap_err(),
            QuantizedRows::encode_minmax::<1>(&data).unwrap_err(),
        ] {
            assert!(
                error
                    .to_string()
                    .contains("nonfinite value in PiPNN dataset row 1")
            );
        }
    }
}
