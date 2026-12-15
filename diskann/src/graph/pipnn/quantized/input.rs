/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Checked canonical records for integer PiPNN builds.

use diskann_quantization::{
    integer::{CodeMatrix, GemmError, MAX_K},
    minmax::{MetaParseError, MinMaxCompensation},
    spherical::{DataMeta, SphericalQuantizer},
};
use diskann_utils::views::rowmajor::{self, Matrix};
use diskann_vector::distance::Metric;

use super::score::{MinMax, Scoring, Spherical};
use crate::{ANNError, ANNResult, graph::pipnn::DatasetError};

const MINMAX_HEADER: usize = size_of::<MinMaxCompensation>();

/// Pre-encoded points and their distance corrections for a PiPNN build.
///
/// Each borrowed matrix row starts with the quantizer's canonical metadata,
/// followed by dense unsigned codes. The build ignores extra bytes after the last code.
/// The bit width and the quantization space are not tagged in the records.
/// Use the same width and quantizer for all rows.
#[derive(Debug)]
pub struct QuantizedRows<'a> {
    pub(super) codes: CodeMatrix<'a>,
    pub(super) scoring: Scoring,
}

impl<'a> QuantizedRows<'a> {
    /// Borrow MinMax records for search under `metric`.
    ///
    /// Use `CosineNormalized` only for inputs normalized before compression.
    /// Ordinary cosine assigns distance one to a point with a negligible norm.
    ///
    /// # Errors
    ///
    /// Rejects empty inputs, more than `u32::MAX` rows, widths other than
    /// 1, 2, 4 or 8, encoded dimensions outside 1..=65,536, short records,
    /// inconsistent dimensions or code sums, and invalid coefficients.
    /// Rescale data if the sum of the absolute affine terms per coordinate
    /// exceeds `sqrt(f32::MAX / (8 * dim))` or a squared norm exceeds
    /// `f32::MAX / 4`.
    pub fn from_minmax<const B: usize>(
        records: rowmajor::Ref<'a, u8>,
        metric: Metric,
    ) -> ANNResult<Self> {
        let dim = minmax_dim(&records, B)?;
        let codes = CodeMatrix::new(records, MINMAX_HEADER, dim, B).map_err(code_error)?;
        let scorer = MinMax::new(metric, codes.bits(), codes.dim(), metadata(&codes)?)?;
        Ok(Self {
            codes,
            scoring: Scoring::MinMax(scorer),
        })
    }

    /// Borrow spherical data records, not query records.
    ///
    /// Use the quantizer that encoded the points. It determines the encoded
    /// dimension, distance metric and centroid correction.
    ///
    /// # Errors
    ///
    /// Rejects empty inputs, more than `u32::MAX` rows, widths other than
    /// 1, 2, 4 or 8, encoded dimensions outside 1..=65,536, short records,
    /// inconsistent code sums for non-centroids and nonfinite corrections.
    pub fn from_spherical<const B: usize>(
        records: rowmajor::Ref<'a, u8>,
        quantizer: &SphericalQuantizer,
    ) -> ANNResult<Self> {
        check_records(records.nrows(), B)?;
        let header = size_of::<DataMeta>();
        if records.ncols() < header {
            return Err(short_record(records.ncols(), header));
        }
        let codes =
            CodeMatrix::new(records, header, quantizer.output_dim(), B).map_err(code_error)?;
        let scorer = Spherical::new(quantizer, codes.bits(), metadata(&codes)?)?;
        Ok(Self {
            codes,
            scoring: Scoring::Spherical(scorer),
        })
    }

    /// Distance metric of the encoded points.
    pub fn metric(&self) -> Metric {
        self.scoring.metric()
    }

    /// Number of points.
    pub fn nrows(&self) -> usize {
        self.codes.nrows()
    }

    /// Dimension after the quantizer transform, before integer kernel padding.
    pub fn dimensions(&self) -> usize {
        self.codes.dim()
    }

    /// A spherical transform can change the dimension. Source validation
    /// must compare the input dimension, not the packed payload width.
    pub(super) fn source_dimensions(&self) -> usize {
        match &self.scoring {
            Scoring::Spherical(s) => s.input_dim,
            Scoring::MinMax(_) => self.dimensions(),
        }
    }
}

pub(super) fn check_point_count(rows: usize) -> ANNResult<()> {
    if rows == 0 {
        return Err(DatasetError::NoPoints.into());
    }
    if rows > u32::MAX as usize {
        return Err(DatasetError::TooManyPoints(rows).into());
    }
    Ok(())
}

fn minmax_dim(records: &impl Matrix<Element = u8>, bits: usize) -> ANNResult<usize> {
    check_records(records.nrows(), bits)?;
    MinMaxCompensation::read_dimension(records.row(0))
        .map_err(|MetaParseError::NotCanonical(stride)| short_record(stride, MINMAX_HEADER))
}

fn check_records(rows: usize, bits: usize) -> ANNResult<()> {
    check_point_count(rows)?;
    // The sum table needs complete codes in each byte.
    if !matches!(bits, 1 | 2 | 4 | 8) {
        return Err(unsupported_width(bits));
    }
    Ok(())
}

pub(super) fn unsupported_width(bits: usize) -> ANNError {
    ANNError::message(format!("unsupported PiPNN code width: {bits} bits"))
}

pub(super) fn dimension_too_large(dim: usize) -> ANNError {
    ANNError::message(format!(
        "PiPNN encoded dimension {dim} exceeds the integer kernel limit of {MAX_K}"
    ))
}

#[cold]
fn code_error(error: GemmError) -> ANNError {
    match error {
        GemmError::DimensionTooLarge(dim) => dimension_too_large(dim),
        GemmError::CodeStride {
            offset,
            bytes,
            stride,
        } => short_record(stride, offset + bytes),
        _ => ANNError::new(error),
    }
}

/// Read each header and sum the logical codes once, before any gathers.
fn metadata<M: bytemuck::Pod>(
    codes: &CodeMatrix<'_>,
) -> ANNResult<impl ExactSizeIterator<Item = (M, u32)>> {
    // A zero-length dot product is valid, but PiPNN needs at least one coordinate.
    if codes.dim() == 0 {
        return Err(DatasetError::NoDimensions.into());
    }
    // Dense codes start in the low bits. The final byte can contain
    // arbitrary high bits, which must not contribute to the code sum.
    let bits = codes.bits();
    let mask = (1 << bits) - 1;
    let sums: [u32; 256] = std::array::from_fn(|byte| {
        (0..8)
            .step_by(bits)
            .map(|shift| ((byte >> shift) & mask) as u32)
            .sum()
    });
    let last_mask = u8::MAX >> ((8 - codes.dim() * bits % 8) % 8);
    Ok(codes.records().map(move |(header, bytes)| {
        // Canonical headers need not be aligned after a padded record.
        let meta = bytemuck::pod_read_unaligned(header);
        let last = bytes.len() - 1;
        let sum = bytes[..last].iter().map(|&b| sums[b as usize]).sum::<u32>()
            + sums[(bytes[last] & last_mask) as usize];
        (meta, sum)
    }))
}

#[cold]
fn short_record(stride: usize, required: usize) -> ANNError {
    ANNError::message(format!(
        "quantized row stride {stride} is shorter than {required} bytes"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use diskann_quantization::{
        algorithms::transforms::{TargetDim, TransformKind},
        alloc::{GlobalAllocator, Poly},
        spherical::SupportedMetric,
    };
    use diskann_utils::views::rowmajor::MatrixMut;
    use half::f16;
    use rand::{SeedableRng, rngs::StdRng};
    use rstest::rstest;

    fn minmax_header() -> MinMaxCompensation {
        // The three codes [1, 2, 3] reconstruct [0.5, 1.0, 1.5].
        MinMaxCompensation {
            dim: 3,
            a: 0.5,
            b: 0.0,
            n: 3.0,
            norm_squared: 3.5,
        }
    }

    fn minmax_records(second: MinMaxCompensation) -> rowmajor::Owned<u8> {
        // Poison the unused nibble and the stride padding. The second header is unaligned.
        let mut records = rowmajor::Owned::from_element(2, 23, 0xff);
        for (row, header) in records.rows_mut().zip([minmax_header(), second]) {
            row[..20].copy_from_slice(bytemuck::bytes_of(&header));
            row[20..22].copy_from_slice(&[0x21, 0xf3]);
        }
        records
    }

    #[test]
    fn borrowed_minmax_keeps_the_original_payload_only() {
        let records = minmax_records(minmax_header());
        let payload = &records.row(1)[20..22];
        let address = payload.as_ptr();
        let rows = QuantizedRows::from_minmax::<4>(records.as_view(), Metric::L2).unwrap();
        assert_eq!(
            (rows.nrows(), rows.dimensions(), rows.codes.bits()),
            (2, 3, 4)
        );
        assert_eq!(rows.metric(), Metric::L2);
        assert_eq!(rows.source_dimensions(), 3);
        let (_, borrowed) = rows.codes.records().nth(1).unwrap();
        assert_eq!(borrowed, payload);
        assert_eq!(borrowed.as_ptr(), address);
    }

    #[test]
    fn unsupported_widths_fail_before_code_arithmetic() {
        let records = minmax_records(minmax_header());
        let view = records.as_view();
        assert!(QuantizedRows::from_minmax::<0>(view, Metric::L2).is_err());
        assert!(QuantizedRows::from_minmax::<3>(view, Metric::L2).is_err());
        assert!(QuantizedRows::from_minmax::<9>(view, Metric::L2).is_err());
    }

    #[test]
    fn empty_rows_fail_before_the_first_header_read() {
        let empty = rowmajor::Ref::try_from_data(&[][..], 0, 20).unwrap();
        let error = QuantizedRows::from_minmax::<4>(empty, Metric::L2).unwrap_err();
        assert_eq!(
            error.downcast_ref::<DatasetError>(),
            Some(&DatasetError::NoPoints)
        );
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn excessive_point_count_fails_before_allocating_corrections() {
        let count = u32::MAX as usize + 1;
        let records = rowmajor::Ref::try_from_data(&[][..], count, 0).unwrap();
        let error = QuantizedRows::from_minmax::<4>(records, Metric::L2).unwrap_err();
        assert_eq!(
            error.downcast_ref::<DatasetError>(),
            Some(&DatasetError::TooManyPoints(count))
        );
    }

    #[rstest]
    #[case::zero_stride(0, 20)]
    #[case::short_header(19, 20)]
    #[case::short_codes(21, 22)]
    fn truncated_minmax_records_report_the_required_bytes(
        #[case] stride: usize,
        #[case] need: usize,
    ) {
        let records = minmax_records(minmax_header());
        let view = rowmajor::Ref::try_from_data(&records.row(0)[..stride], 1, stride).unwrap();
        let error = QuantizedRows::from_minmax::<4>(view, Metric::L2).unwrap_err();
        let reason = format!("quantized row stride {stride} is shorter than {need} bytes");
        assert!(error.to_string().contains(&reason), "{error}");
    }

    #[rstest]
    #[case::zero(0)]
    #[case::above_kernel_bound(65_537)]
    #[case::max_header_dimension(u32::MAX)]
    fn invalid_logical_dimensions_fail_before_sizing_codes(#[case] dim: u32) {
        let header = MinMaxCompensation {
            dim,
            ..minmax_header()
        };
        let bytes = bytemuck::bytes_of(&header);
        let records = rowmajor::Ref::try_from_data(bytes, 1, bytes.len()).unwrap();
        let error = QuantizedRows::from_minmax::<8>(records, Metric::L2).unwrap_err();
        assert!(error.to_string().contains("dimension"), "{error}");
    }

    #[rstest]
    #[case::same_byte_count_different_dim(MinMaxCompensation { dim: 4, ..minmax_header() })]
    #[case::bad_sum(MinMaxCompensation { n: 2.0, ..minmax_header() })]
    #[case::negative_norm(MinMaxCompensation { norm_squared: -1.0, ..minmax_header() })]
    #[case::scale(MinMaxCompensation { a: f32::NAN, ..minmax_header() })]
    #[case::offset(MinMaxCompensation { b: f32::INFINITY, ..minmax_header() })]
    #[case::cross_term(MinMaxCompensation { n: f32::NEG_INFINITY, ..minmax_header() })]
    #[case::norm(MinMaxCompensation { norm_squared: f32::INFINITY, ..minmax_header() })]
    fn every_minmax_header_is_checked(#[case] bad: MinMaxCompensation) {
        let records = minmax_records(bad);
        let error = QuantizedRows::from_minmax::<4>(records.as_view(), Metric::L2).unwrap_err();
        assert!(error.to_string().contains("point 1"), "{error}");
    }

    fn spherical_quantizer() -> SphericalQuantizer {
        SphericalQuantizer::generate(
            Poly::broadcast(0.0, 3, GlobalAllocator).unwrap(),
            1.0,
            TransformKind::PaddingHadamard {
                target_dim: TargetDim::Natural,
            },
            SupportedMetric::Cosine,
            None,
            &mut StdRng::seed_from_u64(87),
            GlobalAllocator,
        )
        .unwrap()
    }

    #[test]
    fn spherical_uses_output_dimension_and_ignores_extra_bytes() {
        let mut records = rowmajor::Owned::from_element(1, 13, 0xfe);
        let header = DataMeta::new(0.25, -0.5, 10).unwrap();
        records.row_mut(0)[..6].copy_from_slice(bytemuck::bytes_of(&header));
        records.row_mut(0)[6..10].copy_from_slice(&[1, 2, 3, 4]);
        let view =
            QuantizedRows::from_spherical::<8>(records.as_view(), &spherical_quantizer()).unwrap();
        assert_eq!(
            (view.nrows(), view.dimensions(), view.metric()),
            (1, 4, Metric::Cosine)
        );
        assert_eq!(view.source_dimensions(), 3);
        let (_, payload) = view.codes.records().next().unwrap();
        assert_eq!(payload, &[1, 2, 3, 4]);
        assert_eq!(payload.as_ptr(), records.row(0)[6..].as_ptr());
    }

    #[rstest]
    #[case::short_header(5, DataMeta::default())]
    #[case::short_payload(9, DataMeta::default())]
    #[case::bad_sum(10, DataMeta { bit_sum: 1, ..DataMeta::default() })]
    #[case::correction(10, DataMeta { inner_product_correction: f16::INFINITY, ..DataMeta::default() })]
    #[case::metric_term(10, DataMeta { metric_specific: f16::NAN, ..DataMeta::default() })]
    fn invalid_spherical_records_are_rejected(#[case] stride: usize, #[case] meta: DataMeta) {
        let mut bytes = [0; 10];
        bytes[..6].copy_from_slice(bytemuck::bytes_of(&meta));
        let records = rowmajor::Ref::try_from_data(&bytes[..stride], 1, stride).unwrap();
        assert!(QuantizedRows::from_spherical::<8>(records, &spherical_quantizer()).is_err());
    }
}
