/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use diskann_utils::views::rowmajor;
use diskann_wide::{SIMDVector, arch::Scalar};
use rand::{Rng, SeedableRng, rngs::StdRng};

use super::*;
use crate::multi_vector::BlockTransposed;

/// Use independent, dense vectors for the reference. In particular, an incorrect
/// panel stride must not move the same column in both the product and the oracle.
fn check_matrix<A: IntegerGemm>(arch: A, m: usize, n: usize, k: usize) {
    let mut rng = StdRng::seed_from_u64(0x297d_e482_c155_a611);
    let left: Vec<i8> = (0..m * k).map(|_| rng.random()).collect();
    let right: Vec<i8> = (0..n * k).map(|_| rng.random()).collect();
    let unsigned: Vec<_> = right.iter().map(|&x| (x as u8) ^ 0x80).collect();

    let mut rows = vec![[0; 4]; m * k.div_ceil(4)];
    for (src, dst) in left
        .chunks_exact(k)
        .zip(rows.as_flattened_mut().chunks_mut(k.next_multiple_of(4)))
    {
        dst[..k].copy_from_slice(src);
    }
    let columns = rowmajor::Ref::try_from_data(&unsigned, n, k).unwrap();
    let packed = BlockTransposed::<u8, 16, 4>::try_from_matrix_view(columns).unwrap();
    let panels = packed.as_slice().as_chunks::<64>().0;
    let mixed = Gemm::new(m, n, k, &rows, panels).unwrap();
    let signed = mixed.with_signed_panels();

    let mut raw = vec![i32::MIN; m * n];
    let mut corrected = vec![i32::MIN; m * n];
    mixed.write(arch, &mut raw).unwrap();
    signed.write(arch, &mut corrected).unwrap();

    for (r, a) in left.chunks_exact(k).enumerate() {
        for c in 0..n {
            let mut expected_raw = 0i64;
            let mut expected_signed = 0i64;
            for (d, &x) in a.iter().enumerate() {
                expected_raw += i64::from(x) * i64::from(unsigned[c * k + d]);
                expected_signed += i64::from(x) * i64::from(right[c * k + d]);
            }
            let context = (arch, m, n, k, r, c);
            assert_eq!(i64::from(raw[r * n + c]), expected_raw, "raw {context:?}");
            assert_eq!(
                i64::from(corrected[r * n + c]),
                expected_signed,
                "signed {context:?}"
            );
        }
    }
}

fn check_backend<A: IntegerGemm>(arch: A) {
    // Exercise every row and panel specialization, including both tails at
    // nonzero tile origins. Vary K independently of the output dimensions.
    for r in 1..=6 {
        for p in 1..=4 {
            check_matrix(arch, r, 16 * p, r + p);
        }
    }
    for (m, n, k) in [
        (1, 1, 1),
        (5, 15, 3),
        (6, 17, 4),
        (7, 31, 5),
        (11, 33, 7),
        (12, 63, 8),
        (13, 65, 9),
        (8, 97, 37),
    ] {
        check_matrix(arch, m, n, k);
    }

    // Every adjacent pair exceeds i16 in magnitude. A saturating pair sum
    // on V3 would lose information before widening, even for one quad.
    let quads = if cfg!(miri) { 1 } else { MAX_K / 4 };
    let mut rows = vec![[i8::MIN; 4]; 2 * quads];
    rows[quads..].fill([i8::MAX; 4]);
    let panels = vec![[u8::MAX; 64]; quads];
    let products = arch.run(|| product_tile::<_, 2, 1>(arch, &rows, &panels, quads));
    let k = (4 * quads) as i32;
    assert_eq!(products[0][0].to_array(), [-128 * 255 * k; 16], "{arch:?}");
    assert_eq!(products[1][0].to_array(), [127 * 255 * k; 16], "{arch:?}");
    let mut signed = [0; 2];
    Gemm::new(2, 1, k as usize, &rows, &panels)
        .unwrap()
        .with_signed_panels()
        .write(arch, &mut signed)
        .unwrap();
    assert_eq!(signed, [-128 * 127 * k, 127 * 127 * k], "{arch:?}");
}

#[test]
fn scalar_matches_dense_dots() {
    check_backend(Scalar::new());
}

#[cfg(target_arch = "x86_64")]
#[test]
fn v3_matches_dense_dots_without_saturating_byte_pairs() {
    if let Some(arch) = diskann_wide::arch::x86_64::V3::new_checked() {
        check_backend(arch);
    } else {
        eprintln!("V3 unavailable; backend not executed");
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn v3_visits_one_panel_for_each_four_row_block_and_tail() {
    use diskann_wide::arch::x86_64::V3;
    let Some(arch) = V3::new_checked() else {
        eprintln!("V3 unavailable; traversal not executed");
        return;
    };

    #[derive(Default)]
    struct Visits(Vec<(usize, usize, usize, usize)>);
    impl Epilogue<V3> for Visits {
        fn apply<const R: usize, const P: usize>(
            &mut self,
            _: V3,
            row: usize,
            col: usize,
            valid: usize,
            products: [[<V3 as diskann_wide::Architecture>::i32x16; P]; R],
        ) {
            assert_eq!(P, 1);
            for values in products {
                assert_eq!(values[0].to_array(), [-128 * 255 * 4; 16]);
            }
            self.0.push((row, col, R, valid));
        }
    }

    // Both the full tile and the two tails use bytes that would saturate maddubs.
    let rows = [[-128; 4]; 7];
    let panels = [[255; 64]; 2];
    let mut visits = Visits::default();
    Gemm::new(7, 17, 4, &rows, &panels)
        .unwrap()
        .run(arch, &mut visits);
    assert_eq!(
        visits.0,
        [(0, 0, 4, 16), (0, 16, 4, 1), (4, 0, 3, 16), (4, 16, 3, 1)]
    );
}

#[cfg(target_arch = "x86_64")]
#[test]
fn v4_matches_dense_dots() {
    if let Some(arch) = diskann_wide::arch::x86_64::V4::new_checked_miri() {
        check_backend(arch);
    } else {
        eprintln!("V4 unavailable; backend not executed");
    }
}

#[cfg(target_arch = "aarch64")]
#[test]
fn neon_matches_dense_dots() {
    if let Some(arch) = diskann_wide::arch::aarch64::Neon::new_checked() {
        check_backend(arch);
    } else {
        eprintln!("Neon unavailable; backend not executed");
    }
}

mod product_tile_tests {
    use super::*;

    #[test]
    fn product_ignores_suffix_and_respects_panel_and_row_origins() {
        let rows = [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 2, 0],
            [0, 0, 0, -1],
            [127; 4],
        ];
        let panels = [[1; 64], [2; 64], [3; 64], [5; 64], [255; 64]];
        let tile = product_tile::<_, 2, 2>(Scalar::new(), &rows, &panels, 2);
        let scores = tile.map(|r| r.map(SIMDVector::to_array));
        assert_eq!(scores, [[[3; 16], [8; 16]], [[0; 16], [1; 16]]]);
    }

    #[test]
    #[should_panic(expected = "too many quads")]
    fn excessive_k_is_rejected_before_multiplying_lengths() {
        let _ = product_tile::<_, 6, 4>(Scalar::new(), &[], &[], usize::MAX);
    }

    #[test]
    #[should_panic(expected = "expected 2 rows of 2 quads")]
    fn missing_last_row_quad_is_rejected() {
        let _ = product_tile::<_, 2, 1>(Scalar::new(), &[[0; 4]; 3], &[[0; 64]; 2], 2);
    }

    #[test]
    #[should_panic(expected = "expected 2 panels of 2 quads")]
    fn missing_last_panel_quad_is_rejected() {
        let _ = product_tile::<_, 1, 2>(Scalar::new(), &[[0; 4]; 2], &[[0; 64]; 3], 2);
    }
}

mod gemm_tests {
    use super::*;

    #[test]
    fn signed_epilogue_reduces_only_valid_columns_in_order() {
        struct Best {
            winners: [(i32, usize); 7],
            next: [usize; 7],
        }
        impl<A: IntegerGemm> Epilogue<A> for Best {
            fn apply<const R: usize, const P: usize>(
                &mut self,
                _: A,
                row: usize,
                col: usize,
                valid: usize,
                products: [[A::i32x16; P]; R],
            ) {
                for (r, panels) in products.iter().enumerate() {
                    let i = row + r;
                    assert_eq!(self.next[i], col);
                    self.next[i] += valid;
                    for (j, score) in panels
                        .iter()
                        .flat_map(|p| p.to_array())
                        .take(valid)
                        .enumerate()
                    {
                        self.winners[i] = self.winners[i].max((score, col + j));
                    }
                }
            }
        }

        // Columns range from -10 to 54. Padding would win with +127 if the
        // last panel were treated as full. K padding in the rows is zero.
        let rows = [-1, 1, 2, 3, 4, 5, 6].map(|x| [x, 0, 0, 0]);
        let mut panels = [[255; 64]; 5];
        for c in 0..65 {
            panels[c / 16][4 * (c % 16)] = (118 + c) as u8;
        }
        let mut best = Best {
            winners: [(i32::MIN, 0); 7],
            next: [0; 7],
        };
        Gemm::new(7, 65, 1, &rows, &panels)
            .unwrap()
            .with_signed_panels()
            .run(Scalar::new(), &mut best);
        assert_eq!(best.next, [65; 7]);
        assert_eq!(
            best.winners,
            [
                (10, 0),
                (54, 64),
                (108, 64),
                (162, 64),
                (216, 64),
                (270, 64),
                (324, 64)
            ]
        );
    }

    #[test]
    fn zero_k_overwrites_all_products_and_empty_outputs_are_noops() {
        let mut out = [42; 2 * 17];
        Gemm::new(2, 17, 0, &[], &[])
            .unwrap()
            .with_signed_panels()
            .write(Scalar::new(), &mut out)
            .unwrap();
        assert_eq!(out, [0; 2 * 17]);
        Gemm::new(0, 1, 4, &[], &[[0; 64]])
            .unwrap()
            .write(Scalar::new(), &mut [])
            .unwrap();
        Gemm::new(1, 0, 4, &[[0; 4]], &[])
            .unwrap()
            .write(Scalar::new(), &mut [])
            .unwrap();
    }

    #[test]
    fn checked_extents_reject_overflow_before_accessing_operands() {
        assert_eq!(
            Gemm::new(1, 1, MAX_K + 1, &[], &[]).unwrap_err(),
            GemmError::DimensionTooLarge(MAX_K + 1)
        );
        assert_eq!(
            Gemm::new(usize::MAX, 1, 5, &[], &[]).unwrap_err(),
            GemmError::ShapeOverflow
        );
        assert_eq!(
            Gemm::new(1, usize::MAX, MAX_K, &[], &[]).unwrap_err(),
            GemmError::ShapeOverflow
        );
        assert_eq!(
            Gemm::new(usize::MAX, 2, 0, &[], &[]).unwrap_err(),
            GemmError::ShapeOverflow
        );
    }

    #[test]
    fn checked_operands_reject_wrong_strides_and_nonzero_row_padding() {
        let rows = [[0; 4]; 4];
        let panels = [[0; 64]; 4];
        assert_eq!(
            Gemm::new(2, 17, 5, &rows[..3], &panels).unwrap_err(),
            GemmError::RowLength {
                expected: 4,
                actual: 3
            }
        );
        assert_eq!(
            Gemm::new(2, 17, 5, &rows, &panels[..3]).unwrap_err(),
            GemmError::PanelLength {
                expected: 4,
                actual: 3
            }
        );
        let mut rows = rows;
        rows[3][1] = 1;
        assert_eq!(
            Gemm::new(2, 17, 5, &rows, &panels).unwrap_err(),
            GemmError::RowPadding(1)
        );
    }

    #[test]
    fn incorrect_output_size_does_not_modify_destination() {
        let gemm = Gemm::new(2, 1, 4, &[[1; 4]; 2], &[[255; 64]]).unwrap();
        let mut output = [91];
        assert_eq!(
            gemm.write(Scalar::new(), &mut output),
            Err(GemmError::OutputLength {
                expected: 2,
                actual: 1
            })
        );
        assert_eq!(output, [91]);
    }
}
