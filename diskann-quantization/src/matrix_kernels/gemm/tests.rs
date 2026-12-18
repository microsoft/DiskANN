/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use super::*;
use crate::{
    integer::{Epilogue, Gemm},
    matrix_kernels::contraction::{ByteQuads, WordPairs},
    multi_vector::BlockTransposed,
};
use diskann_utils::views::rowmajor::{self, Matrix};
use diskann_wide::{SIMDVector, arch::Scalar};

// Compare with conversion before transposition. A zero in the logical
// input must become 128 on the byte path. A padding byte must stay zero.
#[test]
fn store_packs_converts_only_live_coordinates() {
    fn check<T: Copy + Default + Eq + std::fmt::Debug, const MR: usize, const PACK: usize>(
        convert: impl Fn(i8) -> T,
    ) {
        for m in [0, 1, MR - 1, MR, MR + 1] {
            for k in [0, 1, PACK - 1, PACK, PACK + 1, 2 * PACK - 1] {
                let input = rowmajor::Owned::from_fn(m, k, |rc| {
                    [0, -1, i8::MIN, i8::MAX, 1][(rc.row + rc.col) % 5]
                });
                let converted = input.try_map(|&x| convert(x)).unwrap();
                let expected =
                    BlockTransposed::<T, MR, PACK>::try_from_matrix_view(converted.as_view())
                        .unwrap();
                let mut packed = BlockTransposed::<T, MR, PACK>::try_new(m, k).unwrap();
                for (i, row) in input.rows().enumerate() {
                    store_packs(&mut packed, i, row, &convert);
                }
                assert_eq!(packed.as_slice(), expected.as_slice(), "{m} rows, K={k}");
            }
        }
    }
    check::<i16, 16, 2>(i16::from);
    check::<u8, 32, 4>(|x| (x as u8) ^ 0x80);
}

struct Trace(Vec<(usize, usize)>, Vec<[i32; 16]>);

impl Epilogue<Scalar> for Trace {
    fn apply<const R: usize, const P: usize>(
        &mut self,
        _: Scalar,
        row: usize,
        col: usize,
        valid: usize,
        products: [[<Scalar as diskann_wide::Architecture>::i32x16; P]; R],
    ) {
        assert_eq!((P, col, valid), (1, 0, 13));
        self.0.push((row, R));
        self.1.extend(products.map(|p| p[0].to_array()));
    }
}

// Only the query panel has padding. A partial document pack must not
// read the first coordinate of the next row.
fn check<const NR: usize, const PACK: usize, D>(m: usize, k: usize)
where
    D: Dot<Scalar, 16, PACK, Acc = <Scalar as diskann_wide::Architecture>::i32x16>,
    D::AElem: From<u8> + Default,
    D::BElem: From<i8> + Default,
{
    let x = |r: usize, d: usize| {
        if r < 13 {
            ((r * 53 + d * 17) % 256) as u8
        } else {
            0
        }
    };
    let y = |r: usize, d: usize| ((r * 37 + d * 19) % 256) as i8;
    let cols: Vec<_> = (0..13 * k)
        .map(|i| D::AElem::from(x(i / k, i % k)))
        .collect();
    let rows = rowmajor::Owned::from_fn(m, k, |at| D::BElem::from(y(at.row, at.col)));
    let cols = BlockTransposed::<_, 16, PACK>::try_from_matrix_view(
        rowmajor::Ref::try_from_data(&cols, 13, k).unwrap(),
    )
    .unwrap();
    let mut trace = Trace(Vec::new(), Vec::new());
    let product = Gemm::<_, Panel<_, NR>>::from_panel(
        Padded::<Scalar, D, 16, PACK>(groups(&cols)),
        rows.as_view(),
        13,
    );
    product.run(Scalar::new(), &mut trace);
    assert_eq!(
        trace.0,
        (0..m)
            .step_by(NR)
            .map(|r| (r, NR.min(m - r)))
            .collect::<Vec<_>>()
    );
    assert_eq!(trace.1.len(), m);
    for (row, got) in trace.1.into_iter().enumerate() {
        assert_eq!(
            got,
            std::array::from_fn(|c| (0..k)
                .map(|d| i32::from(y(row, d)) * i32::from(x(c, d)))
                .sum::<i32>())
        );
    }
}

#[test]
fn prepared_panels_deliver_complete_products_at_each_tail() {
    for m in 0..=17 {
        for k in [0, 1, 2, 3, 4, 5] {
            check::<8, 4, ByteQuads>(m, k);
        }
    }
    for m in 1..=9 {
        for k in [0, 1, 2, 3, 4, 5] {
            check::<4, 2, WordPairs>(m, k);
        }
    }
    check::<2, 4, ByteQuads>(3, 7);
}
