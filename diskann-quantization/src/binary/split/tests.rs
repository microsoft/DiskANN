/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use super::{F16Codec, SignSplitStorage, SplitError};
use crate::{
    binary::QueryWeightedHamming,
    bits::{Binary, BitSlice},
    distances::Hamming,
    minmax::{MinMax8Codec, MinMaxCompensation},
};
use ::half::f16;
use diskann_vector::PureDistanceFunction;

fn row(a: f32, b: f32, values: &[u8]) -> Vec<u8> {
    let meta = MinMaxCompensation {
        dim: values.len() as u32,
        a,
        b,
        n: 15.5,
        norm_squared: 0.625,
    };
    let mut r = bytemuck::bytes_of(&meta).to_vec();
    r.extend_from_slice(values);
    r
}
fn check_signs<C: super::SignSplitCodec>(store: &SignSplitStorage<C>, id: usize, coords: &[f32]) {
    let bits = store.signature(id).unwrap();
    let mut expected = vec![0u8; coords.len().div_ceil(8)];
    for (i, &v) in coords.iter().enumerate() {
        expected[i / 8] |= u8::from(v > 0.) << (i % 8);
    }
    let reference = BitSlice::<1, Binary>::new(&expected[..], coords.len()).unwrap();
    assert_eq!(Hamming::evaluate(bits, reference).unwrap().into_inner(), 0);
    assert_eq!(
        QueryWeightedHamming::new(coords)
            .unwrap()
            .distance(bits)
            .unwrap(),
        0
    );
}
#[test]
fn roundtrip_with_partial_bytes_and_multiple_overflows() {
    for dim in (1..=529).chain([768, 896, 1024, 1536, 4097]) {
        let mut store = SignSplitStorage::new(MinMax8Codec, dim, 1).unwrap();
        let values: Vec<_> = (0..dim).map(|i| ((i * 103 + 11) % 256) as u8).collect();
        let mut expected = Vec::new();
        for (a, b) in [
            (1., -127.),
            (0.25, -32.5),
            (1., 0.),
            (0., 1.),
            (1., -300.),
            (0.1, -12.3),
            (-1., 88.),
        ] {
            let r = row(a, b, &values);
            let id = store.push(&r).unwrap();
            assert_eq!(id, expected.len());
            let logical: Vec<_> = values.iter().map(|&x| f32::from(x) * a + b).collect();
            check_signs(&store, id, &logical);
            expected.push(r);
        }
        assert!(store.overflow_rows() >= 3);
        assert_eq!(
            store.storage_bytes(),
            expected.len() * (dim + 20) + store.overflow_rows() * (dim.div_ceil(8) + 8)
        );
        store.shrink_to_fit();
        assert_eq!(store.capacity_bytes(), store.storage_bytes());
        let mut buf = vec![0; store.row_len()];
        for (i, r) in expected.iter().enumerate().rev() {
            store.decode_into(i, &mut buf).unwrap();
            assert_eq!(&buf, r);
        }
    }
}
#[test]
fn magnitude_digits_and_reserved_tag() {
    let mut s = SignSplitStorage::new(MinMax8Codec, 32, 4).unwrap();
    for (count, spill) in [(15, 0), (16, 1), (17, 2), (0, 2)] {
        let mut x = [130u8; 32];
        x[..count].fill(0);
        let r = row(1., -130., &x);
        let id = s.push(&r).unwrap();
        let mut out = [0; 52];
        s.decode_into(id, &mut out).unwrap();
        assert_eq!(&out[..], &r);
        assert_eq!(s.overflow_rows(), spill);
    }
    // The first digit is least significant, including zero-valued 127 markers.
    let mut x = [130u8; 32];
    x[1] = 3;
    x[6] = 0;
    x[8] = 2;
    x[28] = 1;
    let r = row(1., -130., &x);
    let id = s.push(&r).unwrap();
    let mut out = [0; 52];
    s.decode_into(id, &mut out).unwrap();
    assert_eq!(&out[..], &r);
    assert_eq!(s.overflow_rows(), 2);
}
#[test]
fn half_all_finite_patterns_including_signed_zero() {
    let values: Vec<_> = (0..=u16::MAX)
        .map(f16::from_bits)
        .filter(|x| x.is_finite())
        .collect();
    for dim in [1, 2, 7, 8, 9, 31, 32, 33, 77, 256, 384, 896, values.len()] {
        let mut s = SignSplitStorage::new(F16Codec, dim, 1).unwrap();
        let mut buf = vec![f16::ZERO; dim];
        for (i, r) in values
            .chunks_exact(dim)
            .take(if dim == values.len() { 1 } else { 5 })
            .enumerate()
        {
            s.push(r).unwrap();
            s.decode_into(i, &mut buf).unwrap();
            assert_eq!(
                bytemuck::cast_slice::<_, u16>(r),
                bytemuck::cast_slice::<_, u16>(&buf)
            );
            check_signs(&s, i, &r.iter().map(|x| x.to_f32()).collect::<Vec<_>>());
        }
        assert_eq!(s.storage_bytes(), 2 * dim * s.len());
        assert_eq!(s.overflow_rows(), 0);
    }
}
#[test]
fn errors_do_not_publish_partial_rows() {
    assert!(SignSplitStorage::new(F16Codec, 0, 0).is_err());
    assert!(SignSplitStorage::new(MinMax8Codec, usize::MAX, 2).is_err());
    assert!(SignSplitStorage::new(F16Codec, 32, usize::MAX).is_err());
    let mut s = SignSplitStorage::new(F16Codec, 2, 0).unwrap();
    assert!(s.is_empty());
    for x in [f16::INFINITY, f16::NEG_INFINITY, f16::NAN] {
        assert!(s.push(&[f16::ONE, x]).is_err());
    }
    assert_eq!(s.storage_bytes(), 0);
    assert_eq!(s.push(&[f16::ZERO, f16::NEG_ZERO]).unwrap(), 0);
    assert!(s.signature(usize::MAX).is_none());
    assert!(matches!(
        s.decode_into(1, &mut [f16::ZERO; 2]),
        Err(SplitError::Index(1))
    ));
    assert!(s.decode_into(0, &mut []).is_err());
    let mut x = SignSplitStorage::new(MinMax8Codec, 1, 1).unwrap();
    assert!(x.push(&[]).is_err());
    assert!(x.push(&row(f32::NAN, 0., &[2])).is_err());
    let mut bad = row(1., 0., &[2]);
    bad[..4].fill(0);
    assert!(x.push(&bad).is_err());
    assert!(x.is_empty());
}

#[test]
fn signed_zero_and_padding_can_share_the_final_byte() {
    for dim in 1..=520 {
        let input: Vec<_> = (0..dim)
            .map(|i| match i % 4 {
                0 => f16::ZERO,
                1 => f16::NEG_ZERO,
                2 => f16::MAX,
                _ => f16::MIN,
            })
            .collect();
        let mut store = SignSplitStorage::new(F16Codec, dim, 1).unwrap();
        store.push(&input).unwrap();
        let mut row = vec![f16::ONE; dim];
        store.decode_into(0, &mut row).unwrap();
        assert!(
            row.iter()
                .zip(&input)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        check_signs(
            &store,
            0,
            &input.iter().map(|v| v.to_f32()).collect::<Vec<_>>(),
        );
    }
}

#[test]
fn minmax_markers_cross_blocks_and_overflow() {
    for dim in [
        63usize, 64, 65, 127, 223, 255, 256, 257, 383, 384, 511, 512, 513, 767, 768, 769, 896,
        1537, 4097,
    ] {
        let mut store = SignSplitStorage::new(MinMax8Codec, dim, 8).unwrap();
        let mut check = |z: u8, codes: &[u8], spill: bool| {
            let original = row(1., -f32::from(z), codes);
            let before = store.overflow_rows();
            let id = store.push(&original).unwrap();
            assert_eq!(store.overflow_rows(), before + usize::from(spill));
            let mut out = vec![0; store.row_len()];
            store.prefetch(id);
            store.decode_into(id, &mut out).unwrap();
            assert_eq!(out, original, "dim={dim} z={z}");
        };
        let boundary = dim - dim.div_ceil(8);
        for z in [124u8, 130] {
            let mut codes = vec![z; dim];
            // Zero digits before, between and after nonzero digits, across
            // both SIMD blocks and the first transposed coordinate.
            for (i, digit) in [
                (0, 0),
                (31, 3),
                (32, 0),
                (boundary - 1, 1),
                (boundary, 2),
                (dim - 1, 0),
            ] {
                codes[i] = if z > 127 { 3 - digit } else { 252 + digit };
            }
            check(z, &codes, false);
            codes[dim - 1] = if z > 127 { 0 } else { 255 };
            check(z, &codes, false);
        }
        let extremes: Vec<_> = (0..dim).map(|i| if i % 2 == 0 { 0 } else { 255 }).collect();
        check(127, &extremes, false);
        let mut codes = vec![130; dim];
        codes[..15].fill(0);
        check(130, &codes, false);
        codes[dim - 1] = 0;
        check(130, &codes, true);
        assert_eq!(store.overflow_bytes(), dim.div_ceil(8) + 8);
        store.prefetch(usize::MAX);
    }
}
