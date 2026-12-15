/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use diskann_utils::views::rowmajor;
use diskann_wide::{SIMDVector, arch::Scalar};

use super::*;

// The reference never reads either packed operand. Include the largest
// code in the first lane and unaligned payloads with dirty tail bits.
fn input(bits: usize, k: usize, count: usize) -> (Vec<u8>, Vec<Vec<u8>>) {
    let stride = (k * bits).div_ceil(8) + 3;
    let mut records = vec![0xff; stride * count];
    let mask = u8::MAX >> (8 - bits);
    let mut expected = Vec::new();
    for (i, bytes) in records.chunks_exact_mut(stride).enumerate() {
        let mut row = Vec::new();
        for j in 0..k {
            let x = if i == 0 {
                mask
            } else {
                ((i * 37 + j * 17) as u8) & mask
            };
            let byte = &mut bytes[1 + j * bits / 8];
            let shift = j * bits % 8;
            *byte = (*byte & !(mask << shift)) | (x << shift);
            row.push(x);
        }
        expected.push(row);
    }
    (records, expected)
}

fn codes(data: &[u8], bits: usize, k: usize) -> CodeMatrix<'_> {
    let stride = (k * bits).div_ceil(8) + 3;
    let matrix = rowmajor::Ref::try_from_data(data, data.len() / stride, stride).unwrap();
    CodeMatrix::new(matrix, 1, k, bits).unwrap()
}

// Exercise both the dense automatic dispatch and an explicitly selected
// epilogue. A padded lane or duplicate visit must not appear in the trace.
struct Trace {
    n: usize,
    dots: Vec<Option<u32>>,
    next: usize,
    column: usize,
}

impl<A: IntegerGemm> Epilogue<A, A::u32x16> for Trace {
    fn apply<const R: usize, const P: usize>(
        &mut self,
        _: A,
        row: usize,
        col: usize,
        valid: usize,
        products: [[A::u32x16; P]; R],
    ) {
        assert_eq!((row, col), (self.next, self.column));
        assert_eq!(valid, (self.n - col).min(P * LANES));
        for (i, groups) in products.into_iter().enumerate() {
            for (j, dot) in groups
                .into_iter()
                .flat_map(|x| x.to_array())
                .take(valid)
                .enumerate()
            {
                assert!(
                    self.dots[(row + i) * self.n + col + j]
                        .replace(dot)
                        .is_none()
                );
            }
        }
        self.column += valid;
    }

    fn finish_rows(&mut self, _: A, first: usize, count: usize) {
        assert_eq!(self.next, first);
        assert_eq!(self.column, self.n);
        self.next += count;
        self.column = 0;
    }
}

fn check_product(left: usize, right: usize, k: usize, m: usize, n: usize) {
    let (a, x) = input(left, k, m);
    let (b, y) = input(right, k, n);
    let mut rows = Rows::default();
    let mut columns = Columns::default();
    rows.pack(codes(&a, left, k), &(0..m as u32).collect::<Vec<_>>())
        .unwrap();
    columns
        .pack(codes(&b, right, k), &(0..n as u32).collect::<Vec<_>>())
        .unwrap();
    let product = Gemm::from_codes(&rows, &columns).unwrap();
    let mut dense = vec![u32::MAX; m * n];
    product.write_unsigned(&mut dense).unwrap();
    let mut trace = Trace {
        n,
        dots: vec![None; m * n],
        next: 0,
        column: 0,
    };
    product.run(Scalar::new(), &mut trace);
    assert_eq!(trace.next, if n == 0 { 0 } else { m });
    for (i, row) in x.iter().enumerate() {
        for (j, col) in y.iter().enumerate() {
            let dot = row
                .iter()
                .zip(col)
                .map(|(&r, &c)| u64::from(r) * u64::from(c))
                .sum::<u64>();
            let expected = u32::try_from(dot).unwrap();
            assert_eq!(
                dense[i * n + j],
                expected,
                "{left} × {right}, K={k}, ({i},{j})"
            );
            assert_eq!(trace.dots[i * n + j], Some(expected));
        }
    }
}

#[test]
fn logical_dots_cover_mixed_widths_and_block_boundaries() {
    for a in [1, 2, 4, 8] {
        for b in [1, 2, 4, 8] {
            check_product(a, b, 5, 1, 3);
        }
    }
    for (m, n, k) in [
        (0, 1, 7),
        (1, 0, 1),
        (7, 17, 0),
        (4, 15, 3),
        (5, 16, 4),
        (6, 63, 31),
        (7, 64, 32),
        (13, 65, 33),
    ] {
        check_product(8, 8, k, m, n);
    }
}

#[test]
#[cfg(not(miri))]
fn logical_dot_carries_past_the_signed_limit_and_widens_before_saturation() {
    check_product(8, 8, MAX_K, 2, 2);
    check_product(8, 4, MAX_K, 1, 2);
    // A 4-bit pair can contribute 450. The 73rd quad requires a new
    // narrow accumulator even though every individual pair still fits.
    for quads in [71, 72, 73, 143, 144, 145] {
        check_product(4, 4, quads * 4, 5, 17);
    }
}

#[test]
fn window_rebases_corrections_and_clips_the_diagonal() {
    let mut rows = Rows::default();
    let mut columns = Columns::default();
    let (values, plain) = input(8, 7, 35);
    let matrix = codes(&values, 8, 7);
    let ids: Vec<_> = (0..35).collect();
    rows.pack(matrix, &ids).unwrap();
    columns.pack(matrix, &ids).unwrap();
    let product = Gemm::from_codes(&rows, &columns).unwrap();
    let view = product.window(3..22, 16..35).lower_triangle();
    let mut output = vec![u32::MAX; 19 * 19];
    view.write_unsigned(&mut output).unwrap();
    for (i, row) in output.chunks_exact(19).enumerate() {
        for (j, &v) in row.iter().enumerate() {
            if j > i {
                assert_eq!(v, u32::MAX);
            } else {
                let expected: u32 = plain[3 + i]
                    .iter()
                    .zip(&plain[16 + j])
                    .map(|(&r, &c)| u32::from(r) * u32::from(c))
                    .sum();
                assert_eq!(v, expected, "{i}, {j}");
            }
        }
    }
}

#[test]
fn logical_mismatch_is_not_hidden_by_equal_padded_strides() {
    let (x, _) = input(8, 3, 1);
    let (y, _) = input(8, 4, 1);
    let mut rows = Rows::default();
    let mut columns = Columns::default();
    rows.pack(codes(&x, 8, 3), &[0]).unwrap();
    columns.pack(codes(&y, 8, 4), &[0]).unwrap();
    assert_eq!(
        Gemm::from_codes(&rows, &columns).unwrap_err(),
        GemmError::UnequalDimensions {
            rows: 3,
            columns: 4
        }
    );
    rows.pack(codes(&y, 8, 4), &[0]).unwrap();
    let mut dst = [7, 8];
    assert_eq!(
        Gemm::from_codes(&rows, &columns)
            .unwrap()
            .write_unsigned(&mut dst),
        Err(GemmError::OutputLength {
            expected: 1,
            actual: 2
        })
    );
    assert_eq!(dst, [7, 8]);
}
