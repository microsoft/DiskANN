/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use super::*;

// All 17 rotations occur in the gather. Thus every byte position, including
// the last, has both an all-ones and an all-zeros sample. ID 0 occurs twice.
const BYTES: [u8; 17] = [
    0x00, 0xff, 0x80, 0x7f, 0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0x55, 0xaa, 0x81, 0xfe,
    0x12,
];
const IDS: [u32; 18] = [16, 0, 8, 7, 3, 15, 1, 9, 6, 14, 12, 13, 2, 11, 4, 10, 5, 0];

// Use a leading offset and trailing bytes unrelated to the code format.
const OFFSET: usize = 5;

fn records(dim: usize, bits: usize) -> rowmajor::Owned<u8> {
    let stride = OFFSET + (dim * bits).div_ceil(8) + 3;
    rowmajor::Owned::from_fn(BYTES.len(), stride, |rc| {
        BYTES[(rc.row + rc.col) % BYTES.len()]
    })
}

fn field(bytes: &[u8], bits: usize, d: usize) -> u8 {
    let bit = d * bits;
    (bytes[bit / 8] >> (bit % 8)) & (u8::MAX >> (8 - bits))
}

fn check_layout(
    records: rowmajor::Ref<'_, u8>,
    dim: usize,
    bits: usize,
    ids: &[u32],
    rows: &mut Rows,
    columns: &mut Columns,
) {
    // Index the original records directly. A bad payload offset in the
    // view must not move the expected answers along with the operands.
    let quads = dim.div_ceil(4);
    let mut expected_rows = vec![[0; 4]; ids.len() * quads];
    let mut expected_columns = vec![[0; 64]; ids.len().div_ceil(16) * quads];
    let mut expected_bias = if bits == 8 {
        vec![[0u32; 16]; ids.len().div_ceil(16)]
    } else {
        Vec::new()
    };
    for (i, &id) in ids.iter().enumerate() {
        let bytes = &records.row(id as usize)[OFFSET..];
        for d in 0..dim {
            let value = field(bytes, bits, d);
            expected_rows[i * quads + d / 4][d % 4] = if bits == 8 {
                expected_bias[i / 16][i % 16] += 128 * u32::from(value);
                (i16::from(value) - 128) as i8
            } else {
                value as i8
            };
            expected_columns[i / 16 * quads + d / 4][4 * (i % 16) + d % 4] = value;
        }
    }

    let codes = CodeMatrix::new(records, OFFSET, dim, bits).unwrap();
    rows.pack(codes, ids).unwrap();
    columns.pack(codes, ids).unwrap();
    let shape = (ids.len(), dim, bits);
    assert_eq!((rows.len(), rows.dim, rows.bits), shape);
    assert_eq!((columns.len(), columns.dim, columns.bits), shape);
    assert_eq!(rows.codes, expected_rows, "rows: {shape:?}");
    assert_eq!(columns.codes, expected_columns, "columns: {shape:?}");
    assert_eq!(columns.bias, expected_bias, "bias: {shape:?}");
}

fn check_poisoned(records: rowmajor::Ref<'_, u8>, dim: usize, bits: usize, ids: &[u32]) {
    let quads = dim.div_ceil(4);
    let mut rows = Rows {
        codes: vec![[99; 4]; ids.len() * quads + 1],
        ..Default::default()
    };
    let mut columns = Columns {
        codes: vec![[0xa5; 64]; ids.len().div_ceil(16) * quads + 1],
        bias: vec![[u32::MAX; 16]; ids.len().div_ceil(16) + 1],
        ..Default::default()
    };
    check_layout(records, dim, bits, ids, &mut rows, &mut columns);
}

#[test]
fn both_layouts_preserve_id_order_and_ignore_unused_bits() {
    for bits in [1, 2, 4, 8] {
        for dim in [
            1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 36, 37, 63, 64, 65, MAX_K,
        ] {
            let data = records(dim, bits);
            check_poisoned(data.as_view(), dim, bits, &IDS);
        }
    }
}

#[test]
fn resized_batches_replace_quads_and_clear_inactive_lanes_and_bias() {
    let ids = IDS.repeat(2);
    let mut rows = Rows::default();
    let mut columns = Columns::default();
    // Reuse both buffers across code widths, short groups and empty batches.
    // Shift the IDs so a stale lane cannot stand in for its replacement.
    for (dim, bits) in [(37, 1), (37, 2), (37, 4), (37, 8), (128, 4), (5, 8), (0, 8)] {
        let data = records(dim, bits);
        for members in [
            &ids[..32],
            &ids[1..16],
            &ids[2..3],
            &ids[..17],
            &[],
            &ids[3..36],
        ] {
            check_layout(data.as_view(), dim, bits, members, &mut rows, &mut columns);
        }
    }
}

#[test]
fn four_bit_gathers_preserve_borrowed_unaligned_rows() {
    for dim in [128, 256] {
        let matrix = records(dim, 4);
        let mut storage = vec![0xa5];
        storage.extend_from_slice(matrix.as_slice());
        let view =
            rowmajor::Ref::try_from_data(&storage[1..], matrix.nrows(), matrix.ncols()).unwrap();
        for count in [7, 8, 9, 15, 16, 17, 72, 256] {
            let ids: Vec<_> = IDS.into_iter().cycle().take(count).collect();
            check_poisoned(view, dim, 4, &ids);
        }
    }
}

#[test]
fn owned_records_keep_the_prefix_and_the_same_payload_for_gathers() {
    // Each row has a one-byte prefix, three nibbles, and a trailing byte.
    let data = rowmajor::Owned::try_from_data(
        vec![7, 0x21, 0xf3, 99, 8, 0x54, 0xf6, 98].into_boxed_slice(),
        2,
        4,
    )
    .unwrap();
    let owned = OwnedCodeMatrix::new(data, 1, 3, 4).unwrap();
    let codes = owned.as_view();
    let mut rows = Rows::default();
    rows.pack(codes, &[1, 0]).unwrap();

    let mut records = codes.records();
    assert_eq!(records.len(), 2);
    assert_eq!(records.next().unwrap(), (&[7][..], &[0x21, 0xf3][..]));
    assert_eq!(records.next().unwrap(), (&[8][..], &[0x54, 0xf6][..]));
    assert_eq!(rows.codes, [[4, 5, 6, 0], [1, 2, 3, 0]]);
}

#[test]
fn zero_byte_records_preserve_the_row_count() {
    let empty: &[u8] = &[];
    let records = rowmajor::Ref::try_from_data(empty, 2, 0).unwrap();
    let codes = CodeMatrix::new(records, 0, 0, 1).unwrap();
    assert!(codes.records().eq([(empty, empty); 2]));
}

#[test]
fn payload_must_fit_the_stride_even_for_an_empty_matrix() {
    let empty = rowmajor::Ref::try_from_data(&[][..], 0, 3).unwrap();
    for bits in [0, 3, 5, 6, 7, 9, usize::MAX] {
        assert_eq!(
            CodeMatrix::new(empty, 0, 1, bits).unwrap_err(),
            GemmError::UnsupportedBits(bits)
        );
    }
    assert_eq!(
        CodeMatrix::new(empty, 0, MAX_K + 1, 8).unwrap_err(),
        GemmError::DimensionTooLarge(MAX_K + 1)
    );
    assert_eq!(
        CodeMatrix::new(empty, usize::MAX, 1, 8).unwrap_err(),
        GemmError::ShapeOverflow
    );
    assert_eq!(
        CodeMatrix::new(empty, 2, 3, 4).unwrap_err(),
        GemmError::CodeStride {
            offset: 2,
            bytes: 2,
            stride: 3
        }
    );

    let codes = CodeMatrix::new(empty, 1, 3, 4).unwrap();
    assert_eq!((codes.nrows(), codes.dim(), codes.bits()), (0, 3, 4));
    let mut rows = Rows::default();
    let mut columns = Columns::default();
    rows.pack(codes, &[]).unwrap();
    columns.pack(codes, &[]).unwrap();
    assert!(rows.is_empty() && columns.is_empty());
    assert_eq!(
        rows.pack(codes, &[0]),
        Err(GemmError::InvalidId { id: 0, rows: 0 })
    );
}

#[test]
fn invalid_ids_in_lookahead_full_groups_and_tails_leave_empty_reusable_operands() {
    let mut rows = Rows::default();
    let mut columns = Columns::default();
    for (dim, bits, bad) in [
        (128, 4, 8),
        (128, 4, 15),
        (128, 4, 17),
        (3, 1, 0),
        (37, 2, 16),
        (37, 8, 17),
        (0, 8, 1),
    ] {
        let data = records(dim, bits);
        let codes = CodeMatrix::new(data.as_view(), OFFSET, dim, bits).unwrap();
        let mut ids = IDS;
        ids[bad] = u32::MAX;
        let error = GemmError::InvalidId {
            id: u32::MAX,
            rows: BYTES.len(),
        };
        check_layout(data.as_view(), dim, bits, &IDS, &mut rows, &mut columns);

        assert_eq!(rows.pack(codes, &ids), Err(error));
        assert_eq!(columns.pack(codes, &ids), Err(error));
        assert!(rows.is_empty() && rows.codes.is_empty());
        assert!(columns.is_empty() && columns.codes.is_empty() && columns.bias.is_empty());

        check_layout(
            data.as_view(),
            dim,
            bits,
            &[7, 2, 7],
            &mut rows,
            &mut columns,
        );
    }
}

#[test]
fn full_byte_bias_preserves_the_unsigned_dot_above_i32_max() {
    let data = vec![255; MAX_K];
    let codes = CodeMatrix::new(rowmajor::Ref::row_vector(&data), 0, MAX_K, 8).unwrap();
    let mut rows = Rows::default();
    let mut columns = Columns::default();
    rows.pack(codes, &[0]).unwrap();
    columns.pack(codes, &[0]).unwrap();
    assert!(rows.codes.iter().all(|quad| *quad == [127; 4]));
    assert_eq!(columns.bias[0][0], 128 * 255 * MAX_K as u32);
    let raw = 127 * 255 * MAX_K as i32;
    assert_eq!(
        columns.bias[0][0].wrapping_add_signed(raw),
        255 * 255 * MAX_K as u32
    );
    assert_eq!(columns.bias[0][1..], [0; 15]);
}

#[test]
fn short_codes_have_no_row_shift_or_column_bias() {
    let codes = CodeMatrix::new(rowmajor::Ref::row_vector(&[0xf0, 0xf7]), 0, 3, 4).unwrap();
    let mut rows = Rows::default();
    let mut columns = Columns::default();
    rows.pack(codes, &[0]).unwrap();
    columns.pack(codes, &[0]).unwrap();
    assert_eq!(rows.codes, [[0, 15, 7, 0]]);
    assert_eq!(&columns.codes[0][..4], &[0, 15, 7, 0]);
    assert!(columns.bias.is_empty());
}

#[test]
fn expanded_panel_overflow_leaves_the_previous_operand_intact() {
    let mut dst = vec![[1_u8; 64]];
    // The number of quads fits in usize, but the last panel exceeds isize::MAX bytes.
    let panels = isize::MAX as usize / 64 + 1;
    assert!(resize(&mut dst, panels, 1, [0; 64]).is_err());
    assert_eq!(dst, [[1; 64]]);
}

fn check_decoders<A: Architecture>(arch: A) {
    let rows: [[u8; 64]; 8] =
        std::array::from_fn(|i| std::array::from_fn(|j| BYTES[(i + j) % BYTES.len()]));
    let mut expected = [[0xa5; 64]; 32];
    for (lane, row) in rows.iter().enumerate() {
        for d in 0..128 {
            expected[d / 4][32 + 4 * lane + d % 4] = field(row, 4, d);
        }
    }
    let mut panel = [[0xa5; 64]; 32];

    arch.run(|| pack_q4_half(arch, rows.each_ref().map(|r| r.as_slice()), &mut panel, 1));

    assert_eq!(panel, expected, "{}", std::any::type_name::<A>());

    fn check_block<A: Architecture, const B: usize>(arch: A) {
        let bytes: [u8; 32] = std::array::from_fn(|i| BYTES[i % BYTES.len()]);
        let expected = std::array::from_fn(|d| field(&bytes, B, d));
        let actual = arch.run(|| expand_block::<A, B>(arch, &bytes[..4 * B]).to_array());
        assert_eq!(actual, expected, "{}: {B} bits", std::any::type_name::<A>());
    }
    check_block::<A, 1>(arch);
    check_block::<A, 2>(arch);
    check_block::<A, 4>(arch);
    check_block::<A, 8>(arch);

    // The final lane uses two different byte values in consecutive quads.
    let mut tiles = [[0u8; 64]; 2];
    tiles[0][..4].fill(255);
    tiles[0][60..].fill(128);
    tiles[1][60] = 7;
    let bias = arch.run(|| column_bias(arch, &tiles));
    assert_eq!(bias[0], 4 * 255 * 128);
    assert_eq!(bias[15], (4 * 128 + 7) * 128);
    assert_eq!(bias[1..15], [0; 14]);
}

#[test]
fn every_architecture_preserves_half_panels_field_order_and_column_sums() {
    check_decoders(arch::Scalar::new());
    #[cfg(target_arch = "x86_64")]
    {
        if let Some(arch) = arch::x86_64::V3::new_checked() {
            check_decoders(arch);
        }
        if let Some(arch) = arch::x86_64::V4::new_checked_miri() {
            check_decoders(arch);
        }
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(arch) = arch::aarch64::Neon::new_checked() {
        check_decoders(arch);
    }
}
