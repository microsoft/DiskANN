/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Shared 7-bit magnitude layout. The first floor(7 * dim / 8) values occupy
//! the low bits of the residual bytes. Each remaining value is transposed
//! across the high bits of seven bytes, spaced one signature width apart.
//! For a partial group, unused sign padding holds the remaining bits.

#[inline]
pub(crate) fn put_seven(dim: usize, signs: &mut [u8], data: &mut [u8], i: usize, value: u8) {
    if i < data.len() {
        data[i] |= value;
        return;
    }
    let col = i - data.len();
    for bit in 0..7 {
        let index = bit * signs.len() + col;
        let v = (value >> bit) & 1;
        if index < data.len() {
            data[index] |= v << 7;
        } else {
            let offset = dim + (index - data.len());
            signs[offset / 8] |= v << (offset % 8);
        }
    }
}

#[inline]
fn get_seven(dim: usize, signs: &[u8], data: &[u8], i: usize) -> u8 {
    let col = i - data.len();
    let mut value = 0;
    for bit in 0..7 {
        let index = bit * signs.len() + col;
        let v = if index < data.len() {
            data[index] >> 7
        } else {
            let offset = dim + (index - data.len());
            (signs[offset / 8] >> (offset % 8)) & 1
        };
        value |= v << bit;
    }
    value
}

// A 2 KiB table shared by all stores. Expand a packed sign byte to a mask
// without a branch or a variable shift for each coordinate.
const MASKS: [[u8; 8]; 256] = {
    let mut table = [[0; 8]; 256];
    let mut byte = 0;
    while byte < 256 {
        let mut i = 0;
        while i < 8 {
            table[byte][i] = 0u8.wrapping_sub(((byte >> i) & 1) as u8);
            i += 1;
        }
        byte += 1;
    }
    table
};

#[inline]
pub(crate) fn expand(signs: &[u8]) -> [u8; 32] {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    if let Some(bytes) = signs.first_chunk::<4>() {
        use std::arch::x86_64::*;
        // SAFETY: The build target provides AVX2. The store writes the
        // entire register into a 32-byte array without requiring alignment.
        unsafe {
            let x = _mm256_set1_epi32(i32::from_le_bytes(*bytes));
            // Broadcast each sign byte to eight lanes, then select one bit per lane.
            let idx = _mm256_set_epi64x(
                0x0303030303030303,
                0x0202020202020202,
                0x0101010101010101,
                0,
            );
            let pick = _mm256_set1_epi64x(0x8040201008040201u64 as i64);
            let selected = _mm256_and_si256(_mm256_shuffle_epi8(x, idx), pick);
            let mut result = [0; 32];
            _mm256_storeu_si256(
                result.as_mut_ptr().cast(),
                _mm256_cmpeq_epi8(selected, pick),
            );
            return result;
        }
    }
    let mut result = [0; 32];
    for (group, &b) in result.chunks_exact_mut(8).zip(signs) {
        group.copy_from_slice(&MASKS[b as usize]);
    }
    result
}

// Visit magnitudes and expanded signs in coordinate order.
#[inline]
pub(crate) fn blocks(
    dim: usize,
    signs: &[u8],
    data: &[u8],
    mut visit: impl FnMut(usize, [u8; 32], [u8; 32]),
) {
    let mut i = 0;
    for (src, mask) in data
        .as_chunks::<32>()
        .0
        .iter()
        .zip(signs.as_chunks::<4>().0)
    {
        visit(i, src.map(|b| b & 127), expand(mask));
        i += 32;
    }
    suffix(dim, signs, data, i, visit);
}

// The caller already consumed complete 32-byte blocks of ordinary magnitudes.
#[inline(always)]
pub(crate) fn suffix(
    dim: usize,
    signs: &[u8],
    data: &[u8],
    mut i: usize,
    mut visit: impl FnMut(usize, [u8; 32], [u8; 32]),
) {
    let s = signs.len();
    // The mixed block may straddle the boundary between ordinary and
    // transposed magnitudes. The final few bits can live in sign padding.
    if i < data.len() {
        let mut mag = [0; 32];
        let low = data.len() - i;
        for (v, &b) in mag.iter_mut().zip(&data[i..]) {
            *v = b & 127;
        }
        for (j, v) in mag[low..(dim - i).min(32)].iter_mut().enumerate() {
            *v = get_seven(dim, signs, data, data.len() + j);
        }
        visit(i, mag, expand(&signs[i / 8..]));
        i += 32;
    }
    // Contiguous groups of columns can be transposed without touching the
    // padding shared with the final signature byte.
    let columns = data.len().saturating_sub(6 * s);
    while i + 32 <= dim && i - data.len() + 32 <= columns {
        let mut mag = [0u8; 32];
        for bit in 0..7 {
            let start = bit * s + (i - data.len());
            for (v, &b) in mag.iter_mut().zip(&data[start..start + 32]) {
                *v |= (b >> 7) << bit;
            }
        }
        visit(i, mag, expand(&signs[i / 8..i / 8 + 4]));
        i += 32;
    }
    while i < dim {
        let mut mag = [0u8; 32];
        for (j, v) in mag[..(dim - i).min(32)].iter_mut().enumerate() {
            *v = get_seven(dim, signs, data, i + j);
        }
        visit(i, mag, expand(&signs[i / 8..]));
        i += 32;
    }
}

#[cfg(test)]
mod tests {
    use super::expand;

    #[test]
    fn expanded_masks_preserve_lane_order_and_short_tails() {
        for byte in 0..=u8::MAX {
            let signs = [byte, byte.rotate_left(1), !byte, byte.reverse_bits(), 0xff];
            for len in 0..=signs.len() {
                let got = expand(&signs[..len]);
                for (i, &v) in got.iter().enumerate() {
                    let set = i / 8 < len && (signs[i / 8] >> (i % 8)) & 1 != 0;
                    assert_eq!(v, if set { u8::MAX } else { 0 });
                }
            }
        }
    }
}
