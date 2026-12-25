/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use super::MinMaxCompensation;
use crate::binary::split::{SignSplitCodec, SplitError, expand, put_seven, suffix};

/// Split canonical, metadata-first MinMax8 records into positive-coordinate
/// bits and residuals. Use the same logical dimension for the whole store.
/// Signs describe the quantizer's output coordinates. Apply the same transform
/// to the query with [`MinMaxQuantizer`](super::MinMaxQuantizer) before comparing signs.
/// The original dimension field holds the exceptional magnitude digits or
/// a reserved tag. A tagged row keeps its true signs and spills only its
/// final signature-width plus eight bytes. No lookup is needed during scan.
#[derive(Clone, Copy, Debug)]
pub struct MinMax8Codec;

const META: usize = size_of::<MinMaxCompensation>();
const ESCAPE: u32 = u32::MAX;
const PREFIX: usize = 2 * size_of::<u32>();
const MARK: u8 = 127;

// Find the last nonpositive code using the same rounding as decompression.
// Only use a split if it is consistent with every observed coordinate.
#[inline]
fn zero(m: MinMaxCompensation) -> u8 {
    let t = (-m.b / m.a).clamp(0., 254.) as u8;
    if (t as f32) * m.a + m.b > 0. {
        t.saturating_sub(1)
    } else if ((t + 1) as f32) * m.a + m.b <= 0. {
        t + 1
    } else {
        t
    }
}

#[inline]
fn radix(z: u8) -> u32 {
    u32::from(z.max(254 - z)) - 126
}

impl SignSplitCodec for MinMax8Codec {
    type Element = u8;
    fn elements(&self, dim: usize) -> Option<usize> {
        dim.checked_add(META)
    }
    fn encode(
        &self,
        dim: usize,
        row: &[u8],
        signs: &mut [u8],
        residual: &mut [u8],
        overflow: &mut Vec<u8>,
    ) -> Result<(), SplitError> {
        let m = bytemuck::pod_read_unaligned::<MinMaxCompensation>(&row[..META]);
        if m.dim as usize != dim || !m.a.is_finite() || !m.b.is_finite() {
            return Err(SplitError::InvalidVector);
        }
        let mut inline = m.a > 0. && m.b <= 0. && 255. * m.a + m.b > 0.;
        let z = if inline { zero(m) } else { 127 };
        let base = radix(z);
        let mut extra = 0u32;
        // Reverse order makes the first exception the least significant digit.
        for (i, &code) in row[META..].iter().enumerate().rev() {
            let value = code as f32 * m.a + m.b;
            if !value.is_finite() {
                return Err(SplitError::InvalidVector);
            }
            signs[i / 8] |= u8::from(value > 0.) << (i % 8);
            inline &= (code > z) == (value > 0.);
            let mag = if code > z { code - z - 1 } else { z - code };
            if mag >= MARK {
                extra = extra
                    .saturating_mul(base)
                    .saturating_add(u32::from(mag - MARK));
            }
            put_seven(dim, signs, &mut residual[META..], i, mag.min(MARK));
        }
        if inline && extra != ESCAPE {
            residual[..4].copy_from_slice(&extra.to_ne_bytes());
            residual[4..META].copy_from_slice(&row[4..META]);
        } else {
            let bytes = signs.len() + PREFIX;
            let slot = u32::try_from(overflow.len() / bytes).map_err(|_| SplitError::Capacity)?;
            overflow.try_reserve(bytes)?;
            residual[..4].copy_from_slice(&ESCAPE.to_ne_bytes());
            residual[4..PREFIX].copy_from_slice(&slot.to_ne_bytes());
            let (head, tail) = row.split_at(row.len() - bytes);
            residual[PREFIX..].copy_from_slice(head);
            overflow.extend_from_slice(tail);
        }
        Ok(())
    }

    #[inline(always)]
    fn decode(&self, dim: usize, signs: &[u8], residual: &[u8], overflow: &[u8], out: &mut [u8]) {
        let extra = bytemuck::pod_read_unaligned::<u32>(&residual[..4]);
        if extra == ESCAPE {
            let slot = bytemuck::pod_read_unaligned::<u32>(&residual[4..PREFIX]) as usize;
            let bytes = signs.len() + PREFIX;
            let (head, tail) = out.split_at_mut(out.len() - bytes);
            head.copy_from_slice(&residual[PREFIX..]);
            tail.copy_from_slice(&overflow[slot * bytes..][..bytes]);
            return;
        }
        out[..4].copy_from_slice(&(dim as u32).to_ne_bytes());
        out[4..META].copy_from_slice(&residual[4..META]);
        let z = zero(bytemuck::pod_read_unaligned(&out[..META]));
        let codes = &mut out[META..];
        let packed = &residual[META..];
        // Write contiguous magnitudes directly. Decode the mixed block, high
        // bit planes and any trailing coordinates in their original order.
        let full = packed.len() / 32 * 32;
        for ((dst, src), mask) in codes[..full]
            .as_chunks_mut::<32>()
            .0
            .iter_mut()
            .zip(packed.as_chunks::<32>().0)
            .zip(signs.as_chunks::<4>().0)
        {
            *dst = decode_block(z, src.map(|b| b & MARK), expand(mask));
        }
        suffix(dim, signs, packed, full, |i, mag, bits| {
            let values = decode_block(z, mag, bits);
            if i + 32 <= dim {
                codes[i..i + 32].copy_from_slice(&values);
            } else {
                codes[i..].copy_from_slice(&values[..dim - i]);
            }
        });
        if extra != 0 {
            restore_digits(codes, z, extra);
        }
    }
}

// Only the longer side of the zero point can contain magnitudes >= MARK.
// At z == MARK all digits are zero. The clipped code uniquely identifies
// each digit, including zero digits preceding nonzero digits.
#[inline]
fn restore_digits(codes: &mut [u8], z: u8, mut extra: u32) {
    use diskann_wide::{ARCH, SIMDMask, SIMDPartialEq, SIMDVector};
    diskann_wide::alias!(Bytes = u8x32);
    let base = radix(z);
    let marker = if z > MARK { z - MARK } else { z + 128 };
    let restore = |v: &mut u8, extra: &mut u32| {
        let digit = if *extra < base {
            std::mem::take(extra) as u8
        } else {
            let d = (*extra % base) as u8;
            *extra /= base;
            d
        };
        *v = if z > MARK {
            marker - digit
        } else {
            marker + digit
        };
    };
    let (full, tail) = codes.as_chunks_mut::<32>();
    let target = Bytes::splat(ARCH, marker);
    for block in full {
        let mut mask = Bytes::from_array(ARCH, *block).eq_simd(target).bitmask().0;
        while mask != 0 {
            restore(&mut block[mask.trailing_zeros() as usize], &mut extra);
            if extra == 0 {
                return;
            }
            mask &= mask - 1;
        }
    }
    for v in tail {
        if *v == marker {
            restore(v, &mut extra);
            if extra == 0 {
                break;
            }
        }
    }
}

// For positive coordinates, subtracting the complemented magnitude adds mag + 1.
#[inline(always)]
fn decode_block(z: u8, mag: [u8; 32], bits: [u8; 32]) -> [u8; 32] {
    use diskann_wide::{ARCH, SIMDVector};
    diskann_wide::alias!(Bytes = u8x32);
    (Bytes::splat(ARCH, z) - (Bytes::from_array(ARCH, mag) ^ Bytes::from_array(ARCH, bits)))
        .to_array()
}
