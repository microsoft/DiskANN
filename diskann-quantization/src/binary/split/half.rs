/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use ::half::f16;

use super::{SignSplitCodec, SplitError, blocks, put_seven};

/// Lossless split for finite native FP16 coordinates. Both zeroes have a
/// clear signature bit. The otherwise unused infinity magnitude distinguishes
/// positive zero from negative zero without an extra flag.
#[derive(Clone, Copy, Debug)]
pub struct F16Codec;

const POSITIVE_ZERO: u16 = 0x7c00;

impl SignSplitCodec for F16Codec {
    type Element = f16;
    fn elements(&self, dim: usize) -> Option<usize> {
        Some(dim)
    }
    fn encode(
        &self,
        dim: usize,
        row: &[f16],
        signs: &mut [u8],
        residual: &mut [u8],
        _: &mut Vec<u8>,
    ) -> Result<(), SplitError> {
        let (lo, hi) = residual.split_at_mut(dim);
        for (i, x) in row.iter().enumerate() {
            if !x.is_finite() {
                return Err(SplitError::InvalidVector);
            }
            let bits = x.to_bits();
            signs[i / 8] |= u8::from(bits != 0 && bits < 0x8000) << (i % 8);
            let mag = if bits == 0 {
                POSITIVE_ZERO
            } else {
                bits & 0x7fff
            };
            lo[i] = mag as u8;
            put_seven(dim, signs, hi, i, (mag >> 8) as u8);
        }
        Ok(())
    }
    #[inline]
    fn decode(&self, dim: usize, signs: &[u8], residual: &[u8], _: &[u8], out: &mut [f16]) {
        let (lo, hi) = residual.split_at(dim);
        blocks(dim, signs, hi, |i, high, bits| {
            let len = (dim - i).min(32);
            let mut low = [0; 32];
            let mut values = [f16::ZERO; 32];
            if len == 32 {
                low.copy_from_slice(&lo[i..i + 32]);
            } else {
                low[..len].copy_from_slice(&lo[i..]);
            }
            for j in 0..32 {
                let mag = u16::from_le_bytes([low[j], high[j]]);
                let sign = u16::from(!bits[j] & 128) << 8;
                values[j] = f16::from_bits(if mag == POSITIVE_ZERO { 0 } else { mag | sign });
            }
            if len == 32 {
                out[i..i + 32].copy_from_slice(&values);
            } else {
                out[i..].copy_from_slice(&values[..len]);
            }
        });
    }
}
