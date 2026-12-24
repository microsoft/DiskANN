/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Gather dense unsigned codes into reusable integer matrix operands.
//! A quad contains four consecutive coordinates. A panel stores one quad
//! from each of 16 columns before the next quad.

use diskann_utils::views::rowmajor::{self, Matrix};
use diskann_wide::{
    Architecture, LoHi, SIMDDotProduct, SIMDVector, SplitJoin,
    arch::{self, Target3},
};

use super::{GemmError, LANES, MAX_K};
use crate::bits::{BitSlice, Representation, Unsigned};

const BLOCK: usize = 32; // One expanded u8x32 vector.
const BLOCK_QUADS: usize = BLOCK / 4;

/// A borrowed matrix of dense unsigned codes, optionally embedded in larger records.
///
/// Use [`CodeMatrixBase::new`] to select a payload within each row.
pub type CodeMatrix<'a> = CodeMatrixBase<rowmajor::Ref<'a, u8>>;

/// Dense unsigned codes that own the original row-major records.
///
/// Use [`CodeMatrixBase::as_view`] to gather from the same storage.
pub type OwnedCodeMatrix = CodeMatrixBase<rowmajor::Owned<u8>>;

/// A checked code range within each row of a byte matrix.
///
/// Each row represents one vector. The first code occupies the low bits
/// of the first payload byte. Gathers ignore unused high bits of the final byte.
#[derive(Debug, Clone, Copy)]
pub struct CodeMatrixBase<M> {
    records: M,
    offset: usize,
    end: usize,
    dim: usize,
    bits: usize,
}

impl<M: Matrix<Element = u8>> CodeMatrixBase<M> {
    /// Select `dim` codes per record starting at byte `offset` within each row.
    ///
    /// The record stride is the matrix width in bytes. Use offset zero for
    /// headerless data. This constructor does not copy or scan the records.
    ///
    /// # Errors
    ///
    /// Returns an error if the width is not 1, 2, 4 or 8 bits, if `dim` exceeds
    /// [`MAX_K`], or if the payload does not fit the stride.
    pub fn new(records: M, offset: usize, dim: usize, bits: usize) -> Result<Self, GemmError> {
        if !matches!(bits, 1 | 2 | 4 | 8) {
            return Err(GemmError::UnsupportedBits(bits));
        }
        if dim > MAX_K {
            return Err(GemmError::DimensionTooLarge(dim));
        }
        let bytes = (dim * bits).div_ceil(8);
        let end = offset.checked_add(bytes).ok_or(GemmError::ShapeOverflow)?;
        let stride = records.ncols();
        if end > stride {
            return Err(GemmError::CodeStride {
                offset,
                bytes,
                stride,
            });
        }
        Ok(Self {
            records,
            offset,
            end,
            dim,
            bits,
        })
    }

    /// Number of vectors available for selection.
    pub fn nrows(&self) -> usize {
        self.records.nrows()
    }

    /// Logical number of coordinates per vector, excluding padding.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Number of bits in each unsigned code.
    pub fn bits(&self) -> usize {
        self.bits
    }

    /// Iterate over the prefix and packed payload of each record.
    ///
    /// Omit trailing stride padding. The last byte retains any unused high bits.
    pub fn records(&self) -> impl ExactSizeIterator<Item = (&[u8], &[u8])> {
        self.records
            .rows()
            .map(|row| row[..self.end].split_at(self.offset))
    }

    /// Borrow the checked records without copying or scanning the payloads.
    pub fn as_view(&self) -> CodeMatrix<'_> {
        CodeMatrix {
            records: self.records.as_view(),
            offset: self.offset,
            end: self.end,
            dim: self.dim,
            bits: self.bits,
        }
    }
}

impl CodeMatrix<'_> {
    #[inline(always)]
    fn row(&self, id: u32) -> Result<&[u8], GemmError> {
        let row = self
            .records
            .get_row(id as usize)
            .ok_or(GemmError::InvalidId {
                id,
                rows: self.nrows(),
            })?;
        Ok(&row[self.offset..self.end])
    }

    #[inline(always)]
    fn prefetch(&self, id: u32) {
        // A lookahead ID is not yet validated. Report invalid IDs in selection
        // order at the actual gather, not in the speculative read.
        if let Ok(row) = self.row(id) {
            diskann_vector::prefetch_hint_max::<2, _>(row);
        }
    }

    // At K = 0 there is no quad to gather. The IDs still name real rows.
    fn check_empty_vectors(&self, ids: &[u32]) -> Result<(), GemmError> {
        for &id in ids {
            self.row(id)?;
        }
        Ok(())
    }
}

/// Reusable storage for the left operand of an unsigned integer product.
#[derive(Debug, Default)]
pub struct Rows {
    pub(super) codes: Vec<[i8; 4]>,
    pub(super) dim: usize,
    pub(super) bits: usize,
    pub(super) len: usize,
}

impl Rows {
    /// Replace the rows with the selected vectors in ID order, including repeats.
    ///
    /// # Errors
    ///
    /// An invalid ID, size overflow or allocation failure leaves the operand empty.
    pub fn pack(&mut self, codes: CodeMatrix<'_>, ids: &[u32]) -> Result<(), GemmError> {
        self.dim = codes.dim;
        self.bits = codes.bits;
        self.len = ids.len();
        self.gather(codes, ids).inspect_err(|_| {
            self.len = 0;
            self.codes.clear();
        })
    }

    /// Number of selected rows.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the selection is empty.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn gather(&mut self, codes: CodeMatrix<'_>, ids: &[u32]) -> Result<(), GemmError> {
        let quads = codes.dim.div_ceil(4);
        resize(&mut self.codes, ids.len(), quads, [0; 4])?;
        if quads == 0 {
            return codes.check_empty_vectors(ids);
        }
        let dst = self.codes.as_mut_slice();
        match codes.bits {
            1 => arch::dispatch3(Pack::<1>, codes, ids, dst),
            2 => arch::dispatch3(Pack::<2>, codes, ids, dst),
            4 => arch::dispatch3(Pack::<4>, codes, ids, dst),
            8 => arch::dispatch3(Pack::<8>, codes, ids, dst),
            _ => unreachable!("CodeMatrix validates the code width"),
        }
    }
}

/// Reusable storage for the right operand of an unsigned integer product.
#[derive(Debug, Default)]
pub struct Columns {
    pub(super) codes: Vec<[u8; 64]>,
    pub(super) dim: usize,
    pub(super) bits: usize,
    pub(super) len: usize,
    pub(super) bias: Vec<[u32; LANES]>,
}

impl Columns {
    /// Replace the columns with the selected vectors in ID order, including repeats.
    ///
    /// # Errors
    ///
    /// An invalid ID, size overflow or allocation failure leaves the operand empty.
    pub fn pack(&mut self, codes: CodeMatrix<'_>, ids: &[u32]) -> Result<(), GemmError> {
        self.dim = codes.dim;
        self.bits = codes.bits;
        self.len = ids.len();
        self.gather(codes, ids).inspect_err(|_| {
            self.len = 0;
            self.codes.clear();
            self.bias.clear();
        })
    }

    /// Number of selected columns, excluding unused panel lanes.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the selection is empty.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn gather(&mut self, codes: CodeMatrix<'_>, ids: &[u32]) -> Result<(), GemmError> {
        let quads = codes.dim.div_ceil(4);
        let panels = ids.len().div_ceil(LANES);
        resize(&mut self.codes, panels, quads, [0; 64])?;
        if codes.bits == 8 {
            resize(&mut self.bias, panels, 1, [0; LANES])?;
        } else {
            self.bias.clear();
        }
        if quads == 0 {
            self.bias.fill([0; LANES]);
            return codes.check_empty_vectors(ids);
        }
        match codes.bits {
            1 => arch::dispatch3(Pack::<1>, codes, ids, self),
            2 => arch::dispatch3(Pack::<2>, codes, ids, self),
            4 => arch::dispatch3(Pack::<4>, codes, ids, self),
            8 => arch::dispatch3(Pack::<8>, codes, ids, self),
            _ => unreachable!("CodeMatrix validates the code width"),
        }
    }
}

// Expansion can exceed the input byte span. Check the padded element count
// and allocation layout before resizing. Keep capacity across smaller batches.
fn resize<T: Copy>(
    dst: &mut Vec<T>,
    groups: usize,
    quads: usize,
    zero: T,
) -> Result<(), GemmError> {
    let len = rowmajor::Layout::<T>::new(groups, quads)
        .map_err(|_| GemmError::ShapeOverflow)?
        .num_elements();
    dst.try_reserve(len.saturating_sub(dst.len()))
        .map_err(|_| GemmError::AllocationFailed)?;
    dst.resize(len, zero);
    Ok(())
}

// Select the code width and architecture once per batch.
struct Pack<const B: usize>;

impl<A: Architecture, const B: usize>
    Target3<A, Result<(), GemmError>, CodeMatrix<'_>, &[u32], &mut [[i8; 4]]> for Pack<B>
where
    Unsigned: Representation<B>,
{
    #[inline(always)]
    fn run(
        self,
        arch: A,
        codes: CodeMatrix<'_>,
        ids: &[u32],
        dst: &mut [[i8; 4]],
    ) -> Result<(), GemmError> {
        // Only full bytes need a shift to fit the hardware's signed operand.
        let bias = if B == 8 { 128 } else { 0 };
        for (i, (&id, row)) in ids
            .iter()
            .zip(dst.chunks_exact_mut(codes.dim.div_ceil(4)))
            .enumerate()
        {
            // Gather IDs can point to unrelated cache lines. Prefetch at most
            // two lines of the four-bit payload eight vectors ahead.
            if B == 4
                && let Some(&next) = ids.get(i + 8)
            {
                codes.prefetch(next);
            }
            unpack_quads::<A, B, _>(arch, codes.row(id)?, codes.dim, bias, row, |quad, bytes| {
                *quad = bytes.map(|b| b as i8);
            });
        }
        Ok(())
    }
}

impl<A: Architecture, const B: usize>
    Target3<A, Result<(), GemmError>, CodeMatrix<'_>, &[u32], &mut Columns> for Pack<B>
where
    Unsigned: Representation<B>,
{
    #[inline(always)]
    fn run(
        self,
        arch: A,
        codes: CodeMatrix<'_>,
        ids: &[u32],
        dst: &mut Columns,
    ) -> Result<(), GemmError> {
        let dim = codes.dim;
        let mut upcoming = ids.chunks_exact(8).skip(1);
        for (index, (members, panel)) in ids
            .chunks(LANES)
            .zip(dst.codes.chunks_exact_mut(dim.div_ceil(4)))
            .enumerate()
        {
            // Transpose packed four-bit groups before expansion. Short groups
            // and dimensions with a partial block use the ordinary decoder.
            let mut packed = 0;
            if B == 4 && dim.is_multiple_of(BLOCK) {
                for (half, group) in members.as_chunks::<8>().0.iter().enumerate() {
                    if let Some(next) = upcoming.next() {
                        for &id in next {
                            codes.prefetch(id);
                        }
                    }
                    let mut rows: [&[u8]; 8] = [&[]; 8];
                    for (row, &id) in rows.iter_mut().zip(group) {
                        *row = codes.row(id)?;
                    }
                    pack_q4_half(arch, rows, panel, half);
                    packed += 8;
                }
            }
            for (lane, &id) in members.iter().enumerate().skip(packed) {
                unpack_quads::<A, B, _>(arch, codes.row(id)?, dim, 0, panel, |tile, bytes| {
                    tile.as_chunks_mut::<4>().0[lane] = bytes;
                });
            }
            // Clear stale lanes before summing so a partial panel contributes
            // no correction for columns outside the selection.
            if members.len() < LANES {
                for tile in panel.iter_mut() {
                    tile[4 * members.len()..].fill(0);
                }
            }
            if B == 8 {
                dst.bias[index] = column_bias(arch, panel);
            }
        }
        Ok(())
    }
}

// A shifted row subtracts 128 times each column sum from its dot product.
// Sum one quad per lane with all-ones weights. Both kinds of padding are
// zero. MAX_K * 255 * 128 fits i32, so no intermediate sum can overflow.
#[inline(always)]
pub(super) fn column_bias<A: Architecture>(arch: A, panel: &[[u8; 64]]) -> [u32; LANES] {
    let ones = A::i8x64::splat(arch, 1);
    let mut sums = A::i32x16::default(arch);
    for &tile in panel {
        sums = sums.dot_simd(A::u8x64::from_array(arch, tile), ones);
    }
    sums.to_array().map(|sum| (sum as u32) << 7)
}

/// Transpose eight columns by eight packed quads. Each quad occupies two
/// bytes. Treat each pair as a single lane until expansion. No arithmetic
/// depends on the sign or byte order of that lane.
#[inline(always)]
fn pack_q4_half<A: Architecture>(arch: A, rows: [&[u8]; 8], panel: &mut [[u8; 64]], half: usize) {
    let rows = rows.map(|row| row.as_chunks::<16>().0);
    for (block, tiles) in panel
        .as_chunks_mut::<BLOCK_QUADS>()
        .0
        .iter_mut()
        .enumerate()
    {
        let packed = rows.map(|row| A::i16x8::from_array(arch, bytemuck::cast(row[block])));

        // Each interleave moves the top column-index bit to the bottom
        // of the quad index. Three passes exchange both three-bit indices.
        let interleave = |r: [A::i16x8; 8]| {
            let [a, b, c, d] =
                std::array::from_fn(|i| LoHi::new(r[i], r[i + 4]).zip::<A::i16x16>().split());
            [a.lo, a.hi, b.lo, b.hi, c.lo, c.hi, d.lo, d.hi]
        };
        let columns = interleave(interleave(interleave(packed)));

        // Expand one quad across eight columns for a contiguous half-tile
        // store instead of eight separate stores to different tiles.
        for (tile, column) in tiles.iter_mut().zip(columns) {
            let bytes: [u8; 16] = bytemuck::cast(column.to_array());
            tile.as_chunks_mut::<32>().0[half] = expand_block::<A, 4>(arch, &bytes).to_array();
        }
    }
}

/// Emit one quad at a time into a row or a fixed lane of a panel. Keep the
/// same coordinate order in both layouts without a temporary decoded row.
#[inline(always)]
fn unpack_quads<A: Architecture, const B: usize, T>(
    arch: A,
    packed: &[u8],
    dim: usize,
    bias: u8,
    dst: &mut [T],
    mut store: impl FnMut(&mut T, [u8; 4]),
) where
    Unsigned: Representation<B>,
{
    // Count full blocks from the logical dimension. The last byte can have
    // enough unused bits to look like a complete block.
    let blocks = dim / BLOCK;
    let block_bytes = BLOCK * B / 8;
    let (packed, rest) = packed.split_at(blocks * block_bytes);
    let (dst, tail) = dst.split_at_mut(blocks * BLOCK_QUADS);
    let offset = A::u8x32::splat(arch, bias);
    for (src, out) in packed
        .chunks_exact(block_bytes)
        .zip(dst.as_chunks_mut::<BLOCK_QUADS>().0)
    {
        // Byte subtraction wraps in each lane. The resulting bit pattern is
        // a shifted Q8 row byte or an unchanged unsigned code.
        let bytes = (expand_block::<A, B>(arch, src) - offset).to_array();
        for (slot, &quad) in out.iter_mut().zip(bytes.as_chunks::<4>().0) {
            store(slot, quad);
        }
    }

    match tail {
        [] => {}
        [slot] => {
            // Decode a single quad without staging a block. BitSlice excludes
            // unused high bits. Out-of-range positions get no bias.
            let Ok(fields) = BitSlice::<B, Unsigned>::new(rest, dim % BLOCK) else {
                unreachable!("invalid dense payload length for {dim} {B}-bit codes");
            };
            let quad =
                std::array::from_fn(|d| fields.get(d).map_or(0, |v| (v as u8).wrapping_sub(bias)));
            store(slot, quad);
        }
        _ => {
            // Clear unused coordinates after subtraction. A zero code would
            // otherwise contribute a negative value to a signed row.
            let mut bytes = (expand_block::<A, B>(arch, rest) - offset).to_array();
            bytes[dim % BLOCK..].fill(0);
            for (slot, &quad) in tail.iter_mut().zip(bytes.as_chunks::<4>().0) {
                store(slot, quad);
            }
        }
    }
}

/// Each split interleaves the low field before the high field. Until the last
/// split, all live fields fit in the low half. Copy only the supplied bytes
/// so that a short block never reads into the next record.
#[inline(always)]
fn expand_block<A: Architecture, const B: usize>(arch: A, packed: &[u8]) -> A::u8x32 {
    let mut bytes = [0; BLOCK];
    bytes[..packed.len()].copy_from_slice(packed);
    let mut values = A::u8x32::from_array(arch, bytes);
    let split = |input: A::u8x32, shift: u8| {
        let low = input.split().lo;
        // A fixed shift avoids the emulated per-lane byte shift on AVX2.
        let high = A::u8x16::from_array(arch, low.to_array().map(|byte| byte >> shift));
        LoHi::new(low, high).zip::<A::u8x32>() & A::u8x32::splat(arch, (1 << shift) - 1)
    };
    if B <= 4 {
        values = split(values, 4);
    }
    if B <= 2 {
        values = split(values, 2);
    }
    if B == 1 {
        values = split(values, 1);
    }
    values
}

#[cfg(test)]
mod tests;
