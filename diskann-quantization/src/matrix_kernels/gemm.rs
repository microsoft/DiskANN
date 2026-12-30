/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Integer GEMM for one packed column panel and a cache tile of rows.
//! The caller prepares the rows once per tile. The selected panel kernel
//! controls K padding, operand types and any initial hardware bias.

use diskann_utils::views::rowmajor::{self, Matrix};
use diskann_wide::SIMDVector;

use super::contraction::{self, Dot};
use crate::{
    integer::{Epilogue, Gemm, IntegerGemm, Kernel},
    multi_vector::BlockTransposed,
};

/// Small operand tiles use inline storage. Reuse the heap allocation
/// for larger tiles. Resizing does not clear previously written values.
pub(crate) struct Scratch<T, const N: usize> {
    local: [T; N],
    heap: Vec<T>,
}

impl<T: Copy + Default, const N: usize> Default for Scratch<T, N> {
    fn default() -> Self {
        Self {
            local: [T::default(); N],
            heap: Vec::new(),
        }
    }
}

impl<T: Copy + Default, const N: usize> Scratch<T, N> {
    pub(super) const fn inline_capacity(&self) -> usize {
        N
    }

    #[cfg(test)]
    pub(super) fn fill(&mut self, value: T) {
        self.local.fill(value);
        self.heap.fill(value);
    }

    #[inline]
    pub(super) fn resize(&mut self, len: usize) -> &mut [T] {
        if let Some(local) = self.local.get_mut(..len) {
            local
        } else {
            self.heap.resize(len, T::default());
            &mut self.heap
        }
    }
}

// Fill one lane across the panel. Convert each full pack as a unit so
// a signed input needs no intermediate matrix. Keep these stores separate
// from the bit decoder to share the loop across logical code widths.
#[inline(always)]
pub(super) fn store_packs<T: Copy, U: Copy, const MR: usize, const PACK: usize>(
    codes: &mut BlockTransposed<T, MR, PACK>,
    i: usize,
    row: &[U],
    convert: impl Fn(U) -> T,
) {
    debug_assert!(row.len() == codes.ncols() || row.len() == codes.padded_ncols());
    debug_assert!(i < codes.nrows());
    let start = (i / MR) * row.len().div_ceil(PACK);
    let rows = codes
        .as_mut_slice()
        .as_chunks_mut::<PACK>()
        .0
        .as_chunks_mut::<MR>()
        .0;
    let (packs, tail) = row.as_chunks::<PACK>();
    let lane = i % MR;
    for (dst, pack) in rows[start..].iter_mut().zip(packs) {
        dst[lane] = pack.map(&convert);
    }
    // Leave padding at its initial zero. The hardware shift for signed
    // inputs must affect only coordinates that participate in the dot.
    if !tail.is_empty() {
        let last = &mut rows[start + packs.len()][lane];
        for (dst, &value) in last.iter_mut().zip(tail) {
            *dst = convert(value);
        }
    }
}

// Each panel spans K / PACK groups, rounded up. The last panel has
// the same physical shape as a full one, including its unused lanes.
#[inline]
pub(super) fn groups<T: Copy, const MR: usize, const PACK: usize>(
    codes: &BlockTransposed<T, MR, PACK>,
) -> &[[[T; PACK]; MR]] {
    codes.as_slice().as_chunks::<PACK>().0.as_chunks::<MR>().0
}

pub(super) trait PanelProduct {
    type Arch: IntegerGemm;
    type Elem: Copy;
    type Acc: Copy;

    fn product<const R: usize>(
        &self,
        arch: Self::Arch,
        rows: rowmajor::Ref<'_, Self::Elem>,
        first: usize,
    ) -> [Self::Acc; R];
}

/// The panel is zero-padded. A document can end in a partial pack.
pub(super) struct Padded<
    'a,
    A: IntegerGemm,
    D: Dot<A, MR, PACK>,
    const MR: usize,
    const PACK: usize,
>(pub(super) &'a [[[D::AElem; PACK]; MR]]);

impl<A: IntegerGemm, D: Dot<A, MR, PACK>, const MR: usize, const PACK: usize> PanelProduct
    for Padded<'_, A, D, MR, PACK>
{
    type Arch = A;
    type Elem = D::BElem;
    type Acc = D::Acc;

    #[inline(always)]
    fn product<const R: usize>(
        &self,
        arch: A,
        rows: rowmajor::Ref<'_, D::BElem>,
        _: usize,
    ) -> [D::Acc; R] {
        const {
            assert!(D::Wide::LANES == MR * PACK);
            assert!(D::Acc::LANES == MR);
        }
        assert_eq!(self.0.len(), rows.ncols().div_ceil(PACK));
        let load = |group: &[[D::AElem; PACK]; MR]| {
            // SAFETY: Each group is an initialized MR × PACK array.
            // The lane assertion prevents a wider load from overrunning it.
            unsafe { D::Wide::load_simd(arch, group.as_ptr().cast()) }
        };
        if PACK == 2 && !A::i16x16::EMULATED {
            // Pair only complete packs to reuse row addresses. An unpaired
            // pack and a final partial pack can both remain.
            let full = rows.ncols() / PACK;
            let (pairs, tail) = self.0[..full].as_chunks::<2>();
            let source: [_; R] =
                std::array::from_fn(|r| rows.row(r).as_chunks::<PACK>().0.as_chunks::<2>());
            let mut acc = [[D::Acc::default(arch)]; R];
            for (i, pair) in (0..full / 2).zip(pairs) {
                for (j, group) in pair.iter().enumerate() {
                    contraction::accumulate::<A, D, MR, PACK, 1, R>(
                        arch,
                        [load(group)],
                        |r| source[r].0[i][j],
                        &mut acc,
                    );
                }
            }
            if let [last] = tail {
                contraction::accumulate::<A, D, MR, PACK, 1, R>(
                    arch,
                    [load(last)],
                    |r| source[r].1[0],
                    &mut acc,
                );
            }
            if !rows.ncols().is_multiple_of(PACK) {
                contraction::accumulate::<A, D, MR, PACK, 1, R>(
                    arch,
                    [load(&self.0[full])],
                    |r| contraction::last_pack(rows.row(r)),
                    &mut acc,
                );
            }
            return acc.map(|[v]| v);
        }
        contraction::product::<A, D, MR, PACK, 1, R>(
            arch,
            #[inline(always)]
            |q| [load(&self.0[q])],
            rows,
            [[D::Acc::default(arch)]; R],
        )
        .map(|[x]| x)
    }
}

/// NR limits the document rows per block, not the query width.
pub(super) struct Panel<K, const NR: usize>(K);

impl<'a, K: PanelProduct, const NR: usize> Gemm<'a, K::Elem, Panel<K, NR>> {
    #[inline(always)]
    pub(super) fn from_panel(
        panel: K,
        rows: rowmajor::Ref<'a, K::Elem>,
        valid_cols: usize,
    ) -> Self {
        Self::bind(rows, valid_cols, Panel(panel))
    }
}

impl<K: PanelProduct, const NR: usize> Kernel<K::Arch, K::Elem> for Panel<K, NR> {
    type Acc = K::Acc;
    type Plan = ();

    #[inline(always)]
    fn plan(&self, _: K::Arch, _: rowmajor::Ref<'_, K::Elem>) -> (usize, ()) {
        (NR, ())
    }

    #[inline(always)]
    fn block(
        &self,
        arch: K::Arch,
        _: (),
        first: usize,
        rows: rowmajor::Ref<'_, K::Elem>,
        columns: usize,
        epilogue: &mut impl Epilogue<K::Arch, K::Acc>,
    ) {
        assert!(rows.nrows() <= NR);
        crate::integer::row_height!(
            rows.nrows(),
            |R| {
                let products = self.0.product::<R>(arch, rows, first);
                epilogue.apply(arch, first, 0, columns, products.map(|v| [v]));
            },
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8
        );
    }
}

#[cfg(test)]
mod tests;
