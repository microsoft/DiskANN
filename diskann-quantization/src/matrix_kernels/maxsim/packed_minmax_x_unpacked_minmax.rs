/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! MaxSim for packed MinMax A and tiled MinMax B.
//!
//! B tiles are decoded once and reused across A panels. Compensation precedes
//! reduction because coefficients differ per B vector. Only the query needs padding.
//! The dot kernel completes a partial document pack without reading the next row.
//!
//! Outputs are unnegated maximum inner products. NaN candidates are ignored;
//! empty B or all-NaN comparisons leave negative infinity.

use std::{
    num::NonZeroUsize,
    ops::{Add, Mul},
};

use diskann_utils::views::rowmajor::{self, Matrix, MatrixMut};
use diskann_wide::{Const, SIMDCast, SIMDMinMax, SIMDVector, SupportedLaneCount, arch::Scalar};

use crate::{
    bits::{Representation, Unsigned},
    integer::{Epilogue, Gemm},
    matrix_kernels::{
        Cache, blocking, driver,
        gemm::{self, Padded, Panel, Scratch},
        num::{Bytes, Elements},
        unsigned::{UnpackedCode, UnsignedDot, max_k, store_packs},
        util::LoadStore,
    },
    minmax::{Coefficients, DataRef, MinMaxMeta},
    multi_vector::{BlockTransposed, MatRef, Overflow},
};

diskann_wide::alias!(i32x16<W> = i32x16);
diskann_wide::alias!(i32x8<W> = i32x8);

#[derive(Debug)]
pub(crate) struct PackedA<T: Copy, const MR: usize, const PACK: usize> {
    codes: BlockTransposed<T, MR, PACK>,
    meta: Vec<Coefficients<[f32; MR]>>,
    a_bits: usize,
}

impl<T, const MR: usize, const PACK: usize> PackedA<T, MR, PACK>
where
    T: Copy + Default + From<u8>,
{
    /// Zero-pad partial rows and K packs.
    ///
    /// # Errors
    ///
    /// Returns [`Overflow`] if the packed data or coefficient allocation size overflows.
    #[expect(clippy::expect_used)]
    pub(crate) fn new<const A_BITS: usize>(
        a: MatRef<'_, MinMaxMeta<A_BITS>>,
    ) -> Result<Self, Overflow>
    where
        Unsigned: Representation<A_BITS>,
    {
        let k = a.repr().intrinsic_dim();
        let mut codes = BlockTransposed::try_new(a.num_vectors(), k)?;
        let panels = codes.num_blocks();
        Overflow::check::<Coefficients<[f32; MR]>>(panels, 1)?;
        let mut meta = vec![
            Coefficients {
                a: [0.0; MR],
                b: [0.0; MR],
                n: [0.0; MR],
            };
            panels
        ];
        // Reuse one row across all panels. Keep short queries on the
        // stack. The packed matrix bounds the size of a longer row.
        // Keep the last pack zero-padded. Decode only the logical K fields.
        let len = if panels == 0 { 0 } else { codes.padded_ncols() };
        let mut local = [T::default(); 256];
        let mut heap;
        let decoded = if let Some(row) = local.get_mut(..len) {
            row
        } else {
            heap = vec![T::default(); len];
            &mut heap[..]
        };
        for (i, row) in a.rows().enumerate() {
            let m = row.meta();
            let coefficients = &mut meta[i / MR];
            coefficients.a[i % MR] = m.a;
            coefficients.b[i % MR] = m.b;
            coefficients.n[i % MR] = m.n;
            if k == 0 {
                continue;
            }
            row.vector()
                .decode_into(&mut decoded[..k], T::from)
                .expect("query scratch covers logical K");
            store_packs(&mut codes, i, decoded);
        }
        Ok(Self {
            codes,
            meta,
            a_bits: A_BITS,
        })
    }

    pub(crate) fn nrows(&self) -> usize {
        self.codes.nrows()
    }

    pub(crate) fn dim(&self) -> usize {
        self.codes.ncols()
    }

    fn panel_bytes(&self) -> Bytes {
        let codes = Elements::<T>::new(MR * self.codes.padded_ncols()).bytes();
        Bytes::new(codes.value() + size_of::<Coefficients<[f32; MR]>>())
    }
}

//--------//
// Driver //
//--------//

/// Each drive overwrites C; results do not accumulate across calls.
pub(crate) struct Driver<
    'a,
    W: ExtraWide<MR, PACK>,
    const MR: usize,
    const NR: usize,
    const PACK: usize,
> {
    arch: W,
    a: &'a PackedA<W::AElem, MR, PACK>,
    b: rowmajor::Ref<'a, u8>,
    decode_tile: DecodeTileFn<W::BElem>,
    c: &'a mut [f32],
    b_rows_per_tile: NonZeroUsize,
}

impl<'a, W: ExtraWide<MR, PACK>, const MR: usize, const NR: usize, const PACK: usize>
    Driver<'a, W, MR, NR, PACK>
{
    /// # Panics
    ///
    /// Panics if K exceeds the accumulator limit for these bit widths or the
    /// canonical document storage size overflows.
    /// Valid integer dot products may still round when converted to f32.
    #[expect(clippy::expect_used)]
    pub(crate) fn new<const B_BITS: usize>(
        arch: W,
        a: &'a PackedA<W::AElem, MR, PACK>,
        b: MatRef<'a, MinMaxMeta<B_BITS>>,
        c: &'a mut [f32],
        cache: Cache,
    ) -> Self
    where
        Unsigned: Representation<B_BITS>,
        Self: driver::Drive,
    {
        const {
            assert!(
                B_BITS <= W::MAX_B_BITS,
                "B bit width exceeds the backend's supported range"
            )
        };
        debug_assert_eq!(b.repr().intrinsic_dim(), a.dim());
        Self::from_canonical(
            arch,
            a,
            b.as_canonical_view()
                .expect("canonical document storage size must not overflow"),
            c,
            cache,
            B_BITS,
            decode_tile::<B_BITS, W::BElem>,
        )
    }

    // Keep common initialization out of the bit-width-specific constructors.
    #[inline(never)]
    fn from_canonical(
        arch: W,
        a: &'a PackedA<W::AElem, MR, PACK>,
        b: rowmajor::Ref<'a, u8>,
        c: &'a mut [f32],
        cache: Cache,
        b_bits: usize,
        decode_tile: DecodeTileFn<W::BElem>,
    ) -> Self {
        let dim = a.dim();
        let a_bits = a.a_bits;
        debug_assert_eq!(a.nrows(), c.len());
        let max = max_k(a_bits, b_bits);
        assert!(
            dim <= max,
            "contraction dimension {dim} exceeds the MinMax{a_bits} x MinMax{b_bits} limit of {max}",
        );
        let b_rows_per_tile = blocking::PackedUnpacked::new(
            cache,
            a.panel_bytes(),
            BScratch::<W::BElem>::row_bytes(dim),
            NR,
        )
        .b_cols_in_l1;
        Self {
            arch,
            a,
            b,
            decode_tile,
            c,
            b_rows_per_tile,
        }
    }
}

impl<W, const MR: usize, const NR: usize, const PACK: usize> driver::Drive
    for Driver<'_, W, MR, NR, PACK>
where
    W: ExtraWide<MR, PACK> + LoadStore<f32, MR>,
{
    fn drive(&mut self) {
        self.arch.run(
            #[inline(always)]
            || {
                self.c.fill(f32::NEG_INFINITY);
                let mut scratch = BScratch::<W::BElem>::default();
                let packs = self.a.codes.padded_ncols() / PACK;
                let panels = gemm::groups(&self.a.codes).chunks_exact(packs);
                for docs in self.b.window_iter(self.b_rows_per_tile) {
                    let tile = scratch.prepare(docs, self.a.dim(), self.decode_tile);
                    // Decode once per document tile. The last query panel
                    // has full packs but only the live lanes have outputs.
                    for ((codes, query), dst) in
                        panels.clone().zip(&self.a.meta).zip(self.c.chunks_mut(MR))
                    {
                        let mut maximum = Maximum::<MR, PACK> {
                            query,
                            docs: tile.meta,
                            dim: tile.codes.ncols(),
                            scores: self.arch.load(dst),
                        };
                        Gemm::<_, Panel<_, NR>>::from_panel(
                            Padded::<W, W::Kernel, MR, PACK>(codes),
                            tile.codes.as_view(),
                            dst.len(),
                        )
                        .run(self.arch, &mut maximum);
                        self.arch.store(maximum.scores, dst);
                    }
                }
            },
        );
    }
}

#[derive(Default)]
struct BScratch<T: Copy + Default> {
    codes: Scratch<T, 128>,
    meta: Scratch<Coefficients<f32>, 16>,
    // Defer initialization of the larger inline tile. A single short
    // document must not clear two KiB of unused word storage.
    tile: Option<[T; 1024]>,
}

// Only decoding is specialized by bit width; allocation and tile views are shared.
type DecodeTileFn<T> = fn(
    source: rowmajor::Ref<'_, u8>,
    codes: rowmajor::Mut<'_, T>,
    coefficients: &mut [Coefficients<f32>],
);

/// Decode canonical rows into the logical columns of an already allocated tile.
/// Shared across architectures with the same decoded element type.
#[inline(never)]
#[expect(
    clippy::expect_used,
    reason = "the driver supplies canonical rows and output dimensions are checked"
)]
fn decode_tile<const B_BITS: usize, T: UnpackedCode>(
    source: rowmajor::Ref<'_, u8>,
    mut codes: rowmajor::Mut<'_, T>,
    coefficients: &mut [Coefficients<f32>],
) where
    Unsigned: Representation<B_BITS>,
{
    let dim = codes.ncols();
    assert_eq!(source.nrows(), codes.nrows(), "one output row per document");
    assert_eq!(
        source.nrows(),
        coefficients.len(),
        "one coefficient record per document"
    );

    for ((bytes, dst), meta) in source.rows().zip(codes.rows_mut()).zip(coefficients) {
        let row =
            DataRef::<B_BITS>::from_canonical_front(bytes, dim).expect("canonical document row");
        *meta = row.meta().into();
        row.vector()
            .decode_into(dst, T::from_code)
            .expect("B output must match the logical code count");
    }
}

/// Each code row has logical K coordinates and one coefficient record.
struct BTile<'a, T> {
    codes: rowmajor::Mut<'a, T>,
    meta: &'a [Coefficients<f32>],
}

impl<T: Copy + Default> BScratch<T> {
    /// Reuse storage for the decoded rows across all query panels.
    ///
    /// # Panics
    ///
    /// Panics if the decoded tile exceeds the address space.
    #[expect(clippy::expect_used)]
    fn prepare(
        &mut self,
        source: rowmajor::Ref<'_, u8>,
        stride: usize,
        decode: DecodeTileFn<T>,
    ) -> BTile<'_, T> {
        let count = source.nrows();
        let len = rowmajor::Layout::<T>::new(count, stride)
            .expect("the document tile fits the cache budget")
            .num_elements();
        let storage = if len > self.codes.inline_capacity() && len <= 1024 {
            &mut self.tile.get_or_insert_with(|| [T::default(); 1024])[..len]
        } else {
            self.codes.resize(len)
        };
        let meta = self.meta.resize(count);
        let mut codes = rowmajor::Mut::try_from_data(storage, count, stride)
            .expect("resized tile storage matches its shape");
        decode(source, codes.as_view_mut(), meta);
        BTile { codes, meta }
    }

    fn row_bytes(dim: usize) -> Bytes {
        let codes = Elements::<T>::new(dim).bytes();
        Bytes::new(codes.value() + size_of::<Coefficients<f32>>())
    }
}

/// A document's scale and offset can change the winner. Compensate each
/// dot product before comparing it with the maximum for this query lane.
struct Maximum<'a, const MR: usize, const PACK: usize> {
    query: &'a Coefficients<[f32; MR]>,
    docs: &'a [Coefficients<f32>],
    dim: usize,
    scores: [f32; MR],
}

impl<W: ExtraWide<MR, PACK>, const MR: usize, const PACK: usize> Epilogue<W, W::Acc>
    for Maximum<'_, MR, PACK>
{
    #[inline(always)]
    #[expect(clippy::expect_used)]
    fn apply<const R: usize, const P: usize>(
        &mut self,
        arch: W,
        row: usize,
        _: usize,
        _: usize,
        products: [[W::Acc; P]; R],
    ) {
        const { assert!(P == 1, "one query panel per reduction") };
        let docs = self.docs[row..]
            .first_chunk::<R>()
            .expect("one coefficient per document");
        let query = Coefficients {
            a: &self.query.a,
            b: &self.query.b,
            n: &self.query.n,
        };
        arch.max_into(
            products.map(|v| v[0]),
            query,
            docs,
            self.dim,
            &mut self.scores,
        );
    }
}

//----------//
// Backends //
//----------//

/// Compensate with logical K and update maxima, ignoring NaNs.
pub(crate) trait ExtraWide<const MR: usize, const PACK: usize>:
    UnsignedDot<MR, PACK>
{
    fn max_into<const NR: usize>(
        self,
        acc: [Self::Acc; NR],
        query: Coefficients<&[f32; MR]>,
        docs: &[Coefficients<f32>; NR],
        k: usize,
        scores: &mut [f32; MR],
    );
}

#[inline(always)]
fn compensated_max_into<I, F, const MR: usize, const NR: usize>(
    arch: F::Arch,
    acc: impl IntoIterator<Item = I>,
    query: Coefficients<&[f32; MR]>,
    docs: &[Coefficients<f32>; NR],
    k: usize,
    scores: &mut [f32; MR],
) where
    I: SIMDCast<f32, Cast = F>,
    F: SIMDVector<Scalar = f32, ConstLanes = Const<MR>>
        + SIMDMinMax
        + Add<Output = F>
        + Mul<Output = F>,
    Const<MR>: SupportedLaneCount,
{
    let a = Coefficients {
        a: F::from_array(arch, *query.a),
        b: F::from_array(arch, *query.b),
        n: F::from_array(arch, *query.n),
    };
    let mut best = F::from_array(arch, *scores);
    for (acc, b) in acc.into_iter().zip(docs) {
        let dot = acc.simd_cast();
        let b = Coefficients {
            a: F::splat(arch, b.a),
            b: F::splat(arch, b.b),
            n: F::splat(arch, b.n),
        };
        let dim = F::splat(arch, k as f32);
        let ip = a.compensate_inner_product(b, dot, dim);
        best = best.max_simd_standard(ip);
    }
    *scores = best.to_array();
}

// One reduction serves every packing that produces the same accumulator.
macro_rules! reduction {
    ($arch:ty, $mr:literal, $acc:ty, $reduce:ident) => {
        impl<const PACK: usize> ExtraWide<$mr, PACK> for $arch
        where
            $arch: UnsignedDot<$mr, PACK, Acc = $acc>,
        {
            #[inline(always)]
            fn max_into<const NR: usize>(
                self,
                acc: [Self::Acc; NR],
                query: Coefficients<&[f32; $mr]>,
                docs: &[Coefficients<f32>; NR],
                k: usize,
                scores: &mut [f32; $mr],
            ) {
                $reduce(self, acc, query, docs, k, scores);
            }
        }
    };
}
reduction!(Scalar, 16, i32x16<Scalar>, compensated_max_into);
reduction!(Scalar, 8, i32x8<Scalar>, compensated_max_into);

#[cfg(target_arch = "x86_64")]
mod x86_64 {
    use super::*;
    use diskann_wide::SplitJoin;
    use diskann_wide::arch::x86_64::{V3, V4};

    #[inline(always)]
    fn compensated_max_into_v3<const NR: usize>(
        arch: V3,
        acc: [i32x16<V3>; NR],
        query: Coefficients<&[f32; 16]>,
        docs: &[Coefficients<f32>; NR],
        k: usize,
        scores: &mut [f32; 16],
    ) {
        let a = query.a.as_chunks::<8>().0;
        let b = query.b.as_chunks::<8>().0;
        let n = query.n.as_chunks::<8>().0;
        let scores = scores.as_chunks_mut::<8>().0;
        // Finish one native-width row group before loading the next group's coefficients.
        compensated_max_into(
            arch,
            acc.iter().map(|v| v.split().lo),
            Coefficients {
                a: &a[0],
                b: &b[0],
                n: &n[0],
            },
            docs,
            k,
            &mut scores[0],
        );
        compensated_max_into(
            arch,
            acc.iter().map(|v| v.split().hi),
            Coefficients {
                a: &a[1],
                b: &b[1],
                n: &n[1],
            },
            docs,
            k,
            &mut scores[1],
        );
    }

    reduction!(V3, 8, i32x8<V3>, compensated_max_into);
    reduction!(V3, 16, i32x16<V3>, compensated_max_into_v3);
    reduction!(V4, 16, i32x16<V4>, compensated_max_into);
}

#[cfg(target_arch = "aarch64")]
mod aarch64 {
    use super::*;
    use diskann_wide::arch::aarch64::Neon;

    diskann_wide::alias!(u32x8<W> = u32x8);
    diskann_wide::alias!(u32x16<W> = u32x16);

    reduction!(Neon, 8, u32x8<Neon>, compensated_max_into);
    reduction!(Neon, 16, u32x16<Neon>, compensated_max_into);
}

#[cfg(test)]
mod tests {
    use super::*;

    use diskann_vector::PureDistanceFunction;
    use rand::{Rng, SeedableRng, rngs::StdRng};

    use crate::{
        bits::{Representation, Unsigned},
        distances,
        matrix_kernels::{gemm::PanelProduct, maxsim::test::packed_x_unpacked_test_dims},
        minmax::{DataRef, MinMaxCompensation, MinMaxIP},
        multi_vector::{Defaulted, Mat},
        test_util::Check,
    };

    fn random_minmax_matrix<const BITS: usize>(
        rows: usize,
        k: usize,
        rng: &mut StdRng,
    ) -> Mat<MinMaxMeta<BITS>>
    where
        Unsigned: Representation<BITS>,
    {
        let mut mat = Mat::new(MinMaxMeta::<BITS>::new(rows, k), Defaulted).unwrap();
        for mut row in mat.rows_mut() {
            let a = rng.random_range(0.001..2.0);
            let b = rng.random_range(-3.0..3.0);
            let mut sum = 0;
            for j in 0..k {
                let code = rng.random_range(0..(1 << BITS));
                row.vector_mut().set(j, code).unwrap();
                sum += code;
            }
            row.set_meta(MinMaxCompensation {
                dim: k as u32,
                a,
                b,
                n: a * sum as f32,
                norm_squared: 0.0,
            });
        }
        mat
    }

    fn reference_max_inner_products<const A_BITS: usize, const B_BITS: usize>(
        a: MatRef<'_, MinMaxMeta<A_BITS>>,
        b: MatRef<'_, MinMaxMeta<B_BITS>>,
    ) -> Vec<f32>
    where
        Unsigned: Representation<A_BITS> + Representation<B_BITS>,
    {
        let k = a.repr().intrinsic_dim();
        assert_eq!(k, b.repr().intrinsic_dim());
        a.rows()
            .map(|a| {
                let av = a.vector();
                let am = a.meta();
                b.rows()
                    .map(|b| {
                        let bv = b.vector();
                        let bm = b.meta();
                        let dot: u64 = (0..k)
                            .map(|j| av.get(j).unwrap() as u64 * bv.get(j).unwrap() as u64)
                            .sum();
                        ((am.a * bm.a) * dot as f32 + am.n * bm.b)
                            + bm.n * am.b
                            + (am.b * bm.b) * k as f32
                    })
                    .fold(f32::NEG_INFINITY, f32::max)
            })
            .collect()
    }

    #[track_caller]
    fn assert_scores_close(actual: &[f32], expected: &[f32], context: std::fmt::Arguments<'_>) {
        assert_eq!(actual.len(), expected.len(), "{context}");
        for (i, (&got, &want)) in actual.iter().zip(expected).enumerate() {
            if got == want {
                continue;
            }
            assert!(
                got.is_finite() && want.is_finite(),
                "{context}: row {i}: got {got}, expected {want}"
            );
            Check::absrel(1e-5, 1e-5)
                .check(got, want)
                .unwrap_or_else(|err| panic!("{context}: row {i}: {err}"));
        }
    }

    fn checked_driver<
        'a,
        W,
        const B_BITS: usize,
        const MR: usize,
        const NR: usize,
        const PACK: usize,
    >(
        arch: W,
        a: &'a PackedA<W::AElem, MR, PACK>,
        b: MatRef<'a, MinMaxMeta<B_BITS>>,
        c: &'a mut [f32],
    ) -> Driver<'a, W, MR, NR, PACK>
    where
        W: ExtraWide<MR, PACK> + LoadStore<f32, MR>,
        Unsigned: Representation<B_BITS>,
    {
        assert!(a.codes.nrows() > 0 && a.codes.ncols() > 0);
        assert_eq!(a.codes.nrows(), c.len());
        assert_eq!(a.codes.ncols(), b.repr().intrinsic_dim());
        Driver::<W, MR, NR, PACK>::new(arch, a, b, c, Cache::detect())
    }

    fn assert_driver_contract<
        W,
        const B_BITS: usize,
        const MR: usize,
        const NR: usize,
        const PACK: usize,
    >(
        arch: W,
    ) where
        W: ExtraWide<MR, PACK> + LoadStore<f32, MR>,
        Unsigned: Representation<B_BITS>,
    {
        let mut rng = StdRng::seed_from_u64(0x63de91a0ba5c8742);
        for shape in packed_x_unpacked_test_dims(MR, NR) {
            for k in [shape.k, shape.k.next_multiple_of(PACK)] {
                let a = random_minmax_matrix::<8>(shape.total_a_rows, k, &mut rng);
                let b = random_minmax_matrix::<B_BITS>(shape.total_b_cols, k, &mut rng);
                let packed = PackedA::<W::AElem, MR, PACK>::new::<8>(a.as_view()).unwrap();
                let expected = reference_max_inner_products::<8, B_BITS>(a.as_view(), b.as_view());
                let mut guarded = vec![654321.0; a.num_vectors() + 2];
                let mut driver = checked_driver::<_, B_BITS, MR, NR, PACK>(
                    arch,
                    &packed,
                    b.as_view(),
                    &mut guarded[1..=a.num_vectors()],
                );
                driver.b_rows_per_tile = NonZeroUsize::new(shape.b_cols_per_tile).unwrap();
                driver.c.fill(f32::INFINITY);
                driver::Drive::drive(&mut driver);
                assert_scores_close(
                    driver.c,
                    &expected,
                    format_args!(
                        "forced B tiling: {shape:?}, K={k}, MR={MR}, NR={NR}, PACK={PACK}"
                    ),
                );
                assert_eq!(guarded[0], 654321.0);
                assert_eq!(guarded[a.num_vectors() + 1], 654321.0);
            }
        }
        assert_compensated_reduction::<W, B_BITS, MR, NR, PACK>(arch);

        let a = random_minmax_matrix::<8>(MR + 1, 5, &mut rng);
        let b = random_minmax_matrix::<B_BITS>(0, 5, &mut rng);
        let packed = PackedA::<W::AElem, MR, PACK>::new::<8>(a.as_view()).unwrap();
        let mut c = vec![f32::INFINITY; a.num_vectors()];
        driver::Drive::drive(&mut checked_driver::<_, B_BITS, MR, NR, PACK>(
            arch,
            &packed,
            b.as_view(),
            &mut c,
        ));
        assert_eq!(c, vec![f32::NEG_INFINITY; a.num_vectors()]);
    }

    fn constant_minmax_matrix<const BITS: usize>(
        rows: usize,
        k: usize,
        code: i64,
        a: f32,
        b: f32,
    ) -> Mat<MinMaxMeta<BITS>>
    where
        Unsigned: Representation<BITS>,
    {
        let mut mat = Mat::new(MinMaxMeta::<BITS>::new(rows, k), Defaulted).unwrap();
        for mut row in mat.rows_mut() {
            for j in 0..k {
                row.vector_mut().set(j, code).unwrap();
            }
            row.set_meta(MinMaxCompensation {
                dim: k as u32,
                a,
                b,
                n: a * (k as f32 * code as f32),
                norm_squared: 0.0,
            });
        }
        mat
    }

    #[test]
    fn last_quad_and_document_tail_can_change_the_compensated_winner() {
        use crate::{
            minmax::build_minmax_max_sim,
            multi_vector::{MaxSimIsa, QueryMatRef},
        };

        // The first 16 queries represent +1 in each coordinate. The last
        // represents -1. Five dimensions leave nonzero offsets on a padded pack.
        let mut a = constant_minmax_matrix::<8>(17, 5, 255, 1.0, -254.0);
        a.get_row_mut(16).unwrap().set_meta(MinMaxCompensation {
            dim: 5,
            a: 1.0,
            b: -256.0,
            n: 5.0 * 255.0,
            norm_squared: 0.0,
        });

        // The first eight documents represent [1; 5]. The last has smaller
        // codes but represents [2, 2, 2, 2, 3]. Its dot product is 11 or -11.
        let mut b = constant_minmax_matrix::<4>(9, 5, 15, 1.0, -14.0);
        let mut tail = b.get_row_mut(8).unwrap();
        for (i, code) in [1, 1, 1, 1, 2].into_iter().enumerate() {
            tail.vector_mut().set(i, code).unwrap();
        }
        tail.set_meta(MinMaxCompensation {
            dim: 5,
            a: 1.0,
            b: 1.0,
            n: 6.0,
            norm_squared: 0.0,
        });
        let mut expected = [-11.0; 17];
        expected[16] = 5.0; // The negative query prefers -5 to -11.

        for isa in [MaxSimIsa::Scalar, MaxSimIsa::Auto] {
            let kernel = build_minmax_max_sim::<8, 4>(isa, QueryMatRef::from(a.as_view())).unwrap();
            let mut scores = [f32::NAN; 17];
            kernel.compute_max_sim(b.as_view(), &mut scores).unwrap();
            assert_eq!(scores, expected, "{isa:?}");
        }
    }

    #[test]
    fn decodes_documents_once_per_tile() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        static CALLS: AtomicUsize = AtomicUsize::new(0);

        fn counting_decode<const B_BITS: usize>(
            source: rowmajor::Ref<'_, u8>,
            codes: rowmajor::Mut<'_, i16>,
            coefficients: &mut [Coefficients<f32>],
        ) where
            Unsigned: Representation<B_BITS>,
        {
            CALLS.fetch_add(1, Ordering::Relaxed);
            decode_tile::<B_BITS, _>(source, codes, coefficients);
        }

        fn check<const B_BITS: usize>()
        where
            Unsigned: Representation<B_BITS>,
        {
            let mut rng = StdRng::seed_from_u64(0xf9380b5db7cb9e41);
            for rows in [1, 17] {
                for docs in [0, 1, 4, 5, 11] {
                    let a = random_minmax_matrix::<B_BITS>(rows, 5, &mut rng);
                    let b = random_minmax_matrix::<B_BITS>(docs, 5, &mut rng);
                    let packed = PackedA::<i16, 8, 2>::new(a.as_view()).unwrap();
                    let expected = reference_max_inner_products(a.as_view(), b.as_view());
                    let mut scores = vec![f32::NAN; rows];
                    let mut driver = checked_driver::<_, B_BITS, 8, 2, 2>(
                        Scalar::new(),
                        &packed,
                        b.as_view(),
                        &mut scores,
                    );
                    driver.b_rows_per_tile = NonZeroUsize::new(4).unwrap();
                    driver.decode_tile = counting_decode::<B_BITS>;
                    CALLS.store(0, Ordering::Relaxed);
                    for iteration in 1..=2 {
                        driver::Drive::drive(&mut driver);
                        assert_eq!(
                            CALLS.load(Ordering::Relaxed),
                            iteration * docs.div_ceil(4),
                            "B_BITS={B_BITS}, rows={rows}, docs={docs}",
                        );
                        assert_scores_close(
                            driver.c,
                            &expected,
                            format_args!("B_BITS={B_BITS}, rows={rows}, docs={docs}"),
                        );
                    }
                }
            }
        }

        check::<1>();
        check::<2>();
        check::<3>();
        check::<4>();
        check::<5>();
        check::<6>();
        check::<7>();
        check::<8>();
    }

    fn assert_compensated_reduction<
        W,
        const B_BITS: usize,
        const MR: usize,
        const NR: usize,
        const PACK: usize,
    >(
        arch: W,
    ) where
        W: ExtraWide<MR, PACK> + LoadStore<f32, MR>,
        Unsigned: Representation<B_BITS>,
    {
        let a = constant_minmax_matrix::<8>(MR + 1, 3, 1, 1.0, 0.0);
        let mut b = constant_minmax_matrix::<B_BITS>(NR + 1, 3, (1 << B_BITS) - 1, 1.0, 0.0);
        let winner_scale = (1 << B_BITS) as f32;
        {
            let mut row = b.get_row_mut(0).unwrap();
            row.vector_mut().set(0, 1).unwrap();
            row.vector_mut().set(1, 1).unwrap();
            row.vector_mut().set(2, 1).unwrap();
            row.set_meta(MinMaxCompensation {
                dim: 3,
                a: winner_scale,
                b: 0.0,
                n: 3.0 * winner_scale,
                norm_squared: 0.0,
            });
        }
        let packed = PackedA::<W::AElem, MR, PACK>::new::<8>(a.as_view()).unwrap();
        let mut c = vec![0.0; MR + 1];
        let mut driver =
            checked_driver::<_, B_BITS, MR, NR, PACK>(arch, &packed, b.as_view(), &mut c);
        // The first tile contains competing raw dots; its compensated winner must survive the tail.
        driver.b_rows_per_tile = NonZeroUsize::new(NR).unwrap();
        driver::Drive::drive(&mut driver);
        assert_eq!(c, vec![3.0 * winner_scale; MR + 1]);

        let a = constant_minmax_matrix::<8>(MR + 1, 3, 1, 1.0, -2.0);
        let b = constant_minmax_matrix::<B_BITS>((NR - 1).max(1), 3, 1, 1.0, 0.0);
        let packed = PackedA::<W::AElem, MR, PACK>::new::<8>(a.as_view()).unwrap();
        driver::Drive::drive(&mut checked_driver::<_, B_BITS, MR, NR, PACK>(
            arch,
            &packed,
            b.as_view(),
            &mut c,
        ));
        // Invalid B lanes must not introduce a zero candidate.
        assert_eq!(c, vec![-3.0; MR + 1]);
    }

    #[cfg(not(miri))]
    #[test]
    fn accumulator_is_exact_at_dimension_limit() {
        let arch = Scalar::new();
        let k = max_k(8, 8);
        let a = constant_minmax_matrix::<8>(1, k, 255, 1.0, 0.0);
        let b = constant_minmax_matrix::<8>(1, k, 255, 1.0, 0.0);
        let packed = PackedA::<i16, 8, 2>::new(a.as_view()).unwrap();
        let mut c = [0.0];
        driver::Drive::drive(&mut checked_driver::<_, 8, 8, 2, 2>(
            arch,
            &packed,
            b.as_view(),
            &mut c,
        ));
        assert_eq!(c[0], (k * 255 * 255) as f32);
    }

    #[test]
    fn scalar_driver_obeys_maxsim_contract() {
        assert_driver_contract::<Scalar, 4, 16, 2, 4>(Scalar::new());
        assert_driver_target_shapes::<Scalar, 4, 16, 2, 4>(Scalar::new());
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_driver_obeys_maxsim_contract() {
        if let Some(arch) = diskann_wide::arch::x86_64::V3::new_checked() {
            assert_driver_contract::<_, 4, 16, 4, 4>(arch);
            assert_driver_target_shapes::<_, 4, 16, 4, 4>(arch);
        } else {
            eprintln!("AVX2 unavailable; backend not executed");
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx512_driver_obeys_maxsim_contract() {
        if let Some(arch) = diskann_wide::arch::x86_64::V4::new_checked() {
            assert_driver_contract::<_, 4, 16, 8, 4>(arch);
            assert_driver_target_shapes::<_, 4, 16, 8, 4>(arch);
        } else {
            eprintln!("V4 unavailable; backend not executed");
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_driver_obeys_maxsim_contract() {
        if let Some(arch) = diskann_wide::arch::aarch64::Neon::new_checked() {
            assert_driver_contract::<_, 4, 16, 4, 4>(arch);
            assert_driver_target_shapes::<_, 4, 16, 4, 4>(arch);
        } else {
            eprintln!("Neon/dotprod unavailable; backend not executed");
        }
    }

    #[test]
    fn smaller_panels_preserve_tiling_and_nan_reduction() {
        fn check<W, const B_BITS: usize, const NR: usize, const PACK: usize>(arch: W)
        where
            W: ExtraWide<8, PACK> + LoadStore<f32, 8>,
            Unsigned: Representation<B_BITS>,
        {
            assert_driver_contract::<W, B_BITS, 8, NR, PACK>(arch);
            assert_microkernel_nan_reduction::<W, 8, NR, PACK>(arch);
        }
        check::<_, 8, 2, 2>(Scalar::new());
        #[cfg(target_arch = "x86_64")]
        if let Some(arch) = diskann_wide::arch::x86_64::V3::new_checked() {
            check::<_, 4, 4, 4>(arch);
            check::<_, 8, 4, 2>(arch);
        }
        #[cfg(target_arch = "aarch64")]
        if let Some(arch) = diskann_wide::arch::aarch64::Neon::new_checked() {
            check::<_, 8, 4, 4>(arch);
        }
    }

    fn assert_a_packing<T, const A_BITS: usize, const MR: usize, const PACK: usize>()
    where
        T: Copy + Default + From<u8> + PartialEq + std::fmt::Debug,
        Unsigned: Representation<A_BITS>,
    {
        for (m, k) in [(0, 0), (0, 5), (3, 0)] {
            let a = constant_minmax_matrix::<A_BITS>(m, k, 0, 1.0, 0.0);
            let packed = PackedA::<T, MR, PACK>::new(a.as_view()).unwrap();
            assert_eq!(packed.codes.nrows(), m);
            assert_eq!(packed.codes.ncols(), k);
            assert!(packed.codes.as_slice().is_empty());
        }
        let mut rng = StdRng::seed_from_u64(0x0ae4b97f2c186d35);
        // Cross the scratch boundary with full and partial K packs.
        let dims: &[usize] = if cfg!(miri) {
            &[5]
        } else {
            &[5, 255, 256, 257]
        };
        for &k in dims {
            let a = random_minmax_matrix::<A_BITS>(MR + 1, k, &mut rng);
            let packed = PackedA::<T, MR, PACK>::new(a.as_view()).unwrap();
            let padded_cols = k.next_multiple_of(PACK);
            assert_eq!(packed.codes.nrows(), MR + 1);
            assert_eq!(packed.codes.ncols(), k);
            assert_eq!(packed.codes.padded_nrows(), 2 * MR);
            assert_eq!(packed.codes.padded_ncols(), padded_cols);
            for row in 0..2 * MR {
                for col in 0..padded_cols {
                    let index = (row / MR) * MR * padded_cols
                        + (col / PACK) * MR * PACK
                        + (row % MR) * PACK
                        + col % PACK;
                    let expected = if row <= MR && col < k {
                        T::from(a.get_row(row).unwrap().vector().get(col).unwrap() as u8)
                    } else {
                        T::default()
                    };
                    assert_eq!(packed.codes.as_slice()[index], expected);
                }
                let meta = a.get_row(row).map(|v| v.meta()).unwrap_or_default();
                let panel = &packed.meta[row / MR];
                assert_eq!(panel.a[row % MR], meta.a);
                assert_eq!(panel.b[row % MR], meta.b);
                assert_eq!(panel.n[row % MR], meta.n);
            }
        }
    }

    #[test]
    fn a_packing_preserves_codes_metadata_and_padding() {
        macro_rules! check {
            ($($bits:literal),+) => {$(
                assert_a_packing::<u8, $bits, 16, 4>();
                assert_a_packing::<i16, $bits, 16, 2>();
            )+};
        }
        check!(1, 2, 3, 4, 5, 6, 7, 8);
        assert_a_packing::<i16, 3, 8, 2>();
    }

    #[test]
    fn cache_footprints_match_prepared_layouts() {
        fn check<T: Copy + Default + From<u8>, const PACK: usize>(
            cases: [(usize, usize, usize); 2],
        ) {
            for (k, a_bytes, b_bytes) in cases {
                assert_eq!(BScratch::<T>::row_bytes(k).value(), b_bytes);
                for rows in [1, 16, 17] {
                    let a = constant_minmax_matrix::<8>(rows, k, 0, 1.0, 0.0);
                    let packed = PackedA::<T, 16, PACK>::new(a.as_view()).unwrap();
                    assert_eq!(packed.panel_bytes().value(), a_bytes);
                }
            }
        }
        check::<u8, 4>([(256, 4288, 268), (257, 4352, 269)]);
        check::<i16, 2>([(256, 8384, 524), (257, 8448, 526)]);
    }

    #[test]
    fn compact_metadata_preserves_scores_across_tile_sizes() {
        let arch = Scalar::new();
        let mut rng = StdRng::seed_from_u64(0x9f23ea1640b187ac);
        let a = random_minmax_matrix::<8>(9, 3, &mut rng);
        let b = random_minmax_matrix::<8>(11, 3, &mut rng);
        let packed = PackedA::<i16, 8, 2>::new(a.as_view()).unwrap();
        // This budget gives different rounded tiles for compact and canonical metadata.
        let cache = Cache::new(
            NonZeroUsize::new(packed.panel_bytes().value() + 81).unwrap(),
            NonZeroUsize::new(4096).unwrap(),
        );
        let expected = reference_max_inner_products(a.as_view(), b.as_view());
        let mut scores = vec![f32::NAN; a.num_vectors()];
        let mut driver = Driver::<_, 8, 2, 2>::new(arch, &packed, b.as_view(), &mut scores, cache);
        assert_eq!(driver.b_rows_per_tile.get(), 6);
        driver::Drive::drive(&mut driver);
        assert_scores_close(driver.c, &expected, format_args!("compact metadata tiling"));

        let previous_row_bytes = Bytes::new(4 * size_of::<i16>() + size_of::<MinMaxCompensation>());
        driver.b_rows_per_tile =
            blocking::PackedUnpacked::new(cache, packed.panel_bytes(), previous_row_bytes, 2)
                .b_cols_in_l1;
        assert_eq!(driver.b_rows_per_tile.get(), 4);
        driver::Drive::drive(&mut driver);
        assert_scores_close(
            driver.c,
            &expected,
            format_args!("previous metadata tiling"),
        );
    }

    #[test]
    fn b_preparation_preserves_metadata_and_logical_stride() {
        macro_rules! check {
            ($($bits:literal),+) => {$(
                assert_b_preparation::<i8, $bits, 4>(-1, |code| code as i8);
                assert_b_preparation::<i16, $bits, 2>(-1, i16::from);
                assert_b_preparation::<u8, $bits, 4>(u8::MAX, |code| code);
            )+};
        }
        check!(1, 2, 3, 4, 5, 6, 7);
        assert_b_preparation::<i16, 8, 2>(-1, i16::from);
        assert_b_preparation::<u8, 8, 4>(u8::MAX, |code| code);
    }

    #[test]
    fn epilogue_compensates_full_blocks_and_tails_at_their_row_offsets() {
        let query = Coefficients {
            a: [1.0; 16],
            b: [1.0; 16],
            n: [0.0; 16],
        };
        // Zero code products leave only the document sum. Reading the
        // first coefficients again would incorrectly preserve the old best.
        let docs = [1.0, 2.0, 4.0, 3.0, 5.0].map(|n| Coefficients {
            n,
            ..Default::default()
        });
        let arch = Scalar::new();
        let mut maximum = Maximum::<16, 4> {
            query: &query,
            docs: &docs,
            dim: 3,
            scores: [2.0; 16],
        };
        let zero = i32x16::<Scalar>::default(arch);
        maximum.apply(arch, 2, 0, 16, [[zero]; 2]);
        assert_eq!(maximum.scores, [4.0; 16]);
        maximum.apply(arch, 4, 0, 16, [[zero]]);
        assert_eq!(maximum.scores, [5.0; 16]);
    }

    fn assert_b_preparation<T, const B_BITS: usize, const PACK: usize>(
        sentinel: T,
        convert: impl Fn(u8) -> T,
    ) where
        T: UnpackedCode + PartialEq + std::fmt::Debug,
        Unsigned: Representation<B_BITS>,
    {
        let mut scratch = BScratch::<T>::default();
        for dim in [1, PACK - 1, PACK, PACK + 1, 8, 15, 16, 17, 64, 65] {
            let stride = crate::minmax::Data::<B_BITS>::canonical_bytes(dim);
            // Unaligned storage and dirty high bits exercise the packed input boundary.
            let n = scratch.meta.inline_capacity() + 1;
            let mut storage = vec![0xff; 1 + n * stride];
            let bytes = &mut storage[1..];
            for (i, raw) in bytes.chunks_exact_mut(stride).enumerate() {
                let mut row =
                    crate::minmax::DataMutRef::<B_BITS>::from_canonical_front_mut(raw, dim)
                        .unwrap();
                let mut sum = 0;
                let max_code = (1 << B_BITS) - 1;
                for j in 0..dim {
                    let code = (max_code - ((i + j) & max_code)) as i64;
                    row.vector_mut().set(j, code).unwrap();
                    sum += code;
                }
                let scale = (i + 1) as f32 * 0.25;
                row.set_meta(MinMaxCompensation {
                    dim: dim as u32,
                    a: scale,
                    b: i as f32 - 3.0,
                    n: scale * sum as f32,
                    norm_squared: (i * i + 1) as f32,
                });
            }
            let b = MatRef::new(MinMaxMeta::<B_BITS>::new(n, dim), bytes).unwrap();
            let source = b.as_canonical_view().unwrap();
            // Cross the inline limit in both directions with dirty scratch.
            for (start, count) in [(0, n), (1, n - 1), (2, 1), (0, n), (1, 2)] {
                scratch.codes.fill(sentinel);
                if let Some(tile) = &mut scratch.tile {
                    tile.fill(sentinel);
                }
                scratch.meta.fill(Coefficients::default());
                let tile = scratch.prepare(
                    source.subview(start..start + count).unwrap(),
                    dim,
                    decode_tile::<B_BITS, T>,
                );
                let codes = tile.codes.as_slice();
                assert_eq!(codes.len(), count * dim);
                assert_eq!(tile.meta.len(), count);
                for i in 0..count {
                    let row = b.get_row(start + i).unwrap();
                    let expected = row.meta();
                    let actual = tile.meta[i];
                    assert_eq!(
                        (actual.a, actual.b, actual.n),
                        (expected.a, expected.b, expected.n),
                    );
                    for j in 0..dim {
                        assert_eq!(
                            codes[i * dim + j],
                            convert(row.vector().get(j).unwrap() as u8),
                            "B tile: K={dim}, start={start}, count={count}, row={i}, column={j}"
                        );
                    }
                }
            }
        }
    }

    fn assert_driver_target_shapes<
        W,
        const B_BITS: usize,
        const MR: usize,
        const NR: usize,
        const PACK: usize,
    >(
        arch: W,
    ) where
        W: ExtraWide<MR, PACK> + LoadStore<f32, MR>,
        Unsigned: Representation<B_BITS>,
    {
        let mut rng = StdRng::seed_from_u64(0x8f61d9c34a257be0);
        let mut shapes: Vec<_> = (1..NR).map(|n| (MR + 1, n, PACK + 1)).collect();
        if !cfg!(miri) {
            shapes.extend([(16, 16, 256), (17, 17, 257)]);
        }
        for (m, n, k) in shapes {
            let a = random_minmax_matrix::<8>(m, k, &mut rng);
            let b = random_minmax_matrix::<B_BITS>(n, k, &mut rng);
            let expected = reference_max_inner_products::<8, B_BITS>(a.as_view(), b.as_view());
            let packed = PackedA::<W::AElem, MR, PACK>::new::<8>(a.as_view()).unwrap();
            let mut c = vec![f32::INFINITY; m];
            driver::Drive::drive(&mut checked_driver::<_, B_BITS, MR, NR, PACK>(
                arch,
                &packed,
                b.as_view(),
                &mut c,
            ));
            assert_scores_close(
                &c,
                &expected,
                format_args!("M={m}, N={n}, K={k}, MR={MR}, NR={NR}, PACK={PACK}"),
            );
        }
    }

    fn assert_microkernel_nan_reduction<W, const MR: usize, const NR: usize, const PACK: usize>(
        arch: W,
    ) where
        W: ExtraWide<MR, PACK>,
    {
        arch.run(|| {
            let mut n = [0.0; MR];
            n[MR - 1] = f32::NAN;
            let a_meta = Coefficients {
                a: [1.0; MR],
                b: [1.0; MR],
                n,
            };
            for (initial, score) in [
                (f32::NEG_INFINITY, f32::NAN),
                (f32::NEG_INFINITY, 5.0),
                (f32::NEG_INFINITY, -5.0),
                (f32::NEG_INFINITY, f32::INFINITY),
                (7.0, f32::NAN),
            ] {
                for column in [0, NR - 1] {
                    let mut b_meta = [Coefficients {
                        a: 1.0,
                        b: 0.0,
                        n: f32::NAN,
                    }; NR];
                    b_meta[column].n = score;
                    let mut maximum = Maximum::<MR, PACK> {
                        query: &a_meta,
                        docs: &b_meta,
                        dim: 1,
                        scores: [initial; MR],
                    };
                    maximum.apply(arch, 0, 0, MR, [[W::Acc::default(arch)]; NR]);
                    let c = maximum.scores;
                    let mut expected = [initial.max(score); MR];
                    expected[MR - 1] = initial;
                    assert_eq!(
                        c, expected,
                        "NaN reduction: initial={initial}, score={score}, column={column}",
                    );
                }
            }
        });
    }

    #[test]
    fn scalar_microkernel_ignores_nan_candidates() {
        assert_microkernel_nan_reduction::<Scalar, 16, 2, 4>(Scalar::new());
        assert_microkernel_nan_reduction::<Scalar, 16, 4, 2>(Scalar::new());
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_microkernel_ignores_nan_candidates() {
        if let Some(arch) = diskann_wide::arch::x86_64::V3::new_checked() {
            assert_microkernel_nan_reduction::<_, 16, 4, 4>(arch);
            assert_microkernel_nan_reduction::<_, 16, 4, 2>(arch);
        } else {
            eprintln!("AVX2 unavailable; NaN regression not executed");
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_half_reduction_matches_whole_rows() {
        use diskann_wide::{Architecture, arch::x86_64::V3};

        fn check<const NR: usize>(arch: V3) {
            arch.run(|| {
                let acc: [i32x16<V3>; NR] = core::array::from_fn(|j| {
                    i32x16::<V3>::from_array(
                        arch,
                        core::array::from_fn(|i| (i * 37 + j * 11) as i32),
                    )
                });
                let a = core::array::from_fn(|i| (i + 1) as f32 * 0.125);
                let b = core::array::from_fn(|i| i as f32 * 0.25 - 2.0);
                let mut n = core::array::from_fn(|i| i as f32 * 0.75);
                n[9] = f32::NAN;
                let query = Coefficients {
                    a: &a,
                    b: &b,
                    n: &n,
                };
                let mut docs: [Coefficients<f32>; NR] = core::array::from_fn(|j| Coefficients {
                    a: (j + 1) as f32 * 0.25,
                    b: 1.0 - j as f32,
                    n: j as f32 * 0.5,
                });
                for special in [0.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                    docs[NR - 1].n = special;
                    let initial = core::array::from_fn(|i| {
                        if i.is_multiple_of(2) {
                            f32::NEG_INFINITY
                        } else {
                            i as f32
                        }
                    });
                    let mut expected = initial;
                    compensated_max_into(arch, acc, query, &docs, 31, &mut expected);
                    let mut pair = initial;
                    let mut quad = initial;
                    <V3 as ExtraWide<16, 2>>::max_into(arch, acc, query, &docs, 31, &mut pair);
                    <V3 as ExtraWide<16, 4>>::max_into(arch, acc, query, &docs, 31, &mut quad);
                    assert_eq!(
                        pair.map(f32::to_bits),
                        expected.map(f32::to_bits),
                        "NR={NR}"
                    );
                    assert_eq!(
                        quad.map(f32::to_bits),
                        expected.map(f32::to_bits),
                        "NR={NR}"
                    );
                }
            });
        }

        if let Some(arch) = V3::new_checked() {
            check::<1>(arch);
            check::<2>(arch);
            check::<4>(arch);
            check::<6>(arch);
            check::<8>(arch);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx512_microkernel_ignores_nan_candidates() {
        if let Some(arch) = diskann_wide::arch::x86_64::V4::new_checked() {
            assert_microkernel_nan_reduction::<_, 16, 8, 4>(arch);
            assert_microkernel_nan_reduction::<_, 16, 8, 2>(arch);
        } else {
            eprintln!("V4 unavailable; NaN regression not executed");
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_microkernel_ignores_nan_candidates() {
        if let Some(arch) = diskann_wide::arch::aarch64::Neon::new_checked() {
            assert_microkernel_nan_reduction::<_, 16, 4, 4>(arch);
        } else {
            eprintln!("Neon/dotprod unavailable; NaN regression not executed");
        }
    }

    mod all_widths {
        use super::*;

        fn assert_backend_code_range<W, const MR: usize, const PACK: usize>(arch: W)
        where
            W: ExtraWide<MR, PACK>,
        {
            assert!((1..=8).contains(&W::MAX_B_BITS));
            let max_b = u8::MAX >> (8 - W::MAX_B_BITS);
            arch.run(|| {
                // Two consecutive packs catch both saturating pair sums
                // and an accumulator reset between packs.
                let group = std::array::from_fn(|i| {
                    [W::AElem::from(if i.is_multiple_of(2) { u8::MAX } else { 1 }); PACK]
                });
                let codes = [group; 2];
                let b_codes = vec![W::BElem::from_code(max_b); 2 * PACK];
                let [acc] = Padded::<W, W::Kernel, MR, PACK>(&codes).product::<1>(
                    arch,
                    rowmajor::Ref::row_vector(&b_codes),
                    0,
                );
                let coefficients = Coefficients {
                    a: &[1.0; MR],
                    b: &[0.0; MR],
                    n: &[0.0; MR],
                };
                let mut actual = [f32::NEG_INFINITY; MR];
                arch.max_into(
                    [acc],
                    coefficients,
                    &[Coefficients {
                        a: 1.0,
                        ..Default::default()
                    }],
                    2 * PACK,
                    &mut actual,
                );
                assert_eq!(
                    actual,
                    core::array::from_fn(|i| {
                        let a = if i.is_multiple_of(2) { 255 } else { 1 };
                        (2 * PACK * a * usize::from(max_b)) as f32
                    }),
                );
            });
        }

        fn assert_dimension_limit<const A_BITS: usize, const B_BITS: usize>() {
            let max_a = (1u64 << A_BITS) - 1;
            let max_b = (1u64 << B_BITS) - 1;
            let limit = max_k(A_BITS, B_BITS) as u64;
            assert!(limit * max_a * max_b <= i32::MAX as u64);
            assert!((limit + 1) * max_a * max_b > i32::MAX as u64);
        }

        #[test]
        fn dimension_limits_cover_all_input_widths() {
            fn check_a<const A_BITS: usize>() {
                assert_dimension_limit::<A_BITS, 1>();
                assert_dimension_limit::<A_BITS, 2>();
                assert_dimension_limit::<A_BITS, 3>();
                assert_dimension_limit::<A_BITS, 4>();
                assert_dimension_limit::<A_BITS, 5>();
                assert_dimension_limit::<A_BITS, 6>();
                assert_dimension_limit::<A_BITS, 7>();
                assert_dimension_limit::<A_BITS, 8>();
            }
            check_a::<1>();
            check_a::<2>();
            check_a::<3>();
            check_a::<4>();
            check_a::<5>();
            check_a::<6>();
            check_a::<7>();
            check_a::<8>();
        }

        #[test]
        fn scalar_backends_cover_supported_code_ranges() {
            assert_backend_code_range::<_, 16, 2>(Scalar::new());
            assert_backend_code_range::<_, 16, 4>(Scalar::new());
            assert_backend_code_range::<_, 8, 2>(Scalar::new());
        }

        #[cfg(target_arch = "x86_64")]
        #[test]
        fn avx2_backends_cover_supported_code_ranges() {
            if let Some(arch) = diskann_wide::arch::x86_64::V3::new_checked() {
                assert_backend_code_range::<_, 16, 2>(arch);
                assert_backend_code_range::<_, 16, 4>(arch);
                assert_backend_code_range::<_, 8, 2>(arch);
                assert_backend_code_range::<_, 8, 4>(arch);
            } else {
                eprintln!("AVX2 unavailable; all-width regression not executed");
            }
        }

        #[cfg(target_arch = "x86_64")]
        #[test]
        fn avx512_backends_cover_supported_code_ranges() {
            if let Some(arch) = diskann_wide::arch::x86_64::V4::new_checked() {
                assert_backend_code_range::<_, 16, 2>(arch);
                assert_backend_code_range::<_, 16, 4>(arch);
            } else {
                eprintln!("V4 unavailable; all-width regression not executed");
            }
        }

        #[cfg(target_arch = "aarch64")]
        #[test]
        fn neon_backends_cover_supported_code_ranges() {
            if let Some(arch) = diskann_wide::arch::aarch64::Neon::new_checked() {
                assert_backend_code_range::<_, 16, 4>(arch);
                assert_backend_code_range::<_, 8, 4>(arch);
            } else {
                eprintln!("Neon/dotprod unavailable; all-width regression not executed");
            }
        }

        fn check_reference<const A_BITS: usize, const B_BITS: usize>()
        where
            Unsigned: Representation<A_BITS> + Representation<B_BITS>,
            MinMaxIP: for<'a, 'b> PureDistanceFunction<
                    DataRef<'a, A_BITS>,
                    DataRef<'b, B_BITS>,
                    distances::MathematicalResult<f32>,
                >,
        {
            let mut rng = StdRng::seed_from_u64(0x14a7f0b2c69d538e);
            for k in [3, 65] {
                let a = random_minmax_matrix::<A_BITS>(3, k, &mut rng);
                let b = random_minmax_matrix::<B_BITS>(5, k, &mut rng);
                let expected: Vec<_> = a
                    .rows()
                    .map(|a| {
                        b.rows()
                            .map(|b| {
                                <MinMaxIP as PureDistanceFunction<
                                    DataRef<'_, A_BITS>,
                                    DataRef<'_, B_BITS>,
                                    distances::MathematicalResult<f32>,
                                >>::evaluate(a, b)
                                .unwrap()
                                .into_inner()
                            })
                            .fold(f32::NEG_INFINITY, f32::max)
                    })
                    .collect();
                assert_scores_close(
                    &reference_max_inner_products::<A_BITS, B_BITS>(a.as_view(), b.as_view()),
                    &expected,
                    format_args!("scalar reference: {A_BITS}x{B_BITS}, K={k}"),
                );
            }
        }

        #[test]
        fn reference_agrees_with_existing_pairwise_combinations() {
            check_reference::<1, 1>();
            check_reference::<2, 2>();
            check_reference::<3, 3>();
            check_reference::<4, 4>();
            check_reference::<5, 5>();
            check_reference::<6, 6>();
            check_reference::<7, 7>();
            check_reference::<8, 8>();
            check_reference::<8, 4>();
            check_reference::<8, 2>();
            check_reference::<8, 1>();
        }

        #[cfg(not(miri))]
        #[test]
        fn low_bit_inputs_can_exceed_the_eight_bit_dimension_limit() {
            fn check<const A_BITS: usize, const B_BITS: usize>()
            where
                Unsigned: Representation<A_BITS> + Representation<B_BITS>,
            {
                let k = max_k(8, 8) + 1;
                let max_a = (1 << A_BITS) - 1;
                let max_b = (1 << B_BITS) - 1;
                let a = constant_minmax_matrix::<A_BITS>(1, k, max_a, 1.0, 0.0);
                let b = constant_minmax_matrix::<B_BITS>(1, k, max_b, 1.0, 0.0);
                let packed = PackedA::<i16, 16, 2>::new(a.as_view()).unwrap();
                let mut c = [0.0];
                driver::Drive::drive(&mut checked_driver::<_, B_BITS, 16, 2, 2>(
                    Scalar::new(),
                    &packed,
                    b.as_view(),
                    &mut c,
                ));
                assert_eq!(c[0], (k as i64 * max_a * max_b) as f32);
            }
            check::<1, 1>();
            check::<8, 1>();
        }
    }

    mod minmax8 {
        use super::*;

        fn check_backend<W, const NR: usize, const PACK: usize>(arch: W)
        where
            W: ExtraWide<16, PACK> + LoadStore<f32, 16>,
        {
            assert_driver_contract::<W, 8, 16, NR, PACK>(arch);
            assert_driver_target_shapes::<W, 8, 16, NR, PACK>(arch);
            assert_unsigned_byte_products::<W, NR, PACK>(arch);
        }

        fn assert_unsigned_byte_products<W, const NR: usize, const PACK: usize>(arch: W)
        where
            W: ExtraWide<16, PACK> + LoadStore<f32, 16>,
        {
            if cfg!(miri) {
                return;
            }
            for k in [PACK - 1, PACK, PACK + 1] {
                let boundary_codes = [0, 1, 127, 128, 255];
                let mut a = constant_minmax_matrix::<8>(17, k, 0, 1.0, 0.0);
                for (i, mut row) in a.rows_mut().enumerate() {
                    let code = boundary_codes[i % boundary_codes.len()];
                    for j in 0..k {
                        row.vector_mut().set(j, code).unwrap();
                    }
                    let mut meta = row.meta();
                    meta.n = (k as i64 * code) as f32;
                    row.set_meta(meta);
                }
                let a = PackedA::<W::AElem, 16, PACK>::new(a.as_view()).unwrap();
                let mut c = vec![f32::NAN; 17];
                for code in boundary_codes {
                    let b = constant_minmax_matrix::<8>(1, k, code, 1.0, 0.0);
                    driver::Drive::drive(&mut checked_driver::<W, 8, 16, NR, PACK>(
                        arch,
                        &a,
                        b.as_view(),
                        &mut c,
                    ));
                    for (i, &actual) in c.iter().enumerate() {
                        assert_eq!(
                            actual,
                            (boundary_codes[i % boundary_codes.len()] as usize * code as usize * k)
                                as f32,
                            "A={}, B={code}, K={k}",
                            boundary_codes[i % boundary_codes.len()],
                        );
                    }
                }
            }
        }

        #[test]
        fn scalar_driver_obeys_maxsim_contract() {
            check_backend::<_, 2, 2>(Scalar::new());
        }

        #[cfg(target_arch = "x86_64")]
        #[test]
        fn avx2_driver_obeys_maxsim_contract() {
            if let Some(arch) = diskann_wide::arch::x86_64::V3::new_checked() {
                check_backend::<_, 4, 2>(arch);
            } else {
                eprintln!("AVX2 unavailable; MinMax8 x MinMax8 backend not executed");
            }
        }

        #[cfg(target_arch = "x86_64")]
        #[test]
        fn avx512_driver_obeys_maxsim_contract() {
            if let Some(arch) = diskann_wide::arch::x86_64::V4::new_checked() {
                check_backend::<_, 8, 2>(arch);
            } else {
                eprintln!("V4 unavailable; MinMax8 x MinMax8 backend not executed");
            }
        }

        #[cfg(target_arch = "aarch64")]
        #[test]
        fn neon_driver_obeys_maxsim_contract() {
            if let Some(arch) = diskann_wide::arch::aarch64::Neon::new_checked() {
                check_backend::<_, 4, 4>(arch);
            } else {
                eprintln!("Neon/dotprod unavailable; MinMax8 x MinMax8 backend not executed");
            }
        }

        #[cfg(not(miri))]
        #[test]
        #[should_panic(expected = "exceeds the MinMax8 x MinMax8 limit")]
        fn driver_rejects_k_above_accumulator_limit() {
            let k = max_k(8, 8) + 1;
            let a = constant_minmax_matrix::<8>(1, k, 255, 1.0, 0.0);
            let b = constant_minmax_matrix::<8>(1, k, 255, 1.0, 0.0);
            let a = PackedA::<i16, 16, 2>::new(a.as_view()).unwrap();
            let mut c = [0.0];
            let _ = checked_driver::<_, 8, 16, 2, 2>(Scalar::new(), &a, b.as_view(), &mut c);
        }
    }
}
