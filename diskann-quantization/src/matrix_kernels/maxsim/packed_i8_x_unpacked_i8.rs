/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! MaxSim on signed bytes. Retain a query tile in L2 and reuse each
//! prepared document tile across its query panels. Only real documents
//! participate in the maximum, including when all products are negative.

use crate::integer::{Epilogue, IntegerGemm};
use crate::matrix_kernels::{
    Cache, blocking,
    gemm::{self, PanelProduct},
    num::Elements,
    signed::{Operands, Packed, Signed},
    util::LoadStore,
};
use crate::multi_vector::{MatRef, MaxSimError, MaxSimKernel, Standard};
use diskann_utils::views::rowmajor::{self, Matrix};

impl<A, const MR: usize, const NR: usize, const PACK: usize> MaxSimKernel<i8>
    for Packed<A, MR, NR, PACK>
where
    A: Operands + LoadStore<i32, MR>,
    for<'a> Signed<'a, A, MR, PACK>: PanelProduct<Arch = A, Elem = A::Elem, Acc = [i32; MR]>,
{
    fn nrows(&self) -> usize {
        self.codes.nrows()
    }

    fn compute_max_sim(
        &self,
        doc: MatRef<'_, Standard<i8>>,
        scores: &mut [i32],
    ) -> Result<(), MaxSimError> {
        if scores.len() != self.nrows() {
            return Err(MaxSimError::InvalidBufferLength(scores.len(), self.nrows()));
        }
        let dim = self.codes.ncols();
        if doc.vector_dim() != dim {
            return Err(MaxSimError::UnequalDim(doc.vector_dim(), dim));
        }
        if scores.is_empty() || doc.num_vectors() == 0 || dim == 0 {
            scores.fill(if doc.num_vectors() == 0 { i32::MAX } else { 0 });
            return Ok(());
        }
        let params = blocking::PackedUnpacked::new(
            Cache::detect(),
            Elements::<A::AElem>::new(MR * self.codes.padded_ncols()).bytes(),
            Elements::<A::Elem>::new(dim).bytes(),
            NR,
        );
        self.score_tiles(doc.as_matrix_view(), scores, params);
        scores.iter_mut().for_each(|s| *s = -*s);
        Ok(())
    }
}

impl<A: Operands, const MR: usize, const NR: usize, const PACK: usize> Packed<A, MR, NR, PACK> {
    fn score_tiles(
        &self,
        doc: rowmajor::Ref<'_, i8>,
        scores: &mut [i32],
        params: blocking::PackedUnpacked,
    ) where
        A: LoadStore<i32, MR>,
        for<'a> Signed<'a, A, MR, PACK>: PanelProduct<Arch = A, Elem = A::Elem, Acc = [i32; MR]>,
    {
        self.arch.run(
            #[inline(always)]
            || {
                scores.fill(i32::MIN);
                let packs = self.codes.padded_ncols() / PACK;
                let panels = params.a_panels_in_l2.get().min(self.codes.num_blocks());
                let mut scratch = A::Scratch::default();
                for (tile, out) in gemm::groups(&self.codes)
                    .chunks(panels * packs)
                    .zip(scores.chunks_mut(panels * MR))
                {
                    for docs in doc.window_iter(params.b_cols_in_l1) {
                        let prepared = self.arch.prepare(docs, &mut scratch);
                        for (panel, dst) in tile.chunks_exact(packs).zip(out.chunks_mut(MR)) {
                            let product = prepared.bind::<MR, NR, PACK>(panel, dst.len());
                            let mut maximum = Maximum(self.arch.load(dst));
                            product.run(self.arch, &mut maximum);
                            self.arch.store(maximum.0, dst);
                        }
                    }
                }
            },
        );
    }
}

struct Maximum<const MR: usize>([i32; MR]);

impl<A: IntegerGemm, const MR: usize> Epilogue<A, [i32; MR]> for Maximum<MR> {
    #[inline(always)]
    fn apply<const R: usize, const P: usize>(
        &mut self,
        arch: A,
        _: usize,
        _: usize,
        _: usize,
        products: [[[i32; MR]; P]; R],
    ) {
        const { assert!(P == 1, "one query panel per reduction") };
        use diskann_wide::{SIMDMinMax, SIMDVector};

        // Reduce wide panels in register-sized groups. A lane loop over the
        // whole panel can turn one maximum into a sequence of shuffles.
        if MR > 16 && MR.is_multiple_of(16) {
            for (i, best) in self.0.as_chunks_mut::<16>().0.iter_mut().enumerate() {
                let mut kept = A::i32x16::from_array(arch, *best);
                for row in &products {
                    kept =
                        kept.max_simd(A::i32x16::from_array(arch, row[0].as_chunks::<16>().0[i]));
                }
                *best = kept.to_array();
            }
        } else {
            for row in products {
                for (best, score) in self.0.iter_mut().zip(row[0]) {
                    *best = (*best).max(score);
                }
            }
        }
    }
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix_kernels::num::DimK;
    use diskann_wide::arch::Scalar;

    use std::num::NonZeroUsize;

    use rand::{SeedableRng, rngs::StdRng};

    #[cfg(target_arch = "x86_64")]
    use diskann_wide::arch::x86_64::{V3, V4};

    #[cfg(target_arch = "aarch64")]
    use diskann_wide::arch::aarch64::Neon;

    use diskann_utils::views::rowmajor::{self, Matrix};

    use crate::{matrix_kernels::maxsim, multi_vector::BlockTransposed};

    fn pack_a<A, const MR: usize, const PACK: usize>(
        a: &rowmajor::Owned<i8>,
    ) -> BlockTransposed<A::AElem, MR, PACK>
    where
        A: Operands,
    {
        A::pack(a.as_view()).unwrap()
    }

    /////////////////
    // Dot products //
    /////////////////

    struct Trace<const MR: usize>(Vec<[i32; MR]>);

    impl<A: IntegerGemm, const MR: usize> Epilogue<A, [i32; MR]> for Trace<MR> {
        fn apply<const R: usize, const P: usize>(
            &mut self,
            _: A,
            _: usize,
            _: usize,
            _: usize,
            products: [[[i32; MR]; P]; R],
        ) {
            self.0.extend(products.map(|p| p[0]));
        }
    }

    fn test_micro_kernel<A, const MR: usize, const NR: usize, const PACK: usize>(
        arch: A,
        k: DimK,
        rng: &mut impl rand::Rng,
        ctx: std::fmt::Arguments<'_>,
    ) where
        A: Operands,
        for<'a> Signed<'a, A, MR, PACK>: PanelProduct<Arch = A, Elem = A::Elem, Acc = [i32; MR]>,
    {
        let (ref_a, ref_b, ref_c) = maxsim::test::generate_i8(MR, k.value().get(), NR, rng);

        // From the reference problem, `ref_a` needs to be packed and `ref_b` transposed to
        // get them into the desired format.
        let a_bt = pack_a::<A, MR, PACK>(&ref_a);
        let ref_b = ref_b.transpose();

        let mut scratch = A::Scratch::default();

        let prepared = arch.prepare(ref_b.as_view(), &mut scratch);
        let product = prepared.bind::<MR, NR, PACK>(gemm::groups(&a_bt), MR);
        let mut products = Trace(Vec::new());
        product.run(arch, &mut products);
        let products: [[i32; MR]; NR] = products.0.try_into().unwrap();

        // A wrong bias on a losing row is invisible to MaxSim. Verify each
        // product before the epilogue discards any document.
        for (r, values) in products.iter().enumerate() {
            let actual = *values;
            let expected = std::array::from_fn(|c| {
                ref_a
                    .row(c)
                    .iter()
                    .zip(ref_b.row(r))
                    .map(|(&x, &y)| i32::from(x) * i32::from(y))
                    .sum::<i32>()
            });
            assert_eq!(actual, expected, "row={r}, {ctx}");
        }
        let mut maximum = Maximum::<MR>([i32::MIN; MR]);
        maximum.apply(arch, 0, 0, MR, products.map(|p| [p]));
        assert_eq!(&*ref_c, maximum.0, "{ctx}");
        let previous = maximum.0.map(|i| i + 1);
        maximum.0 = previous;
        maximum.apply(arch, 0, 0, MR, products.map(|p| [p]));
        assert_eq!(previous, maximum.0, "{ctx}");
    }

    macro_rules! test_micro_kernel {
        (
            $fn:ident,
            $arch:expr,
            $seed:literal,
            $PACK:literal,
            $(
                $MR:literal => { $($NR:literal),+ $(,)? }
            ),+ $(,)?
        ) => {
            #[test]
            fn $fn() {
                if let Some(arch) = $arch {
                    let mut rng = StdRng::seed_from_u64($seed);

                    for k in [1, 2, 5, 8] {
                        let k = DimK::new(NonZeroUsize::new(k).unwrap());

                        $(
                            $(
                                test_micro_kernel::<_, $MR, $NR, $PACK>(
                                    arch,
                                    k,
                                    &mut rng,
                                    format_args!("k = {:?}", k),
                                );
                            )+
                        )+
                    }
                }
            }
        }
    }

    test_micro_kernel!(
        test_micro_kernel_scalar,
        Some(Scalar::new()),
        0x4b1d09c2a77e5310,
        2,
        8 => { 2, 1 },
    );

    #[cfg(target_arch = "x86_64")]
    test_micro_kernel!(
        test_micro_kernel_v3,
        V3::new_checked(),
        0xe0a5c31f8b62d94a,
        2,
        16 => { 6, 5, 4, 3, 2, 1 },
    );

    #[cfg(target_arch = "x86_64")]
    test_micro_kernel!(
        test_micro_kernel_v4,
        V4::new_checked_miri(),
        0x2c9e5b7a41f0d863,
        4,
        32 => { 6, 5, 4, 3, 2, 1 },
    );

    #[cfg(target_arch = "aarch64")]
    test_micro_kernel!(
        test_micro_kernel_neon,
        Neon::new_checked(),
        0x7d4a1e6c93b0f582,
        4,
        8 => { 6, 5, 4, 3, 2, 1 },
        16 => { 6, 5, 4, 3, 2, 1 },
    );

    /////////////////
    // Panel reduction //
    /////////////////

    // Each tail starts after zero or more complete document blocks. Check
    // the retained maxima on a second visit as well as the first result.
    fn test_panel_kernel<A, const MR: usize, const NR: usize, const PACK: usize>(
        arch: A,
        k: DimK,
        rng: &mut impl rand::Rng,
        ctx: std::fmt::Arguments<'_>,
    ) where
        A: Operands,
        for<'a> Signed<'a, A, MR, PACK>: PanelProduct<Arch = A, Elem = A::Elem, Acc = [i32; MR]>,
    {
        for blocks in 0..4 {
            for remainder in 0..NR {
                let cols = NR * blocks + remainder;
                if cols == 0 {
                    continue;
                }

                let (ref_a, ref_b, ref_c) =
                    maxsim::test::generate_i8(MR, k.value().get(), cols, rng);

                let a_bt = pack_a::<A, MR, PACK>(&ref_a);
                let ref_b = ref_b.transpose();

                let mut scratch = A::Scratch::default();
                let prepared = arch.prepare(ref_b.as_view(), &mut scratch);
                let product = prepared.bind::<MR, NR, PACK>(gemm::groups(&a_bt), MR);
                let mut maximum = Maximum::<MR>([i32::MIN; MR]);
                product.run(arch, &mut maximum);
                assert_eq!(&*ref_c, maximum.0, "{ctx}");

                let previous = maximum.0.map(|i| i + 1);
                maximum.0 = previous;
                product.run(arch, &mut maximum);
                assert_eq!(previous, maximum.0, "{ctx}");
            }
        }
    }

    macro_rules! test_panel_kernel {
        (
            $fn:ident,
            $arch:expr,
            $seed:literal,
            $(
                (
                    $MR:literal, $NR:literal, $PACK:literal
                )
            ),+ $(,)?
        ) => {
            #[test]
            fn $fn() {
                if let Some(arch) = $arch {
                    let mut rng = StdRng::seed_from_u64($seed);

                    for k in [1, 2, 5, 8] {
                        let k = DimK::new(NonZeroUsize::new(k).unwrap());

                        $(
                            test_panel_kernel::<_, $MR, $NR, $PACK>(
                                arch,
                                k,
                                &mut rng,
                                format_args!("k = {:?}", k),
                            );
                        )+
                    }
                }
            }
        }
    }

    test_panel_kernel!(
        test_panel_kernel_scalar,
        Some(Scalar::new()),
        0x9f3e7ab4c05d1268,
        (8, 2, 2),
    );

    #[cfg(target_arch = "x86_64")]
    test_panel_kernel!(
        test_panel_kernel_v3,
        V3::new_checked(),
        0x9f3e7ab4c05d1268,
        (16, 6, 2),
    );

    #[cfg(target_arch = "x86_64")]
    test_panel_kernel!(
        test_panel_kernel_v4,
        V4::new_checked_miri(),
        0x9f3e7ab4c05d1268,
        (32, 6, 4),
    );

    #[cfg(target_arch = "aarch64")]
    test_panel_kernel!(
        test_panel_kernel_neon,
        Neon::new_checked(),
        0x9f3e7ab4c05d1268,
        (8, 6, 4),
        (16, 6, 4),
    );

    ////////////
    // Driver //
    ////////////

    fn test_driver<A, const MR: usize, const NR: usize, const PACK: usize>(
        arch: A,
        rng: &mut impl rand::Rng,
    ) where
        A: Operands,
        for<'a> Signed<'a, A, MR, PACK>: PanelProduct<Arch = A, Elem = A::Elem, Acc = [i32; MR]>,
        A: LoadStore<i32, MR>,
    {
        let mut cases = maxsim::test::packed_x_unpacked_test_dims(MR, NR);

        // Sub-views of 17 and 16 columns reach the 16-column blocks in `Operands for V4`.
        cases.push(maxsim::test::TestDims {
            a_panels_per_tile: 1,
            total_a_rows: MR + 1,
            b_cols_per_tile: 17,
            total_b_cols: 33,
            k: 5,
        });

        for case in cases {
            let maxsim::test::TestDims {
                a_panels_per_tile,
                total_a_rows,
                b_cols_per_tile,
                total_b_cols,
                k,
            } = case.clone();

            let k = DimK::new(NonZeroUsize::new(k).unwrap());

            let (ref_a, ref_b, ref_c) =
                maxsim::test::generate_i8(total_a_rows, k.value().get(), total_b_cols, rng);

            // Massage the input data in the form needed by the kernel.
            let a_bt = pack_a::<A, MR, PACK>(&ref_a);
            let b = ref_b.transpose();

            let mut c = vec![i32::MAX; a_bt.nrows()];

            let packed = Packed::<_, MR, NR, PACK> { arch, codes: a_bt };
            packed.score_tiles(
                b.as_view(),
                &mut c,
                blocking::PackedUnpacked {
                    a_panels_in_l2: NonZeroUsize::new(a_panels_per_tile).unwrap(),
                    b_cols_in_l1: NonZeroUsize::new(b_cols_per_tile).unwrap(),
                },
            );

            assert_eq!(ref_c, c, "setup: {:?}", case)
        }
    }

    macro_rules! test_driver {
        (
            $fn:ident,
            $arch:expr,
            $seed:literal,
            $(
                (
                    $MR:literal, $NR:literal, $PACK:literal
                )
            ),+ $(,)?
        ) => {
            #[test]
            fn $fn() {
                if let Some(arch) = $arch {
                    let mut rng = StdRng::seed_from_u64($seed);

                    $(test_driver::<_, $MR, $NR, $PACK>(arch, &mut rng);)+
                }
            }
        }
    }

    test_driver!(
        test_driver_scalar,
        Some(Scalar::new()),
        0x63c8ed19f4720ab5,
        (8, 2, 2),
    );

    #[cfg(target_arch = "x86_64")]
    test_driver!(
        test_driver_v3,
        V3::new_checked(),
        0x63c8ed19f4720ab5,
        (16, 6, 2),
    );

    #[cfg(target_arch = "x86_64")]
    test_driver!(
        test_driver_v4,
        V4::new_checked_miri(),
        0x63c8ed19f4720ab5,
        (32, 6, 4),
    );

    #[cfg(target_arch = "aarch64")]
    test_driver!(
        test_driver_neon,
        Neon::new_checked(),
        0x63c8ed19f4720ab5,
        (8, 6, 4),
        (16, 6, 4),
    );
}
