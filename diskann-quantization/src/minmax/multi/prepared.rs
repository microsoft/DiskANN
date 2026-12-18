/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use super::kernel::{MinMaxMaxSimKernel, validate};
use crate::{
    bits::{Representation, Unsigned},
    matrix_kernels::{
        self as mk,
        maxsim::packed_minmax_x_unpacked_minmax::{Driver, ExtraWide, PackedA},
        plan::Tile,
    },
    minmax::MinMaxMeta,
    multi_vector::{MatRef, MaxSimError, Overflow},
};

// Query width affects only decoding. A prepared query retains the selected
// backend and coefficients, not the source bit representation.
#[derive(Debug)]
pub(super) struct Prepared<
    A: ExtraWide<MR, PACK>,
    const MR: usize,
    const NR: usize,
    const PACK: usize,
> {
    arch: A,
    query: PackedA<A::AElem, MR, PACK>,
}

impl<A: ExtraWide<MR, PACK>, const MR: usize, const NR: usize, const PACK: usize>
    Prepared<A, MR, NR, PACK>
{
    pub(super) fn new<const B: usize>(
        tile: Tile<A, MR, NR, PACK>,
        query: MatRef<'_, MinMaxMeta<B>>,
    ) -> Result<Self, Overflow>
    where
        Unsigned: Representation<B>,
    {
        Ok(Self {
            arch: tile.0,
            query: PackedA::new(query)?,
        })
    }
}
impl<A: ExtraWide<MR, PACK>, const MR: usize, const NR: usize, const PACK: usize, const B: usize>
    MinMaxMaxSimKernel<B> for Prepared<A, MR, NR, PACK>
where
    Unsigned: Representation<B>,
    for<'a> Driver<'a, A, MR, NR, PACK>: mk::Drive,
{
    fn nrows(&self) -> usize {
        self.query.nrows()
    }
    fn compute_max_sim(
        &self,
        document: MatRef<'_, MinMaxMeta<B>>,
        scores: &mut [f32],
    ) -> Result<(), MaxSimError> {
        if !validate(self.query.nrows(), self.query.dim(), document, scores)? {
            return Ok(());
        }
        let mut driver = Driver::<A, MR, NR, PACK>::new(
            self.arch,
            &self.query,
            document,
            scores,
            mk::Cache::detect(),
        );
        mk::Drive::drive(&mut driver);
        for score in scores {
            *score = (-*score).min(f32::MAX);
        }
        Ok(())
    }
}
