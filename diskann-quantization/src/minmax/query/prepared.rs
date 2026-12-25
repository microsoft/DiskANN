/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use diskann_vector::{PureDistanceFunction, distance::Metric};

use super::factory::build_minmax_query;
use crate::{
    alloc::Poly,
    bits::{BitSlice, BoxedBitSlice, Representation, Unsigned},
    distances::{self, InnerProduct},
    minmax::{Coefficients, DataRef},
};

/// An owned query with a scoring function selected once at construction.
/// Use [`build_minmax_query`] to select a metric other than negative inner product.
#[derive(Debug)]
pub struct MinMaxQuery<const NBITS: usize>
where
    Unsigned: Representation<NBITS>,
{
    pub(super) codes: Codes<NBITS>,
    pub(super) coefficients: Coefficients<f32>,
    pub(super) norm_squared: f32,
    pub(super) norm: f32,
    pub(super) score: fn(&Self, DataRef<'_, NBITS>) -> distances::Result<f32>,
}

#[derive(Debug)]
pub(super) enum Codes<const NBITS: usize>
where
    Unsigned: Representation<NBITS>,
{
    Packed(BoxedBitSlice<NBITS, Unsigned>),
    Expanded(Box<[i16]>),
}

impl<const NBITS: usize> Codes<NBITS>
where
    Unsigned: Representation<NBITS>,
{
    pub(super) fn packed(bits: BitSlice<'_, NBITS, Unsigned>) -> Self {
        let bytes = Poly::from(Box::<[u8]>::from(bits.as_slice()));
        #[expect(
            clippy::expect_used,
            reason = "copying a validated bit slice preserves its length"
        )]
        Self::Packed(BoxedBitSlice::new(bytes, bits.len()).expect("valid bit slice"))
    }
}

impl<const NBITS: usize> MinMaxQuery<NBITS>
where
    Unsigned: Representation<NBITS>,
    InnerProduct: for<'a, 'b> PureDistanceFunction<
            BitSlice<'a, NBITS, Unsigned>,
            BitSlice<'b, NBITS, Unsigned>,
            distances::MathematicalResult<u32>,
        >,
{
    /// Prepare a query whose default distance is the negated inner product.
    ///
    /// # Panics
    /// Panics if the dimension exceeds the accumulator limit. Use
    /// [`build_minmax_query`] to handle the error explicitly.
    #[track_caller]
    #[expect(clippy::panic, reason = "infallible convenience constructor")]
    pub fn new(query: DataRef<'_, NBITS>) -> Self {
        build_minmax_query(query, Metric::InnerProduct).unwrap_or_else(|err| panic!("{err}"))
    }
}
