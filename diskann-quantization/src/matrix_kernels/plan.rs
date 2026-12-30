/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Select the physical panel shape once, before packing either operand.
//! A plan carries the CPU token. Its type fixes all three register dimensions.

use super::unsigned::UnsignedDot;
use diskann_wide::arch::Scalar;
#[cfg(target_arch = "x86_64")]
use diskann_wide::arch::x86_64::{V3, V4};

pub(crate) struct Tile<A, const MR: usize, const NR: usize, const PACK: usize>(pub(crate) A);

/// Logical ranges, before either operand has been packed. Unsigned panels
/// always accept 8 bits; the row range determines the narrowest exact dot.
#[derive(Clone, Copy)]
pub(crate) enum Input {
    Signed,
    Unsigned(usize),
}

// The three constants are panel lanes, rows per register block and
// coordinates per pack. Select them before instantiating the kernel:
// even unreachable vtables must satisfy the backend's range check.
impl Input {
    pub(crate) const fn scalar(self) -> (usize, usize, usize) {
        match self {
            Self::Signed => (8, 2, 2),
            Self::Unsigned(bits) if bits <= <Scalar as UnsignedDot<16, 4>>::MAX_B_BITS => {
                (16, 2, 4)
            }
            Self::Unsigned(_) => (8, 2, 2),
        }
    }

    #[cfg(target_arch = "x86_64")]
    pub(crate) const fn v3(self) -> (usize, usize, usize) {
        match self {
            Self::Signed => (16, 6, 2),
            Self::Unsigned(bits) if bits <= <V3 as UnsignedDot<16, 4>>::MAX_B_BITS => (16, 4, 4),
            Self::Unsigned(_) => (16, 4, 2),
        }
    }

    #[cfg(target_arch = "x86_64")]
    pub(crate) const fn v4(self) -> (usize, usize, usize) {
        match self {
            Self::Signed => (32, 6, 4),
            Self::Unsigned(bits) if bits <= <V4 as UnsignedDot<16, 4>>::MAX_B_BITS => (16, 8, 4),
            Self::Unsigned(_) => (16, 8, 2),
        }
    }

    #[cfg(target_arch = "aarch64")]
    pub(crate) const fn neon(self) -> (usize, usize, usize) {
        // Neon has a native unsigned-by-unsigned dot for the full range.
        match self {
            Self::Signed => (8, 6, 4),
            Self::Unsigned(_) => (8, 4, 4),
        }
    }
}

// Instantiate only the selected layout for each architecture. The caller
// supplies the reference path, which has no packed tile.
macro_rules! select {
    ($arch:expr, $input:expr, |$tile:ident| $body:expr, $reference:expr $(,)?) => {{
        use $crate::matrix_kernels::plan::Tile;
        use $crate::multi_vector::distance::RuntimeArch as Backend;
        macro_rules! bind {
            ($cpu:ident, $layout:ident) => {{
                const SHAPE: (usize, usize, usize) = ($input).$layout();
                let $tile = Tile::<_, { SHAPE.0 }, { SHAPE.1 }, { SHAPE.2 }>($cpu);
                $body
            }};
        }
        match $arch {
            Backend::Scalar(a) => bind!(a, scalar),
            #[cfg(target_arch = "x86_64")]
            Backend::V3(a) => bind!(a, v3),
            #[cfg(target_arch = "x86_64")]
            Backend::V4(a) => bind!(a, v4),
            #[cfg(target_arch = "aarch64")]
            Backend::Neon(a) => bind!(a, neon),
            Backend::Reference => $reference,
        }
    }};
}
pub(crate) use select;

#[cfg(test)]
mod tests {
    use super::Input::*;

    #[test]
    fn unsigned_rows_widen_only_beyond_the_byte_dot_limit() {
        assert_eq!(Unsigned(7).scalar(), (16, 2, 4));
        assert_eq!(Unsigned(8).scalar(), (8, 2, 2));
        #[cfg(target_arch = "x86_64")]
        {
            assert_eq!(Unsigned(6).v3(), (16, 4, 4));
            assert_eq!(Unsigned(7).v3(), (16, 4, 2));
            assert_eq!(Unsigned(7).v4(), (16, 8, 4));
            assert_eq!(Unsigned(8).v4(), (16, 8, 2));
        }
        #[cfg(target_arch = "aarch64")]
        assert_eq!(Unsigned(8).neon(), (8, 4, 4));
    }
}
