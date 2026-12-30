/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Shared execution and output contract for prepared integer products.

mod driver;

pub(crate) use driver::{Epilogue, Gemm, Kernel, row_height};

/// Architectures that support the full range of mixed-sign byte products.
///
/// A token from `diskann_wide` establishes the CPU features for the operation.
pub trait IntegerGemm: diskann_wide::Architecture {}

impl IntegerGemm for diskann_wide::arch::Scalar {}
#[cfg(target_arch = "x86_64")]
impl IntegerGemm for diskann_wide::arch::x86_64::V3 {}
#[cfg(target_arch = "x86_64")]
impl IntegerGemm for diskann_wide::arch::x86_64::V4 {}
#[cfg(target_arch = "aarch64")]
impl IntegerGemm for diskann_wide::arch::aarch64::Neon {}
