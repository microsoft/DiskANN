/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Candidate scoring for the shared RobustPrune algorithm.

use diskann_quantization::integer::{CodeMatrix, IntegerGemm};
use diskann_utils::views::rowmajor::{self, Matrix};

use super::{product::PairBuffers, score::Compensation};
use crate::{
    ANNResult,
    graph::{
        config::PruneKind,
        internal::SortedNeighbors,
        pipnn::{finalization::Distances, simd::Simd},
    },
    neighbor::Neighbor,
};

pub(super) struct Pruner<'a, A, E: Compensation> {
    arch: A,
    codes: CodeMatrix<'a>,
    scoring: &'a E,
    kind: PruneKind,
    ids: Vec<u32>,
    pairs: PairBuffers<E>,
    distances: rowmajor::Resizable<f32>,
}

impl<'a, A, E: Compensation> Pruner<'a, A, E> {
    pub(super) fn new(arch: A, codes: CodeMatrix<'a>, scoring: &'a E, kind: PruneKind) -> Self {
        Self {
            arch,
            codes,
            scoring,
            kind,
            ids: Vec::new(),
            pairs: PairBuffers::new(),
            distances: rowmajor::Resizable::new(),
        }
    }
}

impl<A: Simd + IntegerGemm, E: Compensation> Distances for Pruner<'_, A, E> {
    fn source_distances(
        &mut self,
        source: u32,
        ids: &[u32],
        output: &mut Vec<Neighbor<u32>>,
    ) -> ANNResult<()> {
        let distances = self
            .pairs
            .pack(self.codes, self.scoring, &[source], ids)?
            .store(self.arch, &mut self.distances)?;
        output.extend(
            ids.iter()
                .zip(distances.row(0))
                .map(|(&id, &score)| Neighbor::new(id, score)),
        );
        Ok(())
    }

    fn pairs<'a>(
        &'a mut self,
        sorted: SortedNeighbors<'a, u32>,
    ) -> ANNResult<impl Fn(usize, usize) -> f32 + 'a> {
        self.ids.clear();
        self.ids.extend(sorted.iter().map(|c| *c.id()));
        let product = self
            .pairs
            .pack(self.codes, self.scoring, &self.ids, &self.ids)?;
        // Bound the per-job matrix to one MiB. The occlusion limit can be
        // as large as u16::MAX; in that case compute only requested panels.
        const MAX_MATRIX_ROWS: usize = 512;
        let arch = self.arch;
        let kind = self.kind;
        let triangle = if sorted.len() <= MAX_MATRIX_ROWS {
            Some(product.lower_triangle().store(arch, &mut self.distances)?)
        } else {
            None
        };
        Ok(move |left: usize, right: usize| {
            // Both lookup directions use the same lower-triangle value. Even
            // a symmetric metric can round differently if the roles reverse.
            let row = left.max(right);
            let col = left.min(right);
            let distance = match triangle {
                Some(matrix) => matrix.row(row)[col],
                None => product.lookup(arch, row, col),
            };
            // L2 and cosine estimates can undershoot zero. Treat that as
            // zero separation in the occlusion ratio. A negative denominator
            // would admit a duplicate. Inner product uses no ratio.
            if kind == PruneKind::TriangleInequality && distance < 0.0 {
                0.0
            } else {
                distance
            }
        })
    }

    fn prune_kind(&self) -> PruneKind {
        self.kind
    }
}
