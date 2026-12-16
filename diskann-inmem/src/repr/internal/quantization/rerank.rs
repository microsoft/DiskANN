/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use diskann_vector::distance::Distance;
use half::f16;
use thiserror::Error;

use crate::{
    counters::LocalCounters,
    epoch,
    num::Bytes,
    repr::{
        self,
        internal::{Calf, quantization::Metric},
    },
    store::{
        self,
        optional::Optional,
        simple::{self, Simple},
    },
};

/// Choose how data is reranked.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(in crate::repr) enum Rerank {
    /// Use 16-bit floating-point numbers to store the higher-precision representation.
    /// These will be used automatically during search to rerank candidates.
    F16,
}

impl Rerank {
    fn bytes_for(&self, dim: usize) -> Result<Bytes, Overflow> {
        match self {
            Self::F16 => match dim.checked_mul(2) {
                Some(bytes) => Ok(Bytes::new(bytes)),
                None => Err(Overflow { kind: *self, dim }),
            },
        }
    }

    fn as_str(&self) -> &'static str {
        match self {
            Self::F16 => "f16",
        }
    }
}

#[derive(Debug, Error)]
#[error(
    "\"{}\" reranker cannot support dimension {} without overflowing",
    self.kind.as_str(),
    self.dim
)]
pub(in crate::repr) struct Overflow {
    kind: Rerank,
    dim: usize,
}

diskann::convert_error!(Overflow);

/// Internal representation of [`Rerank`].
///
/// This is used for computing distances among the raw values in the auxiliary store.
#[derive(Debug)]
pub(in crate::repr) enum Reranker {
    None,
    F16(Distance<f32, f16>),
}

impl Reranker {
    /// Construct a new [`Reranker`] and a [`store::slots::SlotsConfig`] for the auxiliary
    /// store.
    pub(in crate::repr) fn new_with_config(
        rerank: Rerank,
        metric: Metric,
        dim: usize,
    ) -> Result<(Self, Option<simple::Config>), Overflow> {
        match rerank {
            Rerank::F16 => {
                let distance = Distance::new(metric.as_vector_metric(), Some(dim));

                let this = Self::F16(distance);
                let config = Simple::config(rerank.bytes_for(dim)?);
                Ok((this, Some(config)))
            }
        }
    }

    /// Construct a disabled [`Reranker`] and corresponding [`store::slots::SlotsConfig`].
    pub(in crate::repr) fn disabled() -> (Self, Option<simple::Config>) {
        (Self::None, None)
    }

    /// Create a [`repr::PostProcess`].
    ///
    /// This assumes that `simple` has the same dimensions as `self`'s contained distance
    /// computation and that `guard` belongs to `simple`.
    ///
    /// # Preconditions
    ///
    /// This requires that `slots` is the [`store::slots::Slots`] created from the
    /// configuration returned in [`Self::new_with_config`].
    #[expect(
        clippy::panic,
        reason = "this is an internal method that must be set up correctly"
    )]
    pub(in crate::repr) fn post_process<'a>(
        &'a self,
        query: &'a [f32],
        guard: &epoch::ReadGuard<'a>,
        slots: &'a Optional<store::simple::Simple>,
        counters: &LocalCounters<'a>,
    ) -> Option<Box<dyn repr::PostProcess + 'a>> {
        match (self, slots.slots()) {
            (Self::None, None) => None,
            (Self::F16(distance), Some(simple)) => {
                let distance = repr::full::QueryDistance::new(Calf::Borrowed(query), *distance);
                let reader = simple.reader(guard.share());
                let post_process =
                    repr::internal::simple::Reranker::new(reader, distance, counters.fork());
                Some(Box::new(post_process))
            }
            _ => panic!("invalid combination of arguments"),
        }
    }

    /// Store the vector `v` into the raw buffer `buf`.
    ///
    /// # Preconditions
    ///
    /// `buf` must be consistent with the configuration returned from [`Self::new_with_config`],
    /// and may only be `None` if that configuration was `None`.
    ///
    /// If it is `Some`, this function may panic if its length is not consistent with the
    /// original configuration.
    #[expect(
        clippy::panic,
        reason = "this is an internal method that must be set up correctly"
    )]
    pub(in crate::repr) fn store(&self, v: &[f32], buf: &mut Option<simple::Exclusive<'_>>) {
        match (self, buf) {
            (Self::None, None) => {}
            (Self::F16(_), Some(exclusive)) => {
                use diskann_vector::conversion::CastFromSlice;
                bytemuck::cast_slice_mut::<u8, f16>(exclusive.as_mut_slice()).cast_from_slice(v);
            }
            _ => panic!("invalid combination of arguments"),
        }
    }
}

/// Test that [`repr::PostProcess`] reranks correctly.
///
/// Pass all `ids` to [`repr::PostProcess::post_process`]. Verify that all IDs not
/// present in `distances` have been removed and the remaining IDs are present, sorted,
/// and have distance values matching those in `distances`.
#[cfg(test)]
pub(in crate::repr) fn test_rerank(
    post_process: &mut dyn repr::PostProcess,
    distances: hashbrown::HashMap<crate::num::SlotId, f32>,
    ids: &[crate::num::SlotId],
    ctx: &dyn std::fmt::Display,
) {
    use diskann::neighbor::Neighbor;

    use crate::num::SlotId;

    let mut buffer: Vec<_> = ids
        .iter()
        .map(|slot_id| Neighbor::new(slot_id.value(), 0.0))
        .collect();

    post_process.post_process(&mut buffer).unwrap();
    let mut previous = f32::NEG_INFINITY;
    assert_eq!(buffer.len(), distances.len(), "{ctx}");
    for (pos, neighbor) in buffer.iter().enumerate() {
        let current = *neighbor.distance();
        assert_eq!(
            current,
            distances[&SlotId(*neighbor.id())],
            "failed in position {} of {:?} -- {ctx}",
            pos,
            buffer
        );

        assert!(
            current >= previous,
            "distances are not monotonically increasing, previous = {}, current = {} -- {}",
            previous,
            current,
            ctx,
        );

        previous = current;
    }

    assert!(
        previous > f32::NEG_INFINITY,
        "previous = {} -- {}",
        previous,
        ctx
    );
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;

    use std::assert_matches;

    use diskann::utils::IntoUsize;
    use diskann_utils::assert_contains;

    use crate::{
        counters::Counters,
        num::{IdLimit, LogicalId, MaxDegree, SlotId},
        repr::test::Reference,
        store::Store,
    };

    const TEST_DIM: usize = 1;

    /// Create a reranker with the test dimension for the given configuration and metric.
    fn make_store(rerank: Option<Rerank>, metric: Metric) -> (Reranker, Store<Optional<Simple>>) {
        let (reranker, config) = if let Some(rerank) = rerank {
            Reranker::new_with_config(rerank, metric, TEST_DIM).unwrap()
        } else {
            Reranker::disabled()
        };

        let store = Store::new(
            store::Layout::new(IdLimit::new(10), MaxDegree::new(0)),
            store::Config::new(),
            config,
        )
        .unwrap();

        (reranker, store)
    }

    #[test]
    fn test_dim_overflows() {
        let err = (Rerank::F16).bytes_for(usize::MAX).unwrap_err().to_string();
        assert_contains!(err, "\"f16\" reranker cannot support dimension");
    }

    #[test]
    fn test_disabled_rerank() {
        let (reranker, store) = make_store(None, Metric::SquaredL2);
        assert_matches!(reranker, Reranker::None);
        assert!(
            store.slots().slots().is_none(),
            "Rerank::None should create empty optional slots"
        );

        let query = std::slice::from_ref(&1.0);
        let counters = Counters::new();

        let post_processor = store
            .read_guard(|slots, guard| {
                reranker.post_process(query, &guard, slots, &counters.local())
            })
            .unwrap();

        assert!(post_processor.is_none());
    }

    #[test]
    fn test_reranker_f16() {
        for metric in Metric::all() {
            let (reranker, store) = make_store(Some(Rerank::F16), metric);
            let mut map = Reference::new(TEST_DIM);

            // Insert the following values by logical id:
            //
            // LogicalID    Value   Deleted
            //         5      2.5        No
            //         4      1.5        No
            //         3      0.5       Yes
            //         2     -0.5       Yes
            //         1     -1.5        No
            //         0     -2.5       Yes
            //
            // The value -1.0 is used as the query, which generates the following values for
            // the metrics being tested (note, we're using similarity scores here):
            //
            // LogicalId    Value    SquaredL2   InnerProduct    Cosine
            //         5      2.5        12.25            2.5       2.0
            //         4      1.5         6.25            1.5       2.0
            //         1     -1.5         0.25           -1.5       0.0

            let distances = match metric {
                Metric::SquaredL2 => [
                    (LogicalId(5), 12.25),
                    (LogicalId(4), 6.25),
                    (LogicalId(1), 0.25),
                ],
                Metric::InnerProduct => [
                    (LogicalId(5), 2.5),
                    (LogicalId(4), 1.5),
                    (LogicalId(1), -1.5),
                ],
                Metric::Cosine => [
                    (LogicalId(5), 2.0),
                    (LogicalId(4), 2.0),
                    (LogicalId(1), 0.0),
                ],
            };

            // Insert
            for i in (0..=5).rev() {
                let v = (i as f32) - 2.5;

                let mut exclusive = store.acquire().unwrap();

                map.insert(
                    LogicalId(i),
                    SlotId(exclusive.slot()),
                    std::slice::from_ref(&v),
                );

                reranker.store(std::slice::from_ref(&v), exclusive.data());

                exclusive.publish();
            }

            let write_guard = store.write_guard(|_, guard| guard).unwrap();

            // Delete
            store
                .try_retire(
                    &write_guard,
                    map.slot_id_for(LogicalId(3)).value().into_usize(),
                )
                .unwrap();
            store
                .try_retire(
                    &write_guard,
                    map.slot_id_for(LogicalId(2)).value().into_usize(),
                )
                .unwrap();
            store
                .try_retire(
                    &write_guard,
                    map.slot_id_for(LogicalId(0)).value().into_usize(),
                )
                .unwrap();

            let counters = Counters::new();
            let query = std::slice::from_ref(&-1.0);

            // Create the post-processor.
            let mut post_process = reranker
                .post_process(
                    query,
                    write_guard.read_guard(),
                    store.slots(),
                    &counters.local(),
                )
                .unwrap();

            let expected: hashbrown::HashMap<_, _> = distances
                .map(|(logical_id, distance)| (map.slot_id_for(logical_id), distance))
                .into_iter()
                .collect();

            test_rerank(
                &mut *post_process,
                expected,
                &[6, 5, 4, 3, 2, 1, 0].map(SlotId),
                &format_args!("metric = {:?}", metric),
            );
        }
    }
}
