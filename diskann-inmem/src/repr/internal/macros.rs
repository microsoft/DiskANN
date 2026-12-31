/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

macro_rules! representation {
    ($T:ty { ids = $ids:tt }) => {
        $crate::repr::internal::macros::representation!({} $T { ids = $ids } where);
    };
    ({ $($generics:ident),* $(,)? } $T:ty { ids = $ids:tt } where $($where:tt)*) => {
        impl<$($generics),*> $crate::repr::Representation for $T
        where
            $($where)*
        {}

        impl<$($generics),*> $crate::repr::private::Representation for $T
        where
            $($where)*
        {
            fn max_degree(&self) -> MaxDegree {
                self.store.neighbors().max_degree()
            }

            fn retire(&self, guard: &$crate::epoch::WriteGuard<'_>, i: u32) -> ANNResult<()> {
                Ok(self.store.retire(guard, i.into_usize())?)
            }

            fn id_limit(&self) -> IdLimit {
                self.store.id_limit()
            }

            fn capacity(&self) -> Capacity {
                self.capacity
            }

            fn reclaim(&self) -> Option<usize> {
                self.store.try_drain()
            }

            fn read_guard(&self) -> Result<
                $crate::epoch::ReadGuard<'_>,
                $crate::epoch::Unavailable,
            > {
                self.store.read_guard()
            }

            fn write_guard(&self) -> Result<
                $crate::epoch::WriteGuard<'_>,
                $crate::epoch::Unavailable,
            > {
                self.store.write_guard()
            }

            fn inspect_neighbors(&mut self) -> $crate::repr::NeighborSnapshot<'_> {
                self.store.neighbors_mut().snapshot()
            }

            fn try_ids<I>(&self) -> Result<$crate::store::ids::Ids<I>, $crate::repr::IdError>
            where
                I: Send + Sync + 'static {
                match self.store.slots().$ids.slots() {
                    Some(untyped) => match untyped.typed::<I>() {
                        Some(ids) => Ok(ids),
                        None => Err($crate::repr::IdError::WrongType),
                    },
                    None => Err($crate::repr::IdError::NotConfigured),
                }
            }
        }
    };
}

macro_rules! set_guard {
    ($(#[$doc:meta])* $slots:ty) => {
        $(#[$doc])*
        #[derive(Debug)]
        pub(crate) struct Protected<'a> {
            protected: $crate::store::Protected<'a, $slots>,
        }

        impl<'a> Protected<'a> {
            fn new(protected: $crate::store::Protected<'a, $slots>) -> Self {
                Self { protected }
            }
        }

        impl $crate::repr::Protected for Protected<'_> {
            fn publish(self) {
                self.protected.publish();
            }
            fn id(&self) -> u32 {
                self.protected.slot()
            }
        }
    }
}

pub(in crate::repr) use representation;
pub(in crate::repr) use set_guard;
