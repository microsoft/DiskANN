/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

macro_rules! representation {
    ($T:ty) => {
        $crate::repr::internal::macros::representation!({} $T where);
    };
    ({ $($generics:ident),* $(,)? } $T:ty where $($where:tt)*) => {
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

            fn retire(&self, i: u32) -> ANNResult<()> {
                let guard = self.write_guard()?;
                Ok(self.store.try_retire(&guard, i.into_usize())?)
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
                self.store.read_guard(|_, g| g)
            }

            fn write_guard(&self) -> Result<
                $crate::epoch::WriteGuard<'_>,
                $crate::epoch::Unavailable,
            > {
                self.store.write_guard(|_, g| g)
            }

            fn inspect_neighbors(&mut self) -> $crate::repr::NeighborSnapshot<'_> {
                self.store.neighbors_mut().snapshot()
            }
        }
    };
}

macro_rules! set_guard {
    ($(#[$doc:meta])* $slots:ty) => {
        $(#[$doc])*
        #[derive(Debug)]
        pub(crate) struct Guard<'a> {
            slot: $crate::store::Exclusive<'a, $slots>,
        }

        impl<'a> Guard<'a> {
            fn new(slot: $crate::store::Exclusive<'a, $slots>) -> Self {
                Self { slot }
            }
        }

        impl<'a> $crate::repr::Guard for Guard<'a> {
            type Protected = Protected<'a>;

            fn id(&self) -> u32 {
                self.slot.slot()
            }

            fn protect(self) -> Protected<'a> {
                Protected {
                    protected: self.slot.protect(),
                }
            }
        }

        #[derive(Debug)]
        pub(crate) struct Protected<'a> {
            protected: $crate::store::Protected<'a, $slots>,
        }

        impl $crate::repr::Protected for Protected<'_> {
            fn id(&self) -> u32 {
                self.protected.slot()
            }

            fn release(self) {
                self.protected.release()
            }
        }
    }
}

pub(in crate::repr) use representation;
pub(in crate::repr) use set_guard;
