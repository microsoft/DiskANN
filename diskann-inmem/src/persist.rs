/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Slot layout, guarded compaction and graph I/O shared by representations and ID maps.

use std::io::{Read, Seek, SeekFrom, Write};

use diskann::utils::IntoUsize;
use diskann_record::{Version, load, save};

use crate::{
    epoch,
    num::{Capacity, IdLimit, Range},
    store::{Store, slots::Slots},
};

/// A child loader configured with its parent's validated slot layout.
pub(crate) struct WithLayout<'p, L> {
    pub(crate) loader: L,
    pub(crate) layout: &'p PointLayout,
}

/// The compacted slots in the snapshot, independent of capacity requested at load time.
pub(crate) struct PointLayout {
    pub(crate) live_count: u32,
    pub(crate) saved_count: u32,
    pub(crate) frozen_ids: Range,
}

impl PointLayout {
    pub(crate) fn with_loader<L>(&self, loader: L) -> WithLayout<'_, L> {
        WithLayout {
            loader,
            layout: self,
        }
    }

    pub(crate) fn allocation(
        &self,
        capacity: Option<Capacity>,
    ) -> load::Result<(Capacity, IdLimit)> {
        let live_count = self.live_count.into_usize();
        let capacity = capacity.unwrap_or(Capacity::new(live_count));
        if capacity.value() < live_count {
            return Err(load::Error::message(
                "capacity is smaller than the saved live-node count",
            ));
        }
        let id_limit = u32::try_from(capacity.value())
            .map_err(load::Error::new)?
            .checked_add(self.saved_count - self.live_count)
            .ok_or_else(|| load::Error::message("capacity plus frozen points exceeds u32::MAX"))?;
        Ok((capacity, IdLimit::new(id_limit)))
    }
}

impl save::Save for PointLayout {
    const VERSION: Version = Version::new(0, 1);

    fn save(&self, _: save::Context<'_>) -> save::Result<save::Record<'_>> {
        let mut record = save::Record::empty();
        record.insert("live_count", self.live_count)?;
        record.insert("frozen_start", self.frozen_ids.start())?;
        record.insert("frozen_count", self.saved_count - self.live_count)?;
        Ok(record)
    }
}

impl load::Load<'_> for PointLayout {
    const VERSION: Version = <Self as save::Save>::VERSION;

    fn load(object: load::Object<'_>) -> load::Result<Self> {
        diskann_record::load_fields!(object, [live_count: u32, frozen_start: u32, frozen_count: u32]);
        let saved_count = frozen_count
            .checked_add(live_count)
            .ok_or_else(|| load::Error::message("saved point count exceeds u32::MAX"))?;
        let frozen_ids = Range::start_plus(frozen_start, frozen_count)
            .ok_or_else(|| load::Error::message("frozen-point range overflows u32::MAX"))?;
        if frozen_ids.end() > saved_count {
            return Err(load::Error::message(
                "frozen-point range exceeds the saved point count",
            ));
        }
        Ok(Self {
            live_count,
            saved_count,
            frozen_ids,
        })
    }
}

/// Keeps writers excluded while both the store and its ID map use the same renaming.
pub(crate) struct Compaction<'a> {
    layout: PointLayout,
    renaming: Vec<u32>,
    _writers: epoch::WriterExclusionGuard<'a>,
}

impl<'a> Compaction<'a> {
    pub(crate) fn new<S: Slots>(
        store: &'a Store<S>,
        original_frozen_ids: Range,
    ) -> save::Result<Self> {
        let writers = store
            .try_exclude_writers()
            .ok_or_else(|| save::Error::message("could not exclude writers while saving"))?;
        let id_limit = store.id_limit().value();
        if original_frozen_ids.end() > id_limit {
            return Err(save::Error::message("invalid frozen-point range"));
        }

        let mut renaming = Vec::new();
        renaming
            .try_reserve_exact(id_limit.into_usize())
            .map_err(save::Error::new)?;
        renaming.resize(id_limit.into_usize(), u32::MAX);
        let mut next = 0u32;
        let mut frozen_start = None;
        for old in 0..id_limit {
            if old == original_frozen_ids.start() {
                frozen_start = Some(next);
            }
            if store.can_read_approximate(old.into_usize()) == Some(true) {
                renaming[old.into_usize()] = next;
                next = next
                    .checked_add(1)
                    .ok_or_else(|| save::Error::message("saved point count exceeds u32::MAX"))?;
            }
        }
        for old in original_frozen_ids.iter() {
            if renaming[old.into_usize()] == u32::MAX {
                return Err(save::Error::message("frozen point is not readable"));
            }
        }
        let frozen_count = u32::try_from(original_frozen_ids.len()).map_err(save::Error::new)?;
        let live_count = next
            .checked_sub(frozen_count)
            .ok_or_else(|| save::Error::message("saved point count is inconsistent"))?;
        let frozen_ids = Range::start_plus(frozen_start.unwrap_or(next), frozen_count)
            .ok_or_else(|| save::Error::message("compacted frozen-point range overflows"))?;
        Ok(Self {
            layout: PointLayout {
                frozen_ids,
                live_count,
                saved_count: next,
            },
            renaming,
            _writers: writers,
        })
    }

    pub(crate) fn layout(&self) -> &PointLayout {
        &self.layout
    }

    pub(crate) fn original_id_limit(&self) -> IdLimit {
        IdLimit::new(self.renaming.len() as u32)
    }

    pub(crate) fn saved_id(&self, old: u32) -> Option<u32> {
        self.renaming
            .get(old.into_usize())
            .copied()
            .filter(|&id| id != u32::MAX)
    }

    /// Original and compacted slot IDs in saved row order, including frozen rows.
    pub(crate) fn retained_ids(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        (0..self.original_id_limit().value()).filter_map(|old| Some((old, self.saved_id(old)?)))
    }

    pub(crate) fn write_graph_row(
        &self,
        old: u32,
        neighbors: &[u32],
        writer: &mut impl Write,
    ) -> save::Result<()> {
        let mut degree = 0usize;
        for &target in neighbors {
            let saved = self.renaming.get(target.into_usize()).ok_or_else(|| {
                save::Error::message(format!("graph edge {old} -> {target} is outside the index"))
            })?;
            if *saved != u32::MAX {
                degree += 1;
            }
        }
        let degree = u32::try_from(degree).map_err(save::Error::new)?;
        writer.write_all(&degree.to_le_bytes())?;
        for saved in neighbors.iter().filter_map(|&target| self.saved_id(target)) {
            writer.write_all(&saved.to_le_bytes())?;
        }
        Ok(())
    }
}

pub(crate) struct GraphReader<R> {
    reader: R,
    bytes: u64,
    saved_count: u32,
    max_degree: u32,
    neighbors: Vec<u32>,
}

impl<R: Read + Seek> GraphReader<R> {
    pub(crate) fn new(mut reader: R, saved_count: u32, max_degree: u32) -> load::Result<Self> {
        let bytes = reader.seek(SeekFrom::End(0))?;
        reader.rewind()?;
        let min_bytes = u64::from(saved_count) * size_of::<u32>() as u64;
        let max_bytes = min_bytes
            .checked_mul(u64::from(max_degree) + 1)
            .ok_or_else(|| load::Error::message("graph artifact size overflows u64"))?;
        if !(min_bytes..=max_bytes).contains(&bytes)
            || !bytes.is_multiple_of(size_of::<u32>() as u64)
        {
            return Err(load::Error::message("invalid graph artifact length"));
        }
        Ok(Self {
            reader,
            bytes,
            saved_count,
            max_degree,
            neighbors: Vec::new(),
        })
    }

    pub(crate) fn read_row(&mut self) -> load::Result<&[u32]> {
        let degree = read_u32(&mut self.reader)?;
        if degree > self.max_degree {
            return Err(load::Error::message(
                "saved neighbor count exceeds max_degree",
            ));
        }
        self.neighbors.clear();
        self.neighbors
            .try_reserve(degree.into_usize())
            .map_err(load::Error::new)?;
        for _ in 0..degree {
            let target = read_u32(&mut self.reader)?;
            if target >= self.saved_count {
                return Err(load::Error::message("saved edge targets an unsaved slot"));
            }
            self.neighbors.push(target);
        }
        Ok(&self.neighbors)
    }

    pub(crate) fn finish(mut self) -> load::Result<()> {
        if self.reader.stream_position()? != self.bytes {
            return Err(load::Error::message(
                "graph artifact contains extra rows or edges",
            ));
        }
        Ok(())
    }
}

fn read_u32(reader: &mut impl Read) -> load::Result<u32> {
    let mut bytes = [0; size_of::<u32>()];
    reader.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes))
}
