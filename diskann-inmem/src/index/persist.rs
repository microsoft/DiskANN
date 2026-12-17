/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Persistence mechanics independent of vector storage and quantizer state.

use std::{
    io::{Read, Seek, SeekFrom, Write},
    marker::PhantomData,
};

use diskann::utils::IntoUsize;
use diskann_record::{load, save};

use super::{Id, Index};
use crate::{
    epoch, ids,
    num::{Capacity, IdLimit, Range},
    repr::{Full, FullPrecision, Representation, full},
    store::{Store, slots::Slots},
};

const VERSION: diskann_record::Version = diskann_record::Version::new(0, 1);

/// An index loader specialized by its representation loader and external ID type.
/// Default `I = u32`.
///
/// # Example
///
/// ```
/// use diskann_inmem::{num::Capacity, index::Loader, repr::full};
///
/// # fn load_index(context: diskann_record::load::Context<'_>)
/// # -> diskann_record::load::Result<diskann_inmem::Index<full::Full<f32>, u32>> {
/// let loader = Loader::new(full::Loader::new().capacity(Capacity::new(1_000)));
/// context.load_with(loader)
/// # }
/// ```
///
/// Example using u64 (non-default) IDs:
/// ```
/// use diskann_inmem::{index::Loader, repr::full};
///
/// # fn load_index(context: diskann_record::load::Context<'_>)
/// # -> diskann_record::load::Result<diskann_inmem::Index<full::Full<f32>, u64>> {
/// context.load_with(Loader::<_, u64>::new(full::Loader::<f32>::new()))
/// # }
/// ```
#[derive(Debug)]
pub struct Loader<T, I = u32> {
    /// Settings for loading the index's representation.
    pub representation: T,
    _id: PhantomData<fn() -> I>,
}

impl<T: Default, I> Default for Loader<T, I> {
    fn default() -> Self {
        Self::new(T::default())
    }
}

impl<T, I> Loader<T, I> {
    /// Construct an index loader with representation-specific settings.
    pub fn new(representation: T) -> Self {
        Self {
            representation,
            _id: PhantomData,
        }
    }
}

/// A child loader configured with its parent's validated slot layout.
pub(crate) struct WithLayout<'p, L> {
    pub(crate) loader: L,
    pub(crate) layout: &'p PointLayout,
}

impl<'a, L, R, I> load::Loader<'a> for Loader<L, I>
where
    for<'p> WithLayout<'p, L>: load::ValueLoader<'a, Value = R>,
    R: Representation,
    I: Id + load::Loadable<'a>,
{
    type Value = Index<R, I>;
    const VERSION: diskann_record::Version = VERSION;

    fn load(self, object: load::Object<'a>) -> load::Result<Self::Value> {
        let config = object.field("config")?;
        let layout: PointLayout = object.field("layout")?;
        let representation =
            object.field_with("representation", layout.with_loader(self.representation))?;
        let mapping = object.field_with(
            "mapping",
            ids::Loader::<I>::new(representation.id_limit(), &layout),
        )?;
        Index::from_parts(representation, mapping, config).map_err(load::Error::new)
    }
}

impl<'a, T: FullPrecision, I: Id + load::Loadable<'a>> load::Loadable<'a> for Index<Full<T>, I> {
    fn load(context: load::Context<'a>) -> load::Result<Self> {
        context.load_with(Loader::<full::Loader<T>, I>::default())
    }
}

impl<T: FullPrecision, I: Id + save::Saveable> save::Save for Index<Full<T>, I> {
    const VERSION: diskann_record::Version = VERSION;

    /// Pause mutations and drop write guards before saving. Edges to deleted nodes are omitted.
    fn save(&self, context: save::Context<'_>) -> save::Result<save::Record<'_>> {
        let config = &self.graph;
        let representation = &self.representation.snapshot()?;
        let layout = representation.layout();
        let mapping = &self.mapping.compacted(&representation.compaction);
        Ok(
            diskann_record::save_fields!(context, [config, layout, representation, mapping])
                .into_owned(),
        )
    }
}

/// Keeps writer exclusion alive for both the representation and its ID-map save.
pub(crate) struct Snapshot<'a, R> {
    pub(crate) representation: &'a R,
    pub(crate) compaction: Compaction,
    _writers: epoch::WriterExclusionGuard<'a>,
}

impl<'a, R: Representation> Snapshot<'a, R> {
    pub(crate) fn layout(&self) -> &PointLayout {
        self.compaction.layout()
    }

    /// The caller must prevent concurrent insertions until the snapshot is dropped.
    pub(crate) fn new<S: Slots>(
        representation: &'a R,
        frozen_ids: Range,
        store: &'a Store<S>,
    ) -> save::Result<Self> {
        let writers = store
            .try_exclude_writers()
            .ok_or_else(|| save::Error::message("could not exclude writers while saving"))?;
        let compaction = Compaction::new(store, frozen_ids, &writers)?;
        Ok(Self {
            representation,
            compaction,
            _writers: writers,
        })
    }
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
    const VERSION: diskann_record::Version = diskann_record::Version::new(0, 1);

    fn save(&self, _: save::Context<'_>) -> save::Result<save::Record<'_>> {
        let mut record = save::Record::empty();
        record.insert("live_count", self.live_count)?;
        record.insert("frozen_start", self.frozen_ids.start())?;
        record.insert("frozen_count", self.saved_count - self.live_count)?;
        Ok(record)
    }
}

impl load::Load<'_> for PointLayout {
    const VERSION: diskann_record::Version = <Self as save::Save>::VERSION;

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

pub(crate) struct Compaction {
    layout: PointLayout,
    renaming: Vec<u32>,
}

impl Compaction {
    fn new<S: Slots>(
        store: &Store<S>,
        original_frozen_ids: Range,
        _writers: &epoch::WriterExclusionGuard<'_>,
    ) -> save::Result<Self> {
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
        let frozen_start = frozen_start.unwrap_or(next);
        for old in original_frozen_ids.iter() {
            if renaming[old.into_usize()] == u32::MAX {
                return Err(save::Error::message("frozen point is not readable"));
            }
        }

        let frozen_count = u32::try_from(original_frozen_ids.len()).map_err(save::Error::new)?;
        let live_count = next
            .checked_sub(frozen_count)
            .ok_or_else(|| save::Error::message("saved point count is inconsistent"))?;
        let frozen_ids = Range::start_plus(frozen_start, frozen_count)
            .ok_or_else(|| save::Error::message("compacted frozen-point range overflows"))?;
        Ok(Self {
            layout: PointLayout {
                frozen_ids,
                live_count,
                saved_count: next,
            },
            renaming,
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

#[cfg(test)]
mod tests {
    use std::{io::Write, path::Path};

    use diskann::graph::{self, AdjacencyList};
    use diskann_record::{Version, load, save};
    use diskann_utils::views::rowmajor::{self, MatrixMut};
    use diskann_vector::distance::Metric;

    use super::Loader as IndexLoader;
    use super::*;
    use crate::{
        ids::Compacted,
        num::{Capacity, IdLimit, MaxDegree, Range},
        repr::{
            full::Loader,
            private::{Insert, Representation as _, Search},
        },
        store,
    };

    const VERSION: Version = <Index<Full<f32>, u32> as save::Save>::VERSION;

    fn graph_config(degree: usize) -> graph::Config {
        graph::config::Builder::new(
            2,
            graph::config::MaxDegree::new(degree),
            8,
            Metric::L2.into(),
        )
        .build()
        .unwrap()
    }

    struct Fixture {
        config: graph::Config,
        version: Version,
        layout_version: Version,
        representation_version: Version,
        mapping_version: Version,
        live_count: u32,
        frozen_start: u32,
        frozen_count: u32,
        dim: usize,
        max_degree: u32,
        metric: &'static str,
        vectors: Vec<u8>,
        graph: Vec<u8>,
        external_ids: Vec<u32>,
    }

    impl Default for Fixture {
        fn default() -> Self {
            Self {
                version: VERSION,
                config: graph_config(2),
                layout_version: <PointLayout as save::Save>::VERSION,
                representation_version: <Snapshot<'_, Full<f32>> as save::Save>::VERSION,
                mapping_version: <Compacted<'_, u32> as save::Save>::VERSION,
                live_count: 2,
                frozen_start: 0,
                frozen_count: 1,
                dim: 2,
                max_degree: 2,
                metric: "l2",
                vectors: [0.0f32, 0.0, 1.0, 2.0, 3.0, 4.0]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect(),
                graph: [1u32, 1, 2, 0, 2, 1, 1]
                    .into_iter()
                    .flat_map(u32::to_le_bytes)
                    .collect(),
                external_ids: vec![10, 20],
            }
        }
    }

    impl save::Saveable for Fixture {
        fn save(&self, context: save::Context<'_>) -> save::Result<save::Value<'_>> {
            let layout = diskann_record::save_fields!(
                self,
                context,
                [live_count, frozen_start, frozen_count]
            );
            let mut record = diskann_record::save_fields!(self, context, [dim, max_degree]);
            record.insert("element_type", "float32")?;
            record.insert("metric", self.metric)?;
            let mapping = diskann_record::save_fields!(self, context, [external_ids]);
            for (key, bytes) in [("vectors", &self.vectors), ("graph", &self.graph)] {
                let mut writer = context.write(Some(key))?;
                writer.write_all(bytes).map_err(save::Error::new)?;
                record.insert(key, writer.finish()?)?;
            }
            let mut index = diskann_record::save_fields!(self, context, [config]);
            index.insert("layout", layout.into_value(self.layout_version))?;
            index.insert(
                "representation",
                record.into_value(self.representation_version),
            )?;
            index.insert("mapping", mapping.into_value(self.mapping_version))?;
            Ok(index.into_value(self.version))
        }
    }

    impl Fixture {
        fn load(&self, loader: Loader) -> load::Result<Index<Full<f32>, u32>> {
            let memory = save::save_to_memory(self).unwrap();
            load::load_from_memory_with(&memory, IndexLoader::new(loader))
        }
    }

    fn index_from_rows<const DIM: usize>(
        rows: &[[f32; DIM]],
        frozen: usize,
        capacity: usize,
        metric: Metric,
    ) -> Index<Full<f32>, u32> {
        let start_points = rowmajor::Owned::from_fn(frozen, DIM, |at| rows[at.row][at.col]);
        let config = Full::config(
            Capacity::new(capacity),
            MaxDegree::new(2),
            metric,
            start_points,
        )
        .unwrap();
        let index = Index::new(config, graph_config(2)).unwrap();
        for (offset, row) in rows[frozen..].iter().enumerate() {
            let id = (offset as u32 + 1) * 10;
            index.write().unwrap().set(&row[..], id).unwrap();
        }
        index
    }

    fn sample_index(capacity: usize) -> Index<Full<f32>, u32> {
        let index = index_from_rows(
            &[[0.0, 0.0], [1.0, 2.0], [3.0, 4.0]],
            1,
            capacity,
            Metric::L2,
        );
        let accessor = index
            .representation
            .prune_accessor(index.local_counters())
            .unwrap();
        for (id, neighbors) in [(0, &[1][..]), (1, &[0, 2]), (2, &[1])] {
            accessor.neighbors.set(id, neighbors).unwrap();
        }
        drop(accessor);
        index
    }

    fn round_trip<T: FullPrecision, I: Id + save::Saveable + for<'a> load::Loadable<'a>>(
        index: &Index<Full<T>, I>,
    ) -> Index<Full<T>, I> {
        let dir = tempfile::tempdir().unwrap();
        let metadata = dir.path().join("metadata.json");
        save::save_to_disk(index, dir.path(), &metadata).unwrap();
        load::load_from_disk(&metadata, dir.path()).unwrap()
    }

    fn check_full_precision_round_trip<T: FullPrecision>(rows: [[T; 2]; 4]) {
        check_index_round_trip(rows, [10u32, 20, 30, 40]);
    }

    fn check_index_round_trip<
        T: FullPrecision,
        I: Id + save::Saveable + for<'a> load::Loadable<'a>,
    >(
        rows: [[T; 2]; 4],
        ids: [I; 4],
    ) {
        let config = Full::<T>::config(
            Capacity::new(4),
            MaxDegree::new(2),
            Metric::L2,
            rowmajor::Owned::row_vector(rows[0].to_vec().into()),
        )
        .unwrap()
        .locate_start_point_ids_at(Range::new(2, 3).unwrap())
        .unwrap();
        let index: Index<Full<T>, I> = Index::new(config, graph_config(2)).unwrap();
        for (external, row) in ids[..3].iter().zip(&rows[1..]) {
            index
                .write()
                .unwrap()
                .set(&row[..], external.clone())
                .unwrap();
        }
        index.temp_delete(&ids[0]).unwrap();
        {
            let accessor = index
                .representation
                .prune_accessor(index.local_counters())
                .unwrap();
            for (old, target) in [(1, 2), (2, 3), (3, 1)] {
                accessor.neighbors.set(old, &[target]).unwrap();
            }
        }

        let verify = |restored: &Index<Full<T>, I>| {
            assert_eq!(restored.graph, index.graph);
            assert!(restored.mapping.occupied_entry(ids[0].clone()).is_none());
            assert_eq!(
                restored
                    .mapping
                    .occupied_entry(ids[1].clone())
                    .unwrap()
                    .internal(),
                0
            );
            assert!(restored.mapping.to_external(1).is_none());
            assert_eq!(
                restored
                    .mapping
                    .occupied_entry(ids[2].clone())
                    .unwrap()
                    .internal(),
                2
            );
            let frozen_ids = restored.representation.frozen_ids();
            assert_eq!((frozen_ids.start(), frozen_ids.end()), (1, 2));
            assert!(restored.representation.retire(1).is_err());
            let accessor = restored
                .representation
                .prune_accessor(restored.local_counters())
                .unwrap();
            let mut neighbors = AdjacencyList::new();
            for (id, row) in [rows[2], rows[0], rows[3]].iter().enumerate() {
                let vector = restored.representation.get(id as u32).unwrap();
                assert_eq!(
                    bytemuck::must_cast_slice::<T, u8>(&vector),
                    bytemuck::must_cast_slice::<T, u8>(row),
                    "{} row {id}",
                    std::any::type_name::<T>(),
                );
                accessor.neighbors.get(id as u32, &mut neighbors).unwrap();
                assert_eq!(&neighbors[..], &[(id as u32 + 1) % 3]);
            }
        };

        let restored = round_trip(&index);
        assert_eq!(restored.capacity(), Capacity::new(2));
        verify(&restored);

        let dir = tempfile::tempdir().unwrap();
        let metadata = dir.path().join("metadata.json");
        save::save_to_disk(&index, dir.path(), &metadata).unwrap();
        let expanded = load::load_from_disk_with(
            &metadata,
            dir.path(),
            IndexLoader::<_, I>::new(Loader::<T>::new().capacity(Capacity::new(5))),
        )
        .unwrap();
        assert_eq!(expanded.capacity(), Capacity::new(5));
        verify(&expanded);
        expanded
            .write()
            .unwrap()
            .set(&rows[1][..], ids[3].clone())
            .unwrap();
        assert_eq!(expanded.mapping.to_external(3).as_ref(), Some(&ids[3]));
        let restored = round_trip(&expanded);
        assert_eq!(restored.mapping.to_external(3).as_ref(), Some(&ids[3]));
        assert_eq!(
            bytemuck::must_cast_slice::<T, u8>(&restored.representation.get(3).unwrap()),
            bytemuck::must_cast_slice::<T, u8>(&rows[1]),
        );
        assert_eq!(index.mapping.to_external(1).as_ref(), Some(&ids[1]));
        assert_eq!(index.mapping.to_external(3).as_ref(), Some(&ids[2]));
    }

    #[test]
    fn full_precision_f32_round_trip() {
        check_full_precision_round_trip([
            [f32::from_bits(0x80000000), f32::from_bits(0x7fc01234)],
            [1.0, -2.0],
            [f32::from_bits(1), f32::NEG_INFINITY],
            [f32::INFINITY, -13.5],
        ]);
    }

    #[test]
    fn full_precision_f16_round_trip() {
        use half::f16;

        check_full_precision_round_trip([
            [f16::from_bits(0x8000), f16::from_bits(0x7e12)],
            [f16::from_bits(0x3c00), f16::from_bits(0xc000)],
            [f16::from_bits(1), f16::from_bits(0xfc00)],
            [f16::from_bits(0x7c00), f16::from_bits(0xcac0)],
        ]);
    }

    #[test]
    fn full_precision_u8_round_trip() {
        check_full_precision_round_trip([[0u8, 255], [1, 2], [127, 128], [254, 3]]);
    }

    #[test]
    fn full_precision_i8_round_trip() {
        check_full_precision_round_trip([[-128i8, 127], [1, 2], [-1, 0], [-127, 126]]);
    }

    #[test]
    fn external_id_u64_round_trip() {
        check_index_round_trip(
            [[0.0f32, 0.0], [1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
            [
                u64::from(u32::MAX) + 1,
                u64::from(u32::MAX) + 2,
                u64::MAX - 1,
                u64::MAX,
            ],
        );
    }

    #[test]
    fn external_id_string_round_trip() {
        check_index_round_trip(
            [[0i8, 0], [1, 2], [3, 4], [5, 6]],
            ["deleted", "a", "longer-external-id", "new"].map(str::to_owned),
        );
    }

    struct CheckPersistentFields;

    impl<'a> load::ValueLoader<'a> for CheckPersistentFields {
        type Value = Index<Full<f32>, u32>;

        fn load(self, context: load::Context<'a>) -> load::Result<Self::Value> {
            let object = context.as_object().ok_or(load::error::Kind::TypeMismatch)?;
            assert_eq!(object.len(), 4);
            assert_eq!(object.field::<graph::Config>("config")?, graph_config(2));
            let layout = object.child("layout")?.as_object().unwrap();
            assert_eq!(layout.field::<u32>("live_count")?, 2);
            assert_eq!(layout.field::<u32>("frozen_start")?, 0);
            assert_eq!(layout.field::<u32>("frozen_count")?, 1);
            let representation = object.child("representation")?.as_object().unwrap();
            assert!(
                !representation
                    .keys()
                    .any(|key| matches!(key, "live_count" | "frozen_start" | "frozen_count"))
            );
            assert!(object.keys().any(|key| key == "mapping"));
            assert!(!object.keys().any(|key| key == "counters"));
            context.load()
        }
    }

    #[test]
    fn index_persistence_omits_runtime_counters() {
        let index = sample_index(2);
        {
            let mut local = index.local_counters();
            local.query_distance(3);
            local.distance_ref(5);
            local.get_vector(7);
            local.set_vector(11);
            local.get_neighbors(13);
            local.set_neighbors(17);
            local.append_vector(19);
        }

        let memory = save::save_to_memory(&index).unwrap();
        let restored = load::load_from_memory_with(&memory, CheckPersistentFields).unwrap();
        assert_eq!(restored.mapping.to_external(2), Some(20));
        assert_eq!(restored.capacity(), Capacity::new(2));
    }

    #[test]
    fn standalone_full_loaders_preserve_recoverable_child_errors() {
        struct WrongLayout;

        impl save::Save for WrongLayout {
            const VERSION: Version = <Full<f32> as save::Save>::VERSION;

            fn save(&self, context: save::Context<'_>) -> save::Result<save::Record<'_>> {
                let layout = &false;
                Ok(diskann_record::save_fields!(context, [layout]))
            }
        }

        let memory = save::save_to_memory(&WrongLayout).unwrap();
        let ordinary = load::load_from_memory::<Full<f32>>(&memory).unwrap_err();
        let configured = load::load_from_memory_with(&memory, Loader::<f32>::new()).unwrap_err();
        assert!(ordinary.is_recoverable());
        assert!(configured.is_recoverable());
    }

    #[test]
    fn full_representation_round_trips_independently() {
        let index = sample_index(2);
        let memory = save::save_to_memory(&index.representation).unwrap();
        let restored: Full<f32> = load::load_from_memory(&memory).unwrap();
        let expanded: Full<f32> =
            load::load_from_memory_with(&memory, Loader::new().capacity(Capacity::new(5))).unwrap();
        for (full, capacity) in [(restored, 2), (expanded, 5)] {
            assert_eq!(full.capacity(), Capacity::new(capacity));
            assert_eq!(full.dim(), 2);
            assert_eq!(full.metric(), Metric::L2);
            for id in 0..3 {
                assert_eq!(full.get(id).unwrap(), index.representation.get(id).unwrap());
            }
        }
    }

    #[test]
    fn save_rejects_conflicting_writer_exclusion() {
        let index = sample_index(2);
        let exclusion = index.representation.store().try_exclude_writers().unwrap();
        let dir = tempfile::tempdir().unwrap();
        let metadata = dir.path().join("metadata.json");
        let error = save::save_to_disk(&index, dir.path(), &metadata).unwrap_err();
        assert!(error.to_string().contains("could not exclude writers"));
        assert!(!metadata.exists());
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
        drop(exclusion);
        round_trip(&index);
    }

    #[test]
    fn save_waits_for_writers_and_allows_readers() {
        let index = sample_index(4);
        let dir = tempfile::tempdir().unwrap();
        let metadata = dir.path().join("metadata.json");
        std::thread::scope(|scope| {
            let reader = index
                .representation
                .search_accessor(&[0.0, 0.0], None, index.local_counters())
                .unwrap();
            let writer = index
                .representation
                .prune_accessor(index.local_counters())
                .unwrap();
            let saving = scope.spawn(|| save::save_to_disk(&index, dir.path(), &metadata));
            let started = std::time::Instant::now();
            loop {
                if index
                    .representation
                    .prune_accessor(index.local_counters())
                    .is_err()
                {
                    break;
                }
                assert!(!saving.is_finished(), "save did not wait for the writer");
                assert!(
                    started.elapsed() < std::time::Duration::from_secs(10),
                    "save did not exclude new writers"
                );
                std::thread::yield_now();
            }

            assert!(!saving.is_finished());
            assert_eq!(reader.get_expand_beam().evaluate(0).unwrap(), Some(0.0));
            assert_eq!(&*index.representation.get(1).unwrap(), &[1.0, 2.0]);
            assert!(index.representation.retire(1).is_err());
            writer.neighbors.set(0, &[2]).unwrap();
            drop(writer);
            saving.join().unwrap().unwrap();
            assert_eq!(reader.get_expand_beam().evaluate(0).unwrap(), Some(0.0));
        });

        let restored: Index<Full<f32>, u32> = load::load_from_disk(&metadata, dir.path()).unwrap();
        let writer = restored
            .representation
            .prune_accessor(restored.local_counters())
            .unwrap();
        let mut neighbors = AdjacencyList::new();
        writer.neighbors.get(0, &mut neighbors).unwrap();
        assert_eq!(&neighbors[..], &[2]);
        assert!(
            index
                .representation
                .prune_accessor(index.local_counters())
                .is_ok()
        );
    }

    #[test]
    fn save_compacts_holes_and_streams_renamed_edges() {
        let index = sample_index(6);
        for (external, vector) in [(30, [5.0, 6.0]), (40, [7.0, 8.0]), (50, [9.0, 10.0])] {
            index.write().unwrap().set(&vector[..], external).unwrap();
        }
        index.temp_delete(&10).unwrap();
        index.temp_delete(&40).unwrap();
        let source_graph: &[(u32, &[u32])] = &[(0, &[5]), (2, &[5]), (3, &[5, 2]), (5, &[3, 0])];
        {
            let accessor = index
                .representation
                .prune_accessor(index.local_counters())
                .unwrap();
            for &(id, neighbors) in source_graph {
                accessor.neighbors.set(id, neighbors).unwrap();
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let metadata = dir.path().join("metadata.json");
        save::save_to_disk(&index, dir.path(), &metadata).unwrap();
        for capacity in [None, Some(Capacity::new(8))] {
            let mut loader = Loader::<f32>::default();
            if let Some(capacity) = capacity {
                loader = loader.capacity(capacity);
            }
            let restored: Index<Full<f32>, u32> =
                load::load_from_disk_with(&metadata, dir.path(), IndexLoader::new(loader)).unwrap();
            let representation = &restored.representation;
            assert_eq!(
                representation.capacity(),
                capacity.unwrap_or(Capacity::new(3))
            );
            assert_eq!(restored.mapping.to_external(0), None);
            for (external, internal) in [(20, 1), (30, 2), (50, 3)] {
                assert_eq!(restored.mapping.to_external(internal), Some(external));
            }
            assert!(restored.mapping.occupied_entry(10).is_none());
            assert!(restored.mapping.occupied_entry(40).is_none());

            let accessor = representation
                .prune_accessor(restored.local_counters())
                .unwrap();
            let mut neighbors = AdjacencyList::new();
            for (id, (vector, expected)) in [
                ([0.0, 0.0], vec![3]),
                ([3.0, 4.0], vec![3]),
                ([5.0, 6.0], vec![3, 1]),
                ([9.0, 10.0], vec![2, 0]),
            ]
            .into_iter()
            .enumerate()
            {
                assert_eq!(&*representation.get(id as u32).unwrap(), &vector);
                accessor.neighbors.get(id as u32, &mut neighbors).unwrap();
                assert_eq!(&neighbors[..], expected.as_slice());
            }
            assert!(representation.retire(0).is_err());
        }

        for (external, internal) in [(20, 2), (30, 3), (50, 5)] {
            assert_eq!(index.mapping.to_external(internal), Some(external));
        }
        assert_eq!(index.representation.capacity(), Capacity::new(6));
        let accessor = index
            .representation
            .prune_accessor(index.local_counters())
            .unwrap();
        let mut neighbors = AdjacencyList::new();
        for &(id, expected) in source_graph {
            accessor.neighbors.get(id, &mut neighbors).unwrap();
            assert_eq!(&neighbors[..], expected);
        }
    }

    #[test]
    fn save_compacts_relocated_frozen_points() {
        for live_count in [0, 1, 4] {
            let mut start_points = rowmajor::Owned::from_element(2, 1, 2.0f32);
            start_points.row_mut(1).fill(3.0);
            let config = Full::config(
                Capacity::new(4),
                MaxDegree::new(2),
                Metric::L2,
                start_points,
            )
            .unwrap()
            .locate_start_point_ids_at(Range::new(2, 4).unwrap())
            .unwrap();
            let index: Index<Full<f32>, u32> = Index::new(config, graph_config(2)).unwrap();
            let old_ids = &[2u32, 3, 0, 1, 4, 5][..live_count + 2];
            for &old in &old_ids[2..] {
                assert_eq!(
                    index.write().unwrap().set(&[old as f32], old + 10).unwrap(),
                    old
                );
            }
            {
                let accessor = index
                    .representation
                    .prune_accessor(index.local_counters())
                    .unwrap();
                for (new, &old) in old_ids.iter().enumerate() {
                    let next = old_ids[(new + 1) % old_ids.len()];
                    accessor.neighbors.set(old, &[next]).unwrap();
                }
            }

            let restored = round_trip(&index);
            assert_eq!(
                restored.representation.capacity(),
                Capacity::new(live_count)
            );
            assert_eq!(restored.mapping.len(), live_count);
            let search = restored
                .representation
                .search_accessor(&[0.0], None, restored.local_counters())
                .unwrap();
            let frozen_start = old_ids.iter().filter(|&&old| old < 2).count() as u32;
            assert_eq!(
                (search.start_points().start(), search.start_points().end()),
                (frozen_start, frozen_start + 2)
            );
            drop(search);

            let mut saved_old_ids = old_ids.to_vec();
            saved_old_ids.sort_unstable();
            let accessor = restored
                .representation
                .prune_accessor(restored.local_counters())
                .unwrap();
            let mut neighbors = AdjacencyList::new();
            for (new, &old) in saved_old_ids.iter().enumerate() {
                let id = new as u32;
                assert_eq!(&*restored.representation.get(id).unwrap(), &[old as f32]);
                let source = old_ids
                    .iter()
                    .position(|&candidate| candidate == old)
                    .unwrap();
                let target = old_ids[(source + 1) % old_ids.len()];
                let target = saved_old_ids
                    .iter()
                    .position(|&candidate| candidate == target)
                    .unwrap();
                accessor.neighbors.get(id, &mut neighbors).unwrap();
                assert_eq!(&neighbors[..], &[target as u32]);
                let external = (!(2..4).contains(&old)).then_some(old + 10);
                assert_eq!(restored.mapping.to_external(id), external);
                if let Some(external) = external {
                    assert_eq!(
                        restored
                            .mapping
                            .occupied_entry(external)
                            .unwrap()
                            .internal(),
                        id
                    );
                } else {
                    assert!(restored.representation.retire(id).is_err());
                }
            }
        }
    }

    #[test]
    fn save_rejects_invalid_frozen_ranges() {
        let index = sample_index(4);
        let full = &index.representation;
        for (start, message) in [(3, "not readable"), (5, "invalid frozen-point range")] {
            let result = Snapshot::new(full, Range::new(start, start + 1).unwrap(), full.store());
            assert!(result.err().unwrap().to_string().contains(message));
        }
    }

    #[test]
    fn save_rejects_inconsistent_slot_mapping_and_graph() {
        type FullIndex = Index<Full<f32>, u32>;
        let corruptions: &[fn(&FullIndex)] = &[
            |index| index.mapping.occupied_entry(10).unwrap().delete(),
            |index| index.mapping.insert(30, 3).unwrap(),
            |index| index.mapping.insert(30, 0).unwrap(),
            |index| {
                index.mapping.occupied_entry(10).unwrap().delete();
                index.mapping.insert(30, 0).unwrap();
            },
            |index| {
                let accessor = index
                    .representation
                    .prune_accessor(index.local_counters())
                    .unwrap();
                accessor
                    .neighbors
                    .set(0, &[index.representation.id_limit().value()])
                    .unwrap();
            },
        ];
        for corrupt in corruptions {
            let index = sample_index(4);
            corrupt(&index);
            let dir = tempfile::tempdir().unwrap();
            let metadata = dir.path().join("metadata.json");
            assert!(save::save_to_disk(&index, dir.path(), &metadata).is_err());
            assert!(!metadata.exists());
            assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
            assert!(
                index
                    .representation
                    .prune_accessor(index.local_counters())
                    .is_ok()
            );
        }
    }

    #[test]
    fn save_drops_unconsolidated_deleted_neighbors() {
        let index = sample_index(2);
        index
            .representation
            .prune_accessor(index.local_counters())
            .unwrap()
            .neighbors
            .set(2, &[1, 0])
            .unwrap();
        index.temp_delete(&10).unwrap();

        let restored = round_trip(&index);
        assert!(restored.mapping.occupied_entry(10).is_none());
        assert_eq!(restored.mapping.to_external(1), Some(20));
        let mut neighbors = AdjacencyList::new();
        for (index, id, expected) in [
            (&restored, 0, &[][..]),
            (&restored, 1, &[0]),
            (&index, 0, &[1]),
            (&index, 2, &[1, 0]),
        ] {
            let accessor = index
                .representation
                .prune_accessor(index.local_counters())
                .unwrap();
            accessor.neighbors.get(id, &mut neighbors).unwrap();
            assert_eq!(&neighbors[..], expected);
        }
    }

    #[test]
    fn save_omits_all_deleted_live_nodes_and_their_edges() {
        let index = sample_index(2);
        for external in [10, 20] {
            index.temp_delete(&external).unwrap();
        }
        let restored = round_trip(&index);
        assert_eq!(restored.representation.capacity(), Capacity::new(0));
        assert_eq!(restored.representation.id_limit(), IdLimit::new(1));
        assert_eq!(restored.mapping.len(), 0);
        assert_eq!(&*restored.representation.get(0).unwrap(), &[0.0, 0.0]);
        let accessor = restored
            .representation
            .prune_accessor(restored.local_counters())
            .unwrap();
        let mut neighbors = AdjacencyList::new();
        accessor.neighbors.get(0, &mut neighbors).unwrap();
        assert!(neighbors.is_empty());
    }

    #[test]
    fn restored_index_supports_insert_and_delete() {
        let mut store = store::Config::new();
        store.epoch_guard_slots(std::num::NonZeroUsize::new(4).unwrap());
        let memory = save::save_to_memory(&sample_index(2)).unwrap();
        let index: Index<Full<f32>, u32> = load::load_from_memory_with(
            &memory,
            IndexLoader::new(Loader::new().capacity(Capacity::new(3)).store(store)),
        )
        .unwrap();
        index.write().unwrap().insert(&[5.0, 6.0], 30).unwrap();
        assert_eq!(index.mapping.to_external(3), Some(30));
        assert_eq!(&*index.representation.get(3).unwrap(), &[5.0, 6.0]);
        index.write().unwrap().delete(&10).unwrap();
        assert!(index.mapping.occupied_entry(10).is_none());
        assert!(index.representation.get(1).is_err());
        assert_eq!(index.mapping.to_external(2), Some(20));
        let mut output = Vec::new();
        index
            .read()
            .unwrap()
            .search(
                &[5.0, 6.0],
                graph::search::Knn::new_default(2).unwrap(),
                &mut output,
            )
            .unwrap();
        assert_eq!(*output[0].id(), 30);
    }

    #[test]
    fn restored_index_inserts_after_occupied_prefix() {
        for (live_count, frozen_count) in [(0u32, 0u32), (20, 0), (24, 1), (0, 21)] {
            let saved_count = live_count + frozen_count;
            let source = index_from_rows(
                &vec![[0.0]; saved_count as usize],
                frozen_count as usize,
                live_count as usize,
                Metric::L2,
            );
            let memory = save::save_to_memory(&source).unwrap();
            let index: Index<Full<f32>, u32> = load::load_from_memory_with(
                &memory,
                IndexLoader::new(Loader::new().capacity(Capacity::new(live_count as usize + 3))),
            )
            .unwrap();
            assert_eq!(
                index.representation.id_limit(),
                IdLimit::new(saved_count + 3)
            );
            assert_eq!(index.mapping.len(), live_count as usize);
            for id in 0..frozen_count {
                assert!(index.mapping.to_external(id).is_none());
                assert!(index.representation.retire(id).is_err());
            }
            for offset in 0..3 {
                let external = offset + 1;
                let internal = saved_count + offset;
                let vector = [external as f32 + 1.0];
                index.write().unwrap().set(&vector[..], external).unwrap();
                assert_eq!(index.mapping.to_external(internal), Some(external));
                assert_eq!(&*index.representation.get(internal).unwrap(), &vector);
            }
            for id in 0..saved_count {
                assert_eq!(&*index.representation.get(id).unwrap(), &[0.0]);
            }
        }
    }

    #[test]
    fn rejects_invalid_runtime_capacity() {
        let memory = save::save_to_memory(&sample_index(2)).unwrap();
        for capacity in [1, usize::MAX, u32::MAX as usize] {
            let err = load::load_from_memory_with(
                &memory,
                IndexLoader::<_, u32>::new(Loader::<f32>::new().capacity(Capacity::new(capacity))),
            )
            .unwrap_err();
            assert!(!err.is_recoverable());
        }
    }

    #[test]
    fn rejects_wrong_element_type_of_same_width() {
        let config = Full::config(
            Capacity::new(1),
            MaxDegree::new(2),
            Metric::L2,
            rowmajor::Owned::row_vector(vec![1i8].into()),
        )
        .unwrap();
        let index = Index::<_, u32>::new(config, graph_config(2)).unwrap();
        let memory = save::save_to_memory(&index).unwrap();
        let err = load::load_from_memory::<Index<Full<u8>, u32>>(&memory).unwrap_err();
        assert!(err.to_string().contains("element type mismatch"));
    }

    #[test]
    fn rejects_corrupt_metadata_and_artifacts() {
        Fixture::default().load(Loader::new()).unwrap();
        let corruptions: &[fn(&mut Fixture)] = &[
            |fixture| fixture.config = graph_config(3),
            |fixture| fixture.version = Version::new(2, 0),
            |fixture| fixture.layout_version = Version::new(2, 0),
            |fixture| fixture.representation_version = Version::new(2, 0),
            |fixture| fixture.mapping_version = Version::new(2, 0),
            |fixture| fixture.metric = "invalid",
            |fixture| fixture.dim = usize::MAX,
            |fixture| fixture.frozen_count = u32::MAX,
            |fixture| fixture.frozen_start = u32::MAX,
            |fixture| fixture.frozen_start = fixture.live_count + 1,
            |fixture| fixture.live_count = u32::MAX,
            |fixture| fixture.vectors.truncate(fixture.vectors.len() - 1),
            |fixture| fixture.vectors.push(0),
            |fixture| fixture.external_ids.truncate(1),
            |fixture| fixture.external_ids.push(30),
            |fixture| fixture.external_ids[1] = 10,
            |fixture| fixture.graph.truncate(4),
            |fixture| fixture.graph.pop().map(|_| ()).unwrap(),
            |fixture| fixture.graph.extend_from_slice(&0u32.to_le_bytes()),
            |fixture| fixture.graph[..4].copy_from_slice(&3u32.to_le_bytes()),
            |fixture| fixture.graph[4..8].copy_from_slice(&3u32.to_le_bytes()),
        ];
        for (index, corrupt) in corruptions.iter().enumerate() {
            let mut fixture = Fixture::default();
            corrupt(&mut fixture);
            let err = fixture
                .load(Loader::new().capacity(Capacity::new(8)))
                .unwrap_err();
            assert!(!err.is_recoverable(), "corruption {}: {}", index, err);
        }
    }

    #[test]
    fn preserves_metric_and_vector_bits() {
        let bits = [0x80000000u32, 0x7fc01234, 0x7f800000, 0xff800000, 1, 0];
        let vectors = bits.map(f32::from_bits);
        for metric in [
            Metric::L2,
            Metric::InnerProduct,
            Metric::Cosine,
            Metric::CosineNormalized,
        ] {
            let index = round_trip(&index_from_rows(vectors.as_chunks::<2>().0, 1, 2, metric));
            assert_eq!(index.representation.metric(), metric);
            let restored: Vec<_> = (0..3)
                .flat_map(|id| index.representation.get(id).unwrap().into_vec())
                .map(f32::to_bits)
                .collect();
            assert_eq!(restored, bits);
        }
    }

    #[test]
    fn rejects_allocation_layout_overflow() {
        let fixture = Fixture {
            live_count: 0,
            frozen_count: 0,
            dim: isize::MAX as usize / size_of::<f32>(),
            vectors: Vec::new(),
            graph: Vec::new(),
            external_ids: Vec::new(),
            ..Fixture::default()
        };
        let err = fixture
            .load(Loader::new().capacity(Capacity::new(2)))
            .unwrap_err();
        assert!(!err.is_recoverable());
    }

    #[test]
    #[ignore = "requires DISKANN_LOAD_MANIFEST pointing to a saved index"]
    fn benchmark_load_saved_index() {
        let metadata = std::env::var("DISKANN_LOAD_MANIFEST").unwrap();
        let metadata = Path::new(&metadata);
        let dir = metadata.parent().unwrap();
        let runs: usize = std::env::var("DISKANN_LOAD_RUNS")
            .unwrap_or_else(|_| "3".to_owned())
            .parse()
            .unwrap();
        assert!(runs > 0);
        let mut times = Vec::new();
        for run in 1..=runs {
            let started = std::time::Instant::now();
            let index: Index<Full<f32>, u32> = load::load_from_disk(metadata, dir).unwrap();
            let elapsed = started.elapsed();
            std::hint::black_box(&index);
            println!("load {}: {:.3}s", run, elapsed.as_secs_f64());
            times.push(elapsed);
        }
        times.sort_unstable();
        println!("median: {:.3}s", times[times.len() / 2].as_secs_f64());
    }
}
