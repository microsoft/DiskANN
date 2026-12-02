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

use super::{Id, Provider};
use crate::{
    counters::Counters,
    epoch, ids,
    num::{Capacity, IdLimit, Range},
    repr::Representation,
};

pub(crate) const VERSION: diskann_record::Version = diskann_record::Version::new(0, 1);

/// A provider loader specialized by its representation loader and external ID type.
///
/// `I` defaults to `u32` and uses [`save::Saveable`] / [`load::Loadable`].
///
/// # Example
///
/// ```
/// use diskann_inmem::{num::Capacity, provider::Loader, repr::full};
///
/// # fn load_provider(context: diskann_record::load::Context<'_>)
/// # -> diskann_record::load::Result<diskann_inmem::Provider<full::Full<f32>>> {
/// let loader = Loader::new(full::Loader::new().capacity(Capacity::new(1_000)));
/// context.load_with(loader)
/// # }
/// ```
///
/// Select a different external ID type explicitly:
///
/// ```
/// use diskann_inmem::{provider::Loader, repr::full};
///
/// # fn load_provider(context: diskann_record::load::Context<'_>)
/// # -> diskann_record::load::Result<diskann_inmem::Provider<full::Full<f32>, u64>> {
/// context.load_with(Loader::<_, u64>::new(full::Loader::<f32>::new()))
/// # }
/// ```
#[derive(Debug)]
pub struct Loader<T, I = u32> {
    /// Settings for loading the provider's representation.
    pub representation: T,
    _id: PhantomData<fn() -> I>,
}

impl<T: Default, I> Default for Loader<T, I> {
    fn default() -> Self {
        Self::new(T::default())
    }
}

impl<T, I> Loader<T, I> {
    /// Construct a provider loader with representation-specific settings.
    pub fn new(representation: T) -> Self {
        Self {
            representation,
            _id: PhantomData,
        }
    }
}

pub(crate) fn versioned_object(
    context: load::Context<'_>,
    expected: diskann_record::Version,
) -> load::Result<load::Object<'_>> {
    let object = context.as_object().ok_or(load::error::Kind::TypeMismatch)?;
    if object.version() != expected {
        return Err(load::error::Kind::UnknownVersion.into());
    }
    Ok(object)
}

/// A child loader configured with its parent's validated slot layout.
pub(crate) struct WithLayout<'p, L> {
    pub(crate) loader: L,
    pub(crate) layout: &'p PointLayout,
}

impl<'a, L, R, I> load::Loader<'a> for Loader<L, I>
where
    for<'p> WithLayout<'p, L>: load::Loader<'a, Value = R>,
    R: Representation,
    I: Id + load::Loadable<'a>,
{
    type Value = Provider<R, I>;

    fn load(self, context: load::Context<'a>) -> load::Result<Self::Value> {
        let object = versioned_object(context, VERSION)?;
        let layout: PointLayout = object.field("layout")?;
        let representation =
            object.field_with("representation", layout.with_loader(self.representation))?;
        let mapping = object.field_with(
            "mapping",
            ids::Loader::<I>::new(representation.id_limit(), &layout),
        )?;
        Ok(Provider {
            representation,
            mapping,
            counters: Counters::new(),
        })
    }
}

impl<R: Representation, I: Id + save::Saveable> Provider<R, I> {
    pub(crate) fn save_snapshot<'a>(
        &self,
        representation: &Snapshot<'a, R>,
        context: save::Context<'_>,
    ) -> save::Result<save::Record<'static>>
    where
        Snapshot<'a, R>: save::Save,
    {
        let layout = representation.layout();
        let mapping = &self.mapping.compacted(&representation.compaction);
        Ok(diskann_record::save_fields!(context, [layout, representation, mapping]).into_owned())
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

    /// `writers` must come from the representation's store. The caller must also
    /// prevent concurrent insertions until the snapshot is dropped.
    pub(crate) fn new(
        representation: &'a R,
        frozen_ids: Range,
        writers: Option<epoch::WriterExclusionGuard<'a>>,
    ) -> save::Result<Self> {
        let writers = writers
            .ok_or_else(|| save::Error::message("could not exclude writers while saving"))?;
        let compaction = Compaction::new(representation, frozen_ids, &writers)?;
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

    fn load_legacy(_: load::Object<'_>) -> load::Result<Self> {
        Err(load::error::Kind::UnknownVersion.into())
    }
}

pub(crate) struct Compaction {
    layout: PointLayout,
    renaming: Vec<u32>,
}

impl Compaction {
    fn new<R>(
        representation: &R,
        original_frozen_ids: Range,
        _writers: &epoch::WriterExclusionGuard<'_>,
    ) -> save::Result<Self>
    where
        R: Representation,
    {
        let id_limit = representation.id_limit().value();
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
            if representation.is_readable(old) == Some(true) {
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
        for &target in neighbors {
            if target.into_usize() >= self.renaming.len() {
                return Err(save::Error::message("graph edge is outside the provider"));
            }
            if self.renaming[target.into_usize()] == u32::MAX {
                return Err(save::Error::message(format!(
                    "graph edge {old} -> {target} targets an omitted slot; consolidate all live nodes and frozen points before saving",
                )));
            }
        }
        let degree = u32::try_from(neighbors.len()).map_err(save::Error::new)?;
        writer.write_all(&degree.to_le_bytes())?;
        for &target in neighbors {
            writer.write_all(&self.renaming[target.into_usize()].to_le_bytes())?;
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

    use diskann::{
        graph::{AdjacencyList, DiskANNIndex, search::Knn},
        neighbor::Neighbor,
        provider::{Delete, SetElement},
    };
    use diskann_record::{Version, load, save};
    use diskann_utils::views::rowmajor::{self, MatrixMut};
    use diskann_vector::distance::Metric;

    use super::Loader as ProviderLoader;
    use super::*;
    use crate::{
        ids::Compacted,
        provider::{Id, Provider},
    };
    use crate::{
        num::{Capacity, IdLimit, MaxDegree, Range},
        provider::{Context, Strategy},
        repr::{Full, FullPrecision, Insert, Search, full::Loader},
        store,
    };

    const VERSION: Version = <Provider<Full<f32>> as save::Save>::VERSION;

    struct Fixture {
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
            record.insert("metric", self.metric)?;
            let mapping = diskann_record::save_fields!(self, context, [external_ids]);
            for (key, bytes) in [("vectors", &self.vectors), ("graph", &self.graph)] {
                let mut writer = context.write(Some(key))?;
                writer.write_all(bytes).map_err(save::Error::new)?;
                record.insert(key, writer.finish()?)?;
            }
            let mut provider = save::Record::empty();
            provider.insert("layout", layout.into_value(self.layout_version))?;
            provider.insert(
                "representation",
                record.into_value(self.representation_version),
            )?;
            provider.insert("mapping", mapping.into_value(self.mapping_version))?;
            Ok(provider.into_value(self.version))
        }
    }

    impl Fixture {
        fn load(&self, loader: Loader) -> load::Result<Provider<Full<f32>, u32>> {
            let memory = save::save_to_memory(self).unwrap();
            load::load_from_memory_with(&memory, ProviderLoader::new(loader))
        }
    }

    async fn provider_from_rows<const DIM: usize>(
        rows: &[[f32; DIM]],
        frozen: usize,
        capacity: usize,
        metric: Metric,
    ) -> Provider<Full<f32>> {
        let start_points = rowmajor::Owned::from_fn(frozen, DIM, |at| rows[at.row][at.col]);
        let config = Full::config(
            Capacity::new(capacity),
            MaxDegree::new(2),
            metric,
            start_points,
        )
        .unwrap();
        let provider = Provider::new(config).unwrap();
        for (index, row) in rows[frozen..].iter().enumerate() {
            let id = (index as u32 + 1) * 10;
            provider.set_element(&Context, &id, &row[..]).await.unwrap();
        }
        provider
    }

    async fn sample_provider(capacity: usize) -> Provider<Full<f32>> {
        let provider = provider_from_rows(
            &[[0.0, 0.0], [1.0, 2.0], [3.0, 4.0]],
            1,
            capacity,
            Metric::L2,
        )
        .await;
        let accessor = provider
            .representation
            .prune_accessor(provider.local_counters())
            .unwrap();
        for (id, neighbors) in [(0, &[1][..]), (1, &[0, 2]), (2, &[1])] {
            accessor.neighbors.set(id, neighbors).unwrap();
        }
        drop(accessor);
        provider
    }

    fn round_trip<T: FullPrecision, I: Id + save::Saveable + for<'a> load::Loadable<'a>>(
        provider: &Provider<Full<T>, I>,
    ) -> Provider<Full<T>, I> {
        let dir = tempfile::tempdir().unwrap();
        let metadata = dir.path().join("metadata.json");
        save::save_to_disk(provider, dir.path(), &metadata).unwrap();
        load::load_from_disk(&metadata, dir.path()).unwrap()
    }

    async fn check_full_precision_round_trip<T: FullPrecision>(rows: [[T; 2]; 4]) {
        check_provider_round_trip(rows, [10u32, 20, 30, 40]).await;
    }

    async fn check_provider_round_trip<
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
        let provider: Provider<Full<T>, I> = Provider::new(config).unwrap();
        for (external, row) in ids[..3].iter().zip(&rows[1..]) {
            provider
                .set_element(&Context, external, &row[..])
                .await
                .unwrap();
        }
        provider.delete(&Context, &ids[0]).await.unwrap();
        {
            let accessor = provider
                .representation
                .prune_accessor(provider.local_counters())
                .unwrap();
            for (old, target) in [(1, 2), (2, 3), (3, 1)] {
                accessor.neighbors.set(old, &[target]).unwrap();
            }
        }

        let verify = |restored: &Provider<Full<T>, I>| {
            assert_eq!(restored.mapping.to_internal(&ids[0]), None);
            assert_eq!(restored.mapping.to_internal(&ids[1]), Some(0));
            assert!(restored.mapping.to_external(1).is_none());
            assert_eq!(restored.mapping.to_internal(&ids[2]), Some(2));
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

        let restored = round_trip(&provider);
        assert_eq!(restored.capacity(), Capacity::new(2));
        verify(&restored);

        let dir = tempfile::tempdir().unwrap();
        let metadata = dir.path().join("metadata.json");
        save::save_to_disk(&provider, dir.path(), &metadata).unwrap();
        let expanded = load::load_from_disk_with(
            &metadata,
            dir.path(),
            ProviderLoader::<_, I>::new(Loader::<T>::new().capacity(Capacity::new(5))),
        )
        .unwrap();
        assert_eq!(expanded.capacity(), Capacity::new(5));
        verify(&expanded);
        expanded
            .set_element(&Context, &ids[3], &rows[1][..])
            .await
            .unwrap();
        assert_eq!(expanded.mapping.to_internal(&ids[3]), Some(3));
        let restored = round_trip(&expanded);
        assert_eq!(restored.mapping.to_internal(&ids[3]), Some(3));
        assert_eq!(
            bytemuck::must_cast_slice::<T, u8>(&restored.representation.get(3).unwrap()),
            bytemuck::must_cast_slice::<T, u8>(&rows[1]),
        );
        assert_eq!(provider.mapping.to_internal(&ids[1]), Some(1));
        assert_eq!(provider.mapping.to_internal(&ids[2]), Some(3));
    }

    #[tokio::test]
    async fn full_precision_f32_round_trip() {
        check_full_precision_round_trip([
            [f32::from_bits(0x80000000), f32::from_bits(0x7fc01234)],
            [1.0, -2.0],
            [f32::from_bits(1), f32::NEG_INFINITY],
            [f32::INFINITY, -13.5],
        ])
        .await;
    }

    #[tokio::test]
    async fn full_precision_f16_round_trip() {
        use half::f16;

        check_full_precision_round_trip([
            [f16::from_bits(0x8000), f16::from_bits(0x7e12)],
            [f16::from_bits(0x3c00), f16::from_bits(0xc000)],
            [f16::from_bits(1), f16::from_bits(0xfc00)],
            [f16::from_bits(0x7c00), f16::from_bits(0xcac0)],
        ])
        .await;
    }

    #[tokio::test]
    async fn full_precision_u8_round_trip() {
        check_full_precision_round_trip([[0u8, 255], [1, 2], [127, 128], [254, 3]]).await;
    }

    #[tokio::test]
    async fn full_precision_i8_round_trip() {
        check_full_precision_round_trip([[-128i8, 127], [1, 2], [-1, 0], [-127, 126]]).await;
    }

    #[tokio::test]
    async fn external_id_u64_round_trip() {
        check_provider_round_trip(
            [[0.0f32, 0.0], [1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
            [
                u64::from(u32::MAX) + 1,
                u64::from(u32::MAX) + 2,
                u64::MAX - 1,
                u64::MAX,
            ],
        )
        .await;
    }

    #[tokio::test]
    async fn external_id_string_round_trip() {
        check_provider_round_trip(
            [[0i8, 0], [1, 2], [3, 4], [5, 6]],
            ["deleted", "a", "longer-external-id", "new"].map(str::to_owned),
        )
        .await;
    }

    fn make_index(provider: Provider<Full<f32>, u32>) -> DiskANNIndex<Provider<Full<f32>, u32>> {
        let config = diskann::graph::config::Builder::new(
            provider.max_degree().value(),
            diskann::graph::config::MaxDegree::new(provider.max_degree().value()),
            10,
            provider.representation.metric().into(),
        )
        .build()
        .unwrap();
        DiskANNIndex::new(config, provider, None)
    }

    struct CheckPersistentFields;

    impl<'a> load::Loader<'a> for CheckPersistentFields {
        type Value = Provider<Full<f32>>;

        fn load(self, context: load::Context<'a>) -> load::Result<Self::Value> {
            let object = context.as_object().ok_or(load::error::Kind::TypeMismatch)?;
            assert_eq!(object.len(), 3);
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

    #[tokio::test]
    async fn provider_persistence_omits_runtime_counters() {
        let provider = sample_provider(2).await;
        {
            let mut local = provider.local_counters();
            local.query_distance(3);
            local.distance_ref(5);
            local.get_vector(7);
            local.set_vector(11);
            local.get_neighbors(13);
            local.set_neighbors(17);
            local.append_vector(19);
        }

        let memory = save::save_to_memory(&provider).unwrap();
        let restored = load::load_from_memory_with(&memory, CheckPersistentFields).unwrap();
        assert_eq!(restored.mapping.to_internal(&20), Some(2));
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

    #[tokio::test]
    async fn full_representation_round_trips_independently() {
        let provider = sample_provider(2).await;
        let memory = save::save_to_memory(&provider.representation).unwrap();
        let restored: Full<f32> = load::load_from_memory(&memory).unwrap();
        let expanded: Full<f32> =
            load::load_from_memory_with(&memory, Loader::new().capacity(Capacity::new(5))).unwrap();
        for (full, capacity) in [(restored, 2), (expanded, 5)] {
            assert_eq!(full.capacity(), Capacity::new(capacity));
            assert_eq!(full.dim(), 2);
            assert_eq!(full.metric(), Metric::L2);
            for id in 0..3 {
                assert_eq!(
                    full.get(id).unwrap(),
                    provider.representation.get(id).unwrap()
                );
            }
        }
    }

    #[tokio::test]
    async fn save_rejects_conflicting_writer_exclusion() {
        let provider = sample_provider(2).await;
        let exclusion = provider.representation.try_exclude_writers().unwrap();
        let dir = tempfile::tempdir().unwrap();
        let metadata = dir.path().join("metadata.json");
        let error = save::save_to_disk(&provider, dir.path(), &metadata).unwrap_err();
        assert!(error.to_string().contains("could not exclude writers"));
        assert!(!metadata.exists());
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
        drop(exclusion);
        round_trip(&provider);
    }

    #[tokio::test]
    async fn save_waits_for_writers_and_allows_readers() {
        let provider = sample_provider(4).await;
        let dir = tempfile::tempdir().unwrap();
        let metadata = dir.path().join("metadata.json");
        std::thread::scope(|scope| {
            let reader = provider
                .representation
                .search_accessor(&[0.0, 0.0], &provider, None, provider.local_counters())
                .unwrap();
            let writer = provider
                .representation
                .prune_accessor(provider.local_counters())
                .unwrap();
            let saving = scope.spawn(|| save::save_to_disk(&provider, dir.path(), &metadata));
            let started = std::time::Instant::now();
            loop {
                if provider
                    .representation
                    .prune_accessor(provider.local_counters())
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
            assert_eq!(&*provider.representation.get(1).unwrap(), &[1.0, 2.0]);
            assert!(provider.representation.retire(1).is_err());
            writer.neighbors.set(0, &[2]).unwrap();
            drop(writer);
            saving.join().unwrap().unwrap();
            assert_eq!(reader.get_expand_beam().evaluate(0).unwrap(), Some(0.0));
        });

        let restored: Provider<Full<f32>, u32> =
            load::load_from_disk(&metadata, dir.path()).unwrap();
        let writer = restored
            .representation
            .prune_accessor(restored.local_counters())
            .unwrap();
        let mut neighbors = AdjacencyList::new();
        writer.neighbors.get(0, &mut neighbors).unwrap();
        assert_eq!(&neighbors[..], &[2]);
        assert!(
            provider
                .representation
                .prune_accessor(provider.local_counters())
                .is_ok()
        );
    }

    #[tokio::test]
    async fn save_compacts_holes_and_streams_renamed_edges() {
        let provider = sample_provider(6).await;
        let context = crate::provider::Context;
        for (external, vector) in [(30, [5.0, 6.0]), (40, [7.0, 8.0]), (50, [9.0, 10.0])] {
            provider
                .set_element(&context, &external, &vector[..])
                .await
                .unwrap();
        }
        provider.delete(&context, &10).await.unwrap();
        provider.delete(&context, &40).await.unwrap();
        let source_graph: &[(u32, &[u32])] = &[(0, &[5]), (2, &[5]), (3, &[5, 2]), (5, &[3, 0])];
        {
            let accessor = provider
                .representation
                .prune_accessor(provider.local_counters())
                .unwrap();
            for &(id, neighbors) in source_graph {
                accessor.neighbors.set(id, neighbors).unwrap();
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let metadata = dir.path().join("metadata.json");
        save::save_to_disk(&provider, dir.path(), &metadata).unwrap();
        for capacity in [None, Some(Capacity::new(8))] {
            let mut loader = Loader::<f32>::default();
            if let Some(capacity) = capacity {
                loader = loader.capacity(capacity);
            }
            let restored: Provider<Full<f32>> =
                load::load_from_disk_with(&metadata, dir.path(), ProviderLoader::new(loader))
                    .unwrap();
            let representation = &restored.representation;
            assert_eq!(
                representation.capacity(),
                capacity.unwrap_or(Capacity::new(3))
            );
            assert_eq!(restored.mapping.to_external(0), None);
            for (external, internal) in [(20, 1), (30, 2), (50, 3)] {
                assert_eq!(restored.mapping.to_internal(&external), Some(internal));
            }
            assert_eq!(restored.mapping.to_internal(&10), None);
            assert_eq!(restored.mapping.to_internal(&40), None);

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
            assert_eq!(provider.mapping.to_internal(&external), Some(internal));
        }
        assert_eq!(provider.representation.capacity(), Capacity::new(6));
        let accessor = provider
            .representation
            .prune_accessor(provider.local_counters())
            .unwrap();
        let mut neighbors = AdjacencyList::new();
        for &(id, expected) in source_graph {
            accessor.neighbors.get(id, &mut neighbors).unwrap();
            assert_eq!(&neighbors[..], expected);
        }
    }

    #[tokio::test]
    async fn save_compacts_relocated_frozen_points() {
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
            let provider: Provider<Full<f32>, u32> = Provider::new(config).unwrap();
            let old_ids = &[2u32, 3, 0, 1, 4, 5][..live_count + 2];
            for &old in &old_ids[2..] {
                provider
                    .set_element(&Context, &(old + 10), &[old as f32][..])
                    .await
                    .unwrap();
                assert_eq!(provider.mapping.to_internal(&(old + 10)), Some(old));
            }
            {
                let accessor = provider
                    .representation
                    .prune_accessor(provider.local_counters())
                    .unwrap();
                for (new, &old) in old_ids.iter().enumerate() {
                    let next = old_ids[(new + 1) % old_ids.len()];
                    accessor.neighbors.set(old, &[next]).unwrap();
                }
            }

            let restored = round_trip(&provider);
            assert_eq!(
                restored.representation.capacity(),
                Capacity::new(live_count)
            );
            assert_eq!(restored.mapping.len(), live_count);
            let search = restored
                .representation
                .search_accessor(&[0.0], &restored, None, restored.local_counters())
                .unwrap();
            let frozen_start = old_ids.iter().filter(|&&old| old < 2).count() as u32;
            assert_eq!(
                (search.start_points.start(), search.start_points.end()),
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
                    assert_eq!(restored.mapping.to_internal(&external), Some(id));
                } else {
                    assert!(restored.representation.retire(id).is_err());
                }
            }
        }
    }

    #[tokio::test]
    async fn save_rejects_invalid_frozen_ranges() {
        let provider = sample_provider(4).await;
        let full = &provider.representation;
        for (start, message) in [(3, "not readable"), (5, "invalid frozen-point range")] {
            let result = Snapshot::new(
                full,
                Range::new(start, start + 1).unwrap(),
                full.try_exclude_writers(),
            );
            assert!(result.err().unwrap().to_string().contains(message));
        }
    }

    #[tokio::test]
    async fn save_rejects_inconsistent_slot_mapping_and_graph() {
        type FullProvider = Provider<Full<f32>, u32>;
        let corruptions: &[fn(&FullProvider)] = &[
            |provider| provider.mapping.occupied_entry(10).unwrap().delete(),
            |provider| provider.mapping.insert(30, 3).unwrap(),
            |provider| provider.mapping.insert(30, 0).unwrap(),
            |provider| {
                provider.mapping.occupied_entry(10).unwrap().delete();
                provider.mapping.insert(30, 0).unwrap();
            },
            |provider| {
                let accessor = provider
                    .representation
                    .prune_accessor(provider.local_counters())
                    .unwrap();
                accessor
                    .neighbors
                    .set(0, &[provider.representation.id_limit().value()])
                    .unwrap();
            },
        ];
        for corrupt in corruptions {
            let provider = sample_provider(4).await;
            corrupt(&provider);
            let dir = tempfile::tempdir().unwrap();
            let metadata = dir.path().join("metadata.json");
            assert!(save::save_to_disk(&provider, dir.path(), &metadata).is_err());
            assert!(!metadata.exists());
            assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
            assert!(
                provider
                    .representation
                    .prune_accessor(provider.local_counters())
                    .is_ok()
            );
        }
    }

    #[tokio::test]
    async fn save_rejects_unconsolidated_deleted_neighbors() {
        for source in [0, 2] {
            let provider = sample_provider(2).await;
            if source == 2 {
                provider
                    .representation
                    .prune_accessor(provider.local_counters())
                    .unwrap()
                    .neighbors
                    .set(0, &[2])
                    .unwrap();
            }
            provider.delete(&Context, &10).await.unwrap();
            let dir = tempfile::tempdir().unwrap();
            let metadata = dir.path().join("metadata.json");
            let error = save::save_to_disk(&provider, dir.path(), &metadata).unwrap_err();
            assert!(error.to_string().contains("consolidate"));
            assert!(!metadata.exists());
            assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);

            let accessor = provider
                .representation
                .prune_accessor(provider.local_counters())
                .unwrap();
            let mut neighbors = AdjacencyList::new();
            for (id, expected) in [(source, &[1][..]), (1, &[0, 2][..])] {
                accessor.neighbors.get(id, &mut neighbors).unwrap();
                assert_eq!(&neighbors[..], expected);
            }
            drop(accessor);

            let index = make_index(provider);
            for id in [0, 2] {
                index
                    .consolidate_vector(&Strategy, &Context, id)
                    .await
                    .unwrap();
            }
            save::save_to_disk(index.provider(), dir.path(), &metadata).unwrap();
            let restored = load::load_from_disk(&metadata, dir.path()).unwrap();
            let restored = make_index(restored);
            let mut results = Vec::<Neighbor<u32>>::new();
            restored
                .search(
                    Knn::new(1, None).unwrap(),
                    &Strategy,
                    &Context,
                    &[3.0f32, 4.0],
                    &mut results,
                )
                .await
                .unwrap();
            assert_eq!(results.len(), 1);
            assert_eq!(results[0].as_tuple(), (20, 0.0));
        }
    }

    #[tokio::test]
    async fn save_omits_all_deleted_live_nodes_and_their_edges() {
        let provider = sample_provider(2).await;
        let context = crate::provider::Context;
        for external in [10, 20] {
            provider.delete(&context, &external).await.unwrap();
        }
        let index = make_index(provider);
        index
            .consolidate_vector(&Strategy, &context, 0)
            .await
            .unwrap();
        let restored = round_trip(index.provider());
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

    #[tokio::test]
    async fn restored_provider_supports_insert_and_delete() {
        let mut store = store::Config::new();
        store.epoch_guard_slots(std::num::NonZeroUsize::new(1).unwrap());
        let memory = save::save_to_memory(&sample_provider(2).await).unwrap();
        let provider: Provider<Full<f32>> = load::load_from_memory_with(
            &memory,
            ProviderLoader::new(Loader::new().capacity(Capacity::new(3)).store(store)),
        )
        .unwrap();
        let context = crate::provider::Context;
        provider
            .set_element(&context, &30, &[5.0f32, 6.0][..])
            .await
            .unwrap();
        assert_eq!(provider.mapping.to_internal(&30), Some(3));
        assert_eq!(&*provider.representation.get(3).unwrap(), &[5.0, 6.0]);
        provider.delete(&context, &10).await.unwrap();
        assert_eq!(provider.mapping.to_internal(&10), None);
        assert_eq!(provider.representation.is_readable(1), Some(false));
        assert_eq!(provider.mapping.to_internal(&20), Some(2));
    }

    #[tokio::test]
    async fn restored_provider_inserts_after_occupied_prefix() {
        for (live_count, frozen_count) in [(0u32, 0u32), (20, 0), (24, 1), (0, 21)] {
            let saved_count = live_count + frozen_count;
            let source = provider_from_rows(
                &vec![[0.0]; saved_count as usize],
                frozen_count as usize,
                live_count as usize,
                Metric::L2,
            )
            .await;
            let memory = save::save_to_memory(&source).unwrap();
            let provider: Provider<Full<f32>> = load::load_from_memory_with(
                &memory,
                ProviderLoader::new(Loader::new().capacity(Capacity::new(live_count as usize + 3))),
            )
            .unwrap();
            assert_eq!(
                provider.representation.id_limit(),
                IdLimit::new(saved_count + 3)
            );
            assert_eq!(provider.mapping.len(), live_count as usize);
            for id in 0..frozen_count {
                assert!(provider.mapping.to_external(id).is_none());
                assert!(provider.representation.retire(id).is_err());
            }
            for offset in 0..3 {
                let external = offset + 1;
                let internal = saved_count + offset;
                let vector = [external as f32 + 1.0];
                provider
                    .set_element(&Context, &external, &vector[..])
                    .await
                    .unwrap();
                assert_eq!(provider.mapping.to_internal(&external), Some(internal));
                assert_eq!(&*provider.representation.get(internal).unwrap(), &vector);
            }
            for id in 0..saved_count {
                assert_eq!(&*provider.representation.get(id).unwrap(), &[0.0]);
            }
        }
    }

    #[tokio::test]
    async fn rejects_invalid_runtime_capacity() {
        let memory = save::save_to_memory(&sample_provider(2).await).unwrap();
        for capacity in [1, usize::MAX, u32::MAX as usize] {
            let err = load::load_from_memory_with(
                &memory,
                ProviderLoader::<_, u32>::new(
                    Loader::<f32>::new().capacity(Capacity::new(capacity)),
                ),
            )
            .unwrap_err();
            assert!(!err.is_recoverable());
        }
    }

    #[test]
    fn rejects_corrupt_metadata_and_artifacts() {
        let corruptions: &[fn(&mut Fixture)] = &[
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

    #[tokio::test]
    async fn preserves_metric_and_vector_bits() {
        let bits = [0x80000000u32, 0x7fc01234, 0x7f800000, 0xff800000, 1, 0];
        let vectors = bits.map(f32::from_bits);
        for metric in [
            Metric::L2,
            Metric::InnerProduct,
            Metric::Cosine,
            Metric::CosineNormalized,
        ] {
            let provider =
                round_trip(&provider_from_rows(vectors.as_chunks::<2>().0, 1, 2, metric).await);
            assert_eq!(provider.representation.metric(), metric);
            let restored: Vec<_> = (0..3)
                .flat_map(|id| provider.representation.get(id).unwrap().into_vec())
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
    #[ignore = "requires DISKANN_LOAD_MANIFEST pointing to a saved provider"]
    fn benchmark_load_saved_provider() {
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
            let provider: Provider<Full<f32>, u32> = load::load_from_disk(metadata, dir).unwrap();
            let elapsed = started.elapsed();
            std::hint::black_box(&provider);
            println!("load {}: {:.3}s", run, elapsed.as_secs_f64());
            times.push(elapsed);
        }
        times.sort_unstable();
        println!("median: {:.3}s", times[times.len() / 2].as_secs_f64());
    }
}
