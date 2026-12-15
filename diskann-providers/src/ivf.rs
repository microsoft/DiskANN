//! Read-only, graph-routed IVF for immutable, range-readable snapshots.
//!
//! Enable `diskann-providers/ivf`. Publish the two [`Artifacts`] blobs together.
//! Query servers need only the routing blob and a [`PostingListProvider`] bound to
//! the matching posting blob. Reads use squared L2; probing all lists is exhaustive.
//! Consolidation is an offline operation: load the full posting snapshot, apply the
//! changes and export a new pair. Existing readers can keep using the old pair.
//!
//! ```no_run
//! use diskann::{ANNResult, ivf::{Config, provider::Provider, search}, utils::ONE};
//! use diskann_providers::ivf::{Artifacts, GraphIvf, ReadOptions};
//! use diskann_quantization::Parallelism;
//!
//! async fn example(config: &Config, vectors: &[Vec<f32>], query: &[f32]) -> ANNResult<()> {
//!     let mode = Parallelism::Sequential;
//!     let built = Provider::from_vectors(config, vectors, mode).await?;
//!     let saved = Artifacts::export(&built).await?;
//!
//!     // Replace the in-memory byte source with a version-pinned range reader in production.
//!     let options = ReadOptions { cache_bytes: 64 * 1024 * 1024, ..Default::default() };
//!     let index = GraphIvf::open(&saved.routing, saved.postings.clone(), options)?;
//!     let mut hits = Vec::new();
//!     search(index.accessor(query), ONE, ONE, &mut hits).await?;
//!
//!     // Replace point 0 in a nonempty snapshot; all other IDs stay unchanged.
//!     let previous = Provider::import_ivf(&saved.postings)?;
//!     let next = previous.consolidate(config, &[(0, query)], &[0], mode).await?;
//!     let updated = Artifacts::export(&next).await?;
//!     # drop(updated);
//!     Ok(())
//! }
//! ```

use std::{
    collections::VecDeque,
    num::NonZeroUsize,
    ops::Range,
    sync::{Arc, Mutex, PoisonError, Weak},
};

use bincode::Options;
use diskann::{
    ANNError, ANNResult,
    graph::{DiskANNIndex, config, search::Knn},
    ivf::{
        provider::Provider,
        traits::{Accumulator, HasIds, ScanStats, SearchAccessor},
    },
    neighbor::Neighbor,
    provider::DefaultContext,
};
use diskann_vector::{
    PureDistanceFunction,
    distance::{Metric, SquaredL2},
};
use futures_util::{StreamExt, stream};
use serde::{Deserialize, Serialize};
use tokio::sync::{Mutex as AsyncMutex, Semaphore};

use crate::model::graph::provider::async_::{
    common::{FullPrecision, NoDeletes, NoStore, SetElementHelper},
    inmem::{
        CreateFullPrecision, DefaultProviderParameters, FullPrecisionProvider, SetStartPoints,
    },
};

type Router = DiskANNIndex<FullPrecisionProvider<f32>>;
const VERSION: u32 = 1;
const SEARCH_LIST: usize = 64;

/// Store both blobs under the same immutable snapshot identity. `postings` is also a
/// complete [`Provider::import_ivf`] snapshot for offline consolidation.
pub struct Artifacts {
    pub routing: Vec<u8>,
    pub postings: Vec<u8>,
}

#[derive(Serialize, Deserialize)]
struct Directory {
    version: u32,
    dim: NonZeroUsize,
    lists: Vec<Location>,
}

#[derive(Serialize, Deserialize)]
struct Location {
    id: u32,
    count: u32,
    range: Range<u64>,
}

#[derive(Serialize, Deserialize)]
struct Routing {
    directory: Directory,
    centroids: Vec<Vec<f32>>,
    graph: Vec<u8>,
}

impl Directory {
    fn router(&self, centroids: &[Vec<f32>]) -> ANNResult<Router> {
        let dim = if centroids.is_empty() {
            1
        } else {
            self.dim.get()
        };
        if self.version != VERSION
            || self.lists.len() != centroids.len()
            || centroids.len() >= u32::MAX as usize
        {
            return Err(ANNError::message("invalid IVF directory"));
        }
        let mut offset = 16;
        for (entry, centroid) in self.lists.iter().zip(centroids) {
            let bytes = (dim as u64 + 1)
                .checked_mul(4)
                .and_then(|width| width.checked_mul(u64::from(entry.count) + 1))
                .and_then(|size| size.checked_add(4));
            if centroid.len() != dim
                || entry.range.start != offset
                || bytes != Some(entry.range.end.saturating_sub(offset))
            {
                return Err(ANNError::message("invalid IVF list location"));
            }
            offset = entry.range.end;
        }
        let config = config::Builder::new(
            32,
            config::MaxDegree::default_slack(),
            SEARCH_LIST,
            Metric::L2.into(),
        )
        .build()?;
        let provider = FullPrecisionProvider::<f32>::new_empty(
            DefaultProviderParameters::simple(
                centroids.len(),
                dim,
                Metric::L2,
                config.max_degree_u32().get(),
            ),
            CreateFullPrecision::new(dim, None),
            NoStore,
            NoDeletes,
        )?;
        let mut start = vec![0.0; dim];
        for centroid in centroids {
            for (value, coordinate) in start.iter_mut().zip(centroid) {
                *value += coordinate / centroids.len() as f32;
            }
        }
        provider.set_start_points(std::iter::once(start.as_slice()))?;
        Ok(DiskANNIndex::new(config, provider, None))
    }
}

impl Artifacts {
    /// Build a Vamana index over the live list centroids in dense graph-node order.
    pub async fn export(source: &Provider) -> ANNResult<Self> {
        let dim = source
            .with_snapshot(|snapshot| NonZeroUsize::new(snapshot.dim()))
            .ok_or_else(|| ANNError::message("zero IVF dimension"))?;
        let mut lists = Vec::new();
        let mut centroids = Vec::new();
        let postings = source.export_ivf_with(|id, list, range| {
            lists.push(Location {
                id,
                count: list.members().len() as u32,
                range: range.start as u64..range.end as u64,
            });
            centroids.push(list.centroid().to_vec());
        })?;
        let directory = Directory {
            version: VERSION,
            dim,
            lists,
        };
        let router = directory.router(&centroids)?;
        for (node, centroid) in centroids.iter().enumerate() {
            router
                .insert(
                    &FullPrecision,
                    &DefaultContext,
                    &(node as u32),
                    centroid.as_slice(),
                )
                .await?;
        }
        let graph = router.provider().export_graph(centroids.len() as u32)?;
        let routing = bincode::options()
            .serialize(&Routing {
                directory,
                centroids,
                graph,
            })
            .map_err(|error| ANNError::message(error.to_string()))?;
        Ok(Self { routing, postings })
    }
}

struct Resident {
    directory: Directory,
    router: Router,
}

impl Resident {
    fn open(bytes: &[u8]) -> ANNResult<Self> {
        let Routing {
            directory,
            centroids,
            graph,
        } = bincode::options()
            .with_limit(bytes.len() as u64)
            .deserialize(bytes)
            .map_err(|error| ANNError::message(error.to_string()))?;
        let router = directory.router(&centroids)?;
        for (node, centroid) in centroids.iter().enumerate() {
            router
                .provider()
                .base_vectors
                .set_element(&(node as u32), centroid)?;
        }
        router
            .provider()
            .import_graph(graph, centroids.len() as u32)?;
        Ok(Self { directory, router })
    }

    async fn route(&self, query: &[f32], nprobe: NonZeroUsize) -> ANNResult<(Vec<usize>, usize)> {
        if query.len() != self.directory.dim.get() {
            return Err(ANNError::message("IVF query dimension mismatch"));
        }
        let count = self.directory.lists.len();
        if nprobe.get() >= count {
            return Ok(((0..count).collect(), 0));
        }
        let mut output: Vec<Neighbor<u32>> = Vec::new();
        let params = Knn::new_default(SEARCH_LIST.max(nprobe.get()))?;
        let stats = self
            .router
            .search(params, &FullPrecision, &DefaultContext, query, &mut output)
            .await?;
        let mut nodes: Vec<_> = output
            .iter()
            .map(|item| *item.id() as usize)
            .filter(|&node| node < count)
            .take(nprobe.get())
            .collect();
        nodes.sort_unstable();
        Ok((nodes, stats.cmps as usize))
    }
}

/// Reads from one immutable `Artifacts::postings` blob. Ranges are relative to the
/// blob and end-exclusive. An HTTP adapter adds the blob offset and requests through
/// `end - 1`. Pin the same object version as the routing metadata for every read.
pub trait PostingListProvider: Send + Sync {
    fn read_range(&self, range: Range<u64>) -> impl Future<Output = ANNResult<Vec<u8>>> + Send;
}

impl PostingListProvider for Vec<u8> {
    async fn read_range(&self, range: Range<u64>) -> ANNResult<Vec<u8>> {
        if range.end > self.len() as u64 || range.start > range.end {
            return Err(ANNError::message("invalid posting range"));
        }
        Ok(self[range.start as usize..range.end as usize].to_vec())
    }
}

/// Read limits for a single immutable snapshot.
#[derive(Clone, Copy, Debug)]
pub struct ReadOptions {
    /// Budget for retained posting data, excluding in-flight requests. Zero disables retention.
    pub cache_bytes: usize,
    pub max_concurrent_reads: NonZeroUsize,
    /// Combine adjacent misses up to this many bytes. A single list is never split.
    pub max_coalesced_bytes: usize,
}

impl Default for ReadOptions {
    fn default() -> Self {
        Self {
            cache_bytes: 0,
            max_concurrent_reads: NonZeroUsize::new(8).unwrap_or(NonZeroUsize::MIN),
            max_coalesced_bytes: 4 * 1024 * 1024,
        }
    }
}

struct Posting {
    ids: Vec<u32>,
    vectors: Vec<f32>,
}

impl Posting {
    fn decode(entry: &Location, dim: usize, bytes: &[u8]) -> ANNResult<Self> {
        let (words, remainder) = bytes.as_chunks::<4>();
        if !remainder.is_empty()
            || bytes.len() as u64 != entry.range.end - entry.range.start
            || u32::from_le_bytes(words[0]) != entry.id
            || u32::from_le_bytes(words[1]) != entry.count
        {
            return Err(ANNError::message(
                "posting record does not match IVF directory",
            ));
        }
        let mut ids = Vec::with_capacity(entry.count as usize);
        let mut vectors = Vec::with_capacity(entry.count as usize * dim);
        for row in words[2 + dim..].chunks_exact(dim + 1) {
            ids.push(u32::from_le_bytes(row[0]));
            vectors.extend(row[1..].iter().copied().map(f32::from_le_bytes));
        }
        Ok(Self { ids, vectors })
    }

    fn bytes(&self) -> usize {
        (self.ids.len() + self.vectors.len()) * 4
    }
}

#[derive(Default)]
struct Cache {
    retained: VecDeque<Arc<Posting>>,
    bytes: usize,
}

impl Cache {
    fn retain(&mut self, posting: &Arc<Posting>, budget: usize) {
        let size = posting.bytes();
        if size == 0 || size > budget {
            return;
        }
        while self.bytes > budget - size {
            if let Some(old) = self.retained.pop_front() {
                self.bytes -= old.bytes();
            }
        }
        self.bytes += size;
        self.retained.push_back(Arc::clone(posting));
    }
}

/// Read-only Vamana routing with a per-snapshot FIFO posting cache. Opening reads
/// only the routing artifact; the first query loads its selected lists on demand.
pub struct GraphIvf<P> {
    resident: Resident,
    source: P,
    options: ReadOptions,
    slots: Vec<AsyncMutex<Weak<Posting>>>,
    cache: Mutex<Cache>,
    permits: Semaphore,
}

impl<P: PostingListProvider> GraphIvf<P> {
    pub fn open(routing: &[u8], source: P, options: ReadOptions) -> ANNResult<Self> {
        let resident = Resident::open(routing)?;
        if options.max_concurrent_reads.get() > Semaphore::MAX_PERMITS {
            return Err(ANNError::message("too many concurrent reads"));
        }
        let slots = resident
            .directory
            .lists
            .iter()
            .map(|_| AsyncMutex::default())
            .collect();
        Ok(Self {
            resident,
            source,
            options,
            slots,
            cache: Mutex::default(),
            permits: Semaphore::new(options.max_concurrent_reads.get()),
        })
    }

    /// Pass the returned accessor to [`diskann::ivf::search`].
    pub fn accessor<'a>(&'a self, query: &'a [f32]) -> Search<'a, P> {
        Search { index: self, query }
    }

    async fn load(&self, group: Range<usize>) -> ANNResult<Vec<Arc<Posting>>> {
        let directory = &self.resident.directory;
        let mut loaded = Vec::with_capacity(group.len());
        let mut next = group.start;
        while next < group.end {
            let first = self.slots[next].lock().await;
            if let Some(hit) = first.upgrade() {
                loaded.push(hit);
                next += 1;
                continue;
            }
            let start = next;
            let mut guards = vec![first];
            next += 1;
            while next < group.end {
                let Ok(slot) = self.slots[next].try_lock() else {
                    break;
                };
                if slot.strong_count() != 0 {
                    break;
                }
                guards.push(slot);
                next += 1;
            }
            let entries = &directory.lists[start..next];
            let range = entries[0].range.start..directory.lists[next - 1].range.end;
            let permit = self
                .permits
                .acquire()
                .await
                .map_err(|_| ANNError::message("IVF reader closed"))?;
            let bytes = self.source.read_range(range.clone()).await?;
            drop(permit);
            if bytes.len() as u64 != range.end - range.start {
                return Err(ANNError::message("incorrect IVF range response length"));
            }
            for (entry, mut slot) in entries.iter().zip(guards) {
                let begin = (entry.range.start - range.start) as usize;
                let end = (entry.range.end - range.start) as usize;
                let posting = Arc::new(Posting::decode(
                    entry,
                    directory.dim.get(),
                    &bytes[begin..end],
                )?);
                *slot = Arc::downgrade(&posting);
                self.cache
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .retain(&posting, self.options.cache_bytes);
                loaded.push(posting);
            }
        }
        Ok(loaded)
    }
}

pub struct Search<'a, P> {
    index: &'a GraphIvf<P>,
    query: &'a [f32],
}

impl<P> HasIds for Search<'_, P> {
    type Id = u32;
    type ListId = u32;
}

impl<P: PostingListProvider> SearchAccessor for Search<'_, P> {
    async fn scan<A: Accumulator<u32>>(
        &self,
        nprobe: NonZeroUsize,
        results: &mut A,
    ) -> ANNResult<ScanStats> {
        let index = self.index;
        let (nodes, centroid_cmps) = index.resident.route(self.query, nprobe).await?;
        let mut stats = ScanStats {
            centroid_cmps,
            cmps: centroid_cmps,
            lists_scanned: nodes.len(),
        };
        let entries = &index.resident.directory.lists;
        let mut groups: Vec<Range<usize>> = Vec::new();
        for node in nodes {
            if let Some(group) = groups.last_mut()
                && group.end == node
                && entries[node].range.end - entries[group.start].range.start
                    <= index.options.max_coalesced_bytes as u64
            {
                group.end += 1;
            } else {
                groups.push(node..node + 1);
            }
        }
        let mut reads = stream::iter(groups)
            .map(|group| index.load(group))
            .buffered(index.options.max_concurrent_reads.get());
        while let Some(group) = reads.next().await {
            for posting in group? {
                for (&id, vector) in posting
                    .ids
                    .iter()
                    .zip(posting.vectors.chunks_exact(self.query.len()))
                {
                    results.push(id, SquaredL2::evaluate(self.query, vector));
                }
                stats.cmps += posting.ids.len();
            }
        }
        Ok(stats)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use diskann::{
        ivf::{Config, ReassignCount, search},
        utils::ONE,
    };
    use diskann_quantization::Parallelism;

    struct Reader {
        bytes: Vec<u8>,
        reads: Mutex<Vec<Range<u64>>>,
    }

    impl PostingListProvider for Reader {
        async fn read_range(&self, range: Range<u64>) -> ANNResult<Vec<u8>> {
            self.reads.lock().unwrap().push(range.clone());
            tokio::task::yield_now().await;
            self.bytes.read_range(range).await
        }
    }

    #[tokio::test]
    async fn range_search_fetches_only_misses() {
        let source =
            Provider::from_lists(ONE, (0..5).map(|id| (vec![id as f32], [vec![id as f32]])))
                .unwrap();
        let blobs = Artifacts::export(&source).await.unwrap();
        let reader = Reader {
            bytes: blobs.postings,
            reads: Mutex::default(),
        };
        let index = GraphIvf::open(
            &blobs.routing,
            reader,
            ReadOptions {
                cache_bytes: 40,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(index.source.reads.lock().unwrap().is_empty());
        let query = || async {
            let mut output = Vec::new();
            let stats = search(index.accessor(&[3.1]), ONE, ONE, &mut output)
                .await
                .unwrap();
            assert_eq!(stats.lists_scanned, 1);
            assert_eq!(*output[0].id(), 3);
        };
        tokio::join!(query(), query());
        query().await;
        {
            let reads = index.source.reads.lock().unwrap();
            assert_eq!(reads.len(), 1);
            assert_eq!(reads[0], 76..96);
        }
        let mut output = Vec::new();
        search(
            index.accessor(&[1.1]),
            ONE,
            NonZeroUsize::new(5).unwrap(),
            &mut output,
        )
        .await
        .unwrap();
        assert_eq!(*output[0].id(), 1);
        assert_eq!(
            *index.source.reads.lock().unwrap(),
            [76..96, 16..76, 96..116]
        );
    }

    #[tokio::test]
    async fn consolidated_artifacts_preserve_internal_ids() {
        let two = NonZeroUsize::new(2).unwrap();
        let config = Config::new(two, two, two, ReassignCount::None, two).unwrap();
        let mode = Parallelism::Sequential;
        let source = Provider::from_vectors(
            &config,
            &[[0.0, 0.0], [1.0, 0.0], [10.0, 5.0], [11.0, 5.0]],
            mode,
        )
        .await
        .unwrap();
        let original = Artifacts::export(&source).await.unwrap();
        let loaded = Provider::import_ivf(&original.postings).unwrap();
        let updated = loaded
            .consolidate(&config, &[(77, &[10.1, 5.0])], &[2], mode)
            .await
            .unwrap();
        let saved = Artifacts::export(&updated).await.unwrap();
        let index = GraphIvf::open(&saved.routing, saved.postings, ReadOptions::default()).unwrap();
        let mut nearest = Vec::new();
        search(index.accessor(&[10.0, 5.0]), ONE, ONE, &mut nearest)
            .await
            .unwrap();
        assert_eq!(*nearest[0].id(), 77);
        let mut found = Vec::new();
        let all = NonZeroUsize::new(10).unwrap();
        search(index.accessor(&[10.0, 5.0]), all, all, &mut found)
            .await
            .unwrap();
        assert_eq!(
            found.iter().map(|item| *item.id()).collect::<Vec<_>>(),
            [77, 3, 1, 0]
        );

        let empty = updated
            .consolidate(&config, &[], &[0, 1, 3, 77], mode)
            .await
            .unwrap();
        let saved = Artifacts::export(&empty).await.unwrap();
        let index = GraphIvf::open(&saved.routing, saved.postings, ReadOptions::default()).unwrap();
        let stats = search(index.accessor(&[0.0, 0.0]), ONE, ONE, &mut found)
            .await
            .unwrap();
        assert_eq!(stats.lists_scanned, 0);
        assert_eq!(stats.result_count, 0);
    }

    #[tokio::test]
    async fn eviction_and_invalid_reads() {
        let source =
            Provider::from_lists(ONE, [(vec![0.0], [vec![0.0]]), (vec![2.0], [vec![2.0]])])
                .unwrap();
        let blobs = Artifacts::export(&source).await.unwrap();
        let reader = Reader {
            bytes: blobs.postings,
            reads: Mutex::default(),
        };
        let mut index = GraphIvf::open(
            &blobs.routing,
            reader,
            ReadOptions {
                cache_bytes: 8,
                ..Default::default()
            },
        )
        .unwrap();
        let mut found = Vec::new();
        for value in [0.0, 2.0, 0.0] {
            search(index.accessor(&[value]), ONE, ONE, &mut found)
                .await
                .unwrap();
        }
        assert_eq!(
            *index.source.reads.lock().unwrap(),
            [16..36, 36..56, 16..36]
        );
        assert_eq!(index.cache.lock().unwrap().bytes, 8);
        index.source.bytes[36] = 42;
        assert!(
            search(index.accessor(&[2.0]), ONE, ONE, &mut found)
                .await
                .is_err()
        );
        index.source.bytes.truncate(40);
        assert!(
            search(index.accessor(&[2.0]), ONE, ONE, &mut found)
                .await
                .is_err()
        );
        assert!(
            search(index.accessor(&[]), ONE, ONE, &mut found)
                .await
                .is_err()
        );
        assert_eq!(found.len(), 3);
        assert!(Resident::open(&blobs.routing[..blobs.routing.len() - 1]).is_err());
    }

    #[tokio::test]
    async fn routing_round_trip() {
        let source =
            Provider::from_lists(ONE, (0..5).map(|id| (vec![id as f32], [vec![id as f32]])))
                .unwrap();
        let blobs = Artifacts::export(&source).await.unwrap();
        assert_eq!(source.export_ivf().unwrap(), blobs.postings);
        let resident = Resident::open(&blobs.routing).unwrap();
        let (selected, comparisons) = resident.route(&[3.1], ONE).await.unwrap();
        assert_eq!(selected, [3]);
        assert!(comparisons > 0);
    }
}
