/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! End-to-end tests: build a synthetic clustered corpus, query it, and check
//! recall against brute-force ground truth for both supported metrics.

use diskann_graphivf::{
    AssignMethod, BalancedEmeansParams, BuildParams, CentroidInit, CentroidRouting, CentroidSearch,
    EmptyClusterPolicy, GraphIvfIndex, GraphParams, Half, Metric, SearchParams, VectorRepr,
};
use diskann_utils::views::Matrix;
use rand::{rngs::StdRng, Rng, SeedableRng};

const DIM: usize = 16;
const NUM_CLUSTERS_DATA: usize = 32;
const POINTS_PER_CLUSTER: usize = 64;
const NUM_POINTS: usize = NUM_CLUSTERS_DATA * POINTS_PER_CLUSTER;

/// Generate `NUM_POINTS` vectors grouped into `NUM_CLUSTERS_DATA` Gaussian-ish
/// blobs so that nearest-neighbor structure is non-trivial but learnable.
fn make_corpus(rng: &mut StdRng) -> Vec<f32> {
    let mut centers = vec![0.0f32; NUM_CLUSTERS_DATA * DIM];
    for c in centers.iter_mut() {
        *c = rng.random_range(-10.0..10.0);
    }
    let mut data = vec![0.0f32; NUM_POINTS * DIM];
    for p in 0..NUM_POINTS {
        let cluster = p / POINTS_PER_CLUSTER;
        for d in 0..DIM {
            let jitter: f32 = rng.random_range(-1.0..1.0);
            data[p * DIM + d] = centers[cluster * DIM + d] + jitter;
        }
    }
    data
}

fn normalize(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        let inv = 1.0 / norm;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

/// Brute-force top-`k` ids by squared-L2 over `data`, normalizing rows first
/// when `cosine` is set (matching the index's internal scoring).
fn brute_force(data: &[f32], query: &[f32], k: usize, cosine: bool) -> Vec<u32> {
    let mut q = query.to_vec();
    if cosine {
        normalize(&mut q);
    }
    let mut scored: Vec<(u32, f32)> = data
        .chunks_exact(DIM)
        .enumerate()
        .map(|(i, row)| {
            let mut r = row.to_vec();
            if cosine {
                normalize(&mut r);
            }
            let dist: f32 = q.iter().zip(r.iter()).map(|(a, b)| (a - b) * (a - b)).sum();
            (i as u32, dist)
        })
        .collect();
    scored.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));
    scored.truncate(k);
    scored.into_iter().map(|(id, _)| id).collect()
}

fn recall(got: &[(u32, f32)], expected: &[u32]) -> f32 {
    let hits = got.iter().filter(|(id, _)| expected.contains(id)).count();
    hits as f32 / expected.len() as f32
}

fn build_params(metric: Metric) -> BuildParams {
    BuildParams {
        num_clusters: 48,
        metric,
        sample_size: NUM_POINTS,
        kmeans_iters: 15,
        routing: CentroidRouting::Graph {
            graph: GraphParams {
                degree: 24,
                slack: 1.3,
                l_build: 64,
                alpha: 1.2,
            },
            assign_l: 48,
        },
        num_threads: 2,
        seed: 42,
        assign_method: AssignMethod::Exact,
        empty_clusters: EmptyClusterPolicy::PreserveOld,
        normalize_centroids: false,
        closure: None,
        list_storage: diskann_graphivf::ListStorage::SingleFile,
    }
}

#[test]
fn balanced_emeans_build_reload_and_search() {
    let mut rng = StdRng::seed_from_u64(7);
    let data = make_corpus(&mut rng);
    let matrix = Matrix::try_from(data.clone().into_boxed_slice(), NUM_POINTS, DIM).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let mut params = build_params(Metric::L2);
    params.kmeans_iters = 0;
    for (tag, cfg) in [
        (
            "exact",
            BalancedEmeansParams {
                epochs: 5,
                batch_size: Some(256),
                ..Default::default()
            },
        ),
        (
            "ivf",
            BalancedEmeansParams {
                epochs: 5,
                batch_size: Some(256),
                ivf_clusters: Some(8),
                ivf_probe: Some(4),
                ..Default::default()
            },
        ),
    ] {
        let prefix = dir.path().join(tag);
        let (index, profile) = GraphIvfIndex::<f32>::build_seeded_profiled(
            matrix.as_view(),
            CentroidInit::BalancedEmeans(cfg),
            &params,
            &prefix,
        )
        .unwrap();
        assert_eq!(index.total_entries(), NUM_POINTS as u64);
        assert_eq!(index.num_clusters(), params.num_clusters);
        assert!(!profile.kmeans.is_zero());
        drop(index);
        let index = GraphIvfIndex::<f32>::load(&prefix, 2, CentroidSearch::Exact).unwrap();
        let mut searcher = index.searcher().unwrap();
        let query = matrix.row(0);
        let found = searcher
            .search(query, 10, &SearchParams::new(params.num_clusters))
            .unwrap();
        assert_eq!(recall(&found, &brute_force(&data, query, 10, false)), 1.0);
    }
    params.kmeans_iters = 1;
    assert!(GraphIvfIndex::<f32>::build_seeded_profiled(
        matrix.as_view(),
        CentroidInit::BalancedEmeans(BalancedEmeansParams::default()),
        &params,
        &dir.path().join("invalid"),
    )
    .is_err());
}

/// Encode an `f32` query into the stored element type `T`.
fn encode<T: VectorRepr>(q: &[f32]) -> Vec<T> {
    q.iter()
        .map(|&v| T::from_f32(v).expect("query value representable in T"))
        .collect()
}

/// Build, search across a batch of corpus queries, and assert mean recall.
/// Generic over the stored inverted-list element type `T` (e.g. `f32` or f16).
fn run_metric<T: VectorRepr>(metric: Metric, min_mean_recall: f32) {
    let cosine = matches!(metric, Metric::Cosine);
    let mut rng = StdRng::seed_from_u64(7);
    let data = make_corpus(&mut rng);

    let matrix =
        Matrix::try_from(data.clone().into_boxed_slice(), NUM_POINTS, DIM).expect("matrix shape");

    let dir = tempfile::tempdir().expect("tempdir");
    let prefix = dir.path().join("idx");

    let index =
        GraphIvfIndex::<T>::build(matrix.as_view(), &build_params(metric), &prefix).expect("build");
    assert_eq!(index.dim(), DIM);
    assert_eq!(index.num_clusters(), 48);

    let mut searcher = index.searcher().expect("searcher");
    let params = SearchParams::new(12);

    let k = 10;
    let mut total = 0.0f32;
    let num_queries = 40;
    for qi in 0..num_queries {
        // Use existing corpus points as queries (perturbed slightly).
        let base = (qi * (NUM_POINTS / num_queries)) % NUM_POINTS;
        let mut query: Vec<f32> = data[base * DIM..(base + 1) * DIM].to_vec();
        for x in query.iter_mut() {
            *x += rng.random_range(-0.2..0.2);
        }

        // The searcher takes a `T` query and does not normalize for cosine, so
        // normalize here before encoding (the corpus was normalized at build).
        let mut qn = query.clone();
        if cosine {
            normalize(&mut qn);
        }
        let q_t = encode::<T>(&qn);

        let got = searcher.search(&q_t, k, &params).expect("search");
        assert!(got.len() <= k);
        // Results must be sorted ascending by distance.
        for w in got.windows(2) {
            assert!(w[0].1 <= w[1].1);
        }

        let expected = brute_force(&data, &query, k, cosine);
        total += recall(&got, &expected);
    }

    let mean = total / num_queries as f32;
    assert!(
        mean >= min_mean_recall,
        "mean recall@{k} for {metric:?} was {mean:.3}, expected >= {min_mean_recall}"
    );
}

#[test]
fn recall_l2() {
    run_metric::<f32>(Metric::L2, 0.85);
}

#[test]
fn recall_cosine() {
    run_metric::<f32>(Metric::Cosine, 0.80);
}

#[test]
fn recall_l2_f16() {
    // f16 lists trade a little precision for half the on-disk vector size; recall
    // should stay close to the f32 baseline on this well-separated data.
    run_metric::<Half>(Metric::L2, 0.85);
}

#[test]
fn recall_cosine_f16() {
    run_metric::<Half>(Metric::Cosine, 0.80);
}

#[test]
fn load_round_trip() {
    let mut rng = StdRng::seed_from_u64(11);
    let data = make_corpus(&mut rng);
    let matrix =
        Matrix::try_from(data.clone().into_boxed_slice(), NUM_POINTS, DIM).expect("matrix shape");

    let dir = tempfile::tempdir().expect("tempdir");
    let prefix = dir.path().join("idx");

    // Build and search.
    let built = GraphIvfIndex::<f32>::build(matrix.as_view(), &build_params(Metric::L2), &prefix)
        .expect("build");
    let params = SearchParams::new(12);
    let query: Vec<f32> = data[0..DIM].to_vec();
    let from_built = {
        let mut s = built.searcher().expect("searcher");
        s.search(&query, 10, &params).expect("search")
    };
    drop(built);

    // Reload from disk and search again.
    let loaded = GraphIvfIndex::<f32>::load(&prefix, 2, CentroidSearch::Graph).expect("load");
    assert_eq!(loaded.dim(), DIM);
    assert_eq!(loaded.num_clusters(), 48);
    let from_loaded = {
        let mut s = loaded.searcher().expect("searcher");
        s.search(&query, 10, &params).expect("search")
    };

    // The reloaded index should return identical results.
    assert_eq!(from_built, from_loaded);
}

/// The on-disk name of the persisted centroid graph. Spelled out rather than
/// imported so the test pins the format's public surface.
const GRAPH_FILE: &str = "idx.graphivf_graph";

/// A graph-routed build must persist its centroid graph; an exact-routed build
/// has none to persist and must say so rather than leaving a stale file behind.
#[test]
fn build_persists_the_centroid_graph_only_when_there_is_one() {
    let mut rng = StdRng::seed_from_u64(41);
    let data = make_corpus(&mut rng);
    let matrix = Matrix::try_from(data.into_boxed_slice(), NUM_POINTS, DIM).expect("matrix shape");

    let graph_dir = tempfile::tempdir().expect("tempdir");
    GraphIvfIndex::<f32>::build(
        matrix.as_view(),
        &build_params(Metric::L2),
        &graph_dir.path().join("idx"),
    )
    .expect("build");
    assert!(graph_dir.path().join(GRAPH_FILE).exists());

    let exact_dir = tempfile::tempdir().expect("tempdir");
    let params = BuildParams {
        routing: CentroidRouting::Exact,
        ..build_params(Metric::L2)
    };
    GraphIvfIndex::<f32>::build(matrix.as_view(), &params, &exact_dir.path().join("idx"))
        .expect("build exact");
    assert!(!exact_dir.path().join(GRAPH_FILE).exists());
    // ... and such an index still opens in graph mode, by building a graph over
    // the persisted centroids.
    assert!(
        GraphIvfIndex::<f32>::load(&exact_dir.path().join("idx"), 2, CentroidSearch::Graph).is_ok()
    );
}

/// If the metadata records a persisted graph, a missing graph file is a broken
/// index. Falling back to a rebuild would hide the damage.
#[test]
fn load_rejects_a_missing_persisted_graph() {
    let mut rng = StdRng::seed_from_u64(43);
    let data = make_corpus(&mut rng);
    let matrix = Matrix::try_from(data.into_boxed_slice(), NUM_POINTS, DIM).expect("matrix shape");

    let dir = tempfile::tempdir().expect("tempdir");
    let prefix = dir.path().join("idx");
    GraphIvfIndex::<f32>::build(matrix.as_view(), &build_params(Metric::L2), &prefix)
        .expect("build");

    std::fs::remove_file(dir.path().join(GRAPH_FILE)).expect("remove graph");
    assert!(GraphIvfIndex::<f32>::load(&prefix, 2, CentroidSearch::Graph).is_err());
    // Exact routing never consults the graph, so it is unaffected.
    assert!(GraphIvfIndex::<f32>::load(&prefix, 2, CentroidSearch::Exact).is_ok());
}

/// The persisted graph is the index's graph regardless of what distance the
/// index searches by: an inner-product index replays the same saved edges and
/// navigates them by inner product, rather than rebuilding a different graph.
#[test]
fn inner_product_load_reuses_the_persisted_graph() {
    let mut rng = StdRng::seed_from_u64(47);
    let data = make_corpus(&mut rng);
    let matrix = Matrix::try_from(data.into_boxed_slice(), NUM_POINTS, DIM).expect("matrix shape");

    let dir = tempfile::tempdir().expect("tempdir");
    let prefix = dir.path().join("idx");
    GraphIvfIndex::<f32>::build(
        matrix.as_view(),
        &build_params(Metric::InnerProduct),
        &prefix,
    )
    .expect("build");

    assert!(GraphIvfIndex::<f32>::load(&prefix, 2, CentroidSearch::Graph).is_ok());
    // Removing the graph breaks the load, which is only possible if it was
    // being read rather than rebuilt around.
    std::fs::remove_file(dir.path().join(GRAPH_FILE)).expect("remove graph");
    assert!(GraphIvfIndex::<f32>::load(&prefix, 2, CentroidSearch::Graph).is_err());
}

#[test]
fn load_rejects_format_mismatch() {
    let mut rng = StdRng::seed_from_u64(13);
    let data = make_corpus(&mut rng);
    let matrix = Matrix::try_from(data.into_boxed_slice(), NUM_POINTS, DIM).expect("matrix shape");

    let dir = tempfile::tempdir().expect("tempdir");
    let prefix = dir.path().join("idx");

    // Written as f32 ...
    GraphIvfIndex::<f32>::build(matrix.as_view(), &build_params(Metric::L2), &prefix)
        .expect("build");
    // ... cannot be loaded as f16.
    assert!(GraphIvfIndex::<Half>::load(&prefix, 2, CentroidSearch::Graph).is_err());
    // ... but loads fine as f32.
    assert!(GraphIvfIndex::<f32>::load(&prefix, 2, CentroidSearch::Graph).is_ok());
}

#[test]
fn exact_centroid_search_agrees_with_a_full_graph_probe() {
    let mut rng = StdRng::seed_from_u64(11);
    let data = make_corpus(&mut rng);
    let matrix =
        Matrix::try_from(data.clone().into_boxed_slice(), NUM_POINTS, DIM).expect("matrix shape");

    let dir = tempfile::tempdir().expect("tempdir");
    let prefix = dir.path().join("idx");

    // Assignment during build routes through the exact scan too.
    let params = BuildParams {
        routing: CentroidRouting::Exact,
        ..build_params(Metric::L2)
    };
    let built =
        GraphIvfIndex::<f32>::build(matrix.as_view(), &params, &prefix).expect("build exact");
    assert_eq!(built.num_clusters(), 48);
    drop(built);

    // Probing every cluster makes graph selection exact by definition, so the
    // two modes must agree result-for-result on the same files.
    let search = SearchParams::new(48);
    let query: Vec<f32> = data[0..DIM].to_vec();
    let with_exact = {
        let index = GraphIvfIndex::<f32>::load(&prefix, 2, CentroidSearch::Exact).expect("load");
        let mut s = index.searcher().expect("searcher");
        s.search(&query, 10, &search).expect("search")
    };
    let with_graph = {
        let index = GraphIvfIndex::<f32>::load(&prefix, 2, CentroidSearch::Graph).expect("load");
        let mut s = index.searcher().expect("searcher");
        s.search(&query, 10, &search).expect("search")
    };
    assert_eq!(with_exact, with_graph);
}

#[test]
fn rejects_bad_params() {
    let mut rng = StdRng::seed_from_u64(3);
    let data = make_corpus(&mut rng);
    let matrix = Matrix::try_from(data.into_boxed_slice(), NUM_POINTS, DIM).expect("matrix shape");

    let dir = tempfile::tempdir().expect("tempdir");
    let prefix = dir.path().join("idx");

    // num_clusters greater than the corpus size is rejected.
    let mut bad = build_params(Metric::L2);
    bad.num_clusters = NUM_POINTS + 1;
    assert!(GraphIvfIndex::<f32>::build(matrix.as_view(), &bad, &prefix).is_err());

    // A valid build, then a search with nlist greater than the cluster count.
    let index = GraphIvfIndex::<f32>::build(matrix.as_view(), &build_params(Metric::L2), &prefix)
        .expect("build");
    let mut searcher = index.searcher().expect("searcher");
    let bad_search = SearchParams::new(index.num_clusters() + 1);
    assert!(searcher.search(&data_query(), 10, &bad_search).is_err());

    // An oversampling factor below 1.0 cannot return nlist clusters.
    let bad_alpha = SearchParams {
        nlist: 4,
        centroid_search_alpha: 0.5,
        coalesce_gap_bytes: 0,
    };
    assert!(searcher.search(&data_query(), 10, &bad_alpha).is_err());
}

#[test]
fn per_cluster_and_merged_blobs_with_coalescing_match_single_file_results() {
    use diskann_graphivf::{repack_index, ListStorage, DEFAULT_COALESCE_GAP_BYTES};

    let mut rng = StdRng::seed_from_u64(42);
    let data = make_corpus(&mut rng);
    let matrix =
        Matrix::try_from(data.clone().into_boxed_slice(), NUM_POINTS, DIM).expect("matrix shape");

    let dir = tempfile::tempdir().expect("tempdir");
    let p_single = dir.path().join("idx_single");
    let p_per = dir.path().join("idx_per");
    let p_merged = dir.path().join("idx_merged");

    let params = build_params(Metric::L2);
    let single =
        GraphIvfIndex::<f32>::build(matrix.as_view(), &params, &p_single).expect("build single");
    drop(single);

    repack_index(&p_single, &p_per, ListStorage::PerCluster).expect("repack per_cluster");
    // Use a 64 KiB cap so the 48 clusters span multiple merged blob files while
    // keeping several clusters per blob to exercise intra-blob coalescing.
    repack_index(
        &p_single,
        &p_merged,
        ListStorage::MergedBlobs {
            max_blob_bytes: 64 * 1024,
        },
    )
    .expect("repack merged");

    let idx_single = GraphIvfIndex::<f32>::load(&p_single, 2, CentroidSearch::Exact).expect("load");
    let idx_per = GraphIvfIndex::<f32>::load(&p_per, 2, CentroidSearch::Exact).expect("load per");
    let idx_merged =
        GraphIvfIndex::<f32>::load(&p_merged, 2, CentroidSearch::Exact).expect("load merged");

    assert_eq!(idx_single.num_blobs(), 1);
    assert!(idx_per.num_blobs() >= 20);
    assert!(idx_merged.num_blobs() >= 2 && idx_merged.num_blobs() < idx_per.num_blobs());

    let mut s_single = idx_single.searcher().expect("searcher single");
    let mut s_per = idx_per.searcher().expect("searcher per");
    let mut s_merged = idx_merged.searcher().expect("searcher merged");

    let sp_plain = SearchParams {
        nlist: 24,
        centroid_search_alpha: 4.0,
        coalesce_gap_bytes: 0,
    };
    let sp_coalesced = SearchParams {
        nlist: 24,
        centroid_search_alpha: 4.0,
        coalesce_gap_bytes: DEFAULT_COALESCE_GAP_BYTES,
    };

    for q in 0..5 {
        let query = &data[q * DIM..(q + 1) * DIM];
        let (res_single, _) = s_single.search_profiled(query, 20, &sp_plain).expect("s");
        let (res_per, prof_per) = s_per.search_profiled(query, 20, &sp_coalesced).expect("p");
        let (res_m_plain, prof_m_plain) =
            s_merged.search_profiled(query, 20, &sp_plain).expect("mp");
        let (res_m_coal, prof_m_coal) = s_merged
            .search_profiled(query, 20, &sp_coalesced)
            .expect("mc");

        assert_eq!(res_per, res_single);
        assert_eq!(res_m_plain, res_single);
        assert_eq!(res_m_coal, res_single);

        // Per-cluster never coalesces across files.
        assert_eq!(prof_per.io_count, prof_per.lists_read);
        assert_eq!(prof_per.gap_bytes, 0);
        // Merged blobs with 64 KiB coalescing must reduce IO count vs non-coalesced.
        assert!(prof_m_coal.io_count < prof_m_plain.io_count);
        assert_eq!(prof_m_coal.useful_bytes, prof_m_plain.useful_bytes);
        assert_eq!(
            prof_m_coal.candidates_scored,
            prof_m_plain.candidates_scored
        );
    }
}

fn data_query() -> Vec<f32> {
    vec![0.0f32; DIM]
}
