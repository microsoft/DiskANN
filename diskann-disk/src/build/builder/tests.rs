/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Disk index builder tests.
#[cfg(test)]
mod disk_index_build_tests {
    use std::io::{Read, Write};

    use crate::{
        data_model::AdHoc,
        test_utils::{GraphDataF32VectorUnitData, GraphDataMinMaxVectorUnitData},
    };
    use diskann::{ANNResult, utils::VectorRepr};
    use diskann_providers::storage::{
        StorageReadProvider, StorageWriteProvider, VirtualStorageProvider, get_compressed_pq_file,
        get_pq_pivot_file,
    };
    use diskann_utils::{
        io::{Metadata, read_bin, write_bin},
        views::rowmajor::{self, Matrix},
    };
    use diskann_vector::distance::Metric;
    use rstest::rstest;
    use vfs::OverlayFS;

    use crate::{
        QuantizationType, SphericalBits,
        build::builder::core::disk_index_builder_tests::{
            IndexBuildFixture, TestParams, new_vfs, verify_search_result_with_ground_truth,
        },
    };

    #[derive(PartialEq)]
    enum BuildType {
        AsyncFP,
        AsyncSQ1Bit,
        AsyncSpherical1Bit,
        AsyncPQ,
    }

    #[rstest]
    pub fn test_disk_index_builder(
        #[values(false, true)] use_sharded_build: bool,
        #[values(
            BuildType::AsyncFP,
            BuildType::AsyncSQ1Bit,
            BuildType::AsyncSpherical1Bit,
            BuildType::AsyncPQ
        )]
        build_type: BuildType,
    ) {
        let index_path_prefix = "/disk_index_build/test_disk_index_build".to_string();

        run_disk_index_builder_test(index_path_prefix, use_sharded_build, build_type);
    }

    #[rstest]
    #[case::empty_dataset(true, 10, "Cannot generate compressed data for an empty dataset")]
    #[case::zero_batch(
        false,
        0,
        "Data compression chunk vector count must be greater than zero"
    )]
    fn invalid_compression_input_preserves_search_pq_outputs(
        #[case] empty_dataset: bool,
        #[case] batch_size: usize,
        #[case] expected_error: &str,
    ) {
        let storage = new_vfs();
        let mut params = TestParams {
            index_path_prefix: "/invalid_compression_input".into(),
            data_compression_chunk_vector_count: Some(batch_size),
            ..TestParams::default()
        };
        if empty_dataset {
            params.data_path = "/empty_compression_input.bin".into();
            Metadata::new(0, params.dim)
                .unwrap()
                .write(&mut storage.create_for_write(&params.data_path).unwrap())
                .unwrap();
        }

        let outputs = [
            (
                get_pq_pivot_file(&params.index_path_prefix),
                b"existing search PQ pivots".as_slice(),
            ),
            (
                get_compressed_pq_file(&params.index_path_prefix),
                b"existing compressed vectors".as_slice(),
            ),
        ];
        for (path, bytes) in &outputs {
            storage
                .create_for_write(path)
                .unwrap()
                .write_all(bytes)
                .unwrap();
        }
        // FP isolates disk-search PQ validation from graph-quantizer training.
        let fixture = IndexBuildFixture::new(storage, params).unwrap();
        let error = fixture.build::<GraphDataF32VectorUnitData>().unwrap_err();
        assert!(error.to_string().contains(expected_error), "{error}");

        for (path, expected_bytes) in outputs {
            let mut actual_bytes = Vec::new();
            fixture
                .storage_provider
                .open_reader(&path)
                .unwrap()
                .read_to_end(&mut actual_bytes)
                .unwrap();
            assert_eq!(actual_bytes, expected_bytes);
        }
    }

    #[rstest]
    fn test_spherical_disk_index_builder_with_metric(
        #[values(Metric::InnerProduct, Metric::Cosine)] metric: Metric,
    ) {
        let index_path_prefix = format!(
            "/disk_index_build/test_spherical_disk_index_build_{:?}_async_SPHERICAL_1",
            metric
        );
        let params = TestParams {
            l_build: 64,
            max_degree: 16,
            index_path_prefix,
            data_compression_chunk_vector_count: Some(10),
            build_quantization_type: QuantizationType::Spherical(SphericalBits::One),
            metric,
            ..TestParams::default()
        };
        let fixture = IndexBuildFixture::new(new_vfs(), params).unwrap();

        fixture.build::<GraphDataF32VectorUnitData>().unwrap();

        verify_search_result_with_ground_truth::<GraphDataF32VectorUnitData>(
            &fixture.params,
            8,
            130,
            &fixture.storage_provider,
        )
        .unwrap();
    }

    // Helper function to run the tests with consistent behavior
    fn run_disk_index_builder_test(
        index_path_prefix: String,
        use_sharded_build: bool,
        build_type: BuildType,
    ) {
        match build_type {
            BuildType::AsyncFP => {
                run_test(
                    index_path_prefix,
                    QuantizationType::FP,
                    use_sharded_build,
                    10, // top_k
                    32, // search_l
                );
            }
            BuildType::AsyncSQ1Bit => {
                run_test(
                    index_path_prefix,
                    QuantizationType::SQ {
                        nbits: 1,
                        standard_deviation: None,
                    },
                    use_sharded_build,
                    8,   // top_k
                    130, // search_l
                );
            }
            BuildType::AsyncSpherical1Bit => {
                run_test(
                    index_path_prefix,
                    QuantizationType::Spherical(SphericalBits::One),
                    use_sharded_build,
                    8,   // top_k
                    130, // search_l
                );
            }
            BuildType::AsyncPQ => {
                run_test(
                    index_path_prefix,
                    QuantizationType::PQ { num_chunks: 32 },
                    use_sharded_build,
                    10,  // top_k
                    100, // search_l
                );
            }
        }
    }

    fn run_test(
        index_path_prefix: String,
        build_quantization_type: QuantizationType,
        use_sharded_build: bool,
        top_k: usize,
        search_l: u32,
    ) {
        // Use the same parameters from [test_sift_build_and_search] in diskann_index
        let l_build = 64;
        let max_degree = 16;

        let index_path_prefix = format!(
            "{}_sharded{}_async_{}",
            index_path_prefix, use_sharded_build, build_quantization_type
        );
        let params = TestParams {
            l_build,
            max_degree,
            index_path_prefix: index_path_prefix.clone(),
            index_build_ram_gb: get_index_build_ram_gb(use_sharded_build),
            data_compression_chunk_vector_count: Some(10),
            build_quantization_type,
            ..TestParams::default()
        };

        let fixture = IndexBuildFixture::new(new_vfs(), params).unwrap();

        fixture.build::<GraphDataF32VectorUnitData>().unwrap();

        fixture.compare_pq_compressed_files();
        verify_search_result_with_ground_truth::<GraphDataF32VectorUnitData>(
            &fixture.params,
            top_k,
            search_l,
            &fixture.storage_provider,
        )
        .unwrap();
    }

    #[test]
    fn test_disk_index_builder_fp_scalar_types() {
        fn check<T: VectorRepr + bytemuck::Pod>(
            base: rowmajor::Ref<'_, f32>,
            convert: impl Fn(f32) -> T,
        ) {
            let storage = new_vfs();
            let data: Vec<T> = base.as_slice().iter().copied().map(convert).collect();
            let matrix = rowmajor::Ref::try_from_data(&data, base.nrows(), base.ncols()).unwrap();
            let data_path = "/fp_scalar.bin".to_string();
            write_bin(matrix, &mut storage.create_for_write(&data_path).unwrap()).unwrap();

            let params = TestParams {
                l_build: 64,
                max_degree: 16,
                data_path,
                ..TestParams::default()
            };
            let fixture = IndexBuildFixture::new(storage, params).unwrap();
            fixture.build::<AdHoc<T>>().unwrap();
            verify_search_result_with_ground_truth::<AdHoc<T>>(
                &fixture.params,
                10,
                32,
                &fixture.storage_provider,
            )
            .unwrap();
        }

        let base = read_bin::<f32>(
            &mut new_vfs()
                .open_reader(&TestParams::default().data_path)
                .unwrap(),
        )
        .unwrap();
        check(base.as_view(), half::f16::from_f32);
        // Keep values > 127 for u8 and < 0 for i8 so swapping FullU8/FullI8 breaks search.
        check(base.as_view(), |v| v.round().clamp(0.0, 255.0) as u8);
        check(base.as_view(), |v| {
            (v - 128.0).round().clamp(-128.0, 127.0) as i8
        });
    }

    //////////////////////////////
    // MinMax Integration Tests //
    //////////////////////////////

    #[rstest]
    pub fn test_disk_minmax_index_builder(#[values(false, true)] use_sharded_build: bool) {
        const DATA_FILE: &str = "/sift/siftsmall_learn_256pts_minmax.fbin";
        let index_path_prefix = "/disk_index_build/test_minmax_disk_index_build".to_string();
        let params = TestParams {
            dim: 148,
            full_dim: 128,
            data_path: DATA_FILE.to_string(),
            ..TestParams::default()
        };
        run_minmax_test(
            index_path_prefix,
            params,
            use_sharded_build,
            10,
            32,
            |fixture| fixture.build::<GraphDataMinMaxVectorUnitData>(),
        );
    }

    #[test]
    fn test_disk_minmax_rejects_full_precision_graph() {
        let params = TestParams {
            dim: 148,
            full_dim: 128,
            data_path: "/sift/siftsmall_learn_256pts_minmax.fbin".to_string(),
            index_path_prefix: "/disk_index_build/test_minmax_fp_rejected".to_string(),
            build_quantization_type: QuantizationType::FP,
            ..TestParams::default()
        };
        let fixture = IndexBuildFixture::new(new_vfs(), params).unwrap();
        let err = fixture
            .build::<GraphDataMinMaxVectorUnitData>()
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("full-precision Vamana builds only support"),
            "{err}"
        );
    }

    // With 256 points, `p_samp = 0.05` gives 13 leaders, so the fanout-10
    // level applies and the leaves overlap. With fewer leaders the leaves are
    // disjoint, and the two clusters of this sample stay disconnected.
    #[cfg(feature = "pipnn")]
    #[test]
    fn test_disk_minmax_pipnn_index_builder() {
        let params = TestParams {
            dim: 148,
            full_dim: 128,
            data_path: "/sift/siftsmall_learn_256pts_minmax.fbin".to_string(),
            ..TestParams::default()
        };
        run_minmax_test(
            "/disk_index_build/test_minmax_pipnn_disk_index_build".to_string(),
            params,
            false,
            10,
            32,
            |fixture| {
                use crate::build::{
                    builder::build::DiskIndexBuilder,
                    configuration::{DiskIndexBuildConfig, NumPQChunks},
                };
                use crate::storage::DiskIndexWriter;
                use std::num::NonZeroUsize;

                let params = &fixture.params;
                let storage = fixture.storage_provider.as_ref();
                let graph = diskann::graph::pipnn::Config::builder(
                    NonZeroUsize::new(params.max_degree as usize).unwrap(),
                )
                .c_max(NonZeroUsize::new(64).unwrap())
                .p_samp(0.05)
                .seed(42)
                .build()?;
                let mut config = DiskIndexBuildConfig::new(
                    params.metric,
                    params.num_threads,
                    NumPQChunks::new_with(params.num_pq_chunks, params.full_dim)?,
                    graph,
                )
                .with_seed(100);
                if let Some(count) = params.data_compression_chunk_vector_count {
                    config = config.with_data_compression_chunk_vector_count(count);
                }
                let writer = DiskIndexWriter::new(
                    params.data_path.clone(),
                    params.index_path_prefix.clone(),
                    params.associated_data_path.clone(),
                    params.block_size,
                )?;
                DiskIndexBuilder::<GraphDataMinMaxVectorUnitData, _, _>::new(
                    storage, config, writer,
                )
                .build()
            },
        );
    }

    fn run_minmax_test(
        index_path_prefix: String,
        params: TestParams,
        use_sharded_build: bool,
        top_k: usize,
        search_l: u32,
        build: impl FnOnce(&IndexBuildFixture<VirtualStorageProvider<OverlayFS>>) -> ANNResult<()>,
    ) {
        // Use the same parameters from [test_sift_build_and_search] in diskann_index
        let l_build = 64;
        let max_degree = 16;

        let index_path_prefix =
            format!("{}_minmax_sharded={}", index_path_prefix, use_sharded_build,);
        let params = TestParams {
            l_build,
            max_degree,
            index_path_prefix: index_path_prefix.clone(),
            index_build_ram_gb: get_index_build_ram_gb(use_sharded_build),
            build_quantization_type: QuantizationType::SQ {
                nbits: 1,
                standard_deviation: None,
            },
            ..params
        };

        let fixture = IndexBuildFixture::new(new_vfs(), params).unwrap();

        build(&fixture).unwrap();

        verify_search_result_with_ground_truth::<GraphDataMinMaxVectorUnitData>(
            &fixture.params,
            top_k,
            search_l,
            &fixture.storage_provider,
        )
        .unwrap();
    }

    fn get_index_build_ram_gb(use_sharded_build: bool) -> f64 {
        if use_sharded_build {
            0.0001 // small enough to trigger sharded build.
        } else {
            1.0
        }
    }
}
