/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Integration test runner for [`diskann_inmem`].

mod index;
mod store;
mod support;

use diskann_benchmark_runner::{App, Registry, output};

/// Build a [`Registry`] with all integration benchmarks registered.
fn registry() -> anyhow::Result<Registry> {
    let mut registry = Registry::new();
    store::register(&mut registry)?;
    index::register(&mut registry)?;
    Ok(registry)
}

fn main() -> anyhow::Result<()> {
    let app = App::parse();
    app.run(&registry()?, &mut output::default())
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;

    use diskann_benchmark_runner as dbr;
    use diskann_utils::test_data_root;

    // The directory containing the committed example input files.
    fn example_directory() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("integration")
            .join("jsons")
    }

    // Drive the named example through the full runner flow: load the JSON input file,
    // dispatch through the registry and run the benchmark.
    fn run_example(name: &str) {
        let input_file = example_directory().join(name);
        assert!(input_file.exists(), "missing example file: {input_file:?}");

        dbr::testing::run_example(&registry().unwrap(), &input_file, &test_data_root()).unwrap();
    }

    // Drive the named example through the runner, then run a regression check comparing the
    // freshly produced results against a committed baseline.
    //
    // With `DISKANN_TEST=overwrite`, the fresh results are checked against themselves before
    // replacing the committed baseline.
    fn run_regression_example(input_name: &str, tolerances_name: &str, baseline_name: &str) {
        let input = example_directory().join(input_name);
        let tolerances = example_directory().join(tolerances_name);
        let baseline = example_directory().join(baseline_name);
        assert!(input.exists(), "missing example file: {input:?}");
        assert!(
            tolerances.exists(),
            "missing tolerances file: {tolerances:?}"
        );

        dbr::testing::run_regression(
            &registry().unwrap(),
            &input,
            &tolerances,
            &baseline,
            &test_data_root(),
        )
        .unwrap();
    }

    //-------------//
    // Stress Test //
    //-------------//

    #[test]
    fn store_stress_integration() {
        run_example("store-stress-test.json");
    }

    //----------------//
    // Full Precision //
    //----------------//

    // Full precision is relatively stable across architectures and thus all data types
    // can share a tight tolerance.

    #[test]
    #[cfg(not(miri))]
    fn graph_index_full_f32() {
        run_regression_example(
            "graph/full/integration-f32.json",
            "graph/full/checks.json",
            "graph/full/integration-f32-baseline.json",
        );
    }

    #[test]
    #[cfg(not(miri))]
    fn graph_index_static_f32() {
        run_regression_example(
            "graph/static/f32.json",
            "graph/static/checks.json",
            "graph/static/f32-baseline.json",
        );
    }

    #[test]
    #[cfg(not(any(miri, coverage)))]
    fn graph_index_full_f32_multi() {
        run_regression_example(
            "graph/full/integration-f32-multi-insert.json",
            "graph/full/checks-multi-insert.json",
            "graph/full/integration-f32-multi-insert-baseline.json",
        );
    }

    #[test]
    #[cfg(not(any(miri, coverage)))]
    fn graph_index_full_f16() {
        run_regression_example(
            "graph/full/integration-f16.json",
            "graph/full/checks.json",
            "graph/full/integration-f16-baseline.json",
        );
    }

    #[test]
    #[cfg(not(any(miri, coverage)))]
    fn graph_index_full_u8() {
        run_regression_example(
            "graph/full/integration-u8.json",
            "graph/full/checks.json",
            "graph/full/integration-u8-baseline.json",
        );
    }

    #[test]
    #[cfg(not(any(miri, coverage)))]
    fn graph_index_full_i8() {
        run_regression_example(
            "graph/full/integration-i8.json",
            "graph/full/checks.json",
            "graph/full/integration-i8-baseline.json",
        );
    }

    //------------------------//
    // Spherical Quantization //
    //------------------------//

    // Note: Several low-bit cases exhibit some numerical difference between x86 and aarch64.
    //
    // The largest difference is in the number of expansions performed during search.
    // This is still well below a 1% relative difference, but a looser tolerance is used for
    // these runs.
    //
    // 2-bit Cosine is even worse than these outliers and gets its own check file.

    #[test]
    #[cfg(not(miri))]
    fn graph_spherical_one_bit_l2() {
        run_regression_example(
            "graph/spherical/one-bit-l2.json",
            "graph/spherical/checks-loose.json", // looser
            "graph/spherical/one-bit-l2-baseline.json",
        );
    }

    #[test]
    #[cfg(not(any(miri, coverage)))]
    fn graph_spherical_one_bit_ip() {
        run_regression_example(
            "graph/spherical/one-bit-ip.json",
            "graph/spherical/checks.json",
            "graph/spherical/one-bit-ip-baseline.json",
        );
    }

    #[test]
    #[cfg(not(any(miri, coverage)))]
    fn graph_spherical_one_bit_cosine() {
        run_regression_example(
            "graph/spherical/one-bit-cosine.json",
            "graph/spherical/checks-loose.json", // looser
            "graph/spherical/one-bit-cosine-baseline.json",
        );
    }

    #[test]
    #[cfg(not(any(miri, coverage)))]
    fn graph_spherical_two_bit_l2() {
        run_regression_example(
            "graph/spherical/two-bit-l2.json",
            "graph/spherical/checks-loose.json", // looser
            "graph/spherical/two-bit-l2-baseline.json",
        );
    }

    #[test]
    #[cfg(not(any(miri, coverage)))]
    fn graph_spherical_two_bit_ip() {
        run_regression_example(
            "graph/spherical/two-bit-ip.json",
            "graph/spherical/checks.json",
            "graph/spherical/two-bit-ip-baseline.json",
        );
    }

    #[test]
    #[cfg(not(any(miri, coverage)))]
    fn graph_spherical_two_bit_cosine() {
        // Looser checks: For some reason, 2-bit spherical cosine exhibits the most
        // difference between architectures.
        //
        // This uses a special looser tolerance to accommodate just this case.
        run_regression_example(
            "graph/spherical/two-bit-cosine.json",
            "graph/spherical/checks-two-bit-cosine.json",
            "graph/spherical/two-bit-cosine-baseline.json",
        );
    }

    #[test]
    #[cfg(not(any(miri, coverage)))]
    fn graph_spherical_four_bit_l2() {
        run_regression_example(
            "graph/spherical/four-bit-l2.json",
            "graph/spherical/checks.json",
            "graph/spherical/four-bit-l2-baseline.json",
        );
    }

    #[test]
    #[cfg(not(any(miri, coverage)))]
    fn graph_spherical_four_bit_ip() {
        run_regression_example(
            "graph/spherical/four-bit-ip.json",
            "graph/spherical/checks.json",
            "graph/spherical/four-bit-ip-baseline.json",
        );
    }

    #[test]
    #[cfg(not(any(miri, coverage)))]
    fn graph_spherical_four_bit_cosine() {
        run_regression_example(
            "graph/spherical/four-bit-cosine.json",
            "graph/spherical/checks.json",
            "graph/spherical/four-bit-cosine-baseline.json",
        );
    }

    //----------------------//
    // Product Quantization //
    //----------------------//

    // PQ is stable across architecture and can use a tight tolerance for IP and L2.
    //
    // Cosine requires sufficiently loose tolerance that it gets its own file to keep the
    // tolerance for the other distances tight.

    #[test]
    #[cfg(not(any(miri, coverage)))]
    fn graph_product_l2() {
        run_regression_example(
            "graph/product/l2.json",
            "graph/product/checks.json",
            "graph/product/l2-baseline.json",
        );
    }

    #[test]
    #[cfg(not(any(miri, coverage)))]
    fn graph_product_ip() {
        run_regression_example(
            "graph/product/ip.json",
            "graph/product/checks.json",
            "graph/product/ip-baseline.json",
        );
    }

    #[test]
    #[cfg(not(miri))]
    fn graph_product_cosine() {
        run_regression_example(
            "graph/product/cosine.json",
            "graph/product/checks-cosine.json",
            "graph/product/cosine-baseline.json",
        );
    }

    //---------------------//
    // Scalar Quantization //
    //---------------------//

    // Scalar quantization is fairly stable across architecture and can share a single
    // check file.

    #[test]
    #[cfg(not(miri))]
    fn graph_scalar_one() {
        run_regression_example(
            "graph/scalar/one-bit-l2.json",
            "graph/scalar/checks.json",
            "graph/scalar/one-bit-l2-baseline.json",
        );
    }

    #[test]
    #[cfg(not(any(miri, coverage)))]
    fn graph_scalar_two() {
        run_regression_example(
            "graph/scalar/two-bit-cosine.json",
            "graph/scalar/checks.json",
            "graph/scalar/two-bit-cosine-baseline.json",
        );
    }

    #[test]
    #[cfg(not(any(miri, coverage)))]
    fn graph_scalar_four() {
        run_regression_example(
            "graph/scalar/four-bit-ip.json",
            "graph/scalar/checks.json",
            "graph/scalar/four-bit-ip-baseline.json",
        );
    }

    #[test]
    #[cfg(not(any(miri, coverage)))]
    fn graph_scalar_eight() {
        run_regression_example(
            "graph/scalar/eight-bit-l2.json",
            "graph/scalar/checks.json",
            "graph/scalar/eight-bit-l2-baseline.json",
        );
    }

    #[test]
    #[cfg(not(any(miri, coverage)))]
    fn graph_scalar_eight_multi_insert() {
        run_regression_example(
            "graph/scalar/eight-bit-l2-multi-insert.json",
            "graph/scalar/checks.json",
            "graph/scalar/eight-bit-l2-multi-insert-baseline.json",
        );
    }
}
