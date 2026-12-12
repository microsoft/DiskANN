# Benchmarking Infrastructure

The goal of the benchmarking infrastructure is to make performance testing and development
easier by providing a "one click" runner for benchmarks with machine readable output.

## Usage

To get started, run
```sh
cargo run --release --package diskann-benchmark -- skeleton
```
which will print to `stdout` the following JSON schema:
```json
{
  "search_directories": [
    "directory/a",
    "directory/b"
  ],
  "jobs": []
}
```
This is a skeleton of the input used to run benchmarks.

* `search_directories`: A list of directories that can be searched for input files.
* `output_directory`: A *single* output directory where index files may be saved to, and where the benchmark tool will look for any loaded indices that aren't specified by absolute paths.
* `jobs`: A list of benchmark-compatible inputs. Benchmarking will run each job sequentially,
  and write the outputs to a file.

`jobs` should contain objects that look like the following:
```json
{
  "type": "inmem2-fp-static",
  "content": {
    "build": {
      "alpha": 1.2000000476837158,
      "insert": "single",
      "l_build": 100,
      "max_degree": 32,
      "num_threads": 8,
      "pruned_degree": 28
    },
    "data": {
      "data": "path/to/data",
      "data_type": "float32",
      "distance": "squared_l2"
    },
    "search": {
      "groundtruth": "path/to/groundtruth",
      "num_threads": [
        8
      ],
      "queries": "path/to/queries",
      "reps": 5,
      "runs": [
        {
          "recall_k": 10,
          "search_l": [
            10,
            20,
            30,
            40,
            50,
            60,
            70,
            80,
            90,
            100
          ],
          "search_n": 10
        }
      ],
      "search-type": "topk"
    },
    "source": {
      "alpha": 1.2000000476837158,
      "backedge_ratio": 1.0,
      "data": "path/to/data",
      "data_type": "float32",
      "distance": "squared_l2",
      "index-source": "Build",
      "l_build": 50,
      "max_degree": 32,
      "multi_insert": {
        "batch_parallelism": 32,
        "batch_size": 128,
        "intra_batch_candidates": "none"
      },
      "num_threads": 1,
      "save_path": null,
      "start_point_strategy": "medoid"
    }
  }
}
```

### Finding Inputs

Registered inputs are queried using
```sh
cargo run --release --package diskann-benchmark -- inputs --all
```
which will list something like
```
Available input kinds are listed below:
    disk-index
    exhaustive-minmax-quantization
    exhaustive-product-quantization
    exhaustive-spherical-quantization
    flat-search
    metadata-index-build
    multi-vector-op
    graph-index-build-bftree-full-precision (requires the feature "bftree")
    graph-index-build-bftree-spherical-quantization (requires the feature "bftree")
    graph-index-stream-bftree-full-precision (requires the feature "bftree")
    graph-index-stream-bftree-spherical-quantization (requires the feature "bftree")
    inmem2-fp-bigann-stream (requires the feature "inmem2")
    inmem2-fp-static (requires the feature "inmem2")
    inmem2-pq-static (requires the feature "inmem2")
    inmem2-scq-static (requires the feature "inmem2")
    inmem2-sphq-static (requires the feature "inmem2")
```
To obtain the JSON schema for an input, add its name to the query like
```sh
cargo run --release --package diskann-benchmark --features inmem2 -- inputs inmem2-fp-static
```
which will generate the above schema.

The above can be placed in the `jobs` array of the skeleton file.
Any number of inputs can be used.

> **_NOTE:_**: The contents of each JSON file may (and in some cases, must) be modified.
  In particular, files paths such as `"data"`, `"queries"`, and `"groundtruth"` must be
  edited and point to valid `.bin` files or the correct type. These paths can be kept as
  relative paths, benchmarking will look for relative paths among the `search_directories`
  in the input skeleton.

### Finding Benchmarks

Registered benchmarks are queries using the following.
```sh
cargo run --release --package diskann-benchmark -- benchmarks --all
```
Example output is shown below:
```
Registered Benchmarks:
    flat-index:
        tag "flat-search"
        Data Type: float32
    flat-index:
        tag "flat-search"
        Data Type: float16
    flat-index:
        tag "flat-search"
        Data Type: uint8
    flat-index:
        tag "flat-search"
        Data Type: int8
    metadata-index-build:
        tag "metadata-index-build"
    disk-index (requires the feature "disk-index"):
        tag "disk-index"
        Disk index build and search
    graph-bftree (requires the feature "bftree"):
        tag "graph-index-build-bftree-full-precision"
        BFTree powered graph index build and search
    ...
```
The keyword after "tag" corresponds to the type of input that the benchmark accepts.

### Running Benchmarks

Benchmarks are run with
```sh
cargo run --release --package diskann-benchmark --features inmem2 -- \
    run \
    --input-file ./diskann-benchmark/example/inmem2.json \
    --output-file output.json
```

A benchmark run happens in several phases.
First, the input file is parsed and simple data invariants are checked such as matching with
valid input types, verifying the numeric range of some integers, and more. After successful
deserialization, more pre-flight checks are conducted. This consists of:

1. Checking that all input files referenced exist on the file system as files.
    Input file paths that aren't absolute paths will also be searched for among the list of
    search directories in order. If any file cannot be resolved, an error will be printed
    and the process aborted.

2. Any additional data invariants that cannot be checked at deserialization time will also
   be checked.

3. Matching inputs to benchmarks happens next.
   To help with compile times, we only compile a subset of the supported data types and
   compression schemes offered by DiskANN. This means that each registered benchmark may
   only accept a subset of values for an input. Backend validation makes sure that each input
   can be matched with a benchmark and if a match cannot be found, we attempt to provide a
   list of close matches.

Once all checks have succeeded, we begin running benchmarks. Benchmarks are executed
sequentially and store their results in an arbitrary JSON format. As each benchmark completes,
all results gathered so far will be saved to the specified output file. Note that
long-running benchmarks can also opt-in to incrementally saving results while the benchmark
is running. This incremental saving allows benchmarks to be interrupted without data loss.

In addition to the machine-readable JSON output files, a (hopefully) helpful summary of the
results will be printed to `stdout`.

### Streaming Runs
Running the benchmark on a streaming workload is similar to other registered benchmarks,
relying on the file formats and streaming runbooks of `big-ann-benchmarks`

First, set up the runbook and ground truth for the desired workload. Refer to the `README` in
`big-ann-benchmarks/neurips23` and the runbooks in `big-ann-benchmarks/neurips23/streaming`.

Benchmarks are run with
```sh
cargo run --release --package diskann-benchmark --features inmem2 -- \
    run \
    --input-file ./diskann-benchmark/example/inmem2-stream.json \
    --output-file dynamic-output.json
```
Note in the example json that the benchmark is registered under `inmem2-fp-bigann-stream`.

A streaming run happens in several phases.
First, the input file is parsed and data is checked for its validity. The check consists of
1. All input files referenced can be found in the file system.
2. The ground truth files required by the search stages in the runbook exist in `groundtruth`,
which will be searched under `search_directories`. For each search stage x (1-indexed),
the gt directory should contain exactly one `step{x}.gt{k}`.

The input file will then be matched to the proper dispatcher, similar to the static case of the
benchmark. At the end of the benchmark run, structured results will be saved to `output-file`
and a summary of the statistics will be pretty-printed to `stdout`.

## Adding New Benchmarks

The benchmarking infrastructure works in two phases: first a raw JSON file is parsed into a
collection of registered `diskann_benchmark_runner::Input`s. Then, each input is matched
with a `diskann_benchmark_runner::Benchmark`. A `diskann_benchmark_runner::Registry` contains
the collection of all registered inputs and benchmarks.

New benchmarks must implement the `diskann_benchmark_runner::Benchmark` trait, which has its
input as an associated type. Registering a benchmark via `Registry::register` will
automatically register the associated input.

At run time, the front end will discover benchmarks in the input JSON file and use the tag
string in the `type` field to select the correct input deserializer. Benchmarks will
be matched to inputs using `Benchmark::try_match`, with the best candidate being selected
to be run.

### Example

#### Defining a new Input Type

Here, we will walk through adding a very simple "compute-groundtruth" set of benchmarks.
First, define an input type in `src/inputs`.
This may look something like the following.
```rust
use diskann_benchmark_runner::{utils::datatype::DataType, files::InputFile};
use serde::{Deserialize, Serialize};

// We derive from `Serialize` and `Deserialize` to be JSON compatible.
#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct ComputeGroundTruth {
    // The data type of the dataset, such as `f32`, `f16`, etc.
    pub(crate) data_type: DataType,
    // The location of the input dataset.
    //
    // The type `InputFile` is used to opt-in to file path checking and resolution.
    pub(crate) data: InputFile,
    pub(crate) queries: InputFile,
    pub(crate) num_nearest_neighbors: usize,
}
```
We need to implement `diskann_benchmark_runner::Input` for the type. This trait associates
a tag name used for deserialization and benchmark matching, a `Raw` type for JSON
serialization/deserialization, a `from_raw` constructor that performs post-deserialization
validation (e.g., resolving file paths via the `Checker`), and an `example` that supplies
sample JSON layouts for the CLI.

In the context of the `ComputeGroundTruth` type, we use `from_raw` to check that the input
files are valid.

```rust
impl diskann_benchmark_runner::Input for ComputeGroundTruth {
    // The raw form is just `Self` since the struct is directly deserializable.
    type Raw = Self;

    // This gets associated with the JSON representation returned by `example` and at run
    // time, inputs tagged with this value will be given to `from_raw`.
    fn tag() -> &'static str {
        "compute-groundtruth"
    }

    // Construct from the raw deserialized form, performing file path resolution.
    fn from_raw(
        mut raw: Self::Raw,
        checker: &mut diskann_benchmark_runner::Checker,
    ) -> anyhow::Result<Self> {
        raw.data.resolve(checker)?;
        raw.queries.resolve(checker)?;
        Ok(raw)
    }

    // Serialize `self` to JSON.
    fn serialize(&self) -> anyhow::Result<serde_json::Value> {
        Ok(serde_json::to_value(self)?)
    }

    // Return an example input to help users create an input file.
    fn example() -> Self {
        Self {
            data_type: DataType::Float32,
            data: InputFile::new("path/to/data"),
            queries: InputFile::new("path/to/queries"),
            num_nearest_neighbors: 100,
        }
    }
}
```

#### Benchmark Registration

With the new input type ready, we register a benchmark that uses it with the
`diskann_benchmark_runner::Registry`. Input registration happens automatically as a
side-effect. Registration can fail if a different input type with the same `tag` was already
registered; duplicate registrations of the same tag and type are allowed.

When a benchmark is registered, the input will be available using
```sh
cargo run --release --package diskann-benchmark -- inputs
```
and
```sh
cargo run --release --package diskann-benchmark -- inputs compute-groundtruth
```
will display an example JSON input for our type.

To implement benchmarks, we register them with the `diskann_benchmark_runner::Registry`.
The simplest thing we can do is something like this:
```rust
use diskann_benchmark_runner::{
    benchmark::{MatchContext, Score},
    Benchmark, Checkpoint, Output,
};

// Benchmarks can be stateful.
struct RunGroundTruth;

impl Benchmark for RunGroundTruth {
    // The input that will be registered along with the benchmark.
    type Input = ComputeGroundTruth;

    // Real benchmarks should have output that will be saved. For this example, there
    // is no meaningful output.
    type Output = ();

    // Always match the input.
    fn try_match(&self, _input: &Self::Input, context: &MatchContext) -> Score {
        context.success(0)
    }

    // Describe the benchmark for CLI display and debugging.
    fn description(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "compute groundtruth")
    }

    // Run the benchmark (for this example, nothing happens).
    fn run(
        &self,
        _input: &Self::Input,
        _checkpoint: Checkpoint<'_>,
        _output: &mut dyn Output,
    ) -> anyhow::Result<Self::Output> {
        Ok(())
    }
}

fn register(registry: &mut diskann_benchmark_runner::Registry) -> anyhow::Result<()> {
    // Register the benchmark and its associated input.
    Ok(registry.register("compute-groundtruth", RunGroundTruth)?)
}
```

What is happening here is that the implementation of `Benchmark::try_match` checks if the
benchmark matches the runtime parameters in the associated input. For the case of the example,
this always succeeds. If the `try_match` is successful, then the benchmarking infrastructure
will call `Benchmark::run`. This mechanism allows multiple backend benchmarks to exist and
pull input from the deserialized inputs present in the current run. If multiple benchmarks
match an input, then the benchmark with the lowest successful `Score` will be selected.

The argument `checkpoint: diskann_benchmark_runner::Checkpoint<'_>` allows long-running
benchmarks to periodically save incremental results to file by calling the `.checkpoint`
method. This function creates a new snapshot every time it is invoked, so benchmarks do not
need to worry about redundant data.

The argument `output: &mut dyn diskann_benchmark_runner::Output` is a dynamic type where
all output should be written to. Additionally, it provides a
[`ProgressDrawTarget`](https://docs.rs/indicatif/latest/indicatif/struct.ProgressDrawTarget.html)
for use with [indicatif](https://docs.rs/indicatif/latest/indicatif/index.html) progress bars.
This supports output redirection for integration tests and piping to files.

With the benchmark registered, that is all that is needed.

#### Matching with `try_match`

The functionality offered by `Benchmark::try_match` is much more powerful than what was
described in the simple example. In particular, careful implementation will allow your
benchmarks to be more easily discoverable from the command-line and can also assist in
debugging by providing "near misses".

**Fine Grained Matching**

The method `Benchmark::try_match` returns a `Score` representing success or failure.
Use `context.success(0)` to create a successful score, `Score::penalize` to make a
successful match less preferred, and `Score::fail` to reject an input with a diagnostic
reason. Among successful matches, the registry selects the benchmark with the lowest score.

When the registry cannot find any matching method for an input, it begins a process of
finding the "nearest misses" by inspecting and ranking failed scores. Lower failure scores
indicate closer matches. Provide meaningful reasons to `Score::fail` to explain why an input
is close, but not quite right.

**Benchmark Description and Failure Description**

The trait `Benchmark` has another method:
```rust
fn description(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result;
```
This describes the benchmark and the inputs it supports. Input-specific failure reasons
belong in `try_match`, passed to `Score::fail`. The matching context avoids formatting these
reasons when diagnostics are not needed.

Refer to implementations within the benchmarking framework for what some of this may look like.

