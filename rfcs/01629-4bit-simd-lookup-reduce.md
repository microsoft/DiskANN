# RFC: General 4-Bit SIMD Lookup-Reduce for DiskANN Quantizers

| | |
|---|---|
| **Authors** | Wei Wu |
| **Created** | 2026-12-08 |

## 1. Motivation

Faiss [FastScan](https://github.com/facebookresearch/faiss/wiki/Fast-accumulation-of-PQ-and-AQ-codes-(FastScan)) accelerates quantized distance computation by holding a 16-entry `u8` lookup table (LUT) inside each 128-bit SIMD lane and using a byte-shuffle instruction (such as `vpshufb` on x86) to execute 16 parallel 4-bit lookups in a single instruction without random memory gathers.

This RFC proposes a general **4-bit lookup-reduce** direction for DiskANN—preserving the existing `Dense` row-major layout, routing batches of 16 candidates through in-register lookup-reduce while keeping existing single-vector paths unchanged, and targeting `Spherical<1/2>`, `MinMax<1/2>`, and future 4-bit codebook quantizers.

## 2. Current Evaluation & Which Quantizers Benefit

### How DiskANN Evaluates Quantized Distances Today

- **Uniform quantizers (`Spherical`, `MinMax`, `Scalar`):** reconstruct linearly from integer codes (`x[d] ≈ scale * code[d] + offset`, using per-vector or global parameters). For asymmetric queries (currently implemented for `Spherical` and `MinMax`), factoring these parameters outside the inner product reduces scoring to a core integer dot product plus a scalar epilogue (with L2 and cosine recovered from inner product using stored norm or centroid terms):

  ```text
  sum_d(query[d] * x[d]) ≈ scale * sum_d(query[d] * code[d]) + offset * sum_d(query[d])
  ```

  - At **4-bit and 8-bit**, each 4-bit chunk holds at most one dimension, so hardware integer multiply-accumulate (MAC) instructions compute the dot product with minimal unpacking.
  - At **1-bit and 2-bit**, multiple dimensions are packed per byte, so asymmetric queries spend most of their work unpacking sub-byte codes into wider lanes before multiplying and adding.
- **Non-uniform and codebook quantizers (`Product Quantization (PQ)`, or non-uniform 4-bit scalar quantization):** each stored code is a nonlinear index (`codebook[code[d]]`) that cannot multiply the query directly, so evaluation must read values or partial distances from a LUT.

### What 4-Bit Lookup-Reduce Replaces—and Why It Helps

Reading **4 bits per lookup** (`2^4 = 16` possible bit patterns, assuming contiguous dimensions pack into each 4-bit chunk—true for DiskANN's `Dense` 1-bit and 2-bit packing) lets us precompute all 16 partial dot products for each 4-bit chunk of a query into a 16-byte `u8` **query LUT** once per query:

```text
Current (arithmetic SIMD):   packed byte ──► per-dim unpack ──► widen ──► multiply by query ──► accumulate
4-bit lookup-reduce:         packed byte ──► nibble extract ──► vpshufb(query_LUT) ───────────► accumulate
```

Take **2-bit quantization** as a concrete example. Two adjacent dimensions `(d, d+1)` occupy 4 bits (`4 × 4 = 16` code pairs). Once per query, we precompute `code[d] * query[d] + code[d+1] * query[d+1]` for all 16 pairs and quantize the tables to `u8` using a shared scale and per-chunk minimum offset. At search time, `vpshufb` indexes directly with each 4-bit nibble—eliminating per-dimension bit-unpacking, widening, and multiplications (requiring only nibble extraction). After integer reduction across chunks, the inner product recovers cleanly before the per-vector epilogue:

```text
sum_d(query[d] * code[d]) ≈ lut_scale * sum_m(u8_lookup_m) + sum_m(lut_min_m)
```

The same mechanism packs **4 dimensions per lookup** for 1-bit quantization, or maps a **4-bit codebook index** directly to its partial distance. Because per-vector factors stay outside `sum_d(query[d] * code[d])` in both `MinMax` and `Spherical`, every stored vector shares one per-query LUT and applies its own metadata once in the scalar epilogue.

Because each `vpshufb` consumes 4 bits, applicability depends on how much work lives inside those 4 bits:

| DiskANN Quantizer | Work per 4-Bit Chunk | Fits 4-Bit Lookup-Reduce? | Recommended Path |
|---|---|---|---|
| `Spherical` / `MinMax` / `Scalar` (`1-bit`, `2-bit` asymmetric) | 2–4 dims (unpack + multiple MACs) | **Yes (batched)** | 4-bit lookup-reduce |
| `Spherical` / `MinMax` / `Scalar` (`4-bit`, `8-bit`) | `<= 1` dim (linear integer MAC) | **No** | Hardware integer MAC |
| Future non-uniform 4-bit scalar or 4-bit PQ | Nonlinear decode or multi-dim subspace | **Yes** | Global 16-byte decode LUT or per-subspace query LUT |
| 8-bit PQ (`256` centroids) | Exceeds 16-byte SIMD lane | **No** | Out of scope (memory-resident tiled lookup) |

## 3. Batched vs. Single-Vector Evaluation

A natural question is whether `vpshufb` can accelerate a single-vector distance directly. Because one 128-bit `vpshufb` instruction holds only **one** 16-byte LUT, the answer depends on whether all dimensions share that LUT or each 4-bit chunk needs its own:

```text
Global decode LUT (non-uniform scalar): vpshufb( codebook_LUT,  [ v0_dim0   | v0_dim1   | ... | v0_dim15   ] ) -> 16/16 lanes (single-vector)
Per-chunk LUT (1 vector):               vpshufb( query_LUT[0],  [ v0_chunk0 |    --     | ... |     --     ] ) ->  1/16 lanes (15 lanes idle)
Per-chunk LUT (16 vectors):             vpshufb( query_LUT[0],  [ v0_chunk0 | v1_chunk0 | ... | v15_chunk0 ] ) -> 16/16 lanes (batched)
```

- **Works for single-vector evaluation (Global decode LUT):** When all dimensions share one identical 16-byte codebook LUT (such as quantile-based non-uniform 4-bit scalar dequantization before a dot product), a single vector supplies 16 codes from 16 dimensions and fills all 16 lanes of `vpshufb` without batching.
- **Requires batching (Per-chunk query LUT):** For `Spherical<1/2>`, `MinMax<1/2>`, and 4-bit PQ, every 4-bit chunk along a query has a distinct `query_LUT[m]` because `query[d]` varies across dimensions. A single vector cannot fill the remaining 15 lanes with `v0_chunk1..15` (which need `query_LUT[1..15]`), so saturating `vpshufb` requires scoring **16 candidate vectors simultaneously** on the same 4-bit chunk.

## 4. Preserving the `Dense` Layout Across DiskANN Workloads

Scoring 16 candidates together requires their matching 4-bit chunks to sit side by side in a SIMD register. Classic FastScan achieves this by **pre-packing 32 vectors into transposed blocks in storage**. For DiskANN, pre-packed storage introduces substantial trade-offs:

- **Graph traversal** scores dynamically filtered, random unvisited neighbors per hop; maintaining pre-packed neighbor layouts adds storage and update complexity.
- **Flat scans** often walk interleaved record buffers (vectors alongside metadata) filtered per record, where repacking into dense blocks adds copy and lifecycle overhead.

**Layout trade-off:** This design keeps DiskANN's existing **`Dense` layout** as the single persisted format across single-vector and batched paths, transposing 16 `Dense` slices **in registers on the fly** right before `vpshufb` over already-filtered candidate batches:

```text
Existing Dense Layout (unchanged — shared across single-vector & batched)
   ├── Single-vector / tail (< 16) ──► Existing single-vector kernels (popcnt / vpsadbw / f32 / integer MAC)
   └── Batched (>= 16) ──────────────► Per-query u8 LUT + on-the-fly 16-way in-register transpose
                                         ──► 16-entry lane shuffle ──► Quantizer scalar epilogue
```

This avoids index format migration, storage duplication, and changes to graph traversal semantics, while keeping pre-packed block layouts possible later over the same query LUT if a static contiguous-block store justifies them.

## 5. Performance and Accuracy Trade-offs

### 5.1 Time

```text
Net gain = lookup savings (vs. per-dim unpack + MAC) − per-query LUT build − per-batch in-register transpose
```

- **`Gain > Cost`:** Enough candidates per query to amortize the `O(D)` query LUT build (for dimension `D`), high 16-way batch coverage (higher-degree graphs or scans), and a cache-resident LUT (`4D` bytes for 1-bit, `8D` bytes for 2-bit—within `32 KB` L1D up to `D=2048`).
- **`Cost >= Gain`:** Very few candidates per query, small per-step batch sizes where most evaluations fall into `< 16` tails, or ultra-high dimensions where the LUT spills out of L1D—where callers can remain on existing single-vector kernels.

### 5.2 Accuracy

**4-bit lookup-reduce** computes each 4-bit chunk's partial dot product from the `f32` query before quantizing table entries to `u8` with a shared scale. Compared with DiskANN's existing query paths:

- **vs. `FullPrecision` (`f32` query, in both `Spherical` and `MinMax`):** 4-bit lookup-reduce adds one `u8` quantization step on per-chunk partial sums; ranking quality is expected to stay close to `FullPrecision`, with possible minor shifts on tight rank margins.
- **vs. `Spherical`'s low-bit queries (`FourBitTransposed` for 1-bit; `SameAsData` / `ScalarQuantized` 2-bit for 2-bit):** 4-bit lookup-reduce is expected to achieve higher fidelity by representing per-chunk partial sums in 8 bits, avoiding coarse 2-bit or 4-bit query quantization (`Spherical`'s orthogonal rotation, such as `PaddingHadamard`, also keeps query channel ranges balanced).
- **vs. `MinMax`'s 8-bit queries (`MinMax8 × MinMax1/2`):** 4-bit lookup-reduce operates in the same `u8` dynamic-range tier while avoiding per-coordinate query truncation by summing multiple dimensions in `f32` before quantizing. On unrotated embeddings, both 4-bit lookup-reduce and `MinMax8` queries are sensitive to extreme query outliers; orthogonal rotation (such as `PaddingHadamard`) mitigates this.
