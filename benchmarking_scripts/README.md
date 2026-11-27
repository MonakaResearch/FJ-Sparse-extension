<!--
SPDX-FileCopyrightText: Copyright 2026 Fujitsu Limited

SPDX-License-Identifier: Apache-2.0
-->

# Benchmarks: Ginkgo FBCSR vs. dense PyTorch on AWS Graviton3

`benchmark_fbcsr.py` measures end-to-end `model.generate()` throughput of a Hugging Face
causal LM in two configurations:

1. **Dense (pruned):** the targeted `nn.Linear` layers are block-pruned (4×4 blocks,
   magnitude-based) in place and run with regular dense PyTorch matmuls.
2. **FBCSR (SVE):** the same pruned layers are replaced by `FBCSRLinear`, which calls
   the Ginkgo FBCSR SVE kernel through `ginkgo_lib`.

Both variants use identical weights, so the comparison isolates the kernel. The
script also prints the maximum logit difference and the top-1 next-token agreement
between the two. Both measure numerical agreement between the dense and sparse
kernels. They do **not** measure the accuracy loss caused by pruning itself.

## Usage

Build and install `ginkgo_lib` first (Steps 1 and 2 of the [top-level README](../README.md)).
Before collecting numbers, prepare the system as described in
[Before benchmarking (reproducibility)](../README.md#before-benchmarking-reproducibility):
drop the filesystem caches and stop leftover inference processes. Meta Llama models are
gated: accept the license on the Hugging Face model page and run `huggingface-cli login`.

```bash
# All linear layers (q/k/v/o + gate/up/down)
python benchmark_fbcsr.py --model meta-llama/Llama-3.1-8B-Instruct --scope all --sparsity 0.7

# MLP layers only (gate/up/down)
python benchmark_fbcsr.py --model meta-llama/Llama-3.1-8B-Instruct --scope mlp --sparsity 0.7

# Sparsity sweep (the levels used for the published results)
for s in 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 0.95 0.99; do
  python benchmark_fbcsr.py --scope all --sparsity $s --threads 32 --batch 16
done
```

Run `python benchmark_fbcsr.py --help` for all options (`--batch`, `--threads`,
`--iterations`, `--warmup`, `--max-new-tokens`, `--prompt`).

## Test system

| Component    | Specification                                   |
|--------------|-------------------------------------------------|
| Instance     | AWS EC2 m7g.8xlarge                             |
| CPU          | AWS Graviton3, 32 cores (Neoverse V1, Armv8.4-A, SVE 256-bit) |
| Memory       | 128 GiB DDR5                                    |
| Caches       | 64 KiB L1D + 1 MiB L2 per core, 32 MiB shared L3 |
| OS           | Linux                                           |

## Configuration

| Parameter      | Value                                         |
|----------------|-----------------------------------------------|
| Model          | Llama-3.1-8B-Instruct                         |
| Data type      | FP32                                          |
| Kernel         | Ginkgo FBCSR, 4×4 blocks, SVE (`GKO_USE_SVE=1`) |
| Threads        | 32                                            |
| Batch size     | 16 (prompt: "Optimization is the key to")     |
| Generation     | 20 new tokens, greedy; mean of 5 timed runs, no warm-up |
| Layer scope    | All linear layers (224: q/k/v/o + gate/up/down in 32 blocks) vs. MLP only (96: gate/up/down) |
| Sparsity sweep | 0.10 – 0.99 (11 levels), one run per level    |

The published numbers were collected with an earlier internal version of
`benchmark_fbcsr.py`. That version used the same block pruning, FBCSR packing,
generation settings and timing method.

## Results: FP32 throughput (tokens/s)

"Dense (pruned)" is the PyTorch baseline running the same block-pruned weights.
Speedup is FBCSR ÷ dense, computed from the unrounded means.

### Llama-3.1-8B-Instruct — All linear layers (224 layers)

| Sparsity | Dense (pruned) tok/s | FBCSR (SVE) tok/s | Speedup |
|---------:|---------------------:|------------------:|--------:|
| 0.10 | 24.89 | 34.31 | 1.38x |
| 0.20 | 24.66 | 34.98 | 1.42x |
| 0.30 | 24.42 | 37.74 | 1.55x |
| 0.40 | 24.22 | 38.75 | 1.60x |
| 0.50 | 22.69 | 38.14 | 1.68x |
| 0.60 | 22.64 | 41.32 | 1.83x |
| 0.70 | 23.69 | 48.20 | 2.03x |
| 0.80 | 23.29 | 53.99 | 2.32x |
| 0.90 | 23.48 | 71.15 | 3.03x |
| 0.95 | 25.08 | 84.91 | 3.38x |
| 0.99 | 24.84 | 89.33 | 3.60x |

### Llama-3.1-8B-Instruct — MLP layers only (96 layers)

| Sparsity | Dense (pruned) tok/s | FBCSR (SVE) tok/s | Speedup |
|---------:|---------------------:|------------------:|--------:|
| 0.10 | 25.09 | 31.77 | 1.27x |
| 0.20 | 25.06 | 32.44 | 1.29x |
| 0.30 | 25.01 | 33.81 | 1.35x |
| 0.40 | 25.06 | 34.32 | 1.37x |
| 0.50 | 25.11 | 36.53 | 1.45x |
| 0.60 | 24.86 | 38.77 | 1.56x |
| 0.70 | 24.85 | 40.33 | 1.62x |
| 0.80 | 25.31 | 46.96 | 1.86x |
| 0.90 | 25.07 | 52.61 | 2.10x |
| 0.95 | 24.99 | 54.58 | 2.18x |
| 0.99 | 25.21 | 59.55 | 2.36x |

Notes:

- Every level from 10% to 99% sparsity was measured, and FBCSR was faster than the dense
  baseline at all of them. No 0% sparsity point was measured in this sweep.
- The dense baseline ranges from 22.6 to 25.3 tok/s across levels. Each level is a
  separate process with its own baseline measurement.
- The tables report throughput only. The kernel-agreement values recorded in these
  runs could not be independently confirmed, so they are not published here. Run
  `benchmark_fbcsr.py` to measure the maximum logit difference and top-1 agreement on
  your system.
- INT8 results are intentionally not published (see
  [INT8 path (experimental)](../README.md#int8-path-experimental)).

## Summary

- **All linear layers:** 1.38× at 10% sparsity, rising to 3.03× at 90% and **3.60×**
  at 99% (89.33 vs. 24.84 tok/s).
- **MLP layers only:** 1.27× at 10%, 2.10× at 90% and **2.36×** at 99%.
- Sparsifying all linear layers gives the larger speedup at every measured level,
  since more of the model's weights run through the sparse kernel.

![FP32 generation throughput vs. block sparsity, Llama-3.1-8B-Instruct on Graviton3](fbcsr_throughput_graviton3.png)
