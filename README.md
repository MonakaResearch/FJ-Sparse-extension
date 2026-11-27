<!--
SPDX-FileCopyrightText: Copyright 2026 Fujitsu Limited

SPDX-License-Identifier: Apache-2.0
-->

# Ginkgo Sparse Extension for PyTorch (FBCSR + Arm SVE)

A PyTorch C++ extension that exposes a **block-sparse linear operator** built on
[Ginkgo](https://github.com/ginkgo-project/ginkgo)'s **FBCSR** (Fixed-Block CSR)
matrix format, with an **Arm SVE**-optimized FP32 SpMM kernel.

It targets inference of transformer models (for example Llama) on Arm CPUs such as
AWS Graviton3 (Neoverse V1). On Llama-3.1-8B-Instruct in FP32, replacing the
block-pruned linear layers with the FBCSR kernel increases end-to-end generation
throughput by 1.38× at 10% block sparsity and **3.60×** at 99% when all linear layers
are sparsified (MLP layers only: 1.27× to 2.36×). See
[benchmarking_scripts/README.md](benchmarking_scripts/README.md) for the full results
and configuration.

## Repository layout

```
.
├── ginkgo_linear.cpp        # C++ operator (Ginkgo FBCSR + pybind11 bindings)
├── setup.py                 # Builds the `ginkgo_lib` wheel and bundles the Ginkgo shared libraries
├── requirements.txt
├── rebuild.sh               # Clean + rebuild + reinstall helper
├── ginkgo_lib_build/        # Python package source for `ginkgo_lib`
├── ginkgo_repo/             # Place the Ginkgo checkout here (not tracked)
└── benchmarking_scripts/
    ├── benchmark_fbcsr.py   # End-to-end dense vs. FBCSR LLM benchmark
    └── README.md            # Results on AWS Graviton3
```

## Prerequisites

- An Arm CPU with SVE (e.g. AWS Graviton3, `m7g` instances), Linux
- GCC with C++17 and OpenMP support, CMake ≥ 3.16, Git
- Python ≥ 3.9

The steps below assume you start with only this repository cloned:

```bash
git clone https://github.com/MonakaResearch/FJ-Sparse-extension.git
cd FJ-Sparse-extension
```

## Step 1: Ginkgo setup and build (prerequisite)

FJ-Sparse-extension compiles and links against a **built Ginkgo tree**. The SVE
FBCSR kernel it relies on is in the `fbcsr_fp32_sve` branch of the public
[MonakaResearch/ginkgo](https://github.com/MonakaResearch/ginkgo) repository. Build
it once before building the extension.

By default the extension looks for Ginkgo in `./ginkgo_repo/ginkgo`, relative to the
FJ-Sparse-extension repository root, so clone it there:

```bash
cd ginkgo_repo
git clone https://github.com/MonakaResearch/ginkgo.git
cd ginkgo
git checkout fbcsr_fp32_sve

mkdir build
cd build

cmake .. \
  -DGINKGO_BUILD_OMP=ON \
  -DGINKGO_BUILD_REFERENCE=ON \
  -DGINKGO_BUILD_CUDA=OFF \
  -DGINKGO_BUILD_HIP=OFF \
  -DGINKGO_BUILD_SYCL=OFF \
  -DGINKGO_BUILD_EXAMPLES=ON \
  -DGINKGO_BUILD_TESTS=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS="-O3 -mcpu=neoverse-v1 -march=armv8.2-a+sve -fopenmp -std=c++17"

make -j16

cd ../../..   # back to the FJ-Sparse-extension root
```

Notes:

- The build must have SVE enabled (`+sve` in `CMAKE_CXX_FLAGS`). Otherwise Ginkgo
  falls back to its generic FBCSR kernel.
- Adjust `-j16` to your core count (for example `-j"$(nproc)"`). Examples and tests
  are not needed by the extension. You can set `-DGINKGO_BUILD_EXAMPLES=OFF
  -DGINKGO_BUILD_TESTS=OFF` for a faster build.
- If an MPI installation is present, Ginkgo enables MPI support automatically.
  `setup.py` then picks up the MPI include paths from `mpicxx`, and the resulting
  libraries need the MPI runtime (for example OpenMPI's `libmpi.so`) wherever the
  extension is used. Add `-DGINKGO_BUILD_MPI=OFF` if you don't need MPI.
- **Using Ginkgo from another location:** if you already have a built Ginkgo tree
  elsewhere, skip the clone. Set `GINKGO_DIR` to that Ginkgo **source tree** (the
  directory that contains `include/`, `core/` and `build/`):

  ```bash
  export GINKGO_DIR=/path/to/ginkgo
  ```

## Step 2: Build and install FJ-Sparse-extension

Create a Python environment and install the dependencies (CPU-only PyTorch):

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Build the `ginkgo_lib` wheel and install it:

```bash
pip wheel . --no-build-isolation --no-deps -w dist
pip install dist/ginkgo_lib-*.whl
```

The build uses `./ginkgo_repo/ginkgo` unless `GINKGO_DIR` is set. The wheel bundles
the Ginkgo shared libraries it needs (`libginkgo`, `libginkgo_omp` and their
`libginkgo_*` dependencies), with their RPATH set to `$ORIGIN` using `patchelf`
(installed from `requirements.txt`). After installation, the extension no longer needs
the Ginkgo build directory. To clean and rebuild from scratch (for example after rebuilding Ginkgo), run
`./rebuild.sh`.

The extension is compiled against the PyTorch version installed in the active
environment. Build the wheel in the environment where you will use it, and rebuild
it after upgrading PyTorch.

Quick check:

```bash
python -c "import ginkgo_lib; print(ginkgo_lib.GinkgoLinearOp)"
```

## Usage

```python
import os
os.environ["GKO_USE_SVE"] = "1"   # enable the SVE FBCSR kernel (read on every apply)

import torch
import ginkgo_lib

# W: [M, K] block-sparse weight, packed into 4x4 FBCSR blocks
#   vals: float32 [nnz_blocks * 16]   row-major values of each stored block
#   cols: int32   [nnz_blocks]        block-column index of each stored block
#   ptrs: int32   [M / 4 + 1]         block-row pointers into cols
op = ginkgo_lib.GinkgoLinearOp(vals, cols, ptrs, M, K)

x = torch.randn(K, N)                 # note: [in_features, tokens], contiguous
y = torch.empty(M, N)
op.apply(x, y)                        # y = W @ x
```

`M` and `K` must be multiples of 4. For a complete drop-in `nn.Linear` replacement
(`FBCSRLinear`) and a dense-to-FBCSR packing helper (`to_fbcsr`), see
[benchmarking_scripts/benchmark_fbcsr.py](benchmarking_scripts/benchmark_fbcsr.py).

### INT8 path (experimental)

If you construct `GinkgoLinearOp` with `int8` `vals`, it uses a custom INT8 × INT8
FBCSR kernel with INT32 accumulation instead of Ginkgo:

```python
op = ginkgo_lib.GinkgoLinearOp(vals_int8, cols, ptrs, M, K)
op.apply_int8_fp32_output(x_int8, y_fp32)   # x_int8: [K, N] int8, y_fp32: [M, N] float32
```

The output holds the raw INT32 accumulators converted to float32. Quantization of
weights and activations, and dequantization (scaling) of the output, are up to the
caller.

This path is **experimental** and not production-ready. Its interface may change. Its
end-to-end accuracy and performance have not been validated well enough for
publication, so **no INT8 benchmark results are published**. Do not treat early INT8
measurements as representative.

## Benchmarking

### Before benchmarking (reproducibility)

Performance numbers are sensitive to whatever else the machine is doing. Before the
first benchmark run, and whenever results look inconsistent, prepare the system:

1. **Drop the filesystem caches.** This gives every run the same starting point
   instead of depending on what a previous run left in the page cache (for example
   model weights).

   ```bash
   sync
   echo 3 | sudo tee /proc/sys/vm/drop_caches
   ```

2. **Look for other CPU-heavy or inference processes**, for example leftovers from
   an earlier benchmark that was interrupted:

   ```bash
   ps aux | grep -E "python|llama|vllm|ollama|text-generation|torch"
   ```

3. **Stop stale processes** that belong to earlier runs, using the PIDs from the
   previous command:

   ```bash
   kill -9 <PID1> <PID2>
   ```

   Only kill processes you are sure are leftovers. The `grep` command itself also
   appears in the list.

Leftover inference processes compete for cores, memory bandwidth and caches. They can
easily distort tokens/s measurements, so a clean system makes runs comparable.

### Running the benchmarks

With `ginkgo_lib` installed (Step 2), run
[benchmarking_scripts/benchmark_fbcsr.py](benchmarking_scripts/benchmark_fbcsr.py).
The script sets `GKO_USE_SVE=1` itself, so no extra environment setup is needed.

```bash
cd benchmarking_scripts

# All linear layers (q/k/v/o + gate/up/down)
python benchmark_fbcsr.py --model meta-llama/Llama-3.1-8B-Instruct --scope all --sparsity 0.7

# MLP layers only (gate/up/down)
python benchmark_fbcsr.py --model meta-llama/Llama-3.1-8B-Instruct --scope mlp --sparsity 0.7
```

Meta Llama models are gated: accept the license on the Hugging Face model page and run
`huggingface-cli login` first. See
[benchmarking_scripts/README.md](benchmarking_scripts/README.md) for all options, a
sparsity-sweep example, the test system and the published Graviton3 results.

## How FBCSR works (4×4 matrix, 2×2 blocks)

The operator in this repository uses 4×4 blocks. This example uses 2×2 blocks for
readability.

```
W = [ 1 2 | 0 0 ]      B00 = [1 2; 3 4]   B01 = 0
    [ 3 4 | 0 0 ]      B10 = 0            B11 = [5 6; 7 8]
    ------+------
    [ 0 0 | 5 6 ]
    [ 0 0 | 7 8 ]
```

FBCSR stores only the non-zero blocks:

| Array  | Contents          | Meaning                                       |
|--------|-------------------|-----------------------------------------------|
| `vals` | `[1,2,3,4, 5,6,7,8]` | values of each stored block, flattened     |
| `cols` | `[0, 1]`          | block-column index of each stored block       |
| `ptrs` | `[0, 1, 2]`       | block-row *i* owns entries `ptrs[i]..ptrs[i+1]` |

To compute `y = W x`, split `x` into blocks `[x0 x1 | x2 x3]`. Each stored block is
multiplied only with its matching input block:

```
y[0:2] = B00 · x[0:2]
y[2:4] = B11 · x[2:4]
```

The result is identical to the dense product. Here it takes 8 scalar multiplications
instead of 16, because the zero blocks are skipped.

## License

This project is licensed under the [Apache License 2.0](LICENSE).

Copyright 2026 Fujitsu Limited.

Ginkgo is a separate project licensed under the BSD 3-Clause License. The `ginkgo_lib`
wheel bundles Ginkgo shared libraries; see the Ginkgo repository for its license terms.
