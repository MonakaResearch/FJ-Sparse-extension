//
// SPDX-FileCopyrightText: Copyright 2026 Fujitsu Limited
//
// SPDX-License-Identifier: Apache-2.0
//

#include <ginkgo/ginkgo.hpp>
#include <torch/extension.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <omp.h>
#include <vector>

// ============================================================
// DEBUG SWITCH
// ============================================================

// Set to 1 for verbose kernel diagnostics.
#ifndef GKO_INT8_DEBUG
#define GKO_INT8_DEBUG 0
#endif

// ============================================================
// GinkgoLinearOp
//
// Supports:
//
//  FP32 path:
//      Ginkgo native FBCSR SpMM
//
//  INT8 path (EXPERIMENTAL):
//      Not yet validated for end-to-end model accuracy; the
//      interface may change.
//      Custom sparse FBCSR kernel
//      INT8 weights
//      INT8 activations
//      INT32 accumulation
//      FP32 output
//
// Optimized for:
//      block_size = 4
//      LLM MLP projections
// ============================================================

class GinkgoLinearOp {
public:
  GinkgoLinearOp(torch::Tensor vals, torch::Tensor cols, torch::Tensor ptrs,
                 int64_t rows, int64_t cols_count) {
    exec = gko::OmpExecutor::create();

    // ------------------------------------------------------------
    // Select initialization path based on the value type.
    // Determine INT8 vs FP32 mode
    // ------------------------------------------------------------

    is_int8_mode = (vals.scalar_type() == torch::kInt8);
    in_features_ = cols_count;

    constexpr int64_t bs = 4;
    TORCH_CHECK(rows % bs == 0 && cols_count % bs == 0,
                "rows and cols must be divisible by the block size (4)");
    TORCH_CHECK(vals.is_contiguous() && cols.is_contiguous() &&
                    ptrs.is_contiguous(),
                "vals, cols and ptrs must be contiguous");
    TORCH_CHECK(is_int8_mode || vals.scalar_type() == torch::kFloat32,
                "vals must be float32 or int8");
    TORCH_CHECK(cols.scalar_type() == torch::kInt32 &&
                    ptrs.scalar_type() == torch::kInt32,
                "cols and ptrs must be int32");
    TORCH_CHECK(ptrs.numel() == rows / bs + 1,
                "ptrs must have rows / 4 + 1 entries");
    TORCH_CHECK(vals.numel() == cols.numel() * bs * bs,
                "vals must hold 16 values per stored block");

#if GKO_INT8_DEBUG

    std::cout << "\n========== GinkgoLinearOp INIT ==========\n";

    std::cout << "rows       = " << rows << std::endl;

    std::cout << "cols       = " << cols_count << std::endl;

    std::cout << "is_int8    = " << is_int8_mode << std::endl;

#endif

    // ============================================================
    // INT8 PATH
    // ============================================================

    if (is_int8_mode) {

#if GKO_INT8_DEBUG
      std::cout << "Initializing INT8 FBCSR matrix\n";
#endif

      auto *vals_i8 = vals.data_ptr<int8_t>();

      int8_weight_values_.resize(vals.numel());

      std::copy(vals_i8, vals_i8 + vals.numel(), int8_weight_values_.begin());

      TORCH_CHECK(vals.numel() % 16 == 0,
                  "INT8 values must contain packed 4x4 blocks");

      int8_cols_.assign(cols.data_ptr<int>(),
                        cols.data_ptr<int>() + cols.numel());

      int8_ptrs_.assign(ptrs.data_ptr<int>(),
                        ptrs.data_ptr<int>() + ptrs.numel());

#if GKO_INT8_DEBUG
      std::cout << "INT8 matrix initialized\n";
#endif
    } else {

      // ========================================================
      // FP32 PATH
      // ========================================================

      auto gko_vals = gko::array<float>(exec, vals.numel());

      std::copy(vals.data_ptr<float>(), vals.data_ptr<float>() + vals.numel(),
                gko_vals.get_data());

      auto gko_cols = gko::array<int>(exec, cols.numel());

      std::copy(cols.data_ptr<int>(), cols.data_ptr<int>() + cols.numel(),
                gko_cols.get_data());

      auto gko_ptrs = gko::array<int>(exec, ptrs.numel());

      std::copy(ptrs.data_ptr<int>(), ptrs.data_ptr<int>() + ptrs.numel(),
                gko_ptrs.get_data());

      mtx_fp32 = gko::matrix::Fbcsr<float, int>::create(
          exec, gko::dim<2>{(size_t)rows, (size_t)cols_count}, 4,
          std::move(gko_vals), std::move(gko_cols), std::move(gko_ptrs));
    }
  }

  // Prevent accidental copies
  GinkgoLinearOp(const GinkgoLinearOp &) = delete;

  GinkgoLinearOp &operator=(const GinkgoLinearOp &) = delete;

  // ============================================================
  // FP32 APPLY
  // ============================================================

  void apply(torch::Tensor x, torch::Tensor out_buffer) {
    TORCH_CHECK(mtx_fp32 != nullptr, "Matrix was not initialized as Float32");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32 &&
                    out_buffer.scalar_type() == torch::kFloat32,
                "x and out_buffer must be float32");
    TORCH_CHECK(x.is_contiguous() && out_buffer.is_contiguous(),
                "x and out_buffer must be contiguous");
    TORCH_CHECK(x.dim() == 2 && out_buffer.dim() == 2,
                "x and out_buffer must be 2-D");
    const auto size = mtx_fp32->get_size();
    TORCH_CHECK((size_t)x.size(0) == size[1] &&
                    (size_t)out_buffer.size(0) == size[0] &&
                    x.size(1) == out_buffer.size(1),
                "Shape mismatch: expected x [in_features, N] and "
                "out_buffer [out_features, N]");
#if GKO_INT8_DEBUG
    static bool once = true;
    if (once) {
      once = false;
      std::cout << "FP32 apply path" << std::endl;
    }
#endif
    size_t x_rows = (size_t)x.size(0);

    size_t x_cols = (size_t)x.size(1);

    size_t y_rows = (size_t)out_buffer.size(0);

    size_t y_cols = (size_t)out_buffer.size(1);

    auto gko_x = gko::matrix::Dense<float>::create(
        exec, gko::dim<2>{x_rows, x_cols},
        gko::array<float>::view(exec, x.numel(), x.data_ptr<float>()), x_cols);

    auto gko_y = gko::matrix::Dense<float>::create(
        exec, gko::dim<2>{y_rows, y_cols},
        gko::array<float>::view(exec, out_buffer.numel(),
                                out_buffer.data_ptr<float>()),
        y_cols);

    mtx_fp32->apply(gko_x.get(), gko_y.get());
  }

  // ============================================================
  // INT8 Sparse Matrix Multiplication (EXPERIMENTAL)
  // INT8 × INT8 sparse multiply
  //
  // Accumulation:
  //     INT32
  //
  // Storage:
  //     FP32 output buffer
  //
  // Dequantization is performed by the Python layer.
  // ============================================================
  //
  // Matrix dimensions:
  //
  //   Weight (FBCSR): [M, K]
  //   Input  (X^T) : [K, N]   // input is expected to be transposed
  //   Output (Y)   : [M, N]
  //
  // Where:
  //   M = output features
  //   K = input features
  //   N = tokens / batch dimension
  //

  // Performance notes:
  //
  //  * Optimized for LLM MLP projections.
  //  * Optimized for 4x4 block-sparse FBCSR matrices.
  //  * Supports both single-token decode and
  //    batched prompt processing.
  //  * Pure scalar implementation; relies on
  //    compiler auto-vectorization where beneficial.
  void apply_int8_fp32_output(torch::Tensor x, torch::Tensor out_buffer) {
    TORCH_CHECK(x.is_contiguous(), "INT8 input must be contiguous");

    TORCH_CHECK(out_buffer.is_contiguous(), "Output buffer must be contiguous");

    TORCH_CHECK(is_int8_mode, "Matrix was not initialized as Int8");

    TORCH_CHECK(x.scalar_type() == torch::kInt8, "Input X must be Int8");

    TORCH_CHECK(out_buffer.scalar_type() == torch::kFloat32,
                "Output buffer must be Float32");

#if GKO_INT8_DEBUG

    std::cout << "\n========== apply_int8_fp32_output ==========\n";

#endif

    const size_t x_rows = (size_t)x.size(0);
    const size_t x_cols = (size_t)x.size(1);
    const size_t y_rows = (size_t)out_buffer.size(0);
    const size_t y_cols = (size_t)out_buffer.size(1);

#if GKO_INT8_DEBUG
    static bool once = true;

    if (once) {
      once = false;

      std::cout << "INT8 x_cols=" << x_cols << std::endl;
    }
#endif

    TORCH_CHECK(x_rows % 4 == 0, "Expected x_rows divisible by 4");

    TORCH_CHECK(y_rows % 4 == 0, "Expected y_rows divisible by 4");

    TORCH_CHECK(y_rows == (int8_ptrs_.size() - 1) * 4,
                "out_buffer rows must equal the matrix row count");

    TORCH_CHECK((int64_t)x_rows == in_features_,
                "x rows must equal the matrix column count (in_features)");

    TORCH_CHECK(y_cols == x_cols, "x and out_buffer must have the same "
                                  "number of columns (tokens)");

#if GKO_INT8_DEBUG

    std::cout << "x_rows = " << x_rows << std::endl;

    std::cout << "x_cols = " << x_cols << std::endl;

    std::cout << "y_rows = " << y_rows << std::endl;

    std::cout << "y_cols = " << y_cols << std::endl;

#endif

    // --------------------------------------------------------
    // Direct INT8 sparse compute
    // --------------------------------------------------------

    const int8_t *__restrict__ x_int8_ptr = x.data_ptr<int8_t>();

    // Caller provides the output buffer.
    // The kernel writes every output element.
    // Kernel writes final accumulated values directly.
    float *__restrict__ y_ptr = out_buffer.data_ptr<float>();

    // Kernel specialization:
    //
    //   block size = 4
    //   weight layout = packed FBCSR 4x4 blocks
    //
    // The packing routine guarantees that each nonzero
    // block contributes exactly 16 INT8 values.
    constexpr int bs = 4;

    TORCH_CHECK(int8_weight_values_.size() % 16 == 0,
                "Expected packed 4x4 blocks");

    TORCH_CHECK(!int8_ptrs_.empty(), "Empty FBCSR row pointer array");

    const int block_rows = static_cast<int>(int8_ptrs_.size()) - 1;

    // --------------------------------------------------------
    // Fast path for autoregressive decoding (single token).
    //
    // Common autoregressive generation case:
    //
    //     x_cols == 1
    //
    // Computes a single INT8 sparse matrix-vector product
    // with INT32 accumulation and FP32 output,
    // avoiding the token-loop overhead used for batched
    // execution.
    //
    // Typical LLM decode shape:
    //
    //     X = [hidden_size, 1]
    //
    // --------------------------------------------------------

    if (x_cols == 1) {
// Parallelize over FBCSR block rows.
// Each thread writes a disjoint output row range.
#pragma omp parallel for schedule(static)
      for (int ibrow = 0; ibrow < block_rows; ++ibrow) {
        const int row_begin = int8_ptrs_[ibrow];

        const int row_end = int8_ptrs_[ibrow + 1];

        int32_t acc0 = 0;
        int32_t acc1 = 0;
        int32_t acc2 = 0;
        int32_t acc3 = 0;

        for (int inz = row_begin; inz < row_end; ++inz) {
          const int col_start = int8_cols_[inz] * bs;

          const int8_t *__restrict__ w = int8_weight_values_.data() + inz * 16;

          const int32_t x0 = x_int8_ptr[col_start + 0];

          const int32_t x1 = x_int8_ptr[col_start + 1];

          const int32_t x2 = x_int8_ptr[col_start + 2];

          const int32_t x3 = x_int8_ptr[col_start + 3];

          acc0 += w[0] * x0 + w[1] * x1 + w[2] * x2 + w[3] * x3;

          acc1 += w[4] * x0 + w[5] * x1 + w[6] * x2 + w[7] * x3;

          acc2 += w[8] * x0 + w[9] * x1 + w[10] * x2 + w[11] * x3;

          acc3 += w[12] * x0 + w[13] * x1 + w[14] * x2 + w[15] * x3;
        }

        y_ptr[(ibrow * 4 + 0)] = static_cast<float>(acc0);

        y_ptr[(ibrow * 4 + 1)] = static_cast<float>(acc1);

        y_ptr[(ibrow * 4 + 2)] = static_cast<float>(acc2);

        y_ptr[(ibrow * 4 + 3)] = static_cast<float>(acc3);
      }

      return;
    }

// Parallelize over FBCSR block rows.
// Each thread writes a disjoint output row range.
#pragma omp parallel for schedule(static)
    for (int ibrow = 0; ibrow < block_rows; ++ibrow) {
      const int row_begin = int8_ptrs_[ibrow];

      const int row_end = int8_ptrs_[ibrow + 1];

      float *__restrict__ yrow0 = y_ptr + (ibrow * 4 + 0) * y_cols;

      float *__restrict__ yrow1 = y_ptr + (ibrow * 4 + 1) * y_cols;

      float *__restrict__ yrow2 = y_ptr + (ibrow * 4 + 2) * y_cols;

      float *__restrict__ yrow3 = y_ptr + (ibrow * 4 + 3) * y_cols;

      size_t token = 0;

      // Main batched path.
      // Processes eight token positions simultaneously
      // using a scalar microkernel.
      for (; token + 7 < x_cols; token += 8) {
        int32_t acc0[8] = {};
        int32_t acc1[8] = {};
        int32_t acc2[8] = {};
        int32_t acc3[8] = {};

        for (int inz = row_begin; inz < row_end; ++inz) {
          const int col_start = int8_cols_[inz] * bs;

          const int8_t *__restrict__ w = int8_weight_values_.data() + inz * 16;

          const int8_t *__restrict__ xrow0 =
              x_int8_ptr + (col_start + 0) * x_cols;

          const int8_t *__restrict__ xrow1 =
              x_int8_ptr + (col_start + 1) * x_cols;

          const int8_t *__restrict__ xrow2 =
              x_int8_ptr + (col_start + 2) * x_cols;

          const int8_t *__restrict__ xrow3 =
              x_int8_ptr + (col_start + 3) * x_cols;

          apply_int8_8token_kernel(xrow0, xrow1, xrow2, xrow3, w, acc0, acc1,
                                      acc2, acc3, token);
        }

        for (int lane = 0; lane < 8; ++lane) {
          yrow0[token + lane] = static_cast<float>(acc0[lane]);

          yrow1[token + lane] = static_cast<float>(acc1[lane]);

          yrow2[token + lane] = static_cast<float>(acc2[lane]);

          yrow3[token + lane] = static_cast<float>(acc3[lane]);
        }
      }

      for (; token + 3 < x_cols; token += 4) {
        int32_t acc00 = 0;
        int32_t acc01 = 0;
        int32_t acc02 = 0;
        int32_t acc03 = 0;

        int32_t acc10 = 0;
        int32_t acc11 = 0;
        int32_t acc12 = 0;
        int32_t acc13 = 0;

        int32_t acc20 = 0;
        int32_t acc21 = 0;
        int32_t acc22 = 0;
        int32_t acc23 = 0;

        int32_t acc30 = 0;
        int32_t acc31 = 0;
        int32_t acc32 = 0;
        int32_t acc33 = 0;

        // Prefetch future block metadata and activation
        // rows to reduce memory latency during sparse
        // traversal.
        for (int inz = row_begin; inz < row_end; ++inz) {
          if (inz + 4 < row_end) {
            __builtin_prefetch(int8_weight_values_.data() + (inz + 4) * 16, 0,
                               1);

            __builtin_prefetch(int8_cols_.data() + (inz + 4), 0, 1);

            const int next_col = int8_cols_[inz + 4] * bs;

            __builtin_prefetch(x_int8_ptr + (next_col + 0) * x_cols + token, 0,
                               1);

            __builtin_prefetch(x_int8_ptr + (next_col + 1) * x_cols + token, 0,
                               1);

            __builtin_prefetch(x_int8_ptr + (next_col + 2) * x_cols + token, 0,
                               1);

            __builtin_prefetch(x_int8_ptr + (next_col + 3) * x_cols + token, 0,
                               1);
          }

          const int col_start = int8_cols_[inz] * bs;

          const int8_t *__restrict__ w = int8_weight_values_.data() + inz * 16;

          const int8_t *__restrict__ xrow0 =
              x_int8_ptr + (col_start + 0) * x_cols;

          const int8_t *__restrict__ xrow1 =
              x_int8_ptr + (col_start + 1) * x_cols;

          const int8_t *__restrict__ xrow2 =
              x_int8_ptr + (col_start + 2) * x_cols;

          const int8_t *__restrict__ xrow3 =
              x_int8_ptr + (col_start + 3) * x_cols;

          const int32_t x00 = xrow0[token + 0];
          const int32_t x01 = xrow0[token + 1];
          const int32_t x02 = xrow0[token + 2];
          const int32_t x03 = xrow0[token + 3];

          const int32_t x10 = xrow1[token + 0];
          const int32_t x11 = xrow1[token + 1];
          const int32_t x12 = xrow1[token + 2];
          const int32_t x13 = xrow1[token + 3];

          const int32_t x20 = xrow2[token + 0];
          const int32_t x21 = xrow2[token + 1];
          const int32_t x22 = xrow2[token + 2];
          const int32_t x23 = xrow2[token + 3];

          const int32_t x30 = xrow3[token + 0];
          const int32_t x31 = xrow3[token + 1];
          const int32_t x32 = xrow3[token + 2];
          const int32_t x33 = xrow3[token + 3];

          acc00 += w[0] * x00 + w[1] * x10 + w[2] * x20 + w[3] * x30;
          acc01 += w[0] * x01 + w[1] * x11 + w[2] * x21 + w[3] * x31;
          acc02 += w[0] * x02 + w[1] * x12 + w[2] * x22 + w[3] * x32;
          acc03 += w[0] * x03 + w[1] * x13 + w[2] * x23 + w[3] * x33;

          acc10 += w[4] * x00 + w[5] * x10 + w[6] * x20 + w[7] * x30;
          acc11 += w[4] * x01 + w[5] * x11 + w[6] * x21 + w[7] * x31;
          acc12 += w[4] * x02 + w[5] * x12 + w[6] * x22 + w[7] * x32;
          acc13 += w[4] * x03 + w[5] * x13 + w[6] * x23 + w[7] * x33;

          acc20 += w[8] * x00 + w[9] * x10 + w[10] * x20 + w[11] * x30;
          acc21 += w[8] * x01 + w[9] * x11 + w[10] * x21 + w[11] * x31;
          acc22 += w[8] * x02 + w[9] * x12 + w[10] * x22 + w[11] * x32;
          acc23 += w[8] * x03 + w[9] * x13 + w[10] * x23 + w[11] * x33;

          acc30 += w[12] * x00 + w[13] * x10 + w[14] * x20 + w[15] * x30;
          acc31 += w[12] * x01 + w[13] * x11 + w[14] * x21 + w[15] * x31;
          acc32 += w[12] * x02 + w[13] * x12 + w[14] * x22 + w[15] * x32;
          acc33 += w[12] * x03 + w[13] * x13 + w[14] * x23 + w[15] * x33;
        }

        yrow0[token + 0] = static_cast<float>(acc00);
        yrow0[token + 1] = static_cast<float>(acc01);
        yrow0[token + 2] = static_cast<float>(acc02);
        yrow0[token + 3] = static_cast<float>(acc03);

        yrow1[token + 0] = static_cast<float>(acc10);
        yrow1[token + 1] = static_cast<float>(acc11);
        yrow1[token + 2] = static_cast<float>(acc12);
        yrow1[token + 3] = static_cast<float>(acc13);

        yrow2[token + 0] = static_cast<float>(acc20);
        yrow2[token + 1] = static_cast<float>(acc21);
        yrow2[token + 2] = static_cast<float>(acc22);
        yrow2[token + 3] = static_cast<float>(acc23);

        yrow3[token + 0] = static_cast<float>(acc30);
        yrow3[token + 1] = static_cast<float>(acc31);
        yrow3[token + 2] = static_cast<float>(acc32);
        yrow3[token + 3] = static_cast<float>(acc33);
      }

      // ------------------------------------------
      // Tail loop
      // Handle any remaining token columns.
      // ------------------------------------------

      for (; token < x_cols; ++token) {
        int32_t acc0 = 0;
        int32_t acc1 = 0;
        int32_t acc2 = 0;
        int32_t acc3 = 0;

        for (int inz = row_begin; inz < row_end; ++inz) {
          const int col_start = int8_cols_[inz] * bs;

          const int8_t *__restrict__ w = int8_weight_values_.data() + inz * 16;

          const int8_t *__restrict__ xrow0 =
              x_int8_ptr + (col_start + 0) * x_cols;

          const int8_t *__restrict__ xrow1 =
              x_int8_ptr + (col_start + 1) * x_cols;

          const int8_t *__restrict__ xrow2 =
              x_int8_ptr + (col_start + 2) * x_cols;

          const int8_t *__restrict__ xrow3 =
              x_int8_ptr + (col_start + 3) * x_cols;

          const int8_t x0 = xrow0[token];
          const int8_t x1 = xrow1[token];
          const int8_t x2 = xrow2[token];
          const int8_t x3 = xrow3[token];

          acc0 += w[0] * x0 + w[1] * x1 + w[2] * x2 + w[3] * x3;

          acc1 += w[4] * x0 + w[5] * x1 + w[6] * x2 + w[7] * x3;

          acc2 += w[8] * x0 + w[9] * x1 + w[10] * x2 + w[11] * x3;

          acc3 += w[12] * x0 + w[13] * x1 + w[14] * x2 + w[15] * x3;
        }

        yrow0[token] = static_cast<float>(acc0);
        yrow1[token] = static_cast<float>(acc1);
        yrow2[token] = static_cast<float>(acc2);
        yrow3[token] = static_cast<float>(acc3);
      }
    }

#if GKO_INT8_DEBUG
    // Output sanity dump for debugging.
    std::cout << "First few outputs:\n";

    auto *y_debug = out_buffer.data_ptr<float>();

    int debug_count = std::min<int64_t>(16, out_buffer.numel());

    for (int i = 0; i < debug_count; ++i) {

      std::cout << y_debug[i] << " ";
    }

    std::cout << std::endl;

    std::cout << "========== END apply_int8_fp32_output ==========\n\n";

#endif
  }

private:
  std::vector<int8_t> int8_weight_values_;
  std::vector<int> int8_cols_;
  std::vector<int> int8_ptrs_;

  std::shared_ptr<gko::Executor> exec;

  std::shared_ptr<gko::matrix::Fbcsr<float, int>> mtx_fp32;

  bool is_int8_mode;

  int64_t in_features_ = 0;

  // --------------------------------------------------------
  // 8-token scalar microkernel
  //
  // Processes eight token positions simultaneously.
  //
  // This implementation is intentionally scalar.
  // Previous experiments with explicit manual loop unrolling
  // reduced performance on Neoverse V1 because the
  // compiler generated less efficient code and
  // increased register pressure.
  //
  // Allow the compiler to perform its own optimizations.
  // --------------------------------------------------------
  inline void
  apply_int8_8token_kernel(const int8_t *xrow0, const int8_t *xrow1,
                              const int8_t *xrow2, const int8_t *xrow3,
                              const int8_t *w, int32_t *acc0, int32_t *acc1,
                              int32_t *acc2, int32_t *acc3, size_t token) {

    for (int lane = 0; lane < 8; ++lane) {
      const int32_t x0 = xrow0[token + lane];
      const int32_t x1 = xrow1[token + lane];
      const int32_t x2 = xrow2[token + lane];
      const int32_t x3 = xrow3[token + lane];

      acc0[lane] += w[0] * x0 + w[1] * x1 + w[2] * x2 + w[3] * x3;

      acc1[lane] += w[4] * x0 + w[5] * x1 + w[6] * x2 + w[7] * x3;

      acc2[lane] += w[8] * x0 + w[9] * x1 + w[10] * x2 + w[11] * x3;

      acc3[lane] += w[12] * x0 + w[13] * x1 + w[14] * x2 + w[15] * x3;
    }
  }
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  py::class_<GinkgoLinearOp>(m, "GinkgoLinearOp")

      .def(py::init<torch::Tensor, torch::Tensor, torch::Tensor, int64_t,
                    int64_t>())

      .def("apply", &GinkgoLinearOp::apply,
           "FP32: out_buffer[M, N] = W[M, K] @ x[K, N]")

      .def("apply_int8_fp32_output", &GinkgoLinearOp::apply_int8_fp32_output,
           "EXPERIMENTAL INT8: out_buffer[M, N] (float32, un-scaled INT32 "
           "accumulators) = W_int8[M, K] @ x_int8[K, N]");
}