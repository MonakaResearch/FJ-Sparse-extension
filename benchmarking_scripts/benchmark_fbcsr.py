#
# SPDX-FileCopyrightText: Copyright 2026 Fujitsu Limited
#
# SPDX-License-Identifier: Apache-2.0
#

"""
End-to-end benchmark: dense (block-pruned) PyTorch Linear vs. Ginkgo FBCSR.

Steps:
  1. Load a Hugging Face causal LM in FP32.
  2. Block-prune the targeted Linear layers in place (4x4 blocks).
  3. Measure generate() throughput with the dense (pruned) weights.
  4. Record reference logits.
  5. Replace the targeted Linear layers with FBCSRLinear (ginkgo_lib).
  6. Measure throughput again and compare logits against the reference.

Examples:
  python benchmark_fbcsr.py --scope all --sparsity 0.7
  python benchmark_fbcsr.py --scope mlp --sparsity 0.9 --iterations 1

Meta Llama models are gated on the Hugging Face Hub: accept the license on
the model page and run `huggingface-cli login` first.
"""

import argparse
import os

# ----------------------------------------------------------------------
# CLI (parsed before importing torch so OMP_NUM_THREADS takes effect)
# ----------------------------------------------------------------------
SCOPES = {
    "mlp": ["gate_proj", "up_proj", "down_proj"],
    "all": ["gate_proj", "up_proj", "down_proj",
            "q_proj", "k_proj", "v_proj", "o_proj"],
}

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct",
                    help="Hugging Face model id (default: %(default)s)")
parser.add_argument("--scope", choices=SCOPES, default="all",
                    help="'mlp': gate/up/down projections only; "
                         "'all': MLP + attention projections (default: %(default)s)")
parser.add_argument("--sparsity", type=float, default=0.5,
                    help="Fraction of 4x4 blocks to zero per row-block (default: %(default)s)")
parser.add_argument("--batch", type=int, default=16, help="Batch size (default: %(default)s)")
parser.add_argument("--threads", type=int, default=os.cpu_count(),
                    help="OpenMP / PyTorch threads (default: all cores)")
parser.add_argument("--iterations", type=int, default=5,
                    help="Timed generate() runs per variant (default: %(default)s)")
parser.add_argument("--warmup", type=int, default=0,
                    help="Untimed generate() runs per variant (default: %(default)s)")
parser.add_argument("--max-new-tokens", type=int, default=20,
                    help="Tokens generated per run (default: %(default)s)")
parser.add_argument("--prompt", default="Optimization is the key to")
args = parser.parse_args()

os.environ["OMP_NUM_THREADS"] = str(args.threads)
# Enables the SVE FBCSR kernel in the Ginkgo fork (read on every apply).
os.environ["GKO_USE_SVE"] = "1"

import gc  # noqa: E402
import random  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

import ginkgo_lib  # noqa: E402

BLOCK = 4
TARGET_PROJS = SCOPES[args.scope]

torch.set_num_threads(args.threads)
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

print("=" * 60)
print(f"[CONFIG] Model: {args.model} | Scope: {args.scope}")
print(f"[CONFIG] Sparsity: {args.sparsity} | Batch: {args.batch} | Threads: {args.threads}")
print("=" * 60)


# ----------------------------------------------------------------------
# Block-wise magnitude pruning
# ----------------------------------------------------------------------
def sparsify_block(W, sparsity, block=BLOCK):
    """Keep the top (1 - sparsity) fraction of blocks (by L1 norm) in each
    block-row and zero the rest."""
    if sparsity <= 0:
        return W
    r, c = W.shape
    W_blocks = W.view(r // block, block, c // block, block).permute(0, 2, 1, 3)
    scores = W_blocks.abs().sum(dim=(2, 3))
    k = max(1, int((1 - sparsity) * scores.shape[1]))
    thresh = torch.topk(scores, k, dim=1).values[:, -1:]
    mask = (scores >= thresh).unsqueeze(-1).unsqueeze(-1)
    W_sparse = (W_blocks * mask).permute(0, 2, 1, 3).contiguous()
    return W_sparse.view(r, c)


# ----------------------------------------------------------------------
# Dense -> FBCSR packing
# ----------------------------------------------------------------------
def to_fbcsr(weight, block=BLOCK):
    """Return (values, block_cols, block_row_ptrs) for a dense matrix."""
    r, c = weight.shape
    W_blocks = weight.view(r // block, block, c // block, block).permute(0, 2, 1, 3).contiguous()
    mask = W_blocks.abs().sum(dim=(2, 3)) > 1e-9
    values = W_blocks[mask].reshape(-1).contiguous()
    cols = mask.nonzero()[:, 1].to(torch.int32).contiguous()
    ptrs = torch.zeros(mask.shape[0] + 1, dtype=torch.int32)
    ptrs[1:] = torch.cumsum(mask.sum(dim=1), dim=0)
    return values, cols, ptrs


class FBCSRLinear(nn.Module):
    """Drop-in replacement for nn.Linear backed by ginkgo_lib.GinkgoLinearOp."""

    def __init__(self, weight, bias=None):
        super().__init__()
        self.out_features, self.in_features = weight.shape
        self.bias = bias

        vals, cols, ptrs = to_fbcsr(weight.float())
        self.register_buffer("vals", vals)
        self.register_buffer("cols", cols)
        self.register_buffer("ptrs", ptrs)
        self.op = ginkgo_lib.GinkgoLinearOp(
            self.vals, self.cols, self.ptrs, self.out_features, self.in_features
        )

    @torch.no_grad()
    def forward(self, x):
        orig_shape = x.shape
        # The op computes Y[M, N] = W[M, K] @ X[K, N] with N = tokens.
        x_t = x.reshape(-1, self.in_features).float().t().contiguous()
        Y = torch.empty(self.out_features, x_t.shape[1], dtype=torch.float32)
        self.op.apply(x_t, Y)
        Y = Y.t()
        if self.bias is not None:
            Y = Y + self.bias
        return Y.reshape(*orig_shape[:-1], self.out_features)


def is_target(name, module):
    return isinstance(module, nn.Linear) and name.split(".")[-1] in TARGET_PROJS


# ----------------------------------------------------------------------
# Benchmark
# ----------------------------------------------------------------------
@torch.no_grad()
def run_benchmark(model, inputs, label):
    print(f"\n--- Benchmarking {label} ---")
    model.eval()
    gen_kwargs = dict(max_new_tokens=args.max_new_tokens, min_new_tokens=args.max_new_tokens,
                      do_sample=False)
    for _ in range(args.warmup):
        model.generate(**inputs, **gen_kwargs)
    rates = []
    for i in range(args.iterations):
        start = time.perf_counter()
        output = model.generate(**inputs, **gen_kwargs)
        elapsed = time.perf_counter() - start
        tokens_gen = (output.shape[1] - inputs["input_ids"].shape[1]) * args.batch
        rate = tokens_gen / elapsed
        print(f" Iter {i + 1}: {rate:.2f} tokens/sec")
        rates.append(rate)
    return sum(rates) / len(rates)


def main():
    # 1. Load model
    print(f"[LOAD] Loading {args.model} ...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float32, low_cpu_mem_usage=True
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    inputs = tokenizer([args.prompt] * args.batch, return_tensors="pt")

    targets = [name for name, m in model.named_modules() if is_target(name, m)]
    print(f"[INFO] {len(targets)} Linear layers targeted ({', '.join(TARGET_PROJS)})")

    # 2. In-place block pruning
    print(f"\n[PROCESS] Block-pruning targeted layers (sparsity={args.sparsity}) ...")
    with torch.no_grad():
        for name in targets:
            module = model.get_submodule(name)
            module.weight.copy_(sparsify_block(module.weight.data, args.sparsity))

    # 3. Dense (pruned) baseline
    dense_speed = run_benchmark(model, inputs, "DENSE (PRUNED)")

    # 4. Reference logits
    with torch.no_grad():
        reference_logits = model(**inputs).logits.clone()

    # 5. Swap in FBCSR layers
    print("\n[PROCESS] Converting targeted layers to FBCSR ...")
    t0 = time.perf_counter()
    for i, name in enumerate(targets, 1):
        parent_name, _, attr = name.rpartition(".")
        parent = model.get_submodule(parent_name)
        module = getattr(parent, attr)
        setattr(parent, attr, FBCSRLinear(module.weight.data, module.bias))
        module.to("meta")  # release the dense weight
        if i % 20 == 0 or i == len(targets):
            print(f" [{i:03d}/{len(targets)}] layers converted")
    gc.collect()
    print(f"[PROCESS] Conversion done in {time.perf_counter() - t0:.2f}s")

    # 6. FBCSR benchmark
    fbcsr_speed = run_benchmark(model, inputs, "FBCSR (SVE)")

    # 7. Accuracy check vs. dense-pruned reference
    with torch.no_grad():
        sparse_logits = model(**inputs).logits
    max_diff = (reference_logits - sparse_logits).abs().max().item()
    top1 = (reference_logits[:, -1].argmax(-1) == sparse_logits[:, -1].argmax(-1)).float().mean().item()

    print("\n" + "=" * 60)
    print(f"DENSE (PRUNED) : {dense_speed:.2f} tok/s")
    print(f"FBCSR (SVE)    : {fbcsr_speed:.2f} tok/s")
    print(f"SPEEDUP        : {fbcsr_speed / dense_speed:.2f}x")
    print(f"MAX LOGIT DIFF : {max_diff:.2e}")
    print(f"TOP-1 MATCH    : {top1 * 100:.1f}%")
    print("=" * 60)


if __name__ == "__main__":
    main()
