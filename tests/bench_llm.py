import argparse
import csv
import math
import os
import time
import numpy as np
import torch
import torch.nn.functional as F

import needle as ndl
from needle import backend_ndarray as nd


# (name, B, H, N, D, causal)
LLM_PRESET = [
    ("GPT-2 1K",      4, 12,  1024,  64, True),
    ("GPT-2 2K",      4, 12,  2048,  64, True),
    ("Llama 2K",      2, 16,  2048, 128, True),
    ("Llama 4K",      2, 16,  4096, 128, True),
    ("Llama 8K",      1, 16,  8192, 128, True),
    ("LongCtx 16K",   1,  8, 16384, 128, True),
    ("Gemma2 2K",     2,  8,  2048, 256, True),
    ("Gemma2 4K",     2,  8,  4096, 256, True),
]


def needle_flash_attention(q, k, v, causal=True):
    """Adjust this wrapper if your Needle FlashAttention op has a different name."""
    if hasattr(ndl.ops, "flash_attention"):
        return ndl.ops.flash_attention(q, k, v, causal=causal)
    if hasattr(ndl.nn.functional, "flash_attention"):
        return ndl.nn.functional.flash_attention(q, k, v, causal=causal)
    raise AttributeError(
        "Could not find flash_attention in needle.ops or needle.nn.functional. "
        "Update needle_flash_attention() to call your op."
    )


def attention_flops(B, H, N, D, causal, stage):
    """Standard FlashAttention FLOP count (causal = 0.5x noncausal)."""
    scale = 0.5 if causal else 1.0
    if stage == "fwd":
        return 4.0 * B * H * (N ** 2) * D * scale
    elif stage == "bwd":
        return 10.0 * B * H * (N ** 2) * D * scale
    raise ValueError(stage)


def time_cuda(fn, warmup, repeats):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(repeats):
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return float(np.median(times))


def bench_case(name, B, H, N, D, causal, stage, warmup, repeats):
    # Scale down repeats automatically for very long sequences on T4
    w = min(warmup, 2) if N >= 8192 else warmup
    r = min(repeats, 5) if N >= 8192 else repeats

    rng = np.random.default_rng(0)
    q_np = rng.standard_normal((B, H, N, D), dtype=np.float32) * 0.1
    k_np = rng.standard_normal((B, H, N, D), dtype=np.float32) * 0.1
    v_np = rng.standard_normal((B, H, N, D), dtype=np.float32) * 0.1
    do_np = rng.standard_normal((B, H, N, D), dtype=np.float32) * 0.1

    dev_ndl = ndl.cuda()
    dev_pt = torch.device("cuda")

    # PyTorch tensors
    q_pt = torch.tensor(q_np, device=dev_pt, requires_grad=(stage == "bwd"))
    k_pt = torch.tensor(k_np, device=dev_pt, requires_grad=(stage == "bwd"))
    v_pt = torch.tensor(v_np, device=dev_pt, requires_grad=(stage == "bwd"))
    do_pt = torch.tensor(do_np, device=dev_pt)

    # Needle tensors
    q_nd = ndl.Tensor(q_np, device=dev_ndl, requires_grad=(stage == "bwd"))
    k_nd = ndl.Tensor(k_np, device=dev_ndl, requires_grad=(stage == "bwd"))
    v_nd = ndl.Tensor(v_np, device=dev_ndl, requires_grad=(stage == "bwd"))
    do_nd = ndl.Tensor(do_np, device=dev_ndl, requires_grad=False)

    if stage == "fwd":
        def run_pt():
            with torch.no_grad():
                return F.scaled_dot_product_attention(q_pt, k_pt, v_pt, is_causal=causal)

        def run_nd():
            return needle_flash_attention(q_nd, k_nd, v_nd, causal=causal)

        out_pt = run_pt().cpu().numpy()
        out_nd = run_nd().numpy()
        max_err = float(np.max(np.abs(out_pt - out_nd)))

        pt_ms = time_cuda(run_pt, w, r)
        nd_ms = time_cuda(run_nd, w, r)
    else:
        # Pre-run forward once for accuracy check
        out_pt = F.scaled_dot_product_attention(q_pt, k_pt, v_pt, is_causal=causal)
        out_pt.backward(do_pt)
        dq_pt, dk_pt, dv_pt = q_pt.grad.cpu().numpy(), k_pt.grad.cpu().numpy(), v_pt.grad.cpu().numpy()

        out_nd = needle_flash_attention(q_nd, k_nd, v_nd, causal=causal)
        out_nd.backward(do_nd)
        dq_nd, dk_nd, dv_nd = q_nd.grad.numpy(), k_nd.grad.numpy(), v_nd.grad.numpy()

        max_err = float(max(
            np.max(np.abs(dq_pt - dq_nd)),
            np.max(np.abs(dk_pt - dk_nd)),
            np.max(np.abs(dv_pt - dv_nd)),
        ))

        def run_pt():
            q_pt.grad = k_pt.grad = v_pt.grad = None
            out = F.scaled_dot_product_attention(q_pt, k_pt, v_pt, is_causal=causal)
            out.backward(do_pt)

        def run_nd():
            q_nd.grad = k_nd.grad = v_nd.grad = None
            out = needle_flash_attention(q_nd, k_nd, v_nd, causal=causal)
            out.backward(do_nd)

        # Time fwd+bwd, or swap to bwd-only if your op exposes backward directly
        pt_ms = time_cuda(run_pt, w, r)
        nd_ms = time_cuda(run_nd, w, r)

    flops = attention_flops(B, H, N, D, causal, stage)
    flash_tflops = (flops / (nd_ms * 1e-3)) / 1e12
    torch_tflops = (flops / (pt_ms * 1e-3)) / 1e12
    gap = nd_ms / pt_ms

    # Free memory aggressively between large cases on 16GB T4
    del q_pt, k_pt, v_pt, do_pt, q_nd, k_nd, v_nd, do_nd
    torch.cuda.empty_cache()

    return {
        "name": name, "B": B, "H": H, "N": N, "D": D, "causal": causal,
        "flash_ms": nd_ms, "torch_ms": pt_ms, "gap": gap,
        "flash_tflops": flash_tflops, "torch_tflops": torch_tflops,
        "max_err": max_err,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=["llm"], default="llm")
    parser.add_argument("--stage", choices=["fwd", "bwd", "both"], default="both")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--save", type=str, default=None)
    args = parser.parse_args()

    gpu_name = torch.cuda.get_device_name(0)
    stages = ["fwd", "bwd"] if args.stage == "both" else [args.stage]
    cases = LLM_PRESET

    all_rows = []
    for stage in stages:
        print(f"\nGPU: {gpu_name} | preset={args.preset} | stage={stage.upper()} | FP32")
        print(f"{'Profile':<12} {'B':>2} {'H':>2} {'N':>5} {'D':>3} | "
              f"{'Flash(ms)':>9} {'Torch(ms)':>9} {'Gap':>6} | "
              f"{'Fl TF/s':>7} {'Pt TF/s':>7} | {'MaxErr':>8}")
        print("-" * 92)

        gaps = []
        for name, B, H, N, D, causal in cases:
            res = bench_case(name, B, H, N, D, causal, stage, args.warmup, args.repeats)
            res["stage"] = stage
            all_rows.append(res)
            gaps.append(res["gap"])
            print(f"{name:<12} {B:>2} {H:>2} {N:>5} {D:>3} | "
                  f"{res['flash_ms']:>9.3f} {res['torch_ms']:>9.3f} {res['gap']:>5.2f}x | "
                  f"{res['flash_tflops']:>7.2f} {res['torch_tflops']:>7.2f} | {res['max_err']:>8.2e}")

        geomean_gap = math.exp(sum(math.log(g) for g in gaps) / len(gaps))
        print(f"Geomean Gap to Torch ({stage}): {geomean_gap:.2f}x")

    if args.save:
        os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
        with open(args.save, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)
        print(f"\nSaved: {args.save}")


if __name__ == "__main__":
    main()
