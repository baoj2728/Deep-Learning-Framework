#!/usr/bin/env python3
"""Compare Needle naive attention, Needle FlashAttention, and PyTorch SDPA.

Retains bench_dev.py's --stage, --preset, --compare, and --save interface.
All implementations use the same FP32 Q/K/V/dO inputs, batch and head counts.

Examples (run from the Needle project directory):
    python3 -u tests/bench_dev_with_naive.py --stage both --preset full \
        --save benchmarks/attention_three_way.csv
    python3 -u tests/bench_dev_with_naive.py --stage fwd --preset focus \
        --compare benchmarks/base_fwd.csv --save benchmarks/new_fwd.csv

Timings:
  Forward: no autograd tracking for Needle naive and PyTorch; direct CUDA for Flash.
  Backward: precomputed forward output/graph, excluded from timed interval.
            Needle naive uses Needle autograd; PyTorch SDPA uses torch autograd;
            Needle Flash calls its direct CUDA backward kernel.
  Input transfers, allocation of Q/K/V, and reference checks are not timed.
  PyTorch SDPA uses AUTO dispatch (not necessarily FlashAttention).
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

HERE = Path(__file__).resolve().parent
ROOT = HERE if (HERE / "python" / "needle").is_dir() else HERE.parent
sys.path.insert(0, str(ROOT / "python"))

import needle as ndl
from needle import ops
from needle.backend_ndarray import ndarray_backend_cuda as dev

PRESETS = {
    "quick": ([512, 1024, 2048], [128, 256]),
    "focus": ([512, 1024, 2048], [64, 128, 256]),
    "full": ([64, 128, 256, 512, 1024, 2048], [16, 32, 64, 128, 256]),
}
SUPPORTED_D = (16, 32, 64, 128, 256)


def to_dev(x: np.ndarray):
    x = np.ascontiguousarray(x, dtype=np.float32)
    result = dev.Array(x.size)
    dev.from_numpy(x.ravel(), result)
    return result


def to_numpy(x, shape):
    strides, stride = [], 1
    for size in reversed(shape):
        strides.insert(0, stride)
        stride *= size
    return np.array(dev.to_numpy(x, shape, tuple(strides), 0), copy=True)


def median_gpu_ms(fn, warmup: int, repeats: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    timings = []
    for _ in range(repeats):
        start.record()
        fn()
        end.record()
        end.synchronize()
        timings.append(start.elapsed_time(end))
    return float(np.median(timings))


def torch_times(arrays, causal: bool, stage: str, warmup: int, repeats: int):
    q, k, v = [torch.tensor(x, device="cuda", requires_grad=(stage != "fwd"))
               for x in arrays[:3]]
    dout = torch.tensor(arrays[3], device="cuda")

    tf, tb = math.nan, math.nan
    if stage in ("fwd", "both"):
        def fwd():
            with torch.no_grad():
                return F.scaled_dot_product_attention(
                    q, k, v, dropout_p=0.0, is_causal=causal
                )
        tf = median_gpu_ms(fwd, warmup, repeats)

    if stage in ("bwd", "both"):
        # Build a fresh graph BEFORE timing each backward pass.
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        timings = []
        for i in range(warmup + repeats):
            out = F.scaled_dot_product_attention(
                q, k, v, dropout_p=0.0, is_causal=causal
            )
            torch.cuda.synchronize()
            start.record()
            torch.autograd.grad(out, (q, k, v), grad_outputs=dout)
            end.record()
            end.synchronize()
            if i >= warmup:
                timings.append(start.elapsed_time(end))
        tb = float(np.median(timings))
    return tf, tb


def naive_head(q, k, v, mask):
    """Unfused Needle attention using standard Needle ops for one head."""
    n, d = q.shape
    scores = (q @ k.transpose()) * (d ** -0.5)
    if mask is not None:
        scores = scores + mask

    # Shift softmax logits by a DETACHED row maximum for numerical stability.
    rowmax = ndl.Tensor.make_const(
        scores.realize_cached_data().max(axis=1), requires_grad=False
    )
    rowmax = rowmax.reshape((n, 1)).broadcast_to((n, n))
    exps = ops.exp(scores - rowmax)
    denom = exps.sum(axes=(1,)).reshape((n, 1)).broadcast_to((n, n))
    return (exps / denom) @ v


def make_naive_inputs(arrays, batch, heads, n, d, causal, needs_grad):
    device = ndl.cuda()
    shaped = [x.reshape((batch * heads, n, d)) for x in arrays]
    tensors = [
        tuple(ndl.Tensor(shaped[j][h], device=device, dtype="float32",
                         requires_grad=needs_grad) for j in range(3))
        for h in range(batch * heads)
    ]
    dout = [
        ndl.Tensor(shaped[3][h], device=device, dtype="float32", requires_grad=False)
        for h in range(batch * heads)
    ]
    mask = None
    if causal:
        mask_np = np.triu(np.ones((n, n), dtype=np.float32), k=1) * -1e9
        mask = ndl.Tensor(mask_np, device=device, dtype="float32", requires_grad=False)
    return tensors, dout, mask


def naive_times(arrays, batch, heads, n, d, causal, stage, warmup, repeats):
    nf, nb = math.nan, math.nan
    if stage in ("fwd", "both"):
        inputs, _, mask = make_naive_inputs(
            arrays, batch, heads, n, d, causal, needs_grad=False
        )
        def fwd():
            return [naive_head(q, k, v, mask) for q, k, v in inputs]
        nf = median_gpu_ms(fwd, warmup, repeats)

    if stage in ("bwd", "both"):
        inputs, upstream, mask = make_naive_inputs(
            arrays, batch, heads, n, d, causal, needs_grad=True
        )
        # As with PyTorch, construct the graph outside each timed interval.
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        timings = []
        for i in range(warmup + repeats):
            outputs = [naive_head(q, k, v, mask) for q, k, v in inputs]
            torch.cuda.synchronize()
            # Don't keep accumulating gradients in the leaf tensors across runs.
            for q, k, v in inputs:
                q.grad = k.grad = v.grad = None
            start.record()
            for out, dout in zip(outputs, upstream):
                out.backward(dout)
            end.record()
            end.synchronize()
            if i >= warmup:
                timings.append(start.elapsed_time(end))
        nb = float(np.median(timings))
    return nf, nb


def check_correctness(arrays, shape, causal, stage, outputs, atol, rtol):
    q, k, v = [torch.tensor(x, device="cuda", requires_grad=(stage != "fwd"))
               for x in arrays[:3]]
    dout = torch.tensor(arrays[3], device="cuda")
    with sdpa_kernel(SDPBackend.MATH):
        ref = F.scaled_dot_product_attention(
            q, k, v, dropout_p=0.0, is_causal=causal
        )
    expected = [ref.detach().cpu().numpy()]
    actual = [to_numpy(outputs[0], shape)]
    if stage in ("bwd", "both"):
        gradients = torch.autograd.grad(ref, (q, k, v), grad_outputs=dout)
        expected.extend(g.detach().cpu().numpy() for g in gradients)
        actual.extend(to_numpy(x, shape) for x in outputs[1:])
    maxerr = max(float(np.max(np.abs(a - b))) for a, b in zip(actual, expected))
    ok = all(np.allclose(a, b, atol=atol, rtol=rtol)
             for a, b in zip(actual, expected))
    return ok, maxerr


def load_baseline(path: Path | None) -> dict:
    if path is None:
        return {}
    if not path.exists():
        raise FileNotFoundError(f"Baseline CSV not found: {path}")
    baseline = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            key = (row["causal"].lower() == "true", int(row["N"]), int(row["D"]))
            baseline[key] = row
    return baseline


def save_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Preserve legacy columns so existing --compare CSV files still work.
    fields = ["causal", "N", "D",
              "flash_fwd_ms", "naive_fwd_ms", "torch_fwd_ms",
              "speedup_naive_fwd_x", "gap_fwd_x",
              "flash_bwd_ms", "naive_bwd_ms", "torch_bwd_ms",
              "speedup_naive_bwd_x", "gap_bwd_x", "max_err"]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def format_ms(x):
    return f"{x:.3f}" if math.isfinite(x) else "—"


def format_ratio(x):
    return f"{x:.2f}x" if math.isfinite(x) else "—"


def geo_mean(values):
    vals = [v for v in values if math.isfinite(v) and v > 0]
    return math.exp(float(np.mean(np.log(vals)))) if vals else math.nan


def print_table(rows: list[dict], stage: str, baseline: dict):
    has_base = bool(baseline)
    header = (
        f"{'C':>1} {'N':>5} {'D':>3} | {'Naive':>9} {'Flash':>9} {'SDPA':>9}"
        f" | {'vs Naive':>9} {'vs SDPA':>9}"
    )
    if has_base:
        header += f" | {'OldFlash':>9} {'vs Old':>9}"
    header += f" | {'MaxErr':>9}"

    print(f"\n{'FORWARD' if stage == 'fwd' else 'BACKWARD'} (ms; lower is better)")
    print(header)
    print("-" * len(header))
    old_ratios = []
    for row in rows:
        f = row[f"flash_{stage}_ms"]
        n = row[f"naive_{stage}_ms"]
        t = row[f"torch_{stage}_ms"]
        causal = "Y" if row["causal"] else "N"
        s = (f"{causal:>1} {row['N']:>5} {row['D']:>3} | "
             f"{format_ms(n):>9} {format_ms(f):>9} {format_ms(t):>9}"
             f" | {format_ratio(row[f'speedup_naive_{stage}_x']):>9}"
             f" {format_ratio(row[f'gap_{stage}_x']):>9}")
        if has_base:
            prev = baseline.get((row["causal"], row["N"], row["D"]))
            old = float(prev[f"flash_{stage}_ms"]) if prev and prev.get(f"flash_{stage}_ms") else math.nan
            ratio = old / f if math.isfinite(old) and f > 0 else math.nan
            if math.isfinite(ratio):
                old_ratios.append(ratio)
            s += f" | {format_ms(old):>9} {format_ratio(ratio):>9}"
        s += f" | {row['max_err']:>9.2e}"
        print(s)
    gm_naive = geo_mean([r[f"speedup_naive_{stage}_x"] for r in rows])
    gm_torch = geo_mean([r[f"gap_{stage}_x"] for r in rows])
    summary = (f"Geomean: Flash vs Needle naive {format_ratio(gm_naive)} speedup | "
               f"Flash / PyTorch SDPA {format_ratio(gm_torch)} latency ratio")
    if has_base:
        summary += f" | New Flash vs old Flash {format_ratio(geo_mean(old_ratios))} speedup"
    print(summary)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("fwd", "bwd", "both"), default="both")
    ap.add_argument("--preset", choices=tuple(PRESETS.keys()), default="focus")
    ap.add_argument("--seqs", nargs="+", type=int, default=None)
    ap.add_argument("--dims", nargs="+", type=int, default=None)
    ap.add_argument("--causal", choices=("both", "true", "false"), default="both")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--heads", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=15)
    ap.add_argument("--naive-warmup", type=int, default=1)
    ap.add_argument("--naive-repeats", type=int, default=3)
    ap.add_argument("--skip-naive", action="store_true",
                    help="Skip slow naive Needle timing")
    ap.add_argument("--atol", type=float, default=2e-3)
    ap.add_argument("--rtol", type=float, default=2e-3)
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--save", type=Path, default=None)
    ap.add_argument("--compare", type=Path, default=None)
    args = ap.parse_args()

    seqs, dims = PRESETS[args.preset]
    seqs = args.seqs if args.seqs is not None else seqs
    dims = args.dims if args.dims is not None else dims
    if not seqs or any(n <= 0 for n in seqs):
        ap.error("All sequence lengths must be positive")
    if not dims or any(d not in SUPPORTED_D for d in dims):
        ap.error(f"Supported D values: {SUPPORTED_D}")
    if args.batch <= 0 or args.heads <= 0:
        ap.error("Batch and heads must be positive")
    if args.repeats <= 0 or args.naive_repeats <= 0:
        ap.error("Repeat counts must be positive")
    if args.warmup < 0 or args.naive_warmup < 0:
        ap.error("Warmup counts must be nonnegative")
    if not torch.cuda.is_available() or not ndl.cuda().enabled():
        ap.error("Both PyTorch and Needle must have a working CUDA device")

    torch.backends.cuda.matmul.allow_tf32 = False
    modes = [False, True] if args.causal == "both" else [args.causal == "true"]
    baseline = load_baseline(args.compare)
    rng = np.random.default_rng(42)
    rows = []
    for causal in modes:
        subrows = []
        for n in seqs:
            for d in dims:
                shape = (args.batch, args.heads, n, d)
                arrays = [rng.standard_normal(shape).astype(np.float32) for _ in range(4)]
                q, k, v, dout = [to_dev(x) for x in arrays]
                out = dev.Array(math.prod(shape))
                lse = dev.Array(args.batch * args.heads * n)
                dq, dk, dv = [dev.Array(math.prod(shape)) for _ in range(3)]

                def flash_fwd():
                    dev.flash_attention_forward(q, k, v, out, lse,
                                                args.batch, args.heads, n, d, causal)

                def flash_bwd():
                    dev.flash_attention_backward(q, k, v, out, lse, dout,
                                                 dq, dk, dv, args.batch, args.heads,
                                                 n, d, causal)

                flash_fwd()
                if args.stage in ("bwd", "both"):
                    flash_bwd()
                torch.cuda.synchronize()

                maxerr = math.nan
                if not args.no_check:
                    correct, maxerr = check_correctness(
                        arrays, shape, causal, args.stage,
                        (out, dq, dk, dv), args.atol, args.rtol
                    )
                    if not correct:
                        raise RuntimeError(
                            f"Flash correctness FAILED: N={n} D={d} "
                            f"causal={causal} maxerr={maxerr:.4g}"
                        )

                ff = median_gpu_ms(flash_fwd, args.warmup, args.repeats) \
                    if args.stage in ("fwd", "both") else math.nan
                fb = math.nan
                if args.stage in ("bwd", "both"):
                    flash_fwd()
                    torch.cuda.synchronize()
                    fb = median_gpu_ms(flash_bwd, args.warmup, args.repeats)

                nf, nb = math.nan, math.nan
                if not args.skip_naive:
                    nf, nb = naive_times(arrays, args.batch, args.heads, n, d,
                                         causal, args.stage, args.naive_warmup,
                                         args.naive_repeats)

                tf, tb = torch_times(arrays, causal, args.stage,
                                     args.warmup, args.repeats)
                row = {
                    "causal": causal, "N": n, "D": d,
                    "flash_fwd_ms": ff, "naive_fwd_ms": nf, "torch_fwd_ms": tf,
                    "speedup_naive_fwd_x": nf / ff if ff > 0 else math.nan,
                    "gap_fwd_x": ff / tf if tf > 0 else math.nan,
                    "flash_bwd_ms": fb, "naive_bwd_ms": nb, "torch_bwd_ms": tb,
                    "speedup_naive_bwd_x": nb / fb if fb > 0 else math.nan,
                    "gap_bwd_x": fb / tb if tb > 0 else math.nan,
                    "max_err": maxerr,
                }
                rows.append(row)
                subrows.append(row)
                if args.save:
                    save_csv(args.save, rows)

        print(f"\n{'CAUSAL' if causal else 'NONCAUSAL'}")
        print("=" * 95)
        if args.stage in ("fwd", "both"):
            print_table(subrows, "fwd", baseline)
        if args.stage in ("bwd", "both"):
            print_table(subrows, "bwd", baseline)



if __name__ == "__main__":
    main()
