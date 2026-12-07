#!/usr/bin/env python3
"""Iterative FlashAttention benchmark with baseline A/B diffing.

Examples:
  # 1. Capture baseline before editing
  python3 bench_dev.py --stage fwd --preset focus --save benchmarks/base_fwd.csv

  # 2. After applying an optimization & rebuilding, compare against baseline
  python3 bench_dev.py --stage fwd --preset focus --compare benchmarks/base_fwd.csv --save benchmarks/a1_fwd.csv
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
from needle.backend_ndarray import ndarray_backend_cuda as dev

PRESETS = {
    "quick": ([512, 1024, 2048], [128, 256]),
    "focus": ([512, 1024, 2048], [64, 128, 256]),
    "full":  ([128, 256, 512, 1024, 2048], [16, 32, 64, 128, 256]),
}


def to_dev(x: np.ndarray):
    x = np.ascontiguousarray(x, dtype=np.float32)
    out = dev.Array(x.size)
    dev.from_numpy(x.ravel(), out)
    return out


def to_numpy(x, shape):
    strides, stride = [], 1
    for s in reversed(shape):
        strides.insert(0, stride)
        stride *= s
    return np.array(dev.to_numpy(x, shape, tuple(strides), 0), copy=True)


def median_gpu_ms(fn, warmup: int, repeats: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(repeats):
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return float(np.median(samples))


def torch_times(arrays, causal: bool, stage: str, warmup: int, repeats: int):
    q, k, v = [torch.tensor(x, device="cuda", requires_grad=(stage != "fwd"))
               for x in arrays[:3]]
    dout = torch.tensor(arrays[3], device="cuda")

    tf, tb = math.nan, math.nan
    if stage in ("fwd", "both"):
        def fwd():
            with torch.no_grad():
                return F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=causal)
        tf = median_gpu_ms(fwd, warmup, repeats)

    if stage in ("bwd", "both"):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        samples = []
        for i in range(warmup + repeats):
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=causal)
            torch.cuda.synchronize()
            start.record()
            torch.autograd.grad(out, (q, k, v), grad_outputs=dout)
            end.record()
            end.synchronize()
            if i >= warmup:
                samples.append(start.elapsed_time(end))
        tb = float(np.median(samples))
    return tf, tb


def check_correctness(arrays, shape, causal: bool, stage: str, outputs, atol: float, rtol: float):
    q, k, v = [torch.tensor(x, device="cuda", requires_grad=(stage != "fwd"))
               for x in arrays[:3]]
    dout = torch.tensor(arrays[3], device="cuda")
    with sdpa_kernel(SDPBackend.MATH):
        ref = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=causal)
    expected = [ref.detach().cpu().numpy()]
    actual = [to_numpy(outputs[0], shape)]
    if stage in ("bwd", "both"):
        grads = torch.autograd.grad(ref, (q, k, v), grad_outputs=dout)
        expected += [g.detach().cpu().numpy() for g in grads]
        actual += [to_numpy(x, shape) for x in outputs[1:]]
    maxerr = max(float(np.max(np.abs(a - b))) for a, b in zip(actual, expected))
    ok = all(np.allclose(a, b, atol=atol, rtol=rtol) for a, b in zip(actual, expected))
    return ok, maxerr


def load_baseline(path: Path) -> dict:
    if not path or not path.exists():
        return {}
    out = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            key = (row["causal"] == "True", int(row["N"]), int(row["D"]))
            out[key] = row
    return out


def save_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["causal", "N", "D", "flash_fwd_ms", "torch_fwd_ms", "gap_fwd_x",
              "flash_bwd_ms", "torch_bwd_ms", "gap_bwd_x", "max_err"]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def print_table(rows: list[dict], stage: str, base: dict):
    key_f = f"flash_{stage}_ms"
    key_t = f"torch_{stage}_ms"
    key_g = f"gap_{stage}_x"
    has_base = bool(base)

    hdr = f"{'C':>1} {'N':>4} {'D':>3} | {'Flash':>8} {'Torch':>8} {'Gap':>7}"
    if has_base:
        hdr += f" | {'Base':>8} {'vs Base':>8}"
    hdr += f" | {'MaxErr':>8}"
    print(f"\n--- {stage.upper()} (ms; Gap = Flash/Torch; vs Base = Base/Flash >1x faster) ---")
    print(hdr)
    print("-" * len(hdr))

    gaps, speedups = [], []
    for r in rows:
        ff, tf, gap = r[key_f], r[key_t], r[key_g]
        gaps.append(gap)
        c_tag = "T" if r["causal"] else "F"
        line = f"{c_tag:>1} {r['N']:>4} {r['D']:>3} | {ff:>8.3f} {tf:>8.3f} {gap:>6.2f}x"
        if has_base:
            b = base.get((r["causal"], r["N"], r["D"]))
            if b and b.get(key_f) and math.isfinite(float(b[key_f])):
                bf = float(b[key_f])
                sp = bf / ff
                speedups.append(sp)
                line += f" | {bf:>8.3f} {sp:>7.2f}x"
            else:
                line += f" | {'—':>8} {'—':>8}"
        line += f" | {r['max_err']:>8.2e}"
        print(line)

    gm_gap = math.exp(float(np.mean(np.log(gaps))))
    summary = f"Geomean Gap to Torch ({stage}): {gm_gap:.2f}x"
    if speedups:
        gm_sp = math.exp(float(np.mean(np.log(speedups))))
        summary += f"  |  Geomean vs Base: {gm_sp:.2f}x"
    print(summary)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("fwd", "bwd", "both"), default="both")
    ap.add_argument("--preset", choices=tuple(PRESETS.keys()), default="focus")
    ap.add_argument("--seqs", nargs="+", type=int, default=None)
    ap.add_argument("--dims", nargs="+", type=int, default=None)
    ap.add_argument("--causal", choices=("both", "true", "false"), default="both")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--heads", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=15)
    ap.add_argument("--atol", type=float, default=2e-3)
    ap.add_argument("--rtol", type=float, default=2e-3)
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--save", type=Path, default=None)
    ap.add_argument("--compare", type=Path, default=None)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    seqs, dims = PRESETS[args.preset]
    seqs = args.seqs or seqs
    dims = args.dims or dims
    modes = [False, True] if args.causal == "both" else [args.causal == "true"]
    base = load_baseline(args.compare) if args.compare else {}
    rng = np.random.default_rng(42)

    print(f"GPU: {torch.cuda.get_device_name(0)} | B={args.batch} H={args.heads} | stage={args.stage}")
    rows = []
    for causal in modes:
        for n in seqs:
            for d in dims:
                shape = (args.batch, args.heads, n, d)
                arrays = [rng.standard_normal(shape).astype(np.float32) for _ in range(4)]
                q, k, v, dout = [to_dev(x) for x in arrays]
                out, lse = dev.Array(math.prod(shape)), dev.Array(args.batch * args.heads * n)
                dq, dk, dv = [dev.Array(math.prod(shape)) for _ in range(3)]

                def run_fwd():
                    dev.flash_attention_forward(q, k, v, out, lse, args.batch, args.heads, n, d, causal)

                def run_bwd():
                    dev.flash_attention_backward(q, k, v, out, lse, dout, dq, dk, dv,
                                                 args.batch, args.heads, n, d, causal)

                run_fwd()
                if args.stage in ("bwd", "both"):
                    run_bwd()
                torch.cuda.synchronize()

                maxerr = math.nan
                if not args.no_check:
                    ok, maxerr = check_correctness(arrays, shape, causal, args.stage,
                                                   (out, dq, dk, dv), args.atol, args.rtol)
                    if not ok:
                        raise RuntimeError(f"FAIL N={n} D={d} causal={causal} maxerr={maxerr:.3g}")

                ff = median_gpu_ms(run_fwd, args.warmup, args.repeats) if args.stage in ("fwd", "both") else math.nan
                if args.stage in ("bwd", "both"):
                    run_fwd()
                    torch.cuda.synchronize()
                    fb = median_gpu_ms(run_bwd, args.warmup, args.repeats)
                else:
                    fb = math.nan

                tf, tb = torch_times(arrays, causal, args.stage, args.warmup, args.repeats)
                rows.append({
                    "causal": causal, "N": n, "D": d,
                    "flash_fwd_ms": ff, "torch_fwd_ms": tf, "gap_fwd_x": ff / tf,
                    "flash_bwd_ms": fb, "torch_bwd_ms": tb, "gap_bwd_x": fb / tb,
                    "max_err": maxerr,
                })

    if args.stage in ("fwd", "both"):
        print_table(rows, "fwd", base)
    if args.stage in ("bwd", "both"):
        print_table(rows, "bwd", base)
    if args.save:
        save_csv(args.save, rows)
        print(f"\nSaved: {args.save}")


if __name__ == "__main__":
    main()
