#!/usr/bin/env python3
"""Correctness tests for the final Needle CUDA FlashAttention backend.

Checks forward O and LSE, backward dQ/dK/dV against PyTorch's FP32
SDPA MATH reference. Includes awkward tile boundaries, both attention
masks, multiple batch/head pairs, numerical edge cases, unsupported D,
and optional finite-difference gradient checks.

From ~/hw4_extra:
    source ~/needle-env/bin/activate
    export NEEDLE_BACKEND=nd
    export PYTHONPATH="$PWD/python:$PWD/apps"
    python3 -u test_flash_attention_correctness_final.py --quick
    python3 -u test_flash_attention_correctness_final.py
    python3 -u test_flash_attention_correctness_final.py --stress --finite-diff

No CUDA kernel is modified. Requires PyTorch + the compiled Needle extension.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

# Configure Needle backend
os.environ.setdefault("NEEDLE_BACKEND", "nd")

# Resolve project root from tests/test_script_name.py
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

# Verify project structure
if not (ROOT / "python" / "needle").is_dir():
    raise RuntimeError(f"Needle package not found in {ROOT / 'python'}")

# Add project directories to Python import path
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "apps"))

from needle.backend_ndarray import ndarray_backend_cuda as dev

SUPPORTED_D = (16, 32, 64, 128, 256)
DEFAULT_NS = (1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65,
              127, 128, 129, 255, 256, 257, 511, 512, 513)
QUICK_NS = (1, 17, 65, 257, 512, 513)
STRESS_NS = (1023, 1024, 1025, 2048)
METRICS = ("O", "LSE", "dQ", "dK", "dV")


@dataclass(frozen=True)
class Case:
    b: int
    h: int
    n: int
    d: int
    causal: bool
    pattern: str = "random"


class Comparison(NamedTuple):
    max_error: float
    failures: int
    bad_pos: tuple[int, ...] | None
    got_value: float | None
    ref_value: float | None


def to_dev(x: np.ndarray):
    flat = np.ascontiguousarray(x, dtype=np.float32).reshape(-1)
    out = dev.Array(flat.size)
    dev.from_numpy(flat, out)
    return out


def to_numpy(x, shape: tuple[int, ...]) -> np.ndarray:
    strides = []
    step = 1
    for size in reversed(shape):
        strides.insert(0, step)
        step *= size
    return np.array(dev.to_numpy(x, shape, tuple(strides), 0), copy=True)


def make_data(case: Case, seed: int) -> tuple[np.ndarray, ...]:
    # A case's contents don't depend on the order in which tests run.
    code = {"random": 0, "zeros": 1, "constant_v": 2,
            "sharp": 3, "offset": 4}[case.pattern]
    rng = np.random.default_rng(np.random.SeedSequence([
        seed, case.b, case.h, case.n, case.d, int(case.causal), code]))
    shape = (case.b, case.h, case.n, case.d)
    q, k, v, dout = [rng.standard_normal(shape).astype(np.float32)
                      for _ in range(4)]

    if case.pattern == "zeros":
        q.fill(0.0)
        k.fill(0.0)
    elif case.pattern == "constant_v":
        v = np.broadcast_to(v[:, :, :1, :], shape).copy()
    elif case.pattern == "sharp":
        q *= 2.5
        k *= 2.5
    elif case.pattern == "offset":
        q = np.ascontiguousarray(q * 0.25 + 3.0)
        k = np.ascontiguousarray(k * 0.25 + 3.0)

    return q, k, v, dout


def run_needle(arrays: tuple[np.ndarray, ...], case: Case):
    q, k, v, dout = (to_dev(x) for x in arrays)
    shape = (case.b, case.h, case.n, case.d)
    lse_shape = (case.b, case.h, case.n)

    # Sentinels expose incomplete writes to O, LSE, dK, or dV.
    sentinel = np.float32(12345.0)
    out = to_dev(np.full(shape, sentinel, dtype=np.float32))
    lse = to_dev(np.full(lse_shape, sentinel, dtype=np.float32))
    dq = to_dev(np.full(shape, sentinel, dtype=np.float32))
    dk = to_dev(np.full(shape, sentinel, dtype=np.float32))
    dv = to_dev(np.full(shape, sentinel, dtype=np.float32))

    dev.flash_attention_forward(q, k, v, out, lse,
                                case.b, case.h, case.n, case.d, case.causal)
    dev.flash_attention_backward(q, k, v, out, lse, dout, dq, dk, dv,
                                 case.b, case.h, case.n, case.d, case.causal)
    torch.cuda.synchronize()
    return (to_numpy(out, shape), to_numpy(lse, lse_shape),
            to_numpy(dq, shape), to_numpy(dk, shape), to_numpy(dv, shape))


def torch_reference(arrays: tuple[np.ndarray, ...], case: Case):
    q, k, v, dout = [torch.from_numpy(x).to("cuda") for x in arrays]
    q.requires_grad_()
    k.requires_grad_()
    v.requires_grad_()

    # Force the mathematical FP32 backend rather than a hardware-dependent
    # fused SDPA backend. Never use no_grad here: dQ/dK/dV are required.
    with sdpa_kernel(SDPBackend.MATH):
        out = F.scaled_dot_product_attention(q, k, v,
                                              dropout_p=0.0,
                                              is_causal=case.causal)
    dq, dk, dv = torch.autograd.grad(out, (q, k, v), grad_outputs=dout)

    # SDPA only returns O. Independently calculate the per-query natural-log
    # normalizer LSE = log(sum_k exp(Q K^T / sqrt(D) + mask)).
    with torch.no_grad():
        scores = torch.matmul(q, k.transpose(-1, -2)) * (case.d ** -0.5)
        if case.causal:
            upper = torch.ones((case.n, case.n), device="cuda", dtype=torch.bool).triu(1)
            scores.masked_fill_(upper, -torch.inf)
        lse = torch.logsumexp(scores, dim=-1)

    return tuple(x.detach().cpu().numpy() for x in (out, lse, dq, dk, dv))


def compare(got: np.ndarray, ref: np.ndarray, atol: float, rtol: float) -> Comparison:
    ok = np.isclose(got, ref, atol=atol, rtol=rtol, equal_nan=False)
    diff = np.abs(got.astype(np.float64) - ref.astype(np.float64))
    safe_diff = np.where(np.isfinite(diff), diff, np.inf)
    maxerr = float(safe_diff.max())
    failures = int(np.size(ok) - np.count_nonzero(ok))
    if failures:
        # Report the worst tolerance violation, not just the largest diff.
        allowance = atol + rtol * np.abs(ref.astype(np.float64))
        ratio = safe_diff / np.maximum(allowance, 1e-30)
        ratio[~ok] = np.maximum(ratio[~ok], 1.0)
        ratio[ok] = -1.0
        pos = tuple(int(i) for i in np.unravel_index(np.argmax(ratio), got.shape))
        return Comparison(maxerr, failures, pos,
                          float(got[pos]), float(ref[pos]))
    return Comparison(maxerr, 0, None, None, None)


def make_cases(args) -> list[Case]:
    dims = args.dims or list(SUPPORTED_D)
    if any(d not in SUPPORTED_D for d in dims):
        raise ValueError(f"Supported D values are: {SUPPORTED_D}")
    if args.seqs is not None:
        seqs = args.seqs
    elif args.quick:
        seqs = list(QUICK_NS)
    else:
        seqs = list(DEFAULT_NS)
        if args.stress:
            seqs.extend(STRESS_NS)
    if any(n < 1 for n in seqs):
        raise ValueError("All sequence lengths must be positive")
    if args.batch < 1 or args.heads < 1:
        raise ValueError("Batch and head counts must be positive")

    cases = [Case(args.batch, args.heads, n, d, causal)
             for n in sorted(set(seqs)) for d in sorted(set(dims))
             for causal in (False, True)]

    if not args.skip_special:
        # Exercise all B/H indexing; do not run the same cross-head shapes
        # for every N/D in order to keep the suite manageable.
        multi_ns = (17, 257) if args.quick else (17, 65, 257)
        multi_ds = (16, 256) if args.quick else (16, 64, 128, 256)
        if args.seqs is not None:
            multi_ns = tuple(n for n in multi_ns if n in seqs)
        if args.dims is not None:
            multi_ds = tuple(d for d in multi_ds if d in dims)
        for n in multi_ns:
            for d in multi_ds:
                for causal in (False, True):
                    cases.append(Case(2, 3, n, d, causal, "random"))

        # Mathematical edge cases: uniform softmax, output independent of
        # attention weights, saturated softmax, and large but finite logits.
        special_cases = (
            (("zeros", (1, 17), (16, 256)),
             ("constant_v", (17,), (128,)),
             ("sharp", (17,), (256,)),
             ("offset", (17,), (256,)))
            if args.quick else
            (("zeros", (1, 17, 65, 257), (16, 64, 128, 256)),
             ("constant_v", (17, 65), (16, 128, 256)),
             ("sharp", (17, 65, 257), (64, 256)),
             ("offset", (17, 65), (16, 256)))
        )
        for pattern, ns, ds in special_cases:
            for n in ns:
                if args.seqs is not None and n not in seqs:
                    continue
                for d in ds:
                    if args.dims is not None and d not in dims:
                        continue
                    for causal in (False, True):
                        cases.append(Case(1, 2, n, d, causal, pattern))

    return list(dict.fromkeys(cases))


def check_rejection(d: int) -> None:
    n, b, h = 17, 1, 2
    x = dev.Array(b * h * n * d)
    o = dev.Array(b * h * n * d)
    lse = dev.Array(b * h * n)
    dq, dk, dv = (dev.Array(b * h * n * d) for _ in range(3))
    for op, call in (
        ("forward", lambda: dev.flash_attention_forward(x, x, x, o, lse,
                                                          b, h, n, d, False)),
        ("backward", lambda: dev.flash_attention_backward(
            x, x, x, o, lse, x, dq, dk, dv, b, h, n, d, False)),
    ):
        try:
            call()
        except RuntimeError:
            continue
        raise AssertionError(f"Unsupported D={d}: {op} did not reject")


def needle_objective(arrays: tuple[np.ndarray, ...], case: Case) -> float:
    """Scalar L = <FlashAttention(Q,K,V), dO> for finite differences."""
    q, k, v, dout = arrays
    qd, kd, vd = (to_dev(x) for x in (q, k, v))
    o = dev.Array(q.size)
    lse = dev.Array(case.b * case.h * case.n)
    dev.flash_attention_forward(qd, kd, vd, o, lse,
                                case.b, case.h, case.n, case.d, case.causal)
    torch.cuda.synchronize()
    return float(np.sum(to_numpy(o, q.shape).astype(np.float64) *
                        dout.astype(np.float64)))


def finite_difference_check(seed: int, atol: float = 1e-2, rtol: float = 3e-2):
    """Compare CUDA backward to directional derivatives of CUDA forward.

    This test does not use PyTorch to compute the expected derivatives.
    """
    details = []
    for n, d in ((7, 16), (17, 64)):
        for causal in (False, True):
            case = Case(1, 1, n, d, causal)
            arrays = make_data(case, seed)
            # Moderate scores improve finite-difference numerical stability.
            arrays = tuple(np.ascontiguousarray(x * 0.5) if i < 3 else x
                           for i, x in enumerate(arrays))
            result = run_needle(arrays, case)
            rng = np.random.default_rng(np.random.SeedSequence([seed, n, d, int(causal), 999]))
            for i, label in enumerate(("Q", "K", "V")):
                direction = rng.standard_normal(arrays[i].shape).astype(np.float32)
                direction /= np.linalg.norm(direction)
                analytic = float(np.sum(result[2 + i].astype(np.float64) *
                                        direction.astype(np.float64)))
                step = 0.05
                plus = list(arrays)
                minus = list(arrays)
                plus[i] = np.ascontiguousarray(arrays[i] + step * direction)
                minus[i] = np.ascontiguousarray(arrays[i] - step * direction)
                numeric = (needle_objective(tuple(plus), case) -
                           needle_objective(tuple(minus), case)) / (2.0 * step)
                passed = math.isclose(numeric, analytic, abs_tol=atol, rel_tol=rtol)
                details.append((case, label, analytic, numeric, passed))
    return details


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true", help="Fewer sequence lengths; still runs edge cases")
    p.add_argument("--stress", action="store_true", help="Also check N=1023,1024,1025,2048")
    p.add_argument("--seqs", nargs="+", type=int, default=None, help="Override main-grid sequence lengths")
    p.add_argument("--dims", nargs="+", type=int, default=None, help="Override main-grid head dimensions")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--heads", type=int, default=2)
    p.add_argument("--seed", type=int, default=20261207)
    p.add_argument("--atol", type=float, default=2e-3, help="Absolute tolerance for O, dQ, dK, dV")
    p.add_argument("--rtol", type=float, default=2e-3, help="Relative tolerance for O, dQ, dK, dV")
    p.add_argument("--lse-atol", type=float, default=2e-3)
    p.add_argument("--lse-rtol", type=float, default=2e-4)
    p.add_argument("--skip-special", action="store_true", help="Skip extra multihead and special-input tests")
    p.add_argument("--skip-negative", action="store_true", help="Skip unsupported-D rejection tests")
    p.add_argument("--finite-diff", action="store_true", help="Also check gradients via numerical differences")
    p.add_argument("--fail-fast", action="store_true")
    p.add_argument("--out", default="benchmarks/flash_correctness_final.csv")
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required. Run this on the GPU machine.")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cases = make_cases(args)
    print(f"GPU: {torch.cuda.get_device_name(0)} | FP32 | B={args.batch} H={args.heads}")
    print("Reference: PyTorch SDPA MATH; testing O, LSE, dQ, dK, dV")
    print(f"Cases: {len(cases)} | atol={args.atol:g} rtol={args.rtol:g}")
    print("-" * 112)
    print(f"{'#':>4} {'B':>2} {'H':>2} {'N':>5} {'D':>3} {'causal':>6} {'input':>11} "
          f"{'O err':>10} {'LSE err':>10} {'dQ err':>10} {'dK err':>10} {'dV err':>10} {'result':>6}")
    print("-" * 112)

    rows = []
    failures = []
    for index, case in enumerate(cases, 1):
        status = "PASS"
        errs = [math.nan] * len(METRICS)
        bad = []
        try:
            arrays = make_data(case, args.seed)
            actual = run_needle(arrays, case)
            expected = torch_reference(arrays, case)
            for j, (name, got, ref) in enumerate(zip(METRICS, actual, expected)):
                atol = args.lse_atol if name == "LSE" else args.atol
                rtol = args.lse_rtol if name == "LSE" else args.rtol
                comp = compare(got, ref, atol, rtol)
                errs[j] = comp.max_error
                if comp.failures:
                    status = "FAIL"
                    bad.append((name, comp))
        except Exception as exc:
            status = "ERROR"
            bad.append(("exception", f"{type(exc).__name__}: {exc}"))

        row = dict(index=index, B=case.b, H=case.h, N=case.n, D=case.d,
                   causal=case.causal, input=case.pattern, status=status,
                   **{f"max_abs_{name}": err for name, err in zip(METRICS, errs)})
        rows.append(row)
        print(f"{index:4d} {case.b:2d} {case.h:2d} {case.n:5d} {case.d:3d} "
              f"{str(case.causal):>6} {case.pattern:>11} "
              + " ".join(f"{e:10.2e}" for e in errs)
              + f" {status:>6}", flush=True)
        if status != "PASS":
            failures.append((case, bad))
            for name, detail in bad:
                if isinstance(detail, Comparison):
                    print(f"      {name}: {detail.failures} failing elements; "
                          f"worst index={detail.bad_pos}, "
                          f"Needle={detail.got_value}, Torch={detail.ref_value}",
                          flush=True)
                else:
                    print(f"      {name}: {detail}", flush=True)
            if args.fail_fast:
                break

    outpath = ROOT / args.out
    outpath.parent.mkdir(parents=True, exist_ok=True)
    with outpath.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    negative_count = 0
    if not args.skip_negative:
        print("\nUnsupported-head-dimension rejection tests:")
        for d in (8, 24, 48, 65, 80, 96, 129, 257):
            try:
                check_rejection(d)
                print(f"  D={d:<3} PASS (forward and backward reject)")
            except Exception as exc:
                print(f"  D={d:<3} FAIL: {exc}")
                failures.append((f"invalid-D={d}", str(exc)))
            negative_count += 1

    fd_count = 0
    if args.finite_diff:
        print("\nFinite-difference gradient checks (Needle forward versus Needle backward):")
        for case, name, analytic, numeric, passed in finite_difference_check(args.seed):
            print(f"  N={case.n:<3} D={case.d:<3} causal={str(case.causal):5} "
                  f"d{name}: backward={analytic: .6e} finite-diff={numeric: .6e} "
                  f"{'PASS' if passed else 'FAIL'}")
            fd_count += 1
            if not passed:
                failures.append((case, f"finite-difference d{name}"))

    n_passed = sum(row["status"] == "PASS" for row in rows)
    print("\n" + "=" * 70)
    print(f"Tensor comparisons: {n_passed}/{len(rows)} PASS")
    print(f"Negative-D tests:   {negative_count} run")
    print(f"Finite differences: {fd_count} run")
    print(f"CSV: {outpath}")
    print(f"OVERALL: {'FAIL' if failures else 'PASS'}")
    print("=" * 70)
    return 1 if failures else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
