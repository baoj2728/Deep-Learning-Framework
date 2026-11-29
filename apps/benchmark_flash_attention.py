"""Benchmark FlashAttention in Needle against the baseline kernels and nn.MultiHeadAttention.

Measures forward and forward+backward latency (median of --runs after --warmup) and peak GPU
memory for N = 128..8192, runs a block-size sweep over the precompiled kernel configs, and
(with --max-n) finds the longest sequence length that fits in GPU memory for each method.
Out-of-memory is recorded as a data point. Results go to apps/results/flash_attention/.

Run from the repo root after `make`:
    python apps/benchmark_flash_attention.py
    python apps/benchmark_flash_attention.py --skip-scaling --skip-sweep --max-n
"""
import argparse
import contextlib
import csv
import ctypes
import gc
import math
import os
import platform
import statistics
import sys
import time
import weakref

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))

import numpy as np

import needle as ndl
from needle import backend_ndarray as nd

DEV = ndl.cuda()
MB = 1024 * 1024

METHODS = ["flash_op", "flash_kernel", "baseline", "mha"]
FWD_CONFIGS = [(16, 32, 128), (32, 32, 128), (32, 32, 256), (32, 64, 128), (64, 32, 128), (64, 32, 256)]
BWD_CONFIGS = [
    (32, 32, 4, 4, 128), (16, 32, 4, 4, 128), (32, 32, 2, 4, 128), (32, 32, 4, 2, 128),
    (32, 32, 8, 4, 128), (32, 32, 4, 8, 128), (32, 32, 4, 4, 64), (32, 32, 4, 4, 256),
]
DEFAULT_FWD = (32, 32, 128)
DEFAULT_BWD = (32, 32, 4, 4, 128, False)


class CudaDriver:
    def __init__(self):
        name = "nvcuda.dll" if platform.system() == "Windows" else "libcuda.so.1"
        self.lib = ctypes.WinDLL(name) if platform.system() == "Windows" else ctypes.CDLL(name)
        DEV.Array(1)

    def sync(self):
        rc = self.lib.cuCtxSynchronize()
        if rc != 0:
            raise RuntimeError(f"cuCtxSynchronize failed with CUresult {rc}")

    def mem_info(self):
        free, total = ctypes.c_size_t(), ctypes.c_size_t()
        rc = self.lib.cuMemGetInfo_v2(ctypes.byref(free), ctypes.byref(total))
        if rc != 0:
            raise RuntimeError(f"cuMemGetInfo failed with CUresult {rc}")
        return free.value, total.value

    def device_name(self):
        dev, buf = ctypes.c_int(), ctypes.create_string_buffer(256)
        self.lib.cuCtxGetDevice(ctypes.byref(dev))
        self.lib.cuDeviceGetName(buf, 256, dev)
        return buf.value.decode()


class AllocTracker:

    def __init__(self, cap_bytes=None):
        self.mod = DEV.mod
        self.orig = self.mod.Array
        self.cap = cap_bytes
        self.live = 0
        self.peak = 0

    def _free(self, nbytes):
        self.live -= nbytes

    def install(self):
        orig, tracker = self.orig, self

        def Array(size):
            nbytes = int(size) * 4
            if tracker.cap is not None and tracker.live + nbytes > tracker.cap:
                raise RuntimeError("out of memory (exceeds --mem-cap-mb)")
            arr = orig(size)
            tracker.live += nbytes
            tracker.peak = max(tracker.peak, tracker.live)
            weakref.finalize(arr, tracker._free, nbytes)
            return arr

        self.mod.Array = Array

    def reset_peak(self):
        self.peak = self.live


DRV = None
TRACKER = None


def make_arrays(B, H, N, D, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.standard_normal((B, H, N, D)).astype(np.float32) for _ in range(4)]


def build_tensor_method(method, q, k, v, do, causal, backward):
    tq, tk, tv = (ndl.Tensor(x, device=DEV, dtype="float32", requires_grad=backward) for x in (q, k, v))
    tdo = ndl.Tensor(do, device=DEV, dtype="float32", requires_grad=False) if backward else None
    if method == "flash_op":
        forward = lambda: ndl.ops.flash_attention(tq, tk, tv, causal=causal)
    else:
        mha = ndl.nn.MultiHeadAttention(causal=causal, device=DEV)
        forward = lambda: mha(tq, tk, tv)[0]

    def fn():
        out = forward()
        if not backward:
            return out
        out.backward(tdo)
        return out, tq.grad, tk.grad, tv.grad

    def cleanup():
        for t in (tq, tk, tv):
            t.grad = None

    return fn, cleanup, (tq, tk, tv, tdo)


def build_kernel_method(method, q, k, v, do, causal, backward,
                        fwd_cfg=DEFAULT_FWD, bwd_cfg=DEFAULT_BWD, bwd_only=False):
    B, H, N, D = q.shape
    aq, ak, av = (nd.array(x, device=DEV).compact() for x in (q, k, v))
    ado = nd.array(do, device=DEV).compact() if (backward or bwd_only) else None
    if method == "baseline":
        f_fwd = lambda o, l: DEV.flash_attention_forward_baseline(
            aq._handle, ak._handle, av._handle, o._handle, l._handle, B, H, N, D, causal)
        f_bwd = lambda o, l, dq, dk, dv: DEV.flash_attention_backward_baseline(
            aq._handle, ak._handle, av._handle, o._handle, l._handle, ado._handle,
            dq._handle, dk._handle, dv._handle, B, H, N, D, causal)
    else:
        br, bc, th = fwd_cfg
        bbr, bbc, tm, tn, bth, fma = bwd_cfg
        f_fwd = lambda o, l: DEV.flash_attention_forward(
            aq._handle, ak._handle, av._handle, o._handle, l._handle, B, H, N, D, causal,
            br=br, bc=bc, num_threads=th)
        f_bwd = lambda o, l, dq, dk, dv: DEV.flash_attention_backward(
            aq._handle, ak._handle, av._handle, o._handle, l._handle, ado._handle,
            dq._handle, dk._handle, dv._handle, B, H, N, D, causal,
            br=bbr, bc=bbc, tm=tm, tn=tn, num_threads=bth, use_fma=fma)

    def run_fwd():
        o = nd.NDArray.make((B, H, N, D), device=DEV)
        l = nd.NDArray.make((B, H, N), device=DEV)
        f_fwd(o, l)
        return o, l

    def run_bwd(o, l):
        dq, dk, dv = (nd.NDArray.make((B, H, N, D), device=DEV) for _ in range(3))
        f_bwd(o, l, dq, dk, dv)
        return dq, dk, dv

    if bwd_only:
        o0, l0 = run_fwd()
        DRV.sync()
        return (lambda: run_bwd(o0, l0)), (lambda: None), (aq, ak, av, ado, o0, l0)
    if not backward:
        return run_fwd, (lambda: None), (aq, ak, av, ado)

    def fn():
        o, l = run_fwd()
        return (o, l) + run_bwd(o, l)

    return fn, (lambda: None), (aq, ak, av, ado)


def _release(keep_cleanup):
    keep_cleanup()
    gc.collect()


def measure(fn, cleanup, warmup, runs):
    for _ in range(warmup):
        keep = fn()
        DRV.sync()
        del keep
        _release(cleanup)
    DRV.sync()
    TRACKER.reset_peak()
    keep = fn()
    DRV.sync()
    peak = TRACKER.peak
    del keep
    _release(cleanup)
    times = []
    gc.disable()
    try:
        for _ in range(runs):
            DRV.sync()
            t0 = time.perf_counter()
            keep = fn()
            DRV.sync()
            times.append((time.perf_counter() - t0) * 1e3)
            del keep
            _release(cleanup)
    finally:
        gc.enable()
    return statistics.median(times), peak


def is_oom(exc):
    return "out of memory" in str(exc).lower()


def run_scaling(args):
    rows = []
    B, H, D = args.batch, args.heads, args.dim
    for N in args.ns:
        q, k, v, do = make_arrays(B, H, N, D)
        for causal in (False, True):
            for mode in ("fwd", "fwd+bwd"):
                for method in args.methods:
                    backward = mode == "fwd+bwd"
                    row = dict(method=method, mode=mode, causal=causal, N=N, B=B, H=H, D=D,
                               latency_ms=math.nan, peak_mem_mb=math.nan, status="ok", note="")
                    resident = None
                    try:
                        if method in ("flash_op", "mha"):
                            fn, cleanup, resident = build_tensor_method(method, q, k, v, do, causal, backward)
                        else:
                            fn, cleanup, resident = build_kernel_method(method, q, k, v, do, causal, backward)
                        ms, peak = measure(fn, cleanup, args.warmup, args.runs)
                        if backward and method != "mha":
                            peak += B * H * N * 4
                        row.update(latency_ms=ms, peak_mem_mb=peak / MB)
                    except RuntimeError as e:
                        if not is_oom(e):
                            raise
                        row.update(status="oom", note=str(e))
                    finally:
                        fn = cleanup = resident = None
                        gc.collect()
                        DRV.sync()
                    rows.append(row)
                    lat = f"{row['latency_ms']:10.3f} ms" if row["status"] == "ok" else "       OOM   "
                    mem = f"{row['peak_mem_mb']:9.1f} MB" if row["status"] == "ok" else ""
                    print(f"N={N:5d} {'causal' if causal else 'full  '} {mode:7s} {method:12s} {lat} {mem}",
                          flush=True)
    return rows


def run_sweep(args):
    rows = []
    B, H, D = args.batch, args.heads, args.dim
    for N in args.sweep_ns:
        q, k, v, do = make_arrays(B, H, N, D)
        for causal in (False, True):
            for cfg in FWD_CONFIGS:
                fn, cleanup, res = build_kernel_method("flash_kernel", q, k, v, do, causal, False, fwd_cfg=cfg)
                ms, _ = measure(fn, cleanup, args.warmup, args.runs)
                rows.append(dict(kernel="forward", config="br=%d bc=%d thr=%d" % cfg, use_fma="",
                                 causal=causal, N=N, latency_ms=ms,
                                 is_default=cfg == DEFAULT_FWD))
                print(f"sweep fwd N={N:5d} causal={causal!s:5s} {rows[-1]['config']:28s} {ms:9.3f} ms", flush=True)
                del fn, cleanup, res
            for cfg in BWD_CONFIGS:
                for fma in (False, True):
                    full = cfg + (fma,)
                    fn, cleanup, res = build_kernel_method("flash_kernel", q, k, v, do, causal, True,
                                                           bwd_cfg=full, bwd_only=True)
                    ms, _ = measure(fn, cleanup, args.warmup, args.runs)
                    rows.append(dict(kernel="backward", config="br=%d bc=%d tm=%d tn=%d thr=%d" % cfg,
                                     use_fma=fma, causal=causal, N=N, latency_ms=ms,
                                     is_default=full == DEFAULT_BWD))
                    print(f"sweep bwd N={N:5d} causal={causal!s:5s} {rows[-1]['config']:28s} "
                          f"fma={fma!s:5s} {ms:9.3f} ms", flush=True)
                    del fn, cleanup, res
            gc.collect()
    return rows


KERNEL_BINDINGS = ("flash_attention_forward", "flash_attention_backward",
                   "flash_attention_forward_baseline", "flash_attention_backward_baseline")


@contextlib.contextmanager
def no_attention_kernels():
    saved = {n: getattr(DEV.mod, n) for n in KERNEL_BINDINGS if hasattr(DEV.mod, n)}
    for n in saved:
        setattr(DEV.mod, n, lambda *a, **kw: None)
    try:
        yield
    finally:
        for n, f in saved.items():
            setattr(DEV.mod, n, f)


def default_time_limit():
    if platform.system() != "Windows":
        return 5.0
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"System\CurrentControlSet\Control\GraphicsDrivers") as key:
            return winreg.QueryValueEx(key, "TdrDelay")[0] / 2
    except OSError:
        return 1.0


def probe(method, mode, N, args, real):
    B, H, D = args.batch, args.heads, args.dim
    backward = mode == "fwd+bwd"
    inputs = make_arrays(B, H, N, D) if real else [np.zeros((B, H, N, D), np.float32)] * 4
    fn = cleanup = resident = keep = None
    status, peak, secs = "ok", math.nan, math.nan
    try:
        with contextlib.nullcontext() if real else no_attention_kernels():
            if method in ("flash_op", "mha"):
                fn, cleanup, resident = build_tensor_method(method, *inputs, False, backward)
            else:
                fn, cleanup, resident = build_kernel_method(method, *inputs, False, backward)
            DRV.sync()
            TRACKER.reset_peak()
            t0 = time.perf_counter()
            keep = fn()
            DRV.sync()
            secs = time.perf_counter() - t0 if real else math.nan
            peak = TRACKER.peak
        if backward and method != "mha":
            peak += B * H * N * 4
        if TRACKER.cap is not None and peak > TRACKER.cap:
            status = "oom"
    except RuntimeError as e:
        if not is_oom(e):
            raise
        status = "oom"
    finally:
        keep = None
        if cleanup is not None:
            cleanup()
        fn = cleanup = resident = inputs = None
        gc.collect()
        DRV.sync()
    return status, peak, secs


def find_max_n(method, mode, args, probes):
    last_real = None

    def attempt(N):
        nonlocal last_real
        predicted = math.nan if last_real is None else last_real[1] * (N / last_real[0]) ** 2
        real = method == "mha" or last_real is None or predicted <= args.max_n_time_limit
        status, peak, secs = probe(method, mode, N, args, real)
        probes.append(dict(method=method, mode=mode, N=N, status=status, kernels_run=real,
                           peak_mem_mb=peak / MB, call_s=secs, predicted_call_s=predicted))
        shown = f"{peak / MB:9.1f} MB" if status == "ok" else "      OOM   "
        t = f"{secs:8.3f} s" if real and status == "ok" else ("  kernels skipped" if not real else "")
        print(f"max-n {method:12s} {mode:7s} N={N:8d} {shown} {t}", flush=True)
        if status == "ok" and real:
            last_real = (N, secs)
        return status == "ok", peak

    lo = hi = None
    lo_peak = math.nan
    N = args.max_n_start
    while N <= args.max_n_limit:
        ok, peak = attempt(N)
        if not ok:
            hi = N
            break
        lo, lo_peak = N, peak
        N *= 2
    if lo is not None and hi is not None:
        while hi - lo > args.max_n_step:
            mid = (lo + hi) // 2 // args.max_n_step * args.max_n_step
            if mid <= lo:
                break
            ok, peak = attempt(mid)
            if ok:
                lo, lo_peak = mid, peak
            else:
                hi = mid

    executed = [p for p in probes if p["method"] == method and p["mode"] == mode
                and p["kernels_run"] and p["status"] == "ok"]
    max_exec = max(executed, key=lambda p: p["N"]) if executed else None
    check = ""
    if max_exec is not None and method != "mha" and lo is not None and lo > max_exec["N"]:
        _, dry_peak, _ = probe(method, mode, max_exec["N"], args, real=False)
        same = abs(dry_peak / MB - max_exec["peak_mem_mb"]) < 1e-6
        check = (f"no-op peak {'matches' if same else 'DIFFERS from'} real peak at N={max_exec['N']} "
                 f"({dry_peak / MB:.1f} vs {max_exec['peak_mem_mb']:.1f} MB)")
        print(f"max-n {method:12s} {mode:7s} check: {check}", flush=True)

    if lo is None:
        note = f"OOM already at N={args.max_n_start}"
    elif hi is None:
        note = f"no OOM up to --max-n-limit {args.max_n_limit}"
    elif max_exec is not None and max_exec["N"] < lo:
        note = (f"memory-limited at N={lo}; kernels not run above N={max_exec['N']} "
                f"(predicted call > {args.max_n_time_limit:g} s)")
    else:
        note = "memory-limited; kernels run at every length tried"
    return dict(method=method, mode=mode, causal=False, B=args.batch, H=args.heads, D=args.dim,
                max_n=lo if lo is not None else 0, first_oom_n=hi if hi is not None else "",
                peak_mem_mb_at_max=lo_peak / MB, mem_cap_mb=args.mem_cap_mb,
                max_n_executed=max_exec["N"] if max_exec else "",
                call_s_at_max_executed=max_exec["call_s"] if max_exec else math.nan,
                note=note, check=check)


def run_max_n(args):
    probes, rows = [], []
    for method in args.methods:
        for mode in ("fwd", "fwd+bwd"):
            rows.append(find_max_n(method, mode, args, probes))
    print("\nLargest sequence length that fits "
          f"(B={args.batch} H={args.heads} D={args.dim}, cap {args.mem_cap_mb:.0f} MB):")
    for r in rows:
        print(f"  {r['method']:12s} {r['mode']:7s} max N = {r['max_n']:8d}   "
              f"first OOM = {str(r['first_oom_n']):>8s}   {r['note']}")
    return rows, probes


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("wrote", path)


STYLE = {
    "flash_op":     dict(color="#2a78d6", marker="o", label="flash_attention (op)"),
    "flash_kernel": dict(color="#eb6834", marker="s", label="flash kernel (raw)"),
    "baseline":     dict(color="#1baf7a", marker="^", label="baseline kernel"),
    "mha":          dict(color="#eda100", marker="D", label="nn.MultiHeadAttention"),
}
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"


def _style_axes(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.grid(False, which="minor")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelcolor=INK2, which="both")


def plot_scaling(rows, metric, ylabel, title, path, ns, meta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator

    panels = [("fwd", False), ("fwd", True), ("fwd+bwd", False), ("fwd+bwd", True)]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True, facecolor=SURFACE)
    methods = [m for m in METHODS if any(r["method"] == m for r in rows)]
    ok_vals = [r[metric] for r in rows if r["status"] == "ok"]
    ymin, ymax = min(ok_vals), max(ok_vals)
    oom_y = ymax * 3

    for ax, (mode, causal) in zip(axes.flat, panels):
        _style_axes(ax)
        end_labels = []
        for m in methods:
            pts = sorted((r for r in rows if r["method"] == m and r["mode"] == mode and r["causal"] == causal),
                         key=lambda r: r["N"])
            ok = [(r["N"], r[metric]) for r in pts if r["status"] == "ok"]
            oom = [r["N"] for r in pts if r["status"] == "oom"]
            st = STYLE[m]
            if ok:
                xs, ys = zip(*ok)
                ax.plot(xs, ys, color=st["color"], marker=st["marker"], markersize=6, linewidth=2,
                        markeredgecolor=SURFACE, markeredgewidth=1, label=st["label"], zorder=3)
                end_labels.append([xs[-1], ys[-1], st["label"].split(" (")[0].replace("flash_attention", "flash op")])
            if oom:
                ax.scatter(oom, [oom_y] * len(oom), marker="x", s=55, linewidths=2,
                           color=st["color"], zorder=3)
        end_labels.sort(key=lambda t: t[1])
        min_ratio = (oom_y * 2 / (ymin / 2)) ** 0.045
        placed = []
        for x, y, text in end_labels:
            ty = max(y, placed[-1] * min_ratio) if placed else y
            placed.append(ty)
            ax.annotate(text, (x, y), xytext=(x * 1.12, ty), textcoords="data",
                        va="center", fontsize=8, color=INK2)
        if any(r["status"] == "oom" and r["mode"] == mode and r["causal"] == causal for r in rows):
            ax.axhspan(oom_y / 1.6, oom_y * 1.6, color=GRID, alpha=0.5, zorder=0, linewidth=0)
            ax.text(ns[0], oom_y * 1.25, "out of memory (×)", fontsize=8, color=INK2, va="bottom")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlim(ns[0] / 1.3, ns[-1] * 2.2)
        ax.set_ylim(ymin / 2, oom_y * 2)
        ax.xaxis.set_major_locator(FixedLocator(ns))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels([str(n) for n in ns])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_title(f"{'forward' if mode == 'fwd' else 'forward + backward'} · "
                     f"{'causal' if causal else 'non-causal'}", fontsize=11, color=INK, loc="left")
        if ax in axes[1]:
            ax.set_xlabel("sequence length N (log scale)", color=INK2)
        if ax in axes[:, 0]:
            ax.set_ylabel(ylabel, color=INK2)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False,
               bbox_to_anchor=(0.5, 0.95), labelcolor=INK2)
    fig.suptitle(title, x=0.01, y=0.995, ha="left", fontsize=14, color=INK)
    fig.text(0.01, 0.955, meta, fontsize=9, color=MUTED, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    print("wrote", path)


def plot_sweep(rows, path, meta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    cmap = LinearSegmentedColormap.from_list(
        "div", ["#1c5cab", "#86b6ef", "#f0efec", "#f19c9b", "#b42f2f"])
    cols = sorted({(r["N"], r["causal"]) for r in rows})
    col_labels = [f"N={n}\n{'causal' if c else 'non-causal'}" for n, c in cols]

    def matrix(kernel):
        sub = [r for r in rows if r["kernel"] == kernel]
        keys = []
        for r in sub:
            key = r["config"] + (f"  fma={'on' if r['use_fma'] else 'off'}" if kernel == "backward" else "")
            if key not in keys:
                keys.append(key)
        default = {(r["N"], r["causal"]): r["latency_ms"] for r in sub if r["is_default"]}
        M = np.full((len(keys), len(cols)), np.nan)
        A = np.full_like(M, np.nan)
        for r in sub:
            key = r["config"] + (f"  fma={'on' if r['use_fma'] else 'off'}" if kernel == "backward" else "")
            j = cols.index((r["N"], r["causal"]))
            M[keys.index(key), j] = r["latency_ms"] / default[(r["N"], r["causal"])]
            A[keys.index(key), j] = r["latency_ms"]
        dflt = [i for i, key in enumerate(keys)
                if any(r["is_default"] and (r["config"] + (f"  fma={'on' if r['use_fma'] else 'off'}"
                       if kernel == "backward" else "")) == key for r in sub)]
        return keys, M, A, dflt

    fk, fM, fA, fd = matrix("forward")
    bk, bM, bA, bd = matrix("backward")
    lo = np.nanmin(np.concatenate([fM.ravel(), bM.ravel()]))
    hi = np.nanmax(np.concatenate([fM.ravel(), bM.ravel()]))
    norm = TwoSlopeNorm(vcenter=1.0, vmin=min(lo, 0.95), vmax=max(hi, 1.05))

    fig, axes = plt.subplots(2, 1, figsize=(max(11, 4.5 + 1.55 * len(cols)), 3 + 0.42 * (len(fk) + len(bk))),
                             gridspec_kw=dict(height_ratios=[len(fk) + 1.5, len(bk) + 1.5]), facecolor=SURFACE)
    for ax, (keys, M, A, dflt), name in zip(axes, [(fk, fM, fA, fd), (bk, bM, bA, bd)],
                                             ["Forward kernel", "Backward kernel (incl. delta pre-pass)"]):
        ax.imshow(M, cmap=cmap, norm=norm, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:.2f}×\n{A[i, j]:.2f} ms", ha="center", va="center",
                        fontsize=7.5, color=INK)
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels(col_labels, fontsize=8, color=INK2)
        ax.set_yticks(range(len(keys)))
        ax.set_yticklabels([k + ("  (default)" if i in dflt else "") for i, k in enumerate(keys)],
                           fontsize=8, color=INK2)
        for i in dflt:
            ax.get_yticklabels()[i].set_fontweight("bold")
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xticks(np.arange(-0.5, len(cols)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(keys)), minor=True)
        ax.grid(which="minor", color=SURFACE, linewidth=2)
        ax.tick_params(which="minor", length=0)
        ax.set_title(name, loc="left", fontsize=11, color=INK)
    fig.suptitle("Block-size sweep: latency relative to the default config (lower is faster)",
                 x=0.01, ha="left", fontsize=13, color=INK)
    fig.text(0.01, 0.962, meta + "\nblue = faster than the default config, red = slower; "
             "each cell: ratio to default, absolute median latency",
             fontsize=8.5, color=MUTED, ha="left", va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    print("wrote", path)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--ns", type=int, nargs="+", default=[128 * 2 ** i for i in range(7)])
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--runs", type=int, default=20)
    p.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    p.add_argument("--sweep-ns", type=int, nargs="+", default=[1024, 4096, 8192])
    p.add_argument("--skip-scaling", action="store_true")
    p.add_argument("--skip-sweep", action="store_true")
    p.add_argument("--mem-cap-mb", type=float, default=None,
                   help="treat allocations beyond this many MB of live Needle memory as OOM. "
                        "Default: the device's free memory at startup, i.e. a hard VRAM limit. "
                        "Needed on Windows/WDDM, where 'sysmem fallback' lets cudaMalloc spill into "
                        "system RAM instead of failing. 0 disables the cap.")
    p.add_argument("--max-n", action="store_true",
                   help="also search for the largest sequence length that fits in memory")
    p.add_argument("--max-n-start", type=int, default=128)
    p.add_argument("--max-n-limit", type=int, default=1 << 20, help="stop doubling past this N")
    p.add_argument("--max-n-step", type=int, default=64, help="resolution of the binary search")
    p.add_argument("--max-n-time-limit", type=float, default=None,
                   help="seconds; above this predicted call time the kernels are skipped "
                        "(allocations only). Default: half the GPU watchdog timeout")
    p.add_argument("--out-dir", default=os.path.join("apps", "results", "flash_attention"))
    args = p.parse_args()
    if not DEV.enabled():
        sys.exit("CUDA backend not available - build with `make` first")
    if "baseline" in args.methods and not hasattr(DEV.mod, "flash_attention_forward_baseline"):
        print("note: this build has no baseline kernels (flash_attention_*_baseline); skipping them")
        args.methods = [m for m in args.methods if m != "baseline"]
    if args.max_n_time_limit is None:
        args.max_n_time_limit = default_time_limit()

    global DRV, TRACKER
    DRV = CudaDriver()
    free, total = DRV.mem_info()
    if args.mem_cap_mb is None:
        args.mem_cap_mb = free / MB
    TRACKER = AllocTracker(int(args.mem_cap_mb * MB) if args.mem_cap_mb > 0 else None)
    TRACKER.install()
    os.makedirs(args.out_dir, exist_ok=True)
    meta = (f"{DRV.device_name()} ({total / 2**30:.1f} GiB)  ·  B={args.batch} H={args.heads} "
            f"D={args.dim} fp32  ·  median of {args.runs} runs after {args.warmup} warmup")
    if args.mem_cap_mb > 0:
        meta += f"  ·  OOM cap {args.mem_cap_mb / 1024:.1f} GiB"
    print(meta.replace("·", "|"), f"| free at start: {free / MB:.0f} MB", flush=True)

    if not args.skip_scaling:
        rows = run_scaling(args)
        write_csv(os.path.join(args.out_dir, "scaling.csv"), rows)
        plot_scaling(rows, "latency_ms", "latency (ms, log scale)", "Attention latency vs. sequence length",
                     os.path.join(args.out_dir, "latency.png"), args.ns, meta)
        plot_scaling(rows, "peak_mem_mb", "peak GPU memory (MB, log scale)",
                     "Peak GPU memory vs. sequence length", os.path.join(args.out_dir, "memory.png"),
                     args.ns, meta)
    if not args.skip_sweep:
        rows = run_sweep(args)
        write_csv(os.path.join(args.out_dir, "block_sweep.csv"), rows)
        plot_sweep(rows, os.path.join(args.out_dir, "block_sweep.png"), meta)
    if args.max_n:
        rows, probes = run_max_n(args)
        write_csv(os.path.join(args.out_dir, "max_seq_len.csv"), rows)
        write_csv(os.path.join(args.out_dir, "max_seq_len_probes.csv"), probes)


if __name__ == "__main__":
    main()
