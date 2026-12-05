#!/usr/bin/env python3
"""Train the SAME Needle PTB Transformer with three attention backends.

All model layers, parameters, loss, autograd (outside attention), and Adam
are Needle.  The third backend uses PyTorch *only inside attention* via a
Needle TensorOp: F.scaled_dot_product_attention for forward, PyTorch autograd
for its q/k/v gradients, then returns those gradients to Needle.

IMPORTANT: Needle's custom CUDA NDArray currently has no standard zero-copy
interop with torch. The torch backend uses a CUDA device-to-device copy
bridge by default. These copies and the required stream synchronization
still count toward end-to-end training latency.
For a fair *attention kernel* comparison, use benchmark_final_attention.py.

Run from project root:
  source ~/needle-env/bin/activate
  export NEEDLE_BACKEND=nd
  export PYTHONPATH="$PWD/python:$PWD/apps"
  python3 -u train_ptb_attention_compare.py --epochs 3 --max-steps 100

Full PTB training (can be very slow with naive attention):
  python3 -u train_ptb_attention_compare.py --epochs 10 --max-steps 0
"""
from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import csv
import inspect
import math
import os
from pathlib import Path
import sys
import time
import urllib.request

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "apps"))

import needle as ndl
import needle.nn as nn
from needle.autograd import TensorOp
from needle import backend_ndarray as nd_backend
import torch
import torch.nn.functional as F


class CUDABridge:
    """GPU<->GPU tensor copies using CUDA runtime + Needle's exported pointer.

    Default device copies avoid round trips through host RAM.  A safe CPU
    fallback is available for older Needle builds/runtime setups.
    """
    D2D = 3  # cudaMemcpyDeviceToDevice

    def __init__(self, mode):
        self.mode = mode
        self.lib = None
        if mode == "gpu":
            runtime_dir = Path(torch.__file__).resolve().parents[1] / "nvidia" / "cuda_runtime" / "lib"
            candidates = [ctypes.util.find_library("cudart"),
                          "/usr/local/cuda/lib64/libcudart.so",
                          "/usr/local/cuda/targets/x86_64-linux/lib/libcudart.so",
                          *[str(p) for p in sorted(runtime_dir.glob("libcudart.so*"))],
                          "libcudart.so.12", "libcudart.so.11.0", "libcudart.so"]
            for path in candidates:
                if not path:
                    continue
                try:
                    self.lib = ctypes.CDLL(path)
                    break
                except OSError:
                    pass
            if self.lib is None:
                raise RuntimeError(
                    "Cannot find CUDA runtime. Use --bridge cpu, or install libcudart.so"
                )
            self.lib.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                            ctypes.c_size_t, ctypes.c_int]
            self.lib.cudaMemcpy.restype = ctypes.c_int

    def _memcpy(self, dst_ptr, src_ptr, size):
        # Needle's backend and torch use the same CUDA primary device context.
        # Synchronize before direct runtime calls to avoid stream-order hazards.
        torch.cuda.synchronize()
        err = self.lib.cudaMemcpy(ctypes.c_void_p(dst_ptr),
                                  ctypes.c_void_p(src_ptr),
                                  ctypes.c_size_t(size), self.D2D)
        if err != 0:
            raise RuntimeError(f"cudaMemcpy(DeviceToDevice) failed with CUDA error {err}")

    def to_torch(self, a):
        if self.mode == "cpu":
            return torch.from_numpy(np.ascontiguousarray(
                a.numpy(), dtype=np.float32)).to(device="cuda")
        a = a.compact()  # Transposed Needle Q/K/V are often strided.
        if not hasattr(a._handle, "ptr"):
            raise RuntimeError("Needle CUDA Array does not expose .ptr(); use --bridge cpu")
        t = torch.empty(tuple(a.shape), device="cuda", dtype=torch.float32)
        ptr = int(a._handle.ptr()) + int(a._offset) * 4
        self._memcpy(t.data_ptr(), ptr, int(a.size) * 4)
        return t

    def to_needle(self, t, device):
        if self.mode == "cpu":
            return nd_backend.array(t.detach().cpu().numpy().copy(),
                                    device=device, dtype="float32")
        t = t.detach().contiguous()
        out = nd_backend.NDArray.make(tuple(t.shape), device=device)
        if not hasattr(out._handle, "ptr"):
            raise RuntimeError("Needle CUDA Array does not expose .ptr(); use --bridge cpu")
        self._memcpy(int(out._handle.ptr()), t.data_ptr(), int(t.numel()) * 4)
        return out


BRIDGE = None


class TorchSDPA(TensorOp):
    """Torch SDPA inside Needle's forward/backward computation graph.

    The Torch computation is ONLY attention.  The resulting output and q/k/v
    gradients are copied back into Needle so Needle can train all other layers.
    """

    def __init__(self, causal: bool, track_grad: bool):
        self.causal = causal
        self.track_grad = track_grad
        self.ctx = None

    def compute(self, q, k, v):
        tq = BRIDGE.to_torch(q)
        tk = BRIDGE.to_torch(k)
        tv = BRIDGE.to_torch(v)
        if self.track_grad:
            tq.requires_grad_()
            tk.requires_grad_()
            tv.requires_grad_()
            out = F.scaled_dot_product_attention(
                tq, tk, tv, dropout_p=0.0, is_causal=self.causal
            )
            self.ctx = (tq, tk, tv, out)
        else:
            with torch.no_grad():
                out = F.scaled_dot_product_attention(
                    tq, tk, tv, dropout_p=0.0, is_causal=self.causal
                )
        return BRIDGE.to_needle(out, device=q.device)

    def gradient(self, out_grad, node):
        if self.ctx is None:
            raise RuntimeError("Torch SDPA backward requested without a forward graph")
        tq, tk, tv, out = self.ctx
        gout = BRIDGE.to_torch(out_grad.realize_cached_data())
        dq, dk, dv = torch.autograd.grad(
            outputs=out, inputs=(tq, tk, tv), grad_outputs=gout,
            retain_graph=False, create_graph=False
        )
        self.ctx = None
        # These Needle tensors are gradient leaves, not new trainable params.
        inputs = node.inputs
        return tuple(
            ndl.Tensor.make_const(BRIDGE.to_needle(g, x.device), requires_grad=False)
            for x, g in zip(inputs, (dq, dk, dv))
        )


class FlashAttentionModule(nn.Module):
    def __init__(self, causal=True):
        super().__init__()
        self.causal = causal

    def forward(self, q, k, v):
        return ndl.ops.flash_attention(q, k, v, causal=self.causal), None


class TorchAttentionModule(nn.Module):
    def __init__(self, causal=True):
        super().__init__()
        self.causal = causal

    def forward(self, q, k, v):
        return TorchSDPA(causal=self.causal, track_grad=self.training)(q, k, v), None


class PTBTransformerLM(nn.Module):
    """Needle language model: embedding -> Transformer -> vocabulary head."""

    def __init__(self, vocab_size, embed_dim, hidden_dim, layers,
                 heads, head_dim, seq_len, device):
        super().__init__()
        self.embed_dim = embed_dim
        self.embedding = nn.Embedding(vocab_size, embed_dim, device=device, dtype="float32")
        kwargs = dict(hidden_size=hidden_dim, num_layers=layers, num_head=heads,
                      dim_head=head_dim, dropout=0.0, causal=True,
                      device=device, dtype="float32")
        # Needle homework revisions may call this sequence_len or seq_len.
        params = inspect.signature(nn.Transformer).parameters
        if "sequence_len" in params:
            kwargs["sequence_len"] = seq_len
        elif "seq_len" in params:
            kwargs["seq_len"] = seq_len
        self.transformer = nn.Transformer(embed_dim, **kwargs)
        # Transformer output dimension is embed_dim, not hidden_dim.
        self.linear = nn.Linear(embed_dim, vocab_size, device=device, dtype="float32")

    def forward(self, x, h=None):
        x = self.embedding(x)
        out, _ = self.transformer(x, None)
        s, b, e = out.shape
        return self.linear(out.reshape((s * b, e))), None


def select_attention(model, mode):
    """Swap only the attention module inside each Needle AttentionLayer."""
    count, seen = 0, set()
    for mod in model.transformer._children():
        if id(mod) in seen:
            continue
        seen.add(id(mod))
        # AttentionLayer contains projections and the MultiHeadAttention module.
        if not (hasattr(mod, "q_projection") and
                hasattr(mod, "k_projection") and
                hasattr(mod, "v_projection") and
                hasattr(mod, "attn")):
            continue
        causal = bool(getattr(mod.attn, "causal", True))
        if mode == "naive":
            mod.attn = nn.MultiHeadAttention(dropout=0.0, causal=causal,
                                             device=ndl.cuda(), dtype="float32")
        elif mode == "flash":
            if not hasattr(ndl.ops, "flash_attention"):
                raise RuntimeError("needle.ops.flash_attention is unavailable")
            mod.attn = FlashAttentionModule(causal=causal)
        elif mode == "sdpa":
            mod.attn = TorchAttentionModule(causal=causal)
        else:
            raise ValueError(mode)
        count += 1
    if count == 0:
        raise RuntimeError("No Needle AttentionLayer found in the model. "
                           "Check python/needle/nn/nn_transformer.py")
    return count


def prepare_data(path: Path, download: bool):
    path.mkdir(parents=True, exist_ok=True)
    base = "https://raw.githubusercontent.com/wojzaremba/lstm/master/data/ptb."
    for name in ("train.txt", "valid.txt", "test.txt"):
        dest = path / name
        if not dest.exists():
            if not download:
                raise FileNotFoundError(f"Missing {dest}; rerun without --no-download")
            print(f"Downloading {name}...", flush=True)
            urllib.request.urlretrieve(base + name, dest)


def cuda_sync():
    # Synchronization only. Model math outside attention remains in Needle.
    torch.cuda.synchronize()


def run_epoch(data, model, seq_len, opt, device, max_steps):
    train = opt is not None
    if train:
        model.train()
    else:
        model.eval()
    criterion = nn.SoftmaxLoss()
    total_loss, total_tokens, steps = 0.0, 0, 0
    cuda_sync()
    start = time.perf_counter()
    for i in range(0, data.shape[0] - 1, seq_len):
        if max_steps > 0 and steps >= max_steps:
            break
        x, y = ndl.data.get_batch(data, i, seq_len,
                                  device=device, dtype="float32")
        if train:
            opt.reset_grad()
        logits, _ = model(x)
        loss = criterion(logits, y)
        if train:
            loss.backward()
            opt.step()
        count = int(y.shape[0])
        total_loss += float(loss.numpy().item()) * count
        total_tokens += count
        steps += 1
    cuda_sync()
    seconds = time.perf_counter() - start
    mean_loss = total_loss / max(1, total_tokens)
    return dict(loss=mean_loss, ppl=math.exp(min(mean_loss, 80.0)),
                seconds=seconds, steps=steps,
                tokens_per_s=total_tokens / max(seconds, 1e-9))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modes", nargs="+", choices=("naive", "flash", "sdpa"),
                   default=["naive", "flash", "sdpa"])
    p.add_argument("--data-dir", default="data/ptb")
    p.add_argument("--no-download", action="store_true")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--max-steps", type=int, default=100,
                   help="Maximum training batches per epoch (first 100 for quick comparison); 0=all PTB batches")
    p.add_argument("--eval-steps", type=int, default=10,
                   help="Maximum held-out test batches; 0=all")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seq-len", type=int, default=20)
    p.add_argument("--embed-dim", type=int, default=20)
    p.add_argument("--hidden-dim", type=int, default=32)
    p.add_argument("--layers", type=int, default=1)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--head-dim", type=int, default=32)
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--bridge", choices=("gpu", "cpu"), default="gpu",
                   help="GPU device-to-device bridge (default) or CPU fallback")
    p.add_argument("--output", default="benchmarks/ptb_attention_training.csv")
    return p.parse_args()


def print_table(rows):
    print("\n" + "=" * 91)
    print(f"{'Attention':<10} {'Epoch':>5} {'Train loss':>11} {'Train PPL':>11} "
          f"{'Train sec':>11} {'Tok/s':>11} {'Test PPL':>12}")
    print("-" * 91)
    for r in rows:
        ev = r.get("eval_ppl")
        test_str = f"{ev:.2f}" if ev is not None else "-"
        print(f"{r['mode']:<10} {r['epoch']:>5d} {r['train_loss']:>11.4f} "
              f"{r['train_ppl']:>11.2f} {r['train_seconds']:>11.2f} "
              f"{r['tokens_per_s']:>11.1f} {test_str:>12}")
    print("=" * 91, flush=True)


def main():
    global BRIDGE
    a = parse_args()
    if os.environ.get("NEEDLE_BACKEND") != "nd":
        print("WARNING: run with NEEDLE_BACKEND=nd to use Needle CUDA")
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch CUDA not available; this benchmark requires a GPU")
    if a.epochs <= 0 or a.seq_len <= 0 or a.batch_size <= 0:
        raise ValueError("epochs, seq-len, batch-size must be positive")
    if a.max_steps < 0 or a.eval_steps < 0:
        raise ValueError("max-steps and eval-steps must be >= 0")
    if "flash" in a.modes and (a.head_dim not in (16, 32, 64, 128, 256)):
        raise ValueError("Flash head_dim must be one of 16,32,64,128,256")

    if "sdpa" in a.modes:
        BRIDGE = CUDABridge(a.bridge)
    prepare_data(Path(a.data_dir), download=not a.no_download)
    corpus = ndl.data.Corpus(a.data_dir)
    device = ndl.cuda()
    train_data = ndl.data.batchify(corpus.train, a.batch_size, device=device, dtype="float32")
    test_data = ndl.data.batchify(corpus.test, a.batch_size, device=device, dtype="float32")
    vocab_size = len(corpus.dictionary)
    print(f"GPU: {torch.cuda.get_device_name(0)} | vocab={vocab_size} | "
          f"B={a.batch_size} S={a.seq_len} heads={a.heads} D={a.head_dim}")
    print("Everything except attention is Needle (including Adam and cross-entropy).")
    print(f"SDPA attention uses {a.bridge.upper()} bridging; end-to-end times include copies/sync.")
    print("No dropout; each mode resets the same NumPy RNG seed for model init.\n", flush=True)

    rows = []
    for mode in a.modes:
        print(f"\n[{mode.upper()}] Building Needle transformer...", flush=True)
        np.random.seed(a.seed)
        torch.manual_seed(a.seed)
        model = PTBTransformerLM(vocab_size, a.embed_dim, a.hidden_dim,
                                 a.layers, a.heads, a.head_dim,
                                 a.seq_len, device)
        n = select_attention(model, mode)
        print(f"Swapped {n} attention layer(s)", flush=True)
        opt = ndl.optim.Adam(model.parameters(), lr=a.lr)
        for epoch in range(1, a.epochs + 1):
            stats = run_epoch(train_data, model, a.seq_len, opt, device, a.max_steps)
            row = dict(mode=mode, epoch=epoch,
                       train_loss=stats["loss"], train_ppl=stats["ppl"],
                       train_seconds=stats["seconds"], tokens_per_s=stats["tokens_per_s"],
                       steps=stats["steps"], eval_loss=None, eval_ppl=None)
            print(f"  epoch {epoch:>2}: loss={stats['loss']:.4f} "
                  f"ppl={stats['ppl']:.2f} time={stats['seconds']:.2f}s "
                  f"throughput={stats['tokens_per_s']:.1f} tokens/s", flush=True)
            rows.append(row)
        val = run_epoch(test_data, model, a.seq_len, None, device, a.eval_steps)
        rows[-1]["eval_loss"] = val["loss"]
        rows[-1]["eval_ppl"] = val["ppl"]
        print(f"  Test: loss={val['loss']:.4f}, ppl={val['ppl']:.2f}", flush=True)

    print_table(rows)
    output = Path(a.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    columns = ("mode", "epoch", "train_loss", "train_ppl", "train_seconds",
               "tokens_per_s", "steps", "eval_loss", "eval_ppl")
    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nCSV saved: {output}")
    print("NOTE: For ATTENTION KERNEL performance use benchmark_final_attention.py; "
          "Torch SDPA training includes bridge copies.")


if __name__ == "__main__":
    main()
