#Correctness tests for the FlashAttention op in Needle.
import sys

sys.path.append("./python")

import numpy as np
import pytest

import needle as ndl
from needle import backend_ndarray as nd
from needle.ops.ops_flash_attention import FlashAttentionForward

DEV = ndl.cuda()
pytestmark = pytest.mark.skipif(not DEV.enabled(), reason="FlashAttention requires CUDA")

D = 64
FWD_ATOL, FWD_RTOL = 1e-4, 1e-3
BWD_ATOL, BWD_RTOL = 2e-3, 2e-3


def causal_mask(n):
    return np.triu(np.ones((n, n), dtype=bool), 1)


def ref_forward(q, k, v, causal):
    q, k, v = (x.astype(np.float64) for x in (q, k, v))
    s = q @ k.swapaxes(-1, -2) / np.sqrt(q.shape[-1])
    if causal:
        s = np.where(causal_mask(s.shape[-1]), -np.inf, s)
    m = s.max(-1, keepdims=True)
    p = np.exp(s - m)
    l = p.sum(-1, keepdims=True)
    p = p / l
    o = p @ v
    lse = (m + np.log(l))[..., 0]
    return o, lse, p


def ref_backward(q, k, v, do, causal):
    q, k, v, do = (x.astype(np.float64) for x in (q, k, v, do))
    _, _, p = ref_forward(q, k, v, causal)
    scale = 1.0 / np.sqrt(q.shape[-1])
    dv = p.swapaxes(-1, -2) @ do
    dp = do @ v.swapaxes(-1, -2)
    ds = p * (dp - (dp * p).sum(-1, keepdims=True))
    dq = ds @ k * scale
    dk = ds.swapaxes(-1, -2) @ q * scale
    return dq, dk, dv


def rand_qkv(B, H, N, seed=0, scale=1.0):
    rng = np.random.default_rng(seed)
    return [(rng.standard_normal((B, H, N, D)) * scale).astype(np.float32) for _ in range(4)]


def to_tensor(x, grad=False):
    return ndl.Tensor(x, device=DEV, dtype="float32", requires_grad=grad)


SHAPES = [
    (1, 1, 1),
    (1, 1, 7),
    (1, 1, 32),
    (1, 1, 33),
    (2, 3, 50),
    (2, 4, 64),
    (1, 2, 100),
    (2, 2, 257),
    (1, 1, 1024),
]


@pytest.mark.parametrize("B,H,N", SHAPES)
@pytest.mark.parametrize("causal", [False, True])
def test_forward_matches_reference(B, H, N, causal):
    q, k, v, _ = rand_qkv(B, H, N)
    out = ndl.ops.flash_attention(to_tensor(q), to_tensor(k), to_tensor(v), causal=causal)
    ref, _, _ = ref_forward(q, k, v, causal)
    assert out.shape == (B, H, N, D)
    np.testing.assert_allclose(out.numpy(), ref, atol=FWD_ATOL, rtol=FWD_RTOL)


@pytest.mark.parametrize("B,H,N", [(1, 1, 33), (2, 3, 100), (1, 2, 257)])
@pytest.mark.parametrize("causal", [False, True])
def test_logsumexp_matches_reference(B, H, N, causal):
    q, k, v, _ = rand_qkv(B, H, N, seed=1)
    res = FlashAttentionForward(causal)(to_tensor(q), to_tensor(k), to_tensor(v))
    lse = res[1].numpy()
    _, ref_lse, _ = ref_forward(q, k, v, causal)
    assert lse.shape == (B, H, N)
    np.testing.assert_allclose(lse, ref_lse, atol=FWD_ATOL, rtol=FWD_RTOL)


@pytest.mark.parametrize("causal", [False, True])
def test_forward_numerically_stable_large_logits(causal):
    q, k, v, _ = rand_qkv(1, 2, 96, seed=2, scale=10.0)
    out = ndl.ops.flash_attention(to_tensor(q), to_tensor(k), to_tensor(v), causal=causal).numpy()
    ref, _, _ = ref_forward(q, k, v, causal)
    assert np.all(np.isfinite(out))
    np.testing.assert_allclose(out, ref, atol=1e-3, rtol=1e-3)


def test_causal_first_row_equals_first_value():
    q, k, v, _ = rand_qkv(2, 2, 40, seed=3)
    out = ndl.ops.flash_attention(to_tensor(q), to_tensor(k), to_tensor(v), causal=True).numpy()
    np.testing.assert_allclose(out[:, :, 0, :], v[:, :, 0, :], atol=1e-5)


def test_causal_ignores_future_tokens():
    q, k, v, _ = rand_qkv(1, 2, 70, seed=4)
    out1 = ndl.ops.flash_attention(to_tensor(q), to_tensor(k), to_tensor(v), causal=True).numpy()
    k2, v2 = k.copy(), v.copy()
    k2[:, :, -1] += 5.0
    v2[:, :, -1] -= 5.0
    out2 = ndl.ops.flash_attention(to_tensor(q), to_tensor(k2), to_tensor(v2), causal=True).numpy()
    np.testing.assert_allclose(out1[:, :, :-1], out2[:, :, :-1], atol=1e-5)


def test_deterministic():
    q, k, v, _ = rand_qkv(2, 2, 129, seed=5)
    a = ndl.ops.flash_attention(to_tensor(q), to_tensor(k), to_tensor(v)).numpy()
    b = ndl.ops.flash_attention(to_tensor(q), to_tensor(k), to_tensor(v)).numpy()
    np.testing.assert_array_equal(a, b)


def flash_grads(q, k, v, do, causal):
    tq, tk, tv = to_tensor(q, True), to_tensor(k, True), to_tensor(v, True)
    out = ndl.ops.flash_attention(tq, tk, tv, causal=causal)
    (out * to_tensor(do)).sum().backward()
    return tq.grad.numpy(), tk.grad.numpy(), tv.grad.numpy()


@pytest.mark.parametrize("B,H,N", SHAPES)
@pytest.mark.parametrize("causal", [False, True])
def test_backward_matches_reference(B, H, N, causal):
    q, k, v, do = rand_qkv(B, H, N, seed=6)
    got = flash_grads(q, k, v, do, causal)
    ref = ref_backward(q, k, v, do, causal)
    for name, g, r in zip(("dQ", "dK", "dV"), got, ref):
        assert g.shape == (B, H, N, D), name
        np.testing.assert_allclose(g, r, atol=BWD_ATOL, rtol=BWD_RTOL, err_msg=name)


def test_backward_causal_last_key_only_gets_last_query():
    q, k, v, do = rand_qkv(1, 1, 48, seed=7)
    do[:, :, -1] = 0.0
    _, dk, dv = flash_grads(q, k, v, do, causal=True)
    np.testing.assert_allclose(dk[:, :, -1], 0.0, atol=1e-6)
    np.testing.assert_allclose(dv[:, :, -1], 0.0, atol=1e-6)


@pytest.mark.parametrize("causal", [False, True])
def test_matches_needle_multihead_attention(causal):
    q, k, v, do = rand_qkv(2, 2, 40, seed=8)

    std = ndl.nn.MultiHeadAttention(causal=causal, device=DEV)
    tq, tk, tv = to_tensor(q, True), to_tensor(k, True), to_tensor(v, True)
    out_std, _ = std(tq, tk, tv)
    (out_std * to_tensor(do)).sum().backward()

    fq, fk, fv = to_tensor(q, True), to_tensor(k, True), to_tensor(v, True)
    out_fl = ndl.ops.flash_attention(fq, fk, fv, causal=causal)
    (out_fl * to_tensor(do)).sum().backward()

    np.testing.assert_allclose(out_fl.numpy(), out_std.numpy(), atol=1e-4, rtol=1e-3)
    for a, b in ((fq, tq), (fk, tk), (fv, tv)):
        np.testing.assert_allclose(a.grad.numpy(), b.grad.numpy(), atol=BWD_ATOL, rtol=BWD_RTOL)


FWD_CONFIGS = [(16, 32, 128), (32, 32, 128), (32, 32, 256), (32, 64, 128), (64, 32, 128), (64, 32, 256)]
BWD_CONFIGS = [
    (32, 32, 4, 4, 128), (16, 32, 4, 4, 128), (32, 32, 2, 4, 128), (32, 32, 4, 2, 128),
    (32, 32, 8, 4, 128), (32, 32, 4, 8, 128), (32, 32, 4, 4, 64), (32, 32, 4, 4, 256),
]


def nd_arrays(*xs):
    return [nd.array(x, device=DEV).compact() for x in xs]


@pytest.mark.parametrize("br,bc,threads", FWD_CONFIGS)
@pytest.mark.parametrize("causal", [False, True])
def test_forward_all_tile_configs(br, bc, threads, causal):
    B, H, N = 2, 2, 131
    q, k, v, _ = rand_qkv(B, H, N, seed=9)
    aq, ak, av = nd_arrays(q, k, v)
    out = nd.NDArray.make((B, H, N, D), device=DEV)
    lse = nd.NDArray.make((B, H, N), device=DEV)
    DEV.flash_attention_forward(aq._handle, ak._handle, av._handle, out._handle, lse._handle,
                                B, H, N, D, causal, br=br, bc=bc, num_threads=threads)
    ref, ref_lse, _ = ref_forward(q, k, v, causal)
    np.testing.assert_allclose(out.numpy(), ref, atol=FWD_ATOL, rtol=FWD_RTOL)
    np.testing.assert_allclose(lse.numpy(), ref_lse, atol=FWD_ATOL, rtol=FWD_RTOL)


@pytest.mark.parametrize("br,bc,tm,tn,threads", BWD_CONFIGS)
@pytest.mark.parametrize("use_fma", [False, True])
@pytest.mark.parametrize("causal", [False, True])
def test_backward_all_tile_configs(br, bc, tm, tn, threads, use_fma, causal):
    B, H, N = 2, 2, 131
    q, k, v, do = rand_qkv(B, H, N, seed=10)
    o, lse, _ = ref_forward(q, k, v, causal)
    aq, ak, av, ao, alse, ado = nd_arrays(q, k, v, o.astype(np.float32),
                                          lse.astype(np.float32), do)
    dq, dk, dv = (nd.NDArray.make((B, H, N, D), device=DEV) for _ in range(3))
    DEV.flash_attention_backward(aq._handle, ak._handle, av._handle, ao._handle, alse._handle,
                                 ado._handle, dq._handle, dk._handle, dv._handle,
                                 B, H, N, D, causal, br=br, bc=bc, tm=tm, tn=tn,
                                 num_threads=threads, use_fma=use_fma)
    for name, g, r in zip(("dQ", "dK", "dV"), (dq, dk, dv), ref_backward(q, k, v, do, causal)):
        np.testing.assert_allclose(g.numpy(), r, atol=BWD_ATOL, rtol=BWD_RTOL, err_msg=name)


def test_rejects_unsupported_head_dim():
    x = np.zeros((1, 1, 8, 32), dtype=np.float32)
    with pytest.raises(Exception):
        ndl.ops.flash_attention(to_tensor(x), to_tensor(x), to_tensor(x)).numpy()


def test_rejects_mismatched_shapes():
    a = np.zeros((1, 1, 8, D), dtype=np.float32)
    b = np.zeros((1, 1, 9, D), dtype=np.float32)
    with pytest.raises(Exception):
        ndl.ops.flash_attention(to_tensor(a), to_tensor(b), to_tensor(b)).numpy()
