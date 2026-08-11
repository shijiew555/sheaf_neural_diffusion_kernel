"""Kernel 3, optimized forward. Forward-only optimization of the kernel 1/2
forward kernel; the fusion boundary, block mapping, and everything that stays
in pytorch are unchanged.

The two shipped changes (see experiments.md, kernel 3 section):
  K3-1  template the kernel on d and remove integer division from the inner
        loops, so every per-edge loop unrolls;
  K3-2  cap registers with __launch_bounds__ so more blocks are resident per SM.
Both preserve the order of every floating point sum, so the forward output is
bitwise identical to kernel 2's.

Grad-requiring calls delegate to mykernel_2_simple_fusing_with_backward, whose
fused deterministic backward remains the complete submission; the forward-only
timed path is what this kernel optimizes.
"""

import pathlib

import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

import mykernel_2_simple_fusing_with_backward as k2
import reference as ref

_CPP_DECL = """
#include <torch/extension.h>
void sheaf_step(torch::Tensor Zin, torch::Tensor Zout, torch::Tensor PR,
                torch::Tensor rowptr, torch::Tensor col, torch::Tensor s,
                torch::Tensor c, torch::Tensor alpha,
                int64_t d, int64_t f, int64_t k);
"""

_ext = None


def _load():
    global _ext
    if _ext is None:
        cuh = pathlib.Path(__file__).with_suffix('.cuh').read_text()
        _ext = load_inline(name='sheaf_kernel_3_unrolled_forward',
                           cpp_sources=[_CPP_DECL], cuda_sources=[cuh],
                           functions=['sheaf_step'], extra_cuda_cflags=['-O3'])
    return _ext


def sheaf_layer(X, edge_index, rev, deg, W_phi, W1, W2, eps, gamma, T=8):
    """
    # X (n, d, f) float32 or float64
    # edge_index (2, M) int32, symmetric, sorted by row, no self loops
    # rev (M,) int64, index of the reverse edge
    # deg (n,) float32, regardless of the working dtype
    # returns (n, d, f) same dtype and device as X
    """
    if not X.is_cuda:
        return ref.sheaf_layer(X, edge_index, rev, deg, W_phi, W1, W2, eps,
                               gamma, T=T)
    needs_grad = torch.is_grad_enabled() and any(
        t.requires_grad for t in (X, W_phi, W1, W2, eps, gamma))
    if needs_grad:
        return k2.sheaf_layer(X, edge_index, rev, deg, W_phi, W1, W2, eps,
                              gamma, T=T)

    ext = _load()
    n, d, f = X.shape
    k = d * (d - 1) // 2
    rowptr, col = k2._csr(edge_index, n)
    s, c, alpha = k2._coeffs(deg, gamma, X.dtype)
    w_lr = k2._w_lr(W_phi, d * f)

    Z = k2._dense_mix(X, W1, W2)
    for _ in range(T):
        PR = Z.reshape(n, d * f) @ w_lr
        Z_next = torch.empty_like(Z)
        ext.sheaf_step(Z, Z_next, PR, rowptr, col, s, c, alpha, d, f, k)
        Z = Z_next
    return (1.0 + torch.tanh(eps)).view(1, d, 1) * X - F.elu(Z)
