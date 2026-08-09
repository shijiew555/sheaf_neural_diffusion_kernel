"""Kernel 1, simple fusing. One fused CUDA kernel per diffusion step.

Stage 1 (dense mixing) and stage 6 (residual) run once per layer and stay in
pytorch.
Inside each step the node-side MLP projections run as one cublas GEMM, and
stages 2-5 run in the fused kernel in mykernel_1_simple_fusing.cuh.
Backward is not fused yet; grad-requiring calls fall back to the reference so
autograd still works.
"""

import pathlib

import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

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
        _ext = load_inline(name='sheaf_kernel_1_simple_fusing',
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
    needs_grad = torch.is_grad_enabled() and any(
        t.requires_grad for t in (X, W_phi, W1, W2, eps, gamma))
    if needs_grad or not X.is_cuda:
        return ref.sheaf_layer(X, edge_index, rev, deg, W_phi, W1, W2, eps,
                               gamma, T=T)

    ext = _load()
    n, d, f = X.shape
    k = d * (d - 1) // 2
    row, col = edge_index
    col = col.contiguous()
    rowptr = torch.searchsorted(
        row, torch.arange(n + 1, device=X.device, dtype=row.dtype))

    # once-per-layer coefficients, same torch ops as the reference
    deg = deg.to(dtype=X.dtype)
    s = (deg + 1.0).pow(-0.5)
    c = deg / (deg + 1.0)
    alpha = 0.5 * torch.sigmoid(gamma)

    # stage 1, dense mixing
    Z = torch.einsum('ab,nbf->naf', W1, X)
    Z = torch.einsum('naf,fg->nag', Z, W2).contiguous()

    # stage 2, node side: theta = tanh(W_L z_v + W_R z_u), so each node is
    # projected once per step instead of once per incident edge
    w_lr = torch.cat([W_phi[:, :d * f], W_phi[:, d * f:]], dim=0).t().contiguous()

    for _ in range(T):
        PR = Z.reshape(n, d * f) @ w_lr  # (n, 2k): P_v rows then R_v rows
        Z_next = torch.empty_like(Z)
        ext.sheaf_step(Z, Z_next, PR, rowptr, col, s, c, alpha, d, f, k)
        Z = Z_next

    # stage 6, residual
    return (1.0 + torch.tanh(eps)).view(1, d, 1) * X - F.elu(Z)
