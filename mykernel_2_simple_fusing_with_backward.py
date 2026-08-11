"""Kernel 2, simple fusing with a deterministic backward pass.

Forward is kernel 1 unchanged: one fused CUDA kernel per diffusion step
(stages 2-5), per-node MLP projections as one cublas GEMM per step,
block-per-node CSR walk (mykernel_2_simple_fusing_with_backward.cuh).

Backward is a custom autograd.Function over the whole layer. The forward
checkpoints the per-step states (every CKPT_STRIDE interior steps); the
backward walks the steps in reverse and, per step, computes dZ, dPR and
dalpha with either

  - a plain pytorch implementation (USE_FUSED_BACKWARD = False), vectorized
    over edges, kept as the readable definition of the backward math, or
  - the fused backward kernel (USE_FUSED_BACKWARD = True), same
    block-per-node mapping as the forward.

Neither mode uses index_add_ or atomics: per-node reductions run in fixed
edge order (cumsum differences in the plain mode, the CSR walk in the fused
mode), so gradients are bitwise deterministic run to run.
"""

import pathlib

import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

import reference as ref

USE_FUSED_BACKWARD = True   # hardcoded switch between fused backward kernel and Pytorch kernel
CKPT_STRIDE = 2             # keep every CKPT_STRIDE-th interior state Z_t
# The fused backward is templated on d and only instantiated for d in [2, 12]
# (the switch in sheaf_step_backward)
_FUSED_MAX_D = 12

_CPP_DECL = """
#include <torch/extension.h>
void sheaf_step(torch::Tensor Zin, torch::Tensor Zout, torch::Tensor PR,
                torch::Tensor rowptr, torch::Tensor col, torch::Tensor s,
                torch::Tensor c, torch::Tensor alpha,
                int64_t d, int64_t f, int64_t k);
void sheaf_step_backward(torch::Tensor Z, torch::Tensor G, torch::Tensor PR,
                         torch::Tensor dZ, torch::Tensor dPR, torch::Tensor dAlpha,
                         torch::Tensor rowptr, torch::Tensor col, torch::Tensor s,
                         torch::Tensor c, torch::Tensor alpha,
                         int64_t d, int64_t f, int64_t k);
"""

_ext = None


def _load():
    global _ext
    if _ext is None:
        cuh = pathlib.Path(__file__).with_suffix('.cuh').read_text()
        _ext = load_inline(name='sheaf_kernel_2_simple_fusing_with_backward',
                           cpp_sources=[_CPP_DECL], cuda_sources=[cuh],
                           functions=['sheaf_step', 'sheaf_step_backward'],
                           extra_cuda_cflags=['-O3'])
    return _ext


# ---------- computations shared by forward and backward ----------

def _csr(edge_index, n):
    row = edge_index[0]
    col = edge_index[1].contiguous()
    rowptr = torch.searchsorted(
        row, torch.arange(n + 1, device=row.device, dtype=row.dtype))
    return rowptr, col


def _coeffs(deg, gamma, dtype):
    deg = deg.to(dtype=dtype)
    s = (deg + 1.0).pow(-0.5)
    c = deg / (deg + 1.0)
    alpha = 0.5 * torch.sigmoid(gamma)
    return s, c, alpha


def _w_lr(W_phi, df):
    # theta = tanh(W_L z_v + W_R z_u); stack both halves so P and R come from
    # one GEMM: PR = z_flat @ w_lr, (n, 2k) with P rows then R rows
    return torch.cat([W_phi[:, :df], W_phi[:, df:]], dim=0).t().contiguous()


def _dense_mix(X, W1, W2):
    Z = torch.einsum('ab,nbf->naf', W1, X)
    return torch.einsum('naf,fg->nag', Z, W2).contiguous()


def _step_forward(ext, Z, w_lr, rowptr, col, s, c, alpha, d, f, k):
    n = Z.shape[0]
    PR = Z.reshape(n, d * f) @ w_lr
    Z_next = torch.empty_like(Z)
    ext.sheaf_step(Z, Z_next, PR, rowptr, col, s, c, alpha, d, f, k)
    return Z_next


# ---------- plain pytorch backward ----------

def _seg_sum(x, rowptr):
    """Deterministic segment sum over the row-sorted edge axis: cumsum
    differences instead of index_add_, so the result is bitwise reproducible."""
    cs = torch.cat([torch.zeros_like(x[:1]), x.cumsum(0)], dim=0)
    return cs[rowptr[1:]] - cs[rowptr[:-1]]


def _householder_backward(theta, dQ, d):
    """dtheta from dQ through Q = H_0 H_1 ... H_{d-2}.

    Recomputes the suffix products Q_i = H_i ... H_{d-2} exactly as
    reference.householder_product builds them, then peels one reflection per
    iteration: with Q_i = (I - beta v v^T) Q_{i+1}, beta = 2/v^T v and
    S = dQ_i, w = Q_{i+1}^T v,
      dv       = beta^2 (v^T S w) v - beta (S w + Q_{i+1} S^T v)
      dQ_{i+1} = (I - beta v v^T) S
    and only the entries of dv below the diagonal are theta gradients.
    """
    E = theta.shape[0]
    rows, cols = ref.tril_index_pairs(d)
    A = torch.eye(d, dtype=theta.dtype, device=theta.device).expand(E, d, d).clone()
    A[:, rows.to(theta.device), cols.to(theta.device)] = theta

    suffix = [torch.eye(d, dtype=theta.dtype, device=theta.device).expand(E, d, d)]
    Q = suffix[0]
    for i in range(d - 2, -1, -1):
        v = A[:, :, i]
        vtv = (v * v).sum(dim=1, keepdim=True)
        vtQ = torch.einsum('ea,eab->eb', v, Q)
        Q = Q - 2.0 * torch.einsum('ea,eb->eab', v / vtv, vtQ)
        suffix.append(Q)
    # suffix[d - 1 - i] is Q_i, so Q_{i+1} = suffix[d - 2 - i]

    S = dQ
    dtheta = torch.empty_like(theta)
    for i in range(d - 1):
        Qn = suffix[d - 2 - i]
        v = A[:, :, i]
        beta = 2.0 / (v * v).sum(dim=1, keepdim=True)
        w = torch.einsum('eab,ea->eb', Qn, v)
        Sw = torch.einsum('eab,eb->ea', S, w)
        QnStv = torch.einsum('eab,eb->ea', Qn, torch.einsum('eab,ea->eb', S, v))
        dv = beta * beta * (v * Sw).sum(dim=1, keepdim=True) * v - beta * (Sw + QnStv)
        base = i * (d - 1) - i * (i - 1) // 2
        dtheta[:, base:base + d - 1 - i] = dv[:, i + 1:]
        vTS = torch.einsum('ea,eab->eb', v, S)
        S = S - torch.einsum('ea,eb->eab', beta * v, vTS)
    return dtheta


def _step_backward_plain(Z, G, PR, edge_index, rev, rowptr, s, c, alpha, d, f, k):
    """Backward of one euler step. Returns (dZ_partial, dPR, dalpha); the MLP
    term dPR @ w_lr^T and the dW_phi fold are applied by the caller.

    Uses the transport symmetry B_e^T = B_rev(e): the state gradient is a
    message pass with the same maps, dZ_v += alpha * sum_e B_e G_u, and every
    per-edge gradient is computable from the two endpoint blocks alone.
    """
    n = Z.shape[0]
    row = edge_index[0].long()
    col = edge_index[1].long()
    P, R = PR[:, :k], PR[:, k:]
    theta = torch.tanh(P[row] + R[col])
    Q = ref.householder_product(theta, d)
    Qr = Q[rev]
    ss = (s[row] * s[col]).view(-1, 1, 1)
    B = torch.bmm(Q.transpose(1, 2), Qr) * ss

    Zc, Gc = Z[col], G[col]
    aggG = _seg_sum(torch.bmm(B, Gc).reshape(-1, d * f), rowptr).view(n, d, f)
    aggZ = _seg_sum(torch.bmm(B, Zc).reshape(-1, d * f), rowptr).view(n, d, f)
    dZ = (1.0 - alpha * c).view(-1, 1, 1) * G + alpha * aggG
    dalpha = (G * aggZ).sum() - (G * (c.view(-1, 1, 1) * Z)).sum()

    # dB_e = alpha G_v Z_u^T; dQ_e = ss Q_r (dB_e^T + dB_r)
    dB = alpha * torch.bmm(G[row], Zc.transpose(1, 2))
    dQ = ss * torch.bmm(Qr, dB.transpose(1, 2) + dB[rev])
    dtheta = _householder_backward(theta, dQ, d)
    dpre = dtheta * (1.0 - theta * theta)
    dP = _seg_sum(dpre, rowptr)             # dpre_e lands in P of the row node
    dR = _seg_sum(dpre[rev], rowptr)        # dpre_rev(e) lands in R of the row node
    return dZ, torch.cat([dP, dR], dim=1), dalpha


def _step_backward_fused(ext, Z, G, PR, rowptr, col, s, c, alpha, d, f, k):
    """Same contract as _step_backward_plain, one fused kernel launch."""
    n = Z.shape[0]
    dZ = torch.empty_like(Z)
    dPR = torch.empty(n, 2 * k, dtype=Z.dtype, device=Z.device)
    dalpha = torch.empty(n, dtype=Z.dtype, device=Z.device)
    ext.sheaf_step_backward(Z, G.contiguous(), PR, dZ, dPR, dalpha,
                            rowptr, col, s, c, alpha, d, f, k)
    return dZ, dPR, dalpha.sum()


# ---------- the layer ----------

class _SheafLayer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, X, edge_index, rev, deg, W_phi, W1, W2, eps, gamma, T):
        ext = _load()
        n, d, f = X.shape
        k = d * (d - 1) // 2
        rowptr, col = _csr(edge_index, n)
        s, c, alpha = _coeffs(deg, gamma, X.dtype)
        w_lr = _w_lr(W_phi, d * f)

        # Z_0 is recomputed from X in backward and elu(Z_T) is recovered from
        # X and Y, so only interior states are checkpointed.
        stored_ts, states = [], []
        Z = _dense_mix(X, W1, W2)
        for t in range(T):
            if t >= 1 and (t - 1) % CKPT_STRIDE == 0:
                stored_ts.append(t)
                states.append(Z)
            Z = _step_forward(ext, Z, w_lr, rowptr, col, s, c, alpha, d, f, k)
        Y = (1.0 + torch.tanh(eps)).view(1, d, 1) * X - F.elu(Z)

        ctx.save_for_backward(X, edge_index, rev, W_phi, W1, W2, eps, gamma,
                              rowptr, col, s, c, alpha, Y)
        # checkpoints live on ctx directly (not save_for_backward) so backward
        # can drop each one as soon as its step is done, which caps peak memory
        ctx.states = states
        ctx.T = T
        ctx.dims = (d, f, k)
        ctx.stored_ts = stored_ts
        return Y

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dY):
        (X, edge_index, rev, W_phi, W1, W2, eps, gamma,
         rowptr, col, s, c, alpha, Y) = ctx.saved_tensors
        T, (d, f, k) = ctx.T, ctx.dims
        states, idx_of = ctx.states, {t: i for i, t in enumerate(ctx.stored_ts)}
        ctx.states = None
        ext = _load()
        n = X.shape[0]
        w_lr = _w_lr(W_phi, d * f)
        dY = dY.contiguous()
        fused = USE_FUSED_BACKWARD and d <= _FUSED_MAX_D

        def state(t):
            """Step input Z_t: checkpointed, or recomputed from the nearest
            earlier checkpoint (Z_0 comes from X)."""
            t0 = t
            while t0 > 0 and t0 not in idx_of:
                t0 -= 1
            Z = states[idx_of[t0]] if t0 > 0 else _dense_mix(X, W1, W2)
            for _ in range(t - t0):
                Z = _step_forward(ext, Z, w_lr, rowptr, col, s, c, alpha, d, f, k)
            return Z

        # stage 6, residual backward; elu(Z_T) is recovered from X and Y and
        # elu' = 1 where elu > 0 else elu + 1
        te = torch.tanh(eps)
        dX = (1.0 + te).view(1, d, 1) * dY
        deps = (1.0 - te * te) * torch.stack(
            [(dY[:, a, :] * X[:, a, :]).sum() for a in range(d)])
        elu = (1.0 + te).view(1, d, 1) * X
        elu -= Y
        G = torch.where(elu > 0, 1.0, elu + 1.0)
        del elu
        G = G.mul_(dY).neg_()

        # stages 2-5, per step in reverse
        dw_lr = torch.zeros_like(w_lr)
        dalpha = torch.zeros_like(alpha)
        for t in range(T - 1, -1, -1):
            Z = state(t)
            z_flat = Z.reshape(n, d * f)
            PR = z_flat @ w_lr
            if fused:
                dZ, dPR, dalpha_t = _step_backward_fused(
                    ext, Z, G, PR, rowptr, col, s, c, alpha, d, f, k)
            else:
                dZ, dPR, dalpha_t = _step_backward_plain(
                    Z, G, PR, edge_index, rev, rowptr, s, c, alpha, d, f, k)
            dw_lr = dw_lr + z_flat.t() @ dPR
            if t in idx_of:
                states[idx_of[t]] = None
            del Z, z_flat, PR
            dZ.view(n, d * f).addmm_(dPR, w_lr.t())  # fold the MLP term in place
            del dPR
            G = dZ
            dalpha = dalpha + dalpha_t

        # stage 1, dense mixing backward; G is now dZ_0
        XW2 = torch.matmul(X, W2)                    # X_v W2
        dW1 = torch.bmm(G, XW2.transpose(1, 2)).sum(dim=0)
        del XW2
        W1X = torch.matmul(W1, X)                    # W1 X_v
        dW2 = W1X.reshape(n * d, -1).t() @ G.reshape(n * d, -1)
        del W1X
        dY1 = torch.matmul(G, W2.t())
        dX = dX.add_(torch.matmul(W1.t(), dY1))
        del dY1

        dW_phi = torch.cat([dw_lr[:, :k].t(), dw_lr[:, k:].t()], dim=1)
        sig = torch.sigmoid(gamma)
        dgamma = dalpha * 0.5 * sig * (1.0 - sig)
        return dX, None, None, None, dW_phi, dW1, dW2, deps, dgamma, None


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
        return _SheafLayer.apply(X, edge_index, rev, deg, W_phi, W1, W2, eps,
                                 gamma, T)

    # forward only: kernel 1 path, no checkpoints
    ext = _load()
    n, d, f = X.shape
    k = d * (d - 1) // 2
    rowptr, col = _csr(edge_index, n)
    s, c, alpha = _coeffs(deg, gamma, X.dtype)
    w_lr = _w_lr(W_phi, d * f)
    Z = _dense_mix(X, W1, W2)
    for _ in range(T):
        Z = _step_forward(ext, Z, w_lr, rowptr, col, s, c, alpha, d, f, k)
    return (1.0 + torch.tanh(eps)).view(1, d, 1) * X - F.elu(Z)
