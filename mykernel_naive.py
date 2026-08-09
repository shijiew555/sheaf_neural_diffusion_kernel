"""Reference sheaf diffusion layer. Only depends on torch. Your kernel must match this."""

import math
from contextlib import contextmanager

import torch
import torch.nn.functional as F


@contextmanager
def _nvtx(name):
    """Label a stage so nsys can attribute GPU work back to the source."""
    torch.cuda.nvtx.range_push(name)
    try:
        yield
    finally:
        torch.cuda.nvtx.range_pop()


def tril_index_pairs(d):
    """Strict lower triangle positions in column major order."""
    rows, cols = [], []
    for i in range(d - 1):
        for j in range(i + 1, d):
            rows.append(j)
            cols.append(i)
    return torch.tensor(rows, dtype=torch.long), torch.tensor(cols, dtype=torch.long)


def householder_product(theta, d):
    """
    theta: (E, k)
    d: int
    """
    
    """Q = H_0 H_1 ... H_{d-2}, one Householder reflection per column of A."""
    E = theta.shape[0]
    assert theta.shape[1] == d * (d - 1) // 2
    # E = M

    rows, cols = tril_index_pairs(d)
    rows, cols = rows.to(theta.device), cols.to(theta.device)
    
    # rows: (k,)
    # cols: (k,)

    A = torch.eye(d, dtype=theta.dtype, device=theta.device).expand(E, d, d).clone()
    A[:, rows, cols] = theta
    # A: (M, d, d)

    Q = torch.eye(d, dtype=theta.dtype, device=theta.device).expand(E, d, d).clone()
    for i in range(d - 2, -1, -1):
        v = A[:, :, i]
        vtv = (v * v).sum(dim=1, keepdim=True)
        vtQ = torch.einsum('ea,eab->eb', v, Q)
        Q = Q - 2.0 * torch.einsum('ea,eb->eab', v / vtv, vtQ)
        
        # Q: (M, d, d)
        # v: (M, d)
        # vtv: (M, 1)
        # vtQ: (M, d)
    return Q


def reverse_permutation(edge_index, n):
    row, col = edge_index
    fwd = row.to(torch.int64) * n + col.to(torch.int64)
    bwd = col.to(torch.int64) * n + row.to(torch.int64)

    order = torch.argsort(fwd)
    pos = torch.searchsorted(fwd[order], bwd)
    assert torch.all(pos < fwd.numel())
    rev = order[pos]
    assert torch.equal(fwd[rev], bwd), "edge list is not symmetric"
    return rev


def degrees(edge_index, n):
    row = edge_index[0]
    deg = torch.zeros(n, dtype=torch.float32, device=row.device)
    deg.index_add_(0, row, torch.ones_like(row, dtype=torch.float32))
    return deg


def sheaf_layer(X, edge_index, rev, deg, W_phi, W1, W2, eps, gamma, T=8):
    """
    # X (n, d, f) float32 or float64
    # edge_index (2, M) int32, symmetric, sorted by row, no self loops
    # rev (M,) int64, index of the reverse edge
    # deg (n,) float32, regardless of the working dtype
    # returns (n, d, f) same dtype and device as X
    """
    n, d, f = X.shape
    row, col = edge_index
    
    # row: (M,)
    # col: (M,)

    # step 1, dense mixing; also the once-per-layer degree coefficients
    with _nvtx('1_dense_mixing'):
        # deg arrives in float32 regardless of the working dtype
        deg = deg.to(dtype=X.dtype)
        s = (deg + 1.0).pow(-0.5)
        ss = (s[row] * s[col]).view(-1, 1, 1)
        c = (deg / (deg + 1.0)).view(-1, 1, 1)
        alpha = 0.5 * torch.sigmoid(gamma)

        Z = torch.einsum('ab,nbf->naf', W1, X)
        Z = torch.einsum('naf,fg->nag', Z, W2)
        
        # deg: (n,)
        # s: (n,)
        # ss: (M, 1, 1)
        # c: (n, 1, 1)
        
    # the transport maps are rebuilt from the current state at every step
    for _ in range(T):
        with _nvtx('2_edge_mlp'):
            z_flat = Z.reshape(n, d * f)
            theta = torch.tanh(torch.cat([z_flat[row], z_flat[col]], dim=1) @ W_phi.t())
            
            # z_flat: (n, d * f)
            # z_flat[row]: (M, d * f)
            # z_flat[col]: (M, d * f)
            # torch.cat([z_flat[row], z_flat[col]], dim=1): (M, 2 * d * f)
            # W_phi.t(): (2 * d * f, k)
            # theta: (M, k)
            
        with _nvtx('3_orthogonal_map'):
            Q = householder_product(theta, d) 
            # Q: (M, d, d)
            
        with _nvtx('4_diffusion_operator'):
            B = torch.bmm(Q.transpose(1, 2), Q[rev]) * ss
            
            # B: (M, d, d)
            # Q.transpose(1, 2):  (M, d, d)
            # Q[rev]: (M, d, d)
            # torch.bmm(...): (M, d, d)

            LZ = torch.zeros_like(Z)
            LZ.index_add_(0, row, -torch.bmm(B, Z[col]))
            LZ = LZ + c * Z
            
            # LZ: (n, d, f)
            
        with _nvtx('5_euler_update'):
            Z = Z - alpha * LZ

    with _nvtx('6_residual_update'):
        return (1.0 + torch.tanh(eps)).view(1, d, 1) * X - F.elu(Z)


def make_params(d, f, device, dtype=torch.float32, seed=0):
    g = torch.Generator(device='cpu').manual_seed(seed)
    k = d * (d - 1) // 2
    out = [
        torch.randn(k, 2 * d * f, generator=g) / math.sqrt(2 * d * f),
        torch.randn(d, d, generator=g) / math.sqrt(d),
        torch.randn(f, f, generator=g) / math.sqrt(f),
        torch.zeros(d),
        torch.zeros(()),
    ]
    return [t.to(device=device, dtype=dtype) for t in out]


def symmetrize(edge_index, n):
    row = torch.cat([edge_index[0], edge_index[1]])
    col = torch.cat([edge_index[1], edge_index[0]])
    keep = row != col
    row, col = row[keep], col[keep]

    key = torch.unique(row.to(torch.int64) * n + col.to(torch.int64))
    return torch.stack([(key // n).to(torch.int32), (key % n).to(torch.int32)])


def powerlaw_graph(n, avg_deg, gamma=2.3, device='cpu', seed=0):
    """Configuration model with power law degrees."""
    g = torch.Generator(device='cpu').manual_seed(seed)
    u = torch.rand(n, generator=g).clamp_min(1e-12)
    dg = u.pow(-1.0 / (gamma - 1.0))
    dg = (dg * (avg_deg / dg.mean())).round().clamp(1, int(n ** 0.5)).to(torch.int64)
    if dg.sum() % 2:
        dg[0] += 1

    stubs = torch.repeat_interleave(torch.arange(n), dg)
    stubs = stubs[torch.randperm(stubs.numel(), generator=g)]
    return symmetrize(torch.stack([stubs[0::2], stubs[1::2]]), n).to(device)
