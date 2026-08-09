
# import argparse
# import importlib
# import time
import torch

import reference as ref




# Util functions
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

def build(name, d, f, device, dtype, seed=0):
    cfg = GRAPHS[name]
    ei = ref.powerlaw_graph(cfg['n'], cfg['avg_deg'], seed=seed).to(device)
    rev = ref.reverse_permutation(ei, cfg['n']).to(device)
    deg = ref.degrees(ei, cfg['n']).to(device)
    params = ref.make_params(d, f, device, dtype, seed)
    g = torch.Generator(device='cpu').manual_seed(seed + 1)
    X = torch.randn(cfg['n'], d, f, generator=g).to(device=device, dtype=dtype)
    return X, ei, rev, deg, params

# hyperparams:
d = 4
f = 32
GRAPHS = {
    'G0': dict(n=20_000,    avg_deg=8),
    'G1': dict(n=200_000,   avg_deg=12),
    'G2': dict(n=1_000_000, avg_deg=20),
    'G3': dict(n=4_000_000, avg_deg=30),
}
graph_name = 'G2'



# genenrate graph
device = 'cuda'
X, ei, rev, deg, params = build(graph_name, d, f, device, torch.float32)
n, M = X.shape[0], ei.shape[1]

print("degree skewness: ", torch.histc(deg, 10, 0, 2000).int().tolist())
print("number of nodes: ", , deg.numel())

