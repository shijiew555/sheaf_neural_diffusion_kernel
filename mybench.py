"""Profiling driver: forward pass only, G2 only. Launch under nsys or ncu.

Produces no timing or benchmark output; bench.py owns that. This runs WARMUP
iterations before cudaProfilerStart, so a capture range of cudaProfilerApi
(nsys) or --profile-from-start off (ncu) sees only steady state. Each profiled
iteration is wrapped in an NVTX range named fwd.
See the profile commands section of experiments.md.
"""

import argparse
import importlib
import torch

import reference as ref

G2 = dict(n=1_000_000, avg_deg=20)
WARMUP = 2


def build(d, f, device, dtype, seed=0):
    n = G2['n']
    ei = ref.powerlaw_graph(n, G2['avg_deg'], seed=seed).to(device)
    rev = ref.reverse_permutation(ei, n).to(device)
    deg = ref.degrees(ei, n).to(device)
    params = ref.make_params(d, f, device, dtype, seed)
    g = torch.Generator(device='cpu').manual_seed(seed + 1)
    X = torch.randn(n, d, f, generator=g).to(device=device, dtype=dtype)
    return X, ei, rev, deg, params


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--impl', default='mykernel')
    p.add_argument('-d', type=int, default=4)
    p.add_argument('-f', type=int, default=32)
    p.add_argument('--T', type=int, default=8)
    p.add_argument('--iters', type=int, default=1)
    a = p.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    fn = ref.sheaf_layer if a.impl == 'reference' else \
        getattr(importlib.import_module(a.impl), 'sheaf_layer')

    X, ei, rev, deg, params = build(a.d, a.f, device, torch.float32)
    args = (X, ei, rev, deg, *params)
    cuda = device == 'cuda'
    sync = torch.cuda.synchronize if cuda else lambda: None

    for _ in range(WARMUP):
        fn(*args, T=a.T)
    sync()

    if cuda:
        torch.cuda.cudart().cudaProfilerStart()

    for _ in range(a.iters):
        torch.cuda.nvtx.range_push('fwd')
        fn(*args, T=a.T)
        torch.cuda.nvtx.range_pop()
    sync()

    if cuda:
        torch.cuda.cudart().cudaProfilerStop()


if __name__ == '__main__':
    main()
