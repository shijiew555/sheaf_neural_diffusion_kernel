"""Profiling driver. Launch under nsys or ncu.

Produces no timing or benchmark output; bench.py owns that. This runs WARMUP
iterations before cudaProfilerStart, so a capture range of cudaProfilerApi
(nsys) or --profile-from-start off (ncu) sees only steady state. Each profiled
iteration is wrapped in an NVTX range: fwd for the forward call, and with
--backward also bwd around autograd.grad.
See the profiling commands in README.md, section 1.
"""

import argparse
import importlib

import torch
from torch.utils import cpp_extension

import reference as ref

# This driver is only ever run under a profiler, so every kernel it builds is
# compiled with -lineinfo, which lets ncu attribute counters to cuda c++ source
# lines instead of sass alone. The flag emits a line table and changes no code
# generation, so the profiled build behaves like the shipped one. bench.py is
# unaffected; it imports the kernels without going through this module.
_load_inline = cpp_extension.load_inline


def load_inline(*args, **kwargs):
    flags = kwargs.get('extra_cuda_cflags', []) + ['-lineinfo']
    return _load_inline(*args, **{**kwargs, 'extra_cuda_cflags': flags})


cpp_extension.load_inline = load_inline

GRAPHS = {
    'G1': dict(n=200_000, avg_deg=12),
    'G2': dict(n=1_000_000, avg_deg=20),
}
WARMUP = 2


def build(graph, d, f, device, dtype, seed=0):
    cfg = GRAPHS[graph]
    n = cfg['n']
    ei = ref.powerlaw_graph(n, cfg['avg_deg'], seed=seed).to(device)
    rev = ref.reverse_permutation(ei, n).to(device)
    deg = ref.degrees(ei, n).to(device)
    params = ref.make_params(d, f, device, dtype, seed)
    g = torch.Generator(device='cpu').manual_seed(seed + 1)
    X = torch.randn(n, d, f, generator=g).to(device=device, dtype=dtype)
    return X, ei, rev, deg, params


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--impl', default='mykernel')
    p.add_argument('--graph', default='G2', choices=list(GRAPHS))
    p.add_argument('-d', type=int, default=4)
    p.add_argument('-f', type=int, default=32)
    p.add_argument('--T', type=int, default=8)
    p.add_argument('--iters', type=int, default=1)
    p.add_argument('--backward', action='store_true')
    a = p.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    fn = ref.sheaf_layer if a.impl == 'reference' else \
        getattr(importlib.import_module(a.impl), 'sheaf_layer')

    X, ei, rev, deg, params = build(a.graph, a.d, a.f, device, torch.float32)
    if a.backward:
        X = X.requires_grad_(True)
        params = [q.requires_grad_(True) for q in params]
        g = torch.randn_like(X)
    args = (X, ei, rev, deg, *params)
    cuda = device == 'cuda'
    sync = torch.cuda.synchronize if cuda else lambda: None

    def one_iter():
        torch.cuda.nvtx.range_push('fwd')
        out = fn(*args, T=a.T)
        torch.cuda.nvtx.range_pop()
        if a.backward:
            # nvtx ranges are per-thread, and the autograd engine runs backward
            # on its own thread, so without this the bwd range would project no
            # gpu ops at all
            with torch.autograd.set_multithreading_enabled(False):
                torch.cuda.nvtx.range_push('bwd')
                torch.autograd.grad(out, [X] + params, g)
                torch.cuda.nvtx.range_pop()

    for _ in range(WARMUP):
        one_iter()
    sync()

    if cuda:
        torch.cuda.cudart().cudaProfilerStart()
    for _ in range(a.iters):
        one_iter()
    sync()
    if cuda:
        torch.cuda.cudart().cudaProfilerStop()


if __name__ == '__main__':
    main()
