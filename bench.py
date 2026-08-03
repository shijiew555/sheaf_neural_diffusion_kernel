"""Benchmark harness. Do not modify. Run as python bench.py --impl mykernel --graph G1"""

import argparse
import importlib
import time
import torch

import reference as ref

GRAPHS = {
    'G0': dict(n=20_000,    avg_deg=8),
    'G1': dict(n=200_000,   avg_deg=12),
    'G2': dict(n=1_000_000, avg_deg=20),
    'G3': dict(n=4_000_000, avg_deg=30),
}

# peak allocated memory caps in GiB, (forward, forward+backward), at d=4, f=32, fp32, T=8
CAPS = {
    'G1': (1.0, 1.3),
    'G2': (5.0, 6.0),
    'G3': (20.0, 26.0),
}

T_BENCH = 8
# speed floors over the reference, forward on G1 and G2, forward plus backward on G1
SPEED_GATE = 3.0
BWD_SPEED_GATE = 2.0
GRAD_NAMES = ('dX', 'dW_phi', 'dW1', 'dW2', 'deps', 'dgamma')
INPUT_NAMES = ('X', 'edge_index', 'rev', 'deg', 'W_phi', 'W1', 'W2', 'eps', 'gamma')

FWD_TOL = {torch.float64: (1e-10, 1e-11), torch.float32: (2e-4, 2e-5)}
GRAD_TOL = (1e-8, 1e-10)


def build(name, d, f, device, dtype, seed=0):
    cfg = GRAPHS[name]
    ei = ref.powerlaw_graph(cfg['n'], cfg['avg_deg'], seed=seed).to(device)
    rev = ref.reverse_permutation(ei, cfg['n']).to(device)
    deg = ref.degrees(ei, cfg['n']).to(device)
    params = ref.make_params(d, f, device, dtype, seed)
    g = torch.Generator(device='cpu').manual_seed(seed + 1)
    X = torch.randn(cfg['n'], d, f, generator=g).to(device=device, dtype=dtype)
    return X, ei, rev, deg, params


def check_contract(got, want, label):
    if not isinstance(got, torch.Tensor):
        raise AssertionError(f"{label}: expected a tensor, got {type(got).__name__}")
    for attr in ('shape', 'dtype', 'device'):
        a, b = getattr(got, attr), getattr(want, attr)
        if a != b:
            raise AssertionError(f"{label}: {attr} is {a}, expected {b}")
    if not torch.isfinite(got).all():
        raise AssertionError(f"{label}: output contains non-finite values")


def check_unchanged(tensors, snapshots):
    for name, t, s in zip(INPUT_NAMES, tensors, snapshots):
        if not torch.equal(t, s):
            raise AssertionError(f"input {name} was modified in place")


def compare(got, want, label, rtol, atol):
    check_contract(got, want, label)
    err = (got.to(torch.float64) - want.to(torch.float64)).abs().max().item()
    ok = bool(torch.isclose(got.to(torch.float64), want.to(torch.float64),
                            rtol=rtol, atol=atol).all())
    print(f"  {label:>22}  max abs err {err:.3e}   {'PASS' if ok else 'FAIL'}")
    if not ok:
        raise AssertionError(f"{label}: outputs differ beyond rtol={rtol}, atol={atol}")


def correctness(fn, device):
    cases = [
        (4, 32, torch.float64, 1, 0),
        (4, 32, torch.float64, T_BENCH, 0),
        (4, 32, torch.float32, T_BENCH, 17),
        (3, 8,  torch.float64, T_BENCH, 5),
        (8, 16, torch.float64, T_BENCH, 9),
    ]
    for d, f, dtype, T, seed in cases:
        X, ei, rev, deg, params = build('G0', d, f, device, dtype, seed)
        inputs = (X, ei, rev, deg, *params)
        snaps = tuple(t.clone() for t in inputs)
        want = ref.sheaf_layer(X, ei, rev, deg, *params, T=T)
        got = fn(X, ei, rev, deg, *params, T=T)
        check_unchanged(inputs, snaps)
        rtol, atol = FWD_TOL[dtype]
        label = f"d={d} f={f} T={T} {'fp64' if dtype == torch.float64 else 'fp32'}"
        compare(got, want, label, rtol, atol)


def grads_of(fn, X, ei, rev, deg, params, seed_grad, T):
    X = X.detach().clone().requires_grad_(True)
    params = [p.detach().clone().requires_grad_(True) for p in params]
    out = fn(X, ei, rev, deg, *params, T=T)
    return torch.autograd.grad(out, [X] + params, seed_grad, allow_unused=True)


def gradcheck(fn, d, f, device):
    X, ei, rev, deg, params = build('G0', d, f, device, torch.float64, seed=23)
    g = torch.Generator(device='cpu').manual_seed(24)
    seed_grad = torch.randn(X.shape, generator=g, dtype=X.dtype).to(device)

    want = grads_of(ref.sheaf_layer, X, ei, rev, deg, params, seed_grad, T_BENCH)
    got = grads_of(fn, X, ei, rev, deg, params, seed_grad, T_BENCH)
    rtol, atol = GRAD_TOL
    for name, a, b in zip(GRAD_NAMES, want, got):
        if a is None:
            raise AssertionError(f"reference gradient {name} is unexpectedly missing")
        if b is None:
            raise AssertionError(f"gradient {name} is missing (None)")
        compare(b, a, name, rtol, atol)


def determinism(fn, X, ei, rev, deg, params, label):
    y1 = fn(X, ei, rev, deg, *params, T=T_BENCH)
    # cloned inputs, so a cache keyed on tensor identity cannot echo the first run
    y2 = fn(X.clone(), ei.clone(), rev.clone(), deg.clone(),
            *[p.clone() for p in params], T=T_BENCH)
    same = torch.equal(y1, y2)
    print(f"  {label:>22}  bitwise identical      {'PASS' if same else 'FAIL'}")
    if not same:
        raise AssertionError(
            f"{label}: two runs on identical inputs differ. The kernel must be "
            f"run-to-run deterministic; unordered atomic accumulation is not.")


def backward_determinism(fn, d, f, device):
    X, ei, rev, deg, params = build('G0', d, f, device, torch.float32, seed=41)
    g = torch.Generator(device='cpu').manual_seed(42)
    seed_grad = torch.randn(X.shape, generator=g, dtype=X.dtype).to(device)
    g1 = grads_of(fn, X, ei, rev, deg, params, seed_grad, T_BENCH)
    g2 = grads_of(fn, X, ei, rev, deg, params, seed_grad, T_BENCH)
    for name, a, b in zip(GRAD_NAMES, g1, g2):
        same = (a is None and b is None) or (a is not None and b is not None
                                             and torch.equal(a, b))
        print(f"  {name:>22}  bitwise identical      {'PASS' if same else 'FAIL'}")
        if not same:
            raise AssertionError(
                f"backward is not run-to-run deterministic in {name}. Gradient "
                f"accumulation must use deterministic reductions, which excludes "
                f"atomic scatter in the backward as well.")


def perturb_(X):
    """Drift X in place before every timed call, so a cached output cannot stand
    in for computation."""
    with torch.no_grad():
        X.view(-1)[:min(4096, X.numel())].add_(1e-3)


def check_timed_output(fn, X, ei, rev, deg, params, T):
    """One extra call after the timed loop, checked against the reference on the
    current values."""
    got = fn(X, ei, rev, deg, *params, T=T)
    if isinstance(got, torch.Tensor):
        got = got.detach()
    with torch.no_grad():
        want = ref.sheaf_layer(X.detach(), ei, rev, deg,
                               *[p.detach() for p in params], T=T)
    rtol, atol = FWD_TOL[torch.float32]
    compare(got, want, 'timed-path output', rtol, atol)


def timeit(fn, args, iters, warmup=20, perturb=None):
    sync = torch.cuda.synchronize if torch.cuda.is_available() else lambda: None
    for _ in range(warmup):
        if perturb is not None:
            perturb()
        fn(*args)
    sync()
    t0 = time.perf_counter()
    for _ in range(iters):
        if perturb is not None:
            perturb()
        fn(*args)
    sync()
    return (time.perf_counter() - t0) / iters


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--impl', default='reference')
    p.add_argument('--graph', default='G1', choices=list(GRAPHS))
    p.add_argument('-d', type=int, default=4)
    p.add_argument('-f', type=int, default=32)
    p.add_argument('--T', type=int, default=T_BENCH)
    p.add_argument('--iters', type=int, default=50)
    p.add_argument('--backward', action='store_true')
    p.add_argument('--skip-checks', action='store_true')
    a = p.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    fn = ref.sheaf_layer if a.impl == 'reference' else \
        getattr(importlib.import_module(a.impl), 'sheaf_layer')

    if not a.skip_checks and a.impl != 'reference':
        print("correctness")
        correctness(fn, device)
        print("gradients")
        gradcheck(fn, a.d, a.f, device)
        print("determinism")
        X0, ei0, rev0, deg0, p0 = build('G0', a.d, a.f, device, torch.float32, seed=31)
        determinism(fn, X0, ei0, rev0, deg0, p0, 'G0 fp32')
        print("backward determinism")
        backward_determinism(fn, a.d, a.f, device)

    X, ei, rev, deg, params = build(a.graph, a.d, a.f, device, torch.float32)
    n, M = X.shape[0], ei.shape[1]

    if not a.skip_checks and a.impl != 'reference':
        determinism(fn, X, ei, rev, deg, params, f"{a.graph} fp32")

    g = torch.randn_like(X)
    if a.backward:
        X = X.requires_grad_(True)
        params = [q.clone().requires_grad_(True) for q in params]

        def step(*args):
            out = fn(*args, T=a.T)
            torch.autograd.grad(out, [X] + params, g)
        target = step
    else:
        def target(*args):
            fn(*args, T=a.T)

    def perturb():
        perturb_(X)

    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    dt = timeit(target, (X, ei, rev, deg, *params), a.iters, perturb=perturb)
    peak = torch.cuda.max_memory_allocated() / 2**30 if device == 'cuda' else float('nan')
    static = sum(t.numel() * t.element_size()
                 for t in [X, ei, rev, deg, *params]) + X.numel() * X.element_size()

    print(f"\n{a.impl} on {a.graph}  n={n:,}  M={M:,}  d={a.d}  f={a.f}  T={a.T}  "
          f"{'fwd+bwd' if a.backward else 'fwd'}")
    print(f"  time             {dt * 1e3:9.3f} ms")
    print(f"  edge steps/s     {M * a.T / dt / 1e9:9.3f} G")
    print(f"  peak mem         {peak:9.2f} GiB")
    print(f"  static tensors   {static / 2**30:9.3f} GiB")

    enforce = (device == 'cuda' and a.impl != 'reference' and a.graph in CAPS
               and a.d == 4 and a.f == 32 and a.T == T_BENCH)
    if enforce:
        cap = CAPS[a.graph][1 if a.backward else 0]
        ok = peak <= cap
        print(f"  memory cap       {cap:9.2f} GiB          {'PASS' if ok else 'FAIL'}")
        if not ok:
            raise AssertionError(
                f"peak allocation {peak:.2f} GiB exceeds the {cap:.2f} GiB cap for "
                f"{a.graph} {'fwd+bwd' if a.backward else 'fwd'}")

    gate_graphs = ('G1',) if a.backward else ('G1', 'G2')
    if enforce and a.graph in gate_graphs:
        perturb()
        check_timed_output(fn, X, ei, rev, deg, params, a.T)
        if a.backward:
            Xr = X.detach().clone().requires_grad_(True)
            pr = [q.detach().clone().requires_grad_(True) for q in params]

            def ref_target(*args):
                out = ref.sheaf_layer(Xr, *args[1:4], *pr, T=a.T)
                torch.autograd.grad(out, [Xr] + pr, g)
            ref_args = (Xr, ei, rev, deg, *pr)
            gate = BWD_SPEED_GATE
        else:
            def ref_target(*args):
                ref.sheaf_layer(*args, T=a.T)
            ref_args = (X, ei, rev, deg, *params)
            gate = SPEED_GATE
        ref_dt = timeit(ref_target, ref_args, max(3, a.iters // 10), warmup=2,
                        perturb=perturb)
        speedup = ref_dt / dt
        ok = speedup >= gate
        print(f"  vs reference     {speedup:9.1f} x  (gate {gate:.0f}x)  "
              f"{'PASS' if ok else 'FAIL'}")
        if not ok:
            raise AssertionError(
                f"only {speedup:.1f}x over the reference; the {gate:.0f}x gate "
                f"rejects implementations that are not actually fused kernels")


if __name__ == '__main__':
    main()
