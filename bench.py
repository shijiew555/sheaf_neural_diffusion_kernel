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


# SETUP, not a check. Builds a graph + params + X. Everything here is
# preprocessing that runs outside any timed region.
def build(name, d, f, device, dtype, seed=0):
    cfg = GRAPHS[name]
    ei = ref.powerlaw_graph(cfg['n'], cfg['avg_deg'], seed=seed).to(device)
    rev = ref.reverse_permutation(ei, cfg['n']).to(device)
    deg = ref.degrees(ei, cfg['n']).to(device)
    params = ref.make_params(d, f, device, dtype, seed)
    g = torch.Generator(device='cpu').manual_seed(seed + 1)
    X = torch.randn(cfg['n'], d, f, generator=g).to(device=device, dtype=dtype)
    return X, ei, rev, deg, params


# CHECKS MY KERNEL, both directions. Type/shape/dtype/device/finiteness of one
# tensor. Applied to the forward output and to every gradient.
def check_contract(got, want, label):
    if not isinstance(got, torch.Tensor):
        raise AssertionError(f"{label}: expected a tensor, got {type(got).__name__}")
    for attr in ('shape', 'dtype', 'device'):
        a, b = getattr(got, attr), getattr(want, attr)
        if a != b:
            raise AssertionError(f"{label}: {attr} is {a}, expected {b}")
    if not torch.isfinite(got).all():
        raise AssertionError(f"{label}: output contains non-finite values")


# CHECKS MY KERNEL, forward. No input may be written in place. All 9 inputs are
# snapshotted before the call and compared bitwise after.
def check_unchanged(tensors, snapshots):
    for name, t, s in zip(INPUT_NAMES, tensors, snapshots):
        if not torch.equal(t, s):
            raise AssertionError(f"input {name} was modified in place")


# CHECKS MY KERNEL, both directions. The shared numeric comparator: contract
# first, then isclose in fp64. Used by correctness, gradcheck, and the post-timing
# recheck.
def compare(got, want, label, rtol, atol):
    check_contract(got, want, label)
    err = (got.to(torch.float64) - want.to(torch.float64)).abs().max().item()
    ok = bool(torch.isclose(got.to(torch.float64), want.to(torch.float64),
                            rtol=rtol, atol=atol).all())
    print(f"  {label:>22}  max abs err {err:.3e}   {'PASS' if ok else 'FAIL'}")
    if not ok:
        raise AssertionError(f"{label}: outputs differ beyond rtol={rtol}, atol={atol}")


# CHECKS MY KERNEL, FORWARD ONLY. The main numeric gate: 5 cases on G0, my output
# vs the reference. Covers T=1 and T=8, fp64 and fp32, and (d,f) of (4,32)/(3,8)/
# (8,16) so shapes cannot be hardcoded. Also runs the in-place check per case.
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


# BACKWARD helper, not a check itself. Runs one forward then autograd.grad w.r.t.
# X and all 5 params. allow_unused=True, so a missing grad comes back as None
# rather than raising here; the callers treat None as a failure.
def grads_of(fn, X, ei, rev, deg, params, seed_grad, T):
    X = X.detach().clone().requires_grad_(True)
    params = [p.detach().clone().requires_grad_(True) for p in params]
    out = fn(X, ei, rev, deg, *params, T=T)
    return torch.autograd.grad(out, [X] + params, seed_grad, allow_unused=True)


# CHECKS MY KERNEL, BACKWARD. All 6 gradients (dX, dW_phi, dW1, dW2, deps,
# dgamma) vs the reference's autograd, on G0 in fp64 at rtol 1e-8. A None
# gradient is a hard failure.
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


# CHECKS MY KERNEL, FORWARD. Two runs, bitwise identical via torch.equal, not
# isclose. Second run gets cloned inputs so an identity-keyed cache cannot fake
# it. This is what rules out atomic scatter. Called twice: G0, then the big graph.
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


# CHECKS MY KERNEL, BACKWARD. Same bitwise rule as determinism(), applied to all
# 6 gradients. So the backward reduction must be deterministic too, not just the
# forward one.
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


# ANTI-CACHE, not a check. Drifts X before every call, warmup included, so a
# memoized result goes stale.
def perturb_(X):
    """Drift X in place before every timed call, so a cached output cannot stand
    in for computation."""
    with torch.no_grad():
        X.view(-1)[:min(4096, X.numel())].add_(1e-3)


# CHECKS MY KERNEL, FORWARD. Re-verifies correctness AFTER the timed loop, on the
# drifted X. Means the timed path and the checked path must be the same code.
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


# TIMING, not a check. 20 warmup iterations then `iters` timed ones, one
# cuda.synchronize around the whole loop rather than per call. Used for both my
# kernel and the reference, so the two numbers are comparable.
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
    # `fn` is my kernel. --impl reference makes it the reference instead, which
    # turns off every check below (you cannot fail against yourself).
    fn = ref.sheaf_layer if a.impl == 'reference' else \
        getattr(importlib.import_module(a.impl), 'sheaf_layer')

    # BLOCK 1: all correctness, on G0 only. Forward numerics, then backward
    # gradients, then forward determinism, then backward determinism.
    # --skip-checks skips this block, but NOT the caps/gates further down.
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

    # BLOCK 2: build the real benchmark graph (G1/G2/G3), fp32. Everything from
    # here on runs at scale.
    X, ei, rev, deg, params = build(a.graph, a.d, a.f, device, torch.float32)
    n, M = X.shape[0], ei.shape[1]
    
    print("degree skewness: ", torch.histc(deg, 4, 0, 2000).int().tolist(), deg.numel())
    

    # Forward determinism again, at scale. G0 may be small enough to hide a
    # nondeterministic reduction that only shows up with real degree skew.
    if not a.skip_checks and a.impl != 'reference':
        determinism(fn, X, ei, rev, deg, params, f"{a.graph} fp32")

    # BLOCK 3: pick what gets timed. --backward times forward+backward together
    # as one unit; otherwise forward alone.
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

    # BLOCK 4: the timed run. Peak memory is measured across this loop, so it
    # captures my kernel's real steady-state working set.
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

    # BLOCK 5: the gates. They only arm in the exact gate config. Off-config runs
    # (-d 8, --graph G0, --T 4) print numbers and assert nothing, which is useful
    # for iterating and easy to fool yourself with.
    enforce = (device == 'cuda' and a.impl != 'reference' and a.graph in CAPS
               and a.d == 4 and a.f == 32 and a.T == T_BENCH)
    # GATE A, memory. Peak allocated vs the per-graph cap, fwd or fwd+bwd column.
    if enforce:
        cap = CAPS[a.graph][1 if a.backward else 0]
        ok = peak <= cap
        print(f"  memory cap       {cap:9.2f} GiB          {'PASS' if ok else 'FAIL'}")
        if not ok:
            raise AssertionError(
                f"peak allocation {peak:.2f} GiB exceeds the {cap:.2f} GiB cap for "
                f"{a.graph} {'fwd+bwd' if a.backward else 'fwd'}")

    # GATE B, speed. G1 only for fwd+bwd; G1 and G2 for fwd. G3 has a memory cap
    # but no speed gate.
    gate_graphs = ('G1',) if a.backward else ('G1', 'G2')
    if enforce and a.graph in gate_graphs:
        # forward re-check on the drifted X, run in both modes before timing
        perturb()
        check_timed_output(fn, X, ei, rev, deg, params, a.T)
        # time the reference the same way, then require 3x fwd / 2x fwd+bwd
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
