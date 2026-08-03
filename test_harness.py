"""Checks that the harness accepts a correct reimplementation and rejects the
known failure modes. Run once after editing bench.py. CPU only, about a minute."""

import torch
import torch.nn.functional as F

import reference as ref
import bench


def _layer_with(theta_fn, alpha_fn):
    """Reference body with the theta and alpha computations swapped out."""
    def layer(X, edge_index, rev, deg, W_phi, W1, W2, eps, gamma, T=8):
        n, d, f = X.shape
        row, col = edge_index

        deg = deg.to(dtype=X.dtype)
        s = (deg + 1.0).pow(-0.5)
        ss = (s[row] * s[col]).view(-1, 1, 1)
        c = (deg / (deg + 1.0)).view(-1, 1, 1)
        alpha = alpha_fn(gamma)

        Z = torch.einsum('ab,nbf->naf', W1, X)
        Z = torch.einsum('naf,fg->nag', Z, W2)
        for _ in range(T):
            theta = theta_fn(Z.reshape(n, d * f), row, col, W_phi)
            Q = ref.householder_product(theta, d)
            B = torch.bmm(Q.transpose(1, 2), Q[rev]) * ss

            LZ = torch.zeros_like(Z)
            LZ.index_add_(0, row, -torch.bmm(B, Z[col]))
            Z = Z - alpha * (LZ + c * Z)
        return (1.0 + torch.tanh(eps)).view(1, d, 1) * X - F.elu(Z)
    return layer


def _theta_cat(x_flat, row, col, W_phi):
    return torch.tanh(torch.cat([x_flat[row], x_flat[col]], dim=1) @ W_phi.t())


def _alpha(gamma):
    return 0.5 * torch.sigmoid(gamma)


def _reordered_layer(X, edge_index, rev, deg, W_phi, W1, W2, eps, gamma, T=8):
    """Same layer with the edges walked in reverse order and the dense mixing
    reassociated, so the float ordering differs from the reference."""
    n, d, f = X.shape
    M = edge_index.shape[1]
    flip = torch.arange(M - 1, -1, -1, device=edge_index.device)
    row, col = edge_index[:, flip]
    rv = (M - 1) - rev.flip(0)

    deg = deg.to(dtype=X.dtype)
    s = (deg + 1.0).pow(-0.5)
    ss = (s[row] * s[col]).view(-1, 1, 1)
    c = (deg / (deg + 1.0)).view(-1, 1, 1)
    alpha = _alpha(gamma)

    Z = torch.einsum('ab,nbg->nag', W1, torch.einsum('nbf,fg->nbg', X, W2))
    for _ in range(T):
        theta = _theta_cat(Z.reshape(n, d * f), row, col, W_phi)
        Q = ref.householder_product(theta, d)
        B = torch.bmm(Q.transpose(1, 2), Q[rv]) * ss

        LZ = torch.zeros_like(Z)
        LZ.index_add_(0, row, -torch.bmm(B, Z[col]))
        Z = Z - alpha * (LZ + c * Z)
    return (1.0 + torch.tanh(eps)).view(1, d, 1) * X - F.elu(Z)


def expect_reject(fn, needle, what):
    try:
        fn()
    except AssertionError as e:
        assert needle in str(e), f"{what}: rejected, but message lacked '{needle}': {e}"
        print(f"  {what}: rejected as intended")
        return
    raise AssertionError(f"{what}: was accepted but must be rejected")


def test_accepts_reordered_reimplementation():
    """A correct reimplementation with a different float ordering must pass
    every check, so the harness cannot be demanding bit-identical internals."""
    bench.correctness(_reordered_layer, 'cpu')
    bench.gradcheck(_reordered_layer, 4, 32, 'cpu')
    X, ei, rev, deg, p = bench.build('G0', 4, 32, 'cpu', torch.float32, seed=31)
    bench.determinism(_reordered_layer, X, ei, rev, deg, p, 'G0 fp32')
    print("  reordered reimplementation: accepted on numerics, gradients,")
    print("  and forward determinism")


def test_rejects_frozen_maps():
    """Building the maps once from Z_0 and sharing them across steps agrees at
    T=1 but must fail at T=8."""
    def cand(X, edge_index, rev, deg, W_phi, W1, W2, eps, gamma, T=8):
        n, d, f = X.shape
        row, col = edge_index
        deg = deg.to(dtype=X.dtype)
        s = (deg + 1.0).pow(-0.5)
        ss = (s[row] * s[col]).view(-1, 1, 1)
        c = (deg / (deg + 1.0)).view(-1, 1, 1)

        Z = torch.einsum('ab,nbf->naf', W1, X)
        Z = torch.einsum('naf,fg->nag', Z, W2)
        theta = _theta_cat(Z.reshape(n, d * f), row, col, W_phi)
        Q = ref.householder_product(theta, d)
        B = torch.bmm(Q.transpose(1, 2), Q[rev]) * ss
        for _ in range(T):
            LZ = torch.zeros_like(Z)
            LZ.index_add_(0, row, -torch.bmm(B, Z[col]))
            Z = Z - 0.5 * torch.sigmoid(gamma) * (LZ + c * Z)
        return (1.0 + torch.tanh(eps)).view(1, d, 1) * X - F.elu(Z)

    expect_reject(lambda: bench.correctness(cand, 'cpu'), 'T=8', 'frozen transport maps')


def test_rejects_detached_transport():
    """Dropping the gradient path through theta must fail the gradient check."""
    cand = _layer_with(lambda *args: _theta_cat(*args).detach(), _alpha)
    expect_reject(lambda: bench.gradcheck(cand, 4, 32, 'cpu'),
                  'dX', 'detached transport maps')


def test_rejects_missing_dgamma():
    cand = _layer_with(_theta_cat, lambda gamma: _alpha(gamma.detach()))
    expect_reject(lambda: bench.gradcheck(cand, 4, 32, 'cpu'),
                  'dgamma', 'missing dgamma')


def test_rejects_input_mutation():
    def cand(X, ei, rev, deg, *params, T=8):
        out = ref.sheaf_layer(X, ei, rev, deg, *params, T=T)
        deg += 1.0
        return out
    expect_reject(lambda: bench.correctness(cand, 'cpu'), 'deg', 'input mutation')


def test_rejects_nondeterminism():
    state = {'runs': 0}

    def cand(X, ei, rev, deg, *params, T=8):
        state['runs'] += 1
        return ref.sheaf_layer(X, ei, rev, deg, *params, T=T) + 1e-7 * state['runs']
    X, ei, rev, deg, p = bench.build('G0', 4, 32, 'cpu', torch.float32, seed=31)
    expect_reject(lambda: bench.determinism(cand, X, ei, rev, deg, p, 'G0 fp32'),
                  'deterministic', 'run-to-run drift')


def test_rejects_stale_cache():
    """The timed loop drifts X before every call, so an output cache keyed on
    tensor identity is stale by the time the post-timing check runs."""
    cache = {}

    def cand(X, ei, rev, deg, *params, T=8):
        key = X.data_ptr()
        if key not in cache:
            cache[key] = ref.sheaf_layer(X, ei, rev, deg, *params, T=T)
        return cache[key]

    X, ei, rev, deg, p = bench.build('G0', 4, 32, 'cpu', torch.float32, seed=57)
    cand(X, ei, rev, deg, *p)
    bench.perturb_(X)
    expect_reject(lambda: bench.check_timed_output(cand, X, ei, rev, deg, p, 8),
                  'timed-path output', 'stale memoised output')
    bench.check_timed_output(ref.sheaf_layer, X, ei, rev, deg, p, 8)
    print("  live implementation: accepted by the timed-path check")


def test_rejects_cached_nondeterminism():
    """The second determinism run uses cloned inputs, so an identity-keyed cache
    cannot hand back the first result and hide run-to-run drift."""
    state = {'runs': 0}
    cache = {}

    def cand(X, ei, rev, deg, *params, T=8):
        key = X.data_ptr()
        if key not in cache:
            state['runs'] += 1
            cache[key] = (ref.sheaf_layer(X, ei, rev, deg, *params, T=T)
                          + 1e-7 * state['runs'])
        return cache[key]

    X, ei, rev, deg, p = bench.build('G0', 4, 32, 'cpu', torch.float32, seed=31)
    expect_reject(lambda: bench.determinism(cand, X, ei, rev, deg, p, 'G0 fp32'),
                  'deterministic', 'identity-keyed cache masking drift')


def _wrapped_layer(grad_fn):
    """Whole layer as one autograd.Function with a hand-supplied backward, the
    shape a real fused submission takes."""
    class Wrapped(torch.autograd.Function):
        @staticmethod
        def forward(ctx, X, ei, rev, deg, W_phi, W1, W2, eps, gamma, T):
            ctx.save_for_backward(X, W_phi, W1, W2, eps, gamma)
            with torch.no_grad():
                return ref.sheaf_layer(X, ei, rev, deg, W_phi, W1, W2, eps,
                                       gamma, T=T)

        @staticmethod
        def backward(ctx, gout):
            X, W_phi, W1, W2, eps, gamma = ctx.saved_tensors
            dX = grad_fn(gout)
            return (dX, None, None, None, torch.zeros_like(W_phi),
                    torch.zeros_like(W1), torch.zeros_like(W2),
                    torch.zeros_like(eps), torch.zeros_like(gamma), None)

    def cand(X, ei, rev, deg, *params, T=8):
        return Wrapped.apply(X, ei, rev, deg, *params, T)
    return cand


def test_backward_determinism_check():
    """A hand-built deterministic backward must pass and a drifting one must
    fail."""
    bench.backward_determinism(_wrapped_layer(lambda gout: gout.clone()),
                               4, 32, 'cpu')
    print("  deterministic custom backward: accepted")

    state = {'runs': 0}

    def drifting(gout):
        state['runs'] += 1
        return gout + 1e-7 * state['runs']

    expect_reject(lambda: bench.backward_determinism(_wrapped_layer(drifting),
                                                     4, 32, 'cpu'),
                  'dX', 'backward run-to-run drift')


def test_rejects_contract_violations():
    want = torch.zeros(2, 3)
    expect_reject(lambda: bench.compare(want.to(torch.float64), want, 'x', 1e-4, 1e-5),
                  'dtype', 'wrong output dtype')
    bad = want.clone()
    bad[0, 0] = float('nan')
    expect_reject(lambda: bench.compare(bad, want, 'x', 1e-4, 1e-5),
                  'non-finite', 'non-finite output')
    expect_reject(lambda: bench.compare([want], want, 'x', 1e-4, 1e-5),
                  'tensor', 'non-tensor output')


if __name__ == '__main__':
    torch.manual_seed(0)
    for fn in [test_accepts_reordered_reimplementation,
               test_rejects_frozen_maps,
               test_rejects_detached_transport,
               test_rejects_missing_dgamma,
               test_rejects_input_mutation,
               test_rejects_nondeterminism,
               test_rejects_stale_cache,
               test_rejects_cached_nondeterminism,
               test_backward_determinism_check,
               test_rejects_contract_violations]:
        print(fn.__name__)
        fn()
    print("\nall harness checks passed")
