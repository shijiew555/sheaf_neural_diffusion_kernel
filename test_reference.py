import torch
import torch.nn.functional as F
from reference import (householder_product, reverse_permutation, degrees,
                       sheaf_layer, make_params, powerlaw_graph)


def check_orthogonal():
    for d in [2, 3, 4, 5, 8]:
        theta = torch.randn(64, d * (d - 1) // 2, dtype=torch.float64)
        Q = householder_product(theta, d)
        I = torch.eye(d, dtype=torch.float64).expand(64, d, d)
        err = (Q.transpose(1, 2) @ Q - I).abs().max().item()
        det = torch.linalg.det(Q).abs()
        print(f"  d={d}  |Q^T Q - I| = {err:.2e}   |det| = {det.min():.6f}")
        assert err < 1e-11 and (det - 1).abs().max() < 1e-11


def check_rev():
    n = 500
    ei = powerlaw_graph(n, avg_deg=8, seed=3)
    assert (ei[0] != ei[1]).all()
    rev = reverse_permutation(ei, n)
    assert torch.equal(ei[0][rev], ei[1]) and torch.equal(ei[1][rev], ei[0])
    assert torch.equal(rev[rev], torch.arange(rev.numel()))
    print(f"  n={n} M={ei.shape[1]} max_deg={degrees(ei, n).max():.0f}")


def dense_L(feats, ei, rev, deg, W_phi, d):
    """Assemble the normalised sheaf Laplacian at the given state as one dense
    (n d, n d) matrix, using the same theta and Q construction as the layer."""
    n, _, f = feats.shape
    row, col = ei.to(torch.int64)
    z_flat = feats.reshape(n, d * f)

    theta = torch.tanh(torch.cat([z_flat[row], z_flat[col]], dim=1) @ W_phi.t())
    Q = householder_product(theta, d)
    s = (deg + 1.0).pow(-0.5)
    B = -torch.bmm(Q.transpose(1, 2), Q[rev]) * (s[row] * s[col]).view(-1, 1, 1)

    L = torch.zeros(n * d, n * d, dtype=feats.dtype)
    for k in range(ei.shape[1]):
        v, u = row[k].item(), col[k].item()
        L[v * d:(v + 1) * d, u * d:(u + 1) * d] = B[k]
    for v in range(n):
        L[v * d:(v + 1) * d, v * d:(v + 1) * d] = torch.eye(d, dtype=feats.dtype) * (
            deg[v] / (deg[v] + 1.0))
    return L


def check_laplacian():
    """The dense Laplacian is symmetric PSD with spectrum in [0, 2] at any state."""
    n, d, f = 60, 4, 2
    ei = powerlaw_graph(n, avg_deg=6, seed=11)
    rev = reverse_permutation(ei, n)
    deg = degrees(ei, n).to(torch.float64)
    W_phi = make_params(d, f, 'cpu', torch.float64)[0]

    for trial in range(3):
        feats = torch.randn(n, d, f, dtype=torch.float64) * (0.3 + trial)
        L = dense_L(feats, ei, rev, deg, W_phi, d)
        asym = (L - L.t()).abs().max().item()
        ev = torch.linalg.eigvalsh(L)
        print(f"  scale {0.3 + trial:.1f}  |L - L^T| = {asym:.1e}   "
              f"spectrum [{ev.min():.6f}, {ev.max():.6f}]")
        assert asym < 1e-12 and ev.min() > -1e-10 and ev.max() < 2.0 + 1e-10


def check_nonlinear_diffusion():
    """The layer must equal a dense computation that rebuilds L from the current
    state at every step, which checks the per-step map construction, the scatter,
    and the normalisation independently."""
    n, d, f, T = 50, 3, 4, 8
    ei = powerlaw_graph(n, avg_deg=5, seed=7)
    rev = reverse_permutation(ei, n)
    deg = degrees(ei, n).to(torch.float64)
    X = torch.randn(n, d, f, dtype=torch.float64)
    W_phi, W1, W2, eps, gamma = [t.to(torch.float64) for t in make_params(d, f, 'cpu')]
    gamma = gamma + 0.3
    eps = eps + 0.1

    alpha = 0.5 * torch.sigmoid(gamma)
    Z = torch.einsum('ab,nbf->naf', W1, X)
    Z = torch.einsum('naf,fg->nag', Z, W2)
    for _ in range(T):
        L = dense_L(Z, ei, rev, deg, W_phi, d)
        Z = (Z.reshape(n * d, f) - alpha * (L @ Z.reshape(n * d, f))).view(n, d, f)
    want = (1.0 + torch.tanh(eps)).view(1, d, 1) * X - F.elu(Z)

    got = sheaf_layer(X, ei, rev, deg, W_phi, W1, W2, eps, gamma, T=T)
    err = (want - got).abs().max().item()
    print(f"  T={T}  |dense - layer| = {err:.2e}")
    assert err < 1e-12


def check_gradients():
    n, d, f = 30, 3, 2
    ei = powerlaw_graph(n, avg_deg=5, seed=5)
    rev = reverse_permutation(ei, n)
    deg = degrees(ei, n).to(torch.float64)
    params = [t.to(torch.float64).requires_grad_(True) for t in make_params(d, f, 'cpu')]
    X = torch.randn(n, d, f, dtype=torch.float64, requires_grad=True)

    ok = torch.autograd.gradcheck(
        lambda X, *p: sheaf_layer(X, ei, rev, deg, *p, T=3).sum(),
        (X, *params), eps=1e-6, atol=1e-7, rtol=1e-4)
    print(f"  gradcheck over X, W_phi, W1, W2, eps, gamma = {ok}")
    assert ok


def check_sweep():
    for d in [1, 2, 3, 5, 8]:
        for f in [4, 16]:
            n = 200
            ei = powerlaw_graph(n, avg_deg=10, seed=d * 100 + f)
            Y = sheaf_layer(torch.randn(n, d, f), ei, reverse_permutation(ei, n),
                            degrees(ei, n), *make_params(d, f, 'cpu'), T=4)
            assert Y.shape == (n, d, f) and torch.isfinite(Y).all()
    print("  all (d, f) combinations ok, including d=1")


if __name__ == "__main__":
    torch.manual_seed(0)
    for name, fn in [("orthogonality", check_orthogonal),
                     ("reverse permutation", check_rev),
                     ("laplacian is PSD", check_laplacian),
                     ("dense nonlinear diffusion agreement", check_nonlinear_diffusion),
                     ("gradcheck", check_gradients),
                     ("shape sweep", check_sweep)]:
        print(name)
        fn()
    print("\nall checks passed")
