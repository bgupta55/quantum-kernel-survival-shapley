"""Fast numpy statevector for Qiskit ZZFeatureMap / ZFeatureMap (validated against Qiskit in validate_fastqk.py).

State after one repetition block: H^{(x)m} then diagonal phase exp(i*theta(z; x)), repeated `reps` times.
ZZFeatureMap: theta = sum_i 2 x_i z_i + sum_{(i,j) in E} 2 (pi-x_i)(pi-x_j) (z_i xor z_j)
ZFeatureMap : theta = sum_i 2 x_i z_i
Fidelity kernel |<psi(x)|psi(y)>|^2 is invariant to qubit ordering, so bit order conventions do not matter.
"""
import itertools
import numpy as np


def pairs_for(m, entanglement):
    if entanglement == "full":
        return list(itertools.combinations(range(m), 2))
    if entanglement == "linear":
        return [(i, i + 1) for i in range(m - 1)]
    if entanglement == "none":
        return []
    raise ValueError(entanglement)


def _bits(m):
    z = ((np.arange(2 ** m)[:, None] >> np.arange(m)[None, :]) & 1).astype(np.float64)  # (2^m, m)
    return z


def _hadamard_all(psi, m):
    """Apply H on every qubit to psi of shape (N, 2^m) via reshaping (fast Walsh-Hadamard)."""
    N = psi.shape[0]
    psi = psi.reshape((N,) + (2,) * m)
    for ax in range(1, m + 1):
        a = np.take(psi, 0, axis=ax)
        b = np.take(psi, 1, axis=ax)
        psi = np.stack([(a + b), (a - b)], axis=ax) / np.sqrt(2.0)
    return psi.reshape(N, -1)


def statevectors(X, m, reps, entanglement, beta=1.0):
    """X: (N, m) already in [-pi, pi]; data are multiplied by beta before encoding. Returns (N, 2^m) complex128."""
    X = np.asarray(X, dtype=np.float64) * beta
    N = X.shape[0]
    z = _bits(m)  # (2^m, m)
    pr = pairs_for(m, entanglement)
    theta = 2.0 * X @ z.T  # (N, 2^m)
    for (i, j) in pr:
        phi = (np.pi - X[:, i]) * (np.pi - X[:, j])  # (N,)
        xr = np.abs(z[:, i] - z[:, j])  # (2^m,)
        theta = theta + 2.0 * phi[:, None] * xr[None, :]
    ph = np.exp(1j * theta)
    psi = np.full((N, 2 ** m), 1.0 / np.sqrt(2 ** m), dtype=np.complex128)
    # first H on |0..0> gives uniform; then phase; then (reps-1) times: H, phase
    psi = psi * ph
    for _ in range(reps - 1):
        psi = _hadamard_all(psi, m) * ph
    return psi


def gram(sv_a, sv_b=None):
    if sv_b is None:
        sv_b = sv_a
    M = sv_a @ sv_b.conj().T
    return np.abs(M) ** 2
