"""Ground states and time evolution for time-dependent parameters."""
import numpy as np
import scipy.sparse.linalg as sla
from .hamiltonian import hamiltonian_sector
from .lattice import sector_basis


def ground_state(params, basis=None, k=1):
    H, states, bits = hamiltonian_sector(params, basis)
    if H.shape[0] <= 400:
        e, v = np.linalg.eigh(H.toarray())
        return e[:k], v[:, :k], (states, bits)
    e, v = sla.eigsh(H, k=k, which="SA", tol=1e-12)
    order = np.argsort(e)
    return e[order], v[:, order], (states, bits)


def evolve_piecewise(psi0, params_of_t, t_grid, observables=None, basis=None):
    """Evolve psi0 with H(t) held constant on each interval of t_grid (midpoint rule).

    params_of_t: callable t -> SchwingerParams.
    observables: dict name -> callable(psi, t, params) -> value; recorded at every grid point.
    Error is O(dt^2) in the time-dependence of H; halve dt to check convergence.
    """
    basis = basis if basis is not None else sector_basis(params_of_t(t_grid[0]).N)
    psi = psi0.astype(complex)
    rec = {name: [] for name in (observables or {})}
    def record(t):
        p = params_of_t(t)
        for name, f in (observables or {}).items():
            rec[name].append(f(psi, t, p))
    record(t_grid[0])
    for t0, t1 in zip(t_grid[:-1], t_grid[1:]):
        H, _, _ = hamiltonian_sector(params_of_t(0.5 * (t0 + t1)), basis)
        psi = sla.expm_multiply(-1j * (t1 - t0) * H, psi)
        record(t1)
    return psi, {k: np.array(v) for k, v in rec.items()}
