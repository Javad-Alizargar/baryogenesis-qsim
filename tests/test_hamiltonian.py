import numpy as np
import pytest
import scipy.sparse as sp
from bqsim import (SchwingerParams, hamiltonian_sector, hamiltonian_pauli, current_sector,
                   current_pauli, ground_state, evolve_piecewise, charge_density)
from bqsim.lattice import sector_basis

PARAMS = [SchwingerParams(N=4, m=0.3, theta=0.7), SchwingerParams(N=6, a=0.5, m=0.5, theta=2.0),
          SchwingerParams(N=8, a=0.8, g=1.3, m=0.1, theta=np.pi)]


@pytest.mark.parametrize("p", PARAMS)
def test_sector_matches_pauli(p):
    H, states, _ = hamiltonian_sector(p)
    Hfull = hamiltonian_pauli(p).to_matrix(sparse=True)
    Hsec = Hfull[states][:, states]
    assert abs(H - Hsec).max() < 1e-12
    # no leakage out of the zero-charge sector
    others = np.setdiff1d(np.arange(2 ** p.N), states)
    assert abs(Hfull[others][:, states]).max() < 1e-12 if len(others) else True


@pytest.mark.parametrize("p", PARAMS)
def test_current_matches_pauli_and_is_hermitian(p):
    _, states, _ = hamiltonian_sector(p)
    for k in range(p.N - 1):
        j = current_sector(p, k)
        assert abs(j - j.conj().T).max() < 1e-14
        jf = current_pauli(p, k).to_matrix(sparse=True)[states][:, states]
        assert abs(j - jf).max() < 1e-12


def test_free_fermion_ground_energy():
    """At g = 0 the model is quadratic: E0 = sum of the N/2 lowest single-particle levels."""
    for N, m in [(6, 0.0), (8, 0.4), (10, 1.0)]:
        p = SchwingerParams(N=N, g=0.0, m=m)
        e0 = ground_state(p)[0][0]
        h = np.diag([-m * (-1) ** k for k in range(N)]) + p.w * (np.eye(N, k=1) + np.eye(N, k=-1))
        assert abs(e0 - np.sort(np.linalg.eigvalsh(h))[: N // 2].sum()) < 1e-10


def test_continuity_equation():
    """i[H, q_n] = j_{n-1} - j_n : fixes the sign of the current."""
    p = SchwingerParams(N=6, m=0.4, theta=1.1)
    H, states, bits = hamiltonian_sector(p)
    for n in range(1, p.N - 1):
        z = 1 - 2 * bits[:, n].astype(float)
        q = sp.diags((z + (-1) ** n) / 2.0)
        lhs = 1j * (H @ q - q @ H)
        rhs = current_sector(p, n - 1) - current_sector(p, n)
        assert abs(lhs - rhs).max() < 1e-12


def test_evolution_is_unitary_and_conserves_charge():
    p = SchwingerParams(N=8, m=0.3)
    _, v, basis = ground_state(p)
    ts = np.linspace(0, 2, 41)
    psi, rec = evolve_piecewise(v[:, 0], lambda t: p.replace(theta=0.5 * t), ts,
                                {"norm": lambda s, t, q: np.vdot(s, s).real,
                                 "Q": lambda s, t, q: charge_density(s, basis[1]).sum()}, basis)
    assert np.allclose(rec["norm"], 1, atol=1e-10)
    assert np.allclose(rec["Q"], 0, atol=1e-10)


def test_theta_reflection_breaking_is_a_boundary_effect():
    """Open boundaries break theta -> -theta at finite N. The breaking in the total
    energy should be an O(1) boundary term, so the per-site difference falls like 1/N."""
    d = []
    for N in (12, 16):
        p = SchwingerParams(N=N, m=0.2, theta=1.7)
        d.append(ground_state(p)[0][0] - ground_state(p.replace(theta=-1.7))[0][0])
    assert abs(d[0] - d[1]) < 0.05 * abs(d[0])
