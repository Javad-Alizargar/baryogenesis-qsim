r"""Kogut-Susskind Schwinger Hamiltonian, open boundaries, Gauss's law eliminated.

H = w \sum_{n=0}^{N-2} (s^+_n s^-_{n+1} + h.c.)
  + (m/2) \sum_n (-1)^n Z_n
  + J \sum_{n=0}^{N-2} L_n^2,     L_n = eps0 + \sum_{k<=n} (Z_k + (-1)^k)/2

Two builds of the same operator: a sparse matrix restricted to the zero-charge
sector (fast, used for physics) and a Qiskit SparsePauliOp (used for circuits and
as an independent check in tests/).
"""
import numpy as np
import scipy.sparse as sp
from .lattice import sector_basis


def _z_from_bits(bits):
    return 1 - 2 * bits.astype(np.int64)


def electric_field_values(bits, eps0):
    """L_n for every basis state: array (dim, N-1)."""
    N = bits.shape[1]
    z = _z_from_bits(bits)
    stag = (-1) ** np.arange(N)
    q = (z + stag[None, :]) / 2.0
    return eps0 + np.cumsum(q, axis=1)[:, :-1]


def _diag(params, bits):
    N = params.N
    z = _z_from_bits(bits)
    stag = (-1) ** np.arange(N)
    mass = 0.5 * params.m * (z * stag[None, :]).sum(axis=1)
    L = electric_field_values(bits, params.eps0)
    return mass + params.J * (L ** 2).sum(axis=1)


def _hop_pairs(states, bits, k):
    """Index pairs (i_from, i_to) for s^+_k s^-_{k+1}: bit_k 1->0, bit_{k+1} 0->1."""
    mask = (bits[:, k] == 1) & (bits[:, k + 1] == 0)
    src = np.nonzero(mask)[0]
    new = states[src] ^ ((1 << k) | (1 << (k + 1)))
    dst = np.searchsorted(states, new)
    return src, dst


def hamiltonian_sector(params, basis=None):
    """Sparse CSR Hamiltonian in the zero-charge sector. Returns (H, states, bits)."""
    states, bits = basis if basis is not None else sector_basis(params.N)
    dim = len(states)
    rows, cols, vals = [np.arange(dim)], [np.arange(dim)], [_diag(params, bits)]
    for k in range(params.N - 1):
        src, dst = _hop_pairs(states, bits, k)
        rows += [dst, src]; cols += [src, dst]
        vals += [np.full(len(src), params.w), np.full(len(src), params.w)]
    H = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(dim, dim))
    return H, states, bits


def current_sector(params, link, basis=None):
    r"""Link current j_k = i w (s^+_k s^-_{k+1} - s^-_k s^+_{k+1}) in the sector.

    In 1+1D the axial charge density equals the spatial vector current, so
    Q5 is proportional to sum_k j_k (normalisation fixed in docs/conventions.md).
    """
    states, bits = basis if basis is not None else sector_basis(params.N)
    dim = len(states)
    src, dst = _hop_pairs(states, bits, link)
    rows = np.concatenate([dst, src]); cols = np.concatenate([src, dst])
    vals = np.concatenate([np.full(len(src), 1j * params.w), np.full(len(src), -1j * params.w)])
    return sp.csr_matrix((vals, (rows, cols)), shape=(dim, dim))


# ---------------------------------------------------------------- Pauli builds
def _sp_ops(N):
    from qiskit.quantum_info import SparsePauliOp
    I = SparsePauliOp("I" * N)
    def P(label, k, c=1.0):
        return SparsePauliOp.from_sparse_list([(label, [k], c)], N)
    splus = lambda k: (P("X", k) + P("Y", k, 1j)) * 0.5
    sminus = lambda k: (P("X", k) - P("Y", k, 1j)) * 0.5
    return I, P, splus, sminus


def hamiltonian_pauli(params):
    """Same Hamiltonian as a Qiskit SparsePauliOp on N qubits (full Hilbert space)."""
    N = params.N
    I, P, sp_, sm_ = _sp_ops(N)
    H = 0 * I
    for k in range(N - 1):
        hop = sp_(k).compose(sm_(k + 1))
        H += params.w * (hop + hop.adjoint())
    for k in range(N):
        H += P("Z", k, 0.5 * params.m * (-1) ** k)
    L = params.eps0 * I
    for n in range(N - 1):
        L = L + 0.5 * (P("Z", n) + (-1) ** n * I)
        H += params.J * L.compose(L)
    return H.simplify()


def current_pauli(params, link):
    N = params.N
    I, P, sp_, sm_ = _sp_ops(N)
    k = link
    op = 1j * params.w * (sp_(k).compose(sm_(k + 1)) - sm_(k).compose(sp_(k + 1)))
    return op.simplify()
