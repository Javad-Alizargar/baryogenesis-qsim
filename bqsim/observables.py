"""Observables evaluated on sector state vectors."""
import numpy as np
from .hamiltonian import electric_field_values, _z_from_bits


def _prob(psi):
    return np.abs(psi) ** 2


def electric_fields(psi, bits, eps0):
    """<L_n>, n = 0..N-2."""
    return _prob(psi) @ electric_field_values(bits, eps0)


def charge_density(psi, bits):
    """<q_n> = <(Z_n + (-1)^n)/2>."""
    N = bits.shape[1]
    z = _z_from_bits(bits)
    return _prob(psi) @ ((z + ((-1) ** np.arange(N))[None, :]) / 2.0)


def chiral_condensate(psi, bits, a=1.0):
    """<psibar psi> = (1/(N a)) sum_n (-1)^n <Z_n>/2, staggered convention."""
    N = bits.shape[1]
    z = _z_from_bits(bits)
    return float(_prob(psi) @ ((z * ((-1) ** np.arange(N))[None, :]).sum(axis=1))) / (2 * N * a)
