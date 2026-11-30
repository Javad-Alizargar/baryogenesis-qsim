"""Lattice parameters and the zero-charge basis."""
from dataclasses import dataclass, asdict
from itertools import combinations
import numpy as np


@dataclass(frozen=True)
class SchwingerParams:
    N: int            # number of staggered sites (even)
    a: float = 1.0    # lattice spacing in units of 1/g
    g: float = 1.0    # gauge coupling
    m: float = 0.0    # fermion mass
    theta: float = 0.0  # topological angle

    def __post_init__(self):
        if self.N % 2:
            raise ValueError("N must be even")

    @property
    def w(self):
        return 1.0 / (2.0 * self.a)

    @property
    def J(self):
        return self.g ** 2 * self.a / 2.0

    @property
    def eps0(self):
        return self.theta / (2.0 * np.pi)

    def replace(self, **kw):
        d = asdict(self); d.update(kw)
        return SchwingerParams(**d)


def sector_basis(N, n_up=None):
    """Integers with exactly N/2 set bits (zero total charge), sorted.

    Returns (states, bits) where bits[i, k] is bit k of states[i].
    """
    n_up = N // 2 if n_up is None else n_up
    states = np.array(sorted(sum(1 << k for k in c) for c in combinations(range(N), n_up)),
                      dtype=np.int64)
    bits = ((states[:, None] >> np.arange(N)[None, :]) & 1).astype(np.int8)
    return states, bits
