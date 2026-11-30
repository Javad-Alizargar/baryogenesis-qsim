"""bqsim: real-time lattice Schwinger-model tools for baryogenesis toy models.

Conventions (see docs/conventions.md):
  * N staggered sites, N even, open boundaries, gauge field eliminated by Gauss's law.
  * Qubit k <-> site k, Qiskit little-endian ordering; bit_k = 1 means sigma^z_k = -1.
  * w = 1/(2a), J = g^2 a / 2, eps0 = theta / (2 pi).
"""
from .lattice import SchwingerParams, sector_basis
from .hamiltonian import hamiltonian_sector, hamiltonian_pauli, current_sector, current_pauli
from .observables import electric_fields, charge_density, chiral_condensate
from .evolve import evolve_piecewise, ground_state

__all__ = ["SchwingerParams", "sector_basis", "hamiltonian_sector", "hamiltonian_pauli",
           "current_sector", "current_pauli", "electric_fields", "charge_density",
           "chiral_condensate", "evolve_piecewise", "ground_state"]
__version__ = "0.1.0"
