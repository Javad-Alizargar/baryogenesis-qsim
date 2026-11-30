# Conventions

**Lattice.** N staggered sites (N even), open boundaries, lattice spacing a, gauge coupling g, mass m.
Hopping w = 1/(2a), electric coupling J = g²a/2, background field ε0 = θ/2π.

**Qubits.** Site k ↔ qubit k, in Qiskit little-endian order. In the sector basis, bit_k = 1 means Z_k = −1.
Site charge q_k = (Z_k + (−1)^k)/2. The bare vacuum (Z = −1 on even sites, +1 on odd) has q = 0 everywhere.

**Hamiltonian** (Gauss's law solved with L_{−1} = ε0):

    H = w Σ_{n=0}^{N−2} (σ⁺_n σ⁻_{n+1} + h.c.) + (m/2) Σ_n (−1)^n Z_n + J Σ_{n=0}^{N−2} L_n²
    L_n = ε0 + Σ_{k≤n} q_k

**Current.** j_k = i w (σ⁺_k σ⁻_{k+1} − σ⁻_k σ⁺_{k+1}) on link (k, k+1), with the continuity equation
i[H, q_n] = j_{n−1} − j_n checked in `tests/`. In 1+1D, j⁰₅ = j¹, so the axial charge is taken as
Q5 ∝ Σ_k j_k. The overall normalisation relative to the continuum Q5 is fixed in notebook 03 using the anomaly equation.

**Known finite-size effects.** Open boundaries break θ → −θ by an O(1) boundary energy (test in `tests/`), and they
shift the string-breaking point above θ = π by roughly 2m/(g²a(N−1)) in ε0.

**Time dependence.** `evolve_piecewise` holds H fixed on each grid interval at its midpoint value and uses Krylov
exponentiation, so the only error is O(dt²) from the time dependence. Halve dt to check.
