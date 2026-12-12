# Conventions

!!! info "TODO"
    This page is a scaffold. Fill in each item with the exact convention used
    by the code.

* **Units**: wavenumber `k`, energy `E = k²` (`ħ = 2m = 1`).
* **Boundary**: curves parametrized by `t ∈ [0, 1]`, traversed counterclockwise;
  arc length `s` measured from the first curve of the full boundary.
* **Normals**: direction of `normal_vec` (outward) and sign of `∂ₙψ`.
* **Normalization**: wavefunctions (interior `L²`), boundary functions (Rellich
  identity), Husimi functions.
* **Symmetry characters**: `+1` even / `-1` odd under each generator; mapping to
  Dirichlet/Neumann conditions on the symmetry walls.
* **State numbering**: Weyl counting with the boundary and corner terms,
  full billiard vs. fundamental domain (`fundamental_only`).
