# Accelerated methods

```@setup accel
using QuantumBilliards, BilliardGeometry
```

Accelerated solvers ([`AcceleratedBasisSolver`](@ref), [`AcceleratedBIMSolver`](@ref))
find every level in a window at once instead of minimizing a tension. The BIM
drivers wrap a kernel from [BIM methods](@ref).

| Solver | Idea | Main parameters |
|:-------|:-----|:----------------|
| [`VerginiSaracenoSolver`](@ref) | scaling method, basis expansion | `dim_scaling_factor`, `pts_scaling_factor`, window `dk` |
| [`BeynSolver`](@ref) | contour integral of `A(k)⁻¹` over discs in the complex `k` plane | `nlevels`, `nq`, `r`, `Rmax`, `svd_tol`, `res_tol` |
| [`ExpandedBIMSolver`](@ref) | linearization of `A(k)` about `k₀` | `dk`, Taylor degree, Krylov options |
| [`CORKSolver`](@ref) | compact rational Krylov on a Chebyshev interpolant | `nlevels`, `p`, `Rmax` |

## Beyn's method

```@example accel
billiard = RectangleBilliard(1.0, 0.7)
kernel = CombinedFieldIntegralEquationSolver(10.0, billiard; grading = GlobalCornerGrading())
solver = BeynSolver(kernel; use_chebyshev = false)
data = compute_spectrum(solver, billiard, 3, 8; show_progress = false)
data.k
```

The second form takes state numbers instead of wavenumbers; see
[Computing spectra](@ref).

## Expanded BIM and CORK

```julia
ebim = ExpandedBIMSolver(kernel)
cork = CORKSolver(kernel; nlevels = 40)
compute_spectrum(cork, billiard, k1, k2)
```

## Chebyshev acceleration

The Hankel functions in the BIM matrices can be evaluated from piecewise
Chebyshev interpolants, configured with [`ChebyshevConfig`](@ref) (`use_chebyshev`
and `cheb_config` keywords). Taylor expansions in `k` (`use_taylor`,
`taylor_degree`) reuse one matrix construction for many `k`.

!!! info "TODO"
    Guidance on `nlevels`/`Rmax` (disc size vs. level density), on detecting
    missed levels with `res_tol`/`imag_k_check`, and on the `states` keyword.
