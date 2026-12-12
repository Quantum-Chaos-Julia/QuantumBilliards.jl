# Sweep methods

```@setup sweep
using QuantumBilliards, BilliardGeometry
using CairoMakie
CairoMakie.activate!(type = "png")
```

A sweep solver ([`SweepBasisSolver`](@ref), [`SweepBIMSolver`](@ref)) returns a
**tension** `t(k)`, a measure of how badly the boundary condition is violated at
`k`. Eigenvalues are the minima of `t(k)`. Sweeps are simple and robust, and
serve as references for the accelerated methods, but need a fine `k` grid.

## Sweeping the tension

[`k_sweep`](@ref) evaluates the tension on a grid. The right isosceles triangle
with unit legs has its ground state at `k = π√5`.

```@example sweep
billiard, basis = make_triangle_and_basis(pi / 2, 1.0)
solver = DecompositionMethodSolver(2.0, 20.0; min_dim = 12, min_pts = 64)
ks = range(6.0, 9.0; length = 300)
ts = k_sweep(solver, basis, billiard, ks)
fig = Figure(size = (600, 300))
ax = Axis(fig[1, 1]; xlabel = "k", ylabel = "log₁₀ t(k)")
lines!(ax, ks, log10.(ts))
vlines!(ax, [pi * sqrt(5)]; color = :red, linestyle = :dash)
fig
```

## Refining a level

[`solve_wavenumber`](@ref) minimizes the tension in `[k - dk, k + dk]`:

```@example sweep
k, t = solve_wavenumber(solver, basis, billiard, 7.0, 0.1)
k - pi * sqrt(5), t
```

## Decomposition and particular solutions

* [`DecompositionMethodSolver`](@ref): generalized eigenproblem of the boundary
  and interior norms.
* [`ParticularSolutionsMethodSolver`](@ref): method of particular solutions
  (subspace angle between the boundary and interior values).

Both take the basis dimension and the boundary point density per wavelength
(`dim_scaling_factor`, `pts_scaling_factor`), plus `min_dim` and `min_pts`.

## Vergini–Saraceno method

The Vergini–Saraceno (scaling) method, [`VerginiSaracenoSolver`](@ref), is an
[accelerated](accelerated.md) basis method: one generalized eigenproblem at `k₀`
gives every level in `[k₀ - dk, k₀ + dk]`. It requires a billiard that is
star-shaped with respect to the origin and has errors of order `1e-4` that grow
with `dk`.

```@example sweep
vs = VerginiSaracenoSolver(5.0, 10.0)
ks_vs, tens_vs = solve_spectrum(vs, basis, billiard, 20.0, 0.1)
```

!!! info "TODO"
    Explain the choice of `dk` (`dk ∝ k^{-1/3}`), the boundary sampler options and
    the `states` keyword (`:vectors` / `:boundary`).

BIM kernels are also sweep solvers, see [BIM methods](@ref).
