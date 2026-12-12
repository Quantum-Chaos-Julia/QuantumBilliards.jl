# BIM methods

```@setup bim
using QuantumBilliards, BilliardGeometry
using CairoMakie
CairoMakie.activate!(type = "png")
```

Boundary integral methods reduce the Helmholtz problem to an integral equation
on the boundary and discretize it with `N` boundary points. A kernel
([`AbsBIMSolver`](@ref)) builds the `N × N` Fredholm matrix `A(k)`; eigenvalues
are the `k` where `A(k)` is singular.

## Kernels

| Kernel | Use |
|:-------|:----|
| [`DoubleLayerPotentialSolver`](@ref) | smooth billiards, simplest |
| [`CombinedFieldIntegralEquationSolver`](@ref) | general geometries, no spurious exterior resonances |
| [`CompositeBIMSolver`](@ref) | different kernels on different boundary components (holes) |
| [`BarrierBIMSolver`](@ref) | billiards with barriers, wraps a CFIE kernel |

```@example bim
billiard = RectangleBilliard(1.0, 0.7)
kernel = CombinedFieldIntegralEquationSolver(10.0, billiard; grading = GlobalCornerGrading())
```

## Sweeping a kernel

```@example bim
ks = range(4.5, 7.5; length = 200)
ts = k_sweep(kernel, billiard, ks)
fig = Figure(size = (600, 300))
ax = Axis(fig[1, 1]; xlabel = "k", ylabel = "log₁₀ t(k)")
lines!(ax, ks, log10.(ts))
fig
```

## Adjusting parameters

* `pts_scaling_factor` (first argument): boundary points per wavelength. A
  vector gives one value per boundary curve. `min_pts` is the floor at low `k`.
* `grading`: node distribution near corners ([`BoundaryGrading`](@ref)).
  [`SmoothPeriodicGrading`](@ref) for smooth boundaries,
  [`CornerGrading`](@ref) / [`GlobalCornerGrading`](@ref) (Kress substitution,
  keyword `kressq`) for corners.
* `symmetry`, `sym_characters` or a [`SymmetrySector`](@ref): solve one
  symmetry sector on the fundamental domain.

[`evaluate_points`](@ref) builds the boundary discretization at a given `k`
and [`boundary_matrix_size`](@ref) gives the resulting `N`:

```@example bim
pts = evaluate_points(kernel, billiard, 50.0)
boundary_matrix_size(kernel, pts)
```

!!! info "TODO"
    Convergence plot of a level against `pts_scaling_factor` for the three
    gradings, and an example of [`CompositeBIMSolver`](@ref) on a billiard with a hole.

The accelerated drivers built on these kernels are described in
[Accelerated methods](@ref).
