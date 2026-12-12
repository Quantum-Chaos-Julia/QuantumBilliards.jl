# Boundary functions

```@setup bf
using QuantumBilliards, BilliardGeometry
using CairoMakie, QBPlotting
CairoMakie.activate!(type = "png")
billiard, basis = make_triangle_and_basis(2pi / 7, 1.0)
solver = VerginiSaracenoSolver(5.0, 10.0)
data = compute_spectrum(solver, basis, billiard, 30.0, 32.0, 0.1; show_progress = false)
```

For the Dirichlet problem the boundary function is the normal derivative
`u(s) = ∂ₙψ(s)` along the boundary. It determines the state completely and is
the natural output of the BIM solvers.

```@example bf
bf = boundary_function(data, 1)
typeof(bf), length(bf.s)
```

```@example bf
fig = Figure(size = (800, 300))
plot_boundary_function!(fig, bf, billiard)
fig
```

## Momentum function

[`momentum_function`](@ref) is the Fourier transform of `u(s)` along the boundary.

```@example bf
fig = Figure(size = (600, 300))
plot_momentum_function!(fig, bf)
fig
```

!!! info "TODO"
    Normalization (Rellich identity), [`apply_symmetries_to_boundary_function`](@ref),
    [`boundary_states`](@ref) / [`compute_boundary_functions`](@ref) for many states.
