# Husimi functions

```@setup hus
using QuantumBilliards, BilliardGeometry
using CairoMakie, QBPlotting
CairoMakie.activate!(type = "png")
billiard, basis = make_triangle_and_basis(2pi / 7, 1.0)
solver = VerginiSaracenoSolver(5.0, 10.0)
data = compute_spectrum(solver, basis, billiard, 30.0, 32.0, 0.1; show_progress = false)
```

The Husimi function is the projection of the boundary function onto coherent
states on the boundary phase space, with
[Poincaré–Birkhoff coordinates](@extref BilliardGeometry manual-poincarebirkhoff)
`(s, p)`. It compares a quantum state with the classical phase space.

```@example hus
hf = husimi_function(data, 1)
typeof(hf)
```

Keywords: `c` (grid density), `w` (width of the grid in units of the coherent
state width), `full_p` (include `p < 0`).

```@example hus
fig = Figure(size = (700, 300))
plot_husimi_function!(fig, hf, billiard)
fig
```

`husimi_function(data)` returns a vector of [`HusimiFunction`](@ref), one per state.

!!! info "TODO"
    Overlay a classical Poincaré section from ClassicalBilliards.jl and explain
    the symmetry reduction of `p`.
