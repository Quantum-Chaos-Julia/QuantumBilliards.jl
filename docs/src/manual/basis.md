# Basis methods

```@setup basis
using QuantumBilliards, BilliardGeometry
using CairoMakie, BilliardGeometryPlotting
CairoMakie.activate!(type = "png")
```

Basis solvers approximate an eigenstate as `ψ(x) = Σᵢ cᵢ φᵢ(k, x)` with basis
functions `φᵢ` that solve the Helmholtz equation, and fix `k` and `c` by the
boundary condition.

## Creating a basis

| Basis | Suited for |
|:------|:-----------|
| [`RealPlaneWaves`](@ref) | general shapes, reflection symmetric sectors |
| [`FourierBessel`](@ref) | shapes star-shaped about a center, rotation/reflection symmetries |
| [`CornerAdaptedFourierBessel`](@ref) | polygons; satisfies the boundary condition on two edges of a corner |

```@example basis
pw = RealPlaneWaves(12; sym_x = -1, sym_y = -1)   # odd-odd sector
fb = FourierBessel(12; sym_x = -1, sym_y = -1)
billiard, cafb = make_triangle_and_basis(2pi / 7, 1.0)
typeof(cafb)
```

The constructor dimension is only a starting value: solvers resize the basis
to `dim_scaling_factor × k × L / 2π` with [`resize_basis`](@ref).
[`adapt_basis`](@ref) moves a corner-adapted basis to another corner of a
triangle.

## Showing a basis

[`basis_fun`](@ref), [`dk_fun`](@ref), [`gradient`](@ref) and
[`basis_and_gradient`](@ref) evaluate the basis functions at points.

```@example basis
using StaticArrays
k = 20.0
xs = range(-1.0, 1.0; length = 120)
pts = [SVector(x, y) for y in xs for x in xs]
B = basis_fun(resize_basis(fb, StadiumBilliard(0.5), 10, k), 1:4, k, pts)
fig = Figure(size = (900, 250))
for j in 1:4
    ax = Axis(fig[1, j]; aspect = DataAspect(), title = "φ_$j")
    heatmap!(ax, xs, xs, reshape(B[:, j], length(xs), length(xs)); colormap = :balance)
    hidedecorations!(ax)
end
fig
```

!!! info "TODO"
    Explain the basis parameters (symmetry parities, `rotation`, corner angle
    of [`CornerAdaptedFourierBessel`](@ref)) and the matrices built by
    [`basis_matrix`](@ref) / [`basis_and_gradient_matrices`](@ref) / [`dk_matrix`](@ref).
