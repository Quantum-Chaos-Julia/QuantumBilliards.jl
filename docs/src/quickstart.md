# Quickstart: triangles

This tutorial computes the low-lying spectrum and a few eigenstates of a
generic triangle with the Vergini–Saraceno method, then checks the result
against the Weyl law.

```@setup quick
using QuantumBilliards, BilliardGeometry
using CairoMakie, BilliardGeometryPlotting, QBPlotting
CairoMakie.activate!(type = "png")
```

## 1. Billiard and basis

[`make_triangle_and_basis`](@ref) builds a
[`TriangleBilliard`](@extref BilliardGeometry.TriangleBilliard) with angle
`γ` and corner ratio `χ`, together with a [`CornerAdaptedFourierBessel`](@ref)
basis placed in the corner with the largest angle.

```@example quick
billiard, basis = make_triangle_and_basis(2pi / 7, 1.0)
fig = Figure(size = (450, 350))
plot_domain!(Axis(fig[1, 1]; aspect = DataAspect()), billiard)
fig
```

## 2. Solver

[`VerginiSaracenoSolver`](@ref) takes the basis dimension and boundary point
density, both per wavelength.

```@example quick
solver = VerginiSaracenoSolver(5.0, 10.0)
```

## 3. Plan the computation

[`k_range_for_states`](@ref) converts state numbers to a wavenumber interval
with the Weyl law; [`plan_computation`](@ref) shows the windows, the matrix
sizes and a memory estimate without solving.

```@example quick
k1, k2 = k_range_for_states(billiard, 30, 60)
dk = 0.1
plan = plan_computation(solver, basis, billiard, k1, k2, dk)
```

## 4. Compute the spectrum

```@example quick
data = compute_spectrum(plan; show_progress = false)
length(data.k), first(data.k, 5)
```

The result is a [`SpectralData`](@ref) with the wavenumbers `data.k`, the
tensions `data.ten` and the eigenstates `data.states`.

## 5. Compare with the Weyl law

```@example quick
ks = sort(data.k)
fig = Figure(size = (550, 350))
ax = Axis(fig[1, 1]; xlabel = "k", ylabel = "N(k)")
stairs!(ax, ks, (1:length(ks)) .+ 29; step = :post, label = "computed")
kk = range(k1, k2; length = 200)
lines!(ax, kk, state_at_k.(kk, Ref(billiard)); color = :red, label = "Weyl law")
axislegend(ax; position = :lt)
fig
```

## 6. Eigenstates

```@example quick
fig = Figure(size = (900, 350))
plot_wavefunction!(fig, data; idx = 1)
fig
```

```@example quick
fig = Figure(size = (700, 300))
plot_husimi_function!(fig, husimi_function(data, 1), billiard)
fig
```

## Next steps

* [Billiards and symmetries](@ref): other shapes and symmetry reduction.
* [Choosing a solver](@ref): when to use boundary integral methods instead.
* [Computing spectra](@ref): larger spectra, memory limits and parameter tuning.
