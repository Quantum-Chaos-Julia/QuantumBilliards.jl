# Wavefunctions

```@setup wf
using QuantumBilliards, BilliardGeometry
using CairoMakie, QBPlotting
CairoMakie.activate!(type = "png")
billiard, basis = make_triangle_and_basis(2pi / 7, 1.0)
solver = VerginiSaracenoSolver(5.0, 10.0)
data = compute_spectrum(solver, basis, billiard, 30.0, 32.0, 0.1; show_progress = false)
```

Every solver stores eigenstates in the `states` field of the [`SpectralData`](@ref)
([`BasisEigenstate`](@ref) for basis solvers, [`BIMEigenstate`](@ref) for BIM
solvers). [`wavefunction`](@ref) evaluates a state on a grid inside the billiard
and returns a [`Wavefunction`](@ref).

```@example wf
wf = wavefunction(data, 1)
typeof(wf)
```

Grid density is set by `ppw` (points per wavelength). With `fundamental_only = false`
symmetric states are unfolded to the full billiard.

## Plotting

```@example wf
fig = Figure(size = (900, 350))
plot_wavefunction!(fig, wf, billiard)
fig
```

```@example wf
fig = Figure(size = (900, 350))
plot_probability!(fig, wf, billiard)
fig
```

`plot_wavefunction!(fig, data; idx = i)` plots directly from the spectrum.

## Normalization and symmetry

!!! info "TODO"
    Normalization convention (Rellich / interior norm),
    [`apply_symmetries_to_wavefunction`](@ref), complex states of 2D irreps and
    [`compute_psi`](@ref) for evaluating at arbitrary points.
