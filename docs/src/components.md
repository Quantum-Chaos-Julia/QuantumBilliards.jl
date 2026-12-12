# Other components

QuantumBilliards.jl is part of the Quantum Chaos Julia ecosystem. Each package
has a single responsibility:

| Package | Role |
|:--------|:-----|
| [BilliardGeometry.jl](@extref BilliardGeometry BilliardGeometry.jl) | curves, domains, billiards, symmetries, boundary quadrature |
| **QuantumBilliards.jl** | quantum spectra and eigenstates (this package) |
| BilliardGeometryPlotting.jl | Makie recipes for curves, domains and billiards |
| QBPlotting.jl | Makie recipes for wavefunctions, Husimi and boundary functions, sweeps |
| QCPlotting.jl | shared Makie theme and generic plotting helpers |
| SpectralStatistics.jl | level spacing, number variance, spectral form factor, unfolding |
| QCData.jl | storing spectra and states in a database |
| ClassicalBilliards.jl / CBPlotting.jl | classical billiard dynamics and its plots |

## Geometry

Every billiard used by the solvers is an `AbsBilliard` from BilliardGeometry.jl.
The geometry manual covers
[curves](@extref BilliardGeometry manual-curves),
[domains](@extref BilliardGeometry manual-domains),
[holes](@extref BilliardGeometry manual-holes),
[symmetries](@extref BilliardGeometry manual-symmetries) and the
[billiard catalogue](@extref BilliardGeometry catalogue).
In this manual, see [Billiards and symmetries](@ref) for the parts that matter to
the solvers.

## Plotting

```@setup components
using QuantumBilliards, BilliardGeometry
using CairoMakie, BilliardGeometryPlotting, QBPlotting
CairoMakie.activate!(type = "png")
```

BilliardGeometryPlotting draws billiards:

```@example components
billiard = StadiumBilliard(0.5)
fig = Figure(size = (500, 300))
plot_domain!(Axis(fig[1, 1]; aspect = DataAspect()), billiard)
fig
```

QBPlotting draws the objects returned by QuantumBilliards:

| Function | Plots |
|:---------|:------|
| `plot_wavefunction!`, `plot_probability!` | [`Wavefunction`](@ref) / states / [`SpectralData`](@ref) |
| `plot_husimi_function!` | [`HusimiFunction`](@ref) |
| `plot_boundary_function!`, `plot_momentum_function!` | [`BoundaryFunction`](@ref) |
| `plot_sweep!` | tension along a `k` sweep, see [Benchmarking](@ref) |

Examples are on the [States](manual/wavefunctions.md) pages.

## Statistics

The levels in a [`SpectralData`](@ref) can be unfolded with [`weyl_law`](@ref) and
passed to SpectralStatistics.jl.

!!! info "TODO"
    Short example: compute a spectrum, unfold it and plot the level spacing
    distribution with SpectralStatistics.jl.
