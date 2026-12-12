# Installation

QuantumBilliards.jl requires Julia 1.10 or newer. The geometry package
BilliardGeometry.jl is a dependency and is installed with it.

```julia
using Pkg
Pkg.add(url = "https://github.com/Quantum-Chaos-Julia/BilliardGeometry.jl")
Pkg.add(url = "https://github.com/Quantum-Chaos-Julia/QuantumBilliards.jl")
```

Load both packages in every session: billiards come from BilliardGeometry,
solvers and states from QuantumBilliards.

```julia
using QuantumBilliards, BilliardGeometry
```

## Plotting

Plotting is optional and lives in separate Makie-based packages (see
[Other components](@ref)):

```julia
Pkg.add(url = "https://github.com/Quantum-Chaos-Julia/QCPlotting.jl")
Pkg.add(url = "https://github.com/Quantum-Chaos-Julia/BilliardGeometryPlotting.jl")
Pkg.add(url = "https://github.com/Quantum-Chaos-Julia/QBPlotting.jl")
Pkg.add("CairoMakie")   # or GLMakie for interactive windows
```

## Threads and BLAS

Most solvers are multithreaded. Start Julia with threads:

```bash
julia -t auto
```

QuantumBilliards does not change the BLAS/LAPACK backend. To use MKL on x86_64,
add MKL.jl to your environment and run `using MKL` (or [`try_MKL!`](@ref)) before
computing. See [Performance](@ref) for the thread layout.

## Development version

```julia
Pkg.develop(url = "https://github.com/Quantum-Chaos-Julia/QuantumBilliards.jl")
```

The source is then in `~/.julia/dev/QuantumBilliards`; see the
[Developer guide](@ref) for running the tests and building this manual.
