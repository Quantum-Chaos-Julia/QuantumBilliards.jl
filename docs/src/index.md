# Home
Welcome to the QuantumBilliards.jl - a high performance Julia library for computing the states and spectra of quantum billiards. The goal is to provide a library that is a learning tool for students as well as full computational suite for seasoned quantum chaos researchers that want to attain that last bit of performance for their research publications. We hope this tool will invigorate the study of quantum billiards and related problems and make it more accessible to a wider research community. 

## Introduction
Quantum billiards are fundamental models, widely studied in the context of quantum chaos, quantum classical correspondence and semiclassical analysis. 
The package contains a collection of the most effective solution methods for solving quantum billiard eigenvalue problems with state of the art performance and an intuitive API.
In the canonical example we are interested in the quantum equivalent of the mathematical billiard problem where a particle moves freely on the 2D billiard table of a given shape $\mathcal{B} \subset \mathbb{R}^2 $. It is specularly reflected when it hits the boundary of the table. In the quantum case we are interested in the dynamics of a quantum particle in an equivalent setting. We are solving the Schrödinger equation in a 2D infinite potential well of the same shape. The potential can be regarded as $V = 0$ inside the table and $$V = \infty$$ outside.
To compute the spectrum and eigenstates we must solve the stationary problem, that is the Helmholtz equation

$\left(\nabla^{2}+k_n^{2}\right)\psi_n(x)=0,$

with the boundary condition $\psi_n|_{\partial \mathcal{B}}=0$. Thus we find the eigenenergies $E_n=k_n^2$, where $k_n$ is the wavenumber of the n-th eigenstate.

The library implements extremely efficient numerical methods for computing the spectra (wavenumbers) and states (represented as wavefunctions) allowing us to compute up to a millions of eigenstates!
Each method has its own strengths and limitations and is more suitable for specific use cases for instance either sacrificing some accuracy for computation speed or vice versa. 

The [Quickstart](quickstart.md) computes the spectrum and states of a triangle in a few lines;
the [Manual](manual/billiards.md) explains each part in detail.

See the [API](api.md) for the complete documentation of all exported types and functions.
Billiard geometry (curves, domains, holes, symmetries, the billiard catalogue) is documented in the
[BilliardGeometry.jl manual](@extref BilliardGeometry BilliardGeometry.jl).

## How the pieces fit
A computation combines a billiard from `BilliardGeometry.jl`, a solver and,
for basis solvers, a basis. Boundary-integral solvers such as
[`BeynSolver`](@ref) and [`CORKSolver`](@ref) wrap a kernel
([`DoubleLayerPotentialSolver`](@ref), [`CombinedFieldIntegralEquationSolver`](@ref)
or [`CompositeBIMSolver`](@ref)); basis solvers such as
[`VerginiSaracenoSolver`](@ref) use a basis such as [`FourierBessel`](@ref),
[`CornerAdaptedFourierBessel`](@ref) or [`RealPlaneWaves`](@ref).
[`compute_spectrum`](@ref) returns a [`SpectralData`](@ref) from which
[`wavefunction`](@ref), [`boundary_function`](@ref) and
[`husimi_function`](@ref) reconstruct the states and return the sampled function
objects [`Wavefunction`](@ref), [`BoundaryFunction`](@ref) and
[`HusimiFunction`](@ref) (one object per state, a vector of objects for a whole
[`SpectralData`](@ref)).

```julia
using QuantumBilliards, BilliardGeometry
billiard = C3Billiard(0.2)
kernel = DoubleLayerPotentialSolver(8.0, billiard)
solver = BeynSolver(kernel; nlevels = 10)
k1, k2 = k_range_for_states(billiard, 250, 257)
spectrum = compute_spectrum(solver, billiard, k1, k2)
```
## Package features
- General purpose solvers that can handle arbitrary billiard tables - seamless integration with BilliardGeometry.jl
- State of the art billiard solvers featuring all the most efficient solution methods: Vergini-Saraceno scaling, expanded BIM, Beyn's contour method and CORK.
- Eigenstates, wavefunctions, boundary functions, and Husimi (phase-space) representations.
- Highly tunable numerical parameters, integration schemes and basis constructions for fine tuning to specific geometries.
- Discrete symmetry reduction schemes, allows separation of spectral symmetry sectors and improved computation efficiency.  
- Computation planning: window layout, expected number of states and an upper-bound memory estimate before any eigen-solve (`plan_computation`).
- Extensible API ready for future updates to related problems like microwave resonators, neutrino billiards etc.

## Contents
```@contents
Depth = 1
```
