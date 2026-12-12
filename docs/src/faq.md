# FAQ

!!! info "TODO"
    This page is a scaffold. Collect questions as they come up.

**Which solver should I use?** See [Choosing a solver](@ref).

**`compute_spectrum` throws a memory error.** The run exceeds `max_memory`;
inspect it with [`plan_computation`](@ref), reduce the window size or
discretization, or see [Memory limits](@ref).

**Levels are missing or duplicated.** See [Verifying results](@ref).

**`using QuantumBilliards` does not export the billiards.** Billiards live in
BilliardGeometry.jl: `using QuantumBilliards, BilliardGeometry`.

**The solver is slow.** Check the thread setup and BLAS backend, see
[Performance](@ref).
