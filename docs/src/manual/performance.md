# Performance

## Threads

Solvers parallelize with Julia threads (`julia -t auto`) and with BLAS threads
for dense linear algebra. The macros [`@use_threads`](@ref), [`@blas_multi`](@ref),
[`@blas_1`](@ref) and [`@blas_multi_then_1`](@ref) switch between the two so that
they are not nested. Pass `multithreaded = false` to run a solver serially.

## BLAS backend

QuantumBilliards does not change the BLAS/LAPACK backend. To use MKL on x86_64,
add MKL.jl to your environment and run `using MKL` (or [`try_MKL!`](@ref)) before
computing.

## Profiling a spectrum computation

The accelerated solvers (`VerginiSaracenoSolver`, `BeynSolver`, `ExpandedBIMSolver`,
`CORKSolver`) are instrumented with `@timeit_debug` (TimerOutputs) and `@debug`
(Logging). Both are no-ops by default.

```julia
using TimerOutputs, QuantumBilliards
TimerOutputs.enable_debug_timings(QuantumBilliards)   # before the first call; triggers recompilation
reset_timer!()
ENV["JULIA_DEBUG"] = "QuantumBilliards"               # optional: sizes, ranks, memory markers
data = compute_spectrum(solver, billiard, k1, k2; show_progress = false)
print_timer(; allocations = true)
```

The timer tree is rooted at `compute_spectrum_vs`, `compute_spectrum_beyn`,
`compute_spectrum_ebim` or `compute_spectrum_cork`, with three stage children,
`preparation` (boundary points, caches, polynomial/degree tuning), `solution`
(window solves) and `postprocessing` (state construction, merging,
finalization), and the performance-critical steps (matrix assembly,
factorizations, eigen/SVD/Krylov) below them. Notes:

* Allocation columns count Julia allocations only; BLAS/LAPACK workspace and
  peak memory are not included. `@debug` lines report `live_GiB` and
  `maxrss_GiB` at sweep boundaries, and matrix construction messages report each
  matrix size and memory in GiB.
* Each `@debug` call site prints only once per logger (`maxlog=1`), so repeated
  windows do not flood the output.
* The default timer is not thread-safe. Timers are placed around whole loops,
  never inside threaded loop bodies.

## Memory

See [Memory limits](@ref) and [`estimate_memory`](@ref).
