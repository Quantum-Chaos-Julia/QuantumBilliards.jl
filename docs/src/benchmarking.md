# Benchmarking

```@setup bench
using QuantumBilliards, BilliardGeometry
using CairoMakie, QBPlotting
CairoMakie.activate!(type = "png")
```

## Visualizing what a solver does

`plot_sweep!` (QBPlotting) plots the tension of a sweep solver along `k`, or the
candidates found in each window of an accelerated solver.

```@example bench
billiard, basis = make_triangle_and_basis(pi / 2, 1.0)
fig = Figure(size = (650, 300))
plot_sweep!(fig, 6.0, 12.0, 0.01, DecompositionMethodSolver(2.0, 20.0; min_dim = 12, min_pts = 64), basis, billiard)
fig
```

## Timing and accuracy

!!! info "TODO"
    This section is a scaffold. Planned content:

* Run time and memory of each solver versus `k` on one triangle and one smooth
  billiard (based on `benchmarks/triangle_benchmark.jl`).
* Accuracy against analytic or cross-validated reference levels.
* Recommended settings per regime (low `k`, `k ≈ 100`, `k ≥ 1000`).
* How to reproduce: `julia --project -t auto benchmarks/triangle_benchmark.jl`,
  with [`try_MKL!`](@ref) and profiling as in [Performance](@ref).

The benchmarks are not run when this manual is built.
