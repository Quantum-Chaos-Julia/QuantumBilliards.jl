# Choosing a solver

QuantumBilliards implements two families of methods:

* **Basis methods** expand the eigenfunction in a basis that solves the
  Helmholtz equation inside the billiard and enforce the boundary condition at
  boundary points. Fast for convex, star-shaped billiards with a good basis.
* **Boundary integral methods (BIM)** discretize a boundary integral equation.
  General geometries (non-convex, holes, barriers), at the cost of dense
  `N × N` matrices with `N ∝ k`.

Each family has **sweep** solvers (evaluate a tension along a `k` grid and find
its minima) and **accelerated** solvers (find all levels in a window at once).

| Solver | Family | Type | Geometries | Notes |
|:-------|:-------|:-----|:-----------|:------|
| [`DecompositionMethodSolver`](@ref) | basis | sweep | star-shaped | robust reference, slow |
| [`ParticularSolutionsMethodSolver`](@ref) | basis | sweep | star-shaped | method of particular solutions |
| [`VerginiSaracenoSolver`](@ref) | basis | accelerated | star-shaped w.r.t. origin | fastest at high `k`, small errors `~1e-4` |
| [`DoubleLayerPotentialSolver`](@ref) | BIM | sweep / kernel | smooth or graded | simplest kernel |
| [`CombinedFieldIntegralEquationSolver`](@ref) | BIM | sweep / kernel | general, holes | no spurious exterior resonances |
| [`CompositeBIMSolver`](@ref) | BIM | sweep / kernel | holes, mixed kernels | per-component kernels |
| [`BarrierBIMSolver`](@ref) | BIM | sweep / kernel | barriers | wraps a CFIE solver |
| [`BeynSolver`](@ref) | BIM | accelerated | any kernel | contour integral, all levels in a disc |
| [`ExpandedBIMSolver`](@ref) | BIM | accelerated | any kernel | linearized expansion in `k` |
| [`CORKSolver`](@ref) | BIM | accelerated | any kernel | compact rational Krylov |

!!! info "TODO"
    Decision flow chart (geometry → family → solver) and a measured comparison
    of accuracy and run time on one billiard; link to [Benchmarking](@ref).
