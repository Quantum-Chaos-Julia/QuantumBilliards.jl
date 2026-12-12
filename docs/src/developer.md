# Developer guide

## Source layout

| Folder | Content |
|:-------|:--------|
| `src/basis/` | basis construction and evaluation |
| `src/solvers/sweepmethods/` | sweep solvers and BIM kernels |
| `src/solvers/acceleratedmethods/` | VS, Beyn, EBIM, CORK |
| `src/solvers/chebyshev/`, `src/solvers/taylor/` | Hankel interpolation and Taylor recurrences |
| `src/spectra/` | `compute_spectrum`, merging, Weyl law |
| `src/states/` | eigenstates, wavefunctions, boundary and Husimi functions, symmetry |
| `src/utils/` | macros, coordinate systems, helpers |

Abstract interfaces are in `src/abstracttypes.jl`: [`AbsBasis`](@ref),
[`AbsSolver`](@ref), [`AbsBasisSolver`](@ref), [`AbsBIMSolver`](@ref).

## Adding a solver or basis

!!! info "TODO"
    List the methods a new solver must implement for each abstract branch
    (`evaluate_points`, `construct_matrices`, `solve`, `solve_vect`,
    `compute_spectrum`, `plan_computation`, `estimate_memory`, …) and the methods
    a basis must implement (`resize_basis`, `basis_fun`, `dk_fun`, `gradient`, …).

New billiards belong in BilliardGeometry.jl, see
[Creating new billiards](@extref BilliardGeometry manual-new-billiards).

## Tests

* `test/unit/` mirrors `src/`; `test/integration/` validates solver pipelines
  against analytic or cross-validated spectra.
* Select a tier with `QB_TEST_GROUP=unit|integration|all`:

```bash
QB_TEST_GROUP=unit julia --project=test -t 4 test/runtests.jl
julia --project=test -t 4 test/run.jl <path-or-substring>...
```

## Building this manual

```bash
# once: build the geometry manual, its inventory is used for cross links
julia --project=../BilliardGeometry.jl/docs ../BilliardGeometry.jl/docs/make.jl
# build and serve with live reload at http://localhost:8000
julia --project=docs -e 'using LiveServer; servedocs(; include_dirs = ["src"])'
# or a one-off build, then open docs/build/index.html
julia --project=docs docs/make.jl
```

Pages are Markdown files in `docs/src`. ```` ```@example ```` blocks run at build
time and embed their output and figures; keep them cheap (low `k`).
