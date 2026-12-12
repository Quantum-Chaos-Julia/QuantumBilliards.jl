# Computing spectra

```@meta
CurrentModule = QuantumBilliards
```

```@setup spectra
using QuantumBilliards, BilliardGeometry
```

[`compute_spectrum`](@ref) covers a wavenumber interval with overlapping
windows, solves each window and merges the levels into one
[`SpectralData`](@ref). It accepts either a `k` interval or a range of state
numbers (converted with the Weyl law, [`k_range_for_states`](@ref)).

```@example spectra
billiard = C3Billiard(0.2)
kernel = DoubleLayerPotentialSolver(8.0, billiard)
solver = BeynSolver(kernel; nlevels = 10)
k1, k2 = k_range_for_states(billiard, 30, 37)
```

| Solver | Call |
|:-------|:-----|
| BIM accelerated | `compute_spectrum(solver, billiard, k1, k2)` or `(solver, billiard, N1, N2)` |
| [`VerginiSaracenoSolver`](@ref) | `compute_spectrum(solver, basis, billiard, k1, k2, dk)` or `(…, N1, N2)` |
| [`ExpandedBIMSolver`](@ref) | `compute_spectrum(solver, billiard, k1, k2; dk = k -> …)` |

The solver structs are immutable. [`with_params`](@ref) returns a copy with some
fields replaced, for example `with_params(solver; nq = 60)`, and displaying a
solver at the REPL (or [`log_solver`](@ref)) lists its parameters.

## Planning a computation

[`plan_computation`](@ref) describes a `compute_spectrum` run without solving:
the window layout, the expected number of states per window (Weyl law), the
basis or boundary dimensions, an upper-bound memory estimate and notes about
parameter adjustments. The resulting [`ComputationPlan`](@ref) stores every
input of the run, so [`compute_spectrum`](@ref) accepts it directly.

```@example spectra
plan = plan_computation(solver, billiard, k1, k2)
```

```@example spectra
spectrum = compute_spectrum(plan; show_progress = false)
spectrum.k
```

For [`VerginiSaracenoSolver`](@ref) pass the basis and the window half-width,
`plan_computation(solver, basis, billiard, k1, k2, dk)`; for
[`ExpandedBIMSolver`](@ref) the half-width is the keyword `dk`.

## Memory limits

`compute_spectrum` checks the same estimate before the sweep and throws if it
exceeds `max_memory` (by default [`default_memory_limit`](@ref), 90% of the
physical RAM); pass `max_memory = Inf` to disable the check.
[`estimate_memory`](@ref) returns the estimate alone.

## Adjusting parameters

* **Window size**: `nlevels` (expected levels per window, Beyn/CORK) or `dk`
  (VS/EBIM). Larger windows mean fewer, more expensive solves.
* **Overlap and merging**: `window_overlap`, `merge_tol`; duplicates from
  overlapping windows are merged by [`overlap_and_merge!`](@ref).
* **Acceptance**: `accept_tol` drops levels whose tension exceeds it
  (`nothing` keeps everything).
* **Discretization**: the scaling factors of the kernel or basis; see
  [BIM methods](@ref) and [Basis methods](basis.md).

!!! info "TODO"
    Worked example of tuning: start from `plan_computation`, read its notes,
    adjust with `with_params`, re-plan.

## Weyl law and unfolding

[`weyl_law`](@ref), [`state_at_k`](@ref), [`k_at_state`](@ref) and
[`spectral_density`](@ref) give the smooth counting function including the
boundary and corner terms. `fundamental_only = true` uses the desymmetrized
domain (the all-Dirichlet sector). Use them to check completeness (see
[Verifying results](@ref)) and to unfold spectra for SpectralStatistics.jl.
