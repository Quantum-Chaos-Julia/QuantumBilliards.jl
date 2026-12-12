# Verifying results

!!! info "TODO"
    This page is a scaffold. Planned content:

* **Tensions**: what `data.ten` measures for each solver and typical thresholds.
* **Completeness**: compare the number of levels with the Weyl law
  ([`state_at_k`](@ref)); plot `N(k) - N_Weyl(k)` to spot missing or duplicate
  levels.
* **Convergence**: repeat with larger scaling factors (points / basis per
  wavelength) and compare levels.
* **Cross-validation**: compare an accelerated solver with a sweep
  ([`k_sweep`](@ref), [`solve_wavenumber`](@ref)) or with a second method.
* **Spurious levels**: imaginary parts `data.k_im` (Beyn/CORK), EBIM
  duplicates, exterior resonances of the double layer kernel.
* **Analytic references**: rectangle, circle, equilateral and right isosceles
  triangles.
