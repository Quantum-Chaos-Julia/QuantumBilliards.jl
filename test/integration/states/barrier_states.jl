# Integration tests for the eigenstates of BarrierBIMSolver (src/solvers/sweepmethods/barrierbim.jl: solve_state, _rellich, _barrier_null_vectors;
# src/states/wavefunctions.jl: ϕ_barrier; src/states/boundarystates.jl, boundaryfunctions.jl) through BeynSolver with `states = :vectors` and `states = :boundary`.
# One narrow window [3.3, 3.5] contains one level (even sector, 3.38992 from mode matching), found with scaling 16 as in accelerated/barrier_beyn_spectra.jl.
# The states are checked by physics only, no wavefunction or tension values are pinned:
#   * Rellich-normalized u gives ∫|ψ|² = 1 on a Cartesian area integral of the solver-free reconstruction ψ = ¼ Σ Y0 ds u;
#   * the density-path reconstruction (state.vec with the solver, ϕ_barrier) is proportional to the u-path one;
#   * ψ is small next to the barrier faces (Dirichlet barrier) and the boundary function holds the outer nodes only.

using LinearAlgebra: norm, dot
using BilliardGeometry: RectangleBarrierBilliard

const _BS_CACHE = Dict{Symbol,Any}()

function _bs_setup()
    get!(_BS_CACHE, :setup) do
        a, b, h = 1.0, 0.8, 0.9
        billiard = RectangleBarrierBilliard(h / (2b); a, b)
        sc = 16.0
        cs = CombinedFieldIntegralEquationSolver(sc, billiard; min_pts=64, grading=GlobalCornerGrading(kressq=2))
        kernel = BarrierBIMSolver(cs; barrier_pts_scaling_factor=sc)
        kw = (multithreaded=true, show_progress=false)
        solver_v = BeynSolver(kernel; use_taylor=false, states=:vectors)
        solver_b = BeynSolver(kernel; use_taylor=false, states=:boundary)
        data_v = compute_spectrum(solver_v, billiard, 3.3, 3.5; kw...)
        data_b = compute_spectrum(solver_b, billiard, 3.3, 3.5; kw...)
        data_u = compute_boundary_functions(data_v; multithreaded=true)
        (; a, b, h, billiard, solver_v, solver_b, data_v, data_b, data_u)
    end
end

# Area integral of |ψ|² over the grid of a Wavefunction.
_bs_area_norm(wf) = sum(abs2, wf.psi) * (wf.x[2] - wf.x[1]) * (wf.y[2] - wf.y[1])

# Relative residual of `psi` after the best complex scaling onto `ref`.
function _bs_scaled_residual(psi, ref)
    c = dot(ref, psi) / dot(ref, ref)
    return norm(psi - c * ref) / norm(psi)
end

# Grid mask away from the outer boundary and the barrier (|x| < a - 0.1, |y| < b - 0.1, not within 0.1 of the barrier on x = 0, y in [-0.8, 0.1]).
function _bs_interior_mask(wf, a, b)
    return [abs(x) < a - 0.1 && abs(y) < b - 0.1 && (abs(x) > 0.1 || y > 0.2) for x in wf.x, y in wf.y]
end

# solver: Beyn contour integral (direct backend), states = :vectors and :boundary
# kernel/basis: CFIE outer (GlobalCornerGrading(kressq = 2), min_pts = 64) + barrier block, scaling factor 16
# billiard: RectangleBarrierBilliard(1.0, 0.8; h = 0.9), full frame
# symmetry: None
# reference: even level 3.38992 (mode matching); Rellich identity ∫|ψ|² = 1; consistency of the density and u reconstructions
# functions to test: compute_spectrum (states), compute_boundary_functions, wavefunction (density and u paths), ϕ_barrier, boundary_function, _rellich
@testset "Beyn (barrier CFIE) states - Rectangle with barrier - Normalization and density/u consistency" begin
    S = _bs_setup()
    @test length(S.data_v.k) == 1 && length(S.data_b.k) == 1
    kref = only(barrier_rectangle_spectrum(S.a, S.b, S.h, 3.3, 3.5; sector=:even))
    @test isapprox(S.data_v.k[1], kref; atol=BARRIER_BEYN_EVEN_ATOL)
    @test isapprox(S.data_b.k[1], kref; atol=BARRIER_BEYN_EVEN_ATOL)

    sv = only(S.data_v.states)
    @test sv.vec !== nothing && sv.u === nothing            # :vectors keeps the density only
    sb = only(S.data_b.states)
    @test sb.u !== nothing && sb.bnd_norm > 0               # :boundary keeps the Rellich-normalized u
    su = only(S.data_u.states)
    @test su.u !== nothing && su.vec !== nothing

    kw = (ppw=30, fundamental_only=false, use_chebyshev=false)
    wf_dens = wavefunction(sv, S.billiard, S.solver_v; kw...)          # density path through ϕ_barrier
    wf_post = wavefunction(su, S.billiard; kw...)                      # u path, post-hoc left vector
    wf_bnd = wavefunction(sb, S.billiard; kw...)                       # u path, Beyn :boundary state

    @test isapprox(_bs_area_norm(wf_post), 1; atol=BARRIER_STATE_NORM_ATOL)
    @test isapprox(_bs_area_norm(wf_bnd), 1; atol=BARRIER_STATE_NORM_ATOL)

    mask = _bs_interior_mask(wf_post, S.a, S.b)
    @test count(mask) > 100
    d = wf_dens.psi[mask]; p = wf_post.psi[mask]; q = wf_bnd.psi[mask]
    @test _bs_scaled_residual(d, p) < BARRIER_STATE_PROP_TOL
    @test _bs_scaled_residual(q, p) < BARRIER_STATE_PROP_TOL
    @test _bs_scaled_residual(d, q) < BARRIER_STATE_PROP_TOL
end

# solver: Beyn contour integral, states = :boundary
# kernel/basis: as above
# billiard: RectangleBarrierBilliard(1.0, 0.8; h = 0.9), full frame
# symmetry: None
# reference: Dirichlet condition on the barrier faces (ψ small in a strip next to the barrier), outer perimeter 7.2, barrier excluded from the boundary function
# functions to test: wavefunction (u path), boundary_function, husimi_function, _outer_perimeter, _outer_range
@testset "Beyn (barrier CFIE) states - Rectangle with barrier - Barrier faces and boundary function" begin
    S = _bs_setup()
    sb = only(S.data_b.states)
    wf = wavefunction(sb, S.billiard; ppw=30, fundamental_only=false, use_chebyshev=false)
    amp = abs.(wf.psi)
    strip = [0 < abs(x) < 0.05 && -0.6 < y < -0.2 for x in wf.x, y in wf.y]
    @test any(strip)
    @test maximum(amp[strip]) < BARRIER_STATE_STRIP_FRAC * maximum(amp)

    bf = boundary_function(sb, S.billiard)
    No = count(==(1.0), sb.pts.w_dm)
    @test bf.outer == 1:No
    @test No < length(sb.pts.xy)
    @test bf.L ≈ 7.2
    @test length(bf.u) == length(sb.pts.xy)
    @test husimi_function(sb, S.billiard) isa HusimiFunction
end

# Reflection-reduced states. The outer CFIE solver carries the reflection x -> -x (the barrier lies on x = 0). Window [3.3, 3.5] holds the even level
# 3.38992 (barrier unknowns kept), window [3.6, 3.8] the odd level 3.70472 (outer boundary only). Scaling 16, Taylor backend (default), full-frame
# wavefunction (fundamental_only = false). Observed: Rellich area norm 1.0009 (even) and 1.0002 (odd), psi(x, y) = chi psi(-x, y) to 1e-15 relative.
const _BSS_CACHE = Dict{Int,Any}()

function _bss_setup(character::Int)
    get!(_BSS_CACHE, character) do
        a, b, h = 1.0, 0.8, 0.9
        billiard = RectangleBarrierBilliard(h / (2b); a, b)
        sc = 16.0
        cs = CombinedFieldIntegralEquationSolver(sc, billiard; min_pts=64, grading=GlobalCornerGrading(kressq=2), sym_characters=(character,))
        kernel = BarrierBIMSolver(cs; barrier_pts_scaling_factor=sc)
        k1, k2 = character == 1 ? (3.3, 3.5) : (3.6, 3.8)
        kw = (multithreaded=true, show_progress=false)
        solver_v = BeynSolver(kernel; states=:vectors)
        solver_b = BeynSolver(kernel; states=:boundary)
        data_v = compute_spectrum(solver_v, billiard, k1, k2; kw...)
        data_b = compute_spectrum(solver_b, billiard, k1, k2; kw...)
        data_u = compute_boundary_functions(data_v; multithreaded=true)
        (; a, b, h, billiard, k1, k2, character, solver_v, solver_b, data_v, data_b, data_u)
    end
end

# solver: Beyn contour integral (Taylor backend), states = :vectors and :boundary
# kernel/basis: CFIE outer with reflection character +1 (GlobalCornerGrading(kressq = 2), min_pts = 64) + barrier block, scaling factor 16
# billiard: RectangleBarrierBilliard(1.0, 0.8; h = 0.9), reflection about x = 0
# symmetry: reflection, even sector (character +1)
# reference: even level 3.38992 (mode matching); Rellich identity ∫|ψ|² = 1; psi(x, y) = psi(-x, y); density and u reconstructions proportional
# functions to test: compute_spectrum (states), compute_boundary_functions, wavefunction (density and u paths), solve_state, _bim_normal_derivative
@testset "Beyn (barrier CFIE, reflection even) states - Rectangle with barrier - Normalization, symmetry and density/u consistency" begin
    S = _bss_setup(1)
    @test length(S.data_v.k) == 1 && length(S.data_b.k) == 1
    kref = only(barrier_rectangle_spectrum(S.a, S.b, S.h, S.k1, S.k2; sector=:even))
    @test isapprox(S.data_v.k[1], kref; atol=BARRIER_BEYN_EVEN_ATOL)
    @test isapprox(S.data_b.k[1], kref; atol=BARRIER_BEYN_EVEN_ATOL)

    sv = only(S.data_v.states); sb = only(S.data_b.states); su = only(S.data_u.states)
    @test sv.vec !== nothing && sv.u === nothing
    @test length(sv.vec) == length(sv.pts)                              # full expansion of the reduced density
    @test sb.u !== nothing && sb.bnd_norm > 0
    @test su.u !== nothing && length(su.vec) == length(su.pts)

    kw = (ppw=30, fundamental_only=false, use_chebyshev=false)
    wf_dens = wavefunction(sv, S.billiard, S.solver_v; kw...)
    wf_post = wavefunction(su, S.billiard; kw...)
    wf_bnd = wavefunction(sb, S.billiard; kw...)
    @test isapprox(_bs_area_norm(wf_post), 1; atol=BARRIER_STATE_NORM_ATOL)
    @test isapprox(_bs_area_norm(wf_bnd), 1; atol=BARRIER_STATE_NORM_ATOL)

    for wf in (wf_post, wf_bnd)                                         # even in x
        @test norm(wf.psi .- reverse(wf.psi, dims=1)) <= BARRIER_STATE_SYM_TOL * norm(wf.psi)
    end

    mask = _bs_interior_mask(wf_post, S.a, S.b)
    d = wf_dens.psi[mask]; p = wf_post.psi[mask]; q = wf_bnd.psi[mask]
    @test _bs_scaled_residual(d, p) < BARRIER_STATE_PROP_TOL
    @test _bs_scaled_residual(q, p) < BARRIER_STATE_PROP_TOL
end

# solver: Beyn contour integral (Taylor backend), states = :vectors and :boundary
# kernel/basis: CFIE outer with reflection character -1 (outer boundary only), scaling factor 16
# billiard: RectangleBarrierBilliard(1.0, 0.8; h = 0.9), reflection about x = 0
# symmetry: reflection, odd sector (character -1)
# reference: odd level 3.70472 (analytic half rectangle); Rellich identity; psi(x, y) = -psi(-x, y); psi = 0 on the barrier axis; density and u paths proportional
# functions to test: compute_spectrum (states), compute_boundary_functions, wavefunction (density and u paths), solve_state, _bim_normal_derivative
@testset "Beyn (barrier CFIE, reflection odd) states - Rectangle with barrier - Normalization, symmetry and density/u consistency" begin
    S = _bss_setup(-1)
    @test length(S.data_v.k) == 1 && length(S.data_b.k) == 1
    kref = only(barrier_rectangle_spectrum(S.a, S.b, S.h, S.k1, S.k2; sector=:odd))
    @test isapprox(S.data_v.k[1], kref; atol=BARRIER_BEYN_ODD_ATOL)
    @test isapprox(S.data_b.k[1], kref; atol=BARRIER_BEYN_ODD_ATOL)

    sv = only(S.data_v.states); sb = only(S.data_b.states); su = only(S.data_u.states)
    @test sv.vec !== nothing
    @test length(sv.vec) == length(sv.pts)
    @test maximum(sv.pts.w_dm) == 1                                     # no barrier nodes in the odd sector
    @test sb.u !== nothing && sb.bnd_norm > 0

    kw = (ppw=30, fundamental_only=false, use_chebyshev=false)
    wf_dens = wavefunction(sv, S.billiard, S.solver_v; kw...)
    wf_post = wavefunction(su, S.billiard; kw...)
    wf_bnd = wavefunction(sb, S.billiard; kw...)
    @test isapprox(_bs_area_norm(wf_post), 1; atol=BARRIER_STATE_NORM_ATOL)
    @test isapprox(_bs_area_norm(wf_bnd), 1; atol=BARRIER_STATE_NORM_ATOL)

    for wf in (wf_post, wf_bnd)                                         # odd in x
        @test norm(wf.psi .+ reverse(wf.psi, dims=1)) <= BARRIER_STATE_SYM_TOL * norm(wf.psi)
    end

    mask = _bs_interior_mask(wf_post, S.a, S.b)
    d = wf_dens.psi[mask]; p = wf_post.psi[mask]; q = wf_bnd.psi[mask]
    @test _bs_scaled_residual(d, p) < BARRIER_STATE_PROP_TOL
    @test _bs_scaled_residual(q, p) < BARRIER_STATE_PROP_TOL
end
