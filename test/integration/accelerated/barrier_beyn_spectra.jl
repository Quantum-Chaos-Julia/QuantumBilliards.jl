# Integration tests for BarrierBIMSolver (src/solvers/sweepmethods/barrierbim.jl) through BeynSolver and `compute_spectrum`.
# Calibration (observed): at scaling 16 the window [3.0, 8.8] holds 15 levels
#   [3.38992, 3.70472, 4.65664, 5.029, 5.80282, 6.57378, 6.58284, 6.67588, 6.99885, 7.40943, 8.06608, 8.39024, 8.459, 8.61256, 8.77672].
# Beyn reports "unverified" warnings (tension above accept_tol); they are expected and filtered by the harness log level.

using BilliardGeometry: RectangleBarrierBilliard

# solver: Beyn contour integral on the barrier Fredholm matrix (direct backend, use_taylor = false)
# kernel/basis: CFIE outer boundary (GlobalCornerGrading(kressq = 2), min_pts = 64) + folded Kress barrier block, scaling factor 16
# billiard: RectangleBarrierBilliard(1.0, 0.8; h = 0.9), full frame
# symmetry: None
# reference: odd levels analytic half rectangle (barrier_rectangle_spectrum, sector = :odd); even levels mode matching (sector = :even)
# functions to test: compute_spectrum, construct_matrices(::BarrierBIMSolver), solve(::BeynSolver)
@testset "Beyn (barrier CFIE) - Rectangle with barrier - Spectrum vs analytic odd and mode-matching even levels" begin
    a, b, h = 1.0, 0.8, 0.9
    billiard = RectangleBarrierBilliard(h / (2b); a, b)
    sc = 16.0
    cs = CombinedFieldIntegralEquationSolver(sc, billiard; min_pts=64, grading=GlobalCornerGrading(kressq=2))
    solver = BeynSolver(BarrierBIMSolver(cs; barrier_pts_scaling_factor=sc); use_taylor=false)
    k1, k2 = 3.0, 8.8
    data = compute_spectrum(solver, billiard, k1, k2; multithreaded=true, show_progress=false)
    ks = sort(real.(data.k))

    odd_ref = barrier_rectangle_spectrum(a, b, h, k1, k2; sector=:odd)
    even_ref = barrier_rectangle_spectrum(a, b, h, k1, k2; sector=:even)
    @test length(odd_ref) == 7
    @test length(even_ref) == 8
    @test length(ks) == 15
    @test all(abs.(data.k_im) .< BARRIER_BEYN_IMAG_TOL)

    # Every reference level is matched by exactly one computed level (levels are simple).
    for (ref, tol, name) in ((odd_ref, BARRIER_BEYN_ODD_ATOL, "odd"), (even_ref, BARRIER_BEYN_EVEN_ATOL, "even"))
        for kr in ref
            close = filter(k -> abs(k - kr) < 0.004, ks)   # closest distinct levels are 6.5738 and 6.5828
            @test length(close) == 1
            @test isapprox(only(close), kr; atol=tol)
        end
    end
end

# solver: Beyn contour integral on the barrier Fredholm matrix (Taylor backend, default use_taylor = true)
# kernel/basis: as above (CFIE outer, GlobalCornerGrading(kressq = 2), min_pts = 64, barrier block), scaling factor 16
# billiard: RectangleBarrierBilliard(1.0, 0.8; h = 0.9), full frame
# symmetry: None
# reference: odd levels analytic half rectangle; even levels mode matching; same window and tolerances as the direct backend
# functions to test: compute_spectrum, _construct_matrices_multi_k_taylor(::BarrierBIMSolver), solve(::BeynSolver)
@testset "Beyn (barrier CFIE, Taylor) - Rectangle with barrier - Spectrum vs analytic odd and mode-matching even levels" begin
    a, b, h = 1.0, 0.8, 0.9
    billiard = RectangleBarrierBilliard(h / (2b); a, b)
    sc = 16.0
    cs = CombinedFieldIntegralEquationSolver(sc, billiard; min_pts=64, grading=GlobalCornerGrading(kressq=2))
    solver = BeynSolver(BarrierBIMSolver(cs; barrier_pts_scaling_factor=sc))
    @test solver.use_taylor
    k1, k2 = 3.0, 8.8
    data = compute_spectrum(solver, billiard, k1, k2; multithreaded=true, show_progress=false)
    ks = sort(real.(data.k))

    odd_ref = barrier_rectangle_spectrum(a, b, h, k1, k2; sector=:odd)
    even_ref = barrier_rectangle_spectrum(a, b, h, k1, k2; sector=:even)
    @test length(ks) == 15
    @test all(abs.(data.k_im) .< BARRIER_BEYN_IMAG_TOL)

    for (ref, tol, name) in ((odd_ref, BARRIER_BEYN_ODD_ATOL, "odd"), (even_ref, BARRIER_BEYN_EVEN_ATOL, "even"))
        for kr in ref
            close = filter(k -> abs(k - kr) < 0.004, ks)
            @test length(close) == 1
            @test isapprox(only(close), kr; atol=tol)
        end
    end
end

# Symmetry-reduced Beyn: the outer CFIE solver carries the reflection x -> -x (the barrier lies on x = 0), characters +1 and -1.
# Calibration (observed, scaling 16, window [3.0, 8.8], Taylor backend): the even sector returns exactly 8 levels
#   [3.38992, 4.65634, 5.80272, 6.57375, 6.99859, 8.06603, 8.39008, 8.77670], the odd sector exactly 7 levels
#   [3.70472, 5.02900, 6.58284, 6.67588, 7.40943, 8.45900, 8.61256] (the even sector holds the barrier unknowns, the odd one the outer boundary only).
const _BBS_CACHE = Dict{Int,Any}()

function _bbs_sector(character::Int)
    get!(_BBS_CACHE, character) do
        a, b, h = 1.0, 0.8, 0.9
        billiard = RectangleBarrierBilliard(h / (2b); a, b)
        sc = 16.0
        cs = CombinedFieldIntegralEquationSolver(sc, billiard; min_pts=64, grading=GlobalCornerGrading(kressq=2), sym_characters=(character,))
        solver = BeynSolver(BarrierBIMSolver(cs; barrier_pts_scaling_factor=sc))
        data = compute_spectrum(solver, billiard, 3.0, 8.8; multithreaded=true, show_progress=false)
        (; a, b, h, billiard, solver, data, ks=sort(real.(data.k)))
    end
end

# solver: Beyn contour integral on the reduced barrier Fredholm matrix (Taylor backend, default use_taylor = true)
# kernel/basis: CFIE outer with reflection character +1 (GlobalCornerGrading(kressq = 2), min_pts = 64) + barrier block, scaling factor 16
# billiard: RectangleBarrierBilliard(1.0, 0.8; h = 0.9), reflection about x = 0
# symmetry: reflection, even sector (character +1)
# reference: mode matching even levels (barrier_rectangle_spectrum, sector = :even)
# functions to test: compute_spectrum, _construct_matrices_multi_k_taylor_reduced(::BarrierBIMSolver), _barrier_symmetry_orbits
@testset "Beyn (barrier CFIE, Taylor, reflection even) - Rectangle with barrier - Even sector vs mode matching" begin
    S = _bbs_sector(1)
    @test S.solver.use_taylor
    k1, k2 = 3.0, 8.8
    even_ref = barrier_rectangle_spectrum(S.a, S.b, S.h, k1, k2; sector=:even)
    @test length(even_ref) == 8
    @test length(S.ks) == length(even_ref)
    @test all(abs.(S.data.k_im) .< BARRIER_BEYN_IMAG_TOL)
    for kr in even_ref
        close = filter(k -> abs(k - kr) < 0.05, S.ks)
        @test length(close) == 1
        @test isapprox(only(close), kr; atol=BARRIER_BEYN_EVEN_ATOL)
    end
end

# solver: Beyn contour integral on the reduced barrier Fredholm matrix (Taylor backend)
# kernel/basis: CFIE outer with reflection character -1 (outer boundary only; the field vanishes on the barrier axis), scaling factor 16
# billiard: RectangleBarrierBilliard(1.0, 0.8; h = 0.9), reflection about x = 0
# symmetry: reflection, odd sector (character -1)
# reference: analytic half rectangle (barrier_rectangle_spectrum, sector = :odd)
# functions to test: compute_spectrum, _construct_matrices_multi_k_taylor_reduced(::BarrierBIMSolver), _barrier_symmetry_orbits
@testset "Beyn (barrier CFIE, Taylor, reflection odd) - Rectangle with barrier - Odd sector vs analytic" begin
    S = _bbs_sector(-1)
    k1, k2 = 3.0, 8.8
    odd_ref = barrier_rectangle_spectrum(S.a, S.b, S.h, k1, k2; sector=:odd)
    @test length(odd_ref) == 7
    @test length(S.ks) == length(odd_ref)
    @test all(abs.(S.data.k_im) .< BARRIER_BEYN_IMAG_TOL)
    for kr in odd_ref
        close = filter(k -> abs(k - kr) < 0.05, S.ks)
        @test length(close) == 1
        @test isapprox(only(close), kr; atol=BARRIER_BEYN_ODD_ATOL)
    end
end

# solver: Beyn contour integral, reduced sectors against the unreduced run
# kernel/basis: as above, scaling factor 16
# billiard: RectangleBarrierBilliard(1.0, 0.8; h = 0.9)
# symmetry: reflection sectors +1 and -1 together
# reference: full-frame spectrum (union of both references; the unreduced Beyn spectrum has 15 levels in the window, see the testsets above)
# functions to test: compute_spectrum (both sectors), BarrierBIMSolver symmetry reduction
@testset "Beyn (barrier CFIE, Taylor, reflection) - Rectangle with barrier - Sector union reproduces the full-frame spectrum" begin
    E = _bbs_sector(1)
    O = _bbs_sector(-1)
    union_ks = sort(vcat(E.ks, O.ks))
    k1, k2 = 3.0, 8.8
    full_ref = sort(vcat(barrier_rectangle_spectrum(E.a, E.b, E.h, k1, k2; sector=:even), barrier_rectangle_spectrum(E.a, E.b, E.h, k1, k2; sector=:odd)))
    @test length(union_ks) == 15
    @test length(full_ref) == 15
    @test all(isapprox.(union_ks, full_ref; atol=BARRIER_BEYN_EVEN_ATOL))
    @test minimum(diff(union_ks)) > 5e-3                      # closest levels 6.5738 / 6.5828: no duplicates, none missing

    # Same levels as the unreduced solver (scaling 16, Taylor backend).
    cs = CombinedFieldIntegralEquationSolver(16.0, E.billiard; min_pts=64, grading=GlobalCornerGrading(kressq=2))
    full = BeynSolver(BarrierBIMSolver(cs; barrier_pts_scaling_factor=16.0))
    fks = sort(real.(compute_spectrum(full, E.billiard, k1, k2; multithreaded=true, show_progress=false).k))
    @test length(fks) == length(union_ks)
    @test all(isapprox.(fks, union_ks; atol=BARRIER_BEYN_EVEN_ATOL))
end
