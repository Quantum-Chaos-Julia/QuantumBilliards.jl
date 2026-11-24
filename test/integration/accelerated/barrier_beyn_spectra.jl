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
    billiard = RectangleBarrierBilliard(a, b; h=h)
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
    billiard = RectangleBarrierBilliard(a, b; h=h)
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
