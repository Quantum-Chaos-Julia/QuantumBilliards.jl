# Integration tests for the reflection reduction of BarrierBIMSolver (src/solvers/sweepmethods/barrierbim.jl) at fixed wavenumber: dense-SVD
# tension of the reduced matrices at known levels and a little off them.
# Billiard RectangleBarrierBilliard(1.0, 0.8; h = 0.9), barrier on the reflection axis x = 0, outer CFIE min_pts = 64 with GlobalCornerGrading(kressq = 2),
# scaling factor 12. Levels: even sector from mode matching (barrier_rectangle_spectrum, :even), odd sector analytic (:odd).
# Calibration (observed, outer loop graded at the barrier attachment): at k = 5 the point counts full/even/odd are 86/88/72 and the matrix sizes
# 86/52/36; tension at the levels 2e-7 to 1.1e-5 (even) and 3e-7 to 5.8e-6 (odd), tension at k + 0.05 at least 1.8e3 (even) and 2.6e4 (odd)
# times larger. Cross-sector tension for k < 5.5: even matrix at odd levels 2.0e-2, odd matrix at even levels 0.35.

using LinearAlgebra: svdvals
using BilliardGeometry: RectangleBarrierBilliard

const _BRT_CACHE = Dict{Symbol,Any}()

function _brt_solvers()
    get!(_BRT_CACHE, :solvers) do
        a, b, h = 1.0, 0.8, 0.9
        billiard = RectangleBarrierBilliard(h / (2b); a, b)
        sc = 12.0
        mk(chars) = CombinedFieldIntegralEquationSolver(sc, billiard; min_pts=64, grading=GlobalCornerGrading(kressq=2), sym_characters=chars)
        cs_full = CombinedFieldIntegralEquationSolver(sc, billiard; min_pts=64, grading=GlobalCornerGrading(kressq=2))
        (; a, b, h, billiard,
            full=BarrierBIMSolver(cs_full; barrier_pts_scaling_factor=sc),
            even=BarrierBIMSolver(mk((1,)); barrier_pts_scaling_factor=sc),
            odd=BarrierBIMSolver(mk((-1,)); barrier_pts_scaling_factor=sc))
    end
end

_brt_tension(s, billiard, k) = solve(s, evaluate_points(s, billiard, k), k; use_krylov=false)

# solver: BarrierBIMSolver (CFIE outer + barrier block), dense SVD of the reduced matrix
# kernel/basis: CFIE outer, GlobalCornerGrading(kressq = 2), min_pts = 64, scaling factor 12
# billiard: RectangleBarrierBilliard(1.0, 0.8; h = 0.9)
# symmetry: reflection about x = 0, characters +1 and -1
# reference: mode matching even levels, analytic odd levels; reduced sizes from the orbit count
# functions to test: evaluate_points, boundary_matrix_size, construct_matrices, solve
@testset "BarrierBIMSolver (CFIE, reflection) - Rectangle with barrier - Point counts and matrix sizes" begin
    S = _brt_solvers()
    k = 5.0
    pf = evaluate_points(S.full, S.billiard, k)
    pe = evaluate_points(S.even, S.billiard, k)
    po = evaluate_points(S.odd, S.billiard, k)
    @test (length(pf.xy), length(pe.xy), length(po.xy)) == (86, 88, 72)
    @test (boundary_matrix_size(S.full, pf), boundary_matrix_size(S.even, pe), boundary_matrix_size(S.odd, po)) == (86, 52, 36)
    @test size(construct_matrices(S.even, pe, k)) == (52, 52)
    @test size(construct_matrices(S.odd, po, k)) == (36, 36)
end

# solver: BarrierBIMSolver, dense SVD tension
# kernel/basis: as above
# billiard: RectangleBarrierBilliard(1.0, 0.8; h = 0.9)
# symmetry: reflection, even sector (character +1)
# reference: mode matching even levels (barrier_rectangle_spectrum, sector = :even)
# functions to test: solve (reduced matrix), construct_matrices
@testset "BarrierBIMSolver (CFIE, reflection even) - Rectangle with barrier - Tension at even levels" begin
    S = _brt_solvers()
    levels = barrier_rectangle_spectrum(S.a, S.b, S.h, 3.0, 8.2; sector=:even)
    @test length(levels) == 6
    for kl in levels
        t_on = _brt_tension(S.even, S.billiard, kl)
        t_off = _brt_tension(S.even, S.billiard, kl + 0.05)
        @test t_on < BARRIER_SYM_TENSION_TOL_EVEN
        @test t_off > BARRIER_SYM_TENSION_RATIO * t_on
    end
end

# solver: BarrierBIMSolver, dense SVD tension
# kernel/basis: as above
# billiard: RectangleBarrierBilliard(1.0, 0.8; h = 0.9)
# symmetry: reflection, odd sector (character -1); the barrier is not part of the discretization
# reference: analytic half-rectangle odd levels (barrier_rectangle_spectrum, sector = :odd)
# functions to test: solve (reduced matrix), construct_matrices
@testset "BarrierBIMSolver (CFIE, reflection odd) - Rectangle with barrier - Tension at odd levels" begin
    S = _brt_solvers()
    levels = barrier_rectangle_spectrum(S.a, S.b, S.h, 3.0, 7.5; sector=:odd)
    @test length(levels) == 5
    for kl in levels
        t_on = _brt_tension(S.odd, S.billiard, kl)
        t_off = _brt_tension(S.odd, S.billiard, kl + 0.05)
        @test t_on < BARRIER_SYM_TENSION_TOL_ODD
        @test t_off > BARRIER_SYM_TENSION_RATIO * t_on
    end
end

# solver: BarrierBIMSolver, dense SVD tension
# kernel/basis: as above
# billiard: RectangleBarrierBilliard(1.0, 0.8; h = 0.9)
# symmetry: reflection, both sectors against each other
# reference: sector separation, an odd level is not a level of the even reduced problem and vice versa
# functions to test: solve (reduced matrices of both sectors)
@testset "BarrierBIMSolver (CFIE, reflection) - Rectangle with barrier - Sectors do not mix" begin
    S = _brt_solvers()
    for kl in barrier_rectangle_spectrum(S.a, S.b, S.h, 3.0, 5.5; sector=:odd)
        @test _brt_tension(S.even, S.billiard, kl) > BARRIER_SYM_CROSS_TENSION_MIN
    end
    for kl in barrier_rectangle_spectrum(S.a, S.b, S.h, 3.0, 5.5; sector=:even)
        @test _brt_tension(S.odd, S.billiard, kl) > BARRIER_SYM_CROSS_TENSION_MIN
    end
end
