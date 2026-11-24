# Unit tests for
#   src/solvers/sweepmethods/barrierbim.jl   (BarrierBIMSolver constructor, _barrier_node_count, _barrier_component_points,
#                                             evaluate_points, boundary_matrix_size, _barrier_slp_block!, _barrier_cross_single_entry,
#                                             _barrier_fredholm_full!, _bim_geometry, construct_matrices, solve, solve_vect)
#   src/solvers/acceleratedmethods/beyn.jl     (tune_cheb_config and _construct_matrices_multi_k_cheb fallbacks for BarrierBIMSolver)
# Geometry part: no matrix assembly, no eigen solve. Matrix part: one 80 x 80 Fredholm matrix (scaling factor 6, k = 8.5) and dense SVDs. Billiard: RectangleBarrierBilliard(1.0, 0.8; h = 0.9), one barrier on x = 0
# from y = -0.8 to y = 0.1 (length 0.9). The checks are
#   * argument validation of the constructor and the stored fields;
#   * the node count rule max(min_pts, round(k L s / 4)) and its type stability;
#   * the midpoint grid of a barrier component: theta_j = (j - 1/2) pi / N, weights pi / N, nodes on the barrier, end nodes near
#     the tips, sum of ds = barrier length (midpoint rule, spectrally accurate), normals orthogonal to tangents;
#   * evaluate_points: component offsets, outer arc length, barrier block, ArgumentError for a billiard without barriers;
#   * boundary_matrix_size = number of merged nodes.
#   * matrix part: _bim_geometry fields, block structure of the Fredholm matrix (outer block = CFIE matrix of the outer solver, barrier
#     block symmetric, cross blocks equal the smooth Green's function kernels written out), complex k, geometry reuse, threaded = serial,
#     solve / solve_vect tension at an even mode-matching level far below the tension off a level;
#   * the Chebyshev entries of Beyn: tune_cheb_config returns cfg, _construct_matrices_multi_k_cheb throws.
#   * the Taylor backend (src/solvers/taylor/bim_kernels_recurrence.jl): _taylor_cache layout, _construct_matrices_multi_k_taylor equals the direct matrices block by block (complex and real k, diagonals, threaded, (R, nq) form).
# Helper definitions use the prefix `bb_`.

using LinearAlgebra: dot, norm, issymmetric, svdvals, diag
using BilliardGeometry: RectangleBarrierBilliard, barrier_curves
using SpecialFunctions: hankelh1
using QuantumBilliards: _barrier_node_count, _barrier_component_points, _composite_offsets, _bim_geometry, _barrier_slp_block!,
    _barrier_cross_single_entry, _barrier_fredholm_full!, _composite_cross_kernel_entry, tune_cheb_config,
    _construct_matrices_multi_k_cheb, ChebyshevConfig, _construct_matrices_multi_k_taylor

bb_billiard() = RectangleBarrierBilliard(1.0, 0.8; h = 0.9)
bb_cfie(b) = CombinedFieldIntegralEquationSolver(6.0, b; min_pts = 64, grading = GlobalCornerGrading(kressq = 2))

@testset "BarrierBIMSolver constructor" begin
    b = bb_billiard()
    cs = bb_cfie(b)

    @testset "defaults and fields" begin
        s = BarrierBIMSolver(cs)
        @test s isa BarrierBIMSolver{Float64}
        @test s.outer_solver === cs
        @test s.barrier_pts_scaling_factor == cs.pts_scaling_factor[1]
        @test s.barrier_min_pts == 16
        @test s.symmetry === nothing
        @test s.sym_characters == ()
    end

    @testset "keywords" begin
        s = BarrierBIMSolver(cs; barrier_pts_scaling_factor = 3, barrier_min_pts = 8)
        @test s.barrier_pts_scaling_factor === 3.0
        @test s.barrier_min_pts == 8
        @test BarrierBIMSolver(cs; barrier_min_pts = 2).barrier_min_pts == 2
    end

    @testset "argument validation" begin
        @test_throws ArgumentError BarrierBIMSolver(cs; barrier_pts_scaling_factor = 0)
        @test_throws ArgumentError BarrierBIMSolver(cs; barrier_pts_scaling_factor = -1.0)
        @test_throws ArgumentError BarrierBIMSolver(cs; barrier_min_pts = 1)
        @test_throws ArgumentError BarrierBIMSolver(cs; barrier_min_pts = 0)
        rect = RectangleBilliard(1.0, 0.6)
        reduced = CombinedFieldIntegralEquationSolver(6.0, rect; symmetry = rect.symmetries[1])
        @test reduced.symmetry !== nothing
        @test_throws ArgumentError BarrierBIMSolver(reduced)
    end
end

@testset "_barrier_node_count" begin
    cs = bb_cfie(bb_billiard())    # scaling factor 6.0
    s = BarrierBIMSolver(cs; barrier_min_pts = 16)
    @test (@inferred _barrier_node_count(s, 0.9, 100.0)) == 135       # round(100 * 0.9 * 6 / 4)
    @test _barrier_node_count(s, 1.0, 40.0) == 60                     # round(40 * 6 / 4)
    @test _barrier_node_count(s, 0.9, 5.0) == 16                      # round(6.75) = 7 < min_pts
    @test _barrier_node_count(BarrierBIMSolver(cs; barrier_min_pts = 7), 0.9, 5.0) == 7
    @test _barrier_node_count(s, 0.9, 100) == 135                     # integer k
    @test _barrier_node_count(s, 2, 100.0) == 300                     # integer L
    @test _barrier_node_count(BarrierBIMSolver(cs; barrier_pts_scaling_factor = 2.0), 1.0, 100.0) == 50
end

@testset "_barrier_component_points" begin
    b = bb_billiard()
    s = BarrierBIMSolver(bb_cfie(b))
    crv = barrier_curves(b)[1]
    k = 100.0
    N = _barrier_node_count(s, crv.length, k)
    pts = _barrier_component_points(s, crv, k)

    @test length(pts.xy) == N
    @test pts.ts ≈ [(j - 0.5) * pi / N for j in 1:N]
    @test all(pts.ws .≈ pi / N)
    @test all(abs(p[1]) < 1e-12 for p in pts.xy)                       # barrier on x = 0
    @test all(-0.8 - 1e-12 <= p[2] <= 0.1 + 1e-12 for p in pts.xy)
    @test pts.xy[1][2] < -0.8 + 0.01                                   # first node near the lower tip
    @test pts.xy[end][2] > 0.1 - 0.01                                  # last node near the upper tip
    @test issorted(getindex.(pts.xy, 2))
    @test sum(pts.ds) ≈ 0.9 atol = 1e-4                                # midpoint rule of sin θ, error O(h²)
    coarse = _barrier_component_points(s, crv, 50.0)
    @test abs(sum(pts.ds) - 0.9) < abs(sum(coarse.ds) - 0.9)           # converges with k
    @test all(pts.ds .> 0)
    @test all(abs(dot(pts.normal[j], pts.tangent[j])) < 1e-12 for j in 1:N)
    @test all(norm(pts.normal[j]) ≈ 1 for j in 1:N)
end

@testset "evaluate_points and boundary_matrix_size" begin
    b = bb_billiard()
    cs = bb_cfie(b)
    s = BarrierBIMSolver(cs)
    pts = evaluate_points(s, b, 5.0)

    @testset "component layout" begin
        @test _composite_offsets(pts, 2) == [1, 65, 81]
        @test boundary_matrix_size(s, pts) == 80
        @test length(pts.xy) == 80
    end

    @testset "outer block" begin
        outer = 1:64
        @test sum(pts.ds[outer]) ≈ 7.2 atol = 1e-2                     # perimeter 2 (1 + 0.8) * 2
    end

    @testset "barrier block" begin
        bar = 65:80
        N = 16
        @test pts.ts[bar] ≈ [(j - 0.5) * pi / N for j in 1:N]
        @test all(pts.ws[bar] .≈ pi / N)
        @test all(abs(pts.xy[i][1]) < 1e-12 for i in bar)
        @test pts.xy[65][2] < -0.8 + 0.05
        @test pts.xy[80][2] > 0.1 - 0.05
        @test sum(pts.ds[bar]) ≈ 0.9 atol = 1e-2
        @test all(abs(dot(pts.normal[i], pts.tangent[i])) < 1e-12 for i in bar)
    end

    @testset "refinement in k" begin
        big = evaluate_points(s, b, 100.0)
        offs = _composite_offsets(big, 2)
        @test offs[3] - offs[2] == 135
        @test sum(big.ds[offs[2]:offs[3]-1]) ≈ 0.9 atol = 1e-4
        @test boundary_matrix_size(s, big) == length(big.xy)
    end

    @testset "billiard without barriers" begin
        @test_throws ArgumentError evaluate_points(s, RectangleBilliard(1.0, 0.6), 5.0)
    end
end

using SpecialFunctions: besselj
bb_besselj0_ref(z) = besselj(0, z)

@testset "_bim_geometry(::BarrierBIMSolver)" begin
    b = bb_billiard()
    s = BarrierBIMSolver(bb_cfie(b))
    pts = evaluate_points(s, b, 8.5)
    geom = _bim_geometry(s, pts)

    @test geom isa NamedTuple
    @test keys(geom) == (:offs, :comp_pts, :G_outer, :R_outer, :Rfs, :Ls)
    @test geom.offs == [1, 65, 81]
    @test length(geom.comp_pts) == 2
    @test length(geom.comp_pts[1]) == 64
    @test length(geom.comp_pts[2]) == 16
    @test size(geom.R_outer) == (64, 64)
    @test length(geom.Rfs) == 1
    @test size(geom.Rfs[1]) == (16, 16)
    @test issymmetric(geom.Rfs[1])
    @test length(geom.Ls) == 1
    @test geom.Ls[1] ≈ 0.9 atol = 1e-2
end

# Matrix part: one assembly shared by the testsets below.
bb_b = bb_billiard()
bb_cs = bb_cfie(bb_b)
bb_s = BarrierBIMSolver(bb_cs)
bb_k = 8.5
bb_pts = evaluate_points(bb_s, bb_b, bb_k)
bb_geom = _bim_geometry(bb_s, bb_pts)
bb_A = construct_matrices(bb_s, bb_pts, bb_k, bb_geom; multithreaded = false)

@testset "construct_matrices(::BarrierBIMSolver)" begin
    outer, bar = 1:64, 65:80
    pb = bb_geom.comp_pts[2]

    @testset "size and type" begin
        @test bb_A isa Matrix{ComplexF64}
        @test size(bb_A) == (80, 80)
        @test size(bb_A, 1) == boundary_matrix_size(bb_s, bb_pts)
        @test all(isfinite, bb_A)
    end

    @testset "outer block is the CFIE matrix of the outer solver" begin
        Aout = construct_matrices(bb_cs, bb_geom.comp_pts[1], bb_k)
        @test bb_A[outer, outer] ≈ Aout rtol = 1e-12
    end

    @testset "barrier block is symmetric" begin
        S = bb_A[bar, bar]
        @test S ≈ transpose(S) rtol = 1e-13
    end

    @testset "cross blocks are the smooth Green's function kernels" begin
        po = bb_geom.comp_pts[1]
        for (i, j) in ((1, 1), (7, 3), (40, 16), (64, 9))
            xi, yi = po.xy[i]
            r = hypot(xi - pb.xy[j][1], yi - pb.xy[j][2])
            @test bb_A[i, 64 + j] ≈ -pb.ws[j] * (im / 2) * hankelh1(0, bb_k * r) rtol = 1e-10
        end
        for (i, j) in ((1, 1), (5, 20), (16, 64), (9, 33))
            xi, yi = pb.xy[i]
            @test bb_A[64 + i, j] ≈ -_composite_cross_kernel_entry(bb_cs, po, xi, yi, bb_k, j) rtol = 1e-12
        end
    end

    @testset "precomputed geometry and threading" begin
        @test construct_matrices(bb_s, bb_pts, bb_k; multithreaded = false) == bb_A
        @test construct_matrices(bb_s, bb_pts, bb_k; multithreaded = true) ≈ bb_A rtol = 1e-12
    end

    @testset "complex wavenumber" begin
        kc = bb_k + 0.05im
        Ac = construct_matrices(bb_s, bb_pts, kc, bb_geom; multithreaded = false)
        @test Ac isa Matrix{ComplexF64}
        @test all(isfinite, Ac)
        @test construct_matrices(bb_s, bb_pts, complex(bb_k), bb_geom; multithreaded = false) ≈ bb_A rtol = 1e-12
        @test norm(Ac - bb_A) > 1e-3
    end
end

@testset "_barrier_slp_block!" begin
    pb = bb_geom.comp_pts[2]
    Rf, L = bb_geom.Rfs[1], bb_geom.Ls[1]
    A = zeros(ComplexF64, 16, 16)
    @test _barrier_slp_block!(A, pb, Rf, L, bb_k; multithreaded = false) === A
    @test A ≈ bb_A[65:80, 65:80] rtol = 1e-13
    @test A ≈ transpose(A) rtol = 1e-13
    B = zeros(ComplexF64, 16, 16)
    _barrier_slp_block!(B, pb, Rf, L, bb_k; multithreaded = true)
    @test B ≈ A rtol = 1e-13

    @testset "diagonal entry" begin
        h = pb.ws[1]
        Md = im / 2 - Base.MathConstants.eulergamma / pi - (log(bb_k^2 / 4) + log(L^2 / 16)) / (2pi)
        @test A[3, 3] ≈ -(Rf[3, 3] * (-1 / (2pi)) + h * Md) rtol = 1e-12
    end

    @testset "off-diagonal entry from the folded kernel" begin
        i, j = 2, 11
        r = hypot(pb.xy[i][1] - pb.xy[j][1], pb.xy[i][2] - pb.xy[j][2])
        m1 = -bb_besselj0_ref(bb_k * r) / (2pi)
        lsum = log(4 * sin((pb.ts[i] - pb.ts[j]) / 2)^2) + log(4 * sin((pb.ts[i] + pb.ts[j]) / 2)^2)
        sij = Rf[i, j] * m1 + pb.ws[1] * ((im / 2) * hankelh1(0, bb_k * r) - m1 * lsum)
        @test A[i, j] ≈ -sij rtol = 1e-10
    end

    @testset "complex k" begin
        Ac = zeros(ComplexF64, 16, 16)
        _barrier_slp_block!(Ac, pb, Rf, L, bb_k + 0.1im; multithreaded = false)
        @test all(isfinite, Ac)
        @test Ac ≈ transpose(Ac) rtol = 1e-13
    end
end

@testset "_barrier_cross_single_entry" begin
    pb = bb_geom.comp_pts[2]
    xi, yi = 0.5, 0.3
    for j in (1, 8, 16)
        r = hypot(xi - pb.xy[j][1], yi - pb.xy[j][2])
        @test _barrier_cross_single_entry(pb, xi, yi, bb_k, j) ≈ pb.ws[j] * (im / 2) * hankelh1(0, bb_k * r) rtol = 1e-12
    end
    @test (@inferred _barrier_cross_single_entry(pb, xi, yi, bb_k, 4)) isa ComplexF64
    kc = bb_k + 0.2im
    @test _barrier_cross_single_entry(pb, xi, yi, kc, 4) isa ComplexF64
    r4 = hypot(xi - pb.xy[4][1], yi - pb.xy[4][2])
    @test _barrier_cross_single_entry(pb, xi, yi, kc, 4) ≈ pb.ws[4] * (im / 2) * hankelh1(0, kc * r4) rtol = 1e-10
end

@testset "_barrier_fredholm_full!" begin
    (; offs, comp_pts, G_outer, R_outer, Rfs, Ls) = bb_geom
    A = zeros(ComplexF64, 80, 80)
    @test _barrier_fredholm_full!(A, bb_s, comp_pts, G_outer, R_outer, Rfs, Ls, offs, bb_k; multithreaded = false) === A
    @test A == bb_A
    @test all(isfinite, A)
end

@testset "solve and solve_vect" begin
    b, s = bb_b, bb_s
    t_level = solve(s, bb_pts, bb_k; use_krylov = false)
    @test t_level ≈ minimum(svdvals(bb_A))

    # Mode-matching even level 6.5733 (scaling 6: tension 1e-4..5e-4 at the levels, 0.068 off a level at k = 4.0).
    pts_lv = evaluate_points(s, b, 6.5733)
    pts_off = evaluate_points(s, b, 4.0)
    t_lv = solve(s, pts_lv, 6.5733; use_krylov = false)
    t_off = solve(s, pts_off, 4.0; use_krylov = false)
    @test t_lv < 2e-3
    @test t_off > 50 * t_lv

    @testset "Krylov agrees with dense SVD" begin
        @test solve(s, pts_off, 4.0) ≈ t_off rtol = 1e-4
    end

    @testset "solve_vect" begin
        t, x = solve_vect(s, pts_lv, 6.5733)
        A = construct_matrices(s, pts_lv, 6.5733)
        @test t ≈ t_lv rtol = 1e-4
        @test x isa Vector{ComplexF64}
        @test length(x) == boundary_matrix_size(s, pts_lv)
        @test norm(x) ≈ 1 rtol = 1e-8
        @test norm(A * x) ≈ t rtol = 1e-4
    end
end

@testset "Beyn Chebyshev entries for BarrierBIMSolver" begin
    s = BarrierBIMSolver(bb_cfie(bb_billiard()))
    cfg = ChebyshevConfig()
    @test tune_cheb_config(s, bb_pts, bb_k, cfg) === cfg
    @test_throws ErrorException _construct_matrices_multi_k_cheb(s, bb_pts, ComplexF64[bb_k + 0im], cfg)
end

# Taylor backend: the matrices expanded about k0 reproduce the direct matrices at nearby complex and real wavenumbers, block by block
# (the direct matrix is the reference; the expansion error is bounded by a Taylor remainder, relative 1e-12 at R = 0.1 and p = 20).
@testset "Taylor backend for BarrierBIMSolver" begin
    s, pts = bb_s, bb_pts
    k0 = bb_k
    p = 20
    outer, bar = 1:64, 65:80
    blocks = (("outer-outer", outer, outer), ("outer-barrier", outer, bar), ("barrier-outer", bar, outer), ("barrier-barrier", bar, bar))

    @testset "_taylor_cache" begin
        cache = QuantumBilliards._taylor_cache(s, pts)
        @test cache.N == 80
        @test cache.g2c == vcat(fill(1, 64), fill(2, 16))
        @test cache.g2l == vcat(1:64, 1:16)
        @test cache.solver === s
    end

    @testset "complex k: all blocks equal the direct matrices" begin
        ks = k0 .+ 0.1 .* cis.(2pi .* (0:3) ./ 4)
        Ts = _construct_matrices_multi_k_taylor(s, pts, k0, ks, p; multithreaded = false)
        @test length(Ts) == 4
        for (q, kq) in enumerate(ks)
            D = construct_matrices(s, pts, kq; multithreaded = false)
            @test Ts[q] isa Matrix{ComplexF64}
            for (name, I, J) in blocks
                @test norm(Ts[q][I, J] - D[I, J]) <= 1e-11 * norm(D[I, J])
            end
        end
    end

    @testset "real k" begin
        ks = [k0 - 0.1, k0, k0 + 0.1]
        Ts = _construct_matrices_multi_k_taylor(s, pts, k0, ks, p; multithreaded = false)
        for (q, kq) in enumerate(ks)
            D = construct_matrices(s, pts, kq; multithreaded = false)
            @test norm(Ts[q] - D) <= 1e-11 * norm(D)
        end
        @test Ts[2] ≈ bb_A rtol = 1e-12                  # offset zero returns the matrix at k0
    end

    @testset "diagonals" begin
        kq = k0 + 0.1im
        T = only(_construct_matrices_multi_k_taylor(s, pts, k0, [kq], p; multithreaded = false))
        D = construct_matrices(s, pts, kq; multithreaded = false)
        @test maximum(abs, diag(T)[65:80] - diag(D)[65:80]) <= 1e-11 * maximum(abs, diag(D)[65:80])
        @test maximum(abs, diag(T)[1:64] - diag(D)[1:64]) <= 1e-11 * maximum(abs, diag(D)[1:64])
    end

    @testset "threaded = serial and the (R, nq) form" begin
        ks = k0 .+ 0.1 .* cis.(2pi .* (0:3) ./ 4)
        Ts = _construct_matrices_multi_k_taylor(s, pts, k0, ks, p; multithreaded = false)
        Tt = _construct_matrices_multi_k_taylor(s, pts, k0, ks, p; multithreaded = true)
        @test all(norm(Tt[q] - Ts[q]) <= 1e-13 * norm(Ts[q]) for q in 1:4)
        Tr = _construct_matrices_multi_k_taylor(s, pts, k0, 0.1, 4, p; multithreaded = false)
        @test all(norm(Tr[q] - Ts[q]) <= 1e-12 * norm(Ts[q]) for q in 1:4)
    end

    @testset "Chebyshev entry still errors" begin
        @test_throws ErrorException _construct_matrices_multi_k_cheb(s, pts, ComplexF64[k0 + 0im], ChebyshevConfig())
    end
end
