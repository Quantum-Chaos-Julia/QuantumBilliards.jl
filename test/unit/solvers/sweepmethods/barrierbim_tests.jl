# Unit tests for
#   src/solvers/sweepmethods/barrierbim.jl   (BarrierBIMSolver constructor, _barrier_node_count, _barrier_component_points,
#                                             evaluate_points, boundary_matrix_size, _barrier_slp_block!, _barrier_cross_single_entry,
#                                             _barrier_fredholm_full!, _bim_geometry, construct_matrices, solve (method keyword), solve_vect,
#                                             k_sweep, _barrier_null_vectors (separated σmin, singular SVD fallback),
#                                             _barrier_scaling_matrix, _barrier_scaling_matrices, _barrier_precondition!, _barrier_unprecondition)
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
#   * the Chebyshev preconditioner P = blockdiag(I, Q_Γ₁, ...): construct_matrices returns Ã = P A P, so the raw blocks (kernels written out) are compared
#     after mapping back by P⁻¹ (`bb_A0 = P⁻¹ Ã P⁻¹`), _bim_geometry carries `Qs`, solve_vect returns P x̃ with ‖Ã P⁻¹ x‖ = tension; Q is symmetric with
#     the orthonormal-DCT eigenstructure sqrt(max(n, 1)); the location of the tension minimum at a level is the same for Ã and A.
# Helper definitions use the prefix `bb_`.

using LinearAlgebra: dot, norm, issymmetric, svdvals, diag, qr, lu, Diagonal, I, eigvals, Symmetric
using Random: MersenneTwister
using BilliardGeometry: RectangleBarrierBilliard, barrier_curves
using SpecialFunctions: hankelh1
using QuantumBilliards: _barrier_node_count, _barrier_component_points, _composite_offsets, _bim_geometry, _barrier_slp_block!,
    _barrier_cross_single_entry, _barrier_fredholm_full!, _composite_cross_kernel_entry, tune_cheb_config,
    _construct_matrices_multi_k_cheb, ChebyshevConfig, _construct_matrices_multi_k_taylor,
    _barrier_scaling_matrix, _barrier_scaling_matrices, _barrier_precondition!, _barrier_unprecondition

bb_billiard() = RectangleBarrierBilliard(0.5625; a = 1.0, b = 0.8)
bb_cfie(b) = CombinedFieldIntegralEquationSolver(6.0, b; min_pts = 64, grading = GlobalCornerGrading(kressq = 2))

# Dense P = blockdiag(I, Q_1, ...) of size n with the barrier blocks trailing.
function bb_P(Qs, n)
    P = Matrix{Float64}(I, n, n)
    o = n - sum(size.(Qs, 1))
    for Q in Qs
        m = size(Q, 1)
        P[o+1:o+m, o+1:o+m] = Q
        o += m
    end
    return P
end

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
    @test keys(geom) == (:offs, :comp_pts, :G_outer, :R_outer, :Rfs, :Ls, :Qs, :orbits)
    @test length(geom.Qs) == 1
    @test geom.Qs[1] == _barrier_scaling_matrix(Float64, 16)
    @test geom.orbits === nothing                                  # no symmetry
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
bb_P80 = bb_P(bb_geom.Qs, 80)
bb_P80inv = inv(bb_P80)
bb_A0 = bb_P80inv * bb_A * bb_P80inv                               # raw (unpreconditioned) Fredholm matrix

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
            @test bb_A0[i, 64 + j] ≈ -pb.ws[j] * (im / 2) * hankelh1(0, bb_k * r) rtol = 1e-9
        end
        for (i, j) in ((1, 1), (5, 20), (16, 64), (9, 33))
            xi, yi = pb.xy[i]
            @test bb_A0[64 + i, j] ≈ -_composite_cross_kernel_entry(bb_cs, po, xi, yi, bb_k, j) rtol = 1e-9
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
    Q = bb_geom.Qs[1]
    @test Q * A * Q ≈ bb_A[65:80, 65:80] rtol = 1e-12               # construct_matrices applies Q on both sides
    @test A ≈ bb_A0[65:80, 65:80] rtol = 1e-9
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
    @test A ≈ bb_A0 rtol = 1e-9                                     # unpreconditioned assembly
    @test _barrier_precondition!(A, bb_geom.Qs) ≈ bb_A rtol = 1e-12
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
        xt = bb_P80inv * x                                          # x = P x̃ with unit right singular vector x̃ of Ã
        @test norm(xt) ≈ 1 rtol = 1e-8
        @test norm(A * xt) ≈ t rtol = 1e-4
        @test x ≈ _barrier_unprecondition(xt, bb_geom.Qs) rtol = 1e-10
    end
end

# solve(...; method) on the shared 80 x 80 fixture. Evidence: :lu returns ‖A x‖ for a unit x, so it is an upper bound of σmin (dense SVD);
# near a level the inverse iteration converges and the two agree; :krylov is the use_krylov = true path.
@testset "solve method keyword" begin
    b, s = bb_b, bb_s
    t_svd = solve(s, bb_pts, bb_k; method = :svd)
    t_lu = solve(s, bb_pts, bb_k; method = :lu)

    @testset ":svd is the default and the dense smallest singular value" begin
        @test t_svd == solve(s, bb_pts, bb_k)
        @test t_svd == solve(s, bb_pts, bb_k; use_krylov = false)
        @test t_svd ≈ minimum(svdvals(bb_A)) rtol = 1e-12
    end

    @testset ":lu is an upper bound of σmin" begin
        @test t_lu isa Float64
        @test t_lu >= t_svd * (1 - 1e-12)
        @test t_lu ≈ first(QuantumBilliards._barrier_null_vectors(bb_A)) rtol = 1e-10
    end

    @testset ":lu agrees with :svd at a level" begin
        k_lv = 6.5733
        pts_lv = evaluate_points(s, b, k_lv)
        tl_svd = solve(s, pts_lv, k_lv; method = :svd)
        tl_lu = solve(s, pts_lv, k_lv; method = :lu)
        @test tl_lu >= tl_svd * (1 - 1e-12)
        @test tl_lu ≈ tl_svd rtol = 1e-6
    end

    @testset ":krylov equals the use_krylov path" begin
        pts_off = evaluate_points(s, b, 4.0)
        @test solve(s, pts_off, 4.0; method = :krylov) ≈ solve(s, pts_off, 4.0; use_krylov = true) rtol = 1e-10
        @test solve(s, pts_off, 4.0; method = :krylov) ≈ solve(s, pts_off, 4.0; method = :svd) rtol = 1e-4
    end

    @testset "explicit method overrides use_krylov" begin
        @test solve(s, bb_pts, bb_k; use_krylov = true, method = :svd) == t_svd
    end

    @testset "invalid method" begin
        @test_throws ArgumentError solve(s, bb_pts, bb_k; method = :qr)
        @test_throws ArgumentError solve(s, bb_pts, bb_k; method = :foo)
    end
end

# k_sweep(::BarrierBIMSolver): one discretization at maximum(ks) (= bb_k, so the points equal bb_pts), then solve per k.
@testset "k_sweep(::BarrierBIMSolver)" begin
    ks = [bb_k - 0.1, bb_k - 0.05, bb_k]
    res = k_sweep(bb_s, bb_b, ks)
    @test length(res) == length(ks)
    @test eltype(res) == Float64
    @test all(isfinite, res)
    ref_lu = [solve(bb_s, bb_pts, k; method = :lu) for k in ks]
    @test res ≈ ref_lu rtol = 1e-12
    @test res[end] ≈ solve(bb_s, bb_pts, bb_k; method = :lu) rtol = 1e-12

    res_svd = k_sweep(bb_s, bb_b, ks; method = :svd, multithreaded = false)
    ref_svd = [solve(bb_s, bb_pts, k; method = :svd) for k in ks]
    @test res_svd ≈ ref_svd rtol = 1e-12
    @test all(res .>= res_svd .* (1 - 1e-12))                     # LU tension bounds σmin from above

    @test k_sweep(bb_s, bb_b, reverse(ks)) ≈ reverse(res) rtol = 1e-12   # discretization depends on maximum(ks) only
    @test_throws ArgumentError k_sweep(bb_s, bb_b, ks; method = :foo)
end

# _barrier_null_vectors on hand-built matrices. Evidence (analytic): for A = Q diag(σ) W' with a well separated σmin = 0.1 (others in [1, 3])
# the inverse iteration on (AᴴA)⁻¹ converges with ratio (σmin/σ₂)² = 1e-2 per step, so x → W[:, end], y → Q[:, end] and ‖A x‖ → σmin.
# A zero column makes the LU factorization exactly singular (info != 0), which takes the dense SVD fallback: tension 0, right vector e_j.
@testset "_barrier_null_vectors: separated σmin and singular fallback" begin
    nv = QuantumBilliards._barrier_null_vectors
    rng = MersenneTwister(7)
    N = 20
    Q = Matrix(qr(randn(rng, ComplexF64, N, N)).Q)
    W = Matrix(qr(randn(rng, ComplexF64, N, N)).Q)
    σ = collect(range(3.0, 1.0; length = N)); σ[end] = 0.1
    A = Q * Diagonal(complex.(σ)) * W'

    @testset "well separated smallest singular value" begin
        ten, x, y = nv(A)
        @test norm(x) ≈ 1 rtol = 1e-12
        @test norm(y) ≈ 1 rtol = 1e-12
        @test ten ≈ norm(A * x) rtol = 1e-12
        @test ten >= 0.1 * (1 - 1e-12)
        @test ten ≈ 0.1 rtol = 1e-6
        @test abs(dot(W[:, end], x)) ≈ 1 atol = 1e-6
        @test abs(dot(Q[:, end], y)) ≈ 1 atol = 1e-6
    end

    @testset "exactly singular LU takes the SVD fallback" begin
        As = copy(A)
        j = 5
        As[:, j] .= 0
        @test lu(As; check = false).info != 0
        ten, x, y = nv(As)
        @test ten < 1e-12
        @test all(isfinite, x) && all(isfinite, y)
        @test norm(x) ≈ 1 rtol = 1e-12
        @test norm(y) ≈ 1 rtol = 1e-12
        @test abs(x[j]) ≈ 1 atol = 1e-10                              # null direction of a zero column is e_j
        @test norm(As * x) < 1e-12
        @test norm(adjoint(As) * y) < 1e-12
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

# Symmetry reduction of BarrierBIMSolver (outer CFIE solver with one reflection, character +1 or -1).
# Same billiard, scaling factor 6, k = 8.5; the barrier lies on the reflection axis x = 0.
# Evidence (analytic / identity):
#   * the constructor accepts exactly one reflection with character +-1;
#   * barriers are active only in the even sector; the odd sector holds the outer boundary only (field vanishes on the axis);
#   * orbit map: outer boundary folded by the reflection (orbit size 2), every barrier node a fixed point with phase one;
#   * the reduced matrix is the fold of the full matrix, A_red[a, c] = sum_{j in orbit c} phase_j A_full[fund_a, j] (rows of the full
#     system restricted to the fundamental nodes), checked block by block against the unreduced solver on the same points;
#   * the odd-sector matrix is the reduced CFIE matrix of the outer solver, the even-sector outer-outer and barrier-barrier blocks
#     are the reduced CFIE matrix and the full barrier block.
# No eigen-solves.
using QuantumBilliards: _barrier_active, _barrier_symmetry_orbits, _boundary_orbits, orbit_size, fundamental_size,
    _cfie_fredholm_reduced!

bb_cfie_sym(b, chars) = CombinedFieldIntegralEquationSolver(6.0, b; min_pts = 64, grading = GlobalCornerGrading(kressq = 2), sym_characters = chars)
bb_se = BarrierBIMSolver(bb_cfie_sym(bb_b, (1,)))
bb_so = BarrierBIMSolver(bb_cfie_sym(bb_b, (-1,)))
bb_pe = evaluate_points(bb_se, bb_b, bb_k)
bb_po = evaluate_points(bb_so, bb_b, bb_k)
bb_ge = _bim_geometry(bb_se, bb_pe)
bb_go = _bim_geometry(bb_so, bb_po)
bb_Ae = construct_matrices(bb_se, bb_pe, bb_k, bb_ge; multithreaded = false)
bb_Ao = construct_matrices(bb_so, bb_po, bb_k, bb_go; multithreaded = false)
bb_P48 = bb_P(bb_ge.Qs, 48)
bb_P48inv = inv(bb_P48)
bb_Ae0 = bb_P48inv * bb_Ae * bb_P48inv                             # raw reduced even matrix

# fold of a full matrix onto the reduced unknowns of an orbit map: rows = fundamental nodes, columns summed over orbit images with phases
function bb_fold(Afull, orbits)
    mo = fundamental_size(orbits)
    out = zeros(ComplexF64, mo, mo)
    for a in 1:mo, j in eachindex(orbits.orbit_of)
        out[a, orbits.orbit_of[j]] += orbits.phase[j] * Afull[orbits.fundamental_indices[a], j]
    end
    return out
end

@testset "BarrierBIMSolver constructor with symmetry" begin
    @testset "single reflection with character +1 and -1" begin
        @test bb_se isa BarrierBIMSolver{Float64}
        @test bb_se.symmetry !== nothing
        @test bb_se.sym_characters == (1,)
        @test bb_so.symmetry !== nothing
        @test bb_so.sym_characters == (-1,)
        @test bb_se.outer_solver.sym_characters == (1,)
        @test bb_se.barrier_pts_scaling_factor == 6.0
    end

    @testset "other symmetries and characters throw" begin
        b = bb_billiard()
        rect = RectangleBilliard(1.0, 0.6)
        two = CombinedFieldIntegralEquationSolver(6.0, rect; sym_characters = (1, 1))           # two reflections
        @test length(two.sym_characters) == 2
        @test_throws ArgumentError BarrierBIMSolver(two)
        diag = CombinedFieldIntegralEquationSolver(6.0, rect; symmetry = rect.symmetries[2], sym_characters = (1,))   # XYAxisReflection
        @test_throws ArgumentError BarrierBIMSolver(diag)
        rot = CombinedFieldIntegralEquationSolver(6.0, b; symmetry = NFoldRotation(2, 1), sym_characters = (1,))
        @test_throws ArgumentError BarrierBIMSolver(rot)
        @test_throws ArgumentError bb_cfie_sym(b, (0,))                                          # characters other than +-1 do not reach the barrier solver
        @test_throws ArgumentError bb_cfie_sym(b, (2,))
    end
end

@testset "_barrier_active" begin
    @test _barrier_active(bb_s)
    @test _barrier_active(bb_se)
    @test !_barrier_active(bb_so)
end

@testset "evaluate_points with symmetry" begin
    @testset "even sector keeps the barrier" begin
        @test length(bb_pe) == 80
        @test _composite_offsets(bb_pe, 2) == [1, 65, 81]
        @test bb_pe.xy == bb_pts.xy                                    # same merged discretization as the unreduced solver
    end

    @testset "odd sector is the outer boundary only" begin
        @test length(bb_po) == 64
        @test maximum(bb_po.w_dm) == 1
        @test bb_po.xy == bb_pts.xy[1:64]
    end
end

@testset "_barrier_symmetry_orbits" begin
    @testset "even sector" begin
        o = _barrier_symmetry_orbits(Float64, bb_se, bb_pe)
        @test o.full_size == 80
        @test fundamental_size(o) == 48                                # 32 outer orbits + 16 barrier nodes
        @test orbit_size(o) == 2
        @test all(abs.(o.phase) .≈ 1)
        @test all(o.phase .== 1)                                       # character +1
        outer_only = QuantumBilliards._fold_boundary(Float64, bb_b, 64, bb_se.symmetry, bb_se.sym_characters)
        @test o.orbit_of[1:64] == outer_only.orbit_of                  # outer part is the folded outer boundary
        @test o.fundamental_indices[1:32] == outer_only.fundamental_indices
        @test o.phase[1:64] == outer_only.phase
        bar = 65:80
        @test o.orbit_of[bar] == 33:48                                 # every barrier node is its own orbit
        @test o.fundamental_indices[33:48] == collect(bar)
        @test all(o.phase[bar] .== 1)
        @test o.fund_to_full[1, 33:48] == collect(bar)                 # repeated for all group elements
        @test o.fund_to_full[2, 33:48] == collect(bar)
        @test all(o.fund_to_scale[:, 33:48] .== 1)
        @test count(==(2), [count(==(c), o.orbit_of) for c in 1:48]) == 32
        @test all(count(==(c), o.orbit_of) == 1 for c in 33:48)
    end

    @testset "odd sector" begin
        o = _barrier_symmetry_orbits(Float64, bb_so, bb_po)
        @test o.full_size == 64
        @test fundamental_size(o) == 32
        @test all(abs.(o.phase) .≈ 1)
        @test count(==(-1), o.phase) == 32                             # mirror image of every orbit carries the character
        @test count(==(1), o.phase) == 32
    end

    @testset "requires a symmetry" begin
        @test_throws ArgumentError _barrier_symmetry_orbits(Float64, bb_s, bb_pts)
    end

    @testset "_boundary_orbits agrees" begin
        oe = _boundary_orbits(bb_se, bb_pe, bb_b)
        o = _barrier_symmetry_orbits(Float64, bb_se, bb_pe)
        @test oe.orbit_of == o.orbit_of
        @test oe.fundamental_indices == o.fundamental_indices
        @test oe.phase == o.phase
    end
end

@testset "boundary_matrix_size with symmetry" begin
    @test boundary_matrix_size(bb_s, bb_pts) == 80
    @test boundary_matrix_size(bb_se, bb_pe) == 48                     # 32 outer orbits + 16 barrier nodes
    @test boundary_matrix_size(bb_so, bb_po) == 32                     # 32 outer orbits
end

@testset "_bim_geometry with symmetry" begin
    @test keys(bb_ge) == (:offs, :comp_pts, :G_outer, :R_outer, :Rfs, :Ls, :Qs, :orbits)
    @test length(bb_ge.Qs) == 1 && isempty(bb_go.Qs)
    @test bb_ge.Qs[1] == bb_geom.Qs[1]
    @test bb_geom.orbits === nothing
    @test bb_ge.orbits !== nothing
    @test fundamental_size(bb_ge.orbits) == 32                         # outer-only orbit map
    @test bb_ge.orbits.full_size == 64
    @test bb_ge.offs == [1, 65, 81]
    @test length(bb_ge.Rfs) == 1
    @test bb_go.orbits.full_size == 64
    @test bb_go.offs == [1, 65]
    @test isempty(bb_go.Rfs)
    @test isempty(bb_go.Ls)
end

@testset "reduced construct_matrices" begin
    outer_pts = bb_ge.comp_pts[1]

    @testset "size and type" begin
        @test bb_Ae isa Matrix{ComplexF64}
        @test size(bb_Ae) == (48, 48)
        @test all(isfinite, bb_Ae)
        @test bb_Ao isa Matrix{ComplexF64}
        @test size(bb_Ao) == (32, 32)
        @test all(isfinite, bb_Ao)
    end

    @testset "odd sector is the reduced CFIE matrix of the outer solver" begin
        @test bb_Ao ≈ construct_matrices(bb_so.outer_solver, outer_pts, bb_k) rtol = 1e-12
    end

    @testset "even sector blocks" begin
        outer, bar = 1:32, 33:48
        @test bb_Ae[outer, outer] ≈ construct_matrices(bb_se.outer_solver, outer_pts, bb_k) rtol = 1e-12
        @test bb_Ae[bar, bar] ≈ bb_A[65:80, 65:80] rtol = 1e-12         # barrier-barrier block is the full one
        pb = bb_ge.comp_pts[2]
        fund = _barrier_symmetry_orbits(Float64, bb_se, bb_pe).fundamental_indices
        for (a, j) in ((1, 1), (7, 3), (20, 16), (32, 9))               # barrier sources enter once
            xi, yi = outer_pts.xy[fund[a]]
            @test bb_Ae0[a, 32 + j] ≈ -_barrier_cross_single_entry(pb, xi, yi, bb_k, j) rtol = 1e-9
        end
    end

    @testset "barrier target rows sum the outer kernel over the orbit images" begin
        po = bb_ge.comp_pts[1]
        o = _barrier_symmetry_orbits(Float64, bb_se, bb_pe)
        for (i, c) in ((1, 1), (5, 20), (16, 32), (9, 3))
            xi, yi = bb_ge.comp_pts[2].xy[i]
            imgs = findall(==(c), o.orbit_of[1:64])
            @test length(imgs) == 2
            expected = -sum(_composite_cross_kernel_entry(bb_se.outer_solver, po, xi, yi, bb_k, j) for j in imgs)
            @test bb_Ae0[32 + i, c] ≈ expected rtol = 1e-9
            # the two images are mirror nodes of the same x = 0 target: the kernels coincide, so the row entry is twice the single kernel
            @test bb_Ae0[32 + i, c] ≈ 2 * (-_composite_cross_kernel_entry(bb_se.outer_solver, po, xi, yi, bb_k, imgs[1])) rtol = 1e-9
        end
    end

    @testset "reduced matrix is the fold of the full matrix" begin
        @test bb_pe.xy == bb_pts.xy
        oe = _barrier_symmetry_orbits(Float64, bb_se, bb_pe)
        Fe = bb_fold(bb_A, oe)
        @test norm(bb_Ae - Fe) <= 1e-10 * norm(Fe)
        oo = _barrier_symmetry_orbits(Float64, bb_so, bb_po)
        Fo = bb_fold(bb_A[1:64, 1:64], oo)
        @test norm(bb_Ao - Fo) <= 1e-10 * norm(Fo)
    end

    @testset "geometry reuse and threading" begin
        @test construct_matrices(bb_se, bb_pe, bb_k; multithreaded = false) == bb_Ae
        @test construct_matrices(bb_se, bb_pe, bb_k; multithreaded = true) ≈ bb_Ae rtol = 1e-12
        @test construct_matrices(bb_so, bb_po, bb_k; multithreaded = false) == bb_Ao
        @test construct_matrices(bb_so, bb_po, bb_k; multithreaded = true) ≈ bb_Ao rtol = 1e-12
    end

    @testset "complex wavenumber" begin
        kc = bb_k + 0.05im
        Ac = construct_matrices(bb_se, bb_pe, kc, bb_ge; multithreaded = false)
        @test size(Ac) == (48, 48)
        @test all(isfinite, Ac)
        @test construct_matrices(bb_se, bb_pe, complex(bb_k), bb_ge; multithreaded = false) ≈ bb_Ae rtol = 1e-12
        @test norm(Ac - bb_Ae) > 1e-3
        Aoc = construct_matrices(bb_so, bb_po, kc, bb_go; multithreaded = false)
        @test size(Aoc) == (32, 32)
        @test all(isfinite, Aoc)
    end
end

@testset "_barrier_fredholm_reduced!" begin
    (; offs, comp_pts, G_outer, R_outer, Rfs, Ls, orbits) = bb_ge
    A = fill(NaN + 0im, 48, 48)
    @test QuantumBilliards._barrier_fredholm_reduced!(A, bb_se, comp_pts, G_outer, R_outer, Rfs, Ls, offs, orbits, bb_k; multithreaded = false) === A
    @test A ≈ bb_Ae0 rtol = 1e-9                                       # overwrites the whole buffer with the raw matrix
    @test _barrier_precondition!(A, bb_ge.Qs) ≈ bb_Ae rtol = 1e-12
    @test all(isfinite, A)
end

# Taylor backend with symmetry (_construct_matrices_multi_k_taylor_reduced): the matrices expanded about k0 equal the direct reduced
# matrices at nearby complex and real wavenumbers (relative 1e-11 at R = 0.1 and p = 20, as for the full-frame test above).
@testset "Taylor backend for BarrierBIMSolver with symmetry" begin
    k0 = bb_k
    p = 20
    ks = k0 .+ 0.1 .* cis.(2pi .* (0:3) ./ 4)

    @testset "even sector, complex k" begin
        Ts = _construct_matrices_multi_k_taylor(bb_se, bb_pe, k0, ks, p; multithreaded = false)
        @test length(Ts) == 4
        for (q, kq) in enumerate(ks)
            D = construct_matrices(bb_se, bb_pe, kq; multithreaded = false)
            @test size(Ts[q]) == (48, 48)
            @test norm(Ts[q] - D) <= 1e-11 * norm(D)
            @test norm(Ts[q][33:48, 33:48] - D[33:48, 33:48]) <= 1e-11 * norm(D[33:48, 33:48])
            @test norm(Ts[q][33:48, 1:32] - D[33:48, 1:32]) <= 1e-11 * norm(D[33:48, 1:32])
        end
    end

    @testset "odd sector, complex k" begin
        Ts = _construct_matrices_multi_k_taylor(bb_so, bb_po, k0, ks, p; multithreaded = false)
        for (q, kq) in enumerate(ks)
            D = construct_matrices(bb_so, bb_po, kq; multithreaded = false)
            @test size(Ts[q]) == (32, 32)
            @test norm(Ts[q] - D) <= 1e-11 * norm(D)
        end
    end

    @testset "real k and threading" begin
        kr = [k0 - 0.1, k0, k0 + 0.1]
        Ts = _construct_matrices_multi_k_taylor(bb_se, bb_pe, k0, kr, p; multithreaded = false)
        for (q, kq) in enumerate(kr)
            D = construct_matrices(bb_se, bb_pe, kq; multithreaded = false)
            @test norm(Ts[q] - D) <= 1e-11 * norm(D)
        end
        @test Ts[2] ≈ bb_Ae rtol = 1e-12
        Tt = _construct_matrices_multi_k_taylor(bb_se, bb_pe, k0, ks, p; multithreaded = true)
        Tserial = _construct_matrices_multi_k_taylor(bb_se, bb_pe, k0, ks, p; multithreaded = false)
        @test all(norm(Tt[q] - Tserial[q]) <= 1e-13 * norm(Tserial[q]) for q in 1:4)
    end
end

@testset "solve on the reduced matrix" begin
    @test solve(bb_se, bb_pe, bb_k; use_krylov = false) ≈ minimum(svdvals(bb_Ae))
    @test solve(bb_so, bb_po, bb_k; use_krylov = false) ≈ minimum(svdvals(bb_Ao))
    t, x = solve_vect(bb_se, bb_pe, bb_k)
    @test length(x) == 48
    @test norm(bb_Ae * (bb_P48inv * x)) ≈ t rtol = 1e-4             # x = P x̃
end

# Barrier junction grading of the outer boundary. The full-frame outer loop of RectangleBarrierBilliard(1.0, 0.8; h = 0.9) is
# 8 line segments; curve 1 starts at the attachment point (0, -0.8), whose reflection image is itself, so the junction parameters
# reduce to sigma = 0.
using QuantumBilliards: _barrier_junction_parameters, _barrier_outer_points, _cfie_evaluate_points
using StaticArrays: SVector
import BilliardGeometry
bb_outer_loop(b) = first(BilliardGeometry._reconstruct_curves(BilliardGeometry.outer_boundary_components(b).curves[1], b.symmetries))
bb_min_dist(pts, p) = minimum(norm(q - p) for q in pts.xy)

@testset "_barrier_junction_parameters" begin
    b = bb_billiard()
    outer = bb_outer_loop(b)
    σs = _barrier_junction_parameters(Float64, b, outer)
    @test σs isa Vector{Float64}
    @test !isempty(σs)
    @test unique(σs) == [0.0]
    @test norm(BilliardGeometry.curve(outer[1], 0.0) - [0.0, -0.8]) < 1e-12           # sigma = 0 is the attachment point
    @test _barrier_junction_parameters(Float32, b, outer) isa Vector{Float32}
    @test isempty(_barrier_junction_parameters(Float64, RectangleBilliard(1.0, 0.8), full_boundary(RectangleBilliard(1.0, 0.8))))
    # the attachment (0, -0.8) is not a curve start of the unit circle boundary
    @test_throws ArgumentError _barrier_junction_parameters(Float64, b, full_boundary(CircleBilliard(1.0)))
end

@testset "evaluate_points(::BarrierBIMSolver): outer grading at the barrier attachment" begin
    b = bb_billiard()
    k = 7.0
    attach = SVector(0.0, -0.8)
    cs = CombinedFieldIntegralEquationSolver(8.0, b; min_pts = 64, grading = GlobalCornerGrading(kressq = 2))
    s = BarrierBIMSolver(cs)
    outer = bb_outer_loop(b)
    pts = evaluate_points(s, b, k)
    offs = _composite_offsets(pts, 2)
    out = 1:offs[2]-1
    plain = _cfie_evaluate_points(cs, cs.grading, outer, k)

    @testset "outer node count unchanged, nodes clustered at the attachment" begin
        @test length(out) == length(plain.xy)
        @test _barrier_outer_points(cs, cs.grading, b, outer, k).xy == pts.xy[out]
        d_new = minimum(norm(pts.xy[i] - attach) for i in out)
        @test 10 * d_new < bb_min_dist(plain, attach)
        @test sum(pts.ds[out]) ≈ 7.2 atol = 1e-2
    end

    @testset "other gradings ignore the junctions" begin
        smooth = CombinedFieldIntegralEquationSolver(8.0, b; min_pts = 64)
        @test _barrier_outer_points(smooth, smooth.grading, b, outer, k).xy == _cfie_evaluate_points(smooth, smooth.grading, outer, k).xy
    end

    @testset "reduced point sets fold consistently" begin
        for chars in ((1,), (-1,))
            sr = BarrierBIMSolver(CombinedFieldIntegralEquationSolver(8.0, b; min_pts = 64, grading = GlobalCornerGrading(kressq = 2), sym_characters = chars))
            pr = evaluate_points(sr, b, k)
            nr = boundary_matrix_size(sr, pr)
            @test 0 < nr < length(pr.xy)
            orbits = _barrier_symmetry_orbits(Float64, sr, pr)
            @test fundamental_size(orbits) == nr
            ng = orbit_size(orbits)
            reflect(x) = SVector(-x[1], x[2])
            @test all(1:fundamental_size(orbits)) do a
                x = pr.xy[orbits.fundamental_indices[a]]
                images = [pr.xy[orbits.fund_to_full[g, a]] for g in 1:ng]
                all(f -> any(q -> norm(q - f(x)) < 1e-10, images), (identity, reflect))
            end
            ro = _composite_offsets(pr, Int(maximum(pr.w_dm)))
            @test minimum(norm(pr.xy[i] - attach) for i in 1:ro[2]-1) < bb_min_dist(plain, attach) / 10
        end
    end
end

# Chebyshev preconditioner (src/solvers/sweepmethods/barrierbim.jl). Evidence (analytic): Q = Cᵀ diag(w) C with C the orthonormal DCT-II
# C[n+1, j] = sqrt((2 - δ_{n0}) / N) cos(n (j - 1/2) π / N) and w_n = sqrt(max(n, 1)), so Q is symmetric positive definite and Q Cᵀ e_n = w_n Cᵀ e_n.
# P = blockdiag(I, Q_Γ₁, ...) is applied from both sides by _barrier_precondition! and from the left by _barrier_unprecondition.
bb_dct(N) = [(n == 0 ? sqrt(1 / N) : sqrt(2 / N)) * cos(n * (j - 1 / 2) * pi / N) for n in 0:N-1, j in 1:N]

@testset "_barrier_scaling_matrix" begin
    @testset "symmetric positive definite with eigenvalues sqrt(max(n, 1))" begin
        for N in (2, 5, 16, 33)
            Q = _barrier_scaling_matrix(Float64, N)
            @test size(Q) == (N, N)
            @test issymmetric(Q)
            @test eigvals(Symmetric(Q)) ≈ sort(sqrt.(max.(0:N-1, 1))) rtol = 1e-12
        end
    end

    @testset "eigenvectors are the DCT-II modes" begin
        N = 16
        Q = _barrier_scaling_matrix(Float64, N)
        C = bb_dct(N)
        @test C * transpose(C) ≈ Matrix{Float64}(I, N, N) atol = 1e-13        # orthonormal
        @test transpose(C) * Diagonal(sqrt.(max.(0:N-1, 1))) * C ≈ Q rtol = 1e-12
        for n in 0:N-1
            v = C[n+1, :]
            @test Q * v ≈ sqrt(max(n, 1)) .* v atol = 1e-12
        end
    end

    @testset "N = 1 and element types" begin
        @test _barrier_scaling_matrix(Float64, 1) ≈ ones(1, 1)
        @test _barrier_scaling_matrix(Float32, 8) isa Matrix{Float32}
        @test _barrier_scaling_matrix(Float32, 8) ≈ _barrier_scaling_matrix(Float64, 8) rtol = 1e-5
    end

    @testset "type stability" begin
        @inferred _barrier_scaling_matrix(Float64, 16)
        @inferred _barrier_scaling_matrix(Float32, 16)
    end
end

@testset "_barrier_scaling_matrices" begin
    Qs = _barrier_scaling_matrices(Float64, bb_pts)
    @test Qs isa Vector{Matrix{Float64}}
    @test length(Qs) == 1                                              # one barrier
    @test Qs[1] == _barrier_scaling_matrix(Float64, 16)
    @test Qs[1] == bb_geom.Qs[1]
    @test _barrier_scaling_matrices(Float64, bb_pe)[1] == Qs[1]        # symmetry does not change the barrier grid
    @test isempty(_barrier_scaling_matrices(Float64, bb_po))           # odd sector: outer boundary only
    @test (@inferred _barrier_scaling_matrices(Float64, bb_pts)) isa Vector{Matrix{Float64}}
    big = evaluate_points(bb_s, bb_b, 100.0)
    @test size.(_barrier_scaling_matrices(Float64, big), 1) == [135]   # node count follows the barrier grid
end

@testset "_barrier_precondition! and _barrier_unprecondition" begin
    Qs = bb_geom.Qs
    rng = MersenneTwister(7)

    @testset "A ← P A P, full layout" begin
        A = randn(rng, ComplexF64, 80, 80)
        P = bb_P(Qs, 80)
        B = copy(A)
        @test _barrier_precondition!(B, Qs) === B
        @test B ≈ P * A * P rtol = 1e-12
        @test B[1:64, 1:64] == A[1:64, 1:64]                           # outer block untouched
    end

    @testset "reduced layout: barrier unknowns are trailing" begin
        A = randn(rng, ComplexF64, 48, 48)
        B = _barrier_precondition!(copy(A), Qs)
        @test B ≈ bb_P(Qs, 48) * A * bb_P(Qs, 48) rtol = 1e-12
        @test B[1:32, 1:32] == A[1:32, 1:32]
    end

    @testset "no barriers is the identity" begin
        A = randn(rng, ComplexF64, 10, 10)
        @test _barrier_precondition!(copy(A), Matrix{Float64}[]) == A
        x = randn(rng, ComplexF64, 10)
        @test _barrier_unprecondition(x, Matrix{Float64}[]) == x
    end

    @testset "vector and matrix inputs" begin
        P = bb_P(Qs, 80)
        x = randn(rng, ComplexF64, 80)
        X = randn(rng, ComplexF64, 80, 3)
        @test _barrier_unprecondition(x, Qs) ≈ P * x rtol = 1e-12
        @test _barrier_unprecondition(X, Qs) ≈ P * X rtol = 1e-12
        @test _barrier_unprecondition(x, Qs) isa Vector{ComplexF64}
        @test _barrier_unprecondition(X, Qs) isa Matrix{ComplexF64}
        xr = randn(rng, 80)
        @test _barrier_unprecondition(xr, Qs) ≈ P * xr rtol = 1e-12
        x0 = copy(x)
        _barrier_unprecondition(x, Qs)
        @test x == x0                                                  # input not modified
        @test (@inferred _barrier_unprecondition(x, Qs)) isa Vector{ComplexF64}
    end

    @testset "P is symmetric and consistent with the congruence" begin
        x = randn(rng, ComplexF64, 80)
        y = randn(rng, ComplexF64, 80)
        @test transpose(y) * _barrier_unprecondition(x, Qs) ≈ transpose(_barrier_unprecondition(y, Qs)) * x rtol = 1e-12
        A = randn(rng, ComplexF64, 80, 80)
        Ã = _barrier_precondition!(copy(A), Qs)
        # Ã x̃ = P A P x̃ = P (A x) with x = P x̃
        @test Ã * x ≈ _barrier_unprecondition(A * _barrier_unprecondition(x, Qs), Qs) rtol = 1e-11
        # null vector of Ã maps to a null vector of A: x̃ = P⁻¹ x
        P = bb_P(Qs, 80)
        @test Ã * (P \ x) ≈ P * (A * x) rtol = 1e-10
    end
end

# Invariance of the tension minimum: Ã = P A P with P independent of k and invertible is singular exactly where A is, so the location of the
# minimum of σmin over k at a level is the same for the preconditioned and the raw matrix (the minimum value changes). One 80 x 80 SVD per
# evaluation, golden-section search on a fixed discretization around the mode-matching level k ≈ 6.5733 of the shared billiard.
function bb_golden_min(f, a, b; tol = 1e-10)
    φ = (sqrt(5) - 1) / 2
    c, d = b - φ * (b - a), a + φ * (b - a)
    fc, fd = f(c), f(d)
    while b - a > tol
        if fc < fd
            b, d, fd = d, c, fc
            c = b - φ * (b - a); fc = f(c)
        else
            a, c, fc = c, d, fd
            d = a + φ * (b - a); fd = f(d)
        end
    end
    return (a + b) / 2
end

@testset "tension minimum location is invariant under the preconditioner" begin
    s = bb_s
    k0 = 6.5733
    pts = evaluate_points(s, bb_b, k0)
    geom = _bim_geometry(s, pts)
    P = bb_P(geom.Qs, length(pts.xy))
    Pinv = inv(P)
    σ_pre(k) = minimum(svdvals(construct_matrices(s, pts, k, geom; multithreaded = false)))
    σ_raw(k) = minimum(svdvals(Pinv * construct_matrices(s, pts, k, geom; multithreaded = false) * Pinv))
    kmin_pre = bb_golden_min(σ_pre, k0 - 0.01, k0 + 0.01)
    kmin_raw = bb_golden_min(σ_raw, k0 - 0.01, k0 + 0.01)
    @test abs(kmin_pre - k0) < 5e-3                                    # the window contains the level
    @test abs(kmin_pre - kmin_raw) < 1e-6
    @test σ_pre(kmin_pre) < 2e-3
    @test σ_raw(kmin_raw) < 2e-3
end
