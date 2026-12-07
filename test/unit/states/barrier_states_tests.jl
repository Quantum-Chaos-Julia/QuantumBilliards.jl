# Unit tests for the barrier-state part of
#   src/states/wavefunctions.jl     (ϕ_barrier, _density_kernel(::BarrierBIMSolver, ...), solver-free wavefunction of a barrier state)
#   src/states/boundaryfunctions.jl (_rellich fallbacks for AbsBIMSolver / Nothing, _outer_perimeter with barriers, boundary_function(state, billiard))
#   src/states/boundarystates.jl    (_normalize_u! kernel-aware method and the 3-argument delegation)
# References
#   * ϕ_barrier: written out with direct Hankel functions on the 80 nodes of evaluate_points(BarrierBIMSolver, RectangleBarrierBilliard(1.0, 0.8; h = 0.9), 5.0);
#     the outer part equals ϕ_cfie, the barrier part is -Σ h (i/2) H0(kr) φ, the barrier-only density is linear in φ;
#   * _rellich / _normalize_u! fallbacks: identity with the old 3-argument formula on a small circle (CFIE and DLP) example;
#   * the u-path wavefunction of a barrier state equals ¼ Σ Y0(kr) ds u at a grid point; boundary_function uses the outer nodes only and L = 7.2.
# One 80 x 80 solve_state at k = 5 (off a level) provides the state; no eigen-search. Helper definitions use the prefix `bw_`.

using LinearAlgebra: norm
using Random: MersenneTwister
using SpecialFunctions: hankelh1, bessely0
using BilliardGeometry: RectangleBarrierBilliard
using QuantumBilliards: ϕ_barrier, ϕ_cfie, _rellich, _normalize_u!, _outer_perimeter, solve_state

bw_billiard() = RectangleBarrierBilliard(0.5625; a = 1.0, b = 0.8)
bw_solver(b) = BarrierBIMSolver(CombinedFieldIntegralEquationSolver(6.0, b; min_pts = 64, grading = GlobalCornerGrading(kressq = 2)))

@testset "ϕ_barrier" begin
    b = bw_billiard(); s = bw_solver(b); k = 5.0
    pts = evaluate_points(s, b, k)
    N = length(pts.xy); No = 64
    rng = MersenneTwister(3)
    μ = randn(rng, ComplexF64, N)
    x, y = 0.5, 0.3
    zo = [μ[1:No]; zeros(ComplexF64, N - No)]
    zb = [zeros(ComplexF64, No); μ[No+1:N]]

    @testset "outer part equals ϕ_cfie" begin
        @test ϕ_barrier(x, y, k, pts, zo, nothing, Val(:direct)) ≈ ϕ_cfie(x, y, k, pts, zo, nothing, Val(:direct)) rtol = 1e-12
    end

    @testset "barrier part is the single layer written out" begin
        ref = -sum(pts.ws[j] * μ[j] * (im / 2) * hankelh1(0, k * hypot(x - pts.xy[j][1], y - pts.xy[j][2])) for j in No+1:N)
        @test ϕ_barrier(x, y, k, pts, zb, nothing, Val(:direct)) ≈ ref rtol = 1e-12
    end

    @testset "linearity and type" begin
        full = ϕ_barrier(x, y, k, pts, μ, nothing, Val(:direct))
        @test full ≈ ϕ_barrier(x, y, k, pts, zo, nothing, Val(:direct)) + ϕ_barrier(x, y, k, pts, zb, nothing, Val(:direct)) rtol = 1e-12
        @test full isa ComplexF64
        @test ϕ_barrier(x, y, k, pts, 2im .* μ, nothing, Val(:direct)) ≈ 2im * full rtol = 1e-12
    end

    @testset "node coinciding with the evaluation point is skipped" begin
        p = pts.xy[70]
        @test isfinite(ϕ_barrier(p[1], p[2], k, pts, μ, nothing, Val(:direct)))
    end
end

@testset "_rellich and _normalize_u! fallbacks without barriers" begin
    circ = CircleBilliard(1.0)
    k = 6.0
    for solver in (CombinedFieldIntegralEquationSolver(6.0, circ; grading = SmoothPeriodicGrading()),
                   DoubleLayerPotentialSolver(6.0, circ))
        pts = evaluate_points(solver, circ, k)
        u = randn(MersenneTwister(4), ComplexF64, length(pts.xy))
        @test _rellich(solver, pts, u, k) == _rellich(pts, u, k)
        @test _rellich(nothing, pts, u, k) == _rellich(pts, u, k)
        @test _rellich(pts, u, k) ≈ sum(abs2, u .* sqrt.(pts.ds)) / (2 * k^2) rtol = 1e-12   # unit circle: x·n = 1

        u1 = copy(u); u2 = copy(u); u3 = copy(u)
        n1 = _normalize_u!(pts, u1, k)
        n2 = _normalize_u!(nothing, pts, u2, k)
        n3 = _normalize_u!(solver, pts, u3, k)
        @test n1 == n2 == n3
        @test u1 == u2 == u3
        @test _rellich(pts, u1, k) ≈ 1 atol = 1e-12
        @test n1 ≈ _rellich(pts, u, k) rtol = 1e-12
    end
    @test _outer_perimeter(circ, Float64) ≈ 2pi
end

@testset "barrier state: wavefunction and boundary_function" begin
    b = bw_billiard(); s = bw_solver(b); k = 3.3899             # even level (observed 3.38992 at scale 16)
    pts = evaluate_points(s, b, k)
    No = count(==(1.0), pts.w_dm)
    ten, vec, u, bnd_norm = solve_state(s, pts, k, b; multithreaded = false)
    state = BIMEigenstate(k, vec, ten, pts; u, bnd_norm)

    @testset "_outer_perimeter" begin
        @test _outer_perimeter(b, Float64) ≈ 7.2                  # outer loop only, 2 (2 + 1.6); the barrier is not counted
    end

    @testset "u-path wavefunction is the single layer on all nodes" begin
        wf = wavefunction(state, b; ppw = 10, fundamental_only = false, use_chebyshev = false)
        xs, ys = wf.x, wf.y
        ix = argmin(abs.(xs .- 0.5)); iy = argmin(abs.(ys .- 0.3))
        ref = sum(0.25 * bessely0(k * hypot(xs[ix] - pts.xy[j][1], ys[iy] - pts.xy[j][2])) * pts.ds[j] * u[j] for j in eachindex(u))
        @test wf.psi[ix, iy] ≈ ref rtol = 1e-8
        @test wf.k == k
    end

    @testset "boundary_function uses the outer nodes" begin
        bf = boundary_function(state, b)
        @test bf.outer == 1:No
        @test bf.L ≈ 7.2
        @test length(bf.u) == length(pts.xy)
        @test bf.k == k
        @test sum(bf.ds[bf.outer]) ≈ 7.2 atol = 1e-2
    end

    @testset "husimi_function runs on the outer part" begin
        @test husimi_function(state, b) isa HusimiFunction
    end
end
