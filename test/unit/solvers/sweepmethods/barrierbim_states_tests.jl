# Unit tests for the state part of
#   src/solvers/sweepmethods/barrierbim.jl   (_barrier_null_vectors, _rellich(::BarrierBIMSolver, ...), solve_state(::BarrierBIMSolver, ...))
# Reference object: a hand-built 30 x 30 matrix with a prescribed smallest singular triple (null vectors), and the discretization
# evaluate_points(BarrierBIMSolver, RectangleBarrierBilliard(1.0, 0.8; h = 0.9), 5.0) with 64 outer and 16 barrier nodes (no matrix assembly)
# for `_rellich`. The barrier lies on x = 0 from y = -0.8 (attached end) to y = 0.1 (free end).
# Evidence (analytic):
#   * _barrier_null_vectors: for A = Q diag(σ) W' with σ_min = 1e-9 the inverse iteration returns x = W[:, end], y = Q[:, end] up to a phase,
#     the tension ‖A x‖ is σ_min, A' y is small;
#   * _rellich: homogeneous of degree 2 in u; with u = 0 on the barrier it equals the plain outer-loop formula; the barrier face term carries the
#     factor (x·n) = 0 on x = 0, so interior barrier entries do not change it; with u = 0 on the outer nodes it reduces to the end term
#     (π/2)|u_end|² ρ (x_t·e) written out from the node coordinates;
#   * solve_state: one 80 x 80 matrix at k = 5 (off a level), structural checks only (sizes, unit Rellich value, ‖A x‖ = ten).
# No eigen-solve beyond that single 80 x 80 factorization. Helper definitions use the prefix `bs_`.

using LinearAlgebra: norm, dot, qr, Diagonal, svdvals, I
using Random: MersenneTwister
using BilliardGeometry: RectangleBarrierBilliard
using QuantumBilliards: _barrier_null_vectors, _rellich, solve_state, _barrier_node_count, fundamental_size, orbit_size, _barrier_scaling_matrices

# Dense Chebyshev preconditioner P = blockdiag(I, Q_1, ...) of size n (barrier blocks trailing) for the discretization `pts`.
function bs_P(pts, n)
    P = Matrix{Float64}(I, n, n)
    Qs = _barrier_scaling_matrices(Float64, pts)
    o = n - sum(size.(Qs, 1); init = 0)
    for Q in Qs
        m = size(Q, 1)
        P[o+1:o+m, o+1:o+m] = Q
        o += m
    end
    return P
end

bs_billiard() = RectangleBarrierBilliard(0.5625; a = 1.0, b = 0.8)
bs_solver(b) = BarrierBIMSolver(CombinedFieldIntegralEquationSolver(6.0, b; min_pts = 64, grading = GlobalCornerGrading(kressq = 2)))

@testset "_barrier_null_vectors" begin
    rng = MersenneTwister(1)
    N = 30
    Q = Matrix(qr(randn(rng, ComplexF64, N, N)).Q)
    W = Matrix(qr(randn(rng, ComplexF64, N, N)).Q)
    σ = collect(range(1.0, 3.0; length = N)); σ[end] = 1e-9
    A = Q * Diagonal(complex.(σ)) * W'
    ten, x, y = _barrier_null_vectors(A)

    @test x isa Vector{ComplexF64} && length(x) == N
    @test y isa Vector{ComplexF64} && length(y) == N
    @test norm(x) ≈ 1
    @test norm(y) ≈ 1
    @test ten < 1e-6
    @test ten ≈ norm(A * x)
    @test norm(A * x) < 1e-6
    @test norm(adjoint(A) * y) < 1e-6
    @test abs(dot(W[:, end], x)) ≈ 1 atol = 1e-6          # right null direction up to a phase
    @test abs(dot(Q[:, end], y)) ≈ 1 atol = 1e-6          # left null direction up to a phase
    @test _barrier_null_vectors(A)[1] == ten             # deterministic (fixed RNG seed)
    @test _barrier_null_vectors(A; steps = 5)[1] <= ten + 1e-12
end

@testset "_rellich (BarrierBIMSolver)" begin
    b = bs_billiard()
    s = bs_solver(b)
    k = 5.0
    pts = evaluate_points(s, b, k)
    N = length(pts.xy)
    No = 64
    @test N == 80
    rng = MersenneTwister(2)
    u = randn(rng, ComplexF64, N)

    @testset "homogeneity" begin
        c = 0.7 - 1.3im
        @test _rellich(s, pts, c * u, k) ≈ abs2(c) * _rellich(s, pts, u, k) rtol = 1e-12
        @test _rellich(s, pts, zeros(ComplexF64, N), k) == 0
    end

    @testset "zero barrier data gives the outer-loop formula" begin
        uo = copy(u); uo[No+1:end] .= 0
        ref = sum((pts.normal[i][1] * pts.xy[i][1] + pts.normal[i][2] * pts.xy[i][2]) * pts.ds[i] * abs2(uo[i]) for i in 1:No) / (2 * k^2)
        @test _rellich(s, pts, uo, k) ≈ ref rtol = 1e-12
        @test _rellich(s, pts, uo, k) ≈ _rellich(pts, uo, k) rtol = 1e-12
    end

    @testset "face term vanishes for a barrier through the origin" begin
        bar = No+1:N
        @test all(abs(pts.xy[i][1]) < 1e-12 for i in bar)            # barrier on x = 0, normals along x: (x·n) = 0
        ui = copy(u); ui[No+2:N-1] .= 0                              # keep the two end nodes
        @test _rellich(s, pts, ui, k) ≈ _rellich(s, pts, u, k) rtol = 1e-10
    end

    @testset "end term from the end nodes" begin
        ue = zeros(ComplexF64, N); ue[No+1] = 0.8 + 0.3im; ue[N] = -0.4 + 1.1im
        ρ1 = abs(pts.xy[No+1][2] + 0.8)                              # distance of the first node to the attached tip (0, -0.8)
        ρN = abs(0.1 - pts.xy[N][2])                                 # distance of the last node to the free tip (0, 0.1)
        # source convention: term(first end) = |u|² ρ dot(P0, e), term(last end) = -|u|² ρ dot(P1, e), e = +ŷ along the barrier
        expected = (pi / 2) * (abs2(ue[No+1]) * ρ1 * (-0.8) + abs2(ue[N]) * ρN * (-0.1)) / (2 * k^2)
        @test _rellich(s, pts, ue, k) ≈ expected rtol = 1e-8
    end

    @testset "type" begin
        @test _rellich(s, pts, u, k) isa Float64
    end
end

@testset "solve_state (BarrierBIMSolver)" begin
    b = bs_billiard()
    s = bs_solver(b)
    k = 3.3899                                                    # even level (observed 3.38992 at scale 16); off a level the Rellich value can be negative
    pts = evaluate_points(s, b, k)
    N = length(pts.xy)
    ten, vec, u, bnd_norm = solve_state(s, pts, k, b; multithreaded = false)

    @test ten isa Float64 && ten >= 0
    @test length(vec) == N && length(u) == N
    @test eltype(vec) == ComplexF64
    P = bs_P(pts, N)
    @test norm(P \ vec) ≈ 1                                       # vec = P x̃ with unit x̃
    @test bnd_norm isa Float64 && bnd_norm > 0
    @test _rellich(s, pts, u, k) ≈ 1 atol = 1e-12                 # u is Rellich-normalized
    A = construct_matrices(s, pts, k; multithreaded = false)
    @test norm(A * (P \ vec)) ≈ ten rtol = 1e-8                   # tension is the residual of Ã on the right vector x̃ = P⁻¹ vec
end

# Symmetry-reduced states: outer CFIE solver with one reflection (character +1: barrier nodes carry unknowns, -1: outer boundary only).
# Evidence (analytic / identity):
#   * _bim_normal_derivative: the reduced left vector is expanded by the orbit phases from u_fund = w .* lvec ./ ds[fund], with w = 1 on the
#     outer orbits and w = orbit size (2) on the barrier nodes (fixed points of the reflection; a barrier row represents one full row, an outer row two);
#   * solve_state: the expanded density has full length, transforms as phi(Rx) = chi phi(x) over the orbits, is a null vector of the reduced matrix
#     (norm(A x_fund) = ten) and u is Rellich-normalized.
# One 48 x 48 (even) and one 32 x 32 (odd) factorization at scaling factor 6, no eigen-solve.
using QuantumBilliards: _bim_normal_derivative, _barrier_symmetry_orbits

bs_sym_solver(b, ch) = BarrierBIMSolver(CombinedFieldIntegralEquationSolver(6.0, b; min_pts = 64, grading = GlobalCornerGrading(kressq = 2), sym_characters = ch))

@testset "_bim_normal_derivative (BarrierBIMSolver, symmetry)" begin
    b = bs_billiard()
    rng = MersenneTwister(3)

    @testset "even sector: barrier entries weighted by the orbit size" begin
        s = bs_sym_solver(b, (1,))
        pts = evaluate_points(s, b, 5.0)
        o = _barrier_symmetry_orbits(Float64, s, pts)
        lvec = randn(rng, ComplexF64, fundamental_size(o))
        u = _bim_normal_derivative(s, pts, lvec, b)
        @test length(u) == length(pts.xy)
        lp = bs_P(pts, length(lvec)) * lvec                          # left vector of A: P ỹ
        @test lp[1:32] == lvec[1:32]                                 # outer entries are not scaled
        w = ones(length(lp)); w[33:end] .= orbit_size(o)
        expected = [o.phase[q] * w[o.orbit_of[q]] * lp[o.orbit_of[q]] / pts.ds[o.fundamental_indices[o.orbit_of[q]]] for q in 1:length(pts.xy)]
        @test u ≈ expected rtol = 1e-12
        bar = 65:80
        @test u[bar] ≈ 2 .* lp[33:48] ./ pts.ds[bar] rtol = 1e-12
        outer_i = 1:64
        @test u[outer_i] ≈ [lvec[o.orbit_of[q]] / pts.ds[o.fundamental_indices[o.orbit_of[q]]] for q in outer_i] rtol = 1e-13
    end

    @testset "odd sector: outer orbits only, characters on the mirror images" begin
        s = bs_sym_solver(b, (-1,))
        pts = evaluate_points(s, b, 5.0)
        o = _barrier_symmetry_orbits(Float64, s, pts)
        lvec = randn(rng, ComplexF64, fundamental_size(o))
        u = _bim_normal_derivative(s, pts, lvec, b)
        @test length(u) == 64
        expected = [o.phase[q] * lvec[o.orbit_of[q]] / pts.ds[o.fundamental_indices[o.orbit_of[q]]] for q in 1:64]
        @test u ≈ expected rtol = 1e-13
        @test count(q -> o.phase[q] == -1, 1:64) == 32
    end

    @testset "no symmetry" begin
        s = bs_solver(b)
        pts = evaluate_points(s, b, 5.0)
        lvec = randn(rng, ComplexF64, length(pts.xy))
        @test _bim_normal_derivative(s, pts, lvec, b) ≈ (bs_P(pts, length(lvec)) * lvec) ./ pts.ds rtol = 1e-12
        @test _bim_normal_derivative(s, pts, lvec, b)[1:64] == lvec[1:64] ./ pts.ds[1:64]   # outer entries unscaled
    end
end

@testset "solve_state (BarrierBIMSolver, symmetry)" begin
    b = bs_billiard()
    for (ch, k, nfund) in (((1,), 3.3899, 48), ((-1,), 3.7047, 32))
        s = bs_sym_solver(b, ch)
        pts = evaluate_points(s, b, k)
        o = _barrier_symmetry_orbits(Float64, s, pts)
        ten, vec, u, bnd_norm = solve_state(s, pts, k, b; multithreaded = false)
        @test length(vec) == length(pts.xy)                          # full expansion
        @test length(u) == length(pts.xy)
        @test fundamental_size(o) == nfund
        @test ten isa Float64 && ten >= 0
        @test bnd_norm isa Float64 && bnd_norm > 0
        @test _rellich(s, pts, u, k) ≈ 1 atol = 1e-12
        # density and u transform with the orbit phases
        @test all(vec[q] ≈ o.phase[q] * vec[o.fundamental_indices[o.orbit_of[q]]] for q in eachindex(vec))
        # the fundamental part is the unit null vector of the reduced matrix
        A = construct_matrices(s, pts, k; multithreaded = false)
        xf = vec[o.fundamental_indices]                              # physical density P x̃
        xt = bs_P(pts, nfund) \ xf
        @test norm(xt) ≈ 1 rtol = 1e-10
        @test norm(A * xt) ≈ ten rtol = 1e-6
        # inverse iteration (3 steps) gives a near-null vector: ‖A x‖ >= σmin, and small near a level (observed 1.6e-4 even, 5.3e-5 odd; σmin 6.8e-5, 5.0e-5)
        @test ten >= minimum(svdvals(A)) * (1 - 1e-8)
        @test ten < 1e-3
    end

    @testset "odd sector has no barrier unknowns" begin
        s = bs_sym_solver(b, (-1,))
        pts = evaluate_points(s, b, 3.7047)
        @test maximum(pts.w_dm) == 1
        @test length(pts.xy) == 64
    end
end
