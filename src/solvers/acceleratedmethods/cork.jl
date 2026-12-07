################################################################################
# CHEBYSHEV-CORK BOUNDARY-INTEGRAL EIGENSOLVER
#
# We seek the nonlinear BIM eigenvalues
#
#                              A(k)u = 0.
#
# For the requested window
#
#                  Δ = dk/2,    k ∈ [k₀-Δ,k₀+Δ],
#
# introduce the guarded polynomial half-width and normalized coordinate
#
#                  Δₚ = (1 + guard)Δ,
#                  t = (k-k₀)/Δₚ,
#                  k = k₀ + Δₚt.
#
# `recurrences.jl` constructs
#
#                  P(t) = Σⱼ₌₀ᵖ BⱼTⱼ(t) ≈ A(k₀+Δₚt),         (0)
#
# so the BIM NEP becomes the polynomial eigenvalue problem
#
#                              P(t)u = 0.                       (1)
#
# The Chebyshev recurrence
#
#                  T₀(t) = 1,    T₁(t) = t,
#                  Tⱼ₊₁(t) + Tⱼ₋₁(t) = 2tTⱼ(t)                (2)
#
# gives a linearization by introducing
#
#                  zⱼ = Tⱼ(t)u,    j = 0,...,p-1.
#
# Hence
#
#                  z₁ = tz₀,
#                  zⱼ₊₁ + zⱼ₋₁ = 2tzⱼ,    j=1,...,p-2.       (3)
#
# The final Chebyshev term in (1) is eliminated using
#
#                  Tₚ(t)u = 2tzₚ₋₁-zₚ₋₂,
#
# which gives the final block equation
#
#       Σⱼ₌₀ᵖ⁻³ Bⱼzⱼ + (Bₚ₋₂-Bₚ)zₚ₋₂ + Bₚ₋₁zₚ₋₁
#                              = -2tBₚzₚ₋₁.                    (4)
#
# With z=[z₀;z₁;...;zₚ₋₁] ∈ ℂᵖᴺ, equations (3)-(4) define
#
#                              L₀z = tL₁z,                     (5)
#
# where L₀,L₁ ∈ ℂᵖᴺˣᵖᴺ are p×p block matrices with N×N blocks,
#
#       L₀ = [ 0   I   0   0   ⋯       0
#              I   0   I   0   ⋯       0
#              0   I   0   I   ⋱       ⋮
#              ⋮   ⋱   ⋱   ⋱   ⋱       0
#              0   ⋯   0   I   0       I
#              B₀  B₁  ⋯   Bₚ₋₃ Bₚ₋₂-Bₚ Bₚ₋₁ ],
#
#       L₁ = [ I   0    0   0   ⋯   0
#              0   2I   0   0   ⋯   0
#              0   0    2I  0   ⋱   ⋮
#              ⋮   ⋱    ⋱   ⋱   ⋱   0
#              0   ⋯    0   0   2I  0
#              0   ⋯    0   0   0  -2Bₚ ],
#
# with I ∈ ℂᴺˣᴺ. The first p-1 block rows encode (3), while the final
# block row is (4). Thus det(L₀-tL₁)=0 linearizes det P(t)=0.
#
# Shift-and-invert at t=0 gives
#
#                  M = L₀⁻¹L₁,
#                  Mz = μz,    μ = 1/t.                       (6)
#
# The pN×pN matrices L₀ and L₁ are never formed. To apply M to an input
#
#                  x = [x₀;x₁;...;xₚ₋₁],
#
# solve
#
#                              L₀z = L₁x.                      (7)
#
# The first p-1 block rows give
#
#                  z₁ = x₀,
#                  zⱼ₋₁ + zⱼ₊₁ = 2xⱼ,    j=1,...,p-2.        (8)
#
# Their general solution can be written
#
#                  zⱼ = γⱼ + Tⱼ(0)y,                          (9)
#
# with
#
#                  γ₀ = 0,
#                  γ₁ = x₀,
#                  γⱼ₊₁ = -γⱼ₋₁ + 2xⱼ.                      (10)
#
# Since
#
#                  T₂q(0) = (-1)^q,
#                  T₂q₊₁(0) = 0,
#
# substitution of (9) into the final block row of (7) gives
#
#                              P(0)y = rhs,                    (11)
#
# where
#
#                  P(0) = Σⱼ₌₀ᵖ BⱼTⱼ(0)
#                       = B₀-B₂+B₄-B₆+⋯,                     (12)
#
#                  rhs = -Σⱼ₌₀ᵖ⁻³ Bⱼγⱼ
#                        -(Bₚ₋₂-Bₚ)γₚ₋₂
#                        -Bₚ₋₁γₚ₋₁
#                        -2Bₚxₚ₋₁.                             (13)
#
# Thus one factorization
#
#                              P(0) = LU                       (14)
#
# supplies every application of M=L₀⁻¹L₁.
#
# CORK avoids storing full pN-dimensional Krylov vectors. Their N-dimensional
# physical blocks share an orthonormal basis U ∈ ℂᴺˣʳ,
#
#                              zⱼ = Ugⱼ,                       (15)
#
# while the polynomial actions are cached as
#
#                              Wⱼ = BⱼU.                       (16)
#
# Hence Bⱼzⱼ = Wⱼgⱼ. If the solution y of (11) contains a component outside
# span(U), write
#
#                  y = UUᴴy + y⊥,
#                  Uᴴy⊥ = 0,
#                  y⊥ = Unew Cnew,                            (17)
#
# and append the SVD basis Unew to U together with BⱼUnew to Wⱼ.
#
# After m compact Arnoldi vectors,
#
#                  MQₘ = QₘHₘ + Q₊Htail,                     (18)
#
# and the Ritz problem is
#
#                              Hₘv = μv.                       (19)
#
# Each Ritz value is mapped back independently by
#
#                  μ → t = 1/μ → k = k₀ + Δₚ/μ,              (20)
#
# with projected inverse-linearization residual indicator
#
#                  ρ = ‖Htail v‖ / max(1,|μ|).                (21)
################################################################################

# Views of the j-th Chebyshev coefficient and cached coefficient action.
@inline Bj(B::Matrix{ComplexF64}, N::Int, j::Int) = @view B[j * N + 1:(j + 1) * N,:]
@inline Wj(W::Matrix{ComplexF64}, N::Int, j::Int) = @view W[j * N + 1:(j + 1) * N,:]

"""
    taylor_to_cheb!(β::Vector{ComplexF64}, a::Vector{ComplexF64}, C::Matrix{Float64}) -> Vector{ComplexF64}

Transform normalized Taylor coefficients about `k₀` into Chebyshev
coefficients on the scaled interval `k=k₀+Δt`.

    F(k₀+δ) = Σₗ₌₀ᵖ aₗδˡ

and [`power_to_cheb`](@ref) has constructed `C` such that

    Δˡtˡ = Σⱼ₌₀ᵖ C[j+1,l+1]Tⱼ(t),

then

    F(k₀+Δt) = Σⱼ₌₀ᵖ βⱼTⱼ(t),

with β = Ca.

## Arguments
- `β::Vector{ComplexF64}`: Preallocated output vector for the Chebyshev
  coefficients.
- `a::Vector{ComplexF64}`: Normalized Taylor coefficient vector.
- `C::Matrix{Float64}`: Taylor/power-to-Chebyshev transformation matrix
  returned by [`power_to_cheb`](@ref).

## Returns
- `Vector{ComplexF64}`: The mutated vector `β` containing the Chebyshev
  coefficients.
"""
@inline function taylor_to_cheb!(β::Vector{ComplexF64}, a::Vector{ComplexF64}, C::Matrix{Float64})::Vector{ComplexF64}
    n=length(β); fill!(β,0)
    @inbounds for l=1:n
        al=a[l]
        @simd for j=(isodd(l) ? 1 : 2):2:l
            β[j]+=C[j,l]*al
        end
    end
    return β
end

"""
    build_B_full(cache, k::Float64, Δ::Float64, p::Int; multithreaded::Bool=true) -> Tuple{Matrix{ComplexF64},Float64}

Assemble the vertically stacked Chebyshev coefficient matrices

    B = [B₀;B₁;...;Bₚ]

of the full Fredholm polynomial. Each matrix entry is first expanded
analytically in Taylor coefficients and then transformed to Chebyshev
coefficients by [`power_to_cheb`](@ref).

## Arguments
- `cache`: Single-component or composite Taylor cache.
- `k::Float64`: Taylor expansion center `k₀`.
- `Δ::Float64`: Half-width used in the normalized coordinate
  `t=(k-k₀)/Δ`.
- `p::Int`: Maximum polynomial degree.
- `multithreaded::Bool=true`: Whether to parallelize the matrix assembly over
  source columns using Julia threads.

## Returns
- `Tuple{Matrix{ComplexF64},Float64}`: The vertically stacked Chebyshev
  coefficient matrix `B` and the elapsed assembly time in seconds.
"""
function build_B_full(cache, k::Float64, Δ::Float64, p::Int; multithreaded::Bool=true)::Tuple{Matrix{ComplexF64},Float64}
    N = cache.N; C = power_to_cheb(p,Δ); B = zeros(ComplexF64,(p+1)*N,N)
    work = [TaylorWorkspace(p) for _ = 1:Threads.maxthreadid()]; t0 = time()
    @timeit_debug "Taylor-Chebyshev assembly" @use_threads multithreading=multithreaded for j = 1:N
        w = work[Threads.threadid()]
        @inbounds for i = 1:N
            a = _fredholm_taylor!(cache,w,k,p,i,j)
            taylor_to_cheb!(w.β,a,C)
            @simd for q = 0:p
                B[q*N+i,j] = w.β[q+1]
            end
        end
    end
    return B,time()-t0
end

"""
    build_B_reduced(cache, orbits, k::Float64, Δ::Float64, p::Int; multithreaded::Bool=true) -> Tuple{Matrix{ComplexF64},Float64}

Assemble the symmetry-reduced Chebyshev polynomial. The complete raw BIM
source orbit is folded first, K̃ₐᵦ = Σⱼ∈orbit(β) χⱼ Kᵢⱼ,
and the Fredholm identity is then added only once.

## Arguments
- `cache`: Single-component or composite Taylor cache for the full boundary.
- `orbits`: Symmetry-orbit map containing the fundamental indices, global
  orbit assignments, and symmetry phases.
- `k::Float64`: Taylor expansion center `k₀`.
- `Δ::Float64`: Half-width used in the normalized coordinate
  `t=(k-k₀)/Δ`.
- `p::Int`: Maximum polynomial degree.
- `multithreaded::Bool=true`: Whether to parallelize the reduced matrix
  assembly over fundamental source columns using Julia threads.

## Returns
- `Tuple{Matrix{ComplexF64},Float64}`: The vertically stacked
  symmetry-reduced Chebyshev coefficient matrix `B` and the elapsed assembly
  time in seconds.
"""
function build_B_reduced(cache, orbits, k::Float64, Δ::Float64, p::Int; multithreaded::Bool=true)::Tuple{Matrix{ComplexF64},Float64}
    m = fundamental_size(orbits); fund = orbits.fundamental_indices
    orbit_of = orbits.orbit_of; phase = orbits.phase; C = power_to_cheb(p,Δ)
    B = zeros(ComplexF64,(p+1)*m,m); images = [Int[] for _ = 1:m]
    @inbounds for j = eachindex(orbit_of)
        push!(images[orbit_of[j]],j)
    end
    work = [TaylorWorkspace(p) for _ = 1:Threads.maxthreadid()]; t0 = time()
    @timeit_debug "Taylor-Chebyshev assembly" @use_threads multithreading=multithreaded for bcol = 1:m
        w = work[Threads.threadid()]
        @inbounds for arow = 1:m
            gi = fund[arow]; fill!(w.tmp,0)
            for gj in images[bcol]
                a = _kernel_taylor!(cache,w,k,p,gi,gj); χ = phase[gj]
                @simd for l = 1:p+1
                    w.tmp[l] -= χ*a[l]
                end
            end
            arow == bcol && (w.tmp[1] += 1)
            taylor_to_cheb!(w.β,w.tmp,C)
            @simd for q = 0:p
                B[q*m+arow,bcol] = w.β[q+1]
            end
        end
    end
    return B,time()-t0
end

"""
    CORKPolynomial

Chebyshev polynomial approximation of a BIM Fredholm nonlinear eigenvalue
problem about the central wavenumber `k0`. The approximation is

    A(k0 + Δt) ≈ Σⱼ₌₀ᵖ BⱼTⱼ(t),    t = (k-k0)/Δ,

where the coefficient matrices are stored vertically as

    B = [B₀;B₁;...;Bₚ].

Each `Bⱼ` is an `N×N` matrix, so the stacked matrix `B` has dimensions
`((p+1)N)×N`. The normalized variable `t` maps the polynomial interval
`[k0-Δ,k0+Δ]` to `[-1,1]`.

## Arguments
- `B::Matrix{ComplexF64}`: Vertically stacked Chebyshev coefficient matrices
  `[B₀;B₁;...;Bₚ]`.
- `k0::Float64`: Central wavenumber of the polynomial approximation.
- `Δ::Float64`: Half-width of the polynomial approximation interval.
- `p::Int`: Chebyshev polynomial degree.
- `N::Int`: Dimension of each coefficient matrix `Bⱼ`.

## Returns
- `CORKPolynomial`: Chebyshev representation of the Fredholm operator used by
  the compact CORK eigensolver.
"""
struct CORKPolynomial
    B::Matrix{ComplexF64}
    k0::Float64
    Δ::Float64
    p::Int
    N::Int
end

"""
    build_cork_polynomial(solver::SweepBIMSolver, pts, k0::Float64, Δ::Float64, p::Int; multithreaded::Bool=true) -> Tuple{CORKPolynomial,Float64}

Construct the analytic Chebyshev approximation to the BIM Fredholm operator.
The solver determines the DLP/CFIE/composite kernel dispatch, while
`_taylor_cache` constructs the corresponding geometry data.

If no symmetry is present, the complete Fredholm polynomial is assembled.
Otherwise the boundary is folded according to the solver symmetry and
character and the symmetry-reduced polynomial is constructed.

## Arguments
- `solver::SweepBIMSolver`: DLP, CFIE, or composite BIM solver defining the
  Fredholm operator and optional symmetry reduction.
- `pts`: Boundary discretization at which the polynomial is constructed.
- `k0::Float64`: Central wavenumber of the polynomial approximation.
- `Δ::Float64`: Polynomial half-width defining `t=(k-k₀)/Δ`.
- `p::Int`: Maximum Chebyshev polynomial degree.
- `multithreaded::Bool=true`: Whether to use Julia threading during
  Taylor-Chebyshev matrix assembly.

## Returns
- `Tuple{CORKPolynomial,Float64}`: The assembled `CORKPolynomial` and the
  elapsed Taylor-Chebyshev assembly time in seconds.
"""
function build_cork_polynomial(solver::SweepBIMSolver, pts, k0::Float64, Δ::Float64, p::Int; multithreaded::Bool=true)::Tuple{CORKPolynomial,Float64}
    return @timeit_debug "build_cork_polynomial" begin
        cache = _taylor_cache(solver,pts)
        if solver.symmetry === nothing
            N = cache.N
            B,t = build_B_full(cache,k0,Δ,p; multithreaded=multithreaded)
        else
            orbits = solver isa CompositeBIMSolver ? _composite_symmetry_orbits(Float64,solver,pts) : _fold_boundary(Float64,solver.billiard,length(pts.xy),solver.symmetry,solver.sym_characters)
            N = fundamental_size(orbits)
            B,t = build_B_reduced(cache,orbits,k0,Δ,p; multithreaded=multithreaded)
        end
        for q = 0:p
            _precondition_fredholm!(solver,view(B,q*N+1:(q+1)*N,:),cache)
        end
        (CORKPolynomial(B,k0,Δ,p,N),t)
    end
end

"""
    evaluate_cork_polynomial(P::CORKPolynomial, t::Real) -> Matrix{ComplexF64}

Evaluate the matrix Chebyshev polynomial `P(t)=Σⱼ₌₀ᵖBⱼTⱼ(t)` using the
three-term recurrence `T₀(t)=1`, `T₁(t)=t`, and `Tⱼ₊₁(t)=2tTⱼ(t)-Tⱼ₋₁(t)`.

## Arguments
- `P::CORKPolynomial`: Chebyshev polynomial with vertically stacked coefficients `[B₀;...;Bₚ]`.
- `t::Number`: Normalized Chebyshev coordinate, real or complex.

## Returns
- `Matrix{ComplexF64}`: Dense matrix `P(t)`.
"""
function evaluate_cork_polynomial(P::CORKPolynomial, t::Number)::Matrix{ComplexF64}
    τ = t isa Real ? Float64(t) : ComplexF64(t); A = copy(Bj(P.B, P.N, 0))
    P.p == 0 && return A
    Tm = one(τ); Tn = τ
    axpy!(Tn, Bj(P.B, P.N, 1), A)
    @inbounds for j = 1:P.p-1
        Tp = 2τ * Tn - Tm
        axpy!(Tp, Bj(P.B, P.N, j + 1), A)
        Tm, Tn = Tn, Tp
    end
    return A
end

"""
    cork_left_vectors(P::CORKPolynomial, ks::AbstractVector{<:Complex}; res_tol::Real=1e-6, cluster_tol::Real=1e-5, rng::AbstractRNG=MersenneTwister(0)) -> Matrix{ComplexF64}

Left null vectors `yᴴP(tⱼ)=0` of the Chebyshev polynomial at the roots `ks` (physical wavenumbers, `tⱼ=(kⱼ-k₀)/Δ`), one unit-norm column per root.
`P(t)` is evaluated from the stored coefficients (`pN²` flops, no kernel evaluations) and the left vector is obtained by adjoint inverse
iteration (`_left_null_vectors`). Roots closer than `cluster_tol` share one matrix and one block iteration, so degenerate roots
receive orthonormal vectors.
"""
function cork_left_vectors(P::CORKPolynomial, ks::AbstractVector{<:Complex}; res_tol::Real=1e-6, cluster_tol::Real=1e-5, rng::AbstractRNG=MersenneTwister(0))::Matrix{ComplexF64}
    Y = zeros(ComplexF64, P.N, length(ks))
    for cluster in _level_clusters(real.(ks), cluster_tol)
        kc = sum(ks[cluster]) / length(cluster)
        A = evaluate_cork_polynomial(P, (kc - P.k0) / P.Δ)
        Y[:, cluster] .= _left_null_vectors(A, length(cluster), real(kc), res_tol, rng)
    end
    return Y
end

"""
    cork_left_residuals(P::CORKPolynomial, ks::AbstractVector{<:Complex}, Y::AbstractMatrix{ComplexF64}, idx) -> Vector{Float64}

Relative residuals `‖P(t)ᴴy‖ / (‖y‖ Σⱼ‖Bⱼᴴy‖)` of the left vectors `Y[:,q]`, `q ∈ idx`, at the complex roots
`t = (ks[q]-k₀)/Δ`, with `Tⱼ(t)` from the three-term recurrence; no kernel evaluations.
"""
function cork_left_residuals(P::CORKPolynomial, ks::AbstractVector{<:Complex}, Y::AbstractMatrix{ComplexF64}, idx)::Vector{Float64}
    N = P.N; g = Vector{ComplexF64}(undef, N); out = Float64[]
    for q in idx
        t = ComplexF64((ks[q] - P.k0) / P.Δ); y = @view Y[:,q]
        res = zeros(ComplexF64, N); scale = 0.0; Tm = one(ComplexF64); Tn = t
        for j = 0:P.p
            Tj = j == 0 ? Tm : j == 1 ? Tn : (Tp = 2t * Tn - Tm; Tm = Tn; Tn = Tp; Tp)
            mul!(g, adjoint(Bj(P.B, N, j)), y)
            axpy!(conj(Tj), g, res); scale += norm(g)
        end
        push!(out, norm(res) / (scale * norm(y)))
    end
    return out
end

"""
        validate_polynomial(solver::SweepBIMSolver, pts, P::CORKPolynomial; nsample::Int=5, multithreaded::Bool=true) -> Float64

Validate the Chebyshev approximation against directly constructed BIM
Fredholm matrices. At each normalized coordinate `t`, the reported relative
error is

    ‖P(t)-A(k₀+Δpoly*t)‖ / ‖A(k₀+Δpoly*t)‖,

where `Δpoly=P.Δ` is the guarded polynomial half-width.

## Arguments
- `solver::SweepBIMSolver`: BIM solver defining the direct Fredholm matrix.
- `pts`: Boundary discretization used to construct the polynomial.
- `P::CORKPolynomial`: Chebyshev polynomial to validate.
- `nsample::Int`: Number of sample points in `[-1,1]`.
- `multithreaded::Bool`: Whether direct matrix construction uses threading.

## Returns
- `Float64`: Worst relative error over the sampled points.
"""
function validate_polynomial(solver::SweepBIMSolver, pts, P::CORKPolynomial; nsample::Int=5, multithreaded::Bool=true, references=nothing)
    return @timeit_debug "validate_polynomial" begin
        ts = range(-1.0, 1.0, length=nsample); worst = 0.0
        for (i, t) in enumerate(ts)
            k = P.k0+P.Δ*t; Ap = evaluate_cork_polynomial(P, t)
            Ad = references === nothing ? construct_matrices(solver, pts, k; multithreaded) : references[i]
            worst = max(worst, norm(Ap-Ad)/norm(Ad))
        end
        worst
    end
end

"""
    cork_validation_references(solver::SweepBIMSolver, pts, k0::Float64, Δ::Float64; nsample::Int=5, multithreaded::Bool=true) -> Vector{Matrix}

Directly assemble the Fredholm matrices at the `nsample` validation points
`k0+Δt`, `t∈[-1,1]`. They are independent of the polynomial degree and can be
passed to [`validate_polynomial`](@ref) through `references` while tuning `p`.
"""
function cork_validation_references(solver::SweepBIMSolver, pts, k0::Float64, Δ::Float64; nsample::Int=5, multithreaded::Bool=true)
    return @timeit_debug "validation_references" begin
        geom = _bim_geometry(solver, pts)
        [construct_matrices(solver, pts, k0+Δ*t, geom; multithreaded) for t in range(-1.0, 1.0, length=nsample)]
    end
end

"""
    get_A0(B::Matrix{ComplexF64}, N::Int, p::Int) -> Matrix{ComplexF64}

Evaluate the Chebyshev polynomial `P(t)=Σⱼ₌₀ᵖBⱼTⱼ(t)` at the fixed shift `t=0`. Since
`T₂q(0)=(-1)^q` and `T₂q₊₁(0)=0`, `P(0)=B₀-B₂+B₄-B₆+⋯`.

## Arguments
- `B::Matrix{ComplexF64}`: Vertically stacked coefficients `[B₀;...;Bₚ]`.
- `N::Int`: Dimension of each coefficient matrix `Bⱼ`.
- `p::Int`: Chebyshev polynomial degree.

## Returns
- `Matrix{ComplexF64}`: Dense physical shift matrix `P(0)`.
"""
function get_A0(B::Matrix{ComplexF64}, N::Int, p::Int)::Matrix{ComplexF64}
    A = zeros(ComplexF64, N, N)
    @inbounds for j = 0:2:p
        axpy!(isodd(j ÷ 2) ? -1.0 : 1.0, Bj(B, N, j), A)
    end
    return A
end

"""
    cache_block!(W::Matrix{ComplexF64}, B::Matrix{ComplexF64}, U::Matrix{ComplexF64}, N::Int, p::Int, a::Int, b::Int) -> Nothing

Cache all Chebyshev coefficient actions on `U[:,a:b]` by evaluating the
independent products `Wⱼ[:,a:b]=BⱼU[:,a:b]`, `j=0,...,p`, concurrently over
the vertically stacked coefficient blocks.

## Arguments
- `W::Matrix{ComplexF64}`: Vertically stacked coefficient-action cache.
- `B::Matrix{ComplexF64}`: Vertically stacked Chebyshev coefficients.
- `U::Matrix{ComplexF64}`: Common physical CORK basis.
- `N::Int`: Physical Fredholm matrix dimension.
- `p::Int`: Chebyshev polynomial degree.
- `a::Int`: First physical basis column to cache.
- `b::Int`: Last physical basis column to cache.

## Returns
- `Nothing`: `W[:,a:b]` is filled in place.
"""
@inline function cache_block!(W::Matrix{ComplexF64}, B::Matrix{ComplexF64}, U::Matrix{ComplexF64}, N::Int, p::Int, a::Int, b::Int)::Nothing
    a > b && return nothing
    X = @view U[:,a:b]
    @timeit_debug "cache_block" begin
        @blas_1 Threads.@threads :static for j = 0:p
            rows = j * N + 1:(j + 1) * N
            mul!(@view(W[rows,a:b]), @view(B[rows,:]), X)
        end
    end
    return nothing
end

"""
    compact_project!(Z::Array{ComplexF64,3}, G::Array{ComplexF64,3}, r::Int, n::Int, p::Int, H1::Matrix{ComplexF64}, H2::Matrix{ComplexF64}) -> Nothing

Orthogonalize the active compact tensor `Z[1:r,1:p,:]` against the first `n`
compact Arnoldi vectors stored in `G` using two-pass classical Gram-Schmidt.

## Arguments
- `Z::Array{ComplexF64,3}`: Compact residual tensor, modified in place.
- `G::Array{ComplexF64,3}`: Compact Arnoldi basis.
- `r::Int`: Active physical rank.
- `n::Int`: Number of active Arnoldi vectors.
- `p::Int`: Number of compact polynomial blocks.
- `H1::Matrix{ComplexF64}`: Workspace receiving the accumulated CGS2 projection coefficients.
- `H2::Matrix{ComplexF64}`: Workspace for the second CGS projection.

## Returns
- `Nothing`: `Z` is orthogonalized in place and `H1[1:n,:]` contains the total projection coefficients.
"""
function compact_project!(Z::Array{ComplexF64,3}, G::Array{ComplexF64,3}, r::Int, n::Int, p::Int, H1::Matrix{ComplexF64}, H2::Matrix{ComplexF64})::Nothing
    A = @view H1[1:n,:]; C = @view H2[1:n,:]
    fill!(A, 0); fill!(C, 0)
    @blas_multi_then_1 MAX_BLAS_THREADS begin
        for j = 1:p
            Gj = @view G[1:r,j,1:n]; Zj = @view Z[1:r,j,:]
            mul!(A, adjoint(Gj), Zj, 1 + 0im, 1 + 0im)
        end
        for j = 1:p
            Gj = @view G[1:r,j,1:n]; Zj = @view Z[1:r,j,:]
            mul!(Zj, Gj, A, -1 + 0im, 1 + 0im)
        end
        for j = 1:p
            Gj = @view G[1:r,j,1:n]; Zj = @view Z[1:r,j,:]
            mul!(C, adjoint(Gj), Zj, 1 + 0im, 1 + 0im)
        end
        for j = 1:p
            Gj = @view G[1:r,j,1:n]; Zj = @view Z[1:r,j,:]
            mul!(Zj, Gj, C, -1 + 0im, 1 + 0im)
        end
    end
    A .+= C
    return nothing
end

"""
    compact_block_qr!(Z::AbstractMatrix{ComplexF64}, b::Int) -> Tuple{Int,Matrix{ComplexF64}}

Compute a thin Householder QR factorization of a compact CORK block,

    Z₀ = QR,

where `Z₀` denotes the input matrix. The first `b` orthonormal columns of
`Q` overwrite `Z`, while the corresponding `b × b` upper-triangular factor
`R` is returned. The numerical block rank is estimated from the diagonal of `R` using the
threshold

    tol = max(size(Z)...) * eps(Float64) * maximum(abs.(diag(R))).

## Arguments
- `Z::AbstractMatrix{ComplexF64}`: Compact block with at least `b` columns and `b` rows; overwritten by the thin orthonormal factor `Q`.
- `b::Int`: Block-Arnoldi block size.

## Returns
- `Int`: Estimated numerical rank of the block.
- `Matrix{ComplexF64}`: Upper-triangular `b × b` factor `R`.
"""
function compact_block_qr!(Z::AbstractMatrix{ComplexF64}, b::Int)::Tuple{Int,Matrix{ComplexF64}}
    F = qr!(Z)
    R = Matrix(F.R)[1:b,1:b]
    Q = Matrix(F.Q[:,1:b])
    copyto!(Z,Q)
    d = abs.(diag(R)); tol = maximum(size(Z)) * eps(Float64) * maximum(d)
    return count(>(tol),d),R
end

@inline function pack!(Zf::AbstractMatrix{ComplexF64}, Z::Array{ComplexF64,3}, r::Int, p::Int, b::Int)::Nothing
    @inbounds for c = 1:b, j = 1:p, i = 1:r
        Zf[(j - 1) * r + i,c] = Z[i,j,c]
    end
    return nothing
end

@inline function unpack!(Z::Array{ComplexF64,3}, Zf::AbstractMatrix{ComplexF64}, r::Int, p::Int, b::Int)::Nothing
    @inbounds for c = 1:b, j = 1:p, i = 1:r
        Z[i,j,c] = Zf[(j - 1) * r + i,c]
    end
    return nothing
end

"""
    CORKState

 state of the compact block-CORK iteration.

The state stores the common physical basis `U`, cached coefficient actions
`Wⱼ=BⱼU`, compact Arnoldi basis `G`, projected block-Hessenberg matrix `Hb`,
the normalized pending Arnoldi tail, and all large scratch arrays required by
the inverse-linearization action and compact orthogonalization.

Only the first `r` columns of `U` and `W` and the first `r` rows of the
physical compact coordinates are active. The physical storage capacity is
`rmax=N`. The active compact Krylov dimension is `n`.

The workspaces `γ`, `RHS`, `tmp`, `Y`, `Hphys`, `Hphys2`, and `Zf` are
allocated once during initialization and reused by subsequent block
applications.

## Fields
- `U`: Common physical CORK basis.
- `W`: Vertically stacked cached actions `Wⱼ=BⱼU`.
- `G`: Compact Arnoldi basis coordinates.
- `Hb`: Projected block-Hessenberg matrix.
- `pendingG`: Normalized Arnoldi tail awaiting promotion.
- `Z`: Compact output/residual workspace.
- `H1`, `H2`: Compact CGS2 projection workspaces.
- `γ`: Chebyshev-recurrence workspace.
- `RHS`, `tmp`, `Y`: Physical `N × b` workspaces for the inverse action.
- `Hphys`, `Hphys2`: Physical-basis projection workspaces.
- `Zf`: Packed compact-block workspace used by Householder QR.
- `r`: Current physical basis rank.
- `n`: Current compact Krylov dimension.
- `b`: Block-Arnoldi block size.
- `p`: Chebyshev polynomial degree and number of compact linearization blocks.
- `N`: Physical Fredholm matrix dimension.
- `rmax`: Maximum physical rank.
- `pending`: Whether a normalized Arnoldi tail is currently available.
- `napply`: Number of inverse-linearization block applications.
"""
mutable struct CORKState
    U::Matrix{ComplexF64}
    W::Matrix{ComplexF64}
    G::Array{ComplexF64,3}
    Hb::Matrix{ComplexF64}
    pendingG::Array{ComplexF64,3}
    Z::Array{ComplexF64,3}
    H1::Matrix{ComplexF64}
    H2::Matrix{ComplexF64}
    γ::Array{ComplexF64,3}
    RHS::Matrix{ComplexF64}
    tmp::Matrix{ComplexF64}
    Y::Matrix{ComplexF64}
    Hphys::Matrix{ComplexF64}
    Hphys2::Matrix{ComplexF64}
    Zf::Matrix{ComplexF64}
    r::Int
    n::Int
    b::Int
    p::Int
    N::Int
    rmax::Int
    pending::Bool
    napply::Int
end

"""
    block_apply!(S::CORKState, B::Matrix{ComplexF64}, F, Gin) -> Nothing

Apply one block of the inverse Chebyshev linearization at the fixed shift
`t=0` in compact CORK form.

For

    P(t) = Σⱼ₌₀ᵖ BⱼTⱼ(t),

CORK represents every physical linearization block in the common basis `U`
as `zⱼ=Ugⱼ` and caches the coefficient actions `Wⱼ=BⱼU`.

For input compact blocks `x₀,...,xₚ₋₁`, the Chebyshev recurrence

    Tⱼ₊₁(t) + Tⱼ₋₁(t) = 2tTⱼ(t)

gives, at the inverse-iteration shift `t=0`,

    γ₀ = 0,
    γ₁ = x₀,
    γⱼ₊₁ = -γⱼ₋₁ + 2xⱼ.

The physical correction `y` is obtained from the single fixed factorization
of (check recurrences.jl)

    P(0) = B₀-B₂+B₄-⋯

by solving `P(0)y=rhs`. The solved block is projected twice against the
current physical basis `U`. Any remaining component orthogonal to `U` is
factorized by SVD, and numerically independent left singular vectors are
appended to the physical basis. The corresponding new coefficient actions
`BⱼU` are then cached.

## Arguments
- `S::CORKState`: CORK state containing the physical basis, coefficient cache, output tensor, and workspaces.
- `B::Matrix{ComplexF64}`: Vertically stacked Chebyshev coefficients `[B₀;...;Bₚ]`.
- `F`: LU factorization of the fixed shift matrix `P(0)`.
- `Gin`: Compact coordinates of the input Arnoldi block.

## Returns
- `Nothing`: `S.Z`, `S.U`, `S.W` and `S.r` are updated in place.
"""
function block_apply!(S::CORKState, B::Matrix{ComplexF64}, F, Gin)
    N = S.N; p = S.p; r = S.r; b = S.b
    p >= 2 || error("CORK Chebyshev action requires p >= 2")
    γ = @view S.γ[1:r,:,:]; RHS = S.RHS; tmp = S.tmp; Y = S.Y
    Hphys = @view S.Hphys[1:r,:]; H2 = @view S.Hphys2[1:r,:]
    fill!(γ,0); fill!(RHS,0); fill!(tmp,0); fill!(Y,0); fill!(Hphys,0); fill!(H2,0)
    @views γ[:,2,:] .= Gin[1:r,1,:]
    for j = 1:p-2
        @views @. γ[:,j + 2,:] = -γ[:,j,:] + 2Gin[1:r,j + 1,:]
    end
    @timeit_debug "rhs_assembly" begin
        @blas_multi_then_1 MAX_BLAS_THREADS begin
            for j = 0:p-3
                mul!(tmp,@view(Wj(S.W,N,j)[:,1:r]),@view(γ[:,j + 1,:])); RHS .-= tmp
            end
            mul!(tmp,@view(Wj(S.W,N,p - 2)[:,1:r]),@view(γ[:,p - 1,:])); RHS .-= tmp
            mul!(tmp,@view(Wj(S.W,N,p)[:,1:r]),@view(γ[:,p - 1,:])); RHS .+= tmp
            mul!(tmp,@view(Wj(S.W,N,p - 1)[:,1:r]),@view(γ[:,p,:])); RHS .-= tmp
            mul!(tmp,@view(Wj(S.W,N,p)[:,1:r]),@view(Gin[1:r,p,:])); @. RHS -= 2tmp
        end
    end
    copyto!(Y,RHS)
    @timeit_debug "lu_solve" begin
        @blas_multi_then_1 MAX_BLAS_THREADS ldiv!(F,Y)
    end
    bp = 0; rn = r; Cnew = zeros(ComplexF64,0,b)
    @timeit_debug "physical_projection" begin
        ynorm0 = norm(Y)
        @blas_multi_then_1 MAX_BLAS_THREADS begin
            mul!(Hphys,adjoint(@view(S.U[:,1:r])),Y)
            mul!(Y,@view(S.U[:,1:r]),Hphys,-1 + 0im,1 + 0im)
        end
        @blas_multi_then_1 MAX_BLAS_THREADS begin
            mul!(H2,adjoint(@view(S.U[:,1:r])),Y)
            mul!(Y,@view(S.U[:,1:r]),H2,-1 + 0im,1 + 0im)
        end
        Hphys .+= H2
        ynorm = norm(Y); saturated = ynorm <= 1000eps(Float64) * max(ynorm0,1.0)
        remaining = S.rmax - r
        if remaining > 0 && !saturated
            FY = nothing
            @blas_multi_then_1 MAX_BLAS_THREADS begin
                FY = svd(Y; full=false)
            end
            σ = FY.S; σ1 = isempty(σ) ? 0.0 : σ[1]
            bp = min(count(>(max(σ1 * 1e-12,1e-14)),σ),remaining); rn = r + bp
            if bp > 0
                @views S.U[:,r + 1:rn] .= FY.U[:,1:bp]
                Cnew = Diagonal(σ[1:bp]) * FY.Vt[1:bp,:]
            end
        end
    end
    bp > 0 && cache_block!(S.W,B,S.U,N,p,r + 1,rn)
    fill!(S.Z,0); @views S.Z[1:r,1:p,:] .+= γ; @views S.Z[1:r,1,:] .+= Hphys
    bp > 0 && (@views S.Z[r + 1:rn,1,:] .+= Cnew)
    s = -1.0
    for j = 2:2:p-1
        @views S.Z[1:r,j + 1,:] .+= s .* Hphys
        bp > 0 && (@views S.Z[r + 1:rn,j + 1,:] .+= s .* Cnew)
        s = -s
    end
    S.r = rn
    return nothing
end

"""
Number of block-Arnoldi steps per polynomial degree that a CORK solve must be able to take, whatever the matrix size.

Measured on symmetry-reduced kernels (`p = 8, 12, 16, 24`, block sizes `1, 2, 5, 10`): the Ritz values of the bulk of the
linearization leave the window disk after about `p + 2` steps, and a level close to the window edge (`|t| ≈ 0.9`) appears
in the disk and converges after about `2.5p` to `3p` steps, independent of the block size.
"""
const CORK_STEPS_PER_DEGREE = 4

"""
    cork_krylov_dim(N::Integer, p::Integer, block_size::Integer, mstep::Integer) -> Int

Maximum compact Krylov dimension used by [`CORKSolver`](@ref),

    mdim = max(floor(N/block_size)block_size, CORK_STEPS_PER_DEGREE*p*block_size + mstep).

For large `N` it is the largest block-compatible dimension. A symmetry-reduced matrix is too small for
`CORK_STEPS_PER_DEGREE * p` block steps, so the dimension is extended to that many steps plus one increment
`mstep`; the physical rank stays bounded by `N`.
"""
cork_krylov_dim(N::Integer, p::Integer, block_size::Integer, mstep::Integer)::Int = max((N ÷ block_size) * block_size, CORK_STEPS_PER_DEGREE * p * block_size + mstep)

"""
    init_cork(B::Matrix{ComplexF64}, p::Int, N::Int; block_size::Int=10, mdim::Int=floor(N/block_size)block_size) -> CORKState

Initialize the compact block-CORK state.

A deterministic `p`-dimensional orthonormal physical basis `U` is constructed
from a seeded random matrix, and the coefficient actions

    Wⱼ = BⱼU,    j=0,...,p,

are cached. A seeded random compact block is then generated in the initial
physical basis, normalized by Householder QR, and stored as the first `b`
compact Arnoldi vectors.

The maximum Krylov dimension is `mdim`, a multiple of `block_size` (default
floor(N/block_size)block_size), and the physical rank is allowed to grow up to `N`.

## Arguments
- `B::Matrix{ComplexF64}`: Vertically stacked Chebyshev coefficients `[B₀;...;Bₚ]`.
- `p::Int`: Chebyshev polynomial degree.
- `N::Int`: Physical Fredholm matrix dimension.
- `block_size::Int`: Block-Arnoldi block size.
- `mdim::Int`: Maximum compact Krylov dimension, divisible by `block_size`.

## Returns
- `CORKState`: Initialized  block-CORK state with active Krylov dimension `block_size` and initial physical rank `p`.
"""
function init_cork(B::Matrix{ComplexF64}, p::Int, N::Int; block_size::Int=10, mdim::Int=(N ÷ block_size) * block_size)::CORKState
    b = block_size
    p <= N || error("Polynomial degree p=$p exceeds physical matrix dimension N=$N")
    mdim % b == 0 || error("mdim=$mdim must be divisible by block size b=$b")
    mdim >= b || error("Matrix dimension N=$N is smaller than block size b=$b")
    p * p >= b || error("Initial compact space has dimension p²=$(p * p), smaller than block size b=$b")
    rmax = N
    U = zeros(ComplexF64,N,rmax); W = zeros(ComplexF64,(p + 1) * N,rmax)
    G = zeros(ComplexF64,rmax,p,mdim + b); Hb = zeros(ComplexF64,mdim + b,mdim)
    pendingG = zeros(ComplexF64,rmax,p,b); Z = zeros(ComplexF64,rmax,p,b)
    H1 = zeros(ComplexF64,mdim + b,b); H2 = zeros(ComplexF64,mdim + b,b)
    γ = zeros(ComplexF64,rmax,p,b); RHS = zeros(ComplexF64,N,b); tmp = zeros(ComplexF64,N,b); Y = zeros(ComplexF64,N,b)
    Hphys = zeros(ComplexF64,rmax,b); Hphys2 = zeros(ComplexF64,rmax,b); Zf = zeros(ComplexF64,rmax * p,b)
    rng = MersenneTwister(123); X = randn(rng,ComplexF64,N,p); FX = nothing
    @blas_multi_then_1 MAX_BLAS_THREADS begin
        FX = qr(X)
    end
    @blas_multi_then_1 MAX_BLAS_THREADS @views U[:,1:p] .= FX.Q * Matrix{ComplexF64}(I,N,p)
    r = p
    Z0 = zeros(ComplexF64,rmax,p,b); @views randn!(rng,Z0[1:r,:,:])
    Z0f = @view Zf[1:r * p,:]; pack!(Z0f,Z0,r,p,b)
    bn, _ = compact_block_qr!(Z0f,b); bn == b || error("Initial block breakdown")
    fill!(Z0,0); unpack!(Z0,Z0f,r,p,b); @views G[1:r,:,1:b] .= Z0[1:r,:,:]
    cache_block!(W,B,U,N,p,1,r)
    @debug "CORK state initialized" maxlog=1 N p block_size=b mdim state_GiB=(Base.summarysize(U) + Base.summarysize(W) + Base.summarysize(G)) / 2^30
    return CORKState(U,W,G,Hb,pendingG,Z,H1,H2,γ,RHS,tmp,Y,Hphys,Hphys2,Zf,r,b,b,p,N,rmax,false,0)
end

"""
    compute_tail!(S::CORKState, B::Matrix{ComplexF64}, F) -> Nothing

Compute and normalize the next block-Arnoldi residual without promoting it to
the active compact basis.

The inverse Chebyshev linearization is applied to the current final Arnoldi
block by `block_apply!`. The resulting compact block is orthogonalized against
the active basis by two-pass classical Gram-Schmidt and normalized by
Householder QR. The projection coefficients and QR factor are written to the
corresponding block column of `S.Hb`.

The normalized residual is retained in `S.pendingG` and marked as pending.
This allows it to be used as the Arnoldi tail in Ritz residual estimates
before being promoted by `promote_tail!`, avoiding recomputation of the
inverse-linearization action.

## Arguments
- `S::CORKState`:  compact block-CORK state.
- `B::Matrix{ComplexF64}`: Vertically stacked Chebyshev coefficients.
- `F`: LU factorization of `P(0)`.

## Returns
- `Nothing`: Updates `S.Hb`, `S.pendingG`, timing counters, and the pending-tail state in place.
"""
function compute_tail!(S::CORKState, B::Matrix{ComplexF64}, F)::Nothing
    S.pending && return nothing
    n = S.n; b = S.b; p = S.p; cols = n - b + 1:n; Gin = @view S.G[:,:,cols]
    block_apply!(S,B,F,Gin)
    rn = S.r; fill!(S.H1,0); fill!(S.H2,0)
    @timeit_debug "orthogonalization" begin
        compact_project!(S.Z,S.G,rn,n,p,S.H1,S.H2)
        Zf = @view S.Zf[1:rn * p,:]; pack!(Zf,S.Z,rn,p,b)
        bn, Rb = compact_block_qr!(Zf,b); bn == b || error("Block breakdown at n=$n: $bn/$b")
        fill!(S.Z,0); unpack!(S.Z,Zf,rn,p,b)
        @views S.Hb[1:n,cols] .= S.H1[1:n,:]
        @views S.Hb[n + 1:n + b,cols] .= Rb
    end
    copyto!(S.pendingG,S.Z)
    S.pending = true; S.napply += 1
    return nothing
end

"""
    promote_tail!(S::CORKState) -> Nothing

Promote the normalized pending residual into the active compact Arnoldi basis.

## Arguments
- `S::CORKState`:  state containing a pending residual block.

## Returns
- `Nothing`: The active dimension increases by `S.b`.
"""
function promote_tail!(S::CORKState)::Nothing
    S.pending || error("No pending tail")
    n = S.n; b = S.b; mdim = size(S.Hb, 2)
    n + b <= mdim || error("Reached full CORK Krylov dimension m=$mdim for matrix size N=$(S.N)")
    @views S.G[:,:,n + 1:n + b] .= 0
    @views S.G[1:S.r,:,n + 1:n + b] .= S.pendingG[1:S.r,:,:]
    S.n += b; S.pending = false
    return nothing
end

"""
    extend!(S::CORKState, B::Matrix{ComplexF64}, F, m::Int) -> Nothing

Extend the  factorization to compact Krylov dimension `m`, retaining
all existing Arnoldi vectors and leaving a fresh residual tail for Ritz tests.

## Arguments
- `S::CORKState`:  CORK state.
- `B::Matrix{ComplexF64}`: Vertically stacked Chebyshev coefficients.
- `F`: LU factorization of `P(0)`.
- `m::Int`: Requested compact Krylov dimension.

## Returns
- `Nothing`: `S` is extended in place.
"""
function extend!(S::CORKState, B::Matrix{ComplexF64}, F, m::Int)::Nothing
    mdim = size(S.Hb, 2)
    m % S.b == 0 || error("m must be divisible by block size")
    m <= mdim || error("Requested CORK dimension m=$m exceeds available dimension $mdim")
    m >= S.n || error("Cannot shrink CORK basis")
    while S.n < m
        S.pending || compute_tail!(S, B, F)
        promote_tail!(S)
    end
    compute_tail!(S, B, F)
    return nothing
end

################################################################################
# RITZ ROOTS
################################################################################

"""
    ritz_roots(S::CORKState, k0::Float64, Δpoly::Float64, m::Int; edge_tol::Float64=1e-8, imag_search_tol::Float64=1e-4) -> Tuple{Vector{Tuple{Float64,Float64,Float64}},Matrix{ComplexF64},Vector{Float64}}

Extract individual Ritz roots and their projected right eigenvectors from the
projected inverse linearization. Every projected eigenvalue is mapped
independently by `μ→t=1/μ→k=k₀+Δpoly*t`; nearby Ritz values are never merged,
averaged, or interpreted as physical multiplicities.

For a projected right eigenpair `Hv=μv`, the block-Arnoldi residual estimate is

    ρ=‖Htail*v‖/max(1,|μ|).

The returned Ritz-vector columns remain in exactly the same order as the
returned roots. Besides the roots of the `imag_search_tol` strip, the residuals
of every Ritz value in the guarded disk `|t|≤1+edge_tol` are returned,
regardless of `Im(k)`; an unconverged Ritz value with a large imaginary part
is then still visible to the caller.

## Arguments
- `S::CORKState`:  CORK state at dimension `m`.
- `k0::Float64`: Physical expansion center.
- `Δpoly::Float64`: Guarded polynomial half-width.
- `m::Int`: Active compact Krylov dimension.
- `edge_tol::Float64`: Tolerance on the normalized guarded interval.
- `imag_search_tol::Float64`: Loose imaginary strip used during discovery.

## Returns
- `Vector{Tuple{Float64,Float64,Float64}}`: Individual Ritz roots as `(Re(k),Im(k),ρ)`.
- `Matrix{ComplexF64}`: Corresponding projected right Ritz vectors.
- `Vector{Float64}`: Residual indicators of all Ritz values with `|t|≤1+edge_tol`.
"""
function ritz_roots(S::CORKState, k0::Float64, Δpoly::Float64, m::Int; edge_tol::Float64=1e-8, imag_search_tol::Float64=1e-4)::Tuple{Vector{Tuple{Float64,Float64,Float64}},Matrix{ComplexF64},Vector{Float64}}
    S.n == m || error("State dimension $(S.n) != requested m=$m")
    S.pending || error("Arnoldi tail missing")
    H = Matrix(@view S.Hb[1:m,1:m]); E = nothing
    @blas_multi_then_1 MAX_BLAS_THREADS begin
        E = eigen(H)
    end
    tail = @view S.Hb[m + 1:m + S.b,1:m]; roots = Tuple{Float64,Float64,Float64}[]; inds = Int[]; diskρ = Float64[]
    for j = eachindex(E.values)
        μ = E.values[j]; abs(μ) > 1e-14 || continue
        t = inv(μ); k = ComplexF64(k0 + Δpoly*t)
        in_disk = abs(t) <= 1 + edge_tol
        in_strip = -1 - edge_tol <= real(t) <= 1 + edge_tol && abs(imag(k)) <= imag_search_tol
        (in_disk || in_strip) || continue
        ρ = norm(tail*@view(E.vectors[:,j]))/max(1.0,abs(μ))
        in_disk && push!(diskρ,ρ)
        in_strip && (push!(roots,(real(k),imag(k),ρ)); push!(inds,j))
    end
    perm = sortperm(roots,by=x -> (x[1],x[2]))
    return roots[perm],Matrix{ComplexF64}(E.vectors[:,inds[perm]]),diskρ
end

"""
    reconstruct_cork_eigenvectors(S::CORKState, V::Matrix{ComplexF64}, m::Int) -> Matrix{ComplexF64}

Reconstruct physical Fredholm eigenvectors from projected CORK Ritz vectors.
For a projected Ritz vector `v`, the physical degree-zero component is

    u = U*G₀*v,

where `G₀` contains the degree-zero compact coordinates of the active CORK
basis. Each reconstructed vector is normalized to unit Euclidean norm.
...

## Arguments
- `S::CORKState`: Final  CORK state.
- `V::Matrix{ComplexF64}`: Projected Ritz vectors, one column per accepted root.
- `m::Int`: Final compact Krylov dimension.

## Returns
- `Matrix{ComplexF64}`: Normalized Fredholm eigenvectors, with column `j` corresponding to Ritz-vector column `j`.
"""
function reconstruct_cork_eigenvectors(S::CORKState, V::Matrix{ComplexF64}, m::Int)::Matrix{ComplexF64}
    size(V,1) == m || throw(DimensionMismatch("Ritz vectors have $(size(V,1)) rows but m=$m"))
    q = size(V,2); q == 0 && return zeros(ComplexF64,S.N,0)
    G0 = @view S.G[1:S.r,1,1:m]; U = @view S.U[:,1:S.r]
    C = zeros(ComplexF64,S.r,q); Ψ = zeros(ComplexF64,S.N,q)
    @blas_multi_then_1 MAX_BLAS_THREADS begin
        mul!(C,G0,V); mul!(Ψ,U,C)
    end
    @inbounds for j = 1:q
        nrm = norm(@view Ψ[:,j]); nrm > 0 || error("Zero reconstructed CORK eigenvector for column $j")
        @views Ψ[:,j] ./= nrm
    end
    return Ψ
end

################################################################################
# ADAPTIVE CONVERGENCE
################################################################################

"""
    adaptive_cork(B::Matrix{ComplexF64}, F, p::Int, N::Int; k0::Float64, Δ::Float64, Δpoly::Float64, block_size::Int=10, mdim::Int=floor(N/block_size)block_size, mstart::Int=200, mstep::Int=100, stable_checks::Int=2, imag_tol::Float64=1e-7, edge_tol::Float64=1e-8, res_tol::Float64=1e-8, stable_tol::Float64=1e-8, imag_search_tol::Float64=1e-4, eigenvectors::Bool=false)

Grow one  block-CORK factorization until every Ritz value that can belong to
the window has converged and the accepted spectrum in the requested interval
`[k₀-Δ,k₀+Δ]` is stable.

At each Krylov dimension, projected inverse-linearization eigenvalues are
mapped by

    μ → t=1/μ → k=k₀+Δpoly*t.

Let `D` be the set of Ritz values with `|t|≤1+edge_tol`, with no restriction on
`Im(k)`. The Krylov dimension is accepted when every element of `D` has a
projected CORK residual indicator `≤ res_tol` and the accepted spectrum has
remained unchanged to within `stable_tol` for `stable_checks` consecutive
Krylov dimensions, each of which also had every element of `D` converged. The
last condition matters because the count of unconverged Ritz values in `D` drops
to zero transiently once the Ritz values of the bulk of the linearization have left
the disk (about `p+2` block steps) and before a level near the window edge has
entered it (about `3p` steps); a single such dimension must not be accepted. Accepted roots are the elements of `D` in the requested
physical interval with `|Im(k)|≤imag_tol`. An empty accepted set is a valid
result once `D` has converged, so no estimate of the number of levels is
needed. The Krylov dimension grows in increments of `mstep`
up to `mdim`, by default the largest block-compatible dimension

    mdim = floor(N/block_size)block_size.

## Arguments
- `B::Matrix{ComplexF64}`: Vertically stacked Chebyshev coefficients `[B₀;...;Bₚ]`.
- `F`: LU factorization of `P(0)`.
- `p::Int`: Chebyshev polynomial degree.
- `N::Int`: Physical Fredholm matrix dimension.
- `k0::Float64`: Center of the requested physical interval.
- `Δ::Float64`: Half-width of the requested physical interval.
- `Δpoly::Float64`: Guarded polynomial half-width.
- `block_size::Int`: Block-Arnoldi block size.
- `mdim::Int`: Maximum compact Krylov dimension, divisible by `block_size`.
- `mstart::Int`: Initial compact Krylov dimension.
- `mstep::Int`: Krylov-dimension increment between convergence tests.
- `stable_checks::Int`: Number of consecutive stable spectra required.
- `imag_tol::Float64`: Final tolerance on `|Im(k)|`.
- `edge_tol::Float64`: Normalized tolerance used when extracting roots from the guarded polynomial interval.
- `res_tol::Float64`: Maximum projected CORK residual indicator for an accepted root.
- `stable_tol::Float64`: Maximum root displacement between consecutive accepted spectra.
- `imag_search_tol::Float64`: Loose imaginary strip used during Ritz discovery.
- `eigenvectors::Bool`: Whether to reconstruct physical Fredholm vectors after convergence.

## Returns
- `Tuple`: Final CORK state, accepted roots, optional physical vectors,
  requested Ritz roots, all guarded Ritz roots, requested edge roots, edge
  convergence flags, and final compact Krylov dimension.
"""
function adaptive_cork(B::Matrix{ComplexF64}, F, p::Int, N::Int; k0::Float64, Δ::Float64, Δpoly::Float64, block_size::Int = 10, mdim::Int = (N ÷ block_size) * block_size, mstart::Int = 200, mstep::Int = 100, stable_checks::Int = 2, imag_tol::Float64 = 1e-7, edge_tol::Float64 = 1e-8, res_tol::Float64 = 1e-8, stable_tol::Float64 = 1e-8, imag_search_tol::Float64 = 1e-4, eigenvectors::Bool = false)
    mstart % block_size == 0 || error("mstart must be divisible by block_size")
    mstep % block_size == 0 || error("mstep must be divisible by block_size")
    S = init_cork(B, p, N; block_size, mdim); mdim = size(S.Hb, 2); m = min(mstart, mdim)
    kmin = k0 - Δ; kmax = k0 + Δ; prev = Tuple{Float64,Float64,Float64}[]; have_prev = false; nstable = 0
    @debug "CORK adaptive iteration" maxlog=1 kmin kmax mstart mstep mdim
    while true
        @timeit_debug "extend" extend!(S, B, F, m)
        @timeit_debug "ritz_roots" begin
            allroots, Vall, diskρ = ritz_roots(S, k0, Δpoly, m; edge_tol = edge_tol, imag_search_tol = imag_search_tol)
        end
        requested_inds = findall(x -> kmin <= x[1] <= kmax, allroots)
        requested = allroots[requested_inds]; Vrequested = @view Vall[:,requested_inds]
        phys_inds = findall(x -> abs(x[2]) <= imag_tol && x[3] <= res_tol, requested)
        phys = requested[phys_inds]; Vphys = @view Vrequested[:,phys_inds]; ks = copy(phys)
        edges = (isempty(requested) ? nothing : first(requested), isempty(requested) ? nothing : last(requested))
        edge_good = (edges[1] !== nothing && abs(edges[1][2]) <= imag_tol && edges[1][3] <= res_tol, edges[2] !== nothing && abs(edges[2][2]) <= imag_tol && edges[2][3] <= res_tol)
        nunconverged = count(>(res_tol), diskρ); disk_ok = nunconverged == 0
        if have_prev && isempty(prev) && isempty(ks)
            drift = 0.0
        elseif have_prev && length(prev) == length(ks) && !isempty(ks)
            drift = maximum(abs(complex(ks[i][1], ks[i][2]) - complex(prev[i][1], prev[i][2])) for i = eachindex(ks))
        else
            drift = Inf
        end
        nstable = isfinite(drift) && drift <= stable_tol ? nstable + 1 : 0
        converged = nstable >= stable_checks && disk_ok
        maxρ = maximum(diskρ; init = 0.0)
        status = !disk_ok ? "FAIL" : isempty(ks) ? "EMPTY" : "PASS"
        @debug "CORK Krylov step" maxlog=1 m mdim rank=S.r ritz=length(requested) converged=length(phys) states=length(ks) disk_ritz=length(diskρ) unconverged=nunconverged max_residual=maxρ drift nstable stable_checks status applies=S.napply
        if converged
            Ψ = nothing
            if eigenvectors
                @timeit_debug "eigenvector_reconstruction" begin
                    Ψ = reconstruct_cork_eigenvectors(S, Matrix{ComplexF64}(Vphys), m)
                end
            end
            return S, ks, Ψ, requested, allroots, edges, edge_good, m
        end
        if m == mdim
            max_im = maximum(x -> abs(x[2]), requested; init = 0.0)
            error("Reached full CORK Krylov dimension m=$mdim for matrix size N=$N without a stable requested spectrum ($nunconverged of $(length(diskρ)) Ritz values inside the window disk have a residual above res_tol = $res_tol (largest $maxρ), $(length(requested)) Ritz roots in the window, $(length(phys)) accepted, max |Im k| = $max_im vs imag_tol = $imag_tol). The boundary discretization is too coarse for the window (increase `ppw`/`min_pts` of the kernel; roots shifted off the real axis by more than `imag_tol` are rejected) or the window holds too many levels (narrow it or lower `Rmax`/`nlevels`).")
        end
        prev = copy(ks); have_prev = disk_ok; m = min(m + mstep, mdim)
    end
end

################################################################################
# SOLVER AND PUBLIC API
################################################################################

struct CORKSolver{T<:Real,K<:SweepBIMSolver} <: AcceleratedBIMSolver
    kernel::K
    p::Int
    guard::T
    nlevels::T
    Rmax::T
    block_size::Int
    mstart::Int
    mstep::Int
    stable_checks::Int
    imag_tol::T
    edge_tol::T
    res_tol::T
    stable_tol::T
    imag_search_tol::T
    states::Symbol
    taylor_tol::T
end

"""
    CORKSolver(kernel::K; p::Int=12, guard::Real=0.05, nlevels::Real=100, Rmax::Real=0.6, block_size::Int=10, mstart::Int=block_size*ceil(Int,5.0nlevels/block_size), mstep::Int=block_size*ceil(Int,50/block_size), stable_checks::Int=1, imag_tol::Real=1e-4, edge_tol::Real=1e-8, res_tol::Real=1e-10, stable_tol::Real=1e-9, imag_search_tol::Real=1e-4, states::Union{Nothing,Symbol}=nothing, eigenvectors::Union{Nothing,Bool}=nothing, taylor_tol::Real=3e-10) where {K<:SweepBIMSolver}

Construct a Chebyshev-CORK eigensolver for a BIM Fredholm nonlinear
eigenvalue problem `A(k)u=0`.

For a requested physical interval with center `k₀` and half-width `Δ`, the
BIM operator is approximated by a degree-`p` Chebyshev matrix polynomial on
the guarded interval

    Δpoly = (1 + guard)Δ.

CORK applies a compact block-Arnoldi iteration to the inverse Chebyshev
linearization at `t=0`, reusing a single LU factorization of `P(0)`. The
Krylov dimension is increased adaptively until every Ritz value inside the
window disk has converged and the accepted spectrum is stable. A spectrum, an
empty one included, needs two consecutive converged Krylov dimensions, because a
level near the window edge appears among the Ritz values only after about `3p`
steps. The dimension limit is the matrix size `N`, extended by
[`cork_krylov_dim`](@ref) for the small matrices of symmetry-reduced kernels.

For multi-window spectrum calculations, `nlevels` controls the target number
of physical levels per Weyl window and `Rmax` limits the requested half-width
of each window.

## Arguments
- `kernel::K`: DLP, CFIE, or composite BIM solver defining the Fredholm operator.

## Keyword Arguments
- `p::Int=12`: Degree of the Chebyshev matrix polynomial.
- `guard::Real=0.05`: Relative enlargement of the requested interval used for polynomial construction and Ritz discovery.
- `nlevels::Real=100`: Target number of physical levels per spectral window; fractional values give narrower windows.
- `Rmax::Real=0.6`: Maximum requested half-width `Δ` of a spectral window.
- `block_size::Int=10`: Block-Arnoldi block size.
- `mstart::Int=block_size*ceil(Int,5.0nlevels/block_size)`: Initial compact Krylov dimension.
- `mstep::Int=block_size*ceil(Int,50/block_size)`: Krylov-dimension increment between convergence tests.
- `stable_checks::Int=1`: Number of consecutive stable accepted spectra required.
- `imag_tol::Real=1e-4`: Final tolerance on `|Im(k)|` for accepted roots.
- `edge_tol::Real=1e-8`: Normalized tolerance used when extracting Ritz roots from the guarded polynomial interval.
- `res_tol::Real=1e-10`: Maximum projected CORK residual indicator for accepted roots.
- `stable_tol::Real=1e-9`: Maximum root displacement allowed between consecutive accepted spectra.
- `imag_search_tol::Real=1e-4`: Loose imaginary strip used during Ritz discovery.
- `states::Union{Nothing,Symbol}=nothing`: What `compute_spectrum` stores: `:none`, `:vectors` or `:boundary`. `nothing` selects `:none`.
- `eigenvectors::Union{Nothing,Bool}=nothing`: Alias of `states`: `true` gives `:vectors`, `false` gives `:none`. Not combinable with `states`.
- `taylor_tol::Real=3e-10`: Maximum relative polynomial-validation error used by `compute_spectrum` when tuning the polynomial degree `p`.

## Returns
- `CORKSolver`: Configured Chebyshev-CORK solver.
"""
function CORKSolver(kernel::K; p::Int=12, guard::Real=0.05, nlevels::Real=100, Rmax::Real=0.6, block_size::Int=10, mstart::Int=block_size*ceil(Int,5.0nlevels/block_size), mstep::Int=block_size*ceil(Int,50/block_size), stable_checks::Int=1, imag_tol::Real=1e-4, edge_tol::Real=1e-8, res_tol::Real=1e-10, stable_tol::Real=1e-9, imag_search_tol::Real=1e-4, states::Union{Nothing,Symbol}=nothing, eigenvectors::Union{Nothing,Bool}=nothing, taylor_tol::Real=3e-10) where {K<:SweepBIMSolver}
    st = _resolve_states(CORKSolver, states, eigenvectors, :none)
    T = _bim_numeric_type(kernel)
    T === Float64 || throw(ArgumentError("CORKSolver currently requires a Float64 BIM kernel"))
    nlevels > 0 || throw(ArgumentError("nlevels must be positive; received nlevels=$nlevels"))
    mstart % block_size == 0 || throw(ArgumentError("mstart must be divisible by block_size"))
    mstep % block_size == 0 || throw(ArgumentError("mstep must be divisible by block_size"))
    return CORKSolver{T,K}(kernel,p,T(guard),T(nlevels),T(Rmax),block_size,mstart,mstep,stable_checks,T(imag_tol),T(edge_tol),T(res_tol),T(stable_tol),T(imag_search_tol),st,T(taylor_tol))
end

_bim_numeric_type(::CORKSolver{T}) where {T} = T

# Delegate boundary discretization to the wrapped BIM solver.
evaluate_points(solver::CORKSolver, billiard::Bi, k) where {Bi<:AbsBilliard} = evaluate_points(solver.kernel, billiard, k)

# Smallest polynomial degree `p >= max(solver.p, ceil(sqrt(block_size)))` (raised until the validation error is below `taylor_tol`, else lowered while it stays below) on the first window.
function _tune_cork_degree(solver::CORKSolver, pts, k0, Δpoly; multithreaded::Bool=true)::Int
    pmin = max(2, ceil(Int, sqrt(solver.block_size))); p = max(solver.p, pmin)
    refs = cork_validation_references(solver.kernel, pts, Float64(k0), Float64(Δpoly); multithreaded)
    P, _ = build_cork_polynomial(solver.kernel, pts, Float64(k0), Float64(Δpoly), p; multithreaded)
    err = validate_polynomial(solver.kernel, pts, P; multithreaded, references=refs)
    if err > solver.taylor_tol
        while err > solver.taylor_tol
            p += 1
            P, _ = build_cork_polynomial(solver.kernel, pts, Float64(k0), Float64(Δpoly), p; multithreaded)
            err = validate_polynomial(solver.kernel, pts, P; multithreaded, references=refs)
        end
    else
        while p > pmin
            P1, _ = build_cork_polynomial(solver.kernel, pts, Float64(k0), Float64(Δpoly), p-1; multithreaded)
            err1 = validate_polynomial(solver.kernel, pts, P1; multithreaded, references=refs)
            err1 > solver.taylor_tol && break
            p -= 1; err = err1
        end
    end
    @debug "CORK polynomial degree tuned" maxlog=1 p_initial=solver.p p_final=p validation_error=err tolerance=solver.taylor_tol
    return p
end

# Root `x = Re k` belongs to window `[a, b)` (closed at `k2` for the last window) and to `[k1, k2]`.
@inline _cork_owned(x, a, b, islast::Bool, k1, k2)::Bool = a <= x && (islast ? x <= k2 : x < b) && k1 <= x

# Compact kernel name used only by debug diagnostics.
@inline _cork_kernel_name(solver)::String = solver isa DoubleLayerPotentialSolver ? "DLP" : solver isa CombinedFieldIntegralEquationSolver ? "CFIE" : solver isa CompositeBIMSolver ? "CompositeBIM" : string(typeof(solver))

# Left vectors of the roots `ks` (tuples `(Re k, Im k, ρ)`) from the polynomial. The polynomial residual `‖P(t)ᴴy‖` of a sample of levels is
# checked against `tol`; if it fails, every vector is recomputed on the kernel matrix `A(k)`.
function _cork_left_vectors(solver::CORKSolver, pts, P::CORKPolynomial, ks; multithreaded::Bool=true, tol::Float64=1e-6, nsample::Int=5)
    kc = ComplexF64[complex(x[1], x[2]) for x in ks]; n = length(kc)
    n == 0 && return zeros(ComplexF64, P.N, 0)
    Y = @timeit_debug "left_vectors" cork_left_vectors(P, kc)
    idx = unique(round.(Int, range(1, n; length=min(n, nsample))))
    res = cork_left_residuals(P, kc, Y, idx)
    maximum(res) <= tol && return Y
    @warn "CORK left vectors: polynomial residual $(maximum(res)) above $tol in a sample of $(length(idx)) of $n levels; recomputing the window on the kernel matrix"
    return _posthoc_left_vectors(solver.kernel, pts, real.(kc); multithreaded)
end

"""
    _cork_solve_core(solver::CORKSolver, pts, k0, dk; multithreaded::Bool=true, eigenvectors::Bool=solver.states === :vectors, p::Int=solver.p)

Execute the complete Chebyshev-CORK pipeline on the interval `[k₀-dk/2,k₀+dk/2]`.

## Arguments
- `solver::CORKSolver`: Configured CORK eigensolver.
- `pts`: Boundary discretization at the expansion center.
- `k0`: Center of the requested physical interval.
- `dk`: Full width of the requested physical interval.
- `multithreaded::Bool`: Whether polynomial assembly and direct validation matrices use Julia threading.
- `eigenvectors::Bool = solver.states === :vectors`: Whether to reconstruct final physical Fredholm vectors.
- `p::Int = solver.p`: Polynomial degree for the Chebyshev-CORK expansion.
- `side::Symbol = :right`: `:left` returns left null vectors `yᴴP(t)=0` instead of right vectors (needs `eigenvectors = true`). The roots come from the right Krylov run in both cases; the left vectors follow from the stored polynomial by [`cork_left_vectors`](@ref) and are validated with [`cork_left_residuals`](@ref) on a sample of levels, with a recomputation on the kernel matrix on failure.

## Returns
- `Tuple`: Chebyshev polynomial, final CORK state, accepted roots, optional
  physical vectors, requested Ritz roots, all guarded Ritz roots, requested
  edge roots, edge convergence flags, and final compact Krylov dimension.
"""
function _cork_solve_core(solver::CORKSolver, pts, k0, dk; multithreaded::Bool=true, eigenvectors::Bool=solver.states === :vectors, p::Int=solver.p, side::Symbol=:right)
    side in (:right, :left) || throw(ArgumentError("side must be :right or :left; received $side"))
    side === :left && !eigenvectors && throw(ArgumentError("side = :left computes left vectors; pass eigenvectors = true"))
    k0f = Float64(k0); Δ = Float64(dk)/2; Δpoly = Δ*(1+solver.guard)
    @timeit_debug "cork_solve_core" begin
        @debug "CORK solve" maxlog=1 k0=k0f dk p guard=solver.guard npts=length(pts.xy)
        @timeit_debug "CORK polynomial construction" begin
            P, _ = build_cork_polynomial(solver.kernel, pts, k0f, Δpoly, p; multithreaded)
        end
        @debug "CORK polynomial" maxlog=1 N=P.N p B_GiB=Base.summarysize(P.B)/2^30 reduction=length(pts.xy)/P.N
        @timeit_debug "get_A0" begin
            A0 = get_A0(P.B, P.N, p)
        end
        @timeit_debug "lu_P0" begin
            F = nothing
            @blas_multi_then_1 MAX_BLAS_THREADS begin
                F = lu(A0)
            end
        end
        S, ks, Ψ, requested, allroots, edge_roots, edge_good, mfinal = adaptive_cork(P.B, F, p, P.N; k0=k0f, Δ=Δ, Δpoly=Δpoly, block_size=solver.block_size, mdim=cork_krylov_dim(P.N, p, solver.block_size, solver.mstep), mstart=solver.mstart, mstep=solver.mstep, stable_checks=solver.stable_checks, imag_tol=solver.imag_tol, edge_tol=solver.edge_tol, res_tol=solver.res_tol, stable_tol=solver.stable_tol, imag_search_tol=solver.imag_search_tol, eigenvectors=eigenvectors && side === :right)
        if side === :left
            Ψ = _cork_left_vectors(solver, pts, P, ks; multithreaded)
        end
        @debug "CORK solve finished" maxlog=1 krylov_dim=mfinal rank=S.r napply=S.napply nroots=length(ks)
        (P, S, ks, Ψ, requested, allroots, edge_roots, edge_good, mfinal)
    end
end

"""
    solve(solver::CORKSolver, pts::BoundaryPoints, k0, dk; multithreaded::Bool=true, p::Int=solver.p)

Compute the accepted CORK roots in `[k₀-dk/2,k₀+dk/2]` using an existing
boundary discretization.

## Arguments
- `solver::CORKSolver`: Configured CORK eigensolver.
- `pts::BoundaryPoints`: Boundary discretization at the expansion center.
- `k0`: Center of the requested physical interval.
- `dk`: Full width of the requested physical interval.
- `multithreaded::Bool`: Whether polynomial assembly uses Julia threads.
- `p::Int = solver.p`: Polynomial degree for the Chebyshev-CORK expansion.

## Returns
- `Vector{ComplexF64}`: Accepted physical wavenumbers.
- `Vector{Float64}`: Corresponding projected CORK residual indicators.
"""
function solve(solver::CORKSolver, pts::BoundaryPoints, k0, dk; multithreaded::Bool=true, p::Int=solver.p)
    λ, ts, _ = _cork_solve(solver, pts, k0, dk; multithreaded, p)
    return λ, ts
end

function _cork_solve(solver::CORKSolver, pts::BoundaryPoints, k0, dk; multithreaded::Bool=true, p::Int=solver.p, vectors::Bool=false, side::Symbol=:right)
    P, S, ks, Ψ, requested, allroots, edge_roots, edge_good, mfinal = _cork_solve_core(solver, pts, k0, dk; multithreaded, eigenvectors=vectors || solver.states === :vectors, p, side)
    λ = ComplexF64[complex(x[1],x[2]) for x in ks]; ts = Float64[x[3] for x in ks]
    return λ, ts, Ψ
end

"""
    solve_vectors(solver::CORKSolver, pts::BoundaryPoints, k0, dk; multithreaded::Bool=true, p::Int=solver.p)

Compute the accepted CORK roots and their corresponding layer densities in
`[k₀-dk/2,k₀+dk/2]`.

## Arguments
- `solver::CORKSolver`: Configured CORK eigensolver.
- `pts::BoundaryPoints`: Boundary discretization at the expansion center.
- `k0`: Center of the requested physical interval.
- `dk`: Full width of the requested physical interval.
- `multithreaded::Bool=true`: Whether polynomial assembly uses Julia threads.
- `p::Int = solver.p`: Polynomial degree for the Chebyshev-CORK expansion.

## Returns
- `Vector{ComplexF64}`: Accepted physical wavenumbers.
- `Vector{Float64}`: Corresponding projected CORK residual indicators.
- `Matrix{ComplexF64}`: Corresponding layer densities stored column-wise.
"""
function solve_vectors(solver::CORKSolver, pts::BoundaryPoints, k0, dk; multithreaded::Bool=true, p::Int=solver.p)
    λ, ts, Ψ = _cork_solve(solver, pts, k0, dk; multithreaded, p, vectors=true)
    return λ, ts, Ψ
end

# Levels that the Chebyshev polynomial cannot resolve are dropped without any signal. Compare the number of accepted roots in
# `[k1,k2]` with the Weyl count (area, perimeter and corner terms) and warn on a large deficit. The tolerance
# `max(0.3N, 3)` leaves room for Weyl fluctuations, so this is a warning and not an error.
function _cork_warn_if_incomplete(solver::CORKSolver, billiard::AbsBilliard, nfound::Integer, k1, k2)
    fundamental_only = solver.kernel.symmetry !== nothing
    expected = state_at_k(k2, billiard; fundamental_only) - state_at_k(k1, billiard; fundamental_only)
    deficit = expected - nfound
    if deficit > max(0.3 * expected, 3.0)
        @warn "CORK returned $nfound levels in [$k1, $k2] but the Weyl law predicts about $(round(expected; digits=1)); the spectrum is probably incomplete. Increase the polynomial degree `p` (direct `solve_spectrum` uses a fixed `p`, `compute_spectrum` tunes it), narrow the window, or increase `ppw`/`min_pts` of the kernel."
    end
    return nothing
end

"""
    solve_wavenumber(solver::CORKSolver, billiard::Bi, k, dk; multithreaded::Bool=true) where {Bi<:AbsBilliard}

Find the accepted CORK eigenvalue nearest `k` in `[k-dk/2,k+dk/2]`.

## Arguments
- `solver::CORKSolver`: Configured CORK eigensolver.
- `billiard::Bi`: Billiard geometry.
- `k`: Target and polynomial expansion center.
- `dk`: Full requested spectral width.
- `multithreaded::Bool`: Whether polynomial assembly uses Julia threads.

## Returns
- `Tuple{ComplexF64,Float64}`: Nearest accepted wavenumber and its residual, or `(nothing, nothing)` if none was found.
"""
function solve_wavenumber(solver::CORKSolver, billiard::Bi, k, dk; multithreaded::Bool=true) where {Bi<:AbsBilliard}
    pts = evaluate_points(solver, billiard, k); ks, ts, _ = _cork_solve(solver, pts, k, dk; multithreaded)
    isempty(ks) && return nothing, nothing
    idx = findmin(abs.(ks .- k))[2]
    return ks[idx], ts[idx]
end

"""
    solve_spectrum(solver::CORKSolver, billiard::Bi, k, dk; multithreaded::Bool=true) where {Bi<:AbsBilliard}

Compute the complete accepted CORK spectrum in `[k-dk/2,k+dk/2]`,
constructing boundary points at the expansion center `k`.

Each accepted projected Ritz root is returned individually; nearby roots are
not merged or expanded according to an inferred multiplicity.

The Chebyshev polynomial has the fixed degree `solver.p` over the whole window,
so windows much wider than a few mean level spacings per unit of `p` silently
lose levels. A warning is emitted when the number of accepted roots falls
well below the Weyl-law prediction; use [`compute_spectrum`](@ref) (which
splits the range into windows and tunes `p`) for wide ranges.

## Arguments
- `solver::CORKSolver`: Configured CORK eigensolver.
- `billiard::Bi`: Billiard geometry.
- `k`: Requested interval and polynomial expansion center.
- `dk`: Full requested spectral width.
- `multithreaded::Bool`: Whether polynomial assembly uses Julia threads.

## Returns
- `Tuple{Vector{ComplexF64},Vector{Float64}}`: Accepted wavenumbers and their
  CORK residual estimates.
"""
function solve_spectrum(solver::CORKSolver, billiard::Bi, k, dk; multithreaded::Bool=true) where {Bi<:AbsBilliard}
    pts = evaluate_points(solver, billiard, k)
    ks, ts, _ = _cork_solve(solver, pts, k, dk; multithreaded)
    _cork_warn_if_incomplete(solver, billiard, length(ks), k - dk / 2, k + dk / 2)
    return ks, ts
end