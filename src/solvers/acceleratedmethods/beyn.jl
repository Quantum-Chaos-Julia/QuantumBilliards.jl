################################################################################
# BEYN CONTOUR-INTEGRAL NONLINEAR EIGENSOLVER
#
# We seek nonlinear eigenpairs
#
#     A(k)u = 0,
#
# where A(k) is the boundary-integral Fredholm matrix. For a closed contour Γ
# enclosing the desired eigenvalues, Beyn's method forms the moments
#
#     A₀ = (1/2πi) ∮Γ A(z)⁻¹ V dz,
#     A₁ = (1/2πi) ∮Γ z A(z)⁻¹ V dz,
#
# with a random probing matrix V. For the circular contour
#
#     z(θ) = k₀ + R exp(iθ),
#
# the trapezoidal rule gives
#
#     A₀ ≈ Σⱼ wⱼ A(zⱼ)⁻¹V,
#     A₁ ≈ Σⱼ wⱼ zⱼ A(zⱼ)⁻¹V,
#     wⱼ = (R/nq) exp(iθⱼ).
#
# If A₀ = UΣW*, its numerical rank r determines the reduced matrix
#
#     B = Uᵣ* A₁ Wᵣ Σᵣ⁻¹.
#
# The eigenvalues of B approximate the nonlinear eigenvalues k inside Γ, while
# the corresponding layer densities are reconstructed as
#
#     X = UᵣY,
#
# where Y contains the eigenvectors of B. Candidates are validated using
#
#     ||A(k)x|| < res_tol.
#
# For closed billiards the exact spectrum is real. In a multi-window sweep we
# therefore sort projected roots globally by decreasing |Im(k)| and residual-
# check the most suspicious roots first. After `imag_k_pad` consecutive roots
# pass the residual test, the remaining roots closer to the real axis are
# accepted without constructing additional residual matrices.
#
# Weyl's leading term determines approximately m states per contour,
#
#     N(k) ≈ A k²/(4π),
#
# while `Rmax` limits the maximum contour radius.
################################################################################

"""
    BeynSolver{T,K} <: AcceleratedBIMSolver

Contour-integral nonlinear eigensolver based on Beyn's method.

The solver computes solutions of `A(k)u = 0` from contour moments on circular
contours. Matrix construction uses the analytic Taylor-Horner backend by
default, the radial-Chebyshev backend when `use_chebyshev=true`, or direct
construction. The solver is immutable; [`with_params`](@ref) returns a copy with
selected fields replaced.
Multi-window spectrum calculations additionally support a global imaginary-`k`
screening strategy which residual-checks roots in decreasing `abs(imag(k))`
order and terminates after a prescribed sequence of residual-good roots.

## Fields
* `kernel::K`: Boundary-integral solver defining `A(k)`.
* `nlevels::T`: Target number of states per Weyl window (may be fractional).
* `nq::Int`: Number of contour quadrature nodes.
* `r::Int`: Initial random probing rank.
* `Rmax::T`: Maximum contour radius in spectrum sweeps.
* `svd_tol::T`: Numerical-rank threshold for the zeroth contour moment.
* `res_tol::T`: Nonlinear residual threshold as a state - keep check.
* `auto_discard_spurious::Bool`: Discard roots failing residual validation.
* `use_taylor::Bool`: Use Fredholm matrix via Taylor expansion.
* `taylor_degree::Int`: Taylor degree used by the analytic Taylor-Horner backend.
* `taylor_tol::T`: Tolerance for the Taylor expansion.
* `use_chebyshev::Bool`: Use Chebyshev-accelerated matrix construction.
* `cheb_config::ChebyshevConfig{T}`: Chebyshev interpolation configuration.
* `imag_k_check::Bool`: Enable global imaginary-`k` screening. In production should be true.
* `imag_k_pad::Int`: Consecutive good roots required before stopping if imaginary-`k` screening is enabled.
* `imag_k_group_size::Int`: Maximum residual-check batch size for imaginary-`k` screening. 
* `states::Symbol`: What `compute_spectrum` stores: `:none` (levels only), `:vectors` (layer densities) or `:boundary` (boundary normal-derivative states).
"""
struct BeynSolver{T<:Real,K<:SweepBIMSolver} <: AcceleratedBIMSolver
    kernel::K
    nlevels::T
    nq::Int
    r::Int
    Rmax::T
    svd_tol::T
    res_tol::T
    auto_discard_spurious::Bool
    use_taylor::Bool
    taylor_degree::Int
    taylor_tol::T
    use_chebyshev::Bool
    cheb_config::ChebyshevConfig{T}
    imag_k_check::Bool
    imag_k_pad::Int
    imag_k_group_size::Int
    states::Symbol
end

"""
    BeynSolver(kernel::K; nlevels::Real=100, nq::Int=40, r::Int=200, Rmax::Real=0.5, svd_tol::Real=1e-11, res_tol::Real=1e-8, auto_discard_spurious::Bool=true, use_taylor::Bool=true, taylor_degree::Int=14, taylor_tol::Real=1e-12, use_chebyshev::Bool=false, cheb_config::Union{Nothing,ChebyshevConfig}=nothing, imag_k_check::Bool=true, imag_k_pad::Int=20, imag_k_group_size::Int=20, states::Union{Nothing,Symbol}=nothing, eigenvectors::Union{Nothing,Bool}=nothing)

Construct a Beyn nonlinear eigensolver.

Single-contour calls through `solve` and `solve_vectors` perform exhaustive
nonlinear-residual validation. Multi-window `compute_spectrum` calculations uses
imaginary-`k` screening by default to verify the spectrum integrity.

## Arguments
* `kernel::K`: Boundary-integral solver defining the nonlinear matrix `A(k)`.

## Keyword Arguments
* `nlevels::Real=100`: Target number of states per Weyl window; fractional values give windows narrower than one mean level spacing.
* `nq::Int=40`: Number of contour quadrature nodes.
* `r::Int=200`: Initial random probing rank.
* `Rmax::Real=0.5`: Maximum contour radius in spectrum sweeps.
* `svd_tol::Real=1e-11`: Numerical-rank threshold for the zeroth contour moment.
* `res_tol::Real=1e-8`: Nonlinear residual threshold.
* `auto_discard_spurious::Bool=true`: Discard roots failing residual validation.
* `use_taylor::Bool=true`: Use Fredholm matrix via Taylor expansion.
* `taylor_degree::Int=14`: Taylor degree used by the analytic Taylor-Horner backend.
* `taylor_tol::Real=1e-12`: Tolerance for the Taylor expansion.
* `use_chebyshev::Bool=false`: Use Chebyshev-accelerated matrix construction.
* `cheb_config::Union{Nothing,ChebyshevConfig}=nothing`: Chebyshev configuration. If `nothing`, `ChebyshevConfig(T)` defaults are used.
* `imag_k_check::Bool=true`: Enable imaginary-`k` screening in `compute_spectrum`. Should always be used in production runs to verify spectrum integrity.
* `imag_k_pad::Int=20`: Consecutive residual-good roots required before stopping. Only applies when `imag_k_check` is enabled.
* `imag_k_group_size::Int=20`: Maximum residual-check batch size. Only applies when `imag_k_check` is enabled.
* `states::Union{Nothing,Symbol}=nothing`: What `compute_spectrum` stores: `:none`, `:vectors` or `:boundary`. `nothing` selects `:vectors`.
* `eigenvectors::Union{Nothing,Bool}=nothing`: Alias of `states`: `true` gives `:vectors`, `false` gives `:none`. Not combinable with `states`.

## Returns
* `BeynSolver{T,K}`: Configured Beyn solver.
"""
function BeynSolver(kernel::K; nlevels::Real=100, nq::Int=40, r::Int=200, Rmax::Real=0.5, svd_tol::Real=1e-11, res_tol::Real=1e-8, auto_discard_spurious::Bool=true, use_taylor::Bool=true, taylor_degree::Int=14, taylor_tol::Real=1e-12, use_chebyshev::Bool=false, cheb_config::Union{Nothing,ChebyshevConfig}=nothing, imag_k_check::Bool=true, imag_k_pad::Int=20, imag_k_group_size::Int=20, states::Union{Nothing,Symbol}=nothing, eigenvectors::Union{Nothing,Bool}=nothing) where {K<:SweepBIMSolver}
    st = _resolve_states(BeynSolver, states, eigenvectors, :vectors)
    T = _bim_numeric_type(kernel); cfg = cheb_config === nothing ? ChebyshevConfig(T) : cheb_config
    return BeynSolver{T,K}(kernel, T(nlevels), nq, r, T(Rmax), T(svd_tol), T(res_tol), auto_discard_spurious, use_taylor, taylor_degree, T(taylor_tol), use_chebyshev, cfg, imag_k_check, imag_k_pad, imag_k_group_size, st)
end

_bim_numeric_type(::BeynSolver{T}) where {T} = T

"""
    weyl_window_width(billiard, k, nlevels; fundamental_only=false)

Width `dk` of the window starting at `k` that contains approximately `nlevels` levels
according to the leading Weyl law, i.e. `sqrt(k^2 + 4π*nlevels/A) - k`.

## Arguments
* `billiard::Bi`: Billiard geometry.
* `k::T`: Lower wavenumber.
* `nlevels::Real`: Target number of levels in the window.

## Keyword Arguments
* `fundamental_only::Bool=false`: Use the fundamental-domain area instead of the full area.

## Returns
* `T`: Window width.
"""
@inline function weyl_window_width(billiard::Bi, k::T, nlevels::Real; fundamental_only::Bool=false) where {T<:Real,Bi<:AbsBilliard}
    A = fundamental_only ? fundamental_area(billiard) : area(billiard)
    return sqrt(k^2+T(4pi*nlevels/A))-k
end

"""
    plan_weyl_windows(billiard::Bi, k1::T, k2::T; nlevels::Real=10, Rmax::Real=1.0, fundamental_only::Bool=false)

Partition `[k1,k2]` into adjacent spectral windows containing approximately
`nlevels` states according to the leading Weyl law.

## Arguments
* `billiard::Bi`: Billiard geometry.
* `k1::T`: Lower spectral endpoint.
* `k2::T`: Upper spectral endpoint.

## Keyword Arguments
* `nlevels::Real=10`: Approximate number of states per window.
* `Rmax::Real=1.0`: Maximum contour radius.
* `fundamental_only::Bool=false`: Use the desymmetrized fundamental-domain area (Dirichlet walls).

## Returns
* `Vector{Tuple{T,T}}`: Adjacent spectral intervals `(kL,kR)`.
"""
function plan_weyl_windows(billiard::Bi, k1::T, k2::T; nlevels::Real=10, Rmax::Real=1.0, fundamental_only::Bool=false) where {T<:Real,Bi<:AbsBilliard}
    k2 > k1 || return Tuple{T,T}[]; nlevels > 0 || throw(ArgumentError("nlevels must be positive; received nlevels=$nlevels")); Rmax > 0 || throw(ArgumentError("Rmax must be positive; received Rmax=$Rmax"))
    intervals = Tuple{T,T}[]; maxwidth = T(2Rmax); k = k1
    while k < k2
        dk = min(weyl_window_width(billiard, k, nlevels; fundamental_only), maxwidth, k2-k); dk > zero(T) || throw(ArgumentError("Weyl window width vanished at k=$k"))
        kr = k+dk; push!(intervals, (k, kr)); k = kr
    end
    return intervals
end

"""
    beyn_disks_from_windows(intervals)

Convert real spectral windows into the contour disks used by Beyn's method: the
center is the window midpoint and the radius is half the window width.

## Arguments
* `intervals::Vector{Tuple{T,T}}`: Windows `(kL, kR)`.

## Returns
* `Tuple{Vector{Complex{T}},Vector{T}}`: Disk centers and radii.
"""
function beyn_disks_from_windows(intervals::Vector{Tuple{T,T}}) where {T<:Real}
    k0 = Vector{Complex{T}}(undef, length(intervals)); R = Vector{T}(undef, length(intervals))
    @inbounds for (i, (kL, kR)) in pairs(intervals)
        k0[i] = complex((kL+kR)/2); R[i] = (kR-kL)/2
    end
    return k0, R
end

"""
    beyn_buffer_matrices(::Type{T}, N, r, rng)

Allocate the work matrices of Beyn's method: a random probing matrix `V` of size
`N`×`r` drawn from `rng`, and the buffers `X`, `A0`, `A1` of the same size.

## Arguments
* `T`: Real element type.
* `N::Int`: Matrix dimension of the Fredholm operator.
* `r::Int`: Number of probing columns.
* `rng`: Random number generator.

## Returns
* `NTuple{4,Matrix{Complex{T}}}`: `(V, X, A0, A1)`.
"""
function beyn_buffer_matrices(::Type{T}, N::Int, r::Int, rng) where {T<:Real}
    V = randn(rng, Complex{T}, N, r); X = similar(V); A0 = zeros(Complex{T}, N, r); A1 = zeros(Complex{T}, N, r)
    return V, X, A0, A1
end

function tune_cheb_config(cs::DoubleLayerPotentialSolver, pts::BoundaryPoints, k, cfg::ChebyshevConfig)
    z = ComplexF64[ComplexF64(k)]; G = boundary_geom_cache(pts, _is_nontrivial_dlp_grading(pts))
    rmin, rmax = _cheb_geom_rminmax(G, z)
    _, _, tuned = tune_dlp_cheb_plans(rmin, rmax, z, cfg)
    return ChebyshevConfig(_bim_numeric_type(cs); n_panels_h=tuned.n_panels_h, M_h=tuned.M_h, n_panels_j=tuned.n_panels_j, M_j=tuned.M_j, tol=tuned.tol, max_iter=tuned.max_iter, sampling_points=tuned.sampling_points, grow_panels=tuned.grow_panels, grow_M=tuned.grow_M, param_strategy=:manual)
end

function tune_cheb_config(cs::CombinedFieldIntegralEquationSolver, pts::BoundaryPoints, k, cfg::ChebyshevConfig)
    z = ComplexF64[ComplexF64(k)]; G = boundary_geom_cache(pts, _is_nontrivial_dlp_grading(pts))
    rmin, rmax = _cheb_geom_rminmax(G, z)
    _, _, _, _, tuned = tune_cfie_cheb_plans(rmin, rmax, z, cfg)
    return ChebyshevConfig(_bim_numeric_type(cs); n_panels_h=tuned.n_panels_h, M_h=tuned.M_h, n_panels_j=tuned.n_panels_j, M_j=tuned.M_j, tol=tuned.tol, max_iter=tuned.max_iter, sampling_points=tuned.sampling_points, grow_panels=tuned.grow_panels, grow_M=tuned.grow_M, param_strategy=:manual)
end

# Chebyshev-accelerated matrix construction is not implemented for
# CompositeBIMSolver (see `_construct_matrices_multi_k_cheb` below), so there
# is no Chebyshev plan to tune. `compute_spectrum` still calls
# `tune_cheb_config` unconditionally whenever `imag_k_check` is enabled
# (independent of `use_chebyshev`), so this falls back to returning `cfg`
# unchanged rather than erroring.
tune_cheb_config(::CompositeBIMSolver, ::BoundaryPoints, k, cfg::ChebyshevConfig) = cfg
tune_cheb_config(::BarrierBIMSolver, ::BoundaryPoints, k, cfg::ChebyshevConfig) = cfg

function _construct_matrices_multi_k_cheb(cs::Union{DoubleLayerPotentialSolver,CombinedFieldIntegralEquationSolver}, pts::BoundaryPoints, zj::Vector{ComplexF64}, cfg::ChebyshevConfig; multithreaded::Bool = true)
    return _construct_matrices_multi_k_cheb(cs, pts, zj, cfg, _bim_geometry(cs, pts); multithreaded)
end

function _construct_matrices_multi_k_cheb(cs::DoubleLayerPotentialSolver, pts::BoundaryPoints{T}, zj::Vector{ComplexF64}, cfg::ChebyshevConfig, geom::NamedTuple; multithreaded::Bool = true) where {T<:Real}
    T === Float64 || error("Chebyshev-accelerated Beyn evaluation requires Float64")
    N = length(pts); (; G, Rmat, orbits) = geom
    rmin, rmax = _cheb_geom_rminmax(G, zj); plans1, plansj1, _ = tune_dlp_cheb_plans(rmin, rmax, zj, cfg)
    C = ChebRadialLookupCache(G, plans1[1], plansj1[1]; multithreaded)
    if cs.symmetry === nothing
        Tbufs = [Matrix{ComplexF64}(undef, N, N) for _ in zj]
        _dlp_fredholm_full_multi_k_cheb!(Tbufs, pts, Rmat, G, C, zj, plans1, plansj1; multithreaded)
    else
        M = fundamental_size(orbits)
        Tbufs = [Matrix{ComplexF64}(undef, M, M) for _ in zj]
        _dlp_fredholm_reduced_multi_k_cheb!(Tbufs, pts, Rmat, G, C, orbits, zj, plans1, plansj1; multithreaded)
    end
    return Tbufs
end

function _construct_matrices_multi_k_cheb(cs::CombinedFieldIntegralEquationSolver, pts::BoundaryPoints{T}, zj::Vector{ComplexF64}, cfg::ChebyshevConfig, geom::NamedTuple; multithreaded::Bool = true) where {T<:Real}
    T === Float64 || error("Chebyshev-accelerated Beyn evaluation requires Float64")
    N = length(pts); (; G, Rmat, orbits) = geom
    rmin, rmax = _cheb_geom_rminmax(G, zj); plans0, plans1, plansj0, plansj1, _ = tune_cfie_cheb_plans(rmin, rmax, zj, cfg)
    C = ChebRadialLookupCache(G, plans1[1], plansj1[1]; multithreaded)
    if cs.symmetry === nothing
        Tbufs = [Matrix{ComplexF64}(undef, N, N) for _ in zj]
        _cfie_fredholm_full_multi_k_cheb!(Tbufs, pts, Rmat, G, C, zj, plans0, plans1, plansj0, plansj1; multithreaded)
    else
        M = fundamental_size(orbits)
        Tbufs = [Matrix{ComplexF64}(undef, M, M) for _ in zj]
        _cfie_fredholm_reduced_multi_k_cheb!(Tbufs, pts, Rmat, G, C, orbits, zj, plans0, plans1, plansj0, plansj1; multithreaded)
    end
    return Tbufs
end

_construct_matrices_multi_k_cheb(::CompositeBIMSolver, ::BoundaryPoints, ::Vector{ComplexF64}, ::ChebyshevConfig; multithreaded::Bool=true) = error("Chebyshev-accelerated Beyn is not implemented for CompositeBIMSolver")
_construct_matrices_multi_k_cheb(::BarrierBIMSolver, ::BoundaryPoints, ::Vector{ComplexF64}, ::ChebyshevConfig; multithreaded::Bool=true) = error("Chebyshev-accelerated Beyn is not implemented for BarrierBIMSolver")

"""
    validate_beyn_taylor(solver::SweepBIMSolver, pts::BoundaryPoints{Float64}, k0::Float64, R::Float64, p::Int; nsample::Int=5, multithreaded::Bool=true) -> Float64

Validate the Taylor approximation against directly constructed BIM Fredholm
matrices on the circular Beyn contour. At each contour point `z`, the reported
relative error is

    ‖Aₚ(z)-A(z)‖ / ‖A(z)‖,

where `Aₚ` is the degree-`p` Taylor approximation about `k0`.

## Arguments
- `solver::SweepBIMSolver`: BIM solver defining the Fredholm matrix.
- `pts::BoundaryPoints{Float64}`: Boundary discretization.
- `k0::Float64`: Taylor expansion center.
- `R::Float64`: Beyn contour radius.
- `p::Int`: Taylor expansion degree.

## Keyword Arguments
- `nsample::Int=5`: Number of validation points on the contour.
- `multithreaded::Bool=true`: Whether matrix construction uses threading.
- `reference=nothing`: Directly constructed matrices at the `nsample` contour points (see `_beyn_taylor_reference`), reused to avoid rebuilding them for every degree.

## Returns
- `Float64`: Worst relative error over the sampled contour points.
"""
function validate_beyn_taylor(solver::SweepBIMSolver, pts::BoundaryPoints{Float64}, k0::Float64, R::Float64, p::Int; nsample::Int=5, multithreaded::Bool=true, reference=nothing)::Float64
    @timeit_debug "validate_beyn_taylor" begin
        Ap = _construct_matrices_multi_k_taylor(solver, pts, k0, R, nsample, p; multithreaded)
        ref = reference === nothing ? _beyn_taylor_reference(solver, pts, k0, R, nsample; multithreaded) : reference
        worst = 0.0
        for q in 1:nsample
            Ad = ref[q]
            worst = max(worst, norm(Ap[q]-Ad)/norm(Ad))
        end
        worst
    end
end

function _beyn_taylor_reference(solver::SweepBIMSolver, pts::BoundaryPoints{Float64}, k0::Float64, R::Float64, nsample::Int; multithreaded::Bool=true)
    θ = 2π .* (0:nsample-1) ./ nsample
    geom = _bim_geometry(solver, pts)
    return [construct_matrices(solver, pts, k0+R*cis(θ[q]), geom; multithreaded) for q in 1:nsample]
end

"""
    _tune_beyn_taylor_degree(solver::BeynSolver, pts, k0, R; multithreaded::Bool=true) -> Int

Determine the Taylor degree used for Beyn contour-matrix construction.

The degree is validated on the first contour having the largest radius and is
increased or decreased from `solver.taylor_degree` until the smallest degree
satisfying `solver.taylor_tol` is found. The solver is not modified; the caller
uses the returned degree, e.g. through [`with_params`](@ref).

## Arguments
- `solver::BeynSolver`: Beyn solver and Taylor configuration.
- `pts`: Boundary discretizations for the spectral windows.
- `k0`: Beyn contour centers.
- `R`: Beyn contour radii.

## Keyword Arguments
- `multithreaded::Bool=true`: Enable multithreaded matrix construction.

## Returns
- `Int`: Validated Taylor degree.
"""
function _tune_beyn_taylor_degree(solver::BeynSolver, pts, k0, R; multithreaded::Bool=true)::Int
    Rcal, ical = findmax(R); kcal = Float64(real(k0[ical])); p0 = solver.taylor_degree; p = p0
    reference = @timeit_debug "taylor_reference" _beyn_taylor_reference(solver.kernel, pts[ical], kcal, Float64(Rcal), 5; multithreaded)
    err = validate_beyn_taylor(solver.kernel, pts[ical], kcal, Float64(Rcal), p; multithreaded, reference)
    if err>solver.taylor_tol
        while err>solver.taylor_tol
            p += 1
            err = validate_beyn_taylor(solver.kernel, pts[ical], kcal, Float64(Rcal), p; multithreaded, reference)
        end
    else
        while p>2
            err1 = validate_beyn_taylor(solver.kernel, pts[ical], kcal, Float64(Rcal), p-1; multithreaded, reference)
            err1>solver.taylor_tol && break
            p -= 1; err = err1
        end
    end
    @debug "Beyn Taylor degree tuned" p_initial=p0 p_final=p validation_error=err tolerance=solver.taylor_tol
    return p
end

_check_beyn_side(side::Symbol) = side === :right || side === :left || throw(ArgumentError("side must be :right or :left, got :$side"))

# Contour nodes and weights of the moments of one side: the left moments use A(z)⁻ᴴ with conj(w) and conj(w z).
@inline _beyn_side_weights(side::Symbol, z, w) = side === :left ? (conj(z), conj(w)) : (z, w)

@inline _beyn_side_solve!(X, F, V, side::Symbol) = side === :left ? ldiv!(X, adjoint(F), V) : ldiv!(X, F, V)

function _accumulate_beyn_moments!(A0, A1, X, V, Fs, zj, wj; side::Symbol=:right)
    xv = reshape(X, :); a0v = reshape(A0, :); a1v = reshape(A1, :)
    @blas_multi_then_1 MAX_BLAS_THREADS @inbounds for j in eachindex(zj)
        z, w = _beyn_side_weights(side, zj[j], wj[j])
        _beyn_side_solve!(X, Fs[j], V, side); BLAS.axpy!(w, xv, a0v); BLAS.axpy!(w*z, xv, a1v)
    end
    return nothing
end

# Direct-backend moments: each contour matrix is built, factorized, applied to the
# probes and discarded, so only O(1) matrices are alive instead of nq. The matrices
# are identical to the stored path; a rank-saturated moment (rare) repeats the sweep
# with a larger probe rank.
function _beyn_moments_streaming(solver::BeynSolver, pts, zj, wj, N::Int, rng; multithreaded::Bool=true, side::Symbol=:right)
    T = _bim_numeric_type(solver); r = min(solver.r, N)
    geom = _bim_geometry(solver.kernel, pts)
    while true
        V, X, A0, A1 = beyn_buffer_matrices(T, N, r, rng)
        xv = reshape(X, :); a0v = reshape(A0, :); a1v = reshape(A1, :)
        for j in eachindex(zj)
            Tj = @timeit_debug "multi_k_matrices" construct_matrices(solver.kernel, pts, zj[j], geom; multithreaded)
            F = nothing
            @timeit_debug "lu_factorizations" begin
                @blas_multi_then_1 MAX_BLAS_THREADS F = lu!(Tj; check=false)
            end
            @timeit_debug "moment_accumulation" begin
                z, w = _beyn_side_weights(side, zj[j], wj[j])
                @blas_multi_then_1 MAX_BLAS_THREADS _beyn_side_solve!(X, F, V, side)
                BLAS.axpy!(w, xv, a0v); BLAS.axpy!(w*z, xv, a1v)
            end
        end
        @timeit_debug "moment_svdvals" begin
            @blas_multi_then_1 MAX_BLAS_THREADS Σ = svdvals(A0)
        end
        rk = count(>=(solver.svd_tol), Σ)
        rk < r && return A0, A1
        r == N && throw(ArgumentError("Beyn moment remains rank-saturated at maximum probe rank N=$N"))
        r = min(r+solver.r, N)
    end
end

"""
    construct_matrices(solver::BeynSolver, pts::BoundaryPoints, k0, R; multithreaded::Bool=true, rng=MersenneTwister(0), cheb_config::ChebyshevConfig=solver.cheb_config, taylor_degree::Int=solver.taylor_degree)

Construct the zeroth and first contour moments used by Beyn's nonlinear
eigensolver. Fredholm matrices are assembled and factorized once; if the
zeroth moment remains rank-saturated, the probing rank is increased while
reusing those factorizations.

Matrix construction uses the analytic Taylor-Horner backend when
`solver.use_taylor=true`, otherwise the radial-Chebyshev backend when
`solver.use_chebyshev=true`, and direct construction otherwise.

## Arguments
* `solver::BeynSolver`: Beyn solver.
* `pts::BoundaryPoints`: Boundary discretization.
* `k0`: Complex contour center.
* `R`: Contour radius.

## Keyword Arguments
* `multithreaded::Bool=true`: Enable multithreaded matrix construction.
* `rng=MersenneTwister(0)`: Random-number generator for probing matrices.
* `cheb_config::ChebyshevConfig=solver.cheb_config`: Chebyshev configuration used by the radial-Chebyshev backend.
* `taylor_degree::Int=solver.taylor_degree`: Taylor degree used by the analytic Taylor-Horner backend.

## Returns
* `A0::Matrix{Complex{T}}`: Zeroth contour moment.
* `A1::Matrix{Complex{T}}`: First contour moment.
"""
function construct_matrices(solver::BeynSolver, pts::BoundaryPoints, k0, R; multithreaded::Bool=true, rng=MersenneTwister(0), cheb_config::ChebyshevConfig=solver.cheb_config, taylor_degree::Int=solver.taylor_degree, side::Symbol=:right)
    _check_beyn_side(side)
    @timeit_debug "beyn_construct_matrices" begin
        T = _bim_numeric_type(solver); N = boundary_matrix_size(solver.kernel, pts); k0c = Complex{T}(k0); Rc = T(R); nq = solver.nq
        θ = range(zero(T), 2T(pi); length=nq+1)[1:end-1]; ej = cis.(θ); zj = k0c .+ Rc.*ej; wj = (Rc/nq).*ej
        backend = solver.use_taylor ? :taylor : solver.use_chebyshev ? :chebyshev : :direct
        backend === :direct && return _beyn_moments_streaming(solver, pts, zj, wj, N, rng; multithreaded, side)
        @timeit_debug "multi_k_matrices" begin
            if solver.use_taylor
                Tbufs = _construct_matrices_multi_k_taylor(solver.kernel, pts, Float64(real(k0c)), Float64(Rc), nq, taylor_degree; multithreaded)
            else
                Tbufs = _construct_matrices_multi_k_cheb(solver.kernel, pts, ComplexF64.(zj), cheb_config; multithreaded)
            end
        end
        @debug "Beyn contour matrices" maxlog=1 N nq backend Tbufs_GiB=nq*N*N*sizeof(Complex{T})/2^30
        Fs = @timeit_debug "lu_factorizations" begin
            F1 = lu!(Tbufs[1]; check=false); Fs = Vector{typeof(F1)}(undef, nq); Fs[1] = F1
            @blas_multi_then_1 MAX_BLAS_THREADS @inbounds for j in 2:nq
                Fs[j] = lu!(Tbufs[j]; check=false)
            end
            Fs
        end
        r = min(solver.r, N)
        while true
            V, X, A0, A1 = beyn_buffer_matrices(T, N, r, rng)
            @timeit_debug "moment_accumulation" _accumulate_beyn_moments!(A0, A1, X, V, Fs, zj, wj; side)
            @timeit_debug "moment_svdvals" begin
                @blas_multi_then_1 MAX_BLAS_THREADS Σ = svdvals(A0)
            end
            rk = count(>=(solver.svd_tol), Σ)
            rk < r && return A0, A1
            r == N && throw(ArgumentError("Beyn moment remains rank-saturated at maximum probe rank N=$N"))
            r = min(r+solver.r, N)
        end
    end
end

"""
    _beyn_projected_solve(solver::BeynSolver, pts::BoundaryPoints, k0, dk; multithreaded::Bool=true, rng=MersenneTwister(0), cheb_config::ChebyshevConfig=solver.cheb_config)

Perform the projected stage of Beyn's method without nonlinear-residual
validation. The contour has center `k0` and radius `dk/2`. The reduced Beyn
matrix is diagonalized, layer density vectors are reconstructed, and roots
outside the contour are discarded.

## Arguments
* `solver::BeynSolver`: Beyn solver.
* `pts::BoundaryPoints`: Boundary discretization.
* `k0`: Contour center.
* `dk`: Full contour diameter.

## Keyword Arguments
* `multithreaded::Bool=true`: Enable multithreaded matrix construction.
* `rng=MersenneTwister(0)`: Random-number generator for probing.
* `cheb_config::ChebyshevConfig=solver.cheb_config`: Chebyshev configuration.

## Returns
* `ks::Vector{Complex{T}}`: Complex roots inside the contour.
* `X::Matrix{Complex{T}}`: Corresponding layer density vectors as columns.
"""
function _beyn_projected_solve(solver::BeynSolver, pts::BoundaryPoints, k0, dk; multithreaded::Bool=true, rng=MersenneTwister(0), cheb_config::ChebyshevConfig=solver.cheb_config, side::Symbol=:right)
    _check_beyn_side(side)
    @timeit_debug "beyn_projected_solve" begin
        T = _bim_numeric_type(solver); k0c = Complex{T}(k0); Rc = T(dk)/2
        @blas_1 A0, A1 = construct_matrices(solver, pts, k0c, Rc; multithreaded, rng, cheb_config, side)
        N = size(A0, 1)
        @timeit_debug "svd" begin
            @blas_multi_then_1 MAX_BLAS_THREADS U, Σ, W = svd!(A0; full=false)
        end
        rk = count(>=(solver.svd_tol), Σ)
        rk == 0 && return Complex{T}[], Matrix{Complex{T}}(undef, N, 0)
        Uk = @view U[:, 1:rk]; Wk = @view W[:, 1:rk]; Σk = @view Σ[1:rk]; tmp = Matrix{Complex{T}}(undef, N, rk)
        @timeit_debug "projection" begin
            @blas_multi_then_1 MAX_BLAS_THREADS mul!(tmp, A1, Wk)
            @inbounds for j in 1:rk
                @views tmp[:, j] ./= Σk[j]
            end
            B = Matrix{Complex{T}}(undef, rk, rk)
            @blas_multi_then_1 MAX_BLAS_THREADS mul!(B, adjoint(Uk), tmp)
        end
        @timeit_debug "reduced_eigen" begin
            @blas_multi_then_1 MAX_BLAS_THREADS ev = eigen!(B)
        end
        ks = side === :left ? conj.(ev.values) : ev.values; X = Uk*ev.vectors; idx = findall(j -> abs(ks[j]-k0c)<=Rc, eachindex(ks))
        @debug "Beyn roots inside contour" maxlog=1 nroots=rk ninside=length(idx)
        isempty(idx) && return Complex{T}[], Matrix{Complex{T}}(undef, N, 0)
        return ks[idx], X[:,idx]
    end
end

# Compute the residual of a candidate root and its corresponding layer density vector.
@inline function _beyn_residual(solver::BeynSolver, pts, k, x, y; multithreaded::Bool=true, side::Symbol=:right)
    return _beyn_residual(solver, pts, k, x, y, nothing; multithreaded, side)
end

@inline function _beyn_residual(solver::BeynSolver, pts, k, x, y, geom; multithreaded::Bool=true, side::Symbol=:right)
    @timeit_debug "beyn_residual" begin
        @blas_1 A = construct_matrices(solver.kernel, pts, k, geom; multithreaded)
        @blas_multi_then_1 MAX_BLAS_THREADS (side === :left ? mul!(y, adjoint(A), x) : mul!(y, A, x))
        norm(y)
    end
end

"""
    _beyn_solve_core(solver::BeynSolver, pts::BoundaryPoints, k0, dk; multithreaded::Bool=true, rng=MersenneTwister(0), cheb_config::ChebyshevConfig=solver.cheb_config)

Perform an exhaustive single-contour Beyn solve. Every projected candidate is
explicitly residual-checked. This is the reference path used by `solve` and
`solve_vectors`.

## Arguments
* `solver::BeynSolver`: Beyn solver.
* `pts::BoundaryPoints`: Boundary discretization.
* `k0`: Contour center.
* `dk`: Full contour diameter.

## Keyword Arguments
* `multithreaded::Bool=true`: Enable multithreaded matrix construction.
* `rng=MersenneTwister(0)`: Random-number generator for probing.
* `cheb_config::ChebyshevConfig=solver.cheb_config`: Chebyshev configuration.

## Returns
* `ks::Vector{Complex{T}}`: Accepted complex roots.
* `residuals::Vector{T}`: Corresponding nonlinear residuals.
* `X::Matrix{Complex{T}}`: Corresponding layer density vectors.
"""
function _beyn_solve_core(solver::BeynSolver, pts::BoundaryPoints, k0, dk; multithreaded::Bool=true, rng=MersenneTwister(0), cheb_config::ChebyshevConfig=solver.cheb_config, side::Symbol=:right)
    T = _bim_numeric_type(solver); ks, X = _beyn_projected_solve(solver, pts, k0, dk; multithreaded, rng, cheb_config, side); N = size(X, 1)
    isempty(ks) && return Complex{T}[], T[], Matrix{Complex{T}}(undef, N, 0)
    !solver.auto_discard_spurious && return ks, fill(T(NaN), length(ks)), X
    residuals = Vector{T}(undef, length(ks)); keep = falses(length(ks)); y = Vector{Complex{T}}(undef, N)
    geom = _bim_geometry(solver.kernel, pts)
    @inbounds for j in eachindex(ks)
        rj = _beyn_residual(solver, pts, ks[j], @view(X[:,j]), y, geom; multithreaded, side); residuals[j] = rj; keep[j] = rj<solver.res_tol
    end
    idx = findall(keep)
    @debug "Beyn residual check" maxlog=1 ncandidates=length(ks) nkept=length(idx)
    return ks[idx], residuals[idx], isempty(idx) ? Matrix{Complex{T}}(undef, N, 0) : X[:,idx]
end

"""
    _beyn_imag_k_check(solver::BeynSolver, ks_all, X_all, all_pts; pad::Int=solver.imag_k_pad, group_size::Int=solver.imag_k_group_size, multithreaded::Bool=true, cheb_config::ChebyshevConfig=solver.cheb_config, krange=nothing)

Apply imaginary-`k` screening to projected roots from multiple Beyn
windows.

Candidates are sorted by decreasing `abs(imag(k))`. Residual
validation therefore starts with roots furthest from the real axis. A failed
residual resets the good-root streak and is discarded when
`solver.auto_discard_spurious=true`. Once `pad` consecutive roots satisfy the
residual tolerance, all remaining roots are accepted without explicit residual
evaluation.

Candidates from the same spectral window are evaluated together using the
multi-`k` Chebyshev backend for DLP and CFIE kernels, independent of the
backend used for the contour moments. Other kernels use direct construction.

## Arguments
* `solver::BeynSolver`: Beyn solver and filtering configuration.
* `ks_all`: Complex projected roots for each window.
* `X_all`: layer density matrices corresponding to `ks_all`.
* `all_pts`: Boundary discretization associated with each window.

## Keyword Arguments
* `pad::Int=solver.imag_k_pad`: Consecutive good roots required before stopping.
* `group_size::Int=solver.imag_k_group_size`: Maximum residual-check batch size.
* `multithreaded::Bool=true`: Enable multithreaded matrix construction.
* `cheb_config::ChebyshevConfig=solver.cheb_config`: Chebyshev configuration.
* `krange::Union{Nothing,Tuple}=nothing`: Requested `(k1, k2)` interval. Roots with `real(k)` outside it are discarded without a residual evaluation and do not take part in the early-termination streak.

## Returns
* `idx_keep::Vector{Vector{Int}}`: Retained local root indices for each window.
* `residuals::Vector{Vector{T}}`: Residuals aligned with retained roots. Roots
  accepted after early termination contain `NaN`.
"""
function _beyn_imag_k_check(solver::BeynSolver, ks_all, X_all, all_pts; pad::Int=solver.imag_k_pad, group_size::Int=solver.imag_k_group_size, multithreaded::Bool=true, cheb_config::ChebyshevConfig=solver.cheb_config, krange=nothing, side::Symbol=:right)
    _check_beyn_side(side)
    T = _bim_numeric_type(solver); nw = length(ks_all)
    keep = [trues(length(ks_all[i])) for i in 1:nw]; residuals = [fill(T(NaN), length(ks_all[i])) for i in 1:nw]; candidates = Tuple{Int,Int,T}[]
    @inbounds for i in 1:nw
        for j in eachindex(ks_all[i])
            if krange !== nothing && !(krange[1] <= real(ks_all[i][j]) <= krange[2])
                keep[i][j] = false; continue
            end
            push!(candidates, (i, j, abs(imag(ks_all[i][j]))))
        end
    end
    isempty(candidates) && return [findall(keep[i]) for i in 1:nw], residuals
    sort!(candidates; by=c -> c[3], rev=true)
    window_js = [Int[] for _ in 1:nw]; touched = Int[]; streak = 0; pos = 1; nc = length(candidates)
    geoms = Vector{Union{Nothing,NamedTuple}}(nothing, nw)
    while pos <= nc
        last = min(pos+group_size-1, nc); empty!(touched)
        @inbounds for q in pos:last
            i, j, _ = candidates[q]; isempty(window_js[i]) && push!(touched, i); push!(window_js[i], j)
        end
        @inbounds for i in touched
            js = window_js[i]; pts = all_pts[i]; N = boundary_matrix_size(solver.kernel, pts); nk = length(js); y = Vector{Complex{T}}(undef, N)
            geoms[i] === nothing && (geoms[i] = _bim_geometry(solver.kernel, pts))
            if solver.kernel isa Union{DoubleLayerPotentialSolver,CombinedFieldIntegralEquationSolver}
                zg = Vector{ComplexF64}(undef, nk)
                for q in 1:nk
                    zg[q] = ComplexF64(ks_all[i][js[q]])
                end
                Abufs = _construct_matrices_multi_k_cheb(solver.kernel, pts, zg, cheb_config, geoms[i]; multithreaded)
                for q in 1:nk
                    j = js[q]
                    @blas_multi_then_1 MAX_BLAS_THREADS (side === :left ? mul!(y, adjoint(Abufs[q]), @view(X_all[i][:, j])) : mul!(y, Abufs[q], @view(X_all[i][:, j])))
                    residuals[i][j] = norm(y)
                end
            else
                for j in js
                    residuals[i][j] = _beyn_residual(solver, pts, ks_all[i][j], @view(X_all[i][:, j]), y, geoms[i]; multithreaded, side)
                end
            end
        end
        stop = false
        @inbounds for q in pos:last
            i, j, _ = candidates[q]; rj = residuals[i][j]
            if rj >= solver.res_tol
                solver.auto_discard_spurious && (keep[i][j] = false); streak = 0
            else
                streak += 1
                if streak >= pad
                    stop = true; break
                end
            end
        end
        @inbounds for i in touched
            empty!(window_js[i])
        end
        stop && break
        pos = last+1
    end
    idx_keep = [findall(keep[i]) for i in 1:nw]
    @debug "Beyn imaginary-k check" maxlog=1 ncandidates=nc nchecked=min(pos, nc) nkept=sum(length, idx_keep)
    return idx_keep, [residuals[i][idx_keep[i]] for i in 1:nw]
end

"""
    solve(solver::BeynSolver, pts::BoundaryPoints, k0, dk; multithreaded::Bool=true, cheb_config::ChebyshevConfig=solver.cheb_config)

Solve one circular Beyn contour with residual validation.

## Arguments
* `solver::BeynSolver`: Beyn solver.
* `pts::BoundaryPoints`: Boundary discretization.
* `k0`: Contour center.
* `dk`: Full contour diameter.

## Keyword Arguments
* `multithreaded::Bool=true`: Enable multithreaded matrix construction.
* `cheb_config::ChebyshevConfig=solver.cheb_config`: Chebyshev configuration.

## Returns
* `ks::Vector{Complex{T}}`: Accepted complex eigenvalues.
* `residuals::Vector{T}`: Corresponding nonlinear residuals.
"""
function solve(solver::BeynSolver, pts::BoundaryPoints, k0, dk; multithreaded::Bool=true, cheb_config::ChebyshevConfig=solver.cheb_config)
    ks, residuals, _ = _beyn_solve_core(solver, pts, k0, dk; multithreaded, cheb_config)
    return ks, residuals
end

"""
    solve_vectors(solver::BeynSolver, pts::BoundaryPoints, k0, dk; multithreaded::Bool=true, cheb_config::ChebyshevConfig=solver.cheb_config)

Solve one circular Beyn contour with residual validation and return
the corresponding layer density vectors.

## Arguments
* `solver::BeynSolver`: Beyn solver.
* `pts::BoundaryPoints`: Boundary discretization.
* `k0`: Contour center.
* `dk`: Full contour diameter.

## Keyword Arguments
* `multithreaded::Bool=true`: Enable multithreaded matrix construction.
* `cheb_config::ChebyshevConfig=solver.cheb_config`: Chebyshev configuration.

## Returns
* `ks::Vector{Complex{T}}`: Accepted complex eigenvalues.
* `residuals::Vector{T}`: Corresponding nonlinear residuals.
* `X::Matrix{Complex{T}}`: Corresponding layer density vectors.
"""
function solve_vectors(solver::BeynSolver, pts::BoundaryPoints, k0, dk; multithreaded::Bool=true, cheb_config::ChebyshevConfig=solver.cheb_config)
    return _beyn_solve_core(solver, pts, k0, dk; multithreaded, cheb_config)
end

"""
    solve_left_vectors(solver::BeynSolver, pts::BoundaryPoints, k0, dk; multithreaded::Bool=true, cheb_config::ChebyshevConfig=solver.cheb_config)

Solve one circular Beyn contour from the adjoint contour moments and return the
left null vectors `y` of `A(k)` (`yᴴA(k) = 0`) with residual validation. The
adjoint moments reuse the factorizations of the right moments through
`A(z)⁻ᴴ`, the roots are the conjugates of the reduced eigenvalues, and
`u = y ./ ds` is the boundary normal derivative.

## Arguments
* `solver::BeynSolver`: Beyn solver.
* `pts::BoundaryPoints`: Boundary discretization.
* `k0`: Contour center.
* `dk`: Full contour diameter.

## Keyword Arguments
* `multithreaded::Bool=true`: Enable multithreaded matrix construction.
* `cheb_config::ChebyshevConfig=solver.cheb_config`: Chebyshev configuration.

## Returns
* `ks::Vector{Complex{T}}`: Accepted complex eigenvalues.
* `residuals::Vector{T}`: Residuals `‖A(k)ᴴy‖`.
* `Y::Matrix{Complex{T}}`: Left vectors as columns.
"""
function solve_left_vectors(solver::BeynSolver, pts::BoundaryPoints, k0, dk; multithreaded::Bool=true, cheb_config::ChebyshevConfig=solver.cheb_config)
    return _beyn_solve_core(solver, pts, k0, dk; multithreaded, cheb_config, side=:left)
end

"""
    solve_wavenumber(solver::BeynSolver, billiard::Bi, k, dk; multithreaded::Bool=true) where {Bi<:AbsBilliard}

Solve for the eigenvalue closest to the given wavenumber `k` within a circular Beyn contour.

## Arguments
* `solver::BeynSolver`: Beyn solver.
* `billiard::AbsBilliard`: Billiard instance.
* `k`: Target wavenumber.
* `dk`: Full contour diameter.

## Keyword Arguments
* `multithreaded::Bool=true`: Enable multithreaded matrix construction.

## Returns
* `k::Complex{T}`: Eigenvalue closest to the target wavenumber, or `nothing` if the contour contains none.
* `residual::T`: Corresponding nonlinear residual, or `nothing` if the contour contains none.
"""
function solve_wavenumber(solver::BeynSolver, billiard::Bi, k, dk; multithreaded::Bool=true) where {Bi<:AbsBilliard}
    pts = evaluate_points(solver, billiard, k); ks, residuals = solve(solver, pts, k, dk; multithreaded)
    isempty(ks) && return nothing, nothing
    idx = findmin(abs.(ks .- k))[2]
    return ks[idx], residuals[idx]
end

function solve_spectrum(solver::BeynSolver, billiard::Bi, k, dk; multithreaded::Bool=true) where {Bi<:AbsBilliard}
    pts = evaluate_points(solver, billiard, k)
    return solve(solver, pts, k, dk; multithreaded)
end