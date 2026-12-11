
"""
    regularize!(u::AbstractVector) → Nothing

Removes `NaN` values from a boundary function `u` in place, mutating `u`
directly.

## Description
The boundary normal derivative computed by [`boundary_function`](@ref) can be
`NaN` at points where the boundary normal is not smooth (e.g. at corners of
the domain). Each such entry is replaced by the average of its two nearest
finite neighbours along the arc-length parametrization of the boundary. Since the
boundary is a closed curve, the neighbours wrap around: the first sample's
neighbours are its next entry and the last entry of `u`, and vice versa.

## Arguments
* `u`: The boundary function values to regularize, modified in place.

## Returns
*  `nothing` : `u` is modified in place; no meaningful value is returned.
"""
function regularize!(u)
    idx = findall(isnan, u)
    (isempty(idx) || length(idx) == length(u)) && return nothing
    n = length(u)
    bad = falses(n)
    bad[idx] .= true
    for i in idx
        l = mod1(i - 1, n)
        while bad[l]
            l = mod1(l - 1, n)
        end
        r = mod1(i + 1, n)
        while bad[r]
            r = mod1(r + 1, n)
        end
        u[i] = (u[l] + u[r]) / 2
    end
    return nothing
end

"""
    _rellich(pts::BoundaryPoints{T}, u::AbstractVector{N}, k::T) where {N<:Number,T<:Real} → norm::T

Evaluates the Rellich-identity normalization of the boundary function `u`
(the normal derivative of an eigenstate) at wavenumber `k`.

## Description
For a Dirichlet eigenstate normalized to unit interior norm, Rellich's
identity relates that normalization to a boundary integral of the normal
derivative:

```math
\\frac{1}{2k^2}\\int_{\\partial\\Omega} (\\mathbf{n}\\cdot\\mathbf{x})\\, |\\partial_n\\psi|^2\\, ds = 1.
```

This function evaluates the discretized left-hand side, providing a cheap
normalization consistency check that is computed alongside
[`boundary_function`](@ref).

## Arguments
* `pts`: The boundary points at which `u` was evaluated, providing the
  positions `xy`, outward unit normals `normal` and arc-length weights `ds`.
* `u`: The boundary function (normal derivative) values at `pts`.
* `k`: The wavenumber of the eigenstate.

## Returns
*  `norm` : The Rellich-normalized boundary integral, expected to be close to
   `1` for a correctly normalized eigenstate.
"""
function _rellich(pts::BoundaryPoints{T},u::AbstractVector{N},k::T) where {N<:Number,T<:Real}
    acc=zero(T)
    @inbounds @simd for i in eachindex(u)
        n=pts.normal[i]
        xy=pts.xy[i]
        w=(n[1]*xy[1]+n[2]*xy[2])*pts.ds[i]
        acc+=w*abs2(u[i])
    end
    return acc/(2*k^2)
end

_rellich(::AbsBIMSolver,pts::BoundaryPoints{T},u::AbstractVector{N},k::T) where {N<:Number,T<:Real}=_rellich(pts,u,k)
_rellich(::Nothing,pts::BoundaryPoints{T},u::AbstractVector{N},k::T) where {N<:Number,T<:Real}=_rellich(pts,u,k)

"""
    boundary_function(state::BasisEigenstate, billiard::AbsBilliard; ppw::Real = 5.0, multithreaded::Bool = true) → BoundaryFunction

Computes the normal-derivative boundary function \$u(s) = \\partial_n\\psi(s)\$ of
a basis eigenstate along the boundary of `billiard`, together with the arc-length
coordinate `s` and a Rellich-identity normalization check `norm`. The default `ppw = 5.0`
gives roughly `5` boundary sample points per de Broglie wavelength.

## Description
The boundary is discretized with `FourierNodes` quadrature on
`N = max(round(Int, k*L*ppw/(2\\pi)), 512)` points, where `L` is the total
boundary length. The gradient matrices of the basis are evaluated at these
points and contracted with the outward unit normal to give

```math
\\partial_n\\psi(s) = n_x(s)\\,\\partial_x\\psi(s) + n_y(s)\\,\\partial_y\\psi(s).
```

[`regularize!`](@ref) then removes any `NaN` artifacts arising at non-smooth
points of the boundary, and [`_rellich`](@ref) evaluates the Rellich-identity
normalization of the resulting function. If the basis carries symmetries,
the boundary points and function are subsequently unfolded onto the full
boundary via `apply_symmetries_to_boundary_points` and
`apply_symmetries_to_boundary_function`.

## Arguments
* `state`: The basis eigenstate for which the boundary function is computed.
* `billiard`: The billiard the state was computed on.

## Keyword arguments
*  `ppw::Real = 5.0` : Oversampling factor controlling the boundary point
   density; the boundary is sampled at `max(round(Int, k*L*ppw/(2\\pi)), 512)`
   points.
*  `multithreaded::Bool = true` : Whether the gradient matrix construction is
   multithreaded.

## Returns
*  [`BoundaryFunction`](@ref) with `u` the normal-derivative values (symmetry-unfolded
   if applicable), `s` and `ds` the arc-length coordinates and quadrature weights of
   the nodes, `k = state.k`, `L` the perimeter of `billiard`, `outer = 1:length(u)`
   and `norm` the Rellich-identity normalization computed by [`_rellich`](@ref)
   before any symmetry unfolding, which should be close to `1` for a correctly
   normalized eigenstate. It iterates as `(u, s, norm)`.
"""
function boundary_function(state::BasisEigenstate, billiard::AbsBilliard; ppw::Real=5.0, multithreaded::Bool=true)
    vec = state.vec; k = state.k; basis = state.basis
    type = eltype(vec)
    boundary = get_boundary_curves_with_ignored(billiard)
    crv_lengths = [crv.length for crv in boundary]
    sampler = FourierNodes([2,3,5],crv_lengths)
    L = CompositeCurve(boundary).length
    N = debroglie_grid_size(k, L, ppw)
    pts = boundary_coords(billiard, sampler, N)
    dX, dY = gradient_matrices(basis, state.k_basis, pts.xy; multithreaded)
    nx = getindex.(pts.normal,1)
    ny = getindex.(pts.normal,2)
    U::Array{type,2} = nx .* dX .+ ny .* dY
    u::Vector{type} = U * vec
    regularize!(u)
    norm = _rellich(pts, u, k)
    if !isnothing(basis.symmetries)
        pts = apply_symmetries_to_boundary_points(pts, basis.symmetries, billiard)
        u = apply_symmetries_to_boundary_function(u, basis.symmetries, basis.sym_characters)
    end
    T = eltype(pts.s)
    return BoundaryFunction(u, pts.s, pts.ds, T(k), T(norm), outer_perimeter(billiard, T), 1:length(u))
end

"""
    boundary_function(state::BIMEigenstate) → BoundaryFunction

Returns the Rellich-normalized boundary normal derivative \$u(s) = \\partial_n\\psi(s)\$
of a [`BIMEigenstate`](@ref) that stores it.

## Description
Unlike the basis-state method [`boundary_function(state, billiard)`](@ref), `state.vec`
(the *primal* density from [`solve_vect`](@ref)) is not directly usable as
`∂ₙψ`. Since [`compute_eigenstate`](@ref) already computes the physical
boundary normal derivative via [`solve_state`](@ref)/`_bim_normal_derivative`
(the left singular vector of the *same* Krylov solve as `vec`/`ten`, divided by
the quadrature weights, at no extra cost), this is a
plain read of the precomputed `state.u`/`state.pts`/`state.bnd_norm` fields —
no matrix is assembled and no solve happens here.

The solver-free methods take no keywords: a BIM boundary discretization and
density are fixed at `compute_eigenstate` time, not resampled or re-solved
per call.

## Returns
*  [`BoundaryFunction`](@ref) that iterates as `(u, s, norm)`:
   * `u` : The Rellich-normalized physical boundary normal derivative `∂ₙψ`, on the complete physical boundary.
   * `s` : The arc-length coordinates corresponding to `u`. Not, in general, uniformly spaced (a `GlobalCornerGrading` solver clusters nodes near corners) — see [`husimi_function(state, billiard, solver)`](@ref). `ds` holds the quadrature weights.
   * `norm` : The Rellich-identity value of the raw (pre-rescaling) density used to normalize `u` (`state.bnd_norm`); kept for interface parity with the basis-solver method, not itself expected to be close to `1`. `NaN` when the state stores none.
   * `k` is `state.k`, `outer` the nodes of the outer loop (all nodes for a billiard without holes) and `L` the outer perimeter, `sum(ds[outer])` here because no billiard is available (the methods taking a `billiard` use its perimeter).

Throws an `ArgumentError` when `state.u === nothing` (states produced by accelerated BIM solvers such as [`BeynSolver`](@ref) keep only the layer density); use [`boundary_function(state, billiard, solver)`](@ref) or the [`SpectralData`](@ref) methods, which recompute `u`.

## Billiards with holes
For a [`CompositeBIMSolver`](@ref) state of a billiard with holes, `u` and `s` cover every boundary loop (outer first, then the hole loops) and `s` is continuous over the concatenation. `u` is the derivative along the outward normal of the billiard region (pointing into a hole on hole loops), so the Rellich identity holds unchanged. The per-loop blocks are identified by `state.pts.w_dm`. [`momentum_function`](@ref) assumes a single closed curve and is not meaningful on the concatenated loops.
"""
function boundary_function(state::BIMEigenstate)
    return _bim_boundary_function(state, _stored_boundary_u(state), state.bnd_norm, nothing)
end

# Nodes of the outer loop. Component numbers of a composite discretization are stored in `pts.w_dm`
# (outer loop first, component 1); single-curve discretizations store none.
function _outer_range(pts::BoundaryPoints{T}) where {T<:Real}
    n = length(pts.xy)
    length(pts.w_dm) == n || return 1:n
    return 1:count(==(one(T)), pts.w_dm)
end

"""
    outer_perimeter(billiard::AbsBilliard, ::Type{T}) where {T<:Real} → L::T

Perimeter of the outer boundary loop of the complete (unfolded) `billiard`:
the full boundary for simply connected billiards, the first boundary component
for billiards with holes, and the reconstructed outer loop for billiards with
barriers. This is the `L` stored in the [`BoundaryFunction`](@ref) of a BIM state.
"""
function outer_perimeter(billiard::AbsBilliard, ::Type{T}) where {T<:Real}
    if barrier_count(billiard) > 0
        outer = first(BilliardGeometry._reconstruct_curves(only(outer_boundary_components(billiard).curves), billiard.symmetries))
        return T(sum(crv.length for crv in outer))
    end
    genus(billiard) == 0 && return T(sum(crv.length for crv in full_boundary(billiard)))
    return T(sum(crv.length for crv in first(full_boundary_components(billiard).curves)))
end

function _bim_boundary_function(state::BIMEigenstate{K,T}, u::Vector{<:Number}, norm, L::Union{Nothing,T}) where {K,T<:Real}
    pts = state.pts
    outer = _outer_range(pts)
    Lout = L === nothing ? T(sum(view(pts.ds, outer))) : L
    return BoundaryFunction(u, pts.s, pts.ds, state.k, norm === nothing ? T(NaN) : T(norm), Lout, outer)
end

# Shared guard of the solver-free `BIMEigenstate` boundary-function methods: they only read stored fields, so a
# missing `u` must raise instead of propagating `nothing` into downstream code.
function _stored_boundary_u(state::BIMEigenstate)
    state.u === nothing && throw(ArgumentError("BIMEigenstate has no stored boundary normal derivative `u` (accelerated BIM solvers keep only the layer density); pass the solver, `boundary_function(state, billiard, solver)`, or use the SpectralData methods"))
    return state.u
end

# Solver-free boundary function of a stored-`u` state; the perimeter `L` comes from `billiard`. No `solver` is
# available here to recompute a missing `state.u`, so a missing `u` throws.
function boundary_function(state::BIMEigenstate{K,T}, billiard::AbsBilliard) where {K,T<:Real}
    return _bim_boundary_function(state, _stored_boundary_u(state), state.bnd_norm, outer_perimeter(billiard, T))
end

"""
    boundary_function(state::BIMEigenstate, billiard::AbsBilliard, solver::AbsBIMSolver; multithreaded::Bool = true) → BoundaryFunction

Returns the Rellich-normalized boundary normal derivative of a
[`BIMEigenstate`](@ref), recomputing it via [`solve_state`](@ref) when the
state's precomputed `u` is unavailable (e.g. states produced by an
accelerated BIM solver that only retained a layer density, see
[`compute_eigenstate`](@ref)). When `state.u !== nothing`, this is identical
to [`boundary_function(state::BIMEigenstate)`](@ref).

## Keyword arguments
*  `multithreaded::Bool = true` : Whether the recomputation via [`solve_state`](@ref) is multithreaded. Unused when `state.u !== nothing`.
"""
function boundary_function(state::BIMEigenstate{K,T}, billiard::AbsBilliard, solver::AbsBIMSolver; multithreaded::Bool=true) where {K,T<:Real}
    u = state.u; norm = state.bnd_norm
    if u === nothing
        _, _, u, norm = solve_state(_bim_kernel(solver), state.pts, state.k, billiard; multithreaded)
    end
    return _bim_boundary_function(state, u, norm, outer_perimeter(billiard, T))
end

"""
    momentum_function(u::AbstractVector, s::AbstractVector) → (power::Vector, ks::Vector)

Computes the discrete momentum-space representation of a boundary function
`u(s)` sampled at equally spaced arc-length points `s`, returning the
one-sided power spectral density and the corresponding angular wavenumbers.

## Description
The real FFT of `u` is taken with `rfft`, and the associated frequencies from
`rfftfreq` are rescaled to angular wavenumbers via \$k_s = 2\\pi f\$. Each
coefficient is normalized by \$N^2\$ (with `N = length(u)`) and further
divided by the wavenumber spacing \$\\Delta k = 2\\pi/L\$ (with
`L = s[end]` the total arc length), converting the discrete Fourier
coefficients into a power *spectral density* in `k`. All bins except the DC
term (and the Nyquist term, when `N` is even) are doubled to account for the
folded negative-frequency content, giving a one-sided power spectral density
whose integral over `ks` recovers the mean-square value of `u`:

```math
\\int \\mathrm{power}(k)\\, dk \\;\\approx\\; \\sum_j \\mathrm{power}_j\\, \\Delta k \\;=\\; \\frac{1}{L}\\int_0^L |u(s)|^2\\, ds \\;\\approx\\; \\frac{1}{N}\\sum_i |u_i|^2.
```

## Arguments
* `u`: The boundary function values, typically obtained from
  [`boundary_function`](@ref), sampled at equally spaced arc-length points.
* `s`: The arc-length coordinates of `u`; only the sample spacing
  `diff(s)[1]` (for the sampling rate) and `s[end]` (for the total arc
  length `L`) are used.

## Returns
*  `power` : The one-sided power spectral density of `u` as a function of
   `ks`, normalized so that `sum(power) * (ks[2] - ks[1]) ≈ mean(abs2, u)`.
*  `ks` : The angular wavenumbers corresponding to `power`.
"""
function momentum_function(u,s)
    N = length(u)
    fu = rfft(u)
    power = abs2.(fu) ./ N^2 ./ (2*pi/s[end]) 
    power[2:(iseven(N) ? end-1 : end)] .*= 2
    sr = 1.0/diff(s)[1]
    ks = rfftfreq(N,sr).*(2*pi)
    return power, ks
end

"""
    momentum_function(state::BasisEigenstate, billiard::AbsBilliard; ppw::Real = 5.0, multithreaded::Bool = true) → (power::Vector, ks::Vector)

Computes the momentum-space representation of a basis eigenstate's boundary
function directly from `state`, by composing [`boundary_function`](@ref) with
[`momentum_function(bf)`](@ref momentum_function), which selects the FFT path on
a uniform arclength grid and the quadrature path otherwise.

## Arguments
* `state`: The basis eigenstate for which the boundary momentum function is
  computed.
* `billiard`: The billiard the state was computed on.

## Keyword arguments
*  `ppw::Real = 5.0` : Oversampling factor passed to [`boundary_function`](@ref)
   controlling the boundary point density.
*  `multithreaded::Bool = true` : Whether the underlying gradient matrix
   construction is multithreaded.

## Returns
*  `power` : The normalized power spectrum of the boundary function.
*  `ks` : The angular wavenumbers corresponding to `power`.
"""
function momentum_function(state::BasisEigenstate, billiard::AbsBilliard; ppw::Real=5.0, multithreaded::Bool=true)
    return momentum_function(boundary_function(state, billiard; ppw, multithreaded))
end

"""
    momentum_function(u::AbstractVector, s::AbstractVector, ds::AbstractVector; rtol::Real = 100*eps(...)) → (power::Vector, ks::Vector)

Computes the one-sided boundary momentum distribution `|c_m|²` of a boundary
function `u(s)` from its physical arc-length coordinates `s` and quadrature
weights `ds`, without assuming `s` is uniformly spaced.

## Description
If `s` is (to within `rtol`) uniformly spaced, the fast one-sided real FFT
path [`momentum_function(u, s)`](@ref momentum_function) is used (normalized
identically). Otherwise, each coefficient is evaluated directly by physical
quadrature,

```math
c_m = \\frac{1}{L}\\int_0^L u(s)\\, e^{-ik_m s}\\, ds \\approx \\frac{1}{L}\\sum_j u_j\\, e^{-ik_m s_j}\\, ds_j,
```

with `L = sum(ds)` and `k_m = 2\\pi m/L`, `m = 0,\\dots,\\lfloor N/2\\rfloor`.
This is needed for boundary-integral-method (BIM) boundary functions, whose
Kress-graded discretization is not, in general, uniformly spaced in arc
length (see [`GlobalCornerGrading`](@ref)).

## Arguments
* `u`: The boundary function values.
* `s`: The physical arc-length coordinates of `u`.
* `ds`: The physical quadrature weights corresponding to `u`.

## Keyword arguments
*  `rtol::Real = 100*eps(T)` : Relative tolerance used to detect uniform arc-length spacing.

## Returns
*  `power` : The one-sided boundary momentum weight `|c_m|²`.
*  `ks` : The angular wavenumbers corresponding to `power`.
"""
function momentum_function(u::AbstractVector{U}, s::AbstractVector{T}, ds::AbstractVector{T}; rtol::Real=100*eps(T)) where {U<:Number,T<:Real}
    N = length(u)
    N == length(s) == length(ds) || throw(DimensionMismatch("u, s and ds must have equal length"))
    Δs = s[2]-s[1]
    uniform = all(isapprox(s[i+1]-s[i], Δs; rtol=rtol, atol=eps(T)*max(one(T),abs(Δs))) for i in 2:N-1)
    if uniform && U<:Real
        return momentum_function(u, s)
    end
    L = sum(ds)
    M = div(N,2)
    ks = T.(2*pi/L.*(0:M))
    power = Vector{T}(undef, M+1)
    @fastmath @inbounds for m in 0:M
        km = ks[m+1]
        acc = zero(Complex{T})
        @simd for j in eachindex(u)
            acc += u[j]*cis(-km*s[j])*ds[j]
        end
        power[m+1] = abs2(acc/L)
    end
    if U<:Real
        lastdouble = iseven(N) ? M : M+1
        lastdouble >= 2 && (power[2:lastdouble] .*= 2)
    end
    return power, ks
end

# Restriction of a per-node vector to the outer loop; the whole vector (no copy) when it is the outer loop.
_outer_loop(x::AbstractVector, outer::UnitRange{Int}) = outer == eachindex(x) ? x : x[outer]

"""
    momentum_function(bf::BoundaryFunction) → (power::Vector, ks::Vector)

Compute the momentum-space representation of the boundary function `bf` on its
outer loop with [`momentum_function(u, s, ds)`](@ref momentum_function), which
selects the fast FFT path for a uniform arclength grid and the quadrature path
otherwise.

## Returns
*  `power` : The one-sided boundary momentum weight `|c_m|²`.
*  `ks` : The angular wavenumbers corresponding to `power`.
"""
function momentum_function(bf::BoundaryFunction)
    return momentum_function(_outer_loop(bf.u, bf.outer), _outer_loop(bf.s, bf.outer), _outer_loop(bf.ds, bf.outer))
end

"""
    momentum_function(state::BIMEigenstate) → (power::Vector, ks::Vector)

Computes the momentum-space representation of a [`BIMEigenstate`](@ref)
that stores its boundary normal derivative, via the non-uniform-arc-length-
aware [`momentum_function(u, s, ds)`](@ref momentum_function) applied
directly to the precomputed `state.u`/`state.pts`, since the BIM boundary
discretization is not, in general, uniformly spaced in arc length.
"""
function momentum_function(state::BIMEigenstate)
    return momentum_function(_stored_boundary_u(state), state.pts.s, state.pts.ds)
end

# Solver-free form: no `solver` is available to recompute a missing `state.u`, so this forwards to the 1-arg
# non-uniform-arclength-aware form.
momentum_function(state::BIMEigenstate, billiard::AbsBilliard) = momentum_function(state)

"""
    momentum_function(state::BIMEigenstate, billiard::AbsBilliard, solver::AbsBIMSolver; multithreaded::Bool = true) → (power::Vector, ks::Vector)

Computes the momentum-space representation of a [`BIMEigenstate`](@ref) via
[`boundary_function(state, billiard, solver)`](@ref), recomputing `u` when
unavailable on `state` (see that method), then applying the non-uniform-
arc-length-aware [`momentum_function(u, s, ds)`](@ref momentum_function).
"""
function momentum_function(state::BIMEigenstate, billiard::AbsBilliard, solver::AbsBIMSolver; multithreaded::Bool=true)
    u, s, _ = boundary_function(state, billiard, solver; multithreaded)
    return momentum_function(u, s, state.pts.ds)
end

"""
    boundary_function(states::AbstractVector{<:BasisEigenstate}, billiard::AbsBilliard; ppw::Real = 5.0, multithreaded::Bool = true) → Vector{BoundaryFunction}

Boundary functions of several basis eigenstates computed in one batch through
[`boundary_states`](@ref): states sharing a basis evaluation share the boundary
grid and the gradient matrices. The grid of a group uses its largest wavenumber.
"""
function boundary_function(states::AbstractVector{<:BasisEigenstate}, billiard::AbsBilliard; ppw::Real=5.0, multithreaded::Bool=true)
    return [boundary_function(s, billiard) for s in boundary_states(states, billiard; ppw, multithreaded)]
end

"""
    boundary_function(states::AbstractVector{<:BIMEigenstate}, billiard::AbsBilliard, solver::AbsBIMSolver; multithreaded::Bool = true) → Vector{BoundaryFunction}

Boundary function of every BIM state, see the single-state method.
"""
function boundary_function(states::AbstractVector{<:BIMEigenstate}, billiard::AbsBilliard, solver::AbsBIMSolver; multithreaded::Bool=true)
    return [boundary_function(s, billiard, solver; multithreaded) for s in states]
end

boundary_function(states::AbstractVector{<:BIMEigenstate}, billiard::AbsBilliard) = [boundary_function(s, billiard) for s in states]

################################################################################
# SpectralData API
################################################################################

"""
    boundary_function(data::SpectralData, i::Integer; kwargs...) → BoundaryFunction

Compute the [`BoundaryFunction`](@ref) of the `i`-th eigenstate stored in `data`.
"""
function boundary_function(data::SpectralData, i::Integer; kwargs...)
    return _apply_state(boundary_function, _require_states(data)[i], data.billiard, data.solver; kwargs...)
end

"""
    boundary_function(data::SpectralData; kwargs...) → Vector{BoundaryFunction}

Compute the [`BoundaryFunction`](@ref) of every eigenstate stored in `data`,
with one entry per state, the same layout as `wavefunction(data)` and
`husimi_function(data)`. Use `boundary_function(data, i)` for a single state.
"""
function boundary_function(data::SpectralData; kwargs...)
    return _apply_state(boundary_function, _require_states(data), data.billiard, data.solver; kwargs...)
end

"""
    momentum_function(data::SpectralData, i::Integer; kwargs...) → (power, ks)

Compute the momentum-space representation of the `i`-th eigenstate stored in `data`.
"""
function momentum_function(data::SpectralData, i::Integer; kwargs...)
    return _apply_state(momentum_function, _require_states(data)[i], data.billiard, data.solver; kwargs...)
end

"""
    momentum_function(data::SpectralData; kwargs...) → (powers, kss)

Compute the momentum-space representation of every eigenstate stored in `data`,
returning one entry per state in `powers` and `kss`, the same layout as
`boundary_function(data)`. Use `momentum_function(data, i)` for the unwrapped
`(power, ks)` of a single state.
"""
function momentum_function(data::SpectralData; kwargs...)
    states = _require_states(data)
    results = [momentum_function(data, i; kwargs...) for i in eachindex(states)]
    return first.(results), getindex.(results, 2)
end
