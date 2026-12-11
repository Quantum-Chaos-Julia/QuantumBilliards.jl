################################################################################
# BIM WAVEFUNCTION RECONSTRUCTION
#
# Dirichlet eigenfunctions are reconstructed from either the native BIM layer
# density or the physical boundary normal derivative u = ∂ₙψ:
#
#     DLP density:       ψ = D_k μ
#     CFIE density:      ψ ∝ -(D_k + i k S_k) μ
#     physical ∂ₙψ:      ψ = 1/4 ∫∂Ω Y₀(k|x-q|) u(q) ds_q
#
# Chebyshev acceleration requires only Hankel functions:
#
#     DLP:    H₁⁽¹⁾
#     CFIE:   H₀⁽¹⁾, H₁⁽¹⁾
#     SLP:    H₀⁽¹⁾ through Y₀ = Im H₀⁽¹⁾.
#
# Direct and Chebyshev evaluation use separate kernels so that all types in the
# threaded spatial loop remain concrete.
################################################################################

############## HELPER FUNCTIONS #############

"""
    pad_limits(xlim, ylim; padding::Real = 0.01) → (xlim, ylim)

Expand the limits `xlim` and `ylim` by `padding` on every side.
"""
function pad_limits(xlim, ylim; padding::Real = 0.01)
    return (xlim[1] - padding, xlim[2] + padding), (ylim[1] - padding, ylim[2] + padding)
end

"""
    debroglie_grid_size(k::Real, d::Real, ppw::Real) → n::Int

Number of grid points needed to sample a length `d` at `ppw` points per de
Broglie wavelength `2π/k`, floored at a minimum of 512 points.
"""
debroglie_grid_size(k::Real, d::Real, ppw::Real) = max(round(Int, k * d * ppw / (2 * pi)), 512)

# Uniform grid of `n` points of type `T` spanning `lim = (lo, hi)`.
_uniform_grid(::Type{T}, lim, n::Integer) where {T<:Real} = collect(range(T(lim[1]), T(lim[2]), length = n))

"""
    rectify_grid(grid::AbstractVector{<:Real}) → AbstractVector

For a grid that spans zero, return the strictly positive half of the grid after
shifting the grid point nearest zero to the origin; any other grid is returned
unchanged. Used to restrict wavefunction grids to the fundamental domain of
bases with `XAxisReflection` or `YAxisReflection` symmetry.
"""
function rectify_grid(grid::AbstractVector{T}) where {T<:Real}
    if grid[1] <= zero(T) <= grid[end]
        idx = argmin(abs.(grid))
        new_grid = grid .- grid[idx]
        return new_grid[new_grid .> zero(T)]
    end
    return grid
end

"""
    boundary_limits(curves; grd=1000, padding=0.01)

Bounding box of a collection of boundary curves, sampled densely and padded on every side.

## Arguments
* `curves`: Boundary curves.

## Keyword Arguments
* `grd::Int=1000`: Sampling density parameter; each curve of length `L` is sampled with `max(512, round(Int, grd/L))` points.
* `padding::Real=0.01`: Margin added on every side.

## Returns
* `Tuple`: `((xmin, xmax), (ymin, ymax))` of the padded limits.
"""
function boundary_limits(curves; grd::Int = 1000, padding::Real = 0.01)
    T = typeof(first(curves).length)
    x_bnd = Vector{T}(); y_bnd = Vector{T}()
    for crv in curves
        L = crv.length
        N_bnd = max(512, round(Int, grd / L))
        t = range(0.0, 1.0, N_bnd)
        pts = curve(crv, t)
        append!(x_bnd, getindex.(pts, 1)); append!(y_bnd, getindex.(pts, 2))
    end
    xlim = extrema(x_bnd); ylim = extrema(y_bnd)
    return pad_limits(xlim, ylim; padding)
end


@inline function _is_inside_full(billiard::Bi, pt::SVector{2,T}) where {T<:Real,Bi<:AbsBilliard}
    return _is_inside_full(billiard.fundamental_domain, billiard, pt)
end

@inline function _is_inside_full(::AbsDomain, billiard::AbsBilliard, pt::SVector{2,T}) where {T<:Real}
    BilliardGeometry.is_inside(billiard, pt) && return true
    @inbounds for sym in billiard.symmetries
        BilliardGeometry.is_inside(billiard, BilliardGeometry.apply_symmetry(sym, pt)) && return true
    end
    return false
end

# Holes are specified in the full physical frame, so they are tested at `pt`
# itself while the outer region is tested on `pt` and its symmetry images.
function _is_inside_full(domain::AbsMultiplyConnectedDomain, billiard::AbsBilliard, pt::SVector{2,T}) where {T<:Real}
    any(BilliardGeometry.is_inside(h, pt) for h in domain.holes) && return false
    in_outer(p) = any(all(BilliardGeometry.is_inside(sd, p)) for sd in domain.subdomains)
    in_outer(pt) && return true
    @inbounds for sym in billiard.symmetries
        in_outer(BilliardGeometry.apply_symmetry(sym, pt)) && return true
    end
    return false
end


# Extent of the fundamental frame. For a multiply connected domain the physical outer curves alone can miss the symmetry walls
# (e.g. only the edge x = 1 of the triangle 0 <= y <= x <= 1), so the subdomain boundaries are used in full.
_fundamental_extent_curves(billiard::AbsBilliard) = _fundamental_extent_curves(billiard.fundamental_domain, billiard)
_fundamental_extent_curves(::AbsDomain, billiard::AbsBilliard) = get_outer_boundary_curves(billiard)
function _fundamental_extent_curves(domain::AbsMultiplyConnectedDomain, ::AbsBilliard)
    curves = AbsCurve[]
    for sd in domain.subdomains
        append!(curves, sd.boundary)
    end
    return curves
end

function _wavefunction_grid(k::T, billiard::Bi, ppw::T; inside_only::Bool = true, fundamental_only::Bool = true) where {T<:Real,Bi<:AbsBilliard}
    curves = fundamental_only ? _fundamental_extent_curves(billiard) : full_boundary(billiard)
    xlim, ylim = boundary_limits(curves); dx = T(2pi) / (ppw * k)
    nx = max(512, ceil(Int, (xlim[2] - xlim[1]) / dx) + 1); ny = max(512, ceil(Int, (ylim[2] - ylim[1]) / dx) + 1)
    xgrid = _uniform_grid(T, xlim, nx); ygrid = _uniform_grid(T, ylim, ny)
    pts = vec([SVector{2,T}(x, y) for x in xgrid, y in ygrid])
    if inside_only
        mask = BitVector(undef, length(pts))
        inside = fundamental_only ? BilliardGeometry.is_inside : _is_inside_full
        Threads.@threads for i in eachindex(pts)
            mask[i] = inside(billiard, pts[i])
        end
        indices = findall(mask)
    else
        indices = collect(eachindex(pts))
    end
    return xgrid, ygrid, pts, indices, nx, ny
end

@inline function _y0(r::T, k::T, cheb::ChebHankelPlanH, ::Val{:cheb}, ::Type{T}) where {T<:Real}
    rf = Float64(r); p, t = panel_t(cheb, rf)
    return T(imag(eval_h(cheb, p, t, rf)))
end

@inline _y0(r::T, k::T, ::Nothing, ::Val{:direct}, ::Type{T}) where {T<:Real} = T(Bessels.bessely0(k * r))

@inline function _h1(r::T, k::T, cheb::ChebHankelPlanH, ::Val{:cheb}, ::Type{T}) where {T<:Real}
    rf = Float64(r); p, t = panel_t(cheb, rf)
    return Complex{T}(eval_h(cheb, p, t, rf))
end

@inline _h1(r::T, k::T, ::Nothing, ::Val{:direct}, ::Type{T}) where {T<:Real} = Complex{T}(Bessels.hankelh1(1, k * r))

@inline function _h01(r::T, k::T, cheb::Tuple{ChebHankelPlanH,ChebHankelPlanH}, ::Val{:cheb}, ::Type{T}) where {T<:Real}
    rf = Float64(r); p, t = panel_t(cheb[1], rf)
    return Complex{T}(eval_h(cheb[1], p, t, rf)), Complex{T}(eval_h(cheb[2], p, t, rf))
end

@inline function _h01(r::T, k::T, ::Nothing, ::Val{:direct}, ::Type{T}) where {T<:Real}
    z = k * r
    return Complex{T}(Bessels.hankelh1(0, z)), Complex{T}(Bessels.hankelh1(1, z))
end

"""
    ϕ_slp(x::T, y::T, k::T, bd::BoundaryPoints{T}, u::AbstractVector{K}, cheb, mode::Val) where {T<:Real,K<:Number}

Evaluate the single-layer reconstruction of a Dirichlet eigenfunction at `(x,y)` from its physical boundary normal derivative `u = ∂ₙψ`.

The reconstruction is

    ψ(x) = 1/4 ∫∂Ω Y₀(k|x-q|)u(q)ds_q,

discretized using the boundary quadrature weights `bd.ds`. The cylindrical function is evaluated either directly or from a Chebyshev approximation according to `mode`.

## Arguments
- `x::T`, `y::T`: Cartesian coordinates of the evaluation point.
- `k::T`: Wave number.
- `bd::BoundaryPoints{T}`: Full physical boundary discretization.
- `u::AbstractVector{K}`: Physical boundary normal derivative `∂ₙψ`.
- `cheb`: Chebyshev Hankel plan, or `nothing` for direct evaluation.
- `mode::Val`: Evaluation mode, `Val(:cheb)` or `Val(:direct)`.

## Returns
- Reconstructed eigenfunction value at `(x,y)`.
"""
@inline function ϕ_slp(x::T, y::T, k::T, bd::BoundaryPoints{T}, u::AbstractVector{K}, cheb, mode::Val) where {T<:Real,K<:Number}
    acc = zero(promote_type(T, K))
    @inbounds for j in eachindex(u)
        p = bd.xy[j]; dx = x - p[1]; dy = y - p[2]; r2 = muladd(dx, dx, dy * dy)
        r2 == zero(T) && continue
        r = sqrt(r2); acc += _y0(r, k, cheb, mode, T) * bd.ds[j] * u[j]
    end
    return acc * T(0.25)
end

"""
    ϕ_dlp(x::T, y::T, k::T, bd::BoundaryPoints{T}, μ::AbstractVector{K}, cheb, mode::Val) where {T<:Real,K<:Number}

Evaluate the double-layer potential at `(x,y)` from a DLP layer density `μ`.

For the outgoing Helmholtz Green function `G = (i/4)H₀⁽¹⁾(kr)`, the reconstruction is evaluated using its normal derivative and the boundary quadrature weights `bd.ds`. The Hankel function is evaluated either directly or from a Chebyshev approximation according to `mode`.

## Arguments
- `x::T`, `y::T`: Cartesian coordinates of the evaluation point.
- `k::T`: Wave number.
- `bd::BoundaryPoints{T}`: Full physical boundary discretization.
- `μ::AbstractVector{K}`: DLP layer density.
- `cheb`: Chebyshev `H₁⁽¹⁾` plan, or `nothing` for direct evaluation.
- `mode::Val`: Evaluation mode, `Val(:cheb)` or `Val(:direct)`.

## Returns
- Double-layer potential at `(x,y)`.
"""
@inline function ϕ_dlp(x::T, y::T, k::T, bd::BoundaryPoints{T}, μ::AbstractVector{K}, cheb, mode::Val) where {T<:Real,K<:Number}
    acc = zero(promote_type(K, Complex{T})); k4 = k * T(0.25)
    @inbounds for j in eachindex(μ)
        p = bd.xy[j]; n = bd.normal[j]; dx = x - p[1]; dy = y - p[2]; r2 = muladd(dx, dx, dy * dy)
        r2 == zero(T) && continue
        r = sqrt(r2); inn = muladd(dx, n[1], dy * n[2])
        acc += (im * k4) * _h1(r, k, cheb, mode, T) * (inn / r) * μ[j] * bd.ds[j]
    end
    return acc
end

"""
    ϕ_cfie(x::T, y::T, k::T, bd::BoundaryPoints{T}, μ::AbstractVector{K}, cheb, mode::Val) where {T<:Real,K<:Number}

Evaluate the combined-field potential at `(x,y)` from a CFIE layer density `μ`.

The reconstruction combines double- and single-layer Helmholtz potentials using the CFIE discretization stored in `bd`. Both `H₀⁽¹⁾` and `H₁⁽¹⁾` are evaluated either directly or from Chebyshev approximations according to `mode`.

## Arguments
- `x::T`, `y::T`: Cartesian coordinates of the evaluation point.
- `k::T`: Wave number.
- `bd::BoundaryPoints{T}`: Full physical boundary discretization.
- `μ::AbstractVector{K}`: CFIE layer density.
- `cheb`: Tuple of Chebyshev `H₀⁽¹⁾` and `H₁⁽¹⁾` plans, or `nothing` for direct evaluation.
- `mode::Val`: Evaluation mode, `Val(:cheb)` or `Val(:direct)`.

## Returns
- Combined-field potential at `(x,y)`.
"""
@inline function ϕ_cfie(x::T, y::T, k::T, bd::BoundaryPoints{T}, μ::AbstractVector{K}, cheb, mode::Val) where {T<:Real,K<:Number}
    acc = zero(promote_type(K, Complex{T})); k2 = k * T(0.5)
    @inbounds for j in eachindex(μ)
        p = bd.xy[j]; t = bd.tangent[j]; dx = x - p[1]; dy = y - p[2]; r2 = muladd(dx, dx, dy * dy)
        r2 == zero(T) && continue
        r = sqrt(r2); h0, h1 = _h01(r, k, cheb, mode, T)
        A = k2 * muladd(t[2], dx, -t[1] * dy) / r; B = k2 * hypot(t[1], t[2])
        acc -= bd.ws[j] * μ[j] * (im * A * h1 - B * h0)
    end
    return acc
end

"""
    ϕ_barrier(x::T, y::T, k::T, bd::BoundaryPoints{T}, μ::AbstractVector{K}, cheb, mode::Val) where {T<:Real,K<:Number}

Evaluate the field `ψ = −(Kμ + S_Γφ)` of a [`BarrierBIMSolver`](@ref) state at `(x,y)` from the stacked density `[μ; φ]`.

The outer nodes (component `1` of `bd.w_dm`) contribute the combined-field potential of [`ϕ_cfie`](@ref); the barrier nodes contribute the single layer `−Σ h (i/2) H₀⁽¹⁾(kr) φ` with `h = bd.ws`.

## Arguments
- `x::T`, `y::T`: Cartesian coordinates of the evaluation point.
- `k::T`: Wave number.
- `bd::BoundaryPoints{T}`: Merged outer and barrier discretization.
- `μ::AbstractVector{K}`: Stacked density on all nodes.
- `cheb`: Tuple of Chebyshev `H₀⁽¹⁾` and `H₁⁽¹⁾` plans, or `nothing` for direct evaluation.
- `mode::Val`: Evaluation mode, `Val(:cheb)` or `Val(:direct)`.

## Returns
- Field value at `(x,y)`, accurate at a few barrier node spacings from the barrier.
"""
@inline function ϕ_barrier(x::T, y::T, k::T, bd::BoundaryPoints{T}, μ::AbstractVector{K}, cheb, mode::Val) where {T<:Real,K<:Number}
    acc = zero(promote_type(K, Complex{T})); k2 = k * T(0.5); No = searchsortedlast(bd.w_dm, one(T))
    @inbounds for j in 1:No
        p = bd.xy[j]; t = bd.tangent[j]; dx = x - p[1]; dy = y - p[2]; r2 = muladd(dx, dx, dy * dy)
        r2 == zero(T) && continue
        r = sqrt(r2); h0, h1 = _h01(r, k, cheb, mode, T)
        A = k2 * muladd(t[2], dx, -t[1] * dy) / r; B = k2 * hypot(t[1], t[2])
        acc -= bd.ws[j] * μ[j] * (im * A * h1 - B * h0)
    end
    @inbounds for j in No+1:length(μ)
        p = bd.xy[j]; dx = x - p[1]; dy = y - p[2]; r2 = muladd(dx, dx, dy * dy)
        r2 == zero(T) && continue
        h0, _ = _h01(sqrt(r2), k, cheb, mode, T)
        acc -= bd.ws[j] * μ[j] * (im * T(0.5)) * h0
    end
    return acc
end

# Extract the concrete DLP/CFIE kernel a BIMEigenstate's boundary data was built from,
# whether `solver` is the kernel itself (SweepBIMSolver) or an accelerated wrapper around it.
_bim_kernel(solver::SweepBIMSolver) = solver
_bim_kernel(solver::AcceleratedBIMSolver) = solver.kernel

function _cheb_interval(ks, bds, xgrid, ygrid)
    xmin = Float64(first(xgrid)); xmax = Float64(last(xgrid)); ymin = Float64(first(ygrid)); ymax = Float64(last(ygrid)); rmax = 0.0
    @inbounds for bd in bds, p in bd.xy
        x = Float64(p[1]); y = Float64(p[2])
        rmax = max(rmax, hypot(xmin - x, ymin - y), hypot(xmin - x, ymax - y), hypot(xmax - x, ymin - y), hypot(xmax - x, ymax - y))
    end
    kc = ComplexF64.(ks)
    return kc, hankel_z_chebyshev_cutoff / maximum(abs, kc), 1.05 * rmax
end

function _density_kernel(solver::DLP, ks, bds, xgrid, ygrid, cfg)
    kc, rmin, rmax = _cheb_interval(ks, bds, xgrid, ygrid)
    hp, _, _ = _tune_cheb_plans(rmin, rmax, kc, cfg; h_orders = (1,))
    return hp.h1, ϕ_dlp
end

function _density_kernel(solver::CFIE, ks, bds, xgrid, ygrid, cfg)
    kc, rmin, rmax = _cheb_interval(ks, bds, xgrid, ygrid)
    hp, _, _ = _tune_cheb_plans(rmin, rmax, kc, cfg; h_orders = (0, 1))
    return collect(zip(hp.h0, hp.h1)), ϕ_cfie
end

function _density_kernel(solver::BarrierBIMSolver, ks, bds, xgrid, ygrid, cfg)
    kc, rmin, rmax = _cheb_interval(ks, bds, xgrid, ygrid)
    hp, _, _ = _tune_cheb_plans(rmin, rmax, kc, cfg; h_orders = (0, 1))
    return collect(zip(hp.h0, hp.h1)), ϕ_barrier
end

# Fill value for grid points excluded by a mask (real or complex `V`):
# `NaN` (both real/imaginary parts, when applicable) so Makie's
# heatmap/surface plots render exterior points transparently via their
# default `nan_color`, or `zero(V)` otherwise.
@inline _mask_fill(::Type{V}, nan_mask::Bool) where {V<:Real} = nan_mask ? convert(V, NaN) : zero(V)
@inline _mask_fill(::Type{V}, nan_mask::Bool) where {V<:Complex} = nan_mask ? V(NaN, NaN) : zero(V)

function _evaluate_wavefunctions(ks::Vector{T}, us::Vector{Vector{K}}, bds::Vector{P}, pts, indices, nx::Int, ny::Int, plans, ϕ::F, mode::M; min_chunk::Int = 4096, show_progress::Bool = true, nan_mask::Bool = false) where {T<:Real,K<:Number,P<:BoundaryPoints,F,M<:Val}
    V = ϕ === ϕ_slp ? promote_type(T, K) : promote_type(K, Complex{T})
    out = Vector{Matrix{V}}(undef, length(ks)); n = length(indices)
    nt = max(1, min(Threads.nthreads(), cld(n, min_chunk))); q, r = divrem(n, nt)
    @maybe_showprogress show_progress for i in eachindex(ks)
        ψ = fill(_mask_fill(V, nan_mask), nx * ny); k = ks[i]; u = us[i]; bd = bds[i]; plan = plans === nothing ? nothing : plans[i]
        Threads.@threads :static for t in 1:nt
            lo = (t - 1) * q + min(t - 1, r) + 1; hi = lo + q - 1 + (t <= r)
            @inbounds for j in lo:hi
                idx = indices[j]; p = pts[idx]
                ψ[idx] = ϕ(p[1], p[2], k, bd, u, plan, mode)
            end
        end
        out[i] = reshape(ψ, nx, ny)
    end
    return out
end

"""
    wavefunction(states::AbstractVector{<:BIMEigenstate{K,T}}, billiard::AbsBilliard, solver::AbsBIMSolver; ppw::Real = 5, inside_only::Bool = true, fundamental_only::Bool = true, min_chunk::Int = 4096, use_chebyshev::Bool = true, show_progress::Bool = true, cheb_config::ChebyshevConfig = ChebyshevConfig(T), nan_mask::Bool = false) where {K<:Number,T<:Real}

Reconstruct BIM eigenstates on a common Cartesian grid.

## Arguments
- `states::AbstractVector{<:BIMEigenstate{K,T}}`: BIM eigenstates.
- `billiard::AbsBilliard`: Billiard the states were computed on (no longer stored on the state itself).
- `solver::AbsBIMSolver`: Solver the states were computed with (either the `SweepBIMSolver` kernel itself, or an `AcceleratedBIMSolver` wrapping one) — used only to select the DLP/CFIE reconstruction kernel via `_bim_kernel`.

## Keyword Arguments
- `ppw::Real = 5`: Grid points per wavelength.
- `inside_only::Bool = true`: Evaluate only inside the billiard.
- `fundamental_only::Bool = true`: Restrict the reconstruction grid extent
  and (when `inside_only = true`) the mask to `billiard`'s fundamental
  domain alone, rather than the complete physical domain. `vec`/`u` are
  already expanded onto the complete boundary regardless of this flag, so
  density evaluation on the restricted grid remains correct. Matches
  `plot_boundary!`'s fundamental-domain outline convention.
- `min_chunk::Int = 4096`: Minimum spatial points per active thread.
- `use_chebyshev::Bool = true`: Use Chebyshev-accelerated Hankel evaluation.
- `show_progress::Bool = true`: Display reconstruction progress.
- `cheb_config::ChebyshevConfig = ChebyshevConfig(T)`: Chebyshev configuration.
- `nan_mask::Bool = false`: When `inside_only = true`, fill exterior
  values with `NaN` instead of zero (e.g. so plotting functions render them
  transparently).

## Returns
- `Vector{Wavefunction}`: One [`Wavefunction`](@ref) per state, carrying the `k` of its state. All objects share the coordinate vectors `x` and `y`.
"""
function wavefunction(states::AbstractVector{<:BIMEigenstate{K,T}}, billiard::AbsBilliard, solver::AbsBIMSolver; kwargs...) where {K<:Number,T<:Real}
    return _bim_wavefunctions(states, billiard, _bim_kernel(solver); kwargs...)
end

"""
    wavefunction(states::AbstractVector{<:BIMEigenstate{K,T}}, billiard::AbsBilliard; kwargs...) where {K<:Number,T<:Real}

Solver-free reconstruction of BIM eigenstates that store the boundary normal derivative `u`, through the single-layer formula on the complete boundary (all loops for billiards with holes). Keywords are those of the solver-taking method.

Throws an `ArgumentError` when a state has `u === nothing`.

## Returns
- `Vector{Wavefunction}`: One [`Wavefunction`](@ref) per state, sharing the coordinate vectors `x` and `y`.
"""
function wavefunction(states::AbstractVector{<:BIMEigenstate{K,T}}, billiard::AbsBilliard; kwargs...) where {K<:Number,T<:Real}
    return _bim_wavefunctions(states, billiard, nothing; kwargs...)
end

"""
    wavefunction(state::BIMEigenstate, billiard::AbsBilliard; kwargs...) → Wavefunction

Solver-free reconstruction of one BIM eigenstate with stored `u`; see the vector method.
"""
function wavefunction(state::BIMEigenstate{K,T}, billiard::AbsBilliard; kwargs...) where {K<:Number,T<:Real}
    return only(wavefunction([state], billiard; kwargs..., show_progress = false))
end

function _bim_wavefunctions(states::AbstractVector{<:BIMEigenstate{K,T}}, billiard::AbsBilliard, kernel; ppw::Real = 5, inside_only::Bool = true, fundamental_only::Bool = true, min_chunk::Int = 4096, use_chebyshev::Bool = true, show_progress::Bool = true, cheb_config::ChebyshevConfig = ChebyshevConfig(T), nan_mask::Bool = false) where {K<:Number,T<:Real}
    isempty(states) && throw(ArgumentError("states must be nonempty"))
    P = typeof(first(states).pts)
    ks = T[real(s.k) for s in states]; bds = P[s.pts for s in states]
    density = kernel !== nothing && all(s.vec !== nothing for s in states)
    density || all(s.u !== nothing for s in states) || throw(ArgumentError("states must all store the boundary normal derivative `u` (or the layer density `vec` with a solver)"))
    us = density ? Vector{K}[s.vec::Vector{K} for s in states] : Vector{K}[s.u::Vector{K} for s in states]
    bval = T(ppw)
    xgrid, ygrid, pts, indices, nx, ny = _wavefunction_grid(maximum(ks), billiard, bval; inside_only, fundamental_only)
    if density
        if use_chebyshev
            plans, ϕ = _density_kernel(kernel, ks, bds, xgrid, ygrid, cheb_config)
            Psi = _evaluate_wavefunctions(ks, us, bds, pts, indices, nx, ny, plans, ϕ, Val(:cheb); min_chunk, show_progress, nan_mask)
        else
            ϕ = kernel isa DLP ? ϕ_dlp : kernel isa BarrierBIMSolver ? ϕ_barrier : ϕ_cfie
            Psi = _evaluate_wavefunctions(ks, us, bds, pts, indices, nx, ny, nothing, ϕ, Val(:direct); min_chunk, show_progress, nan_mask)
        end
    else
        if use_chebyshev
            kc, rmin, rmax = _cheb_interval(ks, bds, xgrid, ygrid)
            hp, _, _ = _tune_cheb_plans(rmin, rmax, kc, cheb_config; h_orders = (0,))
            Psi = _evaluate_wavefunctions(ks, us, bds, pts, indices, nx, ny, hp.h0, ϕ_slp, Val(:cheb); min_chunk, show_progress, nan_mask)
        else
            Psi = _evaluate_wavefunctions(ks, us, bds, pts, indices, nx, ny, nothing, ϕ_slp, Val(:direct); min_chunk, show_progress, nan_mask)
        end
    end
    return [Wavefunction(Psi[i], xgrid, ygrid, ks[i]) for i in eachindex(Psi)]
end

"""
    wavefunction(state::BIMEigenstate{K,T}, billiard::AbsBilliard, solver::AbsBIMSolver; ppw::Real = 5, inside_only::Bool = true, fundamental_only::Bool = true, min_chunk::Int = 4096, use_chebyshev::Bool = true, cheb_config::ChebyshevConfig = ChebyshevConfig(T), nan_mask::Bool = false) where {K<:Number,T<:Real}

Reconstruct one BIM eigenstate.

## Arguments
- `state::BIMEigenstate{K,T}`: BIM eigenstate.
- `billiard::AbsBilliard`: Billiard the state was computed on.
- `solver::AbsBIMSolver`: Solver the state was computed with.

## Keyword Arguments
- `ppw::Real = 5`: Grid points per wavelength.
- `inside_only::Bool = true`: Evaluate only inside the billiard.
- `fundamental_only::Bool = true`: Restrict the reconstruction grid extent
  and (when `inside_only = true`) the mask to `billiard`'s fundamental
  domain alone, rather than the complete physical domain. `vec`/`u` are
  already expanded onto the complete boundary regardless of this flag, so
  density evaluation on the restricted grid remains correct. Matches
  `plot_boundary!`'s fundamental-domain outline convention.
- `min_chunk::Int = 4096`: Minimum spatial points per active thread.
- `use_chebyshev::Bool = true`: Use Chebyshev-accelerated Hankel evaluation.
- `cheb_config::ChebyshevConfig = ChebyshevConfig(T)`: Chebyshev configuration.
- `nan_mask::Bool = false`: When `inside_only = true`, fill exterior
  values with `NaN` instead of zero (e.g. so plotting functions render them
  transparently).

## Returns
- `Wavefunction`: The reconstructed wavefunction with `k = state.k`; it iterates as `(psi, x, y)`.
"""
function wavefunction(state::BIMEigenstate{K,T}, billiard::AbsBilliard, solver::AbsBIMSolver; ppw::Real = 5, inside_only::Bool = true, fundamental_only::Bool = true, min_chunk::Int = 4096, use_chebyshev::Bool = true, cheb_config::ChebyshevConfig = ChebyshevConfig(T), nan_mask::Bool = false) where {K<:Number,T<:Real}
    return only(wavefunction([state], billiard, solver; ppw, inside_only, fundamental_only, min_chunk, use_chebyshev, show_progress = false, cheb_config, nan_mask))
end

################################################################################
# BASIS WAVEFUNCTION RECONSTRUCTION  ψ(x) = Σⱼ cⱼ φⱼ(k,x),
################################################################################

"""
    compute_psi(state::S, billiard::AbsBilliard, x_grid::AbstractVector, y_grid::AbstractVector; inside_only::Bool = true, memory_limit::Real = 10.0e9, multithreaded::Bool = true, nan_mask::Bool = false) where {S<:BasisEigenstate}

Evaluate the wavefunction of the basis eigenstate `state` on a Cartesian grid.

The basis expansion ψ(x) = Σⱼ cⱼ φⱼ(k,x)
is evaluated through basis-matrix multiplication ψ = B(k)c.

To bound memory usage, the evaluation points are divided into chunks such that
each basis matrix occupies at most approximately `memory_limit`. Each chunk is
constructed with `basis_matrix`, so the standard filtering of numerically small
basis-matrix elements is applied before multiplication by the state vector.

If `inside_only = true`, only points inside the billiard are evaluated;
exterior values are set to zero by default, or `NaN` when `nan_mask = true`.

## Arguments
- `state::S`: Eigenstate whose basis expansion is evaluated.
- `billiard::AbsBilliard`: Billiard defining the interior mask.
- `x_grid::AbstractVector`: Cartesian x coordinates.
- `y_grid::AbstractVector`: Cartesian y coordinates.

## Kwargs
- `inside_only::Bool = true`: Evaluate only inside the billiard.
- `memory_limit::Real = 10.0e9`: Approximate maximum memory in bytes allocated
  to each basis-matrix chunk.
- `multithreaded::Bool = true`: Use multithreaded basis-matrix construction.
- `nan_mask::Bool = false`: When `inside_only = true`, fill exterior
  values with `NaN` instead of zero (e.g. so plotting functions render them
  transparently).

## Returns
- `Psi::Vector{T}`: Flattened wavefunction values with x varying fastest.
"""
function compute_psi(state::S, billiard::AbsBilliard, x_grid, y_grid; inside_only = true, memory_limit = 10.0e9, multithreaded = true, nan_mask::Bool = false) where {S<:BasisEigenstate}
    vec = state.vec; k = state.k_basis; basis = state.basis
    T = eltype(vec)
    pts = [SVector(x, y) for y in y_grid for x in x_grid]
    mask = inside_only ? is_inside(billiard, pts) : trues(length(pts))
    idx = findall(mask); pts_eval = pts[idx]
    Psi = inside_only ? fill(_mask_fill(T, nan_mask), length(pts)) : zeros(T, length(pts))
    chunk_size = max(1, floor(Int, 0.8 * memory_limit / (sizeof(T) * basis.dim)))
    for lo in 1:chunk_size:length(pts_eval)
        hi = min(lo + chunk_size - 1, length(pts_eval))
        ids = lo:hi
        B = basis_matrix(basis, k, pts_eval[ids]; multithreaded)
        Psi[idx[ids]] .= B * vec
    end
    return Psi
end

"""
    wavefunction(state::S, billiard::AbsBilliard; ppw::Real = 5.0, inside_only::Bool = true, fundamental_only::Bool = true, memory_limit::Real = 10.0e9, multithreaded::Bool = true, nan_mask::Bool = false) where {S<:BasisEigenstate}

Compute a basis-expanded eigenstate on a Cartesian grid.
If the basis carries reflection symmetries, the corresponding coordinate
grids are reduced with [`rectify_grid`](@ref). For
`fundamental_only = false`, the result is subsequently unfolded onto the
complete billiard with `apply_symmetries_to_wavefunction`.

## Arguments
- `state::S`: Eigenstate to evaluate.

## Kwargs
- `ppw::Real = 5.0`: Approximate grid points per wavelength.
- `inside_only::Bool = true`: Evaluate only inside the billiard.
- `fundamental_only::Bool = true`: Return the symmetry-reduced fundamental
  domain rather than the unfolded wavefunction.
- `memory_limit::Real = 10.0e9`: Maximum memory in bytes for the full basis
  matrix.
- `multithreaded::Bool = true`: Use multithreaded basis-matrix construction.
- `nan_mask::Bool = false`: When `inside_only = true`, fill exterior
  values with `NaN` instead of zero (e.g. so plotting functions render them
  transparently).

## Returns
- `Wavefunction`: The wavefunction on the Cartesian grid with `k = state.k`; it iterates as `(psi, x, y)`.
"""
function wavefunction(state::S, billiard::AbsBilliard; ppw::Real = 5.0, inside_only::Bool = true, fundamental_only::Bool = true, memory_limit::Real = 10.0e9, multithreaded::Bool = true, nan_mask::Bool = false) where {S<:BasisEigenstate}
    let k = state.k, symmetries = state.basis.symmetries
        type = eltype(state.vec)
        L = CompositeCurve(get_boundary_curves(billiard)).length
        xlim, ylim = boundary_limits(get_boundary_curves(billiard); grd = max(1000, round(Int, k * L * ppw / (2 * pi))))
        dx = xlim[2] - xlim[1]; dy = ylim[2] - ylim[1]
        nx = debroglie_grid_size(k, dx, ppw); ny = debroglie_grid_size(k, dy, ppw)
        x_grid::Vector{type} = _uniform_grid(type, xlim, nx); y_grid::Vector{type} = _uniform_grid(type, ylim, ny)
        if ~isnothing(symmetries)
            has_x = any(s -> s isa BilliardGeometry.XAxisReflection, symmetries)
            has_y = any(s -> s isa BilliardGeometry.YAxisReflection, symmetries)
            if has_y
                x_grid = rectify_grid(x_grid)
                nx = length(x_grid)
            end
            if has_x
                y_grid = rectify_grid(y_grid)
                ny = length(y_grid)
            end
        end
        Psi::Vector{type} = compute_psi(state, billiard, x_grid, y_grid; inside_only, memory_limit, multithreaded, nan_mask)
        Psi2d::Array{type,2} = reshape(Psi, (nx, ny))
        if ~fundamental_only
            if ~isnothing(symmetries)
                Psi2d, x_grid, y_grid = apply_symmetries_to_wavefunction(Psi2d, x_grid, y_grid, symmetries, state.basis.sym_characters)
            end
        end
        return Wavefunction(convert(Matrix{type}, Psi2d), convert(Vector{type}, x_grid), convert(Vector{type}, y_grid), state.k)
    end
end

################################################################################
# SpectralData API
#
# The functions below are the primary entry points for reconstructing
# wavefunctions from a computed SpectralData: `wavefunction(data)` batches
# over every stored state (dispatching on whether it wraps BIMEigenstates,
# reconstructed on one shared grid, or BasisEigenstates, each on its own
# per-state grid), while `wavefunction(data, i)` reconstructs a single state
# and returns the same `Wavefunction` as calling `wavefunction` directly on
# that state.
################################################################################

"""
    wavefunction(states::AbstractVector{<:BasisEigenstate}, billiard::AbsBilliard; kwargs...) → Vector{Wavefunction}

Reconstruct every basis eigenstate in `states` with [`wavefunction(state, billiard)`](@ref), each on its own grid. `kwargs` are forwarded to the single-state method.
"""
function wavefunction(states::AbstractVector{<:BasisEigenstate}, billiard::AbsBilliard; kwargs...)
    return [wavefunction(s, billiard; kwargs...) for s in states]
end

"""
    wavefunction(data::SpectralData; kwargs...)

Reconstruct every eigenstate stored in `data` (see [`compute_spectrum`](@ref),
[`compute_eigenstate`](@ref)) and return a `Vector{Wavefunction}` with one
[`Wavefunction`](@ref) per state. For `data.states::AbstractVector{<:BIMEigenstate}`
this reuses the shared-grid batched reconstruction, so all objects share the
coordinate vectors; for `data.states::AbstractVector{<:BasisEigenstate}` each
state is reconstructed on its own grid. `kwargs` are forwarded to the underlying
single-/batched-state `wavefunction` method.
"""
function wavefunction(data::SpectralData; kwargs...)
    return _apply_state(wavefunction, _require_states(data), data.billiard, data.solver; kwargs...)
end

"""
    wavefunction(data::SpectralData, i::Integer; kwargs...)

Reconstruct the `i`-th eigenstate stored in `data`, returning the same
[`Wavefunction`](@ref) as calling `wavefunction` on the single state directly.
"""
function wavefunction(data::SpectralData, i::Integer; kwargs...)
    return _apply_state(wavefunction, _require_states(data)[i], data.billiard, data.solver; kwargs...)
end