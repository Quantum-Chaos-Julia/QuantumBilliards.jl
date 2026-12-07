################################################################################
# BARRIER BOUNDARY INTEGRAL METHOD
#
# A zero-width Dirichlet barrier Γ (an open arc) is represented by a single-layer
# density σ, while the remaining outer boundary ∂Ω keeps the CFIE density μ:
#
#                       ψ = (D + ikS) μ + S_Γ σ.
#
# DISCRETIZATION OF THE OPEN ARC
# With the arc parametrized by u ∈ [0,1], put
#
#                       x(θ) = γ((1 - cos θ)/2),   θ ∈ [0,π],
#
# and extend φ(θ) = σ|x'(θ)| evenly to [0,2π). The density φ is smooth and even
# at a free tip. Nodes are the midpoints θ_j = (j-1/2)π/N, j=1..N, with weight
# h = π/N. The two-sided logarithmic singularity of the single layer on such a
# grid is handled by the Kress rule of the 2N-point periodic grid, folded onto
# the N unknowns.
#
# The outer boundary and the barriers are stored as consecutive components of one
# BoundaryPoints object, the component number of every point being kept in `w_dm`
# as for CompositeBIMSolver.
################################################################################

"""
    BarrierBIMSolver{T,CS,Sy,Ch} <: SweepBIMSolver

Boundary-integral eigensolver for billiards containing zero-width Dirichlet
barriers.

The outer boundary without the barrier faces is discretized by a
[`CombinedFieldIntegralEquationSolver`](@ref); every barrier is an open arc
carrying a single-layer density discretized on the midpoint grid
`θ_j = (j-1/2)π/N` of `x(θ) = γ((1 - cos θ)/2)`, `θ ∈ [0,π]`. The number of
barrier nodes is `max(barrier_min_pts, round(k L s/4))` for barrier length `L` and
scaling factor `s`, a closed-loop rule `k L s/(2π)` scaled by `π/2` because the
node spacing is coarsest at the centre of the arc.

## Attributes
* `outer_solver::CS`: CFIE solver of the outer boundary.
* `barrier_pts_scaling_factor::T`: Scaling factor of the barrier node count.
* `barrier_min_pts::Int`: Minimum number of nodes per barrier.
* `symmetry::Sy`: Discrete symmetry of the outer solver.
* `sym_characters::Ch`: Character tuple of `symmetry`.

## API
[`evaluate_points`](@ref), [`boundary_matrix_size`](@ref).
"""
struct BarrierBIMSolver{T<:Real,CS<:CombinedFieldIntegralEquationSolver,Sy<:Union{AbsSymmetry,Nothing},Ch<:Tuple} <: SweepBIMSolver
    outer_solver::CS
    barrier_pts_scaling_factor::T
    barrier_min_pts::Int
    symmetry::Sy
    sym_characters::Ch
end

"""
    BarrierBIMSolver(outer_solver::CombinedFieldIntegralEquationSolver; barrier_pts_scaling_factor=outer_solver.pts_scaling_factor[1], barrier_min_pts::Int=16)

Construct a barrier boundary-integral solver from the CFIE solver of the outer
boundary.

## Arguments
* `outer_solver`: [`CombinedFieldIntegralEquationSolver`](@ref) assigned to the outer boundary. Its symmetry, if any, must be the single reflection about the axis containing the barriers with character `±1`.

## Keyword Arguments
* `barrier_pts_scaling_factor`: Scaling factor of the barrier node count, by default that of `outer_solver`.
* `barrier_min_pts::Int = 16`: Minimum number of nodes per barrier.

## Returns
* `solver::BarrierBIMSolver`: Configured solver.

## Throws
`ArgumentError` if the symmetry of `outer_solver` is not a single reflection with character `±1`, if the scaling factor is not positive or if `barrier_min_pts < 2`.
"""
function BarrierBIMSolver(outer_solver::CombinedFieldIntegralEquationSolver{T}; barrier_pts_scaling_factor::Real=outer_solver.pts_scaling_factor[1], barrier_min_pts::Int=16) where {T<:Real}
    if outer_solver.symmetry !== nothing
        (outer_solver.symmetry isa Union{AxisReflection,CompositeReflection} && length(outer_solver.sym_characters) == 1 && outer_solver.sym_characters[1] in (1, -1)) || throw(ArgumentError("BarrierBIMSolver supports only a single reflection symmetry with character ±1, got $(typeof(outer_solver.symmetry)) with characters $(outer_solver.sym_characters)"))
    end
    barrier_pts_scaling_factor > 0 || throw(ArgumentError("barrier_pts_scaling_factor must be positive, got $barrier_pts_scaling_factor"))
    barrier_min_pts >= 2 || throw(ArgumentError("barrier_min_pts must be at least 2, got $barrier_min_pts"))
    return BarrierBIMSolver{T,typeof(outer_solver),typeof(outer_solver.symmetry),typeof(outer_solver.sym_characters)}(outer_solver, T(barrier_pts_scaling_factor), barrier_min_pts, outer_solver.symmetry, outer_solver.sym_characters)
end

_bim_numeric_type(::BarrierBIMSolver{T}) where {T} = T

# Barriers lie on the reflection axis: they carry density only in the symmetric sector, in the antisymmetric sector the field vanishes on the axis and the barrier block is empty.
_barrier_active(solver::BarrierBIMSolver) = solver.symmetry === nothing || solver.sym_characters[1] == 1

@inline _barrier_node_count(solver::BarrierBIMSolver{T}, L::Real, k::Real) where {T<:Real} = max(solver.barrier_min_pts, round(Int, T(k) * T(L) * solver.barrier_pts_scaling_factor / 4))

# Midpoint-grid discretization of one barrier arc as a nonperiodic component.
# With u=(1-cos θ)/2 the derivatives of x(θ)=γ(u(θ)) are
#     x'  = γ' sin θ/2,
#     x'' = γ'' sin²θ/4 + γ' cos θ/2.
function _barrier_component_points(solver::BarrierBIMSolver{T}, crv::AbsCurve, k::T) where {T<:Real}
    N = _barrier_node_count(solver, crv.length, k)
    h = T(pi) / T(N)
    θ = T[(j - T(1) / 2) * h for j in 1:N]
    u = T[(1 - cos(t)) / 2 for t in θ]
    xy = SVector{2,T}.(curve(crv, u))
    γu = SVector{2,T}.(tangent(crv, u))
    γuu = SVector{2,T}.(tangent_2(crv, u))
    tangent_1st = Vector{SVector{2,T}}(undef, N)
    tangent_2nd = Vector{SVector{2,T}}(undef, N)
    ds = Vector{T}(undef, N)
    @inbounds for j in 1:N
        sθ, cθ = sincos(θ[j])
        tangent_1st[j] = γu[j] * (sθ / 2)
        tangent_2nd[j] = γuu[j] * (sθ^2 / 4) + γu[j] * (cθ / 2)
        ds[j] = hypot(tangent_1st[j][1], tangent_1st[j][2]) * h
    end
    s = T.(arc_length(crv, u))
    xL = SVector{2,T}(curve(crv, zero(T)))
    xR = SVector{2,T}(curve(crv, one(T)))
    tL = SVector{2,T}(tangent(crv, zero(T)))
    tR = SVector{2,T}(tangent(crv, one(T)))
    return BoundaryPoints(xy, tangent_1st, tangent_2nd, θ, u, fill(h, N), ones(T, N), s, ds, 1, false, xL, xR, tL, tR)
end

# Global parameters σ ∈ [0,2π) of the barrier attachment points, and of their images under the symmetries of
# `billiard`, on the full-frame outer loop `outer`. Every attachment is a join of two curves of the loop, so σ is
# the start parameter of the curve beginning at the attachment point.
function _barrier_junction_parameters(::Type{T}, billiard::AbsBilliard, outer::Vector) where {T<:Real}
    attachments = barrier_attachments(billiard)
    σs = T[]
    isempty(attachments) && return σs
    _, cum, Ltot = component_lengths(outer)
    for a in attachments
        p = SVector{2,T}(a.point)
        for q in Iterators.flatten(((p,), (SVector{2,T}(BilliardGeometry.apply_symmetry(g, p)) for g in billiard.symmetries)))
            j = findfirst(c -> BilliardGeometry.is_overlaping(curve(c, zero(T)), q), outer)
            j === nothing && throw(ArgumentError("barrier attachment point $q is not a curve join of the outer boundary"))
            push!(σs, 2*T(pi)*T(cum[j])/T(Ltot))
        end
    end
    return σs
end

# Outer boundary discretization: with global corner grading the barrier junctions are graded like corners, so the
# outer node spacing near an attachment matches the spacing of the first barrier nodes.
_barrier_outer_points(outer_solver::CombinedFieldIntegralEquationSolver, grading, ::AbsBilliard, outer::Vector, k::T) where {T<:Real} = _cfie_evaluate_points(outer_solver, grading, outer, k)
function _barrier_outer_points(outer_solver::CombinedFieldIntegralEquationSolver, grading::GlobalCornerGrading, billiard::AbsBilliard, outer::Vector, k::T) where {T<:Real}
    return _cfie_evaluate_points(outer_solver, grading, outer, k; extra_grading_points=_barrier_junction_parameters(T, billiard, outer))
end

"""
    evaluate_points(solver::BarrierBIMSolver, billiard::Bi, k) where {Bi<:AbsBilliard}

Construct the discretization of the outer boundary and of the barriers of
`billiard`.

The outer boundary (a single closed loop in the full frame, reconstructed from
the fundamental frame if the billiard has symmetries) is sampled by the outer
CFIE solver, which with `GlobalCornerGrading` also grades at the barrier
attachment points; every barrier follows as one nonperiodic component with the
midpoint grid of [`BarrierBIMSolver`](@ref). Points of component `a` are
contiguous, the outer boundary being component `1`.

## Arguments
* `solver::BarrierBIMSolver`: Barrier solver.
* `billiard::Bi`: Billiard with at least one barrier.
* `k`: Wavenumber determining the resolution.

## Returns
* `pts::BoundaryPoints`: Merged discretization with component bookkeeping in `w_dm`.

## Throws
`ArgumentError` for a billiard without barriers or with more than one outer boundary loop.
"""
function evaluate_points(solver::BarrierBIMSolver, billiard::Bi, k) where {Bi<:AbsBilliard}
    T = _bim_numeric_type(solver); kT = T(k)
    barriers = barrier_curves(billiard)
    isempty(barriers) && throw(ArgumentError("BarrierBIMSolver requires a billiard with at least one barrier"))
    loops = outer_boundary_components(billiard).curves
    length(loops) == 1 || throw(ArgumentError("BarrierBIMSolver requires a single outer boundary loop, got $(length(loops))"))
    outer = first(BilliardGeometry._reconstruct_curves(loops[1], billiard.symmetries))
    outer_solver = solver.outer_solver
    nb = _barrier_active(solver) ? length(barriers) : 0
    comp_pts = Vector{BoundaryPoints{T}}(undef, 1 + nb)
    comp_pts[1] = _barrier_outer_points(outer_solver, outer_solver.grading, billiard, outer, kT)
    @inbounds for a in 1:nb
        comp_pts[a+1] = _barrier_component_points(solver, barriers[a], kT)
    end
    return _merge_composite_points(comp_pts)
end

# Symmetry orbit map of the merged discretization: the outer boundary is folded by the reflection, every barrier node is a fixed point and forms an orbit of its own with phase one.
function _barrier_symmetry_orbits(::Type{T}, solver::BarrierBIMSolver, pts::BoundaryPoints{T}) where {T<:Real}
    solver.symmetry === nothing && throw(ArgumentError("_barrier_symmetry_orbits requires a nontrivial symmetry"))
    nc = Int(maximum(pts.w_dm))
    offs = _composite_offsets(pts, nc)
    outer = _fold_boundary(T, solver.outer_solver.billiard, offs[2] - 1, solver.symmetry, solver.sym_characters)
    nc == 1 && return outer
    ng = orbit_size(outer)
    locals = SymmetryOrbitMap{T}[outer]
    for b in 2:nc
        Nb = offs[b+1] - offs[b]
        idx = collect(1:Nb)
        push!(locals, SymmetryOrbitMap{T}(idx, copy(idx), ones(Complex{T}, Nb), Nb, Nb, repeat(reshape(idx, 1, Nb), ng, 1), ones(Complex{T}, ng, Nb)))
    end
    return _combine_composite_orbits(T, locals)
end

# Dimension of the Fredholm matrix: one unknown per outer orbit and per barrier node.
function boundary_matrix_size(solver::BarrierBIMSolver, pts::BoundaryPoints{T}) where {T<:Real}
    solver.symmetry === nothing && return boundary_matrix_size(pts)
    return fundamental_size(_barrier_symmetry_orbits(T, solver, pts))
end

# Single-layer block of one barrier on the folded Kress rule of its 2N-point grid.
# With ln r² = lt(θ_i-θ_j) + lt(θ_i+θ_j) + ln(L²/16), lt(t) = ln(4 sin²(t/2)), for a straight
# arc of length L, the entries are
#
#     S_ij = Rf_ij m1_ij + h M_ij,   m1_ij = -J₀(k r_ij)/(2π),
#     M_ij = (i/2) H₀⁽¹⁾(k r_ij) - m1_ij (lt(θ_i-θ_j) + lt(θ_i+θ_j)),
#     M_ii = i/2 - γ/π - (ln(k²/4) + ln(L²/16))/(2π),
#
# where Rf_ij = R_{|i-j|} + R_{i+j-1} folds the even extension onto the N unknowns.
function _barrier_slp_block!(A::AbstractMatrix{Complex{T}}, pb::BoundaryPoints{T}, Rf::AbstractMatrix{T}, L::T, k::Union{T,Complex{T}}; multithreaded::Bool=true) where {T<:Real}
    N = length(pb)
    h = pb.ws[1]
    invtwopi = inv(2 * T(pi))
    m1d = -invtwopi
    Md = Complex{T}(0, one(T) / 2) - T(Base.MathConstants.eulergamma) / T(pi) - invtwopi * (log(k^2 / 4) + log(L^2 / 16))
    @inbounds for i in 1:N
        A[i, i] = -(Rf[i, i] * m1d + h * Md)
    end
    @use_threads multithreading=(multithreaded && N >= 32) for j in 2:N
        @inbounds for i in 1:j-1
            r = hypot(pb.xy[i][1] - pb.xy[j][1], pb.xy[i][2] - pb.xy[j][2])
            h0 = _bim_hankelh1(0, k * r)
            j0 = _bim_besselj(0, k * r, h0)
            m1 = -invtwopi * j0
            lsum = log(4 * sin((pb.ts[i] - pb.ts[j]) / 2)^2) + log(4 * sin((pb.ts[i] + pb.ts[j]) / 2)^2)
            s = Rf[i, j] * m1 + h * (Complex{T}(0, one(T) / 2) * h0 - m1 * lsum)
            A[i, j] = -s
            A[j, i] = -s
        end
    end
    return A
end

# Smooth single-layer entry of a barrier source node j on a target point, weight h Green's function.
@inline function _barrier_cross_single_entry(pb::BoundaryPoints{T}, xi::T, yi::T, k::Union{T,Complex{T}}, j::Int) where {T<:Real}
    xj, yj = pb.xy[j]
    r = hypot(xi - xj, yi - yj)
    return pb.ws[j] * Complex{T}(0, one(T) / 2) * _bim_hankelh1(0, k * r)
end

# Fredholm matrix
#
#     A = [ I - K_∂Ω∂Ω   -S_∂ΩΓ_b ; -K_Γ_a∂Ω   -S_Γ_aΓ_b ],
#
# diagonal blocks with the Kress rules, all off-diagonal blocks smooth.
function _barrier_fredholm_full!(A::AbstractMatrix{Complex{T}}, solver::BarrierBIMSolver, comp_pts::Vector{BoundaryPoints{T}}, G_outer::BoundaryGeomCache{T}, R_outer::Matrix{T}, Rfs::Vector{Matrix{T}}, Ls::Vector{T}, offs::Vector{Int}, k::Union{T,Complex{T}}; multithreaded::Bool=true) where {T<:Real}
    nc = length(comp_pts)
    No = length(comp_pts[1])
    _cfie_fredholm_full!(view(A, 1:No, 1:No), comp_pts[1], R_outer, G_outer, k; multithreaded)
    @inbounds for b in 2:nc
        rb = offs[b]:offs[b+1]-1
        _barrier_slp_block!(view(A, rb, rb), comp_pts[b], Rfs[b-1], Ls[b-1], k; multithreaded)
    end
    cs = solver.outer_solver
    @inbounds for a in 1:nc
        pa = comp_pts[a]
        offa = offs[a]
        Na = length(pa)
        for b in 1:nc
            b == a && continue
            pb = comp_pts[b]
            offb = offs[b]
            Nb = length(pb)
            @use_threads multithreading=(multithreaded && Na >= 16) for i in 1:Na
                gi = offa + i - 1
                xi, yi = pa.xy[i]
                if b == 1
                    for j in 1:Nb
                        A[gi, offb+j-1] = -_composite_cross_kernel_entry(cs, pb, xi, yi, k, j)
                    end
                else
                    for j in 1:Nb
                        A[gi, offb+j-1] = -_barrier_cross_single_entry(pb, xi, yi, k, j)
                    end
                end
            end
        end
    end
    return A
end

# Symmetry-reduced Fredholm matrix. Outer targets are the fundamental nodes and outer sources are folded over their
# orbits (`_cfie_fredholm_reduced!`). Barrier nodes lie on the reflection axis, so they are fixed points: a barrier
# source enters once, and the kernel of an outer orbit onto a barrier target is the sum over the orbit images with the
# character phases, which doubles the kernel in the symmetric sector.
function _barrier_fredholm_reduced!(A::AbstractMatrix{Complex{T}}, solver::BarrierBIMSolver, comp_pts::Vector{BoundaryPoints{T}}, G_outer::BoundaryGeomCache{T}, R_outer::Matrix{T}, Rfs::Vector{Matrix{T}}, Ls::Vector{T}, offs::Vector{Int}, orbits::SymmetryOrbitMap{T}, k::Union{T,Complex{T}}; multithreaded::Bool=true) where {T<:Real}
    nc = length(comp_pts)
    mo = fundamental_size(orbits)
    roffs = Vector{Int}(undef, nc + 1)
    roffs[1] = 1
    roffs[2] = mo + 1
    @inbounds for b in 2:nc
        roffs[b+1] = roffs[b] + length(comp_pts[b])
    end
    fill!(A, zero(Complex{T}))
    _cfie_fredholm_reduced!(view(A, 1:mo, 1:mo), comp_pts[1], R_outer, G_outer, orbits, k; multithreaded)
    @inbounds for b in 2:nc
        rb = roffs[b]:roffs[b+1]-1
        _barrier_slp_block!(view(A, rb, rb), comp_pts[b], Rfs[b-1], Ls[b-1], k; multithreaded)
    end
    cs = solver.outer_solver
    po = comp_pts[1]
    fund = orbits.fundamental_indices
    phase = orbits.phase
    images = [Int[] for _ in 1:mo]
    @inbounds for j in eachindex(orbits.orbit_of)
        push!(images[orbits.orbit_of[j]], j)
    end
    @inbounds for b in 2:nc
        pb = comp_pts[b]
        Nb = length(pb)
        @use_threads multithreading=(multithreaded && mo >= 16) for a in 1:mo
            xi, yi = po.xy[fund[a]]
            for j in 1:Nb
                A[a, roffs[b]+j-1] = -_barrier_cross_single_entry(pb, xi, yi, k, j)
            end
        end
    end
    @inbounds for a in 2:nc
        pa = comp_pts[a]
        Na = length(pa)
        @use_threads multithreading=(multithreaded && Na >= 16) for i in 1:Na
            gi = roffs[a] + i - 1
            xi, yi = pa.xy[i]
            for bcol in 1:mo
                acc = zero(Complex{T})
                for j in images[bcol]
                    acc += phase[j] * _composite_cross_kernel_entry(cs, po, xi, yi, k, j)
                end
                A[gi, bcol] = -acc
            end
            for b in 2:nc
                b == a && continue
                pb = comp_pts[b]
                for j in 1:length(pb)
                    A[gi, roffs[b]+j-1] = -_barrier_cross_single_entry(pb, xi, yi, k, j)
                end
            end
        end
    end
    return A
end

# Chebyshev scaling of one barrier block with N midpoint nodes. On a straight arc the single layer with kernel
# (i/2)H₀⁽¹⁾(kr), whose logarithmic part is -ln(r)/π, maps the Chebyshev mode cos(nθ) on the cosine grid to
# ≈ cos(nθ)/n for n ≳ kL/2, independently of L. With C the orthonormal DCT-II of the nodes,
#
#     Q = Cᵀ diag(w) C,   w_n = sqrt(max(n, 1)),
#
# is real, symmetric and positive definite, and Q S_ΓΓ Q ≈ I on those modes.
function _barrier_scaling_matrix(::Type{T}, N::Int) where {T<:Real}
    C = Matrix{T}(undef, N, N)
    @inbounds for j in 1:N, n in 0:N-1
        C[n+1, j] = (n == 0 ? sqrt(inv(T(N))) : sqrt(T(2) / N)) * cos(n * (j - T(1) / 2) * T(pi) / N)
    end
    Q = transpose(C) * (sqrt.(T.(max.(0:N-1, 1))) .* C)
    return (Q .+ transpose(Q)) ./ 2
end

# Scaling matrices of all barrier blocks of the merged discretization `pts`, in component order.
function _barrier_scaling_matrices(::Type{T}, pts::BoundaryPoints{T}) where {T<:Real}
    nc = Int(maximum(pts.w_dm))
    offs = _composite_offsets(pts, nc)
    return Matrix{T}[_barrier_scaling_matrix(T, offs[b+1] - offs[b]) for b in 2:nc]
end

# In-place congruence A ← P A P, P = blockdiag(I, Q_Γ₁, …). The barrier unknowns are the trailing rows and columns
# in component order for both the full and the symmetry-reduced layout.
function _barrier_precondition!(A::AbstractMatrix, Qs::Vector{Matrix{T}}) where {T<:Real}
    o = size(A, 1) - sum(Q -> size(Q, 1), Qs; init=0)
    for Q in Qs
        rb = o+1:o+size(Q, 1)
        A[:, rb] = view(A, :, rb) * Q
        A[rb, :] = Q * view(A, rb, :)
        o += size(Q, 1)
    end
    return A
end

# Physical vectors x = P x̃ from right or left null vectors x̃ (columns of a vector or matrix) of P A P.
function _barrier_unprecondition(x::AbstractVecOrMat, Qs::Vector{Matrix{T}}) where {T<:Real}
    y = copy(x)
    o = size(x, 1) - sum(Q -> size(Q, 1), Qs; init=0)
    for Q in Qs
        rb = o+1:o+size(Q, 1)
        view(y, rb, :) .= Q * view(x, rb, :)
        o += size(Q, 1)
    end
    return y
end

_precondition_fredholm!(::BarrierBIMSolver, A::AbstractMatrix, cache) = _barrier_precondition!(A, cache.Qs)
_unprecondition_density(::BarrierBIMSolver, x::AbstractVecOrMat, pts::BoundaryPoints{T}) where {T<:Real} = _barrier_unprecondition(x, _barrier_scaling_matrices(T, pts))

"""
    _bim_geometry(solver::BarrierBIMSolver{T}, pts::BoundaryPoints{T}) where {T<:Real}

Wavenumber-independent data of the barrier Fredholm assembly: component offsets and slices, the
geometry cache and Kress matrix of the outer boundary, the folded Kress matrices `Rfs` of the
barrier grids, the barrier lengths `Ls` and the Chebyshev scaling matrices `Qs` of the barrier blocks;
`orbits` is the symmetry orbit map of the outer boundary, `nothing` without symmetry.
"""
function _bim_geometry(solver::BarrierBIMSolver{T}, pts::BoundaryPoints{T}) where {T<:Real}
    nc = Int(maximum(pts.w_dm))
    offs = _composite_offsets(pts, nc)
    comp_pts = [_composite_component_slice(pts, offs[a]:offs[a+1]-1, a) for a in 1:nc]
    @timeit_debug "boundary_geom_cache" begin
        G_outer = boundary_geom_cache(comp_pts[1], _is_nontrivial_dlp_grading(comp_pts[1]))
        N1 = length(comp_pts[1])
        R_outer = zeros(T, N1, N1)
        kress_R!(R_outer)
    end
    Rfs = Vector{Matrix{T}}(undef, nc - 1)
    Ls = Vector{T}(undef, nc - 1)
    @inbounds for b in 2:nc
        pb = comp_pts[b]
        N = length(pb)
        R2N = zeros(T, 2N, 2N)
        kress_R!(R2N)
        Rfs[b-1] = R2N[1:N, 1:N] .+ R2N[1:N, 2N:-1:N+1]
        Ls[b-1] = hypot(pb.xy[N][1] - pb.xy[1][1], pb.xy[N][2] - pb.xy[1][2]) / cos(pb.ts[1])
    end
    Qs = _barrier_scaling_matrices(T, pts)
    orbits = solver.symmetry === nothing ? nothing : _fold_boundary(T, solver.outer_solver.billiard, length(comp_pts[1]), solver.symmetry, solver.sym_characters)
    return (; offs, comp_pts, G_outer, R_outer, Rfs, Ls, Qs, orbits)
end

"""
    construct_matrices(solver::BarrierBIMSolver{T}, pts::BoundaryPoints{T}, k; multithreaded::Bool=true) where {T<:Real}

Assemble the preconditioned Fredholm matrix of the outer boundary and the barriers at wavenumber `k`.

With the field `ψ = (D + ikS)μ + S_Γσ`, the conditions `ψ = 0` on `∂Ω` and on the barriers give

    A(k) = [ I - K_∂Ω∂Ω   -S_∂ΩΓ ; -K_Γ∂Ω   -S_ΓΓ ],   K = D + ikS,

where `φ = σ|x'(θ)|` is the unknown on the barrier nodes. The outer block uses the CFIE Kress scheme,
`S_ΓΓ` the folded Kress rule of the barrier grid, which assumes straight barriers; the remaining
blocks are smooth and use ordinary quadrature.

The returned matrix is `Ã(k) = P A(k) P`, `P = blockdiag(I, Q_Γ₁, …)`, with the Chebyshev scaling
`Q_Γ = Cᵀ diag(w) C`, `C` the orthonormal DCT-II of the barrier nodes and `w_n = sqrt(max(n, 1))`.
On a straight barrier `S_ΓΓ` maps the Chebyshev mode `n ≳ kL/2` to about `1/n` times itself, so `A(k)`
has a cluster of small singular values of order `1/N_Γ`; the barrier block of `Ã(k)` is `≈ -I` on these
modes. `P` is real, symmetric, invertible and independent of `k`, so `Ã(k)` is singular exactly where
`A(k)` is, and null vectors map back by `x = P x̃`.

## Arguments
* `solver::BarrierBIMSolver{T}`: Barrier solver.
* `pts::BoundaryPoints{T}`: Discretization from [`evaluate_points`](@ref).
* `k`: Real or complex wavenumber.

## Keyword Arguments
* `multithreaded::Bool = true`: Enable multithreaded assembly.

## Returns
* `A::Matrix{Complex{T}}`: Preconditioned Fredholm matrix `Ã(k)` of size `boundary_matrix_size(solver, pts)`.
"""
function construct_matrices(solver::BarrierBIMSolver{T}, pts::BoundaryPoints{T}, k; multithreaded::Bool=true) where {T<:Real}
    return construct_matrices(solver, pts, k, _bim_geometry(solver, pts); multithreaded)
end

"""
    construct_matrices(solver::BarrierBIMSolver{T}, pts::BoundaryPoints{T}, k, geom; multithreaded::Bool=true) where {T<:Real}

Assemble the preconditioned barrier Fredholm matrix with the precomputed geometry `geom = _bim_geometry(solver, pts)`.
"""
function construct_matrices(solver::BarrierBIMSolver{T}, pts::BoundaryPoints{T}, k, geom::NamedTuple; multithreaded::Bool=true) where {T<:Real}
    @timeit_debug "construct_matrices" begin
        kT = _bim_widen_k(T, k)
        N = length(pts)
        (; offs, comp_pts, G_outer, R_outer, Rfs, Ls, orbits) = geom
        M = orbits === nothing ? N : fundamental_size(orbits) + N - length(comp_pts[1])
        A = Matrix{Complex{T}}(undef, M, M)
        @timeit_debug "fredholm_assembly" begin
            if orbits === nothing
                _barrier_fredholm_full!(A, solver, comp_pts, G_outer, R_outer, Rfs, Ls, offs, kT; multithreaded)
            else
                _barrier_fredholm_reduced!(A, solver, comp_pts, G_outer, R_outer, Rfs, Ls, offs, orbits, kT; multithreaded)
            end
        end
        @timeit_debug "barrier_precondition" _barrier_precondition!(A, geom.Qs)
        @debug "Barrier BIM matrix construction" maxlog=1 N nbarriers=length(Ls) A=_matinfo(A)
        return A
    end
end

"""
    solve(solver::BarrierBIMSolver{T}, pts::BoundaryPoints{T}, k; multithreaded::Bool=true, use_krylov::Bool=false, method::Symbol=use_krylov ? :krylov : :svd) where {T<:Real}

Compute the barrier BIM tension `t(k) = σmin(Ã(k))` of the preconditioned matrix of
[`construct_matrices`](@ref).

`method = :svd` uses a dense SVD. `method = :lu` factorizes `Ã(k)` once and returns `‖Ã x‖` with `x` from inverse
iteration on `(ÃᴴÃ)⁻¹`, an upper bound of `σmin` that is sharp near levels and much cheaper than the SVD.
`method = :krylov` uses KrylovKit.

## Arguments
* `solver::BarrierBIMSolver{T}`: Barrier solver.
* `pts::BoundaryPoints{T}`: Discretization from [`evaluate_points`](@ref).
* `k`: Wavenumber.

## Keyword Arguments
* `multithreaded::Bool = true`: Enable multithreaded assembly.
* `use_krylov::Bool = false`: Shorthand for `method = :krylov`.
* `method::Symbol`: `:svd` (default), `:lu` or `:krylov`.

## Returns
* `t::Real`: Smallest singular value of `Ã(k)`, or its LU estimate.
"""
function solve(solver::BarrierBIMSolver{T}, pts::BoundaryPoints{T}, k; multithreaded::Bool=true, use_krylov::Bool=false, method::Symbol=use_krylov ? :krylov : :svd) where {T<:Real}
    A = construct_matrices(solver, pts, k; multithreaded)
    if method === :svd
        @blas_multi_then_1 MAX_BLAS_THREADS s = svdvals(A)
        return s[end]
    elseif method === :lu
        return first(_barrier_null_vectors(A))
    elseif method === :krylov
        @blas_1 vals, _, _, _ = KrylovKit.svdsolve(A, 1, :SR)
        return vals[1]
    end
    throw(ArgumentError("method must be :svd, :lu or :krylov, got :$method"))
end

"""
    k_sweep(solver::BarrierBIMSolver, billiard::AbsBilliard, ks; multithreaded::Bool=true, show_progress::Bool=false, method::Symbol=:lu)

Barrier BIM tension at every wavenumber in `ks` on one discretization sized for `maximum(ks)`, by default with the
LU estimate of [`solve`](@ref) (`method = :lu`).

## Arguments
* `solver::BarrierBIMSolver`: Barrier solver.
* `billiard::AbsBilliard`: Barrier billiard.
* `ks::AbstractVector`: Wavenumbers.

## Keyword Arguments
* `multithreaded::Bool = true`: Enable multithreaded assembly.
* `show_progress::Bool = false`: Display a progress bar.
* `method::Symbol = :lu`: Tension method passed to [`solve`](@ref).

## Returns
* `res::AbstractVector`: Tensions at `ks`.
"""
function k_sweep(solver::BarrierBIMSolver, billiard::Bi, ks; multithreaded::Bool=true, show_progress::Bool=false, method::Symbol=:lu) where {Bi<:AbsBilliard}
    pts = evaluate_points(solver, billiard, maximum(ks))
    res = similar(ks)
    @maybe_showprogress show_progress for (i, k) in enumerate(ks)
        res[i] = solve(solver, pts, k; multithreaded, method)
    end
    return res
end

"""
    solve_vect(solver::BarrierBIMSolver{T}, pts::BoundaryPoints{T}, k; multithreaded::Bool=true) where {T<:Real}

Compute the barrier BIM tension `σmin(Ã(k))` and the physical density `x = P x̃`, the stacked outer
density `μ` and barrier density `φ`, from the right singular vector `x̃` of the preconditioned matrix `Ã(k)`.

## Arguments
* `solver::BarrierBIMSolver{T}`: Barrier solver.
* `pts::BoundaryPoints{T}`: Discretization from [`evaluate_points`](@ref).
* `k`: Wavenumber.

## Keyword Arguments
* `multithreaded::Bool = true`: Enable multithreaded assembly.

## Returns
* `t::Real`: Smallest singular value of `Ã(k)`.
* `x::Vector{Complex{T}}`: Physical density `P x̃`.
"""
function solve_vect(solver::BarrierBIMSolver{T}, pts::BoundaryPoints{T}, k; multithreaded::Bool=true) where {T<:Real}
    geom = _bim_geometry(solver, pts)
    A = construct_matrices(solver, pts, k, geom; multithreaded)
    @blas_multi_then_1 MAX_BLAS_THREADS F = svd(A)
    return F.S[end], _barrier_unprecondition(Vector{Complex{T}}(F.V[:, end]), geom.Qs)
end

"""
    _rellich(solver::BarrierBIMSolver, pts::BoundaryPoints{T}, u::AbstractVector, k::T) where {T<:Real}

Rellich norm `∫|ψ|² dA` of the unnormalized state with outer normal derivative `u[1:N₁]` and barrier
entries `u[N₁+1:end]` equal to the sum `∂ₙψ⁻ − ∂ₙψ⁺` of the outward normal derivatives of the two faces.

The identity `∫|ψ|² = (2k²)⁻¹ ∮ (x·n)|∂ₙψ|² ds` over the boundary of the slit region gives the outer
integral plus, per barrier node, `2 (x·n) Re(u_Γ m̄) ds` with `m` the average of `∂ₙψ` over the two faces.
For a straight barrier the barrier layer has no principal-value normal derivative on the barrier, so
`m = (k/4) Σ_outer −Y₁(kr) (n·(x−y))/r u ds` from the outer part of the single-layer representation alone.

Near a barrier end at distance `ρ` the field is `ψ ≈ a ρ^{1/2} cos(θ/2)`, `|u_Γ| = |a| ρ^{-1/2}`, and the
small circle around the end adds `(π/2)|a|² (x_t·e)` with `e` the unit vector from the end into the barrier;
`|a|² = |u_Γ|² ρ` is read from the end node. At an attached end `u_Γ ∼ ρ` and the term vanishes.
Only straight barriers and real `k` are supported.
"""
function _rellich(::BarrierBIMSolver, pts::BoundaryPoints{T}, u::AbstractVector{N}, k::T) where {N<:Number,T<:Real}
    nc = Int(maximum(pts.w_dm)); offs = _composite_offsets(pts, nc)
    No = offs[2] - 1
    acc = zero(T)
    @inbounds for i in 1:No
        n = pts.normal[i]; xy = pts.xy[i]
        acc += (n[1] * xy[1] + n[2] * xy[2]) * pts.ds[i] * abs2(u[i])
    end
    @inbounds for i in No+1:length(pts)
        n = pts.normal[i]; xi = pts.xy[i]
        m = zero(promote_type(N, Complex{T}))
        for j in 1:No
            dx = xi[1] - pts.xy[j][1]; dy = xi[2] - pts.xy[j][2]
            r = hypot(dx, dy)
            m -= Bessels.bessely1(k * r) * (n[1] * dx + n[2] * dy) / r * pts.ds[j] * u[j]
        end
        m *= k / 4
        acc += 2 * (n[1] * xi[1] + n[2] * xi[2]) * real(u[i] * conj(m)) * pts.ds[i]
    end
    @inbounds for b in 2:nc
        i1 = offs[b]; iN = offs[b+1] - 1
        c1 = cos(pts.ts[i1])
        D = (pts.xy[iN] - pts.xy[i1]) / c1
        e = D / norm(D)
        P0 = pts.xy[i1] - D * ((1 - c1) / 2)
        P1 = P0 + D
        acc += (T(pi) / 2) * (abs2(u[i1]) * norm(pts.xy[i1] - P0) * dot(P0, e) - abs2(u[iN]) * norm(pts.xy[iN] - P1) * dot(P1, e))
    end
    return acc / (2 * k^2)
end

"""
    _bim_normal_derivative(solver::BarrierBIMSolver, pts::BoundaryPoints{T}, lvec::AbstractVector, billiard::Bi) where {T<:Real,Bi<:AbsBilliard}

Unnormalized `u` on the complete discretization from the left singular vector `lvec` of the preconditioned (full or
reduced) barrier matrix `Ã = P A P`; the left null vector of `A` is `P lvec`.

A reduced outer row represents `g` full rows (`g` the orbit size) while a barrier row, whose nodes are fixed points of the
reflection, represents one. The reduced left vector therefore equals the full one weighted by `g` on the outer nodes and by one
on the barrier nodes, and the barrier entries are multiplied by `g` relative to the outer entries before the orbit expansion.
"""
function _bim_normal_derivative(solver::BarrierBIMSolver, pts::BoundaryPoints{T}, lvec::AbstractVector, billiard::Bi) where {T<:Real,Bi<:AbsBilliard}
    lvec = _unprecondition_density(solver, lvec, pts)
    solver.symmetry === nothing && return lvec ./ pts.ds
    orbits = _barrier_symmetry_orbits(T, solver, pts)
    fund = orbits.fundamental_indices
    mo = fundamental_size(orbits) - (length(pts) - (_composite_offsets(pts, Int(maximum(pts.w_dm)))[2] - 1))
    w = ones(T, length(fund))
    w[mo+1:end] .= orbit_size(orbits)
    return symmetrize_layer_density(solver, w .* lvec ./ pts.ds[fund], pts, billiard)
end

"""
    solve_state(solver::BarrierBIMSolver{T}, pts::BoundaryPoints{T}, k, billiard::Bi; multithreaded::Bool=true) where {T<:Real,Bi<:AbsBilliard}

Solve the barrier eigenproblem at `k` and recover the density and the Rellich-normalized
boundary data.

With `x̃`, `ỹ` the right and left null vectors of the preconditioned matrix `Ã(k) = P A(k) P`, `P x̃` is the
stacked density `[μ; φ]` and `l = P ỹ` the left null vector of `A(k)`, which gives `u = l ./ ds` on every node: `∂ₙψ` on the outer nodes and the sum of the outward normal
derivatives of the two faces on the barrier nodes, the density of the barrier single layer in the
representation `ψ = ¼ Σ Y₀(kr) u ds`.

## Arguments
* `solver::BarrierBIMSolver{T}`: Barrier solver.
* `pts::BoundaryPoints{T}`: Discretization from [`evaluate_points`](@ref).
* `k`: Wavenumber.
* `billiard::Bi`: Billiard of the state.

## Keyword Arguments
* `multithreaded::Bool = true`: Enable multithreaded assembly.

## Returns
* `ten::T`: Inverse-iteration estimate of the smallest singular value of `Ã(k)`.
* `vec::Vector{Complex{T}}`: Stacked density `[μ; φ]` on all nodes.
* `u::Vector`: Normalized boundary data on all nodes, `∫|ψ|² = 1` through [`_rellich`](@ref).
* `bnd_norm::T`: Rellich norm of the unnormalized `u`.
"""
function solve_state(solver::BarrierBIMSolver{T}, pts::BoundaryPoints{T}, k, billiard::Bi; multithreaded::Bool=true) where {T<:Real,Bi<:AbsBilliard}
    kT = T(k)
    geom = _bim_geometry(solver, pts)
    A = construct_matrices(solver, pts, kT, geom; multithreaded)
    ten, vec, lvec = _barrier_null_vectors(A)
    vec = symmetrize_layer_density(solver, _barrier_unprecondition(vec, geom.Qs), pts, billiard)
    u = _bim_normal_derivative(solver, pts, lvec, billiard)
    bnd_norm = _rellich(solver, pts, u, kT)
    u ./= sqrt(bnd_norm)
    return ten, vec, u, bnd_norm
end

# Smallest right and left singular vectors of `A` by inverse iteration on `(AᴴA)⁻¹` and `(AAᴴ)⁻¹` with one LU
# factorization, and the tension `‖A x‖ ≥ σmin`. Falls back to a dense SVD for an exactly singular factorization.
function _barrier_null_vectors(A::Matrix{Complex{T}}; steps::Int=3) where {T<:Real}
    N = size(A, 1)
    @blas_multi_then_1 MAX_BLAS_THREADS F = lu(A; check=false)
    if F.info == 0
        rng = MersenneTwister(0)
        x = randn(rng, Complex{T}, N)
        y = randn(rng, Complex{T}, N)
        Fh = adjoint(F)
        for _ in 1:steps
            x = F \ (Fh \ x)
            x ./= norm(x)
            y = Fh \ (F \ y)
            y ./= norm(y)
        end
        if all(isfinite, x) && all(isfinite, y)
            return norm(A * x), x, y
        end
    end
    @blas_multi_then_1 MAX_BLAS_THREADS S = svd(A)
    return S.S[end], Vector{Complex{T}}(S.V[:, end]), Vector{Complex{T}}(S.U[:, end])
end

