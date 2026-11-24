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
* `outer_solver`: [`CombinedFieldIntegralEquationSolver`](@ref) assigned to the outer boundary; it must not use a symmetry reduction.

## Keyword Arguments
* `barrier_pts_scaling_factor`: Scaling factor of the barrier node count, by default that of `outer_solver`.
* `barrier_min_pts::Int = 16`: Minimum number of nodes per barrier.

## Returns
* `solver::BarrierBIMSolver`: Configured solver.

## Throws
`ArgumentError` if `outer_solver` has a symmetry reduction, if the scaling factor is not positive or if `barrier_min_pts < 2`.
"""
function BarrierBIMSolver(outer_solver::CombinedFieldIntegralEquationSolver{T}; barrier_pts_scaling_factor::Real=outer_solver.pts_scaling_factor[1], barrier_min_pts::Int=16) where {T<:Real}
    outer_solver.symmetry === nothing || throw(ArgumentError("BarrierBIMSolver does not support symmetry-reduced outer solvers"))
    barrier_pts_scaling_factor > 0 || throw(ArgumentError("barrier_pts_scaling_factor must be positive, got $barrier_pts_scaling_factor"))
    barrier_min_pts >= 2 || throw(ArgumentError("barrier_min_pts must be at least 2, got $barrier_min_pts"))
    return BarrierBIMSolver{T,typeof(outer_solver),typeof(outer_solver.symmetry),typeof(outer_solver.sym_characters)}(outer_solver, T(barrier_pts_scaling_factor), barrier_min_pts, outer_solver.symmetry, outer_solver.sym_characters)
end

_bim_numeric_type(::BarrierBIMSolver{T}) where {T} = T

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

"""
    evaluate_points(solver::BarrierBIMSolver, billiard::Bi, k) where {Bi<:AbsBilliard}

Construct the discretization of the outer boundary and of the barriers of
`billiard`.

The outer boundary (a single closed loop in the full frame, reconstructed from
the fundamental frame if the billiard has symmetries) is sampled by the outer
CFIE solver; every barrier follows as one nonperiodic component with the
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
    comp_pts = Vector{BoundaryPoints{T}}(undef, 1 + length(barriers))
    comp_pts[1] = _cfie_evaluate_points(outer_solver, outer_solver.grading, outer, kT)
    @inbounds for (a, crv) in enumerate(barriers)
        comp_pts[a+1] = _barrier_component_points(solver, crv, kT)
    end
    return _merge_composite_points(comp_pts)
end

# Dimension of the Fredholm matrix: one unknown per outer node and per barrier node.
boundary_matrix_size(::BarrierBIMSolver, pts::BoundaryPoints) = boundary_matrix_size(pts)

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

"""
    _bim_geometry(solver::BarrierBIMSolver{T}, pts::BoundaryPoints{T}) where {T<:Real}

Wavenumber-independent data of the barrier Fredholm assembly: component offsets and slices, the
geometry cache and Kress matrix of the outer boundary, the folded Kress matrices `Rfs` of the
barrier grids and the barrier lengths `Ls`.
"""
function _bim_geometry(::BarrierBIMSolver{T}, pts::BoundaryPoints{T}) where {T<:Real}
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
    return (; offs, comp_pts, G_outer, R_outer, Rfs, Ls)
end

"""
    construct_matrices(solver::BarrierBIMSolver{T}, pts::BoundaryPoints{T}, k; multithreaded::Bool=true) where {T<:Real}

Assemble the Fredholm matrix of the outer boundary and the barriers at wavenumber `k`.

With the field `ψ = (D + ikS)μ + S_Γσ`, the conditions `ψ = 0` on `∂Ω` and on the barriers give

    A(k) = [ I - K_∂Ω∂Ω   -S_∂ΩΓ ; -K_Γ∂Ω   -S_ΓΓ ],   K = D + ikS,

where `φ = σ|x'(θ)|` is the unknown on the barrier nodes. The outer block uses the CFIE Kress scheme,
`S_ΓΓ` the folded Kress rule of the barrier grid, which assumes straight barriers; the remaining
blocks are smooth and use ordinary quadrature. Eigenvalues are the wavenumbers at which `A(k)` is singular.

## Arguments
* `solver::BarrierBIMSolver{T}`: Barrier solver.
* `pts::BoundaryPoints{T}`: Discretization from [`evaluate_points`](@ref).
* `k`: Real or complex wavenumber.

## Keyword Arguments
* `multithreaded::Bool = true`: Enable multithreaded assembly.

## Returns
* `A::Matrix{Complex{T}}`: Fredholm matrix of size `boundary_matrix_size(solver, pts)`.
"""
function construct_matrices(solver::BarrierBIMSolver{T}, pts::BoundaryPoints{T}, k; multithreaded::Bool=true) where {T<:Real}
    return construct_matrices(solver, pts, k, _bim_geometry(solver, pts); multithreaded)
end

"""
    construct_matrices(solver::BarrierBIMSolver{T}, pts::BoundaryPoints{T}, k, geom; multithreaded::Bool=true) where {T<:Real}

Assemble the barrier Fredholm matrix with the precomputed geometry `geom = _bim_geometry(solver, pts)`.
"""
function construct_matrices(solver::BarrierBIMSolver{T}, pts::BoundaryPoints{T}, k, geom::NamedTuple; multithreaded::Bool=true) where {T<:Real}
    @timeit_debug "construct_matrices" begin
        kT = _bim_widen_k(T, k)
        N = length(pts)
        (; offs, comp_pts, G_outer, R_outer, Rfs, Ls) = geom
        A = Matrix{Complex{T}}(undef, N, N)
        @timeit_debug "fredholm_assembly" begin
            _barrier_fredholm_full!(A, solver, comp_pts, G_outer, R_outer, Rfs, Ls, offs, kT; multithreaded)
        end
        @debug "Barrier BIM matrix construction" maxlog=1 N nbarriers=length(Ls) A=_matinfo(A)
        return A
    end
end

"""
    solve(solver::BarrierBIMSolver{T}, pts::BoundaryPoints{T}, k; multithreaded::Bool=true, use_krylov::Bool=true) where {T<:Real}

Compute the barrier BIM tension `t(k) = σmin(A(k))`, iteratively with KrylovKit if `use_krylov`,
otherwise with a dense SVD.

## Arguments
* `solver::BarrierBIMSolver{T}`: Barrier solver.
* `pts::BoundaryPoints{T}`: Discretization from [`evaluate_points`](@ref).
* `k`: Wavenumber.

## Keyword Arguments
* `multithreaded::Bool = true`: Enable multithreaded assembly.
* `use_krylov::Bool = true`: Use KrylovKit for the smallest singular value.

## Returns
* `t::Real`: Smallest singular value of `A(k)`.
"""
function solve(solver::BarrierBIMSolver{T}, pts::BoundaryPoints{T}, k; multithreaded::Bool=true, use_krylov::Bool=true) where {T<:Real}
    A = construct_matrices(solver, pts, k; multithreaded)
    if use_krylov
        @blas_1 vals, _, _, _ = KrylovKit.svdsolve(A, 1, :SR)
        return vals[1]
    else
        @blas_multi_then_1 MAX_BLAS_THREADS s = svdvals(A)
        return s[end]
    end
end

"""
    solve_vect(solver::BarrierBIMSolver{T}, pts::BoundaryPoints{T}, k; multithreaded::Bool=true) where {T<:Real}

Compute the barrier BIM tension and the right singular vector `x` of `A(k)`, the stacked outer
density `μ` and barrier density `φ`.

## Arguments
* `solver::BarrierBIMSolver{T}`: Barrier solver.
* `pts::BoundaryPoints{T}`: Discretization from [`evaluate_points`](@ref).
* `k`: Wavenumber.

## Keyword Arguments
* `multithreaded::Bool = true`: Enable multithreaded assembly.

## Returns
* `t::Real`: Smallest singular value of `A(k)`.
* `x::Vector{Complex{T}}`: Corresponding right singular vector.
"""
function solve_vect(solver::BarrierBIMSolver{T}, pts::BoundaryPoints{T}, k; multithreaded::Bool=true) where {T<:Real}
    A = construct_matrices(solver, pts, k; multithreaded)
    @blas_1 vals, _, rvecs, _ = KrylovKit.svdsolve(A, 1, :SR)
    return vals[1], Vector{Complex{T}}(rvecs[1])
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
    solve_state(solver::BarrierBIMSolver{T}, pts::BoundaryPoints{T}, k, billiard::Bi; multithreaded::Bool=true) where {T<:Real,Bi<:AbsBilliard}

Solve the barrier eigenproblem at `k` and recover the density and the Rellich-normalized
boundary data.

The right singular vector of `A(k)` is the stacked density `[μ; φ]`. The left singular vector `l`
gives `u = l ./ ds` on every node: `∂ₙψ` on the outer nodes and the sum of the outward normal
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
* `ten::T`: Smallest singular value of `A(k)`.
* `vec::Vector{Complex{T}}`: Stacked density `[μ; φ]` on all nodes.
* `u::Vector`: Normalized boundary data on all nodes, `∫|ψ|² = 1` through [`_rellich`](@ref).
* `bnd_norm::T`: Rellich norm of the unnormalized `u`.
"""
function solve_state(solver::BarrierBIMSolver{T}, pts::BoundaryPoints{T}, k, billiard::Bi; multithreaded::Bool=true) where {T<:Real,Bi<:AbsBilliard}
    kT = T(k)
    A = construct_matrices(solver, pts, kT; multithreaded)
    ten, vec, lvec = _barrier_null_vectors(A)
    u = _bim_normal_derivative(solver, pts, lvec, billiard)
    bnd_norm = _rellich(solver, pts, u, kT)
    u ./= sqrt(bnd_norm)
    return ten, vec, u, bnd_norm
end

# Right and left near-null vectors of `A` by inverse iteration on one LU factorization, and the tension `‖A x‖`.
# The Krylov SVD of the barrier matrix converges slowly (clustered small singular values), the LU route does not.
# Falls back to `KrylovKit.svdsolve` for an exactly singular factorization.
function _barrier_null_vectors(A::Matrix{Complex{T}}; steps::Int=3) where {T<:Real}
    N = size(A, 1)
    F = lu(A; check=false)
    if F.info == 0
        rng = MersenneTwister(0)
        x = randn(rng, Complex{T}, N)
        y = randn(rng, Complex{T}, N)
        for _ in 1:steps
            x = F \ x
            x ./= norm(x)
            y = adjoint(F) \ y
            y ./= norm(y)
        end
        if all(isfinite, x) && all(isfinite, y)
            return norm(A * x), x, y
        end
    end
    @blas_1 vals, lvecs, rvecs, _ = KrylovKit.svdsolve(A, 5, :SR)
    return vals[1], Vector{Complex{T}}(rvecs[1]), Vector{Complex{T}}(lvecs[1])
end

