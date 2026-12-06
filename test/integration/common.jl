# Shared reference generators and tolerance constants for the integration tier.
# Contains no tests. All generators return sorted wavenumbers k (Dirichlet
# Laplacian eigenvalues are k^2) in the closed window [k1, k2], with multiplicity.

using SpecialFunctions: besselj, bessely

# Level and tension tolerances, calibrated against the observed values logged in
# scratchpad/test-suite-redesign-plan.md ("Calibration log"). Each is at least 10x the
# worst observed value.
const SPECTRUM_ATOL_BASIS = 1e-5      # DM, PSM (worst observed 8e-6 against a BIM reference)
const SPECTRUM_ATOL_VS = 1e-3         # Vergini-Saraceno (worst observed 1.8e-4)
const SPECTRUM_ATOL_BIM = 1e-6        # DLP, CFIE, Composite, Beyn, CORK (worst observed 3e-8)
const SPECTRUM_ATOL_EBIM = 1e-3       # EBIM (worst observed 7e-5 on genuine levels)
const TENSION_TOL_BASIS = 1e-3        # DM, PSM (worst observed 3e-5)
const TENSION_TOL_VS = 0.2            # Vergini-Saraceno (worst observed 0.016)
const TENSION_TOL_BIM = 1e-5          # DLP, CFIE, Composite sweeps (worst observed 1.2e-7)
const TENSION_TOL_ACCEL = 1e-10       # Beyn, CORK (worst observed 1.3e-12)
const TENSION_TOL_EBIM = 0.5          # EBIM genuine levels <= 0.04, spurious >= 2
const IMAG_TOL = 1e-7                 # |Im k| of Beyn levels (worst observed 7e-10)
const SECTOR_UNION_ATOL = 1e-10       # eigenvalues of reduced vs unreduced composite matrices, symmetric holes (worst observed 1.1e-14)
const SPECTRUM_ATOL_SECTOR = 1e-5     # Beyn levels, symmetry sector spectra vs unreduced or Phase 1 reference, billiards with holes (worst observed 3.1e-7)
const IMAG_TOL_HOLES = 1e-5           # |Im k| of Beyn levels, composite CFIE on billiards with holes (worst observed 2.1e-7)
const SPECTRUM_ATOL_ISOSPECTRAL = 5e-3  # Beyn DLP levels, Gordon-Webb-Wolpert polygon A vs B at ppw = 16 (worst observed 5.3e-4)
const IMAG_TOL_POLYGON = 5e-3         # |Im k| of Beyn DLP levels, reflex-corner polygons at ppw = 16 (worst observed 4.1e-4)
const BOUNDARY_U_TOL_BIM = 1e-3       # relative L2 error of u from solve_state (left singular vector), DLP, CFIE, composite (worst observed 1.4e-5 graded rectangle, 6e-5 plan calibration)
const BOUNDARY_U_TOL_VS = 1e-12       # VS (worst observed 2.3e-16)
const RELLICH_TOL_BIM = 1e-6          # deviation of the Rellich norm of u from the analytic value or from 1 (worst observed 2.5e-8 graded rectangle)
const BOUNDARY_U_TOL_EBIM = 1e-3      # EBIM (worst observed 6.1e-5; O(ε²) angle error of the left vectors)

using LinearAlgebra: norm, dot, Diagonal, logabsdet
using StaticArrays: SVector

"""
    stored_u_residuals(data, kernel, billiard; gap=1e-4)

For every level of `data` (a `states = :boundary` Beyn spectrum) whose nearest neighbour is farther than `gap`, relative arclength-weighted
L2 distance between the stored `u` and the `u` of `solve_state` at the same level on the same stored boundary points, after the best complex
scaling (the stored `u` carries an arbitrary global phase). Returns `(residuals, indices)`; degenerate levels are skipped because
`solve_state` returns one arbitrary vector of the eigenspace.
"""
function stored_u_residuals(data, kernel, billiard; gap::Real=1e-4)
    res = Float64[]
    idx = Int[]
    ks = real.(data.k)
    for (i, st) in enumerate(data.states)
        any(j -> j != i && abs(ks[j] - ks[i]) <= gap, eachindex(ks)) && continue
        _, _, u_ref, _ = QuantumBilliards.solve_state(kernel, st.pts, ks[i], billiard; multithreaded=false)
        w = sqrt.(st.pts.ds)
        c = dot(w .* u_ref, w .* st.u) / dot(w .* u_ref, w .* u_ref)
        push!(res, norm(w .* (st.u .- c .* u_ref)) / norm(w .* st.u))
        push!(idx, i)
    end
    return res, idx
end

# Structural checks of the u-states of a `states = :boundary` spectrum: one state per level, no layer density, u stored with the global
# phase fixed on a largest-modulus entry (real positive; orbit copies in symmetry sectors share the modulus) and Rellich-normalized.
function boundary_states_wellformed(data)
    st = data.states
    st isa Vector || return false
    length(st) == length(data.k) || return false
    return all(eachindex(st)) do i
        s = st[i]
        (s.vec === nothing && s.u !== nothing && length(s.u) == length(s.pts) && s.bnd_norm !== nothing) || return false
        m = maximum(abs, s.u)
        any(v -> abs(v) >= (1 - 1e-10) * m && abs(imag(v)) <= 1e-12 * m && real(v) > 0, s.u) &&
            abs(QuantumBilliards._rellich(s.pts, s.u, s.k) - 1) < RELLICH_TOL_BIM &&
            s.k == real(data.k[i])
    end
end

# High-wavenumber tier.
const HIGH_K = 100.0
const HIGH_K_LEVELS = 5
const HIGH_K_ATOL = 1e-5              # analytic and ppw-convergence agreement (worst observed 8.5e-7)
const HIGH_K_TENSION_TOL = 1e-9       # worst observed 1.8e-11
const HIGH_K_SLOW = get(ENV, "QB_TEST_SLOW", "false") == "true"   # opt-in Sinai and SquareWithinSquare testsets

"""
    rectangle_spectrum(a, b, k1, k2; parity_x=nothing, parity_y=nothing)

Levels `pi*sqrt(m^2/a^2 + n^2/b^2)`, `m,n >= 1`, in `[k1, k2]`. `parity_x`/`parity_y`
(`+1` or `-1`) keep only modes with that parity under reflection about the rectangle centre:
`sin(m*pi*x/a)` is even about `x = a/2` for odd `m` and odd for even `m`.
"""
function rectangle_spectrum(a::Real, b::Real, k1::Real, k2::Real; parity_x=nothing, parity_y=nothing)
    ks = Float64[]
    mmax = ceil(Int, k2 * a / pi)
    nmax = ceil(Int, k2 * b / pi)
    for m in 1:mmax, n in 1:nmax
        parity_x === nothing || (isodd(m) ? 1 : -1) == parity_x || continue
        parity_y === nothing || (isodd(n) ? 1 : -1) == parity_y || continue
        k = pi * sqrt((m / a)^2 + (n / b)^2)
        k1 <= k <= k2 && push!(ks, k)
    end
    return sort!(ks)
end

"""
    right_triangle_spectrum(a, k1, k2)

Levels `pi*sqrt(m^2 + n^2)/a`, `m > n >= 1`, of the right isosceles triangle with legs `a`.
"""
function right_triangle_spectrum(a::Real, k1::Real, k2::Real)
    ks = Float64[]
    mmax = ceil(Int, k2 * a / pi)
    for m in 2:mmax, n in 1:(m-1)
        k = pi * sqrt(m^2 + n^2) / a
        k1 <= k <= k2 && push!(ks, k)
    end
    return sort!(ks)
end

function _bisect_root(f, x1, x2, f1; xtol=1e-14)
    lo, hi, flo = x1, x2, f1
    while hi - lo > xtol * max(1.0, abs(hi))
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if sign(fm) == sign(flo)
            lo, flo = mid, fm
        else
            hi = mid
        end
    end
    return 0.5 * (lo + hi)
end

function _scan_roots(f, x1, x2; step=0.02)
    xs = range(x1, x2; length=max(2, ceil(Int, (x2 - x1) / step) + 1))
    roots = Float64[]
    xprev, fprev = xs[1], f(xs[1])
    for x in Iterators.drop(xs, 1)
        fx = f(x)
        if isfinite(fprev) && isfinite(fx) && sign(fprev) != sign(fx) && fprev != 0
            push!(roots, _bisect_root(f, xprev, x, fprev))
        end
        xprev, fprev = x, fx
    end
    return roots
end

"""
    circle_spectrum(R, k1, k2)

Levels `j_{m,n}/R` of the Dirichlet disc of radius `R`, with multiplicity 1 for `m = 0` and 2 for `m > 0`.
"""
function circle_spectrum(R::Real, k1::Real, k2::Real)
    ks = Float64[]
    m = 0
    while m < k2 * R
        xlo = max(k1 * R, m + 1e-6)
        if xlo < k2 * R
            for x in _scan_roots(t -> besselj(m, t), xlo, k2 * R)
                k = x / R
                append!(ks, m == 0 ? (k,) : (k, k))
            end
        end
        m += 1
    end
    return sort!(ks)
end

"""
    annulus_spectrum(R1, R2, k1, k2)

Levels of the concentric Dirichlet annulus `R1 < r < R2`: roots in `k` of
`J_m(k R2) Y_m(k R1) - Y_m(k R2) J_m(k R1)`, with multiplicity 1 for `m = 0` and 2 for `m > 0`.
"""
function annulus_spectrum(R1::Real, R2::Real, k1::Real, k2::Real)
    ks = Float64[]
    m = 0
    while m < k2 * R2
        f(k) = besselj(m, k * R2) * bessely(m, k * R1) - bessely(m, k * R2) * besselj(m, k * R1)
        klo = max(k1, m / R2 * 0.5)
        for k in _scan_roots(f, klo, k2; step=0.01)
            append!(ks, m == 0 ? (k,) : (k, k))
        end
        m += 1
    end
    return sort!(ks)
end

"""
    high_k_window(A; k=HIGH_K, nlevels=HIGH_K_LEVELS)

Window `(k1, k2)` starting at `k` that holds about `nlevels` levels on average for area `A`
(Weyl density `A*k/(2*pi)`). For geometries with analytic references the window must be
chosen explicitly between levels instead (the disc has no level in `[100, 100.19]`).
"""
function high_k_window(A::Real; k::Real=HIGH_K, nlevels::Real=HIGH_K_LEVELS)
    return (Float64(k), Float64(k + 2 * pi * nlevels / (A * k)))
end

const BARRIER_MM_ATOL = 1e-4          # mode-matching even levels, Richardson-extrapolated, default nmodes (change under doubling of nmodes at k < 5: 6e-5, 2e-5, 7e-6 for nmodes = 60, 120, 240)
const BARRIER_TOOTH_ATOL = 0.1        # thin-tooth levels extrapolated in eps (Beyn CFIE/DLP, eps = 0.2, 0.1, 0.05; worst observed 2.8e-2 on the even level, 2e-3 on the odd one)
const BARRIER_BEYN_IMAG_TOL = 1e-3   # |Im k| of Beyn BarrierBIMSolver levels, scaling 16 (worst observed 1.3e-4)
const BARRIER_BEYN_ODD_ATOL = 1e-4   # Beyn BarrierBIMSolver odd levels vs the analytic half rectangle (scaling 16 and 32: worst observed 1e-5 or below at the listed levels)
const BARRIER_BEYN_EVEN_ATOL = 1e-3  # Beyn BarrierBIMSolver even levels vs mode matching, scaling 16 (worst observed 6e-4 at k = 8.0655 vs 8.0661; 5e-5 at scaling 32, algebraic convergence)
const BARRIER_SYM_TENSION_TOL_EVEN = 4e-3  # dense-SVD tension of the reflection-reduced even barrier matrix at a mode-matching level, scaling 12 (worst observed 1.1e-5, outer loop graded at the barrier attachment)
const BARRIER_SYM_TENSION_TOL_ODD = 1e-4   # same for the odd sector at an analytic level (worst observed 5.8e-6)
const BARRIER_SYM_TENSION_RATIO = 10.0     # tension at k + 0.05 over the tension on the level (smallest observed 1.8e3 even, 2.6e4 odd)
const BARRIER_SYM_CROSS_TENSION_MIN = 1e-2 # tension of a reduced sector matrix at a level of the other sector, k < 5.5 (smallest observed 2.0e-2 even, 0.35 odd; the even background is lowered by the small singular values of the barrier block)
const BARRIER_STATE_NORM_ATOL = 5e-3  # |∫|ψ|² dA - 1| of a Rellich-normalized barrier state on a ppw = 30 grid (scaling 16; worst observed 9e-4)
const BARRIER_STATE_PROP_TOL = 5e-2   # relative mismatch of density-path and u-path barrier wavefunctions after least-squares scaling on interior points (worst observed 4.3e-3, density vs u path)
const BARRIER_STATE_SYM_TOL = 1e-10   # relative violation of psi(x, y) = chi psi(-x, y) of a reflection-reduced barrier state (worst observed 1e-15)
const BARRIER_STATE_STRIP_FRAC = 0.3  # max |ψ| in the strip 0 < |x| < 0.05 next to the barrier relative to the global max (worst observed 0.13)
const BARRIER_WEYL_COUNT_ATOL = 2.0  # |counted levels - Weyl N(k)| for the barrier billiard (mode-matching reference, k <= 20; fluctuation of the staircase about the smooth count)

# Barrier billiard references. The billiard is the rectangle `[-a,a] x [-b,b]` with a zero-width Dirichlet barrier on `x = 0`
# from `y = -b` up to the free tip at `y_t = -b + h`, `0 < h < 2b`.

# Scaled mode functions of the chamber of height `H` with transverse wavenumber `q`, `beta^2 = k^2 - q^2`: `s = sin(beta H)/beta`,
# `c = cos(beta H)` for `beta^2 > 0`, hyperbolic analogues otherwise, both divided by `exp(kappa H)` for evanescent modes to avoid
# overflow (a positive column scaling that leaves the sign of the determinant unchanged).
function _chamber_mode(k::Real, q::Real, H::Real)
    b2 = k^2 - q^2
    if b2 > 0
        β = sqrt(b2)
        return sin(β * H) / β, cos(β * H)
    elseif b2 < 0
        κ = sqrt(-b2)
        e = exp(-2κ * H)
        return (1 - e) / (2κ), (1 + e) / 2
    else
        return float(H), 1.0
    end
end

# Sign of the mode-matching determinant of the even sector at wavenumber `k`.
# Lower chamber `[0,a] x [-b,y_t]`: Dirichlet on all sides, modes `sin(m pi x/a)`. Upper chamber `[0,a] x [y_t,b]`: Neumann at
# `x = 0`, modes `cos((n - 1/2) pi x/a)`. Continuity of `psi` and `d psi/dy` on `y = y_t` projected on the sine and cosine bases
# gives `A_m s_m = sum_n C_mn B_n t_n`, `sum_m A_m c_m C_mn = -B_n d_n`, `C_mn = (1/pi)(1/(m+n-1/2) + 1/(m-n+1/2))`.
function _barrier_even_det_sign(k::Real, a::Real, b::Real, h::Real, nmodes::Integer)
    H = 2b - h
    C = [(1 / pi) * (1 / (m + n - 0.5) + 1 / (m - n + 0.5)) for m in 1:nmodes, n in 1:nmodes]
    s = zeros(nmodes); c = zeros(nmodes); t = zeros(nmodes); d = zeros(nmodes)
    for m in 1:nmodes
        s[m], c[m] = _chamber_mode(k, m * pi / a, h)
        t[m], d[m] = _chamber_mode(k, (m - 0.5) * pi / a, H)
    end
    M = [Diagonal(s) -(C * Diagonal(t)); (C' * Diagonal(c)) Diagonal(d)]
    return Float64(logabsdet(M)[2])
end

"""
    barrier_rectangle_spectrum(a, b, h, k1, k2; sector=:all, nmodes=nothing)

Levels in `[k1, k2]` of the Dirichlet rectangle `[-a,a] x [-b,b]` with a zero-width Dirichlet barrier on `x = 0`, from `y = -b` to
`y = -b + h`. `sector = :odd` (odd under `x -> -x`) returns the levels of the half rectangle `[0,a] x [-b,b]`; `:even` returns the
mode-matching levels (zeros of the determinant of the chamber-coupling matrix, `nmodes` modes per chamber, default scaled with
`k2*a/pi`); `:all` returns the sorted union. The even levels converge as `O(1/nmodes)` because of the tip singularity;
`extrapolate = true` applies one Richardson step `2 k(2n) - k(n)` on the levels at `nmodes` and `2 nmodes`.
"""
function barrier_rectangle_spectrum(a::Real, b::Real, h::Real, k1::Real, k2::Real; sector::Symbol=:all, nmodes::Union{Nothing,Integer}=nothing, extrapolate::Bool=true)
    0 < h < 2b || throw(ArgumentError("barrier length h must satisfy 0 < h < 2b, got $h"))
    sector in (:odd, :even, :all) || throw(ArgumentError("sector must be :odd, :even or :all, got $sector"))
    ks = Float64[]
    sector in (:odd, :all) && append!(ks, rectangle_spectrum(2a, 2b, k1, k2; parity_x=-1))
    if sector in (:even, :all)
        n = nmodes === nothing ? 16 * ceil(Int, k2 * a / pi) + 100 : Int(nmodes)
        roots(n) = _scan_roots(k -> _barrier_even_det_sign(k, a, b, h, n), k1, k2; step=0.01)
        k_n = roots(n)
        if extrapolate
            k_2n = roots(2n)
            length(k_n) == length(k_2n) || error("barrier_rectangle_spectrum: level counts differ between nmodes = $n and $(2n)")
            append!(ks, 2 .* k_2n .- k_n)
        else
            append!(ks, k_n)
        end
    end
    return sort!(ks)
end

"""
    thin_tooth_spectrum(a, b, h, epsilons, k1, k2; ppw=16.0)

Levels in `[k1, k2]` of the rectangle `[-a,a] x [-b,b]` with a solid Dirichlet tooth `[-eps/2, eps/2] x [-b, -b + h]` removed,
computed with Beyn on the DLP kernel for every `eps` in `epsilons` and extrapolated to `eps = 0` by polynomial (Neville)
extrapolation in `eps`. Every `eps` must yield the same number of levels. Returns `(ks, ks_per_eps)`.
"""
function thin_tooth_spectrum(a::Real, b::Real, h::Real, epsilons::AbstractVector{<:Real}, k1::Real, k2::Real; ppw::Real=16.0)
    ks_all = map(epsilons) do ε
        yt = -b + h
        verts = [SVector{2,Float64}(-a, -b), SVector{2,Float64}(-ε / 2, -b), SVector{2,Float64}(-ε / 2, yt),
            SVector{2,Float64}(ε / 2, yt), SVector{2,Float64}(ε / 2, -b), SVector{2,Float64}(a, -b),
            SVector{2,Float64}(a, b), SVector{2,Float64}(-a, b)]
        billiard = PolygonBilliard(verts)
        kernel = DoubleLayerPotentialSolver(Float64(ppw), billiard; grading=GlobalCornerGrading(kressq=4, min_t_spacing=1e-14))
        data = compute_spectrum(BeynSolver(kernel), billiard, k1, k2; multithreaded=true, show_progress=false)
        sort(real.(data.k))
    end
    all(length.(ks_all) .== length(ks_all[1])) || error("thin_tooth_spectrum: level counts differ between epsilons: $(length.(ks_all))")
    xs = float.(epsilons)
    n = length(xs)
    ks = map(1:length(ks_all[1])) do i
        p = [kv[i] for kv in ks_all]
        for j in 2:n, l in 1:(n-j+1)
            p[l] = (xs[l+j-1] * p[l] - xs[l] * p[l+1]) / (xs[l+j-1] - xs[l])
        end
        p[1]
    end
    return ks, ks_all
end
