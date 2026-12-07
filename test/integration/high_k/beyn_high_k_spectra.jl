# High-wavenumber integration tests: BeynSolver (Taylor backend) on a CFIE kernel, full boundary, one narrow
# window near k = 100, one explicit testset per exported concrete billiard geometry (registry of the old
# tests_all.jl). Parameters from the "Calibration log" (step 3c) of scratchpad/test-suite-redesign-plan.md:
# Beyn m=6, nq=16, r=8 (16 for the degenerate-rich circle), taylor_degree=6, Rmax = half window width + 0.01,
# res_tol=2e-5, svd_tol=1e-10, no eigenvectors, no imaginary-k check (it would force a Chebyshev config build).
# Smooth boundaries use SmoothPeriodicGrading with ppw 4 to 6, corner boundaries GlobalCornerGrading(kressq=2)
# with ppw 8. Geometries with an analytic level list (Circle, Rectangle, Triangle, Annular) assert count and
# level agreement with HIGH_K_ATOL; the other geometries run the same window at a coarse and a fine ppw and assert equal
# count and level agreement within HIGH_K_ATOL. All testsets assert tension below HIGH_K_TENSION_TOL and levels
# inside the window. The window of the geometries without an analytic list is high_k_window(area), i.e. about
# HIGH_K_LEVELS levels on average (area of hole geometries: outer minus holes).

using StaticArrays: SVector

# Beyn spectrum of `kernel` on `[k1, k2]` with the speed settings of the high-k tier.
function high_k_beyn_spectrum(kernel, billiard, k1, k2; r=8)
    solver = BeynSolver(kernel; use_taylor=true, use_chebyshev=false, nlevels=6, nq=16, r=r, taylor_degree=6,
        Rmax=(k2 - k1) / 2 + 0.01, res_tol=2e-5, svd_tol=1e-10, eigenvectors=false, imag_k_check=false)
    return compute_spectrum(solver, billiard, k1, k2; multithreaded=true, show_progress=false)
end

# Area of a billiard with holes: outer component minus the hole components (`area(billiard)` ignores holes).
function high_k_hole_area(billiard)
    components, is_hole = QuantumBilliards._composite_components(billiard)
    return sum((hole ? -1 : 1) * area(c) for (c, hole) in zip(components, is_hole))
end

# solver: Beyn contour integral
# kernel/basis: CFIE, SmoothPeriodicGrading, ppw=4, Taylor backend
# billiard: Circle, radius 1
# symmetry: None
# reference: analytic, Bessel zeros j_{m,n}; the unit disc has no level in [100, 100.19], the window (100.19, 100.25)
#   holds 10 levels (5 degenerate pairs: 100.1927, 100.2048, 100.2122, 100.2343, 100.2369)
# functions to test: compute_spectrum
@testset "Beyn high k (CFIE, SmoothPeriodicGrading, Taylor) - Circle - k near 100" begin
    billiard = CircleBilliard(1.0)
    kernel = CombinedFieldIntegralEquationSolver(4.0, billiard; grading=SmoothPeriodicGrading())
    k1, k2 = 100.19, 100.25
    data = high_k_beyn_spectrum(kernel, billiard, k1, k2; r=16)
    ks_ref = circle_spectrum(1.0, k1, k2)
    ks = sort(real.(data.k))
    @test length(ks_ref) == 10
    @test length(ks) == length(ks_ref)
    @test all(isapprox.(ks, ks_ref; atol=HIGH_K_ATOL))
    @test all(data.ten .< HIGH_K_TENSION_TOL)
    @test all(k1 .<= ks .<= k2)
end

# solver: Beyn contour integral
# kernel/basis: CFIE, SmoothPeriodicGrading, ppw=5 and 7.5, Taylor backend
# billiard: Ellipse (EllipseBilliard(1.0, 0.8))
# symmetry: None
# reference: convergence, same window at ppw and 1.5*ppw; window high_k_window(0.8*pi)
# functions to test: compute_spectrum
@testset "Beyn high k (CFIE, SmoothPeriodicGrading, Taylor) - Ellipse - k near 100" begin
    billiard = EllipseBilliard(1.0, 0.8)
    k1, k2 = high_k_window(area(billiard))
    kernel = CombinedFieldIntegralEquationSolver(5.0, billiard; grading=SmoothPeriodicGrading())
    kernel_fine = CombinedFieldIntegralEquationSolver(7.5, billiard; grading=SmoothPeriodicGrading())
    data = high_k_beyn_spectrum(kernel, billiard, k1, k2)
    data_fine = high_k_beyn_spectrum(kernel_fine, billiard, k1, k2)
    ks = sort(real.(data.k))
    ks_fine = sort(real.(data_fine.k))
    @test !isempty(ks)
    @test length(ks) == length(ks_fine)
    @test all(isapprox.(ks, ks_fine; atol=HIGH_K_ATOL))
    @test all(data.ten .< HIGH_K_TENSION_TOL)
    @test all(data_fine.ten .< HIGH_K_TENSION_TOL)
    @test all(k1 .<= ks .<= k2)
end

# solver: Beyn contour integral
# kernel/basis: CFIE, GlobalCornerGrading(kressq=2), ppw=8, Taylor backend
# billiard: Rectangle (RectangleBilliard(1.0, 0.8), the full 2.0 x 1.6 rectangle)
# symmetry: None
# reference: analytic, pi*sqrt(m^2/2^2 + n^2/1.6^2); window (100.015, 100.17) holds 4 levels
#   (100.0273, 100.0582, 100.1383, 100.1506), edges at least 0.012 from the nearest level
# functions to test: compute_spectrum
@testset "Beyn high k (CFIE, GlobalCornerGrading, Taylor) - Rectangle - k near 100" begin
    billiard = RectangleBilliard(1.0, 0.8)
    kernel = CombinedFieldIntegralEquationSolver(8.0, billiard; grading=GlobalCornerGrading(kressq=2))
    k1, k2 = 100.015, 100.17
    data = high_k_beyn_spectrum(kernel, billiard, k1, k2)
    ks_ref = rectangle_spectrum(2.0, 1.6, k1, k2)
    ks = sort(real.(data.k))
    @test length(ks_ref) == 4
    @test length(ks) == length(ks_ref)
    @test all(isapprox.(ks, ks_ref; atol=HIGH_K_ATOL))
    @test all(data.ten .< HIGH_K_TENSION_TOL)
    @test all(k1 .<= ks .<= k2)
end

# solver: Beyn contour integral
# kernel/basis: CFIE, GlobalCornerGrading(kressq=2), ppw=8, Taylor backend
# billiard: Triangle (TriangleBilliard(pi/2, 1.0; x0=1/3, y0=1/3)), right isosceles triangle with legs 1
# symmetry: None
# reference: analytic, pi*sqrt(m^2 + n^2), m > n >= 1; window (100.1, 100.45) holds 3 levels
#   (100.1868, 100.2360, 100.3836), edges at least 0.066 from the nearest level
# functions to test: compute_spectrum
@testset "Beyn high k (CFIE, GlobalCornerGrading, Taylor) - Triangle - k near 100" begin
    billiard = TriangleBilliard(pi / 2, 1.0; x0=1 / 3, y0=1 / 3)
    kernel = CombinedFieldIntegralEquationSolver(8.0, billiard; grading=GlobalCornerGrading(kressq=2))
    k1, k2 = 100.1, 100.45
    data = high_k_beyn_spectrum(kernel, billiard, k1, k2)
    ks_ref = right_triangle_spectrum(1.0, k1, k2)
    ks = sort(real.(data.k))
    @test length(ks_ref) == 3
    @test length(ks) == length(ks_ref)
    @test all(isapprox.(ks, ks_ref; atol=HIGH_K_ATOL))
    @test all(data.ten .< HIGH_K_TENSION_TOL)
    @test all(k1 .<= ks .<= k2)
end

# solver: Beyn contour integral
# kernel/basis: CFIE, GlobalCornerGrading(kressq=2), ppw=8 and 10, Taylor backend
# billiard: Polygon, regular pentagon on the unit circle
# symmetry: None
# reference: convergence, same window at ppw 8 and 10; window high_k_window(area)
# functions to test: compute_spectrum
@testset "Beyn high k (CFIE, GlobalCornerGrading, Taylor) - Polygon - k near 100" begin
    vertices = [SVector{2,Float64}(cos(t), sin(t)) for t in range(0, 2pi; length=6)[1:5]]
    billiard = PolygonBilliard(vertices)
    k1, k2 = high_k_window(area(billiard))
    kernel = CombinedFieldIntegralEquationSolver(8.0, billiard; grading=GlobalCornerGrading(kressq=2))
    kernel_fine = CombinedFieldIntegralEquationSolver(10.0, billiard; grading=GlobalCornerGrading(kressq=2))
    data = high_k_beyn_spectrum(kernel, billiard, k1, k2)
    data_fine = high_k_beyn_spectrum(kernel_fine, billiard, k1, k2)
    ks = sort(real.(data.k))
    ks_fine = sort(real.(data_fine.k))
    @test !isempty(ks)
    @test length(ks) == length(ks_fine)
    @test all(isapprox.(ks, ks_fine; atol=HIGH_K_ATOL))
    @test all(data.ten .< HIGH_K_TENSION_TOL)
    @test all(data_fine.ten .< HIGH_K_TENSION_TOL)
    @test all(k1 .<= ks .<= k2)
end

# solver: Beyn contour integral
# kernel/basis: CFIE, SmoothPeriodicGrading, ppw=6 and 9, Taylor backend
# billiard: Stadium (StadiumBilliard(0.3))
# symmetry: None
# reference: convergence, same window at ppw and 1.5*ppw; window high_k_window(area)
# functions to test: compute_spectrum
@testset "Beyn high k (CFIE, SmoothPeriodicGrading, Taylor) - Stadium - k near 100" begin
    billiard = StadiumBilliard(0.3)
    k1, k2 = high_k_window(area(billiard))
    kernel = CombinedFieldIntegralEquationSolver(6.0, billiard; grading=SmoothPeriodicGrading())
    kernel_fine = CombinedFieldIntegralEquationSolver(9.0, billiard; grading=SmoothPeriodicGrading())
    data = high_k_beyn_spectrum(kernel, billiard, k1, k2)
    data_fine = high_k_beyn_spectrum(kernel_fine, billiard, k1, k2)
    ks = sort(real.(data.k))
    ks_fine = sort(real.(data_fine.k))
    @test !isempty(ks)
    @test length(ks) == length(ks_fine)
    @test all(isapprox.(ks, ks_fine; atol=HIGH_K_ATOL))
    @test all(data.ten .< HIGH_K_TENSION_TOL)
    @test all(data_fine.ten .< HIGH_K_TENSION_TOL)
    @test all(k1 .<= ks .<= k2)
end

# solver: Beyn contour integral
# kernel/basis: CFIE, SmoothPeriodicGrading, ppw=5 and 7.5, Taylor backend
# billiard: Limacon (LimaconBilliard(0.1))
# symmetry: None
# reference: convergence, same window at ppw and 1.5*ppw; the explicit window (100.09, 100.12) holds the near-degenerate
#   pair at 100.1038 (high_k_window(area) = (100, 100.0995) holds no level of this nearly circular limacon)
# functions to test: compute_spectrum
@testset "Beyn high k (CFIE, SmoothPeriodicGrading, Taylor) - Limacon - k near 100" begin
    billiard = LimaconBilliard(0.1)
    k1, k2 = 100.09, 100.12
    kernel = CombinedFieldIntegralEquationSolver(5.0, billiard; grading=SmoothPeriodicGrading())
    kernel_fine = CombinedFieldIntegralEquationSolver(7.5, billiard; grading=SmoothPeriodicGrading())
    data = high_k_beyn_spectrum(kernel, billiard, k1, k2)
    data_fine = high_k_beyn_spectrum(kernel_fine, billiard, k1, k2)
    ks = sort(real.(data.k))
    ks_fine = sort(real.(data_fine.k))
    @test !isempty(ks)
    @test length(ks) == length(ks_fine)
    @test all(isapprox.(ks, ks_fine; atol=HIGH_K_ATOL))
    @test all(data.ten .< HIGH_K_TENSION_TOL)
    @test all(data_fine.ten .< HIGH_K_TENSION_TOL)
    @test all(k1 .<= ks .<= k2)
end

# solver: Beyn contour integral
# kernel/basis: CFIE, SmoothPeriodicGrading, ppw=5 and 7.5, Taylor backend
# billiard: Polar (PolarBilliard([0.0, 0.0, 0.0, 0.05]))
# symmetry: None
# reference: convergence, same window at ppw and 1.5*ppw; window high_k_window(area)
# functions to test: compute_spectrum
@testset "Beyn high k (CFIE, SmoothPeriodicGrading, Taylor) - Polar - k near 100" begin
    billiard = PolarBilliard([0.0, 0.0, 0.0, 0.05])
    k1, k2 = high_k_window(area(billiard))
    kernel = CombinedFieldIntegralEquationSolver(5.0, billiard; grading=SmoothPeriodicGrading())
    kernel_fine = CombinedFieldIntegralEquationSolver(7.5, billiard; grading=SmoothPeriodicGrading())
    data = high_k_beyn_spectrum(kernel, billiard, k1, k2)
    data_fine = high_k_beyn_spectrum(kernel_fine, billiard, k1, k2)
    ks = sort(real.(data.k))
    ks_fine = sort(real.(data_fine.k))
    @test !isempty(ks)
    @test length(ks) == length(ks_fine)
    @test all(isapprox.(ks, ks_fine; atol=HIGH_K_ATOL))
    @test all(data.ten .< HIGH_K_TENSION_TOL)
    @test all(data_fine.ten .< HIGH_K_TENSION_TOL)
    @test all(k1 .<= ks .<= k2)
end

# solver: Beyn contour integral
# kernel/basis: CFIE, SmoothPeriodicGrading, ppw=5 and 7.5, Taylor backend
# billiard: Star (StarBilliard(1.0, 0.05, 3))
# symmetry: None
# reference: convergence, same window at ppw and 1.5*ppw; window high_k_window(area)
# functions to test: compute_spectrum
@testset "Beyn high k (CFIE, SmoothPeriodicGrading, Taylor) - Star - k near 100" begin
    billiard = StarBilliard(1.0, 0.05, 3)
    k1, k2 = high_k_window(area(billiard))
    kernel = CombinedFieldIntegralEquationSolver(5.0, billiard; grading=SmoothPeriodicGrading())
    kernel_fine = CombinedFieldIntegralEquationSolver(7.5, billiard; grading=SmoothPeriodicGrading())
    data = high_k_beyn_spectrum(kernel, billiard, k1, k2)
    data_fine = high_k_beyn_spectrum(kernel_fine, billiard, k1, k2)
    ks = sort(real.(data.k))
    ks_fine = sort(real.(data_fine.k))
    @test !isempty(ks)
    @test length(ks) == length(ks_fine)
    @test all(isapprox.(ks, ks_fine; atol=HIGH_K_ATOL))
    @test all(data.ten .< HIGH_K_TENSION_TOL)
    @test all(data_fine.ten .< HIGH_K_TENSION_TOL)
    @test all(k1 .<= ks .<= k2)
end

# solver: Beyn contour integral
# kernel/basis: CFIE, SmoothPeriodicGrading, ppw=5 and 7.5, Taylor backend
# billiard: C3 (C3Billiard(0.02))
# symmetry: None
# reference: convergence, same window at ppw and 1.5*ppw; window high_k_window(area)
# functions to test: compute_spectrum
@testset "Beyn high k (CFIE, SmoothPeriodicGrading, Taylor) - C3 - k near 100" begin
    billiard = C3Billiard(0.02)
    k1, k2 = high_k_window(area(billiard))
    kernel = CombinedFieldIntegralEquationSolver(5.0, billiard; grading=SmoothPeriodicGrading())
    kernel_fine = CombinedFieldIntegralEquationSolver(7.5, billiard; grading=SmoothPeriodicGrading())
    data = high_k_beyn_spectrum(kernel, billiard, k1, k2)
    data_fine = high_k_beyn_spectrum(kernel_fine, billiard, k1, k2)
    ks = sort(real.(data.k))
    ks_fine = sort(real.(data_fine.k))
    @test !isempty(ks)
    @test length(ks) == length(ks_fine)
    @test all(isapprox.(ks, ks_fine; atol=HIGH_K_ATOL))
    @test all(data.ten .< HIGH_K_TENSION_TOL)
    @test all(data_fine.ten .< HIGH_K_TENSION_TOL)
    @test all(k1 .<= ks .<= k2)
end

# solver: Beyn contour integral
# kernel/basis: CFIE, SmoothPeriodicGrading, ppw=5 and 7.5, Taylor backend
# billiard: Prosen (ProsenBilliard(0.02))
# symmetry: None
# reference: convergence, same window at ppw and 1.5*ppw; window high_k_window(area)
# functions to test: compute_spectrum
@testset "Beyn high k (CFIE, SmoothPeriodicGrading, Taylor) - Prosen - k near 100" begin
    billiard = ProsenBilliard(0.02)
    k1, k2 = high_k_window(area(billiard))
    kernel = CombinedFieldIntegralEquationSolver(5.0, billiard; grading=SmoothPeriodicGrading())
    kernel_fine = CombinedFieldIntegralEquationSolver(7.5, billiard; grading=SmoothPeriodicGrading())
    data = high_k_beyn_spectrum(kernel, billiard, k1, k2)
    data_fine = high_k_beyn_spectrum(kernel_fine, billiard, k1, k2)
    ks = sort(real.(data.k))
    ks_fine = sort(real.(data_fine.k))
    @test !isempty(ks)
    @test length(ks) == length(ks_fine)
    @test all(isapprox.(ks, ks_fine; atol=HIGH_K_ATOL))
    @test all(data.ten .< HIGH_K_TENSION_TOL)
    @test all(data_fine.ten .< HIGH_K_TENSION_TOL)
    @test all(k1 .<= ks .<= k2)
end

# solver: Beyn contour integral
# kernel/basis: CFIE, GlobalCornerGrading(kressq=2), ppw=8 and 10, Taylor backend
# billiard: Mushroom (MushroomBilliard(0.5, 0.7))
# symmetry: None
# reference: convergence, same window at ppw 8 and 10; window high_k_window(area). Levels converge only
#   algebraically at the re-entrant corners: observed ppw 8 vs 12 difference 1.8e-4, 12 vs 16 difference 9e-5, so the
#   agreement tolerance is 5e-4 (still far below the mean level spacing of about 0.03)
# functions to test: compute_spectrum
@testset "Beyn high k (CFIE, GlobalCornerGrading, Taylor) - Mushroom - k near 100" begin
    billiard = MushroomBilliard(0.5, 0.7)
    k1, k2 = high_k_window(area(billiard))
    kernel = CombinedFieldIntegralEquationSolver(8.0, billiard; grading=GlobalCornerGrading(kressq=2))
    kernel_fine = CombinedFieldIntegralEquationSolver(10.0, billiard; grading=GlobalCornerGrading(kressq=2))
    data = high_k_beyn_spectrum(kernel, billiard, k1, k2)
    data_fine = high_k_beyn_spectrum(kernel_fine, billiard, k1, k2)
    ks = sort(real.(data.k))
    ks_fine = sort(real.(data_fine.k))
    @test !isempty(ks)
    @test length(ks) == length(ks_fine)
    @test all(isapprox.(ks, ks_fine; atol=5e-4))
    @test all(data.ten .< HIGH_K_TENSION_TOL)
    @test all(data_fine.ten .< 1e-7)   # fine grid observed 5.4e-9 (coarse 3.7e-11): tension is not monotone in ppw at the corners
    @test all(k1 .<= ks .<= k2)
end

# solver: Beyn contour integral (composite, one CFIE component per boundary domain)
# kernel/basis: CFIE, SmoothPeriodicGrading, min_pts=64, ppw=5, Taylor backend
# billiard: Annular (AnnularBilliard(0.3, 0.0; center=[0.2, 0.1])), concentric, inner radius 0.3, outer radius 1; the nonzero center keeps the
#   unreduced construction (the origin-centered annulus is symmetric since B7)
# symmetry: None
# reference: analytic roots of the annulus Bessel determinant (multiplicity 2 for m > 0); window
#   high_k_window(pi*(1 - 0.3^2)) = (100, 100.1099) holds the pair at 100.0935, edges at least 0.0149 from other levels
# functions to test: compute_spectrum
@testset "Beyn high k (CFIE, SmoothPeriodicGrading, Taylor) - Annular - k near 100" begin
    billiard = AnnularBilliard(0.3, 0.0; center=[0.2, 0.1])
    component() = CombinedFieldIntegralEquationSolver(5.0, billiard; grading=SmoothPeriodicGrading(), min_pts=64)
    kernel = CompositeBIMSolver(component(), component())
    k1, k2 = high_k_window(pi * (1 - 0.3^2))
    data = high_k_beyn_spectrum(kernel, billiard, k1, k2)
    ks_ref = annulus_spectrum(0.3, 1.0, k1, k2)
    ks = sort(real.(data.k))
    @test length(ks_ref) == 2
    @test length(ks) == length(ks_ref)
    @test all(isapprox.(ks, ks_ref; atol=HIGH_K_ATOL))
    @test all(data.ten .< HIGH_K_TENSION_TOL)
    @test all(k1 .<= ks .<= k2)
end

# solver: Beyn contour integral (composite, one CFIE component per boundary domain)
# kernel/basis: CFIE, GlobalCornerGrading(kressq=2), min_pts=80, ppw=8 and 10, Taylor backend
# billiard: Sinai (SinaiBilliard(1.0, 0.25; center=[0.2, 0.1])), outer square with a circular hole; the nonzero center keeps the unreduced
#   construction (the origin-centered Sinai billiard is D4 symmetric since B7)
# symmetry: None
# reference: convergence, same window at ppw 8 and 10; window high_k_window(outer minus hole area)
# functions to test: compute_spectrum
# opt-in: skipped unless QB_TEST_SLOW=true
HIGH_K_SLOW && @testset "Beyn high k (CFIE, GlobalCornerGrading, Taylor) - Sinai - k near 100" begin
    billiard = SinaiBilliard(1.0, 0.25; center=[0.2, 0.1])
    ncomponents = 1 + length(billiard.fundamental_domain.holes)
    component(ppw) = CombinedFieldIntegralEquationSolver(ppw, billiard; grading=GlobalCornerGrading(kressq=2), min_pts=80)
    kernel = CompositeBIMSolver((component(8.0) for _ in 1:ncomponents)...)
    kernel_fine = CompositeBIMSolver((component(10.0) for _ in 1:ncomponents)...)
    k1, k2 = high_k_window(high_k_hole_area(billiard))
    data = high_k_beyn_spectrum(kernel, billiard, k1, k2)
    data_fine = high_k_beyn_spectrum(kernel_fine, billiard, k1, k2)
    ks = sort(real.(data.k))
    ks_fine = sort(real.(data_fine.k))
    @test !isempty(ks)
    @test length(ks) == length(ks_fine)
    @test all(isapprox.(ks, ks_fine; atol=HIGH_K_ATOL))
    @test all(data.ten .< HIGH_K_TENSION_TOL)
    @test all(data_fine.ten .< HIGH_K_TENSION_TOL)
    @test all(k1 .<= ks .<= k2)
end

# solver: Beyn contour integral (composite, one CFIE component per boundary domain)
# kernel/basis: CFIE, GlobalCornerGrading(kressq=2), min_pts=64, ppw=8 and 10, Taylor backend
# billiard: SquareWithinSquare (SquareWithinSquareBilliard(1.0)), outer square with two square holes
# symmetry: None
# reference: convergence, same window at ppw and 1.5*ppw; window high_k_window(outer minus hole areas). Levels
#   converge only algebraically at the corners: observed ppw 8 vs 12 difference 1.4e-4, 12 vs 16 difference 1.3e-4,
#   so the agreement tolerance is 5e-4 (the mean level spacing is about 0.01)
# functions to test: compute_spectrum
# opt-in: skipped unless QB_TEST_SLOW=true
HIGH_K_SLOW && @testset "Beyn high k (CFIE, GlobalCornerGrading, Taylor) - SquareWithinSquare - k near 100" begin
    billiard = SquareWithinSquareBilliard(1.0)
    ncomponents = 1 + length(billiard.fundamental_domain.holes)
    component(ppw) = CombinedFieldIntegralEquationSolver(ppw, billiard; grading=GlobalCornerGrading(kressq=2), min_pts=64)
    kernel = CompositeBIMSolver((component(8.0) for _ in 1:ncomponents)...)
    kernel_fine = CompositeBIMSolver((component(10.0) for _ in 1:ncomponents)...)
    k1, k2 = high_k_window(high_k_hole_area(billiard))
    data = high_k_beyn_spectrum(kernel, billiard, k1, k2)
    data_fine = high_k_beyn_spectrum(kernel_fine, billiard, k1, k2)
    ks = sort(real.(data.k))
    ks_fine = sort(real.(data_fine.k))
    @test !isempty(ks)
    @test length(ks) == length(ks_fine)
    @test all(isapprox.(ks, ks_fine; atol=5e-4))
    @test all(data.ten .< HIGH_K_TENSION_TOL)
    @test all(data_fine.ten .< HIGH_K_TENSION_TOL)
    @test all(k1 .<= ks .<= k2)
end

using BilliardGeometry: RectangleBarrierBilliard

# solver: Beyn contour integral
# kernel/basis: CFIE outer boundary (GlobalCornerGrading(kressq=2), min_pts=64) + folded Kress barrier block, scaling factor 8
#   for outer and barrier, Taylor backend
# billiard: RectangleBarrierBilliard(1.0, 0.8; h=0.9), full frame (2.0 x 1.6 rectangle, Dirichlet barrier on x = 0, 0.9 long)
# symmetry: None
# reference: odd levels analytic half rectangle (barrier_rectangle_spectrum, sector=:odd); even levels mode matching (sector=:even,
#   nmodes=400, Richardson-extrapolated). Window [100.0, 100.12] holds 5 levels: odd 100.00265, 100.02732; even 100.01568, 100.04385,
#   100.09163 (edges at least 0.0026 from the nearest level).
# Calibration (observed, scaling 8): odd error 2e-8, even error 1.4e-4 (worst, 100.0437 vs 100.0438), max tension 6e-11, max |Im k|
#   2.8e-5; at scaling 6 the levels are off by up to 1.6e-3 (100.0010 for 100.0027), so 8 is the smallest usable factor. Mode matching
#   at the default nmodes = 612 differs from nmodes = 1200 by 2e-6; the test uses nmodes = 400 for speed (Beyn time about 7 s).
# functions to test: compute_spectrum, _construct_matrices_multi_k_taylor(::BarrierBIMSolver)
@testset "Beyn high k (barrier CFIE, GlobalCornerGrading, Taylor) - Rectangle with barrier - k near 100" begin
    a, b, h = 1.0, 0.8, 0.9
    billiard = RectangleBarrierBilliard(h / (2b); a, b)
    sc = 8.0
    cs = CombinedFieldIntegralEquationSolver(sc, billiard; min_pts=64, grading=GlobalCornerGrading(kressq=2))
    kernel = BarrierBIMSolver(cs; barrier_pts_scaling_factor=sc)
    k1, k2 = 100.0, 100.12
    data = high_k_beyn_spectrum(kernel, billiard, k1, k2)
    ks = sort(real.(data.k))
    odd_ref = barrier_rectangle_spectrum(a, b, h, k1, k2; sector=:odd)
    even_ref = barrier_rectangle_spectrum(a, b, h, k1, k2; sector=:even, nmodes=400)
    @test length(odd_ref) == 2
    @test length(even_ref) == 3
    @test length(ks) == 5
    @test all(data.ten .< HIGH_K_TENSION_TOL)
    @test all(abs.(data.k_im) .< BARRIER_BEYN_IMAG_TOL)
    @test all(k1 .<= ks .<= k2)
    for (ref, tol) in ((odd_ref, BARRIER_BEYN_ODD_ATOL), (even_ref, BARRIER_BEYN_EVEN_ATOL))
        for kr in ref
            close = filter(k -> abs(k - kr) < 0.004, ks)
            @test length(close) == 1
            @test isapprox(only(close), kr; atol=tol)
        end
    end
end
