# Unit tests for the Weyl accessors of src/spectra/unfolding.jl on a barrier billiard
#   _weyl_area_length, _weyl_angles, corner_correction, weyl_law, state_at_k, k_at_state, spectral_density, k_range_for_states
# Billiard: RectangleBarrierBilliard(1.0, 0.8; h = 0.9), full frame [-1,1] x [-0.8,0.8] with a zero-width Dirichlet barrier on x = 0 (length 0.9),
#   symmetry YAxisReflection. No eigen-solves.
# Analytic inputs (complete billiard): A = 4ab = 3.2; L = outer perimeter 7.2 + both barrier faces 2h = 9.0;
#   angles: 2pi at the barrier tip, pi/2 at six places (two where the barrier meets the outer wall, four rectangle corners)
#   corner constant: tip (pi^2 - 4pi^2)/(48 pi^2) = -1/16, attachment 2 * 1/16 (two pi/2 angles), rectangle corners 4/16 -> 5/16
# fundamental_only = true: the odd sector (all-Dirichlet quadrant-like half rectangle), the barrier is invisible:
#   A = 1.6, L = 5.2, four pi/2 angles, constant 1/4
# Even sector = complete minus odd: A = 1.6, L = 9.0 - 5.2 = 3.8, constant 5/16 - 1/4 = 1/16.
# Numerical values below (counts at k = 8.8, density, k range) are observed from the formulas above and cross-checked by the identities.

using BilliardGeometry: RectangleBarrierBilliard
using QuantumBilliards: k_at_state, state_at_k, spectral_density, k_range_for_states, corner_correction, weyl_law, _weyl_area_length, _weyl_angles

const bb_b = RectangleBarrierBilliard(0.5625; a = 1.0, b = 0.8)

@testset "barrier Weyl inputs - _weyl_area_length and _weyl_angles" begin
    A, L = _weyl_area_length(bb_b, false)
    @test A ≈ 3.2
    @test L ≈ 9.0
    ang = _weyl_angles(bb_b, false)
    @test length(ang) == 7
    @test count(≈(2pi), ang) == 1
    @test count(≈(pi / 2), ang) == 6
    @test corner_correction(ang) ≈ 5 / 16

    Af, Lf = _weyl_area_length(bb_b, true)
    @test Af ≈ 1.6
    @test Lf ≈ 5.2
    angf = _weyl_angles(bb_b, true)
    @test length(angf) == 4
    @test all(≈(pi / 2), angf)
    @test corner_correction(angf) ≈ 1 / 4
end

@testset "barrier Weyl law - state_at_k, k_at_state, spectral_density, k_range_for_states" begin
    k = 8.8
    full = state_at_k(k, bb_b)
    odd = state_at_k(k, bb_b; fundamental_only=true)
    even = full - odd
    @test full ≈ (3.2 * k^2 - 9.0 * k) / (4pi) + 5 / 16
    @test odd ≈ (1.6 * k^2 - 5.2 * k) / (4pi) + 1 / 4
    @test even ≈ (1.6 * k^2 - 3.8 * k) / (4pi) + 1 / 16     # even-sector identity: A = 1.6, L = 3.8, constant 1/16
    @test full ≈ 13.7299 atol = 1e-3
    @test odd ≈ 6.4685 atol = 1e-3
    @test even ≈ 7.2614 atol = 1e-3
    @test weyl_law(k, 3.2, 9.0, _weyl_angles(bb_b, false)) ≈ full

    # k_at_state inverts state_at_k on the monotone branch
    for fo in (false, true), kk in (5.0, 8.8, 20.0)
        @test k_at_state(state_at_k(kk, bb_b; fundamental_only=fo), bb_b; fundamental_only=fo) ≈ kk atol = 1e-6
    end

    # density = dN/dk
    h = 1e-5
    @test spectral_density(k, bb_b) ≈ (2 * 3.2 * k - 9.0) / (4pi) atol = 1e-10
    @test spectral_density(k, bb_b) ≈ 3.7656 atol = 1e-3
    @test spectral_density(k, bb_b) ≈ (state_at_k(k + h, bb_b) - state_at_k(k - h, bb_b)) / 2h atol = 1e-6

    k1, k2 = k_range_for_states(bb_b, 5, 15)
    @test k1 ≈ 5.921 atol = 1e-3
    @test k2 ≈ 9.130 atol = 1e-3
    @test state_at_k(k1, bb_b) ≈ 5 atol = 1e-6
    @test state_at_k(k2, bb_b) ≈ 15 atol = 1e-6
end
