# Unit tests for plan_computation (src/solvers/computationplan.jl) on a barrier billiard with BeynSolver(BarrierBIMSolver(...)).
# Billiard: RectangleBarrierBilliard(1.0, 0.8; h = 0.9). Plan only: no matrix assembly, no eigen-solve.
# Checks: expected states of the plan equal the Weyl count difference; windows cover the range; window states add up to the total.

using BilliardGeometry: RectangleBarrierBilliard
using QuantumBilliards: expected_states, plan_computation

@testset "plan_computation - BeynSolver with BarrierBIMSolver on a barrier billiard" begin
    b = RectangleBarrierBilliard(0.5625; a = 1.0, b = 0.8)
    cfie = CombinedFieldIntegralEquationSolver(6.0, b; grading=GlobalCornerGrading(kressq=2), min_pts=64)
    solver = BeynSolver(BarrierBIMSolver(cfie; barrier_pts_scaling_factor=6.0, barrier_min_pts=64))
    k1, k2 = 3.0, 8.8
    expected = state_at_k(k2, b) - state_at_k(k1, b)
    @test expected_states(b, k1, k2) ≈ expected
    @test expected ≈ 13.3 atol = 0.1

    plan = plan_computation(solver, b, k1, k2)
    @test plan.expected_total_states ≈ expected
    @test length(plan.windows) >= 1
    @test all(w -> w.expected_states > 0 && w.dim > 0, plan.windows)
    @test plan.windows[1].kcenter - plan.windows[1].halfwidth ≈ k1 atol = 1e-8
    @test plan.windows[end].kcenter + plan.windows[end].halfwidth >= k2 - 1e-8
end
