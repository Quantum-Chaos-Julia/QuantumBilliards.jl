# Public API surface used by downstream packages (QCData.jl QuantumBilliards extension):
# each name must be public, defined, and documented.

@testset "Public API - names used by downstream extensions" begin
    names = (:boundary_coords, :get_boundary_curves_with_ignored,
             :weyl_inputs, :boundary_orbits, :debroglie_grid_size, :outer_perimeter)
    for n in names
        @testset "$n" begin
            @test Base.ispublic(QuantumBilliards, n)
            @test isdefined(QuantumBilliards, n)
            @test Base.Docs.hasdoc(QuantumBilliards, n)
        end
    end
    @test Base.isexported(QuantumBilliards, :boundary_coords)
    @test Base.isexported(QuantumBilliards, :get_boundary_curves_with_ignored)
end
