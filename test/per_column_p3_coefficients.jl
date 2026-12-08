include(joinpath(@__DIR__, "setup.jl"))
include(joinpath(@__DIR__, "per_column_setup.jl"))

#####
##### Per-column coefficients of SHOC's DoubleGaussian, read by P3's subgrid condensation (see `per_column_setup.jl`)
#####

@testset "Per-column closure coefficients with P3 [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT

    @testset "DoubleGaussian with ℂᵐ, P3 with AllProcesses: per column equals single columns" begin
        # The mixing time ℂᵐ, which the microphysics reads through ωᵐ, and a coefficient of the second moments vary
        # from column to column
        closure(ℂᵛ₁, ℂᵐ) = with_parameters(SimplifiedHigherOrderClosure(FT); ℂᵛ₁ = FT(ℂᵛ₁), ℂᵐ = FT(ℂᵐ))
        closures = [closure(0.5, 0.5), closure(0.9, 2.0)]

        grid = column_grid(FT, 2)
        ensemble = per_column_closure(grid, reshape(closures, 2, 1))
        sm = ensemble.subgrid_distribution.second_moments
        @test sm.ℂᵛ₁ isa PerColumnCoefficient
        @test Array(sm.ℂᵛ₁.values) == FT[0.5; 0.9;;]
        @test Array(ensemble.subgrid_distribution.ℂᵐ.values) == FT[0.5; 2.0;;]
        updated = reshape([closure(0.7, 1.0), closure(1.1, 3.0)], 2, 1)
        set_per_column_coefficients!(ensemble, updated)
        @test Array(sm.ℂᵛ₁.values) == FT[0.7; 1.1;;]
        @test Array(ensemble.subgrid_distribution.ℂᵐ.values) == FT[1.0; 3.0;;]
        @test @allowscalar all(column_closure(i, 1, ensemble) === updated[i, 1] for i in 1:2)

        condensation = SubgridCondensation(TurbulenceClosureStatistics(); processes = AllProcesses())
        microphysics = PredictedParticlePropertiesMicrophysics(FT; condensation)
        test_per_column_equals_single_columns(FT, closures; microphysics)
    end
end
