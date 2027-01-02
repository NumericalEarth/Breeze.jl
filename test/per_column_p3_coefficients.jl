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

        condensation = SubgridCondensation(TurbulenceClosureStatistics(); processes = AllProcesses())
        microphysics = PredictedParticlePropertiesMicrophysics(FT; condensation)
        test_per_column_equals_single_columns(FT, closures; microphysics)
    end
end
