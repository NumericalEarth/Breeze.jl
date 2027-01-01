using Breeze
using Breeze: CompressibleDynamics, SplitExplicitTimeDiscretization
using Breeze.Microphysics: NonEquilibriumCloudFormation
using Oceananigans
using Oceananigans.TimeSteppers: time_step!
using Test
import CloudMicrophysics

const CMExt = Base.get_extension(Breeze, :BreezeCloudMicrophysicsExt)
include("../src/moist_convection.jl")

# Exercise the warmup, timing and host enqueue windows on a small CPU grid.
Oceananigans.defaults.FloatType = Float32
@testset "Moist convection" begin
    for case in (:flat_p3, :terrain_1m, :terrain_p3)
        dynamics = case == :flat_p3 ? nothing :
                   CompressibleDynamics(SplitExplicitTimeDiscretization(Float32; substeps=48))
        if case == :terrain_1m
            categories = CMExt.one_moment_cloud_microphysics_categories(Float32)
            cloud_formation = NonEquilibriumCloudFormation(nothing, categories.parameters.cloud.ice)
            microphysics = CMExt.OneMomentCloudMicrophysics(Float32; cloud_formation, categories)
        else
            microphysics = PredictedParticlePropertiesMicrophysics(Float32)
        end

        model = moist_convection(CPU(), Float32, (12, 12, 16), dynamics, microphysics)
        @test !isnothing(model.radiation) == (case == :terrain_p3)
        for step in 1:34
            time_step!(model, 1f0)
            @test all(isfinite, interior(model.temperature))
            @test all(f -> all(isfinite, interior(f)), values(Oceananigans.prognostic_fields(model)))
        end
    end
end
