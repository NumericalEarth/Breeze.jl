include(joinpath(@__DIR__, "setup.jl"))

using Test
using Breeze
using Breeze.Microphysics.PredictedParticleProperties: CloudDroplets
using Oceananigans
using Oceananigans.Fields: interior

const PPP = Breeze.Microphysics.PredictedParticleProperties

function cloud_sedimentation_test_model(FT, cloud)
    grid = RectilinearGrid(default_arch, FT; size = 8, z = (0, 800), topology = (Flat, Flat, Bounded))
    model = AtmosphereModel(grid; microphysics = P3Microphysics(FT; cloud))
    cloud_profile(z) = ifelse(z > 400, FT(1e-3), zero(FT))
    set!(model; θ = 285, qᵛ = 0.005, qᶜˡ = cloud_profile, enforce_mass_conservation = false)
    return model
end

@testset "P3 cloud sedimentation switch [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT

    @test CloudDroplets(FT).sedimentation
    @test !CloudDroplets(FT; sedimentation = false).sedimentation

    # Kernel: with sedimentation off, both Stokes velocities vanish.
    p3_off = P3Microphysics(FT; cloud = CloudDroplets(FT; sedimentation = false))
    p3_on = P3Microphysics(FT)
    constants = ThermodynamicConstants(FT)
    qᶜˡ, ρ, ν, μᶜˡ, λᶜˡ = FT(5e-4), FT(1), FT(1.5e-5), FT(8), FT(5e5)
    off = PPP.cloud_terminal_velocities(p3_off, qᶜˡ, ρ, ν, μᶜˡ, λᶜˡ, constants)
    on = PPP.cloud_terminal_velocities(p3_on, qᶜˡ, ρ, ν, μᶜˡ, λᶜˡ, constants)
    @test off.mass_weighted == 0
    @test off.number_weighted == 0
    @test on.mass_weighted > 0
    @test on.number_weighted > 0

    # Model: switched off, the cloud fall speeds (hence the sedimentation flux ρ qᶜˡ wᶜˡ)
    # are zero; the default equals sedimentation = true bit for bit.
    models = (default = cloud_sedimentation_test_model(FT, CloudDroplets(FT)),
              on = cloud_sedimentation_test_model(FT, CloudDroplets(FT; sedimentation = true)),
              off = cloud_sedimentation_test_model(FT, CloudDroplets(FT; sedimentation = false)))
    for model in models, _ in 1:3
        time_step!(model, 1)
    end

    wᶜˡ_off = Array(interior(models.off.microphysical_fields.wᶜˡ))
    wⁿᶜˡ_off = Array(interior(models.off.microphysical_fields.wⁿᶜˡ))
    @test all(wᶜˡ_off .== 0)
    @test all(wⁿᶜˡ_off .== 0)
    @test any(Array(interior(models.default.microphysical_fields.wᶜˡ)) .!= 0)

    for name in keys(models.default.microphysical_fields)
        @test Array(interior(models.default.microphysical_fields[name])) ==
              Array(interior(models.on.microphysical_fields[name]))
    end
end
