include(joinpath(@__DIR__, "setup.jl"))

#####
##### TKEBasedTurbulenceClosure (MoistStaticStability by default) with CompressibleDynamics, the default
##### multirate infinitesimal stepper, bounded WENO5 water and one-moment warm rain: a heated, sheared,
##### moist box steps without non-finite values or negative water.
#####

using Breeze
using CloudMicrophysics
using Oceananigans
using Oceananigans.Units
using Test

BreezeCloudMicrophysicsExt = Base.get_extension(Breeze, :BreezeCloudMicrophysicsExt)
using .BreezeCloudMicrophysicsExt: OneMomentCloudMicrophysics

@testset "TKE closure with compressible MIS dynamics and one-moment rain" begin
    FT = Float64
    grid = RectilinearGrid(default_arch, FT; size=(8, 8, 20), halo=(5, 5, 5), x=(0, 8e3), y=(0, 8e3), z=(0, 4e3),
                           topology=(Periodic, Periodic, Bounded))
    θᵣ(z) = 300 + 3e-3 * max(z - 1000, 0)
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(FT); reference_potential_temperature=θᵣ)
    microphysics = OneMomentCloudMicrophysics(FT; cloud_formation=SaturationAdjustment(FT; equilibrium=WarmPhaseEquilibrium()))
    water = WENO(FT; order=5, bounds=(0, 1))
    boundary_conditions = (; ρθ = FieldBoundaryConditions(bottom=FluxBoundaryCondition(0.3)))
    model = AtmosphereModel(grid; dynamics, microphysics, boundary_conditions, closure=TKEBasedTurbulenceClosure(),
                            momentum_advection=WENO(FT; order=5),
                            scalar_advection=(ρθ=WENO(FT; order=5), ρqᵉ=water, ρqʳ=water),
                            timestepper=:MultirateInfinitesimalStep)

    set!(model; θ=(x, y, z) -> θᵣ(z) + 0.1 * sin(2π * x / 8e3), u=(x, y, z) -> 5 * z / 4e3,
         ρ=Breeze.HydrostaticallyBalancedDensity(), qᵗ=(x, y, z) -> 0.006 * exp(-z / 1500))

    for _ in 1:10
        time_step!(model, 10)
    end

    e = model.tracers.ρe
    @test all(isfinite, interior(e))
    @test all(isfinite, interior(model.momentum.ρu))
    @test minimum(model.moisture_density) ≥ 0
    @test minimum(model.microphysical_fields.ρqʳ) ≥ 0
end
