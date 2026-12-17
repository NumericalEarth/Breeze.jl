include(joinpath(@__DIR__, "setup.jl"))

#####
##### Rain falling at the explicit limit of adaptive implicit vertical advection in air that the
##### microphysics has set moving, under :SSPMIS43: a box of rain with sharp edges in dry air, in which
##### evaporation cools the air within a step. The stage's correction mass flux then adds a vertical
##### Courant number of about 0.08 over Δt / C to the explicit fraction of the fall.
#####
##### With the explicit fraction limited to its `cfl` alone, `cfl = 0.25` took the outflow of a cell
##### above the box to a Courant number of 0.34, beyond the 5/18 a bounds-preserving WENO guarantees,
##### and the fourth stage of the first step left that cell at -1.2e-10 kg m⁻³ from 4.4e-8.
#####

using Breeze
using CloudMicrophysics
using Oceananigans
using Oceananigans.Advection: AdaptiveVerticallyImplicitDiscretization
using Test

BreezeCloudMicrophysicsExt = Base.get_extension(Breeze, :BreezeCloudMicrophysicsExt)
using .BreezeCloudMicrophysicsExt: OneMomentCloudMicrophysics

function rain_box(; coefficients = :SSPMIS43, cfl = 0.25)
    FT = Float64
    grid = RectilinearGrid(default_arch, FT; size = (16, 40), halo = (5, 5), x = (0, 160e3), z = (0, 10e3),
                           topology = (Periodic, Flat, Bounded))
    θᵣ(z) = 300 * exp(1.2e-5 * z)
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(FT); reference_potential_temperature = θᵣ)
    microphysics = OneMomentCloudMicrophysics(FT; cloud_formation = SaturationAdjustment(FT; equilibrium = WarmPhaseEquilibrium()))
    water() = WENO(FT; order = 5, bounds = (0, 1), time_discretization = AdaptiveVerticallyImplicitDiscretization(FT; cfl))

    model = AtmosphereModel(grid; dynamics, microphysics, momentum_advection = WENO(FT; order = 5),
                            scalar_advection = (ρθ = WENO(FT; order = 5), ρqᵉ = water(), ρqʳ = water()),
                            timestepper = :MultirateInfinitesimalStep, timestepper_kwargs = (; coefficients))

    set!(model; θ = (x, z) -> θᵣ(z), ρ = Breeze.HydrostaticallyBalancedDensity(), qᵗ = (x, z) -> 1e-4)
    set!(model; qʳ = (x, z) -> (40e3 ≤ x ≤ 100e3) & (3000 ≤ z ≤ 6000) ? 1e-3 : 0.0)
    return model
end

@testset "The explicit fraction leaves room for the transport it does not limit [cfl = $cfl]" for cfl in (0.25, 0.3)
    model = rain_box(; cfl)
    Δt = 300
    ρqʳ = model.microphysical_fields.ρqʳ
    ρqᵉ = model.moisture_density

    lowest_rain = Inf
    lowest_moisture = Inf
    largest_rain = 0.0

    for _ in 1:6
        time_step!(model, Δt)
        lowest_rain = min(lowest_rain, minimum(ρqʳ))
        lowest_moisture = min(lowest_moisture, minimum(ρqᵉ))
        largest_rain = max(largest_rain, maximum(ρqʳ))
    end

    # Rain was present, and no value is below the round-off of the largest one
    @test largest_rain > 1e-4
    @test lowest_rain ≥ -64 * eps(Float64) * largest_rain
    @test lowest_moisture > 0
end
