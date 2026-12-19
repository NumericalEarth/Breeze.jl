include(joinpath(@__DIR__, "setup.jl"))

using Breeze
using Breeze.HydrostaticEquations: spectral_column_grid
using Breeze.PressureLevelDiscretization: PressureLevelVerticalDiscretization
using Breeze.Microphysics.PredictedParticleProperties: PredictedParticlePropertiesMicrophysics
using Oceananigans
using Oceananigans.TimeSteppers: time_step!, update_state!
using SpeedyWeather: SpeedyWeather
using Test

# P3 on the spectral HydrostaticDynamics with the semi-Lagrangian stepper. The scheme runs through the generic
# microphysics interface (`src/Microphysics/PredictedParticleProperties/hydrostatic_p3.jl`): its nine prognostic
# densities (cloud liquid, rain, ice, liquid on ice, their numbers, the rime mass and volume) are transported and
# sediment, and what leaves through the ground enters the ledger of the dynamics.

const FT = Oceananigans.defaults.FloatType
const σ_faces = collect(range(1, 0, length = 9))

HE = Breeze.HydrostaticEquations
BreezeSpeedyWeatherExt = Base.get_extension(Breeze, :BreezeSpeedyWeatherExt)

grid = spectral_column_grid(CPU(), FT; truncation = 21,
                            z = PressureLevelVerticalDiscretization(zero(σ_faces), σ_faces))
N, _, Nz = size(grid)
area = [grid.Azᶜᶜᵃ[i, 1] for i in 1:N]
Δσ = reshape(σ_faces[1:end-1] .- σ_faces[2:end], 1, 1, Nz)

function p3_model()
    formulation = LiquidIcePotentialTemperatureFormulation(exner_exponent = DryExponent())
    return AtmosphereModel(grid; dynamics = HydrostaticDynamics(discretization = SpectralTransform(), surface_pressure = 1e5),
                           coriolis = nothing, microphysics = PredictedParticlePropertiesMicrophysics(FT), formulation,
                           advection = BreezeSpeedyWeatherExt.SemiLagrangian())
end

# A zonal flow with waves and water that condenses
function set_moist_flow!(model)
    dynamics = model.dynamics
    set!(model; pˢ = 1e5, θ = 300)
    p = Array(interior(dynamics.pressure))
    Π = Array(interior(dynamics.exner_function))
    λ = reshape([model.grid.λᶜᶜᵃ[i, 1] for i in 1:N], N, 1, 1)
    φ = reshape([model.grid.φᶜᶜᵃ[i, 1] for i in 1:N], N, 1, 1)
    T = max.(288 .* (p ./ 1e5) .^ 0.19, 210) .+ 2 .* cosd.(φ) .^ 2 .* cosd.(λ)
    u = 20 .* cosd.(φ) .* ones(1, 1, Nz) .+ 3 .* sind.(3 .* λ) .* cosd.(φ) .^ 2
    set!(model; u, v = 0, θ = T ./ Π, qᵗ = 2e-2 .* (p ./ 1e5) .^ 2 .* (1 .+ cosd.(φ) .* sind.(2 .* λ) ./ 2))
    return nothing
end

@testset "P3 on HydrostaticDynamics with the semi-Lagrangian stepper" begin
    model = p3_model()
    dynamics = model.dynamics
    @test HE.supports_hydrostatic_dynamics(model.microphysics)
    @test issubset([:ρqᶜˡ, :ρqʳ, :ρqⁱ, :ρqʷⁱ, :ρnʳ, :ρnⁱ, :ρqᶠ, :ρbᶠ], keys(model.microphysical_fields))

    ρ = dynamics.density
    pˢ = dynamics.surface_pressure
    g = model.thermodynamic_constants.gravitational_acceleration
    set_moist_flow!(model)
    update_state!(model)

    layer_mass() = Δσ .* interior(pˢ) ./ g
    mass(ρc) = sum(ρc ./ interior(ρ) .* layer_mass() .* area)
    water() = mass(sum(interior(ρq) for ρq in HE.water_densities(model)))
    fallen() = sum(interior(dynamics.moisture.ledger.surface_rain) .* area)
    W₀ = water()

    for _ in 1:24
        time_step!(model, 600)
    end

    μ = model.microphysical_fields
    @test all(isfinite, interior(model.temperature))
    @test all(isfinite, interior(pˢ))
    for name in (:ρqᶜˡ, :ρqʳ, :ρqⁱ, :ρqʷⁱ, :ρnʳ, :ρnⁱ, :ρqᶠ, :ρbᶠ)
        @test all(isfinite, interior(μ[name]))
    end
    @test maximum(interior(μ.ρqᶜˡ)) > 0                              # it has condensed
    # no negative masses
    for name in (:ρqᶜˡ, :ρqʳ, :ρqⁱ, :ρqʷⁱ)
        @test minimum(interior(μ[name])) ≥ 0
    end
    # the total water, with what fell through the ground, is kept
    @test abs((water() + fallen()) / W₀ - 1) < 1e-9
end
