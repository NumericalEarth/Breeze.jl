include(joinpath(@__DIR__, "setup.jl"))

using Breeze
using Breeze.HydrostaticEquations: spectral_column_grid
using Breeze.PressureLevelDiscretization: PressureLevelVerticalDiscretization
using Oceananigans
using Oceananigans.Operators: Δzᶜᶜᶜ
using Oceananigans.TimeSteppers: time_step!, update_state!
using SpeedyWeather: SpeedyWeather
using CloudMicrophysics: CloudMicrophysics
using Test

# The mixed-phase one-moment scheme on the native σ grid of HydrostaticDynamics(discretization = SpectralTransform()). The σ grid's vertical
# coordinate is a label and its densities are masses per unit area and unit label; the scheme evaluates its
# rates and fall speeds at the density of the air, ρᵐ = p / (Rᵐ T), and its condensate falls through the
# physical depth of every layer, Δp / (g ρᵐ) = ρ Δσ / ρᵐ.

const FT = Oceananigans.defaults.FloatType
const σ_faces = range(1, 0, length = 9)

grid = spectral_column_grid(CPU(), FT; truncation = 31, σ_faces)
N, _, Nz = size(grid)
area = [grid.Azᶜᶜᵃ[i, 1] for i in 1:N]
Δσ = reshape(σ_faces[1:end-1] .- σ_faces[2:end], 1, 1, Nz)

HE = Breeze.HydrostaticEquations
AM = Breeze.AtmosphereModels
BreezeCloudMicrophysicsExt = Base.get_extension(Breeze, :BreezeCloudMicrophysicsExt)
BreezeSpeedyWeatherExt = Base.get_extension(Breeze, :BreezeSpeedyWeatherExt)

mixed_phase_one_moment() =
    BreezeCloudMicrophysicsExt.OneMomentCloudMicrophysics(FT;
        cloud_formation = SaturationAdjustment(FT; equilibrium = Breeze.Microphysics.MixedPhaseEquilibrium(FT)))

function sigma_one_moment_model(column_grid = grid; timestepper = :ExponentialMultirateInfinitesimalStep, tracers = ())
    formulation = LiquidIcePotentialTemperatureFormulation(exner_exponent = DryExponent())
    return AtmosphereModel(column_grid; dynamics = HydrostaticDynamics(discretization = SpectralTransform(), surface_pressure = 1e5),
                           coriolis = nothing, microphysics = mixed_phase_one_moment(), formulation, timestepper, tracers)
end

# A zonal flow with waves and water that condenses and rains
function set_raining_flow!(model)
    dynamics = model.dynamics
    set!(model; pˢ = 1e5, θ = 300)
    p = Array(interior(dynamics.pressure))
    Π = Array(interior(dynamics.exner_function))
    λ = reshape([model.grid.λᶜᶜᵃ[i, 1] for i in 1:N], N, 1, 1)
    φ = reshape([model.grid.φᶜᶜᵃ[i, 1] for i in 1:N], N, 1, 1)
    T = max.(288 .* (p ./ 1e5) .^ 0.19, 210) .+ 2 .* cosd.(φ) .^ 2 .* cosd.(λ)
    u = 20 .* cosd.(φ) .* ones(1, 1, Nz) .+ 3 .* sind.(3 .* λ) .* cosd.(φ) .^ 2
    set!(model; u, v = 0, θ = T ./ Π, qᵗ = 2e-2 .* (p ./ 1e5) .^ 2 .* (1 .+ cosd.(φ) .* sind.(2 .* λ) ./ 2))
    return (; p, λ, φ)
end

@testset "One-moment microphysics on the σ grid: the density of the air and the depth of the layers" begin
    model = sigma_one_moment_model()
    dynamics = model.dynamics
    constants = model.thermodynamic_constants
    g = constants.gravitational_acceleration
    @test !HE.unsupported_label_grid_microphysics(model)
    @test HE.air_density_microphysics(model.microphysics)
    @test HE.label_grid_microphysics(dynamics)
    @test !HE.label_grid_microphysics(nothing)
    @test !HE.air_density_microphysics(nothing)

    set_raining_flow!(model)
    ρ = Array(interior(dynamics.density))
    p = Array(interior(dynamics.pressure))
    T = Array(interior(model.temperature))
    μ = model.microphysical_fields
    qᵛ, qˡ, qⁱ = Array(interior(μ.qᵛ)), Array(interior(μ.qˡ)), Array(interior(μ.qⁱ))
    @test maximum(qˡ) > 0  # it is cloudy

    # The density of the air: p / (Rᵐ T), and not the density of the label coordinate, pˢ / g
    air = HE.sedimentation_air_state(model)
    ρᵐ = [Breeze.Thermodynamics.density(T[i, 1, k], p[i, 1, k],
                                        Breeze.Thermodynamics.MoistureMassFractions(qᵛ[i, 1, k], qˡ[i, 1, k], qⁱ[i, 1, k]), constants)
          for i in 1:N, _ in 1:1, k in 1:Nz]
    @test maximum(abs, ρ .- 1e5 / g) < 1e-6 * 1e5 / g
    @test 0.05 < minimum(ρᵐ) < maximum(ρᵐ) < 1.4

    # The physical depth of a layer: Δp / (g ρᵐ), close to the thickness of its geopotential
    Δzᵐ = [HE.sedimentation_layer_depth(i, 1, k, grid, dynamics.density, air) for i in 1:N, _ in 1:1, k in 1:Nz]
    Δp = Δσ .* Array(interior(dynamics.surface_pressure))
    @test maximum(abs, Δzᵐ ./ (Δp ./ (g .* ρᵐ)) .- 1) < 1e-12
    θᵨ = dynamics.moisture.density_potential_temperature
    Πᶠ = dynamics.interface_exner_function
    cᵖᵈ = constants.dry_air.heat_capacity
    ΔΦ = [HE.physical_layer_depth(i, 1, k, θᵨ, Πᶠ, cᵖᵈ, g) for i in 1:N, _ in 1:1, k in 1:Nz]
    @test maximum(abs, Δzᵐ[:, :, 1:Nz-1] ./ ΔΦ[:, :, 1:Nz-1] .- 1) < 0.05  # the top layer reaches σ = 0

    # On a pressure-level grid both are those of the grid
    z = PressureLevelVerticalDiscretization(200 .* (1 .- collect(σ_faces)), collect(σ_faces))
    pressure_grid = spectral_column_grid(CPU(), FT; truncation = 31, z)
    pressure_model = sigma_one_moment_model(pressure_grid)
    set_raining_flow!(pressure_model)
    pressure_air = HE.sedimentation_air_state(pressure_model)
    ρᴾ = pressure_model.dynamics.density
    @test all(HE.sedimentation_layer_depth(i, 1, k, pressure_grid, ρᴾ, pressure_air) === Δzᶜᶜᶜ(i, 1, k, pressure_grid)
              for i in 1:N, k in 1:Nz)
    @test AM.microphysical_air_density(1, 1, 1, pressure_grid, pressure_model.dynamics, 0.7, nothing, nothing) === 0.7
    # and on any other dynamics the default is the density of the dynamics
    @test AM.microphysical_air_density(1, 1, 1, grid, nothing, 0.7, nothing, nothing) === 0.7
end

# Rain and snow fall through an isothermal atmosphere at rest on the σ grid, with the sedimentation of the
# stages alone (no source): no temperature changes, nothing moves, the surface pressure drops by the weight
# of what reached the ground, and a tracer of the dry air keeps its mass per unit area
@testset "Rain and snow fall through isothermal air on the σ grid [$species, $timestepper]" for species in (:rain, :snow),
        timestepper in (:SSPRungeKutta3, :ExponentialMultirateInfinitesimalStep)

    default = BreezeSpeedyWeatherExt.STAGE_MICROPHYSICS[]
    BreezeSpeedyWeatherExt.STAGE_MICROPHYSICS[] = :sedimentation
    try
        model = sigma_one_moment_model(; timestepper, tracers = (:c,))
        dynamics = model.dynamics
        constants = model.thermodynamic_constants
        g = constants.gravitational_acceleration
        pˢ = dynamics.surface_pressure
        ρ = dynamics.density
        μ = model.microphysical_fields

        T₀ = 280
        qᵛ = 1e-4
        qᶠ = 1e-3
        set!(model; pˢ = 1e5, θ = 300)
        Π = Array(interior(dynamics.exner_function))
        falling = zeros(FT, N, 1, Nz)
        falling[:, :, 5:6] .= qᶠ
        qˡ = species === :rain ? falling : zero(falling)
        qⁱ = species === :snow ? falling : zero(falling)
        θ = similar(Π)
        for k in 1:Nz, i in 1:N
            q = Breeze.Thermodynamics.MoistureMassFractions(qᵛ, qˡ[i, 1, k], qⁱ[i, 1, k])
            θ[i, 1, k] = (Breeze.Thermodynamics.mixture_heat_capacity(q, constants) * T₀ -
                          Breeze.Thermodynamics.condensate_latent_energy(q, constants)) /
                         (Breeze.Thermodynamics.vapor_equivalent_heat_capacity(q, constants) * Π[i, 1, k])
        end
        set!(model; u = 0, v = 0, θ, qᵗ = qᵛ)
        interior(model.formulation.potential_temperature_density) .= θ .* interior(ρ)
        interior(model.moisture_density) .= qᵛ .* interior(ρ)
        interior(μ.ρqʳ) .= qˡ .* interior(ρ)
        interior(μ.ρqˢⁿ) .= qⁱ .* interior(ρ)
        interior(model.tracers.c) .= interior(ρ)
        update_state!(model)

        T = model.temperature
        @test maximum(abs, interior(T) .- T₀) < 1e-6
        # The fall speed is that of the air: rain at about 5-8 m s⁻¹, snow at about 1 m s⁻¹
        w = species === :rain ? μ.wʳ : μ.wˢⁿ
        V = - minimum(interior(w))
        @test (species === :rain ? 3 : 0.3) < V < (species === :rain ? 12 : 3)

        layer_mass() = Δσ .* interior(pˢ) ./ g
        condensate() = sum((interior(μ.ρqʳ) .+ interior(μ.ρqˢⁿ)) ./ interior(ρ) .* layer_mass() .* area)
        F₀ = condensate()

        Δt = timestepper === :SSPRungeKutta3 ? 300 : 1200
        for _ in 1:(7200 ÷ Δt)
            time_step!(model, Δt)
        end

        surface_water = interior(dynamics.moisture.ledger.surface_rain)
        @test condensate() < 0.9 * F₀                      # it has fallen
        @test maximum(surface_water) > 0                   # and some of it through the ground
        @test abs(condensate() + sum(surface_water .* area) - F₀) < 1e-10 * F₀
        @test maximum(abs, interior(T) .- T₀) < 0.02
        @test maximum(abs, interior(model.velocities.u)) < 1e-3
        @test maximum(abs, interior(model.velocities.v)) < 1e-3
        @test maximum(abs, (1e5 .- interior(pˢ)) .- g .* surface_water) < 1e-6
        column_tracer = sum(interior(model.tracers.c) ./ interior(ρ) .* Δσ, dims = 3) .* interior(pˢ) ./ 1e5
        @test maximum(abs, column_tracer .- 1) < 1e-9
    finally
        BreezeSpeedyWeatherExt.STAGE_MICROPHYSICS[] = default
    end
end

# The whole scheme on the σ grid, in a flow that condenses and rains: the masses of the dry air and of the
# water with what reached the ground are kept, tracers that are uniform per unit of dry air stay uniform, and
# the mass of a tracer that is not uniform is kept. Under MIS3C, as the test of a pressure-level grid
# (the fall is once per step there; with the fall in the stages of SSPRungeKutta3 the uniform tracers
# drift by 5e-6 on the σ grid)
@testset "Mixed-phase one-moment rain on the σ grid: budgets and uniform tracers [$timestepper]" for timestepper in
        (:ExponentialMultirateInfinitesimalStep,)

    model = sigma_one_moment_model(; timestepper, tracers = (:c, :d, :e))
    dynamics = model.dynamics
    ρ = dynamics.density
    pˢ = dynamics.surface_pressure
    g = model.thermodynamic_constants.gravitational_acceleration
    (; p, λ, φ) = set_raining_flow!(model)

    dry_air() = interior(ρ) .- sum(interior(ρq) for ρq in HE.water_densities(model))
    layer_mass() = Δσ .* interior(pˢ) ./ g
    mass(ρc) = sum(ρc ./ interior(ρ) .* layer_mass() .* area)
    fallen() = sum(interior(dynamics.moisture.ledger.surface_rain) .* area)
    water() = mass(sum(interior(ρq) for ρq in HE.water_densities(model)))

    c₀, d₀ = 1e-3, 7
    interior(model.tracers.c) .= c₀ .* dry_air()
    interior(model.tracers.d) .= d₀ .* dry_air()
    interior(model.tracers.e) .= dry_air() .* (1 .+ cosd.(φ) .* sind.(2 .* λ) ./ 2) .* sqrt.(p ./ 1e5)
    update_state!(model)
    E₀, D₀, W₀ = mass(interior(model.tracers.e)), mass(dry_air()), water()

    Δt = timestepper === :SSPRungeKutta3 ? 300 : 600
    for _ in 1:(60000 ÷ Δt)
        time_step!(model, Δt)
    end

    @test all(isfinite, interior(model.temperature))
    @test maximum(interior(dynamics.moisture.ledger.surface_rain)) > 1   # it has rained, kg m⁻²
    @test maximum(interior(model.microphysical_fields.ρqˢⁿ)) > 0         # and snowed aloft
    @test maximum(abs, interior(model.tracers.c) ./ interior(ρ) ./ c₀ .- 1) > 1e-3
    @test abs(mass(dry_air()) / D₀ - 1) < 1e-12
    @test abs((water() + fallen()) / W₀ - 1) < 1e-11
    @test maximum(abs, interior(model.tracers.c) ./ dry_air() ./ c₀ .- 1) < 5e-12
    @test maximum(abs, interior(model.tracers.d) ./ dry_air() ./ d₀ .- 1) < 5e-12
    @test abs(mass(interior(model.tracers.e)) / E₀ - 1) < 1e-9
    @test minimum(interior(model.microphysical_fields.ρqʳ)) ≥ 0
    @test minimum(interior(model.microphysical_fields.ρqˢⁿ)) ≥ 0
end

# The σ grid and a pressure-level grid with a model top at 1 Pa hold the same atmosphere: rain on one falls as
# on the other
@testset "Rain on the σ grid and on a pressure-level grid" begin
    rain = map((grid, spectral_column_grid(CPU(), FT; truncation = 31,
                                           z = PressureLevelVerticalDiscretization(1 .* (1 .- collect(σ_faces)), collect(σ_faces))))) do column_grid
        model = sigma_one_moment_model(column_grid)
        set_raining_flow!(model)
        for _ in 1:50
            time_step!(model, 600)
        end
        Array(interior(model.dynamics.moisture.ledger.surface_rain))
    end
    σ_rain, pressure_rain = rain
    @test maximum(σ_rain) > 1
    @test abs(sum(σ_rain .* area) / sum(pressure_rain .* area) - 1) < 1e-2
    @test maximum(abs, σ_rain .- pressure_rain) < 0.05 * maximum(pressure_rain)
end
