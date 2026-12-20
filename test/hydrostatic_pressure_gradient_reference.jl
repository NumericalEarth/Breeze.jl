using Breeze
using Oceananigans
using Oceananigans.TimeSteppers: update_state!
using Test

include("hydrostatic_moist_utils.jl")

using Breeze.HydrostaticEquations: StandardAtmosphereReference, reference_potential_temperature,
                                   reference_potential_temperature_derivative, reference_geopotential,
                                   materialize_pressure_gradient_reference, layer_exner_function
using Breeze.HydrostaticEquations: VerletSubsteps
using Breeze.Microphysics: InstantaneousPrecipitation, MixedPhaseEquilibrium
using Breeze.Thermodynamics: dry_air_gas_constant, vapor_gas_constant
using Breeze.PressureLevelDiscretization: PressureLevelVerticalDiscretization

#####
##### A standard atmosphere subtracted from the pressure-gradient force
#####

@testset "StandardAtmosphereReference is in hydrostatic balance" begin
    constants = ThermodynamicConstants()
    grid = RectilinearGrid(CPU(), Float64; size=1, x=0, y=0, z=(0, 1), topology=(Flat, Flat, Bounded))
    reference = materialize_pressure_gradient_reference(StandardAtmosphereReference(), grid, constants)
    cᵖᵈ = constants.dry_air.heat_capacity
    g = constants.gravitational_acceleration

    # dΦʳ/dΠ = - cᵖᵈ θʳ and dθʳ/dΠ, by centered differences, in the troposphere and the stratosphere
    for Π in (0.98, 0.8, 0.6, 0.45, 0.3)
        δ = 1e-6
        dΦdΠ = (reference_geopotential(reference, Π + δ) - reference_geopotential(reference, Π - δ)) / 2δ
        dθdΠ = (reference_potential_temperature(reference, Π + δ) - reference_potential_temperature(reference, Π - δ)) / 2δ
        @test dΦdΠ ≈ - cᵖᵈ * reference_potential_temperature(reference, Π) rtol = 1e-8
        @test reference_potential_temperature_derivative(reference, Π) ≈ dθdΠ rtol = 1e-6
    end

    # T = θʳ Π is 288 K at the standard pressure, falls by Γ per meter of Φʳ / g, and is 216.65 K above
    @test reference_potential_temperature(reference, 1.0) ≈ 288
    Π = 0.9
    T = reference_potential_temperature(reference, Π) * Π
    @test 288 - T ≈ 0.0065 * reference_geopotential(reference, Π) / g rtol = 1e-12
    @test reference_potential_temperature(reference, 0.3) * 0.3 ≈ 216.65
    # Φʳ is continuous at the tropopause
    Πᵗ = reference.tropopause_exner_function
    @test reference_geopotential(reference, Πᵗ * (1 + 1e-12)) ≈ reference_geopotential(reference, Πᵗ * (1 - 1e-12)) rtol = 1e-9
end

#####
##### A moist resting atmosphere over a mountain, on a PressureLevelGrid
#####
#
# Two moist resting states (vapor q₀ (p / p₀)⁴, unsaturated) over a 2 km mountain. Their
# pressure-gradient force vanishes in the continuous equations, so its discrete value is the error.
#
# (1) The reference itself, set at the model's own layer Exner functions Πᵏ: θᵨ = θʳ(Πᵏ) in every
#     layer, under the surface pressure with Φʳ(Πˢ) = Φˢ. Then θᵨ - θʳ = 0 exactly, and Φ - Φʳ is the
#     model's hydrostatic integral of θᵨ - θʳ = 0 from Φˢ - Φʳ(Πˢ) = 0, so the force with the reference
#     is zero up to rounding: terms of size cᵖᵈ θ Π ~ 3e5 m² s⁻² differenced over Δx = 1e5 m with a
#     relative rounding of a few eps(Float64) leave ~ 3e5 × 1e-15 / 1e5 ~ 3e-15 m s⁻². Without the
#     reference the force is the truncation error of the two-term form for a stratified state,
#     ~ 1e-5 m s⁻², so the reduction is at least 1e6, far beyond the factor 10 required here.
# (2) A standard atmosphere that is not the reference (288.15 K at the ground; the reference is
#     288 K) in moist hydrostatic balance with the terrain: the force reads the small departure
#     θᵨ - θʳ, and the error falls by the factor recorded, which is not gated.

const reference_rounding_bound = 1e-13   # m s⁻²: above the ~3e-15 of rounding derived above
const reference_error_reduction = 10

function resting_mountain_model(; pressure_gradient_reference = nothing, state = :reference,
                                  timestepper = :SSPRungeKutta3, Nx = 32, Nz = 20, top_pressure = 2e3, p₀ = 1e5)
    η = range(1, top_pressure / p₀, length = Nz + 1)
    B = [max(0, (e - 0.2) / 0.8)^1.5 for e in η]
    A = [e * p₀ - b * p₀ for (e, b) in zip(η, B)]
    A[1] = 0; B[1] = 1; B[end] = 0; A[end] = top_pressure

    grid = RectilinearGrid(CPU(), Float64; size = (Nx, Nz), x = (0, 3.2e6), z = PressureLevelVerticalDiscretization(A, B),
                           topology = (Periodic, Flat, Bounded))

    constants = ThermodynamicConstants()
    g = constants.gravitational_acceleration
    Rᵈ, Rᵛ = dry_air_gas_constant(constants), vapor_gas_constant(constants)
    cᵖᵈ = constants.dry_air.heat_capacity
    κ = Rᵈ / cᵖᵈ
    mountain(x) = g * 2000 * exp(-((x - 1.6e6) / 3e5)^2)
    vapor(p) = 0.006 * (p / p₀)^4
    vapor_factor(p) = 1 + vapor(p) * (Rᵛ / Rᵈ - 1)

    reference = materialize_pressure_gradient_reference(StandardAtmosphereReference(), grid, constants)
    if state == :reference
        # Φʳ(Πˢ) = Φˢ in the troposphere (anonymous functions: named local functions in the two
        # branches would be the same function): Πˢ = (1 - a Φˢ / (cᵖᵈ T₀))^(1 / a)
        a, T₀ = reference.exponent, reference.surface_temperature
        surface_pressure = x -> p₀ * (1 - a * mountain(x) / (cᵖᵈ * T₀))^(1 / (a * κ))
        density_potential_temperature = Π -> reference_potential_temperature(reference, Π)
    else
        T₀, Γ, Tˢ = 288.15, 0.0065, 216.65
        standard = Π -> max(T₀ * Π^(cᵖᵈ * Γ / g), Tˢ) / Π * vapor_factor(p₀ * Π^(1 / κ))
        density_potential_temperature = standard
        # The geopotential of this moist atmosphere at Πₙ from 1 down, by the trapezoidal rule
        Πₙ = range(1, 0.8, length = 20001)
        θᵨₙ = standard.(Πₙ)
        Φₙ = cumsum([0; [cᵖᵈ * (θᵨₙ[n] + θᵨₙ[n+1]) / 2 * (Πₙ[n] - Πₙ[n+1]) for n in 1:length(Πₙ)-1]])
        surface_pressure = x -> begin
            n = clamp(searchsortedlast(Φₙ, mountain(x)), 1, length(Φₙ) - 1)
            w = (mountain(x) - Φₙ[n]) / (Φₙ[n+1] - Φₙ[n])
            p₀ * ((1 - w) * Πₙ[n] + w * Πₙ[n+1])^(1 / κ)
        end
    end

    microphysics = InstantaneousPrecipitation(Float64; equilibrium = MixedPhaseEquilibrium(Float64))
    dynamics = HydrostaticDynamics(; surface_geopotential = mountain, pressure_gradient_reference)
    timestepper_kwargs = timestepper == :SSPRungeKutta3 ? (;) :
        (; tableau = :MIS3C, inner_solver = VerletSubsteps(), moist_gravity_wave_operator = true)
    model = AtmosphereModel(grid; dynamics, microphysics, timestepper, timestepper_kwargs,
                            thermodynamic_constants = constants,
                            formulation = moist_formulation(), momentum_advection = VectorInvariant())

    # The layer Exner functions of the model for each column, from the formula of its column diagnostics
    x = xnodes(grid, Center())
    Π = zeros(Nx, 1, Nz)
    p = zeros(Nx, 1, Nz)
    for i in 1:Nx, k in 1:Nz
        pˢ = surface_pressure(x[i])
        p⁻, p⁺ = A[k] + B[k] * pˢ, A[k+1] + B[k+1] * pˢ
        Π[i, 1, k] = layer_exner_function(p⁻, (p⁻ / p₀)^κ, p⁺, (p⁺ / p₀)^κ, p⁻ - p⁺, κ)
        p[i, 1, k] = p₀ * Π[i, 1, k]^(1 / κ)
    end

    # θ such that θᵨ = ϑ θ is the state's θᵨ(Πᵏ), with ϑ the model's own factor: iterated to rounding
    θᵨ = density_potential_temperature.(Π)
    qᵗ = vapor.(p)
    θ = θᵨ ./ vapor_factor.(p)
    for _ in 1:3
        set!(model; pˢ = surface_pressure, θ, qᵗ)
        θ .*= θᵨ ./ Array(interior(model.dynamics.moisture.density_potential_temperature))
    end
    set!(model; pˢ = surface_pressure, θ, qᵗ)

    return model
end

# Steps within the stability limit of each scheme: about 300 m s⁻¹ gravity waves on Δx = 100 km
time_step(timestepper) = timestepper == :SSPRungeKutta3 ? 200 : 600

surface_pressure_spread(model) = (pˢ = Array(interior(model.dynamics.surface_pressure)); maximum(pˢ) - minimum(pˢ))
condensate(model) = maximum(Array(interior(model.microphysical_fields.radiative_cloud_liquid)) .+
                            Array(interior(model.microphysical_fields.radiative_cloud_ice)))

@testset "Moist rest over a mountain: the reference cancels [$timestepper]" for timestepper in
        (:SSPRungeKutta3, :GravityWaveMultirateInfinitesimalStep)

    Δt = time_step(timestepper)
    reference = StandardAtmosphereReference()

    for state in (:reference, :standard)
        without = resting_mountain_model(; timestepper, state)
        with = resting_mountain_model(; timestepper, state, pressure_gradient_reference = reference)

        @test surface_pressure_spread(without) > 1e4 # the terrain is felt
        @test maximum(Array(interior(without.microphysical_fields.qᵛ))) > 1e-3 # moist

        update_state!(without)
        update_state!(with)
        @test condensate(without) == 0 # unsaturated: no condensate, so the state is at rest
        error_without = max_abs(without.timestepper.Gⁿ.u)
        error_with = max_abs(with.timestepper.Gⁿ.u)
        @info "$state state, first-step |∂ₜu| [$timestepper]: $error_without m s⁻² without the reference, $error_with with"

        for _ in 1:20
            time_step!(without, Δt)
            time_step!(with, Δt)
        end
        u_without, u_with = max_abs(without.velocities.u), max_abs(with.velocities.u)
        @info "$state state, max |u| after 20 steps of $Δt s [$timestepper]: $u_without m s⁻¹ without the reference, $u_with with"

        if state == :reference
            @test error_with < reference_rounding_bound
            @test error_with < error_without / reference_error_reduction
            @test u_with < u_without / reference_error_reduction
        end
    end
end

@testset "Without a reference the dynamics is unchanged, bit for bit [$timestepper]" for timestepper in
        (:SSPRungeKutta3, :GravityWaveMultirateInfinitesimalStep)

    Δt = time_step(timestepper)
    default = resting_mountain_model(; timestepper)
    explicit = resting_mountain_model(; timestepper, pressure_gradient_reference = nothing)
    @test isnothing(default.dynamics.pressure_gradient_reference)

    for _ in 1:5
        time_step!(default, Δt)
        time_step!(explicit, Δt)
    end
    for name in (:u, :v)
        @test Array(interior(default.velocities[name])) == Array(interior(explicit.velocities[name]))
    end
    @test Array(interior(default.dynamics.surface_pressure)) == Array(interior(explicit.dynamics.surface_pressure))
end
