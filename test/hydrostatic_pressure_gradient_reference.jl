using Breeze
using Oceananigans
using Oceananigans.TimeSteppers: update_state!
using Test

include("hydrostatic_moist_utils.jl")

using Breeze.HydrostaticEquations: StandardAtmosphereReference, reference_potential_temperature,
                                   reference_potential_temperature_derivative, reference_geopotential,
                                   materialize_pressure_gradient_reference
using Breeze.Microphysics: InstantaneousPrecipitation, MixedPhaseEquilibrium
using Breeze.Thermodynamics: dry_air_gas_constant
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
# A resting standard atmosphere (288.15 K, 6.5 K km⁻¹, 216.65 K above; not the reference itself)
# with water vapor q₀ (p / p₀)⁴, unsaturated, over a 2 km mountain under the surface pressure of
# that atmosphere. The pressure-gradient force of the continuous equations is zero; its discrete
# value is the error measured. With the reference the force reads the departures of θᵨ and Φ
# from the reference, which are small, so the error falls.

const reference_error_reduction = 10 # the error with the reference is below 1/10 of the error without

function resting_mountain_model(; pressure_gradient_reference = nothing, timestepper = :SSPRungeKutta3,
                                  Nx = 32, Nz = 20, top_pressure = 2e3, p₀ = 1e5)
    η = range(1, top_pressure / p₀, length = Nz + 1)
    B = [max(0, (e - 0.2) / 0.8)^1.5 for e in η]
    A = [e * p₀ - b * p₀ for (e, b) in zip(η, B)]
    A[1] = 0; B[1] = 1; B[end] = 0; A[end] = top_pressure

    grid = RectilinearGrid(CPU(), Float64; size = (Nx, Nz), x = (0, 3.2e6), z = PressureLevelVerticalDiscretization(A, B),
                           topology = (Periodic, Flat, Bounded))

    constants = ThermodynamicConstants()
    g = constants.gravitational_acceleration
    Rᵈ = dry_air_gas_constant(constants)
    κ = Rᵈ / constants.dry_air.heat_capacity
    T₀, Γ, Tˢ = 288.15, 0.0065, 216.65

    mountain(x) = g * 2000 * exp(-((x - 1.6e6) / 3e5)^2)
    surface_pressure(x) = p₀ * (1 - Γ * mountain(x) / g / T₀)^(g / (Rᵈ * Γ))
    temperature(p) = max(T₀ * (p / p₀)^(Rᵈ * Γ / g), Tˢ)

    microphysics = InstantaneousPrecipitation(Float64; equilibrium = MixedPhaseEquilibrium(Float64))
    dynamics = HydrostaticDynamics(; surface_geopotential = mountain, pressure_gradient_reference)
    model = AtmosphereModel(grid; dynamics, microphysics, timestepper, thermodynamic_constants = constants,
                            formulation = moist_formulation(), momentum_advection = VectorInvariant())

    # The state at the mid-layer pressures of each column, set in one call (on a PressureLevelGrid
    # the density is that of the state)
    x = xnodes(grid, Center())
    p = [(A[k] + A[k+1]) / 2 + (B[k] + B[k+1]) / 2 * surface_pressure(x[i]) for i in 1:Nx, _ in 1:1, k in 1:Nz]
    θ = @. temperature(p) * (p₀ / p)^κ
    qᵗ = @. 0.006 * (p / p₀)^4
    set!(model; pˢ = surface_pressure, θ, qᵗ)

    return model
end

# Steps within the stability limit of each scheme: about 300 m s⁻¹ gravity waves on Δx = 100 km
time_step(timestepper) = timestepper == :SSPRungeKutta3 ? 200 : 600

surface_pressure_spread(model) = (pˢ = Array(interior(model.dynamics.surface_pressure)); maximum(pˢ) - minimum(pˢ))
condensate(model) = maximum(Array(interior(model.microphysical_fields.radiative_cloud_liquid)) .+
                            Array(interior(model.microphysical_fields.radiative_cloud_ice)))

@testset "Moist rest over a mountain: the reference reduces the pressure-gradient error [$timestepper]" for timestepper in
        (:SSPRungeKutta3, :GravityWaveMultirateInfinitesimalStep)

    Δt = time_step(timestepper)
    without = resting_mountain_model(; timestepper)
    with = resting_mountain_model(; timestepper, pressure_gradient_reference = StandardAtmosphereReference())

    @test surface_pressure_spread(without) > 1e4 # the terrain is felt
    @test maximum(Array(interior(without.microphysical_fields.qᵛ))) > 1e-3 # moist

    update_state!(without)
    update_state!(with)
    @test condensate(without) == 0 # unsaturated: no condensate, so the state is at rest
    error_without = max_abs(without.timestepper.Gⁿ.u)
    error_with = max_abs(with.timestepper.Gⁿ.u)
    @info "first-step |∂ₜu| over a 2 km mountain [$timestepper]: $error_without m s⁻² without the reference, $error_with with"
    @test error_with < error_without / reference_error_reduction

    for _ in 1:20
        time_step!(without, Δt)
        time_step!(with, Δt)
    end
    u_without, u_with = max_abs(without.velocities.u), max_abs(with.velocities.u)
    @info "max |u| after 20 steps of $Δt s [$timestepper]: $u_without m s⁻¹ without the reference, $u_with with"
    @test u_with < u_without / reference_error_reduction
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
