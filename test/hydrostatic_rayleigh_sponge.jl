include(joinpath(@__DIR__, "setup.jl"))

using Breeze
using Breeze.Forcings: rayleigh_sponge_forcings, rayleigh_sponge_rate, MaterializedRayleighSpongeParameters
using Breeze.HydrostaticEquations: VerletSubsteps
using Oceananigans
using Oceananigans.TimeSteppers: update_state!
using Test

include(joinpath(@__DIR__, "hydrostatic_test_utils.jl"))

#####
##### The Rayleigh sponge under HydrostaticDynamics
#####
#
# A flat, isentropic, non-rotating slice with a uniform wind u₀: the pressure-gradient force, the
# advection and the kinetic-energy gradient of a uniform wind all vanish, so the sponge alone acts,
# and every layer decays as u = u₀ exp(- γ t) with the rate of its height. A forcing applied twice
# per stage, or once more in the gravity-wave substeps, would decay as exp(- 2 γ t). The decay is
# measured without the heating, which warms the sponge layers and lifts them and the lid, so that
# their rates change during the run (by up to 1% of the rate here).

const sponge_time_scale = 3600.0
const sponge_depth = 12e3

timestepper_options(name) = name == :SSPRungeKutta3 ? (; timestepper = name) :
    (; timestepper = name, timestepper_kwargs = (; tableau = :MIS3C, inner_solver = VerletSubsteps()))

function sponge_slice(; sponge = true, heating = true, timestepper = :SSPRungeKutta3, u₀ = 20.0)
    grid = RectilinearGrid(default_arch, FT; size = (8, 20), x = (0, 8e5), z = (0, 1), topology = (Periodic, Flat, Bounded))
    A, B = hybrid_coefficients(20; top_pressure = 240.0)
    dynamics = HydrostaticDynamics(pressure_coefficient = A, surface_pressure_coefficient = B)
    forcing = sponge ? rayleigh_sponge_forcings(FT; time_scale = sponge_time_scale, depth = sponge_depth, heating, vertical_velocity = false) : (;)
    model = hydrostatic_model(grid; dynamics, forcing, thermodynamic_constants = reference_model_constants(),
                              timestepper_options(timestepper)...)
    set!(model; pˢ = 1e5, θ = 300, u = u₀)
    return model
end

# The damping rate of each layer, from the heights of the hydrostatic column and the lid half a layer above the top centre
function layer_rates(model)
    z = Array(interior(model.dynamics.geopotential))[1, 1, :] ./ g
    zᵗ = z[end] + (z[end] - z[end-1]) / 2
    parameters = MaterializedRayleighSpongeParameters{FT}(sponge_time_scale, sponge_depth, g)
    return [rayleigh_sponge_rate(parameters, zᵏ, zᵗ) for zᵏ in z], z, zᵗ
end

# The mass of each layer per unit area, Δp / g, of the flat column at pˢ = 10⁵ Pa
function layer_mass(model)
    A = Array(interior(model.dynamics.pressure_coefficient))[:]
    B = Array(interior(model.dynamics.surface_pressure_coefficient))[:]
    return [((A[k] - A[k+1]) + (B[k] - B[k+1]) * 1e5) / g for k in 1:size(model.grid, 3)]
end

@testset "Rayleigh sponge under HydrostaticDynamics: applied once per stage [$timestepper]" for timestepper in
        (:SSPRungeKutta3, :GravityWaveMultirateInfinitesimalStep)

    model = sponge_slice(; timestepper, heating = false)
    γ, z, zᵗ = layer_rates(model)
    @test count(>(0), γ) ≥ 3               # several layers in the sponge
    @test iszero(γ[1])                     # and none near the ground
    Δt, Nt = 60.0, 60
    for _ in 1:Nt
        time_step!(model, Δt)
    end
    u = Array(interior(model.velocities.u))[1, 1, :]
    t = Δt * Nt
    damped = γ .> 0
    measured = -log.(u[damped] ./ 20) ./ (γ[damped] .* t)
    @info "sponge decay rate / prescribed rate by layer [$timestepper]: $(round.(measured, digits=8)); γ t at the top = $(γ[end] * t)"
    # Third-order time stepping of ∂ₜu = - γ u: the relative error of the rate is (γ Δt)³ / 24 < 1e-6
    # at γ Δt ≤ 1/60; a second application would double it
    @test all(abs.(measured .- 1) .< 1e-4)
    @test all(u[.!damped] .== 20)          # below the sponge the wind is untouched
end

@testset "Rayleigh sponge with its heating: decay at the rate of the lifted layers [$timestepper]" for timestepper in
        (:SSPRungeKutta3, :GravityWaveMultirateInfinitesimalStep)

    # With the heating the layers and the lid rise, and the rate of each layer changes: the decay
    # follows ∫ γ(z(t)) dt, accumulated here by the trapezoidal rule from the heights after each step
    model = sponge_slice(; timestepper)
    γ⁰, _, _ = layer_rates(model)
    Δt, Nt = 60.0, 60
    ∫γ = zeros(length(γ⁰))
    for _ in 1:Nt
        γ⁻, _, _ = layer_rates(model)
        time_step!(model, Δt)
        γ⁺, _, _ = layer_rates(model)
        ∫γ .+= Δt .* (γ⁻ .+ γ⁺) ./ 2
    end
    u = Array(interior(model.velocities.u))[1, 1, :]
    damped = γ⁰ .> 0
    measured = -log.(u[damped] ./ 20) ./ ∫γ[damped]
    frozen = -log.(u[damped] ./ 20) ./ (γ⁰[damped] .* Δt .* Nt)
    @info "heated sponge decay / ∫ γ dt by layer [$timestepper]: $(round.(measured, digits=8)); against the initial rates: $(round.(frozen, digits=6))"
    # The heights change by under 1% of a layer per step, so the trapezoidal rule is accurate to
    # ~ (Δt ∂ₜγ)² / 12 relative, well below 1e-4; a second application of the forcing would give 2
    @test all(abs.(measured .- 1) .< 1e-4)
end

@testset "Rayleigh sponge: the kinetic energy removed returns as heat [$timestepper]" for timestepper in
        (:SSPRungeKutta3, :GravityWaveMultirateInfinitesimalStep)

    model = sponge_slice(; timestepper)
    m = layer_mass(model)
    cᵖᵈ_model = model.thermodynamic_constants.dry_air.heat_capacity
    Π = Array(interior(model.dynamics.exner_function))[1, 1, :]
    θ⁰ = Array(interior(model.formulation.potential_temperature))[1, 1, :]
    K⁰ = sum(m .* 20.0^2 ./ 2)
    for _ in 1:60
        time_step!(model, 60)
    end
    u = Array(interior(model.velocities.u))[1, 1, :]
    θ = Array(interior(model.formulation.potential_temperature))[1, 1, :]
    removed = K⁰ - sum(m .* u .^ 2 ./ 2)
    heated = sum(m .* cᵖᵈ_model .* Π .* (θ .- θ⁰))
    residual = (heated - removed) / removed
    @info "sponge energy [$timestepper]: kinetic energy removed $removed J m⁻², heat returned $heated J m⁻², relative residual $residual"
    # The heating of each stage is γ |u|² of that stage: it matches the change of ½ u² of the third-order
    # step to O((γ Δt)³) relative, ~ 5e-6 at γ Δt = 1/60, and Π is fixed (the surface pressure does not change)
    @test abs(residual) < 1e-4
end

@testset "Rayleigh sponge: at rest it does nothing, bit for bit [$timestepper]" for timestepper in
        (:SSPRungeKutta3, :GravityWaveMultirateInfinitesimalStep)

    with = sponge_slice(; timestepper, u₀ = 0.0)
    without = sponge_slice(; timestepper, sponge = false, u₀ = 0.0)
    for _ in 1:10
        time_step!(with, 60)
        time_step!(without, 60)
    end
    for (a, b) in zip(Oceananigans.prognostic_fields(with), Oceananigans.prognostic_fields(without))
        @test Array(interior(a)) == Array(interior(b))
    end
end

@testset "Rayleigh sponge cannot damp the diagnosed vertical velocity" begin
    grid = RectilinearGrid(default_arch, FT; size = (4, 6), x = (0, 4e5), z = (0, 1), topology = (Periodic, Flat, Bounded))
    @test_throws ArgumentError hydrostatic_model(grid; dynamics = HydrostaticDynamics(), forcing = rayleigh_sponge_forcings(FT))
end
