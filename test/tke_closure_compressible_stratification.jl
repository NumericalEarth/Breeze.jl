include(joinpath(@__DIR__, "setup.jl"))

#####
##### The static stability of the applied fluxes of a TKE closure with a subgrid distribution, on compressible and
##### anelastic dynamics: the potential temperature and buoyancy derivatives of the closure follow the dynamics
#####

using Breeze
using Breeze.AtmosphereModels: dynamics_pressure, total_density
using Breeze.Thermodynamics: MoistureMassFractions, mixture_gas_constant, exner_exponent, VaporEquivalentExponent
using Breeze.TurbulenceClosures: applied_flux_state, distributed_water
using Oceananigans
using Oceananigans.Grids: znodes
using Oceananigans.TimeSteppers: update_state!
using Test

column_values(f) = Array(interior(f))[1, 1, :]

function moist_stratification_model(dynamics)
    grid = RectilinearGrid(CPU(); size = 16, z = (0, 1600), topology = (Flat, Flat, Bounded))
    constants = ThermodynamicConstants()
    dynamics = dynamics === :anelastic ?
        AnelasticDynamics(ReferenceState(grid, constants; base_pressure = 1e5, potential_temperature = 300)) : dynamics
    microphysics = SaturationAdjustment(equilibrium = WarmPhaseEquilibrium())
    return AtmosphereModel(grid; dynamics, thermodynamic_constants = constants, microphysics,
                           closure = SimplifiedHigherOrderClosure())
end

# The buoyancy frequency of the model state, computed apart from the closure: the buoyancy of a parcel that keeps
# its θ and moisture, moved from cell k-1 to cell k, at the pressure of the face between them,
# with ln α = ln Rᵐ + ln θ + κ ln(p / pˢᵗ) + const.
function parcel_buoyancy_frequency(model)
    constants = model.thermodynamic_constants
    g = constants.gravitational_acceleration
    p = column_values(dynamics_pressure(model.dynamics))
    ρ = column_values(total_density(model.dynamics))
    qᵛ = column_values(model.moisture_density) ./ ρ
    θ = column_values(model.formulation.potential_temperature)
    z = znodes(model.grid, Center())
    q(k) = MoistureMassFractions(qᵛ[k], 0.0, 0.0)
    ln_α(k, ln_p) = log(mixture_gas_constant(q(k), constants)) + log(θ[k]) +
                    exner_exponent(VaporEquivalentExponent(), q(k), constants) * ln_p
    return [(ln_p = log(sqrt(p[k] * p[k-1]) / 1e5);
             g * (ln_α(k, ln_p) - ln_α(k-1, ln_p)) / (z[k] - z[k-1])) for k in 2:length(z)]
end

@testset "Static stability of the applied fluxes on compressible and anelastic dynamics" begin
    qᵗ(z) = 0.012 - 4e-6 * z # subsaturated, moister below: unstable by the vapor alone
    ρ(z) = 1.16 * exp(-z / 8500)
    N² = Dict()
    for (name, dynamics) in (:anelastic => :anelastic,
                             :compressible => CompressibleDynamics(; base_pressure = 1e5, standard_pressure = 1e5,
                                                                   reference_potential_temperature = 300),
                             :compressible_without_reference => CompressibleDynamics(; base_pressure = 1e5, standard_pressure = 1e5,
                                                                                     reference_state = nothing))
        model = moist_stratification_model(dynamics)
        name === :anelastic ? set!(model; θ = 300, qᵗ) : set!(model; ρ, θ = 300, qᵗ)
        update_state!(model)
        @test maximum(column_values(model.microphysical_fields.qˡ)) == 0

        # The closure's potential temperature is the model's
        θ = distributed_water(applied_flux_state(model), model.grid).θ
        @test [θ[1, 1, k] for k in 1:16] ≈ column_values(model.formulation.potential_temperature) rtol = 1e-12

        N²ᵖ = parcel_buoyancy_frequency(model)
        N²[name] = column_values(model.closure_fields.N²)[2:16]
        @test all(<(0), N²[name])
        @test N²[name] ≈ N²ᵖ rtol = 0.02
    end
    @test N²[:compressible] ≈ N²[:anelastic] rtol = 0.02
    @test N²[:compressible_without_reference] ≈ N²[:compressible] rtol = 1e-10
end
