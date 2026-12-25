"""
    PotentialTemperatureFormulations

Submodule defining the liquid-ice potential temperature thermodynamic formulation for atmosphere models.

`LiquidIcePotentialTemperatureFormulation` uses liquid-ice potential temperature density `ρθ`
as the prognostic thermodynamic variable.
"""
module PotentialTemperatureFormulations

export LiquidIcePotentialTemperatureFormulation

using Breeze.Utils: TYPEDSIGNATURES_WITH_DEFAULTS

using DocStringExtensions: TYPEDEF
using Adapt: Adapt, adapt
using KernelAbstractions: @kernel, @index

using Oceananigans: Oceananigans, CenterField, Center, znode
using Oceananigans.BoundaryConditions: BoundaryConditions, fill_halo_regions!
using Oceananigans.Operators: ℑzᵃᵃᶜ
using Oceananigans.Utils: prettysummary, launch!, @apply_regionally

using Breeze.Utils: @regional
using Breeze.AtmosphereModels: AtmosphereModels, diagnose_thermodynamic_state,
    set_thermodynamic_variable!, continuity_density, total_density, dynamics_pressure, standard_pressure,
    pressure_from_density_temperature,
    dynamics_prognostic_fields, grid_moisture_fractions, maybe_adjust_thermodynamic_state,
    div_ρUc, c_div_ρU, reference_profile_transport_correction, ∇_dot_Jᶜ, AtmosphereModelBuoyancy,
    prepare_thermodynamic_advection, thermodynamic_transport_velocities,
    add_sedimentation_tendency!, sedimentation_composition_increment,
    dry_air_increment, enthalpy_increment,
    radiation_flux_divergence, materialize_formulation,
    DefaultTemperatureSolver, default_temperature_solver
using Breeze.Solvers: materialize_solver
using Breeze.Thermodynamics: LiquidIcePotentialTemperatureState, StaticEnergyState, with_temperature,
    mixture_heat_capacity, mixture_gas_constant, dry_air_gas_constant, vapor_gas_constant,
    vapor_equivalent_heat_capacity, vapor_equivalent_gas_constant, condensate_latent_energy,
    exner_exponent, AbstractExnerExponent, VaporEquivalentExponent, DryExponent

# The lowercase c is a singleton instance of Center
const c = Center()

include("potential_temperature_formulation.jl")
include("potential_temperature_tendency.jl")

# Kernel wrapper for launching potential_temperature_tendency
# (needs to be defined after potential_temperature_tendency is defined)
@kernel function compute_potential_temperature_tendency!(Gρθ, grid, args)
    i, j, k = @index(Global, NTuple)
    @inbounds Gρθ[i, j, k] = potential_temperature_tendency(i, j, k, grid, args...)
end

end # module
