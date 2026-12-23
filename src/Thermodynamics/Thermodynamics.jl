module Thermodynamics

export ThermodynamicConstants, ReferenceState, ExnerReferenceState, compute_reference_state!, compute_hydrostatic_reference!,
       evaluate_profile, IdealGas,
       CondensedPhase,
       ClausiusClapeyron, ClausiusClapeyronThermodynamicConstants,
       TetensFormula, TetensFormulaThermodynamicConstants,
       FlatauPolynomial, FlatauPolynomialThermodynamicConstants,
       MoistureMassFractions, MoistureMixingRatio,
       vapor_gas_constant, dry_air_gas_constant,
       mixture_gas_constant, mixture_heat_capacity,
       vapor_equivalent_gas_constant, vapor_equivalent_heat_capacity,
       VaporEquivalentExponent, DryExponent,
       total_mixing_ratio, total_specific_moisture,
       liquid_latent_heat, ice_latent_heat,
       saturation_vapor_pressure, saturation_specific_humidity, supersaturation,
       air_pressure, psychrometric_correction,
       equilibrium_saturation_specific_humidity, adjustment_saturation_specific_humidity,
       dewpoint_temperature,
       vapor_pressure, relative_humidity,
       adiabatic_hydrostatic_pressure, adiabatic_hydrostatic_density, pressure_balanced_density,
       surface_density,
       temperature_from_potential_temperature, potential_temperature_from_temperature,
       temperature, with_temperature, with_moisture,
       PlanarLiquidSurface, PlanarIceSurface, PlanarMixedPhaseSurface,
       # Phase equilibrium types
       AbstractPhaseEquilibrium, WarmPhaseEquilibrium, MixedPhaseEquilibrium,
       equilibrated_surface,
       # Moist entropy
       MoistEntropyState, moist_entropy, temperature_from_moist_entropy,
       mixture_isochoric_heat_capacity

using DocStringExtensions: TYPEDEF
using Oceananigans: Oceananigans

using Breeze.Solvers: NewtonSolver, SecantSolver, FixedIterations, newton_solve, secant_solve
using Breeze.Utils: @regional, TYPEDSIGNATURES_WITH_DEFAULTS

include("thermodynamics_constants.jl")
include("vapor_saturation.jl")
include("clausius_clapeyron.jl")
include("tetens_formula.jl")
include("flatau_polynomial.jl")
include("reference_states.jl")
include("dynamic_states.jl")
include("moist_entropy.jl")

end # module
