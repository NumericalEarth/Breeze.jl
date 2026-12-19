#####
##### P3 on moist HydrostaticDynamics
#####
#
# The scheme runs on `HydrostaticDynamics` through the generic microphysics interface, as the mixed-phase
# one-moment scheme does: its sources are the stage tendencies of `compute_microphysical_tendencies!`, and
# every density that it gives a fall speed (`AtmosphereModels.sedimentation_velocity`: the masses of cloud
# liquid, rain, ice and liquid on ice, and their number, rime mass and rime volume moments) sediments with it,
# the mass that leaves through the ground entering the ledger of the dynamics. Its rates and fall speeds read
# the density as that of the air in kg m⁻³ and Δz as a depth in m: a `PressureLevelGrid` holds both, and on the σ
# grid of the spectral dynamics the dynamics gives them (`AtmosphereModels.microphysical_air_density`,
# `HydrostaticEquations.sedimentation_layer_depth`).
#
# Nothing here adapts the scheme: these methods tell the dynamics which of its fields hold what.

using Breeze.HydrostaticEquations: HydrostaticEquations
using Oceananigans.Fields: ZeroField

HydrostaticEquations.supports_hydrostatic_dynamics(::P3) = true
HydrostaticEquations.requires_pressure_level_grid(::P3) = true
HydrostaticEquations.air_density_microphysics(::P3) = true

# All liquid (cloud, rain, and the liquid on ice) and all ice load the air and enter its enthalpy. P3 has no snow
# apart from its ice category, so the density of snow is zero; the fall speeds are those the scheme writes
# (`wʳ = nothing`: the dynamics computes none). The specific humidities are the fields that the scheme
# diagnoses from its densities once per step.
HydrostaticEquations.hydrostatic_water_fields(::P3, μ) =
    (; qᵛ = μ.qᵛ, qˡ = μ.qᶜˡ + μ.qʳ + μ.qʷⁱ, qⁱ = μ.qⁱ, qᶜˡ = μ.qᶜˡ, ρqʳ = μ.ρqʳ,
       ρqˢ = ZeroField(eltype(μ.qᵛ)), wʳ = nothing)
