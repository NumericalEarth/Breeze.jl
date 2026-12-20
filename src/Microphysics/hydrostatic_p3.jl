#####
##### P3 (PredictedParticlePropertiesMicrophysics) on moist HydrostaticDynamics
#####
#
# As the mixed-phase one-moment scheme (ext/BreezeCloudMicrophysicsExt/hydrostatic_mixed_phase_one_moment.jl),
# P3 runs on `HydrostaticDynamics` through the generic microphysics interface: its sources are the
# stage tendencies of `compute_microphysical_tendencies!`, its condensate masses (ρqᶜˡ, ρqʳ, ρqⁱ, ρqʷⁱ)
# fall with the velocities it declares through the sedimentation of the stages, which takes their
# water and enthalpy through the ground (`remove_stage_fallout!`), and its other sedimenting moments
# (ρnʳ, ρnⁱ, ρqᶠ, ρbᶠ) fall with them (`add_moment_sedimentation_tendencies!`). Its rates and fall
# speeds read the density as that of the air in kg m⁻³ and Δz as a depth in m, so it requires a
# `PressureLevelGrid`. Only the masses of `condensate_field_names` are water
# (`HydrostaticEquations.water_densities`).

using Breeze.HydrostaticEquations: HydrostaticEquations
using .PredictedParticleProperties: PredictedParticlePropertiesMicrophysics

const HP3 = PredictedParticlePropertiesMicrophysics

HydrostaticEquations.supports_hydrostatic_dynamics(::HP3) = true
HydrostaticEquations.requires_pressure_level_grid(::HP3) = true

# P3's sink limits and implicit liquid relaxation budget against what the stage leaves of each
# species, c⁰ + Δt Gᵒ, which must hold the transport the convex stages apply (h2p3 job 25311:
# without it cloud liquid reached -4e-2 of its maximum at Δt = 600 s)
HydrostaticEquations.budgets_sinks_against_stage_transport(::HP3) = true

# The phases as `moisture_fractions` of P3 bins them: all liquid is cloud, rain and the liquid on ice,
# all ice is ρqⁱ (whose rime ρqᶠ is part of it). The dynamics computes no fall speed (`wʳ = nothing`).
#
# `ρqʳ` and `ρqˢ` are what the hydrostatic turbulence treats as water that it does not mix, liquid
# and ice (`nonprecipitating_loading`, `precipitation_enthalpy`): the turbulence mixes the moisture
# density (vapor, for P3) alone, so every P3 condensate is in them, cloud liquid included.
function HydrostaticEquations.hydrostatic_water_fields(::HP3, μ)
    qˡ = μ.qᶜˡ + μ.qʳ + μ.qʷⁱ
    unmixed_liquid = μ.ρqᶜˡ + μ.ρqʳ + μ.ρqʷⁱ
    return (; qᵛ = μ.qᵛ, qˡ, qⁱ = μ.qⁱ, qᶜˡ = μ.qᶜˡ, ρqʳ = unmixed_liquid, ρqˢ = μ.ρqⁱ, wʳ = nothing)
end
