module BreezeSpeedyWeatherExt

#####
##### The spectral horizontal operator of HydrostaticDynamics(discretization = SpectralTransform())
#####
##### The model is Breeze's: an `AtmosphereModel` with `HydrostaticDynamics`, its prognostic fields,
##### column diagnostics, physics and time stepper. The grid is the list of the columns of a
##### Gaussian grid of SpeedyWeather's RingGrids (a Flat × Flat `OrthogonalSphericalShellGrid`), on
##### which every finite-volume horizontal operator of Breeze vanishes. This extension adds the
##### horizontal terms with SpeedyWeather's spherical harmonic transforms (SpeedyTransforms):
#####
#####   D  = Δz ∇·(ρ𝐕)      per layer: the surface pressure tendency and the vertical mass flux
#####   ∂ₜ(ρθ) -= ∇·(ρθ𝐕)
#####   ∂ₜ𝐕   += -(ζ + f) 𝐤×𝐕 - ∇(K + Φ) - cᵖᵈ θ ∇Π
#####
##### and, at the end of each time step, projects u, v (through ζ and δ), θ and pˢ on the spherical
##### harmonics of the truncation with an implicit hyperdiffusion. Every other prognostic density that
##### `AtmosphereModel` has built (the water of the microphysics scheme, its other moments, the tracers) is
##### carried by the same mass flux, at its value per unit mass, and is neither projected nor damped. In
##### moist air the water is filled where it is negative, and what the projection filters is the density
##### potential temperature, at fixed water. SpeedyWeather is used for the transforms and the grid only: it
##### owns no state and no time step.
#####

using Breeze: Breeze
using Breeze.Utils: TYPEDSIGNATURES_WITH_DEFAULTS
using Breeze.HydrostaticEquations: HydrostaticEquations, HydrostaticDynamics, SpectralTransform, FiniteVolume,
                                   validate_dry_state, _compute_geopotential!, compute_reference_geopotential!,
                                   rediagnose_layer_density!, cell_density_potential_temperature,
                                   diagnosis_flag, last_diagnosis_check, diagnostics_check, diagnostics_done!,
                                   fill_scalar_halos!, compute_hydrostatic_heights!,
                                   step_vertical_diffusion!,
                                   vertical_advection_u, vertical_advection_v,
                                   HydrostaticMoisture, hydrostatic_water_fields, water_mass_fractions,
                                   carried_microphysical_densities,
                                   _compute_rain_sedimentation_velocity!,
                                   expansion_work_coefficient, leave_scalar_transport_to_stages!,
                                   add_sedimentation_tendencies!,
                                   add_passive_sedimentation_tendencies!,
                                   sediment_over_time_step!,
                                   requires_pressure_level_grid, flux_carried_value,
                                   compute_density_potential_temperature!,
                                   buoyancy_tangent_fields, compute_buoyancy_tangent!, buoyancy_increment, water_increment,
                                   compute_filter_tangent!,
                                   buoyancy_tangent_state, buoyancy_sensitivities, water_density_contents,
                                   water_content_arguments, finite_or_zero, water_densities
using Breeze.HydrostaticMoistTurbulence: MoistTurbulentMixing
using Breeze.Thermodynamics: MoistureMassFractions, dry_air_gas_constant
using Breeze.TurbulenceClosures: TKEBasedTurbulenceClosure
using Oceananigans.Advection: VectorInvariant
using Breeze.AtmosphereModels: AtmosphereModels, AtmosphereModel, thermodynamic_density, thermodynamic_density_name

using Oceananigans: Oceananigans
using Oceananigans.Architectures: CPU, GPU, architecture, on_architecture, device
using Oceananigans.Fields: Field, AbstractField, interior, set!
using Oceananigans.Grids: Grids, OrthogonalSphericalShellGrid, RectilinearGrid, Flat, Bounded, Face, znodes
using Oceananigans.Operators: Δzᶜᶜᶜ
using Oceananigans.Utils: launch!

using SpeedyWeather: SpeedyWeather, SpectralGrid, FullGaussianGrid, OctahedralGaussianGrid
using SpeedyWeather.SpeedyTransforms: SpeedyTransforms, transform!, curl!, divergence!, ∇!, UV_from_vordiv!
using SpeedyWeather.RingGrids: RingGrids
using SpeedyWeather: SpeedyTransforms
using SpeedyWeather.LowerTriangularArrays: LowerTriangularArray

using Adapt: Adapt
using KernelAbstractions: @kernel, @index, get_backend
import KernelAbstractions

using OffsetArrays: OffsetArray
using Breeze.PressureLevelDiscretization: PressureLevelVerticalDiscretization, PressureLevelGrid, layer_mass_tendency

using Breeze.TimeSteppers: multirate_infinitesimal_step_tableau, maybe_prepare_first_time_step!, store_initial_state!,
                           SSPRungeKutta3, layer_mass_scalar_names, convert_tendencies_to_layer_mass!, set_scalar_sum!
using Breeze.PressureLevelDiscretization: store_previous_surface_pressure!
using Breeze.AtmosphereModels: copy_parent!, copy_parents!, microphysics_model_update!, end_of_microphysics_update!
using Oceananigans: prognostic_fields
using Oceananigans.TimeSteppers: TimeSteppers as OceananigansTimeSteppers, AbstractTimeStepper, tick_stage!,
                                 update_state!, compute_flux_bc_tendencies!
using Oceananigans.Utils: time_difference_in_seconds

using Oceananigans.Operators: Azᶜᶜᵃ
using Breeze.HydrostaticEquations: compute_water_density_content!, compute_water_density_buoyancy_content!

# LinearAlgebra through SpeedyWeather, which imports it: Breeze does not depend on it
const LinearAlgebra = SpeedyWeather.LinearAlgebra
using .LinearAlgebra: eigen, inv, cond, mul!, transpose

# The grid and the operator
include("grid/column_grid.jl")
include("operator/spectral_operator.jl")
include("operator/transforms.jl")
include("operator/batched_transform.jl")
include("operator/gravity_wave_matrices.jl")
include("operator/modal_passes.jl")

# The transport schemes that the dynamics core dispatches on
include("transport/transport.jl")

# The dynamics core
include("dynamics/prognostics.jl")
include("dynamics/spectral_derivatives.jl")
include("dynamics/diagnostics.jl")
include("dynamics/tendencies.jl")
include("dynamics/physics_coupling.jl")
include("dynamics/batched_dynamics.jl")
include("operator/batched_gravity_wave.jl")

# Transport
include("transport/eulerian_spectral_transport.jl")
include("transport/implicit_vertical_advection.jl")
include("transport/semilagrangian/semi_lagrangian_kernels.jl")
include("transport/semilagrangian_transport.jl")

# The end of the step
include("end_of_step/projection.jl")
include("end_of_step/fused_mass_fixer.jl")
include("end_of_step/water_fill.jl")
include("end_of_step/batched_water_fill.jl")

# The time steppers
include("steppers/exponential_multirate_infinitesimal_step.jl")
include("steppers/batched_exponential_stage.jl")
include("steppers/sisl_time_stepping.jl")

end # module
