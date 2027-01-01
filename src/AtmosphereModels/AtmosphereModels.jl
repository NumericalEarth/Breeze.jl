module AtmosphereModels

export
    # AtmosphereModel core
    AtmosphereModel,
    AtmosphereModelBuoyancy,
    # Adiabatic (FV3 na_init) initialization
    balance_adiabatically!,
    AdiabaticBalancer,
    HydrostaticallyBalancedDensity,
    # Dynamics interface (dynamics types exported by their respective modules)
    continuity_density,
    dynamics_pressure,
    total_density,
    sedimentation_composition_increment,
    pressure_anomaly,
    total_pressure,
    buoyancy_forceᶜᶜᶜ,
    SlowDynamics,
    compute_pressure_correction!,
    make_pressure_correction!,
    # Thermodynamic formulation interface (formulation types exported by their respective modules)
    specific_thermodynamic_field,
    thermodynamic_density_name,
    thermodynamic_density,
    total_energy_density_name,
    DefaultTemperatureSolver,
    default_temperature_solver,
    # Helpers
    static_energy_density,
    static_energy,
    total_energy,
    liquid_ice_potential_temperature_density,
    liquid_ice_potential_temperature,
    precipitation_rate,
    bottom_precipitation_flux,
    precipitation_flux,
    MicrophysicalProcessRate,
    specific_humidity,
    moisture_prognostic_name,
    total_moisture_density_name,
    moisture_specific_name,
    specific_prognostic_moisture,

    # Negative moisture correction types
    AbstractNegativeMoistureCorrection,
    VerticalBorrowing,
    SpeciesBorrowing,
    AbstractNumberConcentrationCategories,

    # Subgrid supersaturation statistics and the phase relaxation rate
    AbstractSupersaturationStatistics,
    PrescribedStatistics,
    PrescribedMixtureStatistics,
    supersaturation_statistics,
    supersaturation_statistics_model_fields,
    standard_score,
    phase_relaxation_rate,
    phase_relaxation_rates,
    uniform_phase_relaxation_rates,
    instantaneous_phase_relaxation,
    holds_ice,

    # Microphysics interface
    AbstractMicrophysicalState,
    NothingMicrophysicalState,
    WarmRainState,
    microphysical_state,
    microphysical_tendency,
    microphysical_tendencies,
    compute_microphysical_tendencies!,
    StageStart,
    stage_start_value,
    stage_starts_from_initial_state,
    initial_state_fields,
    stage_time_step,
    stage_elapsed_time,
    separate_stage_tendencies,
    accumulated_tendency,
    stage_interval_is_known,
    stage_remainder,
    patankar_fraction,
    patankar_sink_fraction,
    sequential_sink_fractions,
    implicit_relaxation,
    implicit_relaxation_rate,
    shared_excess_relaxation_rates,
    moisture_fractions,
    grid_moisture_fractions,
    update_microphysical_fields!,
    update_microphysical_auxiliaries!,
    update_microphysical_column_auxiliaries!,
    aerosol_field_names,
    initial_aerosol_number,
    initial_aerosol_number_density,
    sedimentation_velocity,
    condensate_liquid_fraction,
    prognostic_moisture_phase_fractions,
    saturation_adjusted_equilibrium,
    sedimentation_velocity_field,
    write_sedimentation_velocity!,
    microphysical_velocities,

    # Interface functions (extended by BoundaryConditions and Forcings)
    materialize_atmosphere_model_boundary_conditions,
    materialize_atmosphere_model_forcing,
    compute_forcing!,
    is_density_tendency_forcing,

    # Radiation (implemented by extensions)
    RadiativeTransferModel,
    BackgroundAtmosphere,
    standard_ozone_profile,
    materialize_background_atmosphere,
    materialize_surface_property,
    resolve_column_batch_rows,
    GrayOptics,
    ClearSkyOptics,
    AllSkyOptics,
    EcCKDOptics,
    CloudScatteringTables,
    DeferredWavelengthIntegration,
    InlineWavelengthIntegration,
    OverlyingAtmosphereColumn,
    standard_atmosphere_temperature,

    # Solar position specifications
    AbstractSolarPosition,
    ApparentSolarPosition,
    DiurnalSolarPosition,
    FixedCosineZenith,

    # Cloud effective radius
    ConstantRadiusParticles,

    # Microphysics interface
    prognostic_field_names,

    # Diagnostics (re-exported from Diagnostics submodule)
    PotentialTemperature,
    VirtualPotentialTemperature,
    EquivalentPotentialTemperature,
    StabilityEquivalentPotentialTemperature,
    LiquidIcePotentialTemperature,
    StaticEnergy,
    azimuthal_mean,
    azimuthal_mean!,
    compute_hydrostatic_pressure!,
    set_to_mean!,

    # Transport interface (for terrain-following coordinates)
    transport_velocities,
    advecting_momentum,

    # Advective timescale for the time-step wizard
    CellAdvectionTimescale,

    # Momentum tendency kernels (used by TimeSteppers for acoustic substepping)
    compute_x_momentum_tendency!,
    compute_y_momentum_tendency!,
    compute_z_momentum_tendency!,

    # Multi-region grids
    fill_horizontal_velocity_halos!,
    fill_prognostic_halo_regions!,
    copy_parent!,

    # Architecture-dispatched helpers for safely converting Δt to a kernel arg,
    # and for skipping operator-split updates before the first step
    kernel_time_step,
    invalid_time_step,

    # Radiation schedules that the architecture can evaluate
    validate_schedule

using Breeze.Utils: TYPEDSIGNATURES_WITH_DEFAULTS, advection_workgroup, launch_advection_kernel!, launch_with_workgroup!, foreach_name, name_position, unval

using DocStringExtensions: TYPEDEF, TYPEDFIELDS
using Adapt: Adapt, adapt
using KernelAbstractions: @kernel, @index
using ReactantCore: traced_if

using Oceananigans: Oceananigans, Center, Face, CenterField, fields
using Oceananigans.Architectures: ReactantState, child_architecture
using Oceananigans.BoundaryConditions: BoundaryConditions, FieldBoundaryConditions, regularize_field_boundary_conditions, fill_halo_regions!
using Oceananigans.ImmersedBoundaries: mask_immersed_field!
using Oceananigans.Operators: Δzᶜᶜᶜ, ∂zᶜᶜᶜ, ℑzᵃᵃᶜ, ℑzᵃᵃᶠ
using Oceananigans.Solvers: Solvers
using Oceananigans.TimeSteppers: TimeSteppers
using Oceananigans.Utils: prettysummary, launch!, @apply_regionally

# Convert Δt to the kernel-compatible time type for `grid`'s architecture.
# Metal cannot load Float64 kernel arguments, so we must convert at the launch
# site for Float32 grids. Reactant tracing breaks if we convert outside the
# kernel — BreezeReactantExt overrides this for `ReactantState` archs to
# convert to TracedRNumber in a @jit context.
@inline kernel_time_step(arch, grid, Δt) = convert(eltype(grid), Δt)

# Whether `Δt` is not yet a valid time step (NaN, infinite or non-positive, as during model
# construction), so that operator-split updates skip themselves. BreezeReactantExt overrides it
# for traced Δt, on which the guard cannot branch; traced time stepping sets `last_Δt` first.
@inline invalid_time_step(Δt) = isnan(Δt) || isinf(Δt) || Δt ≤ 0

#####
##### Interfaces (define the contract that dynamics implementations must fulfill)
#####

include("forcing_interface.jl")
include("microphysics_interface.jl")
include("supersaturation_statistics.jl")
include("dynamics_interface.jl")
include("formulation_interface.jl")

#####
##### AtmosphereModel core
#####

include("atmosphere_model.jl")

#####
##### Remaining AtmosphereModel components
#####

include("atmosphere_model_buoyancy.jl")
include("solar_position.jl")
include("mean_solar_zenith_angle.jl")
include("radiation_interface.jl")
include("approximate_radiation_updates.jl")
include("dynamics_kernel_functions.jl")
include("implicit_vertical_advection.jl")
include("density_weighted_implicit_diffusion.jl")
include("condensate_sedimentation.jl")
include("multi_region_atmosphere_model.jl")
include("multi_region_kinetic_energy.jl")
include("cell_advection_timescale.jl")
include("negative_moisture_correction.jl")
include("update_atmosphere_model_state.jl")
include("checkpointing.jl")
include("compute_hydrostatic_pressure.jl")

#####
##### Diagnostics submodule (needed before formulation submodules for helper accessors)
#####

include("Diagnostics/Diagnostics.jl")
using .Diagnostics

# set_atmosphere_model requires Diagnostics for SaturationSpecificHumidity
include("set_moisture.jl")
include("set_atmosphere_model.jl")
include("set_to_mean.jl")

# Adiabatic (FV3 na_init) initialization. The dynamics-specific twin construction
# (`adiabatic_twin_dynamics`) is extended in CompressibleEquations; the generic fallback here keeps
# the balance solver-agnostic.
include("adiabatic_balance.jl")

end
