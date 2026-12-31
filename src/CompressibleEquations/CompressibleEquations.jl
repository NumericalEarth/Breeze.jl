"""
    CompressibleEquations

Module implementing fully compressible dynamics for atmosphere models.

The compressible formulation directly time-steps the dry-air density as a prognostic
variable and computes pressure from the ideal gas law. This formulation does not filter
acoustic waves, so explicit time-stepping with small time steps (or acoustic
substepping) is required.

The fully compressible Euler equations in conservation form, with dry air as the mass
and momentum carrier, are:

```math
\\begin{aligned}
&\\text{Dry mass:} && \\partial_t \\rho^d + \\boldsymbol{\\nabla \\cdot} (\\rho^d \\boldsymbol{u}) = 0 \\\\
&\\text{Momentum:} && \\partial_t (\\rho^d \\boldsymbol{u}) + \\boldsymbol{\\nabla \\cdot} (\\rho^d \\boldsymbol{u} \\boldsymbol{u}) = - q^d \\boldsymbol{\\nabla} p - \\rho^d g \\hat{\\boldsymbol{z}} + \\rho^d \\boldsymbol{f} + \\boldsymbol{\\nabla \\cdot \\mathcal{T}}
\\end{aligned}
```

Here ``q^d = ρ^d / ρ = 1 - q^t`` is the dry-air mass fraction, which carries the mixture pressure
gradient and gravity onto the dry-air momentum, and ``ρ = ρ^d + ρ^t`` is the total density. See
[Compressible dynamics](@ref Compressible-section) for the derivation.

Pressure is computed from the ideal gas law:
```math
p = \\rho R^m T
```
where ``R^m`` is the mixture gas constant and ``\\rho`` is the total density.
"""
module CompressibleEquations

export
    CompressibleDynamics,
    CompressibleModel,
    AcousticSubstepper,
    SplitExplicitTimeDiscretization,
    AcousticOuterScheme,
    WickerSkamarock3,
    stage_fractions,
    AcousticSubstepDistribution,
    ProportionalSubsteps,
    ConstantSubstepSize,
    MonolithicFirstStage,
    AcousticColumnSolve,
    SeparateColumnLaunches,
    TwoSweepColumn,
    ThreeSweepColumn,
    AcousticSubstepOrdering,
    TerrainRelativeFlux,
    CartesianVerticalMomentum,
    LaunchConfiguration,
    FusedHorizontalMomentumUpdate,
    AcousticDampingStrategy,
    NoDivergenceDamping,
    ThermalDivergenceDamping,
    DirectDivergenceDamping,
    UpperSponge,
    AbstractRamp,
    LinearRamp,
    CubicRamp,
    Sin2Ramp,
    GaussianRamp,
    ExplicitTimeStepping,
    prepare_acoustic_cache!,
    freeze_linearization_state!,
    acoustic_rk3_substep_loop!,
    compute_transport_density_tendency!,
    scalar_state_dry_density

using DocStringExtensions: TYPEDEF
using Adapt: Adapt, adapt
using KernelAbstractions: @kernel, @index

using Oceananigans: Oceananigans, Center, Face, CenterField, XFaceField, YFaceField, ZFaceField,
                    KernelFunctionOperation
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Fields: AbstractField
using Oceananigans.Grids: rnode, znode, halo_size
using Oceananigans.Operators: ℑxᶜᵃᵃ, ℑxᶠᵃᵃ, ℑyᵃᶜᵃ, ℑyᵃᶠᵃ, ℑzᵃᵃᶠ,
                              ∂zᶜᶜᶜ, ∂zᶜᶜᶠ, divᶜᶜᶜ
using Oceananigans.Utils: prettysummary, launch!, KernelParameters, @apply_regionally, construct_regionally

using Breeze.AtmosphereModels: AtmosphereModels, AtmosphereModel, grid_moisture_fractions,
                               base_pressure, standard_pressure, thermodynamic_density,
                               thermodynamic_density_name, specific_prognostic_moisture,
                               moisture_prognostic_name, condensate_field_names, condensate_liquid_fraction,
                               prognostic_moisture_phase_fractions, saturation_adjusted_equilibrium,
                               total_condensate_density, kernel_time_step, fill_horizontal_velocity_halos!,
                               copy_parent!
using Breeze.PotentialTemperatureFormulations: PotentialTemperatureFormulations, LiquidIcePotentialTemperatureFormulation
using Breeze.Solvers: NewtonSolver
using Breeze.Utils: safe_divide
using Breeze.RoundingTreatments: RoundToNearest, offset_rounding_key, rounded_add, rounding_key, rounding_error
using Breeze.Thermodynamics: absolute_zero_latent_heat, mixture_heat_capacity, mixture_gas_constant, dry_air_gas_constant, MoistureMassFractions,
                             vapor_equivalent_heat_capacity, condensate_latent_energy, exner_exponent,
                             VaporEquivalentExponent, DryExponent,
                             reject_renamed_surface_pressure,
                             vapor_gas_constant, ExnerReferenceState, temperature, temperature_and_sensitivity,
                             equilibrated_surface, saturation_vapor_pressure,
                             PlanarLiquidSurface, PlanarIceSurface, PlanarMixedPhaseSurface,
                             LiquidIceDensityState
using Breeze.Utils: @regional, TYPEDSIGNATURES_WITH_DEFAULTS, unval

using ReactantCore: @trace, Binomial

include("time_discretizations.jl")
include("compressible_dynamics.jl")
include("compressible_buoyancy.jl")

# Define type alias after CompressibleDynamics is defined
const CompressibleModel = AtmosphereModel{<:CompressibleDynamics}

include("compressible_density_tendency.jl")
include("compressible_time_stepping.jl")
include("tridiagonal_column_batches.jl")
include("shared_layout_arrays.jl")
include("acoustic_substepping.jl")
include("two_sweep_acoustic_column.jl")
include("three_sweep_acoustic_column.jl")
include("terrain_compressible_physics.jl")
include("adjoint_pressure_flux.jl")
include("fused_horizontal_momentum_update.jl")

end # module
