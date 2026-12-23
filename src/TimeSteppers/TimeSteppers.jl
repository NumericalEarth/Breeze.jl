"""
TimeSteppers module for Breeze.jl

Provides time stepping schemes for AtmosphereModel, including:
- `SSPRungeKutta3`: Standard SSP RK3 scheme for explicit time stepping
- `MultirateInfinitesimalStep`: multirate infinitesimal step methods with acoustic substepping,
  the default for compressible dynamics with a split-explicit time discretization
- `AcousticRungeKutta3`: Wicker-Skamarock RK3 with acoustic substepping for compressible dynamics
- `GravityWaveMultirateInfinitesimalStep`: multirate infinitesimal step methods with gravity-wave
  substepping for hydrostatic dynamics
"""
module TimeSteppers

export SSPRungeKutta3, AcousticRungeKutta3, MultirateInfinitesimalStep,
       GravityWaveMultirateInfinitesimalStep,
       MultirateInfinitesimalStepTableau, multirate_infinitesimal_step_tableau,
       store_initial_state!,
       ssp_rk3_substep!,
       maybe_prepare_first_time_step!,
       prepare_first_time_step!

using Breeze.Utils: TYPEDSIGNATURES_WITH_DEFAULTS, foreach_name, name_position, select_names, unval, with_index

using DocStringExtensions: TYPEDEF
using Oceananigans: Oceananigans
using Oceananigans.Advection: AdaptiveImplicitVerticalAdvection
using Oceananigans.TimeSteppers: TimeSteppers as OceananigansTimeSteppers,
                                 update_state!, maybe_prepare_first_time_step!, reconcile_state!
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Utils: @apply_regionally
using Breeze.Utils: @regional
using Breeze.AtmosphereModels: AtmosphereModels, kernel_time_step, copy_parent!, SeparateTracerKernels, FusedTracerKernels
using Breeze.RoundingTreatments: RoundToNearest, materialize_rounding, rounded_add, rounding_key
using Breeze.AtmosphereModels: prognostic_momentum_field_names, prognostic_dynamics_field_names
using Breeze.PressureLevelDiscretization: PressureLevelGrid, MultiRegionPressureLevelGrid, scalar_layer_mass, layer_mass_tendency,
                                          scalar_density_from_layer_mass, store_previous_surface_pressure!, layer_mass

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Prepare `model`, at iteration 0, for a first time step of `Δt`: set `clock.last_Δt`, reconcile
the state and `update_state!`, which at initialization also computes the initial radiative
fluxes. `time_step!` does this itself at iteration 0 (`maybe_prepare_first_time_step!`), so
eager stepping needs no call.

Under Reactant the iteration is traced, so `time_step!` cannot tell that it starts the run and
skips the preparation. A traced loop of `time_step!` (a calibration window, say) then calls
`prepare_first_time_step!` before the loop; `BreezeReactantExt` computes the initial radiative
fluxes explicitly there, and refreshes the tendencies with them. Without it the first step would
use the diffusivities, tendencies and radiative fluxes the model held before the trace.

```jldoctest
using Breeze
using Breeze.TimeSteppers: prepare_first_time_step!

grid = RectilinearGrid(size=4, z=(0, 1000), topology=(Flat, Flat, Bounded))
model = AtmosphereModel(grid)
prepare_first_time_step!(model, 10)
model.clock.last_Δt

# output
10.0
```
"""
prepare_first_time_step!(model, Δt) = maybe_prepare_first_time_step!(model, Δt, [])

include("ssp_runge_kutta_3.jl")
include("closure_implicit_solves.jl")
include("layer_mass_scalar_stages.jl")
include("acoustic_substep_helpers.jl")
include("acoustic_runge_kutta_3.jl")
include("multirate_infinitesimal_step_coefficients.jl")
include("multirate_infinitesimal_step.jl")
include("single_column_multirate_infinitesimal_step.jl")
include("gravity_wave_multirate_infinitesimal_step.jl")
include("captured_time_steps.jl")

# Resolve Breeze's time stepper names in a Breeze-owned function, so that no Oceananigans
# `TimeStepper` method is overwritten (Oceananigans also defines `TimeStepper(::Val{:SSPRungeKutta3})`).
AtmosphereModels.atmosphere_time_stepper(::Val{:SSPRungeKutta3}, args...; kwargs...) =
    SSPRungeKutta3(args...; kwargs...)

AtmosphereModels.atmosphere_time_stepper(::Val{:AcousticRungeKutta3}, args...; kwargs...) =
    AcousticRungeKutta3(args...; kwargs...)

AtmosphereModels.atmosphere_time_stepper(::Val{:MultirateInfinitesimalStep}, args...; kwargs...) =
    MultirateInfinitesimalStep(args...; kwargs...)

AtmosphereModels.atmosphere_time_stepper(::Val{:GravityWaveMultirateInfinitesimalStep}, args...; kwargs...) =
    GravityWaveMultirateInfinitesimalStep(args...; kwargs...)

end # module
