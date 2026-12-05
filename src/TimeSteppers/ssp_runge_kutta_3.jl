using KernelAbstractions: @kernel, @index

using Oceananigans: prognostic_fields, fields
using Oceananigans.TimeSteppers:
    AbstractTimeStepper,
    next_time,
    tick_stage!,
    update_state!,
    compute_flux_bc_tendencies!,
    step_lagrangian_particles!,
    implicit_step!

using Breeze.AtmosphereModels: AtmosphereModels, AtmosphereModel, compute_pressure_correction!, make_pressure_correction!,
                                microphysics_model_update!, end_of_microphysics_update!, field_advection_scheme,
                                compute_closure_tendencies!,
                                closure_scalar_index, skip_vertical_diffusion,
                                implicit_advection_density, implicit_advection_velocities,
                                implicit_step_scheme, implicit_sedimentation_step!,
                                thermodynamic_density_name,
                                closure_before_stage_combination!, closure_before_implicit_solve!,
                                closure_before_thermodynamic_solve!, closure_after_implicit_solves!,
                                closure_after_first_solves!, implicit_dynamics_step!
using Oceananigans.Fields: Field

using Oceananigans.Utils: launch!, time_difference_in_seconds, KernelParameters
using Oceananigans.TurbulenceClosures: step_closure_prognostics!

"""
$(TYPEDEF)

A strong stability preserving (SSP) third-order Runge-Kutta time stepper.

This time stepper uses the classic SSP RK3 scheme ([Shu-Osher 2006](@cite Shu1988Efficient) form):

```math
\\begin{align*}
u^{(1)} &= u^{(0)} + Δt \\, G(u^{(0)}) \\\\
u^{(2)} &= \\frac{3}{4} u^{(0)} + \\frac{1}{4} u^{(1)} + \\frac{1}{4} Δt \\, G(u^{(1)}) \\\\
u^{(3)} &= \\frac{1}{3} u^{(0)} + \\frac{2}{3} u^{(2)} + \\frac{2}{3} Δt \\, G(u^{(2)})
\\end{align*}
```

where ``G`` above is the right-hand-side, e.g., ``\\partial_t u = G(u)``.

Each stage can be written in the form:
```math
u^{(m)} = (1 - α) u^{(0)} + α \\left[u^{(m-1)} + Δt \\, G(u^{(m-1)}) \\right]
```
with ``α = 1, 1/4, 2/3`` for stages 1, 2, 3 respectively.

This scheme has CFL coefficient equal to 1 and it is TVD (total variation diminishing).

Fields
======

- `α¹, α², α³`: Stage coefficients (1, 1/4, 2/3)
- `U⁰`: Storage for state at beginning of time step
- `Gⁿ`: Tendency fields at current stage
- `implicit_solver`: Optional implicit solver for diffusion
- `rounding`: Round-off treatment of the stage updates, [`RoundToNearest`](@ref) or
  [`StochasticRounding`](@ref Breeze.RoundingTreatments.StochasticRounding)
"""
struct SSPRungeKutta3{FT, U0, TG, TI, R} <: AbstractTimeStepper
    α¹ :: FT
    α² :: FT
    α³ :: FT
    U⁰ :: U0
    Gⁿ :: TG
    implicit_solver :: TI
    rounding :: R
end

# The stage updates every prognostic explicitly, then solves the closure's prognostics that ask to come first, then
# momentum and the tracers in the order of the prognostic fields, the thermodynamic variable last
AtmosphereModels.closure_prognostics_solved_first(::AtmosphereModel{<:Any, <:Any, <:Any, <:SSPRungeKutta3}) = true

# A Shu-Osher stage u^(m) = (1 - α) u^(0) + α (u^(m-1) + Δt G) sits at cₘ = αₘ (cₘ₋₁ + 1)
AtmosphereModels.stage_abscissae(ts::SSPRungeKutta3) = (ts.α¹, ts.α² * (ts.α¹ + 1))

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Construct an `SSPRungeKutta3` on `grid` with `prognostic_fields` as described
by [Shu and Osher (1988)](@cite Shu1988Efficient).

Keyword Arguments
=================

- `implicit_solver`: Optional implicit solver for diffusion. Default: `nothing`
- `Gⁿ`: Tendency fields at current stage. Default: similar to `prognostic_fields`
- `U⁰`: Storage for the state at the beginning of the step. Default: similar to
  `prognostic_fields`. Accepting it as a keyword lets callers (e.g. the adiabatic-balance
  twin) alias another stepper's tendency storage instead of allocating fresh fields.
- `rounding`: Round-off treatment of the stage updates. Default: [`RoundToNearest`](@ref).
  With [`StochasticRounding`](@ref Breeze.RoundingTreatments.StochasticRounding), each stage is evaluated in increment form,
  ``u^{(m)} = u^{(0)} + α \\left[ (u^{(m-1)} - u^{(0)}) + Δt \\, G \\right]``, and the sum is
  rounded stochastically, so increments below the resolution of ``u`` are not lost on average.
  The vertically-implicit solves and the pressure correction stay round-to-nearest.

```jldoctest
using Oceananigans, Breeze

grid = RectilinearGrid(Float32; size=(4, 4, 4), extent=(1, 1, 1))
model = AtmosphereModel(grid; timestepper_kwargs = (; rounding = StochasticRounding(seed = 42)))
model.timestepper.rounding

# output
StochasticRounding(seed=42, summation=WidenedSum())
```

References
==========

Shu, C.-W., & Osher, S. (1988). Efficient implementation of essentially non-oscillatory
    shock-capturing schemes. Journal of Computational Physics, 77(2), 439-471.
"""
function SSPRungeKutta3(grid, prognostic_fields;
                        dynamics = nothing,
                        implicit_solver::TI = nothing,
                        cache_advecting_state = false,   # accepted for TimeStepper-call uniformity; unused
                        moisture_forcing_names = nothing, # accepted for TimeStepper-call uniformity; unused
                        microphysical_names = (),         # accepted for TimeStepper-call uniformity; unused
                        Gⁿ::TG = map(similar, prognostic_fields),
                        U⁰::U0 = map(similar, prognostic_fields),
                        rounding = RoundToNearest()) where {TI, TG, U0}

    FT = eltype(grid)
    rounding = materialize_rounding(rounding, grid.architecture)
    R = typeof(rounding)

    # SSP RK3 stage coefficients
    α¹ = FT(1)
    α² = FT(1//4)
    α³ = FT(2//3)

    return SSPRungeKutta3{FT, U0, TG, TI, R}(α¹, α², α³, U⁰, Gⁿ, implicit_solver, rounding)
end

@regional SSPRungeKutta3

#####
##### Stage update kernel
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Apply an SSP RK3 substep with coefficient ``α``:
```math
u^{(m)} = (1 - α) u^{(0)} + α \\left[ u^{(m-1)} + Δt \\, G \\right]
```
where ``u^{(0)}`` is stored in the time stepper, ``u^{(m-1)}`` is the current field value,
and ``G`` is the current tendency. The sum is rounded by the time stepper's round-off treatment
(see [`StochasticRounding`](@ref Breeze.RoundingTreatments.StochasticRounding)).
"""
ssp_rk3_substep!(model, Δt, α) = @apply_regionally launch_ssp_rk3_substep!(model, Δt, α)

function launch_ssp_rk3_substep!(model, Δt, α)
    grid = model.grid
    arch = grid.architecture
    U⁰ = model.timestepper.U⁰
    Gⁿ = model.timestepper.Gⁿ
    kernel_Δt = kernel_time_step(arch, grid, Δt)

    prognostic = prognostic_fields(model)
    names = keys(prognostic)
    thermodynamic_name = thermodynamic_density_name(model.formulation)
    rounding = model.timestepper.rounding

    closure_before_stage_combination!(model.closure_fields, model.closure, model, kernel_Δt, α)

    # The stage starts from the present surface pressure (on a pressure-level grid, see
    # `layer_mass_scalar_stages.jl`; nothing otherwise)
    store_previous_surface_pressure!(grid)
    scalar_names = layer_mass_scalar_names(model)

    for (field_number, (name, u, u⁰, G)) in enumerate(zip(names, prognostic, U⁰, Gⁿ))
        key = rounding_key(rounding, model.clock.iteration, model.clock.stage, field_number)
        scalar = Val(name ∈ scalar_names)
        launch_scalar_ssp_rk3_substep!(grid, scalar, rounding, arch, u, u⁰, G, kernel_Δt, α, key)
    end

    # The closure's prognostics that ask for it are solved first, so that the diffusivities of the other solves can be
    # those of the solved closure prognostics
    for (name, u) in zip(names, prognostic)
        AtmosphereModels.solved_before_other_variables(model.closure, name) || continue
        closure_before_implicit_solve!(model.closure_fields, model.closure, model, name)
        implicit_stage_step!(model, name, u, α * Δt)
    end
    closure_after_first_solves!(model.closure_fields, model.closure, model, α * Δt)

    for (name, u) in zip(names, prognostic)
        # Dynamics-specific prognostics (the compressible dry density, the kinematic driver's
        # density) are advanced explicitly and have no diffusivity to apply; momentum and every
        # scalar take the solve, momentum with `field_index = nothing` (viscosity) and the
        # scalars with their position in the closure's scalar names (see `closure_scalar_index`).
        skip_vertical_diffusion(model, name) && continue
        AtmosphereModels.solved_before_other_variables(model.closure, name) && continue

        # The thermodynamic variable's solve waits for the tracers' solves (see below)
        name === thermodynamic_name && continue

        closure_before_implicit_solve!(model.closure_fields, model.closure, model, name)
        implicit_stage_step!(model, name, u, α * Δt)
    end

    # The tracers' solves have just moved sedimenting condensate implicitly. Move its content
    # with it, from the state the solves produced, and only then solve the thermodynamic
    # variable, so the moved content takes the same transport and diffusion as the rest of the
    # field (see `implicit_sedimentation_step!`).
    isnothing(model.timestepper.implicit_solver) || implicit_sedimentation_step!(model, α * Δt, model.velocities)
    closure_before_thermodynamic_solve!(model.closure_fields, model.closure, model, α * Δt)
    implicit_stage_step!(model, thermodynamic_name, prognostic[thermodynamic_name], α * Δt)
    closure_after_implicit_solves!(model.closure_fields, model.closure, model, α * Δt)

    return nothing
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Apply the vertically-implicit solve of the prognostic `u` named `name` over `Δt`: the
first-order upwind remainder of adaptive implicit vertical advection and the vertically-implicit
closure diffusion, in one tridiagonal system. A no-op when the time stepper has no implicit solver.
"""
function implicit_stage_step!(model, name, u, Δt)
    # The implicit solve must carry the reference density whenever it runs at all: the
    # diffusion half is mass-flux weighted for the z-Center prognostics, and adaptive implicit
    # vertical advection adds a density-weighted advection contribution on top.
    #
    # The guard is on the *solver*, not on `needs_implicit_solver(advection)`: that predicate
    # is false for `advection = nothing` and for ordinary WENO, so keying on it would drop the
    # density, and hence the mass-flux weighting, for every vertically-implicit closure
    # without adaptive-implicit advection, the single-column configuration included.
    isnothing(model.timestepper.implicit_solver) && return nothing

    field_index = closure_scalar_index(model, name)
    advection = field_advection_scheme(model.advection, name)

    implicit_step!(u,
                   model.timestepper.implicit_solver,
                   model.closure,
                   model.closure_fields,
                   field_index,
                   model.clock,
                   fields(model),
                   Δt,
                   implicit_step_scheme(advection),
                   implicit_advection_velocities(model.dynamics, model.velocities, name,
                                                 model.microphysics, model.microphysical_fields),
                   implicit_advection_density(model.dynamics, model.formulation, name))

    return nothing
end

# The points a stage update visits: the whole grid, except for a prognostic that is reduced in
# the vertical (the surface pressure of `HydrostaticDynamics`), which has one level to update.
ssp_rk3_substep_parameters(grid, u) = :xyz

function ssp_rk3_substep_parameters(grid, ::Field{<:Any, <:Any, Nothing})
    Nx, Ny, _ = size(grid)
    return KernelParameters(1:Nx, 1:Ny, 1:1)
end

# Round-to-nearest keeps the original Shu-Osher kernel, so the default is bitwise unchanged.
launch_ssp_rk3_substep!(::RoundToNearest, arch, grid, u, u⁰, G, Δt, α, key) =
    launch!(arch, grid, ssp_rk3_substep_parameters(grid, u), _ssp_rk3_substep!, u, u⁰, G, Δt, α)

launch_ssp_rk3_substep!(rounding, arch, grid, u, u⁰, G, Δt, α, key) =
    launch!(arch, grid, ssp_rk3_substep_parameters(grid, u), _rounded_ssp_rk3_substep!, u, u⁰, G, Δt, α, rounding, key)

@kernel function _ssp_rk3_substep!(u, u⁰, G, Δt, α)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        # u^(m) = (1 - α) * u^(0) + α * (u^(m-1) + Δt * G)
        u[i, j, k] = (1 - α) * u⁰[i, j, k] + α * (u[i, j, k] + Δt * G[i, j, k])
    end
end

# The same stage in increment form, u^(m) = u^(0) + δ with δ = α [(u^(m-1) - u^(0)) + Δt G],
# so the only rounding that matters, that of u^(0) + δ, is done by `rounded_add`. The difference
# u^(m-1) - u^(0) is exact (Sterbenz) whenever the two are within a factor of two.
@kernel function _rounded_ssp_rk3_substep!(u, u⁰, G, Δt, α, rounding, key)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        u⁰ᵢ = u⁰[i, j, k]
        δ = α * ((u[i, j, k] - u⁰ᵢ) + Δt * G[i, j, k])
        u[i, j, k] = rounded_add(rounding, u⁰ᵢ, δ, i, j, k, key)
    end
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Copy prognostic fields to `U⁰` storage for use in later RK3 stages.
"""
function store_initial_state!(model)
    U⁰ = model.timestepper.U⁰
    for (u⁰, u) in zip(U⁰, prognostic_fields(model))
        copy_parent!(u⁰, u)
    end

    # On a pressure-level grid the stages recombine the masses of the scalars per unit area
    store_initial_layer_masses!(model.grid, U⁰, layer_mass_scalar_names(model))

    return nothing
end

#####
##### Time stepping
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Step forward `model` one time step ``Δt`` with the SSP RK3 method.

The algorithm is:

```math
\\begin{align*}
u^{(1)} &= u^{(0)} + Δt \\, G(u^{(0)}) \\\\
u^{(2)} &= \\frac{3}{4} u^{(0)} + \\frac{1}{4} u^{(1)} + \\frac{1}{4} Δt \\, G(u^{(1)}) \\\\
u^{(3)} &= \\frac{1}{3} u^{(0)} + \\frac{2}{3} u^{(2)} + \\frac{2}{3} Δt \\, G(u^{(2)})
\\end{align*}
```

where ``G`` above is the right-hand-side, e.g., ``∂u/∂t = G(u)``.

The tendencies are evaluated at the Butcher abscissae ``c = (0, 1, 1/2)``: ``u^{(2)}``
approximates the solution at the *midpoint* of the step, so the clock steps back by ``Δt/2``
after the second stage. This keeps third-order accuracy for a time-dependent right-hand side.
"""
function OceananigansTimeSteppers.time_step!(model::AtmosphereModel{<:Any, <:Any, <:Any, <:SSPRungeKutta3}, Δt; callbacks=[])

    # Be paranoid and prepare at iteration 0, in case run! is not used:
    maybe_prepare_first_time_step!(model, Δt, callbacks)

    ts = model.timestepper
    α¹ = ts.α¹
    α² = ts.α²
    α³ = ts.α³

    # u^(1) sits at tⁿ + Δt but u^(2) at tⁿ + Δt/2; evaluating G(u^(2)) at tⁿ + Δt breaks third order
    c¹, c² = AtmosphereModels.stage_abscissae(ts)  # = 1, 1/2

    # Compute the next time a priori to reduce floating point error accumulation; `next_time`
    # also serves a calendar clock, whose `time` cannot take a `Δt` in seconds directly.
    tⁿ⁺¹ = next_time(model.clock, Δt)

    # Store u^(0) for use in stages 2 and 3
    store_initial_state!(model)

    #
    # First stage: u^(1) = u^(0) + Δt * G(u^(0))
    #

    compute_flux_bc_tendencies!(model)
    compute_closure_tendencies!(model)
    ssp_rk3_substep!(model, Δt, α¹)

    compute_pressure_correction!(model, Δt)
    make_pressure_correction!(model, Δt)

    tick_stage!(model.clock, c¹ * Δt)
    update_state!(model, callbacks; compute_tendencies = true)

    #
    # Second stage: u^(2) = 3/4 u^(0) + 1/4 (u^(1) + Δt * G(u^(1)))
    #

    compute_flux_bc_tendencies!(model)
    compute_closure_tendencies!(model)
    ssp_rk3_substep!(model, Δt, α²)

    compute_pressure_correction!(model, α² * Δt)
    make_pressure_correction!(model, α² * Δt)

    # Back to tⁿ + Δt/2, the abscissa of u^(2); `corrected_Δt` below restores the Δt/2.
    tick_stage!(model.clock, (c² - c¹) * Δt)
    AtmosphereModels.update_state_between_radiation_solves!(model, callbacks)

    #
    # Third stage: u^(3) = 1/3 u^(0) + 2/3 (u^(2) + Δt * G(u^(2)))
    #

    compute_flux_bc_tendencies!(model)
    compute_closure_tendencies!(model)
    ssp_rk3_substep!(model, Δt, α³)

    compute_pressure_correction!(model, α³ * Δt)
    make_pressure_correction!(model, α³ * Δt)

    # Adjust final time-step to reduce floating point error accumulation
    corrected_Δt = time_difference_in_seconds(tⁿ⁺¹, model.clock.time)
    tick_stage!(model.clock, corrected_Δt, Δt)

    step_closure_prognostics!(model.closure_fields, model.closure, model, Δt)
    implicit_dynamics_step!(model.dynamics, model, Δt)

    AtmosphereModels.update_state_between_radiation_solves!(model, callbacks)

    # Apply the operator-split microphysics update exactly once per step, on the post-RK
    # state just refreshed by `update_state!`. A no-op for tendency-interface schemes.
    microphysics_model_update!(model.microphysics, model)
    end_of_microphysics_update!(model.dynamics, model)

    # Advect particles once per step, over the full Δt, with the velocity of the state
    # just refreshed to tⁿ⁺¹: Xⁿ⁺¹ = Xⁿ + Δt u(Xⁿ, tⁿ⁺¹) — consistent, but first order,
    # and so lower order than the dycore. A stage-wise update is possible in principle
    # (X obeys dX/dt = u like any prognostic, so the SSP combination applies to it too),
    # but would need Xⁿ stored alongside the current position, since every SSP stage
    # recombines with u⁰. Oceananigans' low-storage RK3 needs no such storage only
    # because its per-stage increments sum to Δt; the SSP stage coefficients do not
    # (α¹ + α² + α³ = 23/12), so pushing with them stage by stage would be wrong.
    step_lagrangian_particles!(model, Δt)

    return nothing
end

Oceananigans.prognostic_state(::SSPRungeKutta3) = nothing
Oceananigans.restore_prognostic_state!(timestepper::SSPRungeKutta3, ::Nothing) = timestepper
