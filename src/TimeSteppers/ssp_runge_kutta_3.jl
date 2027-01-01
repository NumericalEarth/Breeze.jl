using KernelAbstractions: @kernel, @index

using Oceananigans: prognostic_fields, fields, location
using Oceananigans.Grids: Face
using Oceananigans.Solvers: BatchedTridiagonalSolver
using Oceananigans.TimeSteppers:
    AbstractTimeStepper,
    next_time,
    tick_stage!,
    update_state!,
    compute_flux_bc_tendencies!,
    step_lagrangian_particles!,
    implicit_step!

using Breeze.AtmosphereModels: AtmosphereModels, AtmosphereModel, compute_pressure_correction!, make_pressure_correction!,
                                microphysics_model_update!, field_advection_scheme,
                                compute_closure_tendencies!,
                                closure_scalar_index, skip_vertical_diffusion,
                                implicit_advection_density, implicit_advection_velocities,
                                implicit_step_scheme, implicit_sedimentation_step!,
                                thermodynamic_density_name,
                                closure_before_stage_combination!, closure_before_implicit_solve!,
                                closure_before_thermodynamic_solve!, closure_after_implicit_solves!,
                                closure_after_first_solves!, closure_store_initial_state!

using Breeze.CompressibleEquations: implicit_steps_in_place!

using Oceananigans.Utils: launch!, time_difference_in_seconds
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
- `U⁰`: Scratch storage for the initial values at indices updated by the stage kernels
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
stage_abscissae(ts::SSPRungeKutta3) = (ts.α¹, ts.α² * (ts.α¹ + 1))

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

# The closure exchanges halos across regions before the explicit update and between implicit solves.
"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Apply an SSP RK3 substep with coefficient ``α``:
```math
u^{(m)} = (1 - α) u^{(0)} + α \\left[ u^{(m-1)} + Δt \\, G \\right]
```
where ``u^{(0)}`` is stored in the time stepper, ``u^{(m-1)}`` is the current field value,
and ``G`` is the current tendency. The sum is rounded by the time stepper's round-off treatment
(see [`StochasticRounding`](@ref Breeze.RoundingTreatments.StochasticRounding)). The vertically implicit solves follow.
"""
function ssp_rk3_substep!(model, Δt, α, save_initial=Val(false))
    kernel_Δt = kernel_time_step(model.grid.architecture, model.grid, Δt)
    closure_before_stage_combination!(model.closure_fields, model.closure, model, kernel_Δt, α)
    @apply_regionally launch_ssp_rk3_substep!(model, kernel_Δt, α, save_initial)
    implicit_stage_solves!(model, α * Δt)
    return nothing
end

# u = (1 - α) u⁰ + α (u + Δt G)
function launch_ssp_rk3_substep!(model, kernel_Δt, α, save_initial)
    grid = model.grid
    arch = grid.architecture
    U⁰ = model.timestepper.U⁰
    Gⁿ = model.timestepper.Gⁿ
    prognostic = prognostic_fields(model)
    rounding = model.timestepper.rounding
    field_numbers = ntuple(identity, Val(length(prognostic)))

    map(field_numbers, values(prognostic), values(U⁰), values(Gⁿ)) do field_number, u, u⁰, G
        key = rounding_key(rounding, model.clock.iteration, model.clock.stage, field_number)
        launch_ssp_rk3_substep!(rounding, arch, grid, u, u⁰, G, kernel_Δt, α, key, save_initial)
        return nothing
    end

    return nothing
end

function implicit_stage_solves!(model, Δt_stage)
    # The step enters every coefficient of the column sweeps and the closure's hooks: in the float type of the grid.
    Δt = kernel_time_step(model.grid.architecture, model.grid, Δt_stage)
    solve!(names) = @apply_regionally solve_stage_fields!(model, names, Δt)
    solved(name) = !skip_vertical_diffusion(model, name)
    sediment!() = @apply_regionally sediment_stage_fields!(model, Δt)
    implicit_solves_with_closure_hooks!(solve!, solved, sediment!, model, Δt)
    return nothing
end

solve_stage_fields!(model, names, Δt) = solve_stage_fields!(model, names, Δt, model.timestepper.implicit_solver)

solve_stage_fields!(model, names, Δt, ::Nothing) = nothing

function solve_stage_fields!(model, names, Δt, implicit_solver)
    prognostic = prognostic_fields(model)
    foreach(name -> implicit_stage_step!(model, name, prognostic[name], Δt), names)
    return nothing
end

# The solves of `names` depend on no other of them, so one column thread sweeps several fields, as in the acoustic
# stepper (`implicit_steps_in_place!`): the fields weighted with one density together. The solutions are bitwise those of
# `implicit_stage_step!`. A field on the z-faces with a prescribed value at the top is solved alone, because the sweep of
# several fields does not add that value to the right-hand side.
function solve_stage_fields!(model, names, Δt, implicit_solver::BatchedTridiagonalSolver)
    prognostic = prognostic_fields(model)
    density(name) = implicit_advection_density(model.dynamics, model.formulation, name)

    alone = filter(name -> has_prescribed_top_value(prognostic[name]), names)
    foreach(name -> implicit_stage_step!(model, name, prognostic[name], Δt), alone)

    remaining = filter(name -> name ∉ alone, names)
    while !isempty(remaining)
        ρ = density(first(remaining))
        together = filter(name -> density(name) === ρ, remaining)
        requests = map(name -> stage_implicit_request(model, name, prognostic[name]), together)
        implicit_steps_in_place!(requests, implicit_solver, stage_solve_scratch(model.timestepper), model.closure,
                                 model.closure_fields, model.clock, fields(model), Δt, ρ)
        remaining = filter(name -> density(name) !== ρ, remaining)
    end

    return nothing
end

# The array of the solver and two tendencies, which the stage has already taken and `update_state!` computes anew
stage_solve_scratch(timestepper) = (timestepper.implicit_solver.t, last(values(timestepper.Gⁿ), 2)...)

# (field, closure tracer index, scheme, velocities), with the arguments of `implicit_stage_step!`
stage_implicit_request(model, name, u) =
    (u, closure_scalar_index(model, name), implicit_step_scheme(field_advection_scheme(model.advection, name)),
     implicit_advection_velocities(model.dynamics, model.velocities, name, model.microphysics, model.microphysical_fields))

function has_prescribed_top_value(u)
    top = u.boundary_conditions.top
    return location(u, 3) === Face && !isnothing(top) && !isnothing(top.condition)
end

function sediment_stage_fields!(model, Δt)
    isnothing(model.timestepper.implicit_solver) && return nothing
    implicit_sedimentation_step!(model, Δt, model.velocities)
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

# Round-to-nearest keeps the original Shu-Osher kernel, so the default is bitwise unchanged.
launch_ssp_rk3_substep!(::RoundToNearest, arch, grid, u, u⁰, G, Δt, α, key, save_initial) =
    launch!(arch, grid, :xyz, _ssp_rk3_substep!, u, u⁰, G, Δt, α, save_initial)

launch_ssp_rk3_substep!(rounding, arch, grid, u, u⁰, G, Δt, α, key, save_initial) =
    launch!(arch, grid, :xyz, _rounded_ssp_rk3_substep!, u, u⁰, G, Δt, α, rounding, key, save_initial)

# The first stage already reads each prognostic value. Save it there instead of
# copying every field (including halos) before the step. Later stages only read
# these same :xyz indices. Specialize on the stage, even for a traced coefficient.
@inline function initial_stage_value(::Val{true}, u⁰, value, i, j, k)
    initial = convert(eltype(u⁰), value)
    @inbounds u⁰[i, j, k] = initial
    return initial
end

@inline initial_stage_value(::Val{false}, u⁰, value, i, j, k) = @inbounds u⁰[i, j, k]

@kernel function _ssp_rk3_substep!(u, u⁰, G, Δt, α, save_initial)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        uᵢ = u[i, j, k]
        u⁰ᵢ = initial_stage_value(save_initial, u⁰, uᵢ, i, j, k)
        # u^(m) = (1 - α) * u^(0) + α * (u^(m-1) + Δt * G)
        u[i, j, k] = (1 - α) * u⁰ᵢ + α * (uᵢ + Δt * G[i, j, k])
    end
end

# The same stage in increment form, u^(m) = u^(0) + δ with δ = α [(u^(m-1) - u^(0)) + Δt G],
# so the only rounding that matters, that of u^(0) + δ, is done by `rounded_add`. The difference
# u^(m-1) - u^(0) is exact (Sterbenz) whenever the two are within a factor of two.
@kernel function _rounded_ssp_rk3_substep!(u, u⁰, G, Δt, α, rounding, key, save_initial)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        uᵢ = u[i, j, k]
        u⁰ᵢ = initial_stage_value(save_initial, u⁰, uᵢ, i, j, k)
        δ = α * ((uᵢ - u⁰ᵢ) + Δt * G[i, j, k])
        u[i, j, k] = rounded_add(rounding, u⁰ᵢ, δ, i, j, k, key)
    end
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Copy prognostic fields to `U⁰` storage for use in later RK3 stages.
"""
function store_initial_state!(model)
    U⁰ = model.timestepper.U⁰
    map(copy_parent!, values(U⁰), values(prognostic_fields(model)))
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
    c¹, c² = stage_abscissae(ts)  # = 1, 1/2

    # Compute the next time a priori to reduce floating point error accumulation; `next_time`
    # also serves a calendar clock, whose `time` cannot take a `Δt` in seconds directly.
    tⁿ⁺¹ = next_time(model.clock, Δt)

    #
    # First stage: u^(1) = u^(0) + Δt * G(u^(0))
    #

    # The first stage's kernels store U⁰; a closure that reads more of it than they update stores that here
    closure_store_initial_state!(model.closure_fields, model.closure, model, ts.U⁰)

    compute_flux_bc_tendencies!(model)
    compute_closure_tendencies!(model)
    ssp_rk3_substep!(model, Δt, α¹, Val(true))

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
    update_state!(model, callbacks; compute_tendencies = true)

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

    # Apply the operator-split microphysics update exactly once per step, to the post-RK state.
    # A no-op for tendency-interface schemes.
    microphysics_model_update!(model.microphysics, model)

    # The state the next step starts from: solves scheduled radiation and builds the tendencies
    # of the next step's first stage.
    update_state!(model, callbacks; compute_tendencies = true)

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
