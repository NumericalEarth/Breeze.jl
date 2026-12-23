using ..Thermodynamics: Thermodynamics, ThermodynamicConstants

using Oceananigans: Oceananigans, AbstractModel, Center, CenterField, Clock, Field,
                    Centered, fields, prognostic_fields
using Oceananigans.Advection: Advection, adapt_advection_order, cell_advection_timescale, materialize_advection
using Oceananigans.AbstractOperations: @at
using Oceananigans.Architectures: Architectures, on_architecture
using Oceananigans.BoundaryConditions: FieldBoundaryConditions, regularize_field_boundary_conditions, needs_implicit_solver
using Oceananigans.Diagnostics: Diagnostics as OceananigansDiagnostics, NaNChecker
using Oceananigans.Fields: TracerFields
using Oceananigans.Models: Models, validate_model_halo, validate_tracer_advection
using Oceananigans.TimeSteppers: TimeSteppers, TimeStepper, AbstractLagrangianParticles, step_lagrangian_particles!

"""
    atmosphere_time_stepper(name, args...; kwargs...)

Build the time stepper `name` (a `Symbol` or an `AbstractTimeStepper`) for an `AtmosphereModel`.
Breeze's own steppers (`:SSPRungeKutta3`, `:AcousticRungeKutta3`) extend this function in
`Breeze.TimeSteppers`; every other name falls through to `Oceananigans.TimeSteppers.TimeStepper`.
Resolving names here, rather than by extending `TimeStepper`, keeps Breeze from overwriting
methods that Oceananigans defines for the same names.
"""
atmosphere_time_stepper(name::Symbol, args...; kwargs...) = atmosphere_time_stepper(Val(name), args...; kwargs...)
atmosphere_time_stepper(name, args...; kwargs...) = TimeStepper(name, args...; kwargs...)
using Oceananigans.TurbulenceClosures: implicit_diffusion_solver, build_closure_fields,
                                       closure_required_tracers, VerticallyImplicitTimeDiscretization
using Oceananigans.TimeSteppers: time_discretization
using Oceananigans.Utils: launch!, prettytime, prettykeys, with_tracers

# AtmosphereModel-specific momentum-advection validation. The compressible core advects momentum in
# flux form (`div_𝐯u`) plus the curvilinear curvature term `U_dot_∇u_metric`, so any flux-form scheme
# is valid on every grid — including `OrthogonalSphericalShellGrid` (where the hydrostatic ocean model
# restricts to `VectorInvariant`). We define our own validator rather than importing Oceananigans' and
# accept the requested scheme as-is.
validate_momentum_advection(momentum_advection, grid) = momentum_advection

struct DefaultValue end

const ParticlesOrNothing = Union{Nothing, AbstractLagrangianParticles}

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return `particles` unchanged. Extended for grids on which Lagrangian particle
tracking is not supported, so that the combination is rejected at construction
rather than producing wrong trajectories at run time (see
`TerrainFollowingDiscretization/lagrangian_particles.jl`).
"""
validate_particles(particles, grid) = particles

# Extended for the grids on which `AtmosphereModel` is not supported
validate_grid(grid) = nothing

tupleit(t::Tuple) = t
tupleit(t) = tuple(t)

validate_tracers(tracers) = throw(ArgumentError("tracers for AtmosphereModel must be a tuple of symbols"))

function validate_tracers(tracers::Tuple)
    for name in tracers
        name isa Symbol || throw(ArgumentError("The names of tracers for AtmosphereModel must be symbols, got $name"))
    end
    return tracers
end

mutable struct AtmosphereModel{Dyn, Frm, Arc, Tst, Grd, Clk, Thm, Mom, Moi, Buy,
                               Tmp, Sol, Vel, Trc, Adv, Cor, Frc, Mic, Cnd, Sed, Cls, Cfs, Rad, Prt, Tks} <: AbstractModel{Tst, Arc}
    architecture :: Arc
    grid :: Grd
    clock :: Clk
    dynamics :: Dyn
    formulation :: Frm
    thermodynamic_constants :: Thm
    momentum :: Mom
    moisture_density :: Moi
    temperature :: Tmp
    pressure_solver :: Sol
    velocities :: Vel
    tracers :: Trc
    buoyancy :: Buy
    advection :: Adv
    coriolis :: Cor
    forcing :: Frc
    microphysics :: Mic
    microphysical_fields :: Cnd
    sedimentation :: Sed
    timestepper :: Tst
    closure :: Cls
    closure_fields :: Cfs
    radiation :: Rad
    particles :: Prt
    tendency_kernels :: Tks
end

# Materialize the model `closure` and `coriolis` in the constructor. Scalars pass through; the
# `SingleColumnMode` module extends these for per-column *arrays* (single-column ensembles), which it
# maps/moves to the grid architecture so they can be indexed inside GPU kernels.
materialize_closure(closure, scalar_names, arch) = with_tracers(scalar_names, closure)
materialize_coriolis(coriolis, arch) = coriolis

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return an `AtmosphereModel` that uses the anelastic approximation following
[Pauluis (2008)](@cite Pauluis2008).

Arguments
=========

   * The default `dynamics` is [`AnelasticDynamics`](@ref Breeze.AnelasticEquations.AnelasticDynamics).

   * The default `formulation` is `:LiquidIcePotentialTemperature`.

   * The default `advection` scheme is `Centered(order=2)` for both momentum
     and scalars. If a single `advection` is provided, it is used for both momentum
     and scalars.

   * Alternatively, specific `momentum_advection` and `scalar_advection`
     schemes may be provided. `scalar_advection` may be a `NamedTuple` with
     a different scheme for each respective scalar, identified by name.

   * `tendency_kernels` chooses how the kernels that treat several tracers alike are launched:
     `Breeze.AtmosphereModels.SeparateTracerKernels()`, one launch per tracer, or
     `Breeze.AtmosphereModels.FusedTracerKernels()`, one launch for all of them, which computes
     every tracer with the same operations in fewer launches. Default: `nothing`, for which the
     dynamics chooses (separate kernels, except on a GPU for `HydrostaticDynamics`).

   * `particles` are Lagrangian particles to be advected with the flow,
     constructed with `Oceananigans.LagrangianParticles`. Particles are advected
     with the Cartesian velocities `model.velocities` once per time step, over the
     full `Δt`. Default: `nothing`. See the "Lagrangian particles" section of the
     documentation for details, including the treatment on terrain-following grids.

Example
=======

```jldoctest
julia> using Breeze

julia> grid = RectilinearGrid(size=(8, 8, 8), extent=(1, 2, 3));

julia> model = AtmosphereModel(grid)
AtmosphereModel{CPU, RectilinearGrid}(time = 0 seconds, iteration = 0)
├── grid: 8×8×8 RectilinearGrid{Float64, Periodic, Periodic, Bounded} on CPU with 3×3×3 halo
├── dynamics: AnelasticDynamics(p₀=101325.0, θ₀=288.0)
├── formulation: LiquidIcePotentialTemperatureFormulation
├── thermodynamic_constants: ThermodynamicConstants{Float64}
├── timestepper: SSPRungeKutta3
├── advection scheme:
│   ├── momentum: Centered(order=2)
│   ├── ρθ: Centered(order=2)
│   └── ρqᵛ: Centered(order=2)
├── forcing: @NamedTuple{ρu::Returns{Float64}, ρv::Returns{Float64}, ρw::Returns{Float64}, ρθ::Returns{Float64}, ρqᵛ::Returns{Float64}, ρE::Returns{Float64}}
├── tracers: ()
├── coriolis: Nothing
└── microphysics: Nothing
```

References
==========
Pauluis, O. (2008). Thermodynamic consistency of the anelastic approximation for a moist atmosphere.
  Journal of the Atmospheric Sciences 65, 2719–2729.
"""
function AtmosphereModel(grid;
                         clock = Clock(grid),
                         thermodynamic_constants = ThermodynamicConstants(eltype(grid)),
                         formulation = :LiquidIcePotentialTemperature,
                         dynamics = nothing,
                         velocities = nothing,
                         moisture_density = DefaultValue(),
                         tracers = tuple(),
                         coriolis = nothing,
                         boundary_conditions = NamedTuple(),
                         forcing = NamedTuple(),
                         advection = DefaultValue(),
                         momentum_advection = DefaultValue(),
                         scalar_advection = DefaultValue(),
                         closure = nothing,
                         microphysics = nothing,
                         timestepper = nothing,
                         timestepper_kwargs = NamedTuple(),
                         radiation = nothing,
                         particles::ParticlesOrNothing = nothing,
                         tendency_kernels = nothing)

    validate_grid(grid)

    # Use default dynamics if not specified
    isnothing(dynamics) && (dynamics = default_dynamics(grid, thermodynamic_constants))

    # Validate that velocity boundary conditions are only provided for dynamics that support them
    validate_velocity_boundary_conditions(dynamics, boundary_conditions)

    # Validate that the microphysics scheme is compatible with the thermodynamic constants
    validate_microphysics(microphysics, thermodynamic_constants)
    validate_microphysics_formulation(microphysics, formulation, dynamics)
    validate_microphysics_architecture(microphysics, grid.architecture)

    # Validate that the radiation's solar position can read the clock, and that its schedule
    # can be evaluated on this architecture (before anything is traced)
    validate_radiation(radiation, clock, grid.architecture)
    initialize_radiation_schedule!(radiation, clock)

    if !(advection isa DefaultValue)
        # TODO: check that tracer+momentum advection were not independently set.
        scalar_advection = momentum_advection = advection
    else
        (momentum_advection isa DefaultValue) && (momentum_advection = Centered(eltype(grid); order=2))
        (scalar_advection isa DefaultValue) && (scalar_advection = Centered(eltype(grid); order=2))
    end

    # Check halos and throw an error if the grid's halo is too small
    validate_model_halo(grid, momentum_advection, scalar_advection, closure)

    momentum_advection = validate_momentum_advection(momentum_advection, grid)
    default_scalar_advection, scalar_advection = validate_tracer_advection(scalar_advection, grid)
    particles = validate_particles(particles, grid)

    arch = grid.architecture

    # Move microphysics lookup tables to the grid architecture before boundary conditions copy them
    microphysics = on_architecture(arch, microphysics)

    tracers = tupleit(tracers) # supports tracers=:c keyword argument (for example)
    user_tracer_names = validate_tracers(tracers)

    # Prognostic-TKE closures carry their own prognostic scalar (`:ρe`). Appending it here,
    # before `prognostic_field_names`, the boundary-condition defaults, the tracer-field allocation
    # and `scalar_names`, is what makes it a first-class tracer everywhere downstream.
    # The captured name must differ from the assigned one, or the closure boxes it.
    closure_tracer_names = filter(∉(user_tracer_names), closure_required_tracers(closure))
    tracer_names = tuple(user_tracer_names..., closure_tracer_names...)
    tracers = tracer_names

    # Get field names from dynamics and formulation
    prognostic_names = prognostic_field_names(dynamics, formulation, microphysics, tracers)
    allunique(prognostic_names) ||
        throw(ArgumentError("Prognostic field names must be unique, but got $prognostic_names. " *
                            "A closure-required tracer ($(closure_required_tracers(closure))) cannot " *
                            "share its name with another prognostic field."))
    velocity_bc_names = velocity_boundary_condition_names(dynamics)
    default_bc_names = tuple(prognostic_names..., velocity_bc_names...)
    validate_boundary_condition_names(boundary_conditions, default_bc_names)
    default_boundary_conditions = NamedTuple{default_bc_names}(FieldBoundaryConditions() for _ in default_bc_names)
    boundary_conditions = merge(default_boundary_conditions, boundary_conditions)

    # Pre-create the temperature field. Stability-dependent boundary conditions like
    # `PolynomialCoefficient` read it from the model field tuple at evaluation time, but the field
    # itself has to exist before they are materialized.
    temperature = CenterField(grid)

    # Regularize boundary conditions for grid topology before creating microphysical fields
    all_names = field_names(dynamics, formulation, microphysics, tracers)
    field_boundary_conditions = regularize_field_boundary_conditions(boundary_conditions, grid, all_names)

    # Materialize atmosphere-specific boundary conditions (fill in the surface-layer θᵥ
    # diagnostic, thermodynamic constants and the closure-dependent default gustiness, route the
    # ρE and ρqᵗ interface keys onto the prognostic fields that carry them). Wall fluxes diagnose their pressure, density and θᵥ
    # from the live model fields at evaluation time, so nothing about the model state is
    # captured here.
    boundary_conditions = materialize_atmosphere_model_boundary_conditions(boundary_conditions, grid, formulation,
                                                                           dynamics, microphysics, thermodynamic_constants,
                                                                           closure)

    # Re-regularize after materialization (materialization may modify boundary conditions)
    regularized_boundary_conditions = regularize_field_boundary_conditions(boundary_conditions, grid, all_names)

    # Materialize dynamics and formulation
    dynamics = materialize_dynamics(dynamics, grid, regularized_boundary_conditions, thermodynamic_constants, microphysics, formulation)
    validate_dynamics_halo(dynamics, grid, momentum_advection, closure)
    formulation = materialize_formulation(formulation, dynamics, grid, regularized_boundary_conditions)

    # Adaptive implicit vertical advection is supported for all prognostics with SSPRungeKutta3
    # (per-substep solve) and with the acoustic time steppers (moisture and tracers via the generic
    # implicit step; momentum and the thermodynamic variable via a per-stage solve after the
    # acoustic substep loop — see TimeSteppers/acoustic_substep_helpers.jl). On terrain-following
    # grids the split partitions the contravariant velocity (see `advecting_vertical_velocity`).
    advection_needs_solver = needs_implicit_solver(momentum_advection) ||
                             needs_implicit_solver(default_scalar_advection) ||
                             any(needs_implicit_solver, values(scalar_advection))

    # Materialize momentum and velocities
    # If velocities is provided (e.g., PrescribedVelocityFields), use it
    if isnothing(velocities)
        momentum, velocities = materialize_momentum_and_velocities(dynamics, grid, regularized_boundary_conditions)
    else
        # Store velocity specification in dynamics for dispatch (e.g., PrescribedVelocityFields)
        dynamics = update_dynamics_with_velocities(dynamics, velocities)
        momentum, _ = materialize_momentum_and_velocities(dynamics, grid, regularized_boundary_conditions)
        velocities = materialize_velocities(velocities, grid)
    end

    moisture_name = moisture_prognostic_name(microphysics)

    # The closure's scalars — thermodynamic density, moisture, microphysical prognostic fields, user
    # tracers — in the order the vertically-implicit solve indexes them (see `closure_scalar_index`).
    # Resolved here, ahead of the closure, because the advection schemes below are built from these
    # names and the sedimenting condensates need those schemes.
    scalar_names = closure_scalar_names(formulation, microphysics, tracer_names)

    # Generate tracer advection scheme for each tracer
    # scalar_advection is always a NamedTuple after validate_tracer_advection (either user's partial NamedTuple or empty)
    # with_tracers fills in missing names using default_generator
    default_generator(names, initial_tuple) = default_scalar_advection
    scalar_advection_tuple = with_tracers(scalar_names, scalar_advection, default_generator, with_velocities=false)
    momentum_advection_tuple = (; momentum = momentum_advection)
    advection = merge(momentum_advection_tuple, scalar_advection_tuple)
    materialized_advection = NamedTuple(name => adapt_advection_order(materialize_advection(scheme, grid), grid) for (name, scheme) in pairs(advection))

    # Microphysical fields, including a prognostic aerosol reservoir `ρnᵃ`, start at zero. `ρnᵃ`
    # holds a ρ-weighted count, so it is filled in by `set_default_aerosol_number!` at the end of
    # this constructor, once the dynamics has been materialized and has a density to weight by.
    # The sedimenting condensates carry each tracer's materialized advection scheme, so the
    # advection schemes must exist first.
    microphysical_fields = materialize_microphysical_fields(microphysics, grid, regularized_boundary_conditions)
    prognostic_microphysical_fields = NamedTuple{prognostic_field_names(microphysics)}(microphysical_fields)
    prognostic_microphysical_fields = TracerFields(prognostic_microphysical_fields, grid, regularized_boundary_conditions)
    microphysical_fields = merge(microphysical_fields, prognostic_microphysical_fields)
    sedimentation = materialize_sedimentation(dynamics, microphysics, microphysical_fields, materialized_advection)

    tracers = NamedTuple(name => CenterField(grid, boundary_conditions=regularized_boundary_conditions[name]) for name in tracer_names)

    if moisture_density isa DefaultValue
        moisture_density = CenterField(grid, boundary_conditions=regularized_boundary_conditions[moisture_name])
    end

    prognostic_model_fields = collect_prognostic_fields(formulation,
                                                        dynamics,
                                                        momentum,
                                                        moisture_density,
                                                        moisture_name,
                                                        prognostic_microphysical_fields,
                                                        tracers)

    # A dynamics that applies the closure itself, in its own column physics, takes it here (its tracers,
    # its boundary conditions and its halo have been set up above, as for any closure): the model then
    # carries no closure, and what the dynamics has built of it as its closure fields.
    closure, column_closure_fields = column_physics_closure(dynamics, closure, grid, clock)

    implicit_solver = dynamics_implicit_diffusion_solver(dynamics, time_discretization(closure), grid)

    # Build a vertical tridiagonal solver for adaptive implicit vertical advection even when the
    # closure is explicit. When both are present, the diffusion and advection diagonals are summed
    # into a single system (see mass_weighted_implicit_diffusion.jl for the z-Center prognostics
    # and implicit_vertical_advection.jl for `ρw`).
    if implicit_solver === nothing && advection_needs_solver
        implicit_solver = implicit_diffusion_solver(VerticallyImplicitTimeDiscretization(), grid)
    end

    # The time stepper of the dynamics and of its momentum advection: the default of the dynamics when
    # none is given (`timestepper = nothing`), validated and built by `materialize_timestepper`
    dynamics_stepper_kwargs = (cache_advecting_state = advection_needs_solver,
                               moisture_forcing_names = moisture_forcing_names(microphysics),
                               microphysical_names = prognostic_field_names(microphysics))
    timestepper = materialize_timestepper(timestepper, dynamics, materialized_advection.momentum, grid, prognostic_model_fields;
                                          implicit_solver, dynamics_stepper_kwargs,
                                          microphysics_reads_vertical_velocity = reads_vertical_velocity(microphysics),
                                          timestepper_kwargs...)
    pressure_solver = dynamics_pressure_solver(dynamics, grid)

    moisture_specific = moisture_specific_name(microphysics)
    specific_prognostic_moisture = microphysical_fields[moisture_specific]
    # Build `model_fields` with the same key order as Oceananigans.fields(model::AtmosphereModel)
    # below. ContinuousForcing resolves `field_dependencies` to positional indices at
    # materialize time and looks them up positionally at runtime; the two tuples must
    # agree on ordering, or forcings will read the wrong field. `auxiliary_model_fields`
    # is the single definition both sites go through.
    model_fields = merge(prognostic_model_fields, fields(formulation), velocities,
                         auxiliary_model_fields(temperature, dynamics), microphysical_fields)
    continuity_density_field = continuity_density(dynamics)
    mass_density = total_density(dynamics)

    # A per-column `coriolis` (an array of rotations) is moved to the grid architecture; a scalar
    # coriolis passes through. See `materialize_coriolis` (extended for arrays in `SingleColumnMode`).
    coriolis = materialize_coriolis(coriolis, arch)
    forcing = atmosphere_model_forcing(forcing, prognostic_model_fields, model_fields,
                                       grid, coriolis, continuity_density_field, mass_density,
                                       velocities, dynamics, formulation, microphysics,
                                       specific_prognostic_moisture, microphysical_fields,
                                       thermodynamic_constants)

    # Fill the closure's tracer-indexed diffusivities. For a per-column *array* of closures,
    # `materialize_closure` (extended in `SingleColumnMode`) maps over the array and moves it to the
    # grid architecture; a scalar closure just gets `with_tracers`.
    closure = materialize_closure(dynamics_closure(dynamics, closure), scalar_names, arch)
    closure_fields = isnothing(column_closure_fields) ?
                     build_dynamics_closure_fields(dynamics, grid, clock, scalar_names, regularized_boundary_conditions,
                                                   closure, microphysics) :
                     column_closure_fields

    # What the closure keeps from stage to stage of a time stepper that recombines its stages.
    timestepper = materialize_closure_stage_storage(timestepper, closure_fields, closure, grid)

    # One kernel launch per tracer, or one for all the tracers that an operation treats alike
    isnothing(tendency_kernels) && (tendency_kernels = default_tendency_kernels(arch, dynamics))
    tendency_kernels = validate_tendency_kernels(tendency_kernels)

    model = AtmosphereModel(arch,
                            grid,
                            clock,
                            dynamics,
                            formulation,
                            thermodynamic_constants,
                            momentum,
                            moisture_density,
                            temperature,
                            pressure_solver,
                            velocities,
                            tracers,
                            nothing, # buoyancy, temporary solution for compatibility with Oceananigans.TurbulenceClosures
                            materialized_advection,
                            coriolis,
                            forcing,
                            microphysics,
                            microphysical_fields,
                            sedimentation,
                            timestepper,
                            closure,
                            closure_fields,
                            radiation,
                            particles,
                            tendency_kernels)

    # Initialize thermodynamics (dynamics-specific)
    initialize_model_thermodynamics!(model)

    # Seed the aerosol reservoir from the microphysics scheme's distribution, for the schemes
    # that carry one. Dynamics whose density is physical at construction (the anelastic reference
    # state, a prescribed density) are fully initialized here, so a model never `set!` still
    # activates.
    # Compressible density fields are still zero, so this writes zero and the first `set!` that
    # supplies a density fills it in. Idempotent: every `set!` rewrites it.
    #
    # This belongs in the constructor rather than in `initialize!(model)` because it is a
    # *default*: `initialize!` runs after `set!`, which is where a user supplies `nᵃ` or `ρnᵃ`,
    # so re-seeding there would overwrite a user-supplied aerosol reservoir.
    set_default_aerosol_number!(model)

    return model
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return `(closure, closure_fields)` for a model with the materialized `dynamics`: the `closure` as it
is and `nothing`, for which `AtmosphereModel` builds the closure fields and applies the closure in its
tendencies (the default); or `nothing` and the object with which the dynamics applies the closure
itself, once per time step in its column physics, which the model then carries as its closure fields.
"""
column_physics_closure(dynamics, closure, grid, clock) = (closure, nothing)

# Extended, on `Val`s of the time stepper name, by dynamics that only one time stepper integrates
validate_timestepper(timestepper, dynamics) = nothing
validate_timestepper(name::Symbol, dynamics) = validate_timestepper(Val(name), dynamics)

# Breeze's acoustic and SSP time steppers accept a `dynamics` keyword;
# Oceananigans' built-in steppers (RungeKutta3, QuasiAdamsBashforth2) do not.
timestepper_uses_dynamics(::Val) = false
timestepper_uses_dynamics(::Val{:SSPRungeKutta3}) = true
timestepper_uses_dynamics(::Val{:AcousticRungeKutta3}) = true
timestepper_uses_dynamics(::Val{:MultirateInfinitesimalStep}) = true
timestepper_uses_dynamics(s::Symbol) = timestepper_uses_dynamics(Val(s))

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the time stepper of an `AtmosphereModel`, built by its constructor from the `timestepper` keyword
(a name, or `nothing` for the default), the materialized `dynamics` and the materialized
`momentum_advection`. The default method takes `default_timestepper(dynamics)` when `timestepper` is
`nothing`, validates the name for the dynamics (`validate_timestepper`) and builds the `TimeStepper` of
that name with `timestepper_kwargs`; a time stepper that accepts the dynamics (`timestepper_uses_dynamics`)
also takes `dynamics` and `dynamics_stepper_kwargs`.

A dynamics extends this function for a momentum advection scheme that needs a time stepper of its own.
"""
function materialize_timestepper(timestepper, dynamics, momentum_advection, grid, prognostic_fields;
                                 implicit_solver, dynamics_stepper_kwargs = NamedTuple(),
                                 microphysics_reads_vertical_velocity = true, timestepper_kwargs...)

    # Use default timestepper for the dynamics if not specified
    isnothing(timestepper) && (timestepper = default_timestepper(dynamics))
    validate_timestepper(timestepper, dynamics)

    # Only pass `dynamics` to time steppers that accept it (Breeze's acoustic and SSP steppers).
    # Oceananigans' built-in time steppers (RungeKutta3, QuasiAdamsBashforth2) do not.
    if timestepper_uses_dynamics(timestepper)
        return atmosphere_time_stepper(timestepper, grid, prognostic_fields; dynamics, implicit_solver,
                                       dynamics_stepper_kwargs..., timestepper_kwargs...)
    else
        return atmosphere_time_stepper(timestepper, grid, prognostic_fields; implicit_solver, timestepper_kwargs...)
    end
end

function Base.summary(model::AtmosphereModel)
    A = nameof(typeof(model.grid.architecture))
    G = nameof(typeof(model.grid))
    return string("AtmosphereModel{$A, $G}",
                  "(time = ", prettytime(model.clock.time), ", iteration = ", model.clock.iteration, ")")
end

is_default_atmosphere_model_forcing(::Returns) = true
is_default_atmosphere_model_forcing(_) = false

function atmosphere_model_forcing_summary(model::AtmosphereModel)
    forcing = model.forcing
    names = Tuple(name for name in keys(forcing) if !is_default_atmosphere_model_forcing(forcing[name]))

    isempty(names) && return summary(model.forcing)

    summary_tuple = Tuple(string(name, "=>", nameof(typeof(forcing[name]))) for name in names)
    return join(summary_tuple, ", ")
end

# AtmosphereModel has a grid, so we can use grid-based implementations
Base.eltype(model::AtmosphereModel) = eltype(model.grid)
Architectures.architecture(model::AtmosphereModel) = model.grid.architecture

function Base.show(io::IO, model::AtmosphereModel)
    TS = nameof(typeof(model.timestepper))
    Mic = nameof(typeof(model.microphysics))
    tracernames = prettykeys(model.tracers)
    forcing_summary = atmosphere_model_forcing_summary(model)

    print(io, summary(model), "\n",
              "├── grid: ", summary(model.grid), "\n",
              "├── dynamics: ", summary(model.dynamics), "\n",
              "├── formulation: ", summary(model.formulation), "\n",
              "├── thermodynamic_constants: ", summary(model.thermodynamic_constants), "\n",
              "├── timestepper: ", TS, "\n")

    if model.advection !== nothing
        print(io, "├── advection scheme: ", "\n")
        names = keys(model.advection)
        for name in names[1:end-1]
            print(io, "│   ├── " * string(name) * ": " * summary(model.advection[name]), "\n")
        end
        name = names[end]
        print(io, "│   └── " * string(name) * ": " * summary(model.advection[name]), "\n")
    end

    print(io, "├── forcing: ", forcing_summary, "\n",
              "├── tracers: ", tracernames, "\n",
              "├── coriolis: ", summary(model.coriolis), "\n")

    if isnothing(model.particles)
        print(io, "└── microphysics: ", Mic)
    else
        print(io, "├── microphysics: ", Mic, "\n",
                  "└── particles: ", summary(model.particles))
    end
end

# `cell_advection_timescale(model::AtmosphereModel)` and the direction-aware `CellAdvectionTimescale`
# callable are defined in cell_advection_timescale.jl (included after this file).

# Prognostic field names from dynamics + thermodynamic formulation + microphysics + tracers
function prognostic_field_names(dynamics, formulation, microphysics, tracer_names)
    dynamics_names = prognostic_dynamics_field_names(dynamics)
    momentum_names = prognostic_momentum_field_names(dynamics)
    formulation_names = prognostic_thermodynamic_field_names(formulation)
    microphysical_names = prognostic_field_names(microphysics)
    moist_name = moisture_prognostic_name(microphysics)
    return tuple(dynamics_names..., momentum_names..., formulation_names..., moist_name, microphysical_names..., tracer_names...)
end

# The scalars a turbulence closure sees, in the order `with_tracers` and `build_closure_fields`
# receive them: the thermodynamic density, moisture, microphysical prognostics, user tracers.
function closure_scalar_names(formulation, microphysics, tracer_names)
    thermodynamic_name = thermodynamic_density_name(formulation)
    moisture_name = moisture_prognostic_name(microphysics)
    microphysical_names = prognostic_field_names(microphysics)
    return tuple(thermodynamic_name, moisture_name, microphysical_names..., tracer_names...)
end

closure_scalar_names(model::AtmosphereModel) =
    closure_scalar_names(model.formulation, model.microphysics, keys(model.tracers))

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The index under which the prognostic field `name` enters the vertically-implicit solve: `nothing`
for momentum, which is diffused with the closure's viscosity, and `Val(i)` for the `i`th closure
scalar, which is diffused with `diffusivity(closure, closure_fields, Val(i))`.
"""
@inline function closure_scalar_index(model::AtmosphereModel, name::Symbol)
    name ∈ keys(model.momentum) && return nothing
    return Val(name_position(name, closure_scalar_names(model)))
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Whether the prognostic field `name` sits out the vertically-implicit solve. The dynamics-specific
prognostics — the compressible dry density, the kinematic driver's density — are advanced explicitly
and have no diffusivity to apply; momentum and every scalar take the solve.
"""
skip_vertical_diffusion(model::AtmosphereModel, name::Symbol) =
    name ∈ keys(dynamics_prognostic_fields(model.dynamics))

function field_names(dynamics, formulation, microphysics, tracer_names)
    prog_names = prognostic_field_names(dynamics, formulation, microphysics, tracer_names)
    moist_specific = moisture_specific_name(microphysics)
    formulation_additional_names = additional_thermodynamic_field_names(formulation)
    default_additional_names = (:u, :v, :w, :T, moist_specific)
    return tuple(prog_names..., formulation_additional_names..., default_additional_names...)
end

#####
##### Boundary condition and forcing name validation
#####

# `ρs`/`s` name static energy and `ρqᵛ`/`ρqᵉ` name particular moisture variables, so each is a
# key only under the formulation or microphysics that makes it prognostic. An input meant for
# any of them goes under the interface key — `ρE` for energy, `ρqᵗ` for water.
function invalid_key_hint(name)
    if name ∈ (:ρs, :s)
        return string('\n', "An energy flux or forcing is supplied under ", total_energy_density_name,
                      " (or E) and applied to the prognostic thermodynamic variable; ", name,
                      " is a key only when static energy is prognostic (formulation = :StaticEnergy).")
    elseif name ∈ (:ρqᵛ, :qᵛ, :ρqᵉ, :qᵉ)
        return string('\n', "A water flux or forcing is supplied under ", total_moisture_density_name,
                      " (or qᵗ) and applied to the prognostic moisture variable; ", name,
                      " is a key only under the microphysics that makes it prognostic, which for ",
                      "BulkMicrophysics is set by `cloud_formation`.")
    elseif name ∈ (:ρe, :e)
        return string('\n', "An energy flux or forcing is supplied under ", total_energy_density_name,
                      " (or E); ", name, " names turbulent kinetic energy, so it is a key only under ",
                      "a prognostic-TKE closure.")
    end

    return ""
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Check that every key of the user-supplied `boundary_conditions` names something that can
carry them: a prognostic field, a velocity component of dynamics whose velocities are
prognostic, or one of the interface keys [`total_energy_density_name`](@ref) and
[`total_moisture_density_name`](@ref).

An unrecognized key would otherwise be merged in and then never looked up, so a stale one —
`ρe` after the `e → s` rename, say — would silently materialize default no-flux conditions in
place of the fluxes the caller asked for.
"""
function validate_boundary_condition_names(boundary_conditions, field_bc_names)
    valid_names = tuple(field_bc_names..., total_energy_density_name, total_moisture_density_name)
    invalid_names = Tuple(name for name in keys(boundary_conditions) if name ∉ valid_names)
    isempty(invalid_names) && return nothing

    msg = string("Invalid boundary_conditions: ", invalid_names, " do not name anything that ",
                 "carries boundary conditions!", '\n',
                 "Boundary conditions may be set on ", valid_names, '.',
                 mapreduce(invalid_key_hint, *, invalid_names))

    throw(ArgumentError(msg))
end

energy_key_aliases_thermodynamic_density(::Val{:ρs}) = true
energy_key_aliases_thermodynamic_density(::Val) = false

# An interface key and the variable's own name at the same density weighting are one source named
# twice; at different weightings they are two sources, which no single key can express.
function validate_interface_forcing(user_forcings, interface_name, target_name)
    supplied = keys(user_forcings)
    same_weighting = ((interface_name, target_name),
                      (specific_field_name(interface_name), specific_field_name(target_name)))

    for (interface_key, target_key) in same_weighting
        if interface_key ∈ supplied && target_key ∈ supplied
            msg = string("Invalid forcing: ", interface_key, " and ", target_key,
                         " name one source, so supplying both would sum it twice.", '\n',
                         "Supply exactly one — ", interface_key,
                         " is valid whatever the formulation and microphysics.")
            throw(ArgumentError(msg))
        end
    end

    return nothing
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Re-key a forcing supplied under the moisture key `ρqᵗ` (see
[`total_moisture_density_name`](@ref)), or its specific alias `qᵗ`, onto the moisture density
that `microphysics` actually evolves, so that a setup does not name a variable whose spelling
depends on the scheme.
"""
function route_moisture_forcing(user_forcings, microphysics)
    ρqᵗ = total_moisture_density_name
    qᵗ = specific_field_name(ρqᵗ)
    ρq_name = moisture_prognostic_name(microphysics)
    q_name = moisture_specific_name(microphysics)

    validate_interface_forcing(user_forcings, ρqᵗ, ρq_name)

    rekey(name) = name === ρqᵗ ? ρq_name :
                  name === qᵗ  ? q_name  : name

    return NamedTuple{map(rekey, keys(user_forcings))}(values(user_forcings))
end

function atmosphere_model_forcing(user_forcings, prognostic_fields, model_fields,
                                  grid, coriolis, continuity_density_field, mass_density,
                                  velocities, dynamics, formulation, microphysics,
                                  specific_prognostic_moisture, microphysical_fields,
                                  thermodynamic_constants)
    forcings_type = typeof(user_forcings)
    msg = string("AtmosphereModel forcing must be a NamedTuple, got $forcings_type")
    throw(ArgumentError(msg))
    return nothing
end

function atmosphere_model_forcing(::Nothing, prognostic_fields, model_fields,
                                  grid, coriolis, continuity_density_field, mass_density,
                                  velocities, dynamics, formulation, microphysics,
                                  specific_prognostic_moisture, microphysical_fields,
                                  thermodynamic_constants)
    names = keys(prognostic_fields)
    return NamedTuple{names}(Returns(zero(eltype(prognostic_fields[name]))) for name in names)
end

function atmosphere_model_forcing(user_forcings::NamedTuple, prognostic_fields, model_fields,
                                  grid, coriolis, continuity_density_field, mass_density,
                                  velocities, dynamics, formulation, microphysics,
                                  specific_prognostic_moisture, microphysical_fields,
                                  thermodynamic_constants)

    # `ρqᵗ` (total moisture) is the scheme-agnostic water key. A water source enters the
    # prognostic moisture density unconverted whatever the scheme calls it, so — unlike `ρE`,
    # which the tendency kernels read separately in order to convert it — routing it is a pure
    # re-key onto that name, done before anything else looks at the forcing keys.
    user_forcings = route_moisture_forcing(user_forcings, microphysics)
    user_forcing_names = keys(user_forcings)

    # `ρE` (total energy) is the formulation-agnostic energy key: a forcing supplied under it
    # targets the prognostic thermodynamic density, and the tendency that reads it applies
    # whatever conversion that variable needs (a division by ĉᵖ Π for `ρθ`; none for `ρs`).
    ρᵡ_name = thermodynamic_density_name(formulation)
    energy_key_aliases_thermodynamic_density(Val(ρᵡ_name)) &&
        validate_interface_forcing(user_forcings, total_energy_density_name, ρᵡ_name)
    ρE_field = prognostic_fields[ρᵡ_name]
    forcing_fields = merge(prognostic_fields, NamedTuple{(total_energy_density_name,)}((ρE_field,)))

    forcing_names = keys(forcing_fields)

    # Build a specific→density name map for any prognostic name that starts with `ρ`.
    # For example, :ρθ contributes :θ => :ρθ. Users may supply forcings under either key,
    # and the dispatch routes specific-keyed values through wrap_specific_forcing.
    specific_to_density = NamedTuple(specific_to_density_pairs(forcing_names))
    valid_specific_names = keys(specific_to_density)

    # Dynamics that evolve velocities rather than momentum densities take an acceleration under
    # the velocity's own name and a force per unit volume under the momentum density key.
    velocity_names = prognostic_velocity_names(dynamics)
    velocity_momentum_names = map(momentum_density_name, velocity_names)

    for name in user_forcing_names
        if name ∉ forcing_names && name ∉ valid_specific_names && name ∉ velocity_momentum_names
            msg = string("Invalid forcing: forcing contains an entry for $name, but $name is not a prognostic field!", '\n',
                         "The forcing fields are ", forcing_names,
                         "; specific-key aliases are ", valid_specific_names, '.',
                         invalid_key_hint(name))
            throw(ArgumentError(msg))
        end
    end

    model_names = keys(model_fields)

    # Build specific fields for subsidence forcing (maps specific field names like :u, :θ to fields)
    formulation_fields = fields(formulation)
    moist_specific = moisture_specific_name(microphysics)
    specific_names = (map(specific_field_name, prognostic_field_names(microphysics))..., moist_specific)
    specific_fields = merge(velocities, formulation_fields,
                            NamedTuple{specific_names}(map(n -> model_fields[n], specific_names)))

    # Momentum, the dynamics mass variable, and thermodynamic density are weighted by the
    # continuity density (ρᵈ for CompressibleDynamics). Moisture, microphysical moments, and
    # user tracers are total-air mass fractions and therefore use total density. So does the
    # :ρE energy-forcing key: a specific heating Ė becomes the volumetric ρ Ė, the same units as
    # a ρE forcing and the radiative flux divergence, which the formulations then convert.
    continuity_density_names = tuple(prognostic_dynamics_field_names(dynamics)...,
                                   prognostic_momentum_field_names(dynamics)...,
                                   ρᵡ_name)

    # Keep `density` as the continuity-density compatibility entry for other forcing
    # materializers; SpecificForcing selects between the two explicit densities by target.
    # `pressure` is the pressure of the model's thermodynamics: diagnosed under `CompressibleDynamics`,
    # the reference pressure under `AnelasticDynamics`.
    # The moisture state and thermodynamic constants let forcings that convert between
    # thermodynamic variables (e.g. `TemperatureForcing`) form the same local moisture mass
    # fractions as the tendency kernels.
    forcing_context = (; coriolis,
                         dynamics,
                         density=continuity_density_field,
                         continuity_density=continuity_density_field,
                         total_density=mass_density,
                         pressure=dynamics_pressure(dynamics),
                         continuity_density_names,
                         specific_fields,
                         microphysics,
                         microphysical_fields,
                         specific_prognostic_moisture,
                         thermodynamic_constants)

    materialized = Tuple(
        n ∈ velocity_names ? assemble_velocity_forcing(n, f, user_forcings, model_names, forcing_context) :
                             assemble_field_forcing(n, f, user_forcings, model_names, forcing_context)
        for (n, f) in pairs(forcing_fields)
    )

    forcings = NamedTuple{forcing_names}(materialized)

    return forcings
end

# Assemble the materialized forcing for one prognostic field. Dispatch on the result of
# `specific_name_of(prognostic_name)`: a `Symbol` is the specific alias of a ρ-prefixed
# prognostic; `Nothing` means the prognostic name is already in specific form (e.g. a
# user tracer like `:c`) and has no separate density alias.
function assemble_field_forcing(prognostic_name, target_field, user_forcings, model_names, context)
    return assemble_field_forcing(prognostic_name, specific_name_of(prognostic_name),
                                  target_field, user_forcings, model_names, context)
end

# ρ-prefixed prognostic: combine any user-supplied ρ-keyed entry with any specific-keyed
# entry on the same prognostic, wrapping the specific-keyed entry in SpecificForcing.
function assemble_field_forcing(density_name, specific_name::Symbol, target_field,
                                user_forcings, model_names, context)
    raw_specific_forcing = get(user_forcings, specific_name, nothing)
    wrapped_specific_forcing = wrap_specific_forcing(raw_specific_forcing, density_name)
    raw_density_forcing = get(user_forcings, density_name, nothing)
    combined = combine_forcing_values(raw_density_forcing, wrapped_specific_forcing)
    return materialize_or_default(combined, target_field, density_name, model_names, context)
end

# Unprefixed prognostic (a user tracer like `:c`): the prognostic name *is* in specific
# form, so any forcing supplied under that name is a specific tendency and gets wrapped
# in SpecificForcing — the ρ factor is then applied at kernel time, matching the
# convention used for ρ-prefixed prognostics' specific aliases.
function assemble_field_forcing(tracer_name, ::Nothing, target_field,
                                user_forcings, model_names, context)
    raw_forcing = get(user_forcings, tracer_name, nothing)
    wrapped_forcing = wrap_specific_forcing(raw_forcing, tracer_name)
    return materialize_or_default(wrapped_forcing, target_field, tracer_name, model_names, context)
end

# The prognostic momentum variables that are velocities rather than momentum densities: none
# for dynamics that evolve `ρu`, `ρv` and `ρw`.
prognostic_velocity_names(dynamics) =
    filter(name -> isnothing(specific_name_of(name)), prognostic_momentum_field_names(dynamics))

momentum_density_name(velocity_name) = Symbol(:ρ, velocity_name)

# A prognostic velocity. A forcing under its own name (`u`) is an acceleration and is applied
# as is: the prognostic variable is already specific, so nothing is multiplied by the density.
# A forcing under the momentum density key (`ρu`) is a force per unit volume, as for dynamics
# that evolve the momentum density, and is divided by the continuity density at the velocity
# point (see `wrap_density_tendency_forcing`). The two may be supplied together, and add.
function assemble_velocity_forcing(velocity_name, target_field, user_forcings, model_names, context)
    acceleration = get(user_forcings, velocity_name, nothing)
    reject_density_tendency_as_acceleration(acceleration, velocity_name)
    raw_force = get(user_forcings, momentum_density_name(velocity_name), nothing)
    force = wrap_density_tendency_forcing(raw_force, velocity_name)
    combined = combine_forcing_values(acceleration, force)
    return materialize_or_default(combined, target_field, velocity_name, model_names, context)
end

reject_density_tendency_as_acceleration(forcings::Tuple, velocity_name) =
    foreach(forcing -> reject_density_tendency_as_acceleration(forcing, velocity_name), forcings)

function reject_density_tendency_as_acceleration(forcing, velocity_name)
    if is_density_tendency_forcing(forcing)
        msg = string("Forcing of type ", nameof(typeof(forcing)), " produces a density-weighted tendency; ",
                     "supply it under the momentum density key `", momentum_density_name(velocity_name),
                     "` rather than `", velocity_name, "`, so that it is divided by the density.")
        throw(ArgumentError(msg))
    end
    return nothing
end

# Strip the `ρ` prefix from a density-weighted prognostic name; returns `nothing` for
# any name that is not ρ-prefixed.
function specific_name_of(density_name)
    s = string(density_name)
    return startswith(s, "ρ") ? Symbol(s[nextind(s, 1):end]) : nothing
end

# Default forcing for fields the user did not supply: a Returns that yields zero at every
# grid point. Dispatch on Nothing keeps the assemble path branch-free.
materialize_or_default(::Nothing, target_field, density_name, model_names, context) =
    Returns(zero(target_field.grid))

materialize_or_default(forcing, target_field, density_name, model_names, context) =
    materialize_atmosphere_model_forcing(forcing, target_field, density_name, model_names, context)

# Build (specific_name => density_name) pairs from a tuple of prognostic ρ-names.
function specific_to_density_pairs(forcing_names)
    pairs = Pair{Symbol, Symbol}[]
    for name in forcing_names
        specific_name = specific_name_of(name)
        isnothing(specific_name) || push!(pairs, specific_name => name)
    end
    return Tuple(pairs)
end

# Combine a density-keyed forcing value with the specific-keyed forcing value supplied
# for the same prognostic. `nothing` denotes "user did not supply this side". The two
# sides are flattened into a single tuple so the existing tuple-materialization path
# wraps them in MultipleForcings.
combine_forcing_values(::Nothing, ::Nothing) = nothing
combine_forcing_values(a::Tuple, ::Nothing) = a
combine_forcing_values(::Nothing, b::Tuple) = b
combine_forcing_values(a, ::Nothing) = a
combine_forcing_values(::Nothing, b) = b
combine_forcing_values(a::Tuple, b::Tuple) = (a..., b...)
combine_forcing_values(a::Tuple, b) = (a..., b)
combine_forcing_values(a, b::Tuple) = (a, b...)
combine_forcing_values(a, b) = (a, b)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The non-prognostic fields exposed alongside the prognostic ones by `Oceananigans.fields(model)`:
the temperature, followed by [`dynamics_auxiliary_fields`](@ref). Forcings and boundary functions
resolve their `field_dependencies` to positional indices into this tuple and index it with those at
runtime, so every site that assembles the model's field tuple must obtain the auxiliaries here
rather than rebuild the tuple, and every entry must adapt to the *same* device-side type.
"""
auxiliary_model_fields(temperature, dynamics) = merge((; T=temperature), dynamics_auxiliary_fields(dynamics))

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Fields of `dynamics` exposed in `Oceananigans.fields(model)`, after the temperature. None by
default. `CompressibleDynamics` adds its pressure `p` and total density `ρ`, so that forcings can
read them by name.

Dynamics whose pressure and density are dimension-reduced, such as the anelastic reference
profiles, must not add them: `Adapt.adapt_structure` unwraps a three-dimensional `Field` to its
`OffsetArray` but preserves the `Field` around a dimension-reduced one, which would make the
positional lookup a non-concrete `Union` that the GPU compiler rejects in every kernel that performs
one. Boundary conditions receive pressure and density as a second tuple instead, from
[`dynamics_thermodynamic_fields`](@ref), and read them by name.
"""
dynamics_auxiliary_fields(dynamics) = NamedTuple()

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The pressure and densities the model's own thermodynamics is evaluated with, which surface-flux
boundary conditions read to diagnose the surface state below `(i, j)`. `boundary_condition_args`
passes this tuple after the model field tuple, and Breeze's own boundary conditions merge the two;
see [`dynamics_auxiliary_fields`](@ref) for why it has to arrive separately.

These are [`dynamics_pressure`](@ref), [`total_density`](@ref) and the
[`continuity_density`](@ref), which converts a flux on the mixture onto a
continuity-density-weighted variable with `ρᵈ / ρ`. All are actual `Field`s: prognostic under
`CompressibleDynamics`, the hydrostatic reference profile under `AnelasticDynamics` (where `ρᵈ`
and `ρ` are the same field). Deliberately *not* [`total_pressure`](@ref), which for anelastic
dynamics is a lazy sum that would rebuild an `AbstractOperation` on every halo fill, and whose
nonhydrostatic anomaly is a Lagrange multiplier defined only up to a constant, so no surface
diagnostic should depend on it.
"""
dynamics_thermodynamic_fields(dynamics) =
    (; p=dynamics_pressure(dynamics), ρ=total_density(dynamics), ρᵈ=continuity_density(dynamics))

function Oceananigans.fields(model::AtmosphereModel)
    formulation_fields = fields(model.formulation)
    auxiliary = auxiliary_model_fields(model.temperature, model.dynamics)
    return merge(prognostic_fields(model), formulation_fields, model.velocities, auxiliary, model.microphysical_fields)
end

function Oceananigans.prognostic_fields(model::AtmosphereModel)
    dynamics_fields = dynamics_prognostic_fields(model.dynamics)
    prognostic_formulation_fields = prognostic_fields(model.formulation)
    moist_name = moisture_prognostic_name(model.microphysics)
    thermodynamic_fields = merge(prognostic_formulation_fields, NamedTuple{(moist_name,)}((model.moisture_density,)))
    μ_names = prognostic_field_names(model.microphysics)
    μ_fields = model.microphysical_fields[μ_names]
    return merge(dynamics_fields, model.momentum, thermodynamic_fields, μ_fields, model.tracers)
end

Models.boundary_condition_args(model::AtmosphereModel) =
    (model.clock, fields(model), dynamics_thermodynamic_fields(model.dynamics))

#####
##### Lagrangian particle tracking
#####

# Velocities are diagnostic (u = ρu/ρ) and refreshed by `update_state!`, so they are
# current when the time steppers advect particles at the end of each step.
@inline Models.total_velocities(model::AtmosphereModel) = model.velocities

TimeSteppers.step_lagrangian_particles!(model::AtmosphereModel, Δt) =
    step_lagrangian_particles!(model.particles, model, Δt)

function total_energy(model)
    u, v, w = model.velocities
    k = @at (Center, Center, Center) (u^2 + v^2 + w^2) / 2 |> Field
    s = static_energy(model) |> Field
    return k + s
end

# Check for NaNs in the first prognostic field
function OceananigansDiagnostics.default_nan_checker(model::AtmosphereModel)
    model_fields = prognostic_fields(model)

    if isempty(model_fields)
        return nothing
    end

    first_name = first(keys(model_fields))
    field_to_check_nans = NamedTuple{tuple(first_name)}(model_fields)
    nan_checker = NaNChecker(field_to_check_nans)
    return nan_checker
end

# For compatibility with Oceananigans JLD2Writer
Oceananigans.OutputWriters.default_included_properties(::AtmosphereModel) = [:thermodynamic_constants]
