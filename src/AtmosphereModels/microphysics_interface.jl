#####
##### Microphysics interface (default implementations)
#####
#
# This file defines the interface that all microphysics implementations must provide.
# The key abstraction is the MicrophysicalState (ℳ), which enables the same tendency
# functions to work for any dynamics (grid-based LES, parcel models, etc.).
#
# Schemes plug in by extending one of two methods:
#
# 1. `microphysical_tendency(microphysics, Val(name), ρ, ℳ, 𝒰, constants)` for schemes
#    whose tendencies factor naturally per-name. The default
#    `compute_microphysical_tendencies!` builds ℳ once per cell and `+=`s the result
#    into each prognostic G field.
#
# 2. `compute_microphysical_tendencies!(microphysics, model)` for schemes whose
#    tendencies bundle many process rates feeding multiple prognostics
#    (e.g. mixed-phase non-equilibrium 1M, two-moment non-equilibrium). These
#    schemes write a fused kernel that computes the bundle once per cell.
#
# The model never calls `microphysical_tendency` directly during tendency assembly —
# `compute_microphysical_tendencies!` is the entry point that adds microphysical
# sources to `Gⁿ`.
#####

using Breeze.Thermodynamics: MoistureMassFractions
using Breeze.Utils: sum_properties

using Oceananigans.AbstractOperations: KernelFunctionOperation
using Oceananigans.BoundaryConditions: BoundaryCondition, NormalFlow
using Oceananigans.Fields: Field, set!, ZeroField, ZFaceField
using Oceananigans.Operators: Azᶜᶜᶠ, ℑxᶜᵃᵃ, ℑyᵃᶜᵃ, ℑzᵃᵃᶜ, ℑzᵃᵃᶠ, V⁻¹ᶜᶜᶜ, δzᵃᵃᶜ

#####
##### MicrophysicalState abstraction
#####
#
# The AbstractMicrophysicalState type hierarchy enables microphysics schemes
# to work seamlessly in both grid-based LES and Lagrangian parcel models.
#
# Notation: ℳ (mathcal M) denotes a microphysical state, paralleling 𝒰 for
# thermodynamic state.
#####

"""
    AbstractMicrophysicalState{FT}

Abstract supertype for microphysical state structs.

Microphysical states encapsulate the local microphysical variables (e.g., cloud liquid,
rain, droplet number) needed to compute tendencies. This abstraction enables the same
tendency functions to work for both grid-based LES and Lagrangian parcel models.

Concrete subtypes should be immutable structs containing the relevant mixing ratios
and number concentrations for a given microphysics scheme.

For example, a warm-phase one-moment scheme might define a state with cloud liquid
and rain mixing ratios (`qᶜˡ`, `qʳ`).

See also [`microphysical_state`](@ref), [`microphysical_tendency`](@ref).
"""
abstract type AbstractMicrophysicalState{FT} end

@inline Base.eltype(::AbstractMicrophysicalState{FT}) where FT = FT

"""
    NothingMicrophysicalState{FT}

A microphysical state with no prognostic variables.

Used for `Nothing` microphysics and `SaturationAdjustment` schemes where
cloud condensate is diagnosed from the thermodynamic state rather than
being prognostic.
"""
struct NothingMicrophysicalState{FT} <: AbstractMicrophysicalState{FT} end

NothingMicrophysicalState(FT::DataType) = NothingMicrophysicalState{FT}()

"""
    WarmRainState{FT} <: AbstractMicrophysicalState{FT}

A simple microphysical state for warm-rain schemes with cloud liquid and rain.

# Fields
$(TYPEDFIELDS)
"""
struct WarmRainState{FT} <: AbstractMicrophysicalState{FT}
    "Specific cloud liquid water content [kg/kg]"
    qᶜˡ :: FT
    "Specific rain water content [kg/kg]"
    qʳ :: FT
end

#####
##### Prognostic field extraction
#####
#
# Extract prognostic microphysical variables at a grid point into a NamedTuple.
# This enables a generic grid-indexed wrapper that calls the gridless microphysical_state.

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Extract prognostic microphysical variables at grid point `(i, j, k)` into a NamedTuple
of scalar values.

Uses [`prognostic_field_names`](@ref) to determine which fields to extract. The result
is a NamedTuple with density-weighted values (e.g., `(ρqᶜˡ=..., ρqʳ=...)`).

This function enables a generic grid-indexed [`microphysical_state`](@ref) that extracts
prognostics and delegates to the gridless version.
"""
@inline function extract_microphysical_prognostics(i, j, k, microphysics, μ_fields)
    names = prognostic_field_names(microphysics)
    return _extract_prognostics(i, j, k, μ_fields, names)
end

# Base case: no prognostic fields
@inline _extract_prognostics(i, j, k, μ_fields, ::Tuple{}) = NamedTuple()

# Recursive case: extract first field, then rest
@inline function _extract_prognostics(i, j, k, μ_fields, names::Tuple{Symbol, Vararg})
    name = first(names)
    field = getproperty(μ_fields, name)
    val = @inbounds field[i, j, k]
    rest = _extract_prognostics(i, j, k, μ_fields, Base.tail(names))
    return merge(NamedTuple{(name,)}((val,)), rest)
end

#####
##### MicrophysicalState interface
#####

"""
    microphysical_state(microphysics, ρ, μ, 𝒰, velocities)

Build an [`AbstractMicrophysicalState`](@ref) (ℳ) from density-weighted prognostic
microphysical variables `μ`, density `ρ`, and thermodynamic state `𝒰`.

This is the **primary interface** that microphysics schemes must implement.
It converts density-weighted prognostics to the scheme-specific
`AbstractMicrophysicalState` type.

For **non-equilibrium schemes**, cloud condensate comes from `μ` (prognostic fields).
For **saturation adjustment schemes**, cloud condensate comes from `𝒰.moisture_mass_fractions`,
while precipitation (rain, snow) still comes from `μ`.

# Arguments
- `microphysics`: The microphysics scheme
- `ρ`: Local density (scalar)
- `μ`: NamedTuple of density-weighted prognostic variables (e.g., `(ρqᶜˡ=..., ρqʳ=...)`)
- `𝒰`: Thermodynamic state
- `velocities`: NamedTuple of velocity components `(; u, v, w)` [m/s].

# Returns
An `AbstractMicrophysicalState` subtype containing the local specific microphysical variables.

See also [`microphysical_tendency`](@ref), [`AbstractMicrophysicalState`](@ref).
"""
@inline microphysical_state(::Nothing, ρ, μ, 𝒰, velocities) = NothingMicrophysicalState(typeof(ρ))
@inline microphysical_state(::Nothing, ρ, ::Nothing, 𝒰, velocities) = NothingMicrophysicalState(typeof(ρ))
@inline microphysical_state(microphysics, ρ, ::Nothing, 𝒰, velocities) = NothingMicrophysicalState(typeof(ρ))
@inline microphysical_state(microphysics, ρ, ::NamedTuple{(), Tuple{}}, 𝒰, velocities) = NothingMicrophysicalState(typeof(ρ))
# Disambiguation for Nothing microphysics + empty NamedTuple
@inline microphysical_state(::Nothing, ρ, ::NamedTuple{(), Tuple{}}, 𝒰, velocities) = NothingMicrophysicalState(typeof(ρ))

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Restore scheme-specific constraints on density-weighted microphysical
`prognostics` after a parcel time-integration substep.

The default returns `prognostics` unchanged. Schemes with coupled prognostic
constraints may extend this hook to return a corrected value.
"""
@inline postprocess_microphysical_prognostics(microphysics, prognostics, ρ) = prognostics

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Build an [`AbstractMicrophysicalState`](@ref) (ℳ) at grid point `(i, j, k)`.

This is the **grid-indexed wrapper** that:
1. Extracts prognostic values from `μ_fields` via [`extract_microphysical_prognostics`](@ref)
2. Calls the gridless [`microphysical_state(microphysics, ρ, μ, 𝒰, velocities)`](@ref)

Microphysics schemes should implement the gridless version, not this one.

# Arguments
- `i, j, k`: Grid indices
- `grid`: The computational grid
- `microphysics`: The microphysics scheme
- `μ_fields`: NamedTuple of microphysical fields
- `ρ`: Local density (scalar)
- `𝒰`: Thermodynamic state
- `velocities`: Velocity fields ``(u, v, w)``. Velocities are interpolated to cell centers
                for use by microphysics schemes (e.g., aerosol activation uses vertical velocity).

# Returns
An `AbstractMicrophysicalState` subtype containing the local microphysical variables.

See also [`microphysical_tendency`](@ref), [`AbstractMicrophysicalState`](@ref).
"""
@inline function grid_microphysical_state(i, j, k, grid, microphysics, μ_fields, ρ, 𝒰, velocities)
    μ = extract_microphysical_prognostics(i, j, k, microphysics, μ_fields)
    u = ℑxᶜᵃᵃ(i, j, k, grid, velocities.u)
    v = ℑyᵃᶜᵃ(i, j, k, grid, velocities.v)
    w = ℑzᵃᵃᶜ(i, j, k, grid, velocities.w)
    U = (; u, v, w)
    return microphysical_state(microphysics, ρ, μ, 𝒰, U)
end

# Explicit Nothing fallback
@inline grid_microphysical_state(i, j, k, grid, microphysics::Nothing, μ_fields, ρ, 𝒰, velocities) =
    NothingMicrophysicalState(eltype(grid))

"""
    microphysical_tendency(microphysics, name, ρ, ℳ, 𝒰, constants)

Compute the tendency for microphysical variable `name` from the microphysical
state `ℳ` and thermodynamic state `𝒰`.

This is the **state-based** tendency interface that operates on scalar states
without grid indexing. It works identically for grid-based LES and parcel models.

# Arguments
- `microphysics`: The microphysics scheme
- `name`: Variable name as `Val(:name)` (e.g., `Val(:ρqᶜˡ)`)
- `ρ`: Total density, [`total_density`](@ref), which weights the density-weighted prognostics
  and their tendencies (scalar). Because the prognostic condensate content is ``ρ q``, it also sets
  the precipitation size distributions. On the anelastic core this is the reference density ``ρᵣ``.
- `ℳ`: Microphysical state (e.g., `WarmPhaseOneMomentState`)
- `𝒰`: Thermodynamic state
- `constants`: Thermodynamic constants

Saturation must not use `ρ`. The saturation specific humidity ``qᵛ⁺ = pᵛ⁺ / (ρᵗʰ Rᵛ T)`` and the
supersaturation use the thermodynamic state density `density(𝒰, constants)`, which
[`thermodynamic_state_density`](@ref) also returns: ``ρᵗʰ = pᵣ / (Rᵐ T)`` on the anelastic core and
the total density on the compressible core.

# Returns
The tendency value (scalar, units depend on variable).

See also [`microphysical_state`](@ref), [`AbstractMicrophysicalState`](@ref).
"""
@inline microphysical_tendency(microphysics::Nothing, name, ρ, ℳ, 𝒰, constants) = zero(ρ)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Compute the tendencies of `names` together, as a tuple in the order given.

The gridless counterpart of [`compute_microphysical_tendencies!`](@ref). The default maps
[`microphysical_tendency`](@ref) over `names`; schemes whose process rates are coupled
across species override it to evaluate their bundle once and distribute it.

See also [`microphysical_tendency`](@ref), [`compute_microphysical_tendencies!`](@ref).
"""
@inline microphysical_tendencies(microphysics, names::Tuple, ρ, ℳ, 𝒰, constants) =
    map(name -> microphysical_tendency(microphysics, Val(name), ρ, ℳ, 𝒰, constants), names)

#####
##### Fused microphysical tendency interface
#####
#
# `compute_microphysical_tendencies!` is the single entry point through which the
# atmosphere model adds microphysical sources during tendency assembly. The model calls it
# *after* the per-tracer dynamics kernels have written advection + diffusion + forcing
# into `Gⁿ`; microphysics contributions are added on top via `+=`.
#
# Auxiliary *state* — anything a scheme diagnoses and stores in a field, including
# sedimentation velocities — does not belong here. It belongs in
# [`update_microphysical_auxiliaries!`](@ref), which `update_state!` calls, so that every
# diagnostic carries the same time level as the prognostics. Diagnosing a field during
# tendency assembly instead would leave it one stage behind whenever it is output, and
# unwritten entirely after a `set!` (which calls `update_state!` with
# `compute_tendencies=false`).

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Add microphysics tendency contributions to the model's `Gⁿ` fields.

This is the only entry point through which `compute_tendencies!` adds microphysical
sources to the model's `Gⁿ` fields.
Concrete implementations add methods on the two-argument helper
`compute_microphysical_tendencies!(microphysics, model)`.

The default implementation launches a single fused kernel that builds the microphysical
state `ℳ` and thermodynamic state `𝒰` once per cell, then `+=`s the result of
[`microphysical_tendency`](@ref) for each prognostic name into the corresponding `G`
field. Schemes whose tendencies factor naturally per-name only need to extend
[`microphysical_tendency`](@ref).

Schemes whose tendencies bundle many process rates feeding multiple prognostics (e.g.
mixed-phase non-equilibrium 1M, where ~14 process rates feed 5 prognostic tendencies)
override this method directly to compute the bundle once per cell.
"""
compute_microphysical_tendencies!(model) =
    compute_microphysical_tendencies!(model.microphysics, model)

#####
##### The stage that the tendencies being built will be applied over
#####
#
# A multi-stage time stepper applies the tendencies evaluated at one state to another:
# Wicker–Skamarock RK3 evaluates them at the latest stage state and adds them to the
# step-start state. A scheme that budgets its sinks against the state it is evaluated at
# therefore guarantees nothing about the state it is applied to. `StageStart` hands a
# microphysics kernel what it needs to budget against the right one.

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Whether the coming stage of `timestepper` starts from the state at the start of the time
step (`true`) or from the current state (`false`, as for forward Euler and SSP-RK3 stages).
"""
@inline stage_starts_from_initial_state(timestepper, clock) = false

# Most schemes select one of the two states. MIS can also supply a weight for the current state.
@inline stage_start_rule(timestepper, clock) = stage_starts_from_initial_state(timestepper, clock)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The prognostic fields at the start of the time step, for time steppers whose stages start
from them or a blend with the current fields. Return `nothing` when every stage starts
from the current fields.
"""
@inline initial_state_fields(timestepper, model) = nothing

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The interval over which the coming stage applies the tendencies being built. It is not
finite before the first time step.
"""
@inline stage_time_step(timestepper, clock) =
    Oceananigans.Advection.adaptive_advection_timestep(timestepper, clock)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The time by which the current state is ahead of the state that the coming stage starts from:
zero where the stage starts from the current state.
"""
@inline stage_elapsed_time(timestepper, clock) = zero(stage_time_step(timestepper, clock))

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The tendencies that the coming stage applies along with `Gⁿ` but that `timestepper` holds
apart from it while the microphysical tendencies are built, keyed by prognostic name, or
`nothing` (the default) where `Gⁿ` holds every other tendency by then.
"""
@inline separate_stage_tendencies(timestepper, model) = nothing

"""
$(TYPEDEF)

The state that the coming stage starts from, the interval `Δt` it advances over, the
tendencies it applies that are held apart from `Gⁿ`, and the `elapsed` time from the state it
starts from to the current one, for kernels that build tendencies. See
[`stage_start_value`](@ref), [`accumulated_tendency`](@ref) and [`stage_elapsed_time`](@ref).
"""
struct StageStart{I, C, B, T, S, E}
    initial :: I       # fields at the start of the time step, or `nothing` if no stage uses them
    current :: C       # fields now
    rule :: B          # select the initial or current state, or blend them
    Δt :: T            # interval of the coming stage
    separate_tendencies :: S  # tendencies the coming stage applies that `Gⁿ` does not hold, or `nothing`
    elapsed :: E       # time from the state the stage starts from to the current one
end

StageStart(initial, current, rule, Δt, separate_tendencies=nothing) =
    StageStart(initial, current, rule, Δt, separate_tendencies, zero(Δt))

# `rule`, `Δt` and `elapsed` are adapted too: under Reactant they are traced numbers
# that the kernel adaptor must convert.
Adapt.adapt_structure(to, s::StageStart) =
    StageStart(adapt(to, s.initial), adapt(to, s.current), adapt(to, s.rule), adapt(to, s.Δt),
               adapt(to, s.separate_tendencies), adapt(to, s.elapsed))

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The [`StageStart`](@ref) of `model` for the prognostic fields that `select` picks out of a
`NamedTuple` of them.
"""
function StageStart(model, select)
    timestepper = model.timestepper
    grid = model.grid
    Δt = kernel_time_step(grid.architecture, grid, stage_time_step(timestepper, model.clock))
    elapsed = kernel_time_step(grid.architecture, grid, stage_elapsed_time(timestepper, model.clock))
    return StageStart(select_fields(select, initial_state_fields(timestepper, model)),
                      select(prognostic_fields(model)),
                      stage_start_rule(timestepper, model.clock),
                      Δt,
                      select_fields(select, separate_stage_tendencies(timestepper, model)),
                      elapsed)
end

select_fields(select, ::Nothing) = nothing
select_fields(select, fields) = select(fields)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The value at `(i, j, k)` of the field `name` at the state the coming stage starts from.
"""
@inline function stage_start_value(i, j, k, s::StageStart, ::Val{name}) where name
    @inbounds initial = getproperty(s.initial, name)[i, j, k]
    @inbounds current = getproperty(s.current, name)[i, j, k]
    return combine_stage_values(s.rule, initial, current)
end

@inline combine_stage_values(from_initial, initial, current) = ifelse(from_initial, initial, current)

@inline function combine_stage_values(rule::NamedTuple{(:current_weight,)}, initial, current)
    ψ = rule.current_weight
    # At the first tendency evaluation the stored initial state can still be uninitialized.
    return ifelse(isone(ψ), current, (1 - ψ) * initial + ψ * current)
end

# No stage starts from the step-start fields: one load, and no second set of arrays in the kernel.
@inline stage_start_value(i, j, k, s::StageStart{Nothing}, ::Val{name}) where name =
    @inbounds getproperty(s.current, name)[i, j, k]

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Every tendency of the field `name` at `(i, j, k)` that the coming stage applies and that is
known when the microphysical tendencies are built: `G`, the field's entry of `Gⁿ`, plus the
field's entry of the tendencies held apart from it (see [`separate_stage_tendencies`](@ref)).
A microphysics kernel that budgets a sink reads the other tendencies through this function,
before it adds its own to `G`.
"""
@inline accumulated_tendency(i, j, k, G, stage::StageStart, name) =
    with_separate_tendency(i, j, k, G, stage.separate_tendencies, name)

@inline with_separate_tendency(i, j, k, G, ::Nothing, ::Val) = @inbounds G[i, j, k]

@inline with_separate_tendency(i, j, k, G, separate_tendencies, ::Val{name}) where name =
    @inbounds G[i, j, k] + getproperty(separate_tendencies, name)[i, j, k]

#####
##### Patankar-limited sinks
#####
#
# A scheme's process rates are evaluated at one state and applied by the time stepper to the
# state the coming stage starts from, over the stage interval `Δt`, alongside transport.
# Neither the state nor the interval need match those a rate was budgeted against, so the
# rates alone cannot keep a species non-negative.
#
# A sink can instead be advanced in Patankar form. With `c̃ = c⁰ + Δt Gᵒ` what the stage start
# `c⁰` and every other tendency `Gᵒ` leave of a species, and `L` its total microphysical loss
# rate, the loss is weighted by the ratio of the updated to the available content,
# `L c⁺ / c̃`, so that
#
#     c⁺ = c̃ / (1 + Δt L / c̃)
#
# is non-negative for any `Δt`. That is the explicit loss scaled by `c̃ / (c̃ + Δt L)`, which
# is `1 - Δt L / c̃ + O(Δt²)`: below one wherever there is a sink, so that every sink is
# advanced to first order in `Δt`, including those that ask for a small part of `c̃`.
#
# The weight is therefore blended with the explicit loss. A loss that asks for no more than
# the share `β` of `c̃` (`unweighted_sink_share`) is taken in full, and only what it asks for
# beyond that share enters the denominator:
#
#     φ = c̃ / (c̃ + max(0, Δt L - β c̃)).
#
# `φ` is exactly one where `Δt L ≤ β c̃`, where the sink keeps the accuracy of the time
# stepper, and it is continuous in `c̃`, `Δt` and `L`. Where the loss asks for more,
#
#     c⁺ = c̃ - φ Δt L = (1 - β) c̃² / ((1 - β) c̃ + Δt L),
#
# which is `(1 - β) c̃` at `Δt L = β c̃`, decreases with `Δt L`, and is positive for any `Δt`.
# `β = 0` is the Patankar weight, and `β` has to be less than one.
#
# Where each process is one transfer between species, scaling a transfer by the `φ` of the
# species it draws on (the smallest, where it draws on several) scales the recipient's gain
# by the same factor and conserves the exchange exactly. Gains are left out of `c̃`, which
# makes each `φ` a function of the explicit rates alone and avoids a coupled solve; the
# cost is that a species cannot spend, within a stage, what it gains in that stage.
#
# `Gᵒ` has to hold everything else the stage applies, transport above all: a sink budgeted
# against `c⁰` alone can remove what advection removes too. A time stepper that keeps part of
# a stage's tendency apart from `Gⁿ` (the multirate infinitesimal step with post-loop scalar
# tendencies keeps the advective part apart where it recombines the tendencies of earlier
# stages) hands it over through `separate_stage_tendencies`, and `accumulated_tendency` adds it
# to `Gⁿ`.

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Whether the interval of the coming stage is known. It is not before the first time step.
"""
@inline stage_interval_is_known(stage::StageStart) = isfinite(stage.Δt) & (stage.Δt > 0)

# Before the first step the clock can report Inf. No tendency has acted yet.
@inline stage_duration(stage::StageStart) = ifelse(stage_interval_is_known(stage), stage.Δt, zero(stage.Δt))

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

What the state the coming stage starts from and the tendencies accumulated so far (`G` and
any held apart from it, see [`accumulated_tendency`](@ref)) leave of the field `name` at
`(i, j, k)`: `c̃ = c⁰ + Δt Gᵒ`. Not clamped, so it is negative where transport has left a
negative value. Before the first step, return the starting value.
"""
@inline function stage_remainder(i, j, k, G, stage::StageStart, name)
    c⁰ = stage_start_value(i, j, k, stage, name)
    Gᵒ = accumulated_tendency(i, j, k, G, stage, name)
    return c⁰ + stage_duration(stage) * Gᵒ
end

# The share of what is left of a species that its sinks can take without being weighted.
const unweighted_sink_share = 1//2

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The blended Patankar weight `φ = c̃ / (c̃ + max(0, Δt L - β c̃))` on a loss rate `L` drawn
over `Δt` from the content `c̃`. `φ = 1` exactly where the loss asks for no more than the
share `β` of `c̃`, and `c̃ - φ Δt L > 0` where it asks for more, for any `Δt`. `φ = 0` where
nothing is left to give. `β = 0` is the Patankar weight `c̃ / (c̃ + Δt L)`.
"""
@inline function patankar_fraction(c̃, Δt, L, β=unweighted_sink_share)
    available = max(0, c̃)
    demand = Δt * max(0, L)
    excess = max(0, demand - β * available)
    # The weight is exactly one without excess demand, including an empty
    # reservoir with no sink. Avoid differentiating a quotient of two zeros.
    weighted = excess > 0
    total = available + excess
    numerator = ifelse(weighted, available, one(available))
    denominator = ifelse(weighted, total, one(total))
    return numerator / denominator
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The blended Patankar weight `φ = c̃ / (c̃ + max(0, Δt L - β c̃))` (see
[`patankar_fraction`](@ref)) on the sinks of a species with loss rate `L` (a density
tendency), where `c̃ = c⁰ + Δt Gᵒ` is what the state the coming stage starts from and every
other tendency leave of it. `φ = 1` where the sinks ask for no more than the share `β` of
`c̃`, `φ = 0` where nothing is left, and `φ = 1` before the first time step, when the stage
interval is not known.
"""
@inline function patankar_sink_fraction(i, j, k, G, stage::StageStart, name, L)
    c̃ = stage_remainder(i, j, k, G, stage, name)
    φ = patankar_fraction(c̃, stage_duration(stage), L)
    return ifelse(stage_interval_is_known(stage), φ, one(φ))
end

# A sink that is already advanced implicitly against the species it draws on (a relaxation of
# that species toward a non-negative target, see below) asks for no more than `c̃` leaves, and
# weighting it by `φ` as well would limit it twice: a reservoir relaxed at rate `ω` would keep
# `(1 + ωΔt) / (1 + 2ωΔt)` of itself over a stage rather than `1 / (1 + ωΔt)`. Such a sink is
# split from the others and drawn first, in full, and the others are advanced in Patankar form
# against what it leaves, `c̃ - Δt L¹`. The draw is still limited to `c̃`, which matters only
# where the rate was budgeted against a state other than the one the stage starts from.

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The fractions `(κ, φ)` on the sinks of a species that are split in sequence. The loss rate
`first_loss` is drawn first and limited only by what the state the coming stage starts from
and every other tendency leave of the species, `c̃ = c⁰ + Δt Gᵒ`: `κ = min(1, c̃ / (Δt L¹))`,
which is exactly one where the draw fits. The loss rate `other_loss` is then weighted by the
blended Patankar fraction `φ = c̃′ / (c̃′ + max(0, Δt L - β c̃′))` against the rest,
`c̃′ = c̃ - Δt κ L¹` (see [`patankar_fraction`](@ref)). Together they remove no more than `c̃`
for any `Δt`. Both are one before the first time step, when the stage
interval is not known.
"""
@inline function sequential_sink_fractions(i, j, k, G, stage::StageStart, name, first_loss, other_loss)
    Δt = stage_duration(stage)
    c̃ = max(0, stage_remainder(i, j, k, G, stage, name))
    demand = Δt * max(0, first_loss)
    exhausted = demand > c̃
    numerator = ifelse(exhausted, c̃, one(c̃))
    denominator = ifelse(exhausted, demand, one(demand))
    κ = numerator / denominator
    rest = ifelse(exhausted, zero(c̃), c̃ - demand)
    φ = patankar_fraction(rest, Δt, other_loss)
    known = stage_interval_is_known(stage)
    return ifelse(known, κ, one(κ)), ifelse(known, φ, one(φ))
end

#####
##### Implicit relaxation toward a target
#####
#
# A process that relaxes a content `c` toward a non-negative target `c_eq` at rate `ω`
# (condensation toward the equilibrium condensate, activation toward the activated number) can
# be advanced over the coming stage by backward Euler,
#
#     c⁺ = (c + ω Δt c_eq) / (1 + ω Δt),
#
# a convex combination of `c` and `c_eq`: non-negative when both are, and never past the
# target, for any `ω Δt`. The time stepper takes tendencies, so the update is applied as the
# equivalent rate `(c⁺ - c) / Δt = ω (c_eq - c) / (1 + ω Δt)`. Where several processes draw on
# one excess `x` (cloud and rain on the vapor excess), the excess relaxes as
# `x⁺ = x / (1 + Δt Σωᵢ)` and process `i` takes the share `ωᵢ / Σω` of `x - x⁺`.

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The content `(c + ωΔt c_eq) / (1 + ωΔt)` that backward Euler leaves after relaxing `c` toward
`c_eq` over a stage, with `ωΔt` the product of the relaxation rate and the stage interval.
"""
@inline implicit_relaxation(c, c_eq, ωΔt) = (c + ωΔt * c_eq) / (1 + ωΔt)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The rate `ω (c_eq - c) / (1 + ω Δt)` that, applied over `Δt`, takes `c` to
[`implicit_relaxation`](@ref)`(c, c_eq, ω Δt)`. It is the explicit rate `ω (c_eq - c)` at
`Δt = 0`.
"""
@inline implicit_relaxation_rate(c, c_eq, ω, Δt) = ω * (c_eq - c) / (1 + ω * Δt)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The rates `ωᵢ xᵢ / (1 + Δt Σω)` of processes with relaxation rates `ω` that draw on one
shared excess, each seeing the excess `xᵢ` (the same `x` for all when they see one excess):
backward Euler for the excess, `x⁺ = x / (1 + Δt Σω)`, split by `ωᵢ / Σω`.
"""
@inline function shared_excess_relaxation_rates(x::Tuple, ω::Tuple, Δt)
    D = 1 + Δt * sum(ω)
    return map((xᵢ, ωᵢ) -> ωᵢ * xᵢ / D, x, ω)
end

# No microphysics: nothing to add.
compute_microphysical_tendencies!(::Nothing, model) = nothing

# Default fused per-tracer kernel: ℳ and 𝒰 built once per cell, contributions
# accumulated into each G field via `+=`.
function compute_microphysical_tendencies!(microphysics, model)
    grid = model.grid
    arch = grid.architecture
    G = model.timestepper.Gⁿ

    moist_name = moisture_prognostic_name(microphysics)
    prog_names = prognostic_field_names(microphysics)
    all_names = (moist_name, prog_names...)
    G_tuple = map(n -> getproperty(G, n), all_names)
    name_tuple = map(Val, all_names)

    # Microphysics responds to the physical velocity of the current state, so we pass
    # `model.velocities` rather than `transport_velocities(model)`, which is the contravariant
    # vertical velocity on terrain-following grids and the acoustic time average under the
    # acoustic time steppers.
    launch!(arch, grid, :xyz, _default_microphysical_tendencies_kernel!,
            G_tuple, name_tuple, grid, microphysics, model.dynamics, model.formulation,
            model.thermodynamic_constants, specific_prognostic_moisture(model),
            model.microphysical_fields, model.velocities)

    return nothing
end

@kernel function _default_microphysical_tendencies_kernel!(G_tuple, name_tuple, grid,
                                                            microphysics, dynamics, formulation,
                                                            constants, specific_prognostic_moisture,
                                                            microphysical_fields, velocities)
    i, j, k = @index(Global, NTuple)

    ρ_field = total_density(dynamics)  # total ρ: mass fractions + microphysical state
    @inbounds ρ = ρ_field[i, j, k]
    @inbounds qᵛ = specific_prognostic_moisture[i, j, k]

    q = grid_moisture_fractions(i, j, k, grid, microphysics, ρ, qᵛ, microphysical_fields)
    𝒰 = diagnose_thermodynamic_state(i, j, k, grid, formulation, dynamics, q)
    ℳ = grid_microphysical_state(i, j, k, grid, microphysics, microphysical_fields, ρ, 𝒰, velocities)

    _accumulate_microphysical_tendencies!(G_tuple, name_tuple, microphysics, i, j, k, ρ, ℳ, 𝒰, constants)
end

# Recursive Tuple iteration: type-stable and statically unrolled because the
# tuples carry their length and element types in their Tuple{...} type.
@inline _accumulate_microphysical_tendencies!(::Tuple{}, ::Tuple{}, microphysics, i, j, k, ρ, ℳ, 𝒰, constants) = nothing

@inline function _accumulate_microphysical_tendencies!(G_tuple::Tuple, name_tuple::Tuple,
                                                       microphysics, i, j, k, ρ, ℳ, 𝒰, constants)
    G = first(G_tuple)
    name = first(name_tuple)
    @inbounds G[i, j, k] += microphysical_tendency(microphysics, name, ρ, ℳ, 𝒰, constants)
    return _accumulate_microphysical_tendencies!(Base.tail(G_tuple), Base.tail(name_tuple),
                                                 microphysics, i, j, k, ρ, ℳ, 𝒰, constants)
end

#####
##### Definition of the microphysics interface, with methods for "Nothing" microphysics
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the prognostic moisture field name as a Symbol for the given microphysics scheme.

The physical meaning of the prognostic moisture field depends on the scheme:
- `Nothing` / non-equilibrium: `:ρqᵛ` (true vapor density)
- `SaturationAdjustment`: `:ρqᵉ` (equilibrium moisture density, diagnostically partitioned)
"""
moisture_prognostic_name(::Nothing) = :ρqᵛ

"""
    total_moisture_density_name

The key under which a *water* input — a surface evaporative flux, a moisture source — is
supplied to `AtmosphereModel`, `:ρqᵗ`, along with its specific alias `:qᵗ` for forcings.

``qᵗ`` denotes total moisture, so the key names the physical input without committing to the
variable that carries it: a `boundary_conditions` or `forcing` entry keyed `ρqᵗ` is routed onto
whichever moisture density the microphysics evolves (see [`moisture_prognostic_name`](@ref)).
Unlike an energy input, no conversion is involved: water added to the prognostic moisture is
water added to ``qᵗ`` under every scheme, so the routing is a pure re-key.

The prognostic moisture name is scheme-dependent — `:ρqᵛ` for non-equilibrium cloud formation,
`:ρqᵉ` for saturation adjustment — and changes with the `cloud_formation` option of
`BulkMicrophysics`, so keying a surface flux by that name ties a setup to one scheme. `ρqᵗ` is
never itself prognostic and therefore works for any of them.
"""
const total_moisture_density_name = :ρqᵗ

# Foldable, so that a name known at compile time gives one known at compile time, and the field it
# looks up in a `NamedTuple` is inferred (`specific_prognostic_moisture`, `specific_scalar_fields`).
"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Strip the leading `ρ` from a density-weighted field name to obtain
the specific (per-mass) name. For example, `:ρqᶜˡ` → `:qᶜˡ`.
"""
Base.@assume_effects :foldable specific_field_name(name::Symbol) = (s = string(name); Symbol(s[nextind(s, 1):end]))

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the specific (per-mass) moisture field name by stripping the `ρ` prefix
from [`moisture_prognostic_name`](@ref).
"""
moisture_specific_name(microphysics) = specific_field_name(moisture_prognostic_name(microphysics))

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the prognostic specific moisture field for `model`.

This is ``qᵛ`` for non-equilibrium schemes or ``qᵉ`` for saturation adjustment schemes.
To convert total specific moisture instead, pass `microphysics`, `qᵗ`, the density-weighted
microphysical variables, and the total air density.
"""
specific_prognostic_moisture(model) = model.microphysical_fields[moisture_specific_name(model.microphysics)]

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the specific humidity (vapor mass fraction) field for the given `model`.

This always returns the actual vapor field ``qᵛ`` from the microphysical fields,
regardless of microphysics scheme.
"""
specific_humidity(model) = model.microphysical_fields.qᵛ

liquid_mass_fraction(model) = liquid_mass_fraction(model.microphysics, model)
ice_mass_fraction(model) = ice_mass_fraction(model.microphysics, model)

liquid_mass_fraction(::Nothing, model) = nothing
ice_mass_fraction(::Nothing, model) = nothing

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Possibly apply saturation adjustment. If a `microphysics` scheme does not invoke saturation adjustment,
just return the `state` unmodified.

The arguments are the thermodynamic state, microphysics scheme, prognostic specific moisture,
and thermodynamic constants. The six-argument form also receives the density-weighted
microphysical prognostics and total density, so precipitation can be retained during adjustment.
Non-equilibrium schemes return the state unchanged.
"""
@inline maybe_adjust_thermodynamic_state(state, ::Nothing, qᵛ, constants) = state

# Density-weighted prognostics specify precipitation retained during adjustment.
@inline maybe_adjust_thermodynamic_state(state, microphysics, qᵛᵉ, constants, μ, ρ) =
    maybe_adjust_thermodynamic_state(state, microphysics, qᵛᵉ, constants)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return `tuple()` - `Nothing` microphysics has no prognostic variables.
"""
prognostic_field_names(::Nothing) = tuple()

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the names of prognostic fields that carry aerosol populations for `microphysics`.

Schemes without prognostic aerosol return an empty tuple by default. Microphysics schemes
with prognostic aerosol extend this interface so model components can retain or process
those fields without depending on scheme-specific names.
"""
@inline aerosol_field_names(microphysics) = tuple()

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the names of the prognostic microphysical fields that carry condensate *mass*
(condensate and precipitation densities), excluding number-concentration fields.

This is the subset of [`prognostic_field_names`](@ref) that, together with the moisture
density, is summed by [`total_condensate_density`](@ref) to form the total condensate mass per unit
volume. It defaults to all prognostic fields; schemes with prognostic number concentrations
(e.g. two-moment) override it to drop the `ρnˣ` fields.
"""
condensate_field_names(microphysics) = prognostic_field_names(microphysics)
condensate_field_names(::Nothing) = tuple()

# The densities whose tendencies the pressure of an acoustic substep loop ramps with: the prognostic
# moisture and the condensate masses. Number concentrations, other moments and tracers are not among them.
moisture_forcing_names(microphysics) = (moisture_prognostic_name(microphysics), condensate_field_names(microphysics)...)

# Precipitating water is part of the thermodynamic moisture bundle, but does not
# equilibrate as cloud condensate during a saturated parcel displacement.
@inline precipitating_mass_fraction(i, j, k, microphysics, microphysical_fields) = 0


"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Build microphysical fields associated with `microphysics` on `grid` and with
user defined `boundary_conditions`.
"""
materialize_microphysical_fields(microphysics::Nothing, grid, boundary_conditions) = (; qᵛ=CenterField(grid))

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the aerosol population stored in a microphysics scheme's native units.

The units are the scheme's own: a volumetric distribution returns [m⁻³], while a
distribution specified per unit mass of air returns [kg⁻¹]. Use
[`initial_aerosol_number_density`](@ref) to obtain the value a prognostic `ρnᵃ` holds,
whichever basis a scheme uses. A scheme may report a population here and carry no `ρnᵃ`.

Returns `0` by default.
"""
initial_aerosol_number(microphysics) = 0

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the default aerosol number *density* ``ρ nᵃ`` [m⁻³] for a microphysics scheme,
given the air density `ρ` (a field for grid models, a number for parcels).

This is the value `set!` writes into the prognostic field `ρnᵃ` when the scheme has one
and the user supplies neither `nᵃ` nor `ρnᵃ`. It is derived from the aerosol size
distribution stored in the microphysics scheme, so it stays consistent with the activation
parameters. A scheme may report a population here and still have no field to write it to;
`aerosol_field_names(microphysics) == ()` is what says so.

Each scheme is responsible for the units of its own aerosol distribution: the density
argument is here so that a scheme whose distribution is specified *per unit mass*
[kg⁻¹], as `PredictedParticlePropertiesMicrophysics` is through
`AerosolMode.number_mixing_ratio`, can return the ``ρ``-weighted value that `ρnᵃ` holds,
while a scheme whose distribution is already a volumetric concentration [m⁻³] ignores `ρ`.
Breeze's convention throughout is that `nᵃ = ρnᵃ / ρ` is per unit mass [kg⁻¹]; a scheme
that omits this scaling diagnoses `nᵃ` with a spurious inverse-density dependence.

By default, forwards to [`initial_aerosol_number`](@ref), which returns `0`
unless a scheme overrides it.
"""
initial_aerosol_number_density(microphysics, ρ) = initial_aerosol_number(microphysics)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Write the default aerosol reservoir [`initial_aerosol_number_density`](@ref) into `ρnᵃ`,
using the total air density [`total_density`](@ref) of `model`. A no-op for schemes without
prognostic aerosol.

Called at the end of `AtmosphereModel` construction, and again from every `set!` that does
not supply `nᵃ` or `ρnᵃ`, so the reservoir is weighted by whichever density is established
at the time: the reference density for anelastic dynamics, a prescribed density for the
kinematic driver, the reconciled total density for compressible dynamics. Compressible
density fields are zero at construction, so there the constructor writes zero and the first
`set!` carrying `ρ`, `ρᵈ`, or a [`HydrostaticallyBalancedDensity`](@ref) fills it in.

Because this runs on every such `set!`, a later call that re-initializes the state also
resets the reservoir to the distribution default. Pass `nᵃ` or `ρnᵃ` explicitly to carry a
depleted reservoir across a `set!`.
"""
function set_default_aerosol_number!(model)
    fields = model.microphysical_fields
    if :ρnᵃ ∈ keys(fields)
        ρ = total_density(model.dynamics)
        set!(fields.ρnᵃ, initial_aerosol_number_density(model.microphysics, ρ))
    end
    return nothing
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Update auxiliary microphysical fields at grid point `(i, j, k)`.

This is the **single interface function** for updating all auxiliary (non-prognostic)
microphysical fields. Microphysics schemes should extend this function.

The function receives:
- `μ`: NamedTuple of microphysical fields (mutated)
- `i, j, k`: Grid indices (after `μ` since this is a mutating function)
- `microphysics`: The microphysics scheme
- `ℳ`: The microphysical state at this point
- `ρ`: Local density
- `𝒰`: Thermodynamic state
- `constants`: Thermodynamic constants

## Why `i, j, k` is needed

Grid indices cannot be eliminated because:
1. Fields must be written at specific grid points
2. Some schemes need grid-dependent logic (e.g., `k == 1` for bottom boundary
   conditions in sedimentation schemes)

## What to implement

Schemes should write all auxiliary fields in one function. This includes:
- Specific moisture fractions (`qᶜˡ`, `qʳ`, etc.) from the microphysical state
- Derived quantities (`qˡ = qᶜˡ + qʳ`, `qⁱ = qᶜⁱ + qˢⁿ`)
- Vapor mass fraction `qᵛ` from the thermodynamic state
- Terminal velocities for sedimentation

See [`WarmRainState`](@ref) implementation below for an example.
"""
function update_microphysical_auxiliaries! end

# Nothing microphysics: do nothing for any state
@inline function update_microphysical_auxiliaries!(μ, i, j, k, grid, microphysics::Nothing, ℳ, ρ, 𝒰, constants)
    return nothing
end

# Explicit disambiguation: Nothing microphysics + WarmRainState
@inline function update_microphysical_auxiliaries!(μ, i, j, k, grid, microphysics::Nothing, ℳ::WarmRainState, ρ, 𝒰, constants)
    return nothing
end

# Explicit disambiguation: Nothing microphysics + NothingMicrophysicalState
@inline function update_microphysical_auxiliaries!(μ, i, j, k, grid, microphysics::Nothing, ℳ::NothingMicrophysicalState, ρ, 𝒰, constants)
    return nothing
end

# Default for WarmRainState (used by DCMIP2016Kessler and non-precipitating warm-rain schemes)
@inline function update_microphysical_auxiliaries!(μ, i, j, k, grid, microphysics, ℳ::WarmRainState, ρ, 𝒰, constants)
    # Write state fields
    @inbounds μ.qᶜˡ[i, j, k] = ℳ.qᶜˡ
    @inbounds μ.qʳ[i, j, k] = ℳ.qʳ

    # Vapor from thermodynamic state
    @inbounds μ.qᵛ[i, j, k] = 𝒰.moisture_mass_fractions.vapor

    # Derived: total liquid
    @inbounds μ.qˡ[i, j, k] = ℳ.qᶜˡ + ℳ.qʳ

    return nothing
end

# Fallback for NothingMicrophysicalState
@inline function update_microphysical_auxiliaries!(μ, i, j, k, grid, microphysics, ℳ::NothingMicrophysicalState, ρ, 𝒰, constants)
    return nothing
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Update the auxiliary fields of `microphysics` that are not local to a grid point, such as a
reduction over each column, from the current state of `model`. Called by `update_state!`
after `model.temperature` and the pointwise auxiliary fields
([`update_microphysical_auxiliaries!`](@ref)) are computed, and before their halos are filled.
Does nothing by default.
"""
update_microphysical_column_auxiliaries!(microphysics, model) = nothing

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Update all microphysical fields at grid point `(i, j, k)`.

This orchestrating function:
1. Builds the microphysical state ℳ via [`microphysical_state`](@ref)
2. Calls [`update_microphysical_auxiliaries!`](@ref) to write auxiliary fields

Schemes should implement [`update_microphysical_auxiliaries!`](@ref), not this function.
"""
@inline function update_microphysical_fields!(μ, i, j, k, grid, microphysics::Nothing, ρ, 𝒰, constants)
    @inbounds μ.qᵛ[i, j, k] = 𝒰.moisture_mass_fractions.vapor
    return nothing
end

@inline function update_microphysical_fields!(μ, i, j, k, grid, microphysics, ρ, 𝒰, constants)
    # velocities are not used for auxiliary field updates, pass zeros
    zero_velocities = (; u = zero(ρ), v = zero(ρ), w = zero(ρ))
    ℳ = grid_microphysical_state(i, j, k, grid, microphysics, μ, ρ, 𝒰, zero_velocities)
    update_microphysical_auxiliaries!(μ, i, j, k, grid, microphysics, ℳ, ρ, 𝒰, constants)
    return nothing
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Convert total specific moisture ``qᵗ`` to the scheme-dependent specific moisture ``qᵛᵉ``
given the density-weighted microphysical variables `μ` and the total air density `ρ`,

```math
qᵛᵉ = qᵗ - Σ ρqᶜ / ρ
```

where the sum runs over the independent condensate mass densities named by
[`condensate_field_names`](@ref). Diagnostic cloud fractions, number concentrations, and
dependent moments (such as the P3 rime mass ``ρqᶠ``, already contained in ``ρqⁱ``) are
therefore excluded. Both the values of `μ` and `ρ` may be scalars or fields.
For `Nothing` microphysics there is no condensate, so ``qᵛᵉ = qᵗ``.

This is used both by `set!`, to convert a total moisture input, and by parcel models, which
carry total moisture ``qᵗ`` as their prognostic variable.

Since `condensate_field_names` is the complement of the prognostic moisture — the same
partition [`total_condensate_density`](@ref) uses — this recovers vapor for non-equilibrium
schemes and equilibrium moisture ``qᵉ`` for saturation-adjustment schemes, with no
per-scheme method needed.

```jldoctest
using Breeze
using Breeze.Microphysics: DCMIP2016KesslerMicrophysics

microphysics = DCMIP2016KesslerMicrophysics()
μ = (ρqᶜˡ=0.0012, ρqʳ=0.0024)
specific_prognostic_moisture(microphysics, 0.02, μ, 1.2)

# output
0.017
```
"""
@inline specific_prognostic_moisture(microphysics, qᵗ, μ, ρ) =
    subtract_condensate(qᵗ, μ, ρ, condensate_field_names(microphysics))

@inline subtract_condensate(qᵗ, μ, ρ, ::Tuple{}) = qᵗ
@inline subtract_condensate(qᵗ, μ, ρ, names::Tuple{Symbol, Vararg}) = qᵗ - sum_properties(μ, names) / ρ

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Compute [`MoistureMassFractions`](@ref) from a microphysical state `ℳ` and
scheme-dependent specific moisture ``qᵛᵉ``.

The input ``qᵛᵉ`` is the scheme-dependent specific moisture: vapor for non-equilibrium
schemes, or equilibrium moisture (``qᵉ = qᵛ + qᶜˡ``) for saturation adjustment schemes.

This is the state-based (gridless) interface for computing moisture fractions.
Microphysics schemes should extend this method to partition moisture based on
their prognostic variables.

The default implementation for `Nothing` microphysics assumes all moisture is vapor.
"""
@inline moisture_fractions(::Nothing, ℳ, qᵛ) = MoistureMassFractions(qᵛ)
@inline moisture_fractions(microphysics, ::NothingMicrophysicalState, qᵛ) = MoistureMassFractions(qᵛ)
@inline moisture_fractions(::Nothing, ::NothingMicrophysicalState, qᵛ) = MoistureMassFractions(qᵛ)

# Disambiguation for Nothing microphysics + specific state types
@inline moisture_fractions(::Nothing, ℳ::WarmRainState, qᵛ) = MoistureMassFractions(qᵛ)
@inline moisture_fractions(::Nothing, ℳ::NamedTuple, qᵛ) = MoistureMassFractions(qᵛ)

# WarmRainState: cloud liquid + rain
# Input qᵛ is vapor; used with condensate to build moisture fractions.
@inline function moisture_fractions(microphysics, ℳ::WarmRainState, qᵛ)
    qˡ = ℳ.qᶜˡ + ℳ.qʳ
    return MoistureMassFractions(qᵛ, qˡ)
end

# Fallback for NamedTuple microphysical state (used by parcel models with prognostic microphysics).
# NamedTuple contains specific moisture fractions computed from ρ-weighted prognostics.
# Input qᵛᵉ is scheme-dependent specific moisture (vapor or equilibrium moisture).
@inline function moisture_fractions(microphysics, ℳ::NamedTuple, qᵛᵉ)
    z = zero(qᵛᵉ)
    qˡ = get(ℳ, :qᶜˡ, z) + get(ℳ, :qʳ, z)
    qⁱ = get(ℳ, :qᶜⁱ, z) + get(ℳ, :qˢⁿ, z)
    return MoistureMassFractions(qᵛᵉ, qˡ, qⁱ)
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Grid-indexed version of [`moisture_fractions`](@ref).

This is the **generic wrapper** that:
1. Extracts prognostic values from `μ_fields` via [`extract_microphysical_prognostics`](@ref)
2. Builds the microphysical state via [`microphysical_state`](@ref) with `𝒰 = nothing`
3. Calls [`moisture_fractions`](@ref)

This works for **non-equilibrium schemes** where cloud condensate is prognostic.
Non-equilibrium schemes don't need `𝒰` to build their state (they use prognostic fields).

**Saturation adjustment schemes** should override this to read from diagnostic fields.
"""
@inline function grid_moisture_fractions(i, j, k, grid, microphysics, ρ, qᵛ, μ_fields)
    μ = extract_microphysical_prognostics(i, j, k, microphysics, μ_fields)
    # velocities are not used for moisture fraction computation, pass zeros
    zero_velocities = (; u = zero(ρ), v = zero(ρ), w = zero(ρ))
    ℳ = microphysical_state(microphysics, ρ, μ, nothing, zero_velocities)
    return moisture_fractions(microphysics, ℳ, qᵛ)
end

# Fallback for Nothing microphysics (no fields to index)
@inline grid_moisture_fractions(i, j, k, grid, microphysics::Nothing, ρ, qᵛ, μ) = MoistureMassFractions(qᵛ)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the liquid and ice mass fractions for cloud optics and the effective ice radius (m).
The default uses the thermodynamic condensate in `q` and the radiation model's ice radius.
Schemes with precipitation or a diagnosed ice size specialize this function. Gas optics still
use the full [`grid_moisture_fractions`](@ref), including precipitation, to count dry air.
"""
@inline radiative_cloud_properties(i, j, k, grid, microphysics, ρ, μ, q, ice_radius) =
    (liquid = q.liquid, ice = q.ice, ice_radius = ice_radius)

#####
##### Total condensate and total air density (diagnosed from dry density)
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Total condensate density ``ρᵗ = ρqᵛᵉ + Σ ρqᶜ`` at `(i, j, k)`: the moisture density ``ρqᵛᵉ``
(vapor or equilibrium moisture) plus every condensed-species density named by
[`condensate_field_names`](@ref). Number-concentration fields (`ρnˣ`) are excluded. This sums
all phases of the condensable species (water by default), so other condensates can be added by
extending `condensate_field_names`.
"""
@inline function total_condensate_density(i, j, k, microphysics, moisture_density, microphysical_fields)
    ρqᵛᵉ = @inbounds moisture_density[i, j, k]
    ρqᶜ = sum_microphysical_densities(i, j, k, microphysical_fields, condensate_field_names(microphysics))
    return ρqᵛᵉ + ρqᶜ
end

# Compile-time recursion over the condensate field names (cf. `extract_microphysical_prognostics`).
# `false` is the additive identity and promotes to the field element type.
@inline sum_microphysical_densities(i, j, k, microphysical_fields, ::Tuple{}) = false
@inline function sum_microphysical_densities(i, j, k, microphysical_fields, names::Tuple{Symbol, Vararg})
    ρqˣ = @inbounds getproperty(microphysical_fields, first(names))[i, j, k]
    return ρqˣ + sum_microphysical_densities(i, j, k, microphysical_fields, Base.tail(names))
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Total air density ``ρ = ρᵈ + ρᵗ`` at `(i, j, k)`: the dry-air density `dry_density`
plus the [`total_condensate_density`](@ref) ``ρᵗ``. This is the diagnosed total mass density used
where total mass enters the physics — the gravitational/buoyancy term and the equation of state.
"""
@inline function total_density(i, j, k, dry_density, microphysics, moisture_density, microphysical_fields)
    ρᵈ = @inbounds dry_density[i, j, k]
    return ρᵈ + total_condensate_density(i, j, k, microphysics, moisture_density, microphysical_fields)
end

#####
##### Sedimentation interface
#####
#
# Microphysics schemes describe how their condensate falls through two functions:
#
#   sedimentation_velocity(microphysics, microphysical_fields, ::Val{name}) → field or nothing
#       the signed vertical velocity [m/s] the prognostic `name` falls with (negative = downward)
#   condensate_liquid_fraction(microphysics, ::Val{name}) → number in [0, 1]
#       the liquid fraction of the condensate mass `name` (1 liquid, 0 ice); required for every
#       name in condensate_field_names(microphysics) that sediments
#
# The velocity moves the tracer: `microphysical_velocities` adds it to the transport velocity
# in `scalar_tendency`. The liquid fraction says which latent heat rides along with the falling mass
# when the thermodynamic variables are transported by sedimentation
# (`sedimentation_tendency`). The two are independent: P3's liquid on ice falls
# at the ice speed but carries liquid enthalpy.

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the sedimentation velocity field (vertical component, [m/s], negative = downward) for
the prognostic tracer `name`, or `nothing` (the default) if the tracer does not sediment.

Microphysics schemes extend this function for each sedimenting tracer, dispatching on
`::Val{name}`.
"""
@inline sedimentation_velocity(microphysics, microphysical_fields, ::Val) = nothing

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the liquid fraction of the condensate mass `name`: `1` for liquid, `0` for ice, a number
in between for a mass of mixed composition, or `nothing` (the default) for anything that is not
a sedimenting condensate mass.

The fraction must match how [`moisture_fractions`](@ref) bins the mass into the liquid and ice
mass fractions, since those fix the latent heat and heat capacity the thermodynamic state
attributes to it. Every name in [`condensate_field_names`](@ref) with a
[`sedimentation_velocity`](@ref) must declare it; [`materialize_sedimentation`](@ref) checks
this at model construction, since a falling mass without one would leave its latent heat
behind. The fraction is the enthalpy the mass carries, not what it falls with: P3's liquid on
ice `ρqʷⁱ` falls at the ice speed yet is liquid, because no fusion enthalpy has been released
for it and [`moisture_fractions`](@ref) counts it in the liquid mass fraction.

The default `nothing` covers two cases, neither needing a method: condensate that is not a
prognostic mass (saturation-adjusted cloud), and a tracer that is not a condensate mass (a
number moment such as `ρnᶜˡ`, or a non-additive property such as P3's `ρqᶠ` and `ρbᶠ`). A
sedimenting condensate mass with no liquid fraction is an error.

The acoustic substep loop of the compressible core projects the tendency of every name in
[`condensate_field_names`](@ref) onto its pressure with the sensitivity of the mass's phase, so
there every such name must declare its fraction, whether or not it sediments.

A mixed-phase particle is normally two condensate masses sharing a fall speed, as P3 carries ice
`ρqⁱ` and the liquid on it `ρqʷⁱ`. One mass of mixed composition may instead return its liquid
fraction, which `liquid_fraction_content` resolves exactly, the content being linear in
composition.
"""
@inline condensate_liquid_fraction(microphysics, ::Val) = nothing

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the fractions `(vapor, liquid, ice)` of a change of the prognostic moisture density
([`moisture_prognostic_name`](@ref)) that each phase takes at fixed temperature, in a cell whose
moisture mass fractions are `q`.

The default is all vapor: a scheme with prognostic condensate carries the vapor as its moisture
density. A scheme whose moisture density includes condensate that it diagnoses (saturation
adjustment) extends this with the partition its equilibrium gives a change.

The acoustic substep loop of the compressible core projects the moisture tendency onto its
pressure with the sensitivities of these phases.
"""
@inline prognostic_moisture_phase_fractions(i, j, k, grid, microphysics, microphysical_fields, q) =
    (one(q.vapor), zero(q.vapor), zero(q.vapor))

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the phase equilibrium to which the scheme adjusts the partition of its prognostic moisture
density ([`moisture_prognostic_name`](@ref)) in saturated air, or `nothing` if it adjusts none.

The default is `nothing`: a scheme with prognostic condensate holds the partition it carries.
Saturation adjustment returns its equilibrium. In a cell where such a scheme holds cloud
condensate (where [`prognostic_moisture_phase_fractions`](@ref) gives the vapor no share), the
pressure that the compressible core re-diagnoses is that of the adjusted partition, in which
warming evaporates condensate, and the acoustic substep loop linearizes that pressure.
"""
@inline saturation_adjusted_equilibrium(microphysics) = nothing

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the microphysical velocities associated with `microphysics`, `microphysical_fields`, and tracer `name`.

Must be either `nothing`, or a NamedTuple with three components `u, v, w`.
The velocities are added to the bulk flow velocities for advecting the tracer.
For example, the terminal velocity of falling rain.

The generic implementation calls [`sedimentation_velocity`](@ref) and uses
the result as the vertical velocity component.
"""
@inline function microphysical_velocities(microphysics, microphysical_fields, name)
    w = sedimentation_velocity(microphysics, microphysical_fields, name)
    return sedimentation_velocity_tuple(w)
end

@inline sedimentation_velocity_tuple(::Nothing) = nothing
@inline sedimentation_velocity_tuple(w) = (; u = ZeroField(), v = ZeroField(), w)

#####
##### Sedimentation velocity fields
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Build a `ZFaceField` suitable for storing a sedimentation velocity: `bottom = nothing`
ensures a kernel-set bottom-face value is preserved during `fill_halo_regions!`, while the
default impenetrable top holds `w = 0` so nothing falls in through the model top.
"""
function sedimentation_velocity_field(grid)
    boundary_conditions = FieldBoundaryConditions(grid, (Center(), Center(), Face()); bottom=nothing)
    return ZFaceField(grid; boundary_conditions)
end

# Bottom boundary treatment of a diagnosed fall speed. Index `k = 1` is the bottom face of
# the domain and carries the bottom precipitation flux: `nothing` (the default
# precipitation boundary condition) keeps the diagnosed fall speed there, so precipitation
# leaves through an open bottom, while an impenetrable boundary condition zeroes it, so
# precipitation accumulates in the lowest cell instead. Dispatch is on the
# boundary-condition *type*, so the choice folds to a constant per concrete scheme and
# stays GPU-safe.
#
# TODO: Use the lowest *active* face of each column rather than `k = 1` so the condition
# also applies over an immersed bottom.
const ImpenetrableSedimentationBC = BoundaryCondition{<:NormalFlow, Nothing}

@inline bottom_sedimentation_velocity(::Nothing, w) = w
@inline bottom_sedimentation_velocity(::ImpenetrableSedimentationBC, w) = zero(w)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Store the fall-speed magnitude `𝕎` diagnosed at cell center `(i, j, k)` in the
sedimentation velocity field `w_field` at the cell's bottom face: microphysics libraries
return positive magnitudes while Breeze stores signed vertical velocities (negative =
downward), and sedimentation is always downward, so the donor cell for face `k` is cell
`k` itself. At `k = 1` the precipitation boundary condition `bc` is applied (see
`bottom_sedimentation_velocity`); the top face (`k = Nz + 1`) lies outside the `:xyz`
launch region and is held at zero by the impenetrable top boundary condition.
"""
@inline function write_sedimentation_velocity!(w_field, i, j, k, bc, 𝕎)
    w = -𝕎
    w₀ = bottom_sedimentation_velocity(bc, w)
    @inbounds w_field[i, j, k] = ifelse(k == 1, w₀, w)
    return nothing
end

#####
##### Sedimenting condensates
#####
#
# Everything the model needs to know about each sedimenting condensate mass, resolved once at
# construction: the velocity field it falls with, its specific-humidity field and the prognostic
# partial density behind it, its liquid fraction, and the advection scheme that transports
# it. `sedimentation_tendency` and `implicit_sedimentation_step!` read these to transport
# the condensate part of ρθ / ρs with the falling mass, and the surface precipitation flux
# diagnostic sums their bottom-face fluxes, so all are built from the same declarations as the
# tracer transport itself.

"""
$(TYPEDEF)
$(TYPEDFIELDS)

A condensate mass that sediments, as `model.sedimentation` holds it: one for every name in
[`condensate_field_names`](@ref) with a [`sedimentation_velocity`](@ref), keyed by that name.
"""
struct SedimentingCondensate{W, Q, D, P, A}
    "Signed vertical sedimentation velocity field [m s⁻¹], negative for downward motion"
    velocity :: W
    "Specific humidity field of the condensate [kg kg⁻¹]"
    specific_humidity :: Q
    "Prognostic partial density field the specific humidity is diagnosed from [kg m⁻³]"
    density :: D
    "Liquid fraction of the mass: 1 liquid, 0 ice (see [`condensate_liquid_fraction`](@ref))"
    liquid_fraction :: P
    "Advection scheme that transports the condensate mass"
    advection :: A
end

Adapt.adapt_structure(to, c::SedimentingCondensate) =
    SedimentingCondensate(adapt(to, c.velocity), adapt(to, c.specific_humidity), adapt(to, c.density),
                          adapt(to, c.liquid_fraction), adapt(to, c.advection))

Base.summary(c::SedimentingCondensate) = string("SedimentingCondensate(", liquid_fraction_summary(c.liquid_fraction), ", ", summary(c.advection), ")")
Base.show(io::IO, c::SedimentingCondensate) = print(io, summary(c))

liquid_fraction_summary(f) = f == 1 ? "liquid" : f == 0 ? "ice" : string("liquid fraction ", prettysummary(f))

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Materialize the sedimenting condensates for the selected dynamics. Eulerian dynamics use
the microphysics-only materializer by default.
"""
materialize_sedimentation(dynamics, microphysics, microphysical_fields, advection) =
    materialize_sedimentation(microphysics, microphysical_fields, advection)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the `NamedTuple` of [`SedimentingCondensate`](@ref)s of `microphysics`, keyed by prognostic
name: one for every name in [`condensate_field_names`](@ref) with a [`sedimentation_velocity`](@ref),
holding that velocity field, the specific-humidity field, the prognostic partial density it is
diagnosed from, its [`condensate_liquid_fraction`](@ref), and the `advection` scheme that transports the
tracer's mass. Condensate that does not sediment (for example, cloud condensate diagnosed by
saturation adjustment) is absent: it moves no mass and therefore no latent heat. The result is the
empty `(;)` when nothing sediments, including for `Nothing` microphysics.

Throws an `ArgumentError` if a sedimenting condensate mass declares no liquid fraction.
"""
function materialize_sedimentation(microphysics, microphysical_fields, advection)
    names = condensate_field_names(microphysics)
    condensates = map(names) do name
        sedimenting_condensate(microphysics, microphysical_fields, advection, Val(name))
    end
    sedimenting = [name => condensate for (name, condensate) in zip(names, condensates) if !isnothing(condensate)]
    return (; sedimenting...)
end

function sedimenting_condensate(microphysics, μ, advection, ::Val{name}) where name
    velocity = sedimentation_velocity(microphysics, μ, Val(name))
    isnothing(velocity) && return nothing
    liquid_fraction = condensate_liquid_fraction(microphysics, Val(name))
    isnothing(liquid_fraction) &&
        throw(ArgumentError("Condensate mass $name sediments but declares no condensate_liquid_fraction, " *
                            "so its latent heat could not follow the falling mass."))
    specific_humidity = getproperty(μ, specific_field_name(name))
    density = getproperty(μ, name)
    return SedimentingCondensate(velocity, specific_humidity, density, liquid_fraction, getproperty(advection, name))
end

#####
##### Sedimentation of the condensate part of the thermodynamic variables
#####
#
# The thermodynamic variables carry a condensate part — the deficit −(ℒˡ(T) qˡ + ℒⁱ(T) qⁱ) / (ĉᵖ Π)
# of θˡⁱ, the content qˡ (cˡ T − ℒˡ₀) + qⁱ (cⁱ T − ℒⁱ₀) of s — and when condensate falls, that
# part must fall with it. Rain-out then leaves the latent warming from forming the rain aloft
# and pre-cools the layer that later evaporates it, the mechanism that drives cold pools.
#
# The falling mass carries its enthalpy, and each cell converts what it gains or loses locally.
# Each formulation supplies three things at a cell (`condensate_content`): per phase, the content
# χˣ = ∂φ/∂qˣ|_T along the composition increment of the dynamics
# (`sedimentation_composition_increment`: dry air makes up the departed mass where the total
# density is fixed, every fraction renormalizes where it falls with the condensate); per phase,
# the transported enthalpy (hˣ on the compressible
# core, hˣ − hᵈ under the fixed-density convention); and ∂φ/∂h, the local thermal response.
# A flux out of a cell removes χ per unit mass, so the cell the condensate leaves keeps its
# temperature; a flux in delivers χ plus ∂φ/∂h (h_upwind − h), the sensible heat the mass brings.
# For s the content is h and ∂s/∂h = 1, so the sum collapses to the flux form ∂z(h_up F) and ∫ρs
# is conserved. For θˡⁱ it must not: χ is a Jacobian that varies with the Exner function, so
# moving it between pressure levels would conserve ∫ρθ, which precipitation does not (heat
# released at one pressure and absorbed at another). The θˡⁱ tendency is a cell-local response,
# not the divergence of a unique conservative thermodynamic face flux. These are instantaneous
# responses, not exact finite-step thermal reconstructions.
#
# The mass fluxes are the ones the tracer tendency actually applies to the cell
# (`sedimentation_mass_fluxes`, formed per cell because bounds-preserving WENO limits its
# reconstructions per cell, and at the velocity that tendency transports the tracer with),
# weighted like it by the total density; the enthalpy each brings is that of the cell it drains
# (`condensate_content_fluxes`), the cell above the face when the condensate falls, the cell
# below when an updraft outruns its fall speed; and the cell's continuity-to-total density ratio
# turns the resulting change of the specific variable into that of the continuity-density-weighted
# prognostic.
#
# The content moves in the same two parts as the mass. `sedimentation_tendency` carries the part
# of the mass flux the tracer tendency applies (the whole flux of an explicit scheme, the
# CFL-limited fraction under adaptive implicit vertical advection). The remainder that the
# tridiagonal solve applies depends on the solved tracer state, so its content is moved by
# `implicit_sedimentation_step!` between the tracers' solves and the thermodynamic variable's
# own, from the fluxes the solves actually applied, and then takes the thermodynamic variable's
# post-solve (its implicit transport and diffusion on the SSP path; diffusion only on the acoustic
# path, whose implicit thermodynamic transport runs inside the substep loop). An estimate of that
# remainder at the pre-solve state
# would overstate a one-cell loss by the factor 1 + C at implicit Courant number C, precisely in
# the regime the solve exists for.

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the condensate content of the thermodynamic variable of `formulation` at cell `(i, j, k)`,
as `(; χ = (χˡ, χⁱ), h = (hˡ, hⁱ), ∂φ∂h)`: per phase the content `χˣ = ∂φ/∂qˣ` of the specific
variable `φ` at fixed temperature along the dynamics' composition increment
([`sedimentation_composition_increment`](@ref)); per phase the enthalpy the falling mass
carries (phase enthalpy `hˣ` on the compressible core, `hˣ − hᵈ` under the fixed-density
convention); and `∂φ/∂h`, the local response of `φ` to heating: one for `s`, and for `θˡⁱ`
`1 / (ĉᵖ Π)` at prescribed pressure (the anelastic core) or the fixed-gas-density response
`β_cv` on the compressible core (see `sedimentation_thermal_response`). Each thermodynamic
formulation extends this function for its `formulation` type. The remaining arguments are the model's
`dynamics`, thermodynamic `constants`, `microphysics` and `microphysical_fields`, prognostic
`specific_prognostic_moisture`, and `temperature` field. [`sedimentation_tendency`](@ref)
consumes the content.
"""
function condensate_content end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the tendency of the continuity-density-weighted thermodynamic variable (`ρθ = ρᵈ θ` or `ρs = ρᵈ s`)
at cell `(i, j, k)` from the sedimentation of the condensate the `condensates` describe (see
[`materialize_sedimentation`](@ref)): the part the tracer tendencies apply, which
is the whole transport of an explicit scheme and the CFL-limited explicit fraction under adaptive
implicit vertical advection (the remainder follows in [`implicit_sedimentation_step!`](@ref)).
Callers add the result to their tendency. `wᵗ` is the vertical velocity the tracer tendencies
transport the condensates with; the remaining arguments are those of
[`condensate_content`](@ref). Returns zero when no condensate sediments.

With `V` the cell volume, `ρᶠ` the total density at each face and `±` the face's outward sign,
the tendency is

    −(ρᵈ / ρ) V⁻¹ Σ_faces ± ρᶠ Σᵢ [cᵢ(Wᵢ) Fᵢ(Wᵢ) − cᵢ(wᵗ) Fᵢ(wᵗ)] ,

where `Fᵢ(w)` is the vertical advective flux of condensate `i`'s humidity at velocity `w`
through the face with the scheme that transports the tracer ([`sedimentation_mass_fluxes`](@ref)),
`Wᵢ = wᵗ + wᵢ` its total velocity, `ρ` the [`total_density`](@ref) that weights the tracer's
mass flux, `ρᵈ` the [`continuity_density`](@ref) that carries the thermodynamic variable, and
`cᵢ(w) = χᵢ + (∂φ/∂h) (hᵢ(w) − hᵢ)` the content the flux delivers to the cell: the cell's own
`χ` of the condensate's phase, plus its `∂φ/∂h` times the enthalpy in the upwind cell of `w` in
excess of its own. A flux out drains the cell itself and delivers `χ` alone, changing the
composition at fixed temperature; a flux in adds the cell's conversion of the sensible heat the
arriving mass brings from another level. The tracer tendency advects each humidity at `Wᵢ` in
place of `wᵗ`, so the bracket is the sedimentation part of the mass flux it applies to the cell,
provided `wᵗ` is the velocity that tendency used: upwind selection and the adaptive implicit
split are nonlinear in the velocity, so fluxes formed at another one would not recombine into
the applied flux.

For `s` the delivered content is the upwind cell's `h`, so the tendency is the negative
divergence of a face flux and `∫ρs` is conserved. For `θˡⁱ` it is not: `∂θˡⁱ/∂qˣ` varies with the Exner
function, so transporting it between pressure levels would conserve `∫ρθ`, which precipitation
does not. The `θˡⁱ` tendency is a cell-local response, not the divergence of a unique
conservative thermodynamic face flux. Continuity advances `ρᵈ` without a sedimentation source on
every core, so the content moved per unit total mass is the change of the specific variable, and
the cell's ratio `ρᵈ / ρ` (one on the anelastic core, the dry mass fraction on the compressible
core) turns it into the change of the continuity-density-weighted prognostic.
"""
@inline sedimentation_tendency(i, j, k, grid, condensates, wᵗ, formulation, dynamics, constants,
                               microphysics, microphysical_fields, specific_prognostic_moisture, temperature) =
    sedimentation_content_tendency(i, j, k, grid, condensates, wᵗ, explicit_condensate_mass_fluxes,
                                   total_density(dynamics), formulation, dynamics, constants, microphysics,
                                   microphysical_fields, specific_prognostic_moisture, temperature)

# The tendency from the part of each condensate's mass fluxes that `mass_fluxes` selects:
# `explicit_condensate_mass_fluxes` for the part the tracer tendency applies,
# `implicit_condensate_mass_fluxes` for the remainder the adaptive implicit solve applied. `ρ` is
# the total density that weighted the mass fluxes: the one the solve was weighted with for the latter.
@inline sedimentation_content_tendency(i, j, k, grid, ::Tuple{}, args...) = zero(grid)

@inline function sedimentation_content_tendency(i, j, k, grid, condensates, wᵗ, mass_fluxes, ρ, formulation, dynamics,
                                                constants, microphysics, microphysical_fields, specific_prognostic_moisture,
                                                temperature)
    # Content of the cells below, at, and above k; each face draws on the two cells flanking it.
    # At k = 1 and k = Nz the cell's own content replaces the halo (impenetrable bottom; fall speeds
    # vanish at the top). `ifelse` instead of a clamped index keeps Reactant from emitting a gather.
    args = (grid, formulation, dynamics, constants, microphysics, microphysical_fields,
            specific_prognostic_moisture, temperature)
    c⁰ = condensate_content(i, j, k, args...)
    c⁻ = ifelse(k == 1, c⁰, condensate_content(i, j, k - 1, args...))
    c⁺ = ifelse(k == grid.Nz, c⁰, condensate_content(i, j, k + 1, args...))
    ρᵈ = continuity_density(dynamics)
    Φ⁻, Φ⁺ = condensate_content_fluxes(i, j, k, grid, condensates, wᵗ, mass_fluxes, ρ, c⁻, c⁰, c⁺)
    ρᶠ⁻ = densityᶜᶜᶠ(i, j, k,     grid, ρ)
    ρᶠ⁺ = densityᶜᶜᶠ(i, j, k + 1, grid, ρ)
    # anelastic: 1; compressible: qᵈ, provided ρᵈ and ρ are from the same time
    @inbounds density_ratio = ρᵈ[i, j, k] / densityᶜᶜᶜ(i, j, k, grid, ρ)
    return -(density_ratio * V⁻¹ᶜᶜᶜ(i, j, k, grid) * (ρᶠ⁺ * Φ⁺ - ρᶠ⁻ * Φ⁻))
end

# Σᵢ [cᵢ(Wᵢ) Fᵢ(Wᵢ) − cᵢ(wᵗ) Fᵢ(wᵗ)] through the lower and upper faces of cell (i, j, k): the
# sedimentation part of the advective flux of condensate content the cell receives through each
# face, per unit density and integrated over the face area, summed over the condensates.
# `mass_fluxes(i, j, k, grid, condensate, wᵗ, ρ)` returns the condensate's `((F⁻(W), F⁻(wᵗ)),
# (F⁺(W), F⁺(wᵗ)))`. `c⁻`, `c⁰` and `c⁺` are the `(; χ, h, ∂φ∂h)` of the cells below, at and
# above k.
#
# An upwind flux at Wᵢ does not decompose into scheme(wᵗ) + first-order(wᵢ), so the difference
# of the two fluxes is the only form consistent with the mass the tracer tendency moves. Taking
# the enthalpy from the cell each flux drains keeps the heat with that mass whether the
# condensate falls (both fluxes downward, both drain the cell above), rides an updraft that
# outruns its fall speed (both upward, both drain the cell below), or falls against an updraft
# (the flux at Wᵢ drains the cell above while the transport flux it replaces drained the cell
# below). Constituents are binned by their liquid fraction, so P3's liquid on ice contributes
# its ice-speed flux to the liquid content, and a fraction in between blends the two
# (`liquid_fraction_content`).
@inline condensate_content_fluxes(i, j, k, grid, ::Tuple{}, wᵗ, mass_fluxes, ρ, c⁻, c⁰, c⁺) = (zero(grid), zero(grid))

@inline function condensate_content_fluxes(i, j, k, grid, condensates::Tuple, wᵗ, mass_fluxes, ρ, c⁻, c⁰, c⁺)
    condensate = first(condensates)
    w = condensate.velocity
    f = condensate.liquid_fraction
    F⁻, F⁺ = mass_fluxes(i, j, k, grid, condensate, wᵗ, ρ)
    χ = liquid_fraction_content(f, c⁰.χ)
    h⁻ = liquid_fraction_content(f, c⁻.h)
    h⁰ = liquid_fraction_content(f, c⁰.h)
    h⁺ = liquid_fraction_content(f, c⁺.h)
    Φ⁻ = condensate_content_flux(i, j, k,     wᵗ, w, F⁻, χ, c⁰.∂φ∂h, h⁰, h⁻, h⁰)
    Φ⁺ = condensate_content_flux(i, j, k + 1, wᵗ, w, F⁺, χ, c⁰.∂φ∂h, h⁰, h⁰, h⁺)
    rest⁻, rest⁺ = condensate_content_fluxes(i, j, k, grid, Base.tail(condensates), wᵗ, mass_fluxes, ρ, c⁻, c⁰, c⁺)
    return Φ⁻ + rest⁻, Φ⁺ + rest⁺
end

# Content flux of one condensate through face k from its mass fluxes `F = (F(W), F(wᵗ))`, each
# delivering the cell's content χ plus its conversion ∂φ/∂h of the enthalpy brought from the cell
# it drains — above the face for a downward velocity, below for an upward one — in excess of h.
@inline function condensate_content_flux(i, j, k, wᵗ, w, F, χ, ∂φ∂h, h, h_below, h_above)
    Fᵂ, Fᵗ = F
    @inbounds wᵗₖ = wᵗ[i, j, k]
    @inbounds Wₖ = wᵗₖ + w[i, j, k]
    cᵂ = delivered_content(Wₖ, χ, ∂φ∂h, h, h_below, h_above)
    cᵗ = delivered_content(wᵗₖ, χ, ∂φ∂h, h, h_below, h_above)
    return cᵂ * Fᵂ - cᵗ * Fᵗ
end

@inline function delivered_content(w, χ, ∂φ∂h, h, h_below, h_above)
    h_upwind = ifelse(w > 0, h_below, h_above)
    return χ + ∂φ∂h * (h_upwind - h)
end

# The content of a mass with liquid fraction f, from the formulation's (liquid, ice) pair. The
# content is a directional derivative in composition space and the enthalpy is extensive, so both
# are linear in f: a mass leaving along f eˡ + (1 − f) eⁱ carries f χˡ + (1 − f) χⁱ and
# f hˡ + (1 − f) hⁱ exactly, and the pure phases f = 1, 0 recover χˡ and χⁱ exactly.
@inline liquid_fraction_content(f, χ) = f * χ[1] + (1 - f) * χ[2]

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the vertical advective mass fluxes of humidity `q` through the lower and upper faces of
cell `(i, j, k)`, as `((F⁻(wᵗ + wˢ), F⁻(wᵗ)), (F⁺(wᵗ + wˢ), F⁺(wᵗ)))`: at each face, the flux at
the combined velocity and at the resolved transport velocity `wᵗ` alone, both with the tracer's
own `advection` scheme, integrated over the face area and per unit density [m³ s⁻¹]. Their
difference is the sedimentation part of the mass flux the tracer tendency applies to the cell;
[`sedimentation_tendency`](@ref) weights each with the content it delivers to the cell. The
fluxes belong to the cell rather than to a face because bounds-preserving WENO limits its
reconstructions cell by cell, so the flux through a face differs between the two cells that
share it. Under adaptive implicit vertical advection these are the CFL-scaled explicit fluxes
only; the first-order remainder the implicit solve applies is
[`implicit_sedimentation_mass_fluxes`](@ref).

Implemented in `Breeze.Advection`, which owns the flux operators.
"""
function sedimentation_mass_fluxes end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Like [`sedimentation_mass_fluxes`](@ref), but the first-order upwind remainder that the adaptive
implicit vertical solve applies to the tracer, evaluated at the solved state `ρq / ρ` with the
prognostic density `ρq` and the density `ρ` the solve reconstructs the humidity from. Zero for
a scheme without an adaptive-implicit vertical discretization; the adaptive-implicit method
mirrors the solve's coefficients (see `density_weighted_implicit_diffusion.jl`).
"""
@inline implicit_sedimentation_mass_fluxes(i, j, k, grid, advection, wᵗ, wˢ, ρq, ρ) =
    ((zero(grid), zero(grid)), (zero(grid), zero(grid)))

# A condensate's mass fluxes through the faces of cell (i, j, k): the part the tracer tendency
# applies, and the first-order remainder the adaptive implicit solve applied at the solved state.
@inline explicit_condensate_mass_fluxes(i, j, k, grid, condensate, wᵗ, ρ) =
    sedimentation_mass_fluxes(i, j, k, grid, condensate.advection, wᵗ, condensate.velocity, condensate.specific_humidity)

@inline implicit_condensate_mass_fluxes(i, j, k, grid, condensate, wᵗ, ρ) =
    implicit_sedimentation_mass_fluxes(i, j, k, grid, condensate.advection, wᵗ, condensate.velocity, condensate.density, ρ)

#####
##### Sedimentation of condensate content, a column at a time
#####
#
# `sedimentation_content_tendency` serves one cell: it evaluates the content of three cells and
# the mass fluxes of two faces, so a kernel over cells evaluates every content three times and
# every face flux twice. The mass flux through a face is the same for the two cells that share
# it (`sedimentation_face_mass_fluxes`), and so is a cell's content for the three cells that read
# it, so a loop up a column carries the lower face's fluxes and the contents of the two cells
# below the next one and forms each once. The arithmetic of every cell is that of
# `sedimentation_content_tendency`, operation for operation, so the two agree bit for bit.

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the pair `(F(wᵗ + wˢ), F(wᵗ))` of [`sedimentation_mass_fluxes`](@ref) through face `k`
alone: the flux through a face is the same for the two cells that share it.

Implemented in `Breeze.Advection`, which owns the flux operators.
"""
function sedimentation_face_mass_fluxes end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the pair `(F(wᵗ + wˢ), F(wᵗ))` of [`implicit_sedimentation_mass_fluxes`](@ref) through
face `k` alone.
"""
@inline implicit_sedimentation_face_mass_fluxes(i, j, k, grid, advection, wᵗ, wˢ, ρq, ρ) = (zero(grid), zero(grid))

@inline explicit_condensate_face_mass_fluxes(i, j, k, grid, condensate, wᵗ, ρ) =
    sedimentation_face_mass_fluxes(i, j, k, grid, condensate.advection, wᵗ, condensate.velocity, condensate.specific_humidity)

@inline implicit_condensate_face_mass_fluxes(i, j, k, grid, condensate, wᵗ, ρ) =
    implicit_sedimentation_face_mass_fluxes(i, j, k, grid, condensate.advection, wᵗ, condensate.velocity, condensate.density, ρ)

"""
$(TYPEDEF)

Evaluate the sedimentation of condensate content in a kernel over cells, each cell forming the
content of its two neighbors and the mass fluxes of its two faces for itself
([`sedimentation_content_tendency`](@ref)).
"""
struct CellwiseSedimentation end

"""
$(TYPEDEF)

Evaluate the sedimentation of condensate content in a kernel over columns that forms every
content and every face flux once ([`add_sedimentation_content_column!`](@ref)).
`ColumnwiseSedimentation(skip_inactive = true)` evaluates no content where no condensate moves
mass through either face of a cell, where the tendency is identically zero.
"""
struct ColumnwiseSedimentation{S} end

ColumnwiseSedimentation(; skip_inactive = true) = ColumnwiseSedimentation{skip_inactive}()

# The `(F(W), F(wᵗ))` of every condensate through face k, as a tuple over the condensates
@inline face_mass_fluxes(layout, i, j, k, grid, ::Tuple{}, wᵗ, mass_fluxes, ρ) = ()

@inline face_mass_fluxes(layout, i, j, k, grid, condensates::Tuple, wᵗ, mass_fluxes, ρ) =
    (condensate_face_mass_fluxes(layout, i, j, k, grid, first(condensates), wᵗ, mass_fluxes, ρ),
     face_mass_fluxes(layout, i, j, k, grid, Base.tail(condensates), wᵗ, mass_fluxes, ρ)...)

@inline condensate_face_mass_fluxes(layout, i, j, k, grid, condensate, wᵗ, mass_fluxes, ρ) =
    mass_fluxes(i, j, k, grid, condensate, wᵗ, ρ)

# Skipping the fluxes that cannot move content. A condensate with no fall speed at a face is
# transported through it at `wᵗ + 0`, which is `wᵗ` to the bit: its two mass fluxes are the same
# number, they deliver the same content, and the difference of the two content fluxes is zero.
# And a flux formed from a stencil that holds no mass is zero. Either way the condensate adds
# nothing to the content flux through the face, so its mass fluxes are not formed there
# (`moves_content`); what is skipped is identically zero for finite fields.
@inline function condensate_face_mass_fluxes(::ColumnwiseSedimentation{true}, i, j, k, grid, condensate, wᵗ, mass_fluxes, ρ)
    if moves_content(mass_fluxes, i, j, k, grid, condensate, wᵗ, ρ)
        return mass_fluxes(i, j, k, grid, condensate, wᵗ, ρ)
    else
        return (zero(grid), zero(grid))
    end
end

# Whether `mass_fluxes` can give a condensate a pair of fluxes through face k that differ from
# each other. The fallback forms the fluxes.
@inline moves_content(mass_fluxes, i, j, k, grid, condensate, wᵗ, ρ) = true

# The explicit fluxes reconstruct the humidity from the cells `k - B` to `k + B - 1`, with `B` the
# halo the scheme requires.
@inline function moves_content(::typeof(explicit_condensate_face_mass_fluxes), i, j, k, grid, condensate, wᵗ, ρ)
    @inbounds falls = condensate.velocity[i, j, k] != 0
    return falls && stencil_holds_mass(i, j, k, flux_stencil_buffer(condensate.advection), condensate.specific_humidity)
end

@inline flux_stencil_buffer(advection) = required_halo_size_z(advection)
@inline flux_stencil_buffer(::Nothing) = 0

@inline function stencil_holds_mass(i, j, k, buffer, q)
    holds_mass = false
    for m in k-buffer:k+buffer-1
        holds_mass |= @inbounds q[i, j, m] != 0
    end
    return holds_mass
end

# `condensate_content_fluxes` from mass fluxes formed beforehand, summed in the same order
@inline carried_content_fluxes(i, j, k, grid, ::Tuple{}, wᵗ, ::Tuple{}, ::Tuple{}, c⁻, c⁰, c⁺) = (zero(grid), zero(grid))

@inline function carried_content_fluxes(i, j, k, grid, condensates::Tuple, wᵗ, F⁻::Tuple, F⁺::Tuple, c⁻, c⁰, c⁺)
    condensate = first(condensates)
    w = condensate.velocity
    f = condensate.liquid_fraction
    χ = liquid_fraction_content(f, c⁰.χ)
    h⁻ = liquid_fraction_content(f, c⁻.h)
    h⁰ = liquid_fraction_content(f, c⁰.h)
    h⁺ = liquid_fraction_content(f, c⁺.h)
    Φ⁻ = condensate_content_flux(i, j, k,     wᵗ, w, first(F⁻), χ, c⁰.∂φ∂h, h⁰, h⁻, h⁰)
    Φ⁺ = condensate_content_flux(i, j, k + 1, wᵗ, w, first(F⁺), χ, c⁰.∂φ∂h, h⁰, h⁰, h⁺)
    rest⁻, rest⁺ = carried_content_fluxes(i, j, k, grid, Base.tail(condensates), wᵗ,
                                          Base.tail(F⁻), Base.tail(F⁺), c⁻, c⁰, c⁺)
    return Φ⁻ + rest⁻, Φ⁺ + rest⁺
end

# The explicit fluxes of a face reconstruct the humidity from a stencil of cells, and the stencils
# of successive faces overlap in all but one cell. A kernel over columns that indexes the field
# loads every cell of the stencil at every face; in a memory-bound kernel that is most of its
# cost. The loop therefore carries each condensate's stencil in a `ColumnWindow`, which the
# flux functions index like the field, and loads one new level per face. The values are the
# field's, so the fluxes are unchanged.
struct ColumnWindow{N, T}
    values :: NTuple{N, T}
    below :: Int # `values[n]` is the value at level `below + n`
end

Base.@propagate_inbounds Base.getindex(window::ColumnWindow, i, j, k) = window.values[k - window.below]

# The window of `field` that holds levels `first_level` to `first_level + N - 1`, and the one a
# level higher
@inline ColumnWindow(field, i, j, first_level, ::Val{N}) where N =
    ColumnWindow(ntuple(n -> @inbounds(field[i, j, first_level - 1 + n]), Val(N)), first_level - 1)

@inline function raised(window::ColumnWindow{N}, field, i, j) where N
    below = window.below + 1
    @inbounds top = field[i, j, below + N]
    return ColumnWindow((Base.tail(window.values)..., top), below)
end

# A `SedimentingCondensate` in a column loop: the humidity and the reconstruction limiter (or
# `nothing`) as windows around a face.
struct WindowedCondensate{W, Q, L, D, P, A}
    velocity :: W
    specific_humidity :: Q
    limiter :: L
    density :: D
    liquid_fraction :: P
    advection :: A
end

# Twice the stencil buffer of the scheme: the cells `k - B` to `k + B - 1` a flux through face k reads
@inline stencil_width(::AbstractAdvectionScheme{B}) where B = Val(2B)
@inline stencil_width(advection::FluxFormAdvection) = stencil_width(advection.z)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the field that limits the reconstructions of `advection` cell by cell, or `nothing`.
Implemented in `Breeze.Advection` for bounds-preserving WENO.
"""
@inline reconstruction_limiter(advection) = nothing

# What a column loop carries for each condensate at face k, and its update on moving to the next
# face: the condensates themselves unless `mass_fluxes` reconstructs from a stencil.
@inline column_condensates(mass_fluxes, i, j, k, grid, condensates) = condensates
@inline raised_condensates(mass_fluxes, i, j, k, grid, carried, condensates) = condensates

@inline column_condensates(::typeof(explicit_condensate_face_mass_fluxes), i, j, k, grid, ::Tuple{}) = ()
@inline column_condensates(f::typeof(explicit_condensate_face_mass_fluxes), i, j, k, grid, condensates::Tuple) =
    (windowed_condensate(i, j, k, first(condensates), first(condensates).advection),
     column_condensates(f, i, j, k, grid, Base.tail(condensates))...)

@inline raised_condensates(::typeof(explicit_condensate_face_mass_fluxes), i, j, k, grid, ::Tuple{}, ::Tuple{}) = ()
@inline raised_condensates(f::typeof(explicit_condensate_face_mass_fluxes), i, j, k, grid, carried::Tuple, condensates::Tuple) =
    (raised_condensate(i, j, first(carried), first(condensates)),
     raised_condensates(f, i, j, k, grid, Base.tail(carried), Base.tail(condensates))...)

@inline windowed_condensate(i, j, k, condensate, ::Nothing) = condensate
@inline raised_condensate(i, j, carried::SedimentingCondensate, condensate) = condensate

@inline function windowed_condensate(i, j, k, c, advection)
    width = stencil_width(advection)
    q = ColumnWindow(c.specific_humidity, i, j, k - half(width), width)
    θ = limiter_window(reconstruction_limiter(advection), i, j, k)
    return WindowedCondensate(c.velocity, q, θ, c.density, c.liquid_fraction, advection)
end

@inline half(::Val{N}) where N = N ÷ 2
@inline limiter_window(::Nothing, i, j, k) = nothing
@inline limiter_window(θ, i, j, k) = ColumnWindow(θ, i, j, k - 1, Val(2))

@inline function raised_condensate(i, j, carried::WindowedCondensate, c)
    q = raised(carried.specific_humidity, c.specific_humidity, i, j)
    θ = raised_limiter(carried.limiter, reconstruction_limiter(c.advection), i, j)
    return WindowedCondensate(c.velocity, q, θ, c.density, c.liquid_fraction, c.advection)
end

@inline raised_limiter(::Nothing, ::Nothing, i, j) = nothing
@inline raised_limiter(window, θ, i, j) = raised(window, θ, i, j)

@inline explicit_condensate_face_mass_fluxes(i, j, k, grid, condensate::WindowedCondensate, wᵗ, ρ) =
    limited_face_mass_fluxes(i, j, k, grid, condensate.advection, wᵗ, condensate.velocity,
                             condensate.specific_humidity, condensate.limiter)

# A scheme with a limiter takes it as a last argument
@inline limited_face_mass_fluxes(i, j, k, grid, advection, wᵗ, wˢ, q, ::Nothing) =
    sedimentation_face_mass_fluxes(i, j, k, grid, advection, wᵗ, wˢ, q)
@inline limited_face_mass_fluxes(i, j, k, grid, advection, wᵗ, wˢ, q, θ) =
    sedimentation_face_mass_fluxes(i, j, k, grid, advection, wᵗ, wˢ, q, θ)

@inline function moves_content(::typeof(explicit_condensate_face_mass_fluxes), i, j, k, grid, condensate::WindowedCondensate, wᵗ, ρ)
    @inbounds falls = condensate.velocity[i, j, k] != 0
    return falls & any_nonzero(condensate.specific_humidity.values)
end

@inline any_nonzero(::Tuple{}) = false
@inline any_nonzero(values::Tuple) = (first(values) != 0) | any_nonzero(Base.tail(values))

# Whether any condensate moves mass through a face
@inline any_mass_flux(::Tuple{}) = false
@inline any_mass_flux(F::Tuple) = (first(F)[1] != 0) | (first(F)[2] != 0) | any_mass_flux(Base.tail(F))

# The tendency of cell k from the fluxes of its two faces and the contents of the three cells, as
# `sedimentation_content_tendency` forms it
@inline function carried_content_tendency(i, j, k, grid, condensates, wᵗ, ρ, ρᵈ, F⁻, F⁺, ρᶠ⁻, ρᶠ⁺, c⁻, c⁰, c⁺)
    Φ⁻, Φ⁺ = carried_content_fluxes(i, j, k, grid, condensates, wᵗ, F⁻, F⁺, c⁻, c⁰, c⁺)
    @inbounds density_ratio = ρᵈ[i, j, k] / densityᶜᶜᶜ(i, j, k, grid, ρ)
    return -(density_ratio * V⁻¹ᶜᶜᶜ(i, j, k, grid) * (ρᶠ⁺ * Φ⁺ - ρᶠ⁻ * Φ⁻))
end

# G += tendency for the explicit part (`Δt = nothing`), φ += Δt tendency for the implicit one
@inline content_increment(::Nothing, tendency) = tendency
@inline content_increment(Δt, tendency) = Δt * tendency

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return how the kernels of [`add_sedimentation_tendency!`](@ref) and
[`implicit_sedimentation_step!`](@ref) traverse the grid with `timestepper`:
[`CellwiseSedimentation`](@ref) unless the time stepper has a layout of its own.
"""
sedimentation_kernel_layout(timestepper) = CellwiseSedimentation()

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Add to `φ` the sedimentation tendency of the thermodynamic variable in every cell of column
`(i, j)`, times `Δt` (or the tendency itself for `Δt = nothing`): what
[`sedimentation_content_tendency`](@ref) returns cell by cell, with `face_mass_fluxes(i, j, k,
grid, condensate, wᵗ, ρ)` returning a condensate's `(F(W), F(wᵗ))` through face `k`
(`explicit_condensate_face_mass_fluxes` or `implicit_condensate_face_mass_fluxes`). The loop
runs upward and carries the fluxes of the lower face and the contents of the cells below and at
`k`, so each is formed once.
"""
@inline function add_sedimentation_content_column!(φ, Δt, layout::ColumnwiseSedimentation{false}, i, j, grid, condensates, wᵗ,
                                                   mass_fluxes, ρ, formulation, dynamics, constants, microphysics,
                                                   microphysical_fields, specific_prognostic_moisture, temperature)
    Nz = grid.Nz
    args = (grid, formulation, dynamics, constants, microphysics, microphysical_fields,
            specific_prognostic_moisture, temperature)
    ρᵈ = continuity_density(dynamics)

    # At k = 1 and k = Nz the cell's own content replaces the halo, as in the cellwise tendency.
    c⁰ = condensate_content(i, j, 1, args...)
    c⁻ = c⁰
    falling = column_condensates(mass_fluxes, i, j, 1, grid, condensates)
    F⁻ = face_mass_fluxes(layout, i, j, 1, grid, falling, wᵗ, mass_fluxes, ρ)
    ρᶠ⁻ = densityᶜᶜᶠ(i, j, 1, grid, ρ)

    for k in 1:Nz
        c⁺ = k == Nz ? c⁰ : condensate_content(i, j, k + 1, args...)
        falling = raised_condensates(mass_fluxes, i, j, k + 1, grid, falling, condensates)
        F⁺ = face_mass_fluxes(layout, i, j, k + 1, grid, falling, wᵗ, mass_fluxes, ρ)
        ρᶠ⁺ = densityᶜᶜᶠ(i, j, k + 1, grid, ρ)

        tendency = carried_content_tendency(i, j, k, grid, condensates, wᵗ, ρ, ρᵈ, F⁻, F⁺, ρᶠ⁻, ρᶠ⁺, c⁻, c⁰, c⁺)
        @inbounds φ[i, j, k] += content_increment(Δt, tendency)

        c⁻, c⁰ = c⁰, c⁺
        F⁻, ρᶠ⁻ = F⁺, ρᶠ⁺
    end

    return nothing
end

# Skipping the cells through whose faces no condensate moves mass: every content flux there is a
# product with a vanishing mass flux, so the tendency is zero and φ keeps its value. A content
# is then formed when the first cell that reads it needs it, and `known⁻` and `known⁰` record
# whether the carried contents of the cells below and at k have been.
@inline function add_sedimentation_content_column!(φ, Δt, layout::ColumnwiseSedimentation{true}, i, j, grid, condensates, wᵗ,
                                                   mass_fluxes, ρ, formulation, dynamics, constants, microphysics,
                                                   microphysical_fields, specific_prognostic_moisture, temperature)
    Nz = grid.Nz
    args = (grid, formulation, dynamics, constants, microphysics, microphysical_fields,
            specific_prognostic_moisture, temperature)
    ρᵈ = continuity_density(dynamics)

    c⁰ = condensate_content(i, j, 1, args...)
    c⁻ = c⁰
    known⁻ = false
    known⁰ = true
    falling = column_condensates(mass_fluxes, i, j, 1, grid, condensates)
    F⁻ = face_mass_fluxes(layout, i, j, 1, grid, falling, wᵗ, mass_fluxes, ρ)
    ρᶠ⁻ = densityᶜᶜᶠ(i, j, 1, grid, ρ)
    active⁻ = any_mass_flux(F⁻)

    for k in 1:Nz
        falling = raised_condensates(mass_fluxes, i, j, k + 1, grid, falling, condensates)
        F⁺ = face_mass_fluxes(layout, i, j, k + 1, grid, falling, wᵗ, mass_fluxes, ρ)
        ρᶠ⁺ = densityᶜᶜᶠ(i, j, k + 1, grid, ρ)
        active⁺ = any_mass_flux(F⁺)

        if active⁻ | active⁺
            if !known⁰
                c⁰ = condensate_content(i, j, k, args...)
            end
            if k == 1
                c⁻ = c⁰
            elseif !known⁻
                c⁻ = condensate_content(i, j, k - 1, args...)
            end
            c⁺ = k == Nz ? c⁰ : condensate_content(i, j, k + 1, args...)

            tendency = carried_content_tendency(i, j, k, grid, condensates, wᵗ, ρ, ρᵈ, F⁻, F⁺, ρᶠ⁻, ρᶠ⁺, c⁻, c⁰, c⁺)
            @inbounds φ[i, j, k] += content_increment(Δt, tendency)

            c⁻, c⁰ = c⁰, c⁺
            known⁻, known⁰ = true, k < Nz
        else
            c⁻ = c⁰
            known⁻, known⁰ = known⁰, false
        end

        F⁻, ρᶠ⁻, active⁻ = F⁺, ρᶠ⁺, active⁺
    end

    return nothing
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Apply the operator-split microphysics update for the given `microphysics` scheme.

This is called once per time step by the time-stepper (not from `update_state!`) to
apply microphysics processes that operate on the full model state by the full `Δt`,
rather than through the per-stage tendency interface. It runs after the time-stepper's
`update_state!` has refreshed the diagnostic state it reads. Schemes that mutate
prognostic fields here are responsible for restoring a consistent model state (halos,
diagnostics, and tendencies) before returning, by calling `update_state_between_radiation_solves!`.
Defaults to a no-op; specific microphysics schemes extend this function.
"""
microphysics_model_update!(microphysics::Nothing, model) = nothing

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Whether an operator-split microphysics update refreshes halos, diagnostics, and all
tendencies before returning for a finite positive time step. Such schemes must not
read the incoming tendencies. The time stepper may omit the preceding tendency pass
only when no tendency callbacks would be lost. Defaults to `false`.
"""
refreshes_state_after_update(microphysics) = false

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Validate that `microphysics` is compatible with the model's `thermodynamic_constants`.

Defaults to a no-op. Schemes that require a particular thermodynamic formulation (for
example a specific saturation vapor pressure formula) extend this method to throw a clear
`ArgumentError` at model construction, rather than failing later inside a kernel — where the
failure surfaces as an opaque dynamic `getproperty` / GPU compilation error.
"""
validate_microphysics(microphysics, thermodynamic_constants) = nothing

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Validate that `microphysics` supports the model's thermodynamic `formulation` (a `Symbol` or a
formulation) on `dynamics`, at model construction. Defaults to a no-op.
"""
validate_microphysics_formulation(microphysics, formulation, dynamics) = nothing

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Validate that `microphysics` can run on architecture `arch`; a no-op by default. Extensions throw
an `ArgumentError` at model construction for schemes that need settings an architecture requires
(for example a static sedimentation substep bound under Reactant).
"""
validate_microphysics_architecture(microphysics, arch) = nothing

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Adjust the thermodynamic `state` according to the `scheme`.
For example, if `scheme isa SaturationAdjustment`, then this function
will adjust and return a new thermodynamic state given the specifications
of the saturation adjustment `scheme`.

If a scheme is non-adjusting, we just return `state`.
"""
@inline adjust_thermodynamic_state(state, scheme::Nothing, thermo) = state

#####
##### Precipitation rate diagnostic
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return a `KernelFunctionOperation` representing the precipitation rate for the given `phase`.

The precipitation rate is the rate at which moisture is removed from the atmosphere
by precipitation processes.

Arguments:
- `model`: An `AtmosphereModel` with a microphysics scheme
- `phase`: Either `:liquid` (rain) or `:ice` (snow). Default is `:liquid`.

Returns a `Field` or `KernelFunctionOperation` that can be computed and visualized.
Specific microphysics schemes must extend this function.
"""
precipitation_rate(model, phase::Symbol=:liquid) = precipitation_rate(model, model.microphysics, Val(phase))

# Default: no precipitation for Nothing microphysics
# We implmement this as a fallback for convenience
# TODO: support reductions over ZeroField or the like, so we can swap
# non-precipitating microphysics schemes with precipitating ones
precipitation_rate(model, microphysics, phase) = CenterField(model.grid)

#####
##### Bottom precipitation flux diagnostic
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return a 2D `Field` representing the flux of precipitating moisture at the bottom boundary,
in kg/m²/s (positive = downward flux out of domain).

The default sums the bottom-face advective flux of every sedimenting condensate of the
model (see [`materialize_sedimentation`](@ref)), each evaluated with the same
advection scheme that transports that tracer, so the diagnostic matches the boundary flux the
tendency operator applies. For a scheme whose cloud condensate also sediments (the
non-equilibrium 1M and 2M schemes, and P3) this includes cloud droplet and cloud ice fallout,
not only rain and snow. For adaptive implicit vertical advection, this is the split-operator
flux evaluated at the current state rather than a time-integrated mass-loss diagnostic.
Schemes that move precipitation by internal means (such as `DCMIP2016KM`) extend
`bottom_precipitation_flux(model, microphysics)` instead.

Building the returned `Field` assembles a kernel operation, so construct it once and
`compute!` it repeatedly rather than calling this inside a callback.

Arguments:
- `model`: An [`AtmosphereModel`](@ref) with a microphysics scheme

The generic methods are implemented in `Breeze.Advection`, which owns the flux kernel and is
loaded after this module.
"""
bottom_precipitation_flux(model) = bottom_precipitation_flux(model, model.microphysics)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return only the liquid or the frozen part of the bottom precipitation flux, with the same phase
names as [`precipitation_rate`](@ref). The frozen part is the ice fraction of every sedimenting
condensate (see [`condensate_liquid_fraction`](@ref)), and the liquid part is the rest of the flux.

Arguments:
- `model`: An [`AtmosphereModel`](@ref) with a microphysics scheme
- `phase`: Either `:liquid` or `:ice`
"""
bottom_precipitation_flux(model, phase::Symbol) = bottom_precipitation_flux(model, model.microphysics, Val(phase))

bottom_precipitation_flux(model, microphysics, ::Val{:liquid}) =
    Field(bottom_precipitation_flux(model, microphysics) - bottom_precipitation_flux(model, microphysics, Val(:ice)))

#####
##### Precipitation flux profile diagnostic
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return a `KernelFunctionOperation` at `(Center, Center, Face)` for the downward mass flux of
sedimenting condensate through every ``z``-face, in kg m⁻² s⁻¹ (positive downward).
Multiply by `3600` to obtain a precipitation rate in mm h⁻¹ of liquid water equivalent.

The flux is the sedimentation part of each condensate's advective mass flux,
``-ρ (F(wᵗ + wˢ) - F(wᵗ)) / A_z``, formed with the same advection scheme and face
reconstruction that transports the condensate ([`sedimentation_mass_fluxes`](@ref) plus the
adaptive-implicit remainder [`implicit_sedimentation_mass_fluxes`](@ref)), so it matches the
sedimentation the model applies. Here ``F(w)`` is the volume-weighted face flux of the
condensate's specific humidity at velocity ``w``, ``wᵗ`` the transport velocity and ``wˢ``
the condensate's (negative) sedimentation velocity. At the bottom face, where an impenetrable
boundary makes ``wᵗ = 0``, it reduces to [`bottom_precipitation_flux`](@ref).

The keyword argument `condensates` selects which sedimenting condensates contribute, by
prognostic name (see `keys(model.sedimentation)`); by default all of them do, which for a
scheme with sedimenting cloud condensate includes cloud droplet fallout. Use, for example,
`condensates = (:ρqʳ,)` for the rain flux alone. Sedimentation velocities are those diagnosed
during the most recent `update_state!`.

# Example

```jldoctest
using Breeze
grid = RectilinearGrid(size=(4, 4, 8), extent=(1e3, 1e3, 1e3))
model = AtmosphereModel(grid; microphysics=P3Microphysics())
set!(model, θ=290, qᵛ=0.01, qᶜˡ=1e-3)
P = precipitation_flux(model, condensates=(:ρqʳ,))

# output
KernelFunctionOperation at (Center, Center, Face)
├── grid: 4×4×8 RectilinearGrid{Float64, Periodic, Periodic, Bounded} on CPU with 3×3×3 halo
├── kernel_function: precipitation_flux_kernel (generic function with 1 method)
└── arguments: ("Tuple", "Field", "Field")
```
"""
function precipitation_flux(model; condensates = keys(model.sedimentation))
    sedimenting = values(model.sedimentation[condensates])
    return KernelFunctionOperation{Center, Center, Face}(precipitation_flux_kernel, model.grid,
                                                         sedimenting,
                                                         total_density(model.dynamics),
                                                         transport_velocities(model).w)
end

# The flux through face k is formed from the fluxes of the cell below it, except at the top
# face (k = Nz + 1), which is the upper face of cell Nz; this keeps every evaluation inside the
# cells whose face reconstructions the tracer tendency uses.
@inline function precipitation_flux_kernel(i, j, k, grid, condensates, ρ, wᵗ)
    Nz = size(grid, 3)
    kᶜ = min(k, Nz)
    top = k > Nz
    F = sedimentation_face_flux(i, j, kᶜ, top, grid, condensates, wᵗ, ρ)
    ρᶠ = ℑzᵃᵃᶠ(i, j, k, grid, ρ)
    return -ρᶠ * F / Azᶜᶜᶠ(i, j, k, grid)
end

@inline sedimentation_face_flux(i, j, k, top, grid, ::Tuple{}, wᵗ, ρ) = zero(grid)

@inline function sedimentation_face_flux(i, j, k, top, grid, condensates, wᵗ, ρ)
    condensate = first(condensates)
    Fᵉ⁻, Fᵉ⁺ = explicit_condensate_mass_fluxes(i, j, k, grid, condensate, wᵗ, ρ)
    Fⁱ⁻, Fⁱ⁺ = implicit_condensate_mass_fluxes(i, j, k, grid, condensate, wᵗ, ρ)
    # Each pair is (flux at wᵗ + wˢ, flux at wᵗ); their difference is the sedimentation part.
    F⁻ = (Fᵉ⁻[1] - Fᵉ⁻[2]) + (Fⁱ⁻[1] - Fⁱ⁻[2])
    F⁺ = (Fᵉ⁺[1] - Fᵉ⁺[2]) + (Fⁱ⁺[1] - Fⁱ⁺[2])
    F = ifelse(top, F⁺, F⁻)
    return F + sedimentation_face_flux(i, j, k, top, grid, Base.tail(condensates), wᵗ, ρ)
end

#####
##### Microphysical process rate diagnostic
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return a `KernelFunctionOperation` at `(Center, Center, Center)` that evaluates the
microphysical process rate called `name` of `model.microphysics` (for example
`:autoconversion`, `:accretion`, `:condensation`, or `:rain_evaporation`).

Rates are *specific*: per unit mass of moist air, in kg kg⁻¹ s⁻¹ for mass transfers and
kg⁻¹ s⁻¹ for number transfers. Multiply by the density (for example
[`total_density`](@ref)`(model.dynamics)`) for a rate per unit volume, whose vertical
`Integral` is a column-integrated rate in kg m⁻² s⁻¹.

Each scheme documents which rates it provides and their sign conventions. Schemes that
compute their rates jointly with sink limiters evaluate the limited rates, that is, exactly
the rates that drive the model tendencies, at the current model state. The operation
is lazy: wrap it in `Field` to compute and store it, slice it with `Field(op; indices)`, or
reduce it with `Integral` and `Average`.

Supported schemes: `PredictedParticlePropertiesMicrophysics`, for which every rate field
of `P3ProcessRates` is available.

# Example

```jldoctest
using Breeze
grid = RectilinearGrid(size=(4, 4, 8), extent=(1e3, 1e3, 1e3))
model = AtmosphereModel(grid; microphysics=P3Microphysics())
set!(model, θ=290, qᵛ=0.01, qᶜˡ=1e-3)
autoconversion = MicrophysicalProcessRate(model, :autoconversion)

# output
KernelFunctionOperation at (Center, Center, Center)
├── grid: 4×4×8 RectilinearGrid{Float64, Periodic, Periodic, Bounded} on CPU with 3×3×3 halo
├── kernel_function: P3ProcessRateKernelFunction(:autoconversion,)
└── arguments: ()
```
"""
MicrophysicalProcessRate(model, name::Symbol) =
    MicrophysicalProcessRate(model, model.microphysics, Val(name))

MicrophysicalProcessRate(model, microphysics, ::Val{name}) where name =
    throw(ArgumentError(string("MicrophysicalProcessRate is not implemented for :", name,
                               " and microphysics of type ", summary(microphysics), ".")))

#####
##### Cloud effective radius interface
#####

"""
$(TYPEDEF)
$(TYPEDFIELDS)

Represents cloud particles with a constant effective radius in meters.
"""
struct ConstantRadiusParticles{FT}
    "Effective radius [m]"
    radius :: FT
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the effective radius of cloud liquid droplets in meters.

This function dispatches on the `effective_radius_model` argument. The default
implementation for `ConstantRadiusParticles` returns a constant value.

Microphysics schemes can extend this function to provide diagnosed effective radii
based on cloud properties.
"""
@inline cloud_liquid_effective_radius(i, j, k, grid, effective_radius_model::ConstantRadiusParticles, args...) =
    effective_radius_model.radius

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the effective radius of cloud ice particles in meters.

This function dispatches on the `effective_radius_model` argument. The default
implementation for [`ConstantRadiusParticles`](@ref) returns a constant value.

Microphysics schemes can extend this function to provide diagnosed effective radii
based on cloud properties.
"""
@inline cloud_ice_effective_radius(i, j, k, grid, effective_radius_model::ConstantRadiusParticles, args...) =
    effective_radius_model.radius
