using Breeze.AtmosphereModels: thermodynamic_density_name, dynamics_prognostic_fields, SplitScalarTendencies,
                               moisture_prognostic_name, microphysical_velocities, nonadvective_scalar_tendency,
                               div_ρUc, advective_tendency_storage, launch_split_scalar_tendency!,
                               scalar_advective_tendency, specific_scalar_fields, explicit_vertical_velocityᶜᶜᶠ,
                               StageRecombination, build_closure_stage_storage
using Breeze.CompressibleEquations: compute_linearized_thermodynamic_flux_divergence!,
                                    StageEntryForceRemainder, stage_entry_force_remainder,
                                    step_start_force_state, store_step_start_force_state!,
                                    compute_pressure_remainder!,
                                    CompressibleEquations, ForwardBackwardSubsteps, SymmetricSubsteps,
                                    with_residual
using Breeze.RoundingTreatments: rounding_error

using Oceananigans: prognostic_fields, CenterField, XFaceField, YFaceField, ZFaceField, architecture
using Oceananigans.Architectures: ReactantState, child_architecture
using Oceananigans.Grids: topology, Periodic, Flat
using Oceananigans.MultiRegion: MultiRegionGrids
using Oceananigans.Operators: Axᶠᶜᶜ, Ayᶜᶠᶜ, ℑxᶠᵃᵃ, ℑyᵃᶠᵃ, δxᶜᵃᵃ, δyᵃᶜᵃ
using Oceananigans.Utils: launch!, KernelParameters, sum_of_velocities, AdaptiveVerticallyImplicitDiscretization
using Adapt: Adapt, adapt
using KernelAbstractions: @kernel, @index

"""
$(TYPEDEF)

Multirate infinitesimal step (MIS) outer time stepper
([Wensch et al. (2009)](@cite WenschKnothGalant2009); [Knoth and Wensch (2014)](@cite KnothWensch2014))
for fully compressible dynamics, driving the same linearized acoustic substep loop as
[`AcousticRungeKutta3`](@ref). Stage ``i`` of an ``s``-stage method starts the acoustic
integration from ``Uⁿ + Σⱼ αᵢⱼ ΔYⱼ`` (``ΔYⱼ = Yⱼ - Uⁿ``) and integrates over ``dᵢ Δt`` with the
frozen slow forcing ``(1/dᵢ)[Σⱼ γᵢⱼ ΔYⱼ / Δt + Σⱼ βᵢⱼ Sⱼ]``, where ``Sⱼ`` is the slow tendency
evaluated at ``Yⱼ₋₁``. The fast tendency is linearized once per step, about ``Uⁿ``.

The slow tendency excludes everything the acoustic loop integrates: momentum tendencies never
contain the pressure gradient or buoyancy; the continuity tendency ``-∇·(ρu)`` is entirely fast;
and the thermodynamic slow tendency is the full tendency minus ``-∇·(θ (ρu))`` in the loop's
discretization (see `compute_linearized_thermodynamic_flux_divergence!`). With
the `:WickerSkamarock3` coefficients the scheme reduces to `AcousticRungeKutta3`.
"""
struct MultirateInfinitesimalStep{TB, SL, U0, TG, TI, AS, R, UN, AC, FC, ST, SS, TA, RS, MF, SW, MS, CS} <: AcousticTimeStepper
    relinearize_stages :: Bool # re-linearize the fast operator at every stage entry, as `AcousticRungeKutta3` does; first-order with a non-diagonal `β`
    fold_stage_increments :: Bool # whether the acoustic prognostics form their increments in the assembly of the next stage (see `stage_increment_source`)
    tableau :: TB # the `MultirateInfinitesimalStepTableau`
    slow_stage_weights :: SW # weights of the preceding state in slow stages, or `nothing` for recombined tendencies
    storage :: SL # the storage layout: `TwoRegisterStorage` or `AccumulatorStorage` (see `stage_storage`)
    U⁰ :: U0 # `Uⁿ` with `TwoRegisterStorage`; with `AccumulatorStorage`, ΔY₁ during stage 2 and the offset Σⱼ α₃ⱼ ΔYⱼ during stage 3 (see `stage_start_state`)
    Gⁿ :: TG # tendency storage; holds the combined slow forcing during each acoustic loop
    implicit_solver :: TI
    substepper :: AS
    rounding :: R # round-off treatment of the state updates that reach Uⁿ⁺¹: `RoundToNearest` or `StochasticRounding`
    Uⁿ :: UN # the outer-step-start state
    accumulators :: AC # with `AccumulatorStorage`, the parts known so far of the forcing and offset of each stage k ≥ 3 (see `stage_accumulators`); empty otherwise
    fast_tendency :: FC # scratch for the fast parts of the tendencies (see `fast_tendency_scratch`); `nothing` for a diagonal `β`
    scalar_tendencies :: ST # `PostLoopScalarTendencies` (default) or `PreLoopScalarTendencies`; with a diagonal `β` it also keeps the moisture tendencies for the next loop (see `previous_scalar_tendency`)
    step_start :: SS # the outer-step-start pressure and total moisture density the slow remainder of the stage-entry force is measured from; `nothing` where it is not recombined (see `step_start_storage`)
    transport_density_accumulators :: TA # with `AccumulatorStorage`, stages 2 to s: the parts known so far of the transport density tendency's stage combination; stage 2's shares storage with `U⁰.ρᵈ`. Empty otherwise
    residual :: RS # what the rounded stage states of the acoustic prognostics lack of the exact ones (see `stage_residual_storage`); `nothing` when no stage recombines increments
    transport_mass_fluxes :: MF # the correction of the scalars' recombined mass fluxes (see `ScalarMassFluxCorrection`); `nothing` when no stage corrects them
    stage :: Base.RefValue{MS} # the MultirateStage whose tendencies are being built or applied
    closure_storage :: CS # what a turbulence closure keeps from stage to stage for its energy budget (see `StageRecombination`); `nothing` otherwise
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Construct a [`MultirateInfinitesimalStep`](@ref) time stepper. `coefficients` is a `Symbol`
naming a set in [`multirate_infinitesimal_step_tableau`](@ref) (default `:ConvexLinearMIS6`) or a
[`MultirateInfinitesimalStepTableau`](@ref).

Select it with `AtmosphereModel(grid; dynamics, timestepper = :MultirateInfinitesimalStep,
timestepper_kwargs = (; coefficients = :ConvexLinearMIS6))`.

The default, `:ConvexLinearMIS6`, has six stages and is second-order accurate with the fast and
slow parts coupled. Its `β` is diagonal and each stage starts from and is forced with the
increment of the preceding stage alone, so it needs two registers besides the prognostic fields
(see `TwoRegisterStorage`), and its stage states are convex combinations of the outer-step-start
state and one forward-Euler step from the preceding stage. That makes the moisture and tracer
stages convex combinations of forward-Euler steps for an advective Courant number up to
``C = 1.77`` times the forward-Euler bound of the advection operator. The bound is on the time
stepping alone. Positive moisture also needs an advection operator that is positive under forward
Euler, which the clamp of bounded WENO reconstructions does not provide by itself; a flux limiter
would (Oceananigans.jl#6475). Its stages cover at most 0.37 of the step, and it is stable at about
twice the time step of `:SSPMIS43` and `:WickerSkamarock3` in moist convection.

Of the other sets, `:SSPMIS43` (four stages, ``C = 1.79``) recombines the slow tendencies of
earlier stages and needs more storage; `:TVDMISB` has ``C = 0.75``, and `:MIS4a` (third
order) and `:WickerSkamarock3` have ``C = 0``: no such bound at any Courant number.

The stages of every set but `:WickerSkamarock3` start from and are forced with the increments of
earlier stages, so their acoustic substeps are symmetric in the horizontal momentum and the
pressure (see `SymmetricSubsteps`).

By default (`post_loop_scalar_tendencies = true`) the moisture and tracer tendencies are built
after each stage's own acoustic loop, with that loop's time-averaged transport velocity, so a
uniform mass fraction stays uniform to round-off with every coefficient set whose `β` is diagonal
or has no zero on its diagonal (see `PostLoopScalarTendencies` and `ScalarMassFluxCorrection`).
The loop's pressure takes the moisture tendencies the stage before built in place of the stage's
own, which are not built yet (see `PredictedStageForcing`). `post_loop_scalar_tendencies = false`
builds the scalar tendencies between stages, with the preceding loop's transport velocity, which
does not keep a uniform mass fraction uniform, and needs less storage. In this mode the first
tendency build, including its `TendencyCallsite` callbacks, runs at the start of the step once
its `Δt` is known. Both modes are described in the
[Compressible dynamics](@ref Compressible-section) section of the documentation.

With `AnelasticDynamics` on a single-column grid (`topology = (Flat, Flat, Bounded)`) there is no
fast tendency: no substepper is built and every stage is the slow method's stage alone, with the
start states, forcing weights, stage intervals and vertically implicit solves of the method with
acoustic substepping (see `single_column_multirate_infinitesimal_step.jl`).

`moisture_forcing_names` names the moisture and condensate densities, whose tendencies the loop's
pressure ramps with; `AtmosphereModel` provides them. With `nothing`, the time stepper cannot tell
them from the other scalars, and keeps a field for every prognostic that the loop does not advance
by continuity or momentum. The step is the same either way.

`microphysical_names` names the microphysical prognostics. Post-loop, with a coefficient set whose
`β` is not diagonal, their advective tendencies each take a field of their own, as the moisture and
condensate densities' do, because the microphysical sink budgets read them when the microphysical
sources are added (`AtmosphereModels.separate_stage_tendencies`).

`Gⁿ` and `U⁰` are the tendency storage and the storage the first start states are formed from,
allocated by default. Passing them shares the storage of another time stepper, as the
adiabatic-balance twin does (see `adiabatic_balance_twin`). What else is stored follows the
structure of the coefficients (see `stage_storage`). With either layout the increment of a stage is
that of the state `update_state!` leaves after it, so the increments of the moisture and
microphysical fields include its negative-moisture correction.

`relinearize_stages = true` re-linearizes the fast operator at every stage entry, as
`AcousticRungeKutta3` does, instead of once per step; with a non-diagonal `β` the step is then
first-order accurate (the constructor warns).

`rounding` sets the round-off treatment, [`RoundToNearest`](@ref) (default) or
[`StochasticRounding`](@ref Breeze.RoundingTreatments.StochasticRounding), of the state updates
that reach ``Uⁿ⁺¹``: the last stage's recovery of the acoustic prognostics, and the updates of
the moisture, microphysical and tracer fields in every stage whose increment a later stage reuses.
The rounding errors of the intermediate sums of the acoustic prognostics are kept and added back
(see `stage_residual_storage` and the [Round-off](@ref round-off-section) section of the
documentation).
"""
function MultirateInfinitesimalStep(grid, prognostic_fields;
                                    dynamics,
                                    coefficients = :ConvexLinearMIS6,
                                    implicit_solver = nothing,
                                    cache_advecting_state = false,
                                    relinearize_stages = false,
                                    post_loop_scalar_tendencies = true,
                                    moisture_forcing_names = nothing,
                                    microphysical_names = (),
                                    Gⁿ = map(similar, prognostic_fields),
                                    U⁰ = map(similar, prognostic_fields),
                                    rounding = RoundToNearest())

    FT = eltype(grid)
    rounding = materialize_rounding(rounding, grid.architecture)
    tableau = multirate_infinitesimal_step_tableau(coefficients, FT)
    s = number_of_stages(tableau)
    s ≥ 3 || throw(ArgumentError("MultirateInfinitesimalStep needs at least three stages; got $s."))

    substepper = multirate_substepper(grid, dynamics, prognostic_fields; cache_advecting_state)
    post_loop_scalar_tendencies = multirate_post_loop_scalar_tendencies(substepper, post_loop_scalar_tendencies)

    weights = slow_stage_weights(tableau)
    storage = stage_storage_from_weights(weights)
    validate_stage_storage(storage, grid, coefficients)
    # Match the clock's time precision, which may differ from the grid's field precision.
    arch = grid.architecture
    stage = multirate_stage(tableau, weights, 1, OceananigansTimeSteppers.Clock(grid).last_Δt)
    fold = fold_stage_increments[]
    folded_names = fold ? (keys(dynamics_prognostic_fields(dynamics))..., :ρu, :ρv, :ρw) : ()
    Uⁿ = outer_step_state_storage(storage, prognostic_fields, U⁰)
    accumulators = stage_accumulators(storage, prognostic_fields, U⁰, folded_names, s)
    scalar_tendencies = multirate_scalar_tendency_timing(storage, post_loop_scalar_tendencies, grid, prognostic_fields,
                                                         dynamics, moisture_forcing_names)
    fast_tendency = fast_tendency_storage(storage, scalar_tendencies, grid, prognostic_fields, dynamics, substepper,
                                          budgeted_tendency_names(moisture_forcing_names, microphysical_names))

    step_start = step_start_storage(grid, substepper, tableau, relinearize_stages)

    if relinearize_stages && !is_diagonal(tableau.β)
        @warn "relinearize_stages = true with a non-diagonal tableau is first-order accurate in time: " *
              "the slow tendencies of earlier stages were split against a different fast operator."
    end

    residual = recombines_stage_increments(tableau) ? stage_residual_storage(grid, dynamics, substepper) : nothing
    transport_mass_fluxes = transport_mass_flux_storage(scalar_tendencies, grid, tableau)

    return MultirateInfinitesimalStep(relinearize_stages, fold, tableau, weights, storage, U⁰, Gⁿ, implicit_solver, substepper,
                                      rounding, Uⁿ, accumulators, fast_tendency, scalar_tendencies, step_start,
                                      transport_density_accumulator_storage(substepper, storage, grid, U⁰, fold, s), residual, transport_mass_fluxes,
                                      Ref(stage_ref_value(arch, storage, rounding, substepper, stage)), nothing)
end

# The substepper of the fast tendency (see `single_column_multirate_infinitesimal_step.jl` for
# the dynamics that have none).
multirate_substepper(grid, dynamics, prognostic_fields; kw...) =
    build_acoustic_substepper(grid, dynamics, prognostic_fields; kw...)

multirate_post_loop_scalar_tendencies(substepper, post_loop_scalar_tendencies) = post_loop_scalar_tendencies

# The stage stored in the `stage` ref. Its times have the type of the clock's `last_Δt`, a device
# number on ReactantState, so a traced outer `Δt` can update the ref inside `@trace`; ReactantState
# also stores the index and blend weight of a rolled stage loop as device numbers.
stage_ref_value(arch, storage, rounding, substepper, stage) = stage

#####
##### Storage layouts
#####
##### What a stage needs of the stages before it is its start state Uⁿ + Σⱼ αᵢⱼ ΔYⱼ and its forcing
##### (1/dᵢ) Σⱼ (βᵢⱼ Sⱼ + γᵢⱼ ΔYⱼ / Δt). How much has to be stored for that depends on the structure of the
##### coefficients:
#####
#####   - With a diagonal `β` no slow tendency of an earlier stage is needed, only increments. If `α` and
#####     `γ` are also confined to the first subdiagonal, the only increment needed is that of the stage
#####     before, ΔYᵢ₋₁ = Yᵢ₋₁ - Uⁿ, and the prognostic fields hold Yᵢ₋₁ until the stage updates them.
#####     So nothing is stored besides Uⁿ and the tendencies (`TwoRegisterStorage`).
#####   - Otherwise the forcing and the offset of every later stage are accumulated as the stages
#####     complete (`AccumulatorStorage`).
#####

abstract type AbstractStageStorage end

struct TwoRegisterStorage <: AbstractStageStorage end
struct AccumulatorStorage <: AbstractStageStorage end

# A coefficient that is zero but for the round-off of whatever produced the set.
negligible(a, A) = abs(a) ≤ 8 * eps(eltype(A)) * maximum(abs, A; init = zero(eltype(A)))

# Whether only the diagonal of `β` is nonzero: every stage then applies its own slow tendency alone.
is_diagonal(β) = all(i == j || negligible(β[i, j], β) for i in axes(β, 1), j in axes(β, 2))

# Whether only the first subdiagonal of `A` is nonzero: every stage then uses the increment of the
# stage before it alone.
is_first_subdiagonal(A) = all(j == i - 1 || negligible(A[i, j], A) for i in axes(A, 1), j in axes(A, 2))

# For a slow variable, ψᵢ = αᵢ,ᵢ₋₁ + γᵢ,ᵢ₋₁ weights the preceding state after stage 1:
# Yᵢ = (1 - ψᵢ) Uⁿ + ψᵢ Yᵢ₋₁ + βᵢᵢ Δt S(Yᵢ₋₁). This holds even when tests force
# accumulator storage. Stage 1 uses the current state because Uⁿ may still hold the previous step.
function slow_stage_weights(tableau)
    (; α, β, γ) = tableau
    is_diagonal(β) && is_first_subdiagonal(α) && is_first_subdiagonal(γ) || return nothing
    weights = ones(eltype(β), number_of_stages(tableau))
    for i in 2:length(weights)
        weights[i] = α[i, i-1] + γ[i, i-1]
    end
    return weights
end

# The test switch forces the same coefficients through the general accumulator layout.
const structured_stage_storage = Ref(true)
stage_storage(tableau) = stage_storage_from_weights(slow_stage_weights(tableau))

function stage_storage_from_weights(weights)
    structured_stage_storage[] && !isnothing(weights) && return TwoRegisterStorage()
    return AccumulatorStorage()
end

# On a `MultiRegionGrid` only the two-register layout is launched region by region. The accumulators
# of the other coefficient sets, and the mass fluxes of their scalar correction at the faces between
# regions, are not.
validate_stage_storage(storage, grid, coefficients) = nothing

validate_stage_storage(::AccumulatorStorage, ::MultiRegionGrids, coefficients) =
    throw(ArgumentError("MultirateInfinitesimalStep on a MultiRegionGrid needs a coefficient set with a diagonal β " *
                        "whose stages use the increment of the stage before alone, such as :ConvexLinearMIS6; " *
                        "got $coefficients."))

# The step-start state Uⁿ. With `TwoRegisterStorage` nothing else is stored, so it takes the storage
# of `U⁰`, which another time stepper may share.
outer_step_state_storage(::TwoRegisterStorage, prognostic_fields, U⁰) = U⁰
outer_step_state_storage(storage, prognostic_fields, U⁰) = map(similar, prognostic_fields)

stage_accumulators(::TwoRegisterStorage, prognostic_fields, U⁰, folded_names, s) = ()

# The accumulators of stages 3 to s. Stage 3's offset is `U⁰`. A field that forms its increments
# in the assembly (`folded_names`) reads stage 3's forcing for the last time in the kernel that
# first writes stage 4's offset, so the two share storage. The thermodynamic density also forms its
# increments in the assembly, but it is not told apart from the scalars here, where only the
# dynamics is known, so its stage-4 offset has storage of its own.
function stage_accumulators(::AccumulatorStorage, prognostic_fields, U⁰, folded_names, s)
    names = keys(prognostic_fields)
    forcing = ntuple(_ -> map(similar, prognostic_fields), s - 2)

    return ntuple(s - 2) do m
        offset = if m == 1
            U⁰
        elseif m == 2
            NamedTuple{names}(map(name -> name ∈ folded_names ? forcing[1][name] : similar(prognostic_fields[name]), names))
        else
            map(similar, prognostic_fields)
        end
        (; forcing = forcing[m], offset)
    end
end

# The accumulators of the transport density tendency of stages 2 to s. Stage 2's is written when
# stage 1 is assembled and read when stage 2 is, just before the dry density's assembly keeps ΔY₁
# in `U⁰`, which nothing uses until then when the dry density forms its increments in the
# assembly. So the two share storage.
transport_density_accumulator_storage(substepper, storage, grid, U⁰, fold, s) =
    transport_density_accumulator_storage(storage, grid, U⁰, fold, s)

function transport_density_accumulator_storage(::AccumulatorStorage, grid, U⁰, fold, s)
    second = fold ? U⁰.ρᵈ : CenterField(grid)
    return (second, ntuple(_ -> CenterField(grid), s - 2)...)
end

# With two registers the combination is formed from the increment of the dry density where the
# stage is assembled.
transport_density_accumulator_storage(::TwoRegisterStorage, grid, U⁰, fold, s) = ()

# The correction of the scalars' recombined mass fluxes (see "Mass consistency of the recombined
# scalar fluxes" below).
struct ScalarMassFluxCorrection{M, F}
    weights :: M      # Ξ = β⁻¹ diag(d) - I, the weight of each stage's mass flux in each stage's correction
    mass_fluxes :: F  # stages 3 to s: the part known so far of the correction's mass flux Rᵢ = Σⱼ Ξᵢⱼ Fⱼ; the first holds F₁ through stage 2
end

# `nothing` with pre-loop scalar tendencies, whose mass fluxes are those of the preceding loops
# whatever the tableau, and with a diagonal `β`, whose stages each apply their own flux alone.
# Otherwise one face-located triple per stage after the second (see `combine_scalar_mass_fluxes!`).
transport_mass_flux_storage(::PreLoopScalarTendencies, grid, tableau) = nothing

function transport_mass_flux_storage(::PostLoopScalarTendencies, grid, tableau)
    is_diagonal(tableau.β) && return nothing
    s = number_of_stages(tableau)
    mass_fluxes = ntuple(_ -> (u = XFaceField(grid), v = YFaceField(grid), w = ZFaceField(grid)), s - 2)
    return ScalarMassFluxCorrection(mass_flux_correction_weights(tableau), mass_fluxes)
end

# Ξ = β⁻¹ diag(d) - I by forward substitution. Its rows sum to zero, since Σⱼ βᵢⱼ = dᵢ.
function mass_flux_correction_weights(tableau)
    (; β, d) = tableau
    s = length(d)
    any(i -> iszero(β[i, i]), 1:s) &&
        throw(ArgumentError("post_loop_scalar_tendencies = true needs a coefficient set whose β is diagonal " *
                            "or has no zero on its diagonal."))
    Ξ = zeros(eltype(d), s, s)
    for k in 1:s, i in k:s
        Ξ[i, k] = ((i == k) * d[k] - sum(β[i, j] * Ξ[j, k] for j in k:i-1; init = zero(eltype(d)))) / β[i, i]
    end
    for i in 1:s
        Ξ[i, i] -= 1
    end
    return Ξ
end

# One field per acoustic prognostic for the rounding errors of its stage states (see
# `start_state_residual` in the acoustic substepper), with default boundary conditions: the
# errors have no boundary values of their own. The thermodynamic density is a cell-centered field.
#
# The errors are written by the kernel that recovers the state from the loop's perturbations,
# point by point after it has read them, and are read when the next stage is assembled, before the
# next loop rewrites the perturbations. So they are kept in the perturbation fields themselves,
# where that kernel covers every point the assembly reads and reads no perturbation off its own
# point (`residuals_share_perturbation_storage`).
function stage_residual_storage(grid, dynamics, substepper)
    shared = residuals_share_perturbation_storage(grid, dynamics)
    storage(perturbation, field) = shared && eltype(perturbation) === eltype(grid) ? perturbation : field(grid)
    momentum = substepper.momentum_perturbation

    return (ρ = storage(substepper.density_perturbation, CenterField),
            ρᵡ = storage(substepper.density_potential_temperature_perturbation, CenterField),
            ρu = storage(momentum.u, XFaceField),
            ρv = storage(momentum.v, YFaceField),
            ρw = storage(momentum.w, ZFaceField))
end

# The recovery covers the cells of the grid. In a bounded horizontal direction the assembly also
# reads the face on the far boundary, where the momentum perturbation of an open boundary is not
# a rounding error; and over terrain the recovery of the vertical momentum reads the horizontal
# momentum perturbations of neighboring points, and the assembly reads the halos. The top face of
# the vertical momentum perturbation is held at zero, as a residual never written is.
residuals_share_perturbation_storage(grid, dynamics) =
    all(T -> T === Periodic || T === Flat, topology(grid)[1:2])

residuals_share_perturbation_storage(grid, ::TerrainCompressibleDynamics) = false

# Without an acoustic loop nothing writes the rounding error of a stage's recovered state, which
# the next stage's increment reads: every start state is rounded as the scalars' are instead.
stage_residual_storage(grid, dynamics, ::Nothing) = nothing

# The residual field of prognostic `name`, or `nothing` for a field that carries none: the moisture,
# microphysical and tracer fields, and every field of a tableau that recombines no increments.
@inline stage_residual(::Nothing, model, name) = nothing

@inline function stage_residual(residual, model, name)
    name === :ρᵈ && return residual.ρ
    name === thermodynamic_density_name(model.formulation) && return residual.ρᵡ
    return get(residual, name, nothing)
end

# Stage 1 starts from Uⁿ itself, and nothing recombines the last stage's result within the step.
# The rounding error of a later start state Uⁿ + zᵢ is evaluated from the two terms where the
# loop reads it.
function CompressibleEquations.start_state_residual(ts::MultirateInfinitesimalStep, model)
    (starts_from_step_start(ts) || isnothing(ts.residual)) && return nothing
    θ_name = thermodynamic_density_name(model.formulation)
    names = (:ρᵈ, θ_name, :ρu, :ρv, :ρw)

    residuals = map(map(Val, names)) do name_val
        name = unval(name_val)
        (; offset, weight, state_weight) = stage_offset(ts, model, name)
        recovered = is_known_zero(state_weight) ? nothing : stage_residual(ts.residual, model, name)
        StartStateResidual(ts.Uⁿ[name], offset, weight, recovered, state_weight)
    end

    return NamedTuple{(:ρ, :ρᵡ, :ρu, :ρv, :ρw)}(residuals)
end

CompressibleEquations.recovered_state_residual(ts::MultirateInfinitesimalStep) =
    recovered_state_residual(ts.stage[].index, ts)

recovered_state_residual(stage::Integer, ts) =
    stage == number_of_stages(ts.tableau) ? nothing : ts.residual

# Scratch for the fast parts of the tendencies (see the `fast_tendency` field).
#
# Pre-loop, the one scratch is written and read while a stage is assembled, so it shares the
# storage of the substepper's stage-end moisture content, which each acoustic loop writes when it
# starts and reads for the last time when it ends.
#
# Post-loop, the moisture and condensate densities each have a field of their own: the build
# writes their advective tendencies there, and the assembly leaves their slow tendencies, which
# the next stage's loop reads (`PredictedStageForcing`). No loop reads the tendency of any other
# scalar, so those take the substepper's field in turn, between two loops: each has its
# advective tendency built and is assembled before the next one's is built
# (`complete_post_loop_scalar_tendencies!`). The thermodynamic variable uses the same field
# before the loop, as it does pre-loop. Where the moisture and condensate densities are not known
# (`moisture_forcing_names = nothing`), every one of these prognostics has a field of its own.
#
# The microphysical prognostics take fields of their own too: the microphysical sink budgets read
# their advective tendencies when the microphysical sources are added
# (`AtmosphereModels.separate_stage_tendencies`), so none of them can be built afterwards in shared
# scratch (`budgeted_tendency_names`).

# The scalars whose post-loop advective tendencies take fields of their own (see above).
budgeted_tendency_names(::Nothing, microphysical_names) = nothing
budgeted_tendency_names(moisture_forcing_names, microphysical_names) =
    (moisture_forcing_names..., filter(name -> name ∉ moisture_forcing_names, microphysical_names)...)

# A coefficient set with a diagonal `β` (`TwoRegisterStorage`) applies every tendency whole, so it
# separates no fast part and needs no scratch.
fast_tendency_storage(::TwoRegisterStorage, scalar_tendencies, grid, prognostic_fields, dynamics, substepper,
                      moisture_forcing_names) = nothing

fast_tendency_storage(::AccumulatorStorage, ::PreLoopScalarTendencies, grid, prognostic_fields, dynamics, substepper,
                      moisture_forcing_names) = substepper.stage_end_moisture_content

fast_tendency_storage(::AccumulatorStorage, ::PostLoopScalarTendencies, grid, prognostic_fields, dynamics, substepper,
                      moisture_forcing_names) =
    previous_tendency_storage(grid, prognostic_fields, dynamics, moisture_forcing_names)

# Where the slow tendency of post-loop scalar `name` is between stages: in fields kept for that,
# or, where there are none, in the scratch of its fast tendency (see `multirate_scalar_tendency_timing`).
@inline previous_scalar_tendency(ts::MultirateInfinitesimalStep, name) =
    previous_scalar_tendency(ts.scalar_tendencies.previous_tendencies, ts, name)

@inline previous_scalar_tendency(::Nothing, ts, name) = fast_tendency_scratch(ts, name)
@inline previous_scalar_tendency(previous_tendencies, ts, name) = previous_tendencies[name]

# When the scalar tendencies are built. Built after the loop, those of the moisture and condensate
# densities are kept until the next stage's loop, whose pressure they predict (see
# `PredictedStageForcing`). With `AccumulatorStorage` the stage assembly leaves them in the scratch
# of the scalar's fast tendency. A coefficient set with a diagonal `β` has no such scratch, and its
# tendency storage is rewritten before the next loop starts, so it keeps them in fields of their
# own, as `AcousticRungeKutta3` does.
multirate_scalar_tendency_timing(::AccumulatorStorage, post_loop_scalar_tendencies, grid, prognostic_fields, dynamics,
                                 moisture_forcing_names) =
    scalar_tendency_timing(post_loop_scalar_tendencies)

multirate_scalar_tendency_timing(::TwoRegisterStorage, post_loop_scalar_tendencies, grid, prognostic_fields, dynamics,
                                 moisture_forcing_names) =
    scalar_tendency_timing(post_loop_scalar_tendencies, grid, prognostic_fields, dynamics, moisture_forcing_names)

# The scratch for the fast part of `name`'s tendency: its own field, or the one the substepper
# shares between two loops (see `fast_tendency_storage`).
@inline fast_tendency_scratch(ts::MultirateInfinitesimalStep, name) = fast_tendency_scratch(ts.fast_tendency, ts.substepper, name)
@inline fast_tendency_scratch(scratch::NamedTuple, substepper, name) = get(scratch, name, substepper.stage_end_moisture_content)
@inline fast_tendency_scratch(::Nothing, substepper, name) = nothing
@inline fast_tendency_scratch(scratch, substepper, name) = scratch

# MIS assumes one fast operator for the whole step: the linearization coefficients (θᴸ, the
# pressure coefficients) stay at the values `freeze_linearization_state!` computed from Uⁿ.
# Re-linearizing per stage makes the fast operator stage-dependent: the slow tendencies recombined
# from earlier stages were split against a different operator, which is first-order accurate
# unless the tableau is diagonal.
refresh_stage_linearization!(ts::MultirateInfinitesimalStep, substepper, model) =
    ts.relinearize_stages ? prepare_acoustic_cache!(substepper, model) : nothing

@inline stage_fraction_at(tableau, i::Integer) = tableau.d[i]

# The stage whose tendencies are being built, then applied. Advance it before update_state!
# so advection and microphysics use the same stage as the acoustic loop that follows.
# The index is an `Int`, or a traced integer when ReactantState rolls the stages into one loop.
struct MultirateStage{I, T, R}
    index :: I
    outer_Δt :: T
    fast_Δt :: T
    slow_Δt :: T
    elapsed :: T
    rule :: R
end

# For a single slow tendency, the blend is at ψᵢ cᵢ₋₁ Δt and the rate state at cᵢ₋₁ Δt.
# The remaining forcing interval (cᵢ - cᵢ₋₁) Δt can be negative, e.g. in stage 2 of MIS6.
function multirate_stage(tableau, weights, i, Δt)
    ψ = weights[i]
    elapsed = i == 1 ? zero(Δt) : (1 - ψ) * tableau.c[i-1] * Δt
    duration = tableau.d[i] * Δt
    return stage_with_times(i, Δt, duration, duration, elapsed, (; current_weight = ψ))
end

# The times of a stage have the type of its step size: under Reactant a product with a device
# number evaluated outside a trace is a plain number.
function stage_with_times(i, Δt::T, fast_Δt, slow_Δt, elapsed, rule) where T
    return MultirateStage(i, stage_time(T, Δt), stage_time(T, fast_Δt), stage_time(T, slow_Δt), stage_time(T, elapsed), rule)
end

# ReactantState makes each time a number of its own (see `BreezeReactantExt`).
@inline stage_time(::Type{T}, t) where T = convert(T, t)

# Recombined tendencies use the forward-Euler budget at the rate state. With C = 0
# the full step is a fallback without a positivity guarantee.
function forward_euler_time_step(tableau, Δt)
    C = tableau.strong_stability_coefficient
    return ifelse(C > 0, Δt / C, Δt)
end

function multirate_stage(tableau, ::Nothing, i, Δt)
    budget = forward_euler_time_step(tableau, Δt)
    return stage_with_times(i, Δt, tableau.d[i] * Δt, budget, zero(Δt), false)
end

function set_multirate_stage!(ts, i, Δt)
    outer_Δt = convert(typeof(ts.stage[].outer_Δt), Δt)
    ts.stage[] = multirate_stage(ts.tableau, ts.slow_stage_weights, i, outer_Δt)
    return nothing
end

# The ref keeps one concrete stage type; under Reactant a stage built from plain numbers is
# promoted to the traced numbers the ref holds.
Base.convert(::Type{S}, stage::S) where S <: MultirateStage = stage
Base.convert(::Type{MultirateStage{I, T, R}}, stage::MultirateStage) where {I, T, R} =
    MultirateStage{I, T, R}(stage.index, stage.outer_Δt, stage.fast_Δt, stage.slow_Δt, stage.elapsed, stage.rule)

@inline Oceananigans.Advection.adaptive_advection_timestep(ts::MultirateInfinitesimalStep, clock) = ts.stage[].fast_Δt
@inline AtmosphereModels.stage_time_step(ts::MultirateInfinitesimalStep, clock) = ts.stage[].slow_Δt
@inline AtmosphereModels.stage_elapsed_time(ts::MultirateInfinitesimalStep, clock) = ts.stage[].elapsed
@inline AtmosphereModels.stage_start_rule(ts::MultirateInfinitesimalStep, clock) = ts.stage[].rule

@inline AtmosphereModels.initial_state_fields(ts::MultirateInfinitesimalStep, model) =
    slow_stage_initial_fields(ts.slow_stage_weights, ts.Uⁿ)

@inline slow_stage_initial_fields(weights, Uⁿ) = Uⁿ
@inline slow_stage_initial_fields(::Nothing, Uⁿ) = nothing

# Whether a stage starts from, or is forced with, the increments of earlier stages.
recombines_stage_increments(tableau) = any(!iszero, tableau.α) || any(!iszero, tableau.γ)

# Stages that recombine earlier increments need the acoustic substeps to return the state they
# were given without a skew between momentum and pressure (see `SymmetricSubsteps`). The others
# (`:WickerSkamarock3`) keep the forward–backward substeps of `AcousticRungeKutta3`.
CompressibleEquations.horizontal_substep_form(ts::MultirateInfinitesimalStep) =
    recombines_stage_increments(ts.tableau) ? SymmetricSubsteps() : ForwardBackwardSubsteps()

# With the production model's coefficients and scalar tendency timing (see the `AcousticRungeKutta3` method).
AtmosphereModels.adiabatic_twin_timestepper(ts::MultirateInfinitesimalStep, ::SplitExplicitCompressibleDynamics) =
    :MultirateInfinitesimalStep, (; coefficients = ts.tableau,
                                    post_loop_scalar_tendencies = ts.scalar_tendencies isa PostLoopScalarTendencies)

const MultirateAcousticModel = AtmosphereModel{<:CompressibleDynamics, <:Any, <:Any, <:MultirateInfinitesimalStep}

#####
##### What the closure is told about the stage
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The [`StageRecombination`](@ref Breeze.AtmosphereModels.StageRecombination) of the stage being
integrated: the weights ``wᵢⱼ = αᵢⱼ + γᵢⱼ`` of the earlier stages' states (and
``wᵢ₀ = 1 - Σⱼ wᵢⱼ`` of ``Uⁿ``) in the state the stage's slow forcing produces, and the weights
``βᵢⱼ / dᵢ`` of the slow tendencies in that forcing.
"""
function stage_recombination(ts::MultirateInfinitesimalStep)
    i = ts.stage[].index
    (; α, β, γ, d) = ts.tableau
    w = ntuple(j -> α[i, j] + γ[i, j], i - 1)
    state_weights = (1 - sum(w; init = zero(eltype(d))), w...)
    tendency_weights = ntuple(j -> β[i, j] / d[i], i)
    return StageRecombination(i, length(d), state_weights, tendency_weights, ts.Uⁿ, ts.closure_storage)
end

function AtmosphereModels.materialize_closure_stage_storage(ts::MultirateInfinitesimalStep, closure_fields, closure, grid)
    storage = build_closure_stage_storage(closure_fields, closure, grid, number_of_stages(ts.tableau))
    keeps_stage_storage(storage) || return ts

    # The storage is indexed by the stage, whose index is therefore a plain number on every architecture:
    # ReactantState does not roll these stages into one loop (see `stage_ref_value`).
    stage = Ref(multirate_stage(ts.tableau, ts.slow_stage_weights, 1, ts.stage[].outer_Δt))

    return MultirateInfinitesimalStep(ts.relinearize_stages, ts.fold_stage_increments, ts.tableau, ts.slow_stage_weights, ts.storage,
                                      ts.U⁰, ts.Gⁿ, ts.implicit_solver, ts.substepper, ts.rounding, ts.Uⁿ,
                                      ts.accumulators, ts.fast_tendency, ts.scalar_tendencies, ts.step_start,
                                      ts.transport_density_accumulators, ts.residual, ts.transport_mass_fluxes,
                                      stage, storage)
end

# Whether a closure, or one of a tuple of closures, keeps anything from stage to stage
keeps_stage_storage(::Nothing) = false
keeps_stage_storage(storage) = true
keeps_stage_storage(storages::Tuple) = any(keeps_stage_storage, storages)

# Before the stage's forcing is assembled, with the momentum of Yᵢ₋₁ still in the prognostic
# fields and the closure's conversions those of Yᵢ₋₁ (see `closure_before_stage_combination!`).
function closure_before_stage_recombination!(ts::MultirateInfinitesimalStep, model, Δt_stage)
    isnothing(ts.closure_storage) && return nothing
    closure_before_stage_combination!(model.closure_fields, model.closure, model, Δt_stage, stage_recombination(ts))
    return nothing
end

AtmosphereModels.closure_stage_storage(ts::MultirateInfinitesimalStep) = ts.closure_storage

closure_before_acoustic_stage!(ts::MultirateInfinitesimalStep, model, Δt_stage) =
    closure_before_stage_recombination!(ts, model, Δt_stage)

@inline function final_stage_increment(ts::MultirateInfinitesimalStep)
    c = ts.tableau.c
    s = length(c)
    return s == 1 ? c[1] : c[s] - c[s-1]
end

#####
##### Stage assembly
#####

# How a field's full tendency splits into the part the acoustic loop integrates (kept at
# weight one, from the stage-entry state) and the slow part MIS recombines across stages,
# given what `G` holds on entry to the assembly.
struct SlowTendencySplit end                  # momentum, pre-loop scalars: G is all slow
struct ContinuityTendencySplit end            # continuity: G is all fast
struct FastSlowTendencySplit{C}               # thermodynamic: G is the full tendency, whose fast
    fast_tendency :: C                        # part C = -∇·(θᴸ (ρu)ᴸ) is subtracted to get the slow
end
struct PartitionedTendencySplit{C}            # post-loop scalars: G holds the sources and C the advection
    advective_tendency :: C                   # -∇·(ρ ⟨𝐔⟩ c), built apart; their sum is the slow tendency
end
struct TransientPartitionedTendencySplit{C}   # the same for a scalar whose slow tendency no loop reads:
    advective_tendency :: C                   # C is shared scratch, which the assembly leaves as it is
end
struct StageEntryForceSplit{R}                # momentum: G is slow, and so is the remainder R of the
    remainder :: R                            # stage-entry force that the loop adds at weight one
end

const AnyPartitionedTendencySplit = Union{PartitionedTendencySplit, TransientPartitionedTendencySplit}

Adapt.adapt_structure(to, s::FastSlowTendencySplit) = FastSlowTendencySplit(adapt(to, s.fast_tendency))
Adapt.adapt_structure(to, s::PartitionedTendencySplit) = PartitionedTendencySplit(adapt(to, s.advective_tendency))
Adapt.adapt_structure(to, s::TransientPartitionedTendencySplit) = TransientPartitionedTendencySplit(adapt(to, s.advective_tendency))
Adapt.adapt_structure(to, s::StageEntryForceSplit) = StageEntryForceSplit(adapt(to, s.remainder))

@inline slow_part(i, j, k, grid, ::SlowTendencySplit, G) = @inbounds G[i, j, k]
@inline slow_part(i, j, k, grid, ::ContinuityTendencySplit, G) = zero(eltype(G))
@inline slow_part(i, j, k, grid, s::FastSlowTendencySplit, G) = @inbounds G[i, j, k] - s.fast_tendency[i, j, k]
@inline slow_part(i, j, k, grid, s::AnyPartitionedTendencySplit, G) = @inbounds G[i, j, k] + s.advective_tendency[i, j, k]
@inline slow_part(i, j, k, grid, s::StageEntryForceSplit, G) = @inbounds G[i, j, k] + stage_entry_force_remainder(i, j, k, grid, s.remainder)

@inline full_tendency(i, j, k, grid, split, G) = @inbounds G[i, j, k]
@inline full_tendency(i, j, k, grid, s::AnyPartitionedTendencySplit, G) = @inbounds G[i, j, k] + s.advective_tendency[i, j, k]

# The slow tendency of a moisture or condensate density is kept where its advective part was, once
# the stage is assembled: it predicts the next stage's, for the moisture's part of that stage's
# loop pressure (see `PredictedStageForcing`).
@inline keep_slow_tendency!(i, j, k, split, slow) = nothing
@inline keep_slow_tendency!(i, j, k, s::PartitionedTendencySplit, slow) = @inbounds s.advective_tendency[i, j, k] = slow

@inline tendency_split(name, θ_name, C) = name === :ρᵈ ? ContinuityTendencySplit() :
                                  name === θ_name ? FastSlowTendencySplit(C) : SlowTendencySplit()

# The momentum's slow part includes the stage-entry force remainder when the stepper holds the
# step-start state it is measured from (`ts.step_start`). Otherwise the momentum tendency alone is slow.
@inline function stage_tendency_split(ts, model, name, θ_name, C)
    direction = name === :ρu ? Val(:x) : name === :ρv ? Val(:y) : name === :ρw ? Val(:z) : nothing
    isnothing(direction) && return tendency_split(name, θ_name, C)
    return momentum_tendency_split(ts.step_start, ts.substepper, model, direction)
end

momentum_tendency_split(::Nothing, substepper, model, direction) = SlowTendencySplit()
momentum_tendency_split(step_start, substepper, model, direction) =
    StageEntryForceSplit(StageEntryForceRemainder(direction, substepper, model, step_start))

# `nothing` when the stage-entry force remainder is not recombined: with a diagonal `β` or with
# `relinearize_stages`.
function step_start_storage(grid, substepper, tableau, relinearize_stages)
    recombined = !is_diagonal(tableau.β) && !relinearize_stages
    return recombined ? step_start_force_state(grid, substepper) : nothing
end

store_step_start_state!(::Nothing, model) = nothing
store_step_start_state!(step_start, model) = store_step_start_force_state!(step_start, model)

# Pointwise updates of tuples of arrays whose length is known at compile time, so they unroll.
@inline accumulate!(i, j, k, ::Tuple{}, ::Tuple{}, x) = nothing
@inline function accumulate!(i, j, k, A::Tuple, w::Tuple, x)
    @inbounds A[1][i, j, k] += w[1] * x
    return accumulate!(i, j, k, Base.tail(A), Base.tail(w), x)
end

# Two terms in one update of each array, added in the order given.
@inline accumulate!(i, j, k, ::Tuple{}, ::Tuple{}, x, ::Tuple{}, y) = nothing
@inline function accumulate!(i, j, k, A::Tuple, wx::Tuple, x, wy::Tuple, y)
    @inbounds A[1][i, j, k] = A[1][i, j, k] + wx[1] * x + wy[1] * y
    return accumulate!(i, j, k, Base.tail(A), Base.tail(wx), x, Base.tail(wy), y)
end

@inline combine!(i, j, k, ::Tuple{}, ::Tuple{}, ::Tuple{}, ::Tuple{}, a, b, c) = nothing
@inline function combine!(i, j, k, A::Tuple, wa::Tuple, wb::Tuple, wc::Tuple, a, b, c)
    @inbounds A[1][i, j, k] = wa[1] * a + wb[1] * b + wc[1] * c
    return combine!(i, j, k, Base.tail(A), Base.tail(wa), Base.tail(wb), Base.tail(wc), a, b, c)
end

@inline combine!(i, j, k, ::Tuple{}, ::Tuple{}, ::Tuple{}, a, b) = nothing
@inline function combine!(i, j, k, A::Tuple, wa::Tuple, wb::Tuple, a, b)
    @inbounds A[1][i, j, k] = wa[1] * a + wb[1] * b
    return combine!(i, j, k, Base.tail(A), Base.tail(wa), Base.tail(wb), a, b)
end

@inline assign!(i, j, k, ::Tuple{}, ::Tuple{}, x) = nothing
@inline function assign!(i, j, k, A::Tuple, w::Tuple, x)
    @inbounds A[1][i, j, k] = w[1] * x
    return assign!(i, j, k, Base.tail(A), Base.tail(w), x)
end

# The stage forcing is
#   G = (fast part at Yᵢ₋₁) + (1/dᵢ)[βᵢᵢ Sᵢ + Σⱼ (βᵢⱼ Sⱼ + γᵢⱼ ΔYⱼ / Δt)] = Gᵢ + (βᵢᵢ/dᵢ - 1) Sᵢ + Fᵢ,
# with Gᵢ the full tendency (`full_tendency`), written so a diagonal tableau (Wicker–Skamarock)
# leaves Gᵢ bitwise intact, and the start state is U⁰ = Uⁿ + Zᵢ with Zᵢ = Σⱼ αᵢⱼ ΔYⱼ, which is not
# stored: the assembly leaves Zᵢ and the readers of the start state add it to Uⁿ (`StageStartState`). Each
# kernel makes one pass over a field. These kernels do no arithmetic to speak of: their cost is
# the memory they stream, so they cover only the points that are read afterwards
# (`stage_assembly_parameters`) and touch each array once.

# Stage 1: F₁ = Z₁ = 0, so the start state is Uⁿ itself (`stage_start_state`). Keep S₁ (in stage
# 3's forcing accumulator) for later stages.
@kernel function _first_multirate_stage!(G, grid, split, wᵢ, S₁)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        slow = slow_part(i, j, k, grid, split, G)
        S₁[i, j, k] = slow
        G[i, j, k] = full_tendency(i, j, k, grid, split, G) + wᵢ * slow
        keep_slow_tendency!(i, j, k, split, slow)
    end
end

# Where a stage's assembly finds the increment ΔYᵢ₋₁ = Yᵢ₋₁ - Uⁿ of the stage before
# (`stage_increment_source`): formed on the spot from the prognostic field `u`, which the assembly
# of the acoustic prognostics can do because nothing changes them between the end of a stage and
# the next assembly, or already stored in the accumulators by `store_stage_increment!`.
struct IncrementFromState{U}
    u :: U
end

struct StoredIncrement end

Adapt.adapt_structure(to, source::IncrementFromState) = IncrementFromState(adapt(to, source.u))

# The increment ΔYᵢ₋₁ = Yᵢ₋₁ - Uⁿ formed from the state, with the rounding error of the recovery
# of Yᵢ₋₁ where it was kept (`residual`): the difference of the two states is exact, so the
# increment is the exact one to its own precision. A stored increment is read where it is needed.
@inline state_increment(source::IncrementFromState, residual, uⁿ, i, j, k) =
    with_residual(@inbounds(source.u[i, j, k] - uⁿ), residual, i, j, k)

@inline state_increment(::StoredIncrement, residual, uⁿ, i, j, k) = zero(uⁿ)

# ΔY₁, for stage 2: `store_stage_increment!` has kept it in `ΔY₁`, where an increment formed
# from the state is kept as well, for the start state of stage 2 and the offsets of later stages.
@inline function first_increment!(::IncrementFromState, ΔY₁, ΔY, i, j, k)
    @inbounds ΔY₁[i, j, k] = ΔY
    return ΔY
end

@inline first_increment!(::StoredIncrement, ΔY₁, ΔY, i, j, k) = @inbounds ΔY₁[i, j, k]

# Stage 3: the forcing accumulated so far, completed with ΔY₂ in registers when it has not been
# folded in already.
@inline completed_forcing(::IncrementFromState, Fᵢ, wγᵢ, ΔY, i, j, k) = @inbounds Fᵢ[i, j, k] + wγᵢ * ΔY
@inline completed_forcing(::StoredIncrement, Fᵢ, wγᵢ, ΔY, i, j, k) = @inbounds Fᵢ[i, j, k]

# Stage 3, for a field that forms its increments in the assembly: turn the raw ΔY₁ in `Z₃` into
# the offset of stage 3, and write the offsets of later stages for the first time. A field whose
# increments are stored did both when stage 2 ended (`_accumulate_second_increment!`).
@inline function write_offsets!(::IncrementFromState, Z₃, Z, α₃₁, α₃₂, α₁ᵏ, α₂ᵏ, ΔY₂, i, j, k)
    @inbounds begin
        ΔY₁ = Z₃[i, j, k]
        Z₃[i, j, k] = α₃₁ * ΔY₁ + α₃₂ * ΔY₂
    end
    combine!(i, j, k, Z, α₁ᵏ, α₂ᵏ, ΔY₁, ΔY₂)
    return nothing
end

@inline write_offsets!(::StoredIncrement, Z₃, Z, α₃₁, α₃₂, α₁ᵏ, α₂ᵏ, ΔY₂, i, j, k) = nothing

# Stage i ≥ 4: its own accumulators, completed with ΔYᵢ₋₁ when it has not been folded in already.
# The completed offset is written back, for the start state to be formed from.
@inline function completed_accumulators!(::IncrementFromState, Fᵢ, Zᵢ, wγᵢ, αᵢ, ΔY, i, j, k)
    @inbounds begin
        forcing = Fᵢ[i, j, k] + wγᵢ * ΔY
        Zᵢ[i, j, k] = Zᵢ[i, j, k] + αᵢ * ΔY
    end
    return forcing
end

@inline completed_accumulators!(::StoredIncrement, Fᵢ, Zᵢ, wγᵢ, αᵢ, ΔY, i, j, k) = @inbounds Fᵢ[i, j, k]

# Add Sᵢ, and ΔYᵢ₋₁ when it has not been folded in already, to the accumulators of later stages.
@inline function accumulate_later_stages!(::IncrementFromState, F, Z, wγᵏ, wβᵏ, αᵏ, slow, ΔY, i, j, k)
    accumulate!(i, j, k, F, wγᵏ, ΔY, wβᵏ, slow)
    accumulate!(i, j, k, Z, αᵏ, ΔY)
    return nothing
end

@inline accumulate_later_stages!(::StoredIncrement, F, Z, wγᵏ, wβᵏ, αᵏ, slow, ΔY, i, j, k) =
    accumulate!(i, j, k, F, wβᵏ, slow)

# Stage 2 reads the raw S₁ and turns it, with ΔY₁ and S₂, into the forcing accumulators of stages
# k ≥ 3 (whose first is where S₁ was kept: it is read before being overwritten). ΔY₁ stays as it
# is, in the storage of stage 3's offset: stage 2 starts from Uⁿ + α₂₁ ΔY₁, formed where it is read.
@kernel function _second_multirate_stage!(G, grid, Uⁿ, ΔY₁, source, split, wᵢ, wβ₁, wγ₁, F, wβ₁ᵏ, wγ₁ᵏ, wβ₂ᵏ, residual)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        S₁ = F[1][i, j, k]
        uⁿ = Uⁿ[i, j, k]
        ΔY = first_increment!(source, ΔY₁, state_increment(source, residual, uⁿ, i, j, k), i, j, k)
        S₂ = slow_part(i, j, k, grid, split, G)
        G[i, j, k] = full_tendency(i, j, k, grid, split, G) + wᵢ * S₂ + wβ₁ * S₁ + wγ₁ * ΔY
        combine!(i, j, k, F, wβ₁ᵏ, wγ₁ᵏ, wβ₂ᵏ, S₁, ΔY, S₂)
        keep_slow_tendency!(i, j, k, split, S₂)
    end
end

# Stage 3 uses its completed forcing and adds S₃ to those of later stages. `Z₃` holds ΔY₁ on entry
# and the offset of stage 3 on exit, and the offsets `Z` of later stages are written for the first
# time, unless the field's increments are stored. `Z[1]` may be the array `F₃`, which is read first.
@kernel function _third_multirate_stage!(G, grid, Uⁿ, source, split, wᵢ, F₃, Z₃, wγ₃, α₃₁, α₃₂, F, Z, wγᵏ, wβᵏ, α₁ᵏ, α₂ᵏ, residual)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        uⁿ = Uⁿ[i, j, k]
        ΔY₂ = state_increment(source, residual, uⁿ, i, j, k)
        slow = slow_part(i, j, k, grid, split, G)
        forcing = completed_forcing(source, F₃, wγ₃, ΔY₂, i, j, k)
        G[i, j, k] = full_tendency(i, j, k, grid, split, G) + wᵢ * slow + forcing
        write_offsets!(source, Z₃, Z, α₃₁, α₃₂, α₁ᵏ, α₂ᵏ, ΔY₂, i, j, k)
        accumulate_later_stages!(source, F, (), wγᵏ, wβᵏ, (), slow, ΔY₂, i, j, k)
        keep_slow_tendency!(i, j, k, split, slow)
    end
end

# Stage i ≥ 4 uses its completed accumulators and adds Sᵢ to those of later stages.
@kernel function _later_multirate_stage!(G, grid, Uⁿ, source, split, wᵢ, Fᵢ, Zᵢ, wγᵢ, αᵢ, F, Z, wγᵏ, wβᵏ, αᵏ, residual)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        uⁿ = Uⁿ[i, j, k]
        ΔY = state_increment(source, residual, uⁿ, i, j, k)
        slow = slow_part(i, j, k, grid, split, G)
        forcing = completed_accumulators!(source, Fᵢ, Zᵢ, wγᵢ, αᵢ, ΔY, i, j, k)
        G[i, j, k] = full_tendency(i, j, k, grid, split, G) + wᵢ * slow + forcing
        accumulate_later_stages!(source, F, Z, wγᵏ, wβᵏ, αᵏ, slow, ΔY, i, j, k)
        keep_slow_tendency!(i, j, k, split, slow)
    end
end

# After stage i, for the fields whose increment is stored: ΔYᵢ = Yᵢ - Uⁿ, kept raw after stage 1,
# combined with ΔY₁ into the offsets after stage 2, and accumulated after later stages.
@kernel function _store_first_increment!(ΔY₁, u, Uⁿ, residual)
    i, j, k = @index(Global, NTuple)
    @inbounds ΔY₁[i, j, k] = with_residual(u[i, j, k] - Uⁿ[i, j, k], residual, i, j, k)
end

@kernel function _accumulate_second_increment!(F, Z₃, Z, u, Uⁿ, wγᵏ, α₃₁, α₃₂, α₁ᵏ, α₂ᵏ, residual)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        ΔY₁ = Z₃[i, j, k]
        ΔY₂ = with_residual(u[i, j, k] - Uⁿ[i, j, k], residual, i, j, k)
        accumulate!(i, j, k, F, wγᵏ, ΔY₂)
        Z₃[i, j, k] = α₃₁ * ΔY₁ + α₃₂ * ΔY₂
        combine!(i, j, k, Z, α₁ᵏ, α₂ᵏ, ΔY₁, ΔY₂)
    end
end

@kernel function _accumulate_increment!(F, Z, u, Uⁿ, wγᵏ, αᵏ, residual)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        ΔY = with_residual(u[i, j, k] - Uⁿ[i, j, k], residual, i, j, k)
        accumulate!(i, j, k, F, wγᵏ, ΔY)
        accumulate!(i, j, k, Z, αᵏ, ΔY)
    end
end

@kernel function _store_outer_step_state!(Uⁿ, u)
    i, j, k = @index(Global, NTuple)
    @inbounds Uⁿ[i, j, k] = u[i, j, k]
end

# The interior, boundary faces included: no kernel reads the halos of the fields assembled. The
# terrain-following acoustic loop does read them, so the whole array is covered there.
#
# The panels of a `MultiRegionGrid` read each other through their halos: the acoustic loop reads the
# start state of the momentum beside the faces between regions, and the start state is formed where
# it is read from `Uⁿ` and the prognostic field (`StageStartState`). The halos of both are those the
# last `update_state!` exchanged, and the exchange is linear, so covering the whole array keeps the
# halos of every combination assembled here equal to the exchange of that combination.
struct InteriorCoverage end
struct HaloCoverage end

stage_assembly_coverage(model) = stage_assembly_coverage(model, model.grid)
stage_assembly_coverage(model, grid) = InteriorCoverage()
stage_assembly_coverage(model, ::MultiRegionGrids) = HaloCoverage()
stage_assembly_coverage(::TerrainCompressibleAcousticModel, grid) = HaloCoverage()
stage_assembly_coverage(::TerrainCompressibleAcousticModel, ::MultiRegionGrids) = HaloCoverage()

stage_assembly_parameters(::InteriorCoverage, field) = KernelParameters(size(field), (0, 0, 0))
stage_assembly_parameters(::HaloCoverage, field) = KernelParameters(axes(field.data)...)
stage_assembly_parameters(model::AtmosphereModel, field) = stage_assembly_parameters(stage_assembly_coverage(model), field)

# Launch a stage kernel over the points of `field` that `coverage` names. This runs region by region
# (`@apply_regionally`), so the extent is that of the region's own field.
launch_stage_kernel!(grid, coverage, field, kernel!, args...) =
    launch!(architecture(grid), grid, stage_assembly_parameters(coverage, field), kernel!, args...)

# The start state U⁰ = Uⁿ + w Z of one field in stages 2 to s, summed where it is read rather than
# stored: it is read a few times per stage, when the acoustic loop starts and ends and by the
# scalar update (and on open boundaries in each substep). `Z` and `w` are the stage's offset and
# its weight (`stage_offsets`). The sum adds the small `w Z` to the state, as a stage update does,
# so it takes a round-off treatment (see `start_state_rounding`); the random numbers of a
# stochastic one are a function of the indices and the key, so every read returns the same value.
struct StageStartState{T, U, Z, R, K} <: AbstractArray{T, 3}
    Uⁿ :: U
    offset :: Z
    weight :: T
    rounding :: R
    key :: K  # the key of `rounding_key`: a `UInt32`, or the Philox counter of `StochasticRounding`
end

Adapt.adapt_structure(to, s::StageStartState) =
    StageStartState(adapt(to, s.Uⁿ), adapt(to, s.offset), adapt(to, s.weight), s.rounding, adapt(to, s.key))

Base.size(s::StageStartState) = size(s.Uⁿ)

Base.@propagate_inbounds function Base.getindex(s::StageStartState, i::Int, j::Int, k::Int)
    uⁿ = s.Uⁿ[i, j, k]
    δ = ifelse(iszero(s.weight), zero(uⁿ), s.weight * s.offset[i, j, k])
    return rounded_add(s.rounding, uⁿ, δ, i, j, k, s.key)
end

# What the round-to-nearest start state Uⁿ + w Z lacks of the exact sum, where the acoustic loop
# reads it (see `start_state_residual`).
#
# An offset that reads the increment ΔYᵢ₋₁ from the prognostic field (`StateIncrement`) reads it
# without the rounding error of the recovery of Yᵢ₋₁, which is only kept until the loop starts
# (`stage_residual_storage`), so that the start state is the same wherever it is read. The exact
# offset has `recovered_weight` times that error (`recovered`) more, which is added here.
struct StartStateResidual{T, U, Z, R} <: AbstractArray{T, 3}
    Uⁿ :: U
    offset :: Z
    weight :: T
    recovered :: R
    recovered_weight :: T
end

Adapt.adapt_structure(to, r::StartStateResidual) =
    StartStateResidual(adapt(to, r.Uⁿ), adapt(to, r.offset), adapt(to, r.weight), adapt(to, r.recovered), adapt(to, r.recovered_weight))

Base.size(r::StartStateResidual) = size(r.Uⁿ)

Base.@propagate_inbounds function Base.getindex(r::StartStateResidual, i::Int, j::Int, k::Int)
    uⁿ = r.Uⁿ[i, j, k]
    offset = ifelse(iszero(r.weight), zero(uⁿ), r.weight * r.offset[i, j, k])
    return with_recovered_residual(rounding_error(uⁿ, offset, uⁿ + offset), r.recovered, r.recovered_weight, i, j, k)
end

@inline with_recovered_residual(error, ::Nothing, weight, i, j, k) = error
Base.@propagate_inbounds with_recovered_residual(error, recovered, weight, i, j, k) =
    error + ifelse(iszero(weight), zero(error), weight * recovered[i, j, k])

# The increment ΔYᵢ₋₁ = Yᵢ₋₁ - Uⁿ of the stage before the current one, formed where it is read from
# the prognostic field `u`, which holds Yᵢ₋₁ until the stage updates it: the acoustic prognostics
# when the loop recovers them, the others in their own update, each point after it was read. With
# the rounding error of the recovery of Yᵢ₋₁ where one is given (`residual`), the increment is
# exact to its own precision (see `state_increment`).
struct StateIncrement{T, U, N, R} <: AbstractArray{T, 3}
    u :: U
    Uⁿ :: N
    residual :: R
end

StateIncrement(u, Uⁿ, residual) = StateIncrement{eltype(u), typeof(u), typeof(Uⁿ), typeof(residual)}(u, Uⁿ, residual)

Adapt.adapt_structure(to, d::StateIncrement) = StateIncrement(adapt(to, d.u), adapt(to, d.Uⁿ), adapt(to, d.residual))

Base.size(d::StateIncrement) = size(d.u)

Base.@propagate_inbounds Base.getindex(d::StateIncrement, i::Int, j::Int, k::Int) =
    with_residual(d.u[i, j, k] - d.Uⁿ[i, j, k], d.residual, i, j, k)

# w x, but exactly zero when w is zero, even if x is NaN or Inf. Under Reactant the stage index is
# traced, so a term whose weight is zero at this stage cannot be dropped at compile time; its array
# may still hold values that would turn a plain product into NaN.
@inline strong_zero_product(w, x) = ifelse(iszero(w), zero(x), w * x)

# Σₘ wₘ aₘ over a tuple of arrays, added from the left, so that it reproduces a sum accumulated
# term by term. Its length is known at compile time, so it unrolls.
@inline weighted_sum(i, j, k, ::Tuple{}, ::Tuple{}) = false
Base.@propagate_inbounds weighted_sum(i, j, k, a::Tuple, w::Tuple) =
    weighted_sum(i, j, k, strong_zero_product(w[1], a[1][i, j, k]), Base.tail(a), Base.tail(w))

@inline weighted_sum(i, j, k, sum, ::Tuple{}, ::Tuple{}) = sum
Base.@propagate_inbounds weighted_sum(i, j, k, sum, a::Tuple, w::Tuple) =
    weighted_sum(i, j, k, sum + strong_zero_product(w[1], a[1][i, j, k]), Base.tail(a), Base.tail(w))

# A weighted sum of arrays, formed where it is read.
struct WeightedSum{T, A, W} <: AbstractArray{T, 3}
    terms :: A
    weights :: W
end

WeightedSum(terms, weights) = WeightedSum{eltype(weights), typeof(terms), typeof(weights)}(terms, weights)

Adapt.adapt_structure(to, s::WeightedSum) = WeightedSum(adapt(to, s.terms), adapt(to, s.weights))

Base.size(s::WeightedSum) = size(first(s.terms))

Base.@propagate_inbounds Base.getindex(s::WeightedSum, i::Int, j::Int, k::Int) = weighted_sum(i, j, k, s.terms, s.weights)

# Whether the current stage starts from Uⁿ itself.
starts_from_step_start(ts::MultirateInfinitesimalStep) = starts_from_step_start(ts.stage[].index, ts)

function starts_from_step_start(i::Integer, ts)
    i == 1 && return true
    return ts.storage isa TwoRegisterStorage && iszero(ts.tableau.α[i, i - 1])
end

# The offset Zᵢ = Σⱼ αᵢⱼ ΔYⱼ of field `name` in the current stage i ≥ 2: an array, the weight it
# takes, and the weight in the product of the two of an increment that is read from the prognostic
# field (zero when none is).
@inline stage_offset(ts::MultirateInfinitesimalStep, model, name) = stage_offset(ts.storage, ts, model, name)

# Stage 2 starts from Uⁿ + α₂₁ ΔY₁, with the raw ΔY₁ in the storage of stage 3's offset, and stage
# i ≥ 3 from Uⁿ + Zᵢ.
@inline function stage_offset(::AccumulatorStorage, ts, model, name)
    i = ts.stage[].index
    FT = eltype(ts.tableau.d)
    weight = i == 2 ? ts.tableau.α[2, 1] : one(FT)
    return (; offset = ts.accumulators[max(i - 2, 1)].offset[name], weight, state_weight = zero(FT))
end

# Weights of stage i ≥ 2 with two registers: of ΔYᵢ₋₁ in the starting state Uⁿ + αᵢ,ᵢ₋₁ ΔYᵢ₋₁,
# of the slow tendency in the fast forcing (βᵢᵢ / dᵢ), and of ΔYᵢ₋₁ / Δt in the fast forcing
# (γᵢ,ᵢ₋₁ / dᵢ).
@inline stage_offset_weight(tableau, i::Integer) = tableau.α[i, i - 1]
@inline slow_tendency_weight(tableau, i::Integer) = tableau.β[i, i] / tableau.d[i]
@inline increment_forcing_weight(tableau, i::Integer) = tableau.γ[i, i - 1] / tableau.d[i]

# Stage i starts from Uⁿ + αᵢ,ᵢ₋₁ ΔYᵢ₋₁, with ΔYᵢ₋₁ read from the prognostic field.
@inline function stage_offset(::TwoRegisterStorage, ts, model, name)
    weight = stage_offset_weight(ts.tableau, ts.stage[].index)
    offset = StateIncrement(prognostic_fields(model)[name], ts.Uⁿ[name], nothing)
    return (; offset, weight, state_weight = weight)
end

# A field that carries a residual rounds its start state to nearest, and the loop adds the rounding
# error to the perturbation it starts from. The others round theirs with the time stepper's
# round-off treatment.
start_state_rounding(ts, ::Nothing) = ts.rounding
start_state_rounding(ts, residual) = RoundToNearest()

# `Uⁿ` in stage 1 and `U⁰ = Uⁿ + Zᵢ` after that, formed where it is read. Both are read-only
# during a stage.
function stage_start_state(ts::MultirateInfinitesimalStep, model)
    starts_from_step_start(ts) && return ts.Uⁿ
    names = keys(ts.Uⁿ)

    start_states = map(map(Val, names)) do name_val
        name = unval(name_val)
        (; offset, weight) = stage_offset(ts, model, name)
        rounding = start_state_rounding(ts, stage_residual(ts.residual, model, name))
        key = start_state_rounding_key(ts, model, name)
        StageStartState(ts.Uⁿ[name], offset, weight, rounding, key)
    end

    return NamedTuple{names}(start_states)
end

# Weights of stage j's contributions to the stages k = i+1, …, s that still need them. With the stage
# and the number of stages known at compile time (`with_current_stage`), so is the length of every
# tuple over the later stages, and the kernels that take them are inferred.
@inline later_stages(::Val{i}, ::Val{s}) where {i, s} = ntuple(m -> i + m, Val(s - i))
@inline forcing_weights(β, d, j, ks) = map(k -> β[k, j] / d[k], ks)
@inline increment_weights(γ, d, Δt, j, ks) = map(k -> γ[k, j] / (d[k] * Δt), ks)
@inline offset_weights(α, j, ks) = map(k -> α[k, j], ks)

# Accumulators of stages ks (k ≥ 3) of field `name`.
@inline accumulator_fields(ts, name, ks, part) = map(k -> getproperty(ts.accumulators[k - 2], part)[name], ks)

# The number of stages of a time stepper with `AccumulatorStorage`, as a `Val`: stages 3 to s each
# have accumulators, so it is known at compile time.
static_number_of_stages(ts::MultirateInfinitesimalStep) = Val(length(ts.accumulators) + 2)

# Call `f(Val(i), args...)` with the current stage i of a time stepper with `AccumulatorStorage`.
@inline with_current_stage(f, ts, args...) = with_index(f, ts.stage[].index, static_number_of_stages(ts), args...)

# Assemble the start state and slow forcing of the current stage. On entry `Gⁿ` holds the full
# tendency at Yᵢ₋₁. With `PostLoopScalarTendencies` the scalars are assembled after the loop instead.
function assemble_stage_forcing!(ts::MultirateInfinitesimalStep, model, Δt)
    # The stage weights divide by Δt, so Δt takes the grid's float type: a Float64 weight in a
    # Float32 kernel fails to compile on GPUs without Float64 (Metal).
    Δt = kernel_time_step(architecture(model.grid), model.grid, Δt)
    # The fast thermodynamic tendency is linearized about the stage-entry state, so it must be
    # evaluated here, before the loop.
    θ_name = thermodynamic_density_name(model.formulation)
    C = fast_tendency_scratch(ts, θ_name)
    compute_fast_thermodynamic_tendency!(ts.storage, C, ts.substepper, model)
    compute_pressure_remainder!(ts.step_start, ts.substepper, model, ts.Uⁿ)
    assemble_transport_density_tendency!(ts, model, Δt)
    foreach_name(pre_loop_assembly_names(ts.scalar_tendencies, model)) do name
        assemble_stage_forcing!(ts, model, Δt, name, stage_tendency_split(ts, model, unval(name), θ_name, C))
    end
    return nothing
end

# A stage with a diagonal `β` applies its full tendency as it is, so the slow part is not needed.
compute_fast_thermodynamic_tendency!(::AccumulatorStorage, C, substepper, model) =
    compute_linearized_thermodynamic_flux_divergence!(C, substepper, model)

compute_fast_thermodynamic_tendency!(::TwoRegisterStorage, C, substepper, model) = nothing

# Give the transport density tendency the stage combination that the moisture forcing has:
# (1/dᵢ) [Σⱼ βᵢⱼ Gᵗⱼ + Σⱼ γᵢⱼ ΔYⱼ / Δt], with ΔYⱼ the increments of the dry density.
assemble_transport_density_tendency!(ts::MultirateInfinitesimalStep, model, Δt) =
    assemble_transport_density_tendency!(ts.storage, ts, model, Δt)

# With a diagonal `β`: βᵢᵢ Gᵗᵢ / dᵢ plus the increment part of the dry density's own forcing.
function assemble_transport_density_tendency!(::TwoRegisterStorage, ts, model, Δt)
    grid = model.grid
    terms, weights = transport_density_increment_forcing(ts, model, Δt)
    wβᵢ = slow_tendency_weight(ts.tableau, ts.stage[].index)
    all(is_known_zero, weights) && is_known_one(wβᵢ) && return nothing
    @apply_regionally launch!(architecture(grid), grid, :xyz, _combine_transport_density_tendency!,
                              ts.substepper.transport_density_tendency, terms, weights, wβᵢ)
    return nothing
end

# The increment of the dry density as the transport density tendency has always taken it, without
# the rounding error of the recovery.
function transport_density_increment_forcing(ts, model, Δt)
    i = ts.stage[].index
    has_increment_forcing(i, ts.tableau) || return (), ()
    ΔY = StateIncrement(model.dynamics.dry_density, ts.Uⁿ.ρᵈ, nothing)
    return (ΔY,), (increment_forcing_weight(ts.tableau, i) / Δt,)
end

@kernel function _combine_transport_density_tendency!(Gᵗ, terms, weights, wβᵢ)
    i, j, k = @index(Global, NTuple)
    @inbounds Gᵗ[i, j, k] = weighted_sum(i, j, k, terms, weights) + wβᵢ * Gᵗ[i, j, k]
end

assemble_transport_density_tendency!(::AccumulatorStorage, ts, model, Δt) =
    with_current_stage(assemble_transport_density_tendency!, ts, ts, model, Δt)

function assemble_transport_density_tendency!(::Val{i}, ts, model, Δt) where i
    (; β, γ, d) = ts.tableau
    grid = model.grid
    ks = later_stages(Val(i), static_number_of_stages(ts))
    T = ts.transport_density_accumulators
    Tᵢ = i == 1 ? nothing : T[i - 1]
    wγᵢ = i == 1 ? zero(eltype(d)) : γ[i, i - 1] / (d[i] * Δt)
    wγᵏ = i == 1 ? map(k -> zero(eltype(d)), ks) : increment_weights(γ, d, Δt, i - 1, ks)
    wβᵏ = transport_density_forcing_weights(ts.scalar_tendencies, β, d, i, ks)
    launch!(architecture(grid), grid, :xyz, _assemble_transport_density_tendency!,
            ts.substepper.transport_density_tendency, Tᵢ, map(k -> T[k - 1], ks),
            model.dynamics.dry_density, ts.Uⁿ.ρᵈ, β[i, i] / d[i], wγᵢ, wγᵏ, wβᵏ)
    return nothing
end

# What the assembly adds of the stage's transport density tendency to the accumulators of later
# stages. With `PostLoopScalarTendencies` the assembly holds the tendency of the stage before,
# which stands in for the stage's own in its forcing alone: the stage's own is added to the
# accumulators after its loop (`complete_transport_density_tendency!`).
transport_density_forcing_weights(::PreLoopScalarTendencies, β, d, i, ks) = forcing_weights(β, d, i, ks)
transport_density_forcing_weights(::PostLoopScalarTendencies, β, d, i, ks) = map(k -> zero(eltype(d)), ks)

# After the post-loop build, which left the dry air's share of the divergence of the stage's mass
# flux Fᵢ in the transport density tendency (`cache_post_loop_transport!`): add that of the mass
# flux Rᵢ of the stage's correction, which the scalars' tendencies carry too, and add the sum to
# the accumulators of later stages. Its dry share, like that of Fᵢ, is formed from the stage-entry
# dry density, since the loop has recovered the stage-end one (`scalar_state_dry_density`).
function complete_transport_density_tendency!(ts::MultirateInfinitesimalStep, model)
    is_diagonal(ts.tableau.β) && return nothing
    return with_current_stage(complete_transport_density_tendency!, ts, ts, model)
end

function complete_transport_density_tendency!(::Val{i}, ts, model) where i
    (; β, d) = ts.tableau
    grid = model.grid
    ks = later_stages(Val(i), static_number_of_stages(ts))
    T = ts.transport_density_accumulators
    R = stage_correction_mass_fluxes(ts.transport_mass_fluxes, ts, model)
    launch!(architecture(grid), grid, :xyz, _complete_transport_density_tendency!,
            ts.substepper.transport_density_tendency, map(k -> T[k - 1], ks), grid, R,
            scalar_state_dry_density(model), total_density(model.dynamics), forcing_weights(β, d, i, ks))
    return nothing
end

# `nothing` in stage 1, whose correction has no mass flux.
stage_correction_mass_fluxes(::Nothing, ts, model) = nothing
stage_correction_mass_fluxes(correction, ts, model) =
    ts.stage[].index == 1 ? nothing : correction_mass_fluxes(correction, ts, model)

@inline correction_dry_density_tendency(i, j, k, grid, ::Nothing, ρᵈ, ρ) = zero(grid)

@inline function correction_dry_density_tendency(i, j, k, grid, R, ρᵈ, ρ)
    ∇_R = V⁻¹ᶜᶜᶜ(i, j, k, grid) * (δxᶜᵃᵃ(i, j, k, grid, correction_mass_flux, R.u) +
                                   δyᵃᶜᵃ(i, j, k, grid, correction_mass_flux, R.v) +
                                   δzᵃᵃᶜ(i, j, k, grid, correction_mass_flux, R.w))
    @inbounds ρ̂ = ifelse(ρ[i, j, k] == 0, one(eltype(ρ)), ρ[i, j, k])
    return @inbounds - ρᵈ[i, j, k] / ρ̂ * ∇_R
end

@kernel function _complete_transport_density_tendency!(Gᵗ, T, grid, R, ρᵈ, ρ, wβᵏ)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        G = Gᵗ[i, j, k] + correction_dry_density_tendency(i, j, k, grid, R, ρᵈ, ρ)
        Gᵗ[i, j, k] = G
        accumulate!(i, j, k, T, wβᵏ, G)
    end
end

@inline stage_accumulation(::Nothing, i, j, k) = false
@inline stage_accumulation(Tᵢ, i, j, k) = @inbounds Tᵢ[i, j, k]

@inline start_accumulators!(i, j, k, ::Nothing, T, wγᵏ, ΔY, wβᵏ, G) = assign!(i, j, k, T, wβᵏ, G)
@inline start_accumulators!(i, j, k, Tᵢ, T, wγᵏ, ΔY, wβᵏ, G) = accumulate!(i, j, k, T, wγᵏ, ΔY, wβᵏ, G)

@kernel function _assemble_transport_density_tendency!(Gᵗ, Tᵢ, T, ρᵈ, ρᵈⁿ, wβᵢ, wγᵢ, wγᵏ, wβᵏ)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        G = Gᵗ[i, j, k]
        ΔY = ρᵈ[i, j, k] - ρᵈⁿ[i, j, k]
        Gᵗ[i, j, k] = stage_accumulation(Tᵢ, i, j, k) + wγᵢ * ΔY + wβᵢ * G
        start_accumulators!(i, j, k, Tᵢ, T, wγᵏ, ΔY, wβᵏ, G)
    end
end

# The start state U⁰ = Uⁿ + Zᵢ adds the small Zᵢ to the state, as a stage update does, so it takes
# the time stepper's round-off treatment. Its field numbers follow those of the stage updates
# (`scalar_substep!`), so the two draw different random numbers in the same stage.
@inline function start_state_rounding_key(ts::MultirateInfinitesimalStep, model, name)
    names = keys(prognostic_fields(model))
    field_number = length(names) + name_position(name, names)
    return rounding_key(ts.rounding, model.clock.iteration, model.clock.stage, field_number)
end

# Whether a later stage reuses the increment ΔYᵢ = Yᵢ - Uⁿ of stage i.
reuses_stage_increment(tableau, i) =
    any(!iszero(tableau.α[k, i]) || !iszero(tableau.γ[k, i]) for k in i+1:number_of_stages(tableau))

# The round-off treatment of stage i's updates of the moisture, microphysical and tracer fields:
# the time stepper's for the last stage, whose result is Uⁿ⁺¹, and for every stage whose increment
# a later stage reuses, since what round to nearest loses from that increment is lost from Uⁿ⁺¹
# too. A stage that later stages use only through its tendency (every stage but the last of
# Wicker–Skamarock RK3) rounds to nearest.
function stage_rounding(ts::MultirateInfinitesimalStep, i)
    s = number_of_stages(ts.tableau)
    rounded = i == s || reuses_stage_increment(ts.tableau, i)
    return rounded ? ts.rounding : RoundToNearest()
end

# The acoustic prognostics keep the rounding errors of their intermediate stage states instead
# (`residual`), so the loop rounds to nearest in every stage but the last.
acoustic_loop_rounding(ts::MultirateInfinitesimalStep{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:RoundToNearest}, rounding) =
    RoundToNearest()

acoustic_loop_rounding(ts::MultirateInfinitesimalStep, rounding) =
    ts.stage[].index == number_of_stages(ts.tableau) ? ts.rounding : RoundToNearest()

pre_loop_assembly_names(::PreLoopScalarTendencies, model) = keys(prognostic_fields(model))
pre_loop_assembly_names(::PostLoopScalarTendencies, model) = acoustic_prognostic_names(model)

# Assemble the scalars' stage forcing after the loop. Their whole tendency is slow: the
# non-advective part in `Gⁿ` plus the advective part in the scalar's `fast_tendency` scratch.
assemble_post_loop_stage_forcing!(ts::MultirateInfinitesimalStep, model, Δt) =
    assemble_post_loop_stage_forcing!(ts.scalar_tendencies, ts, model, kernel_time_step(architecture(model.grid), model.grid, Δt))

assemble_post_loop_stage_forcing!(::PreLoopScalarTendencies, ts, model, Δt) = nothing

function assemble_post_loop_stage_forcing!(::PostLoopScalarTendencies, ts, model, Δt)
    complete_transport_density_tendency!(ts, model)
    deferred_names = deferred_advection_names(ts, model)
    # The others are assembled already (`complete_post_loop_scalar_tendencies!`).
    names = select_names(name -> name ∉ deferred_names, scalar_prognostic_names(model))
    assemble_scalar_forcings!(ts.storage, ts, model, Δt, names)
    start_scalar_mass_flux_sums!(ts.transport_mass_fluxes, ts, model)
    return nothing
end

function assemble_scalar_forcings!(::AccumulatorStorage, ts, model, Δt, names)
    foreach_name(names) do name
        split = PartitionedTendencySplit(fast_tendency_scratch(ts, unval(name)))
        assemble_stage_forcing!(ts, model, Δt, name, split)
    end
    return nothing
end

# With two registers the build has added the whole tendency to `Gⁿ`, and the scalars' update is all that reads
# their forcing after the loop: it adds the increment's part itself, in one pass over the fields instead of two.
# What is left to do is to clear the scalars' fluxes from the horizontal momentum tendencies (see
# `whole_scalar_tendencies`): no kernel computes a tendency on the last face of a bounded direction, which must
# stay zero, since over terrain the vertical momentum tendency interpolates from it.
function assemble_scalar_forcings!(::TwoRegisterStorage, ts, model, Δt, names)
    for G in (ts.Gⁿ.ρu, ts.Gⁿ.ρv)
        @apply_regionally fill!(parent(G), 0)
    end
    return nothing
end

scalar_stage_forcing(ts::MultirateInfinitesimalStep, model, name) =
    scalar_stage_forcing(ts.scalar_tendencies, ts.storage, ts, model, name)

scalar_stage_forcing(scalar_tendencies, storage, ts, model, name) = ts.Gⁿ[name]
scalar_stage_forcing(::PostLoopScalarTendencies, ::TwoRegisterStorage, ts, model, name) =
    with_increment_forcing(ts.Gⁿ[name], ts, model, name)

# The post-loop scalars whose advective tendency has no field of its own (see
# `fast_tendency_storage`): the build left it out, and it is built and assembled one scalar at a
# time, in scratch they share.
deferred_advection_names(ts::MultirateInfinitesimalStep, model) =
    deferred_advection_names(ts.scalar_tendencies, ts.fast_tendency, model)

deferred_advection_names(scalar_tendencies, fast_tendency, model) = ()

deferred_advection_names(::PostLoopScalarTendencies, fast_tendency::NamedTuple, model) =
    select_names(name -> !haskey(fast_tendency, name), scalar_prognostic_names(model))

# Build the advective tendency of each of those scalars, as the build would have, and assemble its
# stage forcing, before the next one's is built in the same scratch. This follows the
# microphysical sources and the `TendencyCallsite` callbacks, which complete the non-advective part
# in `Gⁿ` that the assembly adds the advective part to, in that order whichever way it was built.
# The tracers still hold their specific values, which the advection reads and the assembly does not:
# these scalars' increments are stored (`stage_increment_source`).
function complete_post_loop_scalar_tendencies!(ts::MultirateInfinitesimalStep, model, Δt)
    names = deferred_advection_names(ts, model)
    isempty(names) && return nothing

    grid = model.grid
    Δt = kernel_time_step(architecture(grid), grid, Δt)
    C = ts.substepper.stage_end_moisture_content
    R = stage_correction_mass_fluxes(ts.transport_mass_fluxes, ts, model)
    scalars = specific_scalar_fields(model)

    foreach_name(names) do name_val
        name = unval(name_val)
        launch!(architecture(grid), grid, :xyz, _compute_scalar_advective_tendency!, C, grid, R,
                scalars[name], name_val, model.advection[name], model.dynamics, transport_velocities(model),
                model.microphysics, model.microphysical_fields)
        assemble_stage_forcing!(ts, model, Δt, name_val, TransientPartitionedTendencySplit(C))
    end

    return nothing
end

@kernel function _compute_scalar_advective_tendency!(C, grid, R, c, name, advection, dynamics, velocities,
                                                     microphysics, microphysical_fields)
    i, j, k = @index(Global, NTuple)
    @inbounds C[i, j, k] = stage_advective_tendency(i, j, k, grid, R, c, name, advection, dynamics, velocities,
                                                    microphysics, microphysical_fields)
end

# The advective tendency of a post-loop scalar in a stage whose correction has the mass flux `R`
# (see "Mass consistency of the recombined scalar fluxes" below), or none.
@inline stage_advective_tendency(i, j, k, grid, ::Nothing, c, name, advection, dynamics, velocities,
                                 microphysics, microphysical_fields) =
    scalar_advective_tendency(i, j, k, grid, c, name, advection, dynamics, velocities, microphysics, microphysical_fields)

@inline stage_advective_tendency(i, j, k, grid, R, c, name, advection, dynamics, velocities,
                                 microphysics, microphysical_fields) =
    mass_consistent_advective_tendency(i, j, k, grid, R, c, name, advection, dynamics, velocities,
                                       microphysics, microphysical_fields)

#####
##### The moisture's part of the loop's pressure with post-loop scalar tendencies
#####
##### The loop's pressure ramps with the stage forcing of the moisture and condensate densities, whose
##### own slow tendency Sᵢ is not in hand when the loop starts; the loop takes Sᵢ₋₁ in its place (see
##### the Compressible dynamics section of the documentation). Sᵢ₋₁ is kept in the scalar's
##### `fast_tendency` scratch, where the assembly leaves it (`keep_slow_tendency!`), or, for a
##### diagonal `β`, which has no such scratch, in a field of its own (`previous_scalar_tendency`).
##### The dilution of the moisture is paired with the dry air's share of the divergence of the mass
##### flux those tendencies carry (`transport_density_tendency`), which takes the same combination:
##### evaluated after each loop with the mass flux of the stage's correction, added to the
##### accumulators of later stages there, and predicting the next stage's.
#####

# The stage forcing of one post-loop scalar with the previous stage's slow tendency standing in
# for the stage's own, formed where it is read: `weight` times that tendency, plus the part that
# earlier stages contributed.
struct PredictedStageForcing{T, S, A, B} <: AbstractArray{T, 3}
    previous_tendency :: S # Sᵢ₋₁
    weight :: T            # βᵢᵢ / dᵢ
    first :: A             # stage 2: S₁; later stages: the forcing accumulated so far; `nothing` in stage 1
    first_weight :: T
    second :: B            # stage 2: ΔY₁; `nothing` otherwise
    second_weight :: T
end

Adapt.adapt_structure(to, G::PredictedStageForcing) =
    PredictedStageForcing(adapt(to, G.previous_tendency), adapt(to, G.weight), adapt(to, G.first),
                          adapt(to, G.first_weight), adapt(to, G.second), adapt(to, G.second_weight))

Base.size(G::PredictedStageForcing) = size(G.previous_tendency)

@inline weighted_term(::Nothing, w, i, j, k) = zero(w)
Base.@propagate_inbounds weighted_term(a, w, i, j, k) = w * a[i, j, k]

Base.@propagate_inbounds Base.getindex(G::PredictedStageForcing, i::Int, j::Int, k::Int) =
    G.weight * G.previous_tendency[i, j, k] + weighted_term(G.first, G.first_weight, i, j, k) +
    weighted_term(G.second, G.second_weight, i, j, k)

@inline CompressibleEquations.moisture_forcing(ts::MultirateInfinitesimalStep, model, name) =
    stage_moisture_forcing(ts.scalar_tendencies, ts, model, name)

@inline stage_moisture_forcing(::PostLoopScalarTendencies, ts::MultirateInfinitesimalStep, model, name) =
    predicted_stage_forcing(ts.storage, ts, model, name)

# The increments of the scalars are stored before the next stage starts (`store_stage_increment!`), so
# the accumulated forcing of stage i ≥ 3 is complete but for its own tendency when its loop starts.
@inline function predicted_stage_forcing(::AccumulatorStorage, ts, model, name)
    i = ts.stage[].index
    (; β, γ, d) = ts.tableau
    FT = eltype(model.grid)
    S = previous_scalar_tendency(ts, name)
    w = convert(FT, β[i, i] / d[i])

    i == 1 && return PredictedStageForcing(S, w, nothing, one(FT), nothing, one(FT))

    if i == 2
        Δt = kernel_time_step(architecture(model.grid), model.grid, ts.stage[].outer_Δt)
        return PredictedStageForcing(S, w, ts.accumulators[1].forcing[name], convert(FT, β[2, 1] / d[2]),
                                     ts.accumulators[1].offset[name], convert(FT, γ[2, 1] / (d[2] * Δt)))
    end

    return PredictedStageForcing(S, w, ts.accumulators[i - 2].forcing[name], one(FT), nothing, one(FT))
end

# With a diagonal `β` the stage applies its own tendency whole (βᵢᵢ = dᵢ), so the prediction is
# Sᵢ₋₁ plus the increment's part of the stage forcing, read where the scalars' update will read it
# after the loop (`increment_forcing`): nothing changes the scalars in between.
# A stage that no increment forces (every stage of Wicker–Skamarock RK3) takes Sᵢ₋₁ as it is.
@inline predicted_stage_forcing(::TwoRegisterStorage, ts, model, name) =
    with_increment_forcing(previous_scalar_tendency(ts, name), ts, model, name)

# The tendency `S` plus the increment's part of the current stage's forcing, summed where it is read
@inline function with_increment_forcing(S, ts, model, name)
    FT = eltype(model.grid)
    Δt = kernel_time_step(architecture(model.grid), model.grid, ts.stage[].outer_Δt)
    terms, weights = increment_forcing(stage_increment_source(model, name), ts, model, Δt, name)
    all(is_known_zero, weights) && return S
    return PredictedStageForcing(S, one(FT), WeightedSum(terms, weights), one(FT), nothing, one(FT))
end

#####
##### Mass consistency of the recombined scalar fluxes
#####
##### Each stage transports the scalars with the mass flux Fⱼ + Rⱼ, Rⱼ = Σₖ Ξⱼₖ Fₖ with
##### Ξ = β⁻¹ diag(d) - I, so that the recombined fluxes carry the stage's own, Σⱼ βᵢⱼ (Fⱼ + Rⱼ) = dᵢ Fᵢ,
##### as part of the slow tendency Sⱼ and through one reconstruction of the scalar
##### (`MassConsistentVelocity`); the reasoning is in the Compressible dynamics section of the
##### documentation. Fⱼ is the flux the tendencies were built with: the stage-entry total density
##### times the loop's transport velocity, of which adaptive implicit vertical advection leaves a
##### fraction to the implicit solve. That fraction is taken from the advection scheme of the
##### prognostic moisture and the velocity of the air, so a scalar with another vertical time
##### discretization, and one that sediments, is corrected exactly only where the vertical
##### advection is fully explicit.
#####

prepare_post_loop_scalar_tendencies!(ts::MultirateInfinitesimalStep, model) =
    combine_scalar_mass_fluxes!(ts.transport_mass_fluxes, ts, model)

combine_scalar_mass_fluxes!(::Nothing, ts, model) = nothing

# The sums Aₖ = Σⱼ Ξₖⱼ Fⱼ over the stages j completed so far are kept for the stages k ≥ 3 that
# follow, in `mass_fluxes[k - 2]`, and stage k completes its Rₖ over them with its own mass flux.
# The mass fluxes depend on the loop's transport velocity alone, so this precedes the post-loop
# build. Stage 1 (R₁ = 0) only has F₁ to keep, in the storage of A₃. Stage 2 forms its R₂ from F₁
# and F₂ where the build reads it (`SecondStageCorrectionMassFlux`), and starts the sums over F₁
# once the build is done (`start_scalar_mass_flux_sums!`).
combine_scalar_mass_fluxes!(correction, ts, model) = with_current_stage(combine_scalar_mass_fluxes!, ts, correction, ts, model)

function combine_scalar_mass_fluxes!(stage::Val{i}, correction, ts, model) where i
    i == 2 && return nothing
    grid = model.grid
    FT = eltype(grid)
    weights = correction.weights
    ks = later_stages(Val(max(i, 2)), static_number_of_stages(ts))
    Ξᵢᵢ = convert(FT, weights[i, i])
    Ξₖᵢ = map(k -> convert(FT, weights[k, i]), ks)
    foreach_name(combine_scalar_mass_flux!, keys(mass_flux_directions), stage, ks, Ξᵢᵢ, Ξₖᵢ, correction.mass_fluxes, model)
    return nothing
end

function combine_scalar_mass_flux!(::Val{name}, ::Val{i}, ks, Ξᵢᵢ, Ξₖᵢ, mass_fluxes, model) where {name, i}
    grid = model.grid
    arch = architecture(grid)
    direction = mass_flux_directions[name]
    parameters = mass_flux_parameters(grid, direction)
    (; advection, ρ, U) = scalar_mass_flux_arguments(model)

    if i == 1
        launch!(arch, grid, parameters, _store_scalar_mass_flux!, mass_fluxes[1][name], grid, direction, advection, ρ, U)
    else
        A = map(k -> mass_fluxes[k - 2][name], ks)
        launch!(arch, grid, parameters, _combine_scalar_mass_fluxes!,
                mass_fluxes[i - 2][name], A, grid, direction, advection, ρ, U, Ξᵢᵢ, Ξₖᵢ)
    end

    return nothing
end

start_scalar_mass_flux_sums!(::Nothing, ts, model) = nothing

# After stage 2's build: Aₖ = Ξₖ₁ F₁ + Ξₖ₂ F₂ for the stages k ≥ 3.
function start_scalar_mass_flux_sums!(correction, ts, model)
    ts.stage[].index == 2 || return nothing
    grid = model.grid
    FT = eltype(grid)
    (; weights, mass_fluxes) = correction
    (; advection, ρ, U) = scalar_mass_flux_arguments(model)

    ks = later_stages(Val(2), static_number_of_stages(ts))
    Ξₖ₁ = map(k -> convert(FT, weights[k, 1]), ks)
    Ξₖ₂ = map(k -> convert(FT, weights[k, 2]), ks)

    foreach_name(keys(mass_flux_directions)) do name_val
        name = unval(name_val)
        direction = mass_flux_directions[name]
        A = map(k -> mass_fluxes[k - 2][name], ks)
        launch!(architecture(grid), grid, mass_flux_parameters(grid, direction), _start_scalar_mass_flux_sums!,
                A, mass_fluxes[1][name], grid, direction, advection, ρ, U, Ξₖ₁, Ξₖ₂)
    end

    return nothing
end

const mass_flux_directions = (u = Val(:x), v = Val(:y), w = Val(:z))

# What the scalars' mass flux is formed from (see `scalar_mass_flux`).
function scalar_mass_flux_arguments(model)
    moisture_name = moisture_prognostic_name(model.microphysics)
    return (advection = field_advection_scheme(model.advection, moisture_name),
            ρ = total_density(model.dynamics),
            U = transport_velocities(model))
end

# The mass flux Rᵢ of stage i's correction, i ≥ 2, as the post-loop build reads it.
function correction_mass_fluxes(correction, ts, model)
    i = ts.stage[].index
    i == 2 || return correction.mass_fluxes[i - 2]
    FT = eltype(model.grid)
    (; weights, mass_fluxes) = correction
    (; advection, ρ, U) = scalar_mass_flux_arguments(model)
    return map(mass_flux_directions, mass_fluxes[1]) do direction, F₁
        SecondStageCorrectionMassFlux(direction, advection, ρ, U, F₁, convert(FT, weights[2, 2]), convert(FT, weights[2, 1]))
    end
end

# The faces whose mass flux a cell's flux divergence reads: in the flux's own direction, both faces
# of every cell. The last is a halo point of the mass flux unless the direction is bounded. The
# kernels cover it, so the mass fluxes need no halo filled: the density and the velocity are valid
# there, where the scalars' advective tendencies read them.
function mass_flux_parameters(grid, ::Val{direction}) where direction
    dimension = direction === :x ? 1 : direction === :y ? 2 : 3
    faces = ntuple(3) do n
        N = size(grid, n)
        n == dimension && topology(grid, n) !== Flat ? N + 1 : N
    end
    return KernelParameters(faces, (0, 0, 0))
end

# The area-weighted mass flux that carries the scalars' explicit advective tendency, as `div_ρUc` forms it.
@inline scalar_mass_flux(i, j, k, grid, ::Val{:x}, advection, ρ, U) =
    @inbounds Axᶠᶜᶜ(i, j, k, grid) * ℑxᶠᵃᵃ(i, j, k, grid, ρ) * U.u[i, j, k]

@inline scalar_mass_flux(i, j, k, grid, ::Val{:y}, advection, ρ, U) =
    @inbounds Ayᶜᶠᶜ(i, j, k, grid) * ℑyᵃᶠᵃ(i, j, k, grid, ρ) * U.v[i, j, k]

@inline scalar_mass_flux(i, j, k, grid, ::Val{:z}, advection, ρ, U) =
    @inbounds Azᶜᶜᶠ(i, j, k, grid) * ℑzᵃᵃᶠ(i, j, k, grid, ρ) *
              explicit_vertical_velocity(i, j, k, grid, advection, U.w)

# The part of the vertical velocity `w` that `advection` transports explicitly.
@inline explicit_vertical_velocity(i, j, k, grid, ::Nothing, w) = @inbounds w[i, j, k]

@inline explicit_vertical_velocity(i, j, k, grid, advection, w) =
    explicit_vertical_velocityᶜᶜᶠ(i, j, k, grid, OceananigansTimeSteppers.time_discretization(vertical_scheme(advection)), w)

# R₂ = Ξ₂₂ F₂ + Ξ₂₁ F₁ in one direction, evaluated where it is read from the stored F₁ and the
# state F₂ is formed from. Stored, it would need a field of its own next to the sums that stage 2
# starts for every later stage.
struct SecondStageCorrectionMassFlux{D, A, R, V, F, T}
    direction :: D
    advection :: A
    density :: R
    velocities :: V
    first_mass_flux :: F # F₁
    weight :: T          # Ξ₂₂
    first_weight :: T    # Ξ₂₁
end

Adapt.adapt_structure(to, R::SecondStageCorrectionMassFlux) =
    SecondStageCorrectionMassFlux(R.direction, adapt(to, R.advection), adapt(to, R.density), adapt(to, R.velocities),
                                  adapt(to, R.first_mass_flux), adapt(to, R.weight), adapt(to, R.first_weight))

@inline correction_mass_flux(i, j, k, grid, R) = @inbounds R[i, j, k]

@inline function correction_mass_flux(i, j, k, grid, R::SecondStageCorrectionMassFlux)
    F₂ = scalar_mass_flux(i, j, k, grid, R.direction, R.advection, R.density, R.velocities)
    return R.weight * F₂ + R.first_weight * @inbounds R.first_mass_flux[i, j, k]
end

@kernel function _store_scalar_mass_flux!(F₁, grid, direction, advection, ρ, U)
    i, j, k = @index(Global, NTuple)
    @inbounds F₁[i, j, k] = scalar_mass_flux(i, j, k, grid, direction, advection, ρ, U)
end

# Aₖ = Ξₖ₁ F₁ + Ξₖ₂ F₂ for the stages k ≥ 3. The first of them is written over F₁.
@kernel function _start_scalar_mass_flux_sums!(A, F₁, grid, direction, advection, ρ, U, Ξₖ₁, Ξₖ₂)
    i, j, k = @index(Global, NTuple)
    F₂ = scalar_mass_flux(i, j, k, grid, direction, advection, ρ, U)
    combine!(i, j, k, A, Ξₖ₁, Ξₖ₂, @inbounds(F₁[i, j, k]), F₂)
end

# Rᵢ = Ξᵢᵢ Fᵢ + Σⱼ Ξᵢⱼ Fⱼ with the sum over the earlier stages j < i, which it is written over,
# and Fᵢ added to the sums of the later stages.
@kernel function _combine_scalar_mass_fluxes!(Rᵢ, A, grid, direction, advection, ρ, U, Ξᵢᵢ, Ξₖᵢ)
    i, j, k = @index(Global, NTuple)
    F = scalar_mass_flux(i, j, k, grid, direction, advection, ρ, U)
    @inbounds Rᵢ[i, j, k] = Ξᵢᵢ * F + Rᵢ[i, j, k]
    accumulate!(i, j, k, A, Ξₖᵢ, F)
end

# The post-loop build adds the non-advective part of each scalar's tendency to `Gⁿ` and writes the
# advective part to the scalar's `fast_tendency` scratch (see `assemble_post_loop_stage_forcing!`),
# transported with the stage's mass-flux correction where it has one: every stage but the first of
# a coefficient set whose `β` is not diagonal.
#
# A coefficient set with a diagonal `β` recombines no tendency (`TwoRegisterStorage`), so its build adds
# the whole tendency to `Gⁿ`, as that of `AcousticRungeKutta3` does, with the stage's own mass flux
# alone: its correction has none (R = 0). The moisture and condensate tendencies are then copied for
# the next stage's loop before the assembly adds the increments' part of the stage forcing to them
# (`keep_previous_scalar_tendencies!`).
post_loop_scalar_tendency_kernel(ts::MultirateInfinitesimalStep, model) =
    post_loop_scalar_tendency_kernel(ts.storage, ts, model)

post_loop_scalar_tendency_kernel(::TwoRegisterStorage, ts, model) =
    whole_scalar_tendencies(child_architecture(model.grid), ts, model)

whole_scalar_tendencies(::ReactantState, ts, model) = add_scalar_tendency! # face fluxes are not timed there

# The loop has used up the momentum tendencies, and `update_state!` builds them anew, so their fields hold the
# scalars' fluxes in between; `assemble_scalar_forcings!` clears them. Over terrain, the loop's predictors,
# which every substep writes before it reads them, hold the horizontal mass fluxes of the air.
function whole_scalar_tendencies(arch, ts, model)
    (; ρu, ρv, ρw) = ts.Gⁿ
    (; density_predictor, density_potential_temperature_predictor) = ts.substepper
    storage = model.dynamics isa TerrainCompressibleDynamics ?
              (x = density_predictor, y = density_potential_temperature_predictor) : nothing
    return face_flux_scalar_tendencies(model, (x = ρu, y = ρv, z = ρw), storage)
end

# A build of the scalar tendencies that computes the mass fluxes of each bounds-preserving scalar once per face,
# into `fluxes`, and adds the whole tendency to `Gⁿ`. Implemented in `Breeze.Advection`.
struct FaceFluxScalarTendencies{F, M}
    fluxes :: F
    air_mass_fluxes :: M # horizontal
end

function face_flux_scalar_tendencies end

post_loop_scalar_tendency_kernel(::AccumulatorStorage, ts, model) =
    post_loop_scalar_tendency_kernel(ts.transport_mass_fluxes, ts, model)

post_loop_scalar_tendency_kernel(::Nothing, ts, model) = SplitScalarTendencies(ts.fast_tendency)

function post_loop_scalar_tendency_kernel(correction, ts, model)
    split = SplitScalarTendencies(ts.fast_tendency)
    R = stage_correction_mass_fluxes(correction, ts, model)
    isnothing(R) && return split # R₁ = 0
    return MassConsistentScalarTendencies(split, R)
end

# `SplitScalarTendencies` with each scalar transported by the stage's mass flux plus its correction's.
struct MassConsistentScalarTendencies{S, R}
    split :: S      # where the two parts go
    mass_flux :: R  # Rᵢ, the mass flux of the stage's correction
end

AtmosphereModels.launch_scalar_tendency!(kernel::MassConsistentScalarTendencies, arch, grid, name, Gc, args) =
    launch_mass_consistent_scalar_tendency!(advective_tendency_storage(kernel.split, name), kernel, arch, grid, Gc, args)

launch_mass_consistent_scalar_tendency!(C, kernel, arch, grid, Gc, args) =
    launch!(arch, grid, :xyz, _add_mass_consistent_scalar_tendency!, Gc, C, grid, kernel.mass_flux, args)

# A scalar with no storage for its advective part gets the non-advective part alone, as the split does.
launch_mass_consistent_scalar_tendency!(::Nothing, kernel, arch, grid, Gc, args) =
    launch_split_scalar_tendency!(nothing, arch, grid, Gc, args)

@kernel function _add_mass_consistent_scalar_tendency!(Gc, C, grid, R, args)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        C[i, j, k] = mass_consistent_advective_tendency(i, j, k, grid, R, args...)
        Gc[i, j, k] += nonadvective_scalar_tendency(i, j, k, grid, args...)
    end
end

# `AtmosphereModels.scalar_advective_tendency` with the mass flux `R` added to the one the
# velocities carry.
@inline function mass_consistent_advective_tendency(i, j, k, grid, R, c, name, advection, dynamics, velocities,
                                                    microphysics, microphysical_fields)
    Uᵖ = microphysical_velocities(microphysics, microphysical_fields, name)
    Uᵗ = sum_of_velocities(velocities, Uᵖ)
    ρ = total_density(dynamics)
    U = (u = MassConsistentVelocity(Val(:x), Uᵗ.u, R.u, ρ, grid, nothing),
         v = MassConsistentVelocity(Val(:y), Uᵗ.v, R.v, ρ, grid, nothing),
         w = MassConsistentVelocity(Val(:z), Uᵗ.w, R.w, ρ, grid, advection))
    return - div_ρUc(i, j, k, grid, advection, ρ, U, c)
end

# The same, taking the argument list of `AtmosphereModels.scalar_tendency` after `R`.
@inline mass_consistent_advective_tendency(i, j, k, grid, R, c, id, name, c_forcing, advection, dynamics, formulation,
                                           constants, specific_prognostic_moisture, velocities, microphysics,
                                           microphysical_fields, args...) =
    mass_consistent_advective_tendency(i, j, k, grid, R, c, name, advection, dynamics, velocities,
                                       microphysics, microphysical_fields)

# One component of the velocity whose mass flux is that of `velocity` plus the area-weighted mass
# flux `mass_flux` of a stage's correction, formed where the advection operator reads it, so the
# operator carries both with one reconstruction of the scalar. The vertical component is the
# explicitly transported one: the fraction of `velocity` that `advection` transports explicitly,
# as the mass fluxes of the correction are (`scalar_mass_flux`), plus the correction's, which the
# operator takes as it is (`explicit_vertical_velocityᶜᶜᶠ`).
struct MassConsistentVelocity{D, U, R, P, G, A}
    direction :: D
    velocity :: U
    mass_flux :: R
    density :: P
    grid :: G
    advection :: A # the scheme whose explicit fraction scales the vertical velocity; `nothing` in the horizontal
end

Adapt.adapt_structure(to, u::MassConsistentVelocity) =
    MassConsistentVelocity(u.direction, adapt(to, u.velocity), adapt(to, u.mass_flux), adapt(to, u.density),
                           adapt(to, u.grid), adapt(to, u.advection))

const MCV = MassConsistentVelocity

# The velocity that the area-weighted mass flux `R` is at density `ρᶠ` through the area `A`. Where
# there is no mass there is no mass flux, and no velocity.
@inline function mass_flux_velocity(R, A, ρᶠ)
    Aρ = A * ρᶠ
    return R / ifelse(Aρ == 0, one(Aρ), Aρ)
end

@inline Base.getindex(u::MCV{Val{:x}}, i, j, k) =
    @inbounds u.velocity[i, j, k] + mass_flux_velocity(correction_mass_flux(i, j, k, u.grid, u.mass_flux),
                                                       Axᶠᶜᶜ(i, j, k, u.grid), ℑxᶠᵃᵃ(i, j, k, u.grid, u.density))

@inline Base.getindex(v::MCV{Val{:y}}, i, j, k) =
    @inbounds v.velocity[i, j, k] + mass_flux_velocity(correction_mass_flux(i, j, k, v.grid, v.mass_flux),
                                                       Ayᶜᶠᶜ(i, j, k, v.grid), ℑyᵃᶠᵃ(i, j, k, v.grid, v.density))

@inline Base.getindex(w::MCV{Val{:z}}, i, j, k) =
    @inbounds explicit_vertical_velocity(i, j, k, w.grid, w.advection, w.velocity) +
              mass_flux_velocity(correction_mass_flux(i, j, k, w.grid, w.mass_flux),
                                 Azᶜᶜᶠ(i, j, k, w.grid), ℑzᵃᵃᶠ(i, j, k, w.grid, w.density))

# The vertical component is already the explicitly transported velocity.
@inline AtmosphereModels.explicit_vertical_velocityᶜᶜᶠ(i, j, k, grid, ::AdaptiveVerticallyImplicitDiscretization, w::MCV) = @inbounds w[i, j, k]

# The microphysical sources are added between that build and the assembly. Sinks are budgeted
# against what the stage start and every other tendency leave of a species, advection and
# sedimentation included, so the microphysics is handed whatever of the scalars' advective
# tendencies `Gⁿ` does not hold by then:
#
#   - Pre-loop, `update_state!` has built the whole tendency into `Gⁿ`: nothing.
#   - Post-loop with `TwoRegisterStorage`, the build has added
#     the whole tendency to `Gⁿ` (`add_scalar_tendency!`): nothing. The fields that keep the
#     tendencies of the stage before (`previous_scalar_tendency`) are not part of this stage's.
#   - Post-loop with `AccumulatorStorage`, the build has written each scalar's advective tendency,
#     with the stage's mass-flux correction, to its `fast_tendency` scratch, and `Gⁿ` holds none
#     of it: the scratch.
AtmosphereModels.separate_stage_tendencies(ts::MultirateInfinitesimalStep, model) =
    separate_stage_tendencies(ts.scalar_tendencies, ts.storage, ts)

separate_stage_tendencies(::PreLoopScalarTendencies, storage, ts) = nothing
separate_stage_tendencies(::PostLoopScalarTendencies, ::TwoRegisterStorage, ts) = nothing
separate_stage_tendencies(::PostLoopScalarTendencies, ::AccumulatorStorage, ts) = ts.fast_tendency

# Assemble one field's start state and forcing, its tendency split into fast and slow parts by `split`.
assemble_stage_forcing!(ts::MultirateInfinitesimalStep, model, Δt, name, split) =
    assemble_stage_forcing!(ts.storage, ts, model, Δt, name, split)

#####
##### Stage assembly with two registers
#####
##### Every stage applies its own slow tendency alone, βᵢᵢ / dᵢ = 1, so the stage forcing is the full
##### tendency plus the increment's part, G = Gᵢ + wᵢ ΔYᵢ₋₁ with wᵢ = γᵢ,ᵢ₋₁ / (dᵢ Δt), and the start
##### state is Uⁿ + αᵢ,ᵢ₋₁ ΔYᵢ₋₁, with ΔYᵢ₋₁ read from the prognostic field (`StateIncrement`).
#####

@kernel function _assemble_increment_forcing!(G, grid, split, terms, weights)
    i, j, k = @index(Global, NTuple)
    @inbounds G[i, j, k] = full_tendency(i, j, k, grid, split, G) + weighted_sum(i, j, k, terms, weights)
end

function assemble_stage_forcing!(::TwoRegisterStorage, ts, model, Δt, ::Val{name}, split) where name
    grid = model.grid
    G = ts.Gⁿ[name]
    terms, weights = increment_forcing(stage_increment_source(model, name), ts, model, Δt, name)

    # Nothing to do in stage 1, nor in any stage of Wicker–Skamarock RK3
    all(is_known_zero, weights) && return nothing

    coverage = stage_assembly_coverage(model)
    @apply_regionally launch_stage_kernel!(grid, coverage, G, _assemble_increment_forcing!, G, grid, split, terms, weights)

    return nothing
end

# The increment ΔYᵢ₋₁ of the stage before the current one, read from the prognostic field.
@inline prognostic_increment(source::IncrementFromState, ts, model, name) =
    StateIncrement(source.u, ts.Uⁿ[name], stage_residual(ts.residual, model, name))

# Whether a stage weight is known to be zero or one, so its term or scaling can be skipped. A
# weight that holds a traced value (Reactant) is not known, and its term is applied as is.
is_known_zero(w) = iszero(w)
is_known_one(w) = isone(w)

# Whether stage `i` can have an increment forcing term (`γ[i, i - 1]`).
has_increment_forcing(i::Integer, tableau) = i > 1

# The increment ΔYᵢ₋₁ that forces field `name` in the current stage and its weight wᵢ,ᵢ₋₁, as a
# tuple of terms and a tuple of weights.
@inline function increment_forcing(source, ts, model, Δt, name)
    i = ts.stage[].index
    has_increment_forcing(i, ts.tableau) || return (), ()
    return (prognostic_increment(source, ts, model, name),), (increment_forcing_weight(ts.tableau, i) / Δt,)
end

store_stage_increment!(::TwoRegisterStorage, ts, model, i, Δt) = nothing

#####
##### Stage assembly with accumulators
#####

assemble_stage_forcing!(::AccumulatorStorage, ts, model, Δt, name, split) =
    with_current_stage(assemble_stage_forcing!, ts, ts, model, Δt, name, split)

function assemble_stage_forcing!(::Val{i}, ts, model, Δt, ::Val{name}, split) where {i, name}
    (; α, β, γ, d) = ts.tableau
    s = static_number_of_stages(ts)
    grid = model.grid
    arch = architecture(grid)

    wᵢ = β[i, i] / d[i] - 1
    ks = later_stages(Val(max(i, 2)), s)

    G = ts.Gⁿ[name]
    Uⁿ = ts.Uⁿ[name]
    source = stage_increment_source(model, name)
    F = accumulator_fields(ts, name, ks, :forcing)
    parameters = stage_assembly_parameters(model, G)
    residual = stage_residual(ts.residual, model, name)

    if i == 1
        launch!(arch, grid, parameters, _first_multirate_stage!, G, grid, split, wᵢ,
                ts.accumulators[1].forcing[name])
    elseif i == 2
        ΔY₁ = ts.accumulators[1].offset[name]
        launch!(arch, grid, parameters, _second_multirate_stage!, G, grid, Uⁿ, ΔY₁, source, split, wᵢ,
                β[2, 1] / d[2], γ[2, 1] / (d[2] * Δt), F,
                forcing_weights(β, d, 1, ks), increment_weights(γ, d, Δt, 1, ks),
                forcing_weights(β, d, 2, ks), residual)
    elseif i == 3
        F₃ = ts.accumulators[1].forcing[name]
        Z₃ = ts.accumulators[1].offset[name]
        Z = accumulator_fields(ts, name, ks, :offset)
        launch!(arch, grid, parameters, _third_multirate_stage!, G, grid, Uⁿ, source, split, wᵢ,
                F₃, Z₃, γ[3, 2] / (d[3] * Δt), α[3, 1], α[3, 2], F, Z,
                increment_weights(γ, d, Δt, 2, ks), forcing_weights(β, d, 3, ks),
                offset_weights(α, 1, ks), offset_weights(α, 2, ks), residual)
    else
        Fᵢ = ts.accumulators[i - 2].forcing[name]
        Zᵢ = ts.accumulators[i - 2].offset[name]
        Z = accumulator_fields(ts, name, ks, :offset)
        launch!(arch, grid, parameters, _later_multirate_stage!, G, grid, Uⁿ, source, split, wᵢ,
                Fᵢ, Zᵢ, γ[i, i - 1] / (d[i] * Δt), α[i, i - 1], F, Z,
                increment_weights(γ, d, Δt, i - 1, ks), forcing_weights(β, d, i, ks),
                offset_weights(α, i - 1, ks), residual)
    end

    return nothing
end

# Form the increments of the acoustic prognostics in the next stage's assembly, which reads `Uⁿ`
# anyway, instead of storing them when a stage completes. Off, every field's increment is stored.
# A time stepper reads the switch when it is constructed: its storage depends on it
# (`stage_accumulators`).
const fold_stage_increments = Ref(true)

# The increment ΔYᵢ₋₁ = Yᵢ₋₁ - Uⁿ of every field is that of the state `update_state!` leaves after
# stage i - 1: the state the next slow tendencies are evaluated at, with the negative-moisture
# correction of the moisture and microphysical fields. The acoustic prognostics still hold that
# state when the next stage is assembled, so the assembly forms their increment. Those of the other
# fields are stored once `update_state!` has run (`store_stage_increment!`): with post-loop scalar
# tendencies the loop's pressure needs their part of the stage forcing before the loop
# (`PredictedStageForcing`).
@inline stage_increment_source(model, name) = stage_increment_source(model.timestepper.storage, model, name)

@inline function stage_increment_source(storage, model, name)
    folded = model.timestepper.fold_stage_increments && name ∈ acoustic_prognostic_names(model)
    return folded ? IncrementFromState(prognostic_fields(model)[name]) : StoredIncrement()
end

# With two registers there is nowhere to store an increment: every field forms its own from the
# prognostic field, which holds the state `update_state!` left until the stage updates it.
@inline stage_increment_source(::TwoRegisterStorage, model, name) = IncrementFromState(prognostic_fields(model)[name])

# Fold the increment ΔYᵢ = Yᵢ - Uⁿ of the stage just completed into the later stages' accumulators,
# with Yᵢ the state `update_state!` has left.
store_stage_increment!(ts::MultirateInfinitesimalStep, model, i, Δt) =
    store_stage_increment!(ts.storage, ts, model, i, kernel_time_step(architecture(model.grid), model.grid, Δt))

store_stage_increment!(::AccumulatorStorage, ts, model, i, Δt) =
    with_index(store_stage_increments!, i, static_number_of_stages(ts), ts, model, Δt)

store_stage_increments!(stage, ts, model, Δt) =
    foreach_name(store_stage_increment!, keys(prognostic_fields(model)), stage, ts, model, Δt)

function store_stage_increment!(::Val{name}, ::Val{i}, ts, model, Δt) where {name, i}
    stage_increment_source(model, name) isa StoredIncrement || return nothing
    (; α, γ, d) = ts.tableau
    s = static_number_of_stages(ts)
    grid = model.grid
    arch = architecture(grid)
    ks = later_stages(Val(max(i, 2)), s)
    u = prognostic_fields(model)[name]
    Uⁿ = ts.Uⁿ[name]
    parameters = stage_assembly_parameters(model, u)
    residual = stage_residual(ts.residual, model, name)

    if i == 1
        launch!(arch, grid, parameters, _store_first_increment!,
                ts.accumulators[1].offset[name], u, Uⁿ, residual)
    elseif i == 2
        # Stage 3's offset holds the raw ΔY₁, and the offsets of stages 4 to s are first written here.
        later = later_stages(Val(3), s)
        launch!(arch, grid, parameters, _accumulate_second_increment!,
                accumulator_fields(ts, name, ks, :forcing), ts.accumulators[1].offset[name],
                accumulator_fields(ts, name, later, :offset), u, Uⁿ,
                increment_weights(γ, d, Δt, 2, ks), α[3, 1], α[3, 2],
                offset_weights(α, 1, later), offset_weights(α, 2, later), residual)
    else
        launch!(arch, grid, parameters, _accumulate_increment!,
                accumulator_fields(ts, name, ks, :forcing), accumulator_fields(ts, name, ks, :offset),
                u, Uⁿ, increment_weights(γ, d, Δt, i, ks), offset_weights(α, i, ks), residual)
    end

    return nothing
end

# One kernel pass over the points the stages read, rather than a broadcast over the parent arrays.
function store_outer_step_state!(ts::MultirateInfinitesimalStep, model)
    grid = model.grid
    coverage = stage_assembly_coverage(model)
    map(ts.Uⁿ, prognostic_fields(model)) do uⁿ, u
        @apply_regionally launch_stage_kernel!(grid, coverage, u, _store_outer_step_state!, uⁿ, u)
    end
    return nothing
end

#####
##### Multi-region grids
#####
##### The time stepper and everything it forms where it is read reach launches that run region by
##### region. Only the two-register layout is launched that way (`validate_stage_storage`).
#####

@regional MultirateInfinitesimalStep
@regional StageStartState
@regional StartStateResidual
@regional StateIncrement
@regional WeightedSum
@regional PredictedStageForcing
@regional IncrementFromState
@regional FastSlowTendencySplit
@regional FaceFluxScalarTendencies

#####
##### Time stepping
#####

# Pre-loop microphysics needs the actual step size for its relaxation and sink budgets.
# The preceding step refreshes the state but leaves this tendency build to the next step.
defer_first_stage_tendencies(ts::MultirateInfinitesimalStep) = ts.scalar_tendencies isa PreLoopScalarTendencies

prepare_first_time_step!(model::MultirateAcousticModel, Δt) = prepare_multirate_step!(model, Δt, [])

function prepare_multirate_step!(model, Δt, callbacks)
    set_multirate_stage!(model.timestepper, 1, Δt)
    return maybe_prepare_first_time_step!(model, Δt, callbacks)
end

function OceananigansTimeSteppers.time_step!(model::MultirateAcousticModel, Δt; callbacks=[])

    prepare_multirate_step!(model, Δt, callbacks)

    ts = model.timestepper
    (; c, d) = ts.tableau
    s = length(d)
    tⁿ⁺¹ = next_time(model.clock, Δt)

    store_outer_step_state!(ts, model)
    store_step_start_state!(ts.step_start, model)
    freeze_linearization_state!(ts.substepper, model)

    for i in 1:s
        acoustic_rk3_substep!(model, Δt, d[i], stage_rounding(ts, i), callbacks)

        if i < s
            set_multirate_stage!(ts, i + 1, Δt)
            Δc = i == 1 ? c[1] : c[i] - c[i-1]
            tick_stage!(model.clock, Δc * Δt)
            update_state!(model, callbacks; compute_tendencies = true)
            # After `update_state!`, so that the increments are those of the state it leaves,
            # with its negative-moisture correction (see `stage_increment_source`).
            store_stage_increment!(ts, model, i, Δt)
            cache_transport_velocity!(model)
        end
    end

    set_multirate_stage!(ts, 1, Δt)
    complete_acoustic_time_step!(model, Δt, tⁿ⁺¹, callbacks)

    return nothing
end
