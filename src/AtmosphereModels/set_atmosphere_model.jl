using Oceananigans.Fields: Fields, set!, ZeroField
using Oceananigans.BoundaryConditions: fill_halo_regions!
# TODO: Oceananigans should make these public and move them out of the ocean model module
using Oceananigans.Models.HydrostaticFreeSurfaceModels: intrinsic_coordinate_grid,
                                                        set_from_extrinsic_velocities!
using Oceananigans.TimeSteppers: update_state!
using Oceananigans.TurbulenceClosures: initialize_closure_fields!

using .Diagnostics: SaturationSpecificHumidity

using ..Thermodynamics:
    MoistureMassFractions,
    mixture_gas_constant

move_to_front(names, name) = tuple(name, filter(n -> n != name, names)...)

function prioritize_names(names)
    # Priority order (first items applied last, so reverse order of priority):
    # 1. ρ (or ρᵈ) must be set first for compressible dynamics (density needed to weight moisture)
    # 2. Then velocities/momentum and moisture
    for n in (:w, :ρw, :v, :ρv, :u, :ρu, :qᵗ, :ρqᵗ, :qᵛ, :ρqᵛ, :qᵉ, :ρqᵉ, :ρᵈ, :ρ)
        if n ∈ names
            names = move_to_front(names, n)
        end
    end

    return names
end

const settable_thermodynamic_variables = (:ρθ, :θ, :ρθˡⁱ, :θˡⁱ, :ρs, :s, :T)
function set_thermodynamic_variable! end

#####
##### Velocity and momentum setting (extensible for kinematic models)
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Set the velocity component `name` (`:u`, `:v`, or `:w`) to `value`.
Also updates the corresponding momentum field.
"""
function set_velocity!(model::AtmosphereModel, name::Symbol, value)
    u = model.velocities[name]
    set!(u, value)
    ρ = continuity_density(model.dynamics)
    ϕ = model.momentum[Symbol(:ρ, name)]
    set!(ϕ, ρ * u)
    return nothing
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Set the momentum component `name` (`:ρu`, `:ρv`, or `:ρw`) to `value`.
"""
function set_momentum!(model::AtmosphereModel, name::Symbol, value)
    ρu = getproperty(model.momentum, name)
    set!(ρu, value)
    return nothing
end

#####
##### Horizontal vectors on grids whose intrinsic basis is rotated from (east, north)
#####

const horizontal_vector_names = (:u, :v, :ρu, :ρv)

# Set the pairs `u`, `v` and `ρu`, `ρv` in `kw` from their geographic (eastward, northward) components,
# rotated into the basis of the grid, as `set!` does for a `HydrostaticFreeSurfaceModel`. A component of
# a pair that is not given is zero, because each component of the grid mixes both geographic ones.
function set_geographic_vectors!(model, kw)
    if haskey(kw, :u) || haskey(kw, :v)
        set_from_extrinsic_velocities!(model.velocities, model.grid,
                                       get(kw, :u, ZeroField()), get(kw, :v, ZeroField()))

        ρ = continuity_density(model.dynamics)
        set!(model.momentum.ρu, ρ * model.velocities.u)
        set!(model.momentum.ρv, ρ * model.velocities.v)
    end

    if haskey(kw, :ρu) || haskey(kw, :ρv)
        momentum = (; u = model.momentum.ρu, v = model.momentum.ρv)
        set_from_extrinsic_velocities!(momentum, model.grid,
                                       get(kw, :ρu, ZeroField()), get(kw, :ρv, ZeroField()))
    end

    return nothing
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Mid-`set!` hook (run after density + moisture are set, before the thermodynamic variable and
velocities) that makes the dry density `ρᵈ` and the diagnosed total density `ρ` mutually consistent
and available to the phase-2 kernels. The two density-input modes need different computations:

- `total_density_given` (`:ρ`): the field holds the *total* ρ (placeholder); split it into the
  total-density field and back out `ρᵈ = ρ − Σρqˣ` (the moisture partial densities were already
  weighted by the total).
- `dry_density_given` (`:ρᵈ`): the field holds `ρᵈ`; recover the total `ρ = ρᵈ/qᵈ` (with
  `qᵈ = 1 − qᵗ`, taking the moisture into account) and (re)weight the moisture partial densities
  `ρqˣ = ρ·qˣ`.
- neither: diagnose `ρ = ρᵈ + Σρqˣ` from the existing fields.

No-op by default (single-density formulations like anelastic, where `total_density === continuity_density`);
`CompressibleModel` overrides it.
"""
establish_densities!(model, total_density_given, dry_density_given,
                     moisture_given=false, specific_moisture_given=false,
                     total_moisture_given=false,
                     specific_microphysical_names=()) = nothing

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Reconcile dry and total density after relative humidity has diagnosed specific vapor.

Relative humidity is evaluated only after the thermodynamic state is available, later than the
usual [`establish_densities!`](@ref) pass. Compressible dynamics overrides this hook to preserve a
supplied total density, or otherwise preserve dry density, while converting the diagnosed vapor
and any specifically supplied microphysical moments to total-density-weighted prognostics.
"""
establish_relative_humidity_densities!(model, total_density_given,
                                       specific_microphysical_names=()) = nothing

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Convert a specific microphysical variable name to its density-weighted counterpart.
For example, `:qᶜˡ` → `:ρqᶜˡ`, `:qʳ` → `:ρqʳ`, `:nᶜˡ` → `:ρnᶜˡ`, `:bᶠ` → `:ρbᶠ`.

Returns `nothing` if the name doesn't start with 'q', 'n', or 'b'. These are the mass,
number, and volume prefixes; the set matches [`settable_specific_microphysical_names`](@ref).
"""
function specific_to_density_weighted(name::Symbol)
    str = string(name)
    if startswith(str, "q") || startswith(str, "n") || startswith(str, "b")
        return Symbol("ρ" * str)
    else
        return nothing
    end
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return a tuple of specific (non-density-weighted) names that can be set
for the given microphysics scheme. These are derived from the prognostic
field names by removing the 'ρ' prefix.

For mass fields (e.g., `ρqᶜˡ` → `qᶜˡ`), number fields (e.g., `ρnᶜˡ` → `nᶜˡ`), and
volume fields (e.g., `ρbᶠ` → `bᶠ`).
"""
function settable_specific_microphysical_names(microphysics)
    prog_names = prognostic_field_names(microphysics)
    specific_names = Symbol[]
    for name in prog_names
        # Mass (ρq*), number (ρn*), and volume (ρb*) fields are all per-unit-mass
        # quantities, so stripping `ρ` gives a specific variable the user can set.
        # `ρbᶠ` has to be settable for P3: rime mass without a rime volume has no
        # defined rime density, so `consistent_rime_state` discards it, and a rimed
        # initial condition would be unreachable if only `qᶠ` could be set.
        str = string(name)
        if startswith(str, "ρq") || startswith(str, "ρn") || startswith(str, "ρb")
            push!(specific_names, Symbol(str[nextind(str, 1):end]))  # Remove 'ρ' prefix
        end
    end
    return Tuple(specific_names)
end

settable_specific_microphysical_names(::Nothing) = ()

function enforce_mass_conservation!(model::AtmosphereModel)
    FT = eltype(model.grid)
    Δt = one(FT)
    compute_pressure_correction!(model, Δt)
    make_pressure_correction!(model, Δt)
    update_state!(model, compute_tendencies=false)
    return nothing
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Set variables in an [`AtmosphereModel`](@ref).

# Keyword Arguments

Variables are set via keyword arguments. Supported variables include:

**Prognostic variables** (density-weighted):
- `ρ`/`ρᵈ`: total / dry density (compressible). `ρ` may also be set to
  [`HydrostaticallyBalancedDensity()`](@ref), which derives the density from the just-set `θˡⁱ`/`qᵛ`
  so the initial column is in discrete hydrostatic balance.
- `ρu`, `ρv`, `ρw`: momentum components
- `ρqᵉ`/`ρqᵛ`/`ρqᵗ`: moisture density (scheme-dependent)
- Prognostic microphysical variables
- Prognostic user-specified tracer fields

**Settable thermodynamic variables**:
- `T`: in-situ temperature
- `θ`: potential temperature
- `θˡⁱ`: liquid-ice potential temperature
- `s`: static energy
- `ρθ`: potential temperature density
- `ρθˡⁱ`: liquid-ice potential temperature density
- `ρs`: static energy density (for `StaticEnergyThermodynamics`)

**Diagnostic variables** (specific, i.e., per unit mass):
- `u`, `v`, `w`: velocity components (sets both velocity and momentum)
- On a grid whose basis is rotated from (east, north), such as a `YinYangGrid`, `u`, `v` and `ρu`, `ρv`
  are the geographic components, rotated into the basis of the grid, and a missing component of a
  pair is zero; `intrinsic_velocities = true` takes the components in the basis of the grid instead.
- `qᵗ`: total specific moisture (sets both specific and density-weighted moisture)
- `ℋ`: relative humidity (sets total moisture via `qᵗ = ℋ * qᵛ⁺`, where `qᵛ⁺` is the
  saturation specific humidity at the current temperature). Relative humidity is in
  the range [0, 1]. For models with saturation adjustment microphysics, `ℋ > 1` throws
  an error since the saturation adjustment would immediately reduce it to 1.

**Specific microphysical variables** (automatically converted to density-weighted):
- `qᶜˡ`: specific cloud liquid, sets `ρqᶜˡ = ρᵣ * qᶜˡ`
- `qʳ`: specific rain, sets `ρqʳ = ρᵣ * qʳ`
- `nᶜˡ`: specific cloud liquid number [1/kg], sets `ρnᶜˡ = ρᵣ * nᶜˡ`
- `nʳ`: specific rain number [1/kg], sets `ρnʳ = ρᵣ * nʳ`
- `bᶠ`: specific rime volume [m³/kg], sets `ρbᶠ = ρᵣ * bᶠ`. P3 needs this alongside `qᶠ`:
  rime mass with no rime volume has no defined rime density and is discarded.
- Other prognostic microphysical mass, number, and volume variables with the `ρ` prefix removed

!!! note "The meaning of `θ`"
    When using `set!(model, θ=...)`, the value is interpreted as the **liquid-ice
    potential temperature** ``θˡⁱ``.

# Options

- `enforce_mass_conservation`: If `true` (default), applies a pressure correction
  to ensure the velocity field satisfies the anelastic continuity equation. If `balancer` is also
  used, a final correction is applied after the balance.

- `compute_reference_state`: If `true` (default `false`), recompute the dynamics' hydrostatic
  reference state from the horizontal means of the just-set state (see [`set_to_mean!`](@ref)),
  before the mass-conservation correction. A no-op for dynamics without a reference state. Useful
  when initializing from an analysis whose mean profile should define the perturbation base state;
  otherwise the reference built at construction is preserved. For compressible dynamics, supply
  both a density and a thermodynamic variable in the same `set!` call, since the recomputation
  integrates the hydrostatic column from the model's current state.

- `balancer`: adiabatic (FV3 `na_init`) spin-up of the nonhydrostatic state, run in place after the
  rest of `set!` — equivalent to calling `balance_adiabatically!(model, balancer)`. `false`
  (default) does nothing; `true` uses `AdiabaticBalancer()` (auto step size); pass an
  [`AdiabaticBalancer`](@ref) to control `Δt`, `cycles`, `weight`,
  `with_moisture`, and (compressible) `time_stepping`. The balance runs on a stripped twin that
  shares all field memory with `model` (no second field set, no graft). Works for both
  `CompressibleDynamics` and `AnelasticDynamics`.
"""
function Fields.set!(model::AtmosphereModel; time=nothing, enforce_mass_conservation=true,
                     compute_reference_state=false, balancer=false, intrinsic_velocities=false, kw...)
    if !isnothing(time)
        model.clock.time = time
    end

    geographic_vectors = !intrinsic_velocities && intrinsic_coordinate_grid(model.grid)
    names = collect(keys(kw))
    geographic_vectors && filter!(name -> name ∉ horizontal_vector_names, names)

    # Density-input mode for compressible dynamics (no-op flags otherwise):
    #   `:ρ`  — TOTAL density ρ. Written into the dry-density field as a placeholder so the moisture
    #           branches weight partial densities by the total (ρqˣ = ρ·qˣ); `establish_densities!`
    #           then splits it into ρᵈ = ρ − Σρqˣ and the diagnosed total-density field.
    #   `:ρᵈ` — dry density directly. `establish_densities!` recovers the total ρ = ρᵈ/qᵈ from ρᵈ and
    #           the moisture, then (re)weights the moisture partial densities by the total.
    # `ρ = HydrostaticallyBalancedDensity(...)` is a *deferred* density: it depends on the
    # thermodynamic state, so it is skipped in phase 1 and computed at the end (after θ/qᵛ are set),
    # by integrating the hydrostatic column — not treated as a supplied total-density field here.
    balanced_density    = get(kw, :ρ, nothing)
    hydrostatic_balance = balanced_density isa HydrostaticallyBalancedDensity

    (:ρ ∈ names && :ρᵈ ∈ names) &&
        throw(ArgumentError("set! cannot set both total density ρ and dry density ρᵈ"))

    total_density_given = (:ρ ∈ names) && !hydrostatic_balance
    dry_density_given   = :ρᵈ ∈ names
    prioritized = prioritize_names(names)

    direct_moisture_input_names =
        filter(name -> name ∈ (:qᵗ, :ρqᵗ, :qᵛ, :ρqᵛ, :qᵉ, :ρqᵉ), names)
    moisture_input_names =
        filter(name -> name ∈ (:qᵗ, :ρqᵗ, :qᵛ, :ρqᵛ, :qᵉ, :ρqᵉ, :ℋ), names)
    length(moisture_input_names) ≤ 1 ||
        throw(ArgumentError("set! accepts only one moisture representation, got $moisture_input_names"))

    # TODO: support this. The two inputs form a fixed point rather than a contradiction:
    # ℋ → qᵛ needs the pressure, and the hydrostatic column solve needs qᵛ. An outer
    # iteration would resolve it — set qᵛ from ℋ at a dry-column pressure guess, run the
    # column solve, re-diagnose qᵛ from ℋ at the new p and T, and repeat. Moisture feeds
    # back on the column pressure weakly, so a couple of sweeps should converge. Until
    # that iteration and its convergence test exist, reject the combination rather than
    # silently returning a column whose humidity does not match the requested ℋ.
    relative_humidity_given = :ℋ ∈ names
    hydrostatic_balance && relative_humidity_given &&
        throw(ArgumentError("HydrostaticallyBalancedDensity cannot be combined with ℋ because " *
                            "the hydrostatic solve changes the pressure used to diagnose saturation"))

    moisture_given = !isempty(direct_moisture_input_names)
    specific_moisture_given = any(name -> name ∈ (:qᵗ, :qᵛ, :qᵉ), names)
    total_moisture_given = any(name -> name ∈ (:qᵗ, :ρqᵗ), names)

    settable_specific_names = settable_specific_microphysical_names(model.microphysics)
    specific_microphysical_names = Tuple(name for name in names if name ∈ settable_specific_names)

    # Whether the user is supplying the aerosol reservoir themselves, in which case the
    # distribution default must not overwrite it.
    aerosol_number_given = (:nᵃ ∈ names) || (:ρnᵃ ∈ names)

    for specific_name in specific_microphysical_names
        density_name = specific_to_density_weighted(specific_name)
        density_name ∈ names &&
            throw(ArgumentError("set! cannot set both $specific_name and $density_name"))
    end

    # Two-phase application. The thermodynamic variable (continuity-density-weighted: ρθ = ρᵈθ) and the
    # kinematic fields (momentum ρu = ρᵈu) read the dry density ρᵈ AND the total density ρ, so they
    # must run *after* `establish_densities!` has made the two mutually consistent. `:ℋ` is deferred
    # with them because it derives moisture from the saturation state, which needs the thermodynamic
    # variable. Everything else (density, moisture, microphysics, tracers) is set in phase 1.
    momentum_names = propertynames(model.momentum)
    is_phase_two(name) = name ∈ settable_thermodynamic_variables || name === :ℋ ||
                         name ∈ (:u, :v, :w) || name ∈ momentum_names

    # Per-kwarg dispatch, shared by both phases.
    function apply_set!(name, value)
        # Prognostic variables
        if name ∈ momentum_names
            set_momentum!(model, name, value)

        elseif name ∈ propertynames(model.tracers)
            c = getproperty(model.tracers, name)
            set!(c, value)

        elseif name ∈ (:ρqᵗ, :ρqᵛ, :ρqᵉ)
            set!(model.moisture_density, value)
            ρ = continuity_density(model.dynamics)
            qᵛᵉ = specific_prognostic_moisture(model)
            set!(qᵛᵉ, model.moisture_density / ρ)

        elseif name ∈ prognostic_field_names(model.microphysics)
            μ = getproperty(model.microphysical_fields, name)
            set!(μ, value)

        elseif name ∈ settable_specific_microphysical_names(model.microphysics)
            # Convert specific value to density-weighted: ρq = ρ * q
            density_name = specific_to_density_weighted(name)
            ρμ = model.microphysical_fields[density_name]
            set!(ρμ, value)
            ρ = continuity_density(model.dynamics)
            set!(ρμ, ρ * ρμ)

        elseif name ∈ (:qᵗ, :qᵛ, :qᵉ)
            qᵛᵉ = specific_prognostic_moisture(model)
            set!(qᵛᵉ, value)
            ρ = continuity_density(model.dynamics)
            set!(model.moisture_density, ρ * qᵛᵉ)

        elseif name ∈ (:u, :v, :w)
            set_velocity!(model, name, value)

        elseif name ∈ settable_thermodynamic_variables
            set_thermodynamic_variable!(model, Val(name), value)

        elseif name == :ρ || name == :ρᵈ
            # Write the given density into the dry-density field. For `:ρ` this is the TOTAL-density
            # placeholder (split by `establish_densities!`); for `:ρᵈ` it is the dry density directly.
            # `HydrostaticallyBalancedDensity` is a deferred marker: write a unit placeholder now so
            # the thermodynamic/kinematic sets have a nonzero ρᵈ; it is overwritten balanced later.
            ρ = continuity_density(model.dynamics)
            set!(ρ, value isa HydrostaticallyBalancedDensity ? one(eltype(model.grid)) : value)
            # Fill halos immediately - needed for velocity→momentum conversion
            fill_halo_regions!(ρ)

        elseif name == :ℋ
            # Call update_state! to ensure temperature is computed from thermodynamic variables
            update_state!(model, compute_tendencies=false)

            # Compute saturation specific humidity from the current temperature and
            # total density into a concrete field. Materialize before overwriting the
            # prognostic moisture because the diagnostic references model fields.
            qᵛ⁺ = Field(SaturationSpecificHumidity(model, :prognostic))

            # Set specific prognostic moisture = ℋ * qᵛ⁺
            qᵛᵉ = specific_prognostic_moisture(model)

            # Set qᵛᵉ = ℋ * qᵛ⁺
            # First set ℋ onto qᵛᵉ (evaluates functions on CPU for GPU compatibility),
            # then multiply by the materialized saturation specific humidity.
            set!(qᵛᵉ, value)
            set!(qᵛᵉ, qᵛᵉ * qᵛ⁺)

            # Store the requested vapor partial density. In compressible dynamics this
            # must use total density: ρ qᵛ = ℋ pᵛ⁺ / (Rᵛ T), which remains
            # invariant while the dry/total densities are reconciled below.
            ρ = total_density(model.dynamics)
            set!(model.moisture_density, ρ * qᵛᵉ)

        else
            prognostic_names = keys(prognostic_fields(model))
            settable_diagnostic_variables = (:qᵗ, :qᵛ, :qᵉ, :ℋ, :u, :v, :w)
            specific_microphysical = settable_specific_microphysical_names(model.microphysics)

            msg = "Cannot set! $name in AtmosphereModel because $name is neither a
                   prognostic variable, a settable thermodynamic variable, nor a settable
                   diagnostic variable! The settable variables are
                       - prognostic variables: $prognostic_names
                       - settable thermodynamic variables: $settable_thermodynamic_variables
                       - settable diagnostic variables: $settable_diagnostic_variables
                       - specific microphysical variables: $specific_microphysical"

            throw(ArgumentError(msg))
        end

        return nothing
    end

    # Phase 1: density, moisture, microphysics, tracers. A deferred `ρ = HydrostaticallyBalancedDensity`
    # marker sets a unit placeholder density here (so the phase-2 thermodynamic/kinematic sets have a
    # nonzero ρᵈ to weight against); the balanced density is computed after the state is set, below.
    for name in prioritized
        is_phase_two(name) || apply_set!(name, kw[name])
    end

    # Make ρᵈ and the diagnosed total density ρ mutually consistent for whichever density was given
    # (no-op for non-compressible dynamics).
    establish_densities!(model, total_density_given, dry_density_given,
                         moisture_given, specific_moisture_given, total_moisture_given,
                         specific_microphysical_names)

    total_moisture_given && convert_total_moisture!(model)

    # Phase 2: thermodynamic variable, ℋ, and kinematic fields. Relative humidity needs a
    # preliminary thermodynamic state to diagnose saturation, then a second density-reconciliation
    # pass because the diagnosed vapor was not available during `establish_densities!`. Reapply the
    # other phase-2 inputs afterwards so their density weighting uses the final moist state.
    if relative_humidity_given
        for name in prioritized
            name ∈ settable_thermodynamic_variables && apply_set!(name, kw[name])
        end

        apply_set!(:ℋ, kw[:ℋ])

        establish_relative_humidity_densities!(model, total_density_given,
                                                specific_microphysical_names)
        update_state!(model, compute_tendencies=false)

        for name in prioritized
            name !== :ℋ && is_phase_two(name) && apply_set!(name, kw[name])
        end
    else
        for name in prioritized
            is_phase_two(name) && apply_set!(name, kw[name])
        end
    end

    geographic_vectors && set_geographic_vectors!(model, kw)

    # Explicit `nᵃ`/`ρnᵃ` was applied above through the usual specific/density-weighted paths.
    # Otherwise write the distribution default now that the densities have been reconciled. The
    # deferred `HydrostaticallyBalancedDensity` and `compute_reference_state` paths both rescale
    # every density-weighted microphysical field when they replace the density, so seeding here
    # with the pre-balance density still leaves `nᵃ = ρnᵃ / ρ` at the configured value.
    aerosol_number_given || set_default_aerosol_number!(model)

    # Zero momentum inside immersed cells; masking density would make every specific field 0/0 there.
    foreach(mask_immersed_field!, model.momentum)
    update_state!(model, compute_tendencies=false)

    # Recompute the hydrostatic reference state from the just-set state, before the
    # mass-conservation correction so the pressure projection uses the new reference.
    # `reset_reference_state!` is itself a no-op when the dynamics carries no reference state.
    # The inference barrier on the callee keeps the reductions behind this opt-in branch from
    # being compiled on every `set!` when `compute_reference_state = false` (the default).
    compute_reference_state && Base.inferencebarrier(reset_reference_state!)(model)

    # Set the density into discrete hydrostatic balance with the just-set thermodynamic state,
    # before the mass-conservation correction.
    if hydrostatic_balance
        set_hydrostatically_balanced_density!(model, balanced_density)
    end

    enforce_mass_conservation && enforce_mass_conservation!(model)

    initialize_closure_fields!(model.closure_fields, model.closure, model)

    # Optional adiabatic (FV3 na_init) spin-up of the nonhydrostatic state, in place.
    # The balance builds and steps a whole adiabatic twin model, so the inference barrier on the
    # callee keeps that twin from being compiled on every `set!` when `balancer = false` (the
    # default). The barrier must be on the function, not on `balancer`: with only a few methods,
    # inference union-splits an `::Any` argument and would still compile the twin.
    if balancer !== false
        Base.inferencebarrier(balance_adiabatically!)(model, balancer)
        enforce_mass_conservation && enforce_mass_conservation!(model)
    end

    # Refresh the diagnostic state *and the tendencies* from the final state, following
    # Oceananigans' `set!` convention. Time steppers reuse the tendencies computed at the end
    # of the previous step, so stale tendencies would otherwise leak into a `time_step!` taken
    # after `set!` at iteration > 0 (and at iteration 0 on Reactant, where
    # `maybe_prepare_first_time_step!` is a no-op).
    update_state!(model)

    return nothing
end
