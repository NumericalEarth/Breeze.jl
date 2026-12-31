#####
##### Time stepping for CompressibleDynamics
#####

#####
##### Model initialization
#####

# No default initialization for compressible models
AtmosphereModels.initialize_model_thermodynamics!(::CompressibleModel) = nothing

#####
##### Pressure correction (no-op for compressible dynamics)
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

No-op for `CompressibleDynamics` - pressure is computed diagnostically from the equation of state.
"""
AtmosphereModels.compute_pressure_correction!(::CompressibleModel, Δt) = nothing

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

No-op for `CompressibleDynamics` - no pressure projection is needed.
"""
AtmosphereModels.make_pressure_correction!(::CompressibleModel, Δt) = nothing

#####
##### Pressure solver (no-op)
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

No-op for `CompressibleDynamics` - pressure is computed from the equation of state, not solved.
"""
solve_for_pressure!(::CompressibleModel) = nothing

#####
##### Total air density diagnostic (ρ = ρᵈ + Σρˣ)
#####

# Diagnose the total air density into `dynamics.total_density` from the prognostic dry density and
# the water (vapor + condensate) densities. The concrete field is intentional: total density is
# reused by halo-dependent advection, the EOS, buoyancy, forcings, and diagnostics. Computing it at
# every use would repeat the constituent sum and would not provide reusable halo values. Run this
# once per `update_state!`, before those consumers. Total density is invariant under saturation
# adjustment (which conserves total water and dry mass), so a single evaluation per update is
# correct.
function AtmosphereModels.compute_total_density!(model::CompressibleModel)
    grid = model.grid
    arch = grid.architecture
    ρ = model.dynamics.total_density
    @apply_regionally launch!(arch, grid, :xyz, _compute_total_density!,
                              ρ, grid, model.dynamics.dry_density, model.microphysics,
                              model.moisture_density, model.microphysical_fields)
    fill_halo_regions!(ρ)
    return nothing
end

@kernel function _compute_total_density!(ρ, grid, dry_density, microphysics,
                                         moisture_density, microphysical_fields)
    i, j, k = @index(Global, NTuple)
    @inbounds ρ[i, j, k] =
        AtmosphereModels.total_density(i, j, k, dry_density, microphysics,
                                       moisture_density, microphysical_fields)
end

#####
##### Dry-air mass fraction at the momentum locations (qᵈ = ρᵈ/ρ)
#####

# Diagnose qᵈ = ρᵈ/ρ at the x-, y-, and z-faces into `dynamics.dry_mass_fraction`, where
# `dynamics_mass_fraction*` reads it. Each value is the ratio of the face-interpolated densities,
# not an interpolated cell-centered ratio, so that qᵈ ⋅ (-g ℑ(ρ)) is exactly -g ℑ(ρᵈ) — the same
# face density `_compute_velocities!` divides by. `safe_divide` covers ρ = 0 (masked or unset
# cells) with an unweighted force.
#
# Run this once per `update_state!`, after the halos of both ρᵈ and ρ are filled: the faces on
# and next to a boundary interpolate into the halo. The kernel covers every face whose two
# neighboring cells exist, halo included, so no halo fill of the face fields is needed and a
# stencil that reaches into the halo (terrain slope corrections) reads the ratio of the same
# halo densities it would compute in place.
function compute_dry_mass_fraction!(model)
    dynamics = model.dynamics
    qᵈ = dynamics.dry_mass_fraction
    # Per region on a multi-region grid, like the other diagnostic kernels of `update_state!`
    @apply_regionally launch_dry_mass_fraction!(model.grid, qᵈ.x, qᵈ.y, qᵈ.z,
                                                dynamics.dry_density, dynamics.total_density)
    return nothing
end

function launch_dry_mass_fraction!(grid, qᵈˣ, qᵈʸ, qᵈᶻ, ρᵈ, ρ)
    launch!(grid.architecture, grid, face_with_halo_kernel_parameters(grid), _compute_dry_mass_fraction!,
            qᵈˣ, qᵈʸ, qᵈᶻ, grid, ρᵈ, ρ)
    return nothing
end

# Indices of the faces whose two neighboring cell centers `i - 1` and `i` both lie within the
# array, halo included. A `Flat` direction has no halo and a single index.
face_with_halo_range(N, H) = H == 0 ? (1:N) : ((2 - H):(N + H))

function face_with_halo_kernel_parameters(grid)
    Nx, Ny, Nz = size(grid)
    Hx, Hy, Hz = halo_size(grid)
    return KernelParameters(face_with_halo_range(Nx, Hx),
                            face_with_halo_range(Ny, Hy),
                            face_with_halo_range(Nz, Hz))
end

@kernel function _compute_dry_mass_fraction!(qᵈᶠᶜᶜ, qᵈᶜᶠᶜ, qᵈᶜᶜᶠ, grid, ρᵈ, ρ)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        qᵈᶠᶜᶜ[i, j, k] = safe_divide(ℑxᶠᵃᵃ(i, j, k, grid, ρᵈ), ℑxᶠᵃᵃ(i, j, k, grid, ρ), one(grid))
        qᵈᶜᶠᶜ[i, j, k] = safe_divide(ℑyᵃᶠᵃ(i, j, k, grid, ρᵈ), ℑyᵃᶠᵃ(i, j, k, grid, ρ), one(grid))
        qᵈᶜᶜᶠ[i, j, k] = safe_divide(ℑzᵃᵃᶠ(i, j, k, grid, ρᵈ), ℑzᵃᵃᶠ(i, j, k, grid, ρ), one(grid))
    end
end

#####
##### Initial-condition density reconciliation: make ρᵈ and the total density ρ consistent
#####

# `set!` mid-hook (after density + moisture, before the thermodynamic variable and velocities).
# The two density-input modes need different computations, since the moisture partial densities
# ρqˣ = ρ·qˣ themselves depend on the total ρ:
#
#   `:ρ`  (total given) — the value sits in the dry-density field as a placeholder, and the moisture
#         branches already weighted the partial densities by it. Move it into the total-density
#         field and back out ρᵈ = ρ − Σρqˣ.
#   `:ρᵈ` (dry given)   — combine specific inputs and independently supplied partial densities to
#         recover total ρ, then reweight only the specific inputs by ρ. This distinction matters
#         for non-equilibrium schemes whose condensate may be supplied alongside vapor.
#   neither — diagnose ρ = ρᵈ + Σρqˣ from the existing fields.
#
# The thermodynamic variable (ρθ = ρᵈθ) and momentum (ρu = ρᵈu) are set afterwards (phase 2) and so
# need no rescaling here.
# Specific microphysical inputs (`qˣ`, `nˣ`, or `bˣ`) are initially weighted by the current density
# placeholder. Their density-weighted storage fields must therefore be rescaled after the final
# total density is known.
density_weighted_specific_input_names(specific_microphysical_names) =
    map(AtmosphereModels.specific_to_density_weighted, specific_microphysical_names)

# Physical condensates supplied through specific inputs contribute to the multiplicative term in
# the density reconciliation. Number, rime-mass, and rime-volume moments are excluded because
# `condensate_field_names` contains only independent material masses.
specific_input_condensate_names(microphysics, density_weighted_input_names) =
    filter(name -> name ∈ density_weighted_input_names,
           AtmosphereModels.condensate_field_names(microphysics))

# The remaining physical condensate fields retain their stored partial densities and therefore
# contribute to the additive term in the density reconciliation.
preserved_condensate_density_names(microphysics, density_weighted_input_names) =
    filter(name -> name ∉ density_weighted_input_names,
           AtmosphereModels.condensate_field_names(microphysics))

function density_reconciliation_fields(model, specific_microphysical_names)
    density_weighted_input_names =
        density_weighted_specific_input_names(specific_microphysical_names)
    specific_condensates =
        specific_input_condensate_names(model.microphysics, density_weighted_input_names)
    preserved_condensate_names =
        preserved_condensate_density_names(model.microphysics, density_weighted_input_names)

    specific_microphysical_fields = map(name -> model.microphysical_fields[name],
                                        density_weighted_input_names)
    specific_condensate_fields = map(name -> model.microphysical_fields[name],
                                     specific_condensates)
    preserved_condensate_density_fields = map(name -> model.microphysical_fields[name],
                                              preserved_condensate_names)

    return (; specific_microphysical_fields,
              specific_condensate_fields,
              preserved_condensate_density_fields)
end

density_reconciliation_mode(::Val{true}, density_reconciliation_needed) = Val(:total_density)
density_reconciliation_mode(::Val{false}, ::Val{true}) = Val(:dry_density)
density_reconciliation_mode(::Val{false}, ::Val{false}) = Val(:diagnose_total_density)

function density_reconciliation_mode(total_density_given, dry_density_given, moisture_given,
                                     specific_microphysical_names)
    density_reconciliation_needed =
        dry_density_given || moisture_given || !isempty(specific_microphysical_names)
    return density_reconciliation_mode(Val(total_density_given),
                                       Val(density_reconciliation_needed))
end

function AtmosphereModels.establish_densities!(model::CompressibleModel,
                                                total_density_given,
                                                dry_density_given,
                                                moisture_given = false,
                                                specific_moisture_given = false,
                                                total_moisture_given = false,
                                                specific_microphysical_names = ())
    mode = density_reconciliation_mode(total_density_given, dry_density_given, moisture_given,
                                       specific_microphysical_names)
    return reconcile_densities!(mode, model, specific_moisture_given, total_moisture_given,
                                specific_microphysical_names)
end

function reconcile_densities!(::Val{:total_density}, model, specific_moisture_given,
                              total_moisture_given, specific_microphysical_names)
    grid = model.grid
    arch = grid.architecture
    ρᵈ = model.dynamics.dry_density
    ρ  = model.dynamics.total_density

    @apply_regionally launch!(arch, grid, :xyz, _split_total_into_dry!,
                              ρ, ρᵈ, model.microphysics, model.moisture_density,
                              model.microphysical_fields, total_moisture_given)

    fill_halo_regions!(ρ)
    fill_halo_regions!(ρᵈ)
    return nothing
end

function reconcile_densities!(::Val{:dry_density}, model, specific_moisture_given,
                              total_moisture_given, specific_microphysical_names)
    grid = model.grid
    arch = grid.architecture
    ρᵈ = model.dynamics.dry_density
    ρ  = model.dynamics.total_density
    qᵛᵉ = specific_prognostic_moisture(model)
    fields = density_reconciliation_fields(model, specific_microphysical_names)

    @apply_regionally launch!(arch, grid, :xyz, _dry_to_total!,
                              ρ, ρᵈ, qᵛᵉ, model.moisture_density,
                              specific_moisture_given, total_moisture_given,
                              fields.specific_microphysical_fields,
                              fields.specific_condensate_fields,
                              fields.preserved_condensate_density_fields)

    fill_halo_regions!(ρ)
    fill_halo_regions!(ρᵈ)
    return nothing
end

reconcile_densities!(::Val{:diagnose_total_density}, model, specific_moisture_given,
                     total_moisture_given, specific_microphysical_names) =
    AtmosphereModels.compute_total_density!(model)

# Relative humidity is diagnosed after the preliminary density split because it needs temperature.
# At this point the moisture field contains the requested vapor partial density
# ρqᵛ = ℋ pᵛ⁺ / (Rᵛ T), and specifically supplied microphysical fields have already
# been weighted by the old total density. Preserve the vapor partial density and their specific
# values while reconciling dry and total density.
function AtmosphereModels.establish_relative_humidity_densities!(model::CompressibleModel,
                                                                  total_density_given,
                                                                  specific_microphysical_names = ())
    grid = model.grid
    arch = grid.architecture
    ρᵈ = model.dynamics.dry_density
    ρ = model.dynamics.total_density
    qᵛᵉ = specific_prognostic_moisture(model)

    fields = density_reconciliation_fields(model, specific_microphysical_names)

    @apply_regionally launch!(arch, grid, :xyz, _establish_relative_humidity_densities!,
                              ρ, ρᵈ, qᵛᵉ, model.moisture_density,
                              fields.specific_microphysical_fields,
                              fields.specific_condensate_fields,
                              fields.preserved_condensate_density_fields,
                              total_density_given)

    fill_halo_regions!(ρ)
    fill_halo_regions!(ρᵈ)
    return nothing
end

# `:ρ` placeholder (= total ρ) is in `ρᵈ`; copy it to the total-density field and back out the dry
# density ρᵈ = ρ − Σρqˣ. The read-before-write at the same point makes the in-place `ρᵈ` aliasing safe.
@kernel function _split_total_into_dry!(ρ, ρᵈ, microphysics, moisture_density,
                                        microphysical_fields, total_moisture_given)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        total = ρᵈ[i, j, k]   # placeholder = total density ρ
        partitioned_water_density =
            AtmosphereModels.total_condensate_density(i, j, k, microphysics,
                                                       moisture_density, microphysical_fields)
        ρqᵗ = ifelse(total_moisture_given,
                     moisture_density[i, j, k],
                     partitioned_water_density)
        ρ[i, j, k]  = total
        ρᵈ[i, j, k] = total - ρqᵗ
    end
end

# Sum and rescale statically-sized tuples of fields without runtime symbol lookup in kernels.
@inline sum_field_tuple(i, j, k, ::Tuple{}) = false

@inline function sum_field_tuple(i, j, k, fields::Tuple)
    field = first(fields)
    value = @inbounds field[i, j, k]
    return value + sum_field_tuple(i, j, k, Base.tail(fields))
end

@inline rescale_field_tuple!(i, j, k, ::Tuple{}, ratio) = nothing

@inline function rescale_field_tuple!(i, j, k, fields::Tuple, ratio)
    field = first(fields)
    @inbounds field[i, j, k] *= ratio
    return rescale_field_tuple!(i, j, k, Base.tail(fields), ratio)
end

# For fixed dry density, solve
#
#     ρ⁺ = (ρᵈ + ρqᵛ + A) / (1 - S),
#
# where the requested relative humidity fixes vapor partial density ρqᵛ, S contains
# condensates supplied as specific values, and A contains condensate partial densities preserved
# from the current state. For fixed total density, retain the supplied ρ and recompute dry density
# as the residual. Specifically supplied P3 moments remain total-density weighted in either mode.
@kernel function _establish_relative_humidity_densities!(ρ, ρᵈ, qᵛᵉ, moisture_density,
                                                          specific_microphysical_fields,
                                                          specific_condensate_fields,
                                                          preserved_condensate_density_fields,
                                                          total_density_given)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        old_total = ρ[i, j, k]
        dry = ρᵈ[i, j, k]
        vapor_density = moisture_density[i, j, k]
        specific_condensate_density =
            sum_field_tuple(i, j, k, specific_condensate_fields)
        preserved_condensate_density =
            sum_field_tuple(i, j, k, preserved_condensate_density_fields)
        specific_condensate = specific_condensate_density / old_total

        diagnosed_total = (dry + vapor_density + preserved_condensate_density) / (1 - specific_condensate)
        new_total = ifelse(total_density_given, old_total, diagnosed_total)
        ratio = ifelse(total_density_given, one(new_total), new_total / old_total)
        fixed_total_dry = new_total - vapor_density - specific_condensate_density -
                          preserved_condensate_density

        rescale_field_tuple!(i, j, k, specific_microphysical_fields, ratio)

        ρ[i, j, k] = new_total
        qᵛᵉ[i, j, k] = vapor_density / new_total
        ρᵈ[i, j, k] = ifelse(total_density_given, fixed_total_dry, dry)
    end
end

# Given dry density ρᵈ, recover total density from a mixture of specific inputs S
# and preserved partial-density inputs A:
#
#     ρ = (ρᵈ + A) / (1 - S).
#
# If qᵗ was supplied, the moisture slot already represents all water, so independent
# condensate fields must not be counted a second time. Only fields supplied through
# specific kwargs are reweighted from their provisional ρᵈ basis to the recovered ρ.
@kernel function _dry_to_total!(ρ, ρᵈ, qᵛᵉ, moisture_density,
                                specific_moisture_given, total_moisture_given,
                                specific_microphysical_fields,
                                specific_condensate_fields,
                                preserved_condensate_density_fields)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        ρᵈ_ijk = ρᵈ[i, j, k]
        moisture_specific = qᵛᵉ[i, j, k]
        moisture_partial_density = moisture_density[i, j, k]

        specific_water = ifelse(specific_moisture_given,
                                moisture_specific,
                                zero(moisture_specific))

        preserved_water_density = ifelse(specific_moisture_given,
                                         zero(moisture_partial_density),
                                         moisture_partial_density)

        specific_condensate = sum_field_tuple(i, j, k, specific_condensate_fields) / ρᵈ_ijk
        preserved_condensate_density =
            sum_field_tuple(i, j, k, preserved_condensate_density_fields)

        S = ifelse(total_moisture_given,
                   specific_water,
                   specific_water + specific_condensate)
        A = ifelse(total_moisture_given,
                   preserved_water_density,
                   preserved_water_density + preserved_condensate_density)

        ρ_ijk = (ρᵈ_ijk + A) / (1 - S)
        ρ[i, j, k] = ρ_ijk

        moisture_density[i, j, k] = ifelse(specific_moisture_given,
                                           ρ_ijk * moisture_specific,
                                           moisture_partial_density)
        qᵛᵉ[i, j, k] = ifelse(specific_moisture_given,
                              moisture_specific,
                              moisture_partial_density / ρ_ijk)

        rescale_field_tuple!(i, j, k, specific_microphysical_fields, ρ_ijk / ρᵈ_ijk)
    end
end

#####
##### Auxiliary dynamics variables (temperature and pressure for compressible)
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Compute temperature and pressure jointly for `CompressibleModel`.

For compressible dynamics with potential temperature thermodynamics, temperature and
pressure are coupled via the ideal gas law and the potential temperature definition:

```math
θ = T (p₀/p)^κ \\quad \\text{and} \\quad p = ρ R^m T
```

Eliminating the circular dependency gives the direct formula:

```math
T = θ^γ \\left(\\frac{ρ R^m}{p₀}\\right)^{γ-1}
```

where ``γ = c_p / c_v`` is the heat capacity ratio. Once temperature is known,
pressure is computed from the ideal gas law ``p = ρ R^m T``.

This joint computation is necessary because, unlike anelastic dynamics where pressure
comes from a reference state, compressible dynamics requires solving for both
temperature and pressure simultaneously.
"""
function AtmosphereModels.compute_auxiliary_dynamics_variables!(model::CompressibleModel)
    grid = model.grid
    arch = grid.architecture
    dynamics = model.dynamics

    # The halos of the dry density and the thermodynamic prognostic are already filled:
    # `update_state!` fills every prognostic field, with `boundary_condition_args(model)`,
    # before computing the auxiliary variables, and nothing writes them in between.

    compute_dry_mass_fraction!(model)

    @apply_regionally launch!(arch, grid, :xyz,
                              _compute_temperature_and_pressure!,
                              model.temperature,
                              dynamics.pressure,
                              dynamics.dry_density,
                              dynamics.total_density,
                              model.formulation,
                              dynamics,
                              specific_prognostic_moisture(model),
                              grid,
                              model.microphysics,
                              model.microphysical_fields,
                              model.thermodynamic_constants)

    fill_halo_regions!(model.temperature)
    fill_halo_regions!(dynamics.pressure)

    return nothing
end

@kernel function _compute_temperature_and_pressure!(temperature_field, pressure_field,
                                                    dry_density, total_density, formulation, dynamics,
                                                    specific_prognostic_moisture, grid, microphysics,
                                                    microphysical_fields, constants)
    i, j, k = @index(Global, NTuple)

    @inbounds begin
        ρᵈ = dry_density[i, j, k]    # continuity density (recovers θ = ρθ/ρᵈ)
        ρ  = total_density[i, j, k]  # total air density (mass fractions, EOS, inversion)
        qᵛᵉ = specific_prognostic_moisture[i, j, k]
    end

    # Compute moisture fractions (mass fractions: divide by total ρ)
    q = grid_moisture_fractions(i, j, k, grid, microphysics, ρ, qᵛᵉ, microphysical_fields)
    Rᵐ = mixture_gas_constant(q, constants)

    # Compute temperature and pressure jointly
    T, p = temperature_and_pressure(i, j, k, grid, formulation, dynamics, ρᵈ, ρ, Rᵐ, q, constants)

    @inbounds begin
        temperature_field[i, j, k] = T
        pressure_field[i, j, k] = p
    end
end

# Dispatch on formulation type for the coupled temperature-pressure computation

@inline function temperature_and_pressure(i, j, k, grid,
                                          formulation::LiquidIcePotentialTemperatureFormulation,
                                          dynamics, ρᵈ, ρ, Rᵐ, q, constants)
    # Invert θˡⁱ at constant density via LiquidIceDensityState.temperature, which iterates the
    # implicit relation cᵖᵐ T = ĉᵖ (ρRᵐT/pˢᵗ)^κ θ + ℒˡ₀qˡ + ℒⁱ₀qⁱ to convergence. This is the same
    # inversion used by the saturation adjustment on the compressible core, so the dynamics and the
    # microphysics carry one self-consistent T (fixes the κ·ΔL split — NumericalEarth/Breeze.jl#765).
    𝒰 = compressible_density_state(i, j, k, formulation, dynamics, ρᵈ, ρ, q)
    T = temperature(𝒰, constants)

    # Ideal gas law: p = ρ Rᵐ T
    p = ρ * Rᵐ * T

    return T, p
end

# The density-based state the compressible core closes the thermodynamics with. ρθ = ρᵈθ is
# dry-coupled, so θ is recovered with the continuity density ρᵈ, while the inversion and the equation
# of state use the total density ρ. The acoustic substepper differentiates this same state
# (`_compute_linearization_basic_state!`).
@inline function compressible_density_state(i, j, k, formulation::LiquidIcePotentialTemperatureFormulation,
                                            dynamics, ρᵈ, ρ, q)
    ρθ = @inbounds formulation.potential_temperature_density[i, j, k]
    return LiquidIceDensityState(ρθ / ρᵈ, q, standard_pressure(dynamics), ρ,
                                 formulation.temperature_solver, formulation.exner_exponent)
end

# Build the density-based thermodynamic state for the compressible core, so that the
# saturation adjustment and the θˡⁱ→T inversion are evaluated at the prognostic density ρ (true
# pressure p = ρRᵐT) rather than a reference pressure. The generic (reference-pressure) method in
# PotentialTemperatureFormulations is retained for anelastic dynamics. See NumericalEarth/Breeze.jl#765.
@inline function AtmosphereModels.diagnose_thermodynamic_state(i, j, k, grid,
                                                               formulation::LiquidIcePotentialTemperatureFormulation,
                                                               dynamics::CompressibleDynamics, q)
    θ = @inbounds formulation.potential_temperature[i, j, k]
    ρ = @inbounds dynamics.total_density[i, j, k]  # total ρ: density-based inversion / true pressure
    pˢᵗ = standard_pressure(dynamics)
    return LiquidIceDensityState(θ, q, pˢᵗ, ρ, formulation.temperature_solver, formulation.exner_exponent)
end

# As `diagnose_thermodynamic_state`, at the stage start: θ from the dry density of that start, and
# the total density of that start, the dry density plus the moisture densities.
@inline function AtmosphereModels.stage_start_thermodynamic_state(i, j, k, grid,
                                                                  formulation::LiquidIcePotentialTemperatureFormulation,
                                                                  dynamics::CompressibleDynamics, thermodynamic_stage,
                                                                  ρqᵛ, ρqˡ, ρqⁱ)
    ρᵈ = AtmosphereModels.stage_start_value(i, j, k, thermodynamic_stage, Val(:ρᵈ))
    ρθ = AtmosphereModels.stage_start_value(i, j, k, thermodynamic_stage, Val(:ρθ))
    ρ = ρᵈ + ρqᵛ + ρqˡ + ρqⁱ
    q = MoistureMassFractions(ρqᵛ / ρ, ρqˡ / ρ, ρqⁱ / ρ)
    return LiquidIceDensityState(ρθ / ρᵈ, q, standard_pressure(dynamics), ρ,
                                 formulation.temperature_solver, formulation.exner_exponent)
end
