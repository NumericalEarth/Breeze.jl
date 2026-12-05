using ..Thermodynamics:
    MoistureMassFractions,
    LiquidIceDensityState,
    temperature,
    with_moisture,
    with_temperature,
    WarmPhaseEquilibrium

using ..AtmosphereModels:
    AtmosphereModels,
    continuity_density,
    diagnose_thermodynamic_state,
    kernel_time_step,
    total_density

using Oceananigans: Oceananigans, CenterField, Field, Integral
using Oceananigans.Architectures: architecture
using Oceananigans.TimeSteppers: update_state!
using Oceananigans.Utils: launch!, @apply_regionally
using Oceananigans.Utils: launch!
using KernelAbstractions: @index, @kernel
using Breeze.Utils: TYPEDSIGNATURES_WITH_DEFAULTS

"""
    struct InstantaneousPrecipitation{S, C}

Instantaneous-precipitation microphysics: an instantaneous,
*irreversible* condensation with immediate rain-out and no re-evaporation
(no cloud or rain stage). Excess water vapor above saturation condenses, releases
its latent heat to the air, and is removed as precipitation in the same step. This
is the "large-scale condensation" of the DCMIP2016 Reed–Jablonowski simple-physics suite.

The saturation/latent-heat solve is delegated to a `SaturationAdjustment`
instance (`saturation_adjustment`), so the equilibrium thermodynamics are shared
and validated. The distinction is irreversibility: the condensate is purged from
the prognostic vapor every step and cannot re-evaporate.

The prognostic moisture is the vapor density `ρqᵛ` (no condensate is retained).
On the compressible core, rain-out leaves dry-air density unchanged and reduces
total density by the removed condensate. The remaining vapor mass fraction and
potential temperature are recomputed at that density, preserving the temperature
reached during condensation.

The condensate that radiation sees (`radiative_moisture_fractions`) is that of the last step,
`ρ max(0, qᵗ - qᵛ⁺)` per cell, by default (`cloud_time_scale = nothing`); its amount then scales
with the time step. With a `cloud_time_scale` τ it is the condensation rate times τ instead,
independent of the time step.
"""
struct InstantaneousPrecipitation{S, C}
    saturation_adjustment :: S
    cloud_time_scale :: C   # nothing: radiation sees the condensate of one step; a number τ (s): the condensation rate times τ
end

InstantaneousPrecipitation(saturation_adjustment) = InstantaneousPrecipitation(saturation_adjustment, nothing)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Construct an `InstantaneousPrecipitation` scheme. `equilibrium` selects the phase
equilibrium used by the underlying saturation solve (default warm-phase), and `solver`
controls its iteration (see [`SaturationAdjustment`](@ref)). `cloud_time_scale` (s) sets the
condensate radiation sees to the condensation rate times it; `nothing` (default) keeps the
condensate of the last step.
"""
function InstantaneousPrecipitation(FT::DataType=Oceananigans.defaults.FloatType;
                                         equilibrium = WarmPhaseEquilibrium(),
                                         solver = SecantSolver(FT),
                                         cloud_time_scale = nothing)
    sa = SaturationAdjustment(FT; solver, equilibrium)
    τ = isnothing(cloud_time_scale) ? nothing : convert(FT, cloud_time_scale)
    return InstantaneousPrecipitation(sa, τ)
end

# The factor that turns the condensate of one step of length Δt into the condensate radiation sees
radiative_condensate_factor(::Nothing, Δt) = one(Δt)
radiative_condensate_factor(τ, Δt) = convert(typeof(Δt), τ / Δt)

const IP = InstantaneousPrecipitation

@inline Diagnostics.microphysics_phase_equilibrium(μ::IP) = microphysics_phase_equilibrium(μ.saturation_adjustment)

# Prognostic vapor density; no retained condensate fields.
AtmosphereModels.moisture_prognostic_name(::IP) = :ρqᵛ
AtmosphereModels.prognostic_field_names(::IP) = tuple()

AtmosphereModels.liquid_mass_fraction(::IP, model) = nothing
AtmosphereModels.ice_mass_fraction(::IP, model) = nothing
# Condensate is removed instantly rather than transported, so nothing sediments and the
# generic `microphysical_velocities`/`sedimentation_velocity` fallbacks stand.
@inline AtmosphereModels.microphysical_tendency(::IP, name, ρ, ℳ, 𝒰, constants) = zero(ρ)

# Diagnostic vapor + a precipitation-rate field (kg m⁻³ s⁻¹ of condensed/removed water).
# The ice share of the removed water is kept beside the total, so that a dynamics whose mass
# follows its water can book the enthalpy of each phase (`precipitation_mass_change!`).
# The liquid and ice mass fractions of the condensate that formed in the last step, before its
# removal, are kept for radiation (`radiative_moisture_fractions`); nothing else reads them.
AtmosphereModels.materialize_microphysical_fields(::IP, grid, bcs) =
    (; qᵛ = CenterField(grid), precipitation_rate = CenterField(grid), ice_precipitation_rate = CenterField(grid),
       radiative_cloud_liquid = CenterField(grid), radiative_cloud_ice = CenterField(grid))

# Prognostic vapor only; no stored condensate (all moisture is vapor between steps).
@inline function AtmosphereModels.grid_moisture_fractions(i, j, k, grid, ::IP, ρ, qᵛ, μ)
    return MoistureMassFractions(qᵛ)
end

# Radiation sees the condensate removed in the last step: the state holds none between steps
@inline AtmosphereModels.radiative_moisture_fractions(i, j, k, grid, ::IP, ρ, qᵛ, μ) =
    @inbounds MoistureMassFractions(qᵛ, μ.radiative_cloud_liquid[i, j, k], μ.radiative_cloud_ice[i, j, k])

@inline function AtmosphereModels.update_microphysical_fields!(μ, i, j, k, grid, ::IP, ρ, 𝒰, constants)
    @inbounds μ.qᵛ[i, j, k] = 𝒰.moisture_mass_fractions.vapor
    return nothing
end

# Like DCMIP2016KM, the diagnostic state is returned UNCHANGED: all condensation
# (and its latent heating) happens once per step in microphysics_model_update!,
# not in the per-stage equilibrium adjustment. Delegating to SA here would make
# update_state! re-condense after the kernel and double-count the latent heat.
@inline AtmosphereModels.maybe_adjust_thermodynamic_state(𝒰, ::IP, qᵛ, constants) = 𝒰

# The total removed water is `precipitation_rate`; its liquid and ice shares sum to it
AtmosphereModels.precipitation_rate(model, ::IP, ::Val{:liquid}) =
    Field(model.microphysical_fields.precipitation_rate - model.microphysical_fields.ice_precipitation_rate)
AtmosphereModels.precipitation_rate(model, ::IP, ::Val{:ice}) = model.microphysical_fields.ice_precipitation_rate

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the bottom precipitation flux for the instantaneous-precipitation scheme.

The scheme removes condensed water immediately, so the flux is the column integral
of the volumetric precipitation rate. Units are kg/m²/s.
"""
function AtmosphereModels.bottom_precipitation_flux(model, ::IP)
    P = model.microphysical_fields.precipitation_rate
    return Field(Integral(P, dims=3))
end

#####
##### Once-per-step irreversible condensation + rain-out
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Condense supersaturation, retain the released latent heat, and remove the
condensate as precipitation — applied directly to the prognostic vapor `ρqᵛ`
and liquid-ice potential temperature density `ρθˡⁱ`.
"""
function AtmosphereModels.microphysics_model_update!(microphysics::IP, model)
    grid = model.grid
    arch = architecture(grid)
    Δt = model.clock.last_Δt

    # Skip before the first step (Δt invalid during construction).
    invalid_time_step(Δt) && return nothing

    constants = model.thermodynamic_constants
    formulation = model.formulation
    ρθˡⁱ = formulation.potential_temperature_density
    ρqᵛ = model.moisture_density
    μ = model.microphysical_fields

    saturation_adjustment = microphysics.saturation_adjustment

    kernel_Δt = kernel_time_step(arch, grid, Δt)

    radiative_factor = radiative_condensate_factor(microphysics.cloud_time_scale, kernel_Δt)

    @apply_regionally launch!(arch, grid, :xyz, _instantaneous_precipitation_update!,
                              grid, formulation, model.dynamics, saturation_adjustment, constants, kernel_Δt, ρθˡⁱ, ρqᵛ, μ,
                              radiative_factor)

    # The kernel mutated prognostic fields in the interior only; refill halos and recompute
    # diagnostics and tendencies so the post-update state is consistent for the next step.
    # A dynamics whose mass follows its water changes the state once more below and diagnoses it
    # again there: the tendencies of the state in between would be computed and never read.
    compute_tendencies = !AtmosphereModels.precipitation_mass_change_updates_state(model.dynamics)
    update_state!(model; compute_tendencies)

    # The water has left the air: a dynamics whose mass follows its water takes its mass, with
    # the condensate that each cell lost in place (nothing to do for the others)
    # (the surface rate is then the column sum of the removal, which the dynamics computes)
    in_place_condensate = (total = μ.precipitation_rate, ice = μ.ice_precipitation_rate)
    AtmosphereModels.precipitation_mass_change!(model.dynamics, model, kernel_Δt, nothing; in_place_condensate)

    return nothing
end

# Pressure-closed cores keep their density weighting fixed when condensate leaves.
@inline rainout_state(𝒰, qᵛ, ρqᵛ, ρᵈ) = with_moisture(𝒰, MoistureMassFractions(qᵛ))

# The compressible cell loses condensate mass at fixed volume, leaving only dry air
# and vapor: ρ = ρᵈ + ρqᵛ. Renormalize the vapor before inverting θ at the retained T.
@inline function rainout_state(𝒰::LiquidIceDensityState, qᵛ, ρqᵛ, ρᵈ)
    ρ = ρᵈ + ρqᵛ
    q = MoistureMassFractions(ρqᵛ / ρ)
    return LiquidIceDensityState(𝒰.potential_temperature, q, 𝒰.standard_pressure, ρ,
                                𝒰.temperature_solver, 𝒰.exner_exponent)
end

# The condensation holds fixed what the dynamics holds fixed. `diagnose_thermodynamic_state` builds
# the state the dynamics is closed on, and its type carries that constraint into
# `adjust_thermodynamic_state` and the θˡⁱ inversion. The compressible core evolves its density, so
# the adjustment is isochoric at the cell's total density ρ. The anelastic core, like the kinematic
# core, holds the reference or prescribed pressure fixed, so the adjustment is isobaric there:
# temperature and saturation are evaluated at that pressure, at the thermodynamic state density
# p / (Rᵐ T), not at the total density ρ = ρᵣ that weights the anelastic prognostics. The state takes
# the formulation's temperature solver and Exner exponent.
@kernel function _instantaneous_precipitation_update!(grid, formulation, dynamics, saturation_adjustment,
                                                   constants, Δt, ρθˡⁱ, ρqᵛ, μ, radiative_factor)
    i, j, k = @index(Global, NTuple)

    ρ_field  = total_density(dynamics)       # total ρ: mass fractions and the density weighting them
    ρᵈ_field = continuity_density(dynamics)  # ρᵈ: ρθ = ρᵈθ is dry-coupled

    @inbounds begin
        ρ  = ρ_field[i, j, k]
        ρᵈ = ρᵈ_field[i, j, k]
        ρqᵛ₀ = ρqᵛ[i, j, k]
        qᵗ = ρqᵛ₀ / ρ              # total water mass fraction (÷ total ρ); prognostic vapor, no retained condensate

        # Condensation: saturation adjustment with θˡⁱ held fixed, at the cell's density on the
        # compressible core and at its pressure otherwise. The state reads θˡⁱ = ρθˡⁱ/ρᵈ from the
        # formulation's diagnostic field, which `update_state!` refreshes just before this
        # operator-split update. Delegated to the shared #765 secant. Subsaturated cells
        # short-circuit untouched, matching the original large-scale-condensation behavior.
        𝒰₀  = diagnose_thermodynamic_state(i, j, k, grid, formulation, dynamics, MoistureMassFractions(qᵗ))
        𝒰₁  = adjust_thermodynamic_state(𝒰₀, saturation_adjustment, constants)
        q   = 𝒰₁.moisture_mass_fractions
        T   = temperature(𝒰₁, constants)
        qᵛ⁺ = q.vapor

        # Rain-out keeps T while removing condensate. On the compressible core, recover θ
        # using the reduced total density and renormalized vapor mass fraction that
        # update_state! will diagnose; pressure-closed cores retain their prescribed pressure.
        ρqᵛ⁺ = ρ * qᵛ⁺
        𝒰ᵥ = rainout_state(𝒰₁, qᵛ⁺, ρqᵛ⁺, ρᵈ)
        θᶠ = with_temperature(𝒰ᵥ, T, constants).potential_temperature
        # Mass-fraction form (≡ ρqᵛ₀ - ρqᵛ⁺, since qᵗ = ρqᵛ₀/ρ) but exactly 0 when subsaturated
        # (qᵛ⁺ = qᵗ), avoiding a round-trip ρ·(ρqᵛ₀/ρ) that would leave a spurious tiny precip rate.
        condensed_water_density = ρ * max(0, qᵗ - qᵛ⁺)
        precipitation_rate = condensed_water_density / Δt
        # The ice share of what condensed, as the adjustment partitioned it
        condensate = q.liquid + q.ice
        ice_fraction = ifelse(condensate > 0, q.ice / ifelse(condensate > 0, condensate, one(condensate)), zero(condensate))

        ρqᵛ[i, j, k]  = ρqᵛ⁺
        ρθˡⁱ[i, j, k] = ρᵈ * θᶠ    # ρθ = ρᵈθ (dry-coupled)
        μ.qᵛ[i, j, k] = 𝒰ᵥ.moisture_mass_fractions.vapor
        # The rate of this step, zero where nothing condensed: a cell that has stopped condensing must not
        # keep reporting the rate of an earlier step (the kernel runs once per time step).
        # The ice share of what condensed, as the adjustment partitioned it
        condensate = q.liquid + q.ice
        ice_fraction = ifelse(condensate > 0, q.ice / ifelse(condensate > 0, condensate, one(condensate)), zero(condensate))
        μ.precipitation_rate[i, j, k] = precipitation_rate
        μ.ice_precipitation_rate[i, j, k] = precipitation_rate * ice_fraction
        condensed_fraction = radiative_factor * condensed_water_density / ρ
        μ.radiative_cloud_liquid[i, j, k] = condensed_fraction * (1 - ice_fraction)
        μ.radiative_cloud_ice[i, j, k] = condensed_fraction * ice_fraction
    end
end
