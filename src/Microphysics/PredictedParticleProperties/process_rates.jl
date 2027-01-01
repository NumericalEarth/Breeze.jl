#####
##### P3 Process Rates
#####
##### Microphysical process rate calculations for the P3 scheme.
##### All rate functions take the P3 scheme as first positional argument
##### to access parameters. No keyword arguments (GPU compatibility).
#####
##### Notation follows docs/src/appendix/notation.md
#####

#####
##### Combined P3 tendency calculation
#####

# Derived thermodynamic and PSD state computed during setup of `compute_p3_process_rates`
# and passed to the phase sub-functions to avoid recomputation.
# Internal implementation detail — not part of the public API.
struct P3DerivedState{FT, Q, L, X}
    # Bounded prognostic state
    nⁱ :: FT        # λ-limiter bounded (the global Nⁱ cap is applied before it)
    nʳ :: FT        # DSD-bounded rain number
    qᶠ :: FT        # consistent rime mass
    bᶠ :: FT        # consistent rime volume
    Fᶠ :: FT        # rime fraction
    ρᶠ :: FT        # rime density
    # PSD parameters
    Fˡ :: FT        # liquid fraction on ice
    Nᶜˡ :: FT       # effective cloud droplet number per unit volume [1/m³]
    nᶜˡ :: FT       # size-distribution-bounded cloud droplet number per unit mass of air [1/kg]
    μᶜˡ :: FT       # local cloud DSD shape parameter
    λᶜˡ :: FT       # local cloud DSD slope parameter
    # Thermodynamic state
    T :: FT         # temperature [K]
    P :: FT         # pressure [Pa]
    qᵛ :: FT        # vapor mass fraction
    qᵛ⁺ˡ :: FT      # saturation vapor fraction over liquid
    qᵛ⁺ⁱ :: FT      # saturation vapor fraction over ice
    q :: Q          # MoistureMassFractions of the thermodynamic state
    ρᵗʰ :: FT        # thermodynamic state density, at which saturation is evaluated
    # Transport properties
    Dᵛ :: FT       # water vapor diffusivity [m²/s]
    Kᵃ :: FT       # thermal conductivity of air [W/m/K]
    ν :: FT        # kinematic viscosity [m²/s]
    # Table-1 quantities of the bounded ice population, bracketed once per cell
    lookups :: L   # P3IceLookups: coordinate bracket, density correction, ventilation terms
    # Per-cell quantities several rates share (`P3CellDerivedState`), or `nothing`, in which
    # case each rate re-derives them from the fields above as it did standalone.
    cell :: X
end

# The 22-field form, without the shared per-cell quantities.
@inline P3DerivedState{FT, Q, L}(fields::Vararg{Any, 22}) where {FT, Q, L} =
    P3DerivedState{FT, Q, L, Nothing}(fields..., nothing)

# Rain slope and the ventilation Schmidt factor `Sc^{1/3} / √ν`, evaluated once per cell.
struct P3CellDerivedState{FT}
    rain :: P3RainSlope{FT}
    schmidt_factor :: FT
end

@inline cell_rain_slope(::Nothing) = nothing
@inline cell_rain_slope(cell::P3CellDerivedState) = cell.rain

# The transport tuple the phase rates hand to the ventilated rates; with the cell's
# Schmidt factor it selects the shared-factor methods of `schmidt_ventilation_correction`.
@inline p3_transport(state::P3DerivedState{FT, Q, L, Nothing}) where {FT, Q, L} =
    (; Dᵛ = state.Dᵛ, Kᵃ = state.Kᵃ, ν = state.ν)

@inline p3_transport(state::P3DerivedState) =
    (; Dᵛ = state.Dᵛ, Kᵃ = state.Kᵃ, ν = state.ν, schmidt_factor = state.cell.schmidt_factor)

# Saturation after the phase changes is evaluated at the density of the updated thermodynamic
# state, whose type fixes what the phase changes hold constant: the density on the compressible
# core (isochoric), the reference or prescribed pressure on the anelastic core and in parcels
# (isobaric, so heating and composition changes update the density).
@inline function vapor_excess_after_moisture_update(𝒰, qᵛ, qˡ, qⁱ, constants)
    q = MoistureMassFractions(qᵛ, qˡ, qⁱ)
    𝒰₁ = with_moisture(𝒰, q)
    T = temperature(𝒰₁, constants)
    ρᵗʰ = density(𝒰₁, constants, T)
    qᵛ⁺ˡ = saturation_specific_humidity(T, ρᵗʰ, constants, PlanarLiquidSurface())
    return qᵛ - qᵛ⁺ˡ
end

@inline function final_prognostic_vapor_excess_tendency(
    ::ProcessRate{FT, DiagnosticVaporExcess}, 𝒰, qᵛ, qˡ, qⁱ, constants,
    initial_vapor_excess, Δt, vapor_to_liquid, vapor_to_ice, liquid_to_ice,
    external_forcing, arithmetic = IEEEArithmetic()
) where FT
    return zero(qᵛ)
end

# The phase-change part re-diagnoses δqᵛ⁺ˡ after applying the process rates over `Δt`.
# That state is the host's, which does not see the dynamical forcing over `Δt`, so the
# external forcing is added explicitly as in Grabowski and Morrison (2008). Without it
# the prognostic δqᵛ⁺ˡ sees only the phase-change sink, and the host's diagnosed
# vapor excess grows until the G&M alignment ε / τ balances the forcing, at ~ forcing × τ.
@inline function final_prognostic_vapor_excess_tendency(
    ::ProcessRate{FT, PrognosticVaporExcess}, 𝒰, qᵛ, qˡ, qⁱ, constants,
    initial_vapor_excess, Δt, vapor_to_liquid, vapor_to_ice, liquid_to_ice,
    external_forcing, arithmetic = IEEEArithmetic()
) where FT
    qᵛ_final = qᵛ - (vapor_to_liquid + vapor_to_ice) * Δt
    qˡ_final = qˡ + (vapor_to_liquid - liquid_to_ice) * Δt
    qⁱ_final = qⁱ + (vapor_to_ice + liquid_to_ice) * Δt
    final_vapor_excess = vapor_excess_after_moisture_update(
        𝒰, qᵛ_final, qˡ_final, qⁱ_final, constants)
    return @withmath arithmetic (final_vapor_excess - initial_vapor_excess) / Δt + external_forcing
end

# Phase 1 process rates: condensation, rain, deposition, and melting.
# Returned by `p3_phase1_rates`. Internal implementation detail.
struct P3Phase1Rates{FT}
    condensation :: FT
    ccn_activation_mass :: FT
    ccn_activation_number :: FT
    autoconversion :: FT
    accretion :: FT
    cloud_self_collection :: FT
    rain_evaporation :: FT
    rain_condensation :: FT
    rain_self_collection :: FT
    rain_breakup :: FT
    deposition :: FT
    coating_condensation :: FT
    coating_evaporation :: FT
    partial_melting :: FT
    complete_melting :: FT
    melting_number :: FT
    cloud_relaxation :: FT  # vapor relaxation coefficient of cloud liquid [s⁻¹], for the implicit liquid relaxation
    rain_relaxation :: FT   # vapor relaxation coefficient of rain [s⁻¹]
    ice_relaxation :: FT    # vapor relaxation coefficient of dry ice [s⁻¹], for the implicit ice relaxation
end

# Phase 2 process rates: aggregation, riming, wet growth, shedding, nucleation, and warm
# collection. Homogeneous freezing is diagnosed separately in `compute_p3_process_rates`
# from the post-process liquid residual. Returned by `p3_phase2_rates`. Internal
# implementation detail.
struct P3Phase2Rates{FT}
    aggregation :: FT
    ice_number_limit :: FT
    cloud_riming :: FT
    cloud_riming_number :: FT
    rain_riming :: FT
    rain_riming_number :: FT
    new_rime_density :: FT
    wet_growth_cloud :: FT
    wet_growth_rain :: FT
    wet_growth_shedding :: FT
    wet_growth_shedding_number :: FT
    wet_growth_densification_mass :: FT
    wet_growth_densification_volume :: FT
    shedding :: FT
    shedding_number :: FT
    refreezing :: FT
    complete_melting :: FT  # Phase 1 value, or the whole-particle clip rate
    melting_number :: FT
    whole_particle_clipping :: Bool
    nucleation_mass :: FT
    nucleation_number :: FT
    nucleation_fraction :: FT  # the nucleating fraction of the cell (0 or 1 without a subgrid distribution)
    cloud_freezing_mass :: FT
    cloud_freezing_number :: FT
    rain_freezing_mass :: FT
    rain_freezing_number :: FT
    cloud_warm_collection :: FT
    cloud_warm_collection_number :: FT
    rain_warm_collection :: FT
    rain_warm_collection_number :: FT
end

# Container for the computed P3 process rates: Phase 1 (rain, deposition, melting) and
# Phase 2 (aggregation, riming, shedding, nucleation).
#
# Following Milbrandt et al. (2025), melting is partitioned:
#   - `partial_melting`:  meltwater stays on the ice as liquid coating (large particles)
#   - `complete_melting`: meltwater sheds to rain (small particles)
#
# Sign convention: all one-directional rates store positive magnitudes. Bidirectional
# rates (condensation, deposition) are positive for a source and negative for a sink.
# Signs are applied explicitly in the `tendency_*` functions.
struct P3ProcessRates{FT}
    # Phase 1: Cloud condensation/evaporation (BIDIRECTIONAL: +condensation / −evaporation)
    condensation :: FT             # Vapor ↔ cloud liquid [kg/kg/s] (+condensation, −evaporation)

    # Phase 1: Rain tendencies (all positive magnitudes)
    autoconversion :: FT           # Cloud → rain mass [kg/kg/s]
    accretion :: FT                # Cloud → rain mass (via rain sweep-out) [kg/kg/s]
    cloud_self_collection :: FT    # Cloud number loss from cloud-cloud coalescence [1/kg/s] (0 for KK2000)
    rain_evaporation :: FT         # Rain evaporation magnitude [kg/kg/s]
    rain_evaporation_number :: FT  # Rain number loss from evaporation [1/kg/s]
    # The self-collection/breakup pair is netted (only one is nonzero) so that the
    # rain-number limiter sees a single signed rate (`compute_p3_process_rates`).
    rain_self_collection :: FT     # Net rain number loss from self-collection [1/kg/s]
    rain_breakup :: FT             # Net rain number gain from breakup [1/kg/s]

    # Phase 1: Ice tendencies (BIDIRECTIONAL deposition; positive melting/number)
    deposition :: FT               # Vapor ↔ ice mass [kg/kg/s] (+deposition, −sublimation)
    partial_melting :: FT          # Ice → liquid coating (stays on ice) [kg/kg/s]
    complete_melting :: FT         # Ice → rain mass (sheds) [kg/kg/s]
    melting_number :: FT           # Ice number loss magnitude from melting [1/kg/s]
    clipping_dry_mass :: FT        # Whole-particle clip contribution to complete melting [kg/kg/s]
    clipping_rime_mass :: FT       # Rime mass removed exactly by whole-particle clips [kg/kg/s]
    clipping_rime_volume :: FT     # Rime volume removed exactly by whole-particle clips [m³/kg/s]
    post_process_clipping :: FT    # One when the post-process liquid-fraction clip fires

    # Ice number loss from vapor-driven sinks (sublimation + coating evaporation)
    sublimation_number :: FT       # Ice number loss magnitude from sublimation / coating evaporation [1/kg/s]
    coating_evaporation_number :: FT # Coating contribution to sublimation_number [1/kg/s]

    # Phase 2: Ice aggregation (positive magnitude)
    aggregation :: FT              # Ice number loss magnitude from self-collection [1/kg/s]

    # Global ice number limiter (positive magnitude)
    ice_number_limit :: FT         # Ice number excess removal rate [1/kg/s]

    # Phase 2: Riming (all positive magnitudes)
    cloud_riming :: FT             # Cloud → ice via riming [kg/kg/s]
    cloud_riming_number :: FT      # Cloud number loss magnitude [1/kg/s]
    rain_riming :: FT              # Rain → ice via riming [kg/kg/s]
    rain_riming_number :: FT       # Rain number loss magnitude [1/kg/s]
    new_rime_density :: FT         # Density of new rime [kg/m³]

    # Phase 2: Shedding and refreezing
    shedding :: FT                 # Liquid on ice → rain [kg/kg/s]
    shedding_number :: FT          # Rain number from shedding [1/kg/s]
    refreezing :: FT               # Liquid on ice → rime [kg/kg/s]

    # Ice nucleation (deposition + immersion freezing)
    nucleation_mass :: FT          # New ice mass from deposition nucleation [kg/kg/s]
    nucleation_number :: FT        # New ice number from deposition nucleation [1/kg/s]
    cloud_freezing_mass :: FT      # Cloud → ice mass from immersion freezing [kg/kg/s]
    cloud_freezing_number :: FT    # Cloud number to ice number [1/kg/s]
    rain_freezing_mass :: FT       # Rain → ice mass from immersion freezing [kg/kg/s]
    rain_freezing_number :: FT     # Rain number to ice number [1/kg/s]

    # Rime splintering (Hallett-Mossop)
    splintering_mass :: FT         # New ice mass from splintering [kg/kg/s]
    splintering_number :: FT       # New ice number from splintering [1/kg/s]

    # Homogeneous freezing (T < -40°C, instantaneous)
    cloud_homogeneous_mass :: FT   # Cloud → ice from homogeneous freezing [kg/kg/s]
    cloud_homogeneous_number :: FT # Cloud number → ice [1/kg/s]
    rain_homogeneous_mass :: FT    # Rain → ice from homogeneous freezing [kg/kg/s]
    rain_homogeneous_number :: FT  # Rain number → ice [1/kg/s]
    homogeneous_number_excess :: FT # Frozen number above the ice number cap, not handed to ice [1/kg/s]

    # Above-freezing collection (T > T₀). Cloud collection goes to qʷⁱ in
    # liquid-fraction mode and sheds to rain otherwise; rain mass transfers only to qʷⁱ.
    cloud_warm_collection :: FT        # Cloud collected above T₀ [kg/kg/s]
    cloud_warm_collection_number :: FT # Cloud number loss from warm collection [1/kg/s]
    rain_warm_collection :: FT         # Rain collected above T₀ → qʷⁱ [kg/kg/s]
    rain_warm_collection_number :: FT  # Rain number loss from warm collection [1/kg/s]

    # Liquid-fraction wet growth: collected hydrometeors redirected to qʷⁱ when
    # collection exceeds freezing capacity.
    wet_growth_cloud :: FT             # Cloud collection redirected to qʷⁱ [kg/kg/s]
    wet_growth_rain :: FT              # Rain collection redirected to qʷⁱ [kg/kg/s]

    # Non-liquid-fraction wet growth shedding. Only excess cloud water is a new
    # rain-mass source; number includes excess cloud and recycled rain collection.
    wet_growth_shedding :: FT          # Excess cloud collection → rain mass [kg/kg/s]
    wet_growth_shedding_number :: FT   # Rain number from wet growth shedding [1/kg/s]

    # Warm/mixed-phase budget terms
    ccn_activation_mass :: FT          # Cloud-droplet activation mass rate (vapor → cloud) [kg/kg/s]
    ccn_activation_number :: FT        # Cloud-droplet activation number rate [1/kg/s] (AerosolActivation only)
    rain_condensation :: FT            # Rain condensation (vapor → rain) [kg/kg/s]
    coating_condensation :: FT         # Condensation on ice liquid coating [kg/kg/s]
    coating_evaporation :: FT          # Evaporation from ice liquid coating [kg/kg/s]

    # Wet growth rime densification
    # During wet growth, assume total soaking: qᶠ → qⁱ, bᶠ → qⁱ/ρ_rimeMax.
    wet_growth_densification_mass :: FT   # Rime mass source: (qⁱ - qᶠ)/τ [kg/kg/s]
    wet_growth_densification_volume :: FT # Rime volume change: (qⁱ/ρ_max - bᶠ)/τ [m³/kg/s]

    # DSD number correction feedback.
    # After lambda bounding, the DSD-consistent number may differ from the prognostic
    # number. The correction is expressed as a relaxation rate over sink_timescale rather
    # than as an instantaneous write-back.
    cloud_number_correction :: FT  # (nᶜˡ_bounded - nᶜˡ) / τ [1/kg/s]
    rain_number_correction :: FT   # (nʳ_bounded - nʳ) / τ [1/kg/s]
    ice_number_correction :: FT    # (nⁱ_lambda_bounded - nⁱ_global_bounded) / τ [1/kg/s]

    # G&M (2008) bounded supersaturation adjustment, also folded into
    # `condensation` so vapor and cloud tendencies include it automatically.
    # Carried separately so callers/tests can inspect the G&M contribution.
    # Sized as `ε / sink_limiting_timescale`, so Δt = sink_limiting_timescale
    # integrates the one-shot adjustment exactly (see
    # `prognostic_vapor_excess_adjustment`).
    prognostic_vapor_excess_adjustment :: FT
    # End-of-step vapor-excess recompute, (qᵛ_final - qᵛ⁺ˡ(T_final) - δqᵛ⁺ˡ_initial) / τ,
    # plus the external forcing -∂ₜqᵛ⁺ˡ (see `external_vapor_excess_forcing`).
    prognostic_vapor_excess_tendency :: FT
end

# The table-heavy process groups below are guarded by branches on the species and
# temperature they need, a deliberate exception to `ifelse`: each guard is implied by the gate inside
# the rates it skips, so a skipped group returns exactly the zero its own gate would, while
# warps in an ice-only anvil or in warm rain skip whole groups of lookups.
@inline function p3_phase1_rates(p3, ρ, ℳ, constants, state::P3DerivedState,
                                 temperature_tendency, pressure_tendency, Γ = nothing,
                                 distribution = nothing,
                                 exchange = ice_surface_exchange(p3, state.ρᵗʰ, constants))
    FT = typeof(ρ)

    # Unpack derived state (field access on concrete struct — GPU-safe)
    T = state.T
    qᵛ = state.qᵛ
    qᵛ⁺ˡ = state.qᵛ⁺ˡ
    qᵛ⁺ⁱ = state.qᵛ⁺ⁱ
    q = state.q
    Fᶠ = state.Fᶠ
    ρᶠ = state.ρᶠ
    Nᶜˡ = state.Nᶜˡ
    nⁱ = state.nⁱ
    nʳ = state.nʳ
    P = state.P

    # Transport properties (reconstructed as NamedTuple for existing function signatures)
    transport = p3_transport(state)
    rain = cell_rain_slope(state.cell)
    qʷⁱ = active_liquid_on_ice(p3, ℳ.qʷⁱ)

    # =========================================================================
    # Coupled cloud/rain/ice vapor growth and decay
    # =========================================================================
    vapor_rates = coupled_saturation_adjustment_rates(p3, ℳ.qᶜˡ, ℳ.qʳ, nʳ,
                                                      ℳ.qⁱ, qʷⁱ, nⁱ, qᵛ, qᵛ⁺ˡ, qᵛ⁺ⁱ,
                                                      Fᶠ, ρᶠ, T, P, ρ, constants,
                                                      transport, q,
                                                      state.μᶜˡ, state.λᶜˡ, state.nᶜˡ,
                                                      temperature_tendency, pressure_tendency,
                                                      state.lookups, Γ, rain, distribution)
    condensation = vapor_rates.condensation

    # Cloud droplet activation
    activating = p3_activation_vapor(p3, Γ, qᵛ, qᵛ⁺ˡ, distribution)
    activation = compute_cloud_droplet_activation(p3.aerosol, p3, ℳ.qᶜˡ, ℳ.nᶜˡ, ℳ.nᵃ,
                                                  activating.qᵛ, qᵛ⁺ˡ, T, ρ, constants)
    ccn_activation_mass = activation.mass * activating.fraction
    ccn_activation_number = activation.number * activating.fraction

    # =========================================================================
    # Rain processes
    # =========================================================================
    autoconversion = subgrid_autoconversion_rate(distribution, p3, ℳ.qᶜˡ, Nᶜˡ, ρ, ℳ.qʳ)
    accretion = subgrid_accretion_rate(distribution, p3, ℳ.qᶜˡ, ℳ.qʳ, ρ)
    cloud_self_collection = cloud_self_collection_rate(p3, ℳ.qᶜˡ, Nᶜˡ, ρ)
    rain_evaporation = vapor_rates.rain_evaporation
    rain_condensation = vapor_rates.rain_condensation
    rain_self_collection = rain_self_collection_rate(p3, ℳ.qʳ, nʳ, ρ, rain)
    rain_breakup = rain_breakup_rate(p3, ℳ.qʳ, nʳ, rain_self_collection, rain)

    # =========================================================================
    # Ice deposition/sublimation and wet-ice coating condensation/evaporation
    # =========================================================================
    # Both dry-ice deposition and wet-coating vapor exchange are gated on the total
    # ice reservoir qⁱ + qʷⁱ, which includes the liquid coating. Gating on qⁱ alone
    # would incorrectly disable vapor exchange for nearly melted, liquid-coated
    # particles.
    has_total_ice = total_ice_mass(ℳ.qⁱ, qʷⁱ) >= p3.minimum_mass_fraction
    deposition = ifelse(has_total_ice, vapor_rates.deposition, zero(FT))

    wet_ice_exchange_active = has_total_ice & tracks_liquid_on_ice(p3.process_rates)
    coating_condensation = ifelse(wet_ice_exchange_active,
                                  vapor_rates.coating_condensation, zero(FT))
    coating_evaporation = ifelse(wet_ice_exchange_active,
                                 vapor_rates.coating_evaporation, zero(FT))

    # Melting is zero at or below freezing, or without ice mass or number.
    melting_possible = (T > p3.process_rates.freezing_temperature) & (nⁱ > 0) & (ℳ.qⁱ > 0)
    partial_melting, complete_melting = if melting_possible
        melt_rates = ice_melting_rates(p3, ℳ.qⁱ, nⁱ, T, qᵛ, ρ, state.ρᵗʰ, constants, transport, state.lookups,
                                       exchange)
        melt_rates.partial_melting, melt_rates.complete_melting
    else
        zero(FT), zero(FT)
    end
    complete_melting = ifelse(tracks_liquid_on_ice(p3.process_rates),
                              complete_melting, complete_melting + partial_melting)
    partial_melting = ifelse(tracks_liquid_on_ice(p3.process_rates),
                             partial_melting, zero(FT))
    melting_number = ice_melting_number_rate(ℳ.qⁱ, nⁱ, complete_melting, p3.arithmetic)

    return P3Phase1Rates{FT}(condensation, ccn_activation_mass, ccn_activation_number,
                             autoconversion, accretion, cloud_self_collection,
                             rain_evaporation, rain_condensation, rain_self_collection, rain_breakup,
                             deposition, coating_condensation, coating_evaporation,
                             partial_melting, complete_melting, melting_number,
                             vapor_rates.cloud_relaxation, vapor_rates.rain_relaxation,
                             ifelse(has_total_ice, vapor_rates.ice_relaxation, zero(FT)))
end

@inline function p3_phase2_rates(p3, ρ, ℳ, constants, state::P3DerivedState,
                                 phase1::P3Phase1Rates, distribution = nothing,
                                 exchange = ice_surface_exchange(p3, state.ρᵗʰ, constants))
    FT = typeof(ρ)
    parameters = p3.process_rates
    T₀ = parameters.freezing_temperature

    # Unpack derived state
    (; T, qᵛ, qᵛ⁺ⁱ, Fᶠ, ρᶠ, qᶠ, bᶠ, Fˡ, Nᶜˡ, μᶜˡ, λᶜˡ, nⁱ, nʳ, lookups) = state
    transport = p3_transport(state)
    rain = cell_rain_slope(state.cell)

    qⁱ = ℳ.qⁱ
    qʷⁱ = active_liquid_on_ice(p3, ℳ.qʷⁱ)
    qᶜˡ = ℳ.qᶜˡ
    qʳ = ℳ.qʳ

    qᵐⁱⁿ = p3.minimum_mass_fraction
    ice_present = total_ice_mass(qⁱ, qʷⁱ) >= qᵐⁱⁿ
    cloud_and_ice_present = ice_present & (max(0, qᶜˡ) >= qᵐⁱⁿ)
    rain_and_ice_present = ice_present & (max(0, qʳ) >= qᵐⁱⁿ)

    # =========================================================================
    # Aggregation
    # =========================================================================
    aggregation = ice_present ? ice_aggregation_rate(p3, qⁱ, nⁱ, T, Fᶠ, ρᶠ, ρ, qʷⁱ, lookups) : zero(FT)

    # Global ice number limiter, expressed as a tendency on the *raw* prognostic
    # ℳ.nⁱ rather than on the locally pre-capped `state.nⁱ`, which is already
    # bounded and would make this limiter dead.
    maximum_ice_number = parameters.maximum_ice_number_density
    ice_number_limit = @withmath p3.arithmetic max(0, ℳ.nⁱ - maximum_ice_number / ρ) * parameters.inverse_sink_limiting_timescale

    # =========================================================================
    # Riming
    # =========================================================================
    # Cloud and rain collection by ice run the same kernels below and above freezing;
    # only the destination of the collected water differs. Each kernel is therefore
    # evaluated once with the gate open and split by temperature here, rather than
    # called twice with complementary gates.
    below_freezing = T <= T₀
    cloud_collection = cloud_and_ice_present ?
                       cloud_collection_mass_rate(p3, qᶜˡ, qⁱ, nⁱ, Fᶠ, ρᶠ, ρ, true, qʷⁱ, lookups) :
                       zero(FT)
    cloud_riming = ifelse(below_freezing, cloud_collection, zero(FT))
    cloud_riming_number = cloud_riming_number_rate(p3, qᶜˡ, Nᶜˡ, ρ, cloud_riming)
    # Mass and number share one Table 2 read.
    rain_collection_mass, rain_collection_number = rain_and_ice_present ?
                                                   rain_collection_rates(p3, qʳ, nʳ, qⁱ, nⁱ, Fᶠ, ρᶠ, ρ,
                                                                         true, qʷⁱ, lookups, rain) :
                                                   (zero(FT), zero(FT))
    rain_riming = ifelse(below_freezing, rain_collection_mass, zero(FT))
    rain_riming_number = ifelse(below_freezing, rain_collection_number, zero(FT))

    # Rime density
    # The rime density formula is indexed with the locally diagnosed cloud DSD, not
    # with prescribed cloud parameters, so μᶜˡ and λᶜˡ from `diagnose_cloud_size_distribution` are
    # passed through to the Cober-List rime density when Nᶜˡ is prognostic.
    # The fall speed is read at the shared Table-1 bracket, which is indexed with the
    # total ice mass. It enters only the Cober-List density of actively forming rime;
    # otherwise `rime_density` returns the unrimed density whatever the speed.
    qⁱ_total = total_ice_mass(qⁱ, qʷⁱ)
    rime_forming = (cloud_riming >= qᵐⁱⁿ) & (qᶜˡ >= qᵐⁱⁿ) & (T < T₀)
    # `rime_forming` is exactly the gate inside `rime_density`, whose closed branch returns
    # the clamped unrimed density, so skipping the Stokes/impact evaluation is exact.
    new_rime_density = if rime_forming
        𝕎ⁱ = ice_terminal_velocity_mass_weighted(p3, qⁱ_total, lookups)
        rime_density(p3, qᶜˡ, cloud_riming, T, 𝕎ⁱ, ρ, constants, transport, μᶜˡ, λᶜˡ)
    else
        clamp(parameters.unrimed_rime_density, parameters.minimum_rime_density,
              parameters.maximum_rime_density)
    end

    # =========================================================================
    # Wet growth capacity and collection rerouting
    # =========================================================================
    has_hydrometeors = (max(0, qᶜˡ) + max(0, qʳ)) >=
                       parameters.wet_growth_hydrometeor_threshold
    # Wet growth and refreezing share one surface heat balance. Both capacities are zero at
    # or above freezing or without ice number; the first is consumed only by wet growth
    # (which needs hydrometeors) and the second only by refreezing (which needs coating).
    capacity_needed = (T < T₀) & (nⁱ > 0) & (has_hydrometeors | (qʷⁱ > 0))
    raw_wet_growth_capacity, raw_freezing_capacity = capacity_needed ?
                                                     freezing_capacities(p3, nⁱ, T, qᵛ, ρ, state.ρᵗʰ, constants,
                                                                         transport, lookups, exchange) :
                                                     (zero(FT), zero(FT))
    wet_growth_capacity = ifelse(has_hydrometeors, raw_wet_growth_capacity, zero(FT))

    total_collection = cloud_riming + rain_riming
    is_wet_growth = has_hydrometeors &
                    (total_collection >= wet_growth_capacity + parameters.wet_growth_excess_threshold)

    liquid_fraction_wet_growth = tracks_liquid_on_ice(parameters) & is_wet_growth
    dry_wet_growth = !tracks_liquid_on_ice(parameters) & is_wet_growth
    retained_fraction = clamp(safe_divide(wet_growth_capacity, total_collection, zero(FT), p3.arithmetic), 0, 1)
    retained_cloud = cloud_riming * retained_fraction
    retained_rain = rain_riming * retained_fraction
    excess_cloud = cloud_riming - retained_cloud
    excess_rain = rain_riming - retained_rain

    # With prognostic liquid fraction, all collection becomes liquid coating. Without
    # it, the freezing-capacity portion becomes dense rime while only excess cloud
    # water is a new rain-mass source; excess collected rain simply returns to rain.
    wet_growth_cloud = liquid_fraction_wet_growth * cloud_riming
    wet_growth_rain = liquid_fraction_wet_growth * rain_riming
    cloud_riming = ifelse(liquid_fraction_wet_growth, zero(FT),
                          ifelse(dry_wet_growth, retained_cloud, cloud_riming))
    rain_riming = ifelse(liquid_fraction_wet_growth, zero(FT),
                         ifelse(dry_wet_growth, retained_rain, rain_riming))
    wet_growth_shedding = ifelse(dry_wet_growth, excess_cloud, zero(FT))
    wet_growth_shedding_number = ifelse(dry_wet_growth,
                                        (excess_cloud + excess_rain) * parameters.inverse_shed_drop_mass,
                                        zero(FT))
    new_rime_density = ifelse(dry_wet_growth, parameters.maximum_rime_density, new_rime_density)

    # Wet growth rime densification
    inverse_maximum_rime_density = parameters.inverse_maximum_rime_density
    densification_timescale = parameters.rime_densification_timescale
    qⁱ_safe = max(0, qⁱ)
    bᶠ_safe = max(bᶠ, FT(parameters.floors.mass_scale))
    wet_growth_densification_active = dry_wet_growth & (qⁱ_safe > p3.minimum_mass_fraction)
    wet_growth_densification_mass = @withmath p3.arithmetic max(0, qⁱ_safe - qᶠ) / densification_timescale
    wet_growth_densification_volume = @withmath p3.arithmetic (qⁱ_safe * inverse_maximum_rime_density - bᶠ_safe) /
                                                              densification_timescale
    wet_growth_densification_mass = ifelse(wet_growth_densification_active, wet_growth_densification_mass, zero(FT))
    wet_growth_densification_volume  = ifelse(wet_growth_densification_active, wet_growth_densification_volume,
                                              zero(FT))

    # =========================================================================
    # Shedding and refreezing
    # =========================================================================
    shedding = qʷⁱ > 0 ? shedding_rate(p3, qʷⁱ, nⁱ, Fᶠ, Fˡ, lookups) : zero(FT)
    shedding_number = shedding_number_rate(p3, shedding)
    refreezing = refreezing_rate_from_capacity(p3, qʷⁱ, raw_freezing_capacity)
    shedding = ifelse(tracks_liquid_on_ice(parameters), shedding, zero(FT))
    shedding_number = ifelse(tracks_liquid_on_ice(parameters), shedding_number, zero(FT))
    refreezing = ifelse(tracks_liquid_on_ice(parameters), refreezing, zero(FT))

    # Liquid fraction clipping
    small_liquid_fraction = parameters.liquid_fraction_clipping_threshold
    # The clips below drain whole reservoirs, so they keep `q / τ` (see
    # `compute_p3_process_rates`).
    clipping_timescale = parameters.refreezing_timescale
    qʷⁱ₊ = max(0, qʷⁱ)
    clip_freeze = tracks_liquid_on_ice(parameters) & (T < T₀) & (Fˡ < small_liquid_fraction) & (Fˡ > 0)
    refreezing = @withmath p3.arithmetic ifelse(clip_freeze, refreezing + qʷⁱ₊ / clipping_timescale, refreezing)

    # Whole-particle liquid-fraction and tiny-warm-ice clips. These predicates can
    # overlap, so form their union and transfer each reservoir exactly once.
    qⁱ_dry = max(0, qⁱ)
    qⁱ_total_clip = qⁱ_dry + qʷⁱ₊
    has_clip_mass = qⁱ_total_clip >= p3.minimum_mass_fraction
    warm_liquid_clip = (T >= T₀) & (Fˡ > 1 - small_liquid_fraction) & has_clip_mass
    high_liquid_fraction_clip = (Fˡ > parameters.complete_melting_liquid_fraction) & has_clip_mass
    tiny_warm_ice = (T >= T₀) & has_clip_mass &
                    (qⁱ_total_clip < parameters.tiny_ice_to_rain_threshold)
    liquid_fraction_clipping = tracks_liquid_on_ice(parameters) &
                               (warm_liquid_clip | high_liquid_fraction_clip)
    whole_particle_clipping = liquid_fraction_clipping | tiny_warm_ice
    complete_melting = @withmath p3.arithmetic ifelse(whole_particle_clipping, qⁱ_dry / clipping_timescale,
                                                      phase1.complete_melting)
    melting_number = @withmath p3.arithmetic ifelse(whole_particle_clipping,
                                                    max(0, ℳ.nⁱ) / clipping_timescale, phase1.melting_number)
    shedding = @withmath p3.arithmetic ifelse(whole_particle_clipping, qʷⁱ₊ / clipping_timescale, shedding)
    shedding_number = ifelse(whole_particle_clipping, zero(FT), shedding_number)
    refreezing = ifelse(whole_particle_clipping, zero(FT), refreezing)

    # =========================================================================
    # Ice nucleation
    # =========================================================================
    nucleation_existing_number = ifelse(whole_particle_clipping, zero(FT), nⁱ)
    nucleation_mass, nucleation_number, nucleation_fraction = deposition_nucleation_rate(
        p3, T, qᵛ, qᵛ⁺ⁱ, nucleation_existing_number, ρ, distribution, state.qᵛ⁺ˡ)
    immersion_freezing_possible = T <= parameters.maximum_immersion_freezing_temperature
    cloud_freezing_mass, cloud_freezing_number = immersion_freezing_possible & (max(0, qᶜˡ) >= qᵐⁱⁿ) ?
                                                 immersion_freezing_cloud_rate(p3, qᶜˡ, Nᶜˡ, T, ρ) :
                                                 (zero(FT), zero(FT))
    μʳ = zero(FT)
    rain_freezing_mass, rain_freezing_number = immersion_freezing_possible & (max(0, qʳ) >= qᵐⁱⁿ) ?
                                               immersion_freezing_rain_rate(p3, qʳ, nʳ, T, μʳ) :
                                               (zero(FT), zero(FT))

    # Rime splintering is not diagnosed here: `compute_p3_process_rates` recomputes it
    # from the sink-limited riming rates, which is the value every consumer sees.

    # Homogeneous freezing is diagnosed later from the post-process liquid residual
    # (see `compute_p3_process_rates`), so it is not computed here.

    # Above-freezing collection: the complementary halves of the two kernels
    # already evaluated above.
    cloud_warm_collection = ifelse(below_freezing, zero(FT), cloud_collection)
    cloud_warm_collection_number = cloud_riming_number_rate(p3, qᶜˡ, Nᶜˡ, ρ, cloud_warm_collection)
    # Number sink from above-freezing rain collection fires in both branches.
    full_rain_warm_collection = ifelse(below_freezing, zero(FT), rain_collection_mass)
    rain_warm_collection_number = ifelse(below_freezing, zero(FT), rain_collection_number)
    # Mass transfer of collected rain into qʷⁱ only happens in the liquid-fraction
    # branch. In the non-liquid path, collection of rain above freezing does not
    # impact total rain mass, so zero out rain_warm_collection in that case.
    rain_warm_collection = ifelse(tracks_liquid_on_ice(parameters), full_rain_warm_collection, zero(FT))

    return P3Phase2Rates{FT}(
        aggregation, ice_number_limit,
        cloud_riming, cloud_riming_number, rain_riming, rain_riming_number, new_rime_density,
        wet_growth_cloud, wet_growth_rain, wet_growth_shedding, wet_growth_shedding_number,
        wet_growth_densification_mass, wet_growth_densification_volume,
        shedding, shedding_number, refreezing, complete_melting, melting_number, whole_particle_clipping,
        nucleation_mass, nucleation_number, nucleation_fraction, cloud_freezing_mass, cloud_freezing_number, rain_freezing_mass,
        rain_freezing_number,
        cloud_warm_collection, cloud_warm_collection_number, rain_warm_collection, rain_warm_collection_number
    )
end

# Below the existing rain threshold nʳ is exactly zero. A trace of rain
# mass can still make the reciprocal overflow in the inactive pullback.
@inline function rain_evaporation_number_rate(nʳ, evaporation, qʳ, rain_active, arithmetic = IEEEArithmetic())
    denominator = ifelse(rain_active, qʳ, one(qʳ))
    numerator = ifelse(rain_active, nʳ * evaporation, zero(nʳ))
    return @withmath arithmetic numerator / denominator
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Compute all P3 process rates (Phase 1 and Phase 2) from a microphysical state.

This is the gridless version that accepts a `P3MicrophysicalState` directly,
suitable for use in GPU kernels where grid indexing is handled externally.

# Arguments
- `p3`: P3 microphysics scheme
- `ρ`: Air density [kg/m³]
- `ℳ`: P3MicrophysicalState containing all mixing ratios
- `𝒰`: Thermodynamic state
- `constants`: Thermodynamic constants

# Returns
- `P3ProcessRates` containing all computed rates
"""
@inline function compute_p3_process_rates(p3, ρ, ℳ, 𝒰, constants)
    surface_temperature = temperature(𝒰, constants)
    return compute_p3_process_rates(p3, ρ, ℳ, 𝒰, constants, nothing,
                                    surface_temperature, zero(ρ), zero(ρ))
end

@inline function compute_p3_process_rates(p3, ρ, ℳ, 𝒰, constants, properties)
    surface_temperature = temperature(𝒰, constants)
    return compute_p3_process_rates(p3, ρ, ℳ, 𝒰, constants, properties,
                                    surface_temperature, zero(ρ), zero(ρ))
end

@inline function compute_p3_process_rates(p3, ρ, ℳ, 𝒰, constants, properties,
                                          surface_temperature)
    return compute_p3_process_rates(p3, ρ, ℳ, 𝒰, constants, properties,
                                    surface_temperature, zero(ρ), zero(ρ))
end

# Temperature, thermodynamic density and the saturation humidities of the unadjusted state.
# The tendency kernel evaluates them once for its activity gate and hands them on, so the full
# evaluation does not repeat the Exner power and the saturation exponentials.
struct P3SaturationState{FT}
    T :: FT
    ρᵗʰ :: FT   # thermodynamic state density, at which saturation is evaluated
    qᵛ⁺ˡ :: FT
    # Saturation specific humidity over ice below the freezing temperature T₀ and over
    # liquid at or above it: the reference to which ice nucleation and deposition compare.
    ice_or_liquid_saturation_specific_humidity :: FT
end

@inline p3_saturation_state(p3, 𝒰, constants) = p3_saturation_state(p3, 𝒰, constants, temperature(𝒰, constants))

# With the temperature already diagnosed for this state (`model.temperature`, which `update_state!`
# computes from the same prognostic fields), so the potential temperature is not inverted again.
@inline function p3_saturation_state(p3, 𝒰, constants, T)
    ρᵗʰ = density(𝒰, constants, T)
    qᵛ⁺ˡ = saturation_specific_humidity(T, ρᵗʰ, constants, PlanarLiquidSurface())
    T₀ = p3.process_rates.freezing_temperature
    qᵛ⁺ⁱ = p3_ice_saturation_specific_humidity(T, ρᵗʰ, constants, T₀, qᵛ⁺ˡ)
    return P3SaturationState(T, ρᵗʰ, qᵛ⁺ˡ, qᵛ⁺ⁱ)
end

# With a diagnostic vapor excess the alignment leaves T, ρᵗʰ and qᵛ⁺ˡ untouched, so the
# ice saturation and the cloud size distribution of the unadjusted state still hold.
@inline adjusted_ice_saturation(::ProcessRate{FT, DiagnosticVaporExcess}, saturation, T, ρᵗʰ, constants, qᵛ⁺ˡ) where FT =
    saturation.ice_or_liquid_saturation_specific_humidity

@inline adjusted_ice_saturation(parameters::ProcessRate{FT, PrognosticVaporExcess}, saturation, T, ρᵗʰ, constants, qᵛ⁺ˡ) where FT =
    p3_ice_saturation_specific_humidity(T, ρᵗʰ, constants, parameters.freezing_temperature, qᵛ⁺ˡ)

@inline adjusted_cloud_size_distribution(::ProcessRate{FT, DiagnosticVaporExcess}, p3, qᶜˡ, nᶜˡ, ρ, properties) where FT =
    (; properties.Nᶜˡ, properties.nᶜˡ, properties.μᶜˡ, properties.λᶜˡ)

@inline adjusted_cloud_size_distribution(::ProcessRate{FT, DiagnosticVaporExcess}, p3, qᶜˡ, nᶜˡ, ρ, ::Nothing) where FT =
    diagnose_cloud_size_distribution(p3, qᶜˡ, nᶜˡ, ρ)

@inline adjusted_cloud_size_distribution(::ProcessRate{FT, PrognosticVaporExcess}, p3, qᶜˡ, nᶜˡ, ρ, properties) where FT =
    diagnose_cloud_size_distribution(p3, qᶜˡ, nᶜˡ, ρ)

# Everything from here down is `@inline`. A `@noinline` device function would receive `p3`
# (several KB of table handles), `ℳ`, `𝒰`, and `constants` as local-memory copies, and
# ptxas allocates registers over the whole call graph anyway.
@inline compute_p3_process_rates(p3, ρ, ℳ, 𝒰, constants, properties,
                                  surface_temperature, temperature_tendency, pressure_tendency) =
    compute_p3_process_rates(p3, ρ, ℳ, 𝒰, constants, properties,
                             surface_temperature, temperature_tendency, pressure_tendency,
                             nothing)

# `subgrid_statistics` are the statistics that the `condensation` option of P3 reads (`nothing` for
# `GridMeanCondensation`).
@inline function compute_p3_process_rates(p3, ρ, ℳ, 𝒰, constants, properties,
                                          surface_temperature,
                                          temperature_tendency,
                                          pressure_tendency,
                                          subgrid_statistics,
                                          liquid_stage = nothing,
                                          saturation = p3_saturation_state(p3, 𝒰, constants))
    FT = typeof(ρ)
    parameters = p3.process_rates
    T₀ = parameters.freezing_temperature

    # === SETUP ===
    qᶜˡ = ℳ.qᶜˡ
    qʳ = ℳ.qʳ
    nʳ = ℳ.nʳ
    qⁱ = ℳ.qⁱ
    nⁱ_raw = ℳ.nⁱ
    qʷⁱ_prognostic = ℳ.qʷⁱ
    qʷⁱ = active_liquid_on_ice(p3, qʷⁱ_prognostic)
    qʷⁱ_budget = ifelse(tracks_liquid_on_ice(parameters), qʷⁱ, max(0, qʷⁱ_prognostic))

    # The globally capped raw number is the baseline the ice-number correction
    # below relaxes towards; the bounded moments come from `p3_ice_moment_bounds`.
    nⁱ_global = @withmath p3.arithmetic min(max(0, nⁱ_raw), parameters.maximum_ice_number_density / ρ)

    rain_active = qʳ > p3.minimum_mass_fraction
    qʳ₊ = max(0, qʳ)
    nʳ_floored = max(nʳ, p3.minimum_number_per_unit_mass)
    # rain_slope_parameter and consistent_rime_state are pure functions of (ℳ, parameters);
    # when properties is supplied (hot path from p3_tendency_compute / p3_state_tendencies)
    # we reuse the values already computed in p3_process_properties.
    λʳ = isnothing(properties) ? rain_slope_parameter(qʳ₊, nʳ_floored, parameters, p3.arithmetic) : properties.λʳ
    nʳ = ifelse(rain_active, rain_number_from_slope(qʳ₊, λʳ, parameters), zero(FT))

    qᶠ, bᶠ, Fᶠ, ρᶠ = if isnothing(properties)
        rime_state = consistent_rime_state(p3, qⁱ, ℳ.qᶠ, ℳ.bᶠ)
        rime_state.qᶠ, rime_state.bᶠ, rime_state.Fᶠ, rime_state.ρᶠ
    else
        properties.qᶠ, properties.bᶠ, properties.Fᶠ, properties.ρᶠ
    end

    # The two branches must agree: `properties` carries exactly what `p3_process_properties`
    # derives from the same two helpers, so the fallback goes through them too rather
    # than restating the bounded-moment recipe.
    Fˡ, qⁱ_total, nⁱ, nⁱ_diagnostic, mean_ice_density = if isnothing(properties)
        Fˡ_diagnosed = liquid_fraction_on_ice(qⁱ, qʷⁱ, parameters.floors, p3.arithmetic)
        bounds = p3_ice_moment_bounds(p3, ρ, total_ice_mass(qⁱ, qʷⁱ), nⁱ_raw,
                                      Fᶠ, Fˡ_diagnosed, ρᶠ)
        Fˡ_diagnosed, bounds.qⁱ_total, bounds.nⁱ, bounds.nⁱ_diagnostic, bounds.ρ_mean
    else
        properties.Fˡ, properties.qⁱ_total, properties.nⁱ,
        properties.nⁱ_diagnostic, properties.ρ_mean
    end

    # Saturation uses the thermodynamic state density; the total density ρ weights the
    # tendencies (ρᵣ on the anelastic core). The alignment below updates ρᵗʰ and P.
    # `saturation` holds T, ρᵗʰ and the saturation humidities of the unadjusted state.
    T = saturation.T
    ρᵗʰ = saturation.ρᵗʰ
    qᵛ⁺ˡ = saturation.qᵛ⁺ˡ

    vapor_excess_adjustment = prognostic_vapor_excess_adjustment(
        p3, qᶜˡ, qᵛ⁺ˡ, ℳ.δqᵛ⁺ˡ, T, ρᵗʰ, 𝒰, constants)
    saturation_alignment_rate = vapor_excess_adjustment.rate
    qᶜˡ = vapor_excess_adjustment.qᶜˡ
    qᵛ = vapor_excess_adjustment.qᵛ
    T = vapor_excess_adjustment.T
    P = vapor_excess_adjustment.P
    q = vapor_excess_adjustment.q
    ρᵗʰ = vapor_excess_adjustment.ρᵗʰ
    qᵛ⁺ˡ = vapor_excess_adjustment.qᵛ⁺ˡ
    qᵛ⁺ⁱ = adjusted_ice_saturation(parameters, saturation, T, ρᵗʰ, constants, qᵛ⁺ˡ)
    transport = air_transport_properties(T, P, constants, p3.arithmetic)

    cloud = adjusted_cloud_size_distribution(parameters, p3, qᶜˡ, ℳ.nᶜˡ, ρ, properties)
    Nᶜˡ = cloud.Nᶜˡ
    ℳ_adjusted = P3MicrophysicalState(qᶜˡ, ℳ.nᶜˡ, qʳ, ℳ.nʳ, qⁱ, ℳ.nⁱ,
                                      qᶠ, bᶠ, qʷⁱ, qᵛ - qᵛ⁺ˡ, ℳ.nᵃ, ℳ.w)

    # One Table-1 bracket for the bounded population, shared by every ice-side read below.
    lookups = p3_ice_lookups(p3, qⁱ, qʷⁱ, nⁱ, Fᶠ, Fˡ, ρᶠ, ρ, T < T₀)

    # Build derived state struct (explicit type parameters keep the constructor
    # concrete for GPU compilation). The rate functions that need a heat capacity all use
    # the dry-air `cᵖᵈ` psychrometric convention (`liquid_psychrometric_correction` /
    # `ice_psychrometric_correction`), which is a scheme constant rather than a per-cell
    # quantity, so no cᵖᵐ is carried here. (The subgrid distribution forms its own psychrometric corrections with the
    # mixture heat capacity of `q`, see `p3_liquid_psychrometric_correction`.)
    # The rain slope's log and inverse and the Schmidt factor are shared by several rates.
    cell = P3CellDerivedState{FT}(P3RainSlope(λʳ, p3.arithmetic),
                                  schmidt_viscosity_factor(transport.ν, transport.Dᵛ,
                                                           parameters.floors, p3.arithmetic))
    state = P3DerivedState{FT, typeof(q), typeof(lookups), typeof(cell)}(nⁱ, nʳ, qᶠ, bᶠ, Fᶠ, ρᶠ,
                                                           Fˡ, Nᶜˡ, cloud.nᶜˡ,
                                                           cloud.μᶜˡ, cloud.λᶜˡ,
                                                           T, P, qᵛ, qᵛ⁺ˡ, qᵛ⁺ⁱ, q, ρᵗʰ,
                                                           transport.Dᵛ, transport.Kᵃ, transport.ν,
                                                           lookups, cell)

    # === PHASE 1 & 2 RATES ===
    # Subgrid supersaturation correlation of cloud condensation; `nothing` for `GridMeanCondensation`
    Γ = cloud_condensation_correlation(p3.condensation, subgrid_statistics, qᵛ, qᵛ⁺ˡ,
                                       ℳ_adjusted.qᶜˡ, q, T, P, ρ, constants, p3.arithmetic)

    # The placement of cloud liquid that every process reads, at the cloud's phase relaxation rate;
    # `nothing` unless `processes = AllProcesses()`. It sets the condensation correlation Γ too.
    # Ice relaxes the vapor from the smallest mass that `p3_vapor_relaxation_coefficients` counts.
    relaxing_ice = total_ice_mass(qⁱ, qʷⁱ) >= p3.minimum_mass_fraction
    distribution = subgrid_process_distribution(p3.condensation, subgrid_statistics, qᵛ, qᵛ⁺ˡ,
                                                ℳ_adjusted.qᶜˡ, q, T, constants, p3, ρ, transport, cloud, qᵛ⁺ⁱ, qⁱ,
                                                relaxing_ice)
    Γ = placed_condensation_correlation(distribution, Γ)

    # Melting and freezing read the same exchange at the surface of the ice
    exchange = ice_surface_exchange(p3, ρᵗʰ, constants)
    phase1 = p3_phase1_rates(p3, ρ, ℳ_adjusted, constants, state,
                             temperature_tendency, pressure_tendency, Γ, distribution, exchange)
    phase2 = p3_phase2_rates(p3, ρ, ℳ_adjusted, constants, state, phase1, distribution, exchange)

    # === EXTRACT RATES INTO LOCAL VARIABLES FOR SINK LIMITING ===
    # Phase 1
    condensation = phase1.condensation
    ccn_activation_mass = phase1.ccn_activation_mass
    ccn_activation_number = phase1.ccn_activation_number
    autoconversion = phase1.autoconversion
    accretion = phase1.accretion
    cloud_self_collection = phase1.cloud_self_collection
    rain_evaporation = phase1.rain_evaporation
    rain_condensation = phase1.rain_condensation
    rain_self_collection = phase1.rain_self_collection
    rain_breakup = phase1.rain_breakup
    deposition = phase1.deposition
    coating_condensation = phase1.coating_condensation
    coating_evaporation = phase1.coating_evaporation
    partial_melting = ifelse(phase2.whole_particle_clipping, zero(FT), phase1.partial_melting)
    complete_melting = phase2.complete_melting
    melting_number = phase2.melting_number
    whole_particle_clipping = phase2.whole_particle_clipping

    # Phase 2
    aggregation = phase2.aggregation
    ice_number_limit = phase2.ice_number_limit
    cloud_riming = phase2.cloud_riming
    cloud_riming_number = phase2.cloud_riming_number
    rain_riming = phase2.rain_riming
    rain_riming_number = phase2.rain_riming_number
    new_rime_density = phase2.new_rime_density
    wet_growth_cloud = phase2.wet_growth_cloud
    wet_growth_rain = phase2.wet_growth_rain
    wet_growth_shedding = phase2.wet_growth_shedding
    wet_growth_shedding_number = phase2.wet_growth_shedding_number
    wet_growth_excess_rain = ifelse(whole_particle_clipping, zero(FT),
                                    max(0,
                                        wet_growth_shedding_number * parameters.shed_drop_mass - wet_growth_shedding))
    wet_growth_densification_mass = phase2.wet_growth_densification_mass
    wet_growth_densification_volume = phase2.wet_growth_densification_volume
    shedding = phase2.shedding
    shedding_number = phase2.shedding_number
    inactive_coating_cleanup = @withmath p3.arithmetic ifelse(
        tracks_liquid_on_ice(parameters), zero(FT),
        qʷⁱ_budget / parameters.sink_limiting_timescale)
    shedding = shedding + inactive_coating_cleanup
    shedding_number = shedding_number + inactive_coating_cleanup * parameters.inverse_shed_drop_mass
    refreezing = phase2.refreezing
    # Deposition nucleation relaxes nⁱ toward the ice-nucleating particle number nⁱⁿᵖ at the
    # rate f (nⁱⁿᵖ - nⁱ) / τⁿᵘᶜ, f the nucleating fraction of the cell. Advanced by backward Euler
    # over a stage of length Δt it closes the gap by (nⁱⁿᵖ - nⁱ) f Δt / (τⁿᵘᶜ + f Δt) and never passes
    # nⁱⁿᵖ, which weights the explicit rate by τⁿᵘᶜ / (τⁿᵘᶜ + f Δt) (f = 1 or 0 without a subgrid
    # distribution). Without a stage (gridless rates, before the first time step) Δt = 0
    # and the explicit rate is kept.
    τⁿᵘᶜ = convert(FT, parameters.ice_nucleation_timescale)
    nucleation_interval = liquid_interval(liquid_stage, zero(FT))
    nucleation_weight = @withmath p3.arithmetic τⁿᵘᶜ / (τⁿᵘᶜ + phase2.nucleation_fraction * nucleation_interval)
    nucleation_mass = nucleation_weight * phase2.nucleation_mass
    nucleation_number = nucleation_weight * phase2.nucleation_number
    cloud_freezing_mass = phase2.cloud_freezing_mass
    cloud_freezing_number = phase2.cloud_freezing_number
    rain_freezing_mass = phase2.rain_freezing_mass
    rain_freezing_number = phase2.rain_freezing_number
    cloud_warm_collection = phase2.cloud_warm_collection
    cloud_warm_collection_number = phase2.cloud_warm_collection_number
    rain_warm_collection = phase2.rain_warm_collection
    rain_warm_collection_number = phase2.rain_warm_collection_number

    # These clips are pre-process whole-particle transfers:
    # the original ice particle is gone before collection, vapor growth, or
    # aggregation is evaluated. Retain independent new-ice sources (nucleation and
    # freezing), but suppress every process that requires the clipped particle.
    deposition = ifelse(whole_particle_clipping, zero(FT), deposition)
    coating_condensation = ifelse(whole_particle_clipping, zero(FT), coating_condensation)
    coating_evaporation = ifelse(whole_particle_clipping, zero(FT), coating_evaporation)
    aggregation = ifelse(whole_particle_clipping, zero(FT), aggregation)
    ice_number_limit = ifelse(whole_particle_clipping, zero(FT), ice_number_limit)
    cloud_riming = ifelse(whole_particle_clipping, zero(FT), cloud_riming)
    cloud_riming_number = ifelse(whole_particle_clipping, zero(FT), cloud_riming_number)
    rain_riming = ifelse(whole_particle_clipping, zero(FT), rain_riming)
    rain_riming_number = ifelse(whole_particle_clipping, zero(FT), rain_riming_number)
    wet_growth_cloud = ifelse(whole_particle_clipping, zero(FT), wet_growth_cloud)
    wet_growth_rain = ifelse(whole_particle_clipping, zero(FT), wet_growth_rain)
    wet_growth_shedding = ifelse(whole_particle_clipping, zero(FT), wet_growth_shedding)
    wet_growth_shedding_number = ifelse(whole_particle_clipping, zero(FT), wet_growth_shedding_number)
    wet_growth_densification_mass = ifelse(whole_particle_clipping, zero(FT), wet_growth_densification_mass)
    wet_growth_densification_volume = ifelse(whole_particle_clipping, zero(FT), wet_growth_densification_volume)
    cloud_warm_collection = ifelse(whole_particle_clipping, zero(FT), cloud_warm_collection)
    cloud_warm_collection_number = ifelse(whole_particle_clipping, zero(FT), cloud_warm_collection_number)
    rain_warm_collection = ifelse(whole_particle_clipping, zero(FT), rain_warm_collection)
    rain_warm_collection_number = ifelse(whole_particle_clipping, zero(FT), rain_warm_collection_number)

    # Track clip-only contributions separately so rime mass and volume can be
    # drained exactly instead of assuming the beginning-of-stage rime fraction.
    clipping_dry_mass = ifelse(whole_particle_clipping, complete_melting, zero(FT))
    clipping_rime_mass = @withmath p3.arithmetic ifelse(whole_particle_clipping, qᶠ / parameters.refreezing_timescale,
                                                        zero(FT))
    clipping_rime_volume = @withmath p3.arithmetic ifelse(whole_particle_clipping, bᶠ / parameters.refreezing_timescale,
                                                          zero(FT))

    # === SINK LIMITING ===
    sink_timescale = parameters.sink_limiting_timescale
    inverse_sink_limiting_timescale = parameters.inverse_sink_limiting_timescale
    # Reservoir drains (`q / τ`) keep the division: the limiters compare `rate × τ` with
    # the reservoir, and `q / τ × τ` round-trips to `q` where `q × (1/τ) × τ` can land an
    # ulp above it, which would trip `sink_limiting_factor`'s `eps` floor.

    liquid_Δt = liquid_interval(liquid_stage, sink_timescale)
    # Convert implicit rates to equivalent rates for the explicit reservoir budgets.
    liquid_weight = @withmath p3.arithmetic liquid_Δt / sink_timescale

    # --- Vapor sinks ---
    # The saturation-adjustment caps are applied before the per-species conservation
    # budgets, so the cloud/rain/ice budgets below must see the final vapor-limited
    # rates.
    qᵗ = q.vapor + q.liquid + q.ice
    liquid_rates = limit_liquid_vapor_rates(condensation, ccn_activation_mass, ccn_activation_number,
                                            rain_condensation, rain_evaporation, coating_condensation,
                                            coating_evaporation,
                                            qᵛ, qᵛ⁺ˡ, T, P, constants, sink_timescale,
                                            temperature_tendency, pressure_tendency, Γ, p3.arithmetic)
    # On the grid, the liquid vapor exchange and activation are instead advanced implicitly over
    # the coming stage (see `implicit_liquid_relaxation.jl`); the explicit caps above stay the
    # gridless path and the fallback before the first time step.
    # The stage is read here, where it is first needed, rather than carried through the rates.
    relaxation_stage = liquid_relaxation_stage(liquid_stage, p3.aerosol, ρ, p3.arithmetic)
    liquid_rates = implicit_liquid_vapor_rates(relaxation_stage, liquid_rates, p3, ρ, ℳ_adjusted, state, constants,
                                               vapor_excess_adjustment.cloud_water_adjustment,
                                               phase1.cloud_relaxation, phase1.rain_relaxation, Γ,
                                               temperature_tendency, pressure_tendency,
                                               distribution)
    # The ice-phase caps follow whichever liquid rates were chosen, so they are evaluated once.
    vapor_rates = limit_ice_vapor_rates(liquid_rates, deposition, nucleation_mass, nucleation_number, qᵛ, T, P, qᵗ,
                                        constants,
                                        sink_timescale, T₀, temperature_tendency, pressure_tendency, liquid_Δt,
                                        stage_vapor_offset(relaxation_stage, FT),
                                        stage_rain(relaxation_stage, FT),
                                        stage_coating(relaxation_stage, FT),
                                        stage_vapor_tendency(relaxation_stage, FT),
                                        stage_ice_relaxation(relaxation_stage,
                                                             ifelse(whole_particle_clipping, zero(FT),
                                                                    phase1.ice_relaxation)),
                                        p3.process_rates, distribution, p3.arithmetic)
    condensation = vapor_rates.condensation
    ccn_activation_mass = vapor_rates.ccn_activation_mass
    ccn_activation_number = vapor_rates.ccn_activation_number
    rain_condensation = vapor_rates.rain_condensation
    rain_evaporation = vapor_rates.rain_evaporation
    deposition = vapor_rates.deposition
    coating_condensation = vapor_rates.coating_condensation
    coating_evaporation = vapor_rates.coating_evaporation
    nucleation_mass = vapor_rates.nucleation_mass
    nucleation_number = vapor_rates.nucleation_number

    # --- Cloud liquid sinks ---
    # The per-species conservation budget splits the signed condensation rate into a
    # non-negative source and a non-negative evaporation sink, and counts the sink in
    # the cloud sink total. Track the negative part of `condensation` as a sink magnitude here
    # so it gets rescaled alongside the other cloud sinks when the budget would
    # over-deplete `qᶜˡ`.
    #
    # Where the liquid vapor exchange is relaxed implicitly over the coming stage, cloud and rain
    # evaporation are already advanced over that stage, and are bounded by what it leaves of
    # cloud and rain in the tendency kernel (`p3_sink_fractions`). They are left out of the
    # budgets over `sink_limiting_timescale` here, which would cap them a second time when the
    # stage is shorter than that timescale or starts from more cloud than the rates see.
    implicit_evaporation = liquid_relaxation_is_active(liquid_stage)
    cloud_evaporation = ifelse(implicit_evaporation, zero(FT), max(0, -condensation))
    cloud_source_total = (max(0, condensation) + ccn_activation_mass) * liquid_weight
    # Homogeneous freezing is applied after all ordinary process budgets below,
    # consistent with its place in the process ordering. Do not reserve liquid here:
    # ordinary cloud processes first act on the full cloud reservoir.
    cloud_available = max(0, qᶜˡ) + cloud_source_total * sink_timescale
    cloud_sink_total = autoconversion + accretion + cloud_riming + cloud_freezing_mass +
                       cloud_warm_collection + wet_growth_cloud + wet_growth_shedding + cloud_evaporation
    cloud_limiting_factor = sink_limiting_factor(cloud_sink_total, cloud_available, sink_timescale, p3.arithmetic)
    autoconversion      = autoconversion * cloud_limiting_factor
    accretion          = accretion * cloud_limiting_factor
    cloud_riming     = cloud_riming * cloud_limiting_factor
    cloud_riming_number   = cloud_riming_number * cloud_limiting_factor
    cloud_freezing_mass   = cloud_freezing_mass * cloud_limiting_factor
    cloud_freezing_number   = cloud_freezing_number * cloud_limiting_factor
    cloud_warm_collection  = cloud_warm_collection * cloud_limiting_factor
    cloud_warm_collection_number  = cloud_warm_collection_number * cloud_limiting_factor
    wet_growth_cloud      = wet_growth_cloud * cloud_limiting_factor
    wet_growth_shedding       = wet_growth_shedding * cloud_limiting_factor
    condensation          = ifelse((condensation < 0) & !implicit_evaporation, condensation * cloud_limiting_factor,
                                   condensation)

    cloud_warm_to_ice = ifelse(tracks_liquid_on_ice(parameters), cloud_warm_collection, zero(FT))
    cloud_warm_to_rain = ifelse(tracks_liquid_on_ice(parameters), zero(FT), cloud_warm_collection)

    # Sublimation number loss, taken from the unlimited `deposition` before any budget
    # scales it; the loop below then scales `sublimation_number` wherever it scales `deposition`.
    sublimation_rate = max(0, -deposition)
    sublimation_number = sublimation_rate * safe_divide(max(0, nⁱ),
                                                        max(qⁱ, FT(parameters.floors.mass_scale)),
                                                        zero(FT), p3.arithmetic)

    # Wet-ice coating condensation/evaporation comes from the coupled
    # saturation adjustment (P3CoupledVaporRates). The dry/wet exclusivity is
    # enforced inside that formula via εⁱ / εʷⁱ activation.

    # Rain, dry ice, total ice, and coating exchange mass with one another.
    # A single sequential limiter pass can credit a source that a later donor
    # limiter subsequently reduces. Re-project the four donor budgets a
    # configurable number of times; every projection only reduces rates, so
    # this converges monotonically while remaining allocation-free and GPU-safe.
    #
    # Iteration 0 is the first pass, which historically ran the rain / total-ice
    # / coating budgets before the dry-ice budget joined the cycle. Gating
    # `dry_ice_limiting_factor` to 1 there reproduces that exactly — multiplying by one is
    # exact — while keeping every budget written once, so a new rate cannot be
    # added to the first pass and forgotten in the re-projections.
    for iteration in 0:parameters.coupled_sink_limiting_iterations
        dry_ice_source_total = max(0, deposition) + cloud_riming + rain_riming + refreezing +
                               nucleation_mass + cloud_freezing_mass + rain_freezing_mass
        dry_ice_available = max(0, qⁱ) + dry_ice_source_total * sink_timescale
        dry_ice_sink_total = partial_melting + complete_melting + max(0, -deposition)
        dry_ice_limiting_factor = ifelse(iteration > 0,
                                         sink_limiting_factor(dry_ice_sink_total, dry_ice_available,
                                         sink_timescale, p3.arithmetic),
                           one(FT))
        partial_melting = partial_melting * dry_ice_limiting_factor
        complete_melting = complete_melting * dry_ice_limiting_factor
        melting_number = melting_number * dry_ice_limiting_factor
        clipping_dry_mass = clipping_dry_mass * dry_ice_limiting_factor
        clipping_rime_mass = clipping_rime_mass * dry_ice_limiting_factor
        clipping_rime_volume = clipping_rime_volume * dry_ice_limiting_factor
        deposition = ifelse(deposition < 0, deposition * dry_ice_limiting_factor, deposition)
        sublimation_number = sublimation_number * dry_ice_limiting_factor

        rain_source_total = autoconversion + accretion + complete_melting + shedding + wet_growth_shedding +
                            cloud_warm_to_rain + rain_condensation * liquid_weight
        rain_available = max(0, qʳ) + rain_source_total * sink_timescale
        rain_sink_total = rain_riming + rain_freezing_mass + rain_warm_collection + wet_growth_rain +
                          ifelse(implicit_evaporation, zero(FT), rain_evaporation)
        rain_limiting_factor = sink_limiting_factor(rain_sink_total, rain_available, sink_timescale, p3.arithmetic)
        rain_riming = rain_riming * rain_limiting_factor
        rain_riming_number = rain_riming_number * rain_limiting_factor
        rain_freezing_mass = rain_freezing_mass * rain_limiting_factor
        rain_freezing_number = rain_freezing_number * rain_limiting_factor
        rain_warm_collection = rain_warm_collection * rain_limiting_factor
        rain_warm_collection_number = rain_warm_collection_number * rain_limiting_factor
        wet_growth_rain = wet_growth_rain * rain_limiting_factor
        rain_evaporation = ifelse(implicit_evaporation, rain_evaporation, rain_evaporation * rain_limiting_factor)
        wet_growth_excess_rain = wet_growth_excess_rain * rain_limiting_factor
        wet_growth_shedding_number = (wet_growth_shedding + wet_growth_excess_rain) * parameters.inverse_shed_drop_mass

        total_ice_source_total = max(0, deposition) + cloud_riming + rain_riming +
                                 nucleation_mass + cloud_freezing_mass + rain_freezing_mass +
                                 cloud_warm_to_ice + rain_warm_collection +
                                 wet_growth_cloud + wet_growth_rain + coating_condensation
        total_ice_available = max(total_ice_mass(qⁱ, qʷⁱ_budget), FT(0)) +
                              total_ice_source_total * sink_timescale
        total_ice_sink_total = complete_melting + max(0, -deposition) + shedding + coating_evaporation
        total_ice_limiting_factor = sink_limiting_factor(total_ice_sink_total,
                                                         total_ice_available, sink_timescale, p3.arithmetic)
        complete_melting = complete_melting * total_ice_limiting_factor
        melting_number = melting_number * total_ice_limiting_factor
        clipping_dry_mass = clipping_dry_mass * total_ice_limiting_factor
        clipping_rime_mass = clipping_rime_mass * total_ice_limiting_factor
        clipping_rime_volume = clipping_rime_volume * total_ice_limiting_factor
        deposition = ifelse(deposition < 0, deposition * total_ice_limiting_factor, deposition)
        sublimation_number = sublimation_number * total_ice_limiting_factor
        shedding = shedding * total_ice_limiting_factor
        shedding_number = shedding_number * total_ice_limiting_factor
        coating_evaporation = coating_evaporation * total_ice_limiting_factor

        qʷⁱ_source_total = partial_melting + cloud_warm_to_ice + rain_warm_collection +
                           wet_growth_cloud + wet_growth_rain + coating_condensation
        qʷⁱ_available = max(0, qʷⁱ_budget) + qʷⁱ_source_total * sink_timescale
        qʷⁱ_sink_total = shedding + refreezing + coating_evaporation
        coating_limiting_factor = sink_limiting_factor(qʷⁱ_sink_total, qʷⁱ_available, sink_timescale, p3.arithmetic)
        shedding = shedding * coating_limiting_factor
        shedding_number = shedding_number * coating_limiting_factor
        refreezing = refreezing * coating_limiting_factor
        coating_evaporation = coating_evaporation * coating_limiting_factor
        complete_melting = ifelse(whole_particle_clipping,
                                  complete_melting * coating_limiting_factor, complete_melting)
        melting_number = ifelse(whole_particle_clipping, melting_number * coating_limiting_factor, melting_number)
        clipping_dry_mass = ifelse(whole_particle_clipping,
                                   clipping_dry_mass * coating_limiting_factor,
                                   clipping_dry_mass)
        clipping_rime_mass = ifelse(whole_particle_clipping,
                                    clipping_rime_mass * coating_limiting_factor,
                                    clipping_rime_mass)
        clipping_rime_volume = ifelse(whole_particle_clipping,
                                      clipping_rime_volume * coating_limiting_factor,
                                      clipping_rime_volume)
    end

    # The re-projections above shrink the cyclic withdrawals geometrically but, after a finite
    # number of passes, a donor can still be charged against a source that a later budget
    # reduced (rain against the shedding and melting that the ice budgets cut). Close the cycle
    # with one common factor φ on every transfer among rain, dry ice and the coating, and on
    # their sinks to vapor. For each of the four reservoirs x (dry ice `i`, rain `r`, total ice
    # `ti` and coating `wi`), let q̃ˣ be its content plus what vapor and cloud supply over τ, and
    # q̇ˣ_net the net rate of its coupled transfers. φ is the largest factor, at most one, with
    #
    #     q̃ˣ + φ τ q̇ˣ_net ≥ 0    for every x.
    #
    # The supplies from vapor and cloud are already limited by their own donors and are left as
    # they are. Every transfer is scaled on both of its sides, so water is conserved, and φ is
    # exactly one wherever the passes above already balance the budgets. The rates are named as
    # in the P3 notation of the documentation; a pair of species is donor, then recipient.
    τ = sink_timescale

    # Supplies from vapor and cloud
    q̇_dep = max(0, deposition)
    q̇_nucl = nucleation_mass
    q̇_auto = autoconversion
    q̇_accr = accretion
    q̇_wsh = wet_growth_shedding
    q̇ᶜˡ_rime = cloud_riming
    q̇ᶜˡ_immf = cloud_freezing_mass
    q̇ᶜˡ_wet = wet_growth_cloud
    q̇ᶜˡʷⁱ_col = cloud_warm_to_ice
    q̇ᶜˡʳ_col = cloud_warm_to_rain
    q̇ʳ_cond = rain_condensation * liquid_weight
    q̇ʷⁱ_cond = coating_condensation

    # Coupled transfers, and sinks to vapor
    q̇ʳ_rime = rain_riming
    q̇ʳ_immf = rain_freezing_mass
    q̇ʳ_col = rain_warm_collection
    q̇ʳ_wet = wet_growth_rain
    q̇ʳ_evap = ifelse(implicit_evaporation, zero(FT), rain_evaporation)
    q̇_mltᵖ = partial_melting
    q̇_mltᶠ = complete_melting
    q̇_shed = shedding
    q̇_refr = refreezing
    q̇_sub = max(0, -deposition)
    q̇ʷⁱ_evap = coating_evaporation

    q̃ⁱ = max(0, qⁱ) + τ * (q̇_dep + q̇ᶜˡ_rime + q̇_nucl + q̇ᶜˡ_immf)
    q̃ʳ = max(0, qʳ) + τ * (q̇_auto + q̇_accr + q̇_wsh + q̇ᶜˡʳ_col + q̇ʳ_cond)
    q̃ᵗⁱ = max(0, total_ice_mass(qⁱ, qʷⁱ_budget)) +
          τ * (q̇_dep + q̇ᶜˡ_rime + q̇_nucl + q̇ᶜˡ_immf + q̇ᶜˡʷⁱ_col + q̇ᶜˡ_wet + q̇ʷⁱ_cond)
    q̃ʷⁱ = max(0, qʷⁱ_budget) + τ * (q̇ᶜˡʷⁱ_col + q̇ᶜˡ_wet + q̇ʷⁱ_cond)

    q̇ⁱ_net = q̇ʳ_rime + q̇_refr + q̇ʳ_immf - q̇_mltᵖ - q̇_mltᶠ - q̇_sub
    q̇ʳ_net = q̇_mltᶠ + q̇_shed - q̇ʳ_rime - q̇ʳ_immf - q̇ʳ_col - q̇ʳ_wet - q̇ʳ_evap
    q̇ᵗⁱ_net = q̇ʳ_rime + q̇ʳ_immf + q̇ʳ_col + q̇ʳ_wet - q̇_mltᶠ - q̇_sub - q̇_shed - q̇ʷⁱ_evap
    q̇ʷⁱ_net = q̇_mltᵖ + q̇ʳ_col + q̇ʳ_wet - q̇_shed - q̇_refr - q̇ʷⁱ_evap

    φ = min(sink_limiting_factor(max(0, -q̇ⁱ_net), q̃ⁱ, τ, p3.arithmetic),
            sink_limiting_factor(max(0, -q̇ʳ_net), q̃ʳ, τ, p3.arithmetic),
            sink_limiting_factor(max(0, -q̇ᵗⁱ_net), q̃ᵗⁱ, τ, p3.arithmetic),
            sink_limiting_factor(max(0, -q̇ʷⁱ_net), q̃ʷⁱ, τ, p3.arithmetic))

    rain_riming = φ * q̇ʳ_rime
    rain_freezing_mass = φ * q̇ʳ_immf
    rain_warm_collection = φ * q̇ʳ_col
    wet_growth_rain = φ * q̇ʳ_wet
    rain_evaporation = ifelse(implicit_evaporation, rain_evaporation, φ * rain_evaporation)
    partial_melting = φ * q̇_mltᵖ
    complete_melting = φ * q̇_mltᶠ
    shedding = φ * q̇_shed
    refreezing = φ * q̇_refr
    deposition = ifelse(deposition < 0, φ * deposition, deposition)
    coating_evaporation = φ * q̇ʷⁱ_evap

    # The number, rime and clipping companions of the scaled transfers
    rain_riming_number = φ * rain_riming_number
    rain_freezing_number = φ * rain_freezing_number
    rain_warm_collection_number = φ * rain_warm_collection_number
    melting_number = φ * melting_number
    shedding_number = φ * shedding_number
    sublimation_number = φ * sublimation_number
    clipping_dry_mass = φ * clipping_dry_mass
    clipping_rime_mass = φ * clipping_rime_mass
    clipping_rime_volume = φ * clipping_rime_volume
    wet_growth_excess_rain = φ * wet_growth_excess_rain
    wet_growth_shedding_number = (wet_growth_shedding + wet_growth_excess_rain) * parameters.inverse_shed_drop_mass

    qⁱ_total_coat = max(total_ice_mass(qⁱ, qʷⁱ), FT(parameters.floors.mass_scale))
    coating_evaporation_number = coating_evaporation * safe_divide(max(0, nⁱ), qⁱ_total_coat, zero(FT), p3.arithmetic)

    # Recompute splintering from sink-limited riming rates
    # D = (6 m̄ / (π ρ̄))^(1/3) with m̄ = qⁱ_total / nⁱ_diagnostic, as one quotient.
    mean_diameter = @withmath p3.arithmetic cbrt(FT(6 / π) * qⁱ_total / (nⁱ_diagnostic * mean_ice_density))
    qᶜˡ_splintering_rate, qʳ_splintering_rate, splintering_number = rime_splintering_rates(
        p3, cloud_riming, rain_riming, T, mean_diameter, Fˡ, surface_temperature, qᶠ)
    qᶜˡ_splintering_rate = min(qᶜˡ_splintering_rate, max(0, cloud_riming))
    qʳ_splintering_rate = min(qʳ_splintering_rate, max(0, rain_riming))
    splintering_mass = qᶜˡ_splintering_rate + qʳ_splintering_rate

    # Reconstruct the ordinary post-process ice reservoirs. A second Fˡ > 0.99 clip
    # is applied after these processes, so a particle that crosses the threshold
    # during melting must transfer its residual mass and number as a whole. The
    # dry-ice projection above guarantees these residuals are non-negative before
    # the clip is diagnosed.
    dry_ice_source_total = deposition + cloud_riming + rain_riming + refreezing +
                           nucleation_mass + cloud_freezing_mass + rain_freezing_mass
    dry_ice_sink_total = partial_melting + complete_melting
    dry_ice_remaining = max(0, qⁱ +
                            (dry_ice_source_total - dry_ice_sink_total) * sink_timescale)

    qʷⁱ_source_total = partial_melting + cloud_warm_to_ice + rain_warm_collection +
                       wet_growth_cloud + wet_growth_rain + coating_condensation
    qʷⁱ_sink_total = shedding + refreezing + coating_evaporation
    qʷⁱ_remaining = max(0, qʷⁱ_budget +
                        (qʷⁱ_source_total - qʷⁱ_sink_total) * sink_timescale)
    total_ice_remaining = dry_ice_remaining + qʷⁱ_remaining
    liquid_fraction_remaining = safe_divide(qʷⁱ_remaining, total_ice_remaining,
                                            zero(FT), p3.arithmetic)
    post_process_clipping_active = tracks_liquid_on_ice(parameters) &
                                   (total_ice_remaining >= p3.minimum_mass_fraction) &
                                   (liquid_fraction_remaining > 1 - parameters.liquid_fraction_clipping_threshold)

    # Rime companions are reconstructed with the same formulas used by the
    # prognostic tendencies, excluding homogeneous freezing, which occurs after
    # this clip in the process ordering.
    ordinary_complete_melting = max(0, complete_melting - clipping_dry_mass)
    ordinary_total_melting = partial_melting + ordinary_complete_melting
    sublimation = max(0, -deposition)
    rime_mass_gain = cloud_riming + rain_riming + refreezing + cloud_freezing_mass + rain_freezing_mass +
                     wet_growth_densification_mass
    rime_mass_loss = Fᶠ * (ordinary_total_melting + sublimation) +
                     clipping_rime_mass
    rime_mass_remaining = max(0, qᶠ + (rime_mass_gain - rime_mass_loss) * sink_timescale)

    rime_density_safe = max(ρᶠ, parameters.minimum_rime_density)
    new_rime_density_safe = max(new_rime_density, parameters.minimum_rime_density)
    inverse_rime_density_safe = @withmath p3.arithmetic 1 / rime_density_safe
    rime_volume_gain = @withmath p3.arithmetic cloud_riming / new_rime_density_safe +
                                               (rain_riming + refreezing + cloud_freezing_mass + rain_freezing_mass) *
                                               parameters.inverse_maximum_rime_density + wet_growth_densification_volume
    rime_volume_loss = Fᶠ * (ordinary_total_melting + sublimation) *
                       inverse_rime_density_safe + clipping_rime_volume
    # bᶠ (ρⁱ - ρᶠ) melt / (ρᶠ qⁱ) with bᶠ = Fᶠ qⁱ / ρᶠ, so qⁱ cancels.
    melt_densification = Fᶠ * (parameters.pure_ice_density - rime_density_safe) *
                         ordinary_total_melting * inverse_rime_density_safe^2
    densification_active = (rime_density_safe < parameters.pure_ice_density) &
                           !tracks_liquid_on_ice(parameters)
    melt_densification = ifelse(densification_active, melt_densification, zero(FT))
    rime_volume_after_ordinary_processes = max(
        0, bᶠ + (rime_volume_gain - rime_volume_loss) * sink_timescale)
    maximum_melt_densification = @withmath p3.arithmetic rime_volume_after_ordinary_processes / sink_timescale
    melt_densification = min(melt_densification, maximum_melt_densification)
    rime_volume_remaining = max(
        0, rime_volume_after_ordinary_processes - melt_densification * sink_timescale)

    ice_number_correction = ifelse(whole_particle_clipping, zero(FT),
                                   (nⁱ - nⁱ_global) * inverse_sink_limiting_timescale)

    # Immersion freezing removes whole drops, so it cannot freeze more drops than rain
    # holds. The mass budget `rain_limiting_factor` does not bound the number: the per-drop freezing
    # rate is uncapped, and rain mass sources (shedding, melting) can keep `rain_limiting_factor`
    # near one while the frozen number exceeds the drops present. Limit the frozen
    # number against the existing drops plus the drops that sources deliver.
    rain_freezing_number_available = @withmath p3.arithmetic max(0, nʳ) / sink_timescale +
                                                             autoconversion * inverse_rain_seed_drop_mass(p3) +
                                                             shedding_number + wet_growth_shedding_number
    rain_freezing_number = min(rain_freezing_number, rain_freezing_number_available)

    ice_number_source_total = nucleation_number + cloud_freezing_number + rain_freezing_number + splintering_number
    # Global and DSD corrections conceptually replace the raw population with
    # the bounded one before physical processes act. Give particle-removing
    # melting/sublimation priority, then limit number-only aggregation to the
    # population that remains. A pre-process whole-particle clip instead drains
    # the raw population directly and suppresses both corrections.
    number_after_correction = ifelse(whole_particle_clipping, nⁱ_raw, nⁱ)
    particle_sink_capacity = @withmath p3.arithmetic max(
        0, number_after_correction / sink_timescale + ice_number_source_total)
    melting_number = min(melting_number, particle_sink_capacity)
    particle_sink_capacity = max(0, particle_sink_capacity - melting_number)
    sublimation_number = min(sublimation_number, particle_sink_capacity)
    coating_evaporation_number = min(coating_evaporation_number, max(0, particle_sink_capacity - sublimation_number))
    sublimation_number += coating_evaporation_number
    number_available_for_aggregation = max(0, particle_sink_capacity - sublimation_number)
    aggregation = min(aggregation, number_available_for_aggregation)
    ice_number_sink_total = melting_number + sublimation_number + aggregation
    ice_number_remaining = max(0, number_after_correction +
                               (ice_number_source_total - ice_number_sink_total) *
                               sink_timescale)

    post_clip_dry_mass = @withmath p3.arithmetic ifelse(post_process_clipping_active,
                                                        dry_ice_remaining / sink_timescale, zero(FT))
    post_clip_coating = @withmath p3.arithmetic ifelse(post_process_clipping_active,
                                                       qʷⁱ_remaining / sink_timescale, zero(FT))
    post_clip_number = @withmath p3.arithmetic ifelse(post_process_clipping_active,
                                                      ice_number_remaining / sink_timescale, zero(FT))
    post_clip_rime_mass = @withmath p3.arithmetic ifelse(post_process_clipping_active,
                                                         rime_mass_remaining / sink_timescale, zero(FT))
    post_clip_rime_volume = @withmath p3.arithmetic ifelse(post_process_clipping_active,
                                                           rime_volume_remaining / sink_timescale, zero(FT))

    complete_melting = complete_melting + post_clip_dry_mass
    shedding = shedding + post_clip_coating
    melting_number = melting_number + post_clip_number
    clipping_dry_mass = clipping_dry_mass + post_clip_dry_mass
    clipping_rime_mass = clipping_rime_mass + post_clip_rime_mass
    clipping_rime_volume = clipping_rime_volume + post_clip_rime_volume
    post_process_clipping = ifelse(post_process_clipping_active, one(FT), zero(FT))

    # Reserve the immersion-frozen drops first (their number was limited against the
    # available drops above), then project the remaining number-only sinks onto the
    # population left afterward.
    cloud_warm_rain_number = ifelse(
        tracks_liquid_on_ice(parameters), zero(FT), cloud_warm_collection * parameters.inverse_shed_drop_mass)

    # Net the self-collection/breakup pair before it enters the number budget.
    # Physically this is one signed rate: a base self-collection rate reduced by the
    # Verlinde-Cotton breakup modifier. Breeze reports the two directions separately,
    # so they arrive here as a sink/source pair that must be collapsed first:
    # rescaling only the sink half by `rain_number_limiting_factor` below would leave the breakup
    # source at full strength against a limited sink, turning the net into spurious
    # rain-number production once Dʳ exceeds the breakup
    # threshold. Netting here also keeps `rain_number_limiting_factor` a positivity guarantee —
    # everything in `rain_number_source_total` stays unscaled, so the limited
    # sinks cannot outrun the number the budget promised them.
    net_rain_self_collection = rain_self_collection - rain_breakup
    rain_self_collection = max(0, net_rain_self_collection)
    rain_breakup = max(0, -net_rain_self_collection)

    rain_number_source_total = autoconversion * inverse_rain_seed_drop_mass(p3) + melting_number +
                               rain_breakup + shedding_number + cloud_warm_rain_number + wet_growth_shedding_number
    rain_evaporation_number = rain_evaporation_number_rate(nʳ, rain_evaporation, qʳ, rain_active, p3.arithmetic)
    rain_number_available = max(0, nʳ) + rain_number_source_total * sink_timescale
    rain_number_available_after_freezing =
        max(0, rain_number_available - rain_freezing_number * sink_timescale)
    # With the implicit relaxation active, rain evaporation of number follows its mass exactly,
    # as `nʳ/qʳ` times the implicit mass rate, and is left out of this budget as the mass is.
    rain_number_sink_total = ifelse(implicit_evaporation, zero(FT), rain_evaporation_number) +
                             rain_self_collection + rain_riming_number + rain_warm_collection_number
    rain_number_limiting_factor = sink_limiting_factor(
        rain_number_sink_total, rain_number_available_after_freezing, sink_timescale, p3.arithmetic)
    rain_evaporation_number = rain_evaporation_number * ifelse(implicit_evaporation, one(FT),
                                                               rain_number_limiting_factor)
    rain_self_collection = rain_self_collection * rain_number_limiting_factor
    rain_riming_number = rain_riming_number * rain_number_limiting_factor
    rain_warm_collection_number = rain_warm_collection_number * rain_number_limiting_factor

    # --- Homogeneous freezing of post-process liquid ---
    # Homogeneous freezing acts after the ordinary process updates and after
    # sedimentation. Sedimentation is advanced by the host model in Breeze, but
    # within the local process operator the essential ordering is preserved: first
    # finalize every ordinary limiter above, then freeze the liquid that remains.
    # Re-diagnosing the rate from the residual also captures liquid created by
    # condensation, melting, or shedding during this interval.
    cloud_sink_total = autoconversion + accretion + cloud_riming + cloud_freezing_mass +
                       cloud_warm_collection + wet_growth_cloud + wet_growth_shedding +
                       max(0, -condensation) * liquid_weight
    cloud_remaining = max(0, max(0, qᶜˡ) +
                          (cloud_source_total - cloud_sink_total) * sink_timescale)

    rain_source_total = autoconversion + accretion + complete_melting + shedding + wet_growth_shedding +
                        cloud_warm_to_rain + rain_condensation * liquid_weight
    rain_sink_total = rain_riming + rain_freezing_mass + rain_warm_collection + wet_growth_rain +
                      rain_evaporation * liquid_weight
    rain_remaining = max(0, max(0, qʳ) +
                         (rain_source_total - rain_sink_total) * sink_timescale)

    # Diagnose the post-process number reservoirs as well, so frozen liquid carries
    # the number left by collection, breakup, melting, and activation rather than the
    # beginning-of-stage number. In the prescribed-Nᶜˡ path, re-diagnose the prescribed number
    # against the residual cloud mass so the frozen number keeps the cloud DSD slope bounds.
    cloud_number_tendency = cloud_number_tendency_before_homogeneous_freezing(
        p3, ρ, qᶜˡ, Nᶜˡ, ccn_activation_mass * liquid_weight, ccn_activation_number * liquid_weight,
        autoconversion, accretion, cloud_self_collection, cloud_riming_number, cloud_freezing_number,
        cloud_warm_collection_number)
    prognostic_cloud_number = max(0, cloud.nᶜˡ +
                                  cloud_number_tendency * sink_timescale)
    prescribed_cloud_number = @withmath p3.arithmetic p3.cloud.number_concentration / ρ
    prescribed_cloud = diagnose_cloud_size_distribution(
        p3, cloud_remaining, prescribed_cloud_number, ρ)
    cloud_number_remaining = ifelse(isnothing(p3.aerosol), prescribed_cloud.nᶜˡ,
                                    prognostic_cloud_number)

    rain_number_tendency = rain_number_tendency_before_homogeneous_freezing(
        p3, autoconversion, melting_number, rain_evaporation_number * liquid_weight, rain_self_collection,
        rain_breakup, rain_riming_number, rain_freezing_number, shedding_number, cloud_warm_collection,
        rain_warm_collection_number, wet_growth_shedding_number)
    rain_number_remaining = max(0, nʳ +
                                rain_number_tendency * sink_timescale)

    cloud_homogeneous_freezing_mass, cloud_homogeneous_freezing_number = homogeneous_freezing_rate(
        p3, cloud_remaining, freezing_cloud_number(p3, cloud_number_remaining, cloud_remaining, cloud.μᶜˡ), T)
    rain_homogeneous_freezing_mass, rain_homogeneous_freezing_number = homogeneous_freezing_rate(
        p3, rain_remaining, freezing_rain_number(p3, max(0, rain_number_remaining), rain_remaining), T)

    # `homogeneous_freezing_timescale` and `sink_limiting_timescale` are
    # independently configurable. Cap both mass and number consistently so one
    # limiter interval can never remove more than the residual reservoir.
    cloud_homogeneous_limiting_factor = sink_limiting_factor(cloud_homogeneous_freezing_mass, cloud_remaining,
                                                             sink_timescale, p3.arithmetic)
    cloud_homogeneous_freezing_mass = cloud_homogeneous_freezing_mass * cloud_homogeneous_limiting_factor
    cloud_homogeneous_freezing_number = cloud_homogeneous_freezing_number * cloud_homogeneous_limiting_factor
    rain_homogeneous_limiting_factor = sink_limiting_factor(rain_homogeneous_freezing_mass, rain_remaining,
                                                            sink_timescale, p3.arithmetic)
    rain_homogeneous_freezing_mass = rain_homogeneous_freezing_mass * rain_homogeneous_limiting_factor
    rain_homogeneous_freezing_number = rain_homogeneous_freezing_number * rain_homogeneous_limiting_factor

    # Homogeneous freezing hands ice the number of the liquid it freezes, which for cloud
    # droplets is orders of magnitude above `maximum_ice_number_density`. Liquid loses every
    # frozen drop, but ice keeps only the number that fits under that cap: the excess is
    # never handed to ice, rather than created now and relaxed away later, when the source
    # may have switched off. The frozen mass is unchanged, so the same mass freezes onto
    # fewer, larger particles.
    homogeneous_number = cloud_homogeneous_freezing_number + rain_homogeneous_freezing_number
    ice_number_capacity = @withmath p3.arithmetic max(0, parameters.maximum_ice_number_density / ρ - ice_number_remaining)
    homogeneous_number_limiting_factor = sink_limiting_factor(homogeneous_number, ice_number_capacity,
                                                              sink_timescale, p3.arithmetic)
    homogeneous_number_excess = (1 - homogeneous_number_limiting_factor) * homogeneous_number

    # DSD number correction feedback
    cloud_number_correction = (cloud.nᶜˡ - ℳ.nᶜˡ) * inverse_sink_limiting_timescale
    rain_number_correction = (nʳ - ℳ.nʳ) * inverse_sink_limiting_timescale

    # The vapor excess is re-diagnosed as δqᵛ⁺ˡ = qᵛ - qᵛ⁺ˡ(T) at the end of the
    # step. That final T must come from the same conserved thermodynamic variable
    # (`ρθ` or `ρs`) that the host model advances, not from a standalone cᵖᵈ
    # latent-heating estimate.
    vapor_to_liquid = condensation + ccn_activation_mass + rain_condensation + coating_condensation -
                      rain_evaporation - coating_evaporation
    vapor_to_ice = deposition + nucleation_mass
    liquid_to_ice = cloud_riming + rain_riming + cloud_freezing_mass + rain_freezing_mass +
                    cloud_homogeneous_freezing_mass + rain_homogeneous_freezing_mass + refreezing -
                    complete_melting - partial_melting
    external_forcing = external_vapor_excess_forcing(state.qᵛ⁺ˡ,
                                                     PlanarLiquidSurface(),
                                                     state.T, state.P,
                                                     temperature_tendency, pressure_tendency,
                                                     constants, p3.arithmetic)
    vapor_excess_tendency = final_prognostic_vapor_excess_tendency(
        parameters, 𝒰, qᵛ, q.liquid, q.ice, constants, ℳ.δqᵛ⁺ˡ, liquid_Δt,
        vapor_to_liquid, vapor_to_ice, liquid_to_ice, external_forcing, p3.arithmetic)
    # `saturation_alignment_rate` is intentionally NOT rescaled by the cloud sink limiter: the
    # G&M alignment is its own one-shot saturation adjustment with a local
    # `ε ≥ -qᶜˡ` cap, and the cloud budget at the limiter starts from the already
    # adjusted qᶜˡ + ε — so ε is absorbed into `cloud_available`, not the
    # source/sink list.
    total_condensation = condensation + saturation_alignment_rate

    return P3ProcessRates{FT}(
        total_condensation,
        autoconversion, accretion, cloud_self_collection, rain_evaporation, rain_evaporation_number,
        rain_self_collection, rain_breakup,
        deposition, partial_melting, complete_melting, melting_number,
        clipping_dry_mass, clipping_rime_mass, clipping_rime_volume,
        post_process_clipping,
        sublimation_number, coating_evaporation_number,
        aggregation, ice_number_limit,
        cloud_riming, cloud_riming_number, rain_riming, rain_riming_number, new_rime_density,
        shedding, shedding_number, refreezing,
        nucleation_mass, nucleation_number, cloud_freezing_mass, cloud_freezing_number, rain_freezing_mass,
        rain_freezing_number,
        splintering_mass, splintering_number,
        cloud_homogeneous_freezing_mass, cloud_homogeneous_freezing_number, rain_homogeneous_freezing_mass,
        rain_homogeneous_freezing_number, homogeneous_number_excess,
        cloud_warm_collection, cloud_warm_collection_number, rain_warm_collection, rain_warm_collection_number,
        wet_growth_cloud, wet_growth_rain,
        wet_growth_shedding, wet_growth_shedding_number,
        ccn_activation_mass, ccn_activation_number, rain_condensation,
        coating_condensation, coating_evaporation,
        wet_growth_densification_mass, wet_growth_densification_volume,
        cloud_number_correction, rain_number_correction, ice_number_correction,
        saturation_alignment_rate, vapor_excess_tendency,
    )
end
