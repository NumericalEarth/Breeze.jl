using Oceananigans.AbstractOperations: KernelFunctionOperation
using Oceananigans.Architectures: GPU
using Oceananigans.Fields: Center, ZeroField
using Oceananigans.Grids: inactive_cell
using Oceananigans.ImmersedBoundaries: ImmersedBoundaryGrid
using Oceananigans.Utils: Utils, launch!

using Breeze.AtmosphereModels: AtmosphereModels as AM
using Breeze.AtmosphereModels: AbstractMicrophysicalState, patankar_fraction, patankar_sink_fraction,
                                sequential_sink_fractions

using Breeze: Microphysics

using KernelAbstractions: @kernel, @index

const P3 = PredictedParticlePropertiesMicrophysics

# P3 evolves through RK-stage tendencies; it has no full-Δt operator-split update.
AM.microphysics_model_update!(::P3, model) = nothing

#####
##### Surface air temperature
#####
##### Hallett-Mossop rime splintering is switched off over a warm surface
##### (`maximum_splintering_surface_temperature`); that shutoff is the only part of the
##### scheme that needs a column-bottom value rather than a local one, so the bottom-most
##### active temperature of each column is gathered into `μ.surface_temperature` with the
##### temperature in `update_state!`, which precedes every stage's tendencies.
#####

@kernel function _p3_surface_temperature_kernel!(surface_temperature, temperature_field)
    i, j = @index(Global, NTuple)
    @inbounds surface_temperature[i, j, 1] = temperature_field[i, j, 1]
end

# With an immersed bottom, k = 1 can sit inside the topography, so the lowest active cell
# has to be found by scanning up the column. Branch-free, so it still compiles for the GPU.
@kernel function _p3_immersed_surface_temperature_kernel!(surface_temperature, temperature_field, grid)
    i, j = @index(Global, NTuple)

    FT = eltype(grid)
    bottom_temperature = zero(FT)
    found_active_cell = false

    for k in 1:grid.Nz
        active_cell = !inactive_cell(i, j, k, grid)
        use_this_cell = active_cell & !found_active_cell
        @inbounds local_temperature = temperature_field[i, j, k]
        bottom_temperature = ifelse(use_this_cell, local_temperature, bottom_temperature)
        found_active_cell = found_active_cell | active_cell
    end

    @inbounds surface_temperature[i, j, 1] = bottom_temperature
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Fill `surface_temperature` with the air temperature of the bottom-most active cell in
each column. Without an immersed boundary every column is active down to `k = 1`, so
this is a plain copy; `ImmersedBoundaryGrid` dispatches to a column scan.
"""
function compute_p3_surface_temperature!(surface_temperature, temperature_field, grid)
    launch!(grid.architecture, grid, :xy, _p3_surface_temperature_kernel!,
            surface_temperature, temperature_field)
    return nothing
end

# TODO: Add a vertically distributed column reduction in Oceananigans. Its distributed
# top/bottom halo fills are currently no-ops, so this column scan is correct for serial
# and horizontally partitioned grids, but cannot broadcast across a z partition.
function compute_p3_surface_temperature!(surface_temperature, temperature_field,
                                         grid::ImmersedBoundaryGrid)
    launch!(grid.architecture, grid, :xy, _p3_immersed_surface_temperature_kernel!,
            surface_temperature, temperature_field, grid)
    return nothing
end

#####
##### Process-rate tendencies
#####
##### "The P3 tendencies" are the tendencies of P3's own microphysical prognostics
##### (ρqᵛ, ρqᶜˡ, ρqʳ, ρnʳ, ρqⁱ, ρnⁱ, ρqᶠ, ρbᶠ, ρqʷⁱ, and the optional ρnᶜˡ/ρnᵃ/ρδqᵛ⁺ˡ).
##### They are computed *jointly*: the coupled donor-budget limiters see every species at
##### once, so one kernel evaluates all of them per cell and adds each straight into `Gⁿ`.
##### The evaluation is fully inlined. Table 1 is bracketed twice per cell: once at the
##### diagnostic ice population (`p3_ice_moments`) and once at the bounded population
##### (`P3IceLookups`, inside `compute_p3_process_rates`). Each ice integral is read at
##### whichever bracket matches the population it belongs to.
#####

# The states at cell (i, j, k) that the activity gate of the tendency kernel reads
# (`p3_processes_active`), and that `p3_grid_process_inputs` completes for the process rates.
@inline function p3_grid_state_inputs(i, j, k, grid, p3, μ, formulation, dynamics,
                                      constants, ρ_field, velocities,
                                      specific_quantities = ComputedSpecificQuantities())
    @inbounds begin
        ρ = ρ_field[i, j, k]
        qᵛᵉ = μ.qᵛ[i, j, k]
        surface_temperature = μ.surface_temperature[i, j, 1]

        # Before the rime projection: the gate reads nothing of the rime (`p3_grid_raw_state`)
        ℳ = p3_grid_raw_state(specific_quantities, i, j, k, grid, p3, μ, ρ, velocities)
        q = AM.moisture_fractions(p3, ℳ, qᵛᵉ)
        𝒰₀ = AM.diagnose_thermodynamic_state(i, j, k, grid, formulation, dynamics, q)
        𝒰 = AM.maybe_adjust_thermodynamic_state(𝒰₀, p3, qᵛᵉ, constants)

        # Approximate the resolved diffusional-growth driver with hydrostatic adiabatic
        # expansion from the local vertical velocity. External vapor forcing is
        # intentionally neglected.
        temperature_tendency = p3_adiabatic_temperature_tendency(ℳ, 𝒰, constants, p3.arithmetic)
        pressure_tendency = p3_adiabatic_pressure_tendency(ρ, ℳ, constants)
    end

    return (; ρ, ℳ, 𝒰, surface_temperature, temperature_tendency, pressure_tendency)
end

# Everything `compute_p3_process_rates` needs at cell (i, j, k), assembled exactly as the
# tendency kernel assembles it, so that the process-rate diagnostics
# (`MicrophysicalProcessRate`) evaluate the very rates that drive the model.
@inline p3_grid_process_inputs(i, j, k, grid, p3, μ, formulation, dynamics, constants, ρ_field, velocities) =
    p3_grid_process_inputs(p3, p3_grid_state_inputs(i, j, k, grid, p3, μ, formulation, dynamics,
                                                    constants, ρ_field, velocities))

# The rime of the state is projected here (`p3_consistent_state`), after the activity gate of the
# tendency kernel, and the grid kernels pass the consistent rime state on.
@inline function p3_grid_process_inputs(p3, states)
    ℳ, rime_state = p3_consistent_state(p3, states.ℳ)
    properties = p3_process_properties(p3, states.ρ, ℳ, rime_state)
    return (; states.ρ, ℳ, states.𝒰, properties, states.surface_temperature,
            states.temperature_tendency, states.pressure_tendency)
end

@kernel function _p3_add_tendencies_kernel!(G, stage, thermodynamic_stage, μ, formulation, dynamics, grid, constants, p3,
                                            ρ_field, velocities, condensation_fields, temperature_field)
    i, j, k = @index(Global, NTuple)

    states = p3_grid_state_inputs(i, j, k, grid, p3, μ, formulation, dynamics,
                                  constants, ρ_field, velocities, tendency_specific_quantities(p3.arithmetic))

    # Temperature and saturation humidities are evaluated once, for the gate and the rates.
    saturation = p3_saturation_state(p3, states.𝒰, constants, @inbounds temperature_field[i, j, k])
    start = p3_stage_start_state(i, j, k, grid, p3, formulation, dynamics, thermodynamic_stage, stage, constants,
                                 states, saturation)
    liquid_stage = GridLiquidRelaxationStage(i, j, k, G, stage, start)

    # A deliberate branch rather than `ifelse`: cells P3 has no work in are skipped outright,
    # which is where most of the domain sits (see `p3_processes_active`). Clear air is
    # spatially coherent, so warps take the branch together.
    if p3_processes_active(i, j, k, G, stage, p3, states, saturation, constants, liquid_stage)
        inputs = p3_grid_process_inputs(p3, states)

        # Statistics of the `condensation` option; `nothing` for `GridMeanCondensation`
        statistics = subgrid_supersaturation_statistics(i, j, k, grid, p3.condensation, condensation_fields)

        rates = compute_p3_process_rates(p3, inputs.ρ, inputs.ℳ, inputs.𝒰, constants, inputs.properties,
                                         inputs.surface_temperature, inputs.temperature_tendency,
                                         inputs.pressure_tendency, statistics, liquid_stage, saturation)

        # Scale every transfer to what the coming stage leaves of the species it draws on.
        φ = p3_sink_fractions(i, j, k, G, stage, p3, inputs.ρ, inputs.ℳ, inputs.properties, rates)
        unlimited_condensation = rates.condensation
        rates = patankar_limited_rates(rates, φ)

        excess = stage_vapor_excess_tendency(p3.process_rates, inputs, stage, constants, rates,
                                             unlimited_condensation, p3.arithmetic)
        result = p3_tendencies(p3, inputs.ρ, inputs.ℳ, inputs.properties, rates, excess)

        # Read `G` before the process tendencies land on it: each number is relaxed into the size
        # bounds of the mass that the stage start and every tendency leave.
        relaxations = p3_number_relaxations(i, j, k, G, stage, p3, inputs.ρ, inputs.ℳ,
                                            inputs.properties, rates, result)

        rime = p3_rime_limits(i, j, k, G, stage, result, p3.arithmetic)

        add_p3_tendencies!(G, i, j, k, grid, p3, result, relaxations, rime)
    end
end

@inline stage_vapor_excess_tendency(::ProcessRate{FT, DiagnosticVaporExcess}, inputs, stage, constants,
                                    rates, unlimited_condensation, arithmetic = IEEEArithmetic()) where FT = zero(inputs.ρ)

# The prognostic vapor excess follows the phase changes that the stage applies: the limited
# `rates`, over the stage interval. As in `final_prognostic_vapor_excess_tendency`, they are
# projected from the aligned state, and the alignment itself is left out: it moves the host
# toward the prognostic vapor excess over `sink_limiting_timescale` and is not a tendency of
# that excess. Projected from the host's unaligned state instead, the prognostic excess would be
# drawn to the host's diagnosed one wherever the stage applies less than the whole alignment.
# The change is the difference between the vapor excess diagnosed after and before the phase
# changes at that one state. The aligned state does not always reach the prognostic vapor
# excess (the alignment evaporates no more cloud than there is, and is first order), and
# measured from the prognostic value the difference would move it to the host's in one stage
# with no phase change at all.
# `rates.condensation` carries the alignment, limited by the same fraction as the condensation
# it is part of; `unlimited_condensation` is that rate before the limit. Liquid includes cloud,
# rain and the coating on ice.
@inline function stage_vapor_excess_tendency(parameters::ProcessRate{FT, PrognosticVaporExcess},
                                             inputs, stage, constants, rates, unlimited_condensation,
                                             arithmetic = IEEEArithmetic()) where FT
    (; ρ, 𝒰) = inputs
    q = 𝒰.moisture_mass_fractions
    known = AM.stage_interval_is_known(stage)
    τ = max(parameters.sink_limiting_timescale, eps(typeof(ρ)))
    Δt = ifelse(known, stage.Δt, τ)

    alignment_rate = rates.prognostic_vapor_excess_adjustment
    cloud_water_adjustment = τ * alignment_rate
    applied_alignment_rate = alignment_rate * safe_divide(rates.condensation, unlimited_condensation, one(ρ), arithmetic)

    Δqᵛ = Δt * (tendency_ρqᵛ(rates, one(ρ)) + applied_alignment_rate)
    Δqⁱ = Δt * tendency_ρqⁱ(rates, one(ρ))
    qᵛ = q.vapor - cloud_water_adjustment
    qˡ = q.liquid + cloud_water_adjustment
    final = vapor_excess_after_moisture_update(𝒰, qᵛ + Δqᵛ, qˡ - Δqᵛ - Δqⁱ, q.ice + Δqⁱ, constants)

    𝒰ᵃ = with_moisture(𝒰, MoistureMassFractions(qᵛ, qˡ, q.ice))
    T = temperature(𝒰ᵃ, constants)
    qᵛ⁺ˡ = saturation_specific_humidity(T, density(𝒰ᵃ, constants), constants, PlanarLiquidSurface())
    initial = qᵛ - qᵛ⁺ˡ
    forcing = external_vapor_excess_forcing(qᵛ⁺ˡ, vaporization_latent_heat(constants, T), T,
                                            air_pressure(𝒰ᵃ, constants), inputs.temperature_tendency,
                                            inputs.pressure_tendency, constants, arithmetic)
    return @withmath arithmetic ρ * ifelse(known, (final - initial) / Δt + forcing, rates.prognostic_vapor_excess_tendency)
end

#####
##### The stage of the implicit liquid relaxation
#####

# The stage that the implicit liquid relaxation advances over, at cell `(i, j, k)`. It holds only
# what the kernel already has, and the tendencies `G` are read where the relaxation needs them
# (`liquid_relaxation_stage`), so nothing more is carried through the process rates. `G` is read
# before the P3 tendencies are added.
struct GridLiquidRelaxationStage{I, G, S, T}
    i :: I
    j :: I
    k :: I
    tendencies :: G
    stage :: S
    start :: T
end

# Without the thermodynamic state of the stage start (see `LiquidRelaxationStage`)
GridLiquidRelaxationStage(i, j, k, G, stage) = GridLiquidRelaxationStage(i, j, k, G, stage, nothing)

# What the thermodynamic state of the stage start gives the relaxation: the difference between
# its vapor excess over liquid saturation and that of the rate state, which `states` and
# `saturation` hold, and its temperature. `nothing` where the formulation and the dynamics do not
# provide that state, or where every stage starts from the current state, whose vapor offset is zero.
@inline p3_stage_start_state(i, j, k, grid, p3, formulation, dynamics, ::AM.StageStart{Nothing}, stage, constants,
                             states, saturation) = nothing

@inline function p3_stage_start_state(i, j, k, grid, p3, formulation, dynamics, thermodynamic_stage, stage, constants,
                                      states, saturation)
    ρqᵛ = AM.stage_start_value(i, j, k, stage, Val(:ρqᵛ))
    ρqˡ = AM.stage_start_value(i, j, k, stage, Val(:ρqᶜˡ)) + AM.stage_start_value(i, j, k, stage, Val(:ρqʳ)) +
          AM.stage_start_value(i, j, k, stage, Val(:ρqʷⁱ))
    ρqⁱ = AM.stage_start_value(i, j, k, stage, Val(:ρqⁱ))
    𝒰⁰ = AM.stage_start_thermodynamic_state(i, j, k, grid, formulation, dynamics, thermodynamic_stage, ρqᵛ, ρqˡ, ρqⁱ)
    return p3_stage_start_state(𝒰⁰, p3, constants, states, saturation)
end

@inline p3_stage_start_state(::Nothing, p3, constants, states, saturation) = nothing

@inline function p3_stage_start_state(𝒰⁰, p3, constants, states, saturation)
    start = p3_saturation_state(p3, 𝒰⁰, constants)
    start_excess = 𝒰⁰.moisture_mass_fractions.vapor - start.qᵛ⁺ˡ
    rate_excess = states.𝒰.moisture_mass_fractions.vapor - saturation.qᵛ⁺ˡ
    return (; vapor_excess_offset = start_excess - rate_excess, start.T)
end

# What the stage start and every other tendency leave of the cloud, the rain and the liquid
# coating of ice, per unit mass, the vapor that the stage starts with above the current
# fields, which the rates are evaluated at, and the vapor tendency accumulated so far.
@inline function liquid_relaxation_stage(grid_stage::GridLiquidRelaxationStage, aerosol, ρ, arithmetic = IEEEArithmetic())
    i, j, k = grid_stage.i, grid_stage.j, grid_stage.k
    G = grid_stage.tendencies
    stage = grid_stage.stage
    active = AM.stage_interval_is_known(stage)
    Δt = ifelse(active, stage.Δt, zero(stage.Δt))
    qᶜˡ = @withmath arithmetic AM.stage_remainder(i, j, k, G.ρqᶜˡ, stage, Val(:ρqᶜˡ)) / ρ
    nᶜˡ = @withmath arithmetic p3_cloud_number_remainder(i, j, k, G, stage, aerosol) / ρ
    qʳ = @withmath arithmetic AM.stage_remainder(i, j, k, G.ρqʳ, stage, Val(:ρqʳ)) / ρ
    qʷⁱ = @withmath arithmetic AM.stage_remainder(i, j, k, G.ρqʷⁱ, stage, Val(:ρqʷⁱ)) / ρ
    @inbounds ρqᵛ = stage.current.ρqᵛ[i, j, k]
    Δqᵛ = @withmath arithmetic (AM.stage_start_value(i, j, k, stage, Val(:ρqᵛ)) - ρqᵛ) / ρ
    Gᵛ = @withmath arithmetic AM.accumulated_tendency(i, j, k, G.ρqᵛ, stage, Val(:ρqᵛ)) / ρ
    unbounded = convert(typeof(Δt), Inf)
    Δtᶠ = stage_forcing_interval(grid_stage.start, stage.Δt, stage.elapsed)
    return LiquidRelaxationStage(Δt, ifelse(active, qᶜˡ, zero(qᶜˡ)), ifelse(active, nᶜˡ, zero(nᶜˡ)), active,
                                 ifelse(active, Δqᵛ, zero(Δqᵛ)),
                                 ifelse(active, qʳ, unbounded), ifelse(active, qʷⁱ, unbounded),
                                 ifelse(active, Gᵛ, zero(Gᵛ)),
                                 ifelse(active, Δtᶠ, zero(stage.Δt)),
                                 stage_start_when_active(grid_stage.start, active))
end

# The two entries of `liquid_relaxation_stage` that the activity gate reads: the vapor the stage
# starts with above the current fields, per unit mass, and what is left of the stage. The gate asks
# for these alone, so that the cells it skips do not form the other quotients of the stage.
@inline function liquid_relaxation_stage_offset(grid_stage::GridLiquidRelaxationStage, ρ, arithmetic = IEEEArithmetic())
    i, j, k = grid_stage.i, grid_stage.j, grid_stage.k
    stage = grid_stage.stage
    active = AM.stage_interval_is_known(stage)
    @inbounds ρqᵛ = stage.current.ρqᵛ[i, j, k]
    Δqᵛ = @withmath arithmetic (AM.stage_start_value(i, j, k, stage, Val(:ρqᵛ)) - ρqᵛ) / ρ
    Δtᶠ = stage_forcing_interval(grid_stage.start, stage.Δt, stage.elapsed)
    return ifelse(active, Δqᵛ, zero(Δqᵛ)), ifelse(active, Δtᶠ, zero(stage.Δt))
end

# Before the first time step the stage starts from the rate state.
@inline stage_start_when_active(::Nothing, active) = nothing
@inline stage_start_when_active(start, active) =
    (; vapor_excess_offset = ifelse(active, start.vapor_excess_offset, zero(start.vapor_excess_offset)), start.T)

@inline liquid_interval(s::GridLiquidRelaxationStage, fallback) =
    ifelse(AM.stage_interval_is_known(s.stage), s.stage.Δt, fallback)

@inline liquid_relaxation_is_active(grid_stage::GridLiquidRelaxationStage) =
    AM.stage_interval_is_known(grid_stage.stage)

@inline p3_cloud_number_remainder(i, j, k, G, stage, ::Nothing) = zero(stage.Δt)
@inline p3_cloud_number_remainder(i, j, k, G, stage, ::AerosolActivation) =
    AM.stage_remainder(i, j, k, G.ρnᶜˡ, stage, Val(:ρnᶜˡ))

#####
##### Patankar-limited sinks
#####
#
# The process rates budget each sink against the state they are evaluated at, over
# `sink_limiting_timescale`. The time stepper applies them to the state the coming stage
# starts from, over the stage interval `Δt`, alongside transport. On the grid every explicit
# sink is therefore advanced in Patankar form: each transfer is scaled by the
# `AtmosphereModels.patankar_sink_fraction` of the species it draws on.
#
# The transfers that are relaxed implicitly over the stage (`implicit_liquid_relaxation.jl`:
# the vapor exchange of cloud liquid and rain, and droplet activation) are already advanced
# over `Δt`, and the Patankar fraction would limit them a second time. They are drawn first
# from their donor, in full, and the explicit sinks of that donor are advanced in Patankar
# form against what they leave (`AtmosphereModels.sequential_sink_fractions`):
#
#   * cloud evaporation from cloud liquid, a relaxation of the cloud itself, which asks for no
#     more than the stage leaves of it;
#   * condensation on cloud and rain and the seed mass of activation from vapor, which they
#     relax toward saturation and so leave positive;
#   * rain evaporation from rain. It relaxes the vapor deficit, not the rain, so it can ask for
#     more rain than there is, and is then limited to the rain the stage leaves;
#   * activation from the aerosol reservoir, whose only sink it is.
#
# Each first draw is limited to what the stage leaves of its donor, which is what keeps the
# donor non-negative where the stage starts from a state other than the one the rates saw.
#
# A number sink that removes no mass (rain self-collection, ice aggregation) is budgeted
# against less than the number the stage leaves. The mass that the stage leaves of rain or ice
# needs a minimum number `n_min` to be carried by the largest particles the scheme admits
# (`minimum_rain_slope` for rain, the tabulated lower λ bound for ice), and such a sink is
# advanced in Patankar form against what the number holds above it, `max(0, ñ - n_min)`, with
# `ñ` what the sinks that remove number with mass leave. It therefore approaches `n_min` and
# never passes it, for any `Δt`. Where `ñ` is already below `n_min` the sink is switched off.
# The sinks that remove number with mass keep the fraction of the mass they remove and are not
# floored. Limited against the whole number, a number-only sink can leave mass with almost no
# number, which the size bounds then give the largest, fastest-falling particles.
#
# Before the first time step the rates are the explicit ones and every fraction is one.

struct P3SinkFractions{FT}
    vapor :: FT              # explicit vapor sinks: deposition, nucleation, coating condensation
    cloud :: FT              # explicit cloud sinks
    rain :: FT               # explicit rain sinks
    cloud_number :: FT       # cloud droplet number sinks (one where the number is prescribed)
    splintering :: FT        # splinter production, weighted by the limited riming it follows
    homogeneous_number_excess :: FT  # a rate [1/kg/s], not a fraction: frozen number above the ice number cap
    rain_number :: FT
    ice :: FT
    ice_number :: FT
    coating :: FT
    aerosol :: FT            # activation, drawn from the aerosol reservoir
    condensation :: FT       # implicit vapor sinks, drawn first: condensation on cloud and rain, activation
    cloud_evaporation :: FT  # drawn first from cloud liquid
    rain_evaporation :: FT   # drawn first from rain
    rain_number_evaporation :: FT  # drawn first from rain number, with the rain mass
    rain_self_collection :: FT  # number-only rain sink, floored at the size bound of the rain left
    aggregation :: FT           # number-only ice sink, floored at the size bound of the ice left
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The fraction on a number-only loss rate `number_only_loss` of a number density of which the
stage and the sinks that remove number with mass leave `ñ`, where the mass left needs at
least `n_min`. The loss is weighted by the Patankar fraction against `max(0, ñ - n_min)`, so
the number approaches `n_min` and does not pass it for any `Δt`, and is zero where `ñ` is
below `n_min`. It is no larger than `φ`, the Patankar fraction of all the explicit number
sinks together, to which it reduces where `n_min` is zero. One where the stage interval is
not `known`.
"""
@inline function floored_sink_fraction(φ, ñ, n_min, Δt, number_only_loss, known)
    duration = ifelse(known, Δt, zero(Δt))
    φᶠ = min(φ, patankar_fraction(ñ - n_min, duration, number_only_loss))
    return ifelse(known, φᶠ, one(φ))
end

# If the product ρ Δt underflows, positive capacity accepts the entire rate.
# With no capacity every frozen drop is in excess, even in that limit.
@inline function freezing_number_excess(frozen_number, capacity, mass_interval, arithmetic = IEEEArithmetic())
    vanishing = iszero(mass_interval)
    limit = ifelse(capacity > 0, frozen_number, zero(frozen_number))
    numerator = ifelse(vanishing, limit, capacity)
    denominator = ifelse(vanishing, one(mass_interval), mass_interval)
    return @withmath arithmetic max(0, frozen_number - numerator / denominator)
end

@inline function p3_sink_fractions(i, j, k, G, stage, p3::P3, ρ, ℳ, properties, rates::P3ProcessRates)
    liquid_on_ice = liquid_fraction_routing_active(p3.process_rates)
    condensation = max(0, rates.condensation)
    cloud_evaporation = max(0, -rates.condensation)
    deposition = max(0, rates.deposition)
    sublimation = max(0, -rates.deposition)

    # Vapor: the implicit condensation and activation first, then the explicit sinks
    liquid_condensation = condensation + rates.ccn_activation_mass + rates.rain_condensation
    vapor_loss = deposition + rates.nucleation_mass + rates.coating_condensation

    cloud_loss = rates.autoconversion + rates.accretion + rates.cloud_riming +
                 rates.cloud_freezing_mass + rates.cloud_homogeneous_mass +
                 rates.cloud_warm_collection + rates.wet_growth_cloud + rates.wet_growth_shedding

    rain_loss = rates.rain_riming + rates.rain_freezing_mass +
                rates.rain_homogeneous_mass + rates.rain_warm_collection + rates.wet_growth_rain

    # Evaporation removes drops in proportion to mass (`rain_evaporation_number = nʳ/qʳ ×
    # rain_evaporation`), so it is drawn first from rain number as from rain mass, and both lose
    # the same fraction of what they hold.
    # The other rain number sinks accompany a mass transfer, except self-collection.
    rain_number_loss_with_mass = rates.rain_riming_number + rates.rain_freezing_number +
                                 rates.rain_homogeneous_number + rates.rain_warm_collection_number
    rain_number_loss = rates.rain_self_collection + rain_number_loss_with_mass

    ice_loss = sublimation + rates.partial_melting + rates.complete_melting

    # `ice_number_limit` is a relaxation, advanced implicitly with the number corrections.
    ice_number_loss_with_mass = rates.melting_number + rates.sublimation_number
    ice_number_loss = ice_number_loss_with_mass + rates.aggregation

    coating_shedding = ifelse(liquid_on_ice, rates.wet_growth_shedding, zero(ρ))
    coating_loss = rates.shedding + rates.refreezing + rates.coating_evaporation + coating_shedding

    κᵛ, φᵛ = sequential_sink_fractions(i, j, k, G.ρqᵛ, stage, Val(:ρqᵛ), ρ * liquid_condensation, ρ * vapor_loss)
    κᶜˡ, φᶜˡ = sequential_sink_fractions(i, j, k, G.ρqᶜˡ, stage, Val(:ρqᶜˡ), ρ * cloud_evaporation, ρ * cloud_loss)
    κʳ, φʳ = sequential_sink_fractions(i, j, k, G.ρqʳ, stage, Val(:ρqʳ), ρ * rates.rain_evaporation, ρ * rain_loss)
    κⁿʳ, φⁿʳ = sequential_sink_fractions(i, j, k, G.ρnʳ, stage, Val(:ρnʳ),
                                         ρ * rates.rain_evaporation_number, ρ * rain_number_loss)

    φⁿᶜˡ = cloud_number_sink_fraction(i, j, k, G, stage, p3.aerosol, p3, ρ, ℳ, properties, rates)
    φⁱ = patankar_sink_fraction(i, j, k, G.ρqⁱ, stage, Val(:ρqⁱ), ρ * ice_loss)
    φⁿⁱ = patankar_sink_fraction(i, j, k, G.ρnⁱ, stage, Val(:ρnⁱ), ρ * ice_number_loss)
    φʷⁱ = patankar_sink_fraction(i, j, k, G.ρqʷⁱ, stage, Val(:ρqʷⁱ), ρ * coating_loss)

    # The number-only sinks, floored at the fewest particles that can carry the mass the stage
    # and the mass sinks leave. A loss `L` that is weighted by `φ` leaves `c̃ - φ Δt L` of the
    # `c̃` it is drawn from. The sinks that are scaled by the smaller of two fractions are
    # counted as `patankar_limited_rates` scales them.
    Δt = AM.stage_duration(stage)
    known = AM.stage_interval_is_known(stage)

    ρqʳ_left = max(0, max(0, AM.stage_remainder(i, j, k, G.ρqʳ, stage, Val(:ρqʳ))) -
                      Δt * ρ * (κʳ * rates.rain_evaporation + φʳ * rain_loss))
    ρnʳ_min = rain_number_from_slope(ρqʳ_left, p3.process_rates.minimum_rain_slope, p3.process_rates)
    ρnʳ_left = max(0, AM.stage_remainder(i, j, k, G.ρnʳ, stage, Val(:ρnʳ))) -
               Δt * ρ * (min(κʳ, κⁿʳ) * rates.rain_evaporation_number +
                         min(φʳ, φⁿʳ) * rain_number_loss_with_mass)
    φˢᶜ = floored_sink_fraction(φⁿʳ, ρnʳ_left, ρnʳ_min, Δt, ρ * rates.rain_self_collection, known)

    # The ice mass that sets the size bound includes the liquid coating where it is tracked.
    ρqʷⁱ_left = max(0, AM.stage_remainder(i, j, k, G.ρqʷⁱ, stage, Val(:ρqʷⁱ))) -
                Δt * ρ * (φʷⁱ * (coating_loss - coating_shedding) + min(φᶜˡ, φʷⁱ) * coating_shedding)
    ρqⁱ_left = max(0, max(0, AM.stage_remainder(i, j, k, G.ρqⁱ, stage, Val(:ρqⁱ))) - Δt * ρ * φⁱ * ice_loss) +
               ifelse(liquid_on_ice, max(0, ρqʷⁱ_left), zero(ρ))
    ρnⁱ_min = properties.nⁱ_minimum_per_mass * ρqⁱ_left
    dry_number_loss = rates.melting_number + (rates.sublimation_number - rates.coating_evaporation_number)
    limited_number_loss = min(φⁱ, φⁿⁱ) * dry_number_loss + min(φʷⁱ, φⁿⁱ) * rates.coating_evaporation_number
    ρnⁱ_left = max(0, AM.stage_remainder(i, j, k, G.ρnⁱ, stage, Val(:ρnⁱ))) -
               Δt * ρ * limited_number_loss
    φᵃᵍᵍ = floored_sink_fraction(φⁿⁱ, ρnⁱ_left, ρnⁱ_min, Δt, ρ * rates.aggregation, known)

    # Splinter production is linear in each riming rate, with a configurable cloud weight.
    cloud_rime = rates.cloud_riming * p3.process_rates.splintering_cloud_riming_scale
    φˢᵖˡ = safe_divide(φᶜˡ * cloud_rime + φʳ * rates.rain_riming, cloud_rime + rates.rain_riming, one(ρ), p3.arithmetic)

    # Homogeneous freezing only hands ice as many frozen drops as fit after
    # the other limited gains and losses. Every frozen drop leaves its liquid donor.
    cn = min(φᶜˡ, φⁿᶜˡ)
    rn = min(φʳ, φⁿʳ)
    ordinary_gain = φᵛ * rates.nucleation_number + cn * rates.cloud_freezing_number +
                    rn * rates.rain_freezing_number + φˢᵖˡ * rates.splintering_number
    ordinary_number = ρnⁱ_left + Δt * ρ * (ordinary_gain - φᵃᵍᵍ * rates.aggregation)
    capacity = max(0, p3.process_rates.maximum_ice_number_density - ordinary_number)
    frozen_number = cn * rates.cloud_homogeneous_number + rn * rates.rain_homogeneous_number
    excess = freezing_number_excess(frozen_number, capacity, ρ * Δt, p3.arithmetic)
    excess = ifelse(known, excess, rates.homogeneous_number_excess)

    return P3SinkFractions(
        φᵛ, φᶜˡ, φʳ, φⁿᶜˡ, φˢᵖˡ, excess, φⁿʳ, φⁱ, φⁿⁱ, φʷⁱ,
        aerosol_sink_fraction(i, j, k, G, stage, p3.aerosol, ρ * rates.ccn_activation_number),
        κᵛ, κᶜˡ, κʳ, κⁿʳ, φˢᶜ, φᵃᵍᵍ)
end

@inline cloud_number_sink_fraction(i, j, k, G, stage, ::Nothing, p3, ρ, ℳ, properties, rates) = one(ρ)
@inline function cloud_number_sink_fraction(i, j, k, G, stage, ::AerosolActivation, p3, ρ, ℳ, properties, rates)
    loss = cloud_number_loss(rates, ρ, properties.Nᶜˡ, ℳ.qᶜˡ, p3)
    return patankar_sink_fraction(i, j, k, G.ρnᶜˡ, stage, Val(:ρnᶜˡ), ρ * loss)
end

# Activation draws on the aerosol reservoir only where that reservoir is prognostic. It is the
# reservoir's only sink, so it is limited to what the stage leaves of the reservoir and no further.
@inline aerosol_sink_fraction(i, j, k, G, stage, aerosol, L) = one(L)
@inline aerosol_sink_fraction(i, j, k, G, stage, ::AerosolActivation{<:Any, true}, L) =
    first(sequential_sink_fractions(i, j, k, G.ρnᵃ, stage, Val(:ρnᵃ), L, zero(L)))

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The process `rates` with each transfer scaled by the `P3SinkFractions` `φ` of the
species it draws on: the Patankar fraction for an explicit transfer, and the fraction of an
implicitly relaxed transfer that the stage leaves of its donor, which is one wherever the
transfer fits. A number rate that accompanies a mass transfer takes the smaller of
the mass and number fractions, so it never removes more particles than its mass does mass.
A number rate that removes no mass (rain self-collection, ice aggregation) takes the
fraction floored at the size bound of the mass that is left.
Sources that draw on no prognostic, and the number relaxations, are unchanged.
"""
@inline function patankar_limited_rates(rates::P3ProcessRates, φ::P3SinkFractions)
    v, c, r, i, w = φ.vapor, φ.cloud, φ.rain, φ.ice, φ.coating
    cn = min(c, φ.cloud_number)
    rn = min(r, φ.rain_number)
    in = min(i, φ.ice_number)
    cw = min(c, w)
    condensation = φ.condensation
    activation = min(condensation, φ.aerosol)
    evaporation = φ.rain_evaporation

    coating_number = rates.coating_evaporation_number * min(w, φ.ice_number)
    return P3ProcessRates(
        rates.condensation * ifelse(rates.condensation > 0, condensation, φ.cloud_evaporation),
        rates.autoconversion * cn,
        rates.accretion * cn,
        rates.cloud_self_collection * φ.cloud_number,
        rates.rain_evaporation * evaporation,
        rates.rain_evaporation_number * min(evaporation, φ.rain_number_evaporation),
        rates.rain_self_collection * φ.rain_self_collection,
        rates.rain_breakup,
        rates.deposition * ifelse(rates.deposition > 0, v, i),
        rates.partial_melting * i,
        rates.complete_melting * i,
        rates.melting_number * in,
        rates.clipping_dry_mass * i,
        rates.clipping_rime_mass * i,
        rates.clipping_rime_volume * i,
        rates.post_process_clipping,
        (rates.sublimation_number - rates.coating_evaporation_number) * in + coating_number,
        coating_number,
        rates.aggregation * φ.aggregation,
        rates.ice_number_limit,
        rates.cloud_riming * c,
        rates.cloud_riming_number * cn,
        rates.rain_riming * r,
        rates.rain_riming_number * rn,
        rates.new_rime_density,
        rates.shedding * w,
        rates.shedding_number * w,
        rates.refreezing * w,
        rates.nucleation_mass * v,
        rates.nucleation_number * v,
        rates.cloud_freezing_mass * cn,
        rates.cloud_freezing_number * cn,
        rates.rain_freezing_mass * r,
        rates.rain_freezing_number * rn,
        rates.splintering_mass * φ.splintering,
        rates.splintering_number * φ.splintering,
        rates.cloud_homogeneous_mass * cn,
        rates.cloud_homogeneous_number * cn,
        rates.rain_homogeneous_mass * r,
        rates.rain_homogeneous_number * rn,
        φ.homogeneous_number_excess,
        rates.cloud_warm_collection * c,
        rates.cloud_warm_collection_number * cn,
        rates.rain_warm_collection * r,
        rates.rain_warm_collection_number * rn,
        rates.wet_growth_cloud * c,
        rates.wet_growth_rain * r,
        rates.wet_growth_shedding * cw,
        rates.wet_growth_shedding_number * cw,
        rates.ccn_activation_mass * activation,
        rates.ccn_activation_number * activation,
        rates.rain_condensation * condensation,
        rates.coating_condensation * v,
        rates.coating_evaporation * w,
        rates.wet_growth_densification_mass,
        rates.wet_growth_densification_volume,
        rates.cloud_number_correction,
        rates.rain_number_correction,
        rates.ice_number_correction,
        rates.prognostic_vapor_excess_adjustment,
        rates.prognostic_vapor_excess_tendency)
end

#####
##### Rime limits
#####
#
# Rime mass and volume are properties of the ice, not separate reservoirs: they lose in
# proportion to the ice that melts or sublimates, at the rime fraction and density of the
# state the rates were evaluated at. The stage-start state can hold less rime than that,
# so their loss is bounded by what the coming stage leaves of each. A stage-start state with a
# larger rime fraction loses too little rime instead, so the rime mass is also bounded by the
# dry ice the stage leaves.
# No mass is exchanged with another species by these bounds.

struct P3RimeLimits{FT}
    mass :: FT    # correction to the rime mass tendency
    volume :: FT  # correction to the rime volume tendency
    mass_tendency :: FT  # rounded tendency to store, excluding any separate transport
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The tendency to add to the process tendency `Gᵖ` so that it removes no more than
`c̃ = c⁰ + Δt Gᵒ`, what the state the coming stage starts from and every other tendency
`Gᵒ` leave. Zero before the first time step, when the stage interval is not known.
"""
@inline function nonnegative_tendency_limit(i, j, k, G, stage, name, Gᵖ, arithmetic = IEEEArithmetic())
    known_interval = AM.stage_interval_is_known(stage)
    Δt = ifelse(known_interval, stage.Δt, one(stage.Δt))
    c⁰ = AM.stage_start_value(i, j, k, stage, name)
    Gᵒ = AM.accumulated_tendency(i, j, k, G, stage, name)
    c̃ = max(0, c⁰ + Δt * Gᵒ)
    limited = @withmath arithmetic max(Gᵖ,  -c̃ / Δt)
    return ifelse(known_interval, limited - Gᵖ, zero(Gᵖ))
end

# Rime is part of the dry ice. Its loss follows the rime fraction of the state the rates were
# evaluated at, which can be smaller than that of the state the stage starts from, so the stage
# can leave more rime than dry ice. The excess is removed from the rime mass, and the rime volume
# loses the same fraction, so the rime density is kept.
@inline function p3_rime_limits(i, j, k, G, stage, result, arithmetic = IEEEArithmetic())
    mass = nonnegative_tendency_limit(i, j, k, G.ρqᶠ, stage, Val(:ρqᶠ), result.tendency_ρqᶠ, arithmetic)
    volume = nonnegative_tendency_limit(i, j, k, G.ρbᶠ, stage, Val(:ρbᶠ), result.tendency_ρbᶠ, arithmetic)

    known = AM.stage_interval_is_known(stage)
    Δt_safe = ifelse(known, stage.Δt, one(stage.Δt))
    # Form the net tendencies before advancing, as in add_p3_tendencies!. Rounding the
    # transported state first can hide a one-ulp excess or trim a valid equality.
    ice₀ = AM.stage_start_value(i, j, k, stage, Val(:ρqⁱ))
    rime₀ = AM.stage_start_value(i, j, k, stage, Val(:ρqᶠ))
    volume₀ = AM.stage_start_value(i, j, k, stage, Val(:ρbᶠ))
    Gⁱ = AM.accumulated_tendency(i, j, k, G.ρqⁱ, stage, Val(:ρqⁱ)) + result.tendency_ρqⁱ
    Gᶠ = AM.accumulated_tendency(i, j, k, G.ρqᶠ, stage, Val(:ρqᶠ)) + result.tendency_ρqᶠ
    Gᵇ = AM.accumulated_tendency(i, j, k, G.ρbᶠ, stage, Val(:ρbᶠ)) + result.tendency_ρbᶠ
    ice = ice₀ + Δt_safe * Gⁱ
    ice_left = max(0, ice)
    rime_left = max(0, rime₀ + Δt_safe * (Gᶠ + mass))
    volume_left = max(0, volume₀ + Δt_safe * (Gᵇ + volume))

    excess = max(0, rime_left - ice_left)
    capped = known & (excess > 0)
    # `excess ≤ rime_left`, so the fraction is at most one; the floor keeps it and its derivative
    # finite where nothing is capped, rather than relying on the `ifelse` below.
    removed_fraction = @withmath arithmetic excess / max(rime_left, sqrt(floatmin(typeof(rime_left))))
    # With no pristine ice at the opening (including an empty RK restart), the two
    # tendencies must agree at the bound. Avoid converting their difference to a
    # stage increment and back, which can round the corrected write above the ice.
    match_ice = capped & (ice₀ == rime₀) & (ice ≥ 0)
    mass_cap = @withmath arithmetic ifelse(match_ice, Gⁱ - Gᶠ, mass - ifelse(capped, excess / Δt_safe, zero(mass)))
    volume_cap = @withmath arithmetic ifelse(capped,  -removed_fraction * volume_left / Δt_safe, zero(volume))

    # Adding a rounded correction back to a much larger tendency can lose the target.
    # Separately held transport enters the budget above but must not be posted twice.
    posted = @inbounds G.ρqᶠ[i, j, k] + result.tendency_ρqᶠ + mass_cap
    mass_tendency = ifelse(match_ice & isnothing(stage.separate_tendencies), Gⁱ, posted)
    return P3RimeLimits(mass_cap, volume + volume_cap, mass_tendency)
end

#####
##### Implicit relaxation of the numbers into their size bounds
#####
#
# P3 keeps each number concentration consistent with its mass: the slope of the size
# distribution of cloud, rain and ice is bounded, which bounds the number carried by a given
# mass from below (the largest particles the scheme admits) and from above (the smallest), and
# the ice number density is capped. The gridless rates carry these as the explicit tendencies
# `(nᵇ - n) / τ` toward the bounded number `nᵇ` of the state they are evaluated at, over
# `τ = sink_limiting_timescale`. Those overshoot when a stage is longer than `τ`, are unstable
# when it is longer than about `2.5 τ`, and act on the wrong state when a stage starts from the
# step-start state instead of the state the rates were evaluated at.
#
# On the grid the number is relaxed instead into the bounds of the mass that the coming stage
# leaves. With `c̃` the number density and `q̃` the mass density that the stage start and every
# tendency but this relaxation leave, and bounds proportional to the mass,
# `q̃ n₁ ≤ c ≤ q̃ n₂`, the number relaxes toward the nearest bound at the rate `1 / τ`, by
# backward Euler:
#
#     c⁺ = c̃ + Δt (clamp(c̃, q̃ n₁, q̃ n₂) - c̃) / (τ + Δt),
#
# applied as the tendency `(clamp(c̃, q̃ n₁, q̃ n₂) - c̃) / (τ + Δt)`, so the time stepper is
# unchanged. This tendency
#
#   * is zero wherever `c̃` is within the bounds, and continuous across them, so that it needs
#     no switch: a relaxation that is switched on where the rate state is out of bounds, toward
#     the bounded number of the rate state, changes the number by all that the other tendencies
#     do over the stage when the rate state crosses a bound by one unit of round-off;
#   * is piecewise linear in `c̃` and `q̃`, with slopes no larger than one and no division by
#     the mass, so it is as well conditioned where a species vanishes as anywhere else;
#   * leaves `c⁺` between `c̃` and the bound for any `Δt`, and brings a negative `c̃` toward the
#     lower bound, which is not negative.
#
# The bounds per unit mass, `n₁` and `n₂`, are those of the state the rates are evaluated at
# where they depend on it (the table bracket of ice, the shape parameter of cloud droplets).
#
# The number is slaved to the mass by these bounds everywhere, as it is in P3 and in the
# two-moment schemes of Morrison and of Seifert and Beheng. Where the stage leaves no mass the
# bounds close on zero, and a number without mass decays to zero at the rate `1 / τ`: over one
# stage it goes from `c̃` to `c̃ τ / (τ + Δt)`, which is not negative for any `Δt`. Nothing
# else bounds a number without mass, and transport can pile it up: number that advection or an
# open boundary carries into air without the species would stay there, and more would arrive.
# (A rain number density of 2 × 10¹⁷ m⁻³ with no rain mass was seen at the corner of a nested
# domain while such number was left to transport; single-precision WENO fluxes overflow there.)
# With a steady source `S` of number into a cell without mass, the stage leaves `S (τ + Δt)`
# before the relaxation and `S τ` after it.
#
# This asks transport to keep the mass that goes with a number. Advection that is not
# sign-preserving leaves cells next to falling rain with a non-positive mass and a positive
# number; that number is drained, the mass carried back into such a cell has only the number of
# the lower bound, the largest particles the scheme admits, and it falls fastest. The P3 numbers
# and masses therefore need bounds-preserving advection, such as `WENO(bounds = (0, Inf))`.

struct P3NumberRelaxations{FT}
    cloud :: FT  # tendency replacing the explicit cloud number relaxation, minus that relaxation
    rain :: FT
    ice :: FT
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The tendency that relaxes a number density into the bounds `lower ≤ c ≤ upper` implicitly over
the coming stage, at the rate `1 / τ`, minus the explicit relaxation tendency `explicit` that
the process rates already carry: `(clamp(c̃, lower, upper) - c̃) / (τ + Δt) - explicit`.

`c̃` is the number density that the stage start and every tendency but the relaxation leave,
and the bounds, with `lower ≤ upper`, are those of the mass that they leave. Without mass both
are zero, and the number decays to `c̃ τ / (τ + Δt)` over the stage. Zero (so that the explicit
relaxation stands) before the first time step, when the stage interval is not known.
"""
@inline function bounded_number_relaxation(c̃, lower, upper, explicit, τ, stage, arithmetic = IEEEArithmetic())
    known = AM.stage_interval_is_known(stage)
    change = ifelse(known, clamp(c̃, lower, upper) - c̃, zero(c̃))
    duration = ifelse(known, τ + stage.Δt, one(τ))
    return @withmath arithmetic change / duration - ifelse(known, explicit, zero(explicit))
end

# What the stage start and every tendency leave of the field `name`, given the P3 process
# tendency `Gᵖ` of it, which is not in `G` yet.
@inline stage_remainder_with(i, j, k, G, stage, name, Gᵖ) =
    AM.stage_remainder(i, j, k, G, stage, name) + AM.stage_duration(stage) * Gᵖ

@inline function p3_number_relaxations(i, j, k, G, stage, p3::P3, ρ, ℳ, properties, rates, result)
    FT = typeof(ρ)
    parameters = p3.process_rates
    τ = parameters.sink_limiting_timescale

    # Rain: the bounds on the slope of the exponential distribution, `λ₁ ≤ λʳ ≤ λ₂`, bound the
    # number by `q̃ λ³ / π ρʷ`.
    rain_explicit = ρ * rates.rain_number_correction
    ρq̃ʳ = max(0, stage_remainder_with(i, j, k, G.ρqʳ, stage, Val(:ρqʳ), result.tendency_ρqʳ))
    ρñʳ = stage_remainder_with(i, j, k, G.ρnʳ, stage, Val(:ρnʳ), result.tendency_ρnʳ - rain_explicit)
    rain = bounded_number_relaxation(ρñʳ,
                                     rain_number_from_slope(ρq̃ʳ, parameters.minimum_rain_slope, parameters),
                                     rain_number_from_slope(ρq̃ʳ, parameters.maximum_rain_slope, parameters),
                                     rain_explicit, τ, stage, p3.arithmetic)

    # Ice: the λ limiter bounds the number per unit of total ice mass (with the liquid coating
    # where it is tracked), and the number density is capped.
    ice_explicit = ρ * (rates.ice_number_correction - rates.ice_number_limit)
    ρq̃ⁱ = max(0, stage_remainder_with(i, j, k, G.ρqⁱ, stage, Val(:ρqⁱ), result.tendency_ρqⁱ))
    ρq̃ʷⁱ = max(0, stage_remainder_with(i, j, k, G.ρqʷⁱ, stage, Val(:ρqʷⁱ), result.tendency_ρqʷⁱ))
    ρq̃ⁱ = ρq̃ⁱ + ifelse(liquid_fraction_routing_active(parameters), ρq̃ʷⁱ, zero(ρ))
    ρñⁱ = stage_remainder_with(i, j, k, G.ρnⁱ, stage, Val(:ρnⁱ), result.tendency_ρnⁱ - ice_explicit)
    ice_upper = min(maximum_ice_number(properties.nⁱ_maximum_per_mass, ρq̃ⁱ),
                    FT(parameters.maximum_ice_number_density))
    ice_lower = min(properties.nⁱ_minimum_per_mass * ρq̃ⁱ, ice_upper)
    ice = bounded_number_relaxation(ρñⁱ, ice_lower, ice_upper, ice_explicit, τ, stage, p3.arithmetic)

    cloud = p3_cloud_number_relaxation(i, j, k, G, stage, p3, p3.aerosol, ρ, ℳ, properties, rates, result, τ)

    return P3NumberRelaxations(cloud, rain, ice)
end

# The most ice particles that the mass density `ρqⁱ` can be carried by. Without the tables
# there is no size bound (`nⁱ_maximum_per_mass` is infinite), and only the cap applies.
@inline function maximum_ice_number(nⁱ_maximum_per_mass, ρqⁱ)
    bounded = isfinite(nⁱ_maximum_per_mass)
    number_per_mass = ifelse(bounded, nⁱ_maximum_per_mass, zero(nⁱ_maximum_per_mass))
    unbounded = ifelse(bounded, zero(ρqⁱ), oftype(ρqⁱ, Inf))
    return number_per_mass * ρqⁱ + unbounded
end

# The prescribed-Nᶜˡ path has no cloud number prognostic.
@inline p3_cloud_number_relaxation(i, j, k, G, stage, p3, ::Nothing, ρ, ℳ, properties, rates, result, τ) = zero(ρ)

# Cloud droplets: the bounds on the mean droplet diameter bound the number by
# `6 q̃ λ³ / π ρʷ (μ + 1)(μ + 2)(μ + 3)` at the bounds of the slope `λ`, with the shape
# parameter `μ` of the state the rates are evaluated at.
@inline function p3_cloud_number_relaxation(i, j, k, G, stage, p3, ::AerosolActivation, ρ, ℳ,
                                            properties, rates, result, τ)
    FT = typeof(ρ)
    parameters = p3.process_rates
    explicit = ρ * rates.cloud_number_correction
    ρq̃ᶜˡ = max(0, stage_remainder_with(i, j, k, G.ρqᶜˡ, stage, Val(:ρqᶜˡ), result.tendency_ρqᶜˡ))
    ρñᶜˡ = stage_remainder_with(i, j, k, G.ρnᶜˡ, stage, Val(:ρnᶜˡ), result.tendency_ρnᶜˡ - explicit)
    μᶜˡ = liu_daum_shape_parameter(max(ℳ.nᶜˡ, FT(p3.minimum_number_per_unit_mass)) * ρ, p3.cloud.shape, p3.arithmetic)
    minimum_slope, maximum_slope = cloud_slope_bounds(μᶜˡ, parameters)
    lower = cloud_number_from_slope(ρq̃ᶜˡ, minimum_slope, μᶜˡ, parameters.liquid_water_density, p3.arithmetic)
    upper = cloud_number_from_slope(ρq̃ᶜˡ, maximum_slope, μᶜˡ, parameters.liquid_water_density, p3.arithmetic)
    return bounded_number_relaxation(ρñᶜˡ, lower, upper, explicit, τ, stage, p3.arithmetic)
end

#####
##### Cells with no microphysical work
#####
##### Following the reference implementation's `compute_procs` test (`microphy_p3.f90`), the
##### process rates are evaluated only where hydrometeors are present or nucleation is
##### possible, i.e. where the relative humidity reaches
##### `nucleation_relative_humidity_threshold` (95%) with respect to liquid (T ≥ T₀) or
##### ice (T < T₀). Elsewhere every rate is gated to zero, so the full evaluation would
##### only add zeros to `Gⁿ`. A leftover rain or ice number with no mass counts as present:
##### the full evaluation relaxes it to zero, and skipping the cell would leave it in place.
#####
##### The tendency kernel does more than add the rates of the state it reads. It advances
##### the liquid vapor exchange implicitly from what the coming stage starts with, relaxes
##### each number into the size bounds of the mass the stage leaves, and bounds the rime by
##### the ice the stage leaves (`implicit_liquid_relaxation.jl`, `p3_number_relaxations`,
##### `p3_rime_limits`). Each of those reads the state the stage starts from and the
##### tendencies accumulated so far, transport above all, which can hold hydrometeors where
##### the current state holds none. A cell is therefore skipped only if
#####
#####   * the current state holds no hydrometeor mass at or above `minimum_mass_fraction`
#####     and no number above `minimum_number_per_unit_mass` in magnitude;
#####   * neither does what the stage start and the accumulated tendencies leave of each
#####     hydrometeor field (`AtmosphereModels.stage_remainder`), in magnitude, so that a
#####     negative remainder that the relaxations would refill is worked on too;
#####   * the vapor is below the saturation threshold after adding what the implicit liquid
#####     relaxation adds to the vapor excess of the rate state: the difference to the excess
#####     of the stage start (`stage_start_vapor_excess`), and the external forcing over the
#####     stage (`Δtᶠ Aˡ`, `stage_forcing_interval`);
#####   * the scheme has no process that acts in clear, subsaturated air: no prognostic vapor
#####     excess and no subgrid condensation, whose correlation Γ condenses where the grid
#####     mean is subsaturated.
#####
##### What a skipped cell leaves out is then the drain of residue below the mass and number
##### floors, at no more than the residue per `sink_limiting_timescale`.
#####

# Relative humidity qᵛ / qᵛ⁺ above which nucleation is possible (the reference `compute_procs`
# test is a subsaturation qᵛ / qᵛ⁺ - 1 ≥ -0.05). `1 + FT(-0.05) == FT(0.95)` in Float32 and Float64.
const nucleation_relative_humidity_threshold = 0.95

# Gridless form: the state the rates are evaluated at is the state they are applied to.
@inline p3_processes_active(p3::P3, ρ, ℳ::P3MicrophysicalState, 𝒰, constants) =
    rate_state_processes_active(p3, ℳ, 𝒰, p3_saturation_state(p3, 𝒰, constants), zero(ρ))

# `vapor_excess_offset` is what the coming stage adds to the vapor excess of the rate state
# before the liquid relaxation acts on it (zero without a stage).
@inline function rate_state_processes_active(p3::P3, ℳ::P3MicrophysicalState, 𝒰, saturation::P3SaturationState,
                                             vapor_excess_offset)
    qᵐⁱⁿ = p3.minimum_mass_fraction
    nᵐⁱⁿ = p3.minimum_number_per_unit_mass
    qʷⁱ = active_liquid_on_ice(p3, ℳ.qʷⁱ)
    # The raw coating counts too: where it is not tracked the rates drain what is left of it.
    hydrometeors_present = (ℳ.qᶜˡ ≥ qᵐⁱⁿ) | (ℳ.qʳ ≥ qᵐⁱⁿ) |
                           (total_ice_mass(ℳ.qⁱ, qʷⁱ) ≥ qᵐⁱⁿ) | (ℳ.qʷⁱ ≥ qᵐⁱⁿ) |
                           (abs(ℳ.nʳ) > nᵐⁱⁿ) | (abs(ℳ.nⁱ) > nᵐⁱⁿ) |
                           cloud_number_present(p3.aerosol, ℳ.nᶜˡ, nᵐⁱⁿ)

    # Saturation over ice below T₀ and over liquid at or above it. The threshold factor
    # is rounded to the working precision so the comparison stays in `FT`.
    FT = typeof(qᵐⁱⁿ)
    qᵛ = 𝒰.moisture_mass_fractions.vapor + max(0, vapor_excess_offset)
    qᵛ⁺ = saturation.ice_or_liquid_saturation_specific_humidity
    nucleation_possible = qᵛ ≥ FT(nucleation_relative_humidity_threshold) * qᵛ⁺

    return hydrometeors_present | nucleation_possible | always_evaluate_processes(p3)
end

# Grid form: the current state, and what the coming stage starts with and leaves.
@inline function p3_processes_active(i, j, k, G, stage, p3::P3, states, saturation::P3SaturationState, constants,
                                     grid_stage = GridLiquidRelaxationStage(i, j, k, G, stage))
    always_evaluate_processes(p3) && return true

    (; ρ, ℳ, 𝒰) = states
    offset = stage_vapor_excess_offset(grid_stage, p3, states, saturation, constants)

    return rate_state_processes_active(p3, ℳ, 𝒰, saturation, offset) |
           stage_hydrometeors_present(i, j, k, G, stage, p3, ρ)
end

# What the implicit liquid relaxation adds to the vapor excess `qᵛ - qᵛ⁺ˡ` of the rate state
# (`implicit_liquid_vapor_rates`): the difference to the excess of the stage start
# (`stage_start_vapor_excess`) and `Δtᶠ Aˡ`, zero before the first time step.
@inline function stage_vapor_excess_offset(grid_stage::GridLiquidRelaxationStage, p3, states, saturation, constants)
    (; ρ, 𝒰) = states
    FT = typeof(ρ)
    Δqᵛ, Δtᶠ = liquid_relaxation_stage_offset(grid_stage, ρ, p3.arithmetic)
    start = stage_start_when_active(grid_stage.start, AM.stage_interval_is_known(grid_stage.stage))
    T = saturation.T
    qᵛ⁺ˡ = saturation.qᵛ⁺ˡ
    Rᵛ = FT(vapor_gas_constant(constants))
    ℒˡ = vaporization_latent_heat(constants, T)
    ξˡ = liquid_psychrometric_correction(constants, ℒˡ, qᵛ⁺ˡ, Rᵛ, T)
    P = air_pressure(𝒰, constants, T)
    Aˡ = external_vapor_excess_forcing(qᵛ⁺ˡ, ℒˡ, T, P, states.temperature_tendency,
                                       states.pressure_tendency, constants, p3.arithmetic)
    qᵛ = 𝒰.moisture_mass_fractions.vapor
    return stage_start_vapor_excess(start, qᵛ, qᵛ⁺ˡ, ξˡ, Δqᵛ) - (qᵛ - qᵛ⁺ˡ) + Δtᶠ * Aˡ
end

# Whether the state the coming stage starts from and the tendencies accumulated so far leave
# any hydrometeor: a mass at or above the mass floor or a number above the number floor, in
# magnitude. Before the first time step the remainder is the starting value.
@inline function stage_hydrometeors_present(i, j, k, G, stage, p3, ρ)
    ρqᵐⁱⁿ = ρ * p3.minimum_mass_fraction
    ρnᵐⁱⁿ = ρ * p3.minimum_number_per_unit_mass
    mass_left = (abs(AM.stage_remainder(i, j, k, G.ρqᶜˡ, stage, Val(:ρqᶜˡ))) ≥ ρqᵐⁱⁿ) |
                (abs(AM.stage_remainder(i, j, k, G.ρqʳ, stage, Val(:ρqʳ))) ≥ ρqᵐⁱⁿ) |
                (abs(AM.stage_remainder(i, j, k, G.ρqⁱ, stage, Val(:ρqⁱ))) ≥ ρqᵐⁱⁿ) |
                (abs(AM.stage_remainder(i, j, k, G.ρqᶠ, stage, Val(:ρqᶠ))) ≥ ρqᵐⁱⁿ) |
                (abs(AM.stage_remainder(i, j, k, G.ρqʷⁱ, stage, Val(:ρqʷⁱ))) ≥ ρqᵐⁱⁿ)
    number_left = (abs(AM.stage_remainder(i, j, k, G.ρnʳ, stage, Val(:ρnʳ))) > ρnᵐⁱⁿ) |
                  (abs(AM.stage_remainder(i, j, k, G.ρnⁱ, stage, Val(:ρnⁱ))) > ρnᵐⁱⁿ) |
                  cloud_number_present(p3.aerosol, p3_cloud_number_remainder(i, j, k, G, stage, p3.aerosol),
                                       ρnᵐⁱⁿ)
    return mass_left | number_left
end

# The prescribed droplet number is a scheme parameter, not a leftover to relax away.
@inline cloud_number_present(::Nothing, nᶜˡ, nᵐⁱⁿ) = false
@inline cloud_number_present(::AerosolActivation, nᶜˡ, nᵐⁱⁿ) = abs(nᶜˡ) > nᵐⁱⁿ

# A prognostic vapor excess relaxes towards its diagnosed value in clear air too, and the
# subgrid condensation correlation condenses where the grid mean is subsaturated.
@inline always_evaluate_processes(p3::P3) =
    always_evaluate_processes(p3.process_rates) | always_evaluate_processes(p3.condensation)

@inline always_evaluate_processes(::ProcessRate{FT, DiagnosticVaporExcess}) where FT = false
@inline always_evaluate_processes(::ProcessRate{FT, PrognosticVaporExcess}) where FT = true
@inline always_evaluate_processes(::GridMeanCondensation) = false
@inline always_evaluate_processes(condensation) = true

#####
##### Fused tendency override (fast path for AtmosphereModel)
#####
#
# P3 evaluates its process rates from the current state with the adiabatic-only
# diffusional-growth driver described above, and adds them to `Gⁿ` in the same kernel.
# P3 sedimentation is assembled separately by the scalar transport operators using the
# fall speeds `update_microphysical_auxiliaries!` established during `update_state!`.
# The state-based `microphysical_tendency` methods above remain the gridless fallback
# used by ParcelModels.

# Just the `Gⁿ` slots P3 writes, not the model's whole tendency tuple. Dispatch is on a
# *type*, so the reduced tuple is a compile-time constant.
@inline p3_tendency_fields(G, p3::P3) =
    merge((; G.ρqᵛ, G.ρqᶜˡ, G.ρqʳ, G.ρnʳ, G.ρqⁱ, G.ρnⁱ, G.ρqᶠ, G.ρbᶠ, G.ρqʷⁱ),
          p3_aerosol_tendency_fields(G, p3.aerosol),
          p3_vapor_excess_tendency_fields(G, p3.process_rates))

@inline p3_aerosol_tendency_fields(G, ::Nothing) = (;)
@inline p3_aerosol_tendency_fields(G, ::AerosolActivation{<:Any, false}) = (; G.ρnᶜˡ)
@inline p3_aerosol_tendency_fields(G, ::AerosolActivation{<:Any, true}) = (; G.ρnᶜˡ, G.ρnᵃ)

@inline p3_vapor_excess_tendency_fields(G, ::ProcessRate{FT, DiagnosticVaporExcess}) where FT = (;)
@inline p3_vapor_excess_tendency_fields(G, ::ProcessRate{FT, PrognosticVaporExcess}) where FT = (; G.ρδqᵛ⁺ˡ)

# The surface temperature is auxiliary state, refreshed by `update_state!` with the temperature,
# so that the tendencies and diagnostics read after a `set!` see the current column.
AM.update_microphysical_column_auxiliaries!(p3::P3, model) =
    compute_p3_surface_temperature!(model.microphysical_fields.surface_temperature, model.temperature, model.grid)

#####
##### Kernel arithmetic: the architecture the P3 tendency kernel is compiled for
#####

p3_kernel_architecture(::IEEEArithmetic, arch) = arch
p3_kernel_architecture(::ApproximateDivision, arch) = arch
p3_kernel_architecture(::FastArithmetic, arch) = fastmath_architecture(arch)

fastmath_architecture(arch) = arch
fastmath_architecture(arch::GPU) = GPU(fastmath_device(arch.device))

# KernelAbstractions backends that support fast math (CUDA.jl's `CUDABackend`) carry a
# `fastmath::Bool` field. Rebuild the device with that field set, keeping its other options,
# so Breeze needs no dependency on the backend package. Devices without it are returned as is,
# with a warning: this runs once, when the kernel architecture is chosen, not in a kernel.
function fastmath_device(device)
    D = typeof(device)
    if !hasfield(D, :fastmath)
        @warn "Fast arithmetic was requested, but the device $D has no `fastmath` option; " *
              "P3 kernels will run without fast math." maxlog=1
        return device
    end
    options = map(name -> name === :fastmath ? true : getfield(device, name), fieldnames(D))
    return D(options...)
end

function AM.compute_microphysical_tendencies!(p3::P3, model)
    grid = model.grid
    arch = grid.architecture
    μ = model.microphysical_fields

    ρ_field = AM.total_density(model.dynamics)

    stage = AM.StageStart(model, fields -> p3_tendency_fields(fields, p3))
    thermodynamic_stage = AM.thermodynamic_stage_start(model)

    launch!(p3_kernel_architecture(p3.arithmetic, arch), grid, :xyz, _p3_add_tendencies_kernel!,
            p3_tendency_fields(model.timestepper.Gⁿ, p3), stage, thermodynamic_stage,
            μ, model.formulation, model.dynamics, grid,
            model.thermodynamic_constants, p3, ρ_field,
            model.velocities,
            subgrid_supersaturation_fields(p3.condensation, model), model.temperature)

    return nothing
end

#####
##### Phase relaxation rate (see `AtmosphereModels.phase_relaxation_rate`)
#####

@inline function AM.phase_relaxation_rate(i, j, k, grid, p3::P3, μ, 𝒰, constants)
    ρ = density(𝒰, constants)
    ℳ = p3_relaxation_microphysical_state(i, j, k, p3, μ, ρ)
    return p3_phase_relaxation_rates(p3, ρ, ℳ, 𝒰, constants).ωᶜ
end

# The microphysical state that the phase relaxation rate reads, at density ρ (no velocities).
@inline function p3_relaxation_microphysical_state(i, j, k, p3, μ, ρ)
    FT = typeof(ρ)
    nᶜˡ = grid_cloud_droplet_number(p3, p3.aerosol, μ, i, j, k, ρ)
    @inbounds begin
        qᶜˡ = @withmath p3.arithmetic μ.ρqᶜˡ[i, j, k] / ρ
        qʳ  = @withmath p3.arithmetic μ.ρqʳ[i, j, k] / ρ
        nʳ  = @withmath p3.arithmetic μ.ρnʳ[i, j, k] / ρ
        qⁱ  = @withmath p3.arithmetic μ.ρqⁱ[i, j, k] / ρ
        nⁱ  = @withmath p3.arithmetic μ.ρnⁱ[i, j, k] / ρ
        qᶠ  = @withmath p3.arithmetic μ.ρqᶠ[i, j, k] / ρ
        bᶠ  = @withmath p3.arithmetic μ.ρbᶠ[i, j, k] / ρ
        qʷⁱ = @withmath p3.arithmetic μ.ρqʷⁱ[i, j, k] / ρ
    end
    return P3MicrophysicalState(qᶜˡ, nᶜˡ, qʳ, nʳ, qⁱ, nⁱ, qᶠ, bᶠ, qʷⁱ, zero(FT), zero(FT), zero(FT))
end

#####
##### Number concentration diagnostic
#####
#
# P3 carries prognostic number-density fields for rain and ice, and for cloud liquid when
# aerosol activation is enabled. The default prescribed-Nᶜˡ path has no `ρnᶜˡ` prognostic,
# but cloud droplets are still part of the model: their total number concentration is the
# constant `p3.cloud.number_concentration`. Represent that constant as a lazy operation so
# `number_concentration_field` works uniformly.

struct PrescribedCloudNumberKernelFunction{FT}
    number_concentration :: FT
end

Utils.prettysummary(::PrescribedCloudNumberKernelFunction) =
    "PrescribedCloudNumberKernelFunction"

@inline (kernel::PrescribedCloudNumberKernelFunction)(i, j, k, grid) =
    kernel.number_concentration

Microphysics.number_concentration(model, ::P3, ::Val{:rain}) =
    get(model.microphysical_fields, :ρnʳ, nothing)

Microphysics.number_concentration(model, p3::P3, ::Val{:cloud_liquid}) =
    cloud_number_concentration(model, p3, p3.aerosol)

function cloud_number_concentration(model, p3, ::Nothing)
    kernel = PrescribedCloudNumberKernelFunction(p3.cloud.number_concentration)
    return KernelFunctionOperation{Center, Center, Center}(kernel, model.grid)
end

cloud_number_concentration(model, p3, aerosol) =
    get(model.microphysical_fields, :ρnᶜˡ, nothing)

Microphysics.number_concentration(model, ::P3, ::Val{:ice}) =
    get(model.microphysical_fields, :ρnⁱ, nothing)

Microphysics.number_concentration(model, ::P3, ::Val) = nothing
