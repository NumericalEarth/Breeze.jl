#####
##### Implicit relaxation of cloud condensation, rain vapor exchange and droplet activation
#####
#
# On the grid, the vapor exchange of liquid is advanced by backward Euler toward a non-negative
# target over the coming stage, from what the stage start and every other tendency leave of the
# cloud (`c̃ = c⁰ + Δt Gᵒ`, see `AtmosphereModels.stage_remainder`), instead of being capped by
# the vapor excess over `sink_limiting_timescale`:
#
#   * cloud and rain see the vapor excess that the stage starts from, divided by the
#     psychrometric correction ξˡ. It is the vapor excess of the thermodynamic rate state with
#     the vapor that the stage starts with above that state returned to it, with its latent heat
#     (`ξˡ Δqᵛ`): where the stages of a step all start from the step start, the rate state of a
#     later stage has already been brought toward saturation by an earlier one, and its vapor
#     excess alone would add almost nothing to the cloud the stage starts from. Cloud also sees
#     the subgrid condensation correlation Γ;
#   * the external forcing Aˡ of the vapor excess (`external_vapor_excess_forcing`: adiabatic
#     cooling and expansion) acts over the stage too. The update is the backward-Euler step of
#     ∂ₜx = Aˡ - Σε x, so the excess x above includes Aˡ Δt. In steady ascent it then settles at
#     Aˡ / Σε for any stage interval, and not at Aˡ (1 / Σε + Δt). Where the stages of a step all
#     start from the step start, the state of a later stage already holds the forcing of the
#     earlier one, and only the rest of the interval is added (`Δtᶠ`);
#   * their relaxation coefficients are evaluated at that same state. Cloud can evaporate
#     at most the stage remainder c̃, so its target is max(0, max(0, c̃) + (qᵛ - qᵛ⁺ˡ + Aˡ Δtᶠ + Γ) / ξˡ),
#     which is non-negative where transport leaves a negative remainder too.
#
# Cloud and rain draw on one vapor excess, so they are relaxed together
# (`AtmosphereModels.shared_excess_relaxation_rates`): the excess decays as
# `x⁺ = x / (1 + Δt (εˡ + εʳ))`, split between them by `εᵢ / Σε`. Each rate is a fraction
# `εᵢ Δt / (1 + Δt Σε) < 1` of its own excess, so neither overshoots its target at any `ε Δt`.
# The grid kernel does not weight these transfers by the Patankar fraction of their donor, which
# would limit them twice: it draws them first, and advances the explicit sinks of the donor in
# Patankar form against what they leave (`p3_sink_fractions`). Cloud evaporation is bounded by the
# cloud the stage leaves by construction. Rain evaporation relaxes the vapor deficit, not the
# rain, so it is limited there to the rain the stage leaves. Neither is budgeted against the
# cloud and rain of the state the rates see over `sink_limiting_timescale`, as the explicit
# rates are (`compute_p3_process_rates`): that budget would cap them again.
#
# Activation relaxes the droplet number toward the activated number over the activation time
# scale, with the seed mass of the activated droplets, as a third channel of the same relaxation.
# Its target is capped by the aerosol available, so it asks for no more than the reservoir holds.
# It takes the seed mass of the droplets still to activate from the vapor, not the vapor excess.
# How the channels slow one another is the `activation_vapor_sink` option
# (`liquid_relaxation_decay_factors`):
# `UniformActivationSink` adds the whole coefficient ωᵃ to the decay of all, as if activation relaxed
# the whole excess; `ProportionalActivationSink` weights it by the share of the excess that the
# seed mass is.
#
# Ice deposition, the liquid coating of ice and ice nucleation are left to the explicit rates and
# their caps in `limit_ice_vapor_rates`. Where ice shares the vapor, the liquid and ice exchange
# should be one 2×2 backward-Euler solve, for the cloud excess toward its equilibrium condensate
# and the ice excess toward ice saturation, which has a closed form; it would replace the call
# to `shared_excess_relaxation_rates` in `implicit_liquid_vapor_rates` below and the call to
# `limit_ice_vapor_rates` that follows it in `compute_p3_process_rates`.

"""
$(TYPEDEF)

What the coming stage starts from for the implicit liquid relaxation: the stage interval `Δt`,
and the cloud liquid mass `qᶜˡ` and number `nᶜˡ` per unit mass that the stage start and every
other tendency leave. `active` is false before the first time step, when the stage interval is
not known; the explicit rates are used then.

`Δqᵛ` is the vapor per unit mass that the stage starts with above that of the state the rates
are evaluated at, which is zero where the stage starts from that state. `qʳ` and `qʷⁱ` are the
rain and the liquid coating of ice that the stage start and every other tendency leave, which
bound what the stage can evaporate of them where the ice-phase caps project that evaporation.
`Gᵛ` is the tendency of the vapor per unit mass accumulated so far (transport and every other
tendency but the microphysics'): the vapor available to the stage is that of its start plus
`Δt Gᵛ`, which bounds what condensation and activation remove over the stage.
`Δtᶠ` is the signed time from the rate state to the stage end. It accounts for the external
forcing already present in the rate state. It can be negative when MIS stage times decrease.
"""
struct LiquidRelaxationStage{FT, B}
    Δt :: FT
    qᶜˡ :: FT
    nᶜˡ :: FT
    active :: B
    Δqᵛ :: FT
    qʳ :: FT
    qʷⁱ :: FT
    Gᵛ :: FT
    Δtᶠ :: FT
end

# A stage that starts from the state the rates see, with no other vapor tendency and with rain
# and coating that do not bound their evaporation (single-cell tests).
LiquidRelaxationStage(Δt, qᶜˡ, nᶜˡ, active) =
    LiquidRelaxationStage(Δt, qᶜˡ, nᶜˡ, active, zero(Δt), convert(typeof(Δt), Inf), convert(typeof(Δt), Inf), zero(Δt), Δt)

# A stage with the vapor offset, rain and coating of a stage and no other vapor tendency
LiquidRelaxationStage(Δt, qᶜˡ, nᶜˡ, active, Δqᵛ, qʳ, qʷⁱ) =
    LiquidRelaxationStage(Δt, qᶜˡ, nᶜˡ, active, Δqᵛ, qʳ, qʷⁱ, zero(Δt), Δt)

# A stage that is already evaluated (single-cell tests). The grid kernel passes one that reads
# the tendencies where the relaxation needs them; see `GridLiquidRelaxationStage`.
@inline liquid_relaxation_stage(stage::LiquidRelaxationStage, aerosol, ρ, arithmetic = IEEEArithmetic()) = stage
@inline liquid_relaxation_stage(::Nothing, aerosol, ρ, arithmetic = IEEEArithmetic()) = nothing

# What the ice-phase limits (`limit_ice_vapor_rates`) need of the stage to project the vapor it
# leaves: the vapor the stage starts with above the rate state, the vapor tendency of every other
# process, and the rain and the liquid coating of ice that the stage leaves to evaporate. The evaporation rates of
# both can ask for more, and are limited to that afterwards (`p3_sink_fractions`). Without a
# stage the projection starts from the rate state and both are budgeted afterwards.
@inline stage_vapor_offset(::Nothing, FT) = zero(FT)
@inline stage_vapor_offset(stage::LiquidRelaxationStage, FT) = ifelse(stage.active, stage.Δqᵛ, zero(FT))

# The vapor relaxation coefficient of dry ice with which deposition is relaxed implicitly over the
# stage (`limit_ice_vapor_rates`): zero, which keeps the explicit rate, without a stage
@inline stage_ice_relaxation(::Nothing, εⁱ) = zero(εⁱ)
@inline stage_ice_relaxation(stage::LiquidRelaxationStage, εⁱ) = ifelse(stage.active, εⁱ, zero(εⁱ))

@inline stage_vapor_tendency(::Nothing, FT) = zero(FT)
@inline stage_vapor_tendency(stage::LiquidRelaxationStage, FT) = ifelse(stage.active, stage.Gᵛ, zero(FT))

@inline stage_rain(::Nothing, FT) = convert(FT, Inf)
@inline stage_rain(stage::LiquidRelaxationStage, FT) = ifelse(stage.active, max(0, stage.qʳ), convert(FT, Inf))

@inline stage_coating(::Nothing, FT) = convert(FT, Inf)
@inline stage_coating(stage::LiquidRelaxationStage, FT) =
    ifelse(stage.active, max(0, stage.qʷⁱ), convert(FT, Inf))

# Whether the liquid vapor exchange is relaxed implicitly over the coming stage: not for the
# gridless rates, and not before the first time step.
@inline liquid_interval(::Nothing, fallback) = fallback
@inline liquid_interval(stage::LiquidRelaxationStage, fallback) = ifelse(stage.active, stage.Δt, fallback)

@inline liquid_relaxation_is_active(::Nothing) = false
@inline liquid_relaxation_is_active(stage::LiquidRelaxationStage) = stage.active

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The cloud liquid mass per unit mass that cloud liquid relaxes toward, given the
`saturation_excess` `s̄ = qᵛ - qᵛ⁺ˡ + ξˡ qᶜˡ` of total water, the psychrometric correction `ξˡ`,
and the subgrid condensation correlation `Γ = ⟨s⁺⟩ - s̄` of the `condensation` option
(see `cloud_condensation_correlation`).

On the grid mean (`Γ = nothing`) a cell holds condensate where it is saturated on the mean,
`max(0, s̄) / ξˡ`. With subgrid condensation it holds the equilibrium condensate of its
distribution of saturation excess, `⟨s⁺⟩ / ξˡ = max(0, s̄ + Γ) / ξˡ`, which is non-negative too,
so the relaxation keeps its bounds.
"""
@inline liquid_equilibrium_condensate(::Nothing, saturation_excess, ξˡ, arithmetic = IEEEArithmetic()) =
    @withmath arithmetic max(0, saturation_excess) / ξˡ
@inline liquid_equilibrium_condensate(Γ, saturation_excess, ξˡ, arithmetic = IEEEArithmetic()) =
    @withmath arithmetic max(0, saturation_excess + Γ) / ξˡ

#####
##### The equilibrium condensate at the cloud the stage ends with
#####

# Without a placement (grid mean, `CloudCondensationOnly`) the equilibrium condensate does not depend on the cloud.
@inline cloud_relaxation_target(::Nothing, Γ, saturation_excess, ξˡ, q₀, w, p3, args...) =
    liquid_equilibrium_condensate(Γ, saturation_excess, ξˡ, p3.arithmetic)
@inline cloud_relaxation_target(distribution, Γ, saturation_excess, ξˡ, q₀, w, p3, ρ, state, nᶜˡ) =
    end_of_stage_cloud_equilibrium(distribution, Γ, saturation_excess, ξˡ, q₀, w, p3, ρ, state, nᶜˡ).equilibrium

# The equilibrium condensate q★(q) = max(0, s̄ + Γ(q)) / ξˡ of the placement of `distribution` at the cloud liquid `q`.
# The `invariants` of `distribution` (`placement_invariants`) do not depend on `q`.
@inline function placed_equilibrium_condensate(distribution, q, Γ, saturation_excess, ξˡ, p3, ρ, transport, nᶜˡ,
                                               invariants = placement_invariants(distribution))
    placement = placement_with_cloud_liquid(distribution, q, p3, ρ, transport, nᶜˡ, invariants.moments)
    Γ★ = placed_condensation_correlation(placement, Γ, invariants.saturated_density)
    return liquid_equilibrium_condensate(Γ★, saturation_excess, ξˡ)
end

# The quadratures of the placement of `distribution` that do not depend on the cloud liquid: the saturation excess moments of
# its distribution and the density of its saturated excess. The distribution carries both.
@inline function placement_invariants(distribution)
    moments = (; distribution.f⁺, s⁺ = distribution.positive_excess, distribution.f⁻, s⁻ = distribution.negative_excess)
    return (; moments, distribution.saturated_density)
end

# Bisections of the solve for the cloud the stage ends with (`end_of_stage_cloud_equilibrium`)
const end_of_stage_cloud_bisections = 10

# Solve q = q₀ + w q★(q) for the cloud liquid q that the stage ends with, q★(q) the equilibrium condensate of the
# distribution at that cloud: a fixed number of bisections of [q₀, q₀ + w q★(q₀)], then a linear interpolation.
@inline function end_of_stage_cloud_equilibrium(distribution, Γ, saturation_excess, ξˡ, q₀, w, p3, ρ, transport, nᶜˡ,
                                                bisections = end_of_stage_cloud_bisections)
    invariants = placement_invariants(distribution)
    equilibrium_condensate(q) =
        placed_equilibrium_condensate(distribution, q, Γ, saturation_excess, ξˡ, p3, ρ, transport, nᶜˡ, invariants)

    lower = q₀
    q★ˡ = equilibrium_condensate(lower)
    upper = q₀ + w * q★ˡ
    q★ᵘ = equilibrium_condensate(upper)

    # An empty bracket, most cells without cloud, needs no bisection
    for _ in 1:ifelse(lower < upper, bisections, 0)
        # The midpoint of the logarithm where the bracket spans more than a factor of four: small clouds are resolved too
        wide = upper > max(0, 4 * lower)
        geometric = sqrt(max(0, max(lower, eps(upper) * upper) * upper))
        q = ifelse(wide, geometric, (lower + upper) / 2)
        q★ = equilibrium_condensate(q)
        below = q < q₀ + w * q★
        lower, q★ˡ = ifelse(below, q, lower), ifelse(below, q★, q★ˡ)
        upper, q★ᵘ = ifelse(below, upper, q), ifelse(below, q★ᵘ, q★)
    end

    # The same interpolation of q and q★, so that q = q₀ + w q★ holds to round-off
    Rˡ = lower - q₀ - w * q★ˡ
    Rᵘ = upper - q₀ - w * q★ᵘ
    α = clamp(safe_ratio(-Rˡ, Rᵘ - Rˡ, one(w)), zero(w), one(w))
    cloud_liquid = lower + α * (upper - lower)
    equilibrium = q★ˡ + α * (q★ᵘ - q★ˡ)
    return (; cloud_liquid, equilibrium, bracket = upper - lower)
end

# Gridless rates (parcels, tests): the explicit caps of `limit_liquid_vapor_rates`.
@inline implicit_liquid_vapor_rates(::Nothing, liquid_rates, args...) = liquid_rates

# `liquid_rates` are the explicit liquid-phase rates with their caps, which the implicit ones
# replace where the stage interval is known; the liquid coating of ice keeps the explicit rates.
# `cloud_relaxation` and `rain_relaxation` are the relaxation coefficients that the coupled
# explicit rates were built with (`coupled_saturation_adjustment_rates`), at the same state.
@inline function implicit_liquid_vapor_rates(stage, liquid_rates, p3, ρ, ℳ, state, constants,
                                             cloud_water_adjustment, cloud_relaxation, rain_relaxation, Γ,
                                             temperature_tendency, pressure_tendency,
                                             distribution = nothing)
    FT = typeof(ρ)
    parameters = p3.process_rates
    τ = parameters.sink_limiting_timescale
    T = state.T
    qᵛ = state.qᵛ
    qᵛ⁺ˡ = state.qᵛ⁺ˡ

    # The psychrometric correction of the coupled explicit rates, evaluated at the same state.
    ℒˡ = vaporization_latent_heat(constants, T)
    ξˡ = liquid_psychrometric_correction(constants, ℒˡ, qᵛ⁺ˡ, T)

    # The vapor excess that the stage starts from. The cloud below is what the stage start
    # leaves, so the vapor and the heat must refer to that start too: the vapor that the stage
    # starts with above the rate state is returned to the rate state with its latent heat, which
    # raises the vapor excess by `ξˡ Δqᵛ`. It is exact where phase changes of liquid alone
    # separate the two states. Vapor that transport moved between them is weighted likewise,
    # and deposition by the latent heat of vaporization, for want of the heat the stage starts
    # from; TODO: diagnose the thermodynamic state of the stage start instead. The cloud's
    # equilibrium condensate is that of the subgrid distribution where the `condensation`
    # option supplies Γ.
    #
    # The external forcing Aˡ changes the excess over the stage. The rate state already holds its
    # effect since the stage start where it is ahead of it, so only the rest of the interval is added.
    Aˡ = external_vapor_excess_forcing(qᵛ⁺ˡ, PlanarLiquidSurface(), T, state.P, temperature_tendency, pressure_tendency,
                                       constants, p3.arithmetic)
    vapor_excess = qᵛ - qᵛ⁺ˡ + ξˡ * stage.Δqᵛ + stage.Δtᶠ * Aˡ
    # Tiny cloud in subsaturated air evaporates no slower than over `sink_limiting_timescale`
    subsaturated = @withmath p3.arithmetic (vapor_excess / max(qᵛ⁺ˡ, FT(parameters.floors.divisor))) <
                   -parameters.subsaturation_evaporation_threshold
    tiny_cloud = subsaturated & (ℳ.qᶜˡ < parameters.tiny_mass_evaporation_threshold) & (ℳ.qᶜˡ > 0)
    cloud_relaxation = @withmath p3.arithmetic ifelse(tiny_cloud, max(cloud_relaxation, 1 / τ), cloud_relaxation)

    # With a prognostic vapor excess the rates see a state whose cloud is shifted by
    # `cloud_water_adjustment` to align the vapor excess with the prognostic one (`ℳ` and `state`
    # are that state), and the alignment is applied as its own rate. The cloud the stage leaves
    # is shifted likewise, so the relaxation is driven by the aligned vapor excess, as the
    # explicit rates are, and does not also carry out the alignment.
    Δt = stage.Δt
    c̃ = stage.qᶜˡ + cloud_water_adjustment
    # Transported cloud changes the available donor. Only a vapor deficit at the
    # thermodynamic rate state drives evaporation. A negative remainder is not a donor: the
    # target is that of no cloud, and the cloud relaxes toward it from the remainder itself,
    # so the deficit is refilled from vapor.
    rain_excess = @withmath p3.arithmetic vapor_excess / ξˡ
    saturation_excess = vapor_excess + ξˡ * max(0, c̃)
    cloud_excess = liquid_equilibrium_condensate(Γ, saturation_excess, ξˡ, p3.arithmetic) - c̃
    # Activation relaxes toward its own target (`implicit_cloud_droplet_activation`) at its own
    # rate ωᵃ, drawing on the same vapor as cloud growth and rain: activation, cloud and rain are
    # channels of one implicit relaxation. Each channel takes ωᵢ xᵢ / Dᵢ of its own excess xᵢ
    # (the vapor excess over ξˡ for cloud that grows and for rain, the seed mass of the droplets
    # still to activate for activation), with the decays Dᵢ of `liquid_relaxation_decay_factors`, so
    # that together they do not carry the vapor past saturation for any stage interval.
    # Activation alone over the stage is ωᵃ xᵃ / (1 + Δt ωᵃ); its decay replaces that denominator.
    # With `UniformActivationSink` all share Dᵢ = 1 + Δt (εᶜˡ + εʳ + ωᵃ), the decay of a vapor excess
    # that activation relaxed whole, although it takes only its seed mass: a channel that does
    # not act (no supersaturation, or no seed to add) does not slow the others, and one that acts
    # at all slows them by its whole coefficient. With `ProportionalActivationSink` a channel
    # slows the others by the share of the excess that it takes.
    #
    # Activation sees the vapor of the explicit rates (`p3_activation_vapor`): with a subgrid
    # distribution, the mean vapor excess of the part of the cell above its threshold; with
    # `CloudCondensationOnly`, prescribed-number droplets are seeded at the vapor that cloud liquid
    # sees, qᵛ + Γ. Without cloud the droplets' relaxation rate is zero, so this seed is what
    # starts cloud in a cell whose subgrid distribution is saturated and whose grid mean is not.
    # The grid-mean vapor it sees is that of the stage start, qᵛ⁺ˡ + vapor_excess. Activation is
    # then a channel of the activating part of the cell, which relaxes the grid-mean vapor at its
    # rate times the fraction of the cell it covers.
    #
    # The droplets that activation seeds grow over the same stage: the cloud channel relaxes at
    # the coefficient of the droplets the stage leaves, its cloud and the seeds, not at that of
    # the rate state, which has none where the stage starts cloud. Otherwise a seeded cell waits
    # a stage before it grows, a lag that grows with the number of stages. The seeds depend on
    # the shared decay in turn; one pass of the coupled step evaluates the coefficient at the
    # seeds of the decay without them.
    activating = p3_activation_vapor(p3, Γ, qᵛ⁺ˡ + vapor_excess, qᵛ⁺ˡ, distribution)
    activation = implicit_cloud_droplet_activation(p3.aerosol, p3, Δt, c̃, stage.nᶜˡ, ℳ,
                                                   activating.qᵛ, qᵛ⁺ˡ, ξˡ, T, ρ)
    ωᵃ = ifelse(activation.mass > 0, activation.relaxation, zero(FT))
    # Activation is diagnosed in the activating fraction of the cell. Its contribution
    # to the shared vapor decay is weighted by that same fraction. `activation_excess` is the seed mass of the
    # droplets still to activate: `activation.mass` is the rate ωᵃ xᵃ / (1 + Δt ωᵃ) of activation alone.
    activation_excess = @withmath p3.arithmetic activation.mass * (1 + Δt * activation.relaxation) / activation.relaxation
    activation_vapor_sink = p3.conditioning.activation_vapor_sink
    ωᵃᶜ = activating.fraction * ωᵃ
    decay = liquid_relaxation_decay_factors(activation_vapor_sink, Δt, cloud_relaxation, rain_relaxation, ωᵃᶜ,
                                            cloud_excess, rain_excess, activation_excess, p3.arithmetic)
    activation_share = @withmath p3.arithmetic activating.fraction * (1 + Δt * ωᵃ) / decay.activation
    seeded = stage_cloud_relaxes(activation_vapor_sink, activation, vapor_excess, c̃)
    cloud_relaxation = seeded_cloud_relaxation(p3.cloud_relaxation, p3, cloud_relaxation, seeded, activation,
                                               activation_share, c̃, stage.nᶜˡ, Δt, ρ, state.Dᵛ)
    decay = liquid_relaxation_decay_factors(activation_vapor_sink, Δt, cloud_relaxation, rain_relaxation, ωᵃᶜ,
                                            cloud_excess, rain_excess, activation_excess, p3.arithmetic)
    activation_share = @withmath p3.arithmetic activating.fraction * (1 + Δt * ωᵃ) / decay.activation
    activation = (; mass = activation.mass * activation_share, number = activation.number * activation_share)

    # The cloud the stage ends with is q⁺ = c̃ + w (q★ - c̃) + Δt aᵐ, where w = Δt εᶜˡ / decay.cloud is the share
    # of its excess that the shared decay closes over the stage, aᵐ the seed mass of activation and q★ the
    # equilibrium condensate. Where the placement of the subgrid distribution sets q★, it depends on the cloud
    # liquid; it is evaluated at q⁺, the cloud the stage ends with (`end_of_stage_cloud_equilibrium`).
    w = @withmath p3.arithmetic Δt * cloud_relaxation / decay.cloud
    q₀ = c̃ - w * c̃ + Δt * activation.mass
    target = cloud_relaxation_target(distribution, Γ, saturation_excess, ξˡ, q₀, w, p3, ρ, state, ℳ.nᶜˡ)
    cloud_excess = target - c̃
    cloud_rate = @withmath p3.arithmetic cloud_relaxation * cloud_excess / decay.cloud
    rain_rate = @withmath p3.arithmetic rain_relaxation * rain_excess / decay.rain

    # Tiny rain in subsaturated air: the backstop of the explicit rates (no target)
    tiny_rain = subsaturated & (ℳ.qʳ < parameters.tiny_mass_evaporation_threshold)
    rain_condensation = ifelse(tiny_rain, zero(FT), max(0, rain_rate))
    rain_evaporation = @withmath p3.arithmetic ifelse(tiny_rain, max(0, ℳ.qʳ) / τ, max(0, -rain_rate))

    # Diffusional growth and the seed mass of activation draw on one vapor: the vapor the stage
    # starts with plus what every other tendency adds or removes over the stage, `Δt Gᵛ`. Where
    # they ask for more of it together, they are scaled together, so that the vapor stays
    # non-negative. It is the only limit: the shared relaxation above already keeps them from
    # passing saturation, and growth and activation may still remove vapor where the grid mean is
    # subsaturated (growth on the subgrid correlation Γ, the refill of a negative cloud
    # remainder, the seed of activation). The seed mass and the number take the same fraction,
    # which keeps the size of the activated droplets.
    available_vapor = max(0, qᵛ + stage.Δqᵛ + Δt * stage.Gᵛ)
    growth = max(0, cloud_rate) + rain_condensation
    shared_fraction = sink_limiting_factor(growth + activation.mass, available_vapor, Δt, p3.arithmetic)
    cloud_rate = ifelse(cloud_rate > 0, shared_fraction * cloud_rate, cloud_rate)
    rain_condensation = shared_fraction * rain_condensation

    a = stage.active
    return (; condensation = ifelse(a, cloud_rate, liquid_rates.condensation),
            ccn_activation_mass = ifelse(a, shared_fraction * activation.mass, liquid_rates.ccn_activation_mass),
            ccn_activation_number = ifelse(a, shared_fraction * activation.number, liquid_rates.ccn_activation_number),
            rain_condensation = ifelse(a, rain_condensation, liquid_rates.rain_condensation),
            rain_evaporation = ifelse(a, rain_evaporation, liquid_rates.rain_evaporation),
            coating_condensation = liquid_rates.coating_condensation,
            coating_evaporation = liquid_rates.coating_evaporation)
end

# The decay `Dᵢ` that divides the rate `ωᵢ xᵢ` of each channel of the implicit liquid relaxation:
# cloud (`εᶜˡ`, `cloud_excess`), rain (`εʳ`, `rain_excess`, the vapor excess over `ξˡ`) and
# activation (`ωᵃ`, `activation_excess`).
#
# `UniformActivationSink`: one decay `1 + Δt Σω` for all, so that a channel slows the others by
# its whole coefficient as soon as it acts.
@inline function liquid_relaxation_decay_factors(::UniformActivationSink, Δt, εᶜˡ, εʳ, ωᵃ,
                                                 cloud_excess, rain_excess, activation_excess, arithmetic = IEEEArithmetic())
    shared_decay = 1 + Δt * (εᶜˡ + εʳ + ωᵃ)
    return (; cloud = shared_decay, rain = shared_decay, activation = shared_decay)
end

# `ProportionalActivationSink`: a channel slows the others by the share `sᵢ` of the vapor excess
# that it relaxes, and itself by its whole coefficient. Rain relaxes the whole excess. Cloud
# relaxes less where it evaporates and holds less water than the deficit, and activation where
# the seed mass of the droplets still to activate is less than the excess.
@inline function liquid_relaxation_decay_factors(::ProportionalActivationSink, Δt, εᶜˡ, εʳ, ωᵃ,
                                                 cloud_excess, rain_excess, activation_excess, arithmetic = IEEEArithmetic())
    sᶜˡ = excess_share(cloud_excess, rain_excess, arithmetic)
    sᵃ = excess_share(activation_excess, rain_excess, arithmetic)
    return (; cloud = 1 + Δt * (εᶜˡ + εʳ + ωᵃ * sᵃ),
            rain = 1 + Δt * (εʳ + εᶜˡ * sᶜˡ + ωᵃ * sᵃ),
            activation = 1 + Δt * (ωᵃ + εᶜˡ * sᶜˡ + εʳ))
end

# The share `clamp(xᵢ / x, 0, 1)` of the excess `x` that a channel with excess `xᵢ` relaxes:
# zero where they have opposite signs, and where there is no excess.
@inline function excess_share(xᵢ, x, arithmetic = IEEEArithmetic())
    none = x == 0
    denominator = ifelse(none, one(x), x)
    share = @withmath arithmetic clamp(xᵢ / denominator, 0, 1)
    return ifelse(none, zero(x), share)
end

# Whether the cloud channel relaxes at the coefficient of the droplets that the stage leaves
# (`seeded_cloud_relaxation`) where that is larger than the coefficient of the rate state.
#
# `UniformActivationSink`: where activation seeds droplets. Where the stage leaves another cloud
# than the rate state holds, the coefficient then changes by a finite amount as activation starts.
@inline stage_cloud_relaxes(::UniformActivationSink, activation, vapor_excess, c̃) = activation.mass > 0

# `ProportionalActivationSink`: wherever cloud grows on a vapor excess, on what the stage leaves of
# it or on seeds, which includes every cell that activates. The coefficient is then continuous
# where activation starts, and the rate where the excess vanishes.
@inline stage_cloud_relaxes(::ProportionalActivationSink, activation, vapor_excess, c̃) =
    (vapor_excess > 0) & ((c̃ > 0) | (activation.mass > 0))

# The vapor relaxation coefficient of the cloud droplets that the stage leaves where activation
# seeds them: its cloud `c̃` and number `ñ` with the seed mass and number of `activation` over
# `Δt` (the share `activation_share` of it that the shared decay leaves), and the prescribed
# number where the number is not prognostic. Where `seeded` is false (`stage_cloud_relaxes`),
# the coefficient of the rate state, `cloud_relaxation`. With a fixed timescale it is that coefficient everywhere.
@inline seeded_cloud_relaxation(::CondensationTimescaleRelaxation, p3, cloud_relaxation, args...) = cloud_relaxation

@inline function seeded_cloud_relaxation(::DiffusionalGrowthRelaxation, p3, cloud_relaxation, seeded, activation,
                                         activation_share, c̃, ñ, Δt, ρ, Dᵛ)
    qᶜˡ = max(0, c̃) + Δt * activation_share * activation.mass
    nᶜˡ = seeded_cloud_number(p3.aerosol, p3, max(0, ñ) + Δt * activation_share * activation.number, ρ)
    dsd = diagnose_cloud_size_distribution(p3, qᶜˡ, nᶜˡ, ρ)
    seeded_relaxation = cloud_vapor_relaxation_coefficient(p3, qᶜˡ, ρ, Dᵛ, dsd.μᶜˡ, dsd.λᶜˡ, dsd.nᶜˡ)
    return ifelse(seeded, max(cloud_relaxation, seeded_relaxation), cloud_relaxation)
end

@inline seeded_cloud_number(::Nothing, p3, n, ρ) = @withmath p3.arithmetic p3.cloud.number_concentration / ρ
@inline seeded_cloud_number(aerosol, p3, n, ρ) = n

#####
##### Implicit activation
#####

# Prescribed droplet number: the seed mass of the prescribed droplets, no more than the vapor
# excess can supply, relaxed toward over `sink_limiting_timescale` (the activation time scale
# of this path).
@inline function implicit_cloud_droplet_activation(::Nothing, p3, Δt, c̃, ñ, ℳ, qᵛ, qᵛ⁺ˡ, ξˡ, T, ρ)
    FT = typeof(ρ)
    parameters = p3.process_rates
    τ = parameters.sink_limiting_timescale
    seed_target = @withmath p3.arithmetic (p3.cloud.number_concentration / ρ) * activated_droplet_mass(parameters, FT)
    c̃ = max(0, c̃)
    target = @withmath p3.arithmetic min(seed_target, c̃ + max(0, (qᵛ - qᵛ⁺ˡ) / ξˡ))
    mass = @withmath p3.arithmetic max(0, AM.implicit_relaxation_rate(c̃, target, 1 / τ, Δt))
    S = @withmath p3.arithmetic (qᵛ - qᵛ⁺ˡ) / max(qᵛ⁺ˡ, parameters.floors.saturation_mass_fraction)
    supersaturated = S > parameters.activation_supersaturation_threshold
    return @withmath p3.arithmetic (; mass = ifelse(supersaturated, mass, zero(FT)), number = zero(FT), relaxation = 1 / τ)
end

@inline activation_pool(aerosol::AerosolActivation{<:Any, false}, nᵃ) = sum_aerosol_number(aerosol)
@inline activation_pool(aerosol::AerosolActivation{<:Any, false, <:Any, true}, nᵃ) = nᵃ
@inline activation_pool(aerosol::AerosolActivation{<:Any, true}, nᵃ) = nᵃ

# Aerosol activation: the droplet number relaxes toward the activated number over
# `activation_timescale`, capped by the aerosol available, with the seed mass of each droplet.
@inline function implicit_cloud_droplet_activation(aerosol::AerosolActivation, p3, Δt, c̃, ñ, ℳ,
                                                   qᵛ, qᵛ⁺ˡ, ξˡ, T, ρ)
    FT = typeof(ρ)
    S = @withmath p3.arithmetic (qᵛ - qᵛ⁺ˡ) / max(qᵛ⁺ˡ, aerosol.minimum_saturation_mass_fraction)
    seed_mass = 4 * FT(π) / 3 * aerosol.liquid_water_density * aerosol.activated_droplet_radius^3
    relaxation = @withmath p3.arithmetic 1 / aerosol.activation_timescale
    # A branch rather than `ifelse`: see `aerosol_activation_rate`.
    S > aerosol.activation_supersaturation_threshold ||
        return (; mass = zero(FT) * seed_mass, number = zero(FT), relaxation)
    ñ = max(0, ñ)
    target = min(local_activated_number(aerosol, ℳ.nᵃ, T, S, p3.arithmetic), ñ + max(0, activation_pool(aerosol, ℳ.nᵃ)))
    number = convert(FT, max(0, AM.implicit_relaxation_rate(ñ, target, relaxation, Δt)))
    return (; mass = number * seed_mass, number, relaxation)
end
