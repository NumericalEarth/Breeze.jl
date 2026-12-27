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
# scale, with the seed mass of the activated droplets, as a third channel of the same relaxation:
# its share of the decaying excess is ωᵃ / (εˡ + εʳ + ωᵃ). Its target is capped by the aerosol
# available, so it asks for no more than the reservoir holds.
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
`Δtᶠ` is the part of `Δt` over which the state the rates are evaluated at has not yet felt the
external forcing: `Δt` where the stage starts from that state, and less where the state has
already advanced from the stage start.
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
@inline liquid_relaxation_stage(stage::LiquidRelaxationStage, aerosol, ρ) = stage
@inline liquid_relaxation_stage(::Nothing, aerosol, ρ) = nothing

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
@inline liquid_equilibrium_condensate(::Nothing, saturation_excess, ξˡ) = max(0, saturation_excess) / ξˡ
@inline liquid_equilibrium_condensate(Γ, saturation_excess, ξˡ) = max(0, saturation_excess + Γ) / ξˡ

#####
##### The equilibrium condensate at the cloud the stage ends with
#####

# Without a placement (grid mean, `CloudCondensationOnly`) the equilibrium condensate does not depend on the cloud.
@inline cloud_relaxation_target(::Nothing, Γ, saturation_excess, ξˡ, args...) =
    liquid_equilibrium_condensate(Γ, saturation_excess, ξˡ)

@inline cloud_relaxation_target(distribution, Γ, saturation_excess, ξˡ, q₀, w, p3, ρ, state, nᶜˡ) =
    end_of_stage_cloud_equilibrium(distribution, Γ, saturation_excess, ξˡ, q₀, w, p3, ρ, state, nᶜˡ).equilibrium

# The equilibrium condensate q★(q) = max(0, s̄ + Γ(q)) / ξˡ of the placement of `d` at the cloud liquid `q`.
# The `invariants` of `d` (`placement_invariants`) do not depend on `q`.
@inline function placed_equilibrium_condensate(d, q, Γ, saturation_excess, ξˡ, p3, ρ, transport, nᶜˡ,
                                               invariants = placement_invariants(d))
    placement = placement_with_cloud_liquid(d, q, p3, ρ, transport, nᶜˡ, invariants.moments)
    Γ★ = placed_condensation_correlation(placement, Γ, invariants.saturated_density)
    return liquid_equilibrium_condensate(Γ★, saturation_excess, ξˡ)
end

# The quadratures of the placement of `d` that do not depend on the cloud liquid: the saturation excess moments of
# its distribution and the density of its saturated excess. The distribution carries both.
@inline function placement_invariants(d)
    moments = (; d.f⁺, s⁺ = d.positive_excess, d.f⁻, s⁻ = d.negative_excess)
    return (; moments, d.saturated_density)
end

# Iterations of the bracketed solve for the cloud the stage ends with (`end_of_stage_cloud_equilibrium`)
const end_of_stage_cloud_iterations = 64

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The cloud liquid `q` that the stage ends with and the equilibrium condensate q★(q) that the cloud relaxes toward,
evaluated at that cloud: the solution of the backward-Euler step in the placement,

    q = q₀ + w q★(q),

where `q₀ = (1 - w) c̃ + Δt aᵐ` is the cloud the stage would end with toward no condensate, `w < 1` the share of
its excess that the stage closes, and q★(q) the equilibrium condensate (`liquid_equilibrium_condensate`) of
the placement of the subgrid distribution `d` at the cloud liquid `q` (`placement_with_cloud_liquid`). The
placement at the cloud the stage starts from instead would move the target with the cloud the stage leaves:
q★ falls steeply with the cloud, so each stage would jump to a target lagged by a stage.

q★ is non-negative, so `q₀` bounds the solution below, and where q★ does not increase with the cloud,
`q₀ + w q★(q₀)` bounds it above. The solve keeps that bracket. Each iteration takes the regula falsi point of
the bracket, with the Illinois correction (Dowell and Jarratt, 1971) that halves the residual of an end kept
twice in a row, or its midpoint where the previous iteration did not halve the bracket, geometric where the
bracket spans more than a factor of four: it converges superlinearly where q★ is smooth, at least halves the
bracket (or its logarithm) every second iteration where it is not, and never leaves the bracket. The cloud and
q★ it returns are interpolated linearly across the final bracket at the root of the residual, so that
`q = q₀ + w q★` holds to round-off whatever the iterations leave. Where q★ jumps (below P3's smallest cloud
mass, where the droplets' relaxation rate vanishes), the cloud the stage ends with sits on the jump and q★
lies between its sides.

The solve takes at most `iterations` and stops where the bracket cannot shrink any further. On a sweep of mixtures, vapor excesses, clouds and stage shares (3456 states),
`end_of_stage_cloud_iterations` brings every cloud above 2 × 10⁻¹² kg/kg to round-off, a residual
|q - q₀ - w q★(q)| of 4 eps of the cloud or a bracket of 2 eps of it (where q★ is steep), at Float64 and Float32;
85 % of them take 16 iterations or fewer (`test/p3_subgrid_microphysics.jl` checks a subset). Where q★ increases with the cloud
and the upper bound fails, the solve ends at that bound. With `w = 0`, or without condensate at `q₀`, the
bracket is a point. Also returned is the `bracket` the iterations leave.
"""
@inline function end_of_stage_cloud_equilibrium(d, Γ, saturation_excess, ξˡ, q₀, w, p3, ρ, transport, nᶜˡ,
                                                iterations = end_of_stage_cloud_iterations)
    # The bracket [lower, upper], q★ at its ends, the residuals r = q - q₀ - w q★(q) there, and the residuals
    # that choose the regula falsi point (`rˡ`, `rᵘ` with the Illinois correction)
    invariants = placement_invariants(d)
    lower = q₀
    # Where neither the distribution nor the stage start holds cloud, the placement at the stage start is that of `d`,
    # whose correlation is Γ
    cloud_free = (d.qᶜˡ == 0) & (q₀ <= 0)
    q★ˡ = cloud_free ? liquid_equilibrium_condensate(Γ, saturation_excess, ξˡ) :
        placed_equilibrium_condensate(d, lower, Γ, saturation_excess, ξˡ, p3, ρ, transport, nᶜˡ, invariants)
    upper = q₀ + w * q★ˡ
    q★ᵘ = upper == lower ? q★ˡ :
        placed_equilibrium_condensate(d, upper, Γ, saturation_excess, ξˡ, p3, ρ, transport, nᶜˡ, invariants)
    residualˡ = -w * q★ˡ
    residualᵘ = w * (q★ˡ - q★ᵘ)
    rˡ = residualˡ
    rᵘ = residualᵘ
    kept = 0
    halved = true
    for _ in 1:iterations
        # The bracket is a point or two neighboring numbers: no iterate changes it any more
        nextfloat(lower) < upper || break
        width = upper - lower
        bracketed = rᵘ > rˡ
        falsi = (lower * rᵘ - upper * rˡ) / ifelse(bracketed, rᵘ - rˡ, one(rᵘ))
        falsi = min(max(ifelse(bracketed, falsi, upper), lower), upper)
        # The midpoint is geometric where the bracket spans more than a factor of four, so that a root many orders
        # of magnitude below the bracket's width is reached in a few halvings of its logarithm
        positive_lower = max(lower, eps(upper) * upper)
        spread = (positive_lower > 0) & (upper > 4 * positive_lower)
        midpoint = ifelse(spread, sqrt(max(0, positive_lower * upper)), (lower + upper) / 2)
        q = ifelse(halved & !spread, falsi, midpoint)
        q★ = placed_equilibrium_condensate(d, q, Γ, saturation_excess, ξˡ, p3, ρ, transport, nᶜˡ, invariants)
        r = q - q₀ - w * q★
        below = r < 0
        # Illinois: the end that is kept a second time in a row has its residual halved
        rᵘ = ifelse(below & (kept == 1), rᵘ / 2, rᵘ)
        rˡ = ifelse(!below & (kept == -1), rˡ / 2, rˡ)
        # A root hit exactly closes the bracket on it
        lower = ifelse(below | (r == 0), q, lower)
        q★ˡ = ifelse(below | (r == 0), q★, q★ˡ)
        residualˡ = ifelse(below | (r == 0), r, residualˡ)
        rˡ = ifelse(below | (r == 0), r, rˡ)
        upper = ifelse(below, upper, q)
        q★ᵘ = ifelse(below, q★ᵘ, q★)
        residualᵘ = ifelse(below, residualᵘ, r)
        rᵘ = ifelse(below, rᵘ, r)
        kept = ifelse(below, 1, -1)
        halved = 2 * (upper - lower) <= width
    end
    # The root of the residual interpolated linearly across the bracket, and q★ interpolated alike: then
    # q = q₀ + w q★ holds to round-off. Where q★ is smooth, the interpolated q★ is q★(q) to within the bracket;
    # where q★ jumps inside the bracket (where the cloud reaches P3's smallest mass or none), the cloud the stage
    # ends with sits on the jump and the equilibrium condensate lies between its sides.
    bracketed = residualᵘ > residualˡ
    θ = min(max(-residualˡ / ifelse(bracketed, residualᵘ - residualˡ, one(residualᵘ)), zero(w)), one(w))
    θ = ifelse(bracketed, θ, one(w))
    cloud_liquid = lower + θ * (upper - lower)
    equilibrium = q★ˡ + θ * (q★ᵘ - q★ˡ)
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
    Aˡ = external_vapor_excess_forcing(qᵛ⁺ˡ, PlanarLiquidSurface(), T, state.P, temperature_tendency,
                                       pressure_tendency, constants)
    vapor_excess = qᵛ - qᵛ⁺ˡ + ξˡ * stage.Δqᵛ + stage.Δtᶠ * Aˡ
    # Tiny cloud in subsaturated air evaporates no slower than over `sink_limiting_timescale`
    subsaturated = vapor_excess / max(qᵛ⁺ˡ, FT(parameters.floors.divisor)) <
                   -parameters.subsaturation_evaporation_threshold
    tiny_cloud = subsaturated & (ℳ.qᶜˡ < parameters.tiny_mass_evaporation_threshold) & (ℳ.qᶜˡ > 0)
    cloud_relaxation = ifelse(tiny_cloud, max(cloud_relaxation, 1 / τ), cloud_relaxation)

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
    rain_excess = vapor_excess / ξˡ
    saturation_excess = vapor_excess + ξˡ * max(0, c̃)
    # Activation relaxes toward its own target (`implicit_cloud_droplet_activation`) at its own
    # rate ωᵃ, drawing on the same vapor excess as cloud growth and rain: activation, cloud and
    # rain are channels of one backward-Euler relaxation of the vapor, which decays over the
    # stage as x⁺ = x / (1 + Δt (εᶜˡ + εʳ + ωᵃ)). Each channel takes ωᵢ xᵢ / (1 + Δt Σω) of its own
    # excess, so that together they do not carry the vapor past saturation for any stage interval.
    # Activation alone over the stage is ωᵃ xᵃ / (1 + Δt ωᵃ); the shared decay replaces its
    # denominator. A channel that does not act (no supersaturation, or no seed to add) does not
    # slow the others.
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
    activation_share = activating.fraction * (1 + Δt * ωᵃ) /
                       (1 + Δt * (cloud_relaxation + rain_relaxation + activating.fraction * ωᵃ))
    cloud_relaxation = seeded_cloud_relaxation(p3, cloud_relaxation, activation, activation_share,
                                               c̃, stage.nᶜˡ, Δt, ρ, state.Dᵛ)
    shared_decay = 1 + Δt * (cloud_relaxation + rain_relaxation + activating.fraction * ωᵃ)
    activation_share = activating.fraction * (1 + Δt * ωᵃ) / shared_decay
    activation = (; mass = activation.mass * activation_share, number = activation.number * activation_share)

    # The cloud the stage ends with is q⁺ = c̃ + w (q★ - c̃) + Δt aᵐ, where w = Δt εᶜˡ / (1 + Δt Σω) is the share
    # of its excess that the shared decay closes over the stage, aᵐ the seed mass of activation and q★ the
    # equilibrium condensate. Where the placement of the subgrid distribution sets q★, it depends on the cloud
    # liquid; it is evaluated at q⁺, the cloud the stage ends with (`end_of_stage_cloud_equilibrium`).
    w = Δt * cloud_relaxation / shared_decay
    q₀ = c̃ - w * c̃ + Δt * activation.mass
    target = cloud_relaxation_target(distribution, Γ, saturation_excess, ξˡ, q₀, w, p3, ρ, state, ℳ.nᶜˡ)
    cloud_excess = target - c̃
    cloud_rate = cloud_relaxation * cloud_excess / shared_decay
    rain_rate = rain_relaxation * rain_excess / shared_decay

    # Tiny rain in subsaturated air: the backstop of the explicit rates (no target)
    tiny_rain = subsaturated & (ℳ.qʳ < parameters.tiny_mass_evaporation_threshold)
    rain_cond = ifelse(tiny_rain, zero(FT), max(0, rain_rate))
    rain_evap = ifelse(tiny_rain, max(0, ℳ.qʳ) / τ, max(0, -rain_rate))

    # Diffusional growth and the seed mass of activation draw on one vapor: the vapor the stage
    # starts with plus what every other tendency adds or removes over the stage, `Δt Gᵛ`. Where
    # they ask for more of it together, they are scaled together, so that the vapor stays
    # non-negative. It is the only limit: the shared relaxation above already keeps them from
    # passing saturation, and growth and activation may still remove vapor where the grid mean is
    # subsaturated (growth on the subgrid correlation Γ, the refill of a negative cloud
    # remainder, the seed of activation). The seed mass and the number take the same fraction,
    # which keeps the size of the activated droplets.
    available_vapor = max(0, qᵛ + stage.Δqᵛ + Δt * stage.Gᵛ)
    growth = max(0, cloud_rate) + rain_cond
    shared_fraction = sink_limiting_factor(growth + activation.mass, available_vapor, Δt)
    cloud_rate = ifelse(cloud_rate > 0, shared_fraction * cloud_rate, cloud_rate)
    rain_cond = shared_fraction * rain_cond

    a = stage.active
    return (; cond = ifelse(a, cloud_rate, liquid_rates.cond),
            ccn_activation_mass = ifelse(a, shared_fraction * activation.mass, liquid_rates.ccn_activation_mass),
            ccn_activation_number = ifelse(a, shared_fraction * activation.number, liquid_rates.ccn_activation_number),
            rain_cond = ifelse(a, rain_cond, liquid_rates.rain_cond),
            rain_evap = ifelse(a, rain_evap, liquid_rates.rain_evap),
            coat_cond = liquid_rates.coat_cond,
            coat_evap = liquid_rates.coat_evap)
end

# The vapor relaxation coefficient of the cloud droplets that the stage leaves where activation
# seeds them: its cloud `c̃` and number `ñ` with the seed mass and number of `activation` over
# `Δt` (the share `activation_share` of it that the shared decay leaves), and the prescribed
# number where the number is not prognostic. Where activation seeds nothing, the coefficient of
# the rate state, `cloud_relaxation`.
@inline function seeded_cloud_relaxation(p3, cloud_relaxation, activation, activation_share, c̃, ñ, Δt, ρ, Dᵛ)
    seeded = activation.mass > 0
    qᶜˡ = max(0, c̃) + Δt * activation_share * activation.mass
    nᶜˡ = seeded_cloud_number(p3.aerosol, p3, max(0, ñ) + Δt * activation_share * activation.number, ρ)
    dsd = diagnose_cloud_dsd(p3, qᶜˡ, nᶜˡ, ρ)
    seeded_relaxation = cloud_vapor_relaxation_coefficient(p3, qᶜˡ, ρ, Dᵛ, dsd.μᶜˡ, dsd.λᶜˡ, dsd.nᶜˡ)
    return ifelse(seeded, max(cloud_relaxation, seeded_relaxation), cloud_relaxation)
end

@inline seeded_cloud_number(::Nothing, p3, n, ρ) = p3.cloud.number_concentration / ρ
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
    seed_target = p3.cloud.number_concentration / ρ * activated_droplet_mass(parameters, FT)
    c̃ = max(0, c̃)
    target = min(seed_target, c̃ + max(0, (qᵛ - qᵛ⁺ˡ) / ξˡ))
    mass = max(0, AM.implicit_relaxation_rate(c̃, target, 1 / τ, Δt))
    S = (qᵛ - qᵛ⁺ˡ) / max(qᵛ⁺ˡ, parameters.floors.saturation_mass_fraction)
    supersaturated = S > parameters.activation_supersaturation_threshold
    return (; mass = ifelse(supersaturated, mass, zero(FT)), number = zero(FT), relaxation = 1 / τ)
end

@inline activation_pool(aerosol::AerosolActivation{<:Any, false}, nᵃ) = sum_aerosol_number(aerosol)
@inline activation_pool(aerosol::AerosolActivation{<:Any, true}, nᵃ) = nᵃ

# Aerosol activation: the droplet number relaxes toward the activated number over
# `activation_timescale`, capped by the aerosol available, with the seed mass of each droplet.
@inline function implicit_cloud_droplet_activation(aerosol::AerosolActivation, p3, Δt, c̃, ñ, ℳ,
                                                   qᵛ, qᵛ⁺ˡ, ξˡ, T, ρ)
    FT = typeof(ρ)
    S = (qᵛ - qᵛ⁺ˡ) / max(qᵛ⁺ˡ, aerosol.minimum_saturation_mass_fraction)
    ñ = max(0, ñ)
    target = min(total_activated_number(aerosol, T, S), ñ + max(0, activation_pool(aerosol, ℳ.nᵃ)))
    number = max(0, AM.implicit_relaxation_rate(ñ, target, 1 / aerosol.activation_timescale, Δt))
    seed_mass = 4 * FT(π) / 3 * aerosol.liquid_water_density * aerosol.activated_droplet_radius^3
    supersaturated = S > aerosol.activation_supersaturation_threshold
    number = ifelse(supersaturated, number, zero(FT))
    return (; mass = number * seed_mass, number, relaxation = 1 / aerosol.activation_timescale)
end
