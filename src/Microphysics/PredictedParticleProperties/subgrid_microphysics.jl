#####
##### The subgrid distribution of the saturation excess in every P3 process
#####

"""
$(TYPEDEF)

The subgrid distribution of [`SubgridCondensation`](@ref) enters only the condensation and evaporation of cloud liquid.
"""
struct CloudCondensationOnly end

struct MixingEvaporationBalance end

"""
$(TYPEDEF)

The subgrid distribution of [`SubgridCondensation`](@ref) enters every P3 process that is nonlinear in the local
state: condensation, droplet activation, ice nucleation and vapor growth, autoconversion and accretion. The cloud
liquid is placed between the saturated and subsaturated parts of the distribution by the balance of mixing and
evaporation.

This option does not compile under `Reactant.@compile` yet.
"""
struct AllProcesses{P}
    liquid_placement :: P
end

AllProcesses(; liquid_placement=MixingEvaporationBalance()) = AllProcesses(liquid_placement)

# Droplets activate in the saturated part of the cell, and `ProportionalActivationSink` compares with the grid-mean excess
default_activation_vapor_sink(::SubgridCondensation{<:Any, <:AllProcesses}) = UniformActivationSink()

validate_subgrid_processes(processes::CloudCondensationOnly) = processes
validate_subgrid_processes(processes::AllProcesses) = processes
validate_subgrid_processes(processes) =
    throw(ArgumentError("The `processes` of `SubgridCondensation` must be `CloudCondensationOnly()` " *
                        "or `AllProcesses()`; got $(summary(processes))."))

#####
##### The distribution P3 forms for a cell
#####

@inline function shifted_mixture(statistics::NamedTuple{names}, s̄) where names
    return shifted_mixture(Val(:a ∈ names), statistics, s̄)
end

@inline shifted_mixture(::Val{false}, statistics, s̄) =
    ((one(s̄),), (s̄,), (convert(typeof(s̄), statistics.σ),))

@inline function shifted_mixture(::Val{true}, statistics, s̄)
    FT = typeof(s̄)
    a = map(x -> convert(FT, x), statistics.a)
    μ = map(x -> convert(FT, x), statistics.μ)
    σ = map(x -> convert(FT, x), statistics.σ)
    μ̄ = sum(map(*, a, μ))
    m = map(μᵢ -> s̄ + μᵢ - μ̄, μ)
    return a, m, σ
end

@inline mixing_rate(statistics::NamedTuple{names}, FT) where names = mixing_rate(Val(:ωᵐ ∈ names), statistics, FT)
@inline mixing_rate(::Val{true}, statistics, FT) = convert(FT, statistics.ωᵐ)
@inline mixing_rate(::Val{false}, statistics, FT) = zero(FT)

@inline subgrid_process_distribution(::GridMeanCondensation, args...) = nothing
@inline subgrid_process_distribution(condensation::SubgridCondensation, args...) =
    subgrid_process_distribution(condensation.processes, args...)
@inline subgrid_process_distribution(::CloudCondensationOnly, args...) = nothing

@inline function subgrid_process_distribution(processes::AllProcesses, statistics, qᵛ, qᵛ⁺ˡ, qᶜˡ, q, T, constants,
                                              p3, ρ, transport, cloud, qᵛ⁺ⁱ = qᵛ⁺ˡ, qⁱ = zero(qᵛ),
                                              relaxing_ice = qⁱ > 0)
    FT = typeof(qᵛ)
    q̄ᶜˡ = max(0, qᶜˡ)

    # The cloud liquid placed over the distribution of the excess over liquid
    ξˡ = p3_liquid_psychrometric_correction(qᵛ⁺ˡ, q, T, constants)
    s̄ = qᵛ - qᵛ⁺ˡ + ξˡ * q̄ᶜˡ
    a, m, σ = shifted_mixture(statistics, s̄)
    ωˡ = p3_cloud_phase_relaxation_rate(p3, ξˡ, qᶜˡ, ρ, transport, cloud)
    ωᵐ = mixing_rate(statistics, FT)
    distribution = placed_cloud_liquid(processes.liquid_placement, a, m, σ, s̄, ξˡ, q̄ᶜˡ, qᵛ⁺ˡ, ωˡ, ωᵐ)

    # The 4/3 moment does not depend on the cloud liquid: every placement of this distribution reads it
    saturated_density, saturated_liquid_square = saturated_part_moments(distribution)

    # Activation reads the part of the cell above its threshold twice, for the explicit and the implicit rates
    activating = activating_part(distribution, activation_relative_threshold(p3.aerosol, p3) * qᵛ⁺ˡ)

    # The excess over ice
    ξⁱˡ = p3_ice_liquid_psychrometric_correction(qᵛ⁺ⁱ, q, T, constants)
    s̄ⁱ = qᵛ - qᵛ⁺ⁱ + ξⁱˡ * q̄ᶜˡ
    mⁱ, βⁱ, σʳ = ice_excess_mixture(statistics, distribution, s̄ⁱ)
    distribution = merge(distribution, (; mⁱ, βⁱ, σʳ, ξⁱˡ))

    # That of the two parts, read by the placement of the ice and by its growth: without ice that relaxes the vapor
    # neither reaches a rate, and the error functions are skipped
    positive_ice_excess, negative_ice_excess = relaxing_ice ? ice_excess_part_sums(distribution) : (zero(FT), zero(FT))
    distribution = merge(distribution, (; positive_ice_excess, negative_ice_excess))

    γⁱ = ice_placement_contrast(statistics, distribution, max(0, qⁱ))
    ν = liquid_departure_scale(statistics, distribution, saturated_liquid_square)
    placement = processes.liquid_placement
    return merge(distribution, (; γⁱ, ν, ωᵐ, saturated_density, activating, placement))
end

# The placement of `distribution` with the cloud liquid `qᶜˡ` in place of its own: the same distribution of the total-water
# saturation excess s̄ (which phase changes of liquid leave unchanged) and the same mixing rate ωᵐ, with the phase relaxation
# rate ωˡ of the cell's droplet number `nᶜˡ` at `qᶜˡ`. The implicit liquid relaxation evaluates it at the cloud the stage ends
# with (`end_of_stage_cloud_equilibrium`).
# The `moments` of the excess (`saturation_excess_moments`) do not depend on the cloud, so a caller that evaluates many
# placements of one distribution passes them in.
@inline function placement_with_cloud_liquid(distribution, qᶜˡ, p3, ρ, transport, nᶜˡ,
                                             moments = saturation_excess_moments(distribution))
    (; a, m, σ, ξˡ, qᵛ⁺ˡ, ωᵐ) = distribution
    q̄ᶜˡ = max(0, qᶜˡ)
    cloud = diagnose_cloud_size_distribution(p3, q̄ᶜˡ, nᶜˡ, ρ)
    ωˡ = p3_cloud_phase_relaxation_rate(p3, ξˡ, q̄ᶜˡ, ρ, transport, cloud)
    return placed_cloud_liquid(distribution.placement, a, m, σ, distribution.mean_excess, ξˡ, q̄ᶜˡ, qᵛ⁺ˡ, ωˡ, ωᵐ, moments)
end

#####
##### The ice and the departure of the cloud liquid, from their covariance and variance
#####

@inline ice_placement_contrast(statistics::NamedTuple{names}, distribution, qⁱ) where names =
    ice_placement_contrast(Val(:ice_covariance ∈ names), statistics, distribution, qⁱ)
@inline ice_placement_contrast(::Val{false}, statistics, distribution, qⁱ) = zero(qⁱ)

@inline function ice_placement_contrast(::Val{true}, statistics, distribution, qⁱ)
    FT = typeof(qⁱ)
    (; f⁺, f⁻, positive_ice_excess, negative_ice_excess) = distribution
    contrast = f⁻ * positive_ice_excess - f⁺ * negative_ice_excess
    qⁱ′sⁱ′ = convert(FT, statistics.ice_covariance)
    γ = bounded_ratio(qⁱ′sⁱ′, ifelse(contrast > 0, qⁱ * contrast, zero(FT)), max(f⁺, f⁻))
    return ifelse(contrast > 0, γ, zero(FT))
end

# The ratio x / y, bounded smoothly by 1 / b: x / (y⁴ + (x b)⁴)^(1/4)
@inline function bounded_ratio(x, y, b)
    FT = typeof(x)
    u = abs(y)
    v = abs(x * b)
    scale = max(u, v)
    resolved = scale > 0
    scale = ifelse(resolved, scale, one(FT))
    û = u / scale
    v̂ = v / scale
    return ifelse(resolved, x / (scale * sqrt(sqrt(û^4 + v̂^4))), zero(FT))
end

# The functions mapped over the components and the quadrature nodes, here and in `subgrid_ice_growth`, do not capture
# a type `FT` of the enclosing function: the field of the closure is a `DataType`, so `zero(FT)` infers to `Any` where
# the compiler does not propagate its value. Inlined over the nodes, on Julia 1.11 that took 18 GiB and 5 minutes
# to infer the GPU kernel of the P3 tendencies.
@inline function ice_excess_part_sums(distribution)
    sums = map(distribution.a, distribution.m, distribution.σ, distribution.mⁱ, distribution.βⁱ) do aᵢ, mᵢ, σᵢ, mⁱᵢ, βⁱᵢ
        bᵢ = mⁱᵢ - βⁱᵢ * mᵢ
        P⁺, M⁺ = gaussian_interval_moments(mᵢ, σᵢ, zero(mᵢ), zero(mᵢ), false)
        P⁻, M⁻ = gaussian_lower_moments(mᵢ, σᵢ)
        (aᵢ * (bᵢ * P⁺ + βⁱᵢ * M⁺), aᵢ * (bᵢ * P⁻ + βⁱᵢ * M⁻))
    end
    return sum(map(first, sums)), sum(map(last, sums))
end

@inline ice_part_scales(distribution::NamedTuple{names}) where names = ice_part_scales(Val(:γⁱ ∈ names), distribution)
@inline ice_part_scales(::Val{false}, distribution) = (one(distribution.qᶜˡ), one(distribution.qᶜˡ))
@inline ice_part_scales(::Val{true}, (; γⁱ, f⁺, f⁻)) = (1 + γⁱ * f⁻, 1 - γⁱ * f⁺)

@inline liquid_departure_scale(statistics::NamedTuple{names}, distribution, saturated_liquid_square) where names =
    liquid_departure_scale(Val(:departure_variance ∈ names), statistics, distribution, saturated_liquid_square)
@inline liquid_departure_scale(::Val{false}, statistics, distribution, saturated_liquid_square) = zero(distribution.qᶜˡ)

@inline function liquid_departure_scale(::Val{true}, statistics, distribution, saturated_liquid_square)
    (; qᶜˡ, f⁻, subsaturated_liquid, degenerate) = distribution
    FT = typeof(qᶜˡ)
    # The mean square of the placed cloud liquid, and the variance of the departure from it
    liquid_square = ifelse(degenerate, qᶜˡ^2, saturated_liquid_square + f⁻ * subsaturated_liquid^2)
    departure_variance = convert(FT, statistics.departure_variance)
    return bounded_ratio(sqrt(max(0, departure_variance)), sqrt(max(0, liquid_square)),
                         convert(FT, last(gauss_hermite_nodes)))
end

const gauss_hermite_nodes = (0.5390798113513751, 1.6365190424351082, 2.8024858612875416, 4.144547186125894)
const gauss_hermite_weights = (0.37301225767907614, 0.11723990766175905, 0.009635220120788268, 0.00011261453837536777)

@inline departed_liquid_moment(distribution::NamedTuple{names}, β, threshold, γ = zero(β)) where names =
    departed_liquid_moment(Val(:ν ∈ names), distribution, β, threshold, γ)
@inline departed_liquid_moment(::Val{false}, distribution, β, threshold, γ) =
    placed_cloud_liquid_moment(distribution, β, threshold, γ)

# The rates of the placement select between forms of a cell with `ifelse` elsewhere, but the quadratures of a form
# the cell does not take are skipped with an early return: they are of the order of 10³ powers, exponentials and
# error functions per cell, and the cells of a column without cloud, rain or ice (most of them) take the cheap form.
# The result is the one the selection would return. These forms are those of a subgrid distribution, which the
# Reactant-traced forward of the tests does not use (without a distribution the rates are the grid-mean ones).
@inline function departed_liquid_moment(::Val{true}, distribution, β, threshold, γ)
    # The local cloud liquid is that of the placement times a factor f that varies around one, so its β moment is f^β
    # times that of the placement above the threshold / f. The moment of the saturated part is a quadrature, taken once
    # above the threshold itself. This assumes a `threshold` far below the cloud liquid that carries the moment, as the
    # defaults are (10⁻⁸ for autoconversion, the minimum mass mixing ratio 10⁻¹⁴ for accretion). In Float32 the
    # difference from a quadrature per factor is round-off for autoconversion up to a threshold of 3 × 10⁻⁶ and for
    # accretion up to 10⁻⁸. Above that it reaches tens of percent in single cells with little cloud above the threshold,
    # and stays below 10⁻⁶ (autoconversion) and 3 × 10⁻⁶ (accretion) of the sum over cells up to a threshold of 10⁻³.
    saturated, subsaturated = placed_cloud_liquid_moment_parts(distribution, β, threshold, γ)
    ν = distribution.ν
    ν > 0 || return scaled_moment(distribution, β, threshold, saturated, subsaturated, one(ν))

    terms = map(gauss_hermite_nodes, gauss_hermite_weights) do ζ, w
        FT = typeof(threshold)
        f⁺ = 1 + ν * convert(FT, ζ)
        f⁻ = 1 - ν * convert(FT, ζ)
        convert(FT, w) * (scaled_moment(distribution, β, threshold, saturated, subsaturated, f⁺) +
                          scaled_moment(distribution, β, threshold, saturated, subsaturated, f⁻))
    end
    return sum(terms)
end

@inline function scaled_moment(distribution, β, threshold, saturated, subsaturated, f)
    present = f > 0
    fₛ = ifelse(present, f, one(f))
    moment = saturated + ifelse(fₛ * distribution.subsaturated_liquid >= threshold, subsaturated, zero(subsaturated))
    return ifelse(present, fₛ^β * moment, zero(f))
end

@inline function p3_ice_liquid_psychrometric_correction(qᵛ⁺ⁱ, q, T, constants)
    ℒˡ = vaporization_latent_heat(constants, T)
    cᵖᵐ = mixture_heat_capacity(q, constants)
    ∂qᵛ⁺ⁱ∂T = qᵛ⁺ⁱ * ∂ln_pᵛ⁺_∂T(T, constants, PlanarIceSurface())
    return 1 + ℒˡ * ∂qᵛ⁺ⁱ∂T / cᵖᵐ
end

@inline ice_excess_mixture(statistics::NamedTuple{names}, distribution, s̄ⁱ) where names =
    ice_excess_mixture(Val(:μⁱ ∈ names), statistics, distribution, s̄ⁱ)

@inline function ice_excess_mixture(::Val{false}, statistics, distribution, s̄ⁱ)
    mⁱ = map(mᵢ -> s̄ⁱ + (mᵢ - distribution.mean_excess), distribution.m)
    return mⁱ, map(mᵢ -> one(mᵢ), distribution.m), map(mᵢ -> zero(mᵢ), distribution.m)
end

@inline excess_correlation(statistics::NamedTuple{names}, FT) where names =
    excess_correlation(Val(:𝕏ⁱ ∈ names), statistics, FT)
@inline excess_correlation(::Val{true}, statistics, FT) = map(x -> convert(FT, x), statistics.𝕏ⁱ)
@inline excess_correlation(::Val{false}, statistics, FT) = map(x -> one(FT), statistics.μⁱ)

@inline function ice_excess_mixture(::Val{true}, statistics, distribution, s̄ⁱ)
    FT = typeof(s̄ⁱ)
    μⁱ = map(x -> convert(FT, x), statistics.μⁱ)
    σⁱ = map(x -> convert(FT, x), statistics.σⁱ)
    𝕏ⁱ = excess_correlation(statistics, FT)

    (; a, σ) = distribution
    μ̄ⁱ = sum(map(*, a, μⁱ))
    mⁱ = map(μⁱᵢ -> s̄ⁱ + μⁱᵢ - μ̄ⁱ, μⁱ)
    βⁱ = map((𝕏ⁱᵢ, σⁱᵢ, σᵢ) -> safe_ratio(𝕏ⁱᵢ * σⁱᵢ, σᵢ, one(σᵢ)), 𝕏ⁱ, σⁱ, σ)
    σʳ = map((𝕏ⁱᵢ, σⁱᵢ, σᵢ) -> ifelse(σᵢ > 0, σⁱᵢ * sqrt(max(0, 1 - 𝕏ⁱᵢ * 𝕏ⁱᵢ)), σⁱᵢ), 𝕏ⁱ, σⁱ, σ)

    return mⁱ, βⁱ, σʳ
end

#####
##### Gaussian integrals over intervals of s
#####

@inline function gaussian_upper_tail(z)
    FT = typeof(z)
    zᶜ = clamp(z, -convert(FT, 40), convert(FT, 40))
    return erfc(zᶜ / sqrt(FT(2))) / 2
end

@inline function gaussian_density(z)
    FT = typeof(z)
    zᶜ = clamp(z, -convert(FT, 40), convert(FT, 40))
    return exp(-zᶜ^2 / 2) / sqrt(2 * FT(π))
end

@inline function gaussian_interval_moments(m, σ, l, u, bounded)
    FT = typeof(m)
    zˡ = standard_score(l, m, σ)
    zᵘ = standard_score(u, m, σ)
    tailᵘ = ifelse(bounded, gaussian_upper_tail(zᵘ), zero(FT))
    φᵘ = ifelse(bounded, gaussian_density(zᵘ), zero(FT))
    P = max(0, gaussian_upper_tail(zˡ) - tailᵘ)
    M = m * P + σ * (gaussian_density(zˡ) - φᵘ)
    nonempty = !bounded | (u > l)
    return ifelse(nonempty, P, zero(FT)), ifelse(nonempty, M, zero(FT))
end

@inline function mixture_interval_moments(a, m, σ, l, u, bounded)
    moments = map((mᵢ, σᵢ) -> gaussian_interval_moments(mᵢ, σᵢ, l, u, bounded), m, σ)
    P = sum(map((aᵢ, Mᵢ) -> aᵢ * Mᵢ[1], a, moments))
    M = sum(map((aᵢ, Mᵢ) -> aᵢ * Mᵢ[2], a, moments))
    return P, M
end

@inline mixture_interval_moments((; a, m, σ)::NamedTuple, l, u, bounded) = mixture_interval_moments(a, m, σ, l, u, bounded)

@inline function gaussian_lower_moments(m, σ)
    z = standard_score(m, zero(m), σ)
    P = gaussian_upper_tail(z)
    M = min(0, m * P - σ * gaussian_density(z))
    return P, M
end

@inline function mixture_lower_moments(a, m, σ)
    moments = map(gaussian_lower_moments, m, σ)
    P = sum(map((aᵢ, Mᵢ) -> aᵢ * Mᵢ[1], a, moments))
    M = sum(map((aᵢ, Mᵢ) -> aᵢ * Mᵢ[2], a, moments))
    return P, M
end

#####
##### Partial moments by Gauss-Legendre quadrature
#####

const gauss_legendre_nodes = (0.06405689286260585, 0.1911188674736165, 0.31504267969616384,
                              0.4337935076260454, 0.5454214713888397, 0.6480936519369753,
                              0.7401241915785544, 0.820001985973903, 0.8864155270044011,
                              0.9382745520027327, 0.9747285559713095, 0.9951872199970213)

const gauss_legendre_weights = (0.12793819534675185, 0.12583745634682753, 0.12167047292780374,
                                0.11550566805372615, 0.10744427011596513, 0.09761865210411456,
                                0.08619016153195298, 0.07334648141108072, 0.059298584915437,
                                0.04427743881741972, 0.028531388628933545, 0.012341229799987141)

@inline function gaussian_partial_moment(β, m, σ, l)
    FT = typeof(m)
    R = convert(FT, 8)
    zˡ = standard_score(l, m, σ)
    tail = gaussian_upper_tail(zˡ)
    tail > 0 || return zero(FT)   # nothing above l: the mean over it is skipped
    return tail * gaussian_window_power_mean(β, clamp(zˡ, -R, R), R, m, σ)
end

# The mean of `positive_power(s, β)` that `gaussian_window_mean` takes, with the power and the Gaussian weight of a node
# in one exponential: s^β exp(-z² / 2) = exp(β log(s) - z² / 2)
@inline function gaussian_window_power_mean(β, zˡ, zᵘ, m, σ)
    h = (zᵘ - zˡ) / 2
    c = (zᵘ + zˡ) / 2
    terms = map(gauss_legendre_nodes, gauss_legendre_weights) do x, w
        FT = typeof(m)
        n⁺, y⁺ = weight_and_weighted_power(c + h * convert(FT, x), β, m, σ)
        n⁻, y⁻ = weight_and_weighted_power(c - h * convert(FT, x), β, m, σ)
        (convert(FT, w) * (n⁺ + n⁻), convert(FT, w) * (y⁺ + y⁻))
    end
    return sum(map(last, terms)) / sum(map(first, terms))
end

@inline function weight_and_weighted_power(z, β, m, σ)
    s = m + σ * z
    positive = s > 0
    log_weight = -z^2 / 2
    weighted_power = exp(β * log(ifelse(positive, s, one(s))) + log_weight)
    return exp(log_weight), ifelse(positive, weighted_power, zero(s))
end

@inline function positive_power(s, β)
    positive = s > 0
    return ifelse(positive, ifelse(positive, s, one(s))^β, zero(s))
end

# The means over the distribution of the entries of the tuple `f(s, i)`, i the component, over the saturated part s > 0
@inline function positive_part_quadrature(f, distribution)
    (; a, m, σ, qᶜˡ) = distribution
    R = convert(typeof(qᶜˡ), 8)
    components = map(a, m, σ, ntuple(identity, length(a))) do aᵢ, mᵢ, σᵢ, i
        z⁰ = standard_score(zero(mᵢ), mᵢ, σᵢ)
        tail = gaussian_upper_tail(z⁰)
        # Nothing of a component with an empty tail is saturated: the mean over it is skipped
        tail > 0 || return map(zero, f(mᵢ, i))
        return map(x -> aᵢ * tail * x, gaussian_window_mean(s -> f(s, i), clamp(z⁰, -R, R), R, mᵢ, σᵢ))
    end
    return reduce((x, y) -> x .+ y, components)
end

@inline mixture_partial_moment(a, m, σ, β, l) =
    sum(map((aᵢ, mᵢ, σᵢ) -> aᵢ * gaussian_partial_moment(β, mᵢ, σᵢ, l), a, m, σ))

@inline safe_ratio(a, b, fallback) = ifelse(b > 0, a / ifelse(b > 0, b, one(b)), fallback)

#####
##### The placement of the cloud liquid
#####

# The saturated share `f⁺` and positive excess `s⁺`, and the subsaturated share `f⁻` and negative excess `s⁻`, of the
# mixture of saturation excess (`a`, `m`, `σ`)
@inline function saturation_excess_moments(a, m, σ)
    FT = typeof(first(m))
    f⁺, s⁺ = mixture_interval_moments(a, m, σ, zero(FT), zero(FT), false)
    f⁻, s⁻ = mixture_lower_moments(a, m, σ)
    return (; f⁺, s⁺, f⁻, s⁻)
end

@inline saturation_excess_moments((; a, m, σ)::NamedTuple) = saturation_excess_moments(a, m, σ)

@inline placed_cloud_liquid(placement, a, m, σ, s̄, ξˡ, q̄ᶜˡ, qᵛ⁺ˡ, ωˡ, ωᵐ) =
    placed_cloud_liquid(placement, a, m, σ, s̄, ξˡ, q̄ᶜˡ, qᵛ⁺ˡ, ωˡ, ωᵐ, saturation_excess_moments(a, m, σ))

@inline function placed_cloud_liquid(placement, a, m, σ, s̄, ξˡ, q̄ᶜˡ, qᵛ⁺ˡ, ωˡ, ωᵐ, moments)
    FT = typeof(s̄)
    (; f⁺, s⁺, f⁻, s⁻) = moments
    ψ = subsaturated_liquid_share(placement, f⁻, s⁺, s⁻, ξˡ, q̄ᶜˡ, ωˡ, ωᵐ)
    χ = 1 - f⁻ * ψ
    λ = safe_ratio(χ * ξˡ * q̄ᶜˡ, s⁺, zero(FT))
    degenerate = sum(σ) == 0
    return (; a, m, σ, ξˡ, qᶜˡ = q̄ᶜˡ, f⁺, f⁻, positive_excess = s⁺, negative_excess = s⁻, mean_excess = s̄,
              χ, λ, subsaturated_share = ψ, subsaturated_liquid = ψ * q̄ᶜˡ, qᵛ⁺ˡ, degenerate)
end

@inline function subsaturated_liquid_share(::MixingEvaporationBalance, f⁻, s⁺, s⁻, ξˡ, q̄ᶜˡ, ωˡ, ωᵐ)
    FT = typeof(f⁻)
    evaporation = ωˡ * (-s⁻)
    exchange = f⁻ * ωᵐ * q̄ᶜˡ
    ψᵇ = safe_ratio(exchange, evaporation + exchange, zero(FT))
    ψᵉ = max(0, 1 - safe_ratio(s⁺, ξˡ * q̄ᶜˡ, one(FT)))
    return ψᵉ + (1 - ψᵉ) * ψᵇ
end

@inline placed_condensation_correlation(::Nothing, Γ) = Γ
@inline placed_condensation_correlation(distribution, Γ) =
    placed_condensation_correlation(distribution, Γ, distribution.saturated_density)

# In one quadrature over the saturated part: the 4/3 moment of the saturation excess, over the scale f⁺^(2/3) s⁺^(1/3) of the
# saturated share `f⁺` and positive excess `s⁺`, which does not depend on the cloud liquid of the placement, and the second
# moment of the cloud liquid placed there, χ q̄ᶜˡ s / s⁺
@inline function saturated_part_moments(distribution)
    (; f⁺, χ, qᶜˡ, positive_excess, degenerate) = distribution
    FT = typeof(qᶜˡ)
    s⁺ = positive_excess

    # Where the scale vanishes the quadrature is skipped
    density_scale = positive_power(f⁺, convert(FT, 2//3)) * positive_power(s⁺, convert(FT, 1//3))
    (density_scale > 0) & !degenerate || return zero(FT), zero(FT)

    g = max(0, χ * qᶜˡ) / s⁺
    density, square = positive_part_quadrature(distribution) do s, i
        s₊ = max(0, s)
        (s₊ * cbrt(s₊), (g * s₊)^2)
    end

    return density / density_scale, square
end

# The condensation correlation of the placement, given the `saturated_density` of its distribution (`saturated_part_moments`)
@inline function placed_condensation_correlation(distribution, Γ, saturated_density)
    (; χ, λ, ξˡ, f⁻, qᶜˡ, mean_excess, negative_excess, degenerate) = distribution
    ψ = distribution.subsaturated_share
    saturated = χ * (1 - λ) * saturated_density
    subsaturated = ψ * (negative_excess - ξˡ * f⁻ * ψ * qᶜˡ)
    vapor_excess = mean_excess - ξˡ * qᶜˡ
    return ifelse(degenerate, Γ, saturated + subsaturated - vapor_excess)
end

@inline function placed_cloud_liquid_moment(distribution, β, threshold, γ = zero(β))
    saturated, subsaturated = placed_cloud_liquid_moment_parts(distribution, β, threshold, γ)
    return saturated + ifelse(distribution.subsaturated_liquid >= threshold, subsaturated, zero(subsaturated))
end

# The moment of the saturated part above the `threshold`, and that of the uniform subsaturated part without it
@inline function placed_cloud_liquid_moment_parts(distribution, β, threshold, γ)
    FT = typeof(threshold)
    (; a, m, σ, f⁺, f⁻, χ, degenerate, subsaturated_liquid) = distribution
    q̄ = distribution.qᶜˡ
    s⁺ = distribution.positive_excess
    ψ = distribution.subsaturated_share

    resolved = (q̄ > 0) & !degenerate
    resolved || return (ifelse(q̄ >= threshold, positive_power(q̄, β), zero(FT)), zero(FT))

    saturated_liquid = χ * q̄
    saturated_present = (saturated_liquid > 0) & (s⁺ > 0) & (f⁺ > 0)
    s⁺ₛ = ifelse(saturated_present, s⁺, one(FT))
    f⁺ₛ = ifelse(saturated_present, f⁺, one(FT))
    q̄ₛ = ifelse(q̄ > 0, q̄, one(FT))
    saturated_liquidₛ = ifelse(saturated_present, saturated_liquid, one(FT))

    # Without a saturated part its quadrature is skipped
    g = saturated_liquidₛ / s⁺ₛ
    gm = map(mᵢ -> g * mᵢ, m)
    gσ = map(σᵢ -> g * σᵢ, σ)
    liquid_moment = saturated_present ? mixture_partial_moment(a, gm, gσ, β, max(0, threshold)) : zero(FT)
    saturated = (saturated_liquidₛ / (f⁺ₛ * q̄ₛ))^γ * liquid_moment
    saturated = ifelse(saturated_present, saturated, zero(FT))

    subsaturated_present = (subsaturated_liquid > 0) & (f⁻ > 0)
    subsaturated_liquidₛ = ifelse(subsaturated_present, subsaturated_liquid, one(FT))
    ψₛ = ifelse(subsaturated_present, ψ, one(FT))
    subsaturated = f⁻ * ψₛ^γ * subsaturated_liquidₛ^β
    subsaturated = ifelse(subsaturated_present, subsaturated, zero(FT))

    return saturated, subsaturated
end

#####
##### The rates that read the placement
#####

@inline subgrid_autoconversion_rate(::Nothing, p3, qᶜˡ, Nᶜˡ, ρ, qʳ) =
    rain_autoconversion_rate(p3, qᶜˡ, Nᶜˡ, ρ, qʳ)
@inline subgrid_autoconversion_rate(distribution, p3, qᶜˡ, Nᶜˡ, ρ, qʳ) =
    subgrid_autoconversion_rate(p3.warm_rain_scheme, distribution, p3, qᶜˡ, Nᶜˡ, ρ, qʳ)

@inline function subgrid_autoconversion_rate(::KhairoutdinovKogan2000, distribution, p3, qᶜˡ, Nᶜˡ, ρ, qʳ)
    parameters = p3.process_rates
    ℂᵃᵘᵗᵒ₁ = parameters.autoconversion_coefficient
    ℂᵃᵘᵗᵒ₂ = parameters.autoconversion_exponent_cloud
    ℂᵃᵘᵗᵒ₃ = parameters.autoconversion_exponent_droplet
    ℂᵃᵘᵗᵒ₄ = parameters.autoconversion_threshold

    distribution.degenerate && return rain_autoconversion_rate(p3, qᶜˡ, Nᶜˡ, ρ, qʳ)

    scaled_cloud_number = Nᶜˡ / parameters.autoconversion_reference_concentration
    moment = departed_liquid_moment(distribution, ℂᵃᵘᵗᵒ₂, ℂᵃᵘᵗᵒ₄, ℂᵃᵘᵗᵒ₃)
    return ℂᵃᵘᵗᵒ₁ * moment * scaled_cloud_number^ℂᵃᵘᵗᵒ₃
end

@inline subgrid_accretion_rate(::Nothing, p3, qᶜˡ, qʳ, ρ) = rain_accretion_rate(p3, qᶜˡ, qʳ, ρ)
@inline subgrid_accretion_rate(distribution, p3, qᶜˡ, qʳ, ρ) =
    subgrid_accretion_rate(p3.warm_rain_scheme, distribution, p3, qᶜˡ, qʳ, ρ)

@inline function subgrid_accretion_rate(::KhairoutdinovKogan2000, distribution, p3, qᶜˡ, qʳ, ρ)
    FT = typeof(qᶜˡ)
    parameters = p3.process_rates
    ℂᵃᶜᶜʳ₁ = parameters.accretion_coefficient
    ℂᵃᶜᶜʳ₂ = parameters.accretion_exponent

    distribution.degenerate && return rain_accretion_rate(p3, qᶜˡ, qʳ, ρ)
    qʳ₊ = max(0, qʳ)
    qʳ₊ >= p3.minimum_mass_fraction || return zero(FT)   # no rain to accrete

    moment = departed_liquid_moment(distribution, ℂᵃᶜᶜʳ₂, p3.minimum_mass_fraction)
    return ℂᵃᶜᶜʳ₁ * moment * qʳ₊^ℂᵃᶜᶜʳ₂
end

# The probability that the vapor excess over liquid exceeds the threshold `c`, and the mean of the excess there
@inline function vapor_excess_exceedance(distribution, c)
    FT = typeof(c)
    shift = distribution.ξˡ * distribution.subsaturated_liquid
    r = 1 - distribution.λ

    # An empty interval, or one of the saturated part of a cell that has none, holds nothing
    P⁻, M⁻ = c + shift < 0 ? mixture_interval_moments(distribution, c + shift, zero(FT), true) : (zero(FT), zero(FT))

    r₊ = ifelse(r > 0, r, one(FT))
    r₋ = ifelse(r < 0, r, -one(FT))
    lower = ifelse(r > 0, max(c, zero(FT)) / r₊, zero(FT))
    upper = ifelse(r > 0, zero(FT), ifelse(c < 0, c / r₋, zero(FT)))
    bounded = (r < 0) | ((r == 0) & (c >= 0))
    P⁺, M⁺ = distribution.f⁺ > 0 ? mixture_interval_moments(distribution, lower, upper, bounded) : (zero(FT), zero(FT))

    return P⁻ + P⁺, M⁻ - shift * P⁻ + r * M⁺
end

@inline activation_relative_threshold(::Nothing, p3) = p3.process_rates.activation_supersaturation_threshold
@inline activation_relative_threshold(aerosol, p3) = aerosol.activation_supersaturation_threshold

@inline activation_vapor(::Nothing, qᵛ, qᵛ⁺ˡ, relative_threshold) = (; qᵛ, fraction = one(qᵛ))

# The fraction of the cell whose vapor excess over liquid exceeds the `threshold` of activation, and its mean excess
@inline function activating_part(distribution, threshold)
    FT = typeof(threshold)
    distribution.degenerate && return (; fraction = one(FT), excess = zero(FT))
    P, M = vapor_excess_exceedance(distribution, threshold)
    return (; fraction = P, excess = M / ifelse(P > 0, P, one(FT)))
end

@inline function activation_vapor(distribution, qᵛ, qᵛ⁺ˡ, relative_threshold)
    (; fraction, excess) = distribution.activating
    active = (fraction > 0) & !distribution.degenerate
    return (; qᵛ = ifelse(active, qᵛ⁺ˡ + excess, qᵛ), fraction)
end

@inline function nucleating_fraction(::Nothing, qᵛ, qᵛ⁺ˡ, qᵛ⁺ⁱ, ℂⁿᵘᶜˡ₂, minimum_saturation, arithmetic = IEEEArithmetic())
    FT = typeof(qᵛ)
    𝒮ⁱ = @withmath arithmetic (qᵛ - qᵛ⁺ⁱ) / max(qᵛ⁺ⁱ, minimum_saturation)
    return ifelse(𝒮ⁱ >= ℂⁿᵘᶜˡ₂, one(FT), zero(FT))
end

@inline nucleating_fraction(distribution::NamedTuple{names}, qᵛ, qᵛ⁺ˡ, qᵛ⁺ⁱ, ℂⁿᵘᶜˡ₂, minimum_saturation) where names =
    nucleating_fraction(Val(:mⁱ ∈ names), distribution, qᵛ, qᵛ⁺ˡ, qᵛ⁺ⁱ, ℂⁿᵘᶜˡ₂, minimum_saturation)

@inline function nucleating_fraction(::Val{false}, distribution, qᵛ, qᵛ⁺ˡ, qᵛ⁺ⁱ, ℂⁿᵘᶜˡ₂, minimum_saturation)
    threshold = ℂⁿᵘᶜˡ₂ * qᵛ⁺ⁱ - qᵛ⁺ˡ + qᵛ⁺ⁱ
    P, _ = vapor_excess_exceedance(distribution, threshold)
    return ifelse(distribution.degenerate, nucleating_fraction(nothing, qᵛ, qᵛ⁺ˡ, qᵛ⁺ⁱ, ℂⁿᵘᶜˡ₂, minimum_saturation), P)
end

@inline function nucleating_fraction(::Val{true}, distribution, qᵛ, qᵛ⁺ˡ, qᵛ⁺ⁱ, ℂⁿᵘᶜˡ₂, minimum_saturation)
    distribution.degenerate && return nucleating_fraction(nothing, qᵛ, qᵛ⁺ˡ, qᵛ⁺ⁱ, ℂⁿᵘᶜˡ₂, minimum_saturation)
    return ice_excess_exceedance(distribution, ℂⁿᵘᶜˡ₂ * qᵛ⁺ⁱ)
end

# The probability that the vapor excess over ice exceeds the threshold `c`. At a given saturation excess s of a component
# it is a Gaussian of spread σʳ about a mean linear in s, with one line in the subsaturated part and one in the saturated part
@inline function ice_excess_exceedance(distribution, c)
    R = convert(typeof(c), 8)
    (; a, m, σ, mⁱ, βⁱ, σʳ, λ, ξˡ, ξⁱˡ) = distribution
    qᶜˡ⁻ = distribution.subsaturated_liquid
    λⁱ = ξⁱˡ * λ / ξˡ

    probabilities = map(a, m, σ, mⁱ, βⁱ, σʳ) do aᵢ, mᵢ, σᵢ, mⁱᵢ, βⁱᵢ, σʳᵢ
        bᵢ = mⁱᵢ - βⁱᵢ * mᵢ
        σʳᵢ > 0 || return aᵢ * ice_excess_exceedance_without_residual(distribution, c, mᵢ, σᵢ, bᵢ, βⁱᵢ, qᶜˡ⁻, λⁱ)

        z⁰ = standard_score(zero(mᵢ), mᵢ, σᵢ)
        z⁰ᶜ = clamp(z⁰, -R, R)
        P⁻ = window_exceedance(-R, z⁰ᶜ, gaussian_upper_tail(-z⁰), mᵢ, σᵢ, bᵢ - ξⁱˡ * qᶜˡ⁻, βⁱᵢ, σʳᵢ, c)
        P⁺ = window_exceedance(z⁰ᶜ, R, gaussian_upper_tail(z⁰), mᵢ, σᵢ, bᵢ, βⁱᵢ - λⁱ, σʳᵢ, c)
        return aᵢ * (P⁻ + P⁺)
    end
    return sum(probabilities)
end

# The part of the exceedance from the window [zˡ, zᵘ] of standard scores, which holds the probability `P`: the mean over it
# of the probability that a Gaussian about b + β s of spread σʳ exceeds `c`. Its quadrature is skipped for an empty window
# (P < 10⁻¹⁵, beyond the 8 standard deviations that the quadratures cover), and where the probability vanishes at both ends,
# between which it is monotonic
@inline function window_exceedance(zˡ, zᵘ, P, m, σ, b, β, σʳ, c)
    exceedance(s) = gaussian_upper_tail(-standard_score(b + β * s, c, σʳ))
    zᵘ > zˡ || return zero(P)
    max(exceedance(m + σ * zˡ), exceedance(m + σ * zᵘ)) > 0 || return zero(P)
    return P * first(gaussian_window_mean(s -> (exceedance(s),), zˡ, zᵘ, m, σ))
end

@inline function gaussian_window_mean(f, zˡ, zᵘ, m, σ)
    h = (zᵘ - zˡ) / 2
    c = (zᵘ + zˡ) / 2
    terms = map(gauss_legendre_nodes, gauss_legendre_weights) do x, w
        FT = typeof(m)
        z⁺ = c + h * convert(FT, x)
        z⁻ = c - h * convert(FT, x)
        n⁺ = convert(FT, w) * exp(-z⁺^2 / 2)
        n⁻ = convert(FT, w) * exp(-z⁻^2 / 2)
        (n⁺ + n⁻, map((y⁺, y⁻) -> y⁺ * n⁺ + y⁻ * n⁻, f(m + σ * z⁺), f(m + σ * z⁻)))
    end
    weight = sum(map(first, terms))
    sums = reduce((x, y) -> x .+ y, map(last, terms))
    return map(x -> x / weight, sums)
end

@inline function ice_excess_exceedance_without_residual(distribution, c, mᵢ, σᵢ, bᵢ, βⁱᵢ, qᶜˡ⁻, λⁱ)
    FT = typeof(c)
    Aᵢ = c + distribution.ξⁱˡ * qᶜˡ⁻ - bᵢ
    βⁱₛ = ifelse(βⁱᵢ > 0, βⁱᵢ, one(FT))
    P_sloped, _ = gaussian_interval_moments(mᵢ, σᵢ, min(Aᵢ / βⁱₛ, zero(FT)), zero(FT), true)
    P_level, _ = gaussian_lower_moments(mᵢ, σᵢ)
    P⁻ = ifelse(βⁱᵢ > 0, P_sloped, ifelse(Aᵢ <= 0, P_level, zero(FT)))
    return P⁻ + positive_linear_exceedance(mᵢ, σᵢ, βⁱᵢ - λⁱ, c - bᵢ)
end

@inline function positive_linear_exceedance(m, σ, r, c)
    FT = typeof(m)
    r₊ = ifelse(r > 0, r, one(FT))
    r₋ = ifelse(r < 0, r, -one(FT))
    lower = ifelse(r > 0, max(c, zero(FT)) / r₊, zero(FT))
    upper = ifelse(r > 0, zero(FT), ifelse(c < 0, c / r₋, zero(FT)))
    bounded = (r < 0) | ((r == 0) & (c >= 0))
    return first(gaussian_interval_moments(m, σ, lower, upper, bounded))
end

# The moments of the subsaturated part that the exchange of its ice with the vapor reads: its fraction, and its vapor
# excess over liquid and over ice
@inline function subsaturated_ice_exchange(distribution)
    (; f⁻, ξˡ, ξⁱˡ, negative_excess, negative_ice_excess) = distribution
    qᶜˡ⁻ = distribution.subsaturated_liquid
    return (; P = f⁻, Pδ = negative_excess - ξˡ * f⁻ * qᶜˡ⁻, Pδⁱ = negative_ice_excess - ξⁱˡ * f⁻ * qᶜˡ⁻)
end
