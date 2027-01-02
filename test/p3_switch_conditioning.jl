include(joinpath(@__DIR__, "setup.jl"))

using Test

using Breeze
using Breeze.AtmosphereModels: StageStart
using Breeze.Microphysics.PredictedParticleProperties: AerosolActivation, AerosolMode, P3MicrophysicalState,
                                                       PredictedParticlePropertiesMicrophysics,
                                                       compute_p3_process_rates
using Breeze.Thermodynamics: ThermodynamicConstants, MoistureMassFractions, LiquidIcePotentialTemperatureState,
                             PlanarLiquidSurface, saturation_specific_humidity, density, temperature,
                             with_temperature

const PPP = Breeze.Microphysics.PredictedParticleProperties

#####
##### Switches of the P3 tendency kernel that round-off can flip
#####
##### Each testset holds for the conditioned form and fails for the original one, whose jump is
##### asserted alongside, so that the test also records what the option changes.
#####

# The process rates of one cell over a stage of length `Δt` that starts from the state the rates
# see: air at temperature `T` and pressure `p` with the liquid supersaturation `S`, cloud `qᶜˡ`
# with the number `nᶜˡ`, and rain `qʳ` of 0.5 mm drops. With `stage_qᶜˡ` and `stage_nᶜˡ` the stage
# starts from another cloud than the rates see (as the later stages of a step do, and where
# transport changes the cloud over the stage).
function single_cell_rates(p3, constants; T, p = 9e4, S, qᶜˡ = 0, nᶜˡ = 0, qʳ = 0, Δt = 5,
                           stage_qᶜˡ = qᶜˡ, stage_nᶜˡ = nᶜˡ)
    FT = typeof(p3.minimum_mass_fraction)
    z = zero(FT)
    T, p, qᶜˡ, nᶜˡ, qʳ, Δt = FT(T), FT(p), FT(qᶜˡ), FT(nᶜˡ), FT(qʳ), FT(Δt)
    stage_qᶜˡ, stage_nᶜˡ = FT(stage_qᶜˡ), FT(stage_nᶜˡ)
    nʳ = qʳ / FT(π / 6 * 1000 * (5e-4)^3)
    thermodynamic_state(qᵛ) = with_temperature(
        LiquidIcePotentialTemperatureState(z, MoistureMassFractions(qᵛ, qᶜˡ + qʳ, z), FT(1e5), p), T, constants)
    qᵛ = FT(1e-2)
    for _ in 1:10
        ρ = density(thermodynamic_state(qᵛ), constants)
        qᵛ = FT((1 + S) * Float64(saturation_specific_humidity(T, ρ, constants, PlanarLiquidSurface())))
    end
    𝒰 = thermodynamic_state(qᵛ)
    ρ = density(𝒰, constants)
    ℳ = P3MicrophysicalState(qᶜˡ, nᶜˡ, qʳ, nʳ, z, z, z, z, z, z, z, z)
    properties = PPP.p3_process_properties(p3, ρ, ℳ)
    names = (:ρqᵛ, :ρqᶜˡ, :ρqʳ, :ρnʳ, :ρqⁱ, :ρnⁱ, :ρqᶠ, :ρbᶠ, :ρqʷⁱ, :ρnᶜˡ)
    one_cell(values) = NamedTuple{names}(map(v -> fill(v, 1, 1, 1), values))
    fields = one_cell((ρ * qᵛ, ρ * stage_qᶜˡ, ρ * qʳ, ρ * nʳ, z, z, z, z, z, ρ * stage_nᶜˡ))
    G = one_cell(ntuple(_ -> z, length(names)))
    stage = StageStart(fields, fields, false, Δt)
    T = temperature(𝒰, constants)
    rates = compute_p3_process_rates(p3, ρ, ℳ, 𝒰, constants, properties, T, z, z,
                                     nothing, PPP.GridLiquidRelaxationStage(1, 1, 1, G, stage))
    qᵛ⁺ˡ = saturation_specific_humidity(T, ρ, constants, PlanarLiquidSurface())
    # The psychrometric correction ξˡ: condensing `x / ξˡ` removes the vapor excess `x`
    ξˡ = PPP.liquid_psychrometric_correction(constants, PPP.vaporization_latent_heat(constants, T), qᵛ⁺ˡ, T)
    return (; rates, vapor_excess = qᵛ - qᵛ⁺ˡ, supersaturation = (qᵛ - qᵛ⁺ˡ) / qᵛ⁺ˡ, T, ξˡ)
end

@testset "Vapor decay of the implicit liquid relaxation [$FT]" for FT in (Float32, Float64)
    constants = ThermodynamicConstants(FT)
    aerosol = AerosolActivation(AerosolMode(FT))
    original = PredictedParticlePropertiesMicrophysics(FT; aerosol, activation_vapor_sink = PPP.UniformActivationSink())
    weighted = PredictedParticlePropertiesMicrophysics(FT; aerosol)
    @test original.conditioning.activation_vapor_sink isa PPP.UniformActivationSink
    # The default with activation is the weighted decay; with a prescribed droplet number, the original form
    @test weighted.conditioning.activation_vapor_sink isa PPP.ProportionalActivationSink
    @test PredictedParticlePropertiesMicrophysics(FT).conditioning.activation_vapor_sink isa PPP.UniformActivationSink

    @testset "A trace of cloud does not change the evaporation of rain" begin
        evaporation(p3, qᶜˡ) = single_cell_rates(p3, constants; T = 290, S = -0.3, qʳ = 1e-3, qᶜˡ,
                                                 nᶜˡ = 1e8).rates.rain_evaporation
        clear = evaporation(weighted, 0)
        @test clear > 0
        @test clear == evaporation(original, 0)
        # A subnormal cloud, cloud on either side of `tiny_mass_evaporation_threshold`, and more
        for qᶜˡ in (floatmin(FT) / 4, 1e-30, 1e-20, 0.99e-12, 1.01e-12, 1e-10)
            @test evaporation(weighted, qᶜˡ) ≈ clear rtol=1e-4
        end
        # The original form: any cloud below the threshold slows the rain by (1 + Δt εʳ) / (1 + Δt (εʳ + 1/τ))
        @test evaporation(original, 1e-30) < 0.95 * clear
        @test evaporation(original, floatmin(FT) / 4) < 0.95 * clear
    end

    @testset "The fixed condensation timescale does not depend on the droplets" begin
        τ = 100
        cloud = PPP.CloudDroplets(FT; condensation_timescale = τ)
        fixed = PredictedParticlePropertiesMicrophysics(FT; aerosol, cloud, cloud_relaxation = PPP.CondensationTimescaleRelaxation())
        @test fixed.conditioning.activation_vapor_sink isa PPP.ProportionalActivationSink
        # So many droplets that none activate, and that their diffusional growth is much faster than 1 / τ
        cell = single_cell_rates(fixed, constants; T = 285, S = 4e-3, qᶜˡ = 2e-4, nᶜˡ = 1e10, Δt = 5)
        @test cell.rates.ccn_activation_number == 0
        @test cell.rates.condensation ≈ cell.vapor_excess / τ / (1 + 5 * cell.ξˡ / τ) rtol=1e-2
    end

    @testset "Condensation is continuous where the droplet number crosses the activated number" begin
        S = 1e-3
        cell(p3, nᶜˡ) = single_cell_rates(p3, constants; T = 285, S, qᶜˡ = 1e-4, nᶜˡ)
        reference = cell(weighted, 1e8)
        activated = PPP.total_activated_number(aerosol, reference.T, reference.supersaturation)
        numbers = activated .* (1 .+ 1e-3 .* (-20:20))
        # Largest relative step of the condensation rate between neighbouring droplet numbers
        function largest_step(p3)
            condensation = [cell(p3, n).rates.condensation for n in numbers]
            activation = [cell(p3, n).rates.ccn_activation_number for n in numbers]
            @test activation[1] > 0 && activation[end] == 0  # the scan crosses the switch
            return maximum(abs.(diff(condensation)) ./ condensation[2:end])
        end
        @test largest_step(weighted) < 0.02
        @test largest_step(original) > 0.2
    end

    @testset "Bounds for any stage interval" begin
        for Δt in (1, 5, 300), nᶜˡ in (0, 1e7, 1e9), qʳ in (0, 1e-3)
            cell = single_cell_rates(weighted, constants; T = 285, S = 5e-3, qᶜˡ = 1e-5, nᶜˡ, qʳ, Δt)
            rates = cell.rates
            # Together the channels do not carry the vapor past saturation: condensing `c`
            # removes the vapor excess `ξˡ c`, with the warming of the air
            uptake = rates.condensation + rates.rain_condensation + rates.ccn_activation_mass
            @test 0 ≤ cell.ξˡ * Δt * uptake ≤ cell.vapor_excess * (1 + 8 * eps(FT))
            # Activation does not pass the activated number
            activated = PPP.total_activated_number(aerosol, cell.T, cell.supersaturation)
            @test 0 ≤ nᶜˡ + Δt * rates.ccn_activation_number ≤ max(nᶜˡ, activated) * (1 + 8 * eps(FT))
        end
    end

    @testset "The original form where every channel relaxes the whole excess" begin
        # Supersaturated cloud and rain with more droplets than activate: no channel is limited
        for S in (1e-3, 1e-2)
            a = single_cell_rates(original, constants; T = 285, S, qᶜˡ = 1e-4, nᶜˡ = 2e9, qʳ = 1e-3).rates
            b = single_cell_rates(weighted, constants; T = 285, S, qᶜˡ = 1e-4, nᶜˡ = 2e9, qʳ = 1e-3).rates
            @test a.ccn_activation_number == 0
            @test b.condensation ≈ a.condensation rtol=8eps(FT)
            @test b.rain_condensation ≈ a.rain_condensation rtol=8eps(FT)
        end
    end
end

# The droplet numbers on either side of the activation switch: the largest that still activates
# and the smallest that does not. `cell(n)` gives the rates of the cell with the number `n`.
function activation_switch(cell, activating, inactive)
    while nextfloat(activating) < inactive
        middle = (activating + inactive) / 2
        if cell(middle).rates.ccn_activation_number > 0
            activating = middle
        else
            inactive = middle
        end
    end
    return activating, inactive
end

# One stage of the linear model of the relaxation: the vapor excess `x` (over ξˡ) relaxes onto
# cloud with the constant coefficient `ε`, and the seed mass `y` of the droplets still to
# activate is added with the coefficient `ω`, ∂ₜy = -ω y and ∂ₜx = A - ε x - ω y. The rates are
# built from `liquid_relaxation_decay_factors` as `implicit_liquid_vapor_rates` builds them.
function linear_stage_rates(activation_vapor_sink, ε, ω, Δt, x, y)
    ωᵃ = ifelse(y > 0, ω, zero(ω))
    decay = PPP.liquid_relaxation_decay_factors(activation_vapor_sink, Δt, ε, zero(ε), ωᵃ, x, x, y, x)
    return (; condensation = ε * x / decay.cloud, activation = ωᵃ * y / decay.activation)
end

# The backward-Euler step of that system, which takes the uptake of activation out of the
# excess that the cloud relaxes: the form that `ProportionalActivationSink` approximates.
function linear_stage_rates(::Val{:backward_euler}, ε, ω, Δt, x, y)
    activation = ω * y / (1 + Δt * ω)
    return (; condensation = ε * max(0, x - Δt * activation) / (1 + Δt * ε), activation)
end

# The mean of ε x over the stage for the exact solution without forcing
function exact_mean_condensation(ε, ω, Δt, x, y)
    b = ω * y / (ω - ε)
    return ε * ((x - b) * -expm1(-ε * Δt) / (ε * Δt) + b * -expm1(-ω * Δt) / (ω * Δt))
end

@testset "Parcel checks of the vapor decay [$FT]" for FT in (Float32, Float64)
    constants = ThermodynamicConstants(FT)
    aerosol = AerosolActivation(AerosolMode(FT))
    original = PredictedParticlePropertiesMicrophysics(FT; aerosol, activation_vapor_sink = PPP.UniformActivationSink())
    weighted = PredictedParticlePropertiesMicrophysics(FT; aerosol)
    uniform_decay, weighted_decay = PPP.UniformActivationSink(), PPP.ProportionalActivationSink()
    ω = FT(1 / aerosol.activation_timescale)

    @testset "Steady excess under constant forcing, linear model" begin
        # ∂ₜx = A - ε x settles at A / ε. A droplet number one unit of round-off below the
        # activated number leaves a seed mass `y` of round-off to activate, which must not change that.
        for ε in FT.((0.4, 1.15)), Δt in FT.((0.5, 1.17, 5)), y in (eps(FT) * FT(1e-9), zero(FT))
            A = FT(1e-6)
            function steady_excess(activation_vapor_sink)
                x⁺ = A / ε
                for _ in 1:2000
                    x = x⁺ + A * Δt
                    rates = linear_stage_rates(activation_vapor_sink, ε, ω, Δt, x, y)
                    x⁺ = x - Δt * (rates.condensation + rates.activation)
                end
                return x⁺ / (A / ε)
            end
            @test steady_excess(weighted_decay) ≈ 1 rtol=1e-4
            @test steady_excess(Val(:backward_euler)) ≈ 1 rtol=1e-4
            # The original form settles at (1 + Δt ω) A / ε as soon as anything activates
            @test steady_excess(uniform_decay) ≈ ifelse(y > 0, 1 + Δt * ω, one(FT)) rtol=1e-4
        end
    end

    @testset "Stage-mean condensation, linear model" begin
        x = one(FT)
        for ε in FT.((0.4, 1.15)), Δt in FT.((0.5, 1.17, 5)), share in (0, 0.05, 0.3, 1)
            y = share == 0 ? floatmin(FT) : FT(share) * x
            condensation(form) = linear_stage_rates(form, ε, ω, Δt, x, y).condensation
            implicit = condensation(Val(:backward_euler))
            exact = exact_mean_condensation(Float64(ε), Float64(ω), Float64(Δt), 1.0, Float64(share))
            if share < 1
                # To first order in the share, the backward-Euler step, and nearer the exact mean
                # than the original form
                @test condensation(weighted_decay) ≈ implicit rtol=share*(1+Δt*ω)/4+8eps(FT)
                @test abs(condensation(weighted_decay) - exact) < abs(condensation(uniform_decay) - exact)
                @test abs(condensation(weighted_decay) / exact - 1) < 0.31
                @test condensation(uniform_decay) < 0.85 * implicit
            else
                # Activation relaxes the whole excess: the original form
                @test condensation(weighted_decay) ≈ condensation(uniform_decay) rtol=8eps(FT)
            end
        end
    end

    @testset "Steady excess where the droplet number is at the activated number" begin
        for Δt in (0.5, 1.17, 5)
            cell(p3, nᶜˡ) = single_cell_rates(p3, constants; T = 285, S = 1e-3, qᶜˡ = 1e-4, nᶜˡ, Δt)
            below, at = activation_switch(n -> cell(weighted, n), FT(1e7), FT(1e10))
            @test cell(original, below).rates.ccn_activation_number > 0
            @test cell(original, at).rates.ccn_activation_number == 0
            # With condensation κ x of the excess x, forcing A leaves the steady excess
            # A (1 - Δt κ) / κ, which is A / ε for κ = ε / (1 + Δt ε)
            function steady_excess(p3, nᶜˡ)
                c = cell(p3, nᶜˡ)
                κ = c.rates.condensation * c.ξˡ / c.vapor_excess
                return (1 - FT(Δt) * κ) / κ
            end
            reference = steady_excess(original, nextfloat(at))
            for nᶜˡ in (below, at, nextfloat(at))
                @test steady_excess(weighted, nᶜˡ) ≈ reference rtol=1e-3
            end
            @test steady_excess(original, at) ≈ reference rtol=1e-3
            @test steady_excess(original, below) ≈ (1 + FT(Δt) * ω) * reference rtol=1e-2
        end
    end

    @testset "Activation number of the original form" begin
        # Growing cloud relaxes the whole excess, so activation is slowed as in the original form
        for Δt in (1, 5), S in (1e-3, 5e-3), nᶜˡ in (0, 1e7, 5e7), qʳ in (0, 1e-3), qᶜˡ in (0, 1e-5, 1e-3)
            a = single_cell_rates(original, constants; T = 285, S, qᶜˡ, nᶜˡ, qʳ, Δt).rates
            b = single_cell_rates(weighted, constants; T = 285, S, qᶜˡ, nᶜˡ, qʳ, Δt).rates
            @test a.ccn_activation_number > 0
            @test b.ccn_activation_number ≈ a.ccn_activation_number rtol=64eps(FT)
            @test b.ccn_activation_mass ≈ a.ccn_activation_mass rtol=64eps(FT)
        end
    end

    @testset "Stage that starts from another cloud than the rates see" begin
        # The cloud channel takes the coefficient of the droplets the stage leaves where that is
        # larger than the coefficient of the rate state. The original form does so only where
        # activation seeds droplets, so the coefficient jumps where activation starts (by 7 to 42 %
        # here with the weighted decay alone).
        for (stage_mass, rate_number) in ((1.2e-4, 0.9), (2e-4, 0.5), (0.8e-4, 1.1)), Δt in (1.17, 5)
            cell(p3, n, rate_n) = single_cell_rates(p3, constants; T = 285, S = 1e-3, qᶜˡ = 1e-4, nᶜˡ = rate_n,
                                                    stage_qᶜˡ = stage_mass, stage_nᶜˡ = n, Δt)
            below, at = activation_switch(n -> cell(weighted, n, FT(1e8)), FT(1e7), FT(1e10))
            condensation(p3, n) = cell(p3, n, FT(rate_number) * at).rates.condensation
            @test condensation(weighted, below) ≈ condensation(weighted, at) rtol=1e-3
        end

        # No droplets and nothing to activate: the coefficient of the rate state
        for S in (5e-7, 1e-3), qʳ in (0, 1e-3)
            rates = single_cell_rates(weighted, constants; T = 285, S, qᶜˡ = 1e-5, nᶜˡ = 1e8, qʳ,
                                      stage_qᶜˡ = 0, stage_nᶜˡ = 0).rates
            @test all(isfinite, (rates.condensation, rates.rain_condensation, rates.ccn_activation_number))
            rates = single_cell_rates(weighted, constants; T = 285, S, qᶜˡ = 0, nᶜˡ = 0, qʳ,
                                      stage_qᶜˡ = 1e-5, stage_nᶜˡ = 0).rates
            @test all(isfinite, (rates.condensation, rates.rain_condensation, rates.ccn_activation_number))
        end
    end
end
