include(joinpath(@__DIR__, "setup.jl"))

using Test

using Breeze
using Breeze.AtmosphereModels: StageStart, accumulated_tendency, patankar_fraction, patankar_sink_fraction,
                                sequential_sink_fractions, stage_interval_is_known, stage_remainder, stage_start_value
using Breeze.Thermodynamics: ThermodynamicConstants, MoistureMassFractions,
                             LiquidIcePotentialTemperatureState, LiquidIceDensityState,
                             PlanarLiquidSurface, PlanarIceSurface,
                             saturation_specific_humidity, density, temperature, with_temperature,
                             air_pressure
using Breeze.Microphysics.PredictedParticleProperties: PredictedParticlePropertiesMicrophysics,
                                                       P3MicrophysicalState,
                                                       compute_p3_process_rates

const PPP = Breeze.Microphysics.PredictedParticleProperties

#####
##### The P3 process tendencies leave every prognostic non-negative over the coming stage
#####
##### The tendency kernel is exercised on one cell at a time: random process rates, evaluated at
##### one state, are applied to a *different* stage-start state, alongside random other
##### tendencies, over stages shorter and far longer than `sink_limiting_timescale`. This is
##### what a multi-stage time stepper does, and what the rates alone cannot survive.
#####

# A small deterministic uniform generator, so a failing state can be reproduced
# without adding a test dependency.
mutable struct LinearCongruentialGenerator
    state :: UInt64
end

function uniform!(generator::LinearCongruentialGenerator)
    generator.state = generator.state * 6364136223846793005 + 1442695040888963407
    return (generator.state >> 11) / 2^53
end

const p3_density_names = (:ρqᵛ, :ρqᶜˡ, :ρqʳ, :ρnʳ, :ρqⁱ, :ρnⁱ, :ρqᶠ, :ρbᶠ, :ρqʷⁱ)

# A random P3 state: specific quantities in the order of `p3_density_names`,
# with its thermodynamic state and density.
function random_p3_state(rng, p3, constants, FT)
    T = FT(200 + 100 * uniform!(rng))
    p = FT(200e2 + 800e2 * uniform!(rng))
    saturation_ratio = FT(0.4 + 0.7 * uniform!(rng))
    present(probability) = uniform!(rng) < probability

    qᶜˡ = present(0.5) ? FT(10.0^(-8 + 5 * uniform!(rng))) : zero(FT)
    qʳ = present(0.6) ? FT(10.0^(-9 + 6 * uniform!(rng))) : zero(FT)
    nʳ = qʳ > 0 ? FT(10.0^(5 * uniform!(rng))) : (present(0.3) ? FT(10.0^(4 * uniform!(rng))) : zero(FT))
    qⁱ = present(0.6) ? FT(10.0^(-9 + 6 * uniform!(rng))) : zero(FT)
    nⁱ = qⁱ > 0 ? FT(10.0^(1 + 6 * uniform!(rng))) : (present(0.3) ? FT(10.0^(5 * uniform!(rng))) : zero(FT))
    qʷⁱ = (qⁱ > 0) & present(0.5) ? qⁱ * FT(uniform!(rng)) : zero(FT)
    qᶠ = (qⁱ > 0) & present(0.5) ? qⁱ * FT(uniform!(rng)) : zero(FT)
    bᶠ = qᶠ / FT(100 + 800 * uniform!(rng))

    # Iterate the vapor fraction to the target saturation ratio: density depends on moisture.
    thermodynamic_state(qᵛ) = with_temperature(
        LiquidIcePotentialTemperatureState(zero(FT), MoistureMassFractions(qᵛ, qᶜˡ + qʳ + qʷⁱ, qⁱ),
                                           FT(1e5), p), T, constants)
    qᵛ = FT(1e-6)
    for _ in 1:10
        ρ = density(thermodynamic_state(qᵛ), constants)
        qᵛ = saturation_ratio * saturation_specific_humidity(T, ρ, constants, PlanarLiquidSurface())
    end

    𝒰 = thermodynamic_state(qᵛ)
    ρ = density(𝒰, constants)
    z = zero(FT)
    ℳ = P3MicrophysicalState(qᶜˡ, FT(p3.cloud.number_concentration), qʳ, nʳ, qⁱ, nⁱ, qᶠ, bᶠ, qʷⁱ, z, z, z)
    specific = (qᵛ, qᶜˡ, qʳ, nʳ, qⁱ, nⁱ, qᶠ, bᶠ, qʷⁱ)

    return ρ, 𝒰, ℳ, specific
end

one_cell_fields(values) = NamedTuple{p3_density_names}(map(v -> fill(v, 1, 1, 1), values))

@testset "P3 process tendencies keep every prognostic non-negative [$FT]" for FT in (Float32, Float64)
    p3 = PredictedParticlePropertiesMicrophysics(FT; negative_moisture_correction = nothing)
    constants = ThermodynamicConstants(FT)
    rng = LinearCongruentialGenerator(1234)
    roundoff = 100 * eps(FT)

    @testset "Δt = $Δt s" for Δt in (5, 11.25, 45, 200)
        Δt = FT(Δt)
        negative = zeros(Int, length(p3_density_names))
        rime_above_ice = 0
        water_imbalance = zero(FT)

        for _ in 1:2000
            ρ, 𝒰, ℳ, specific = random_p3_state(rng, p3, constants, FT)
            properties = PPP.p3_process_properties(p3, ρ, ℳ)

            # The stage starts from a state unrelated to the one the rates saw (empty for
            # a third of the species), and every other tendency removes part of it or adds to it.
            c⁰ = map(q -> uniform!(rng) < 0.3 ? zero(FT) : ρ * q * FT(2 * uniform!(rng)), specific)
            Gᵒ = map((c, q) -> (-FT(uniform!(rng)) * c + (uniform!(rng) < 0.5 ? FT(uniform!(rng)) * ρ * q : zero(FT))) / Δt,
                     c⁰, specific)
            c̃ = c⁰ .+ Δt .* Gᵒ

            fields = one_cell_fields(c⁰)
            G = one_cell_fields(Gᵒ)
            stage = StageStart(fields, fields, false, Δt)

            # As in the tendency kernel, the liquid vapor exchange is relaxed implicitly over the stage.
            rates = compute_p3_process_rates(p3, ρ, ℳ, 𝒰, constants, properties,
                                             temperature(𝒰, constants), zero(FT), zero(FT),
                                             nothing, PPP.GridLiquidRelaxationStage(1, 1, 1, G, stage))

            φ = PPP.p3_sink_fractions(1, 1, 1, G, stage, p3, ρ, ℳ, properties, rates)
            limited_rates = PPP.patankar_limited_rates(rates, φ)
            result = PPP.p3_tendencies(p3, ρ, ℳ, properties, limited_rates)
            relaxations = PPP.p3_number_relaxations(1, 1, 1, G, stage, p3, ρ, ℳ, properties, limited_rates, result)
            rime = PPP.p3_rime_limits(1, 1, 1, G, stage, result)

            Gᵖ = (result.tendency_ρqᵛ, result.tendency_ρqᶜˡ, result.tendency_ρqʳ,
                  result.tendency_ρnʳ + relaxations.rain, result.tendency_ρqⁱ,
                  result.tendency_ρnⁱ + relaxations.ice, result.tendency_ρqᶠ + rime.mass,
                  result.tendency_ρbᶠ + rime.volume, result.tendency_ρqʷⁱ)

            c⁺ = c̃ .+ Δt .* Gᵖ
            tolerance = roundoff .* (abs.(c̃) .+ ρ .* abs.(specific) .+ Δt .* abs.(Gᵖ))
            negative .+= c⁺ .< .-tolerance
            rime_above_ice += c⁺[7] > c⁺[5] + tolerance[7] + tolerance[5]

            # Vapor, cloud, rain, ice and the liquid on ice exchange mass among themselves only.
            water_tendencies = (Gᵖ[1], Gᵖ[2], Gᵖ[3], Gᵖ[5], Gᵖ[9])
            scale = sum(abs, water_tendencies)
            water_imbalance = max(water_imbalance, abs(sum(water_tendencies)) / max(scale, floatmin(FT)))
        end

        @test all(negative .== 0)
        @test rime_above_ice == 0
        @test water_imbalance < roundoff
    end
end

@testset "Patankar sink fraction [$FT]" for FT in (Float32, Float64)
    fields = (; c = fill(FT(2), 1, 1, 1))
    G = fill(FT(-0.1), 1, 1, 1)
    Δt = FT(10)
    stage = StageStart(fields, fields, false, Δt)

    # c̃ = 2 - 10 × 0.1 = 1; a loss of 0.3 over 10 s asks for three times that, which is 5/2
    # more than the half of c̃ that is not weighted: φ = 1 / (1 + 5/2) = 2/7.
    @test stage_interval_is_known(stage)
    @test stage_remainder(1, 1, 1, G, stage, Val(:c)) ≈ 1
    @test patankar_fraction(FT(1), Δt, FT(0.3)) ≈ FT(2 / 7)
    @test patankar_fraction(FT(-1), Δt, FT(0.3)) == 0
    @test patankar_fraction(FT(1), Δt, FT(-0.3)) == 1
    φ = patankar_sink_fraction(1, 1, 1, G, stage, Val(:c), FT(0.3))
    @test φ ≈ FT(2 / 7)
    @test 1 - Δt * φ * FT(0.3) ≈ FT(1 / 7)   # c⁺ = (1 - β) c̃² / ((1 - β) c̃ + Δt L), β = 1/2

    # No loss, no limit; nothing left, no sink.
    @test patankar_sink_fraction(1, 1, 1, G, stage, Val(:c), zero(FT)) == 1
    @test patankar_sink_fraction(1, 1, 1, fill(FT(-1), 1, 1, 1), stage, Val(:c), FT(0.3)) == 0

    # The stage interval is not known before the first time step.
    unknown = StageStart(fields, fields, false, FT(Inf))
    @test !stage_interval_is_known(unknown)
    @test patankar_sink_fraction(1, 1, 1, G, unknown, Val(:c), FT(0.3)) == 1

    # A stage that starts from the step-start state budgets against that state.
    initial = (; c = fill(FT(4), 1, 1, 1))
    from_initial = StageStart(initial, fields, true, Δt)
    @test stage_remainder(1, 1, 1, G, from_initial, Val(:c)) ≈ 3
    @test patankar_sink_fraction(1, 1, 1, G, from_initial, Val(:c), FT(0.3)) ≈ FT(2 / 3)

    # A time stepper with no stage that starts from the step-start state holds no such fields.
    current_only = StageStart(nothing, fields, false, Δt)
    @test stage_remainder(1, 1, 1, G, current_only, Val(:c)) == stage_remainder(1, 1, 1, G, stage, Val(:c))

    # A tendency that the stage applies but that is held apart from `G` (post-loop advection)
    # counts against the budget like `G`: c̃ = 2 - 10 × (0.1 + 0.05) = 0.5.
    separate = (; c = fill(FT(-0.05), 1, 1, 1))
    with_separate = StageStart(fields, fields, false, Δt, separate)
    @test accumulated_tendency(1, 1, 1, G, stage, Val(:c)) == FT(-0.1)
    @test accumulated_tendency(1, 1, 1, G, with_separate, Val(:c)) ≈ FT(-0.15)
    @test stage_remainder(1, 1, 1, G, with_separate, Val(:c)) ≈ FT(0.5)
    φ = patankar_sink_fraction(1, 1, 1, G, with_separate, Val(:c), FT(0.3))
    @test φ ≈ FT(2 / 13)
    @test FT(0.5) - Δt * φ * FT(0.3) > 0
    κ, φ = sequential_sink_fractions(1, 1, 1, G, with_separate, Val(:c), FT(0.1), FT(0.1))
    @test κ ≈ FT(1 / 2)
    @test φ == 0
end

@testset "Blended Patankar fraction [$FT]" for FT in (Float32, Float64)
    β = Breeze.AtmosphereModels.unweighted_sink_share
    @test 0 < β < 1
    rng = LinearCongruentialGenerator(UInt64(20261127))
    weighted = 0

    for _ in 1:10_000
        c̃ = FT(10^(-8 + 8 * uniform!(rng)))           # what is left of the species
        Δt = FT(10^(-1 + 4 * uniform!(rng)))           # the stage interval
        L = c̃ / Δt * FT(10^(-3 + 5 * uniform!(rng)))  # asks for 1e-3 to 1e2 times what is left
        φ = @inferred patankar_fraction(c̃, Δt, L)
        @test φ isa FT

        if Δt * L ≤ β * c̃
            # A sink that asks for no more than the share β is not weighted at all,
            # and leaves at least the rest.
            @test φ == 1
            @test c̃ - φ * Δt * L ≥ (1 - β) * c̃
        else
            # A sink that asks for more is weighted, and leaves a positive part of the
            # rest: (1 - β) c̃² / ((1 - β) c̃ + Δt L), which is (1 - β) c̃ at the threshold.
            weighted += 1
            left = c̃ - φ * Δt * L
            @test 0 < φ ≤ 1
            @test left > 0
            @test left ≤ (1 - β) * c̃ * (1 + 8 * eps(FT))
            @test left ≈ (1 - β) * c̃^2 / ((1 - β) * c̃ + Δt * L) rtol=1000*eps(FT)

            # It is never weighted more than the Patankar weight, to which β = 0 reduces.
            @test φ ≥ patankar_fraction(c̃, Δt, L, 0)
            @test patankar_fraction(c̃, Δt, L, 0) ≈ c̃ / (c̃ + Δt * L)
        end
    end

    @test 1_000 < weighted < 9_000   # both sides of the threshold are sampled

    # Continuous across the threshold Δt L = β c̃, where both forms are one.
    c̃, Δt = FT(3e-4), FT(20)
    L = β * c̃ / Δt
    @test patankar_fraction(c̃, Δt, L) == 1
    @test patankar_fraction(c̃, Δt, L * (1 + 4 * eps(FT))) ≈ 1 rtol=16*eps(FT)
    @test patankar_fraction(c̃, Δt, L * (1 + 4 * eps(FT))) ≤ 1

    # Nothing left: no sink. Nothing asked: no limit.
    @test patankar_fraction(zero(FT), Δt, L) == 0
    @test patankar_fraction(FT(-1), Δt, L) == 0
    @test patankar_fraction(c̃, Δt, zero(FT)) == 1
    @test patankar_fraction(zero(FT), Δt, zero(FT)) == 1
end

@testset "Sequential sink fractions [$FT]" for FT in (Float32, Float64)
    fields = (; c = fill(FT(2), 1, 1, 1))
    G = fill(FT(-0.1), 1, 1, 1)
    Δt = FT(10)
    stage = StageStart(fields, fields, false, Δt)

    # c̃ = 1. A first draw of 0.6 fits and is taken in full; a loss of 0.1 over 10 s then asks
    # for 1 of the 0.4 that is left, 0.8 more than the half of it that is not weighted.
    κ, φ = sequential_sink_fractions(1, 1, 1, G, stage, Val(:c), FT(0.06), FT(0.1))
    @test κ == 1
    @test φ ≈ FT(0.4) / FT(1.2)
    @test Δt * (κ * FT(0.06) + φ * FT(0.1)) < 1

    # A first draw that asks for more than there is takes all of it and leaves the others nothing.
    κ, φ = sequential_sink_fractions(1, 1, 1, G, stage, Val(:c), FT(0.4), FT(0.1))
    @test κ ≈ FT(1 / 4)
    @test φ == 0

    # No first draw: the blended Patankar fraction. Nothing left: no sink. Unknown interval: no limit.
    @test sequential_sink_fractions(1, 1, 1, G, stage, Val(:c), zero(FT), FT(0.3)) ==
          (1, patankar_sink_fraction(1, 1, 1, G, stage, Val(:c), FT(0.3)))
    @test sequential_sink_fractions(1, 1, 1, fill(FT(-1), 1, 1, 1), stage, Val(:c), FT(0.4), FT(0.1)) == (0, 0)
    unknown = StageStart(fields, fields, false, FT(Inf))
    @test sequential_sink_fractions(1, 1, 1, G, unknown, Val(:c), FT(0.4), FT(0.1)) == (1, 1)
    @test sequential_sink_fractions(1, 1, 1, G, unknown, Val(:c), zero(FT), zero(FT)) == (1, 1)
end

#####
##### The alignment with a prognostic vapor excess keeps cloud and vapor non-negative
#####
##### The cloud-water increment is the equilibrium condensate of the vapor above the positive
##### part of the prognostic excess, less a Patankar-weighted evaporation: no clamp. It is
##### compared with the clamped increment it replaces, which it reproduces wherever no clamp
##### was active and the evaporation asks for no more than half the cloud.
#####

@testset "Prognostic vapor excess alignment keeps cloud and vapor non-negative [$FT]" for FT in (Float32, Float64)
    constants = ThermodynamicConstants(FT)
    p3 = PredictedParticlePropertiesMicrophysics(FT; vapor_excess=Breeze.PrognosticVaporExcess())
    β = Breeze.AtmosphereModels.unweighted_sink_share
    pˢᵗ = FT(1e5)
    rng = LinearCongruentialGenerator(UInt64(20261202))
    unclamped = weighted = subsaturated_target = saturating = tiny = 0

    for n in 1:20_000
        T = FT(230 + 75 * uniform!(rng))
        P = FT(3e4 + 7e4 * uniform!(rng))
        # Cloud from none to a few g/kg, and what transport can leave: zero or slightly negative
        qᶜˡ = FT(10^(-10 + 8 * uniform!(rng)))
        n % 7 == 0 && (qᶜˡ = zero(FT))
        n % 11 == 0 && (qᶜˡ = -FT(1e-9) * FT(uniform!(rng)))
        qˡ = max(0, qᶜˡ)

        # Vapor from half of saturation to 20% above it, and none at all
        closure = iseven(n) ? :pressure : :density
        dry = with_temperature(LiquidIcePotentialTemperatureState(zero(FT), MoistureMassFractions(zero(FT), qˡ, zero(FT)), pˢᵗ, P),
                               T, constants)
        qᵛ = saturation_specific_humidity(T, density(dry, constants), constants, PlanarLiquidSurface()) *
             FT(0.5 + 0.7 * uniform!(rng))
        n % 13 == 0 && (qᵛ = zero(FT))
        q = MoistureMassFractions(qᵛ, qˡ, zero(FT))
        𝒰ᵖ = with_temperature(LiquidIcePotentialTemperatureState(zero(FT), q, pˢᵗ, P), T, constants)
        𝒰 = closure == :pressure ? 𝒰ᵖ :
            with_temperature(LiquidIceDensityState(zero(FT), q, pˢᵗ, density(𝒰ᵖ, constants)), T, constants)
        ρᵗʰ = density(𝒰, constants)
        qᵛ⁺ˡ = saturation_specific_humidity(T, ρᵗʰ, constants, PlanarLiquidSurface())
        s = qᵛ - qᵛ⁺ˡ

        # A prognostic excess near the diagnosed one, of either sign, and far from it
        spread = FT(10^(-9 + 6.5 * uniform!(rng))) * FT(2 * uniform!(rng) - 1)
        δqᵛ⁺ˡ = if n % 5 == 0
            qᵛ⁺ˡ * FT(-1.5 + 1.8 * uniform!(rng))
        elseif n % 17 == 0
            zero(FT)
        else
            s + spread
        end

        aligned = @inferred PPP.prognostic_vapor_excess_adjustment(p3, qᶜˡ, qᵛ⁺ˡ, δqᵛ⁺ˡ, T, ρᵗʰ, 𝒰, constants)
        ε = aligned.cloud_water_adjustment
        @test ε isa FT
        @test isfinite(ε)

        # Positivity, with no clamp: cloud that is there stays there, vapor is never overdrawn.
        # What the weight leaves of the cloud, qᶜˡ² / (qᶜˡ + 2E), is positive; it is below the
        # rounding of qᶜˡ where the evaporation asks for more than qᶜˡ / eps.
        @test aligned.qᶜˡ ≥ min(0, qᶜˡ)
        asked = max(0, δqᵛ⁺ˡ - s)
        (qᶜˡ > 0) & (asked < qᶜˡ / (8 * eps(FT))) && @test aligned.qᶜˡ > 0
        qᶜˡ ≤ 0 && @test ε ≥ 0
        @test aligned.qᵛ ≥ 0
        @test aligned.q.vapor == qᵛ - ε
        @test aligned.q.liquid == qˡ + ε
        @test aligned.qᶜˡ == qᶜˡ + ε

        # The clamped increment that this one replaces
        Γˡ = Breeze.Microphysics.thermodynamic_adjustment_factor(qᵛ⁺ˡ, T, 𝒰, constants)
        @test Γˡ ≥ 1
        raw = (qᵛ - qᵛ⁺ˡ - δqᵛ⁺ˡ) / Γˡ
        evaporation_clamp = raw < -max(0, qᶜˡ)
        ε¹ = max(raw, -max(0, qᶜˡ))
        sign_clamp = (δqᵛ⁺ˡ < 0) & (ε¹ > 0)
        ε² = ifelse(sign_clamp, zero(FT), ε¹)
        dead_band = abs(ε²) < 100 * eps(FT) * max(qᵛ⁺ˡ, qᵛ)

        if sign_clamp
            # Subsaturated by the prognostic excess: the old increment was zero, whatever the
            # host diagnosed, and jumped to `s / Γˡ` at δqᵛ⁺ˡ = 0. This one condenses the
            # host's supersaturation only, and is the same at δqᵛ⁺ˡ = 0.
            at_zero = PPP.prognostic_vapor_excess_adjustment(p3, qᶜˡ, qᵛ⁺ˡ, zero(FT), T, ρᵗʰ, 𝒰, constants)
            @test ε == max(0, s) / Γˡ
            @test ε == max(0, at_zero.cloud_water_adjustment)
            s ≤ 0 ? (subsaturated_target += 1) : (saturating += 1)
            # It leaves the air no lower than saturation, to first order in ε
            s > 0 && @test aligned.qᵛ - aligned.qᵛ⁺ˡ > -FT(0.2) * s - 100 * eps(FT) * qᵛ⁺ˡ
        elseif evaporation_clamp | (-raw > β * max(0, qᶜˡ))
            # Evaporation that asks for more than half the cloud is weighted
            weighted += 1
            @test raw ≤ ε ≤ 0
            @test ε ≥ -max(0, qᶜˡ)
            @test ε ≈ -max(0, qᶜˡ) * raw / (raw - (1 - β) * max(0, qᶜˡ)) atol=eps(FT)*max(0, qᶜˡ) rtol=100*eps(FT)
        else
            # No clamp was active: the increment is the same, to the last bit. That includes
            # the increments that the dead band used to zero.
            @test ε == raw
            dead_band ? (tiny += 1) : (unclamped += 1)
        end
    end

    # Every regime is sampled
    @test unclamped > 2_000
    @test weighted > 2_000
    @test subsaturated_target > 200
    @test saturating > 200
    FT == Float32 && @test tiny > 20

    # Continuous across the threshold of the weight and across δqᵛ⁺ˡ = 0
    T, P, qᶜˡ = FT(285), FT(9e4), FT(1e-4)
    q₀ = MoistureMassFractions(zero(FT), qᶜˡ, zero(FT))
    𝒰₀ = with_temperature(LiquidIcePotentialTemperatureState(zero(FT), q₀, pˢᵗ, P), T, constants)
    qᵛ = saturation_specific_humidity(T, density(𝒰₀, constants), constants, PlanarLiquidSurface()) * FT(1.01)
    𝒰 = with_temperature(LiquidIcePotentialTemperatureState(zero(FT), MoistureMassFractions(qᵛ, qᶜˡ, zero(FT)), pˢᵗ, P),
                         T, constants)
    ρᵗʰ = density(𝒰, constants)
    qᵛ⁺ˡ = saturation_specific_humidity(T, ρᵗʰ, constants, PlanarLiquidSurface())
    s = qᵛ - qᵛ⁺ˡ
    @test s > 0
    increment(δ) = PPP.prognostic_vapor_excess_adjustment(p3, qᶜˡ, qᵛ⁺ˡ, δ, T, ρᵗʰ, 𝒰, constants).cloud_water_adjustment
    @test increment(-s / 1000) == increment(zero(FT)) == increment(-10 * s) > 0
    @test increment(s / 1000) ≈ increment(zero(FT)) rtol=2e-3
    @test increment(s) == 0
    Γˡ = Breeze.Microphysics.thermodynamic_adjustment_factor(qᵛ⁺ˡ, T, 𝒰, constants)
    δ½ = s + Γˡ * qᶜˡ / 2      # asks for half the cloud
    @test increment(δ½) ≈ -qᶜˡ / 2 rtol=1e-4
    @test increment(δ½ * (1 + FT(1e-3))) ≈ increment(δ½) rtol=FT(0.1)
    @test -qᶜˡ < increment(s + 100 * Γˡ * qᶜˡ) < -FT(0.99) * qᶜˡ
end

#####
##### The implicitly relaxed transfers are not limited a second time
#####
##### Cloud evaporation and droplet activation are advanced by backward Euler over the stage.
##### Over a stage far longer than their time scale, each removes from its donor what backward
##### Euler prescribes, with no further factor from the sink fractions.
#####

const p3_aerosol_density_names = (p3_density_names..., :ρnᶜˡ, :ρnᵃ)
one_cell_aerosol_fields(values) = NamedTuple{p3_aerosol_density_names}(map(v -> fill(v, 1, 1, 1), values))

@testset "Implicit P3 transfers follow backward Euler over a long stage [$FT]" for FT in (Float32, Float64)
    constants = ThermodynamicConstants(FT)
    T, p = FT(285), FT(9e4)
    z = zero(FT)
    thermodynamic_state(qᵛ, qᶜˡ) = with_temperature(
        LiquidIcePotentialTemperatureState(z, MoistureMassFractions(qᵛ, qᶜˡ, z), FT(1e5), p), T, constants)
    saturation(qᶜˡ) = saturation_specific_humidity(T, density(thermodynamic_state(FT(1e-2), qᶜˡ), constants),
                                                   constants, PlanarLiquidSurface())

    @testset "Cloud evaporation into subsaturated air" begin
        p3 = PredictedParticlePropertiesMicrophysics(FT; negative_moisture_correction = nothing)
        qᶜˡ = FT(3e-4)
        qᵛ = saturation(qᶜˡ) / 2
        𝒰 = thermodynamic_state(qᵛ, qᶜˡ)
        ρ = density(𝒰, constants)
        nᶜˡ = FT(p3.cloud.number_concentration)
        ℳ = P3MicrophysicalState(qᶜˡ, nᶜˡ, ntuple(_ -> z, 10)...)
        properties = PPP.p3_process_properties(p3, ρ, ℳ)

        # The droplets' vapor relaxation rate
        transport = PPP.air_transport_properties(T, air_pressure(𝒰, constants), constants)
        cloud = PPP.diagnose_cloud_size_distribution(p3, qᶜˡ, nᶜˡ, ρ)
        εˡ = PPP.cloud_vapor_relaxation_coefficient(p3, qᶜˡ, ρ, transport.Dᵛ, cloud.μᶜˡ, cloud.λᶜˡ, cloud.nᶜˡ)

        # The stage starts from the state the rates see, and nothing else acts on the cloud.
        c⁰ = (ρ * qᵛ, ρ * qᶜˡ, z, z, z, z, z, z, z)
        fields = one_cell_fields(c⁰)
        G = one_cell_fields(map(zero, c⁰))

        # Stages shorter and far longer than `sink_limiting_timescale` (10 s) and than 1 / εˡ
        @test FT(0.1) < εˡ * FT(0.5) < 1
        for Δt in FT.((0.5, 2, 50, 200, 2000))
            long_stage = εˡ * Δt > 10
            @test long_stage == (Δt ≥ 50)
            stage = StageStart(fields, fields, false, Δt)
            rates = compute_p3_process_rates(p3, ρ, ℳ, 𝒰, constants, properties, T, z, z,
                                             nothing, PPP.GridLiquidRelaxationStage(1, 1, 1, G, stage))
            φ = PPP.p3_sink_fractions(1, 1, 1, G, stage, p3, ρ, ℳ, properties, rates)
            limited_rates = PPP.patankar_limited_rates(rates, φ)

            # Evaporation is drawn in full: the air is dry enough that the equilibrium condensate
            # is zero, and backward Euler leaves 1 / (1 + εˡ Δt) of the cloud, whether the stage
            # is shorter or longer than `sink_limiting_timescale`...
            @test rates.condensation < 0
            @test φ.cloud_evaporation == 1
            @test limited_rates.condensation == rates.condensation
            remaining = (qᶜˡ + Δt * limited_rates.condensation) / qᶜˡ
            @test remaining ≈ 1 / (1 + εˡ * Δt) rtol = 100 * eps(FT) * (1 + εˡ * Δt)
            # ...which a second, Patankar, factor would have left at more than half of it.
            long_stage && @test remaining < FT(0.1)

            # The explicit cloud sinks are limited against what evaporation leaves.
            @test rates.autoconversion > 0
            @test 0 < φ.cloud ≤ 1
            # They are not weighted where they ask for no more than half of it, which they
            # do only over the longest stage here.
            @test (φ.cloud == 1) == (Δt ≤ 200)
            explicit_loss = rates.autoconversion + rates.accretion
            @test φ.cloud ≈ patankar_fraction(ρ * qᶜˡ * remaining, Δt, ρ * explicit_loss)
            result = PPP.p3_tendencies(p3, ρ, ℳ, properties, limited_rates)
            @test ρ * qᶜˡ + Δt * result.tendency_ρqᶜˡ ≥ 0
        end
    end

    @testset "Rain evaporation removes number and mass in proportion" begin
        # Drizzle in dry air evaporates faster than `sink_limiting_timescale` (10 s) allows, so a
        # number limited over that timescale would lag the mass and shrink the mean drop mass.
        p3 = PredictedParticlePropertiesMicrophysics(FT; negative_moisture_correction = nothing)
        qʳ, nʳ = FT(1e-6), FT(1e5)
        qᵛ = saturation(z) / 4
        𝒰 = thermodynamic_state(qᵛ, z)
        ρ = density(𝒰, constants)
        ℳ = P3MicrophysicalState(z, FT(p3.cloud.number_concentration), qʳ, nʳ, ntuple(_ -> z, 8)...)
        properties = PPP.p3_process_properties(p3, ρ, ℳ)

        c⁰ = (ρ * qᵛ, z, ρ * qʳ, ρ * nʳ, z, z, z, z, z)
        fields = one_cell_fields(c⁰)
        G = one_cell_fields(map(zero, c⁰))

        τ = p3.process_rates.sink_limiting_timescale
        for Δt in FT.((0.5, 2, 50, 2000))
            stage = StageStart(fields, fields, false, Δt)
            rates = compute_p3_process_rates(p3, ρ, ℳ, 𝒰, constants, properties, T, z, z,
                                             nothing, PPP.GridLiquidRelaxationStage(1, 1, 1, G, stage))
            φ = PPP.p3_sink_fractions(1, 1, 1, G, stage, p3, ρ, ℳ, properties, rates)
            limited_rates = PPP.patankar_limited_rates(rates, φ)

            # Evaporation is faster than the timescale budget would let the number follow...
            @test rates.rain_evaporation * τ > qʳ
            # ...and number and mass keep the same fraction of what they hold.
            remaining_mass = 1 - Δt * limited_rates.rain_evaporation / qʳ
            remaining_number = 1 - Δt * limited_rates.rain_evaporation_number / nʳ
            @test -10 * eps(FT) ≤ remaining_mass < 1
            @test remaining_number ≈ remaining_mass atol = 100 * eps(FT)
        end
    end

    @testset "Aerosol activation from a small reservoir" begin
        aerosol = PPP.AerosolActivation(PPP.AerosolMode(FT); prognostic = true)
        p3 = PredictedParticlePropertiesMicrophysics(FT; aerosol, negative_moisture_correction = nothing)
        qᵛ = saturation(z) + FT(1e-3)
        𝒰 = thermodynamic_state(qᵛ, z)
        ρ = density(𝒰, constants)
        nᶜˡ, nᵃ = FT(1e6), FT(2e7)
        ℳ = P3MicrophysicalState(z, nᶜˡ, z, z, z, z, z, z, z, z, nᵃ, z)
        properties = PPP.p3_process_properties(p3, ρ, ℳ)

        c⁰ = (ρ * qᵛ, z, z, z, z, z, z, z, z, ρ * nᶜˡ, ρ * nᵃ)
        fields = one_cell_aerosol_fields(c⁰)
        G = one_cell_aerosol_fields(map(zero, c⁰))

        for x in FT.((10, 100, 1000))
            Δt = x * FT(aerosol.activation_timescale)
            stage = StageStart(fields, fields, false, Δt)
            rates = compute_p3_process_rates(p3, ρ, ℳ, 𝒰, constants, properties, T, z, z,
                                             nothing, PPP.GridLiquidRelaxationStage(1, 1, 1, G, stage))
            φ = PPP.p3_sink_fractions(1, 1, 1, G, stage, p3, ρ, ℳ, properties, rates)
            limited_rates = PPP.patankar_limited_rates(rates, φ)

            # The activated number exceeds the reservoir, so the droplet number relaxes toward
            # all of it. Alone, backward Euler would leave 1 / (1 + x) of the reservoir, not
            # (1 + x) / (1 + 2x); the droplets it seeds grow over the same stage and share the
            # decay of the vapor excess, 1 + x + Δt εᶜˡ, which leaves more of it.
            @test rates.ccn_activation_number > 0
            @test φ.aerosol == 1
            @test φ.condensation == 1
            @test limited_rates.ccn_activation_number == rates.ccn_activation_number
            @test limited_rates.ccn_activation_mass == rates.ccn_activation_mass
            remaining = (nᵃ - Δt * limited_rates.ccn_activation_number) / nᵃ
            @test 1 / (1 + x) * (1 - 100 * eps(FT) * (1 + x)) ≤ remaining < 1
            @test rates.condensation > 0
        end
    end
end

# The mass that the limited rates draw from vapor, cloud liquid and rain: every loss, with no gain.
function p3_donor_losses(rates)
    vapor = max(0, rates.condensation) + max(0, rates.deposition) + rates.nucleation_mass +
            rates.ccn_activation_mass + rates.rain_condensation + rates.coating_condensation
    cloud = max(0, -rates.condensation) + rates.autoconversion + rates.accretion + rates.cloud_riming +
            rates.cloud_freezing_mass + rates.cloud_homogeneous_mass + rates.cloud_warm_collection +
            rates.wet_growth_cloud + rates.wet_growth_shedding
    rain = rates.rain_evaporation + rates.rain_riming + rates.rain_freezing_mass +
           rates.rain_homogeneous_mass + rates.rain_warm_collection + rates.wet_growth_rain
    return vapor, cloud, rain
end

@testset "Implicit and explicit P3 draws together stay within the stage remainder [$FT]" for FT in (Float32, Float64)
    aerosol = PPP.AerosolActivation(PPP.AerosolMode(FT); prognostic = true)
    p3 = PredictedParticlePropertiesMicrophysics(FT; aerosol, negative_moisture_correction = nothing)
    constants = ThermodynamicConstants(FT)
    rng = LinearCongruentialGenerator(4321)
    roundoff = 100 * eps(FT)

    @testset "Δt = $Δt s" for Δt in (5, 45, 200, 5000)
        Δt = FT(Δt)
        overdrawn = zeros(Int, 5)             # vapor, cloud, rain, aerosol, cloud number
        limited_twice = zeros(Int, 4)         # an implicit draw that fits but was scaled
        evaporating, condensing, activating = 0, 0, 0

        for _ in 1:2000
            ρ, 𝒰, ℳ₀, specific = random_p3_state(rng, p3, constants, FT)
            nᶜˡ = FT(10.0^(4 + 4 * uniform!(rng)))
            nᵃ = uniform!(rng) < 0.2 ? zero(FT) : FT(10.0^(5 + 4 * uniform!(rng)))
            ℳ = P3MicrophysicalState(ℳ₀.qᶜˡ, nᶜˡ, ℳ₀.qʳ, ℳ₀.nʳ, ℳ₀.qⁱ, ℳ₀.nⁱ, ℳ₀.qᶠ, ℳ₀.bᶠ, ℳ₀.qʷⁱ,
                                     zero(FT), nᵃ, zero(FT))
            specific = (specific..., nᶜˡ, nᵃ)
            properties = PPP.p3_process_properties(p3, ρ, ℳ)

            # A stage that starts from a state unrelated to the one the rates saw, as above
            c⁰ = map(q -> uniform!(rng) < 0.3 ? zero(FT) : ρ * q * FT(2 * uniform!(rng)), specific)
            Gᵒ = map((c, q) -> (-FT(uniform!(rng)) * c + (uniform!(rng) < 0.5 ? FT(uniform!(rng)) * ρ * q : zero(FT))) / Δt,
                     c⁰, specific)
            c̃ = max.(0, c⁰ .+ Δt .* Gᵒ)

            fields = one_cell_aerosol_fields(c⁰)
            G = one_cell_aerosol_fields(Gᵒ)
            stage = StageStart(fields, fields, false, Δt)

            rates = compute_p3_process_rates(p3, ρ, ℳ, 𝒰, constants, properties,
                                             temperature(𝒰, constants), zero(FT), zero(FT),
                                             nothing, PPP.GridLiquidRelaxationStage(1, 1, 1, G, stage))
            φ = PPP.p3_sink_fractions(1, 1, 1, G, stage, p3, ρ, ℳ, properties, rates)
            limited_rates = PPP.patankar_limited_rates(rates, φ)

            # Everything drawn from a donor, implicit and explicit, fits in what the stage leaves of it.
            available = (c̃[1], c̃[2], c̃[3], c̃[11])
            drawn = Δt .* ρ .* (p3_donor_losses(limited_rates)..., limited_rates.ccn_activation_number)
            cloud_number_draw = Δt * ρ * PPP.cloud_number_loss(limited_rates, ρ, properties.Nᶜˡ, ℳ.qᶜˡ, p3)
            overdrawn .+= (drawn..., cloud_number_draw) .> (available..., c̃[10]) .* (1 + roundoff)

            # An implicit draw that fits in what the stage leaves of its donor is taken in full.
            condensation = max(0, rates.condensation) + rates.ccn_activation_mass + rates.rain_condensation
            cloud_evaporation = max(0, -rates.condensation)
            asked = Δt .* ρ .* (condensation, cloud_evaporation, rates.rain_evaporation, rates.ccn_activation_number)
            fits = asked .≤ available
            unscaled = (limited_rates.rain_condensation == rates.rain_condensation,
                        limited_rates.condensation == rates.condensation,
                        limited_rates.rain_evaporation == rates.rain_evaporation,
                        limited_rates.ccn_activation_number == rates.ccn_activation_number)
            fits = (fits[1], ifelse(rates.condensation < 0, fits[2], fits[1]), fits[3], fits[4] & fits[1])
            limited_twice .+= fits .& .!unscaled

            evaporating += rates.condensation < 0
            condensing += rates.condensation > 0
            activating += rates.ccn_activation_number > 0
        end

        @test all(overdrawn .== 0)
        @test all(limited_twice .== 0)
        # The sample exercises each implicit transfer.
        @test evaporating > 100
        @test condensing > 20
        @test activating > 20
    end
end

#####
##### Number-only sinks stop at the size bound of the mass that is left
#####
##### Rain self-collection and ice aggregation remove number and no mass. Limited against the
##### whole number, they carry it below what the remaining mass needs for the largest particles
##### the scheme admits, and the size bounds then give that mass the largest, fastest-falling
##### particles. Limited against the number above that minimum, they approach it and stop.
#####

# The specific number that the limited sinks of `rates` leave of `n` over `Δt`.
rain_number_after_sinks(n, Δt, rates) =
    n - Δt * (rates.rain_evaporation_number + rates.rain_self_collection + rates.rain_riming_number +
              rates.rain_freezing_number + rates.rain_homogeneous_number + rates.rain_warm_collection_number)

ice_number_after_sinks(n, Δt, rates) =
    n - Δt * (rates.melting_number + rates.sublimation_number + rates.aggregation)

@testset "P3 number-only sinks stop at the size bound [$FT]" for FT in (Float32, Float64)
    p3 = PredictedParticlePropertiesMicrophysics(FT; negative_moisture_correction = nothing)
    constants = ThermodynamicConstants(FT)
    z = zero(FT)
    p = FT(8e4)

    # Saturated air, so that neither rain nor ice exchanges mass with vapor.
    function saturated_state(T, qʳ, qⁱ, surface)
        thermodynamic_state(qᵛ) = with_temperature(
            LiquidIcePotentialTemperatureState(z, MoistureMassFractions(qᵛ, qʳ, qⁱ), FT(1e5), p), T, constants)
        qᵛ = FT(1e-3)
        for _ in 1:10
            qᵛ = saturation_specific_humidity(T, density(thermodynamic_state(qᵛ), constants), constants, surface)
        end
        return thermodynamic_state(qᵛ), qᵛ
    end

    # The limited rates and the tendencies over a stage of `Δt` that starts from `c⁰`.
    function limited_stage(ρ, 𝒰, ℳ, c⁰, Δt)
        properties = PPP.p3_process_properties(p3, ρ, ℳ)
        fields = one_cell_fields(c⁰)
        G = one_cell_fields(map(zero, c⁰))
        stage = StageStart(fields, fields, false, Δt)
        rates = compute_p3_process_rates(p3, ρ, ℳ, 𝒰, constants, properties, temperature(𝒰, constants), z, z,
                                         nothing, PPP.GridLiquidRelaxationStage(1, 1, 1, G, stage))
        φ = PPP.p3_sink_fractions(1, 1, 1, G, stage, p3, ρ, ℳ, properties, rates)
        limited_rates = PPP.patankar_limited_rates(rates, φ)
        result = PPP.p3_tendencies(p3, ρ, ℳ, properties, limited_rates)
        relaxations = PPP.p3_number_relaxations(1, 1, 1, G, stage, p3, ρ, ℳ, properties, limited_rates, result)
        return (; properties, rates, φ, limited_rates, result, relaxations)
    end

    @testset "Rain self-collection" begin
        # Heavy rain of 250 μm drops, below the breakup threshold, so that self-collection is the
        # only process acting on the rain. The slope bound admits drops of 2 mm, 512 times fewer.
        parameters = p3.process_rates
        qʳ = FT(1e-2)
        nʳ = qʳ / (FT(π) * parameters.liquid_water_density * FT(250e-6)^3)
        nʳ_min = PPP.rain_number_from_slope(qʳ, parameters.minimum_rain_slope, parameters)
        @test nʳ ≈ 512 * nʳ_min

        𝒰, qᵛ = saturated_state(FT(285), qʳ, z, PlanarLiquidSurface())
        ρ = density(𝒰, constants)
        ℳ = P3MicrophysicalState(z, FT(p3.cloud.number_concentration), qʳ, nʳ, ntuple(_ -> z, 8)...)
        c⁰ = (ρ * qᵛ, z, ρ * qʳ, ρ * nʳ, z, z, z, z, z)
        τ = parameters.sink_limiting_timescale

        for Δt in FT.((1e4, 1e5, 1e6))
            stage = limited_stage(ρ, 𝒰, ℳ, c⁰, Δt)
            rates, limited_rates = stage.rates, stage.limited_rates

            # Self-collection alone acts on the rain, and asks for far more than the number holds
            # above the bound...
            @test rates.rain_self_collection > 0
            @test rates.rain_breakup == 0
            @test abs(rates.rain_number_correction) * τ ≤ 10 * eps(FT) * nʳ
            @test Δt * rates.rain_self_collection > 10 * (nʳ - nʳ_min)
            # ...so the Patankar fraction against the whole number carries it past the bound...
            @test nʳ - Δt * stage.φ.rain_number * rates.rain_self_collection < nʳ_min
            # ...and the floored fraction lands on it, from above, the closer the longer the stage.
            nʳ⁺ = rain_number_after_sinks(nʳ, Δt, limited_rates)
            @test limited_rates.rain_self_collection == stage.φ.rain_self_collection * rates.rain_self_collection
            @test stage.result.tendency_ρnʳ ≈ ρ * (rates.rain_number_correction - limited_rates.rain_self_collection)
            @test nʳ⁺ ≥ nʳ_min * (1 - 10 * eps(FT))
            @test nʳ⁺ - nʳ_min ≤ (nʳ - nʳ_min)^2 / (Δt * rates.rain_self_collection) + 10 * eps(FT) * nʳ
            Δt == FT(1e6) && @test nʳ⁺ ≈ nʳ_min rtol = 0.02
            # The mass is untouched, but for the round-off of the saturated vapor exchange.
            vapor_exchange = limited_rates.rain_condensation - limited_rates.rain_evaporation
            @test stage.result.tendency_ρqʳ ≈ ρ * vapor_exchange atol = 100 * eps(FT) * ρ * qʳ / Δt
            @test abs(vapor_exchange) * τ ≤ 100 * eps(FT) * qʳ
        end

        # A stage that starts with fewer drops than its mass needs: self-collection is switched
        # off and the number is left where it is.
        stage = limited_stage(ρ, 𝒰, ℳ, (ρ * qᵛ, z, ρ * qʳ, ρ * nʳ_min / 2, z, z, z, z, z), FT(100))
        @test stage.φ.rain_self_collection == 0
        @test stage.limited_rates.rain_self_collection == 0

        # Before the first time step the stage interval is not known and nothing is limited.
        stage = limited_stage(ρ, 𝒰, ℳ, c⁰, FT(Inf))
        @test stage.φ.rain_self_collection == 1
    end

    @testset "Ice aggregation" begin
        # Unrimed ice at -15 ᵒC and ice saturation, with three times the number its mass needs
        # at the tabulated lower λ bound, so that aggregation is the only process acting on it.
        T = FT(258)
        qⁱ = FT(1e-3)
        𝒰, qᵛ = saturated_state(T, z, qⁱ, PlanarIceSurface())
        ρ = density(𝒰, constants)
        state(nⁱ) = P3MicrophysicalState(z, FT(p3.cloud.number_concentration), z, z, qⁱ, nⁱ, ntuple(_ -> z, 6)...)

        nⁱ_minimum_per_mass = PPP.p3_process_properties(p3, ρ, state(FT(1e4))).nⁱ_minimum_per_mass
        nⁱ_min = nⁱ_minimum_per_mass * qⁱ
        @test nⁱ_min > 0
        nⁱ = 3 * nⁱ_min
        ℳ = state(nⁱ)
        c⁰ = (ρ * qᵛ, z, z, z, ρ * qⁱ, ρ * nⁱ, z, z, z)
        τ = p3.process_rates.sink_limiting_timescale

        # The bound is the one the scheme reads its ice number through.
        @test PPP.p3_process_properties(p3, ρ, state(nⁱ_min / 10)).nⁱ ≈ nⁱ_min rtol = 1e-3

        for Δt in FT.((1e5, 1e6, 1e7))
            stage = limited_stage(ρ, 𝒰, ℳ, c⁰, Δt)
            rates, limited_rates = stage.rates, stage.limited_rates
            @test stage.properties.nⁱ_minimum_per_mass ≈ nⁱ_minimum_per_mass rtol = 1e-3

            @test rates.aggregation > 0
            @test rates.melting_number == 0
            @test rates.sublimation_number == 0
            @test abs(rates.ice_number_correction - rates.ice_number_limit) * τ ≤ 10 * eps(FT) * nⁱ
            @test Δt * rates.aggregation > 10 * (nⁱ - nⁱ_min)
            @test nⁱ - Δt * stage.φ.ice_number * rates.aggregation < nⁱ_min

            nⁱ⁺ = ice_number_after_sinks(nⁱ, Δt, limited_rates)
            @test limited_rates.aggregation == stage.φ.aggregation * rates.aggregation
            @test stage.result.tendency_ρnⁱ ≈ ρ * (rates.ice_number_correction - rates.ice_number_limit - limited_rates.aggregation)
            @test nⁱ⁺ ≥ nⁱ_min * (1 - 10 * eps(FT))
            @test nⁱ⁺ - nⁱ_min ≤ (nⁱ - nⁱ_min)^2 / (Δt * rates.aggregation) + 10 * eps(FT) * nⁱ
            Δt == FT(1e7) && @test nⁱ⁺ ≈ nⁱ_min rtol = 0.02
            # The mass is untouched, but for the round-off of the saturated vapor exchange.
            @test stage.result.tendency_ρqⁱ ≈ ρ * limited_rates.deposition atol = 100 * eps(FT) * ρ * qⁱ / Δt
            @test abs(rates.deposition) * τ ≤ 100 * eps(FT) * qⁱ
        end

        stage = limited_stage(ρ, 𝒰, ℳ, (ρ * qᵛ, z, z, z, ρ * qⁱ, ρ * nⁱ_min / 2, z, z, z), FT(100))
        @test stage.φ.aggregation == 0

        stage = limited_stage(ρ, 𝒰, ℳ, c⁰, FT(Inf))
        @test stage.φ.aggregation == 1
    end
end

@testset "P3 number-only sinks never pass the size bound [$FT]" for FT in (Float32, Float64)
    p3 = PredictedParticlePropertiesMicrophysics(FT; negative_moisture_correction = nothing)
    parameters = p3.process_rates
    constants = ThermodynamicConstants(FT)
    rng = LinearCongruentialGenerator(2468)
    roundoff = 100 * eps(FT)
    liquid_on_ice = PPP.tracks_liquid_on_ice(parameters)

    @testset "Δt = $Δt s" for Δt in (5, 45, 200, 5000)
        Δt = FT(Δt)
        below_bound = zeros(Int, 2)   # rain, ice: number-only sinks carried the number below the bound
        negative = zeros(Int, 2)
        larger = zeros(Int, 2)        # a floored fraction above the Patankar fraction of all the sinks
        floored = zeros(Int, 2)       # the floor reduced the sink
        switched_off = zeros(Int, 2)

        for _ in 1:4000
            ρ, 𝒰, ℳ, specific = random_p3_state(rng, p3, constants, FT)
            properties = PPP.p3_process_properties(p3, ρ, ℳ)

            # A stage that starts from a state unrelated to the one the rates saw, as above.
            c⁰ = map(q -> uniform!(rng) < 0.3 ? zero(FT) : ρ * q * FT(2 * uniform!(rng)), specific)
            Gᵒ = map((c, q) -> (-FT(uniform!(rng)) * c + (uniform!(rng) < 0.5 ? FT(uniform!(rng)) * ρ * q : zero(FT))) / Δt,
                     c⁰, specific)

            # A sink that asks for no more than half of what the number holds above the bound is
            # not weighted, so the floor acts only where the number is close to the bound. Half of
            # the stages start with little more rain and ice number than their mass needs, and
            # the other tendencies carry that number with the mass, which leaves it as close.
            if uniform!(rng) < 0.5
                above = 1 + FT(10.0^(-6 + 6 * uniform!(rng)))
                nʳ_per_mass = above * PPP.rain_number_from_slope(one(FT), parameters.minimum_rain_slope, parameters)
                nⁱ_per_mass = above * properties.nⁱ_minimum_per_mass
                coated(c) = c[5] + ifelse(liquid_on_ice, c[9], zero(FT))
                c⁰ = (c⁰[1:3]..., nʳ_per_mass * c⁰[3], c⁰[5], nⁱ_per_mass * coated(c⁰), c⁰[7:end]...)
                Gᵒ = (Gᵒ[1:3]..., nʳ_per_mass * Gᵒ[3], Gᵒ[5], nⁱ_per_mass * coated(Gᵒ), Gᵒ[7:end]...)
            end
            c̃ = NamedTuple{p3_density_names}(max.(0, c⁰ .+ Δt .* Gᵒ))

            fields = one_cell_fields(c⁰)
            G = one_cell_fields(Gᵒ)
            stage = StageStart(fields, fields, false, Δt)
            rates = compute_p3_process_rates(p3, ρ, ℳ, 𝒰, constants, properties,
                                             temperature(𝒰, constants), zero(FT), zero(FT),
                                             nothing, PPP.GridLiquidRelaxationStage(1, 1, 1, G, stage))
            φ = PPP.p3_sink_fractions(1, 1, 1, G, stage, p3, ρ, ℳ, properties, rates)
            limited = PPP.patankar_limited_rates(rates, φ)

            # Rain: the mass that the limited mass sinks leave, the number it needs, and the
            # number that the sinks which remove number with mass leave.
            rain_mass_loss = last(p3_donor_losses(limited))
            ρqʳ_left = max(0, c̃.ρqʳ - Δt * ρ * rain_mass_loss)
            ρnʳ_min = PPP.rain_number_from_slope(ρqʳ_left, parameters.minimum_rain_slope, parameters)
            ρnʳ⁺ = rain_number_after_sinks(c̃.ρnʳ, Δt * ρ, limited)
            ρnʳ_with_mass = ρnʳ⁺ + Δt * ρ * limited.rain_self_collection
            rain_scale = 2 * c̃.ρnʳ - ρnʳ⁺ + ρnʳ_min

            # Ice, whose mass includes the liquid coating where it is tracked
            ice_mass_loss = max(0, -limited.deposition) + limited.partial_melting + limited.complete_melting
            coating_loss = limited.shedding + limited.refreezing + limited.coating_evaporation +
                           ifelse(liquid_on_ice, limited.wet_growth_shedding, zero(FT))
            ρqⁱ_left = max(0, c̃.ρqⁱ - Δt * ρ * ice_mass_loss) +
                       ifelse(liquid_on_ice, max(0, c̃.ρqʷⁱ - Δt * ρ * coating_loss), zero(FT))
            ρnⁱ_min = properties.nⁱ_minimum_per_mass * ρqⁱ_left
            ρnⁱ⁺ = ice_number_after_sinks(c̃.ρnⁱ, Δt * ρ, limited)
            ρnⁱ_with_mass = ρnⁱ⁺ + Δt * ρ * limited.aggregation
            ice_scale = 2 * c̃.ρnⁱ - ρnⁱ⁺ + ρnⁱ_min

            after = (ρnʳ⁺, ρnⁱ⁺)
            with_mass = (ρnʳ_with_mass, ρnⁱ_with_mass)
            minimum_number = (ρnʳ_min, ρnⁱ_min)
            tolerance = roundoff .* (rain_scale, ice_scale)
            number_only = (φ.rain_self_collection, φ.aggregation)
            all_sinks = (φ.rain_number, φ.ice_number)
            active = (rates.rain_self_collection > 0, rates.aggregation > 0)

            below_bound .+= after .< min.(with_mass, minimum_number) .- tolerance
            negative .+= after .< .-tolerance
            larger .+= number_only .> all_sinks
            floored .+= active .& (0 .< number_only .< all_sinks .* (1 - roundoff))
            switched_off .+= active .& (number_only .== 0) .& (all_sinks .> 0)
        end

        @test all(below_bound .== 0)
        @test all(negative .== 0)
        @test all(larger .== 0)
        # The sample exercises the floor, for rain and for ice.
        @test all(floored .> 10)
        @test all(switched_off .> 10)
    end
end

#####
##### Cloud number sinks stay within the cloud number the stage leaves
#####
##### Every cloud number sink removes droplets with the cloud mass it draws, at the droplets per
##### unit mass of the state the rates see. A stage that starts from another state, or that
##### transport takes number from faster than mass, holds fewer droplets per unit mass than that,
##### and the cloud mass fraction alone lets the sinks remove more droplets than there are.
#####

@testset "P3 cloud number sinks stay within the stage remainder [$FT]" for FT in (Float32, Float64)
    aerosol = PPP.AerosolActivation(PPP.AerosolMode(number_mixing_ratio = 3e8); prognostic = true)
    p3 = PredictedParticlePropertiesMicrophysics(FT; aerosol, negative_moisture_correction = nothing)
    constants = ThermodynamicConstants(FT)
    rng = LinearCongruentialGenerator(4321)
    roundoff = 100 * eps(FT)
    z = zero(FT)

    # `same_state`: the stage starts from the state the rates see, as SSP RK3 stages do, and
    # only the other tendencies set the two apart. Otherwise it starts from an unrelated state.
    @testset "Δt = $Δt s, same state = $same_state" for Δt in (2, 45, 200), same_state in (true, false)
        Δt = FT(Δt)
        negative = 0
        number_limited = 0  # the number fraction is the smaller of the two
        unpaired = 0        # droplets that freeze and ice crystals that form differ

        for _ in 1:4000
            ρ, 𝒰, ℳ, specific = random_p3_state(rng, p3, constants, FT)
            nᶜˡ = ℳ.qᶜˡ > 0 ? FT(10.0^(6 + 3 * uniform!(rng))) :
                              (uniform!(rng) < 0.3 ? FT(10.0^(6 * uniform!(rng))) : z)
            nᵃ = FT(3e8 * uniform!(rng))
            ℳ = P3MicrophysicalState(ℳ.qᶜˡ, nᶜˡ, ℳ.qʳ, ℳ.nʳ, ℳ.qⁱ, ℳ.nⁱ, ℳ.qᶠ, ℳ.bᶠ, ℳ.qʷⁱ, z, nᵃ, z)
            specific = (specific..., nᶜˡ, nᵃ)
            properties = PPP.p3_process_properties(p3, ρ, ℳ)

            c⁰ = same_state ? map(q -> ρ * q, specific) :
                              map(q -> uniform!(rng) < 0.3 ? z : ρ * q * FT(2 * uniform!(rng)), specific)
            Gᵒ = map((c, q) -> (-FT(uniform!(rng)) * c + (uniform!(rng) < 0.5 ? FT(uniform!(rng)) * ρ * q : z)) / Δt,
                     c⁰, specific)
            ρñᶜˡ = c⁰[10] + Δt * Gᵒ[10]

            fields = one_cell_aerosol_fields(c⁰)
            G = one_cell_aerosol_fields(Gᵒ)
            stage = StageStart(fields, fields, false, Δt)
            rates = compute_p3_process_rates(p3, ρ, ℳ, 𝒰, constants, properties,
                                             temperature(𝒰, constants), z, z,
                                             nothing, PPP.GridLiquidRelaxationStage(1, 1, 1, G, stage))

            φ = PPP.p3_sink_fractions(1, 1, 1, G, stage, p3, ρ, ℳ, properties, rates)
            limited = PPP.patankar_limited_rates(rates, φ)
            result = PPP.p3_tendencies(p3, ρ, ℳ, properties, limited)
            relaxations = PPP.p3_number_relaxations(1, 1, 1, G, stage, p3, ρ, ℳ, properties, limited, result)

            Gᵖ = result.tendency_ρnᶜˡ + relaxations.cloud
            ρnᶜˡ⁺ = ρñᶜˡ + Δt * Gᵖ
            negative += ρnᶜˡ⁺ < -roundoff * (abs(ρñᶜˡ) + ρ * nᶜˡ + Δt * abs(Gᵖ))
            number_limited += φ.cloud_number < φ.cloud

            # The droplets that freeze are the ice crystals that form: one limited rate for both.
            cn = min(φ.cloud, φ.cloud_number)
            unpaired += (limited.cloud_freezing_number != cn * rates.cloud_freezing_number) |
                        (limited.cloud_homogeneous_number != cn * rates.cloud_homogeneous_number)
        end

        @test negative == 0
        @test unpaired == 0
        # The sample exercises the number fraction.
        @test number_limited > 10
    end

    # The cloud number is no reservoir where it is prescribed, and the fraction is one.
    prescribed = PredictedParticlePropertiesMicrophysics(FT; negative_moisture_correction = nothing)
    ρ, 𝒰, ℳ, specific = random_p3_state(rng, prescribed, constants, FT)
    properties = PPP.p3_process_properties(prescribed, ρ, ℳ)
    fields = one_cell_fields(map(q -> ρ * q, specific))
    G = one_cell_fields(map(q -> z, specific))
    stage = StageStart(fields, fields, false, FT(45))
    rates = compute_p3_process_rates(prescribed, ρ, ℳ, 𝒰, constants, properties, temperature(𝒰, constants), z, z,
                                     nothing, PPP.GridLiquidRelaxationStage(1, 1, 1, G, stage))
    φ = PPP.p3_sink_fractions(1, 1, 1, G, stage, prescribed, ρ, ℳ, properties, rates)
    @test φ.cloud_number == 1
end

#####
##### A kinematic column without negative-density repair
#####
##### P3 repairs nothing between stages, so its prognostics stay non-negative only if transport
##### keeps them so. This is the setup of `examples/kinematic_driver.jl`, shortened. With plain
##### WENO the condensate densities go negative within minutes, grow, and drive the temperature
##### negative; with positivity-bounded WENO on every non-negative scalar none goes negative.
#####

@testset "P3 kinematic column stays non-negative with bounded advection" begin
    using Breeze: ReferenceState, PrescribedDynamics, PrognosticVaporExcess, SaturationSpecificHumidity,
                  surface_density
    using Breeze.AtmosphereModels: prognostic_field_names
    using Breeze.Microphysics.PredictedParticleProperties: AerosolActivation, AerosolMode
    using Oceananigans.BoundaryConditions: NormalFlowBoundaryCondition

    grid = RectilinearGrid(default_arch; size=40, z=(0, 12e3), topology=(Flat, Flat, Bounded))
    constants = ThermodynamicConstants()
    θ₀, p₀, ℋ₀, W₀, nᵃ₀ = 300, 1e5, 0.8, 2, 3e8
    θᵢ(z) = θ₀ + 43 * (z / 12e3)^(5/4)
    reference_state = ReferenceState(grid, constants; base_pressure=p₀, potential_temperature=θᵢ)
    dynamics = PrescribedDynamics(reference_state; divergence_correction=true)
    aerosol = AerosolActivation(AerosolMode(number_mixing_ratio=nᵃ₀); prognostic=true)
    microphysics = PredictedParticlePropertiesMicrophysics(; aerosol, vapor_excess=PrognosticVaporExcess())

    ρ₀ = surface_density(reference_state)
    qᵛ⁺ˡ₀ = saturation_specific_humidity(θ₀, ρ₀, constants, PlanarLiquidSurface())
    bcs = NamedTuple(name => FieldBoundaryConditions(bottom=ValueBoundaryCondition(0))
                     for name in prognostic_field_names(microphysics))
    bcs = merge(bcs, (; ρθ = FieldBoundaryConditions(bottom=ValueBoundaryCondition(ρ₀ * θ₀)),
                        ρqᵗ = FieldBoundaryConditions(bottom=ValueBoundaryCondition(ρ₀ * ℋ₀ * qᵛ⁺ˡ₀)),
                        ρδqᵛ⁺ˡ = FieldBoundaryConditions(bottom=ValueBoundaryCondition(ρ₀ * (ℋ₀ - 1) * qᵛ⁺ˡ₀)),
                        ρnᵃ = FieldBoundaryConditions(bottom=ValueBoundaryCondition(ρ₀ * nᵃ₀)),
                        w = FieldBoundaryConditions(bottom=NormalFlowBoundaryCondition(W₀),
                                                    top=NormalFlowBoundaryCondition(W₀))))

    weno = WENO(order=5)
    nonnegative_weno = WENO(order=5, bounds=(0.0, 1e30))
    signed_scalars = (:ρθ, :ρδqᵛ⁺ˡ)
    scalar_advection = NamedTuple(name => ifelse(name in signed_scalars, weno, nonnegative_weno)
                                  for name in (:ρθ, :ρqᵛ, prognostic_field_names(microphysics)...))

    model = AtmosphereModel(grid; dynamics, microphysics, boundary_conditions=bcs,
                            momentum_advection=weno, scalar_advection, thermodynamic_constants=constants)
    set!(model; θ=θᵢ, ℋ=ℋ₀, w=W₀)
    μ = model.microphysical_fields
    set!(model; ρδqᵛ⁺ˡ = reference_state.density * (μ.qᵛ - SaturationSpecificHumidity(model)))

    names = (:ρqᶜˡ, :ρnᶜˡ, :ρqʳ, :ρnʳ, :ρqⁱ, :ρnⁱ, :ρqᶠ, :ρbᶠ, :ρqʷⁱ, :ρnᵃ)
    minima = Dict(name => Inf for name in names)
    maxima = Dict(name => -Inf for name in names)
    for _ in 1:600
        time_step!(model, 2)
        for name in names
            minima[name] = min(minima[name], minimum(getproperty(μ, name)))
            maxima[name] = max(maxima[name], maximum(getproperty(μ, name)))
        end
    end

    @test maximum(μ.ρqᶜˡ) > 0
    # Non-negative to the rounding of the largest value: on a GPU, whose fused multiply-adds round differently, the
    # cloud droplet number reaches -6e-21 m⁻³ where its sinks remove all of it
    @test all(minima[name] ≥ -eps(Float64) * maxima[name] for name in names)
    @test minimum(model.moisture_density) > 0
end

#####
##### The coupled rain / ice / coating budgets admit their withdrawals
#####
##### Rain is credited with the shedding and melting of ice, which the ice and coating budgets
##### reduce afterwards. The gridless rates, applied over `sink_limiting_timescale`, must still
##### leave every water species non-negative and conserve total water.
#####

function gridless_p3_parcel(p3, constants, T, p, qᵛ, qᶜˡ, qʳ, qⁱ, qʷⁱ, qᶠ, nʳ, nⁱ, ρᶠ)
    FT = typeof(T)
    q = MoistureMassFractions(qᵛ, qᶜˡ + qʳ + qʷⁱ, qⁱ)
    𝒰 = with_temperature(LiquidIcePotentialTemperatureState(zero(FT), q, FT(1e5), p), T, constants)
    ρ = density(𝒰, constants)
    z = zero(FT)
    ℳ = P3MicrophysicalState(qᶜˡ, FT(p3.cloud.number_concentration) / ρ, qʳ, nʳ, qⁱ, nⁱ,
                             qᶠ, qᶠ / ρᶠ, qʷⁱ, z, z, z)
    return ρ, 𝒰, ℳ
end

# The water species after the gridless rates act for `sink_limiting_timescale`.
function gridless_water_update(p3, constants, T, p, qᵛ, qᶜˡ, qʳ, qⁱ, qʷⁱ, qᶠ, nʳ, nⁱ, ρᶠ)
    ρ, 𝒰, ℳ = gridless_p3_parcel(p3, constants, T, p, qᵛ, qᶜˡ, qʳ, qⁱ, qʷⁱ, qᶠ, nʳ, nⁱ, ρᶠ)
    rates = compute_p3_process_rates(p3, ρ, ℳ, 𝒰, constants)
    parameters = p3.process_rates
    Δt = parameters.sink_limiting_timescale
    tendencies = (PPP.tendency_ρqᵛ(rates, ρ), PPP.tendency_ρqᶜˡ(rates, ρ),
                  PPP.tendency_ρqʳ(rates, ρ, parameters), PPP.tendency_ρqⁱ(rates, ρ),
                  PPP.tendency_ρqʷⁱ(rates, ρ, parameters))
    return (qᵛ, qᶜˡ, qʳ, qⁱ, qʷⁱ) .+ (Δt / ρ) .* tendencies
end

@testset "Coupled P3 donor budgets do not overdraw rain [$FT]" for FT in (Float32, Float64)
    constants = ThermodynamicConstants(FT)
    p3 = PredictedParticlePropertiesMicrophysics(FT)
    long_interval = PredictedParticlePropertiesMicrophysics(FT;
        process_rates = PPP.ProcessRate(FT; thermodynamic_constants = constants, sink_limiting_timescale = 100))

    # Melting, rimed ice with a thick liquid coating just below freezing, whose shedding
    # is credited to rain before the coating budget cuts it.
    cases = ((p3, FT.((273.1, 80000, 1.2e-4, 0, 1.5e-4, 0.014, 0.0032, 0.0052, 5.6, 17000, 700))),
             (long_interval, FT.((270, 93000, 4.6e-4, 1e-11, 3.7e-4, 0.0075, 0.0023, 0.0064, 72, 26000, 330))))

    @testset "single interval" for (scheme, state) in cases
        T, p, qᵛ, qᶜˡ, qʳ, qⁱ, qʷⁱ, qᶠ, nʳ, nⁱ, ρᶠ = state
        before = (qᵛ, qᶜˡ, qʳ, qⁱ, qʷⁱ)
        after = gridless_water_update(scheme, constants, state...)
        tolerance = 100 * eps(FT) * sum(before)
        @test all(after .≥ -tolerance)
        @test abs(sum(after) - sum(before)) ≤ tolerance
    end

    # Successive intervals of the parcel, each starting from the water the last one left.
    @testset "successive intervals" begin
        T, p, qᵛ, qᶜˡ, qʳ, qⁱ, qʷⁱ, qᶠ, nʳ, nⁱ, ρᶠ = last(first(cases))
        water = (qᵛ, qᶜˡ, qʳ, qⁱ, qʷⁱ)
        total = sum(water)
        tolerance = 100 * eps(FT) * total
        for _ in 1:3
            qᵛ, qᶜˡ, qʳ, qⁱ, qʷⁱ = max.(water, zero(FT))
            water = gridless_water_update(p3, constants, T, p, qᵛ, qᶜˡ, qʳ, qⁱ, qʷⁱ, min(qᶠ, qⁱ), nʳ, nⁱ, ρᶠ)
            @test all(water .≥ -tolerance)
            @test abs(sum(water) - total) ≤ tolerance
        end
    end
end

#####
##### A multistage update keeps the rime within the dry ice
#####
##### Fully rimed ice in air supersaturated with respect to ice, warmed through freezing. The
##### first stages grow pristine ice by deposition, so the later stages see a rime fraction below
##### one, while every stage restarts from the fully rimed state at the start of the time step.
#####

@testset "Multistage P3 update keeps rime within dry ice [$FT]" for FT in (Float32, Float64)
    p3 = PredictedParticlePropertiesMicrophysics(FT)
    constants = ThermodynamicConstants(FT)
    ρ, T₀, qⁱ = FT(1.2), FT(272.5), FT(0.001)
    qᵛ = FT(1.05) * saturation_specific_humidity(T₀, ρ, constants, PlanarIceSurface())
    z = zero(FT)
    start = ρ .* (qᵛ, z, z, z, qⁱ, FT(1e5), qⁱ, qⁱ / 400, z)
    reference = LiquidIceDensityState(z, MoistureMassFractions(qᵛ, z, qⁱ), FT(1e5), ρ)
    θ₀ = with_temperature(reference, T₀, constants).potential_temperature
    initial = one_cell_fields(start)
    G = one_cell_fields(map(zero, start))
    Δt = FT(60)
    current = start
    θ = θ₀

    # The Wicker-Skamarock stages restart from the state at the start of the time step, and each
    # sees the state at the end of the stage before it, warmed at 1 K per minute.
    for (n, β) in enumerate((1//3, 1//2, 1))
        δ = FT(β * Δt)
        stage = StageStart(initial, one_cell_fields(current), n > 1, δ)
        qᵛ, qᶜˡ, qʳ, nʳ, qⁱ, nⁱ, qᶠ, bᶠ, qʷⁱ = current ./ ρ
        rime = PPP.consistent_rime_state(p3, qⁱ, qᶠ, bᶠ)
        ℳ = P3MicrophysicalState(qᶜˡ, FT(p3.cloud.number_concentration), qʳ, nʳ, qⁱ, nⁱ,
                                 rime.qᶠ, rime.bᶠ, qʷⁱ, z, z, z)
        𝒰 = LiquidIceDensityState(θ, MoistureMassFractions(qᵛ, qᶜˡ + qʳ + qʷⁱ, qⁱ), FT(1e5), ρ)
        properties = PPP.p3_process_properties(p3, ρ, ℳ)
        rates = compute_p3_process_rates(p3, ρ, ℳ, 𝒰, constants, properties,
                                         temperature(𝒰, constants), z, z,
                                         nothing, PPP.GridLiquidRelaxationStage(1, 1, 1, G, stage))
        φ = PPP.p3_sink_fractions(1, 1, 1, G, stage, p3, ρ, ℳ, properties, rates)
        rates = PPP.patankar_limited_rates(rates, φ)
        result = PPP.p3_tendencies(p3, ρ, ℳ, properties, rates)
        relaxations = PPP.p3_number_relaxations(1, 1, 1, G, stage, p3, ρ, ℳ, properties, rates, result)
        limits = PPP.p3_rime_limits(1, 1, 1, G, stage, result)
        Gᵖ = (result.tendency_ρqᵛ, result.tendency_ρqᶜˡ, result.tendency_ρqʳ,
              result.tendency_ρnʳ + relaxations.rain, result.tendency_ρqⁱ,
              result.tendency_ρnⁱ + relaxations.ice, result.tendency_ρqᶠ + limits.mass,
              result.tendency_ρbᶠ + limits.volume, result.tendency_ρqʷⁱ)
        current = start .+ δ .* Gᵖ
        θ = θ₀ + δ / 60

        tolerance = 10 * eps(FT) * current[5]
        @test current[7] ≤ current[5] + tolerance
        @test current[8] ≥ 0
        water = sum(current[m] for m in (1, 2, 3, 5, 9))
        @test water ≈ sum(start[m] for m in (1, 2, 3, 5, 9)) rtol = 100 * eps(FT)
    end
end

# Exercise the tendency write, including its rounding, before advancing the stage.
function rime_stage_write(stage, transport, ice_rate, rime_rate)
    FT = typeof(stage.Δt)
    z = zero(FT)
    p3 = PredictedParticlePropertiesMicrophysics(FT)
    G = merge(one_cell_fields(ntuple(_ -> z, 9)), deepcopy(transport))
    result = PPP.P3TendencyResult(z, z, z, z, ice_rate, z, rime_rate, rime_rate / 512, z, z, -ice_rate, z)
    limits = PPP.p3_rime_limits(1, 1, 1, G, stage, result)
    PPP.add_p3_tendencies!(G, 1, 1, 1, nothing, p3, result, (; rain=z, ice=z), limits)
    @test G.ρqⁱ[1] == transport.ρqⁱ[1] + ice_rate
    @test G.ρqᵛ[1] == -ice_rate
    ice = stage_start_value(1, 1, 1, stage, Val(:ρqⁱ)) + stage.Δt * G.ρqⁱ[1]
    rime = stage_start_value(1, 1, 1, stage, Val(:ρqᶠ)) + stage.Δt * G.ρqᶠ[1]
    volume = stage_start_value(1, 1, 1, stage, Val(:ρbᶠ)) + stage.Δt * G.ρbᶠ[1]
    return (; ice, rime, volume, limits)
end

rime_fields(ice, rime) = (; ρqⁱ = fill(ice, 1, 1, 1), ρqᶠ = fill(rime, 1, 1, 1), ρbᶠ = fill(rime / 512, 1, 1, 1))

@testset "Fully rimed receiver on the first SSPRK3 stage" begin
    # Bounded WENO5 transport into a fully rimed cell and a common sublimation sink (AEFS-1881).
    # Each row gives the opening density, ice and rime transport rates, and sublimation rate.
    cases = (
        (0.00006300000000000001, 7.686681399770514e-7, 7.686681399770514e-7, 0.000005948602483014261), # eqRise
        (0.000012, 8.343947581764338e-9, 8.343947581764338e-9, 0.0000010933868889337234), # eqReverse
        (0.00006300000000000001, 7.765796985701814e-7, 7.686681399770514e-7, 0.000005950806438599448), # near
        (0.00006300000000000001, 7.88554669320262e-7, 7.686681399770514e-7, 0.000005954139578653821), # far
        (0.00006300000000000001, 7.072851566315431e-7, 7.686681399770514e-7, 0.0000059314530003948305), # rise
        (0.000012, 7.089551473230518e-7, 7.501656414429185e-7, 0.0000012), # fall
        (0.000012, 1.8661327424013246e-9, 8.343947581764338e-9, 0.0000010914640685786895), # reverse
        (0.00006300000000000001, 0.0000013252331007758437, 0.0000013722146516839222, 8.387677461426255e-7), # sparse
    )

    for (opening, ice, rime, loss) in cases
        stage = StageStart(nothing, rime_fields(opening, opening), false, 6.0)
        G = rime_fields(ice, rime)
        written = rime_stage_write(stage, G, -loss, -loss)
        @test written.rime == min(written.ice, opening + stage.Δt * (rime - loss))
        @test written.volume ≈ written.rime / 512
        if rime ≤ ice
            @test iszero(written.limits.mass)
            @test iszero(written.limits.volume)
        end
    end
end

@testset "Unrimed ice export on the last acoustic RK3 stage [$FT]" for FT in (Float32, Float64)
    # The stage restarts empty even though the intermediate state contains pristine ice.
    # Common freezing supplies both moments. Only deposition can cover the export (AEFS-1882).
    initial = rime_fields(zero(FT), zero(FT))
    current = rime_fields(FT(4e-8), FT(3e-8))
    stage = StageStart(initial, current, true, one(FT))
    G = rime_fields(FT(-1.82e-9), FT(-1.8e-9))
    freezing = FT(3.6e-8)
    threshold = G.ρqᶠ[1] - G.ρqⁱ[1]
    for deposition in (zero(FT), threshold, 2 * threshold)
        written = rime_stage_write(stage, G, freezing + deposition, freezing)
        @test 0 < written.rime == min(written.ice, G.ρqᶠ[1] + freezing)
        @test written.volume ≈ written.rime / 512
        if written.ice ≥ G.ρqᶠ[1] + freezing
            @test iszero(written.limits.mass)
            @test iszero(written.limits.volume)
        end
    end
end

@testset "Rounded rime bound and separate transport [$FT]" for FT in (Float32, Float64)
    z = zero(FT)
    empty = rime_fields(z, z)
    stage = StageStart(nothing, empty, false, one(FT))
    # Adding a rounded difference back to the larger rate need not recover the smaller one.
    written = rime_stage_write(stage, rime_fields(FT(1e-10), FT(1e-7)), z, z)
    @test written.rime == written.ice
    @test written.volume ≈ written.rime / 512

    # The stepper adds this transport separately. Only the correction belongs in G.
    separate = rime_fields(FT(1), FT(2))
    stage = StageStart(nothing, empty, false, one(FT), separate)
    written = rime_stage_write(stage, empty, FT(3), FT(3))
    @test written.rime + separate.ρqᶠ[1] == written.ice + separate.ρqⁱ[1] == FT(4)
    @test written.volume + separate.ρbᶠ[1] ≈ FT(4) / 512
end

@testset "Rime limits before the stage interval is known" begin
    empty = rime_fields(0.0, 0.0)
    for Δt in (0.0, Inf, NaN)
        stage = StageStart(nothing, empty, false, Δt)
        result = (; tendency_ρqⁱ = 0.0, tendency_ρqᶠ = -1.0, tendency_ρbᶠ = -1 / 512)
        limits = PPP.p3_rime_limits(1, 1, 1, empty, stage, result)
        @test iszero(limits.mass)
        @test iszero(limits.volume)
        @test limits.mass_tendency == -1.0
    end
end
