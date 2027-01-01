include(joinpath(@__DIR__, "setup.jl"))

using Breeze
using Breeze.AtmosphereModels: microphysical_tendency
using Breeze.Microphysics: thermodynamic_adjustment_factor, ice_thermodynamic_adjustment_factor
using Breeze.Solvers: NewtonSolver
using Breeze.Thermodynamics: LiquidIcePotentialTemperatureState, LiquidIceDensityState,
                             StaticEnergyState, MoistureMassFractions, PlanarLiquidSurface,
                             PlanarIceSurface, density, temperature, with_moisture, with_temperature,
                             saturation_specific_humidity
using CloudMicrophysics
using Test

BreezeCloudMicrophysicsExt = Base.get_extension(Breeze, :BreezeCloudMicrophysicsExt)
using .BreezeCloudMicrophysicsExt: OneMomentCloudMicrophysics, TwoMomentCloudMicrophysics,
                                   WarmPhaseOneMomentState, MixedPhaseOneMomentState,
                                   WarmPhaseTwoMomentState, two_moment_cloud_microphysics_categories

@testset "Cloud relaxation follows the thermodynamic constraint [$FT]" for FT in all_float_types()
    constants = ThermodynamicConstants(FT)
    τ = FT(10)
    active = ConstantRateCondensateFormation(inv(τ))
    inactive = ConstantRateCondensateFormation(zero(FT))
    warm_state = WarmPhaseOneMomentState(zero(FT), zero(FT), zero(FT))
    mixed_state = MixedPhaseOneMomentState(zero(FT), zero(FT), zero(FT), zero(FT), zero(FT))
    two_moment_state = WarmPhaseTwoMomentState(zero(FT), zero(FT), zero(FT), zero(FT), zero(FT),
                                               (; u=zero(FT), v=zero(FT), w=zero(FT)))

    # `(wˡ, wⁱ)` routes condensate formed from vapor into liquid or ice.
    for (surface, phase, (wˡ, wⁱ), T, qᵛ) in
        ((PlanarLiquidSurface(), Val(:ρqᶜˡ), (1, 0), FT(300), FT(0.025)),
         (PlanarIceSurface(), Val(:ρqᶜⁱ), (0, 1), FT(260), FT(0.003)))

        # No initial condensate or precipitation, and only one active phase-change process.
        if surface isa PlanarLiquidSurface
            cloud_formation = NonEquilibriumCloudFormation(active)
            warm = OneMomentCloudMicrophysics(FT; cloud_formation)
            mixed = OneMomentCloudMicrophysics(FT; cloud_formation=NonEquilibriumCloudFormation(active, inactive))
            categories = two_moment_cloud_microphysics_categories(FT; aerosol_activation=nothing)
            two_moment = TwoMomentCloudMicrophysics(FT; cloud_formation, categories)
            cases = (("warm 1M", warm, warm_state), ("mixed 1M liquid", mixed, mixed_state),
                     ("warm 2M", two_moment, two_moment_state))
        else
            mixed = OneMomentCloudMicrophysics(FT; cloud_formation=NonEquilibriumCloudFormation(inactive, active))
            cases = (("mixed 1M ice", mixed, mixed_state),)
        end

        q = MoistureMassFractions(qᵛ, zero(FT), zero(FT))
        formed(δq) = MoistureMassFractions(qᵛ - δq, wˡ * δq, wⁱ * δq)
        𝒰ᵖ = with_temperature(LiquidIcePotentialTemperatureState(zero(FT), q, FT(1e5), FT(1e5)), T, constants)
        𝒰ˢ = with_temperature(StaticEnergyState(zero(FT), q, zero(FT), FT(1e5)), T, constants)
        𝒰ᵈ = with_temperature(LiquidIceDensityState(zero(FT), q, FT(1e5), density(𝒰ᵖ, constants)), T, constants)

        @testset "$name / $(nameof(typeof(𝒰)))" for (name, microphysics, ℳ) in cases, 𝒰 in (𝒰ᵖ, 𝒰ˢ, 𝒰ᵈ)
            qᵛ⁺ = saturation_specific_humidity(𝒰, constants, surface)

            # ξ = 1 + dqᵛ⁺/dqᶜ relaxes the supersaturation over τ. Forming condensate at the actual
            # state's conserved variables selects fixed pressure or fixed density, and includes
            # the latent heating and, at fixed pressure, the drop in the mixture gas constant.
            δ = FT === Float64 ? FT(1e-6) : FT(5e-4)
            𝒰ᶜ⁺ = with_moisture(𝒰, formed(δ))
            𝒰ᶜ⁻ = with_moisture(𝒰, formed(-δ))
            dqᵛ⁺_dqᶜ = (saturation_specific_humidity(𝒰ᶜ⁺, constants, surface) -
                        saturation_specific_humidity(𝒰ᶜ⁻, constants, surface)) / 2δ
            ξ = 1 + dqᵛ⁺_dqᶜ

            expected = (qᵛ - qᵛ⁺) / (ξ * τ)
            ρ = density(𝒰, constants)
            rate = @inferred microphysical_tendency(microphysics, phase, ρ, ℳ, 𝒰, constants)
            vapor = @inferred microphysical_tendency(microphysics, Val(:ρqᵛ), ρ, ℳ, 𝒰, constants)

            @test expected > 0
            @test rate / ρ ≈ expected rtol=(FT === Float64 ? 1e-7 : 2e-3)
            @test vapor ≈ -rate
        end
    end
end

@testset "Relaxation with existing condensate [$FT]" for FT in all_float_types()
    constants = ThermodynamicConstants(FT)
    δ = FT === Float64 ? FT(1e-6) : FT(1e-4)
    tolerance = FT === Float64 ? 1e-7 : 5e-4

    for (surface, adjustment_factor, (wˡ, wⁱ), T, qᵛ) in
        ((PlanarLiquidSurface(), thermodynamic_adjustment_factor, (1, 0), FT(300), FT(0.025)),
         (PlanarIceSurface(), ice_thermodynamic_adjustment_factor, (0, 1), FT(260), FT(0.003)))

        # The density state with the converged and the non-iterated temperature inversion, and the
        # reference-pressure state.
        states(q, κ̂) = (("Newton density", LiquidIceDensityState(FT(0), q, FT(1e5), FT(1.2), NewtonSolver(FT), κ̂)),
                        ("closed-form density", LiquidIceDensityState(FT(0), q, FT(1e5), FT(1.2), nothing, κ̂)),
                        ("reference pressure", LiquidIcePotentialTemperatureState(FT(0), q, FT(1e5), FT(1e5), κ̂)))

        @testset "$(typeof(surface)), $(typeof(κ̂)), $label, qˡ=$qˡ, qⁱ=$qⁱ" for
            κ̂ in (VaporEquivalentExponent(), DryExponent()),
            (qˡ, qⁱ) in ((FT(0), FT(0)), (FT(0.01), FT(0)), (FT(0), FT(0.01)), (FT(0.005), FT(0.005))),
            (label, 𝒰₀) in states(MoistureMassFractions(qᵛ, qˡ, qⁱ), κ̂)

            𝒰 = with_temperature(𝒰₀, T, constants)
            T₀ = temperature(𝒰, constants)
            qᵛ⁺ = saturation_specific_humidity(𝒰, constants, surface)

            # Form condensate at the state's conserved variables and fixed total water. This
            # differentiates the full saturation response, including the latent heating, the
            # temperature solver, and the drop in the mixture gas constant at fixed pressure.
            q⁺ = MoistureMassFractions(qᵛ - δ, qˡ + wˡ * δ, qⁱ + wⁱ * δ)
            q⁻ = MoistureMassFractions(qᵛ + δ, qˡ - wˡ * δ, qⁱ - wⁱ * δ)
            𝒰⁺ = with_moisture(𝒰, q⁺)
            𝒰⁻ = with_moisture(𝒰, q⁻)
            dqᵛ⁺_dqᶜ = (saturation_specific_humidity(𝒰⁺, constants, surface) -
                        saturation_specific_humidity(𝒰⁻, constants, surface)) / 2δ
            ξ = @inferred adjustment_factor(qᵛ⁺, T₀, 𝒰, constants)

            @test ξ ≈ 1 + dqᵛ⁺_dqᶜ rtol=tolerance
        end
    end
end

#####
##### Implicit relaxation over a stage (the non-equilibrium one-moment schemes on the grid)
#####

using Breeze.AtmosphereModels: StageStart
using Breeze.Microphysics: two_phase_adjustment_factors, implicit_condensation_rate,
                           implicit_condensation_deposition_rates, condensation_rate, deposition_rate
using .BreezeCloudMicrophysicsExt: CellStageBudget, TimescaleSinkBudget, fused_tendencies, sequential_sink_fractions,
                                   cloud_vapor_exchange_rates, cloud_liquid_freezing_rate,
                                   homogeneous_condensation_temperature, ice_relaxation_timescale,
                                   TemperatureDependentIceFormation

specific_water(𝒰, ℳ::MixedPhaseOneMomentState) = (𝒰.moisture_mass_fractions.vapor, ℳ.qᶜˡ, ℳ.qᶜⁱ, ℳ.qʳ, ℳ.qˢⁿ)
specific_water(𝒰, ℳ::WarmPhaseOneMomentState) = (𝒰.moisture_mass_fractions.vapor, ℳ.qᶜˡ, ℳ.qʳ)
water_names(::MixedPhaseOneMomentState) = (:ρqᵛ, :ρqᶜˡ, :ρqᶜⁱ, :ρqʳ, :ρqˢⁿ)
water_names(::WarmPhaseOneMomentState) = (:ρqᵛ, :ρqᶜˡ, :ρqʳ)

# The tendencies of the water densities of one cell over a stage of length `Δt` that starts from
# the current state, with no other tendency: what the grid kernel computes.
function stage_budget(microphysics, 𝒰, ℳ, constants, Δt)
    ρ = density(𝒰, constants)
    fields = NamedTuple{water_names(ℳ)}(map(q -> fill(ρ * q, 1, 1, 1), specific_water(𝒰, ℳ)))
    return CellStageBudget(1, 1, 1, map(zero, fields), StageStart(fields, fields, false, Δt), microphysics.categories.τⁿᵘᵐ)
end

stage_tendencies(microphysics, 𝒰, ℳ, constants, Δt) =
    fused_tendencies(microphysics, density(𝒰, constants), ℳ, 𝒰, constants, stage_budget(microphysics, 𝒰, ℳ, constants, Δt))

# The cell after the stage: the conserved thermodynamic variable and the density are unchanged.
function after_stage(𝒰, ℳ::MixedPhaseOneMomentState, G, ρ, Δt)
    qᵛ, qᶜˡ, qᶜⁱ, qʳ, qˢⁿ = specific_water(𝒰, ℳ) .+ Δt .* values(G) ./ ρ
    return with_moisture(𝒰, MoistureMassFractions(qᵛ, qᶜˡ + qʳ, qᶜⁱ + qˢⁿ)), MixedPhaseOneMomentState(qᶜˡ, qᶜⁱ, qʳ, qˢⁿ, ℳ.w)
end

function after_stage(𝒰, ℳ::WarmPhaseOneMomentState, G, ρ, Δt)
    qᵛ, qᶜˡ, qʳ = specific_water(𝒰, ℳ) .+ Δt .* values(G) ./ ρ
    return with_moisture(𝒰, MoistureMassFractions(qᵛ, qᶜˡ + qʳ, zero(qᵛ))), WarmPhaseOneMomentState(qᶜˡ, qʳ, ℳ.w)
end

function advance(microphysics, 𝒰, ℳ, constants, Δt, steps)
    ρ = density(𝒰, constants)
    for _ in 1:steps
        𝒰, ℳ = after_stage(𝒰, ℳ, stage_tendencies(microphysics, 𝒰, ℳ, constants, Δt), ρ, Δt)
    end
    return 𝒰, ℳ
end

vapor_excess(𝒰, constants, surface) = 𝒰.moisture_mass_fractions.vapor - saturation_specific_humidity(𝒰, constants, surface)

# A cell at temperature `T` whose vapor is `1 + S` times saturation over `surface`
function cell_state(FT, T, S, surface, constants; qᶜˡ=0, qᶜⁱ=0, density_state=false)
    q = MoistureMassFractions(FT(1e-3), FT(qᶜˡ), FT(qᶜⁱ))
    𝒰 = with_temperature(LiquidIcePotentialTemperatureState(zero(FT), q, FT(1e5), FT(7e4)), FT(T), constants)
    # The saturation specific humidity depends on the vapor through the density: iterate
    for _ in 1:8
        qᵛ = (1 + FT(S)) * saturation_specific_humidity(𝒰, constants, surface)
        q = MoistureMassFractions(qᵛ, FT(qᶜˡ), FT(qᶜⁱ))
        𝒰 = with_temperature(with_moisture(𝒰, q), FT(T), constants)
    end
    density_state || return 𝒰
    return with_temperature(LiquidIceDensityState(zero(FT), q, FT(1e5), density(𝒰, constants)), FT(T), constants)
end

@testset "Responses of saturation over one phase to forming the other [$FT]" for FT in test_float_types()
    constants = ThermodynamicConstants(FT)
    δ = FT === Float64 ? FT(1e-6) : FT(1e-4)
    tolerance = FT === Float64 ? 1e-7 : 5e-4
    T, qᵛ = FT(255), FT(0.002)
    q = MoistureMassFractions(qᵛ, FT(2e-4), FT(1e-4))
    states = (LiquidIcePotentialTemperatureState(FT(0), q, FT(1e5), FT(6e4)),
              LiquidIceDensityState(FT(0), q, FT(1e5), FT(0.8), NewtonSolver(FT)),
              LiquidIceDensityState(FT(0), q, FT(1e5), FT(0.8), nothing))

    @testset "$(nameof(typeof(𝒰₀)))" for 𝒰₀ in states
        𝒰 = with_temperature(𝒰₀, T, constants)
        T₀ = temperature(𝒰, constants)
        saturation(𝒰, surface) = saturation_specific_humidity(𝒰, constants, surface)
        formed(wˡ, wⁱ, δ) = with_moisture(𝒰, MoistureMassFractions(qᵛ - δ, q.liquid + wˡ * δ, q.ice + wⁱ * δ))
        response(surface, wˡ, wⁱ) = 1 + (saturation(formed(wˡ, wⁱ, δ), surface) - saturation(formed(wˡ, wⁱ, -δ), surface)) / 2δ

        ξ = @inferred two_phase_adjustment_factors(saturation(𝒰, PlanarLiquidSurface()), saturation(𝒰, PlanarIceSurface()), T₀, 𝒰, constants)
        @test ξ.ξˡˡ ≈ response(PlanarLiquidSurface(), 1, 0) rtol=tolerance
        @test ξ.ξˡⁱ ≈ response(PlanarLiquidSurface(), 0, 1) rtol=tolerance
        @test ξ.ξⁱˡ ≈ response(PlanarIceSurface(), 1, 0) rtol=tolerance
        @test ξ.ξⁱⁱ ≈ response(PlanarIceSurface(), 0, 1) rtol=tolerance
        @test ξ.ξˡˡ == thermodynamic_adjustment_factor(saturation(𝒰, PlanarLiquidSurface()), T₀, 𝒰, constants)
        @test ξ.ξⁱⁱ == ice_thermodynamic_adjustment_factor(saturation(𝒰, PlanarIceSurface()), T₀, 𝒰, constants)
    end
end

@testset "Backward-Euler relaxation rates [$FT]" for FT in test_float_types()
    constants = ThermodynamicConstants(FT)
    τ = FT(10)
    ω = 1 / τ
    𝒰 = cell_state(FT, 258, 0, PlanarLiquidSurface(), constants)
    T = temperature(𝒰, constants)
    qᵛ⁺ˡ = saturation_specific_humidity(𝒰, constants, PlanarLiquidSurface())
    qᵛ⁺ⁱ = saturation_specific_humidity(𝒰, constants, PlanarIceSurface())
    ξ = two_phase_adjustment_factors(qᵛ⁺ˡ, qᵛ⁺ⁱ, T, 𝒰, constants)
    scale = qᵛ⁺ˡ / 100

    # One phase: the explicit rate at Δt = 0, and the steady excess A τ in steady forcing for any Δt
    for x in (scale, -scale), c in (FT(0), scale / 10, 10 * scale)
        @test implicit_condensation_rate(x, c, ξ.ξˡˡ, ω, zero(FT)) ≈ max(x, -c) / (ξ.ξˡˡ * τ)
        @test condensation_rate(qᵛ⁺ˡ + x, qᵛ⁺ˡ, c, T, 𝒰, τ, constants) ≈ max(x, -c) / (ξ.ξˡˡ * τ)
    end
    A = scale / 100
    for Δt in τ .* FT.((0.01, 1, 100))
        @test ξ.ξˡˡ * @inferred(implicit_condensation_rate(A * τ + Δt * A, zero(FT), ξ.ξˡˡ, ω, Δt)) ≈ A
    end

    # Two phases: each bound, the backward-Euler equation of every phase that is not at a bound,
    # and the vapor never past the saturation it is relaxed toward, for Δt / τ from 0.01 to 100.
    # The end-of-stage excess is that of the linear response the rates are built on.
    limited = ξ.ξˡˡ * ξ.ξⁱⁱ / ξ.ξⁱˡ
    ξˡⁱ = min(ξ.ξˡⁱ, limited)
    tolerance = 50 * eps(FT) * scale
    for Δt in τ .* FT.((0, 0.01, 0.1, 1, 10, 100)), xˡ in (2scale, scale / 2, -scale / 2, -2scale), Δx in (FT(0), scale, 3scale),
        c̃ˡ in (FT(0), scale / 20, 10 * scale), c̃ⁱ in (FT(0), scale / 20, 10 * scale), ωⁱ in (ω, ω / 100, zero(FT)),
        liquid_grows in (true, false), ice_grows in (true, false)

        xⁱ = xˡ + Δx   # saturation over ice is below that over liquid
        Sˡ, Sⁱ = @inferred implicit_condensation_deposition_rates(xˡ, xⁱ, c̃ˡ, c̃ⁱ, ξ, ω, ωⁱ, Δt, liquid_grows, ice_grows)
        @test Sˡ isa FT && Sⁱ isa FT

        # No more evaporation or sublimation than the stage has, and no growth of a phase that cannot grow
        @test c̃ˡ + Δt * Sˡ ≥ 0
        @test c̃ⁱ + Δt * Sⁱ ≥ 0
        @test liquid_grows || Sˡ ≤ 0
        @test ice_grows || Sⁱ ≤ 0

        # The excess that the stage ends with
        xˡ⁺ = xˡ - Δt * (ξ.ξˡˡ * Sˡ + ξˡⁱ * Sⁱ)
        xⁱ⁺ = xⁱ - Δt * (ξ.ξⁱˡ * Sˡ + ξ.ξⁱⁱ * Sⁱ)
        Sˡ⁻ = -c̃ˡ * ω / (ξ.ξˡˡ + ω * Δt)
        Sⁱ⁻ = -c̃ⁱ * ωⁱ / (ξ.ξⁱⁱ + ωⁱ * Δt)
        liquid_free = (Sˡ > Sˡ⁻) & (liquid_grows | (Sˡ < 0))
        ice_free = (Sⁱ > Sⁱ⁻) & (ice_grows | (Sⁱ < 0))
        liquid_free && @test ξ.ξˡˡ * τ * Sˡ ≈ xˡ⁺ atol=tolerance
        ice_free && ωⁱ > 0 && @test ξ.ξⁱⁱ * Sⁱ ≈ ωⁱ * xⁱ⁺ atol=tolerance * ωⁱ
        # A phase held at a bound would otherwise go further
        liquid_free || Sˡ == 0 || @test ξ.ξˡˡ * τ * Sˡ ≥ xˡ⁺ - tolerance
        ice_free || Sⁱ == 0 || @test ξ.ξⁱⁱ * Sⁱ ≥ ωⁱ * (xⁱ⁺ - tolerance)

        # Vapor above both saturations stays at or above ice saturation, and vapor below both
        # stays at or below liquid saturation
        xˡ > 0 && @test xⁱ⁺ ≥ -tolerance
        xⁱ < 0 && @test xˡ⁺ ≤ tolerance

        if Δt == 0
            @test Sˡ ≈ clamp(xˡ, -c̃ˡ, liquid_grows ? FT(Inf) : FT(0)) / (ξ.ξˡˡ * τ)
            @test Sⁱ ≈ clamp(xⁱ, -c̃ⁱ, ice_grows ? FT(Inf) : FT(0)) * ωⁱ / ξ.ξⁱⁱ
        end
    end

    # Liquid saturated and ice supersaturated: the liquid evaporates within the stage while the
    # ice grows (Wegener–Bergeron–Findeisen), which two separate relaxations would not give
    Sˡ, Sⁱ = implicit_condensation_deposition_rates(zero(FT), qᵛ⁺ˡ - qᵛ⁺ⁱ, scale, zero(FT), ξ, ω, ω, 6τ, true, true)
    @test Sˡ < 0 < Sⁱ
    @test implicit_condensation_rate(zero(FT), scale, ξ.ξˡˡ, ω, 6τ) == 0
end

@testset "The two-phase rates solve each equation within its limits [$FT]" for FT in test_float_types()
    # Over a wide set (both signs of both excesses, independently; ω Δt from 0.01 to 1000; ice rate
    # from a hundredth to ten times the liquid rate; no to ample condensate; each phase allowed to
    # grow or not) each rate is the solution of its own backward-Euler equation given the other
    # rate, held within its limits: it solves the equation, or sits at a limit that the solution
    # lies beyond.
    constants = ThermodynamicConstants(FT)
    τ = FT(10)
    ω = 1 / τ
    𝒰 = cell_state(FT, 245, 0, PlanarLiquidSurface(), constants)
    T = temperature(𝒰, constants)
    qᵛ⁺ˡ = saturation_specific_humidity(𝒰, constants, PlanarLiquidSurface())
    qᵛ⁺ⁱ = saturation_specific_humidity(𝒰, constants, PlanarIceSurface())
    ξ = two_phase_adjustment_factors(qᵛ⁺ˡ, qᵛ⁺ⁱ, T, 𝒰, constants)
    ξˡⁱ = min(ξ.ξˡⁱ, ξ.ξˡˡ * ξ.ξⁱⁱ / ξ.ξⁱˡ)
    scale = qᵛ⁺ˡ / 100

    fraction(m, a) = m * a - floor(m * a)       # low-discrepancy sequences
    signed(u, v) = ifelse(u < 0.5, -1, 1) * scale * FT(10)^FT(-2 + 3v)
    condensate(u, v) = u < 0.2 ? zero(FT) : scale * FT(10)^FT(-3 + 5v)
    roots = sqrt.((2.0, 3.0, 5.0, 7.0, 11.0, 13.0, 17.0, 19.0, 23.0, 29.0, 31.0, 37.0))

    worst = zero(FT)
    limited = 0
    for m in 1:20000
        u = fraction.(m, roots)
        xˡ, xⁱ = signed(u[1], u[2]), signed(u[3], u[4])
        Δt = τ * FT(10)^FT(-2 + 5u[5])
        ωⁱ = ω * FT(10)^FT(-2 + 3u[6])
        c̃ˡ, c̃ⁱ = condensate(u[7], u[8]), condensate(u[9], u[10])
        liquid_grows, ice_grows = u[11] < 0.75, u[12] < 0.75

        Sˡ, Sⁱ = implicit_condensation_deposition_rates(xˡ, xⁱ, c̃ˡ, c̃ⁱ, ξ, ω, ωⁱ, Δt, liquid_grows, ice_grows)

        aˡ, aⁱ = ξ.ξˡˡ * (1 + ω * Δt), ξ.ξⁱⁱ * (1 + ωⁱ * Δt)
        bˡ, bⁱ = ω * Δt * ξˡⁱ, ωⁱ * Δt * ξ.ξⁱˡ
        Sˡ⁻, Sⁱ⁻ = -c̃ˡ * ω / (ξ.ξˡˡ + ω * Δt), -c̃ⁱ * ωⁱ / (ξ.ξⁱⁱ + ωⁱ * Δt)
        Sˡ⁺, Sⁱ⁺ = liquid_grows ? FT(Inf) : FT(0), ice_grows ? FT(Inf) : FT(0)
        ownˡ = clamp((ω * xˡ - bˡ * Sⁱ) / aˡ, Sˡ⁻, Sˡ⁺)
        ownⁱ = clamp((ωⁱ * xⁱ - bⁱ * Sˡ) / aⁱ, Sⁱ⁻, Sⁱ⁺)

        # Relative to the largest rate either equation could give
        rate = max(ω * abs(xˡ) / ξ.ξˡˡ, ωⁱ * abs(xⁱ) / ξ.ξⁱⁱ)
        worst = max(worst, abs(Sˡ - ownˡ) / rate, abs(Sⁱ - ownⁱ) / rate)
        limited += (Sˡ == Sˡ⁻) | (Sˡ == Sˡ⁺) | (Sⁱ == Sⁱ⁻) | (Sⁱ == Sⁱ⁺)
    end

    @info "Two-phase rates against their own equations [$FT]" worst limited
    # Rounding only (2 eps measured)
    @test worst < 100 * eps(FT)
    # Both kinds of solution are well represented
    @test 5000 < limited < 19000
end

@testset "The ice rate is continuous where its time scale changes [$FT]" for FT in test_float_types()
    # With the temperature-dependent ice formation the time scale of deposition (of the order of
    # an hour for this cell) differs from that of sublimation (10 s).
    # Vapor is scanned from below to above the point where cloud ice turns from sublimating to
    # growing on the vapor of evaporating liquid, over a stage of 60 s.
    constants = ThermodynamicConstants(FT)
    ice_formation = TemperatureDependentIceFormation(FT(1 / 10), (; T_freeze=FT(273.15)))
    scheme = OneMomentCloudMicrophysics(FT; cloud_formation=NonEquilibriumCloudFormation(ConstantRateCondensateFormation(FT(1 / 10)), ice_formation))
    @test scheme.cloud_formation.ice isa TemperatureDependentIceFormation
    categories = scheme.categories
    parameters = categories.parameters
    Tᶠ = categories.freezing_temperature
    ℳ = MixedPhaseOneMomentState(FT(2e-4), FT(1e-4), zero(FT), zero(FT), zero(FT))
    𝒰₀ = cell_state(FT, 250, 0, PlanarIceSurface(), constants; qᶜˡ=2e-4, qᶜⁱ=1e-4)
    qᵛ⁺ⁱ₀ = 𝒰₀.moisture_mass_fractions.vapor
    Δt = FT(60)

    function deposition(ℋ)
        q = MoistureMassFractions(FT(ℋ) * qᵛ⁺ⁱ₀, FT(2e-4), FT(1e-4))
        𝒰 = with_temperature(with_moisture(𝒰₀, q), FT(250), constants)
        T = temperature(𝒰, constants)
        qᵛ⁺ˡ = saturation_specific_humidity(𝒰, constants, PlanarLiquidSurface())
        qᵛ⁺ⁱ = saturation_specific_humidity(𝒰, constants, PlanarIceSurface())
        Tʰᵒᵐ = homogeneous_condensation_temperature(parameters.process_params.cloud_liquid_formation, T)
        budget = stage_budget(scheme, 𝒰, ℳ, constants, Δt)
        return cloud_vapor_exchange_rates(budget, zero(FT), zero(FT), scheme, density(𝒰, constants), ℳ, q.vapor,
                                          qᵛ⁺ˡ, qᵛ⁺ⁱ, T, Tᶠ, Tʰᵒᵐ, 𝒰, constants)[2]
    end

    T = temperature(𝒰₀, constants)
    τ⁻ = ice_relaxation_timescale(scheme.cloud_formation, categories, ℳ.qᶜⁱ, T, qᵛ⁺ⁱ₀ / 2, qᵛ⁺ⁱ₀)
    τ⁺ = ice_relaxation_timescale(scheme.cloud_formation, categories, ℳ.qᶜⁱ, T, 2qᵛ⁺ⁱ₀, qᵛ⁺ⁱ₀)
    @test !isapprox(τ⁻, τ⁺; rtol=0.5)

    scan(N) = [deposition(ℋ) for ℋ in range(0.5, 1.1, length=N + 1)]
    largest_step(N) = maximum(abs, diff(scan(N)))
    @test minimum(scan(600)) < 0 < maximum(scan(600))
    steps = (largest_step(600), largest_step(1200))
    @info "Ice rate across the change of time scale [$FT]" τ⁻ τ⁺ steps
    # A continuous rate: the largest change between neighbours halves when the spacing does
    @test steps[2] < 0.6 * steps[1]
end

@testset "Implicit cloud relaxation on the grid [$FT]" for FT in test_float_types()
    constants = ThermodynamicConstants(FT)
    τ = FT(10)
    formation = ConstantRateCondensateFormation(inv(τ))
    warm = OneMomentCloudMicrophysics(FT; cloud_formation=NonEquilibriumCloudFormation(formation))
    mixed = OneMomentCloudMicrophysics(FT; cloud_formation=NonEquilibriumCloudFormation(formation, formation))
    liquid, ice = PlanarLiquidSurface(), PlanarIceSurface()
    warm_cell(qᶜˡ, qʳ) = WarmPhaseOneMomentState(FT(qᶜˡ), FT(qʳ), zero(FT))
    mixed_cell(qᶜˡ, qᶜⁱ, qʳ, qˢⁿ) = MixedPhaseOneMomentState(FT(qᶜˡ), FT(qᶜⁱ), FT(qʳ), FT(qˢⁿ), zero(FT))
    ratios = FT.((0.01, 0.1, 1, 6, 10, 100))

    @testset "Short-step limit and unknown interval" begin
        cases = ((warm, cell_state(FT, 285, 0.005, liquid, constants), warm_cell(0, 0)),
                 (warm, cell_state(FT, 285, -0.005, liquid, constants; qᶜˡ=3e-4), warm_cell(3e-4, 0)),
                 (mixed, cell_state(FT, 258, 0.005, liquid, constants; qᶜˡ=2e-4, qᶜⁱ=1e-4), mixed_cell(2e-4, 1e-4, 0, 0)),
                 (mixed, cell_state(FT, 258, -0.01, ice, constants; qᶜˡ=2e-4, qᶜⁱ=1e-4), mixed_cell(2e-4, 1e-4, 0, 0)),
                 (mixed, cell_state(FT, 258, 0, liquid, constants; qᶜˡ=2e-4, qᶜⁱ=1e-4), mixed_cell(2e-4, 1e-4, 0, 0)))

        for (microphysics, 𝒰, ℳ) in cases
            ρ = density(𝒰, constants)
            gridless = fused_tendencies(microphysics, ρ, ℳ, 𝒰, constants, TimescaleSinkBudget(microphysics.categories.τⁿᵘᵐ))
            short = @inferred stage_tendencies(microphysics, 𝒰, ℳ, constants, τ / 100000)
            unknown = stage_tendencies(microphysics, 𝒰, ℳ, constants, FT(Inf))
            largest = maximum(abs, values(gridless))
            @test largest > 0
            for name in keys(gridless)
                @test short[name] ≈ gridless[name] atol=(FT === Float64 ? 2e-4 : 1e-3) * largest
                @test unknown[name] ≈ gridless[name] atol=4 * eps(FT) * largest
            end
        end
    end

    @testset "Vapor does not pass saturation for Δt/τ from 0.01 to 100 [density state: $density_state]" for density_state in (false, true)
        for Δt in τ .* ratios
            # Warm phase: condensation from supersaturated air, evaporation of ample cloud into subsaturated air
            for (S, qᶜˡ) in ((0.005, 0), (-0.005, 5e-4))
                𝒰 = cell_state(FT, 285, S, liquid, constants; qᶜˡ, density_state)
                ℳ = warm_cell(qᶜˡ, 0)
                x = vapor_excess(𝒰, constants, liquid)
                𝒰⁺, ℳ⁺ = after_stage(𝒰, ℳ, stage_tendencies(warm, 𝒰, ℳ, constants, Δt), density(𝒰, constants), Δt)
                x⁺ = vapor_excess(𝒰⁺, constants, liquid)
                @test sign(x⁺) == sign(x)
                @test abs(x⁺) < abs(x)
                # Backward Euler leaves τ / (τ + Δt) of the excess in the linear response. The saturation
                # specific humidity is convex in temperature, which adds ½ ∂²qᵛ⁺/∂T² (ℒ δq / cᵖ)², about
                # 18 x² here: a part in a thousand of this excess x, and proportional to it.
                @test abs(x⁺) ≈ abs(x) / (1 + Δt / τ) atol=2e-3 * abs(x)
                @test ℳ⁺.qᶜˡ ≥ 0
            end

            # Mixed phase: vapor above both saturations stays at or above ice saturation
            𝒰 = cell_state(FT, 258, 0.005, liquid, constants; density_state)
            ℳ = mixed_cell(0, 0, 0, 0)
            𝒰⁺, ℳ⁺ = after_stage(𝒰, ℳ, stage_tendencies(mixed, 𝒰, ℳ, constants, Δt), density(𝒰, constants), Δt)
            @test vapor_excess(𝒰⁺, constants, ice) ≥ 0
            @test vapor_excess(𝒰⁺, constants, ice) < vapor_excess(𝒰, constants, ice)
            @test ℳ⁺.qᶜˡ ≥ 0 && ℳ⁺.qᶜⁱ > 0

            # Vapor below both saturations, ample cloud: stays at or below liquid saturation
            𝒰 = cell_state(FT, 258, -0.01, ice, constants; qᶜˡ=5e-4, qᶜⁱ=5e-4, density_state)
            ℳ = mixed_cell(5e-4, 5e-4, 0, 0)
            𝒰⁺, ℳ⁺ = after_stage(𝒰, ℳ, stage_tendencies(mixed, 𝒰, ℳ, constants, Δt), density(𝒰, constants), Δt)
            @test vapor_excess(𝒰⁺, constants, liquid) ≤ 0
            @test vapor_excess(𝒰⁺, constants, liquid) > vapor_excess(𝒰, constants, liquid)
            @test ℳ⁺.qᶜˡ < ℳ.qᶜˡ

            # Liquid saturation with liquid cloud and a little ice: liquid evaporates, ice grows,
            # and the vapor stays between the two saturations
            𝒰 = cell_state(FT, 258, 0, liquid, constants; qᶜˡ=5e-4, qᶜⁱ=1e-5, density_state)
            ℳ = mixed_cell(5e-4, 1e-5, 0, 0)
            𝒰⁺, ℳ⁺ = after_stage(𝒰, ℳ, stage_tendencies(mixed, 𝒰, ℳ, constants, Δt), density(𝒰, constants), Δt)
            @test ℳ⁺.qᶜˡ < ℳ.qᶜˡ
            @test ℳ⁺.qᶜⁱ > ℳ.qᶜⁱ
            @test vapor_excess(𝒰⁺, constants, liquid) ≤ 0 ≤ vapor_excess(𝒰⁺, constants, ice)
        end
    end

    @testset "Cloud stays non-negative and water is conserved" begin
        # Dry air holding cloud and precipitation: evaporation, sublimation and collection all draw on the cloud
        for Δt in τ .* ratios, T in (245, 262, 285)
            𝒰 = cell_state(FT, T, -0.7, liquid, constants; qᶜˡ=2e-3, qᶜⁱ=2e-3)
            ℳ = mixed_cell(1e-3, 1e-3, 1e-3, 1e-3)
            G = stage_tendencies(mixed, 𝒰, ℳ, constants, Δt)
            𝒰⁺, ℳ⁺ = after_stage(𝒰, ℳ, G, density(𝒰, constants), Δt)
            @test ℳ⁺.qᶜˡ ≥ 0 && ℳ⁺.qᶜⁱ ≥ 0 && ℳ⁺.qʳ ≥ 0 && ℳ⁺.qˢⁿ ≥ 0
            @test 𝒰⁺.moisture_mass_fractions.vapor > 0
            @test abs(sum(values(G))) ≤ 8 * eps(FT) * maximum(abs, values(G))

            T < 273 && continue
            𝒰 = cell_state(FT, T, -0.7, liquid, constants; qᶜˡ=2e-3)
            ℳ = warm_cell(1e-3, 1e-3)
            G = stage_tendencies(warm, 𝒰, ℳ, constants, Δt)
            𝒰⁺, ℳ⁺ = after_stage(𝒰, ℳ, G, density(𝒰, constants), Δt)
            @test ℳ⁺.qᶜˡ ≥ 0 && ℳ⁺.qʳ ≥ 0
            @test abs(sum(values(G))) ≤ 8 * eps(FT) * maximum(abs, values(G))
        end
    end

    @testset "Mixed phase against a fine-step integration" begin
        # Liquid saturation at 258 K with ample liquid cloud and a little ice: the vapor settles between
        # the two saturations and liquid is transferred to ice. One minute in steps of τ / 200, and in
        # steps of 0.06, 0.6 and 6 τ (the last a single step).
        𝒰₀ = cell_state(FT, 258, 0, liquid, constants; qᶜˡ=2e-3, qᶜⁱ=1e-5)
        ℳ₀ = mixed_cell(2e-3, 1e-5, 0, 0)
        duration = 6τ
        water(𝒰, ℳ) = (𝒰.moisture_mass_fractions.vapor, ℳ.qᶜˡ, ℳ.qᶜⁱ)
        integrate(steps) = water(advance(mixed, 𝒰₀, ℳ₀, constants, duration / steps, steps)...)
        reference = integrate(1200)
        transferred = reference[3] - ℳ₀.qᶜⁱ
        @test transferred > 2e-4
        @test reference[2] < ℳ₀.qᶜˡ - 2e-4

        # First order in the step, for the whole cell at steps of 0.06 and 0.6 τ
        error(steps) = maximum(abs, integrate(steps) .- reference) / transferred
        errors = map(error, (100, 10))
        @test errors[1] < errors[2] / 5
        @test errors[2] < 0.05

        # One step of 6 τ is compared with the two-channel backward-Euler solution written out
        # for this cell, not with the fine-step integration: the conversion of cloud ice to snow
        # and of cloud liquid to rain stays explicit, so a single long step converts the cloud
        # the stage starts with and not the cloud that forms during it (the fine steps turn about
        # a third of the ice formed into snow, one long step a hundredth). With no rain or snow
        # to begin with, rain and snow only take from the cloud, so that the vapor changes by the
        # relaxation alone, and liquid plus rain and ice plus snow by the relaxation and by the
        # freezing of cloud liquid.
        Δt = duration
        ρ = density(𝒰₀, constants)
        T = temperature(𝒰₀, constants)
        qᵛ⁺ˡ = saturation_specific_humidity(𝒰₀, constants, liquid)
        qᵛ⁺ⁱ = saturation_specific_humidity(𝒰₀, constants, ice)
        ξ = two_phase_adjustment_factors(qᵛ⁺ˡ, qᵛ⁺ⁱ, T, 𝒰₀, constants)
        ξˡⁱ = min(ξ.ξˡⁱ, ξ.ξˡˡ * ξ.ξⁱⁱ / ξ.ξⁱˡ)
        ω = 1 / τ
        matrix = [ξ.ξˡˡ*(1 + ω * Δt)  ω*Δt*ξˡⁱ
                  ω*Δt*ξ.ξⁱˡ          ξ.ξⁱⁱ*(1 + ω * Δt)]
        Sˡ, Sⁱ = matrix \ [ω * vapor_excess(𝒰₀, constants, liquid), ω * vapor_excess(𝒰₀, constants, ice)]
        @test Sˡ < 0 < Sⁱ

        G = stage_tendencies(mixed, 𝒰₀, ℳ₀, constants, Δt)
        tolerance = sqrt(eps(FT))
        @test G.ρqᵛ / ρ ≈ -(Sˡ + Sⁱ) rtol=8tolerance
        # The rates of condensation and deposition that the scheme forms are those of the model
        categories = mixed.categories
        parameters = categories.parameters
        Tᶠ = categories.freezing_temperature
        Tʰᵒᵐ = homogeneous_condensation_temperature(parameters.process_params.cloud_liquid_formation, T)
        budget = stage_budget(mixed, 𝒰₀, ℳ₀, constants, Δt)
        Sᶜᵒⁿᵈ, Sᵈᵉᵖ = @inferred cloud_vapor_exchange_rates(budget, zero(FT), zero(FT), mixed, ρ, ℳ₀, 𝒰₀.moisture_mass_fractions.vapor,
                                                           qᵛ⁺ˡ, qᵛ⁺ⁱ, T, Tᶠ, Tʰᵒᵐ, 𝒰₀, constants)
        @test Sᶜᵒⁿᵈ ≈ Sˡ rtol=tolerance
        @test Sᵈᵉᵖ ≈ Sⁱ rtol=tolerance

        # Beside the relaxation, the freezing of cloud liquid moves liquid to ice (2e-6 of these rates)
        Sᶠʳᶻ = cloud_liquid_freezing_rate(parameters.processes.cloud_liquid_freezing, parameters, ℳ₀.qᶜˡ, ρ, T, Tᶠ)
        @test Sᶠʳᶻ > 0
        @test (G.ρqᶜˡ + G.ρqʳ) / ρ ≈ Sˡ - Sᶠʳᶻ rtol=tolerance
        @test (G.ρqᶜⁱ + G.ρqˢⁿ) / ρ ≈ Sⁱ + Sᶠʳᶻ rtol=tolerance
        @test G.ρqʳ ≥ 0 && G.ρqˢⁿ ≥ 0

        𝒰⁺, ℳ⁺ = after_stage(𝒰₀, ℳ₀, G, ρ, Δt)
        @test 𝒰⁺.moisture_mass_fractions.vapor - 𝒰₀.moisture_mass_fractions.vapor ≈ -(Sˡ + Sⁱ) * Δt rtol=8tolerance
    end
end
