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

# Process rates of one cell with cloud and rain at the given supersaturation, for one stage of length Δt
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
    ξˡ = PPP.liquid_psychrometric_correction(constants, PPP.vaporization_latent_heat(constants, T), qᵛ⁺ˡ,
                                             FT(PPP.vapor_gas_constant(constants)), T)
    return (; rates, vapor_excess = qᵛ - qᵛ⁺ˡ, supersaturation = (qᵛ - qᵛ⁺ˡ) / qᵛ⁺ˡ, T, ξˡ)
end

@testset "Number taken by homogeneous freezing [$FT]" for FT in (Float32, Float64)
    constants = ThermodynamicConstants(FT)
    p3 = PredictedParticlePropertiesMicrophysics(FT; aerosol = AerosolActivation(AerosolMode(FT)))
    τ = FT(p3.process_rates.sink_limiting_timescale)
    nᶜˡ = FT(1e9)

    # Cloud at 225 K, where immersion freezing takes all of the mass and part of the number, in
    # steps of one unit of round-off of the mass: what is left of the mass is zero or one unit.
    # The frozen number goes with the frozen mass rather than switching between none and all.
    masses = FT(1e-3) .* (1 .+ 2 * eps(FT) .* (0:199))
    frozen = [single_cell_rates(p3, constants; T = 225, p = 3e4, S = 1e-2, qᶜˡ, nᶜˡ).rates for qᶜˡ in masses]
    @test maximum(r -> r.cloud_homogeneous_number, frozen) < 1e-3 * nᶜˡ / τ
    @test all(r -> r.cloud_homogeneous_mass < 1e-6 * r.cloud_freezing_mass, frozen)

    # Drops within the size bounds all freeze
    for S in (1e-2, -1e-2)
        rates = single_cell_rates(p3, constants; T = 232, p = 3e4, S, qᶜˡ = 1e-3, nᶜˡ = 1e8).rates
        @test rates.cloud_homogeneous_number > 0.01 * FT(1e8) / τ
    end
    @test PPP.freezing_cloud_number(p3, FT(1e8), FT(1e-3), FT(5)) == FT(1e8)
    @test PPP.freezing_rain_number(p3, FT(1e4), FT(1e-3)) == FT(1e4)
    @test PPP.freezing_cloud_number(p3, FT(1e8), zero(FT), FT(5)) == 0
    @test PPP.freezing_rain_number(p3, FT(1e4), zero(FT)) == 0
end
