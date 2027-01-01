include(joinpath(@__DIR__, "setup.jl"))

using Test

using Breeze
using Oceananigans
using Breeze.AtmosphereModels: StageStart
using Breeze.Microphysics.PredictedParticleProperties: AerosolActivation, AerosolMode, P3MicrophysicalState,
                                                       PredictedParticlePropertiesMicrophysics,
                                                       compute_p3_process_rates
using Breeze.Thermodynamics: ThermodynamicConstants, MoistureMassFractions, LiquidIcePotentialTemperatureState,
                             PlanarLiquidSurface, saturation_specific_humidity, density, temperature,
                             with_temperature

const PPP = Breeze.Microphysics.PredictedParticleProperties

# Droplet activation (mass and number rates) of one supersaturated cell without cloud ice or rain,
# where only the prescribed aerosol number `nᵃ` differs. `implicit = true` takes the path of the
# tendency kernel, which knows the stage interval; `false` is the explicit activation alone, before the
# limit of all the vapor sinks to the excess, which would hide the scaling at large aerosol numbers.
function activation_rates(p3, constants, nᵃ; implicit, T = 285, p = 9e4, S = 5e-3, qᶜˡ = 0, nᶜˡ = 0, Δt = 1.2)
    FT = eltype(p3.process_rates.sink_limiting_timescale)
    z = zero(FT)
    T, p, qᶜˡ, nᶜˡ, nᵃ, Δt = FT(T), FT(p), FT(qᶜˡ), FT(nᶜˡ), FT(nᵃ), FT(Δt)
    thermodynamic_state(qᵛ) = with_temperature(
        LiquidIcePotentialTemperatureState(z, MoistureMassFractions(qᵛ, qᶜˡ, z), FT(1e5), p), T, constants)
    qᵛ = FT(1e-2)
    for _ in 1:10
        ρ = density(thermodynamic_state(qᵛ), constants)
        qᵛ = FT((1 + S) * Float64(saturation_specific_humidity(T, ρ, constants, PlanarLiquidSurface())))
    end
    𝒰 = thermodynamic_state(qᵛ)
    ρ = density(𝒰, constants)
    ℳ = P3MicrophysicalState(qᶜˡ, nᶜˡ, z, z, z, z, z, z, z, z, nᵃ, z)
    properties = PPP.p3_process_properties(p3, ρ, ℳ)
    T = temperature(𝒰, constants)
    qᵛ⁺ˡ = saturation_specific_humidity(T, ρ, constants, PlanarLiquidSurface())
    implicit || return PPP.compute_cloud_droplet_activation(p3.aerosol, p3, qᶜˡ, nᶜˡ, nᵃ, qᵛ, qᵛ⁺ˡ, T, ρ, constants)
    names = (:ρqᵛ, :ρqᶜˡ, :ρqʳ, :ρnʳ, :ρqⁱ, :ρnⁱ, :ρqᶠ, :ρbᶠ, :ρqʷⁱ, :ρnᶜˡ)
    one_cell(values) = NamedTuple{names}(map(v -> fill(v, 1, 1, 1), values))
    fields = one_cell((ρ * qᵛ, ρ * qᶜˡ, z, z, z, z, z, z, z, ρ * nᶜˡ))
    G = one_cell(ntuple(_ -> z, length(names)))
    stage = PPP.GridLiquidRelaxationStage(1, 1, 1, G, StageStart(fields, fields, false, Δt))
    rates = compute_p3_process_rates(p3, ρ, ℳ, 𝒰, constants, properties, T, z, z, nothing, stage)
    return (; mass = rates.ccn_activation_mass, number = rates.ccn_activation_number)
end

@testset "Prescribed aerosol number, implicit = $implicit [$FT]" for FT in (Float32, Float64), implicit in (true, false)
    constants = ThermodynamicConstants(FT)
    mode = AerosolMode(FT)
    nominal = mode.number_mixing_ratio
    field = PredictedParticlePropertiesMicrophysics(FT; aerosol = AerosolActivation(mode; number_field = true))
    fixed = PredictedParticlePropertiesMicrophysics(FT; aerosol = AerosolActivation(mode))
    rates(nᵃ; kw...) = activation_rates(field, constants, nᵃ; implicit, kw...)
    reference = activation_rates(fixed, constants, nominal; implicit)
    @test reference.number > 0

    @testset "The rates scale with the prescribed number at the same T, S and droplet number" begin
        # The implicit rates share the vapor with the growth of the cloud that activation seeds, which
        # depends on the number by a few percent; the activation alone scales exactly (below)
        rtol = implicit ? 0.05 : 1e-4
        for scale in (0, 0.5, 1, 2)
            r = rates(scale * nominal)
            @test r.number ≈ scale * reference.number rtol=rtol
            @test r.mass ≈ scale * reference.mass rtol=rtol
        end
    end

    implicit && @testset "The implicit activation alone scales exactly" begin
        T, ρ, qᵛ⁺ˡ, qᵛ, ξˡ, Δt, z = FT(285), FT(1.1), FT(9.6e-3), FT(9.648e-3), FT(2.7), FT(1.2), zero(FT)
        function alone(nᵃ)
            ℳ = P3MicrophysicalState(z, z, z, z, z, z, z, z, z, z, FT(nᵃ), z)
            return PPP.implicit_cloud_droplet_activation(field.aerosol, field, Δt, z, z, ℳ, qᵛ, qᵛ⁺ˡ, ξˡ, T, ρ)
        end
        whole = alone(nominal)
        @test whole.number > 0
        for scale in (0, 0.5, 1, 2)
            @test alone(scale * nominal).number ≈ scale * whole.number rtol=1e-5
            @test alone(scale * nominal).mass ≈ scale * whole.mass rtol=1e-5
        end
    end

    @testset "Droplets already present" begin
        # With droplets at the nominal activated number, only a larger aerosol number activates more
        activated = PPP.total_activated_number(fixed.aerosol, FT(285), FT(5e-3))
        nᶜˡ = 1.01 * activated
        @test rates(nominal; qᶜˡ = 1e-5, nᶜˡ).number == 0
        @test rates(nominal / 2; qᶜˡ = 1e-5, nᶜˡ).number == 0
        @test rates(2 * nominal; qᶜˡ = 1e-5, nᶜˡ).number > 0
    end

    @testset "Activation does not take more than the prescribed aerosol" begin
        for scale in (0, 1e-3, 0.5, 2), S in (5e-3, 0.5)
            # The explicit rate acts over the activation time scale, 1 s, the implicit one over the stage
            Δt = 1.2
            interval = implicit ? Δt : 1
            @test 0 ≤ interval * rates(scale * nominal; S, Δt).number ≤ scale * nominal * (1 + 8 * eps(FT))
        end
    end
end

@testset "The model reads the prescribed aerosol number field [$FT]" for FT in (Float32, Float64)
    mode = AerosolMode(FT)
    @test_throws ArgumentError AerosolActivation(mode; prognostic = true, number_field = true)
    @test summary(AerosolActivation(mode; number_field = true)) == "AerosolActivation(1 mode, prescribed number field)"

    # Two supersaturated columns without cloud. No advection, which would mix the droplets of the columns
    function supersaturated_model(; kw...)
        grid = RectilinearGrid(CPU(), FT; size = (2, 1, 4), x = (0, 2000), y = (0, 1000), z = (0, 400),
                               halo = (2, 1, 3), topology = (Periodic, Periodic, Bounded))
        microphysics = PredictedParticlePropertiesMicrophysics(FT; aerosol = AerosolActivation(mode; kw...))
        reference_state = ReferenceState(grid, ThermodynamicConstants(FT); base_pressure = 1e5, potential_temperature = 290)
        model = AtmosphereModel(grid; dynamics = AnelasticDynamics(reference_state), microphysics, advection = nothing)
        set!(model; θ = 290, qᵗ = 0.0135)
        return model
    end

    fixed = supersaturated_model()
    model = supersaturated_model(number_field = true)
    nᵃ = model.microphysical_fields.nᵃ
    @test !hasproperty(fixed.microphysical_fields, :nᵃ)
    @test :ρnᵃ ∉ keys(Oceananigans.prognostic_fields(model))
    @test all(interior(nᵃ) .== mode.number_mixing_ratio)

    set!(nᵃ, (x, y, z) -> x < 1000 ? 0 : mode.number_mixing_ratio)
    prescribed = Array(interior(nᵃ))
    time_step!(fixed, 1)
    time_step!(model, 1)
    @test Array(interior(nᵃ)) == prescribed

    droplets(m) = Array(interior(m.microphysical_fields.ρnᶜˡ))
    @test all(droplets(fixed) .> 0)
    @test all(droplets(model)[1, :, :] .== 0)
    @test droplets(model)[2, :, :] ≈ droplets(fixed)[2, :, :] rtol=1e-5
end
