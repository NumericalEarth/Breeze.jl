include(joinpath(@__DIR__, "setup.jl"))

using Test
using Breeze
using Breeze.Thermodynamics: dry_air_gas_constant, compute_hydrostatic_reference!,
                             mixture_gas_constant, MoistureMassFractions,
                             surface_pressure_from_cell_center
using Breeze.AtmosphereModels: dynamics_pressure, standard_pressure, total_density,
                               density_potential_temperature
using Breeze.Microphysics: DCMIP2016KesslerMicrophysics
using Breeze.Thermodynamics: TetensFormula
using Oceananigans.TurbulenceClosures: buoyancy_force
using Oceananigans
using Oceananigans.Operators: Δzᶜᶜᶜ
using GPUArraysCore: @allowscalar

@testset "Potential temperature diagnostics [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(2, 2, 8), extent=(100, 100, 1000))
    model = AtmosphereModel(grid)
    set!(model, θ=300, qᵗ=0.01)

    # Test PotentialTemperature (mixture)
    θ = PotentialTemperature(model)
    @test θ isa Oceananigans.AbstractOperations.KernelFunctionOperation
    θ_field = Field(θ)
    @test all(isfinite.(interior(θ_field)))
    # Potential temperature should be in a reasonable range
    @test all(interior(θ_field) .> 290)
    @test all(interior(θ_field) .< 310)

    # Test density flavor
    θ_density = PotentialTemperature(model, :density)
    θ_density_field = Field(θ_density)
    @test all(isfinite.(interior(θ_density_field)))
    @test all(interior(θ_density_field) .> 0)

    # Test LiquidIcePotentialTemperature
    θˡⁱ = LiquidIcePotentialTemperature(model)
    @test θˡⁱ isa Oceananigans.AbstractOperations.KernelFunctionOperation
    θˡⁱ_field = Field(θˡⁱ)
    @test all(isfinite.(interior(θˡⁱ_field)))
    # Liquid-ice potential temperature should match what we set (θ=300)
    @test all(interior(θˡⁱ_field) .≈ 300)

    # Test VirtualPotentialTemperature
    θᵛ = VirtualPotentialTemperature(model)
    @test θᵛ isa Oceananigans.AbstractOperations.KernelFunctionOperation
    θᵛ_field = Field(θᵛ)
    @test all(isfinite.(interior(θᵛ_field)))
    # Virtual potential temperature should be larger than liquid-ice when moisture is present
    @test all(interior(θᵛ_field) .> interior(θˡⁱ_field))

    # Test density flavor
    θᵛ_density = VirtualPotentialTemperature(model, :density)
    θᵛ_density_field = Field(θᵛ_density)
    @test all(isfinite.(interior(θᵛ_density_field)))
    @test all(interior(θᵛ_density_field) .> 0)

    # Test EquivalentPotentialTemperature
    θᵉ = EquivalentPotentialTemperature(model)
    @test θᵉ isa Oceananigans.AbstractOperations.KernelFunctionOperation
    θᵉ_field = Field(θᵉ)
    @test all(isfinite.(interior(θᵉ_field)))
    # Equivalent potential temperature should be larger than liquid-ice when moisture is present
    @test all(interior(θᵉ_field) .> interior(θˡⁱ_field))

    # Test density flavor
    θᵉ_density = EquivalentPotentialTemperature(model, :density)
    θᵉ_density_field = Field(θᵉ_density)
    @test all(isfinite.(interior(θᵉ_density_field)))
    @test all(interior(θᵉ_density_field) .> 0)

    # Test StabilityEquivalentPotentialTemperature
    θᵇ = StabilityEquivalentPotentialTemperature(model)
    @test θᵇ isa Oceananigans.AbstractOperations.KernelFunctionOperation
    θᵇ_field = Field(θᵇ)
    @test all(isfinite.(interior(θᵇ_field)))
    # Stability-equivalent potential temperature should be ≥ equivalent
    # (equal when no liquid water is present, i.e., qˡ = 0)
    @test all(interior(θᵇ_field) .≥ interior(θᵉ_field))

    # Test density flavor
    θᵇ_density = StabilityEquivalentPotentialTemperature(model, :density)
    θᵇ_density_field = Field(θᵇ_density)
    @test all(isfinite.(interior(θᵇ_density_field)))
    @test all(interior(θᵇ_density_field) .> 0)
end

# Equivalent and stability-equivalent potential temperature are conserved along reversible
# moist adiabats, both before and after the parcel saturates.
@testset "Equivalent potential temperature conservation" begin
    using Breeze.AtmosphereModels.Diagnostics: equivalent_potential_temperature,
                                               stability_equivalent_potential_temperature
    using Breeze.Thermodynamics: mixture_heat_capacity, liquid_latent_heat,
                                 saturation_vapor_pressure, PlanarLiquidSurface

    constants = ThermodynamicConstants(Float64)
    pˢᵗ = 1e5
    Rᵈ = dry_air_gas_constant(constants)
    Rᵛ = Breeze.Thermodynamics.vapor_gas_constant(constants)
    θᵉ(T, p, q) = equivalent_potential_temperature(T, p, pˢᵗ, q, constants)
    θᵇ(T, p, q) = stability_equivalent_potential_temperature(T, p, pˢᵗ, q, constants)

    # Unsaturated adiabat: T = θ (p / pˢᵗ)^(Rᵐ / cᵖᵐ) with constant vapor
    q = MoistureMassFractions(0.005, 0.0, 0.0)
    κᵐ = mixture_gas_constant(q, constants) / mixture_heat_capacity(q, constants)
    pressures = range(1e5, 8e4, length=5)
    temperatures = [300 * (p / pˢᵗ)^κᵐ for p in pressures]
    @test all(Breeze.Thermodynamics.relative_humidity.(temperatures, pressures, Ref(q), Ref(constants)) .< 1)
    θᵉs = θᵉ.(temperatures, pressures, Ref(q))
    θᵇs = θᵇ.(temperatures, pressures, Ref(q))
    @test all(θᵉs .≈ θᵉs[1])
    @test all(θᵇs .≈ θᵇs[1])

    # Reversible adiabat through the lifting condensation level. Above it, the first law per unit
    # mass, cᵖᵐ dT + ℒˡ dqᵛ = Rᵐ T dp / p, is integrated with qᵛ = qᵛ⁺(T, p) at fixed qᵗ.
    qᵗ = 0.015
    qᵈ = 1 - qᵗ
    pᵛ⁺(T) = saturation_vapor_pressure(T, constants, PlanarLiquidSurface())
    qᵛ⁺(T, p) = qᵈ * Rᵈ / Rᵛ * pᵛ⁺(T) / (p - pᵛ⁺(T))
    fractions(T, p) = (qᵛ = min(qᵗ, qᵛ⁺(T, p)); MoistureMassFractions(qᵛ, qᵗ - qᵛ, 0.0))

    function dTdp(T, p)
        q = fractions(T, p)
        cᵖᵐ = mixture_heat_capacity(q, constants)
        Rᵐ = mixture_gas_constant(q, constants)
        ℒˡ = liquid_latent_heat(T, constants)
        δ = 1e-3
        ∂qᵛ∂T = (qᵛ⁺(T + δ, p) - qᵛ⁺(T - δ, p)) / 2δ
        ∂qᵛ∂p = - qᵛ⁺(T, p) / (p - pᵛ⁺(T))
        return (Rᵐ * T / p - ℒˡ * ∂qᵛ∂p) / (cᵖᵐ + ℒˡ * ∂qᵛ∂T)
    end

    # Lift dry adiabatically from 1000 hPa to the lifting condensation level, found by bisection
    T₀, p₀ = 300.0, 1e5
    q₀ = fractions(T₀, p₀)
    @test q₀.liquid == 0
    θᵉ₀ = θᵉ(T₀, p₀, q₀)
    θᵇ₀ = θᵇ(T₀, p₀, q₀)

    κᵐ = mixture_gas_constant(q₀, constants) / mixture_heat_capacity(q₀, constants)
    Tᵈ(p) = T₀ * (p / p₀)^κᵐ
    pᴸ, pᴴ = 5e4, p₀
    for _ in 1:60
        pᴹ = (pᴸ + pᴴ) / 2
        qᵛ⁺(Tᵈ(pᴹ), pᴹ) > qᵗ ? (pᴴ = pᴹ) : (pᴸ = pᴹ)
    end
    T, p = Tᵈ(pᴴ), pᴴ
    @test θᵉ(T, p, fractions(T, p)) ≈ θᵉ₀
    @test θᵇ(T, p, fractions(T, p)) ≈ θᵇ₀

    # Then integrate the saturated adiabat to 500 hPa with fourth-order Runge-Kutta
    N = 1000
    Δp = (5e4 - p) / N
    for n in 1:N
        k₁ = dTdp(T, p)
        k₂ = dTdp(T + Δp/2 * k₁, p + Δp/2)
        k₃ = dTdp(T + Δp/2 * k₂, p + Δp/2)
        k₄ = dTdp(T + Δp * k₃, p + Δp)
        T += Δp * (k₁ + 2k₂ + 2k₃ + k₄) / 6
        p += Δp
    end

    q = fractions(T, p)
    @test q.liquid > 0.005
    @test θᵉ(T, p, q) ≈ θᵉ₀ rtol=1e-8
    @test θᵇ(T, p, q) ≈ θᵇ₀ rtol=1e-8

    # θᵇ depends on total moisture, not only on liquid, so it differs from θᵉ without condensate too
    @test θᵇ(T, p, MoistureMassFractions(qᵛ⁺(T, p), 0.0, 0.0)) > θᵉ(T, p, MoistureMassFractions(qᵛ⁺(T, p), 0.0, 0.0))

    # Conservation alone cannot tell θᵉ or θᵇ from any function of them and qᵗ, so also compare
    # values with the mixing-ratio forms: equation 4.5.11 of Emanuel (1994) for θᵉ, and equations
    # (16)-(17) of Durran and Klemp (1982) for θᵇ, extended to subsaturated air by the ℋ factor.
    cᵖᵈ = constants.dry_air.heat_capacity
    cˡ = constants.liquid.heat_capacity
    Tᵣ = constants.energy_reference_temperature
    function mixing_ratio_forms(T, p, q)
        qᵈ = 1 - q.vapor - q.liquid - q.ice
        rᵛ = q.vapor / qᵈ
        rᵗ = (q.vapor + q.liquid + q.ice) / qᵈ
        pᵛ = p * rᵛ / (Rᵈ / Rᵛ + rᵛ)
        pᵈ = p - pᵛ
        ℋ = pᵛ / pᵛ⁺(T)
        ℒˡ = liquid_latent_heat(T, constants)
        cᵖ = cᵖᵈ + rᵗ * cˡ
        θᵉ_emanuel = T * (pˢᵗ / pᵈ)^(Rᵈ / cᵖ) * ℋ^(- rᵛ * Rᵛ / cᵖ) * exp(ℒˡ * rᵛ / (cᵖ * T))
        θᵉ_dry = T * (pˢᵗ / pᵈ)^(Rᵈ / cᵖᵈ) * ℋ^(- rᵛ * Rᵛ / cᵖᵈ) * exp(ℒˡ * rᵛ / (cᵖᵈ * T))
        θ_durran_klemp = θᵉ_dry * (T / Tᵣ)^(cˡ * rᵗ / cᵖᵈ)
        return θᵉ_emanuel, θ_durran_klemp
    end

    for (T, p, q) in ((T, p, fractions(T, p)),
                      (300.0, 1e5, MoistureMassFractions(0.01, 0.0, 0.0)),
                      (250.0, 5e4, MoistureMassFractions(0.002, 0.001, 0.001)))
        θᵉ_emanuel, θ_durran_klemp = mixing_ratio_forms(T, p, q)
        @test θᵉ(T, p, q) ≈ θᵉ_emanuel rtol=1e-12
        @test θᵇ(T, p, q) ≈ θ_durran_klemp rtol=1e-12
    end
end

# Regression test for #659 / PR #656: the definition of virtual potential temperature. The buoyancy
# of the turbulence closures differentiates the density potential temperature, which is the virtual
# potential temperature wherever there is no condensate, as in this subsaturated column.
@testset "Virtual potential temperature buoyancy formulation [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT

    Nz = 8
    grid = RectilinearGrid(default_arch; size=(2, 2, Nz), x=(0, 1_000), y=(0, 1_000), z=(0, 5_000))

    constants = ThermodynamicConstants()
    p₀ = FT(101325)
    θ₀ = FT(300)
    reference_state = ReferenceState(grid, constants, base_pressure=p₀, potential_temperature=θ₀)
    dynamics = AnelasticDynamics(reference_state)
    model = AtmosphereModel(grid; thermodynamic_constants=constants, dynamics)

    set!(model; θ=θ₀, qᵗ=FT(0.01))

    Rᵈ = dry_air_gas_constant(constants)
    cᵖᵈ = constants.dry_air.heat_capacity
    pˢᵗ = standard_pressure(dynamics)

    qᵛ_field = specific_humidity(model)
    T_field = model.temperature
    pᵣ_field = dynamics.reference_state.pressure

    θᵥ_diagnostic = Field(VirtualPotentialTemperature(model))
    buoyancy = buoyancy_force(model)

    @allowscalar for k in 1:Nz
        T_k  = T_field[1, 1, k]
        qᵛ_k = qᵛ_field[1, 1, k]
        pᵣ_k = pᵣ_field[1, 1, k]
        Rᵐ_k = mixture_gas_constant(MoistureMassFractions(qᵛ_k), constants)

        # θᵥ = T (Rᵐ / Rᵈ) (pˢᵗ / pᵣ)^(Rᵈ / cᵖᵈ) — dry exponent
        θᵥ_expected = T_k * (Rᵐ_k / Rᵈ) * (pˢᵗ / pᵣ_k)^(Rᵈ / cᵖᵈ)

        θᵥ_kernel = density_potential_temperature(1, 1, k, grid, buoyancy, T_field, qᵛ_field)

        @test θᵥ_kernel ≈ θᵥ_expected rtol = 100eps(FT)
        @test θᵥ_diagnostic[1, 1, k] ≈ θᵥ_expected rtol = 100eps(FT)
    end
end

@testset "Static energy diagnostics [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(2, 2, 8), extent=(100, 100, 1000))
    model = AtmosphereModel(grid)
    set!(model, θ=300, qᵗ=0.01)

    # Test StaticEnergy
    s = StaticEnergy(model)
    @test s isa Oceananigans.AbstractOperations.KernelFunctionOperation
    s_field = Field(s)
    @test all(isfinite.(interior(s_field)))
    @test all(interior(s_field) .> 0)

    # Test density flavor
    s_density = StaticEnergy(model, :density)
    s_density_field = Field(s_density)
    @test all(isfinite.(interior(s_density_field)))
    @test all(interior(s_density_field) .> 0)
end

@testset "Relative humidity diagnostics [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(2, 2, 8), extent=(100, 100, 1000))
    microphysics = SaturationAdjustment()
    model = AtmosphereModel(grid; microphysics)

    # Test with subsaturated conditions (low moisture)
    set!(model, θ=300, qᵗ=0.005)
    RH = RelativeHumidity(model)
    @test RH isa Oceananigans.AbstractOperations.KernelFunctionOperation
    RH_field = Field(RH)
    @test all(isfinite.(interior(RH_field)))
    # Relative humidity should be between 0 and 1 for subsaturated conditions
    @test all(interior(RH_field) .≥ 0)
    @test all(interior(RH_field) .≤ 1)

    # With low moisture, should be subsaturated (RH < 1)
    @test all(interior(RH_field) .< 1)

    # Test with saturated conditions (high moisture)
    set!(model, θ=300, qᵗ=0.03)  # High moisture to ensure saturation
    RH_saturated = RelativeHumidityField(model)
    # For saturated conditions with saturation adjustment, RH should be very close to 1
    # where there is condensate
    qˡ = model.microphysical_fields.qˡ
    @allowscalar begin
        for k in 1:8
            if qˡ[1, 1, k] > 0  # If there's condensate, should be saturated
                @test RH_saturated[1, 1, k] ≈ 1 rtol=FT(1e-3)
            end
        end
    end
end

@testset "Dewpoint temperature diagnostics [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(2, 2, 8), extent=(100, 100, 1000))
    microphysics = SaturationAdjustment()
    model = AtmosphereModel(grid; microphysics)

    # Test with subsaturated conditions (low moisture)
    set!(model, θ=300, qᵗ=0.005)
    T⁺ = DewpointTemperature(model)
    @test T⁺ isa Oceananigans.AbstractOperations.KernelFunctionOperation
    T⁺_field = Field(T⁺)
    @test all(isfinite.(interior(T⁺_field)))
    # Dewpoint should be less than or equal to temperature
    @test all(interior(T⁺_field) .≤ interior(model.temperature))
    # Dewpoint should be in a reasonable range (above 200K)
    @test all(interior(T⁺_field) .> 200)

    # With low moisture, dewpoint should be less than temperature
    @test all(interior(T⁺_field) .< interior(model.temperature))

    # Test with saturated conditions (high moisture)
    set!(model, θ=300, qᵗ=0.03)  # High moisture to ensure saturation
    T⁺_sat = DewpointTemperatureField(model)
    # For saturated conditions, dewpoint should equal temperature where there is condensate
    qˡ = model.microphysical_fields.qˡ
    @allowscalar begin
        for k in 1:8
            if qˡ[1, 1, k] > 0  # If there's condensate, should be saturated
                @test T⁺_sat[1, 1, k] ≈ model.temperature[1, 1, k] rtol=FT(1e-3)
            end
        end
    end
end

@testset "Dewpoint temperature inversion [$(FT)]" for FT in test_float_types()
    using Breeze.Thermodynamics: dewpoint_temperature, saturation_vapor_pressure, equilibrated_surface,
                                 PlanarLiquidSurface, PlanarIceSurface, MixedPhaseEquilibrium

    constants = ThermodynamicConstants(FT)
    surface_at(surface, T) = surface
    surface_at(equilibrium::MixedPhaseEquilibrium, T) = equilibrated_surface(equilibrium, T)
    pᵛ⁺(T, surface) = saturation_vapor_pressure(T, constants, surface_at(surface, T))

    for surface in (PlanarLiquidSurface(), PlanarIceSurface(), MixedPhaseEquilibrium(FT)), T in FT.((300, 280, 250))
        # Dewpoint of saturated air is the temperature
        @test dewpoint_temperature(pᵛ⁺(T, surface), T, constants, surface) == T

        # Dewpoint decreases monotonically with relative humidity, and inverts the saturation
        # vapor pressure on the surface evaluated at the dewpoint, down to very dry air
        ℋs = FT.((0.99, 0.9, 0.5, 0.1, 1e-2, 1e-4, 1e-6))
        T⁺s = [dewpoint_temperature(ℋ * pᵛ⁺(T, surface), T, constants, surface) for ℋ in ℋs]
        @test all(diff(T⁺s) .< 0)
        @test all(T⁺s .> 100)
        @test all(isapprox.(pᵛ⁺.(T⁺s, Ref(surface)), ℋs .* pᵛ⁺(T, surface), rtol=FT(2e-4)))

        # Air with no vapor has dewpoint zero, the limit of T⁺ as pᵛ → 0
        @test dewpoint_temperature(zero(FT), T, constants, surface) == 0
    end

    # Mixed-phase air whose dewpoint is colder than its temperature and below freezing
    equilibrium = MixedPhaseEquilibrium(FT)
    T⁺ = dewpoint_temperature(FT(100), FT(280), constants, equilibrium)
    @test T⁺ < equilibrium.freezing_temperature
    @test pᵛ⁺(T⁺, equilibrium) ≈ 100 rtol=FT(2e-4)

    # Very dry air with a dewpoint far below its temperature
    T⁺ = dewpoint_temperature(pᵛ⁺(FT(151), PlanarIceSurface()), FT(273.16), constants, PlanarIceSurface())
    @test T⁺ ≈ 151 rtol=FT(1e-4)

    # The diagnostic uses the condensation surface at the dewpoint, and returns zero for dry air
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(1, 1, 4), extent=(1, 1, 1000))
    microphysics = SaturationAdjustment(FT; equilibrium)
    model = AtmosphereModel(grid; microphysics)
    set!(model, θ=280, qᵗ=FT(1e-3))
    T⁺ = Array(interior(Field(DewpointTemperature(model))))
    pᵣ = Array(interior(model.dynamics.reference_state.pressure))
    qᵛ = FT(1e-3)
    Rᵈ = dry_air_gas_constant(constants)
    Rᵛ = Breeze.Thermodynamics.vapor_gas_constant(constants)
    pᵛ = @. pᵣ * qᵛ * Rᵛ / ((1 - qᵛ) * Rᵈ + qᵛ * Rᵛ)
    @test all(T⁺ .< equilibrium.freezing_temperature)
    @test all(isapprox.(pᵛ⁺.(T⁺, Ref(equilibrium)), pᵛ, rtol=FT(2e-4)))

    set!(model, θ=280, qᵗ=0)
    @test all(interior(Field(DewpointTemperature(model))) .== 0)
end

@testset "Supersaturation diagnostics [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(2, 2, 8), extent=(100, 100, 1000))
    model = AtmosphereModel(grid; microphysics=SaturationAdjustment())

    # Subsaturated air: the supersaturation is negative everywhere, and is exactly one less than
    # the relative humidity
    set!(model, θ=300, qᵗ=0.005)
    𝒮 = Supersaturation(model)
    @test 𝒮 isa Oceananigans.AbstractOperations.AbstractOperation
    𝒮_field = SupersaturationField(model)
    ℋ_field = RelativeHumidityField(model)
    # Reductions over the field itself, and over floats rather than booleans: `all(f, field)`
    # builds a Bool reduced field, whose `initarray!` has no method on Julia 1.13
    @test maximum(abs, 𝒮_field) < Inf   # finite everywhere: a NaN anywhere would fail this
    @test maximum(𝒮_field) < 0
    @test maximum(abs, 𝒮_field - ℋ_field + 1) < eps(FT)

    # Moist enough to condense: saturation adjustment pins the supersaturation to zero wherever it
    # makes condensate, and leaves the rest of the column subsaturated
    set!(model, θ=300, qᵗ=0.03)
    𝒮_saturated = SupersaturationField(model)
    @test maximum(model.microphysical_fields.qˡ) > 0
    @test abs(maximum(𝒮_saturated)) < FT(1e-3)
    @test minimum(𝒮_saturated) < 0
end

@testset "Hydrostatic pressure computation [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(1, 1, 20), x=(0, 1000), y=(0, 1000), z=(0, 10000))
    constants = ThermodynamicConstants()

    p₀ = FT(101325) # base pressure at z = 0, Pa
    pˢᵗ = FT(1e5) # standard pressure for potential temperature, Pa
    T₀ = FT(288) # K
    Rᵈ = dry_air_gas_constant(constants)
    cᵖᵈ = constants.dry_air.heat_capacity
    g = constants.gravitational_acceleration
    H = Rᵈ * T₀ / g # isothermal scale height

    # Both the reference profile and the model state are isothermal at T₀. The reference matters
    # because `compute_hydrostatic_pressure!` diagnoses its anchor from `dynamics_pressure` and
    # `total_density`, which under `AnelasticDynamics` are the reference profile, while it marches
    # the column with `model.temperature`. Building the reference from a constant θ instead would
    # make those two different atmospheres — isentropic below, isothermal above — and the anchor
    # would then miss p₀ by the reference's lapse rate across the half cell rather than by
    # anything to do with the diagnostic under test.
    reference_state = ReferenceState(grid, constants, base_pressure=p₀, potential_temperature=T₀)
    set!(reference_state.temperature, T₀)
    compute_hydrostatic_reference!(reference_state, constants)

    dynamics = AnelasticDynamics(reference_state)
    model = AtmosphereModel(grid; thermodynamic_constants=constants, dynamics)

    # θ that makes the state isothermal against that reference: θ = T₀ (pˢᵗ/p)^(Rᵈ/cᵖᵈ),
    # with p the isothermal profile the reference now carries.
    θ_field = CenterField(grid)
    set!(θ_field, (x, y, z) -> T₀ * (pˢᵗ / (p₀ * exp(-z / H)))^(Rᵈ / cᵖᵈ))

    set!(model; θ = θ_field)

    # The state really is isothermal, so the half-cell extrapolation below is exact rather than
    # merely close: `p exp(gΔzρ/2p)` is the isothermal solution when `p/ρ = Rᵈ T`.
    T_interior = interior(model.temperature)
    max_rel_error = @allowscalar maximum(abs.((T_interior .- T₀) ./ T₀))
    @test max_rel_error < FT(1e-5)

    # Compute hydrostatic pressure
    ph = Breeze.AtmosphereModels.compute_hydrostatic_pressure!(CenterField(grid), model)

    # `compute_hydrostatic_pressure!` anchors each column at the pressure it *diagnoses* at that
    # column's bottom face, by extrapolating the first cell center down half a cell, so that it
    # follows the terrain surface instead of assuming the reference datum sits at the ground. On
    # an isothermal column that extrapolation is exact, and this domain's bottom face is at z = 0,
    # so the diagnosed anchor must reproduce the datum — no tolerance to choose.
    Δz₁ = @allowscalar Δzᶜᶜᶜ(1, 1, 1, grid)
    p¹ = @allowscalar dynamics_pressure(model.dynamics)[1, 1, 1]
    ρ¹ = @allowscalar total_density(model.dynamics)[1, 1, 1]
    pˢ = surface_pressure_from_cell_center(p¹, ρ¹, Δz₁, g)
    @test pˢ ≈ p₀

    # Expected cell-mean pressure for an isothermal atmosphere, marched from the datum itself
    # rather than from the diagnosed anchor, so the anchor and the column integration are checked
    # independently: p_mean = p_interface_bottom * (H / Δz) * (1 - exp(-Δz / H)).
    p_expected = CenterField(grid)

    @allowscalar begin
        p_interface_bottom = p₀
        for k in 1:grid.Nz
            Δz = Δzᶜᶜᶜ(1, 1, k, grid)
            p_expected[1, 1, k] = p_interface_bottom * (H / Δz) * (1 - exp(-Δz / H))
            p_interface_bottom = exp(-Δz / H) * p_interface_bottom
        end
    end

    @test ph ≈ p_expected

    # The anelastic pressure solve determines only the gradient of its kinematic pressure
    # anomaly. A spatially uniform offset is therefore a gauge change and must not alter a
    # thermodynamic pressure diagnostic.
    set!(model.dynamics.pressure_anomaly, FT(1000))
    ph_with_shifted_gauge = Breeze.AtmosphereModels.compute_hydrostatic_pressure!(CenterField(grid), model)
    @test ph_with_shifted_gauge ≈ ph
end

@testset "Moist hydrostatic pressure computation [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(1, 1, 20), x=(0, 1000), y=(0, 1000), z=(0, 10000))
    # The Kessler scheme requires the Tetens saturation vapor pressure.
    constants = ThermodynamicConstants(FT; saturation_vapor_pressure=TetensFormula(FT))
    g = constants.gravitational_acceleration
    p₀ = FT(101325)
    T₀ = FT(300)

    # Condensate carries mass but exerts no partial pressure, so it enters the mixture gas constant
    # through the dry-air fraction qᵈ = 1 - qᵛ - qˡ. The Kessler case distinguishes Rᵐ from both
    # the dry Rᵈ and a vapor-only (1 - qᵛ) Rᵈ + qᵛ Rᵛ.
    cases = (vapor = (microphysics = nothing,
                      q = MoistureMassFractions(FT(0.02)),
                      moisture = (; qᵗ = FT(0.02))),
             condensate = (microphysics = DCMIP2016KesslerMicrophysics(FT),
                           q = MoistureMassFractions(FT(0.015), FT(0.005)),
                           moisture = (qᵛ = FT(0.015), qᶜˡ = FT(0.003), qʳ = FT(0.002))))

    for (name, case) in pairs(cases)
        @testset "$name" begin
            dynamics = CompressibleDynamics(ExplicitTimeStepping(); base_pressure=p₀)
            model = AtmosphereModel(grid; dynamics, microphysics=case.microphysics,
                                    thermodynamic_constants=constants)

            # An isothermal moist column in exact hydrostatic balance, ∂p/∂z = -ρg with
            # ρ = p / (Rᵐ T₀), decays with the moist scale height Hᵐ = Rᵐ T₀ / g.
            Rᵐ = mixture_gas_constant(case.q, constants)
            Hᵐ = Rᵐ * T₀ / g
            ρ_exact(x, y, z) = p₀ * exp(-z / Hᵐ) / (Rᵐ * T₀)
            # Temperature is set after the moisture, so that its inversion sees the condensate.
            set!(model; ρ=ρ_exact, case.moisture..., enforce_mass_conservation=false)
            set!(model; T=T₀, enforce_mass_conservation=false)

            T_interior = interior(model.temperature)
            @test @allowscalar maximum(abs.((T_interior .- T₀) ./ T₀)) < FT(1e-5)

            ph = Breeze.AtmosphereModels.compute_hydrostatic_pressure!(CenterField(grid), model)

            # The exact cell mean of p₀ exp(-z / Hᵐ) over each cell.
            p_expected = CenterField(grid)
            @allowscalar for k in 1:grid.Nz
                zᵇ = znode(1, 1, k, grid, Center(), Center(), Face())
                Δz = Δzᶜᶜᶜ(1, 1, k, grid)
                p_expected[1, 1, k] = p₀ * exp(-zᵇ / Hᵐ) * (Hᵐ / Δz) * (1 - exp(-Δz / Hᵐ))
            end

            @test interior(ph) ≈ interior(p_expected) rtol=10sqrt(eps(FT))
        end
    end
end

@testset "Azimuthal-mean diagnostic [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size = (64, 64, 4), x = (-1, 1), y = (-1, 1),
                           z = (0, 1), topology = (Periodic, Periodic, Bounded))

    # The azimuthal mean of a constant field is that constant in every (populated) ring.
    c = CenterField(grid)
    set!(c, (x, y, z) -> 5)
    c̄ = azimuthal_mean(c; radius = 1, Nr = 8)
    @test size(c̄) == (8, 1, 4)
    @test all(interior(c̄) .≈ 5)

    # The azimuthal mean of the radius field increases monotonically outward.
    ρ = CenterField(grid)
    set!(ρ, (x, y, z) -> sqrt(x^2 + y^2))
    ρ̄ = azimuthal_mean(ρ; radius = 1, Nr = 8)
    profile = Array(interior(ρ̄, :, 1, 1))
    @test issorted(profile)
    @test all(0 .< profile .< 1)

    # The in-place form matches.
    dest = CenterField(ρ̄.grid)
    azimuthal_mean!(dest, ρ)
    @test Array(interior(dest)) ≈ Array(interior(ρ̄))

    # A non-default center: averaging a field symmetric about (xc, yc) about that same
    # center recovers a clean monotonic radial profile.
    xc, yc = 0.3, -0.2
    ρᵒ = CenterField(grid)
    set!(ρᵒ, (x, y, z) -> sqrt((x - xc)^2 + (y - yc)^2))
    ρ̄ᵒ = azimuthal_mean(ρᵒ; radius = 0.5, Nr = 8, center = (xc, yc))
    offset_profile = Array(interior(ρ̄ᵒ, :, 1, 1))
    @test issorted(offset_profile)
    @test all(0 .< offset_profile .< 1)

    # Sub-cell sampling (default m > 1) fills rings that center-only binning (m = 1) leaves
    # empty near the center, and stays conservative (a constant maps to that constant).
    coarse = Array(interior(azimuthal_mean(c; radius = 1, Nr = 64, m = 1), :, 1, 1))
    filled = Array(interior(azimuthal_mean(c; radius = 1, Nr = 64), :, 1, 1))
    @test any(isnan, coarse)
    @test !any(isnan, filled)
    @test all(v -> isnan(v) || v ≈ 5, coarse)
    @test all(filled .≈ 5)

    # Past the sub-cell resolution (very fine Nr) some rings still catch nothing; they are
    # filled with NaN (not zero, which would bias a downstream radial average).
    fine = azimuthal_mean(c; radius = 1, Nr = 200)
    fine_profile = Array(interior(fine, :, 1, 1))
    @test any(isnan, fine_profile)
    @test all(v -> isnan(v) || v ≈ 5, fine_profile)
end
