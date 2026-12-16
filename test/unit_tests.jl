include(joinpath(@__DIR__, "setup.jl"))

#####
##### Consolidated unit tests for fast-running tests
#####
##### These tests verify basic construction and simple functionality.
##### They are grouped together to reduce compilation overhead.
#####

using Breeze
using Oceananigans
using Test
using Adapt: adapt

#####
##### AnelasticDynamics
#####

using Breeze: ReferenceState, AnelasticDynamics, total_density
using Breeze.AtmosphereModels: materialize_dynamics, default_dynamics
using Breeze.AtmosphereModels: dynamics_pressure, pressure_anomaly, total_pressure
using Breeze.AtmosphereModels: continuity_density

@testset "AnelasticDynamics [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(4, 4, 8), x=(0, 100), y=(0, 100), z=(0, 1000))
    constants = ThermodynamicConstants()

    @testset "Constructor with ReferenceState" begin
        reference_state = ReferenceState(grid, constants; base_pressure=101325, potential_temperature=300)
        dynamics = AnelasticDynamics(reference_state)

        @test dynamics isa AnelasticDynamics
        @test dynamics.reference_state === reference_state
        @test dynamics.pressure_anomaly === nothing  # Not materialized yet
    end

    @testset "default_dynamics" begin
        dynamics = default_dynamics(grid, constants)

        @test dynamics isa AnelasticDynamics
        @test dynamics.reference_state isa ReferenceState
        @test dynamics.pressure_anomaly === nothing
    end

    @testset "materialize_dynamics" begin
        reference_state = ReferenceState(grid, constants)
        dynamics_stub = AnelasticDynamics(reference_state)
        boundary_conditions = NamedTuple()

        dynamics = materialize_dynamics(dynamics_stub, grid, boundary_conditions, constants)

        @test dynamics isa AnelasticDynamics
        @test dynamics.reference_state === reference_state
        @test dynamics.pressure_anomaly isa Field  # Now materialized
    end

    @testset "Pressure utilities" begin
        reference_state = ReferenceState(grid, constants; base_pressure=101325, potential_temperature=300)
        dynamics_stub = AnelasticDynamics(reference_state)
        dynamics = materialize_dynamics(dynamics_stub, grid, NamedTuple(), constants)

        # Test dynamics_pressure
        p̄ = dynamics_pressure(dynamics)
        @test p̄ === reference_state.pressure
        @test total_density(dynamics) === reference_state.density

        # Test pressure_anomaly (returns an AbstractOperation)
        p′ = pressure_anomaly(dynamics)
        @test p′ isa Oceananigans.AbstractOperations.AbstractOperation

        # Test total_pressure (returns an AbstractOperation)
        p = total_pressure(dynamics)
        @test p isa Oceananigans.AbstractOperations.AbstractOperation
    end
end

#####
##### CompressibleDynamics
#####

using Breeze: CompressibleDynamics
using Breeze.Thermodynamics: pressure_balanced_density

@testset "CompressibleDynamics [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(4, 4, 8), x=(0, 100), y=(0, 100), z=(0, 1000))

    @testset "Constructor" begin
        dynamics = CompressibleDynamics()
        @test dynamics isa CompressibleDynamics
        @test dynamics.dry_density === nothing  # Not materialized yet
        @test dynamics.standard_pressure == 1e5
        @test dynamics.base_pressure == 101325
    end

    @testset "materialize_dynamics" begin
        dynamics_stub = CompressibleDynamics()
        constants = ThermodynamicConstants()
        dynamics = materialize_dynamics(dynamics_stub, grid, NamedTuple(), constants)

        @test dynamics isa CompressibleDynamics
        @test dynamics.dry_density isa Field
        @test dynamics.pressure isa Field
        @test continuity_density(dynamics) === dynamics.dry_density
        @test dynamics_pressure(dynamics) === dynamics.pressure
        @test total_density(dynamics) === dynamics.total_density
    end

    @testset "materialize_dynamics seeds pressure" begin
        base_pressure = FT(100000)
        constants = ThermodynamicConstants(FT)

        dynamics_stub = CompressibleDynamics(; base_pressure, reference_state=nothing)
        dynamics = materialize_dynamics(dynamics_stub, grid, NamedTuple(), constants)
        @test all(Array(interior(dynamics.pressure)) .== base_pressure)

        automatic_stub = CompressibleDynamics(; base_pressure)
        automatic_dynamics = materialize_dynamics(automatic_stub, grid, NamedTuple(), constants)
        pressure = Array(interior(automatic_dynamics.pressure))
        reference_pressure = Array(interior(automatic_dynamics.reference_state.pressure))
        @test all(pressure .== reference_pressure)
    end
end

@testset "Pressure-balanced density [$(FT)]" for FT in test_float_types()
    ρ_background = FT(1.1)
    θ_background = FT(300)
    θ_initial = FT(303)

    ρ_initial = pressure_balanced_density(ρ_background, θ_background, θ_initial)

    @test ρ_initial < ρ_background
    @test ρ_initial * θ_initial ≈ ρ_background * θ_background
end

@testset "Moist CompressibleDynamics reference state [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT

    grid = RectilinearGrid(default_arch;
                           size = (8, 8, 8),
                           halo = (5, 5, 5),
                           x = (0, 100),
                           y = (0, 100),
                           z = (0, 1000))

    constants = ThermodynamicConstants(FT)
    base_pressure = FT(100000)
    standard_pressure = FT(100000)
    θ_reference(z) = FT(300) + FT(0.01) * z
    qᵛ_reference(z) = FT(0.012) * exp(-z / FT(1000))

    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(substeps=2);
                                    base_pressure,
                                    standard_pressure,
                                    reference_potential_temperature = θ_reference,
                                    reference_vapor_mass_fraction = qᵛ_reference)

    model = AtmosphereModel(grid; dynamics,
                            thermodynamic_constants = constants)

    reference_state = model.dynamics.reference_state
    θ_column = Field{Nothing, Nothing, Center}(grid)
    set!(θ_column, θ_reference)

    qᵛ_column = Field{Nothing, Nothing, Center}(grid)
    set!(qᵛ_column, qᵛ_reference)

    set!(model, θ=θ_column, qᵛ=qᵛ_column, ρ=reference_state.density)

    pressure_error = maximum(abs, interior(model.dynamics.pressure) .-
                                  interior(reference_state.pressure))
    pressure_scale = maximum(abs, interior(reference_state.pressure))

    @test pressure_error <= 100 * eps(FT) * pressure_scale

    θ_perturbed = CenterField(grid)
    set!(θ_perturbed, (x, y, z) -> θ_reference(z) + FT(1))

    ρ_balanced = CenterField(grid)
    set!(ρ_balanced, pressure_balanced_density(reference_state.density, θ_column, θ_perturbed))
    set!(model, θ=θ_perturbed, qᵛ=qᵛ_column, ρ=ρ_balanced)

    balanced_pressure_error = maximum(abs, interior(model.dynamics.pressure) .-
                                           interior(reference_state.pressure))

    @test balanced_pressure_error <= 100 * eps(FT) * pressure_scale
end

#####
##### ThermodynamicFormulations
#####

using Breeze: StaticEnergyFormulation, LiquidIcePotentialTemperatureFormulation
using Breeze.AtmosphereModels: materialize_formulation
using Breeze.AtmosphereModels: prognostic_thermodynamic_field_names
using Breeze.AtmosphereModels: additional_thermodynamic_field_names
using Breeze.AtmosphereModels: thermodynamic_density_name, thermodynamic_density

@testset "ThermodynamicFormulations [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(4, 4, 8), x=(0, 100), y=(0, 100), z=(0, 1000))
    constants = ThermodynamicConstants()
    reference_state = ReferenceState(grid, constants)
    dynamics_stub = AnelasticDynamics(reference_state)
    dynamics = materialize_dynamics(dynamics_stub, grid, NamedTuple(), constants)

    # Boundary conditions needed for materialization (must pass grid to respect topology)
    ccc = (Center(), Center(), Center())
    boundary_conditions = (ρθ = FieldBoundaryConditions(grid, ccc), ρs = FieldBoundaryConditions(grid, ccc))

    @testset "LiquidIcePotentialTemperature field naming (Symbol)" begin
        @test prognostic_thermodynamic_field_names(:LiquidIcePotentialTemperature) == (:ρθ,)
        @test additional_thermodynamic_field_names(:LiquidIcePotentialTemperature) == (:θ,)
        @test thermodynamic_density_name(:LiquidIcePotentialTemperature) == :ρθ
    end

    @testset "StaticEnergy field naming (Symbol)" begin
        @test prognostic_thermodynamic_field_names(:StaticEnergy) == (:ρs,)
        @test additional_thermodynamic_field_names(:StaticEnergy) == (:s,)
        @test thermodynamic_density_name(:StaticEnergy) == :ρs
    end

    @testset "materialize_formulation(:LiquidIcePotentialTemperature)" begin
        formulation = materialize_formulation(:LiquidIcePotentialTemperature, dynamics, grid, boundary_conditions)

        @test formulation isa LiquidIcePotentialTemperatureFormulation
        @test formulation.potential_temperature_density isa Field
        @test formulation.potential_temperature isa Field

        # Test struct methods
        @test prognostic_thermodynamic_field_names(formulation) == (:ρθ,)
        @test additional_thermodynamic_field_names(formulation) == (:θ,)
        @test thermodynamic_density_name(formulation) == :ρθ
        @test thermodynamic_density(formulation) === formulation.potential_temperature_density
    end

    @testset "materialize_formulation(:StaticEnergy)" begin
        formulation = materialize_formulation(:StaticEnergy, dynamics, grid, boundary_conditions)

        @test formulation isa StaticEnergyFormulation
        @test formulation.energy_density isa Field
        @test formulation.specific_energy isa Field

        # Test struct methods
        @test prognostic_thermodynamic_field_names(formulation) == (:ρs,)
        @test additional_thermodynamic_field_names(formulation) == (:s,)
        @test thermodynamic_density_name(formulation) == :ρs
        @test thermodynamic_density(formulation) === formulation.energy_density
    end

    @testset "Oceananigans.fields and prognostic_fields" begin
        θ_formulation = materialize_formulation(:LiquidIcePotentialTemperature, dynamics, grid, boundary_conditions)
        s_formulation = materialize_formulation(:StaticEnergy, dynamics, grid, boundary_conditions)

        # LiquidIcePotentialTemperature
        @test haskey(Oceananigans.fields(θ_formulation), :θ)
        @test haskey(Oceananigans.prognostic_fields(θ_formulation), :ρθ)

        # StaticEnergy
        @test haskey(Oceananigans.fields(s_formulation), :s)
        @test haskey(Oceananigans.prognostic_fields(s_formulation), :ρs)
    end
end

#####
##### BulkMicrophysics construction
#####

@testset "BulkMicrophysics construction [$(FT)]" for FT in test_float_types()
    # Test default construction
    bμp_default = BulkMicrophysics(FT)
    @test bμp_default.cloud_formation isa SaturationAdjustment
    @test bμp_default.categories === nothing
    @test bμp_default isa BulkMicrophysics{<:SaturationAdjustment, Nothing}

    # Test construction with explicit clouds scheme
    cloud_formation = SaturationAdjustment(FT; equilibrium=WarmPhaseEquilibrium())
    bμp_warm = BulkMicrophysics(; cloud_formation)
    @test bμp_warm.cloud_formation === cloud_formation
    @test bμp_warm.categories === nothing

    # Test construction with mixed-phase equilibrium
    cloud_formation_mixed = SaturationAdjustment(; equilibrium=MixedPhaseEquilibrium(FT))
    bμp_mixed = BulkMicrophysics(; cloud_formation=cloud_formation_mixed)
    @test bμp_mixed.cloud_formation === cloud_formation_mixed
    @test bμp_mixed.categories === nothing
end

#####
##### Basic thermodynamics
#####

using Breeze.Thermodynamics:
    MoistureMassFractions,
    StaticEnergyState,
    temperature,
    mixture_heat_capacity,
    temperature_from_potential_temperature,
    potential_temperature_from_temperature

@testset "Thermodynamics" begin
    thermo = ThermodynamicConstants()
    @test thermo.liquid.density == 1000
    @test thermo.ice.density == 917
    @test occursin("density=1000.0", sprint(show, thermo.liquid))

    adapted_thermo = adapt(CPU(), ThermodynamicConstants(Float32))
    @test adapted_thermo.liquid.density === Float32(1000)
    @test adapted_thermo.ice.density === Float32(917)

    # Test Saturation specific humidity calculation
    T = 293.15  # 20°C
    ρ = 1.2     # kg/m³
    q★ = Breeze.Thermodynamics.saturation_specific_humidity(T, ρ, thermo, thermo.liquid)
    @test q★ > 0
end

@testset "StaticEnergyState [$(FT)]" for FT in test_float_types()
    T = FT(253.15)
    p = FT(101325)
    z = FT(1000)
    thermo = ThermodynamicConstants(FT)

    # Reduced parameter sweep for faster testing (was 6×7×7 = 294, now 3×3×3 = 27)
    for qᵛ in (5e-3, 1.5e-2, 3e-2), qˡ in (0, 1.5e-4, 3e-4), qⁱ in (0, 1.5e-4, 3e-4)
        qᵛ = convert(FT, qᵛ)
        qˡ = convert(FT, qˡ)
        qⁱ = convert(FT, qⁱ)
        q = MoistureMassFractions(qᵛ, qˡ, qⁱ)
        cᵖᵐ = mixture_heat_capacity(q, thermo)
        g = thermo.gravitational_acceleration
        ℒˡ₀ = Breeze.Thermodynamics.absolute_zero_latent_heat(thermo, thermo.liquid)
        ℒⁱ₀ = Breeze.Thermodynamics.absolute_zero_latent_heat(thermo, thermo.ice)
        s = cᵖᵐ * T + g * z - ℒˡ₀ * qˡ - ℒⁱ₀ * qⁱ

        # Test with saturation adjustment
        𝒰 = StaticEnergyState(s, q, z, p)
        T★ = temperature(𝒰, thermo)
        @test T★ ≈ T
    end
end

@testset "Potential temperature convenience functions [$(FT)]" for FT in test_float_types()
    thermo = ThermodynamicConstants(FT)
    p = FT(101325)
    pˢᵗ = FT(1e5)
    T = FT(290)

    θ = potential_temperature_from_temperature(T, p, pˢᵗ, thermo)
    θ_default = potential_temperature_from_temperature(T, p, thermo)
    θ_integer_temperature = potential_temperature_from_temperature(290, p, pˢᵗ, thermo)

    @test θ != T
    @test temperature_from_potential_temperature(θ, p, pˢᵗ, thermo) ≈ T
    @test θ_default isa FT
    @test temperature_from_potential_temperature(θ_default, p, thermo) isa FT
    @test temperature_from_potential_temperature(θ_default, p, thermo) ≈ T
    @test θ_integer_temperature isa FT
    @test θ_integer_temperature ≈ θ
end

#####
##### Saturation vapor pressure
#####

using Breeze.Thermodynamics:
    TetensFormula,
    FlatauPolynomial,
    saturation_vapor_pressure,
    PlanarLiquidSurface,
    PlanarIceSurface,
    PlanarMixedPhaseSurface,
    absolute_zero_latent_heat,
    specific_heat_difference,
    vapor_gas_constant

function reference_mixed_surface_pressure(T, thermo, λ)
    ℒˡ₀ = absolute_zero_latent_heat(thermo, thermo.liquid)
    ℒⁱ₀ = absolute_zero_latent_heat(thermo, thermo.ice)
    Δcˡ = specific_heat_difference(thermo, thermo.liquid)
    Δcⁱ = specific_heat_difference(thermo, thermo.ice)

    ℒ₀ = λ * ℒˡ₀ + (one(λ) - λ) * ℒⁱ₀
    Δcᵝ = λ * Δcˡ + (one(λ) - λ) * Δcⁱ

    Tᵗʳ = thermo.triple_point_temperature
    pᵗʳ = thermo.triple_point_pressure
    Rᵛ = vapor_gas_constant(thermo)

    return pᵗʳ * (T / Tᵗʳ)^(Δcᵝ / Rᵛ) * exp((one(T) / Tᵗʳ - one(T) / T) * ℒ₀ / Rᵛ)
end

@testset "Saturation vapor pressure surfaces [$FT]" for FT in test_float_types()
    thermo = ThermodynamicConstants(FT)
    Tᵗʳ = thermo.triple_point_temperature
    temperatures = FT.((Tᵗʳ * FT(0.9), Tᵗʳ, Tᵗʳ * FT(1.1)))

    liquid_surface = PlanarLiquidSurface()
    ice_surface = PlanarIceSurface()
    rtol = FT === Float64 ? 1e-12 : FT(1e-5)

    @testset "Planar homogeneous surfaces" begin
        for T in temperatures
            pˡ = saturation_vapor_pressure(T, thermo, thermo.liquid)
            pⁱ = saturation_vapor_pressure(T, thermo, thermo.ice)

            @test saturation_vapor_pressure(T, thermo, liquid_surface) ≈ pˡ rtol=rtol
            @test saturation_vapor_pressure(T, thermo, ice_surface) ≈ pⁱ rtol=rtol
        end
    end

    @testset "Planar mixed-phase surfaces" begin
        for λ in (zero(FT), FT(0.5), one(FT))  # Reduced from 5 to 3 values
            surface = PlanarMixedPhaseSurface(λ)
            for T in temperatures
                p_surface = saturation_vapor_pressure(T, thermo, surface)
                p_reference = reference_mixed_surface_pressure(T, thermo, λ)

                @test p_surface ≈ p_reference rtol=rtol
            end
        end
    end
end

@testset "Tetens formula saturation vapor pressure [$FT]" for FT in test_float_types()
    tetens = TetensFormula()
    thermo = ThermodynamicConstants(; saturation_vapor_pressure=tetens)
    rtol = FT === Float64 ? eps(FT) : FT(1e-5)

    # Test at reference temperature (273.15 K): should return reference pressure
    Tᵣ = FT(273.15)
    pᵛ⁺_ref = saturation_vapor_pressure(Tᵣ, thermo, PlanarLiquidSurface())
    @test pᵛ⁺_ref ≈ FT(610) rtol=rtol

    # Test monotonicity: pressure increases with temperature (liquid)
    T_warm = FT(300)
    T_cold = FT(250)
    pᵛ⁺_warm = saturation_vapor_pressure(T_warm, thermo, PlanarLiquidSurface())
    pᵛ⁺_cold = saturation_vapor_pressure(T_cold, thermo, PlanarLiquidSurface())
    @test pᵛ⁺_warm > pᵛ⁺_ref > pᵛ⁺_cold

    # Test ice surface at reference temperature
    pⁱ_ref = saturation_vapor_pressure(Tᵣ, thermo, PlanarIceSurface())
    @test pⁱ_ref ≈ FT(610) rtol=rtol

    # Test monotonicity for ice
    pⁱ_warm = saturation_vapor_pressure(T_warm, thermo, PlanarIceSurface())
    pⁱ_cold = saturation_vapor_pressure(T_cold, thermo, PlanarIceSurface())
    @test pⁱ_warm > pⁱ_ref > pⁱ_cold

    # Verify analytic expressions for liquid
    pᵣ = FT(610)
    aˡ = FT(17.27)
    δTˡ = FT(35.85)
    T_test = FT(288)
    expected_liquid = pᵣ * exp(aˡ * (T_test - Tᵣ) / (T_test - δTˡ))
    @test saturation_vapor_pressure(T_test, thermo, PlanarLiquidSurface()) ≈ expected_liquid rtol=rtol

    # Verify analytic expressions for ice
    aⁱ = FT(21.875)
    δTⁱ = FT(7.65)
    expected_ice = pᵣ * exp(aⁱ * (T_test - Tᵣ) / (T_test - δTⁱ))
    @test saturation_vapor_pressure(T_test, thermo, PlanarIceSurface()) ≈ expected_ice rtol=rtol

    # Test mixed-phase surface: linear interpolation between liquid and ice
    for λ in (FT(0), FT(0.5), FT(1))
        surface = PlanarMixedPhaseSurface(λ)
        pˡ = saturation_vapor_pressure(T_test, thermo, PlanarLiquidSurface())
        pⁱ = saturation_vapor_pressure(T_test, thermo, PlanarIceSurface())
        expected_mixed = λ * pˡ + (1 - λ) * pⁱ
        @test saturation_vapor_pressure(T_test, thermo, surface) ≈ expected_mixed rtol=rtol
    end
end

@testset "Flatau vs Clausius-Clapeyron comparison [$FT]" for FT in test_float_types()
    flatau = FlatauPolynomial(FT)
    thermo_flatau = ThermodynamicConstants(FT; saturation_vapor_pressure=flatau)
    thermo_cc = ThermodynamicConstants(FT) # Default is Clausius-Clapeyron

    # the polynomial fits track the integrated CC form closely over the atmospheric range
    for T in FT.((240, 260, 285, 300, 310))
        pˡ_flatau = saturation_vapor_pressure(T, thermo_flatau, PlanarLiquidSurface())
        pˡ_cc = saturation_vapor_pressure(T, thermo_cc, PlanarLiquidSurface())
        @test pˡ_flatau ≈ pˡ_cc rtol=FT(0.01)
    end
    for T in FT.((200, 240, 260, 273))
        pⁱ_flatau = saturation_vapor_pressure(T, thermo_flatau, PlanarIceSurface())
        pⁱ_cc = saturation_vapor_pressure(T, thermo_cc, PlanarIceSurface())
        @test pⁱ_flatau ≈ pⁱ_cc rtol=FT(0.05)
    end

    # Below the fits' range (Tₘ = 193.16 K) the pressure follows a Clausius–Clapeyron tail that
    # matches the polynomial's value and slope at Tₘ. Regression for a constant clamp, which made
    # the saturation specific humidity at fixed density fall with warming below Tₘ.
    Tₘ = flatau.reference_temperature - flatau.minimum_temperature_offset
    # Float32 rounding in the polynomial near Tₘ is about 10⁻⁴ Pa, so take wider differences there
    δ = FT == Float64 ? FT(1e-2) : FT(1e-1)
    slope_rtol = FT == Float64 ? FT(0.05) : FT(0.2)
    ρ = FT(0.2) # near the tropical tropopause
    for surface in (PlanarLiquidSurface(), PlanarIceSurface(), PlanarMixedPhaseSurface(FT(0.3)))
        pᵛ⁺(T) = saturation_vapor_pressure(T, thermo_flatau, surface)

        # continuity and matching one-sided slopes at the junction
        @test pᵛ⁺(Tₘ - δ / 100) ≈ pᵛ⁺(Tₘ) rtol=FT(1e-3)
        left_slope = (pᵛ⁺(Tₘ) - pᵛ⁺(Tₘ - δ)) / δ
        right_slope = (pᵛ⁺(Tₘ + δ) - pᵛ⁺(Tₘ)) / δ
        @test left_slope > 0
        @test right_slope > 0
        @test left_slope ≈ right_slope rtol=slope_rtol

        # positive and increasing below Tₘ, vanishing toward absolute zero
        Ts = FT.((100, 150, 170, 180, 185, 190, 192, 193, 194, 195, 200))
        ps = pᵛ⁺.(Ts)
        @test all(>(0), ps)
        @test issorted(ps) && allunique(ps)
        @test 0 <= pᵛ⁺(FT(20)) < pᵛ⁺(FT(100)) * eps(FT)

        # the saturation specific humidity at fixed density increases with temperature
        qᵛ⁺ = [Breeze.Thermodynamics.saturation_specific_humidity(T, ρ, thermo_flatau, surface) for T in Ts]
        @test issorted(qᵛ⁺) && allunique(qᵛ⁺)
    end

    # The tail stays near the integrated Clausius–Clapeyron ice curve across the tropical
    # tropopause (the polynomial is already 6 % high at Tₘ); the constant clamp was 11× high at 180 K.
    for T in FT.((180, 185, 190))
        pⁱ_flatau = saturation_vapor_pressure(T, thermo_flatau, PlanarIceSurface())
        pⁱ_cc = saturation_vapor_pressure(T, thermo_cc, PlanarIceSurface())
        @test pⁱ_flatau ≈ pⁱ_cc rtol=FT(0.35)
    end

    # The tail's exponent is computed at construction in Float64. Evaluated in Float32 at Tₘ, where the
    # polynomial cancels to 10⁻⁵ of its largest term, it was 1.6 % off for ice, which put the
    # Float32 tail 14 % off at 150 K. What remains is the ~1 % rounding of the polynomial at Tₘ.
    thermo_flatau64 = ThermodynamicConstants(Float64; saturation_vapor_pressure=FlatauPolynomial(Float64))
    for surface in (PlanarLiquidSurface(), PlanarIceSurface()), T in FT.((120, 150, 180))
        @test saturation_vapor_pressure(T, thermo_flatau, surface) ≈
              saturation_vapor_pressure(Float64(T), thermo_flatau64, surface) rtol=0.015
    end

    # mixed-phase surface: λ-weighted blend of the liquid and ice polynomials. Regression for a
    # missing `saturation_vapor_pressure(..., ::PlanarMixedPhaseSurface)` method — without it,
    # `SaturationAdjustment` (which uses `MixedPhaseEquilibrium`) throws a `MethodError`, which also
    # breaks GPU kernel codegen (`InvalidIRError`).
    T_mixed = FT(268)
    pˡ = saturation_vapor_pressure(T_mixed, thermo_flatau, PlanarLiquidSurface())
    pⁱ = saturation_vapor_pressure(T_mixed, thermo_flatau, PlanarIceSurface())
    for λ in (FT(0), FT(0.5), FT(1))
        surface = PlanarMixedPhaseSurface(λ)
        @test saturation_vapor_pressure(T_mixed, thermo_flatau, surface) ≈ λ * pˡ + (1 - λ) * pⁱ
    end
end

@testset "Flatau mixed-phase SVP compiles on device [$FT]" for FT in test_float_types()
    flatau = FlatauPolynomial(FT)
    thermo = ThermodynamicConstants(FT; saturation_vapor_pressure = flatau)
    surface = PlanarMixedPhaseSurface(FT(0.4))
    # Broadcasting over a device array compiles a kernel that calls the mixed-phase SVP. On a GPU this
    # is the exact codegen that failed (InvalidIRError from a dynamic MethodError throw) when the
    # PlanarMixedPhaseSurface method was missing — SaturationAdjustment uses it every step. The
    # temperatures include the Clausius–Clapeyron tail below 193.16 K.
    Ts = Oceananigans.Architectures.on_architecture(default_arch, collect(FT, 170:5:290))
    p = saturation_vapor_pressure.(Ts, Ref(thermo), Ref(surface))
    @test all(isfinite, Array(p))
end

@testset "Tetens vs Clausius-Clapeyron comparison [$FT]" for FT in test_float_types()
    tetens = TetensFormula(FT)
    thermo_tetens = ThermodynamicConstants(FT; saturation_vapor_pressure=tetens)
    thermo_cc = ThermodynamicConstants(FT) # Default is Clausius-Clapeyron

    # Both formulas should agree reasonably well in the typical atmospheric range
    temperatures = FT.((260, 285, 300))  # Reduced from 4 to 3 temperatures

    for T in temperatures
        pˡ_tetens = saturation_vapor_pressure(T, thermo_tetens, PlanarLiquidSurface())
        pˡ_cc = saturation_vapor_pressure(T, thermo_cc, PlanarLiquidSurface())
        @test pˡ_tetens ≈ pˡ_cc rtol=FT(0.05)

        pⁱ_tetens = saturation_vapor_pressure(T, thermo_tetens, PlanarIceSurface())
        pⁱ_cc = saturation_vapor_pressure(T, thermo_cc, PlanarIceSurface())
        @test pⁱ_tetens ≈ pⁱ_cc rtol=FT(0.05)
    end
end

#####
##### BackgroundAtmosphere
#####

using Breeze.AtmosphereModels: BackgroundAtmosphere,
                               materialize_background_atmosphere,
                               radiation_flux_divergence,
                               _vmr_string

@testset "BackgroundAtmosphere" begin
    @testset "Default constructor" begin
        atm = BackgroundAtmosphere()
        @test atm.N₂ ≈ 0.78084
        @test atm.O₂ ≈ 0.20946
        @test atm.CO₂ ≈ 420e-6
        @test atm.CH₄ ≈ 1.8e-6
        @test atm.N₂O ≈ 330e-9
        @test atm.O₃ === Breeze.standard_ozone_profile
        @test atm.CFC₁₁ == 0.0
    end

    @testset "Custom constructor" begin
        atm = BackgroundAtmosphere(CO₂ = 400e-6, O₃ = 30e-9)
        @test atm.CO₂ ≈ 400e-6
        @test atm.O₃ ≈ 30e-9
        @test atm.N₂ ≈ 0.78084  # default preserved
    end

    @testset "standard_ozone_profile" begin
        O₃ = Breeze.standard_ozone_profile
        @test O₃(0) ≈ 3e-8 rtol=1e-3           # tropospheric background at the surface
        @test O₃(25e3) ≈ 8e-6 rtol=1e-3        # stratospheric peak
        @test O₃(50e3) < O₃(25e3)              # decays above the peak
        @test all(z -> O₃(z) > 0, 0:1e3:60e3)
    end

    @testset "Function-based O₃" begin
        ozone(z) = 30e-9 * (1 + z / 10000)
        atm = BackgroundAtmosphere(O₃ = ozone)
        @test atm.O₃ === ozone
    end

    @testset "_vmr_string" begin
        @test _vmr_string(0.0) === nothing
        @test _vmr_string(0.78084) == "0.78084"
        @test _vmr_string(420e-6) == "420.0 ppm"
        @test _vmr_string(330e-9) == "330.0 ppb"
        @test _vmr_string(1e-12) == "1.0e-12"
        # Non-number fallback
        f(z) = z
        @test _vmr_string(f) isa String
    end

    @testset "show method" begin
        atm = BackgroundAtmosphere(CO₂ = 400e-6, CH₄ = 1.8e-6, O₃ = 0.0)
        s = sprint(show, atm)
        @test occursin("BackgroundAtmosphere", s)
        @test occursin("active gases", s)
        @test occursin("CO₂", s)
        @test !occursin("O₃", s)  # O₃ = 0, should be hidden

        # With function O₃
        atm2 = BackgroundAtmosphere(O₃ = z -> 30e-9)
        s2 = sprint(show, atm2)
        @test occursin("O₃", s2)
    end

    @testset "materialize_background_atmosphere [$(FT)]" for FT in test_float_types()
        Oceananigans.defaults.FloatType = FT
        grid = RectilinearGrid(default_arch; size=8, z=(0, 10000),
                               topology=(Flat, Flat, Bounded))

        # Constant O₃
        atm = BackgroundAtmosphere(CO₂ = 400e-6, O₃ = 30e-9)
        matm = materialize_background_atmosphere(atm, grid)
        @test matm.CO₂ isa FT
        @test matm.CO₂ ≈ FT(400e-6)

        # Function O₃
        ozone(z) = 30e-9 * (1 + z / 10000)
        atm2 = BackgroundAtmosphere(O₃ = ozone)
        matm2 = materialize_background_atmosphere(atm2, grid)
        @test matm2.O₃ isa Oceananigans.Fields.AbstractField

        # Nothing atmosphere
        @test materialize_background_atmosphere(nothing, grid) === nothing
    end
end

#####
##### radiation_flux_divergence accessors
#####

@testset "radiation_flux_divergence" begin
    @test radiation_flux_divergence(nothing) === nothing

    # Inline Nothing accessor
    grid = RectilinearGrid(default_arch; size=4, z=(0, 100), topology=(Flat, Flat, Bounded))
    @test radiation_flux_divergence(1, 1, 1, grid, nothing) == zero(eltype(grid))
end

#####
##### materialize_surface_property
#####

using Breeze.AtmosphereModels: materialize_surface_property

# Extension point: downstream packages materialize property sources against grid + solar position.
struct TestSurfacePropertySource end
Breeze.AtmosphereModels.materialize_surface_property(::TestSurfacePropertySource, grid, solar_position) =
    convert(eltype(grid), 1//2)

@testset "materialize_surface_property [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(4, 4, 4), x=(0, 1), y=(0, 1), z=(0, 1))

    x = materialize_surface_property(0.2, grid)
    @test x isa FT
    @test x ≈ 0.2

    α = CenterField(grid)
    @test materialize_surface_property(α, grid) === α

    # The three-argument form falls back to the two-argument form...
    @test materialize_surface_property(0.2, grid, nothing) === materialize_surface_property(0.2, grid)

    # ...and dispatches to source-specific methods.
    @test materialize_surface_property(TestSurfacePropertySource(), grid, nothing) == FT(0.5)
end

#####
##### Backend-agnostic radiation helpers
#####

using Breeze.AtmosphereModels: column_index, resolve_surface_albedos, validate_surface_fractions,
                               constant_field_property, maybe_infer_solar_position,
                               compute_radiation_flux_divergence!,
                               bottom_face_pressure, top_face_pressure
using GPUArraysCore: @allowscalar
using Oceananigans.Fields: ConstantField
using Oceananigans.Units: kilometers

previous_float_type = Oceananigans.defaults.FloatType

@testset "Radiation interface helpers [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(2, 2, 4), x=(0, 1), y=(0, 1), z=[0, 100, 300, 600, 1000])

    @testset "column_index" begin
        Nx = 3
        @test column_index(1, 1, Nx) == 1
        @test column_index(3, 1, Nx) == 3
        @test column_index(1, 2, Nx) == 4
        @test column_index(2, 3, Nx) == 8
    end

    @testset "Surface fractions" begin
        @test isnothing(validate_surface_fractions(a = 0.5, b = ConstantField(0.98), c = CenterField(grid), d = nothing))
        @test_throws ArgumentError validate_surface_fractions(surface_albedo = 1.5)
        @test_throws ArgumentError validate_surface_fractions(surface_emissivity = ConstantField(-0.1))

        α = constant_field_property(0.2, FT)
        @test α isa ConstantField
        @test α.constant isa FT
        @test α.constant ≈ 0.2
        field = CenterField(grid)
        @test constant_field_property(field, FT) === field
    end

    @testset "resolve_surface_albedos" begin
        sp = FixedCosineZenith(0.5)
        direct, diffuse = resolve_surface_albedos(0.1, nothing, nothing, grid, sp)
        @test direct === diffuse
        @test direct isa FT
        @test direct ≈ 0.1

        direct, diffuse = resolve_surface_albedos(nothing, 0.2, 0.3, grid, sp)
        @test direct ≈ 0.2
        @test diffuse ≈ 0.3

        @test_throws ArgumentError resolve_surface_albedos(0.1, 0.2, nothing, grid, sp)
        @test_throws ArgumentError resolve_surface_albedos(nothing, 0.2, nothing, grid, sp)
        @test_throws ArgumentError resolve_surface_albedos(nothing, nothing, nothing, grid, sp)
    end

    @testset "maybe_infer_solar_position" begin
        column_grid = RectilinearGrid(default_arch; size=4, x=-70.0, y=42.0, z=(0, 1kilometers),
                                      topology=(Flat, Flat, Bounded))
        inferred = maybe_infer_solar_position(ApparentSolarPosition(), column_grid)
        @test inferred.coordinate == (-70, 42)

        explicit = ApparentSolarPosition(coordinate = (10, 20))
        @test maybe_infer_solar_position(explicit, column_grid) === explicit
        @test maybe_infer_solar_position(ApparentSolarPosition(), grid).coordinate === nothing
        @test maybe_infer_solar_position(FixedCosineZenith(0.5), column_grid) isa FixedCosineZenith
    end

    @testset "Boundary-face pressure and temperature" begin
        # Linear profiles are reproduced exactly by hydrostatic (constant ρ) and linear extrapolation.
        g = 10
        p = CenterField(grid)
        ρ = CenterField(grid)
        set!(p, (x, y, z) -> 1e5 - g * z)
        set!(ρ, 1)

        @allowscalar begin
            @test bottom_face_pressure(1, 1, grid, p, ρ, g) ≈ 1e5
            @test top_face_pressure(2, 2, grid, p, ρ, g) ≈ 1e5 - g * 1000
        end
    end

    @testset "compute_radiation_flux_divergence!" begin
        # Only the four flux fields and the divergence field are touched, so a NamedTuple stands in for the model.
        rtm = (upwelling_longwave_flux = ZFaceField(grid),
               downwelling_longwave_flux = ZFaceField(grid),
               upwelling_shortwave_flux = ZFaceField(grid),
               downwelling_shortwave_flux = ZFaceField(grid),
               flux_divergence = CenterField(grid))

        # F_net = 2z + 1: half from the upwelling longwave, half from the (negative) downwelling shortwave.
        set!(rtm.upwelling_longwave_flux, (x, y, z) -> 3z + 1)
        set!(rtm.downwelling_shortwave_flux, (x, y, z) -> -z)
        compute_radiation_flux_divergence!(rtm, grid)
        @test all(≈(-2), Array(interior(rtm.flux_divergence)))
    end
end
Oceananigans.defaults.FloatType = previous_float_type
