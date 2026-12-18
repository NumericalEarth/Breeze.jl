include(joinpath(@__DIR__, "setup.jl"))

using Test
using Breeze
using Breeze.BoundaryConditions
using Breeze.BoundaryConditions: PolynomialCoefficient,
                                 FittedStabilityFunction,
                                 StabilityFunction,
                                 RichardsonNumberMapping,
                                 neutral_coefficient_10m,
                                 bulk_richardson_number,
                                 bulk_to_flux_richardson_number,
                                 integrated_stability_momentum,
                                 integrated_stability_scalar,
                                 stability_correction_factor,
                                 wall_virtual_potential_temperature
using Breeze.AtmosphereModels.Diagnostics: saturation_total_specific_moisture
using Oceananigans
using Oceananigans.BoundaryConditions: BoundaryCondition, Bottom
using Oceananigans.Grids: XDirection
using GPUArraysCore: @allowscalar

@testset "PolynomialCoefficient [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    @allowscalar begin

    @testset "Constructor and defaults" begin
        # Test default constructor — uses FittedStabilityFunction
        coef = PolynomialCoefficient()
        @test coef.polynomial === nothing
        @test coef.roughness_length == 1.5e-4
        @test coef.stability_function isa FittedStabilityFunction
        @test coef.stability_function.scalar_roughness_length ≈ 1.5e-4 / 7.3

        # Scalar roughness length follows roughness_length / 7.3
        coef_custom_rl = PolynomialCoefficient(roughness_length = 1e-3)
        @test coef_custom_rl.stability_function.scalar_roughness_length ≈ 1e-3 / 7.3

        # FittedStabilityFunction embeds parameter structs
        sf = coef.stability_function
        @test sf.richardson_number_mapping isa RichardsonNumberMapping
        @test sf.stability_function isa StabilityFunction
        @test sf.richardson_number_mapping.strongly_stable_transition ≈ 0.2

        # Test explicit coefficients
        drag_coef = PolynomialCoefficient(polynomial = (0.142, 0.076, 2.7))
        @test drag_coef.polynomial == (0.142, 0.076, 2.7)

        heat_coef = PolynomialCoefficient(polynomial = (0.128, 0.068, 2.43))
        @test heat_coef.polynomial == (0.128, 0.068, 2.43)

        moisture_coef = PolynomialCoefficient(polynomial = (0.120, 0.070, 2.55))
        @test moisture_coef.polynomial == (0.120, 0.070, 2.55)

        # Test custom coefficients with no stability
        custom_coef = PolynomialCoefficient(
            polynomial = (1.0, 0.5, 0.1),
            roughness_length = 1e-3,
            stability_function = nothing
        )
        @test custom_coef.polynomial == (1.0, 0.5, 0.1)
        @test isnothing(custom_coef.stability_function)
    end

    @testset "Parameter structs" begin
        # Default RichardsonNumberMapping has Li et al. (2010) values
        mapping = RichardsonNumberMapping()
        @test mapping.stable_unstable_transition ≈ 0.0
        @test mapping.strongly_stable_transition ≈ 0.2
        @test mapping.aᵘ₁₁ ≈ 0.0450
        @test mapping.aᵘ₂₂ ≈ 0.8845
        @test mapping.aˢ₁₁ ≈ 0.7529

        # Custom thresholds
        mapping_custom = RichardsonNumberMapping(strongly_stable_transition = 0.3)
        @test mapping_custom.strongly_stable_transition ≈ 0.3

        # Default StabilityFunction
        params = StabilityFunction()
        @test params.γᴰ ≈ 19.3
        @test params.γᵀ ≈ 11.6
        @test params.a ≈ 1.0
        @test params.b ≈ 2/3
        @test params.c ≈ 5.0
        @test params.d ≈ 0.35

        # Custom parameters
        params_custom = StabilityFunction(γᴰ = 16.0, γᵀ = 12.0)
        @test params_custom.γᴰ ≈ 16.0
        @test params_custom.γᵀ ≈ 12.0
    end

    @testset "Neutral coefficient computation" begin
        # Test Large & Yeager form at U = 10 m/s
        coeffs = (0.142, 0.076, 2.7) .* 1e-3 # Large & Yeager (2009) drag coefficients
        U = 10.0
        U_min = 0.1
        C = neutral_coefficient_10m(coeffs, U, U_min)

        # Cᴰ = (0.142 + 0.076*10 + 2.7/10) × 10⁻³
        #     = (0.142 + 0.76 + 0.27) × 10⁻³
        #     = 1.172 × 10⁻³
        @test C ≈ 1.172e-3 atol=1e-6

        # Test at low wind speed
        U_low = 1.0
        C_low = neutral_coefficient_10m(coeffs, U_low, U_min)
        # Cᴰ = (0.142 + 0.076*1 + 2.7/1) × 10⁻³ = 2.918 × 10⁻³
        @test C_low ≈ 2.918e-3 atol=1e-6

        # Test at high wind speed
        U_high = 20.0
        C_high = neutral_coefficient_10m(coeffs, U_high, U_min)
        # Cᴰ = (0.142 + 0.076*20 + 2.7/20) × 10⁻³
        #     = (0.142 + 1.52 + 0.135) × 10⁻³ = 1.797 × 10⁻³
        @test C_high ≈ 1.797e-3 atol=1e-6
    end

    @testset "Bulk Richardson number" begin
        z = 10.0
        θᵥ_sfc = 290.0
        U = 10.0
        U_min = 0.1
        g = ThermodynamicConstants(Float64).gravitational_acceleration

        # Unstable case: warm surface (θᵥ < θᵥ_sfc)
        θᵥ_unstable = 288.0
        Ri_unstable = bulk_richardson_number(z, θᵥ_unstable, θᵥ_sfc, U, U_min, g)
        @test Ri_unstable < 0

        # Neutral case: same temperature
        Ri_neutral = bulk_richardson_number(z, θᵥ_sfc, θᵥ_sfc, U, U_min, g)
        @test Ri_neutral ≈ 0.0 atol=1e-10

        # Stable case: cold surface (θᵥ > θᵥ_sfc)
        θᵥ_stable = 292.0
        Ri_stable = bulk_richardson_number(z, θᵥ_stable, θᵥ_sfc, U, U_min, g)
        @test Ri_stable > 0
    end

    @testset "Li et al. (2010) Riᴮ → ζ mapping" begin
        α = log(1e4)  # z/ℓ = 10⁴
        β = log(7.3)  # ℓ/ℓh = 7.3
        mapping = RichardsonNumberMapping()

        # Neutral: Riᴮ = 0 gives ζ = 0
        @test bulk_to_flux_richardson_number(0.0, α, β, mapping) ≈ 0.0 atol=1e-10

        # Unstable: Riᴮ < 0 gives ζ < 0
        @test bulk_to_flux_richardson_number(-0.5, α, β, mapping) < 0
        @test bulk_to_flux_richardson_number(-1.0, α, β, mapping) < 0

        # Stable: Riᴮ > 0 gives ζ > 0
        @test bulk_to_flux_richardson_number(0.1, α, β, mapping) > 0
        @test bulk_to_flux_richardson_number(0.5, α, β, mapping) > 0

        # Monotonicity: more unstable → more negative ζ
        @test bulk_to_flux_richardson_number(-1.0, α, β, mapping) < bulk_to_flux_richardson_number(-0.5, α, β, mapping)

        # Free convection (light wind, Riᴮ ≪ 0) stays unstable: the quadratic fit is held at its vertex
        # rather than turning back through zero to stable ζ
        ζ_free = [bulk_to_flux_richardson_number(Riᴮ, α, β, mapping) for Riᴮ in (-10.0, -50.0, -500.0)]
        @test all(ζ_free .< bulk_to_flux_richardson_number(-1.0, α, β, mapping))
        @test issorted(ζ_free; rev=true) || all(ζ_free .≈ ζ_free[end])

        # At a 37 m first level over the ocean the unstable fit turns back through zero near
        # Riᴮ ≈ -17, and light winds give Riᴮ ~ -100. Over the whole unstable range ζ is negative,
        # never increases as Riᴮ decreases, and is constant below the vertex.
        α₃₇ = log(37 / 1.5e-4)
        Riᴮ_sweep = range(-200, -1e-3, length=2001)
        ζ_sweep = [bulk_to_flux_richardson_number(Riᴮ, α₃₇, β, mapping) for Riᴮ in Riᴮ_sweep]
        @test all(ζ_sweep .< 0)
        @test issorted(ζ_sweep)
        @test bulk_to_flux_richardson_number(-60.0, α₃₇, β, mapping) == bulk_to_flux_richardson_number(-200.0, α₃₇, β, mapping)
        @test bulk_to_flux_richardson_number(-60.0, α₃₇, β, mapping) < bulk_to_flux_richardson_number(-1.0, α₃₇, β, mapping)

        # Monotonicity: more stable → more positive ζ
        @test bulk_to_flux_richardson_number(0.5, α, β, mapping) > bulk_to_flux_richardson_number(0.1, α, β, mapping)

        # Test with β = 0 (ℓ = ℓh)
        β0 = 0.0
        @test bulk_to_flux_richardson_number(0.0, α, β0, mapping) ≈ 0.0 atol=1e-10
        @test bulk_to_flux_richardson_number(-1.0, α, β0, mapping) < 0
        @test bulk_to_flux_richardson_number(0.5, α, β0, mapping) > 0

        # Test across regime boundaries
        ζ_weakly = bulk_to_flux_richardson_number(0.19, α, β, mapping)
        ζ_strongly = bulk_to_flux_richardson_number(0.21, α, β, mapping)
        @test ζ_weakly > 0
        @test ζ_strongly > 0
    end

    @testset "Integrated stability functions Ψᴰ and Ψᵀ" begin
        params = StabilityFunction()

        # At ζ = 0, both Ψᴰ and Ψᵀ should be 0 (continuity)
        @test integrated_stability_momentum(0.0, params) ≈ 0.0 atol=1e-10
        @test integrated_stability_scalar(0.0, params) ≈ 0.0 atol=1e-10

        # Unstable (ζ < 0): Ψ > 0
        @test integrated_stability_momentum(-1.0, params) > 0
        @test integrated_stability_scalar(-1.0, params) > 0

        # Stable (ζ > 0): Ψ < 0
        @test integrated_stability_momentum(1.0, params) < 0
        @test integrated_stability_scalar(1.0, params) < 0

        # Monotonicity: more unstable → larger positive Ψ
        @test integrated_stability_momentum(-2.0, params) > integrated_stability_momentum(-1.0, params)
        @test integrated_stability_scalar(-2.0, params) > integrated_stability_scalar(-1.0, params)

        # Monotonicity: more stable → more negative Ψ
        @test integrated_stability_momentum(2.0, params) < integrated_stability_momentum(1.0, params)
        @test integrated_stability_scalar(2.0, params) < integrated_stability_scalar(1.0, params)

        # Known reference values (computed from Hogström/Beljaars-Holtslag formulas)
        @test integrated_stability_momentum(-1.0, params) ≈ 1.215 atol=0.01
        @test integrated_stability_scalar(-1.0, params) ≈ 1.644 atol=0.01
        @test integrated_stability_momentum(1.0, params) ≈ -4.282 atol=0.01
        @test integrated_stability_scalar(1.0, params) ≈ -4.434 atol=0.01
    end

    @testset "Stability correction factors" begin
        α = 10.0
        β = 2.0

        # Neutral (Ψᴰ = Ψᵀ = 0): factor = 1
        @test stability_correction_factor(α, β, 0.0, 0.0, Val(:momentum)) ≈ 1.0
        @test stability_correction_factor(α, β, 0.0, 0.0, Val(:scalar)) ≈ 1.0

        # Unstable (positive Ψ): factor > 1
        @test stability_correction_factor(α, β, 1.0, 1.0, Val(:momentum)) > 1.0
        @test stability_correction_factor(α, β, 1.0, 1.0, Val(:scalar)) > 1.0

        # Stable (negative Ψ): factor < 1
        @test stability_correction_factor(α, β, -2.0, -2.0, Val(:momentum)) < 1.0
        @test stability_correction_factor(α, β, -2.0, -2.0, Val(:scalar)) < 1.0

        # Exact momentum correction: [α/(α - Ψᴰ)]²
        Ψᴰ = 1.5
        expected_momentum = (α / (α - Ψᴰ))^2
        @test stability_correction_factor(α, β, Ψᴰ, 0.0, Val(:momentum)) ≈ expected_momentum

        # Exact scalar correction: [α/(α - Ψᴰ)] × [βh/(βh - Ψᵀ)]
        Ψᵀ = 1.0
        βh = α + β
        expected_scalar = (α / (α - Ψᴰ)) * (βh / (βh - Ψᵀ))
        @test stability_correction_factor(α, β, Ψᴰ, Ψᵀ, Val(:scalar)) ≈ expected_scalar

        # Momentum and scalar corrections differ
        f_m = stability_correction_factor(α, β, 1.0, 1.0, Val(:momentum))
        f_h = stability_correction_factor(α, β, 1.0, 1.0, Val(:scalar))
        @test f_m != f_h

        # Nothing transfer_type defaults to momentum
        @test stability_correction_factor(α, β, Ψᴰ, 0.0, nothing) ≈ expected_momentum
    end

    @testset "FittedStabilityFunction callable interface" begin
        sf = FittedStabilityFunction(1.5e-4 / 7.3)
        α = log(1e4)
        β = log(7.3)

        # Neutral: correction factor ≈ 1
        @test sf(0.0, α, β) ≈ 1.0 atol=1e-10

        # Unstable: correction factor > 1
        @test sf(-0.1, α, β) > 1.0

        # Stable: correction factor < 1
        @test sf(0.1, α, β) < 1.0

        # Scalar correction differs from momentum
        f_m = sf(-0.1, α, β, Val(:momentum))
        f_s = sf(-0.1, α, β, Val(:scalar))
        @test f_m != f_s
    end

    @testset "Surface virtual potential temperature includes Exner reduction" begin
        grid = RectilinearGrid(default_arch; size=(1, 1, 1), x=(0, 100), y=(0, 100), z=(0, 20))
        constants = ThermodynamicConstants(FT)
        surface = PlanarLiquidSurface()
        Tˢ = FT(300)
        pˢ = FT(8e4)
        pˢᵗ = FT(1e5)

        qᵛ⁺ = Breeze.AtmosphereModels.Diagnostics.saturation_total_specific_moisture(Tˢ, pˢ,
                                                                                      constants,
                                                                                      surface)
        Rᵈ = dry_air_gas_constant(constants)
        Rᵛ = vapor_gas_constant(constants)
        cᵖᵈ = constants.dry_air.heat_capacity
        Πᵈˢ = (pˢ / pˢᵗ)^(Rᵈ / cᵖᵈ)
        θᵥˢ_expected = Tˢ / Πᵈˢ * (1 + (Rᵛ / Rᵈ - 1) * qᵛ⁺)
        θᵥˢ = wall_virtual_potential_temperature(Tˢ, pˢ, pˢᵗ, constants, surface)
        @test θᵥˢ ≈ θᵥˢ_expected
        @test θᵥˢ > Tˢ * FT(1.05)

        θᵥ_field = CenterField(grid)
        set!(θᵥ_field, θᵥˢ)
        qᵛ_field = CenterField(grid)
        fields = (; qᵛ=qᵛ_field)
        coef = PolynomialCoefficient((FT(0.142), FT(0.076), FT(2.7)), FT(1.5e-4), FT(0.1),
                                     FittedStabilityFunction(FT(1.5e-4 / 7.3)), surface, FT(1),
                                     θᵥ_field, pˢᵗ, constants, Val(:momentum))
        C = coef(1, 1, 1, grid, Bottom(), FT(10), Tˢ, fields, pˢ)
        C_neutral = neutral_coefficient_10m(coef.polynomial, FT(10), coef.minimum_wind_speed)
        @test C ≈ C_neutral
    end

    @testset "Callable interface" begin
        # Create a simple grid with first cell center at 10m
        grid = RectilinearGrid(default_arch; size=(1, 1, 1), x=(0, 100), y=(0, 100), z=(0, 20))

        # Test evaluation with no stability correction
        coef = PolynomialCoefficient(
            polynomial = (0.142, 0.076, 2.7) .* 1e-3,
            stability_function = nothing
        )
        U = 10.0
        Tˢ = 290.0
        pˢ = 1e5
        qᵛ_field = CenterField(grid)  # dry air in the first cell
        fields = (; qᵛ=qᵛ_field)
        C = coef(1, 1, 1, grid, Bottom(), U, Tˢ, fields, pˢ)
        @test C isa Number
        @test C > 0

        # Test with FittedStabilityFunction — need a VPT field
        θᵥ_field = CenterField(grid)
        set!(θᵥ_field, 288.0)  # cooler than surface → unstable

        coef_fitted = PolynomialCoefficient(
            (0.142, 0.076, 2.7) .* 1e-3, # polynomial
            1.5e-4,                   # roughness_length
            0.1,                      # minimum_wind_speed
            FittedStabilityFunction(1.5e-4 / 7.3),
            Breeze.PlanarLiquidSurface(),
            1.0,                      # moisture_availability
            θᵥ_field,
            1e5,
            Breeze.Thermodynamics.ThermodynamicConstants(),
            Val(:momentum)
        )
        C_fitted = coef_fitted(1, 1, 1, grid, Bottom(), U, Tˢ, fields, pˢ)
        @test C_fitted isa Number
        @test C_fitted > 0
        # Unstable conditions should enhance transfer
        @test C_fitted > C
    end

    @testset "Integration with BulkDrag" begin
        # Test that PolynomialCoefficient works with BulkDrag constructor
        coef = PolynomialCoefficient()
        SST(x, y) = 300.0
        bc = Breeze.BulkDrag(coefficient = coef, gustiness = 0.5, surface_temperature = SST)
        @test bc isa BoundaryCondition
        # Coefficient should have been materialized with momentum coefficients
        @test bc.condition.coefficient.polynomial == default_neutral_drag_polynomial
        @test bc.condition.gustiness == 0.5
        @test bc.condition.surface_temperature === SST
        @test bc.condition.coefficient.transfer_type === Val(:momentum)
    end

    @testset "Integration with BulkSensibleHeatFlux" begin
        # Test that PolynomialCoefficient works with BulkSensibleHeatFlux
        coef = PolynomialCoefficient()
        SST(x, y) = 300.0
        bc = Breeze.BulkSensibleHeatFlux(coefficient = coef, surface_temperature = SST)
        @test bc isa BoundaryCondition
        # Coefficient should have been materialized with sensible heat coefficients
        @test bc.condition.coefficient.polynomial == default_neutral_sensible_heat_polynomial
        @test bc.condition.coefficient.transfer_type === Val(:scalar)
    end

    @testset "Integration with BulkVaporFlux" begin
        # Test that PolynomialCoefficient works with BulkVaporFlux
        coef = PolynomialCoefficient()
        SST(x, y) = 300.0
        bc = Breeze.BulkVaporFlux(coefficient = coef, surface_temperature = SST)
        @test bc isa BoundaryCondition
        # Coefficient should have been materialized with latent heat coefficients
        @test bc.condition.coefficient.polynomial == default_neutral_latent_heat_polynomial
        @test bc.condition.coefficient.transfer_type === Val(:scalar)
    end

    @testset "moisture_availability" begin
        # The surface humidity entering the stability correction is qˢ = β qᵛ⁺ + (1 - β) qᵛ: a
        # saturated surface (β = 1) carries its saturation humidity and a dry one (β = 0) the
        # humidity of the air above it, so that its virtual potential temperature has no moisture
        # contribution of its own.
        constants = ThermodynamicConstants(FT)
        Tˢ = FT(265)
        pˢ = FT(1e5)
        pˢᵗ = FT(1e5)
        qᵛ = FT(1e-3)
        surface = PlanarLiquidSurface()
        δᵛᵈ = vapor_gas_constant(constants) / dry_air_gas_constant(constants) - 1

        θᵥˢ_saturated = wall_virtual_potential_temperature(Tˢ, pˢ, pˢᵗ, constants, surface, 1, qᵛ)
        θᵥˢ_dry = wall_virtual_potential_temperature(Tˢ, pˢ, pˢᵗ, constants, surface, 0, qᵛ)
        θᵥˢ_half = wall_virtual_potential_temperature(Tˢ, pˢ, pˢᵗ, constants, surface, FT(0.5), qᵛ)

        @test θᵥˢ_saturated == wall_virtual_potential_temperature(Tˢ, pˢ, pˢᵗ, constants, surface)
        @test θᵥˢ_saturated > θᵥˢ_dry > Tˢ
        # pˢ = pˢᵗ here, so the Exner factor is unity and θᵥˢ reduces to Tˢ (1 + δᵛᵈ qᵛ)
        @test θᵥˢ_dry ≈ Tˢ * (1 + δᵛᵈ * qᵛ)
        @test θᵥˢ_half ≈ (θᵥˢ_saturated + θᵥˢ_dry) / 2

        @test PolynomialCoefficient().moisture_availability == 1
        coef = PolynomialCoefficient(moisture_availability = 0)
        @test coef.moisture_availability == 0
        @test_throws ArgumentError PolynomialCoefficient(moisture_availability = 2)

        # The value survives materialization
        bc = Breeze.BulkDrag(coefficient = coef, surface_temperature = Tˢ)
        @test bc.condition.coefficient.moisture_availability == 0
    end

    @testset "FilteredSurfaceVelocities construction" begin
        grid = RectilinearGrid(default_arch; size=(4, 4, 4), x=(0, 100), y=(0, 100), z=(0, 40))

        # The timescale has no default and must be positive and finite
        @test_throws UndefKeywordError FilteredSurfaceVelocities(grid)
        @test_throws ArgumentError FilteredSurfaceVelocities(grid; filter_timescale=0)
        @test_throws ArgumentError FilteredSurfaceVelocities(grid; filter_timescale=Inf)
        @test_throws ArgumentError FilteredSurfaceVelocities(grid; filter_timescale=NaN)

        fv = FilteredSurfaceVelocities(grid; filter_timescale=60.0)
        @test fv.height === nothing
        @test size(fv.u) == (4, 4, 1)
        @test size(fv.v) == (4, 4, 1)
        @test size(fv.Δθᵥ) == (4, 4, 1)
        @test fv.last_update[] == -1
        @test fv.last_Δθᵥ_update[] == -1

        # With explicit height and timescale
        fv2 = FilteredSurfaceVelocities(grid; height=10.0, filter_timescale=60.0)
        @test fv2.height == 10.0
        @test fv2.filter_timescale == 60.0
    end

    @testset "FilteredSurfaceScalar construction" begin
        grid = RectilinearGrid(default_arch; size=(4, 4, 4), x=(0, 100), y=(0, 100), z=(0, 40))

        fs = FilteredSurfaceScalar(grid; height=10.0, filter_timescale=120.0)
        @test fs.height == 10.0
        @test fs.filter_timescale == 120.0
        @test size(fs.field) == (4, 4, 1)
        @test fs.last_update[] == -1

        @test_throws UndefKeywordError FilteredSurfaceScalar(grid)
        @test_throws ArgumentError FilteredSurfaceScalar(grid; filter_timescale=-1)
        @test_throws ArgumentError FilteredSurfaceScalar(grid; filter_timescale=Inf)

        fs0 = FilteredSurfaceScalar(grid; filter_timescale=120.0)
        @test fs0.height === nothing
    end

    @testset "FilteredSurfaceVelocities update!" begin
        grid = RectilinearGrid(default_arch; size=(4, 4, 4), x=(0, 100), y=(0, 100), z=(0, 40))
        fv = FilteredSurfaceVelocities(grid; filter_timescale=10.0)

        # Create mock velocity fields
        u = XFaceField(grid)
        v = YFaceField(grid)
        set!(u, 5.0)
        set!(v, 3.0)
        velocities = (; u, v)

        # Initial update from zero: ū = (0 + ε*5) / (1+ε) with ε = Δt/τ = 1/10
        Breeze.BoundaryConditions.update!(fv, velocities, grid, 1.0)
        ε = 1.0 / 10.0
        expected_u = (0.0 + ε * 5.0) / (1 + ε)
        expected_v = (0.0 + ε * 3.0) / (1 + ε)
        @test fv.u[1, 1, 1] ≈ expected_u atol=1e-10
        @test fv.v[1, 1, 1] ≈ expected_v atol=1e-10

        # Second update: filter should integrate further toward the input
        Breeze.BoundaryConditions.update!(fv, velocities, grid, 1.0)
        expected_u2 = (expected_u + ε * 5.0) / (1 + ε)
        expected_v2 = (expected_v + ε * 3.0) / (1 + ε)
        @test fv.u[1, 1, 1] ≈ expected_u2 atol=1e-10
        @test fv.v[1, 1, 1] ≈ expected_v2 atol=1e-10

        # Initialization samples the current state directly, discarding old data including NaNs
        set!(fv.u, NaN)
        set!(fv.v, NaN)
        Breeze.BoundaryConditions.initialize!(fv, velocities, grid)
        @test fv.u[1, 1, 1] == 5
        @test fv.v[1, 1, 1] == 3
    end

    @testset "FilteredSurfaceScalar update!" begin
        grid = RectilinearGrid(default_arch; size=(4, 4, 4), x=(0, 100), y=(0, 100), z=(0, 40))
        fs = FilteredSurfaceScalar(grid; filter_timescale=20.0)

        θ = CenterField(grid)
        set!(θ, 300.0)

        Breeze.BoundaryConditions.update!(fs, θ, grid, 2.0)
        ε = 2.0 / 20.0
        expected = (0.0 + ε * 300.0) / (1 + ε)
        @test fs.field[1, 1, 1] ≈ expected atol=1e-10

        set!(fs.field, NaN)
        Breeze.BoundaryConditions.initialize!(fs, θ, grid)
        @test fs.field[1, 1, 1] == 300
    end

    @testset "FilteredSurfaceVelocities Δθᵥ update!" begin
        grid = RectilinearGrid(default_arch; size=(4, 4, 4), x=(0, 100), y=(0, 100), z=(0, 40))
        fv = FilteredSurfaceVelocities(grid; filter_timescale=20.0)

        # The filter stores the surface-layer difference θᵥ(z₁) - θᵥˢ, formed from the
        # instantaneous state by a materialized coefficient and the surface temperature
        θᵥ_field = CenterField(grid)
        set!(θᵥ_field, 305.0)
        qᵛ_field = CenterField(grid)
        set!(qᵛ_field, 1e-3)
        constants = Breeze.Thermodynamics.ThermodynamicConstants()
        surface = Breeze.PlanarLiquidSurface()
        pˢᵗ = 1e5
        coef = PolynomialCoefficient((0.142, 0.076, 2.7) .* 1e-3, 1.5e-4, 0.1, FittedStabilityFunction(1.5e-4 / 7.3),
                                     surface, 0.5, θᵥ_field, pˢᵗ, constants, Val(:momentum))
        Tˢ = 300.0

        # The pressure and density the surface-layer state supplies, and the bottom-face pressure
        # the coefficient therefore sees
        p_field = CenterField(grid)
        ρ_field = CenterField(grid)
        set!(p_field, 1e5)
        set!(ρ_field, 0)
        fields = (; qᵛ=qᵛ_field, p=p_field, ρ=ρ_field)
        pˢ = 1e5

        θᵥˢ = wall_virtual_potential_temperature(Tˢ, pˢ, pˢᵗ, constants, surface, 0.5, 1e-3)
        Δθᵥ = 305.0 - θᵥˢ
        @test Breeze.BoundaryConditions.surface_layer_Δθᵥ(1, 1, 1, grid, coef, Tˢ, fields, pˢ) ≈ Δθᵥ

        clock = Oceananigans.TimeSteppers.Clock(time=0.0)
        Breeze.BoundaryConditions.update_Δθᵥ!(fv, coef, Tˢ, grid, clock, 2.0, fields)
        ε = 2.0 / 20.0
        expected = (0.0 + ε * Δθᵥ) / (1 + ε)
        @test fv.Δθᵥ[1, 1, 1] ≈ expected atol=1e-10

        # Initialize sets the field directly from the current difference (no time integration)
        Breeze.BoundaryConditions.initialize_Δθᵥ!(fv, coef, Tˢ, grid, clock, fields)
        @test fv.Δθᵥ[1, 1, 1] ≈ Δθᵥ atol=1e-10

        set!(fv.Δθᵥ, NaN)
        Breeze.BoundaryConditions.initialize_Δθᵥ!(fv, coef, Tˢ, grid, clock, fields)
        @test fv.Δθᵥ[1, 1, 1] ≈ Δθᵥ
    end

    # `materialize_coefficient` always installs a `NearWallVirtualPotentialTemperature`, which
    # carries no fields of its own and evaluates itself from the surface-layer tuple. The forms that
    # cannot receive that tuple used to exist and would dereference `nothing.p`; they are gone, and
    # the live diagnostic is exercised here against the field it is supposed to reproduce.
    @testset "Materialized coefficient evaluates θᵥ from the live fields [$FT]" begin
        grid = RectilinearGrid(default_arch; size=(4, 4, 4), x=(0, 100), y=(0, 100), z=(0, 40))
        constants = ThermodynamicConstants(FT)
        model = AtmosphereModel(grid; thermodynamic_constants=constants,
                                dynamics=CompressibleDynamics())
        set!(model; ρ=1, θ=FT(300), qᵗ=0)

        bare = PolynomialCoefficient((0.142, 0.076, 2.7), FT(1.5e-4), FT(0.1),
                                     FittedStabilityFunction(FT(1.5e-4 / 7.3)),
                                     Breeze.PlanarLiquidSurface(), FT(1), nothing, FT(1e5),
                                     constants, Val(:momentum))
        coef = Breeze.BoundaryConditions.materialize_coefficient(bare, grid, model.dynamics,
                                                                 nothing, constants, Val(:momentum))
        @test coef.virtual_potential_temperature isa
              Breeze.BoundaryConditions.NearWallVirtualPotentialTemperature

        fields = Breeze.BoundaryConditions.surface_layer_state(model)
        U, Tˢ, pˢ = FT(5), FT(292), FT(101325)
        C = @allowscalar coef(1, 1, 1, grid, Bottom(), U, Tˢ, fields, pˢ)
        @test C isa FT
        @test isfinite(C) && C > 0

        # The instantaneous diagnostic must agree with the `VirtualPotentialTemperature` operation
        # the model exposes — it is the same quantity, reached through the field tuple instead of a
        # captured `KernelFunctionOperation`.
        θᵥ_operation = Field(VirtualPotentialTemperature(model))
        compute!(θᵥ_operation)
        θᵥ_boundary = @allowscalar Breeze.BoundaryConditions.near_wall_virtual_potential_temperature(
            1, 1, 1, grid, coef.virtual_potential_temperature, fields)
        @test θᵥ_boundary ≈ @allowscalar(θᵥ_operation[1, 1, 1]) rtol=1e-6

        # Passing the tuple is mandatory: there is no method that silently omits it.
        @test !hasmethod(typeof(coef), Tuple{Int, Int, Int, typeof(grid), Bottom, FT, FT, FT})
        @test !hasmethod(typeof(coef), Tuple{Int, Int, Int, typeof(grid), Bottom, FT, FT, FT, Nothing})
    end

    @testset "BulkDrag with filtered_velocities" begin
        grid = RectilinearGrid(default_arch; size=(4, 4, 4), x=(0, 100), y=(0, 100), z=(0, 40))
        fv = FilteredSurfaceVelocities(grid; filter_timescale=60.0)

        # Test construction
        bc = Breeze.BulkDrag(coefficient=1e-3, gustiness=0.5, filtered_velocities=fv)
        @test bc isa BoundaryCondition
        @test bc.condition.filtered_velocities === fv
        @test bc.condition.gustiness == 0.5

        # Test with PolynomialCoefficient
        coef = PolynomialCoefficient()
        SST(x, y) = 300.0
        bc2 = Breeze.BulkDrag(coefficient=coef, surface_temperature=SST, filtered_velocities=fv)
        @test bc2.condition.filtered_velocities === fv
        @test bc2.condition.coefficient.polynomial == default_neutral_drag_polynomial
    end

    @testset "BulkSensibleHeatFlux with filtered_velocities" begin
        grid = RectilinearGrid(default_arch; size=(4, 4, 4), x=(0, 100), y=(0, 100), z=(0, 40))
        fv = FilteredSurfaceVelocities(grid; height=10.0, filter_timescale=60.0)

        coef = PolynomialCoefficient()
        SST(x, y) = 300.0
        bc = Breeze.BulkSensibleHeatFlux(coefficient=coef, surface_temperature=SST,
                                          filtered_velocities=fv)
        @test bc isa BoundaryCondition
        @test bc.condition.filtered_velocities === fv
        # filtered_scalar is not yet created (created during materialization)
        @test bc.condition.filtered_scalar === nothing
    end

    @testset "BulkVaporFlux with filtered_velocities" begin
        grid = RectilinearGrid(default_arch; size=(4, 4, 4), x=(0, 100), y=(0, 100), z=(0, 40))
        fv = FilteredSurfaceVelocities(grid; filter_timescale=60.0)

        coef = PolynomialCoefficient()
        SST(x, y) = 300.0
        bc = Breeze.BulkVaporFlux(coefficient=coef, surface_temperature=SST,
                                   filtered_velocities=fv)
        @test bc isa BoundaryCondition
        @test bc.condition.filtered_velocities === fv
        @test bc.condition.filtered_scalar === nothing
    end

    @testset "Backward compatibility — filtered_velocities=nothing" begin
        # Verify existing constructors still work with default nothing
        bc_drag = Breeze.BulkDrag(coefficient=1e-3)
        @test bc_drag.condition.filtered_velocities === nothing

        SST(x, y) = 300.0
        bc_heat = Breeze.BulkSensibleHeatFlux(coefficient=1e-3, surface_temperature=SST)
        @test bc_heat.condition.filtered_velocities === nothing
        @test bc_heat.condition.filtered_scalar === nothing

        bc_vapor = Breeze.BulkVaporFlux(coefficient=1e-3, surface_temperature=SST)
        @test bc_vapor.condition.filtered_velocities === nothing
        @test bc_vapor.condition.filtered_scalar === nothing
    end

    @testset "Height-aware PolynomialCoefficient" begin
        grid = RectilinearGrid(default_arch; size=(1, 1, 1), x=(0, 100), y=(0, 100), z=(0, 20))

        coef = PolynomialCoefficient(
            polynomial = (0.142, 0.076, 2.7) .* 1e-3,
            stability_function = nothing
        )
        U = 10.0
        Tˢ = 290.0
        pˢ = 1e5
        fields = (; qᵛ=CenterField(grid))

        # Default call (half the first cell thickness = 10m)
        C_default = coef(1, 1, 1, grid, Bottom(), U, Tˢ, fields, pˢ)

        # Explicit height = 10m should give the same result
        C_10m = coef(1, 1, 1, grid, Bottom(), U, Tˢ, 10.0, nothing, fields, pˢ)
        @test C_10m ≈ C_default atol=1e-12

        # Different height should give a different coefficient
        C_20m = coef(1, 1, 1, grid, Bottom(), U, Tˢ, 20.0, nothing, fields, pˢ)
        @test C_20m != C_default
        # Higher evaluation height → coefficient adjusted by log ratio
        @test C_20m > 0
    end

    @testset "Height interpolation in filtered update" begin
        # Grid with 4 vertical cells: centers at z=5, 15, 25, 35
        grid = RectilinearGrid(default_arch; size=(4, 4, 4), x=(0, 100), y=(0, 100), z=(0, 40))

        # Set up a velocity field with a known vertical profile
        u = XFaceField(grid)
        v = YFaceField(grid)
        # u linear in z: u(z=5)=2, u(z=15)=4, u(z=25)=6, u(z=35)=8
        interior(u) .= 0
        for k in 1:4
            interior(u, :, :, k) .= 2k
        end
        set!(v, 1.0)
        velocities = (; u, v)

        # Filter with height=10.0 (midpoint between k=1 center at 5m and k=2 center at 15m)
        fv = FilteredSurfaceVelocities(grid; height=10.0, filter_timescale=1e10)
        # Use large ε to make the result close to the instantaneous value
        Δt = 1e10
        Breeze.BoundaryConditions.update!(fv, velocities, grid, Δt)

        # At height=10, linear interpolation: u = 2 + (10-5)/(15-5) * (4-2) = 3.0
        # With ε = Δt/τ = 1, result = (0 + 1*3)/(1+1) = 1.5... but with ε=1e10/1e10=1
        # Actually ε = Δt/τ = 1e10/1e10 = 1.0
        ε = 1.0
        expected_u = (0.0 + ε * 3.0) / (1 + ε)
        @test fv.u[1, 1, 1] ≈ expected_u atol=1e-6
    end

    @testset "Wind speed dispatch with FilteredSurfaceVelocities" begin
        using Breeze.BoundaryConditions: wind_speed²ᶠᶜᶜ, wind_speed²ᶜᶠᶜ, wind_speed²ᶜᶜᶜ

        grid = RectilinearGrid(default_arch; size=(4, 4, 4), x=(0, 100), y=(0, 100), z=(0, 40))
        fv = FilteredSurfaceVelocities(grid; filter_timescale=10.0)

        # Set filtered velocities to known values
        set!(fv.u, 3.0)
        set!(fv.v, 4.0)

        # Create dummy 3D fields with different values
        u3d = XFaceField(grid)
        v3d = YFaceField(grid)
        set!(u3d, 10.0)
        set!(v3d, 10.0)
        fields = (; u=u3d, v=v3d)

        # Nothing dispatch should use 3D fields (large values)
        U²_none_cc = wind_speed²ᶜᶜᶜ(2, 2, grid, fields, nothing)
        @test U²_none_cc > 100  # should be ~200

        # FilteredSurfaceVelocities dispatch should use filtered 2D fields
        U²_filt_cc = wind_speed²ᶜᶜᶜ(2, 2, grid, fields, fv)
        @test U²_filt_cc < 100  # should be ~25 (3² + 4²)
        @test U²_filt_cc > 0

        # Test other staggered locations
        U²_filt_fc = wind_speed²ᶠᶜᶜ(2, 2, grid, fields, fv)
        @test U²_filt_fc > 0
        @test U²_filt_fc < 100

        U²_filt_cf = wind_speed²ᶜᶠᶜ(2, 2, grid, fields, fv)
        @test U²_filt_cf > 0
        @test U²_filt_cf < 100
    end

    @testset "update_filtered_surface_state! with Nothing" begin
        using Breeze.BoundaryConditions: update_filtered_surface_state!
        # Should be no-ops and not error
        @test update_filtered_surface_state!(nothing, nothing) === nothing
        @test update_filtered_surface_state!(nothing, nothing, nothing) === nothing
    end

    @testset "summary methods" begin
        grid = RectilinearGrid(default_arch; size=(4, 4, 4), x=(0, 100), y=(0, 100), z=(0, 40))

        fv = FilteredSurfaceVelocities(grid; height=10.0, filter_timescale=60.0)
        s = summary(fv)
        @test occursin("FilteredSurfaceVelocities", s)
        @test occursin("10.0", s)
        @test occursin("60.0", s)

        fs = FilteredSurfaceScalar(grid; height=5.0, filter_timescale=30.0)
        s2 = summary(fs)
        @test occursin("FilteredSurfaceScalar", s2)
        @test occursin("5.0", s2)
        @test occursin("30.0", s2)

        # BulkDragFunction summary with filtered_velocities
        df = Breeze.BoundaryConditions.BulkDragFunction(direction=nothing, coefficient=1e-3,
                                                         gustiness=0.5, surface_temperature=nothing,
                                                         filtered_velocities=fv)
        s3 = summary(df)
        @test occursin("BulkDragFunction", s3)
        @test occursin("FilteredSurfaceVelocities", s3)
    end

    @testset "FilteredSurfaceScalar update with height interpolation" begin
        # Grid with 4 vertical cells: centers at z=5, 15, 25, 35
        grid = RectilinearGrid(default_arch; size=(4, 4, 4), x=(0, 100), y=(0, 100), z=(0, 40))

        # Set up a scalar field with known vertical profile
        θ = CenterField(grid)
        for k in 1:4
            interior(θ, :, :, k) .= 290.0 + 2.0 * k  # θ(z=5)=292, θ(z=15)=294, etc.
        end

        # Filter at height = 10.0 (midpoint: expect interpolated value = 293.0)
        fs = FilteredSurfaceScalar(grid; height=10.0, filter_timescale=1e10)
        Breeze.BoundaryConditions.update!(fs, θ, grid, 1e10)

        ε = 1.0
        expected = (0.0 + ε * 293.0) / (1 + ε)
        @test fs.field[1, 1, 1] ≈ expected atol=1e-6
    end

    @testset "evaluation_height helper" begin
        using Breeze.BoundaryConditions: evaluation_height
        grid = RectilinearGrid(default_arch; size=(1, 1, 1), x=(0, 100), y=(0, 100), z=(0, 20))

        # Nothing → uses the first-cell height above the surface (10 m here)
        h_default = evaluation_height(1, 1, grid, nothing)
        @test h_default ≈ 10.0

        # Explicit height passes through
        @test evaluation_height(1, 1, grid, 25.0) == 25.0
    end

    @testset "initialize! for FilteredSurfaceVelocities" begin
        grid = RectilinearGrid(default_arch; size=(4, 4, 4), x=(0, 100), y=(0, 100), z=(0, 40))
        fv = FilteredSurfaceVelocities(grid; filter_timescale=60.0)

        u = XFaceField(grid)
        v = YFaceField(grid)
        set!(u, 7.0)
        set!(v, 3.0)
        velocities = (; u, v)

        # Before initialize!, filtered fields are zero
        @test fv.u[1, 1, 1] == 0
        @test fv.v[1, 1, 1] == 0

        Breeze.BoundaryConditions.initialize!(fv, velocities, grid)

        # After initialize!, filtered fields match the surface values
        @test fv.u[1, 1, 1] ≈ 7.0
        @test fv.v[1, 1, 1] ≈ 3.0
    end

    @testset "initialize! for FilteredSurfaceScalar" begin
        grid = RectilinearGrid(default_arch; size=(4, 4, 4), x=(0, 100), y=(0, 100), z=(0, 40))
        fs = FilteredSurfaceScalar(grid; filter_timescale=60.0)

        θ = CenterField(grid)
        set!(θ, 300.0)

        @test fs.field[1, 1, 1] == 0

        Breeze.BoundaryConditions.initialize!(fs, θ, grid)

        @test fs.field[1, 1, 1] ≈ 300.0
    end

    @testset "Adapt.adapt_structure" begin
        using Adapt: Adapt
        grid = RectilinearGrid(default_arch; size=(4, 4, 4), x=(0, 100), y=(0, 100), z=(0, 40))

        fv = FilteredSurfaceVelocities(grid; height=10.0, filter_timescale=60.0)
        # Adapt to CPU (identity transform) — verifies Ref is dereferenced
        adapted = Adapt.adapt_structure(Array, fv)
        @test adapted.last_update isa Int
        @test adapted.last_update == -1
        @test adapted.height == 10.0
        @test adapted.filter_timescale == 60.0

        # Double adaptation must be idempotent (GPU halo filling adapts twice)
        adapted2 = Adapt.adapt_structure(Array, adapted)
        @test adapted2.last_update isa Int
        @test adapted2.last_update == -1

        fs = FilteredSurfaceScalar(grid; height=5.0, filter_timescale=30.0)
        adapted_fs = Adapt.adapt_structure(Array, fs)
        @test adapted_fs.last_update isa Int
        @test adapted_fs.last_update == -1

        # Double adaptation for scalar too
        adapted_fs2 = Adapt.adapt_structure(Array, adapted_fs)
        @test adapted_fs2.last_update isa Int
        @test adapted_fs2.last_update == -1
    end

    @testset "filtered_kernel_parameters" begin
        using Breeze.BoundaryConditions: filtered_kernel_parameters, filtered_range
        using Oceananigans.Grids: Periodic, Bounded

        # Periodic × Periodic: ranges are 1:N+1
        grid_pp = RectilinearGrid(default_arch; size=(4, 6, 4),
                                  x=(0, 100), y=(0, 100), z=(0, 40),
                                  topology=(Periodic, Periodic, Bounded))
        kp = filtered_kernel_parameters(grid_pp)
        @test kp isa Oceananigans.Utils.KernelParameters
        # Extract offsets from KernelParameters to check ranges
        @test filtered_range(Periodic(), 4) == 1:5
        @test filtered_range(Periodic(), 6) == 1:7
        @test filtered_range(Flat(), 4) == 1:4
        @test filtered_range(Bounded(), 4) == 1:5
    end

    @testset "update_filtered_surface_state! deduplication and once-per-step gating" begin
        using Breeze.BoundaryConditions: update_filtered_surface_state!

        grid = RectilinearGrid(default_arch; size=(4, 4, 4), x=(0, 100), y=(0, 100), z=(0, 40))
        fv = FilteredSurfaceVelocities(grid; filter_timescale=10.0)

        u = XFaceField(grid)
        v = YFaceField(grid)
        set!(u, 5.0)
        set!(v, 3.0)

        # Build a mock model-like object with the needed fields
        clock = Oceananigans.TimeSteppers.Clock(time=zero(FT))
        mock_model = (; clock, velocities=(; u, v), grid)

        # Before the first time step an unseeded filter samples the current state, and stays
        # unseeded so that a later `set!` seeds it again
        @test isinf(clock.last_Δt)
        update_filtered_surface_state!(fv, mock_model)
        @test fv.u[1, 1, 1] == 5
        @test fv.last_update[] == -1
        set!(u, 7.0)
        update_filtered_surface_state!(fv, mock_model)
        @test fv.u[1, 1, 1] == 7

        # Not at an intermediate stage of the first step
        clock.stage = 2
        set!(u, 9.0)
        update_filtered_surface_state!(fv, mock_model)
        @test fv.u[1, 1, 1] == 7

        # End of the first step: advance by ϵ = Δt / τ from the seeded state
        clock.last_Δt = 1.0
        clock.iteration = 1
        clock.stage = 1
        update_filtered_surface_state!(fv, mock_model)
        val_after_first = fv.u[1, 1, 1]
        @test val_after_first ≈ (7 + 9 / 10) / (1 + 1 / 10)
        @test fv.last_update[] == 1

        # Call again at the same iteration — deduplication should prevent update
        set!(u, 100.0)  # change input drastically
        update_filtered_surface_state!(fv, mock_model)
        @test fv.u[1, 1, 1] ≈ val_after_first  # unchanged due to deduplication

        # An intermediate stage of the next step does not advance the filter
        clock.stage = 2
        update_filtered_surface_state!(fv, mock_model)
        @test fv.u[1, 1, 1] ≈ val_after_first

        # End of the next step (iteration advanced, stage reset): update again
        clock.iteration = 2
        clock.stage = 1
        update_filtered_surface_state!(fv, mock_model)
        @test fv.u[1, 1, 1] != val_after_first  # now updated with u=100
    end

    @testset "initialize_boundary_condition! fallback" begin
        using Breeze.BoundaryConditions: initialize_boundary_condition!
        using Oceananigans.BoundaryConditions: Flux
        # The generic fallback should return nothing for any non-bulk BC
        @test initialize_boundary_condition!(nothing, Val(:bottom), nothing, nothing) === nothing
        bc = BoundaryCondition(Flux(), nothing)
        @test initialize_boundary_condition!(bc, Val(:bottom), nothing, nothing) === nothing
    end

    @testset "Temporal filtering produces lagged response" begin
        grid = RectilinearGrid(default_arch; size=(4, 4, 4), x=(0, 100), y=(0, 100), z=(0, 40))
        τ = 100.0
        fv = FilteredSurfaceVelocities(grid; filter_timescale=τ)

        u = XFaceField(grid)
        v = YFaceField(grid)
        set!(u, 10.0)
        set!(v, 0.0)
        velocities = (; u, v)

        # Initialize: filtered matches instantaneous
        Breeze.BoundaryConditions.initialize!(fv, velocities, grid)
        @test fv.u[2, 2, 1] ≈ 10.0

        # Velocity jumps to 0. Update with small Δt — filter should lag.
        set!(u, 0.0)
        Δt = 1.0
        ϵ = Δt / τ
        Breeze.BoundaryConditions.update!(fv, velocities, grid, Δt)

        # After one update, filtered u ≈ 10 / (1 + ε) ≈ 9.9 — still close to old value
        expected = 10.0 / (1 + ϵ)
        @test fv.u[2, 2, 1] ≈ expected atol=1e-10
        @test fv.u[2, 2, 1] > 9.0  # clearly lagged behind the new value (0)

        # After many updates the filter converges toward the new value
        for _ in 1:30
            Breeze.BoundaryConditions.update!(fv, velocities, grid, τ) # ε = 1 per step
        end
        @test fv.u[2, 2, 1] ≈ 0.0 atol=1e-6  # converged to new value

        # Same test for FilteredSurfaceScalar
        fs = FilteredSurfaceScalar(grid; filter_timescale=τ)
        θ = CenterField(grid)
        set!(θ, 300.0)
        Breeze.BoundaryConditions.initialize!(fs, θ, grid)
        @test fs.field[2, 2, 1] ≈ 300.0

        set!(θ, 290.0)
        Breeze.BoundaryConditions.update!(fs, θ, grid, Δt)
        expected_θ = (300.0 + ϵ * 290.0) / (1 + ϵ)
        @test fs.field[2, 2, 1] ≈ expected_θ atol=1e-10
        @test fs.field[2, 2, 1] > 299.0  # lagged behind the new value (290)
    end

    @testset "Drag flux uses filtered velocity, not instantaneous" begin
        using Oceananigans.Models: BoundaryConditionOperation
        using Breeze.BoundaryConditions: wall_air_pressure, surface_layer_state
        using Breeze.Thermodynamics: surface_density

        grid = RectilinearGrid(default_arch; size=(4, 4, 4), x=(0, 100), y=(0, 100), z=(0, 100))
        Cᴰ = 1e-3
        gustiness = 0.5
        τ_filter = 3600.0

        fv = FilteredSurfaceVelocities(grid; filter_timescale=τ_filter)

        # Build model with constant coefficient and filtered velocities. No
        # `surface_temperature` is supplied; `materialize_bulk_drag` fills it from
        # the reference-state surface temperature so ρˢ can be evaluated.
ρu_bcs = FieldBoundaryConditions(bottom=Breeze.BulkDrag(coefficient=Cᴰ, gustiness=gustiness, filtered_velocities=fv))
        ρv_bcs = FieldBoundaryConditions(bottom=Breeze.BulkDrag(coefficient=Cᴰ, gustiness=gustiness,
                                                                 filtered_velocities=fv))
        boundary_conditions = (; ρu=ρu_bcs, ρv=ρv_bcs)
        model = AtmosphereModel(grid; boundary_conditions)

        # Set known state: u = 5 m/s, v = 0
        u₀ = FT(5)
        θ₀ = model.dynamics.reference_state.potential_temperature
        set!(model; θ=θ₀, u=u₀)

        # Set filtered velocity to a very different value
        U_f = FT(20)
        set!(fv.u, U_f)
        set!(fv.v, 0)

        # Evaluate the drag flux via BoundaryConditionOperation
        ρu = model.momentum.ρu
        τˣ_op = BoundaryConditionOperation(ρu, :bottom, model)
        τˣ_field = Field(τˣ_op)
        compute!(τˣ_field)

        # New formula: τ = -ρˢ * Cᴰ * Ũ * u, with `u` and `Ũ` read from filtered fields.
        model_fields = surface_layer_state(model)
        pˢ = wall_air_pressure(2, 2, 1, grid, Bottom(), XDirection(), model_fields,
                               model.thermodynamic_constants)
        Tˢ_default = Breeze.AtmosphereModels.default_drag_surface_temperature(model.dynamics,
                                                                              grid,
                                                                              model.thermodynamic_constants)
        ρˢ = surface_density(pˢ, Tˢ_default, model.thermodynamic_constants)
        Ũ_filtered = sqrt(U_f^2 + FT(gustiness)^2)
        expected_filtered = - ρˢ * Cᴰ * Ũ_filtered * U_f

        Ũ_unfiltered = sqrt(u₀^2 + FT(gustiness)^2)
        expected_unfiltered = - ρˢ * Cᴰ * Ũ_unfiltered * u₀

        # The actual flux should match the filtered prediction, not the instantaneous
        @test τˣ_field[2, 2, 1] ≈ expected_filtered
        @test τˣ_field[2, 2, 1] != expected_unfiltered

        # Sanity check: the two predictions differ substantially
        @test !isapprox(expected_filtered, expected_unfiltered, rtol=0.1)
    end

    @testset "Filtered velocity update is exact during time stepping" begin
        using Breeze.BoundaryConditions: update_filtered_surface_state!

        grid = RectilinearGrid(default_arch; size=(4, 4, 4), x=(0, 100), y=(0, 100), z=(0, 100))
        Cᴰ = 1e-3
        gustiness = 0.1
        Tˢ = FT(290)
        τ_filter = FT(3600)  # 1 hour

        fv = FilteredSurfaceVelocities(grid; filter_timescale=τ_filter)

        ρu_bcs = FieldBoundaryConditions(bottom=Breeze.BulkDrag(coefficient=Cᴰ, gustiness=gustiness,
                                                                 filtered_velocities=fv))
        ρv_bcs = FieldBoundaryConditions(bottom=Breeze.BulkDrag(coefficient=Cᴰ, gustiness=gustiness,
                                                                 filtered_velocities=fv))
        ρθ_bcs = FieldBoundaryConditions(bottom=Breeze.BulkSensibleHeatFlux(surface_temperature=Tˢ,
                                                                             coefficient=Cᴰ, gustiness=gustiness,
                                                                             filtered_velocities=fv))
        ρqᵛ_bcs = FieldBoundaryConditions(bottom=Breeze.BulkVaporFlux(surface_temperature=Tˢ,
                                                                       coefficient=Cᴰ, gustiness=gustiness,
                                                                       filtered_velocities=fv))

        boundary_conditions = (; ρu=ρu_bcs, ρv=ρv_bcs, ρθ=ρθ_bcs, ρqᵛ=ρqᵛ_bcs)
        model = AtmosphereModel(grid; boundary_conditions)

        θ₀_ref = model.dynamics.reference_state.potential_temperature
        set!(model; θ=θ₀_ref, u=5)
        Oceananigans.initialize!(model)
        @test fv.u[2, 2, 1] ≈ 5.0

        # Perturb filtered velocity to simulate memory of a past state
        set!(fv.u, 50.0)
        fv_before = fv.u[2, 2, 1]

        # Take one time step — update_boundary_condition! updates filtered state
        Δt = FT(1)
        time_step!(model, Δt)

        # The filtered velocity should have been updated but remain lagged.
        # It advances once per step, by ε = Δt/τ ≈ 1/3600, from the end-of-step velocity,
        # whatever the number of stages, so it barely moves from 50 toward the actual velocity.
        ε = Δt / τ_filter
        @test fv.u[2, 2, 1] < fv_before  # moved toward actual (< 50)
        @test fv.u[2, 2, 1] > 45.0       # but barely (still close to 50)
        @test fv.u[2, 2, 1] ≈ (fv_before + ε * model.velocities.u[2, 2, 1]) / (1 + ε)

        # Without `initialize!(model)` or `run!`, the first step seeds the filters from the
        # initial state before its first stage, rather than filtering from the constructor's zeros
        fv = FilteredSurfaceVelocities(grid; filter_timescale=τ_filter)
        drag = Breeze.BulkDrag(coefficient=Cᴰ, gustiness=gustiness, filtered_velocities=fv)
        sensible_heat = Breeze.BulkSensibleHeatFlux(surface_temperature=Tˢ, coefficient=Cᴰ,
                                                    gustiness=gustiness, filtered_velocities=fv)
        vapor = Breeze.BulkVaporFlux(surface_temperature=Tˢ, coefficient=Cᴰ, gustiness=gustiness,
                                     filtered_velocities=fv)
        boundary_conditions = (; ρu=FieldBoundaryConditions(bottom=drag),
                                 ρv=FieldBoundaryConditions(bottom=drag),
                                 ρθ=FieldBoundaryConditions(bottom=sensible_heat),
                                 ρqᵛ=FieldBoundaryConditions(bottom=vapor))
        model = AtmosphereModel(grid; boundary_conditions)
        set!(model; θ=θ₀_ref, u=5)
        u₀ = model.velocities.u[2, 2, 1]
        time_step!(model, Δt)
        @test fv.u[2, 2, 1] ≈ (u₀ + ε * model.velocities.u[2, 2, 1]) / (1 + ε)
    end
    end # @allowscalar
end
