include(joinpath(@__DIR__, "setup.jl"))

using Test
using Breeze
using Breeze.BoundaryConditions: BulkDrag, BulkSensibleHeatFlux,
                                 SimilarityDragCoefficient, StabilityFunction, FilteredSurfaceVelocities,
                                 dimensionless_shear, integrated_stability_momentum,
                                 similarity_friction_velocity, neutral_drag_coefficient,
                                 bulk_coefficient, surface_layer_state, wall_air_pressure
using Breeze.Thermodynamics: surface_density
using Oceananigans
using Oceananigans.BoundaryConditions: getbc, Bottom, Top, West, South
using Oceananigans.Grids: XDirection, YDirection
using Oceananigans.Models: boundary_condition_args
using GPUArraysCore: @allowscalar

# Integral of the dimensionless shear φᴰ(z / L) over ln z from ℓʳ to h by Simpson's rule, with
# `L⁻¹` the inverse of the Obukhov length. Times u★ / κ it is the wind speed at h. It involves
# neither the closed form of the integral, Ψᴰ, nor the iteration of the coefficient.
function shear_integral(h, ℓʳ, L⁻¹, params; intervals=2000)
    t = range(log(ℓʳ), log(h), length=intervals + 1)
    φ = dimensionless_shear.(exp.(t) .* L⁻¹, Ref(params))
    return step(t) / 3 * (φ[1] + φ[end] + 4 * sum(φ[2:2:end-1]) + 2 * sum(φ[3:2:end-2]))
end

# Bottom momentum flux of `model` at the boundary indices (i, j), as Oceananigans evaluates it
function bottom_momentum_flux(model, field, i, j)
    condition = field.boundary_conditions.bottom.condition
    return @allowscalar getbc(condition, i, j, model.grid, boundary_condition_args(model)...)
end

@testset "Dimensionless shear φᴰ [$FT]" for FT in all_float_types()
    params = StabilityFunction(FT)

    # Neutral, Hogström (1996) where unstable, and in the precision of its argument
    @test dimensionless_shear(zero(FT), params) == 1
    @test dimensionless_shear(FT(-1), params) ≈ (1 + params.γᴰ)^(-1/4)
    @test dimensionless_shear(FT(-1), params) isa FT
    @test dimensionless_shear(FT(1), params) isa FT

    # Less shear than the logarithmic law where unstable, more where stable
    @test dimensionless_shear(FT(-2), params) < dimensionless_shear(FT(-1), params) < 1
    @test dimensionless_shear(FT(2), params) > dimensionless_shear(FT(1), params) > 1
end

@testset "Ψᴰ is the integral of the dimensionless shear" begin
    # φᴰ = 1 - ζ dΨᴰ/dζ on both sides of ζ = 0
    params = StabilityFunction(Float64)

    for ζ in (-50.0, -2.0, -0.3, -0.01, 0.02, 0.5, 3.0)
        δ = 1e-5 * abs(ζ)
        slope = (integrated_stability_momentum(ζ + δ, params) - integrated_stability_momentum(ζ - δ, params)) / 2δ
        @test dimensionless_shear(ζ, params) ≈ 1 - ζ * slope rtol=1e-7
    end
end

@testset "SimilarityDragCoefficient constructor [$FT]" for FT in all_float_types()
    coef = SimilarityDragCoefficient(FT)
    @test coef isa SimilarityDragCoefficient{FT, StabilityFunction{FT}}
    @test coef.roughness_length == FT(1.5e-4)
    @test coef.buoyancy_flux == 0
    @test coef.von_karman_constant == FT(0.4)
    @test coef.minimum_wind_speed == FT(0.1)
    @test coef.iterations == 4

    # Plain data, as a boundary condition kernel on a GPU needs
    @test isbits(coef)
    @test isbits(SimilarityDragCoefficient(FT; stability_function=nothing))

    coef = SimilarityDragCoefficient(FT; roughness_length=0.1, buoyancy_flux=4e-3, iterations=6)
    @test coef.roughness_length == FT(0.1)
    @test coef.buoyancy_flux == FT(4e-3)
    @test coef.iterations == 6

    @test_throws ArgumentError SimilarityDragCoefficient(FT; buoyancy_flux=-1e-3)
    @test_throws ArgumentError SimilarityDragCoefficient(FT; roughness_length=0)
    @test_throws ArgumentError SimilarityDragCoefficient(FT; minimum_wind_speed=0)

    @test summary(coef) == "SimilarityDragCoefficient{$FT}(roughness_length=0.1, buoyancy_flux=0.004)"
    @test sprint(show, coef) == summary(coef)
end

@testset "Logarithmic law without a buoyancy flux [$FT]" for FT in all_float_types()
    κ, ℓʳ, h = FT(0.4), FT(0.1), FT(5)
    Cⁿ = (κ / log(h / ℓʳ))^2

    neutral = SimilarityDragCoefficient(FT; roughness_length=ℓʳ)
    unstratified = SimilarityDragCoefficient(FT; roughness_length=ℓʳ, buoyancy_flux=4e-3, stability_function=nothing)

    for U in FT.((0, 0.3, 10))
        @test neutral(U, h) ≈ Cⁿ
        @test unstratified(U, h) ≈ Cⁿ
        @test @inferred(neutral(U, h)) isa FT
        @test @inferred(unstratified(U, h)) isa FT
    end

    @test neutral_drag_coefficient(h, neutral) ≈ Cⁿ
    @test neutral_drag_coefficient(h, SimilarityDragCoefficient(FT; roughness_length=ℓʳ, buoyancy_flux=4e-3)) ≈ Cⁿ
end

@testset "Friction velocity satisfies the similarity relations" begin
    # κ U / u★ = ∫ φᴰ(z / L) d(ln z) from ℓʳ to h, with L = -u★³ / (κ B): from calm to windy,
    # over smooth and rough surfaces, and close to and far above them
    κ = 0.4
    params = StabilityFunction(Float64)

    for ℓʳ in (1.5e-4, 0.1), h in (2.0, 5.0, 50.0), B in (1e-4, 4e-3, 3e-2), U in (0.1, 0.5, 1.0, 3.0, 10.0, 30.0)
        coef = SimilarityDragCoefficient(Float64; roughness_length=ℓʳ, buoyancy_flux=B)
        u★ = similarity_friction_velocity(U, h, coef)
        L⁻¹ = - κ * B / u★^3

        @test κ * U / u★ ≈ shear_integral(h, ℓʳ, L⁻¹, params) rtol=1e-9
        @test coef(U, h) ≈ (u★ / U)^2

        # Four Newton iterations have converged
        converged = SimilarityDragCoefficient(Float64; roughness_length=ℓʳ, buoyancy_flux=B, iterations=20)
        @test u★ ≈ similarity_friction_velocity(U, h, converged) rtol=1e-12
    end
end

@testset "Unstable surface layers have more drag [$FT]" for FT in all_float_types()
    h = FT(5)
    neutral = SimilarityDragCoefficient(FT; roughness_length=0.1)
    heated = SimilarityDragCoefficient(FT; roughness_length=0.1, buoyancy_flux=4e-3)
    strongly_heated = SimilarityDragCoefficient(FT; roughness_length=0.1, buoyancy_flux=4e-2)

    # The more so the weaker the wind and the stronger the flux
    ratios = [heated(U, h) / neutral(U, h) for U in FT.((10, 3, 1, 0.3))]
    @test issorted(ratios)
    @test all(>(1), ratios)
    @test ratios[3] ≈ FT(2.48) atol=0.01
    @test strongly_heated(FT(3), h) > heated(FT(3), h)

    # The stress u★² = Cᴰ U² still grows with the wind
    stresses = [heated(U, h) * U^2 for U in FT.((0.3, 1, 3, 10))]
    @test issorted(stresses)

    # In calm air the coefficient is that of the minimum wind speed: finite, so the stress vanishes
    @test heated(zero(FT), h) == heated(heated.minimum_wind_speed, h)
    @test isfinite(heated(zero(FT), h))

    @test @inferred(heated(FT(3), h)) isa FT

    # Single precision follows double precision
    reference = SimilarityDragCoefficient(Float64; roughness_length=0.1, buoyancy_flux=4e-3)
    @test heated(FT(3), h) ≈ reference(3.0, 5.0) rtol=1e-5
end

@testset "SimilarityDragCoefficient in BulkDrag [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT

    # The first cell centre is at 5 m
    grid = RectilinearGrid(default_arch, FT; size=(4, 4, 4), x=(0, 100), y=(0, 100), z=(0, 40))

    coefficient = SimilarityDragCoefficient(FT; roughness_length=0.1, buoyancy_flux=4e-3)
    Tˢ = FT(300)
    Uᵍ = FT(0.5)
    drag = BulkDrag(; coefficient, gustiness=Uᵍ, surface_temperature=Tˢ)

    ρu_bcs = FieldBoundaryConditions(bottom=drag, top=drag)
    ρv_bcs = FieldBoundaryConditions(bottom=drag, top=drag)
    model = AtmosphereModel(grid; boundary_conditions=(ρu=ρu_bcs, ρv=ρv_bcs))

    u, v = FT(3), FT(-4)
    θ₀ = model.dynamics.reference_state.potential_temperature
    set!(model; θ=θ₀, u, v)

    constants = model.thermodynamic_constants
    fields = surface_layer_state(model)
    h = FT(5)
    Ũ = sqrt(u^2 + v^2 + Uᵍ^2)
    Cᴰ = coefficient(Ũ, h)

    @testset "The coefficient is materialized unchanged" begin
        @test model.momentum.ρu.boundary_conditions.bottom.condition.coefficient === coefficient
    end

    @testset "Bottom flux is -ρˢ Cᴰ Ũ u with the gusty wind" begin
        pˢ = @allowscalar wall_air_pressure(2, 2, 1, grid, Bottom(), XDirection(), fields, constants)
        ρˢ = surface_density(pˢ, Tˢ, constants)
        @test bottom_momentum_flux(model, model.momentum.ρu, 2, 2) ≈ - ρˢ * Cᴰ * Ũ * u

        pˢ = @allowscalar wall_air_pressure(2, 2, 1, grid, Bottom(), YDirection(), fields, constants)
        ρˢ = surface_density(pˢ, Tˢ, constants)
        @test bottom_momentum_flux(model, model.momentum.ρv, 2, 2) ≈ - ρˢ * Cᴰ * Ũ * v

        # More drag than the logarithmic law
        @test Cᴰ > neutral_drag_coefficient(h, coefficient)
    end

    @testset "Coefficient on the walls" begin
        pˢ = FT(1e5)
        Cᵇ = @allowscalar bulk_coefficient(2, 2, 1, grid, Bottom(), coefficient, fields, Tˢ, nothing, pˢ, Uᵍ^2)
        Cᵗ = @allowscalar bulk_coefficient(2, 2, 4, grid, Top(), coefficient, fields, Tˢ, nothing, pˢ, Uᵍ^2)
        Cˢ = @allowscalar bulk_coefficient(2, 1, 2, grid, South(), coefficient, fields, Tˢ, nothing, pˢ, Uᵍ^2)

        # An upward buoyancy flux destabilizes the layer under the top wall as it does the one
        # over the bottom. A layer on a vertical wall is neutral: the logarithmic law at the wall
        # distance of the cell centre, 12.5 m along y
        @test Cᵇ ≈ Cᴰ
        @test Cᵗ ≈ Cᴰ
        @test Cˢ ≈ neutral_drag_coefficient(FT(12.5), coefficient)
        @test Cˢ < Cᴰ
    end

    @testset "Filtered surface velocities" begin
        fv = FilteredSurfaceVelocities(grid; filter_timescale=60)
        set!(fv.u, 6)
        set!(fv.v, 8)
        C = @allowscalar bulk_coefficient(2, 2, 1, grid, Bottom(), coefficient, fields, Tˢ, fv, FT(1e5), zero(FT))
        @test C ≈ coefficient(FT(10), h)
    end

    @testset "Time stepping" begin
        time_step!(model, 1)
        @test model.clock.iteration == 1
        @test @allowscalar all(isfinite, interior(model.momentum.ρu))

        # The drag has slowed the wind of the first cell
        @test @allowscalar model.velocities.u[2, 2, 1] < u
    end

    @testset "Not a scalar transfer coefficient" begin
        heat = BulkSensibleHeatFlux(; coefficient, surface_temperature=Tˢ)
        ρθ_bcs = FieldBoundaryConditions(bottom=heat)
        @test_throws ArgumentError AtmosphereModel(grid; boundary_conditions=(; ρθ=ρθ_bcs))
    end
end
