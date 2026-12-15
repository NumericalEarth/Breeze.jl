include(joinpath(@__DIR__, "setup.jl"))

using Test
using Breeze
using CloudMicrophysics
using CloudMicrophysics.Microphysics1M: get_n0, lambda_inverse
using CloudMicrophysics.Parameters: CloudLiquid, CloudIce
using GPUArraysCore: @allowscalar
using Oceananigans

BreezeCloudMicrophysicsExt = Base.get_extension(Breeze, :BreezeCloudMicrophysicsExt)
using .BreezeCloudMicrophysicsExt: OneMomentCloudMicrophysics, TwoMomentCloudMicrophysics

#####
##### Number concentration diagnostic
#####

@testset "NumberConcentration: one-moment rain [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(2, 2, 2), x=(0, 100), y=(0, 100), z=(0, 100))

    constants = ThermodynamicConstants()
    reference_state = ReferenceState(grid, constants, base_pressure=101325, potential_temperature=300)
    dynamics = AnelasticDynamics(reference_state)

    microphysics = OneMomentCloudMicrophysics()
    model = AtmosphereModel(grid; dynamics, thermodynamic_constants=constants, microphysics)

    qʳ_value = FT(1e-3)
    set!(model; θ=300, qᵗ=FT(0.020), qᶜˡ=FT(0), qʳ=qʳ_value)

    op = number_concentration(model, :rain)
    @test op isa Oceananigans.AbstractOperations.KernelFunctionOperation

    ρnʳ = Field(op)
    compute!(ρnʳ)
    @test all(isfinite.(interior(ρnʳ)))

    # Compare with n0 · λ⁻¹ computed directly from the scheme's DSD.
    rain = microphysics.categories.parameters.precip.rain
    ρ = @allowscalar reference_state.density[1, 1, 1]
    q = qʳ_value
    n0 = get_n0(rain.pdf, q, ρ)
    λ⁻¹ = lambda_inverse(rain.pdf, rain.mass, q, ρ)
    expected = n0 * λ⁻¹

    @test @allowscalar isapprox(ρnʳ[1, 1, 1], expected, rtol=100eps(FT))

    # number_concentration_field convenience wrapper.
    ρnʳ_field = number_concentration_field(model, :rain)
    @test ρnʳ_field isa Field
    compute!(ρnʳ_field)
    @test @allowscalar isapprox(ρnʳ_field[1, 1, 1], expected, rtol=100eps(FT))
end

@testset "NumberConcentration: one-moment rain is zero in empty cells [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(1, 1, 3), x=(0, 100), y=(0, 100), z=(0, 300))

    constants = ThermodynamicConstants()
    reference_state = ReferenceState(grid, constants, base_pressure=101325, potential_temperature=300)
    dynamics = AnelasticDynamics(reference_state)

    microphysics = OneMomentCloudMicrophysics()
    model = AtmosphereModel(grid; dynamics, thermodynamic_constants=constants, microphysics)

    # Rainy bottom cell, empty middle cell, and a slightly negative top cell.
    qʳ_value = FT(1e-3)
    set!(model; θ=300, qᵗ=FT(0.020), qʳ=(x, y, z) -> z < 100 ? qʳ_value : zero(FT))
    @allowscalar model.microphysical_fields.ρqʳ[1, 1, 3] = -FT(1e-6)

    ρnʳ = Field(number_concentration(model, :rain))
    compute!(ρnʳ)

    rain = microphysics.categories.parameters.precip.rain
    ρ = @allowscalar reference_state.density[1, 1, 1]
    expected = get_n0(rain.pdf, qʳ_value, ρ) * lambda_inverse(rain.pdf, rain.mass, qʳ_value, ρ)

    @test @allowscalar isapprox(ρnʳ[1, 1, 1], expected, rtol=100eps(FT))
    @test @allowscalar ρnʳ[1, 1, 2] == 0
    @test @allowscalar ρnʳ[1, 1, 3] == 0
end

@testset "NumberConcentration: one-moment snow (mixed phase) [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(2, 2, 2), x=(0, 100), y=(0, 100), z=(0, 100))

    constants = ThermodynamicConstants()
    reference_state = ReferenceState(grid, constants, base_pressure=101325, potential_temperature=260)
    dynamics = AnelasticDynamics(reference_state)

    cloud_formation = NonEquilibriumCloudFormation(CloudLiquid(FT), CloudIce(FT))
    microphysics = OneMomentCloudMicrophysics(FT; cloud_formation)
    model = AtmosphereModel(grid; dynamics, thermodynamic_constants=constants, microphysics)

    qˢⁿ_value = FT(5e-4)
    set!(model; θ=260, qᵗ=FT(0.005), qˢⁿ=qˢⁿ_value)

    op = number_concentration(model, :snow)
    @test op isa Oceananigans.AbstractOperations.KernelFunctionOperation

    ρnˢⁿ = Field(op)
    compute!(ρnˢⁿ)
    @test all(isfinite.(interior(ρnˢⁿ)))

    # Snow's n₀ depends on (q, ρ), so the closed-form rain expression cannot
    # substitute. Compare against CloudMicrophysics directly.
    snow = microphysics.categories.parameters.precip.snow
    ρ = @allowscalar reference_state.density[1, 1, 1]
    q = qˢⁿ_value
    n0 = get_n0(snow.pdf, q, ρ)
    λ⁻¹ = lambda_inverse(snow.pdf, snow.mass, q, ρ)
    expected = n0 * λ⁻¹

    @test @allowscalar isapprox(ρnˢⁿ[1, 1, 1], expected, rtol=100eps(FT))
end

@testset "NumberConcentration: unsupported species returns nothing [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(2, 2, 2), x=(0, 100), y=(0, 100), z=(0, 100))

    constants = ThermodynamicConstants()
    reference_state = ReferenceState(grid, constants, base_pressure=101325, potential_temperature=300)
    dynamics = AnelasticDynamics(reference_state)

    # Warm-phase 1-mom carries rain but not snow, hail, or graupel.
    microphysics = OneMomentCloudMicrophysics()
    model = AtmosphereModel(grid; dynamics, thermodynamic_constants=constants, microphysics)

    @test number_concentration(model, :hail) === nothing
    @test number_concentration(model, :graupel) === nothing
    @test number_concentration(model, :snow) === nothing
    @test number_concentration_field(model, :hail) === nothing
end

@testset "NumberConcentration: two-moment returns prognostic field [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(2, 2, 2), x=(0, 100), y=(0, 100), z=(0, 100))

    constants = ThermodynamicConstants()
    reference_state = ReferenceState(grid, constants, base_pressure=101325, potential_temperature=300)
    dynamics = AnelasticDynamics(reference_state)

    microphysics = TwoMomentCloudMicrophysics()
    model = AtmosphereModel(grid; dynamics, thermodynamic_constants=constants, microphysics)

    set!(model; θ=300, qᵗ=FT(0.015))

    @test number_concentration(model, :rain) === model.microphysical_fields.ρnʳ
    @test number_concentration(model, :cloud_liquid) === model.microphysical_fields.ρnᶜˡ
    @test number_concentration(model, :snow) === nothing
end

@testset "NumberConcentration: SaturationAdjustment errors [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(2, 2, 2), x=(0, 100), y=(0, 100), z=(0, 100))

    microphysics = SaturationAdjustment()
    model = AtmosphereModel(grid; microphysics)

    @test_throws ErrorException number_concentration(model, :rain)
    @test_throws ErrorException number_concentration_field(model, :rain)
end
