include(joinpath(@__DIR__, "setup.jl"))

using Breeze
using Breeze.Thermodynamics: TetensFormula
using GPUArraysCore: @allowscalar
using Oceananigans
using Oceananigans.Architectures: architecture
using Oceananigans.Diagnostics: erroring_NaNChecker!
using Oceananigans.Operators: ℑzᵃᵃᶠ
using Test

function run_nan_checker_test(arch; erroring)
    grid = RectilinearGrid(arch, size=(4, 2, 1), extent=(1, 1, 1))
    model = AtmosphereModel(grid)
    simulation = Simulation(model, Δt=1, stop_iteration=2, verbose=false)
    @allowscalar model.momentum.ρu[1, 1, 1] = NaN

    if erroring
        erroring_NaNChecker!(simulation)
        @test_throws ErrorException run!(simulation)
    else
        @test_logs (:info, r"NaN found in field ρu\. Stopping simulation") run!(simulation)
        @test model.clock.iteration == 1 # simulation stopped after one iteration
    end

    return nothing
end

@testset "AtmosphereModel [$(FT)]" for FT in all_float_types()
    Oceananigans.defaults.FloatType = FT
    Nx = Ny = 3
    grid = RectilinearGrid(default_arch; size=(Nx, Ny, 8), x=(0, 1_000), y=(0, 1_000), z=(0, 1_000))
    model = AtmosphereModel(grid)
    @test eltype(model) == FT
    @test architecture(model) == default_arch
    @test model.grid === grid

    @testset "show includes forcing and thermodynamic constants" begin
        shown_model = sprint(show, model)
        @test occursin("thermodynamic_constants: ThermodynamicConstants{$FT}", shown_model)
        @test occursin("forcing: @NamedTuple{", shown_model)
        @test occursin("ρu::Returns{$FT}", shown_model)
        @test occursin("ρE::Returns{$FT}", shown_model)

        uᵍ(z) = -10
        vᵍ(z) = 0
        coriolis = FPlane(f=FT(1e-4))
        forced_model = AtmosphereModel(grid; coriolis, forcing=geostrophic_forcings(uᵍ, vᵍ))
        shown_forced_model = sprint(show, forced_model)

        @test occursin("forcing: ρu=>SpecificForcing, ρv=>SpecificForcing", shown_forced_model)

        @testset "kernel functions are inferred" begin
            test_kernel_functions_inferred(model)
            test_kernel_functions_inferred(forced_model)
        end
    end

    @testset "Basic tests for set!" begin
        set!(model, time=1)
        @test model.clock.time == 1
    end

    @testset "NaN Checker" begin
        run_nan_checker_test(default_arch, erroring=true)
        run_nan_checker_test(default_arch, erroring=false)
    end

    constants = ThermodynamicConstants()
    @test eltype(constants) == FT

    for p₀ in (101325, 100000), θ₀ in (288, 300), formulation in (:LiquidIcePotentialTemperature, :StaticEnergy)
        @testset let p₀ = p₀, θ₀ = θ₀, formulation = formulation
            reference_state = ReferenceState(grid, constants, base_pressure=p₀, potential_temperature=θ₀)

            # Check that interpolating to the first face (k=1) recovers surface values
            # Note: surface_density correctly converts potential temperature to temperature using the Exner function
            ρ₀ = surface_density(reference_state)
            # On an ordinary 3D grid the reference profiles are reduced
            # `(Nothing, Nothing, Center)` fields, so every horizontal index reads the same
            # column: checking one (i, j) covers the whole horizontal extent.
            @test p₀ ≈ @allowscalar ℑzᵃᵃᶠ(1, 1, 1, grid, reference_state.pressure)
            @test ρ₀ ≈ @allowscalar ℑzᵃᵃᶠ(1, 1, 1, grid, reference_state.density)

            dynamics = AnelasticDynamics(reference_state)
            model = AtmosphereModel(grid; thermodynamic_constants=constants, dynamics, formulation)

            # Test round-trip consistency: set θ, get ρs; then set ρs, get back θ
            set!(model; θ = θ₀)

            ρs₁ = Field(static_energy_density(model))
            s₁ = Field(static_energy(model))
            ρθ₁ = Field(liquid_ice_potential_temperature_density(model))
            θ₁ = Field(liquid_ice_potential_temperature(model))

            set!(model; ρs = ρs₁)
            @test static_energy(model) ≈ s₁
            @test liquid_ice_potential_temperature(model) ≈ θ₁
            @test static_energy_density(model) ≈ ρs₁
            @test liquid_ice_potential_temperature_density(model) ≈ ρθ₁
        end
    end
end

@testset "Saturation and LiquidIcePotentialTemperatureField (WarmPhase) [$(FT)]" for FT in test_float_types(), formulation in (:LiquidIcePotentialTemperature, :StaticEnergy)
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(8, 8, 8), x=(0, 1_000), y=(0, 1_000), z=(0, 1_000))
    constants = ThermodynamicConstants()

    p₀ = 101325
    θ₀ = 300
    reference_state = ReferenceState(grid, constants, base_pressure=p₀, potential_temperature=θ₀)
    dynamics = AnelasticDynamics(reference_state)
    microphysics = SaturationAdjustment()
    model = AtmosphereModel(grid; thermodynamic_constants=constants, dynamics, formulation, microphysics)

    # Initialize with potential temperature and dry air
    set!(model; θ=θ₀)

    # Check SaturationSpecificHumidityField matches direct thermodynamics
    qᵛ⁺ = SaturationSpecificHumidityField(model)

    # Sample mid-level cell
    _, _, Nz = size(grid)
    k = max(1, Nz ÷ 2)

    Tᵢ = @allowscalar model.temperature[1, 1, k]
    pᵣᵢ = @allowscalar model.dynamics.reference_state.pressure[1, 1, k]
    q = Breeze.Thermodynamics.MoistureMassFractions{FT} |> zero
    ρᵢ = Breeze.Thermodynamics.density(Tᵢ, pᵣᵢ, q, constants)
    qᵛ⁺_expected = Breeze.Thermodynamics.saturation_specific_humidity(Tᵢ, ρᵢ, constants, constants.liquid)
    qᵛ⁺k = @allowscalar qᵛ⁺[1, 1, k]

    @test isfinite(qᵛ⁺k)
    @test qᵛ⁺k ≈ qᵛ⁺_expected rtol=FT(1e-5)

    test_kernel_functions_inferred(model)
end

@testset "AtmosphereModel with TetensFormula [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(4, 4, 4), x=(0, 1_000), y=(0, 1_000), z=(0, 1_000))
    tetens = TetensFormula()
    constants = ThermodynamicConstants(; saturation_vapor_pressure=tetens)

    p₀ = 101325
    θ₀ = 300
    reference_state = ReferenceState(grid, constants, base_pressure=p₀, potential_temperature=θ₀)
    dynamics = AnelasticDynamics(reference_state)

    for formulation in (:LiquidIcePotentialTemperature, :StaticEnergy)
        model = AtmosphereModel(grid; thermodynamic_constants=constants, dynamics, formulation)
        set!(model; θ=θ₀)
        time_step!(model, 1)
        @test model.clock.iteration == 1
    end
end

@testset "Split-explicit compressible dynamics require the acoustic time stepper" begin
    grid = RectilinearGrid(default_arch, Float64; size=(4, 4, 8), x=(0, 1_000), y=(0, 1_000), z=(0, 1_000))
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization())
    @test AtmosphereModel(grid; dynamics, timestepper=:AcousticRungeKutta3).timestepper isa AcousticRungeKutta3
    for timestepper in (:SSPRungeKutta3, :RungeKutta3, :QuasiAdamsBashforth2)
        @test_throws ArgumentError AtmosphereModel(grid; dynamics, timestepper)
    end
end

@testset "Default advection takes the grid's float type" begin
    Oceananigans.defaults.FloatType = Float64
    grid = RectilinearGrid(default_arch, Float32; size=(4, 4, 4), extent=(1, 1, 1))
    model = AtmosphereModel(grid)
    @test all(scheme -> eltype(scheme) == Float32, values(model.advection))
end
