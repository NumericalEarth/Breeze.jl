include(joinpath(@__DIR__, "setup.jl"))

using Breeze
using Oceananigans
using Test

@testset "Advection scheme configuration [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(8, 8, 8), x=(0, 1_000), y=(0, 1_000), z=(0, 1_000))
    constants = ThermodynamicConstants()

    p₀ = FT(101325)
    θ₀ = FT(300)
    reference_state = ReferenceState(grid, constants, base_pressure=p₀, potential_temperature=θ₀)
    dynamics = AnelasticDynamics(reference_state)

    # Every configuration builds both formulations, but time-steps only one of them: they alternate,
    # so each formulation is stepped under three advection configurations and each configuration
    # once, without compiling the time step twelve times.

    @testset "Default advection schemes" begin
        static_energy_model = AtmosphereModel(grid; thermodynamic_constants=constants, dynamics,
                                              formulation=:StaticEnergy)
        potential_temperature_model = AtmosphereModel(grid; thermodynamic_constants=constants, dynamics,
                                                      formulation=:LiquidIcePotentialTemperature)

        @test static_energy_model.advection.ρs isa Centered
        @test potential_temperature_model.advection.ρθ isa Centered

        for model in (static_energy_model, potential_temperature_model)
            @test model.advection.momentum isa Centered
            @test model.advection.ρqᵛ isa Centered
        end
        time_step!(static_energy_model, 1)
    end

    @testset "Unified advection parameter" begin
        static_energy_model = AtmosphereModel(grid; thermodynamic_constants=constants,
                                              dynamics, formulation=:StaticEnergy, advection=WENO())

        potential_temperature_model= AtmosphereModel(grid; thermodynamic_constants=constants,
                                                     dynamics, formulation=:LiquidIcePotentialTemperature, advection=WENO())

        @test static_energy_model.advection.ρs isa WENO
        @test potential_temperature_model.advection.ρθ isa WENO

        for model in (static_energy_model, potential_temperature_model)
            @test model.advection.momentum isa WENO
            @test model.advection.ρqᵛ isa WENO
        end
        time_step!(potential_temperature_model, 1)
    end

    @testset "Separate momentum and tracer advection" begin
        kw = (thermodynamic_constants=constants, momentum_advection = WENO(), scalar_advection = Centered(order=2))
        static_energy_model = AtmosphereModel(grid; dynamics, formulation=:StaticEnergy, kw...)
        potential_temperature_model = AtmosphereModel(grid; dynamics, formulation=:LiquidIcePotentialTemperature, kw...)

        @test static_energy_model.advection.ρs isa Centered
        @test potential_temperature_model.advection.ρθ isa Centered

        for model in (static_energy_model, potential_temperature_model)
            @test model.advection.momentum isa WENO
            @test model.advection.ρqᵛ isa Centered
        end
        time_step!(static_energy_model, 1)
    end

    @testset "FluxFormAdvection for momentum and tracers" begin
        advection = FluxFormAdvection(WENO(), WENO(), Centered(order=2))
        kw = (; thermodynamic_constants=constants, advection)
        static_energy_model = AtmosphereModel(grid; dynamics, formulation=:StaticEnergy, kw...)
        potential_temperature_model = AtmosphereModel(grid; dynamics, formulation=:LiquidIcePotentialTemperature, kw...)

        @test static_energy_model.advection.ρs isa FluxFormAdvection
        @test static_energy_model.advection.ρs.x isa WENO
        @test static_energy_model.advection.ρs.y isa WENO
        @test static_energy_model.advection.ρs.z isa Centered

        @test potential_temperature_model.advection.ρθ isa FluxFormAdvection
        @test potential_temperature_model.advection.ρθ.x isa WENO
        @test potential_temperature_model.advection.ρθ.y isa WENO
        @test potential_temperature_model.advection.ρθ.z isa Centered

        for model in (static_energy_model, potential_temperature_model)
            @test model.advection.momentum isa FluxFormAdvection
            @test model.advection.ρqᵛ isa FluxFormAdvection
            @test model.advection.ρqᵛ.x isa WENO
            @test model.advection.ρqᵛ.y isa WENO
            @test model.advection.ρqᵛ.z isa Centered
        end
        time_step!(potential_temperature_model, 1)
    end

    @testset "Tracer advection with user tracers" begin
        kw = (thermodynamic_constants=constants, tracers = :c, scalar_advection = UpwindBiased(order=1))
        static_energy_model = AtmosphereModel(grid; dynamics, formulation=:StaticEnergy, kw...)
        potential_temperature_model = AtmosphereModel(grid; dynamics, formulation=:LiquidIcePotentialTemperature, kw...)

        @test static_energy_model.advection.ρs isa UpwindBiased
        @test potential_temperature_model.advection.ρθ isa UpwindBiased

        for model in (static_energy_model, potential_temperature_model)
            @test model.advection.momentum isa Centered
            @test model.advection.ρqᵛ isa UpwindBiased
            @test model.advection.c isa UpwindBiased
        end
        time_step!(static_energy_model, 1)
    end

    @testset "Mixed configuration with tracers" begin
        scalar_advection = (; c=Centered(order=2), ρqᵛ=WENO())
        kw = (thermodynamic_constants=constants, tracers = :c, momentum_advection = WENO(), scalar_advection)
        static_energy_model = AtmosphereModel(grid; dynamics, formulation=:StaticEnergy, kw...)
        potential_temperature_model = AtmosphereModel(grid; dynamics, formulation=:LiquidIcePotentialTemperature, kw...)

        @test static_energy_model.advection.ρs isa Centered
        @test potential_temperature_model.advection.ρθ isa Centered

        for model in (static_energy_model, potential_temperature_model)
            @test model.advection.momentum isa WENO
            @test model.advection.ρqᵛ isa WENO
            @test model.advection.c isa Centered
        end
        time_step!(potential_temperature_model, 1)
    end
end

@testset "Tracer halos stay finite where the total density is zero [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(8, 8, 8), x=(0, 1_000), y=(0, 1_000), z=(0, 1_000),
                           halo=(5, 5, 5), topology=(Bounded, Bounded, Bounded))
    model = AtmosphereModel(grid; tracers=(:a,))
    set!(model; u = 1)
    set!(model.tracers.a, 1)

    ρ = Array(parent(Breeze.AtmosphereModels.total_density(model.dynamics)))
    @test any(iszero, ρ)   # the outer halo a mirror fill cannot reach

    time_step!(model, 1)
    @test !any(isnan, Array(parent(model.tracers.a)))
    @test all(isfinite, Array(interior(model.tracers.a)))
end
