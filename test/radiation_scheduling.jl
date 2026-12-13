include(joinpath(@__DIR__, "setup.jl"))

using Breeze
using Dates: DateTime, Second
using GPUArraysCore: @allowscalar
using Oceananigans
using Oceananigans.Units
using Breeze.AtmosphereModels: update_radiation!, _update_radiation!, start_of_step, refresh_for_microphysics!
using Breeze.Microphysics: DCMIP2016KesslerMicrophysics
using Breeze.Thermodynamics: TetensFormula
using Test

# Load RRTMGP and NumericalRadiation to trigger the extensions
using ClimaComms
using RRTMGP
using NCDatasets
using NumericalRadiation: NumericalRadiation

# A radiation stub that logs the clock of each update, to count updates under real time stepping
struct LoggingRadiation{S, F}
    schedule :: S
    flux_divergence :: F
    updates :: Vector{Tuple{Int, Int}}
end

function Breeze.AtmosphereModels._update_radiation!(radiation::LoggingRadiation, model)
    push!(radiation.updates, (model.clock.iteration, model.clock.stage))
    return nothing
end

# The gray RRTMGP optics and the ecCKD optics of the NumericalRadiation extension share the
# scheduling machinery of `RadiativeTransferModel`
const OPTICS = (GrayOptics(), EcCKDOptics())

@testset "Radiation scheduling" begin
    @testset "IterationInterval schedule [$(FT), $(summary(optics))]" for FT in test_float_types(), optics in OPTICS
        Oceananigans.defaults.FloatType = FT
        Nz = 8
        grid = RectilinearGrid(default_arch; size=Nz, x=FT(0), y=FT(45), z=(0, 10kilometers),
                               topology=(Flat, Flat, Bounded))

        constants = ThermodynamicConstants()
        reference_state = ReferenceState(grid, constants;
                                         base_pressure = 101325,
                                         potential_temperature = 300)
        dynamics = AnelasticDynamics(reference_state)

        # Update radiation every 3 iterations
        radiation = RadiativeTransferModel(grid, optics, constants;
                                           surface_temperature = 300,
                                           surface_emissivity = 0.98,
                                           surface_albedo = 0.1,
                                           schedule = IterationInterval(3))

        clock = Clock(time=DateTime(2024, 6, 21, 16, 0, 0))
        model = AtmosphereModel(grid; clock, dynamics,
                                formulation = :LiquidIcePotentialTemperature, radiation, advection = nothing)

        # set! triggers update_state! at iteration 0 → radiation always fires
        θ(z) = 300 + FT(0.01) * z / 1000
        qᵗ(z) = FT(0.015) * exp(-z / 2500)
        set!(model; θ=θ, qᵗ=qᵗ)

        # Only a full solve rewrites this reference
        ℐ_lw_up = radiation.approximate_updates.solved_upwelling_longwave_flux
        flux_div = radiation.flux_divergence

        # Radiation should have been computed at iteration 0
        @allowscalar begin
            @test ℐ_lw_up[1, 1, 1] > 100
            @test any(interior(flux_div) .!= 0)
        end

        # Zero the saved flux to detect whether a full solve fires
        interior(ℐ_lw_up) .= 0
        interior(flux_div) .= 0

        # During time stepping radiation solves only in the update at the start of a step
        # (stage 1); emulate those calls

        # Advance to iteration 1 → should NOT update (next update at iteration 3)
        model.clock.iteration = 1
        model.clock.time = DateTime(2024, 6, 21, 16, 0, 1)
        update_radiation!(model.radiation, model)

        @allowscalar @test ℐ_lw_up[1, 1, 1] == 0  # Radiation was skipped

        # Advance to iteration 2 → should NOT update
        model.clock.iteration = 2
        model.clock.time = DateTime(2024, 6, 21, 16, 0, 2)
        update_radiation!(model.radiation, model)

        @allowscalar @test ℐ_lw_up[1, 1, 1] == 0  # Still skipped

        # Advance to iteration 3 → SHOULD update (multiple of 3)
        model.clock.iteration = 3
        model.clock.time = DateTime(2024, 6, 21, 16, 0, 3)
        update_radiation!(model.radiation, model)

        @allowscalar @test ℐ_lw_up[1, 1, 1] > 100  # Radiation fired

        # Verify the flux divergence was also recomputed
        @test any(Array(interior(flux_div)) .!= 0)

        # update_state! solves at the start of a step on a firing iteration, and never after an
        # intermediate stage
        for stage in (2, 3, 1)
            interior(ℐ_lw_up) .= 0
            model.clock.stage = stage
            Oceananigans.TimeSteppers.update_state!(model; compute_tendencies=false)
            @allowscalar @test (ℐ_lw_up[1, 1, 1] > 100) == (stage == 1)
        end

        # ... and not at the start of a step on an iteration where the schedule does not fire
        interior(ℐ_lw_up) .= 0
        model.clock.iteration = 4
        Oceananigans.TimeSteppers.update_state!(model; compute_tendencies=false)
        @allowscalar @test ℐ_lw_up[1, 1, 1] == 0
    end

    @testset "TimeInterval schedule [$(FT), $(summary(optics))]" for FT in test_float_types(), optics in OPTICS
        Oceananigans.defaults.FloatType = FT
        Nz = 8
        grid = RectilinearGrid(default_arch; size=Nz, x=FT(0), y=FT(45), z=(0, 10kilometers),
                               topology=(Flat, Flat, Bounded))

        constants = ThermodynamicConstants()
        reference_state = ReferenceState(grid, constants;
                                         base_pressure = 101325,
                                         potential_temperature = 300)
        dynamics = AnelasticDynamics(reference_state)

        # Update radiation every 10 seconds (use numeric clock for TimeInterval compatibility)
        radiation = RadiativeTransferModel(grid, optics, constants;
                                           surface_temperature = 300,
                                           surface_emissivity = 0.98,
                                           surface_albedo = 0.1,
                                           solar_position = ApparentSolarPosition(coordinate = (FT(0), FT(45)),
                                                                                  epoch      = DateTime(2024, 6, 21, 16, 0, 0)),
                                           schedule = TimeInterval(10))

        clock = Clock(time=FT(0))
        model = AtmosphereModel(grid; clock, dynamics,
                                formulation = :LiquidIcePotentialTemperature, radiation, advection = nothing)

        θ(z) = 300 + FT(0.01) * z / 1000
        qᵗ(z) = FT(0.015) * exp(-z / 2500)
        set!(model; θ=θ, qᵗ=qᵗ)

        ℐ_lw_up = radiation.approximate_updates.solved_upwelling_longwave_flux
        flux_div = radiation.flux_divergence

        # Radiation should have been computed at iteration 0
        @allowscalar @test ℐ_lw_up[1, 1, 1] > 100

        # Initialize the schedule so it tracks time from t=0
        Oceananigans.initialize!(radiation.schedule, model)

        # Zero the saved flux to detect full solves
        interior(ℐ_lw_up) .= 0
        interior(flux_div) .= 0

        # Emulate the update at the start of each step, where scheduled solves happen

        # Advance by 5 seconds → should NOT update (interval is 10s)
        model.clock.iteration = 1
        model.clock.time = FT(5)
        update_radiation!(model.radiation, model)

        @allowscalar @test ℐ_lw_up[1, 1, 1] == 0  # Radiation was skipped

        # Advance to 10 seconds → SHOULD update
        model.clock.iteration = 2
        model.clock.time = FT(10)
        update_radiation!(model.radiation, model)

        @allowscalar @test ℐ_lw_up[1, 1, 1] > 100  # Radiation fired

        # Verify flux divergence was also recomputed
        @test any(Array(interior(flux_div)) .!= 0)

        # Zero out again
        interior(ℐ_lw_up) .= 0
        interior(flux_div) .= 0

        # Advance to 15 seconds → should NOT update (next at 20s)
        model.clock.iteration = 3
        model.clock.time = FT(15)
        update_radiation!(model.radiation, model)

        @allowscalar @test ℐ_lw_up[1, 1, 1] == 0  # Skipped

        # Advance to 20 seconds → SHOULD update
        model.clock.iteration = 4
        model.clock.time = FT(20)
        update_radiation!(model.radiation, model)

        @allowscalar @test ℐ_lw_up[1, 1, 1] > 100  # Radiation fired
    end

    @testset "Multi-column grid [$(FT), $(summary(optics))]" for FT in test_float_types(), optics in OPTICS
        Oceananigans.defaults.FloatType = FT
        Nx, Ny, Nz = 4, 4, 8
        grid = RectilinearGrid(default_arch; size=(Nx, Ny, Nz),
                               x=(0, 100kilometers), y=(0, 100kilometers), z=(0, 10kilometers),
                               topology=(Periodic, Periodic, Bounded))

        constants = ThermodynamicConstants()
        reference_state = ReferenceState(grid, constants;
                                         base_pressure = 101325,
                                         potential_temperature = 300)
        dynamics = AnelasticDynamics(reference_state)

        radiation = RadiativeTransferModel(grid, optics, constants;
                                           surface_temperature = 300,
                                           surface_emissivity = 0.98,
                                           surface_albedo = 0.1,
                                           solar_position = ApparentSolarPosition(coordinate = (FT(0), FT(45))))

        clock = Clock(time=DateTime(2024, 6, 21, 16, 0, 0))
        model = AtmosphereModel(grid; clock, dynamics,
                                formulation = :LiquidIcePotentialTemperature, radiation, advection = nothing)

        θ(x, y, z) = 300 + FT(0.01) * z / 1000
        qᵗ(x, y, z) = FT(0.015) * exp(-z / 2500)
        set!(model; θ=θ, qᵗ=qᵗ)

        ℐ_lw_up = radiation.upwelling_longwave_flux
        ℐ_sw_dn = radiation.downwelling_shortwave_flux

        # Longwave should be computed for all columns
        @allowscalar @test ℐ_lw_up[1, 1, 1] > 100

        # Shortwave should be non-zero (sun above horizon at 45°N summer solstice)
        @allowscalar @test ℐ_sw_dn[1, 1, Nz + 1] < 0  # Downwelling is negative

        # All columns should have the same fluxes (uniform ICs, same coordinate)
        lw_array = Array(interior(ℐ_lw_up))
        @test all(lw_array[:, :, 1] .== lw_array[1, 1, 1])
    end

    # Under real time stepping, scheduled solves happen once per firing iteration, in the update
    # that ends the step reaching it (clock at stage 1), with both Breeze time steppers
    @testset "Updates per firing iteration, $dynamics dynamics" for dynamics in (:anelastic, :compressible)
        grid = RectilinearGrid(default_arch; size=8, z=(0, 1000), topology=(Flat, Flat, Bounded))
        constants = ThermodynamicConstants()
        radiation = LoggingRadiation(IterationInterval(3), CenterField(grid), Tuple{Int, Int}[])
        model_dynamics = dynamics == :anelastic ?
            AnelasticDynamics(ReferenceState(grid, constants; base_pressure=101325, potential_temperature=300)) :
            CompressibleDynamics()
        model = AtmosphereModel(grid; dynamics=model_dynamics, thermodynamic_constants=constants,
                                advection=nothing, radiation)
        set!(model; θ = z -> 300 + 0.01 * z)
        @test !isempty(radiation.updates)
        @test all(update -> update == (0, 1), radiation.updates) # initialization only

        for _ in 1:7
            time_step!(model, 0.1)
        end

        scheduled = filter(update -> first(update) > 0, radiation.updates)
        @test scheduled == [(3, 1), (6, 1)]
    end

    # The clock's stage is the next stage to run: only stage 1, the start of a step, can solve. With a
    # single-stage time stepper (Oceananigans' `QuasiAdamsBashforth2`) the clock stays at stage 1,
    # so every update solves when the schedule fires. Iteration 0 always solves.
    @testset "Solve decision" begin
        for stage in 1:3
            @test start_of_step(Clock(time=0.0, stage=stage)) == (stage == 1)
        end

        for (interval, scheduled) in ((1, 0:7), (3, (0, 3, 6)))
            for iteration in 0:7, stage in 1:3
                radiation = LoggingRadiation(IterationInterval(interval), nothing, Tuple{Int, Int}[])
                clock = Clock(time=0.1iteration, iteration=iteration, stage=stage)
                update_radiation!(radiation, (; clock))
                @test !isempty(radiation.updates) == (stage == 1 && iteration in scheduled)
            end
        end
    end

    # A schedule that does not fire at iteration 0 still gets the initial fluxes, from the state the
    # last `set!` leaves, however many times `set!` runs
    @testset "Initial solve with a TimeInterval schedule after repeated set!" begin
        grid = RectilinearGrid(default_arch; size=8, x=0, y=45, z=(0, 10kilometers), topology=(Flat, Flat, Bounded))
        constants = ThermodynamicConstants()
        dynamics = AnelasticDynamics(ReferenceState(grid, constants; base_pressure=101325, potential_temperature=300))
        radiation = RadiativeTransferModel(grid, GrayOptics(), constants;
                                           surface_temperature = 300,
                                           surface_emissivity = 0.98,
                                           surface_albedo = 0.1,
                                           solar_position = FixedCosineZenith(0.6),
                                           schedule = TimeInterval(1hours))
        model = AtmosphereModel(grid; clock=Clock(time=0.0), dynamics, formulation=:LiquidIcePotentialTemperature,
                                radiation, advection=nothing)

        set!(model; θ = z -> 300 + 0.01 * z / 1000, qᵗ = z -> 0.015 * exp(-z / 2500))
        first_state = Array(interior(radiation.flux_divergence))

        set!(model; θ = z -> 290 + 0.005 * z / 1000, qᵗ = z -> 0.005 * exp(-z / 2500))
        second_state = Array(interior(radiation.flux_divergence))
        @test second_state != first_state

        # A fresh solve from the current state gives the same fluxes
        _update_radiation!(radiation, model)
        @test Array(interior(radiation.flux_divergence)) == second_state
    end

    # The fluxes change only on scheduled steps and then equal a fresh computation from the state
    # the next step starts from, after the operator-split Kessler update; the tendencies the next
    # step's first stage uses are built with them
    @testset "Scheduled fluxes with Kessler, $dynamics dynamics" for dynamics in (:anelastic, :compressible)
        grid = RectilinearGrid(default_arch; size=16, x=0, y=45, z=(0, 2400), topology=(Flat, Flat, Bounded))
        constants = ThermodynamicConstants(saturation_vapor_pressure=TetensFormula())
        radiation = RadiativeTransferModel(grid, GrayOptics(), constants;
                                           surface_temperature = 300,
                                           surface_emissivity = 0.98,
                                           surface_albedo = 0.1,
                                           # A fixed sun over a constant surface temperature: the
                                           # fluxes change only when they are solved
                                           solar_position = FixedCosineZenith(0.6),
                                           schedule = IterationInterval(3))
        model_dynamics = dynamics == :anelastic ?
            AnelasticDynamics(ReferenceState(grid, constants; base_pressure=101500, potential_temperature=299)) :
            CompressibleDynamics(SplitExplicitTimeDiscretization(); base_pressure = 101500,
                                 reference_potential_temperature = z -> 299)
        timestepper = dynamics == :anelastic ? :SSPRungeKutta3 : :AcousticRungeKutta3
        clock = Clock(time=0.0)
        model = AtmosphereModel(grid; clock, dynamics=model_dynamics, thermodynamic_constants=constants, timestepper,
                                microphysics=DCMIP2016KesslerMicrophysics(), advection=nothing, radiation)
        initial_state = (; θ = z -> 299 + 3e-3 * z, qᵛ = z -> 0.016 * exp(-z / 2000),
                           qᶜˡ = z -> 6e-4 * exp(-((z - 1200) / 200)^2), qʳ = z -> 2e-3 * exp(-((z - 900) / 300)^2))
        if dynamics == :anelastic
            set!(model; initial_state...)
        else
            set!(model; ρ = z -> 1.17 * exp(-z / 9000), initial_state..., enforce_mass_conservation = false)
        end

        flux_divergence = radiation.flux_divergence
        for n in 1:6
            before = Array(interior(flux_divergence))
            time_step!(model, 1)
            after = Array(interior(flux_divergence))
            if n % 3 == 0
                @test after != before
                tendencies = map(G -> Array(interior(G)), model.timestepper.Gⁿ)

                # A fresh computation from the post-Kessler state the next step starts from is identical.
                # Re-diagnose that state first, so that a solve from stale (pre-Kessler) diagnostics
                # does not match by reading the same stale temperature.
                refresh_for_microphysics!(model)
                _update_radiation!(radiation, model)
                @test Array(interior(flux_divergence)) == after

                # ... and the next step's first-stage tendencies already use these fluxes
                Oceananigans.TimeSteppers.update_state!(model)
                for (G, expected) in zip(model.timestepper.Gⁿ, tendencies)
                    @test Array(interior(G)) == expected
                end
            else
                @test after == before
            end
        end
    end
end
