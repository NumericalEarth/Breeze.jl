include(joinpath(@__DIR__, "setup.jl"))

using Breeze
using Breeze.AtmosphereModels: approximate_radiation_update!, update_radiation!, _update_radiation!,
                               surface_temperature_bounds
using Breeze.CelestialMechanics: cos_solar_zenith_angle
using Dates
using GPUArraysCore: @allowscalar
using Oceananigans
using Oceananigans.Units
using Oceananigans: UpdateStateCallsite, prognostic_state, restore_prognostic_state!
using Oceananigans.TimeSteppers: update_state!
using Oceananigans.Utils: SpecifiedTimes, next_actuation_time
using Test

# Load both radiation extensions
using ClimaComms
using NCDatasets
using RRTMGP
using NumericalRadiation: NumericalRadiation

# A cloudy column at 45°N, by default solved hourly
function radiating_column(grid; epoch = nothing,
                          optics = GrayOptics(),
                          surface_temperature = 300,
                          solar_position = ApparentSolarPosition(; epoch),
                          schedule = TimeInterval(1hours),
                          clock = Clock(time=zero(eltype(grid))),
                          dynamics = nothing,
                          θ = z -> 300 + 5e-6 * z,
                          qᵗ = z -> 0.020 * exp(-z / 3000),
                          wrap = identity,
                          radiation_options...)
    constants = ThermodynamicConstants()
    if isnothing(dynamics) || dynamics === PrescribedDynamics
        reference_state = ReferenceState(grid, constants; base_pressure=101325, potential_temperature=300)
        dynamics = isnothing(dynamics) ? AnelasticDynamics(reference_state) : PrescribedDynamics(reference_state)
    end
    radiation = RadiativeTransferModel(grid, optics, constants;
                                       surface_temperature, surface_emissivity = 0.98, surface_albedo = 0.1,
                                       solar_position, schedule, radiation_options...) |> wrap

    microphysics = SaturationAdjustment(equilibrium = WarmPhaseEquilibrium())
    model = AtmosphereModel(grid; dynamics, microphysics, radiation, clock, advection=nothing)
    set!(model; θ, qᵗ)
    return model
end

# A radiation type that wraps a radiative transfer model extends `update_radiation!`, and
# `initialize_radiation_schedule!` so that a time schedule starts at the model's clock
struct WrappedRadiation{F, S, R}
    flux_divergence :: F
    schedule :: S
    radiative_transfer_model :: R
end

WrappedRadiation(rtm) = WrappedRadiation(rtm.flux_divergence, rtm.schedule, rtm)

Breeze.AtmosphereModels.update_radiation!(radiation::WrappedRadiation, model) =
    Breeze.AtmosphereModels.update_radiation!(radiation.radiative_transfer_model, model)

Breeze.AtmosphereModels.initialize_radiation_schedule!(radiation::WrappedRadiation, clock) =
    Breeze.AtmosphereModels.initialize_radiation_schedule!(radiation.radiative_transfer_model, clock)

radiative_transfer_model(radiation) = radiation
radiative_transfer_model(radiation::WrappedRadiation) = radiation.radiative_transfer_model

solved_cosine(model) = Array(model.radiation.approximate_updates.solved_cos_zenith)

column(field) = vec(Array(interior(field)))
longwave_columns(radiation) = column.((radiation.upwelling_longwave_flux, radiation.downwelling_longwave_flux))
top_downwelling_shortwave(radiation) = last(column(radiation.downwelling_shortwave_flux))

# The shortwave fluxes per unit incoming sunlight
normalized_shortwave(radiation) = map(flux -> column(flux) / top_downwelling_shortwave(radiation),
                                      (radiation.upwelling_shortwave_flux, radiation.downwelling_shortwave_flux))

# A state update at `time`, between the steps of a run
function update_at!(model, time; iteration=1)
    model.clock.time = time
    model.clock.iteration = iteration
    update_state!(model; compute_tendencies=false)
    return model
end

# Longwave fluxes solved at `solved_temperature`, updated to `updated_temperature`, then solved there
function longwave_update_and_solve(grid, optics, solved_temperature, updated_temperature)
    T₀ = Field{Center, Center, Nothing}(grid)
    set!(T₀, solved_temperature)
    model = radiating_column(grid; epoch=DateTime(2024, 6, 21, 12), optics, surface_temperature=T₀)
    radiation = model.radiation
    before = longwave_columns(radiation)

    set!(T₀, updated_temperature)
    approximate_radiation_update!(radiation, model)
    updated = longwave_columns(radiation)

    _update_radiation!(radiation, model)
    solved = longwave_columns(radiation)

    return radiation, before, updated, solved
end

# `nt` without the entries `names`
drop(nt, names...) = (; (name => value for (name, value) in pairs(nt) if name ∉ names)...)

@testset "Small Float32 temperature changes accumulate between solves" begin
    FT = Float32
    Oceananigans.defaults.FloatType = FT
    grid = radiation_column_grid(FT, 16, 10kilometers)
    T₀ = Field{Center, Center, Nothing}(grid)
    set!(T₀, 300)
    model = radiating_column(grid; epoch=DateTime(2024, 6, 21, 12), surface_temperature=T₀)
    radiation = model.radiation
    before = longwave_columns(radiation)
    heating_before = column(radiation.flux_divergence)

    # The same final temperature gives the same fluxes however many updates reach it, even in Float32
    set!(T₀, 301)
    approximate_radiation_update!(radiation, model)
    single_update = longwave_columns(radiation)
    single_heating = column(radiation.flux_divergence)
    set!(T₀, 300)
    approximate_radiation_update!(radiation, model)
    @test longwave_columns(radiation) == before

    for n in 1:10000
        set!(T₀, FT(300) + FT(n) / FT(10000))
        approximate_radiation_update!(radiation, model)
    end
    @test longwave_columns(radiation) == single_update
    @test column(radiation.flux_divergence) == single_heating

    _update_radiation!(radiation, model)
    solved = longwave_columns(radiation)
    @test single_update[1] .- before[1] ≈ solved[1] .- before[1] rtol=sqrt(eps(FT))
    @test single_heating .- heating_before ≈ column(radiation.flux_divergence) .- heating_before rtol=sqrt(eps(FT))
end

@testset "InlineWavelengthIntegration [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    clouds = CloudScatteringTables()
    wavelength_integration = InlineWavelengthIntegration()
    @test EcCKDOptics().wavelength_integration isa DeferredWavelengthIntegration
    @test endswith(sprint(show, EcCKDOptics()), "└── clouds: nothing")
    @test endswith(sprint(show, EcCKDOptics(; wavelength_integration)), "├── clouds: nothing\n└── wavelength_integration: InlineWavelengthIntegration()")

    # Columns of different temperature and cloud, in batches that overlap, at day and at night
    grid = RectilinearGrid(default_arch, FT; size = (3, 5, 16), x = (0, 3kilometers), y = (0, 5kilometers), z = (0, 10kilometers))
    θ(x, y, z) = 300 + x / 1000 + 5e-6 * z
    qᵗ(x, y, z) = (0.014 + 0.002 * y / 1000) * exp(-z / 3000)

    for cos_zenith in (0.6, 0.0)
        deferred, inline = map((DeferredWavelengthIntegration(), wavelength_integration)) do wavelength_integration
            T₀ = Field{Center, Center, Nothing}(grid)
            set!(T₀, (x, y) -> 300 + y / 1000)
            model = radiating_column(grid; optics = EcCKDOptics(; clouds, wavelength_integration), surface_temperature = T₀,
                                     solar_position = FixedCosineZenith(cos_zenith), column_batches = 2, θ, qᵗ)
            solved = Array(interior(model.radiation.flux_divergence))
            set!(T₀, 305)
            approximate_radiation_update!(model.radiation, model)
            (; model.radiation, solved)
        end

        # Only a GPU runs the inline integration
        @test deferred.radiation.longwave_solver.wavelength_integration isa DeferredWavelengthIntegration
        @test (inline.radiation.longwave_solver.wavelength_integration isa InlineWavelengthIntegration) == (default_arch isa GPU)

        rtol = 10sqrt(eps(FT))
        @test maximum(abs, deferred.solved) > 0
        @test deferred.solved ≈ inline.solved rtol = rtol
        for name in (:upwelling_longwave_flux, :downwelling_longwave_flux, :upwelling_shortwave_flux, :downwelling_shortwave_flux)
            a, b = (Array(interior(getproperty(r.radiation, name))) for r in (deferred, inline))
            @test all(isfinite, b)
            @test a ≈ b rtol = rtol
        end
        for name in (:upwelling_longwave_response, :downwelling_longwave_response)
            a, b = (Array(interior(getproperty(r.radiation.approximate_updates, name))) for r in (deferred, inline))
            @test a ≈ b rtol = FT(0.01)
        end
    end
end

@testset "A radiation solve writes only the faces of the grid: $(nameof(typeof(wavelength_integration))) [$(FT)]" for FT in test_float_types(),
        wavelength_integration in (DeferredWavelengthIntegration(), InlineWavelengthIntegration())

    Oceananigans.defaults.FloatType = FT
    grid = radiation_column_grid(FT, 16, 10kilometers)
    T₀ = Field{Center, Center, Nothing}(grid)
    set!(T₀, 300)
    model = radiating_column(grid; optics = EcCKDOptics(; wavelength_integration), surface_temperature = T₀,
                             solar_position = FixedCosineZenith(0.6))
    radiation = model.radiation
    updates = radiation.approximate_updates
    fields = (radiation.upwelling_longwave_flux, radiation.downwelling_longwave_flux,
              radiation.upwelling_shortwave_flux, radiation.downwelling_shortwave_flux,
              updates.upwelling_longwave_response, updates.downwelling_longwave_response)

    # Levels below and above the faces of the grid hold a sentinel, which the solve must leave alone
    sentinel = FT(-999)
    foreach(field -> fill!(parent(field), sentinel), fields)
    _update_radiation!(radiation, model)

    Hz, Nz = grid.Hz, size(grid, 3)
    for field in fields
        levels = Array(parent(field))
        @test size(levels, 3) == Nz + 1 + 2Hz
        @test all(==(sentinel), levels[:, :, 1:Hz])
        @test all(==(sentinel), levels[:, :, Hz+Nz+2:end])
        @test !any(==(sentinel), Array(interior(field)))
    end
end

@testset "Approximate radiation updates between solves [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT

    @testset "Longwave fluxes follow the surface temperature: $(nameof(typeof(optics)))" for optics in
            (GrayOptics(), ClearSkyOptics(), AllSkyOptics(), EcCKDOptics(), EcCKDOptics(wavelength_integration = InlineWavelengthIntegration()))

        grid = radiation_column_grid(FT, 16, 10kilometers)
        radiation, before, updated, solved = longwave_update_and_solve(grid, optics, 300, 305)
        expected_bounds = optics isa Union{ClearSkyOptics, AllSkyOptics} ? (160, 355) : nothing
        @test surface_temperature_bounds(radiation) === expected_bounds
        if optics isa GrayOptics
            @test vec(Array(radiation.longwave_solver.flux.flux_up)) == solved[1]
        elseif optics isa Union{ClearSkyOptics, AllSkyOptics}
            @test vec(Array(RRTMGP.lw_flux_up(radiation.longwave_solver)))[eachindex(solved[1])] == solved[1]
        end

        # The update matches a gray solve exactly (linear in emission) and a spectral one nearly
        rtol = optics isa GrayOptics ? sqrt(eps(FT)) : FT(0.02)
        @test updated[1] .- before[1] ≈ solved[1] .- before[1] rtol = rtol
        @test updated[2] .- before[2] ≈ solved[2] .- before[2] rtol = rtol
    end

    @testset "ecCKD retains its surface emission outside RRTMGP's bounds" begin
        grid = radiation_column_grid(FT, 16, 10kilometers)
        for (solved_temperature, updated_temperature) in ((354.6, 354.9), (358, 360), (158, 159))
            radiation, before, updated, solved = longwave_update_and_solve(grid, EcCKDOptics(), solved_temperature, updated_temperature)
            @test isnothing(surface_temperature_bounds(radiation))
            @test updated[1][1] > before[1][1]
            @test updated[1] .- before[1] ≈ solved[1] .- before[1] rtol=FT(0.02)
            @test updated[2] .- before[2] ≈ solved[2] .- before[2] rtol=FT(0.02)
        end
    end

    @testset "Longwave fluxes follow the surface temperature RRTMGP solves at" begin
        # RRTMGP clamps to 355 K: near it the response uses a cooler surface, above it fluxes stay put
        grid = radiation_column_grid(FT, 16, 10kilometers)
        for (solved_temperature, updated_temperature) in ((354.6, 354.9), (354.6, 356), (358, 360))
            _, before, updated, solved = longwave_update_and_solve(grid, ClearSkyOptics(), solved_temperature, updated_temperature)
            @test updated[1] .- before[1] ≈ solved[1] .- before[1] rtol = FT(0.02)
            @test updated[2] .- before[2] ≈ solved[2] .- before[2] rtol = FT(0.02)
        end
    end

    @testset "Shortwave fluxes follow the sun" begin
        epoch = DateTime(2024, 6, 21, 10)
        model = radiating_column(radiation_column_grid(FT, 16, 10kilometers); epoch)
        radiation = model.radiation
        S₀ = radiation.solar_constant

        # The solve scales its fluxes to the sun of the moment, and each update moves them with the sun
        @test top_downwelling_shortwave(radiation) ≈ -S₀ * cos_solar_zenith_angle(epoch, 0, 45) rtol = sqrt(eps(FT))

        model.clock.time = 45minutes
        approximate_radiation_update!(radiation, model)
        @test top_downwelling_shortwave(radiation) ≈ -S₀ * cos_solar_zenith_angle(epoch + Minute(45), 0, 45) rtol = sqrt(eps(FT))
    end

    @testset "A sun rising between solves" begin
        # The sun rises at 45°N on the solstice at about 04:13 UTC on the prime meridian
        epoch = DateTime(2024, 6, 21, 3, 30)
        model = radiating_column(radiation_column_grid(FT, 16, 10kilometers); epoch)
        radiation = model.radiation
        @test all(iszero, column(radiation.downwelling_shortwave_flux))

        model.clock.time = 55minutes
        approximate_radiation_update!(radiation, model)
        μ₀ = cos_solar_zenith_angle(epoch + Minute(55), 0, 45)
        @test μ₀ > 0
        @test top_downwelling_shortwave(radiation) ≈ -radiation.solar_constant * μ₀ rtol = sqrt(eps(FT))
        @test @allowscalar radiation.downwelling_shortwave_flux[1, 1, 1] < 0
    end

    @testset "Time stepping between solves" begin
        model = radiating_column(radiation_column_grid(FT, 16, 10kilometers); epoch = DateTime(2024, 6, 21, 8))
        radiation = model.radiation
        solved = top_downwelling_shortwave(radiation)

        time_step!(model, 60) # the first step solves again with its time step known
        solved_window_mean = solved_cosine(model)
        for _ in 1:2
            time_step!(model, 60)
        end

        # The morning sun climbs between solves without a new solve
        @test solved_cosine(model) == solved_window_mean
        @test top_downwelling_shortwave(radiation) < solved
        ℐ_net = column(radiation.upwelling_longwave_flux) .+ column(radiation.downwelling_longwave_flux) .+
                column(radiation.upwelling_shortwave_flux) .+ column(radiation.downwelling_shortwave_flux)
        Δz = 10kilometers / 16
        @test Δz * sum(column(radiation.flux_divergence)) ≈ ℐ_net[1] - ℐ_net[end] rtol = sqrt(eps(FT))
    end

    @testset "Calendar and explicit-time schedules" begin
        grid = radiation_column_grid(FT, 8, 10kilometers)
        epoch = DateTime(2024, 6, 21, 10)
        first_half_hour = solved_cosine(radiating_column(grid; epoch, schedule=TimeInterval(30minutes)))
        second_half_hour = solved_cosine(radiating_column(grid; epoch=epoch + Minute(30), schedule=TimeInterval(30minutes)))

        for (schedule, clock) in ((TimeInterval(Minute(30)), Clock(time=epoch)),
                                  (TimeInterval([30minutes, 1hours]), Clock(time=FT(0))),
                                  (SpecifiedTimes([30minutes, 1hours]), Clock(time=FT(0))),
                                  (TimeInterval([epoch + Minute(30), epoch + Hour(1)]), Clock(time=epoch)))
            model = radiating_column(grid; epoch, schedule, clock)
            @test solved_cosine(model) ≈ first_half_hour

            # Actuate in the update that ends the step reaching the first listed time; the next solve is
            # another half hour away.
            model.clock.time += ifelse(model.clock.time isa DateTime, Minute(30), 30minutes)
            model.clock.iteration = 1
            update_radiation!(model.radiation, model)
            @test solved_cosine(model) ≈ second_half_hour
            expected = -model.radiation.solar_constant * cos_solar_zenith_angle(epoch + Minute(30), 0, 45)
            @test top_downwelling_shortwave(model.radiation) ≈ expected rtol = sqrt(eps(FT))

            # Exhaust explicit times without trying to sample an infinite interval.
            model.clock.time += ifelse(model.clock.time isa DateTime, Hour(1), 1hours)
            model.clock.iteration = 2
            update_radiation!(model.radiation, model)
            @test all(isfinite, column(model.radiation.downwelling_shortwave_flux))
        end

        # An unknown interval still follows the moving sun and becomes dark at sunset.
        model = radiating_column(grid; epoch, schedule=TimeInterval(Inf))
        solved = top_downwelling_shortwave(model.radiation)
        @test solved ≈ -model.radiation.solar_constant * cos_solar_zenith_angle(epoch, 0, 45) rtol = sqrt(eps(FT))
        update_at!(model, model.clock.time + 1hours)
        expected = -model.radiation.solar_constant * cos_solar_zenith_angle(epoch + Hour(1), 0, 45)
        @test top_downwelling_shortwave(model.radiation) ≈ expected rtol = sqrt(eps(FT))
        update_at!(model, 14hours)
        @test all(iszero, column(model.radiation.downwelling_shortwave_flux))
        @test all(iszero, column(model.radiation.upwelling_shortwave_flux))
        @test model.radiation.schedule.actuations == 0
    end

    @testset "Daylight at the ends of the radiation interval" begin
        grid = radiation_column_grid(FT, 8, 10kilometers)
        solar_position = DiurnalSolarPosition(FT; latitude=0)
        current_sun(model) = -model.radiation.solar_constant * cos(2π * model.clock.time / solar_position.day_length)

        # The sun sets a minute after the solve.
        model = radiating_column(grid; solar_position, clock=Clock(time=FT(6hours - 1minutes)))
        @test top_downwelling_shortwave(model.radiation) ≈ current_sun(model) rtol = sqrt(eps(FT))

        # The sun rises a minute before the next solve.
        model = radiating_column(grid; solar_position, clock=Clock(time=FT(-7hours + 1minutes)))
        @test iszero(top_downwelling_shortwave(model.radiation))
        update_at!(model, FT(-6hours + 30))
        @test top_downwelling_shortwave(model.radiation) ≈ current_sun(model) rtol = sqrt(eps(FT))

        # A night-time solve with no known interval must acquire a transmittance at sunrise.
        model = radiating_column(grid; solar_position, schedule=TimeInterval(Inf), clock=Clock(time=FT(-6hours - 1minutes)))
        for stage in (2, 3)
            model.clock.stage = stage
            update_at!(model, FT(-5hours))
            @test iszero(only(solved_cosine(model)))
        end
        model.clock.stage = 1
        update_at!(model, FT(-5hours))
        @test top_downwelling_shortwave(model.radiation) ≈ current_sun(model) rtol = sqrt(eps(FT))
        @test any(>(0), column(model.radiation.upwelling_shortwave_flux))
        @test model.radiation.schedule.actuations == 0
    end

    @testset "Shortwave path uses the duration-weighted daylight mean" begin
        grid = radiation_column_grid(FT, 8, 10kilometers)
        solar_position = DiurnalSolarPosition(FT; latitude=0)
        sunlit_time = 24minutes
        angle_span = 2π * sunlit_time / solar_position.day_length
        mean_cosine = (1 - cos(angle_span)) / angle_span
        reference = radiating_column(grid; solar_position=FixedCosineZenith(FT(mean_cosine)))

        # Only 24 minutes of a three-hour interval are sunlit, at either end of the interval.
        for start_time in (-9hours + sunlit_time, 6hours - sunlit_time)
            model = radiating_column(grid; solar_position, schedule=TimeInterval(3hours), clock=Clock(time=FT(start_time)))
            @test only(solved_cosine(model)) ≈ mean_cosine rtol = sqrt(eps(FT))
            update_at!(model, FT(ifelse(start_time < 0, -6hours + sunlit_time / 2, 6hours - sunlit_time / 2)))
            for (flux, expected) in zip(normalized_shortwave(model.radiation), normalized_shortwave(reference.radiation))
                @test flux ≈ expected rtol = sqrt(eps(FT))
            end
        end
    end

    @testset "A sun climbing far above the slant path of the last solve solves again" begin
        grid = radiation_column_grid(FT, 8, 10kilometers)
        solar_position = DiurnalSolarPosition(FT; latitude=0)
        sun(time) = cos(2π * time / solar_position.day_length)

        # With no known interval each solve takes the current sun, here a minute above the horizon.
        # Once the sun is four times higher, the update solves again
        model = radiating_column(grid; solar_position, schedule=TimeInterval(Inf), clock=Clock(time=FT(-6hours - 1minutes)))
        for (time, solved_time) in ((-6hours + 1minutes, -6hours + 1minutes),
                                    (-6hours + 3minutes, -6hours + 1minutes),
                                    (-3hours, -3hours))
            update_at!(model, FT(time))
            @test only(solved_cosine(model)) ≈ sun(solved_time) rtol = sqrt(eps(FT))
            @test top_downwelling_shortwave(model.radiation) ≈ -model.radiation.solar_constant * sun(time) rtol = sqrt(eps(FT))
        end
        @test model.radiation.schedule.actuations == 0

        reference = radiating_column(grid; solar_position=FixedCosineZenith(FT(sun(-3hours))))
        for (flux, expected) in zip(normalized_shortwave(model.radiation), normalized_shortwave(reference.radiation))
            @test flux ≈ expected rtol = sqrt(eps(FT))
        end
    end

    @testset "Sunlight past an underestimated radiation interval solves again" begin
        grid = radiation_column_grid(FT, 8, 10kilometers)
        solar_position = DiurnalSolarPosition(FT; latitude=0)
        ω = 2π / solar_position.day_length
        window_mean(start, duration) = (sin(ω * (start + duration)) - sin(ω * start)) / (ω * duration)

        # Four steps of 10 s, the last sunlit; growing steps push the next solve well past sunrise
        clock = Clock(time=FT(-6hours - 30), last_Δt=FT(10))
        model = radiating_column(grid; solar_position, schedule=IterationInterval(4), clock)
        @test only(solved_cosine(model)) ≈ window_mean(-6hours, 10) rtol = 1e-3

        update_at!(model, FT(-5hours); iteration=2)
        @test only(solved_cosine(model)) ≈ window_mean(-5hours, 20) rtol = 1e-3
    end

    @testset "A solve in the time step of sunset averages from the start of the step" for dynamics in
            (nothing, CompressibleDynamics(SplitExplicitTimeDiscretization()))
        grid = radiation_column_grid(FT, 8, 10kilometers)
        solar_position = DiurnalSolarPosition(FT; latitude=0)
        ω = 2π / solar_position.day_length
        Δt = 10

        # Sunset falls 7 s after the solve that ends the second step, within the third step
        model = radiating_column(grid; dynamics, solar_position, schedule=IterationInterval(2),
                                 clock=Clock(time=FT(6hours - 2Δt - 7)))
        for _ in 1:2
            time_step!(model, Δt)
        end

        solved = FT[]
        record_solved_cosine(model) = push!(solved, only(solved_cosine(model)))
        callback = Callback(record_solved_cosine, IterationInterval(1); callsite=UpdateStateCallsite())
        time_step!(model, Δt; callbacks=[callback])

        # One solve, averaged over the 7 sunlit seconds, and no daylight solve before sunset
        @test length(solved) == 3
        @test all(==(first(solved)), solved)
        @test first(solved) ≈ (1 - cos(7ω)) / 7ω rtol = 1e-3
    end

    @testset "Columns around the globe solve only on schedule" begin
        grid = LatitudeLongitudeGrid(default_arch, FT; size=(24, 12, 4), longitude=(-180, 180), latitude=(-84, 84),
                                     z=(0, 10kilometers))
        θ(λ, φ, z) = 300 + 5e-6 * z
        qᵗ(λ, φ, z) = 0.020 * exp(-z / 3000)
        model = radiating_column(grid; epoch=DateTime(2024, 6, 21), dynamics=PrescribedDynamics, θ, qᵗ)

        # Every solve changes the solved cosine of the columns it lights
        solves = Ref(0)
        last_solved = Ref(solved_cosine(model))
        function count_solves(model)
            current = solved_cosine(model)
            solves[] += current != last_solved[]
            last_solved[] = current
        end
        callback = Callback(count_solves, IterationInterval(1); callsite=UpdateStateCallsite())
        for _ in 1:12
            time_step!(model, 10minutes; callbacks=[callback])
        end

        # The hourly schedule solves at the end of the sixth and twelfth steps. The window of the
        # initial solve already ends at the first of them, so the first step does not solve again,
        # and along the terminator no stage finds sunlight its solve did not average over.
        @test solves[] == 2
        @test model.radiation.schedule.actuations == 2
    end

    @testset "Fluxes follow every stage and the completed step ($wrap)" for dynamics in
            (nothing, CompressibleDynamics(SplitExplicitTimeDiscretization())), wrap in (identity, WrappedRadiation)
        grid = radiation_column_grid(FT, 8, 10kilometers)
        solar_position = DiurnalSolarPosition(FT; latitude=0)
        model = radiating_column(grid; dynamics, solar_position, clock=Clock(time=FT(5hours)), wrap)
        rtm = radiative_transfer_model(model.radiation)
        stages = Int[]
        function check_sun(model)
            push!(stages, model.clock.stage)
            expected = -rtm.solar_constant * cos(2π * model.clock.time / solar_position.day_length)
            @test top_downwelling_shortwave(rtm) ≈ expected rtol = sqrt(eps(FT))
        end
        callback = Callback(check_sun, IterationInterval(1); callsite=UpdateStateCallsite())
        time_step!(model, 10; callbacks=[callback])
        @test stages == [1, 2, 3, 1]
        @test rtm.schedule.actuations == 0 # every stage updates between solves
    end

    @testset "Older checkpoints refresh missing radiation caches: $schedule_kind" for schedule_kind in (:hourly, :every_step)
        make_schedule() = schedule_kind === :hourly ? TimeInterval(1hours) : IterationInterval(1)
        grid = radiation_column_grid(FT, 8, 10kilometers)
        solar_position = DiurnalSolarPosition(FT; latitude=0, noon_offset=12hours)
        model = radiating_column(grid; solar_position, schedule=make_schedule())
        model.clock.time = FT(12hours)
        model.clock.iteration = 10
        update_radiation!(model.radiation, model)
        saved = prognostic_state(model)
        without_cache = merge(saved, (; radiation=drop(saved.radiation, :approximate_updates, :cache_valid)))
        without_radiation = drop(saved, :radiation)
        without_validity = merge(saved, (; radiation=drop(saved.radiation, :cache_valid)))
        array_validity = merge(saved, (; radiation=merge(saved.radiation, (; cache_valid=[true]))))
        incremental_updates = isnothing(saved.radiation.approximate_updates) ? nothing :
            merge(drop(saved.radiation.approximate_updates, :solved_upwelling_longwave_flux), (; obsolete_flux=nothing))
        without_reference_fluxes = merge(saved, (; radiation=merge(saved.radiation, (; approximate_updates=incremental_updates))))

        for checkpoint in (without_cache, without_radiation, without_validity, array_validity, without_reference_fluxes)
            restored = radiating_column(grid; solar_position, schedule=make_schedule())
            @test iszero(top_downwelling_shortwave(restored.radiation))
            restore_prognostic_state!(restored, checkpoint)
            # A second checkpoint before any state update must preserve invalidity too.
            intermediate = prognostic_state(restored)
            restored = radiating_column(grid; solar_position, schedule=make_schedule())
            restore_prognostic_state!(restored, intermediate)
            schedule_state = prognostic_state(restored.radiation.schedule)
            update_state!(restored; compute_tendencies=false)
            @test top_downwelling_shortwave(restored.radiation) ≈ -restored.radiation.solar_constant
            for (restored_flux, expected_flux) in zip(longwave_columns(restored.radiation), longwave_columns(model.radiation))
                @test restored_flux ≈ expected_flux rtol = sqrt(eps(FT))
            end
            # The update at the start of a step consults the schedule: an actuation due now is
            # consumed by this solve, and a stateless schedule is unchanged
            if schedule_kind === :hourly
                @test next_actuation_time(restored.radiation.schedule) > restored.clock.time
            else
                @test prognostic_state(restored.radiation.schedule) == schedule_state
            end
        end
    end

    @testset "Restart between solves with a changing surface temperature" begin
        grid = radiation_column_grid(FT, 8, 10kilometers)
        epoch = DateTime(2024, 6, 21, 10)
        T₀ = Field{Center, Center, Nothing}(grid)
        set!(T₀, 300)
        continuous = radiating_column(grid; epoch, surface_temperature=T₀, schedule=IterationInterval(10))
        for _ in 1:2
            time_step!(continuous, 10)
        end
        set!(T₀, 305)
        time_step!(continuous, 10)
        saved = prognostic_state(continuous)

        T₀_restored = Field{Center, Center, Nothing}(grid)
        set!(T₀_restored, 305)
        restored = radiating_column(grid; epoch, surface_temperature=T₀_restored, schedule=IterationInterval(10))
        restore_prognostic_state!(restored, saved)
        update_state!(restored)

        set!(T₀, 307)
        set!(T₀_restored, 307)
        for model in (continuous, restored)
            for _ in 1:2
                time_step!(model, 10)
            end
        end

        @test longwave_columns(restored.radiation) == longwave_columns(continuous.radiation)
        @test column(restored.radiation.downwelling_shortwave_flux) == column(continuous.radiation.downwelling_shortwave_flux)
        for (original_field, restored_field) in zip(Oceananigans.prognostic_fields(continuous), Oceananigans.prognostic_fields(restored))
            @test column(original_field) == column(restored_field)
        end
    end
end
