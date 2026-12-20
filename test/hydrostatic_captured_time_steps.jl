include(joinpath(@__DIR__, "setup.jl"))

using Breeze
using Oceananigans
using Test

include("hydrostatic_moist_utils.jl")

using Oceananigans: Callback, TracerTendencyCallsite
using Oceananigans.MultiRegion: YinYangGrid
using Oceananigans.TimeSteppers: time_step!
using Oceananigans.Utils: getregion
using Breeze.AtmosphereModels: OwnedIntegrals, compute_owned_integrals!, reduce_owned_columns!, clock_dependent_inputs, reads_clock
using Breeze.HydrostaticEquations: VerletSubsteps, HydrostaticConservationFixer, stage_substeps, stage_substep_counts!,
                                   substep_refresh_interval!, maximum_gravity_wave_speed
using Breeze.PressureLevelDiscretization: PressureLevelVerticalDiscretization
using Breeze.TimeSteppers: TimeSteppers, capture_time_step!, capture_obstacles, captured_time_step_summary,
                           reset_captured_time_steps!, tick_time_step_clock!, prepare_time_step!, time_step_stages!,
                           complete_time_step!

#####
##### The parts of a GravityWaveMultirateInfinitesimalStep time step that `capture_time_step!` relies on, on the
##### CPU: the substep counts kept between readings of the wave speed, the reduction of the owned integrals
##### without allocation, the clock ticked without the work of the stages, and the turns of
##### `capture_time_step!` with a backend that records nothing (the recording of a GPU is tested on a GPU).
#####

function captured_steps_coefficients(Nz; top_pressure = 2.5e4, p₀ = 1e5)
    η = range(1, top_pressure / p₀, length = Nz + 1)
    B = [max(0, (e - 0.4) / 0.6) for e in η]
    A = [e * p₀ - b * p₀ for (e, b) in zip(η, B)]
    A[1] = 0; B[1] = 1; B[end] = 0; A[end] = top_pressure
    return A, B
end

function captured_steps_model()
    Nz = 6
    A, B = captured_steps_coefficients(Nz)
    grid = YinYangGrid(CPU(), Float64; size = (48, 16, Nz), halo = (4, 4, 3), z = PressureLevelVerticalDiscretization(A, B))
    microphysics = Breeze.Microphysics.InstantaneousPrecipitation(Float64; equilibrium = MixedPhaseEquilibrium(Float64))
    model = AtmosphereModel(grid; dynamics = HydrostaticDynamics(), microphysics, formulation = moist_formulation(),
                            momentum_advection = WENO(order = 5),
                            scalar_advection = (ρθ = WENO(order = 5), ρqᵛ = WENO(order = 5, bounds = (0, 1))),
                            timestepper = :GravityWaveMultirateInfinitesimalStep,
                            timestepper_kwargs = (; tableau = :ConvexLinearMIS3, inner_solver = VerletSubsteps(),
                                                    moist_gravity_wave_operator = true))
    set!(model; pˢ = (λ, φ) -> 1e5 + 500 * cosd(φ) * sind(λ), θ = (λ, φ, z) -> 290 + 4e-3 * z,
                u = (λ, φ, z) -> 20 * cosd(φ), v = (λ, φ, z) -> 5 * sind(2λ) * cosd(φ))
    set!(model; qᵗ = (λ, φ, z) -> 1e-4)
    return model
end

fixer_callbacks(model) = [Callback(HydrostaticConservationFixer(model); callsite = TracerTendencyCallsite())]

prognostic_arrays(model) = [Array(interior(getregion(field, r))) for field in values(Oceananigans.prognostic_fields(model)) for r in 1:2]

clock_tuple(clock) = (clock.time, clock.last_Δt, clock.last_stage_Δt, clock.iteration, clock.stage)

@testset "Substep counts kept between readings of the wave speed" begin
    model = captured_steps_model()
    timestepper = model.timestepper
    substepper = timestepper.substepper
    schedule = substepper.schedule
    d = timestepper.tableau.d
    Δt = 600

    time_step!(model, Δt)
    wave_speed = maximum_gravity_wave_speed(model)
    @test schedule.refresh_interval == 1
    @test length(schedule.counts) == length(d)
    @test all(schedule.counts .≥ 1)

    # A reading at every call with the default interval, and the counts of `stage_substeps`
    counts = stage_substep_counts!(substepper, model, d, Δt)
    @test schedule.wave_speed == wave_speed
    @test counts == Tuple(first(stage_substeps(substepper, dᵢ * Δt, dᵢ, wave_speed)) for dᵢ in d)

    # With an interval of 3 the next call reads, and the two after it do not
    substep_refresh_interval!(model, 3)
    @test isempty(schedule.counts)
    stage_substep_counts!(substepper, model, d, Δt)
    schedule.wave_speed = -1
    @test stage_substep_counts!(substepper, model, d, Δt) == counts
    @test stage_substep_counts!(substepper, model, d, Δt) == counts
    @test schedule.wave_speed == -1
    stage_substep_counts!(substepper, model, d, Δt)
    @test schedule.wave_speed == wave_speed

    # Another time step is read for at once
    schedule.wave_speed = -1
    stage_substep_counts!(substepper, model, d, Δt / 2)
    @test schedule.wave_speed == wave_speed
    @test schedule.time_step == Δt / 2

    @test_throws ArgumentError substep_refresh_interval!(model, 0)
end

@testset "Owned integrals summed without allocation" begin
    model = captured_steps_model()
    grid = model.grid
    integrals = OwnedIntegrals(grid, (model.dynamics.density, model.moisture_density))
    compute_owned_integrals!(integrals, grid)
    reference = reshape(sum(integrals.columns; dims = (1, 2, 4, 5)), size(integrals.sums))
    @test size(integrals.sums) == size(reference)
    @test all(isapprox.(integrals.sums, reference; rtol = 1e-13))
    @test all(integrals.sums .> 0)

    # The same sums when the scratch holds anything
    integrals.rows .= NaN
    integrals.sums .= NaN
    reduce_owned_columns!(integrals, grid)
    @test all(isapprox.(integrals.sums, reference; rtol = 1e-13))
end

@testset "A time step in its three parts, and its clock without the stages" begin
    model = captured_steps_model()
    twin = captured_steps_model()
    Δt = 600

    for _ in 1:2
        clock = deepcopy(model.clock)
        time_step!(model, Δt)

        # The clock of the time step, ticked without its work (not for a first step, which prepares the clock)
        if clock.iteration > 0
            tick_time_step_clock!(clock, model.timestepper.tableau, Δt)
            @test clock_tuple(clock) == clock_tuple(model.clock)
        end

        substep_counts = prepare_time_step!(twin, Δt)
        time_step_stages!(twin, Δt, substep_counts)
        complete_time_step!(twin)
    end

    @test clock_tuple(twin.clock) == clock_tuple(model.clock)
    @test prognostic_arrays(twin) == prognostic_arrays(model)
end

@testset "Inputs that read the clock" begin
    model = captured_steps_model()
    @test isempty(clock_dependent_inputs(model))
    @test !reads_clock(nothing)
    @test !reads_clock(Returns(0))
    @test reads_clock((x, y, z, t) -> t)
end

@testset "capture_time_step! without a backend steps eagerly" begin
    model = captured_steps_model()
    twin = captured_steps_model()
    Δt = 600
    io = IOBuffer()

    obstacles = capture_obstacles(model, fixer_callbacks(model))
    @test length(obstacles) == 1
    @test occursin("no backend", only(obstacles))

    callbacks = fixer_callbacks(model)
    twin_callbacks = fixer_callbacks(twin)

    for _ in 1:4
        @test capture_time_step!(model, Δt; callbacks, io) === :eager
        time_step!(twin, Δt; callbacks = twin_callbacks)
    end

    @test occursin("GRAPH_CAPTURE_REFUSED", String(take!(io)))
    @test clock_tuple(twin.clock) == clock_tuple(model.clock)
    @test prognostic_arrays(twin) == prognostic_arrays(model)

    summary = captured_time_step_summary(model)
    @test summary.eager_steps == 4
    @test summary.replays == 0
end

#####
##### The turns of `capture_time_step!`, with a backend for the CPU whose recording runs the work at
##### once and whose launch does nothing: the time step that is recorded is then a true time step, and
##### a repetition changes the host state alone, which is what is tested here (the clock of the
##### repeated time steps against that of eager ones). Defined last and deleted after the testset: it makes
##### every CPU model recordable, and other test files may share this process.
#####

struct WorkDoneWhenRecorded end

TimeSteppers.supports_device_graphs(::CPU) = true
TimeSteppers.capture_device_work(f, ::CPU) = (f(); WorkDoneWhenRecorded())
TimeSteppers.launch_device_work!(::WorkDoneWhenRecorded) = nothing

try
@testset "The turns of capture_time_step!" begin
    model = captured_steps_model()
    twin = captured_steps_model()
    Δt = 600
    io = IOBuffer()

    callbacks = fixer_callbacks(model)
    twin_callbacks = fixer_callbacks(twin)
    @test isempty(capture_obstacles(model, callbacks))

    turns = Symbol[]
    for n in 1:4
        push!(turns, capture_time_step!(model, Δt; callbacks, io))
        time_step!(twin, Δt; callbacks = twin_callbacks)
    end

    # Two eager time steps, an eager turn that counts allocations, and the recording, whose work this backend
    # runs at once: the four time steps are those of the twin
    @test turns == [:eager, :eager, :probe, :captured]
    @test clock_tuple(twin.clock) == clock_tuple(model.clock)
    @test prognostic_arrays(twin) == prognostic_arrays(model)

    # A repetition ticks the clock as a time step does (the state is not advanced by this backend)
    for n in 1:2
        @test capture_time_step!(model, Δt; callbacks, io) === :replay
        time_step!(twin, Δt; callbacks = twin_callbacks)
        @test clock_tuple(twin.clock) == clock_tuple(model.clock)
    end

    # A time step with other forcings than those of the recording is refused, before anything is done
    forcing = model.forcing
    model.forcing = map(f -> f isa Returns ? Returns(f.value + 1) : f, forcing)
    @test_throws ArgumentError capture_time_step!(model, Δt; callbacks, io)
    model.forcing = forcing
    @test clock_tuple(twin.clock) == clock_tuple(model.clock)

    # Another time step is another recording: probed, then recorded
    @test capture_time_step!(model, Δt / 2; callbacks, io) === :probe

    summary = captured_time_step_summary(model)
    @test summary.time_steps == 1
    @test summary.captures == 1
    @test summary.replays == 2
    @test isempty(summary.failures)
    @test occursin("GRAPH_CAPTURE time step", String(take!(io)))

    # The substep loops alone
    reset_captured_time_steps!(model)
    @test captured_time_step_summary(model).time_steps == 0
    turns = [capture_time_step!(model, Δt; callbacks, io, scope = :substeps) for _ in 1:5]
    @test turns == [:eager, :eager, :substep_loops, :substep_loops, :substep_loops]
    @test captured_time_step_summary(model).substep_loops ≥ 1

    # A callback that is not known is refused, and accepted when asked
    other = [Callback(model -> nothing)]
    @test any(occursin("callback", obstacle) for obstacle in capture_obstacles(model, other))
    @test isempty(capture_obstacles(model, other; allow_callbacks = true))

    # A callback given after calls without callbacks is checked, and refused
    fresh = captured_steps_model()
    @test [capture_time_step!(fresh, Δt; io) for _ in 1:3] == [:eager, :eager, :probe]
    @test isempty(captured_time_step_summary(fresh).obstacles)
    take!(io)
    @test capture_time_step!(fresh, Δt; callbacks = other, io) === :eager
    @test any(occursin("callback", obstacle) for obstacle in captured_time_step_summary(fresh).obstacles)
    @test occursin("GRAPH_CAPTURE_REFUSED", String(take!(io)))
    @test capture_time_step!(fresh, Δt; callbacks = other, allow_callbacks = true, io) === :probe
end
finally
    Base.delete_method(which(TimeSteppers.supports_device_graphs, Tuple{CPU}))
    Base.delete_method(which(TimeSteppers.capture_device_work, Tuple{Any, CPU}))
end
