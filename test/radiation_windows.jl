include(joinpath(@__DIR__, "setup.jl"))

using Breeze.AtmosphereModels: radiation_interval, radiation_window_lead
using Breeze.TimeSteppers: SSPRungeKutta3, AcousticRungeKutta3
using Dates: DateTime, Millisecond, Second
using Oceananigans: Oceananigans, Clock, IterationInterval, TimeInterval, prognostic_state
using Oceananigans.Utils: SpecifiedTimes, time_difference_in_seconds
using Test

advance_window_time(time::Number, seconds) = time + seconds
advance_window_time(time::DateTime, seconds) = time + Millisecond(round(Int, 1000seconds))

# The end of the next solving step, found by evaluating the schedule at future end-of-step clocks
# (stage 1, iteration advanced), where scheduled solves run
function next_radiation_step_end(schedule, clock, step_start, Δt)
    future_schedule = deepcopy(schedule)
    future_clock = deepcopy(clock)
    future = (; clock=future_clock)
    for step in 1:20
        future_clock.iteration = clock.iteration + step
        future_clock.stage = 1
        future_clock.time = advance_window_time(step_start, step * Δt)
        future_schedule(future) && return future_clock.time
    end
    error("No radiation solve found within the test window")
end

@testset "Radiation windows [$FT]" for FT in all_float_types()
    Oceananigans.defaults.FloatType = FT
    Δt = FT(600)
    # Only stage coefficients are needed; no fields or acoustic solver are used here.
    steppers = ((SSPRungeKutta3(FT(1), FT(1/4), FT(2/3), nothing, nothing, nothing, nothing), (FT(1), FT(1/2))),
                (AcousticRungeKutta3(FT(1/3), FT(1/2), FT(1), nothing, nothing, nothing, nothing, nothing, nothing), (FT(1/3), FT(1/2))))

    @testset "Next solving step: $(nameof(typeof(timestepper))), stage $stage, $step_start" for
            (timestepper, (first_stage, second_stage)) in steppers, stage in 1:3,
            step_start in (FT(0), DateTime(2024, 6, 21, 8))
        offset = (FT(0), first_stage, second_stage)[stage] * Δt
        stage_Δt = (1 - second_stage, first_stage, second_stage - first_stage)[stage] * Δt
        clock = Clock(time=advance_window_time(step_start, offset), last_Δt=Δt,
                      last_stage_Δt=stage_Δt, iteration=6, stage=stage)
        lead = radiation_window_lead(clock)
        window_start = advance_window_time(clock.time, -lead)

        # The window must end at the end of the step after which the schedule actuates
        function test_window(schedule)
            duration = radiation_interval(schedule, clock, lead, timestepper)
            next_end = next_radiation_step_end(schedule, clock, step_start, Δt)
            @test duration ≈ time_difference_in_seconds(next_end, window_start) rtol=8eps(FT)
        end

        # Exact step boundaries must not round up to an extra step
        for interval in (900, 3600, 3700, 3800, 4200)
            next_time = advance_window_time(step_start, interval)
            period = step_start isa DateTime ? Second(interval) : FT(interval)
            for schedule in (TimeInterval(period), SpecifiedTimes([next_time]))
                Oceananigans.initialize!(schedule, (; clock=Clock(time=step_start)))
                before = prognostic_state(schedule)
                test_window(schedule)
                @test prognostic_state(schedule) == before
            end
        end

        for schedule in (IterationInterval(3), IterationInterval(4), IterationInterval(6, offset=1))
            test_window(schedule)
        end
    end

    @testset "Equivalent hourly schedules use the same solar window" begin
        for (timestepper, (first_stage, _)) in steppers
            clock = Clock(time=FT(0), last_Δt=Δt, last_stage_Δt=(1 - first_stage) * Δt, iteration=6, stage=1)
            schedule = TimeInterval(FT(3600))
            Oceananigans.initialize!(schedule, (; clock))
            lead = radiation_window_lead(clock)
            @test radiation_interval(schedule, clock, lead, timestepper) ==
                  radiation_interval(IterationInterval(6), clock, lead, timestepper) == FT(3600)
            @test radiation_interval(schedule, clock, lead) == FT(3600)
        end
    end

    # A solve within a step (after a restart without the radiation cache) whose step has grown:
    # the window runs from the solve to the end of the fourth step, timed with the new step
    @testset "Step growth at the first RK stage" begin
        for (timestepper, (first_stage, _)) in steppers
            offset = first_stage * FT(10)
            clock = Clock(time=offset, iteration=4, stage=2, last_Δt=FT(5), last_stage_Δt=offset)
            lead = radiation_window_lead(clock)
            @test iszero(lead)
            @test radiation_interval(IterationInterval(4), clock, lead, timestepper) ≈ FT(40) - offset
        end
    end

    @testset "Initialization and unknown timing" begin
        for (timestepper, (first_stage, _)) in steppers, iteration in (0, 6)
            clock = Clock(time=FT(0), last_Δt=Δt, iteration=iteration)
            schedule = TimeInterval(FT(100))
            lead = radiation_window_lead(clock)
            next_end = next_radiation_step_end(schedule, clock, clock.time, Δt)
            @test radiation_interval(schedule, clock, lead, timestepper) == next_end
        end

        clock = Clock(time=FT(0))
        @test radiation_interval(TimeInterval(FT(3600)), clock, FT(0)) == FT(3600)
        @test iszero(radiation_interval(TimeInterval(FT(Inf)), clock, FT(0)))
        @test iszero(radiation_interval(SpecifiedTimes(FT[]), clock, FT(0)))

        for (timestepper, _) in steppers, stage in (2, 3)
            clock = Clock(time=FT(0), last_Δt=Δt, iteration=6, stage=stage)
            @test radiation_interval(TimeInterval(FT(3600)), clock, FT(0), timestepper) == FT(3600)
        end
    end
end
