include(joinpath(@__DIR__, "setup.jl"))

using Breeze.AtmosphereModels: radiation_interval
using Dates: DateTime, Millisecond, Second
using Oceananigans: Oceananigans, Clock, IterationInterval, TimeInterval, prognostic_state
using Oceananigans.Utils: SpecifiedTimes, time_difference_in_seconds
using Test

advance_window_time(time::Number, seconds) = time + seconds
advance_window_time(time::DateTime, seconds) = time + Millisecond(round(Int, 1000seconds))

# The end of the next solving step, found by evaluating the schedule at future end-of-step clocks
# (stage 1, iteration advanced), where scheduled solves run
function next_radiation_step_end(schedule, clock, Δt)
    future_schedule = deepcopy(schedule)
    future_clock = deepcopy(clock)
    future = (; clock=future_clock)
    for step in 1:20
        future_clock.iteration = clock.iteration + step
        future_clock.stage = 1
        future_clock.time = advance_window_time(clock.time, step * Δt)
        future_schedule(future) && return future_clock.time
    end
    error("No radiation solve found within the test window")
end

# Scheduled solves run at the end of a step (stage 1), so the window starts at the clock of the solve
@testset "Radiation windows [$FT]" for FT in all_float_types()
    Oceananigans.defaults.FloatType = FT
    Δt = FT(600)

    @testset "Next solving step from $step_start" for step_start in (FT(0), DateTime(2024, 6, 21, 8))
        clock = Clock(time=step_start, last_Δt=Δt, iteration=6, stage=1)

        # The window must end at the end of the step after which the schedule actuates
        function test_window(schedule)
            duration = radiation_interval(schedule, clock)
            next_end = next_radiation_step_end(schedule, clock, Δt)
            @test duration ≈ time_difference_in_seconds(next_end, clock.time) rtol=8eps(FT)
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
        clock = Clock(time=FT(0), last_Δt=Δt, iteration=6, stage=1)
        schedule = TimeInterval(FT(3600))
        Oceananigans.initialize!(schedule, (; clock))
        @test radiation_interval(schedule, clock) == radiation_interval(IterationInterval(6), clock) == FT(3600)
    end

    @testset "Initialization and unknown timing" begin
        for iteration in (0, 6)
            clock = Clock(time=FT(0), last_Δt=Δt, iteration=iteration)
            schedule = TimeInterval(FT(100))
            next_end = next_radiation_step_end(schedule, clock, Δt)
            @test radiation_interval(schedule, clock) == next_end
        end

        # Without a time step (before the first step) the window ends at the next actuation time
        clock = Clock(time=FT(0))
        @test radiation_interval(TimeInterval(FT(3600)), clock) == FT(3600)
        @test radiation_interval(TimeInterval(FT(1000)), Clock(time=FT(0), last_Δt=FT(600))) == FT(1200)
        @test iszero(radiation_interval(IterationInterval(4), clock))
        @test iszero(radiation_interval(TimeInterval(FT(Inf)), clock))
        @test iszero(radiation_interval(SpecifiedTimes(FT[]), clock))
    end
end
