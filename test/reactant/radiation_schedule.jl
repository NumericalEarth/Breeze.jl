include(joinpath(dirname(@__DIR__), "setup.jl"))

#####
##### Reactant: scheduled radiation inside traced time stepping, and Kessler microphysics
#####
#
# The scheduled radiation solve (`update_radiation!`) is a traced conditional under Reactant, which needs a
# stateless `IterationInterval`; `validate_schedule` rejects other schedules when the model is
# built. A stub radiation model, whose update depends on the temperature and counts itself, checks
# that a traced window updates radiation as often and with the same result as an eager one, with
# Kessler cloud and rain (sedimentation substeps), whether the window starts from
# `prepare_first_time_step!` or from `first_time_step!`: both compute the initial fluxes.

using Breeze
using Breeze.AtmosphereModels: validate_schedule, update_radiation!,
                               radiation_cache_validity, radiation_cache_is_valid, set_radiation_cache_validity!
using Breeze.TimeSteppers: prepare_first_time_step!
using Breeze.Microphysics: DCMIP2016KesslerMicrophysics
using Breeze.Thermodynamics: TetensFormula
using Oceananigans
using Oceananigans.Architectures: ReactantState, architecture, on_architecture
using Oceananigans.TimeSteppers: first_time_step!
using Oceananigans: TendencyCallsite
using Oceananigans.Utils: launch!
using Oceananigans.Utils.KernelAbstractions: @kernel, @index
using Reactant
using Reactant: @trace
using Test
using CUDA

Reactant.set_default_backend(default_arch isa GPU ? "gpu" : "cpu")

# The tolerances below are those of double precision, and an earlier test in the same worker may have
# left another default.
Oceananigans.defaults.FloatType = Float64

# Keep the traced loop over the three RK3 stages a loop: by default Enzyme-JAX unrolls it, which is
# slower to compile.
const compile_options = Reactant.CompileOptions(; unroll_threshold=2)

struct CountingRadiation{S, F, C, V}
    schedule :: S
    flux_divergence :: F
    updates :: C
    cache_valid :: V
end

Breeze.AtmosphereModels.radiation_cache_is_valid(radiation::CountingRadiation) = radiation_cache_is_valid(radiation.cache_valid)

function Breeze.AtmosphereModels._update_radiation!(radiation::CountingRadiation, model)
    launch!(architecture(model.grid), model.grid, :xyz, _temperature_heating!,
            radiation.flux_divergence, model.temperature)
    radiation.updates .+= 1
    set_radiation_cache_validity!(radiation.cache_valid, true)
    return nothing
end

@kernel function _temperature_heating!(F, T)
    i, j, k = @index(Global, NTuple)
    @inbounds F[i, j, k] = 1e-2 * (T[i, j, k] - 285)
end

function scheduled_radiation_column(arch, schedule)
    grid = RectilinearGrid(arch; size=16, z=(0, 2400), topology=(Flat, Flat, Bounded))
    constants = ThermodynamicConstants(saturation_vapor_pressure=TetensFormula())
    reference_state = ReferenceState(grid, constants; base_pressure=101500, potential_temperature=299)
    radiation = CountingRadiation(schedule, CenterField(grid), on_architecture(arch, zeros(1)), radiation_cache_validity(grid))
    model = AtmosphereModel(grid; dynamics=AnelasticDynamics(reference_state), thermodynamic_constants=constants,
                            microphysics=DCMIP2016KesslerMicrophysics(maximum_sedimentation_substeps=4),
                            advection=nothing, radiation)
    set!(model; θ = z -> 299 + 3e-3 * z, qᵛ = z -> 0.016 * exp(-z / 2000),
                qᶜˡ = z -> 6e-4 * exp(-((z - 1200) / 200)^2), qʳ = z -> 2e-3 * exp(-((z - 900) / 300)^2))
    return model
end

# Reactant skips the eager first-step preparation, so a traced window prepares the first step
# (with the initial fluxes) before its loop
function prepared_window!(model, Δt, steps)
    prepare_first_time_step!(model, Δt)
    @trace mincut=true checkpointing=false track_numbers=false for _ in 1:steps
        time_step!(model, Δt)
    end
    return nothing
end

function first_step_window!(model, Δt, steps)
    first_time_step!(model, Δt)
    @trace mincut=true checkpointing=false track_numbers=false for _ in 2:steps
        time_step!(model, Δt)
    end
    return nothing
end

radiation_updates(model) = Int(Array(model.radiation.updates)[1])
column_state(model) = map(f -> Array(interior(f)), (model.temperature, model.microphysical_fields.qʳ,
                                                    model.radiation.flux_divergence))

@testset "Radiation schedules under Reactant" begin
    @testset "validate_schedule" begin
        @test validate_schedule(TimeInterval(600), CPU()) isa TimeInterval
        @test validate_schedule(IterationInterval(80), ReactantState()) isa IterationInterval
        @test_throws ArgumentError validate_schedule(TimeInterval(600), ReactantState())
        # Model construction fails before anything is traced
        @test_throws ArgumentError scheduled_radiation_column(ReactantState(), TimeInterval(600))
    end

    # Every case compiles two traced windows.  The one case has scheduled updates (at iterations 4
    # and 8) besides the initialization, and a time step long enough for several sedimentation
    # substeps.
    @testset "Traced window matches eager (Δt = $Δt)" for (Δt, steps) in ((30.0, 9),)
        schedule = IterationInterval(4)
        eager = scheduled_radiation_column(CPU(), schedule)
        before = radiation_updates(eager)
        for _ in 1:steps
            time_step!(eager, Δt)
        end
        eager_updates = radiation_updates(eager) - before
        @test eager_updates == 1 + count(n -> n % 4 == 0, 1:steps) # initialization, then once per step reaching a scheduled iteration

        # The fluxes come from the post-Kessler state the step after the last scheduled one starts from
        if steps % 4 == 0
            T = Array(interior(eager.temperature))
            @test Array(interior(eager.radiation.flux_divergence)) ≈ 1e-2 .* (T .- 285)
        end

        for window! in (prepared_window!, first_step_window!)
            model = scheduled_radiation_column(ReactantState(), schedule)
            before = radiation_updates(model)
            Reactant.@jit compile_options=compile_options window!(model, Δt, steps)
            @test radiation_updates(model) - before == eager_updates
            for (traced, expected) in zip(column_state(model), column_state(eager))
                @test traced ≈ expected rtol=1e-9
            end
        end
    end

    @testset "Missing cache is refreshed at an unscheduled iteration" begin
        # IterationInterval(7) does not fire at iteration 10, so only an invalid cache solves
        model = scheduled_radiation_column(ReactantState(), IterationInterval(7))
        model.clock.iteration = 10
        model.clock.stage = 1
        before = radiation_updates(model)
        update! = Reactant.@compile compile_options=compile_options update_radiation!(model.radiation, model)

        set_radiation_cache_validity!(model.radiation.cache_valid, false)
        update!(model.radiation, model)
        @test radiation_updates(model) == before + 1
        @test radiation_cache_is_valid(model.radiation)

        update!(model.radiation, model)
        @test radiation_updates(model) == before + 1

        # The same compiled update must see later invalidations as well.
        set_radiation_cache_validity!(model.radiation.cache_valid, false)
        update!(model.radiation, model)
        @test radiation_updates(model) == before + 2
    end

    @testset "Tendency callbacks run once per stage" begin
        # A device counter, so that a traced callback counts the calls the compiled step runs
        function callback_steps!(model, callbacks, Δt, steps)
            @trace mincut=true checkpointing=false track_numbers=false for _ in 1:steps
                time_step!(model, Δt; callbacks)
            end
            return nothing
        end

        calls(counter) = Int(Array(counter)[1])
        Δt, steps = 2.0, 3
        for arch in (CPU(), ReactantState())
            model = scheduled_radiation_column(arch, IterationInterval(4))
            prepare_first_time_step!(model, Δt)
            counter = on_architecture(arch, zeros(1))
            callbacks = [Callback((model, counter) -> (counter .+= 1; nothing); parameters = counter,
                                  callsite = TendencyCallsite())]
            if arch isa CPU
                time_step!(model, Δt) # an eager first step prepares itself again, with the callbacks
                callback_steps!(model, callbacks, Δt, steps)
            else
                Reactant.@jit compile_options=compile_options callback_steps!(model, callbacks, Δt, steps)
            end
            @test calls(counter) == 3steps
        end
    end
end
