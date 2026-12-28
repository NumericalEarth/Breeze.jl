include(joinpath(@__DIR__, "setup.jl"))

using Breeze
using Breeze.Microphysics: DCMIP2016KesslerMicrophysics
using Oceananigans
using Oceananigans: UpdateStateCallsite, TendencyCallsite, TimeStepCallsite
using Oceananigans.BoundaryConditions: FieldBoundaryConditions, NormalFlowBoundaryCondition
using Oceananigans.Models: update_model_field_time_series!
using Oceananigans.OutputReaders: extract_field_time_series, InMemory
using Oceananigans.TimeSteppers: Clock, update_state!
using Enzyme: Enzyme
using Test

@testset "AtmosphereModel callbacks [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(4, 4, 4),
                           x=(0, 1), y=(0, 1), z=(0, 1),
                           topology=(Bounded, Bounded, Bounded))

    @testset "UpdateStateCallsite and TendencyCallsite fire" begin
        model = AtmosphereModel(grid)
        fired_update = Ref(0)
        fired_tend   = Ref(0)
        fired_step   = Ref(0)
        update_cb(m)  = (fired_update[] += 1; nothing)
        tend_cb(m)    = (fired_tend[]   += 1; nothing)
        step_cb(sim)  = (fired_step[]   += 1; nothing)

        sim = Simulation(model; Δt=FT(0.01), stop_iteration=2, verbose=false)
        add_callback!(sim, update_cb, IterationInterval(1); callsite = UpdateStateCallsite())
        add_callback!(sim, tend_cb,   IterationInterval(1); callsite = TendencyCallsite())
        add_callback!(sim, step_cb,   IterationInterval(1); callsite = TimeStepCallsite())
        run!(sim)

        @test fired_update[] > 0
        @test fired_tend[]   > 0
        @test fired_step[]   > 0
        # UpdateStateCallsite and TendencyCallsite fire from the same per-stage
        # update_state!/compute_tendencies! call, so their counts must match.
        @test fired_update[] == fired_tend[]
    end

    @testset "`update_state!` returns the tracer densities it was given" begin
        acoustic_grid = RectilinearGrid(default_arch; size=(4, 4, 4),
                                        x=(0, 1000), y=(0, 1000), z=(0, 1000),
                                        topology=(Periodic, Periodic, Bounded))
        dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature=300)
        model = AtmosphereModel(acoustic_grid; dynamics, timestepper=:AcousticRungeKutta3, tracers=:ρc)
        set!(model; ρ=model.dynamics.reference_state.density, θ=300)
        set!(model.tracers.ρc, (x, y, z) -> 1 + sin(x + 2y + 3z) / 3)

        # Bit for bit: (ρc / ρ) ρ differs from ρc by round-off in some cells, and that creeps over steps
        ρc = Array(interior(model.tracers.ρc))
        update_state!(model)
        @test Array(interior(model.tracers.ρc)) == ρc

        # A callback sees the specific tracer, and what it changes there is kept
        double_tracer!(m) = (parent(m.tracers.ρc) .*= 2; nothing)
        update_state!(model, [Callback(double_tracer!, IterationInterval(1); callsite=UpdateStateCallsite())])
        @test Array(interior(model.tracers.ρc)) ≈ 2 .* ρc
    end

    @testset "TendencyCallsite modifies the tendencies AcousticRungeKutta3 applies" begin
        # A horizontally uniform rest state, so a uniform tendency is the only source:
        # after one step, ρu and ρc each equal c Δt. A stage that rebuilt the momentum tendency
        # after the callback would leave ρu at zero; firing it twice per stage would double ρc.
        acoustic_grid = RectilinearGrid(default_arch; size=(4, 4, 4),
                                        x=(0, 1000), y=(0, 1000), z=(0, 1000),
                                        topology=(Periodic, Periodic, Bounded))
        dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature=300)
        model = AtmosphereModel(acoustic_grid; dynamics, timestepper=:AcousticRungeKutta3, tracers=:ρc)
        set!(model; ρ=model.dynamics.reference_state.density, θ=300)

        c = FT(1e-3)
        Δt = FT(1)
        function add_tendency!(m)
            interior(m.timestepper.Gⁿ.ρu) .+= c
            interior(m.timestepper.Gⁿ.ρc) .+= c
            return nothing
        end

        callbacks = [Callback(add_tendency!, IterationInterval(1); callsite=TendencyCallsite())]
        time_step!(model, Δt; callbacks)

        ρu = model.momentum.ρu
        ρc = model.tracers.ρc
        @test isapprox(maximum(ρu), c * Δt)
        @test isapprox(minimum(ρu), c * Δt)
        @test isapprox(maximum(ρc), c * Δt)
        @test isapprox(minimum(ρc), c * Δt)
    end

    @testset "A TendencyCallsite callback keeps the tendency pass before DCMIP2016 Kessler" begin
        # Kessler rebuilds the tendencies after its update, through an `update_state!` that does
        # not forward the time stepper's callbacks, so the pass before it can be skipped only when
        # no callback needs it. Without the guard this callback would fire once less per step.
        acoustic_grid = RectilinearGrid(default_arch; size=(4, 4, 4),
                                        x=(0, 1000), y=(0, 1000), z=(0, 1000),
                                        topology=(Periodic, Periodic, Bounded))
        dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature=300)
        microphysics = DCMIP2016KesslerMicrophysics(FT)
        thermodynamic_constants = ThermodynamicConstants(FT; saturation_vapor_pressure=Breeze.Thermodynamics.TetensFormula(FT))
        model = AtmosphereModel(acoustic_grid; dynamics, microphysics, thermodynamic_constants, timestepper=:AcousticRungeKutta3)
        set!(model; ρ=model.dynamics.reference_state.density, θ=300)

        tendency_calls = Ref(0)
        count_tendency_call!(m) = (tendency_calls[] += 1; nothing)
        callbacks = [Callback(count_tendency_call!, IterationInterval(1); callsite=TendencyCallsite())]

        time_step!(model, FT(1); callbacks) # first step: one extra pass from `maybe_prepare_first_time_step!`
        @test tendency_calls[] == 4

        tendency_calls[] = 0
        time_step!(model, FT(1); callbacks) # one pass after each of the three stages
        @test tendency_calls[] == 3

        skip = Breeze.TimeSteppers.skip_pre_microphysics_tendencies
        update_state_callback = Callback(count_tendency_call!, IterationInterval(1); callsite=UpdateStateCallsite())
        @test skip(microphysics, 1, [])
        @test skip(microphysics, 1, [update_state_callback])
        @test !skip(microphysics, 1, callbacks)
        @test !skip(microphysics, 0, [])  # Kessler returns early and does not rebuild the tendencies
        @test !skip(microphysics, NaN, [])
        @test !skip(microphysics, Inf, [])
        @test !skip(nothing, 1, [])       # other schemes keep the pass
    end
end

@testset "AtmosphereModel FieldTimeSeries discovery [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(4, 4, 4),
                           x=(0, 1), y=(0, 1), z=(0, 1),
                           topology=(Bounded, Bounded, Bounded))

    @testset "update_model_field_time_series! dispatches to AtmosphereModels method" begin
        model = AtmosphereModel(grid)
        m = which(update_model_field_time_series!, (typeof(model), Clock))
        @test m.module === Breeze.AtmosphereModels
        # A model with no embedded FTS still executes without error.
        update_model_field_time_series!(model, model.clock)
    end

    @testset "Embedded FTS is reachable via the model walk" begin
        # `(fields(model), model.forcing)` — the tuple the extension walks — must carry
        # an embedded `FieldTimeSeries` through `extract_field_time_series`.
        times = collect(FT(0):FT(1):FT(3))
        fts = FieldTimeSeries{Nothing, Center, Center}(grid, times)
        model = AtmosphereModel(grid)
        walked = extract_field_time_series((fields(model), model.forcing, fts))
        @test any(x -> x === fts, walked)
    end

    @testset "Chunked FTS Open BC advances through update_state!" begin
        # End-to-end: a partly-in-memory (chunked) FieldTimeSeries Open BC on momentum.
        # As the model steps past the in-memory window, `update_state!` must call
        # `update_model_field_time_series!` (the #719 extension) to slide the backend
        # window forward. Without the extension the call hits the no-op `::AbstractModel`
        # fallback and `backend.start` never moves.
        # Boundary *values* are not asserted: a memory-only chunked FTS has no parent
        # file to reload slices from, so data outside the initial window is unreliable —
        # the time-pointer advance is the #719 signal here.
        cgrid = RectilinearGrid(default_arch; size=(8, 8, 4),
                                x=(0, 1000), y=(0, 1000), z=(0, 200),
                                topology=(Bounded, Bounded, Bounded))
        dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization();
                                        reference_potential_temperature=FT(300),
                                        base_pressure=FT(1e5))

        times = [FT(0), FT(10), FT(20), FT(30)]
        fts = FieldTimeSeries{Nothing, Center, Center}(cgrid, times; backend=InMemory(2))
        for n in eachindex(times)
            set!(fts[n], (y, z) -> FT(n) / FT(10))   # small momenta, ~0.1–0.4
        end

        ρu_bcs = FieldBoundaryConditions(west = NormalFlowBoundaryCondition(fts))
        model = AtmosphereModel(cgrid; dynamics, boundary_conditions=(; ρu=ρu_bcs))
        set!(model; θ=FT(300), ρ=FT(1.17))

        start_before = fts.backend.start
        # Step past the first in-memory window (t > 10 needs a later chunk).
        time_step!(model, FT(12))
        @test model.clock.iteration == 1
        @test fts.backend.start > start_before          # update_model_field_time_series! fired
        @test !any(isnan, parent(model.momentum.ρu))
    end
end

@testset "Restored tracer density [$FT]" for FT in test_float_types()
    restored = Breeze.AtmosphereModels.restored_tracer_density
    mass_fraction = Breeze.AtmosphereModels.tracer_mass_fraction

    # An unchanged tracer gets ρc back bit for bit, also a negative zero
    ρc = [rand(FT, 10000) .* FT(1e-2); -zero(FT); zero(FT)]
    ρ = rand(FT, length(ρc)) .+ FT(0.1)
    @test all(restored.(mass_fraction.(ρc, ρ), ρc, ρ) .=== ρc)

    # Its derivatives are those of c ρ, so what a callback contributes to c is not lost
    ρc₀, ρ₀ = FT(0.7), FT(1.2)
    c₀ = ρc₀ / ρ₀
    ∂c, ∂ρc, ∂ρ = Enzyme.autodiff(Enzyme.Reverse, restored, Enzyme.Active, Enzyme.Active(c₀), Enzyme.Active(ρc₀), Enzyme.Active(ρ₀))[1]
    @test ∂c ≈ ρ₀
    @test ∂ρc ≈ 0 atol=10eps(FT)
    @test ∂ρ ≈ c₀

    # Through the conversion both ways without a callback, the derivative in ρc is one
    there_and_back(ρc, ρ) = restored(mass_fraction(ρc, ρ), ρc, ρ)
    ∂ρc, ∂ρ = Enzyme.autodiff(Enzyme.Reverse, there_and_back, Enzyme.Active, Enzyme.Active(ρc₀), Enzyme.Active(ρ₀))[1]
    @test ∂ρc ≈ 1
    @test ∂ρ ≈ 0 atol=10eps(FT)
end
