include(joinpath(@__DIR__, "setup.jl"))

using Breeze
using ClimaComms
using CloudMicrophysics
using Dates: DateTime
using Oceananigans
using RRTMGP
using Test

BreezeCloudMicrophysicsExt = Base.get_extension(Breeze, :BreezeCloudMicrophysicsExt)
using .BreezeCloudMicrophysicsExt: OneMomentCloudMicrophysics, TwoMomentCloudMicrophysics
using Breeze.Microphysics: DCMIP2016KesslerMicrophysics
using Breeze.Microphysics.PredictedParticleProperties: AllProcesses, SubgridCondensation
using Breeze.Thermodynamics: TetensFormula

const NSPIN = 6
const NRESTART = 4
const Δt = 0.4

# Explicit time stepping resolves the acoustic waves. On the 125 m cells of `test_grid` it is
# unstable at `Δt`, in Float64 as in Float32: vertical velocities reach 50 m/s within 10 steps,
# and the density or the potential temperature then turns negative.
const explicit_Δt = 0.1

function test_grid(FT)
    Oceananigans.defaults.FloatType = FT
    return RectilinearGrid(default_arch; size=(8, 8, 8), halo=(5, 5, 5),
                           x=(0, 1_000), y=(0, 1_000), z=(0, 1_000),
                           topology=(Periodic, Periodic, Bounded))
end

θᵢ(x, y, z) = 300 + 2 * sin(2π * x / 1_000) * cos(2π * y / 1_000) * exp(-z / 500)
uᵢ(x, y, z) = 0.5 * cos(2π * x / 1_000) * sin(2π * z / 1_000)

function anelastic_model(FT; microphysics=nothing, closure=nothing, optics=nothing, timestepper_kwargs=NamedTuple())
    grid = test_grid(FT)
    constants = ThermodynamicConstants()
    reference_state = ReferenceState(grid, constants, base_pressure=101325, potential_temperature=300)
    dynamics = AnelasticDynamics(reference_state)

    # Every 0.9 s is iterations 3, 5, 7 and 10, so the checkpoint at iteration 6 falls between two solves
    radiation = isnothing(optics) ? nothing :
        RadiativeTransferModel(grid, optics, constants;
                               surface_temperature = 300, surface_emissivity = 0.98, surface_albedo = 0.1,
                               solar_position = ApparentSolarPosition(coordinate = (0, 45),
                                                                      epoch = DateTime(2024, 6, 21, 16)),
                               schedule = TimeInterval(0.9))

    model = AtmosphereModel(grid; thermodynamic_constants=constants, dynamics, microphysics, closure, radiation,
                            timestepper_kwargs)
    set!(model; θ=θᵢ, qᵗ=0.015, u=uᵢ)
    return model
end

function compressible_model(FT; time_discretization=ExplicitTimeStepping(), microphysics=nothing, closure=nothing,
                            timestepper=nothing, timestepper_kwargs=NamedTuple(), model_kwargs...)
    grid = test_grid(FT)
    dynamics = CompressibleDynamics(time_discretization; reference_potential_temperature=300)
    model = AtmosphereModel(grid; dynamics, microphysics, closure, timestepper, timestepper_kwargs, model_kwargs...)
    set!(model; ρ=model.dynamics.reference_state.density, θ=θᵢ, qᵗ=0.015, u=uᵢ)
    return model
end

# A cloudy column whose first tendencies after the restart limit the microphysics by the time step
function column_model(FT; kw...)
    grid = RectilinearGrid(default_arch, FT; size=16, z=(0, 1_600), topology=(Flat, Flat, Bounded))
    reference_state = ReferenceState(grid, ThermodynamicConstants(FT), base_pressure=101325, potential_temperature=290)
    condensation = SubgridCondensation(Breeze.TurbulenceClosureStatistics(); processes=AllProcesses())
    microphysics = PredictedParticlePropertiesMicrophysics(FT; condensation)
    model = AtmosphereModel(grid; dynamics=AnelasticDynamics(reference_state), microphysics, kw...)
    set!(model; θ = z -> 290 + 6e-3 * max(z - 700, 0), qᵗ = z -> z < 700 ? 0.0105 : 0.004, u = 5)
    return model
end

snapshot(model) = Dict(string(name) => Array(interior(field))
                       for (name, field) in pairs(Oceananigans.prognostic_fields(model)))

function run_continuously(build, Δt)
    model = build()
    simulation = Simulation(model; Δt, stop_iteration=NSPIN + NRESTART, verbose=false)
    run!(simulation)
    return snapshot(model)
end

function run_with_restart(build, Δt, dir)
    model = build()
    simulation = Simulation(model; Δt, stop_iteration=NSPIN, verbose=false)
    simulation.output_writers[:checkpointer] = Checkpointer(model; schedule=IterationInterval(NSPIN), dir)
    run!(simulation)

    checkpoint = joinpath(dir, "checkpoint_iteration$(NSPIN).jld2")
    @test isfile(checkpoint)

    model = build()
    simulation = Simulation(model; Δt, stop_iteration=NSPIN + NRESTART, verbose=false)
    @test_logs (:info, r"Picking up simulation from checkpoint file") run!(simulation; pickup=checkpoint)
    return snapshot(model)
end

function test_bitwise_restart(build; Δt=Δt)
    continuous = run_continuously(build, Δt)
    restarted = mktempdir(dir -> run_with_restart(build, Δt, dir))

    # An unstable run can restart bitwise too. The flow is at most a few m/s here, and ρ is about 1 kg/m³.
    @test maximum(abs, continuous["ρw"]) < 10

    @test issetequal(keys(continuous), keys(restarted))
    for name in sort(collect(keys(continuous)))
        @testset let field = name
            @test maximum(abs, continuous[name] - restarted[name]) == 0
        end
    end
end

# Every case compiles its own model. Beyond the prognostic fields, which every case restores, only
# the closures, the radiation and the time steppers keep state of their own; the microphysics
# schemes and the roundings keep none, so each of them runs with one dynamics, and
# `InstantaneousPrecipitation` with neither: like the Kessler scheme, it reads only the restored
# clock's `last_Δt`.
@testset "Checkpoint restart [$FT]" for FT in test_float_types()
    @testset "Anelastic dynamics" begin
        @testset "no microphysics, no closure" begin
            test_bitwise_restart(() -> anelastic_model(FT))
        end

        @testset "equilibrium microphysics" begin
            test_bitwise_restart(() -> anelastic_model(FT; microphysics=SaturationAdjustment()))
        end

        @testset "non-equilibrium microphysics, five species" begin
            test_bitwise_restart(() -> anelastic_model(FT; microphysics=TwoMomentCloudMicrophysics()))
        end

        @testset "Smagorinsky closure" begin
            test_bitwise_restart(() -> anelastic_model(FT; closure=SmagorinskyLilly()))
        end

        @testset "prognostic TKE closure" begin
            test_bitwise_restart(() -> anelastic_model(FT; closure=TKEBasedTurbulenceClosure(; subgrid_distribution=nothing)))
        end

        @testset "gray radiation" begin
            test_bitwise_restart(() -> anelastic_model(FT; optics=GrayOptics()))
        end
    end

    @testset "Compressible dynamics" begin
        @testset "explicit, no microphysics, no closure" begin
            test_bitwise_restart(() -> compressible_model(FT); Δt=explicit_Δt)
        end

        @testset "split-explicit, no microphysics, no closure" begin
            test_bitwise_restart(() -> compressible_model(FT; time_discretization=SplitExplicitTimeDiscretization()))
        end

        @testset "split-explicit, multirate infinitesimal step, pre-loop scalar tendencies" begin
            test_bitwise_restart(() -> compressible_model(FT; time_discretization=SplitExplicitTimeDiscretization(),
                                                          timestepper=:MultirateInfinitesimalStep,
                                                          timestepper_kwargs=(; coefficients=:TVDMISB,
                                                                                post_loop_scalar_tendencies=false)))
        end

        @testset "split-explicit, multirate infinitesimal step, post-loop scalar tendencies" begin
            test_bitwise_restart(() -> compressible_model(FT; time_discretization=SplitExplicitTimeDiscretization(),
                                                          timestepper=:MultirateInfinitesimalStep,
                                                          timestepper_kwargs=(; coefficients=:TVDMISB,
                                                                                post_loop_scalar_tendencies=true)))
        end

        # The first stage after the restart gives its loop the moisture tendencies of the last
        # stage before it, which the time stepper keeps in fields of its own.
        @testset "split-explicit, Wicker-Skamarock, post-loop scalar tendencies" begin
            test_bitwise_restart(() -> compressible_model(FT; time_discretization=SplitExplicitTimeDiscretization(),
                                                          timestepper=:AcousticRungeKutta3,
                                                          timestepper_kwargs=(; post_loop_scalar_tendencies=true)))
        end

        # The storage of a multirate infinitesimal step follows its coefficients (two registers or
        # accumulators). None of it outlives a step but the moisture tendencies of the last
        # stage, which the sets with a diagonal `β` keep in fields of their own.
        @testset "split-explicit, multirate infinitesimal step [$coefficients]" for coefficients in (:LowStorageMIS52,)
            test_bitwise_restart(() -> compressible_model(FT; time_discretization=SplitExplicitTimeDiscretization(),
                                                          timestepper=:MultirateInfinitesimalStep,
                                                          timestepper_kwargs=(; coefficients)))
        end

        @testset "non-equilibrium microphysics, two species" begin
            test_bitwise_restart(() -> compressible_model(FT; microphysics=OneMomentCloudMicrophysics()); Δt=explicit_Δt)
        end

        # The scheme rebuilds the tendencies in its own update at the end of the step, and the
        # checkpointed transport density tendency has to be the one paired with them.
        @testset "split-explicit, Kessler microphysics" begin
            thermodynamic_constants = ThermodynamicConstants(FT; saturation_vapor_pressure=TetensFormula(FT))
            test_bitwise_restart(() -> compressible_model(FT; time_discretization=SplitExplicitTimeDiscretization(),
                                                          microphysics=DCMIP2016KesslerMicrophysics(FT),
                                                          thermodynamic_constants))
        end

        @testset "prognostic TKE closure" begin
            test_bitwise_restart(() -> compressible_model(FT; closure=TKEBasedTurbulenceClosure(; subgrid_distribution=nothing)); Δt=explicit_Δt)
        end

        # Stochastic rounding keeps no state: its random numbers are a hash of the seed and the
        # iteration, which the checkpoint restores.
        @testset "split-explicit, stochastic rounding" begin
            rounding = StochasticRounding(seed = 11)
            test_bitwise_restart(() -> compressible_model(FT; time_discretization=SplitExplicitTimeDiscretization(),
                                                          timestepper_kwargs = (; rounding)))
        end
    end

    @testset "SimplifiedHigherOrderClosure, $name" for (name, build, step) in (
            ("anelastic", closure -> anelastic_model(FT; closure, microphysics=SaturationAdjustment()), Δt),
            ("split-explicit", closure -> compressible_model(FT; closure, microphysics=SaturationAdjustment(),
                                                             time_discretization=SplitExplicitTimeDiscretization()), Δt),
            ("split-explicit, multirate infinitesimal step",
             closure -> compressible_model(FT; closure, microphysics=SaturationAdjustment(),
                                           time_discretization=SplitExplicitTimeDiscretization(),
                                           timestepper=:MultirateInfinitesimalStep), Δt),
            ("single-column multirate infinitesimal step",
             closure -> column_model(FT; closure, timestepper=:MultirateInfinitesimalStep), 10))
        test_bitwise_restart(() -> build(SimplifiedHigherOrderClosure(FT)); Δt=step)
    end

    @testset "single-column multirate infinitesimal step, checkpoint without the time step" begin
        timestepper = column_model(FT; timestepper=:MultirateInfinitesimalStep).timestepper
        outer_Δt = timestepper.stage[].outer_Δt
        Oceananigans.restore_prognostic_state!(timestepper, (; substepper=nothing))
        @test timestepper.stage[].outer_Δt == outer_Δt
    end
end
