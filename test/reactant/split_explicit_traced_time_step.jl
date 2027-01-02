include(joinpath(dirname(@__DIR__), "setup.jl"))

#####
##### Split-explicit time step with a traced Δt. When Δt is passed to a compiled `time_step!` as a
##### device number, the acoustic substepper must not convert it to a plain float: with a fixed
##### substep count Δt only sets the substep size, and with `substeps = nothing` the substep count
##### itself is computed from Δt and becomes a traced integer. Checks that both compile and match
##### the step with `substeps = nothing` compiled with Δt as a constant. (A fixed substep count with a
##### constant Δt is compiled in lat_lon_compilation.jl.)
##### A last test compares the compiled step, which traces the three stages as one loop, with the
##### unrolled step on the CPU.
#####

using Breeze
using Oceananigans
using Oceananigans.Architectures: CPU, ReactantState
using Oceananigans.TimeSteppers: time_step!
using Reactant
using Test
using CUDA

if get(ENV, "GITHUB_ACTIONS", "false") == "true"
    Reactant.MLIR.IR.DUMP_MLIR_ALWAYS[] = true
end

if default_arch isa GPU
    Reactant.set_default_backend("gpu")
else
    Reactant.set_default_backend("cpu")
end

# Keep the traced loop over the three RK3 stages a loop: by default Enzyme-JAX unrolls it, which is
# slower to compile.
const compile_options = Reactant.CompileOptions(; raise=true, unroll_threshold=2)

set_initial_state!(model) = set!(model; ρ=model.dynamics.reference_state.density, u=1, v=1,
                                 θ=(x, y, z) -> 300 + 0.1 * sin(2π * x / 1e3))

function split_explicit_model(substeps, arch=ReactantState())
    grid = RectilinearGrid(arch; size=(8, 8, 8), halo=(5, 5, 5), extent=(1e3, 1e3, 1e3),
                           topology=(Periodic, Periodic, Bounded))
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(; substeps);
                                    reference_potential_temperature=300)
    model = AtmosphereModel(grid; dynamics)
    if arch isa ReactantState
        Reactant.@jit set_initial_state!(model)
    else
        set_initial_state!(model)
    end
    return model
end

@testset "Split-explicit time step with a traced Δt" begin
    # With this Δt the acoustic CFL condition asks for 4, 6, and 12 substeps in the three stages, the
    # same as `substeps = 12`, so one reference step serves both substep settings.
    Δt = 2.1

    constant_model = split_explicit_model(nothing)
    Reactant.@jit compile_options=compile_options time_step!(constant_model, Δt)
    Ψᶜ = Oceananigans.fields(constant_model)

    @testset "substeps = $substeps" for substeps in (12, nothing)
        traced_model = split_explicit_model(substeps)
        Reactant.@jit compile_options=compile_options time_step!(traced_model, Reactant.ConcreteRNumber(Δt))

        @test Reactant.to_number(traced_model.clock.time) ≈ Δt

        Ψᵗ = Oceananigans.fields(traced_model)
        for name in keys(Ψᶜ)
            @test isapprox(Array(interior(Ψᶜ[name])), Array(interior(Ψᵗ[name])); rtol=1e-8)
        end
    end
end

# The stages take ⌈N/3⌉, ⌈N/2⌉ and N substeps: 4, 6, 12 for N = 12; 3, 4, 7 for N = 7; and
# 1, 1, 2 for N = 2, where the first two stages take the same number.
@testset "Traced acoustic RK3 stages match the CPU step [substeps = $substeps]" for substeps in (12, 7, 2)
    Δt = 0.5

    cpu_model = split_explicit_model(substeps, CPU())
    time_step!(cpu_model, Δt)

    reactant_model = split_explicit_model(substeps)
    Reactant.@jit compile_options=compile_options time_step!(reactant_model, Δt)

    Ψᶜ = Oceananigans.fields(cpu_model)
    Ψʳ = Oceananigans.fields(reactant_model)
    for name in keys(Ψᶜ)
        @test isapprox(Array(interior(Ψᶜ[name])), Array(interior(Ψʳ[name])); rtol=1e-7)
    end
end

set_moist_initial_state!(model) = set!(model; ρ=model.dynamics.reference_state.density, u=1, v=1,
                                       θ=(x, y, z) -> 300 + 0.1 * sin(2π * x / 1e3),
                                       qᵗ=(x, y, z) -> 0.008 + 0.001 * cos(2π * x / 1e3))

function multirate_model(substeps, arch=ReactantState(); coefficients=:ConvexLinearMIS6, closure=nothing)
    grid = RectilinearGrid(arch; size=(8, 8, 8), halo=(5, 5, 5), extent=(1e3, 1e3, 1e3),
                           topology=(Periodic, Periodic, Bounded))
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(; substeps);
                                    reference_potential_temperature=300)
    microphysics = SaturationAdjustment(; equilibrium=WarmPhaseEquilibrium())
    model = AtmosphereModel(grid; dynamics, microphysics, closure,
                            timestepper=:MultirateInfinitesimalStep,
                            timestepper_kwargs=(; coefficients))
    if arch isa ReactantState
        Reactant.@jit set_moist_initial_state!(model)
    else
        set_moist_initial_state!(model)
    end
    return model
end

@testset "Traced MultirateInfinitesimalStep stages stay rolled and match CPU" begin
    Δt = 0.5

    # The first five stages of `:ConvexLinearMIS6` compile as one traced outer loop containing the
    # inner acoustic loop, and the last stage after it with an acoustic loop of its own (three
    # `stablehlo.while` ops total); the step matches the unrolled CPU step.
    cpu_model = multirate_model(6, CPU())
    time_step!(cpu_model, Δt)

    reactant_model = multirate_model(6)
    ir = string(Reactant.@code_hlo compile_options=compile_options time_step!(reactant_model, Δt))
    @test length(collect(eachmatch(r"stablehlo\.while\b", ir))) == 3

    Reactant.@jit compile_options=compile_options time_step!(reactant_model, Δt)
    @test Reactant.to_number(reactant_model.clock.time) ≈ Δt
    @test Reactant.to_number(reactant_model.clock.iteration) == 1

    Ψᶜ = Oceananigans.fields(cpu_model)
    Ψʳ = Oceananigans.fields(reactant_model)
    for name in keys(Ψᶜ)
        @test isapprox(Array(interior(Ψᶜ[name])), Array(interior(Ψʳ[name])); rtol=1e-7, atol=1e-12)
    end

    # Nested `@trace` multi-step loop with traced `Δt` and `substeps = nothing`.
    function step_twice!(model, dt)
        Reactant.@trace mincut=true checkpointing=false track_numbers=false for _ in 1:2
            time_step!(model, dt)
        end
        return nothing
    end

    cpu_multi = multirate_model(nothing, CPU())
    time_step!(cpu_multi, Δt)
    time_step!(cpu_multi, Δt)

    reactant_multi = multirate_model(nothing)
    Reactant.@jit compile_options=compile_options step_twice!(reactant_multi, Reactant.ConcreteRNumber(Δt))
    @test Reactant.to_number(reactant_multi.clock.time) ≈ 2Δt
    @test Reactant.to_number(reactant_multi.clock.iteration) == 2

    Ψᶜ₂ = Oceananigans.fields(cpu_multi)
    Ψʳ₂ = Oceananigans.fields(reactant_multi)
    for name in keys(Ψᶜ₂)
        @test isapprox(Array(interior(Ψᶜ₂[name])), Array(interior(Ψʳ₂[name])); rtol=1e-7, atol=1e-12)
    end
end

# A closure that keeps something of each stage needs the stage's index, so its stages are traced one by one
@testset "Traced MultirateInfinitesimalStep stages are unrolled for a closure that stores them" begin
    Δt = 0.5
    closure = SimplifiedHigherOrderClosure()
    cpu_model = multirate_model(6, CPU(); closure)
    time_step!(cpu_model, Δt)

    reactant_model = multirate_model(6; closure)
    @test reactant_model.timestepper.stage[].index === 1
    Reactant.@jit compile_options=compile_options time_step!(reactant_model, Δt)

    Ψᶜ = Oceananigans.fields(cpu_model)
    Ψʳ = Oceananigans.fields(reactant_model)
    for name in keys(Ψᶜ)
        @test isapprox(Array(interior(Ψᶜ[name])), Array(interior(Ψʳ[name])); rtol=1e-7, atol=1e-12)
    end
end
