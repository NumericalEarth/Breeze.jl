include(joinpath(@__DIR__, "setup.jl"))

using Breeze
using Breeze.AtmosphereModels: field_advection_scheme, thermodynamic_density, thermodynamic_density_name
using Breeze.CompressibleEquations: SeparateColumnLaunches, TwoSweepColumn, LaunchConfiguration, acoustic_substep!,
                                    factor_implicit_advection!, factor_vertical_solver!
using Oceananigans
using Oceananigans: UpdateStateCallsite
using Oceananigans.Simulations: Callback
using Printf
using Statistics: mean
using Test

#####
##### `TwoSweepColumn` forms the right-hand side of the (ρw)′ system, eliminates it, substitutes back
##### and recovers ρ′ and (ρθ)′ in one column launch, with the expressions of the three launches of
##### `SeparateColumnLaunches`. Twin models that differ only in `column_solve` must therefore hold the
##### same fields after every substep, every stage and every step, bit for bit on CPUs and to rounding on GPUs (see `same_up_to_fma`).
##### Each comparison records the signed extremes, the root mean square and the mean of the difference.
#####

const Lx = 10000.0
const Lz = 5000.0

function twin_grid(FT, terrain, bounded; Nx = 8, Ny = 6, Nz = 6)
    lateral = bounded ? Bounded : Periodic
    topology = (lateral, lateral, Bounded)
    # Stretched, so that the cell and face spacings of the sweeps differ at every level
    z_faces = [Lz * (k / Nz)^1.3 for k in 0:Nz]
    z = terrain ? TerrainFollowingVerticalDiscretization(z_faces; formulation = LinearDecay()) : z_faces
    grid = RectilinearGrid(default_arch, FT; size = (Nx, Ny, Nz), halo = (5, 5, 5),
                           x = (-Lx/2, Lx/2), y = (-Lx/2, Lx/2), z, topology)
    terrain && materialize_terrain!(grid, (x, y) -> 400 * exp(-((x - 600)^2 + (y + 400)^2) / 2000^2))
    return grid
end

function twin_model(FT, column_solve; terrain, bounded, implicit_advection, damped, launch_configuration = nothing)
    grid = twin_grid(FT, terrain, bounded)

    # The implicit halves of the vertical damping and of the sponge are in the factorization, their
    # explicit halves in the right-hand side
    damping = damped ? ThermalDivergenceDamping(coefficient = FT(0.1), damp_vertical = true) : NoDivergenceDamping()
    sponge = damped ? UpperSponge(damping_rate = 0.2, depth = 2000) : nothing
    time_discretization = SplitExplicitTimeDiscretization(FT; substeps = 6, damping, sponge, column_solve,
                                                          launch_configuration)
    dynamics = CompressibleDynamics(time_discretization; reference_potential_temperature = 300)

    advection = implicit_advection ?
        WENO(FT; time_discretization = AdaptiveVerticallyImplicitDiscretization(FT; cfl = FT(1//100))) : WENO(FT)

    U = FT(10)
    if bounded
        # Open on all four sides: inflow through the west and south, outflow through the east and north
        ρʷ = FT(1.1)
        all_sides(value) = FieldBoundaryConditions(west  = ValueBoundaryCondition(value),
                                                   east  = ValueBoundaryCondition(value),
                                                   south = ValueBoundaryCondition(value),
                                                   north = ValueBoundaryCondition(value))
        ρu = FieldBoundaryConditions(west = NormalFlowBoundaryCondition(ρʷ * U), east = NormalFlowBoundaryCondition(ρʷ * U))
        ρv = FieldBoundaryConditions(south = NormalFlowBoundaryCondition(ρʷ * U / 2), north = NormalFlowBoundaryCondition(ρʷ * U / 2))
        boundary_conditions = (; ρu, ρv, ρᵈ = all_sides(ρʷ), ρθ = all_sides(ρʷ * 300))
    else
        boundary_conditions = NamedTuple()
    end

    model = AtmosphereModel(grid; dynamics, advection, boundary_conditions)

    # A warm bubble off the center of a sheared flow: every perturbation the loop carries is nonzero
    θᵢ(x, y, z) = 300 + 0.01 * z / 1000 + 2 * exp(-((x + 900)^2 + (y - 700)^2 + (z - 1500)^2) / 1200^2)
    uᵢ(x, y, z) = 10 + sin(2π * x / Lx) * cos(2π * y / Lx)
    vᵢ(x, y, z) = 5 + cos(2π * x / Lx)
    wᵢ(x, y, z) = 2 * sin(π * z / Lz) * cos(2π * x / Lx)
    set!(model, ρ = model.dynamics.reference_state.density, θ = θᵢ, u = uᵢ, v = vᵢ, w = wᵢ)

    return model
end

prognostic_state(model) = (ρᵈ = model.dynamics.dry_density,
                           ρθ = thermodynamic_density(model.formulation),
                           ρu = model.momentum.ρu, ρv = model.momentum.ρv, ρw = model.momentum.ρw)

function loop_state(model)
    s = model.timestepper.substepper
    return (ρ′ = s.density_perturbation,
            ρθ′ = s.density_potential_temperature_perturbation,
            ρu′ = s.momentum_perturbation.u, ρv′ = s.momentum_perturbation.v, ρw′ = s.momentum_perturbation.w,
            Σρu′ = s.time_averaged_velocities.u, Σρv′ = s.time_averaged_velocities.v, Σρw′ = s.time_averaged_velocities.w)
end

snapshot(fields) = map(field -> Array(interior(field)), fields)

# Signed statistics of two-sweep minus separate launches
struct Difference
    largest :: Float64
    smallest :: Float64
    rms :: Float64
    bias :: Float64
    scale :: Float64
end

function Difference(two_sweep, separate)
    δ = Float64.(two_sweep) .- Float64.(separate)
    return Difference(maximum(δ), minimum(δ), sqrt(mean(abs2, δ)), mean(δ), maximum(abs, separate))
end

differences(two_sweep::NamedTuple, separate::NamedTuple) = map(Difference, two_sweep, separate)

identical(d::Difference) = d.largest == 0 && d.smallest == 0 && isfinite(d.scale)

# On CPUs the sweeps reproduce the separate launches bit for bit. On GPUs, ptxas contracts a multiply
# and an add into one fused multiply-add wherever a kernel's code allows it, and one fused kernel
# allows it in other places than three separate launches do. The twins then differ by rounding:
# on L4s (CI run 52946076140, Julia 1.11 and 1.13) at most 40 eps(FT) of a field's scale after three
# steps, in Float32 and Float64 alike, with no bias. A race or an index error would differ by the
# size of a substep's increment instead. `LaunchConfiguration`, which launches the same kernels,
# stays bit for bit on every architecture.
const gpu_rounding_eps = 128
rounding_level(d::Difference, FT) = isfinite(d.scale) && max(d.largest, -d.smallest) <= gpu_rounding_eps * eps(FT) * d.scale
same_up_to_fma(d::Difference, FT) = default_arch isa CPU ? identical(d) : rounding_level(d, FT)

function report(label, d::NamedTuple)
    for (name, δ) in pairs(d)
        @printf("    %-28s %-5s max %+.3e  min %+.3e  rms %.3e  bias %+.3e  (scale %.3e)\n",
                label, name, δ.largest, δ.smallest, δ.rms, δ.bias, δ.scale)
    end
end

# The largest differences over a list of comparisons, one entry per field
function worst(list)
    names = keys(first(list))
    return NamedTuple{names}(map(names) do name
        ds = [d[name] for d in list]
        Difference(maximum(d.largest for d in ds), minimum(d.smallest for d in ds),
                   maximum(d.rms for d in ds), ds[argmax([abs(d.bias) for d in ds])].bias,
                   maximum(d.scale for d in ds))
    end)
end

# A stage's substeps, one at a time, on the state the last stage of a time step left
function substep_stage(model, Δτ)
    FT = eltype(model.grid)
    substepper = model.timestepper.substepper
    ω = substepper.forward_weight
    Δτ = convert(FT, Δτ)
    δτᵐ⁺ = ω * Δτ
    δτˢ⁻ = (1 - ω) * Δτ
    advection = field_advection_scheme(model.advection, thermodynamic_density_name(model.formulation))
    stage = (; Δτ, δτᵐ⁺, δτˢ⁻, Gˢρᵡ = substepper.scaled_thermodynamic_tendency, U⁰ = model.timestepper.U⁰,
               forcing_interval = 4 * Δτ)
    # The post-loop column sweeps use the factorizations as scratch
    factor_implicit_advection!(model, substepper, advection, Δτ)
    factor_vertical_solver!(substepper, model.grid, model.dynamics, model.thermodynamic_constants, δτᵐ⁺)
    return stage, advection
end

function compare_twins(FT; Δt = 2, steps = 2, substeps = 4, configuration...)
    separate = twin_model(FT, SeparateColumnLaunches(); configuration...)
    two_sweep = twin_model(FT, TwoSweepColumn(); configuration...)

    @test separate.timestepper.substepper.column_solve isa SeparateColumnLaunches
    @test two_sweep.timestepper.substepper.column_solve isa TwoSweepColumn

    # After every stage: `update_state!` runs once the stage has recovered the full state
    stage_states = (separate = [], two_sweep = [])
    record(states) = Callback(model -> push!(states, snapshot(prognostic_state(model))); callsite = UpdateStateCallsite())

    step_differences = []
    loop_differences = []
    for _ in 1:steps
        time_step!(separate, Δt; callbacks = [record(stage_states.separate)])
        time_step!(two_sweep, Δt; callbacks = [record(stage_states.two_sweep)])
        push!(step_differences, differences(snapshot(prognostic_state(two_sweep)), snapshot(prognostic_state(separate))))
        # The perturbations and the transport sums the last stage's loop ended with
        push!(loop_differences, differences(snapshot(loop_state(two_sweep)), snapshot(loop_state(separate))))
    end
    stage_differences = [differences(b, a) for (a, b) in zip(stage_states.separate, stage_states.two_sweep)]
    @test length(stage_differences) ≥ 3 * steps

    # After every substep
    stage, advection = substep_stage(separate, Δt / 6)
    stage₂, advection₂ = substep_stage(two_sweep, Δt / 6)
    substep_differences = []
    for n in 1:substeps
        acoustic_substep!(separate, separate.timestepper.substepper, stage, advection, n)
        acoustic_substep!(two_sweep, two_sweep.timestepper.substepper, stage₂, advection₂, n)
        push!(substep_differences, differences(snapshot(loop_state(two_sweep)), snapshot(loop_state(separate))))
    end

    results = (substep = worst(substep_differences), loop = worst(loop_differences),
               stage = worst(stage_differences), step = worst(step_differences))

    for (label, d) in pairs(results)
        report(label, d)
        @test all(δ -> same_up_to_fma(δ, FT), d)
    end

    # The comparison is not of fields at rest
    @test all(d -> d.scale > 0, results.substep)
    @test results.step.ρw.scale > 0

    return results
end

configurations = [(; terrain, bounded, implicit_advection, damped)
                  for damped in (true, false), implicit_advection in (true, false),
                      bounded in (true, false), terrain in (true, false)][:]

# The first has everything at once: terrain slopes, open boundaries, implicit advection of the
# predictor, vertical damping and the sponge. The last has none of them.
default_configurations = exhaustive_tests() ? configurations : configurations[[1, end]]

@testset "TwoSweepColumn matches SeparateColumnLaunches [$FT, $configuration]" for FT in all_float_types(),
        configuration in default_configurations
    # Float32 and Float64 round every operation of the sweeps differently, and the reduced
    # types are where a reordered sum would show first: both are the test.
    @info "TwoSweepColumn twins" FT configuration
    compare_twins(FT; configuration...)
end

@testset "TwoSweepColumn launch configuration" begin
    FT = Float64
    configuration = (terrain = true, bounded = false, implicit_advection = false, damped = true)
    separate = twin_model(FT, SeparateColumnLaunches(); configuration...)
    # A workgroup of the user's goes through the launch `TwoSweepColumn` configures itself; the
    # register cap only acts on CUDA devices.
    configured = twin_model(FT, TwoSweepColumn(workgroup = (4, 2), maximum_registers = 96); configuration...)
    for _ in 1:2
        time_step!(separate, 2)
        time_step!(configured, 2)
    end
    d = differences(snapshot(prognostic_state(configured)), snapshot(prognostic_state(separate)))
    report("configured", d)
    @test all(δ -> same_up_to_fma(δ, FT), d)

    # `TwoSweepColumn` reads the stored gradients on terrain-following grids
    @test_throws ArgumentError Breeze.CompressibleEquations.validate_two_sweep_column(separate.dynamics, nothing)

    @test_throws ArgumentError TwoSweepColumn(workgroup = 16)
    @test_throws ArgumentError TwoSweepColumn(maximum_registers = 96.0)
    @test_throws ArgumentError SplitExplicitTimeDiscretization(column_solve = :two_sweep)
end

#####
##### `LaunchConfiguration` launches the kernels of the explicit horizontal momentum update and of the gradient
##### stores with other blocks (and a register cap on CUDA devices): the same kernels over the same
##### indices, so the same bits. Blocks of 3 × 2 × 1 do not divide the 8 × 6 × 6 grid nor its 9 faces.
#####

@testset "LaunchConfiguration matches the default launch [$FT, $configuration]" for FT in all_float_types(),
        configuration in configurations[[1, 2, end - 1, end]]
    for column_solve in (SeparateColumnLaunches(), TwoSweepColumn())
        default = twin_model(FT, column_solve; configuration...)
        configured = twin_model(FT, column_solve; configuration...,
                                launch_configuration = LaunchConfiguration(workgroup = (3, 2, 1)))
        @test default.timestepper.substepper.launch_configuration === nothing
        @test configured.timestepper.substepper.launch_configuration isa LaunchConfiguration
        for _ in 1:2
            time_step!(default, 2)
            time_step!(configured, 2)
        end
        d = differences(snapshot(prognostic_state(configured)), snapshot(prognostic_state(default)))
        report("horizontal launch", d)
        @test all(identical, d)
        @test d.ρw.scale > 0
    end
end

@testset "LaunchConfiguration arguments" begin
    launch = LaunchConfiguration()
    @test launch.workgroup == (128, 1, 1)
    @test launch.maximum_registers == 96
    @test LaunchConfiguration(maximum_registers = nothing).maximum_registers === nothing
    @test SplitExplicitTimeDiscretization().launch_configuration === nothing
    @test_throws ArgumentError LaunchConfiguration(workgroup = (128, 1))
    @test_throws ArgumentError LaunchConfiguration(workgroup = (0, 1, 1))
    @test_throws ArgumentError LaunchConfiguration(maximum_registers = 96.0)
    @test_throws ArgumentError SplitExplicitTimeDiscretization(launch_configuration = (128, 1, 1))
end
