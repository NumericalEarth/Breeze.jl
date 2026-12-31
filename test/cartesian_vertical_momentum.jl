include(joinpath(@__DIR__, "setup.jl"))

using Breeze
using Breeze.AtmosphereModels: field_advection_scheme, thermodynamic_density, thermodynamic_density_name
using Breeze.CompressibleEquations: AdjointPressureFlux, CartesianVerticalMomentum, TerrainRelativeFlux,
                                    SeparateColumnLaunches, TwoSweepColumn, ThreeSweepColumn, NoTerrainProjection,
                                    FusedHorizontalMomentumUpdate, LaunchConfiguration, prepare_fused_horizontal_momentum_update!,
                                    fused_update_columns, fused_stage_damping, refresh_linearization_basic_state!,
                                    acoustic_substep!, acoustic_recovered_vertical_momentum,
                                    factor_implicit_advection!, factor_vertical_solver!,
                                    launch_acoustic_predictors!, regional_substep_view, substep_ordering,
                                    TerrainAddedMass, added_mass_ratio, terrain_added_mass, terrain_added_mass_coefficient,
                                    added_mass_slope_threshold
using Breeze.TerrainFollowingDiscretization: SlopeOutsideInterpolation
using Breeze.Thermodynamics: dry_air_gas_constant
using GPUArraysCore: @allowscalar
using Oceananigans
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Grids: topology
using Oceananigans.Operators: Vᶜᶜᶜ, Vᶠᶜᶜ, Vᶜᶠᶜ, Vᶜᶜᶠ, Δzᶜᶜᶠ
using Printf
using Statistics: mean
using Test

#####
##### `CartesianVerticalMomentum` advances the Cartesian (ρw)′ with vertical forces only and takes
##### the flux through the coordinate surfaces from the horizontal momentum the substep has already
##### advanced (the ordering of WRF and ICON). It is selected with `substep_ordering`, for either
##### terrain discretization and either column solve.
#####

const pairings = (default = SlopeOutsideInterpolation(), adjoint = AdjointPressureFlux())

function ordering_grid(FT, hill; Nx = 8, Ny = 6, Nz = 6, bounded = false, Lx = 10000, Lz = 5000)
    lateral = bounded ? Bounded : Periodic
    z_faces = FT[Lz * (k / Nz)^1.3 for k in 0:Nz]
    z = TerrainFollowingVerticalDiscretization(z_faces; formulation = LinearDecay())
    grid = RectilinearGrid(default_arch, FT; size = (Nx, Ny, Nz), halo = (5, 5, 5),
                           x = (-Lx/2, Lx/2), y = (-Lx/2, Lx/2), z, topology = (lateral, lateral, Bounded))
    materialize_terrain!(grid, hill)
    return grid
end

flat(x, y) = zero(x)
bump(x, y) = 400 * exp(-((x - 600)^2 + (y + 400)^2) / 2000^2)

function ordering_model(FT, grid; pairing, ordering, column_solve = SeparateColumnLaunches(), damped = true,
                        implicit_advection = false, timestepper = :AcousticRungeKutta3, moist = false,
                        forward_weight = 0.65, launch_configuration = nothing, degree = 1,
                        timestepper_kwargs = NamedTuple())
    damping = damped ? ThermalDivergenceDamping(coefficient = FT(0.1), damp_vertical = true) : NoDivergenceDamping()
    sponge = damped ? UpperSponge(damping_rate = 0.2, depth = 2000) : nothing
    time_discretization = SplitExplicitTimeDiscretization(FT; substeps = 6, damping, sponge, column_solve, forward_weight,
                                                          substep_ordering = ordering, launch_configuration)
    dynamics = CompressibleDynamics(time_discretization; terrain_discretization = pairing,
                                    reference_potential_temperature = 300)
    advection = implicit_advection ?
        WENO(FT; time_discretization = AdaptiveVerticallyImplicitDiscretization(FT; cfl = FT(1//100))) : WENO(FT)

    bounded = topology(grid, 1) === Bounded
    if bounded
        ρʷ = FT(1.1)
        all_sides(value) = FieldBoundaryConditions(west  = ValueBoundaryCondition(value), east  = ValueBoundaryCondition(value),
                                                   south = ValueBoundaryCondition(value), north = ValueBoundaryCondition(value))
        ρu = FieldBoundaryConditions(west = NormalFlowBoundaryCondition(ρʷ * 10), east = NormalFlowBoundaryCondition(ρʷ * 10))
        ρv = FieldBoundaryConditions(south = NormalFlowBoundaryCondition(ρʷ * 5), north = NormalFlowBoundaryCondition(ρʷ * 5))
        boundary_conditions = (; ρu, ρv, ρᵈ = all_sides(ρʷ), ρθ = all_sides(ρʷ * 300))
    else
        boundary_conditions = NamedTuple()
    end

    microphysics = moist ? SaturationAdjustment(FT; equilibrium = WarmPhaseEquilibrium()) : nothing
    model = AtmosphereModel(grid; dynamics, advection, boundary_conditions, timestepper, timestepper_kwargs, microphysics)

    # `degree` is the length of a unit of the horizontal coordinates: 1 m, or about 1e5 m for degrees
    Lx, Lz = 10000 / degree, 5000
    θᵢ(x, y, z) = 300 + 0.01 * z / 1000 + 2 * exp(-((degree * x + 900)^2 + (degree * y - 700)^2 + (z - 1500)^2) / 1200^2)
    uᵢ(x, y, z) = 10 + sin(2π * x / Lx) * cos(2π * y / Lx)
    vᵢ(x, y, z) = 5 + cos(2π * x / Lx)
    wᵢ(x, y, z) = 2 * sin(π * z / Lz) * cos(2π * x / Lx)
    ρ = model.dynamics.reference_state.density
    if moist
        set!(model; ρ, θ = θᵢ, u = uᵢ, v = vᵢ, w = wᵢ, qᵗ = (x, y, z) -> 0.02 * exp(-z / 2000))
    else
        set!(model; ρ, θ = θᵢ, u = uᵢ, v = vᵢ, w = wᵢ)
    end

    return model
end

prognostic_state(model) = (ρᵈ = model.dynamics.dry_density,
                           ρθ = thermodynamic_density(model.formulation),
                           ρu = model.momentum.ρu, ρv = model.momentum.ρv, ρw = model.momentum.ρw)

snapshot(fields) = map(field -> Array(interior(field)), fields)

# Signed statistics of a − b
function report_difference(label, a::NamedTuple, b::NamedTuple)
    worst = 0.0
    for name in keys(a)
        δ = Float64.(a[name]) .- Float64.(b[name])
        scale = maximum(abs, b[name])
        @printf("    %-44s %-3s max %+.3e  min %+.3e  rms %.3e  bias %+.3e  (scale %.3e)\n",
                label, name, maximum(δ), minimum(δ), sqrt(mean(abs2, δ)), mean(δ), scale)
        worst = max(worst, maximum(abs, δ) / scale)
    end
    return worst
end

# Every model compiles its own kernels, which takes about a minute on a GPU: fewer cases run there.
gpu_or_cpu(gpu_cases, cpu_cases) = default_arch isa CPU ? cpu_cases : gpu_cases

# Kernels with the same arithmetic agree bit for bit on a CPU. The compiler of a GPU contracts
# multiplications and additions differently in two kernels, so there they agree to rounding.
function same_arithmetic(a::NamedTuple, b::NamedTuple, FT)
    tolerance = default_arch isa CPU ? 0 : 128 * eps(FT)
    return all(keys(a)) do n
        scale = n === :ρw ? maximum(abs, b.ρu) : maximum(abs, b[n]) # as large as the rounding of the state
        maximum(abs, a[n] .- b[n]) <= tolerance * scale
    end
end

total_mass(model) = @allowscalar sum(Array(interior(model.dynamics.dry_density)) .*
                                     [Vᶜᶜᶜ(i, j, k, model.grid) for i in 1:model.grid.Nx, j in 1:model.grid.Ny, k in 1:model.grid.Nz])

@testset "substep_ordering keyword" begin
    @test SplitExplicitTimeDiscretization().substep_ordering isa TerrainRelativeFlux
    @test SplitExplicitTimeDiscretization(substep_ordering = CartesianVerticalMomentum()).substep_ordering isa CartesianVerticalMomentum
    @test_throws ArgumentError SplitExplicitTimeDiscretization(substep_ordering = :cartesian)

    # Only terrain dynamics take the ordering: elsewhere the two are the same scheme
    FT = Float64
    cartesian = SplitExplicitTimeDiscretization(FT; substep_ordering = CartesianVerticalMomentum())
    box = RectilinearGrid(default_arch, FT; size = (8, 8, 8), halo = (5, 5, 5), x = (0, 1e3), y = (0, 1e3), z = (0, 1e3))
    model = AtmosphereModel(box; dynamics = CompressibleDynamics(cartesian))
    @test substep_ordering(model.dynamics) isa TerrainRelativeFlux

    grid = ordering_grid(FT, bump)
    model = ordering_model(FT, grid; pairing = pairings.default, ordering = CartesianVerticalMomentum())
    @test substep_ordering(model.dynamics) isa CartesianVerticalMomentum
    @test isnothing(model.timestepper.substepper.perturbation_pressure_gradient) # no stored gradients
end

# Without terrain the terrain flux operator vanishes and the two orderings are the same algebra.
# Each member compiles its own models: two representatives by default, all with BREEZE_TEST_EXHAUSTIVE.
# Float32 is included because the equality is one of rounding: the terrain terms must vanish exactly.
flat_sweep = [(FT, name, column_solve, timestepper)
              for timestepper in (:MultirateInfinitesimalStep, :AcousticRungeKutta3),
                  column_solve in (TwoSweepColumn(), SeparateColumnLaunches()),
                  name in (:adjoint, :default), FT in (Float64, Float32)][:]
flat_sweep = exhaustive_tests() ? flat_sweep : flat_sweep[gpu_or_cpu([length(flat_sweep)], [1, length(flat_sweep)])]

@testset "Orderings agree over flat terrain [$FT, $name, $(nameof(typeof(column_solve))), $timestepper]" for
        (FT, name, column_solve, timestepper) in flat_sweep

    grid = ordering_grid(FT, flat; bounded = name === :default)
    kw = (; pairing = pairings[name], column_solve, timestepper, implicit_advection = true)
    relative = ordering_model(FT, grid; ordering = TerrainRelativeFlux(), kw...)
    cartesian = ordering_model(FT, grid; ordering = CartesianVerticalMomentum(), kw...)

    for _ in 1:3
        time_step!(relative, 2)
        time_step!(cartesian, 2)
    end

    a, b = snapshot(prognostic_state(cartesian)), snapshot(prognostic_state(relative))
    report_difference("flat $FT $name $(nameof(typeof(column_solve))) $timestepper", a, b)
    @test maximum(abs, interior(relative.momentum.ρw)) > 0.1
    @test same_arithmetic(a, b, FT)
end

# The column of the Cartesian ordering is that of a grid without terrain, in either form
@testset "TwoSweepColumn matches SeparateColumnLaunches with CartesianVerticalMomentum [$FT, $name]" for
        (FT, name) in test_sweep([(Float32, :adjoint), (Float64, :default), (Float64, :adjoint), (Float32, :default)]; representatives = gpu_or_cpu(1, 2))

    grid = ordering_grid(FT, bump; bounded = name === :default)
    kw = (; pairing = pairings[name], ordering = CartesianVerticalMomentum(), implicit_advection = true)
    separate = ordering_model(FT, grid; column_solve = SeparateColumnLaunches(), kw...)
    two_sweep = ordering_model(FT, grid; column_solve = TwoSweepColumn(), kw...)

    for _ in 1:3
        time_step!(separate, 2)
        time_step!(two_sweep, 2)
    end

    a, b = snapshot(prognostic_state(two_sweep)), snapshot(prognostic_state(separate))
    report_difference("two-sweep − separate $FT $name", a, b)
    @test same_arithmetic(a, b, FT)
    @test all(isfinite, a.ρw)
    @test maximum(abs, a.ρw) > 0.1
end

# One launch for the predictors, the implicit advection, the (ρw)′ solve and the recovery: the same
# equations with the (ρw)′ system factored from the lid down, so the results agree to rounding.
three_sweep_cases = [(FT, name, implicit_advection, bounded)
                     for bounded in (true, false), implicit_advection in (true, false),
                         name in (:adjoint, :default), FT in (Float64, Float32)][:]
three_sweep_cases = exhaustive_tests() ? three_sweep_cases : three_sweep_cases[gpu_or_cpu([1, 10], [1, 4, 7, 10])]

@testset "ThreeSweepColumn matches SeparateColumnLaunches [$FT, $name, implicit advection = $implicit_advection, bounded = $bounded]" for
        (FT, name, implicit_advection, bounded) in three_sweep_cases

    grid = ordering_grid(FT, bump; bounded)
    kw = (; pairing = pairings[name], ordering = CartesianVerticalMomentum(), implicit_advection)
    separate = ordering_model(FT, grid; column_solve = SeparateColumnLaunches(), kw...)
    three_sweep = ordering_model(FT, grid; column_solve = ThreeSweepColumn(), kw...)
    start = snapshot(prognostic_state(separate))

    for _ in 1:3
        time_step!(separate, 2)
        time_step!(three_sweep, 2)
    end

    a, b = snapshot(prognostic_state(three_sweep)), snapshot(prognostic_state(separate))
    report_difference("three-sweep − separate $FT $name", a, b)
    @test all(all(isfinite, x) for x in a)
    @test maximum(abs, a.ρw) > 0.1
    # relative to the size of the field for the rounding of the state, which is not small next to ρw
    for n in keys(a)
        scale = n === :ρw ? maximum(abs, b.ρu) : maximum(abs, b[n])
        @test maximum(abs, a[n] .- b[n]) < 1000 * eps(FT) * scale
    end
end

# Over terrain steeper than `added_mass_slope_threshold` the column solve takes an added mass
# (`bump`, of slope 0.12 on this grid, is below it at the default forward weight): the three solves still agree.
steep_bump(x, y) = 3 * bump(x, y)

@testset "Column solves agree with the added mass of steep terrain [$FT, $name, bounded = $bounded]" for
        (FT, name, bounded) in test_sweep([(Float64, :adjoint, true), (Float64, :default, false), (Float32, :adjoint, false)];
                                          representatives = gpu_or_cpu(1, 2))

    grid = ordering_grid(FT, steep_bump; bounded)
    kw = (; pairing = pairings[name], ordering = CartesianVerticalMomentum(), implicit_advection = true)
    separate = ordering_model(FT, grid; column_solve = SeparateColumnLaunches(), kw...)
    two_sweep = ordering_model(FT, grid; column_solve = TwoSweepColumn(), kw...)
    three_sweep = ordering_model(FT, grid; column_solve = ThreeSweepColumn(), kw...)
    @test all(model.timestepper.substepper.added_mass isa TerrainAddedMass for model in (separate, two_sweep, three_sweep))

    for _ in 1:3, model in (separate, two_sweep, three_sweep)
        time_step!(model, 2)
    end

    a, b, c = map(model -> snapshot(prognostic_state(model)), (two_sweep, separate, three_sweep))
    report_difference("steep two-sweep − separate $FT $name", a, b)
    report_difference("steep three-sweep − separate $FT $name", c, b)
    @test all(all(isfinite, x) for x in c)
    @test maximum(abs, b.ρw) > 0.1
    @test same_arithmetic(a, b, FT)
    for n in keys(c)
        scale = n === :ρw ? maximum(abs, b.ρu) : maximum(abs, b[n])
        @test maximum(abs, c[n] .- b[n]) < 1000 * eps(FT) * scale
    end
end

@testset "Arrays with a shared layout read and write the same elements" begin
    CE = Breeze.CompressibleEquations
    grid = ordering_grid(Float64, bump; bounded = true)
    for field in (CenterField(grid), XFaceField(grid), YFaceField(grid), ZFaceField(grid))
        parent(field) .= reshape(1:length(parent(field)), size(parent(field)))
        shared = CE.share_layout(CE.index_layout(field.data), field.data)
        @allowscalar begin
            @test all(shared[I] == field.data[I] for I in CartesianIndices(field.data))
            shared[2, 3, 4] = -1
            @test field[2, 3, 4] == -1
        end
    end
    @test CE.have_same_layout(CenterField(grid), ZFaceField(grid), nothing)
    @test !CE.have_same_layout(CenterField(grid), XFaceField(grid))
end

@testset "ThreeSweepColumn over terrain requires CartesianVerticalMomentum" begin
    grid = ordering_grid(Float64, bump)
    model = ordering_model(Float64, grid; pairing = pairings.default, ordering = TerrainRelativeFlux(),
                           column_solve = ThreeSweepColumn())
    @test_throws ArgumentError time_step!(model, 2)
end

# `TwoSweepColumn` with the cached forces of `AdjointPressureFlux` and the default ordering
@testset "TwoSweepColumn matches SeparateColumnLaunches with AdjointPressureFlux [$FT]" for FT in test_sweep((Float32, Float64))
    grid = ordering_grid(FT, bump)
    kw = (; pairing = pairings.adjoint, ordering = TerrainRelativeFlux())
    separate = ordering_model(FT, grid; column_solve = SeparateColumnLaunches(), kw...)
    two_sweep = ordering_model(FT, grid; column_solve = TwoSweepColumn(), kw...)

    for _ in 1:3
        time_step!(separate, 2)
        time_step!(two_sweep, 2)
    end

    a, b = snapshot(prognostic_state(two_sweep)), snapshot(prognostic_state(separate))
    report_difference("two-sweep − separate $FT adjoint relative", a, b)
    @test same_arithmetic(a, b, FT)
end

# Over terrain the orderings are different schemes that agree to the order of the substep.
close_sweep = [(FT, name, timestepper, moist)
               for (timestepper, moist) in ((:MultirateInfinitesimalStep, true), (:AcousticRungeKutta3, false)),
                   name in (:adjoint, :default), FT in (Float64, Float32)][:]
close_sweep = exhaustive_tests() ? close_sweep : close_sweep[gpu_or_cpu([1], [1, length(close_sweep)])]

@testset "Orderings stay close over terrain [$FT, $name, $timestepper, moist = $moist]" for
        (FT, name, timestepper, moist) in close_sweep

    grid = ordering_grid(FT, bump; bounded = name === :default && !moist)
    kw = (; pairing = pairings[name], timestepper, moist)
    relative = ordering_model(FT, grid; ordering = TerrainRelativeFlux(), kw...)
    cartesian = ordering_model(FT, grid; ordering = CartesianVerticalMomentum(), kw...)
    start = snapshot(prognostic_state(relative))

    M₀ = total_mass(cartesian)
    for _ in 1:5
        time_step!(relative, 2)
        time_step!(cartesian, 2)
    end

    a, b = snapshot(prognostic_state(cartesian)), snapshot(prognostic_state(relative))
    report_difference("terrain $FT $name $timestepper", a, b)
    @test all(all(isfinite, x) for x in a)
    # relative to how far the state has moved
    for n in (:ρθ, :ρu, :ρw)
        @test maximum(abs, a[n] .- b[n]) < 0.05 * maximum(abs, b[n] .- start[n])
    end

    # No flow through the ground, and (periodic) mass conserved
    @test maximum(abs, interior(cartesian.dynamics.contravariant_vertical_momentum)[:, :, 1]) ≤ 100 * eps(FT)
    if topology(grid, 1) === Periodic
        M = total_mass(cartesian)
        @test M ≈ M₀ rtol = 100 * eps(FT)
    end
end

#####
##### `FusedHorizontalMomentumUpdate` forms the horizontal pressure force of `AdjointPressureFlux` in the
##### momentum update, with one thread per grid point or per column, and caches and projects the
##### bottom level alone. The operators are those of the default launch.
#####

const fused_updates = (points = FusedHorizontalMomentumUpdate(columns = false, launch_configuration = LaunchConfiguration(workgroup = (3, 2, 1))),
                     columns = FusedHorizontalMomentumUpdate(workgroup = (3, 2)),
                     unfolded = FusedHorizontalMomentumUpdate(workgroup = (3, 2), stage_folds = false))

function fused_update_grid(FT, sides, formulation)
    Nx, Ny, Nz = 8, 6, 6
    z = TerrainFollowingVerticalDiscretization(FT[5000 * (k / Nz)^1.3 for k in 0:Nz]; formulation)
    TX, TY = sides
    if TY === Flat
        grid = RectilinearGrid(default_arch, FT; size = (Nx, Nz), halo = (5, 5), x = (-5000, 5000), z, topology = (TX, Flat, Bounded))
        materialize_terrain!(grid, x -> bump(x, 0))
    else
        grid = RectilinearGrid(default_arch, FT; size = (Nx, Ny, Nz), halo = (5, 5, 5), x = (-5000, 5000), y = (-5000, 5000), z,
                               topology = (TX, TY, Bounded))
        materialize_terrain!(grid, bump)
    end
    return grid
end

fused_update_cases = [(FT, sides, formulation, damped, timestepper)
                    for (formulation, damped, timestepper) in ((LinearDecay(), true, :AcousticRungeKutta3),
                                                              (TwoLevelDecay(large_scale_height = 2500, small_scale_height = 800), false, :MultirateInfinitesimalStep),
                                                              (TwoLevelDecay(large_scale_height = 2500, small_scale_height = 800), true, :AcousticRungeKutta3)),
                        sides in ((Periodic, Periodic), (Bounded, Bounded)), FT in (Float64, Float32)][:]
fused_update_cases = exhaustive_tests() ? fused_update_cases : fused_update_cases[gpu_or_cpu([11], [1, 4, 6, 11])]

@testset "FusedHorizontalMomentumUpdate matches the default launch [$FT, $(nameof(sides[1])), $(nameof(typeof(formulation))), damped = $damped, $timestepper]" for
        (FT, sides, formulation, damped, timestepper) in fused_update_cases

    grid = fused_update_grid(FT, sides, formulation)
    kw = (; pairing = pairings.adjoint, ordering = CartesianVerticalMomentum(), damped, timestepper)
    reference = ordering_model(FT, grid; kw...)
    for _ in 1:3
        time_step!(reference, 2)
    end
    b = snapshot(prognostic_state(reference))
    @test maximum(abs, b.ρw) > 0.1

    for (form, launch_configuration) in pairs(fused_updates)
        model = ordering_model(FT, grid; launch_configuration, kw...)
        for _ in 1:3
            time_step!(model, 2)
        end
        a = snapshot(prognostic_state(model))
        report_difference("fused $form − default $FT", a, b)
        for n in keys(a)
            scale = n === :ρw ? maximum(abs, b.ρu) : maximum(abs, b[n])
            @test maximum(abs, a[n] .- b[n]) ≤ 1000 * eps(FT) * scale
        end
    end
end

# On a `LatitudeLongitudeGrid` the area of an edge over its volume is not the inverse spacing, and the column kernel must take what `adjoint_pressure_gradient` takes.
function fused_update_sphere(FT, λ_topology, formulation)
    Nx, Ny, Nz = 8, 6, 6
    z = TerrainFollowingVerticalDiscretization(FT[5000 * (k / Nz)^1.3 for k in 0:Nz]; formulation)
    longitude = λ_topology === Periodic ? (-180, 180) : (-0.05, 0.05)
    latitude = λ_topology === Periodic ? (20, 60) : (-0.05, 0.05) .+ 40
    grid = LatitudeLongitudeGrid(default_arch, FT; size = (Nx, Ny, Nz), halo = (5, 5, 5), longitude, latitude, z,
                                 topology = (λ_topology, Bounded, Bounded))
    degree = λ_topology === Periodic ? 10000 / 360 : 1e5 # maps the domain onto that of `bump`
    materialize_terrain!(grid, (λ, φ) -> bump(degree * λ, degree * (φ - 40)))
    return grid, degree
end

sphere_cases = [(FT, λ_topology, formulation, damped, timestepper)
                for (formulation, damped, timestepper) in ((LinearDecay(), true, :AcousticRungeKutta3),
                                                          (TwoLevelDecay(large_scale_height = 2500, small_scale_height = 800), true, :MultirateInfinitesimalStep)),
                    λ_topology in (Bounded, Periodic), FT in (Float64, Float32)][:]
sphere_cases = exhaustive_tests() ? sphere_cases : sphere_cases[gpu_or_cpu([5], [1, 2, 3, 8])]

@testset "FusedHorizontalMomentumUpdate on a LatitudeLongitudeGrid [$FT, $(nameof(λ_topology)), $(nameof(typeof(formulation))), $timestepper]" for
        (FT, λ_topology, formulation, damped, timestepper) in sphere_cases

    grid, degree = fused_update_sphere(FT, λ_topology, formulation)
    kw = (; pairing = pairings.adjoint, ordering = CartesianVerticalMomentum(), damped, timestepper, degree)
    reference = ordering_model(FT, grid; kw...)
    for _ in 1:3
        time_step!(reference, 2)
    end
    b = snapshot(prognostic_state(reference))
    @test maximum(abs, b.ρw) > 0.1

    for (form, launch_configuration) in pairs(fused_updates)
        model = ordering_model(FT, grid; launch_configuration, kw...)
        # The column kernel is in use: a fallback to the point kernels fails here
        launch = model.timestepper.substepper.launch_configuration
        @test fused_update_columns(launch, grid) == (form !== :points)
        for _ in 1:3
            time_step!(model, 2)
        end
        a = snapshot(prognostic_state(model))
        report_difference("sphere, fused $form − default $FT", a, b)
        for n in keys(a)
            scale = n === :ρw ? maximum(abs, b.ρu) : maximum(abs, b[n])
            @test maximum(abs, a[n] .- b[n]) ≤ 1000 * eps(FT) * scale
        end
    end
end

@testset "FusedHorizontalMomentumUpdate arguments and fallbacks" begin
    @test FusedHorizontalMomentumUpdate().column_workgroup == (128, 1)
    @test FusedHorizontalMomentumUpdate().launch_configuration isa LaunchConfiguration
    @test isnothing(FusedHorizontalMomentumUpdate(columns = false).column_workgroup)
    @test_throws ArgumentError FusedHorizontalMomentumUpdate(workgroup = (128, 1, 1))
    @test_throws ArgumentError FusedHorizontalMomentumUpdate(launch_configuration = :fast)
    @test_throws ArgumentError FusedHorizontalMomentumUpdate(maximum_registers = 64.0)
    @test_throws ArgumentError FusedHorizontalMomentumUpdate(stage_folds = :all)
    @test FusedHorizontalMomentumUpdate().stage_folds == (tendency = true, damping = true)
    @test FusedHorizontalMomentumUpdate(stage_folds = false).stage_folds == (tendency = false, damping = false)

    # Other pairings and orderings take their own step, with the launch of the point kernels
    FT = Float64
    grid = ordering_grid(FT, bump)
    for (pairing, ordering) in ((pairings.default, CartesianVerticalMomentum()), (pairings.adjoint, TerrainRelativeFlux()))
        reference = ordering_model(FT, grid; pairing, ordering)
        fused = ordering_model(FT, grid; pairing, ordering, launch_configuration = fused_updates.columns)
        for _ in 1:2
            time_step!(reference, 2)
            time_step!(fused, 2)
        end
        a, b = snapshot(prognostic_state(fused)), snapshot(prognostic_state(reference))
        @test same_arithmetic(a, b, FT)
        @test isnothing(fused.timestepper.substepper.launch_configuration.storage)
    end

    # The column kernel takes two planes of new storage and no three-dimensional field
    model = ordering_model(FT, grid; pairing = pairings.adjoint, ordering = CartesianVerticalMomentum(),
                           launch_configuration = fused_updates.columns)
    storage = model.timestepper.substepper.launch_configuration.storage
    @test keys(storage) == (:ground, :damping)
    @test all(size(plane, 3) == 1 for plane in storage.ground)

    # The damping coefficient is folded when the linearization is refreshed, and lasts until the next refresh
    for timestepper in (:MultirateInfinitesimalStep, :AcousticRungeKutta3)
        model = ordering_model(FT, grid; pairing = pairings.adjoint, ordering = CartesianVerticalMomentum(), damped = true,
                               timestepper, launch_configuration = fused_updates.columns)
        s = model.timestepper.substepper
        fold = s.launch_configuration.storage.damping
        @test !fold.current
        time_step!(model, 2)
        @test fold.current
        Γ = map(F -> Array(interior(F)), fused_stage_damping(model.dynamics))
        @test all(F -> all(isfinite, F) && maximum(abs, F) > 0, Γ)
        prepare_fused_horizontal_momentum_update!(s.launch_configuration, s, model, FT(1))
        @test fold.current
        time_step!(model, 2)
        Γ′ = map(F -> Array(interior(F)), fused_stage_damping(model.dynamics))
        @test all(isfinite, Γ′.x) && (Γ′.x != Γ.x) # refreshed with the linearization of the new step
        refresh_linearization_basic_state!(s, model)
        @test !fold.current
    end
end

#####
##### The discrete acoustic invariant. With the transposed pairing (`AdjointPressureFlux`), forward
##### weight 1/2 and no damping, a substep of `CartesianVerticalMomentum` conserves
#####
#####   Ẽ = ½ UᵀM_uU + ½ WᵀM_wW + ½ pᵀM_cp / c² + (Δτ/2) pᵀ M_c A U + (θ Δτ²/2) (s G_z p)ᵀ M_w (s G_z p),
#####
##### with A = D_h − D_z B, exactly: the W–p part of the substep is the implicit midpoint rule, the
##### U–p part symplectic Euler. The last term belongs to the added mass of the column solve
##### (coefficient θ, slope s of the z-faces, vertical gradient G_z): the pressure the solve returns obeys
#####
#####   (I + θ Δτ² c² D_z s² D_zᵀ M) (p⁺ − pⁿ) = −Δτ c² A U⁺ − (Δτ/2) c² D_z (Wⁿ + W⁺),
#####
##### whose operator on the left is symmetric, so its product with pⁿ + p⁺ is the change of that
##### term. Measured on the substep kernels themselves, from random perturbations.
#####

function acoustic_invariant_model(pairing, ordering; three_dimensional, column_solve = SeparateColumnLaunches(),
                                  launch_configuration = nothing, sphere = false)
    FT = Float64
    Nx, Nz = 16, 8
    z = TerrainFollowingVerticalDiscretization([8000 * (k / Nz)^1.3 for k in 0:Nz]; formulation = LinearDecay())
    if sphere # a walled patch at 40°N, about 16 km × 8 km
        grid = LatitudeLongitudeGrid(CPU(), FT; size = (Nx, 8, Nz), halo = (4, 4, 4), longitude = (-0.08, 0.08),
                                     latitude = (39.96, 40.04), z, topology = (Bounded, Bounded, Bounded))
        materialize_terrain!(grid, (λ, φ) -> 500 + 250 * cospi(50λ) * cospi(50 * (φ - 40)))
    elseif three_dimensional
        grid = RectilinearGrid(CPU(), FT; size = (Nx, 8, Nz), halo = (4, 4, 4), x = (-8000, 8000), y = (-4000, 4000), z,
                               topology = (Periodic, Periodic, Bounded))
        materialize_terrain!(grid, (x, y) -> 500 + 250 * cospi(x / 2000) * cospi(y / 2000))
    else
        grid = RectilinearGrid(CPU(), FT; size = (Nx, Nz), halo = (4, 4), x = (-8000, 8000), z,
                               topology = (Periodic, Flat, Bounded))
        materialize_terrain!(grid, x -> 500 + 250 * cospi(x / 2000)) # a 4Δx wave
    end
    constants = ThermodynamicConstants(FT; gravitational_acceleration = 0)
    time_discretization = SplitExplicitTimeDiscretization(FT; substeps = 4, forward_weight = 0.5, damping = NoDivergenceDamping(),
                                                          substep_ordering = ordering, column_solve, launch_configuration)
    dynamics = CompressibleDynamics(time_discretization; terrain_discretization = pairing, base_pressure = 1e5,
                                    reference_state = nothing)
    model = AtmosphereModel(grid; dynamics, thermodynamic_constants = constants, advection = Centered(order = 2))
    set!(model; ρ = 1e5 / (dry_air_gas_constant(constants) * 300), θ = 300, enforce_mass_conservation = false)
    return model
end

# Reproducible grid-scale noise of unit variance: quadratic phases of an irrational number
noise(seed, dims...) = reshape([sqrt(2) * sinpi(2 * mod(seed * sqrt(2) + n^2 * (sqrt(5) - 1) / 2, 1)) for n in 1:prod(dims)], dims)

# A stage of substeps on a uniform state at rest: no slow tendencies, noise in the perturbations
function start_acoustic_stage!(model, Δτ)
    time_step!(model, Δτ) # builds the linearization of the uniform state
    s = model.timestepper.substepper
    foreach(G -> fill!(parent(G), 0), model.timestepper.Gⁿ)
    fill!(parent(s.slow_vertical_momentum_tendency), 0)
    fill!(parent(s.scaled_thermodynamic_tendency), 0)
    foreach(∂p -> fill!(parent(∂p), 0), s.stage_pressure_gradient)

    Nx, Ny, Nz = size(model.grid)
    θᴸ = Array(interior(s.linearization_potential_temperature))
    ρ′ = 1e-3 .* noise(1, Nx, Ny, Nz)
    interior(s.density_perturbation) .= ρ′
    interior(s.density_potential_temperature_perturbation) .= ρ′ .* θᴸ
    interior(s.previous_density_potential_temperature_perturbation) .= ρ′ .* θᴸ
    # Noise on the faces that move: all of them on a periodic direction, none of the walls
    u, v = interior(s.momentum_perturbation.u), interior(s.momentum_perturbation.v)
    fill!(parent(s.momentum_perturbation.u), 0)
    fill!(parent(s.momentum_perturbation.v), 0)
    is = size(u, 1) == Nx ? (1:Nx) : (2:Nx)
    js = size(v, 2) == Ny ? (1:Ny) : (2:Ny)
    view(u, is, :, :) .= 0.1 .* noise(2, length(is), Ny, Nz)
    Ny > 1 && (view(v, :, js, :) .= 0.1 .* noise(3, Nx, length(js), Nz))
    fill!(parent(s.momentum_perturbation.w), 0)
    interior(s.momentum_perturbation.w)[:, :, 2:Nz] .= 0.1 .* noise(4, Nx, Ny, Nz - 1)
    foreach(fill_halo_regions!, (s.density_perturbation, s.density_potential_temperature_perturbation,
                                 s.previous_density_potential_temperature_perturbation,
                                 s.momentum_perturbation.u, s.momentum_perturbation.v))

    advection = field_advection_scheme(model.advection, thermodynamic_density_name(model.formulation))
    stage = (; Δτ, δτᵐ⁺ = Δτ / 2, δτˢ⁻ = Δτ / 2, Gˢρᵡ = s.scaled_thermodynamic_tendency, U⁰ = model.timestepper.U⁰,
               forcing_interval = 4Δτ)
    factor_implicit_advection!(model, s, advection, Δτ)
    factor_vertical_solver!(s, model.grid, model.dynamics, model.thermodynamic_constants, stage.δτᵐ⁺)
    prepare_fused_horizontal_momentum_update!(s.launch_configuration, s, model, Δτ) # the zeroed tendencies, folded
    return stage, advection
end

# E and Ẽ. A U is read off the model's own predictor: without a vertical flux and slow tendencies,
# ρ′★ − ρ′ = −Δτ A U. The bottom face holds the wall momentum the recovery diagnoses, with the
# half cell it moves.
function acoustic_energies(model, stage, advection)
    grid = model.grid
    s = model.timestepper.substepper
    Nx, Ny, Nz = size(grid)
    ρu′, ρv′, ρw′ = s.momentum_perturbation

    probe = (; Δτ = stage.Δτ, δτˢ⁻ = zero(stage.Δτ), Gˢρᵡ = stage.Gˢρᵡ)
    stash = copy(parent(s.previous_density_potential_temperature_perturbation))
    launch_acoustic_predictors!(s, regional_substep_view(model), probe, advection)
    parent(s.previous_density_potential_temperature_perturbation) .= stash
    AU = -(Array(interior(s.density_predictor)) .- Array(interior(s.density_perturbation))) ./ stage.Δτ

    Vc = [Vᶜᶜᶜ(i, j, k, grid) for i in 1:Nx, j in 1:Ny, k in 1:Nz]
    Vu = [Vᶠᶜᶜ(i, j, k, grid) for i in 1:Nx, j in 1:Ny, k in 1:Nz]
    Vv = [Vᶜᶠᶜ(i, j, k, grid) for i in 1:Nx, j in 1:Ny, k in 1:Nz]
    Vw = [k == 1 ? Vc[i, j, 1] / 2 : k == Nz + 1 ? Vc[i, j, Nz] / 2 : Vᶜᶜᶠ(i, j, k, grid) for i in 1:Nx, j in 1:Ny, k in 1:Nz+1]

    U = Array(interior(ρu′))[1:Nx, :, :]
    V = Ny > 1 ? Array(interior(ρv′))[:, 1:Ny, :] : zeros(Nx, Ny, Nz)
    W = Array(interior(ρw′))
    for i in 1:Nx, j in 1:Ny
        W[i, j, 1] = acoustic_recovered_vertical_momentum(i, j, 1, grid, model.dynamics, 0.0, ρu′, ρv′, ρw′)
    end

    ρ₀ = mean(interior(model.dynamics.dry_density))
    Cᴸ = Array(interior(s.linearization_pressure_coefficient))
    θᴸ = Array(interior(s.linearization_potential_temperature))
    p′ = Cᴸ .* Array(interior(s.density_potential_temperature_perturbation))
    E = (sum(Vu .* U.^2) + sum(Vv .* V.^2) + sum(Vw .* W.^2) + sum(Vc .* p′.^2 ./ (Cᴸ .* θᴸ))) / 2ρ₀
    Ẽ = E + stage.Δτ / 2 * sum(Vc .* p′ .* AU) / ρ₀

    # The added mass of `CartesianVerticalMomentum`: θ Δτ² / 2 times the squared slope times the
    # squared vertical pressure gradient of the interior z-faces
    if substep_ordering(model.dynamics) isa CartesianVerticalMomentum
        squared_slope(i, j, k) = added_mass_ratio(i, j, k, grid, TerrainAddedMass(1.0, 0.0))
        ∂z_p′(i, j, k) = (p′[i, j, k] - p′[i, j, k-1]) / Δzᶜᶜᶠ(i, j, k, grid)
        sGp² = sum(Vw[i, j, k] * squared_slope(i, j, k) * ∂z_p′(i, j, k)^2 for i in 1:Nx, j in 1:Ny, k in 2:Nz)
        Ẽ += terrain_added_mass_coefficient * stage.Δτ^2 * sGp² / 2ρ₀
    end

    return E, Ẽ
end

function invariant_drift(pairing, ordering; three_dimensional, column_solve = SeparateColumnLaunches(), substeps = 100, Δτ = 1.0,
                         launch_configuration = nothing, sphere = false)
    model = acoustic_invariant_model(pairing, ordering; three_dimensional, column_solve, launch_configuration, sphere)
    stage, advection = start_acoustic_stage!(model, Δτ)
    E₀, Ẽ₀ = acoustic_energies(model, stage, advection)
    ΔE = ΔẼ = 0.0
    for _ in 1:substeps
        acoustic_substep!(model, model.timestepper.substepper, stage, advection, 2)
        E, Ẽ = acoustic_energies(model, stage, advection)
        ΔE = max(ΔE, abs(E / E₀ - 1))
        ΔẼ = max(ΔẼ, abs(Ẽ / Ẽ₀ - 1))
    end
    return ΔE, ΔẼ
end

if default_arch isa CPU || exhaustive_tests() # these models are on the CPU, or long to run

@testset "CartesianVerticalMomentum conserves a discrete acoustic energy with AdjointPressureFlux [3D = $three_dimensional]" for
        three_dimensional in test_sweep((true, false))

    drift = Dict((name, nameof(typeof(ordering))) => invariant_drift(pairings[name], ordering; three_dimensional)
                 for name in keys(pairings), ordering in (TerrainRelativeFlux(), CartesianVerticalMomentum()))

    for (key, (ΔE, ΔẼ)) in sort(collect(drift); by = first)
        @printf("    %-8s %-26s max |ΔE/E| %.3e   max |ΔẼ/Ẽ| %.3e\n", key..., ΔE, ΔẼ)
    end

    ΔE, ΔẼ = drift[(:adjoint, :CartesianVerticalMomentum)]
    @test ΔẼ < 1e-12
    @test ΔE > 1e-3 # E itself oscillates at the order of the Courant number: the invariant is Ẽ

    # The same with everything after the horizontal momentum update in one launch
    ΔE, ΔẼ = invariant_drift(pairings.adjoint, CartesianVerticalMomentum(); three_dimensional, column_solve = ThreeSweepColumn())
    @printf("    three-sweep column: max |ΔE/E| %.3e   max |ΔẼ/Ẽ| %.3e\n", ΔE, ΔẼ)
    @test ΔẼ < 1e-12

    # The same with the horizontal pressure force formed in the momentum update
    for (form, launch_configuration) in pairs(fused_updates)
        ΔE, ΔẼ = invariant_drift(pairings.adjoint, CartesianVerticalMomentum(); three_dimensional, launch_configuration)
        @printf("    fused momentum update, %s: max |ΔE/E| %.3e   max |ΔẼ/Ẽ| %.3e\n", form, ΔE, ΔẼ)
        @test ΔẼ < 1e-12
    end

    # Neither the default ordering nor the default pairing has the invariant
    @test drift[(:adjoint, :TerrainRelativeFlux)][2] > 1e-4
    @test drift[(:default, :CartesianVerticalMomentum)][2] > 1e-4
end

@testset "The discrete acoustic energy on a walled LatitudeLongitudeGrid, with FusedHorizontalMomentumUpdate" begin
    ΔE, ΔẼ = invariant_drift(pairings.adjoint, CartesianVerticalMomentum(); three_dimensional = true, sphere = true)
    @printf("    sphere, default launch: max |ΔE/E| %.3e   max |ΔẼ/Ẽ| %.3e\n", ΔE, ΔẼ)
    @test ΔẼ < 1e-12
    @test ΔE > 1e-3

    for (form, launch_configuration) in pairs(fused_updates)
        ΔE, ΔẼ = invariant_drift(pairings.adjoint, CartesianVerticalMomentum(); three_dimensional = true, sphere = true, launch_configuration)
        @printf("    sphere, fused momentum update, %s: max |ΔE/E| %.3e   max |ΔẼ/Ẽ| %.3e\n", form, ΔE, ΔẼ)
        @test ΔẼ < 1e-12
    end
end

# A resting, stratified atmosphere over a steep ridge with a pressure reference that carries only
# half of the stratification (as in terrain_following_split_explicit.jl)
@testset "Resting stratified atmosphere over a ridge with CartesianVerticalMomentum [$name]" for name in test_sweep((:adjoint, :default))
    g = 9.80665
    θ₀, N² = 300, 1e-4
    θ_initial(z) = θ₀ * exp(N² * z / g)
    θ_mismatched(z) = θ₀ * exp(N² * z / 2g)
    Nx, Nz = 50, 20
    L, H = 50e3, 20e3

    z_faces = TerrainFollowingVerticalDiscretization(collect(range(0, H, length=Nz+1));
                                                     formulation = TwoLevelDecay(large_scale_height = H / 2,
                                                                                 small_scale_height = H / 8))
    grid = RectilinearGrid(default_arch; size = (Nx, Nz), halo = (5, 5), x = (-L/2, L/2), z = z_faces,
                           topology = (Periodic, Flat, Bounded))
    materialize_terrain!(grid, x -> 1500 * exp(-(x / 2500)^2))

    function ridge_dynamics(θ_reference)
        time_discretization = SplitExplicitTimeDiscretization(acoustic_cfl = 0.5,
                                                              sponge = UpperSponge(damping_rate = 0.1, depth = H / 4),
                                                              substep_ordering = CartesianVerticalMomentum())
        return CompressibleDynamics(time_discretization; base_pressure = 1e5, terrain_discretization = pairings[name],
                                    reference_potential_temperature = θ_reference)
    end

    balanced = AtmosphereModel(grid; dynamics = ridge_dynamics(θ_initial), advection = WENO(order=5))
    model = AtmosphereModel(grid; dynamics = ridge_dynamics(θ_mismatched), advection = WENO(order=5))
    set!(model; ρ = balanced.dynamics.reference_state.density, θ = (x, z) -> θ_initial(z),
         enforce_mass_conservation = false)

    simulation = Simulation(model; Δt = 10, stop_time = 1800, verbose = false)
    run!(simulation)

    @printf("    resting ridge, %s: max |u| = %.3e m/s, max |w| = %.3e m/s\n", name,
            maximum(abs, interior(model.velocities.u)), maximum(abs, interior(model.velocities.w)))
    @test maximum(abs, interior(model.velocities.u)) < 0.1
end

end

# Steep ground with thin layers: slope 0.59 with slope Δx / Δz of 12.3 in the lowest layer, where the
# explicit loop between the horizontal momentum and the pressure is unstable at forward weight 0.65
# unless the column solve takes the terrain part of its stiffness (the added mass): without it the
# winds grow from rounding to hundreds of m/s, and the step fails, within 150 to 350 s.
@testset "The column solve takes an added mass over steep terrain alone" begin
    cartesian = CartesianVerticalMomentum()
    @test added_mass_slope_threshold(0.65) ≈ 0.15
    gentle(x, y) = 100 * exp(-(x^2 + y^2) / 2000^2) # slope 0.03 on this grid
    steep(x, y) = 1000 * exp(-(x^2 + y^2) / 2000^2) # slope 0.3
    @test isnothing(terrain_added_mass(ordering_grid(Float64, flat), cartesian, 0.65))
    @test isnothing(terrain_added_mass(ordering_grid(Float64, gentle), cartesian, 0.65))
    @test isnothing(terrain_added_mass(ordering_grid(Float64, steep), TerrainRelativeFlux(), 0.65))
    @test terrain_added_mass(ordering_grid(Float64, steep), cartesian, 0.65) == TerrainAddedMass(0.5 / 0.65^2, 1 - 0.65)
    # The centred weight has no off-centring to spare: every slope takes it, and flat ground has none to take
    @test terrain_added_mass(ordering_grid(Float64, gentle), cartesian, 0.5) == TerrainAddedMass(2.0, 0.5)
    @test isnothing(terrain_added_mass(ordering_grid(Float64, flat), cartesian, 0.5))
end

@testset "Resting stratified atmosphere over steep terrain with thin layers [$name]" for name in (:default, :adjoint)
    Nx, Nz, Lz = 64, 40, 20000
    z_faces = [Lz * (0.1 * s + 0.9 * s^2.5) for s in range(0, 1, length = Nz + 1)] # lowest layer 50 m
    z = TerrainFollowingVerticalDiscretization(z_faces; formulation = LinearDecay())
    grid = RectilinearGrid(default_arch; size = (Nx, Nz), halo = (5, 5), x = (-32000, 32000), z,
                           topology = (Periodic, Flat, Bounded))
    materialize_terrain!(grid, x -> 2500 / (1 + (x / 2500)^2))

    θ_stratified(z) = 300 * exp(1e-4 * z / 9.80665)
    time_discretization = SplitExplicitTimeDiscretization(acoustic_cfl = 0.5, forward_weight = 0.65,
                                                          substep_ordering = CartesianVerticalMomentum())
    dynamics = CompressibleDynamics(time_discretization; base_pressure = 1e5, terrain_discretization = pairings[name],
                                    reference_potential_temperature = θ_stratified)
    model = AtmosphereModel(grid; dynamics, advection = WENO(order = 5), timestepper = :MultirateInfinitesimalStep)
    set!(model; ρ = model.dynamics.reference_state.density, θ = (x, z) -> θ_stratified(z), enforce_mass_conservation = false)
    @test model.timestepper.substepper.added_mass isa TerrainAddedMass

    for _ in 1:10
        time_step!(model, 40)
    end

    u, w = maximum(abs, interior(model.velocities.u)), maximum(abs, interior(model.velocities.w))
    @printf("    steep resting ridge, %s: max |u| = %.3e m/s, max |w| = %.3e m/s after 400 s\n", name, u, w)
    @test u < 1e-10
    @test w < 1e-10
end

# The transposed pairing under the multirate infinitesimal step, in both orderings: the vertical
# momentum of the ground face stays the one the horizontal momentum implies, and the state converges
# to that of small steps, at second order with the centred weight and at first order with the
# default one. Without damping and sponge, whose strength per substep is fixed and so changes the
# problem with the step. `ConvexLinearMIS6` has a diagonal β and keeps no stage-entry force remainder;
# `SSPMIS43` recombines it, with the ground constraint of the pairing
# (`impose_ground_constraint_on_force_remainder!`). The remainder moves this state by 4e-5 of its
# change at most and its ground constraint by 2e-6, so the convergence covers that code and does not
# measure it.
@testset "AdjointPressureFlux with MultirateInfinitesimalStep over terrain [$coefficients, $(nameof(typeof(ordering))), forward weight $forward_weight]" for
        coefficients in (:ConvexLinearMIS6, :SSPMIS43), ordering in (TerrainRelativeFlux(), CartesianVerticalMomentum()),
        forward_weight in (0.5, 0.65)

    FT = Float64 # the errors of the smallest steps are below the rounding of Float32
    grid = ordering_grid(FT, bump)
    still = ZFaceField(grid)

    function advanced_state(Δt)
        model = ordering_model(FT, grid; pairing = pairings.adjoint, ordering, forward_weight, damped = false,
                               timestepper = :MultirateInfinitesimalStep, timestepper_kwargs = (; coefficients))
        @test isnothing(model.timestepper.step_start) == (coefficients === :ConvexLinearMIS6)
        start = snapshot(prognostic_state(model))
        for _ in 1:round(Int, 24 / Δt)
            time_step!(model, Δt)
        end
        ρu, ρv, ρw = model.momentum
        implied = @allowscalar [acoustic_recovered_vertical_momentum(i, j, 1, grid, model.dynamics, zero(FT), ρu, ρv, still)
                                for i in 1:grid.Nx, j in 1:grid.Ny]
        ground = Array(interior(ρw, :, :, 1))
        return snapshot(prognostic_state(model)), start, maximum(abs, ground .- implied), maximum(abs, implied)
    end

    reference, start, _, _ = advanced_state(1/16)
    errors = map((1, 1/2, 1/4)) do Δt
        state, _, ground_error, ground_scale = advanced_state(Δt)
        @test ground_scale > 0.1 # momentum crosses the slope
        @test ground_error < 100 * eps(FT) * ground_scale
        # relative to how far the state has moved
        error = maximum(maximum(abs, state[n] .- reference[n]) / maximum(abs, reference[n] .- start[n]) for n in (:ρθ, :ρu, :ρw))
        @printf("    APF, %s, %s, ω = %.2f, Δt = %.2f s: ground |ρw − implied| = %.2e of %.2e, error against Δt = 1/16 s: %.3e\n",
                coefficients, nameof(typeof(ordering)), forward_weight, Δt, ground_error, ground_scale, error)
        error
    end

    # Against a reference at Δt = 1/16 s, an error ∝ Δt falls 5 times from Δt = 1 s to 1/4 s, one ∝ Δt² 17 times
    @test errors[1] > errors[2] > errors[3]
    @test errors[1] / errors[3] > (forward_weight == 0.5 ? 12 : 3.5)
end
