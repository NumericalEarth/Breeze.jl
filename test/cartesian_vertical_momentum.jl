include(joinpath(@__DIR__, "setup.jl"))

using Breeze
using Breeze.AtmosphereModels: field_advection_scheme, thermodynamic_density, thermodynamic_density_name
using Breeze.CompressibleEquations: AdjointPressureFlux, SeparateVerticalKernels, ThreeSweepColumn,
                                    ColumnLaunchSettings,
                                    prepare_column_momentum_update!, column_momentum_storage,
                                    substep_forces, refresh_linearization_basic_state!,
                                    acoustic_substep!, acoustic_recovered_vertical_momentum,
                                    factor_implicit_advection!, factor_vertical_solver!,
                                    launch_acoustic_predictors!, regional_substep_view,
                                    TerrainAddedMass, SteepTerrain, steep_terrain, added_mass_ratio,
                                    terrain_added_mass_coefficient,
                                    added_mass_slope_threshold
using Breeze.TerrainFollowingDiscretization: SlopeOutsideInterpolation, SlopeInsideInterpolation
using Breeze.Thermodynamics: dry_air_gas_constant
using Breeze.Utils: launch_with_register_limit!
using GPUArraysCore: @allowscalar
using Oceananigans
using Oceananigans: UpdateStateCallsite
using Oceananigans.Architectures: device
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Grids: topology
using Oceananigans.Operators: Vᶜᶜᶜ, Vᶠᶜᶜ, Vᶜᶠᶜ, Vᶜᶜᶠ, Δzᶜᶜᶠ
using Printf
using Statistics: mean
using Test

#####
##### Over terrain the substeps advance the Cartesian (ρw)′ with vertical forces only and take
##### the flux through the coordinate surfaces from the horizontal momentum the substep has already
##### advanced, for every terrain discretization and every column solve.
#####

const pairings = (default = SlopeOutsideInterpolation(), inside = SlopeInsideInterpolation(),
                  adjoint = AdjointPressureFlux())

function substep_grid(FT, hill; Nx = 8, Ny = 6, Nz = 6, bounded = false, terrain = true, Lx = 10000, Lz = 5000)
    lateral = bounded ? Bounded : Periodic
    z_faces = FT[Lz * (k / Nz)^1.3 for k in 0:Nz]
    z = terrain ? TerrainFollowingVerticalDiscretization(z_faces; formulation = LinearDecay()) : z_faces
    grid = RectilinearGrid(default_arch, FT; size = (Nx, Ny, Nz), halo = (5, 5, 5),
                           x = (-Lx/2, Lx/2), y = (-Lx/2, Lx/2), z, topology = (lateral, lateral, Bounded))
    terrain && materialize_terrain!(grid, hill)
    return grid
end

flat(x, y) = zero(x)
bump(x, y) = 400 * exp(-((x - 600)^2 + (y + 400)^2) / 2000^2)

function substep_model(FT, grid; pairing, vertical_update = SeparateVerticalKernels(), damped = true,
                        implicit_advection = false, timestepper = :AcousticRungeKutta3, moist = false,
                        forward_weight = 0.65, degree = 1, closure = nothing,
                        timestepper_kwargs = NamedTuple())
    damping = damped ? ThermalDivergenceDamping(coefficient = FT(0.1), damp_vertical = true) : NoDivergenceDamping()
    sponge = damped ? UpperSponge(damping_rate = 0.2, depth = 2000) : nothing
    time_discretization = SplitExplicitTimeDiscretization(FT; substeps = 6, damping, sponge,
                                                          vertical_update, forward_weight)
    dynamics = CompressibleDynamics(time_discretization; terrain_discretization = pairing,
                                    reference_potential_temperature = 300)
    # A cfl this small leaves part of the vertical advection to the implicit solve in most columns
    advection = implicit_advection ?
        WENO(FT; time_discretization = AdaptiveVerticallyImplicitDiscretization(FT; cfl = FT(1//1000))) : WENO(FT)

    bounded = topology(grid, 1) === Bounded
    if bounded
        ρʷ = FT(1.1)
        all_sides(value) = FieldBoundaryConditions(west  = ValueBoundaryCondition(value),
                                                   east  = ValueBoundaryCondition(value),
                                                   south = ValueBoundaryCondition(value),
                                                   north = ValueBoundaryCondition(value))
        ρu = FieldBoundaryConditions(west = NormalFlowBoundaryCondition(ρʷ * 10),
                                     east = NormalFlowBoundaryCondition(ρʷ * 10))
        ρv = FieldBoundaryConditions(south = NormalFlowBoundaryCondition(ρʷ * 5),
                                     north = NormalFlowBoundaryCondition(ρʷ * 5))
        boundary_conditions = (; ρu, ρv, ρᵈ = all_sides(ρʷ), ρθ = all_sides(ρʷ * 300))
    else
        boundary_conditions = NamedTuple()
    end

    microphysics = moist ? SaturationAdjustment(FT; equilibrium = WarmPhaseEquilibrium()) : nothing
    model = AtmosphereModel(grid; dynamics, advection, boundary_conditions,
                            timestepper, timestepper_kwargs, microphysics, closure)

    # `degree` is the length of a unit of the horizontal coordinates: 1 m, or about 1e5 m for degrees
    Lx, Lz = 10000 / degree, 5000
    θᵢ(x, y, z) = 300 + 0.01 * z / 1000 + 2 * exp(-((degree * x + 900)^2 + (degree * y - 700)^2 +
                                              (z - 1500)^2) / 1200^2)
    uᵢ(x, y, z) = 10 + sin(2π * x / Lx) * cos(2π * y / Lx)
    vᵢ(x, y, z) = 5 + cos(2π * x / Lx)
    wᵢ(x, y, z) = 2 * sin(π * z / Lz) * cos(2π * x / Lx)
    ρ = model.dynamics.reference_state.density
    θ, u, v, w = map(f -> on_slice(f, grid), (θᵢ, uᵢ, vᵢ, wᵢ))
    if moist
        set!(model; ρ, θ, u, v, w, qᵗ = on_slice((x, y, z) -> 0.02 * exp(-z / 2000), grid))
    else
        set!(model; ρ, θ, u, v, w)
    end

    return model
end

# A function of (x, y, z) on a slice, at the origin of the flat direction
on_slice(f, grid) = topology(grid, 1) === Flat ? (y, z) -> f(0, y, z) :
                    topology(grid, 2) === Flat ? (x, z) -> f(x, 0, z) : f

prognostic_state(model) = (ρᵈ = model.dynamics.dry_density,
                           ρθ = thermodynamic_density(model.formulation),
                           ρu = model.momentum.ρu, ρv = model.momentum.ρv, ρw = model.momentum.ρw)

snapshot(fields) = map(field -> Array(interior(field)), fields)

# Prints signed statistics of a − b, and returns the largest difference relative to the size of its field.
# ρw is small next to the rounding of the state, which has the size of ρu.
function report_difference(label, a::NamedTuple, b::NamedTuple)
    return maximum(keys(a)) do name
        δ = Float64.(a[name]) .- Float64.(b[name])
        scale = maximum(abs, name === :ρw ? b.ρu : b[name])
        @printf("    %-44s %-3s max %+.3e  min %+.3e  rms %.3e  bias %+.3e  (scale %.3e)\n",
                label, name, maximum(δ), minimum(δ), sqrt(mean(abs2, δ)), mean(δ), scale)
        maximum(abs, δ) / scale
    end
end

# Every model compiles its own kernels, which takes about a minute on a GPU: fewer cases run there.
gpu_or_cpu(gpu_cases, cpu_cases) = default_arch isa CPU ? cpu_cases : gpu_cases

total_mass(model) = @allowscalar sum(Array(interior(model.dynamics.dry_density)) .*
                                     [Vᶜᶜᶜ(i, j, k, model.grid)
                                      for i in 1:model.grid.Nx, j in 1:model.grid.Ny, k in 1:model.grid.Nz])

# One launch for the predictors, the implicit advection, the (ρw)′ solve and the recovery: the same
# equations with the (ρw)′ system factored from the lid down, so the results agree to rounding.
# `:flat` is a grid without terrain.
three_sweep_cases = [(FT, name, implicit_advection, bounded, true)
                     for bounded in (true, false), implicit_advection in (true, false),
                         name in (:adjoint, :default), FT in (Float64, Float32)][:]
flat_cases = [(FT, :flat, implicit_advection, bounded, damped)
              for FT in (Float32, Float64), damped in (true, false), implicit_advection in (true, false),
                  bounded in (true, false)][:]
if !exhaustive_tests() # `:inside` is added below, and `:default` is in the test of steep terrain
    three_sweep_cases = three_sweep_cases[gpu_or_cpu([1, 10], [10])]
    flat_cases = flat_cases[gpu_or_cpu([1], [1, 16])]
end
push!(three_sweep_cases, (Float64, :inside, true, true, true))

@testset "ThreeSweepColumn matches SeparateVerticalKernels [$FT, $name, \
          implicit advection = $implicit_advection, bounded = $bounded, \
          damped = $damped]" for
        (FT, name, implicit_advection, bounded, damped) in vcat(three_sweep_cases, flat_cases)

    grid = substep_grid(FT, bump; bounded, terrain = name !== :flat)
    kw = (; pairing = name === :flat ? pairings.default : pairings[name], implicit_advection, damped)
    vertical_update = name === :flat ? ThreeSweepColumn(workgroup = (3, 2), maximum_registers = 96) : ThreeSweepColumn()
    separate = substep_model(FT, grid; kw...)
    three_sweep = substep_model(FT, grid; vertical_update, kw...)

    for _ in 1:3
        time_step!(separate, 2)
        time_step!(three_sweep, 2)
    end

    a, b = snapshot(prognostic_state(three_sweep)), snapshot(prognostic_state(separate))
    if implicit_advection
        active = Array(three_sweep.timestepper.substepper.implicit_advection_solver.factors.β) .!= 1
        @test count(active) > length(active) / 4
        @test !all(active)
    end
    @test maximum(abs, a.ρw) > 0.1
    @test report_difference("three-sweep − separate $FT $name", a, b) < 1000 * eps(FT)
end

# Over terrain steeper than `added_mass_slope_threshold` the column solve takes an added mass
# (`bump`, of slope 0.12 on this grid, is below it at the default forward weight): the two solves still agree.
steep_bump(x, y) = 3 * bump(x, y)

@testset "Column solves agree with the added mass of steep terrain [$FT, $name, bounded = $bounded]" for
        (FT, name, bounded) in test_sweep([(Float64, :adjoint, true), (Float64, :default, false),
                                       (Float64, :inside, false), (Float32, :adjoint, false)];
                                          representatives = gpu_or_cpu(1, 2))

    grid = substep_grid(FT, steep_bump; bounded)
    kw = (; pairing = pairings[name], implicit_advection = true)
    separate = substep_model(FT, grid; vertical_update = SeparateVerticalKernels(), kw...)
    three_sweep = substep_model(FT, grid; vertical_update = ThreeSweepColumn(), kw...)
    @test all(model.timestepper.substepper.steep_terrain isa SteepTerrain for model in (separate, three_sweep))

    for _ in 1:3, model in (separate, three_sweep)
        time_step!(model, 2)
    end

    a, b = snapshot(prognostic_state(three_sweep)), snapshot(prognostic_state(separate))
    @test maximum(abs, b.ρw) > 0.1
    @test report_difference("steep three-sweep − separate $FT $name", a, b) < 1000 * eps(FT)
end

# More elements than a 32-bit index reaches
struct LongArray <: DenseArray{Float32, 3} end
Base.size(::LongArray) = (2^11, 2^11, 2^9)

@testset "Arrays with a shared layout read and write the same elements" begin
    CE = Breeze.CompressibleEquations
    grid = substep_grid(Float64, bump; bounded = true)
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
    @test !CE.have_same_layout(LongArray(), LongArray())
end

ground_sweep = [(FT, name, timestepper, moist)
                for (timestepper, moist) in ((:MultirateInfinitesimalStep, true), (:AcousticRungeKutta3, false)),
                    name in (:adjoint, :default, :inside), FT in (Float64, Float32)][:]
ground_sweep = exhaustive_tests() ? ground_sweep : ground_sweep[gpu_or_cpu([1], [1, 5, length(ground_sweep) - 2])]

@testset "No flow through the ground, and mass is conserved [$FT, $name, $timestepper, moist = $moist]" for
        (FT, name, timestepper, moist) in ground_sweep

    grid = substep_grid(FT, bump; bounded = name === :default && !moist)
    model = substep_model(FT, grid; pairing = pairings[name], timestepper, moist)

    M₀ = total_mass(model)
    for _ in 1:5
        time_step!(model, 2)
    end

    a = snapshot(prognostic_state(model))
    @test all(all(isfinite, x) for x in a)
    @test maximum(abs, a.ρw) > 0.1
    @test maximum(abs, interior(model.dynamics.contravariant_vertical_momentum)[:, :, 1]) ≤ 100 * eps(FT)
    if topology(grid, 1) === Periodic
        M = total_mass(model)
        @test M ≈ M₀ rtol = 100 * eps(FT)
    end
end

#####
##### `AdjointPressureFlux` forms the horizontal pressure force in the momentum update, with one thread
##### per column, and stores and constrains the bottom level alone. The operators are those of the
##### update with one thread per grid point, which other grids take.
#####

const two_level_decay = TwoLevelDecay(large_scale_height = 2500, small_scale_height = 800)
const column_update = AdjointPressureFlux(workgroup = (3, 2))
const point_update = AdjointPressureFlux(nothing, nothing)

function column_update_grid(FT, sides, formulation)
    Nx, Ny, Nz = 8, 6, 6
    z = TerrainFollowingVerticalDiscretization(FT[5000 * (k / Nz)^1.3 for k in 0:Nz]; formulation)
    TX, TY = sides
    if TY === Flat
        grid = RectilinearGrid(default_arch, FT; size = (Nx, Nz), halo = (5, 5), x = (-5000, 5000),
                               z, topology = (TX, Flat, Bounded))
        materialize_terrain!(grid, x -> bump(x, 0))
    elseif TX === Flat
        grid = RectilinearGrid(default_arch, FT; size = (Ny, Nz), halo = (5, 5), y = (-5000, 5000),
                               z, topology = (Flat, TY, Bounded))
        materialize_terrain!(grid, y -> bump(0, y))
    else
        grid = RectilinearGrid(default_arch, FT; size = (Nx, Ny, Nz), halo = (5, 5, 5),
                               x = (-5000, 5000), y = (-5000, 5000), z,
                               topology = (TX, TY, Bounded))
        materialize_terrain!(grid, bump)
    end
    return grid
end

column_update_cases = [(FT, sides, formulation, damped, timestepper)
                    for (formulation, damped, timestepper) in ((LinearDecay(), true, :AcousticRungeKutta3),
                                                              (two_level_decay, false, :MultirateInfinitesimalStep),
                                                              (two_level_decay, true, :AcousticRungeKutta3)),
                        sides in ((Periodic, Periodic), (Bounded, Bounded)), FT in (Float64, Float32)][:]
column_update_cases = exhaustive_tests() ? column_update_cases : column_update_cases[gpu_or_cpu([11], [1, 11])]

# Slices, where one direction has no edges
slice_cases = [(Float64, sides, formulation, true, :AcousticRungeKutta3)
               for sides in ((Flat, Periodic), (Periodic, Flat)),
                   formulation in (LinearDecay(), two_level_decay)][:]
column_update_cases = [column_update_cases; exhaustive_tests() ? slice_cases : slice_cases[gpu_or_cpu([1], [1, 4])]]

@testset "AdjointPressureFlux: column and point updates of the momentum agree \
          [$FT, $(join(nameof.(sides), ", ")), \
          $(nameof(typeof(formulation))), damped = $damped, $timestepper]" for
        (FT, sides, formulation, damped, timestepper) in column_update_cases

    grid = column_update_grid(FT, sides, formulation)
    kw = (; damped, timestepper)
    reference = substep_model(FT, grid; pairing = point_update, kw...)
    @test isnothing(column_momentum_storage(reference.dynamics))
    for _ in 1:3
        time_step!(reference, 2)
    end
    b = snapshot(prognostic_state(reference))
    @test maximum(abs, b.ρw) > 0.1

    model = substep_model(FT, grid; pairing = column_update, kw...)
    @test !isnothing(column_momentum_storage(model.dynamics))
    for _ in 1:3
        time_step!(model, 2)
    end
    a = snapshot(prognostic_state(model))
    @test report_difference("column − point $FT", a, b) ≤ 1000 * eps(FT)
end

# On a `LatitudeLongitudeGrid` the area of an edge over its volume is not the inverse spacing, and the column
# kernel must take what `adjoint_pressure_gradient` takes.
function column_update_sphere(FT, λ_topology, formulation)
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
                                                          (two_level_decay, true, :MultirateInfinitesimalStep)),
                    λ_topology in (Bounded, Periodic), FT in (Float64, Float32)][:]
sphere_cases = exhaustive_tests() ? sphere_cases : sphere_cases[gpu_or_cpu([5], [3, 6])]

@testset "AdjointPressureFlux: column and point updates on a LatitudeLongitudeGrid \
          [$FT, $(nameof(λ_topology)), $(nameof(typeof(formulation))), $timestepper]" for
        (FT, λ_topology, formulation, damped, timestepper) in sphere_cases

    grid, degree = column_update_sphere(FT, λ_topology, formulation)
    kw = (; damped, timestepper, degree)
    reference = substep_model(FT, grid; pairing = point_update, kw...)
    for _ in 1:3
        time_step!(reference, 2)
    end
    b = snapshot(prognostic_state(reference))
    @test maximum(abs, b.ρw) > 0.1

    model = substep_model(FT, grid; pairing = column_update, kw...)
    @test !isnothing(column_momentum_storage(model.dynamics))
    for _ in 1:3
        time_step!(model, 2)
    end
    a = snapshot(prognostic_state(model))
    @test report_difference("sphere, column − point $FT", a, b) ≤ 1000 * eps(FT)
end

@testset "Column launches, and the damping fold of the column update" begin
    @test ThreeSweepColumn().launch == ColumnLaunchSettings(workgroup = (128, 1), maximum_registers = nothing)
    @test AdjointPressureFlux().launch == ColumnLaunchSettings(workgroup = (128, 1), maximum_registers = 80)
    if default_arch isa GPU # the register cap comes from BreezeCUDAExt
        cap = which(launch_with_register_limit!, Tuple{typeof(device(default_arch)), Any, Tuple, Int})
        @test parentmodule(cap) !== parentmodule(launch_with_register_limit!)
    end
    @test_throws ArgumentError ThreeSweepColumn(workgroup = 16)
    @test_throws ArgumentError AdjointPressureFlux(workgroup = (128, 1, 1))
    @test_throws ArgumentError AdjointPressureFlux(maximum_registers = 64.0)
    @test_throws ArgumentError SplitExplicitTimeDiscretization(vertical_update = :three_sweep)

    FT = Float64
    grid = substep_grid(FT, bump)
    @test isnothing(column_momentum_storage(substep_model(FT, grid; pairing = pairings.default).dynamics))

    # The damping coefficient is folded when the linearization is refreshed, and lasts until the next refresh
    for timestepper in (:MultirateInfinitesimalStep, :AcousticRungeKutta3)
        model = substep_model(FT, grid; pairing = column_update, damped = true, timestepper)
        s = model.timestepper.substepper
        fold = column_momentum_storage(model.dynamics).damping
        @test !fold.current
        time_step!(model, 2)
        @test fold.current
        Γ = map(F -> Array(interior(F)), substep_forces(model.dynamics))
        @test all(F -> all(isfinite, F) && maximum(abs, F) > 0, Γ)
        prepare_column_momentum_update!(model.dynamics, s, model)
        @test fold.current
        time_step!(model, 2)
        Γ′ = map(F -> Array(interior(F)), substep_forces(model.dynamics))
        @test all(isfinite, Γ′.x) && (Γ′.x != Γ.x) # refreshed with the linearization of the new step
        refresh_linearization_basic_state!(s, model)
        @test !fold.current
    end
end

#####
##### The discrete acoustic invariant. With the transposed pairing (`AdjointPressureFlux`), forward
##### weight 1/2 and no damping, a substep over terrain conserves
#####
#####   Ẽ = ½ UᵀM_uU + ½ WᵀM_wW + ½ pᵀM_cp / c² + (Δτ/2) pᵀ M_c A U + (θ Δτ²/2) (s G_z p)ᵀ M_w (s G_z p),
#####
##### with A = D_h − D_z 𝒰, exactly: the W–p part of the substep is the implicit midpoint rule, the
##### U–p part symplectic Euler. The last term belongs to the added mass of the column solve
##### (coefficient θ, slope s of the z-faces, vertical gradient G_z): the pressure the solve returns obeys
#####
#####   (I + θ Δτ² c² D_z s² D_zᵀ M) (p⁺ − pⁿ) = −Δτ c² A U⁺ − (Δτ/2) c² D_z (Wⁿ + W⁺),
#####
##### whose operator on the left is symmetric, so its product with pⁿ + p⁺ is the change of that
##### term. Measured on the substep kernels themselves, from random perturbations.
#####

function acoustic_invariant_model(pairing; three_dimensional,
                                  vertical_update = SeparateVerticalKernels(), sphere = false)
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
    time_discretization = SplitExplicitTimeDiscretization(FT; substeps = 4, forward_weight = 0.5,
                                                          damping = NoDivergenceDamping(),
                                                          vertical_update)
    dynamics = CompressibleDynamics(time_discretization; terrain_discretization = pairing, base_pressure = 1e5,
                                    reference_state = nothing)
    model = AtmosphereModel(grid; dynamics, thermodynamic_constants = constants, advection = Centered(order = 2))
    set!(model; ρ = 1e5 / (dry_air_gas_constant(constants) * 300), θ = 300, enforce_mass_conservation = false)
    return model
end

# Reproducible grid-scale noise of unit variance: quadratic phases of an irrational number
noise(seed, dims...) = reshape([sqrt(2) * sinpi(2 * mod(seed * sqrt(2) + n^2 * (sqrt(5) - 1) / 2, 1))
                              for n in 1:prod(dims)], dims)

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
    prepare_column_momentum_update!(model.dynamics, s, model) # the zeroed tendencies, folded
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
    Vw = [k == 1 ? Vc[i, j, 1] / 2 : k == Nz + 1 ? Vc[i, j, Nz] / 2 : Vᶜᶜᶠ(i, j, k, grid)
          for i in 1:Nx, j in 1:Ny, k in 1:Nz+1]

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

    # The added mass: θ Δτ² / 2 times the squared slope times the squared vertical pressure gradient
    # of the interior z-faces
    squared_slope(i, j, k) = added_mass_ratio(i, j, k, grid, TerrainAddedMass(1.0, 1.0))
    ∂z_p′(i, j, k) = (p′[i, j, k] - p′[i, j, k-1]) / Δzᶜᶜᶠ(i, j, k, grid)
    sGp² = sum(Vw[i, j, k] * squared_slope(i, j, k) * ∂z_p′(i, j, k)^2 for i in 1:Nx, j in 1:Ny, k in 2:Nz)
    Ẽ += terrain_added_mass_coefficient * stage.Δτ^2 * sGp² / 2ρ₀

    return E, Ẽ
end

function invariant_drift(pairing; three_dimensional, vertical_update = SeparateVerticalKernels(),
                         substeps = 100, Δτ = 1.0,
                         sphere = false)
    model = acoustic_invariant_model(pairing; three_dimensional, vertical_update, sphere)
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

@testset "A substep over terrain conserves a discrete acoustic energy with AdjointPressureFlux \
          [3D = $three_dimensional]" for
        three_dimensional in test_sweep((true, false))

    drift = map(pairing -> invariant_drift(pairing; three_dimensional), pairings)
    for (name, (ΔE, ΔẼ)) in pairs(drift)
        @printf("    %-8s max |ΔE/E| %.3e   max |ΔẼ/Ẽ| %.3e\n", name, ΔE, ΔẼ)
    end

    ΔE, ΔẼ = drift.adjoint
    @test ΔẼ < 1e-12
    @test ΔE > 1e-3 # E itself oscillates at the order of the Courant number: the invariant is Ẽ

    # The same with everything after the horizontal momentum update in one launch
    ΔE, ΔẼ = invariant_drift(pairings.adjoint; three_dimensional, vertical_update = ThreeSweepColumn())
    @printf("    three-sweep column: max |ΔE/E| %.3e   max |ΔẼ/Ẽ| %.3e\n", ΔE, ΔẼ)
    @test ΔẼ < 1e-12

    # The same with one thread per grid point in the horizontal momentum update
    ΔE, ΔẼ = invariant_drift(point_update; three_dimensional)
    @printf("    point momentum update: max |ΔE/E| %.3e   max |ΔẼ/Ẽ| %.3e\n", ΔE, ΔẼ)
    @test ΔẼ < 1e-12

    # The pairings whose pressure gradient is not the transpose of the terrain flux do not have the invariant
    @test drift.default[2] > 1e-4
    @test drift.inside[2] > 1e-4
end

@testset "The discrete acoustic energy on a walled LatitudeLongitudeGrid [$name]" for
        (name, pairing) in test_sweep([:column_update => column_update, :point_update => point_update])

    ΔE, ΔẼ = invariant_drift(pairing; three_dimensional = true, sphere = true)
    @printf("    sphere, %s: max |ΔE/E| %.3e   max |ΔẼ/Ẽ| %.3e\n", name, ΔE, ΔẼ)
    @test ΔẼ < 1e-12
    @test ΔE > 1e-3
end

# A resting, stratified atmosphere over a steep ridge with a pressure reference that carries only
# half of the stratification (as in terrain_following_split_explicit.jl)
@testset "Resting stratified atmosphere over a ridge [$name]" for name in test_sweep((:adjoint, :inside, :default))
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
                                                              sponge = UpperSponge(damping_rate = 0.1, depth = H / 4))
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
    @test added_mass_slope_threshold(0.65) ≈ 0.15
    gentle(x, y) = 100 * exp(-(x^2 + y^2) / 2000^2) # slope 0.03 on this grid
    steep(x, y) = 1000 * exp(-(x^2 + y^2) / 2000^2) # slope 0.3
    @test isnothing(steep_terrain(substep_grid(Float64, flat), 0.65))
    @test isnothing(steep_terrain(substep_grid(Float64, gentle), 0.65))
    @test steep_terrain(substep_grid(Float64, steep), 0.65) isa SteepTerrain
    @test TerrainAddedMass(0.65) == TerrainAddedMass(0.5 / 0.65^2, 0.65)
    # The centred weight has no off-centring to spare: every slope takes it, and flat ground has none to take
    @test steep_terrain(substep_grid(Float64, gentle), 0.5) isa SteepTerrain
    @test TerrainAddedMass(0.5) == TerrainAddedMass(2.0, 0.5)
    @test isnothing(steep_terrain(substep_grid(Float64, flat), 0.5))
end

@testset "Resting stratified atmosphere over steep terrain with thin layers [$name]" for name in keys(pairings)
    Nx, Nz, Lz = 64, 40, 20000
    z_faces = [Lz * (0.1 * s + 0.9 * s^2.5) for s in range(0, 1, length = Nz + 1)] # lowest layer 50 m
    z = TerrainFollowingVerticalDiscretization(z_faces; formulation = LinearDecay())
    grid = RectilinearGrid(default_arch; size = (Nx, Nz), halo = (5, 5), x = (-32000, 32000), z,
                           topology = (Periodic, Flat, Bounded))
    materialize_terrain!(grid, x -> 2500 / (1 + (x / 2500)^2))

    θ_stratified(z) = 300 * exp(1e-4 * z / 9.80665)
    time_discretization = SplitExplicitTimeDiscretization(acoustic_cfl = 0.5, forward_weight = 0.65)
    dynamics = CompressibleDynamics(time_discretization; base_pressure = 1e5, terrain_discretization = pairings[name],
                                    reference_potential_temperature = θ_stratified)
    model = AtmosphereModel(grid; dynamics, advection = WENO(order = 5), timestepper = :MultirateInfinitesimalStep)
    set!(model; ρ = model.dynamics.reference_state.density, θ = (x, z) -> θ_stratified(z),
         enforce_mass_conservation = false)
    @test model.timestepper.substepper.steep_terrain isa SteepTerrain

    for _ in 1:10
        time_step!(model, 40)
    end

    u, w = maximum(abs, interior(model.velocities.u)), maximum(abs, interior(model.velocities.w))
    @printf("    steep resting ridge, %s: max |u| = %.3e m/s, max |w| = %.3e m/s after 400 s\n", name, u, w)
    @test u < 1e-10
    @test w < 1e-10
end

# The transposed pairing under the multirate infinitesimal step: the vertical
# momentum of the ground face stays the one the horizontal momentum implies, and the state converges
# to that of small steps, at second order with the centred weight and at first order with the
# default one. Without damping and sponge, whose strength per substep is fixed and so changes the
# problem with the step. `ConvexLinearMIS6` has a diagonal β and keeps no stage-entry force remainder;
# `SSPMIS43` recombines it, with the ground constraint of the pairing
# (`impose_ground_constraint_on_force_remainder!`). The remainder moves this state by 4e-5 of its
# change at most and its ground constraint by 2e-6, so the convergence covers that code and does not
# measure it.
@testset "AdjointPressureFlux with MultirateInfinitesimalStep over terrain \
          [$coefficients, forward weight $forward_weight]" for
        coefficients in (:ConvexLinearMIS6, :SSPMIS43), forward_weight in (0.5, 0.65)

    FT = Float64 # the errors of the smallest steps are below the rounding of Float32
    grid = substep_grid(FT, bump)
    still = ZFaceField(grid)

    function advanced_state(Δt)
        model = substep_model(FT, grid; pairing = pairings.adjoint, forward_weight, damped = false,
                               timestepper = :MultirateInfinitesimalStep, timestepper_kwargs = (; coefficients))
        @test isnothing(model.timestepper.step_start) == (coefficients === :ConvexLinearMIS6)
        start = snapshot(prognostic_state(model))
        for _ in 1:round(Int, 24 / Δt)
            time_step!(model, Δt)
        end
        ρu, ρv, ρw = model.momentum
        implied = @allowscalar [acoustic_recovered_vertical_momentum(i, j, 1, grid, model.dynamics, zero(FT),
                                                                       ρu, ρv, still)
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
        error = maximum(maximum(abs, state[n] .- reference[n]) / maximum(abs, reference[n] .- start[n])
                        for n in (:ρθ, :ρu, :ρw))
        @printf("    APF, %s, ω = %.2f, Δt = %.2f s: ground |ρw − implied| = %.2e of %.2e, \
                 error against Δt = 1/16 s: %.3e\n",
                coefficients, forward_weight, Δt, ground_error, ground_scale, error)
        error
    end

    # Against a reference at Δt = 1/16 s, an error ∝ Δt falls 5 times from Δt = 1 s to 1/4 s, one ∝ Δt² 17 times
    @test errors[1] > errors[2] > errors[3]
    @test errors[1] / errors[3] > (forward_weight == 0.5 ? 12 : 3.5)
end

#####
##### A TKE closure with a subgrid distribution keeps the momentum before its implicit solve in the storage of the
##### horizontal momentum tendencies. Over steep terrain too, the substeps must be done with the tendencies by then,
##### and nothing may read what the closure leaves there
#####

steep_bump(x, y) = 1000 * exp(-((x - 600)^2 + (y + 400)^2) / 2000^2)

@testset "TKE closure with a subgrid distribution over steep terrain, $timestepper" for
        timestepper in (:AcousticRungeKutta3, :MultirateInfinitesimalStep)
    function stepped_state(overwrite)
        model = substep_model(Float64, substep_grid(Float64, steep_bump); pairing = AdjointPressureFlux(),
                              vertical_update = ThreeSweepColumn(), timestepper, moist = true,
                              closure = SimplifiedHigherOrderClosure())
        set!(model; ρe = 0.5)
        @test model.timestepper.substepper.steep_terrain isa SteepTerrain

        # Right before every evaluation of the tendencies
        storage = (model.timestepper.Gⁿ.ρu, model.timestepper.Gⁿ.ρv)
        largest = Float64[]
        function visit_storage(model)
            push!(largest, maximum(abs, interior(storage[1])))
            overwrite && foreach(G -> fill!(parent(G), 1e10), storage)
            return nothing
        end
        callbacks = [Callback(visit_storage, IterationInterval(1); callsite = UpdateStateCallsite())]
        for _ in 1:3
            time_step!(model, 2; callbacks)
        end
        return snapshot(merge(prognostic_state(model), (; ρe = model.tracers.ρe))), largest
    end

    state, largest = stepped_state(false)
    @test all(field -> all(isfinite, field), state)
    @test last(largest) > 5 # the momentum, about 10 kg m⁻² s⁻¹, and not its tendency

    # A substep that took the momentum for its tendency would accelerate the wind by several m s⁻¹ every second
    @test maximum(state.ρu ./ state.ρᵈ) < 15

    overwritten_state, _ = stepped_state(true)
    @test overwritten_state == state
end
