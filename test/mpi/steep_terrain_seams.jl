#####
##### One of the cases that the MPI worker script `all_cases.jl` runs on several ranks.
#####
##### The acoustic substeps over terrain on a `Distributed` grid, compared with the same simulation on a
##### single (serial) grid, for every terrain discretization with one of the column solves each. The terrain
##### flux reads the horizontal momentum on the face past the interior, and the ground constraint of
##### `AdjointPressureFlux` iterates across the seams. Gentle ground crosses every seam, and a steep hill
##### stands on one rank: only that rank has slopes that need the added mass of the column solve, which all
##### ranks must take or leave together.
#####

module SteepTerrainSeams

using ..DistributedTestSetup

using Breeze
using Breeze.CompressibleEquations: AdjointPressureFlux, FusedHorizontalMomentumUpdate, SeparateColumnLaunches, TwoSweepColumn,
                                    ThreeSweepColumn, TerrainAddedMass, added_mass_slope_threshold, squared_slope_ccf
using Oceananigans
using Oceananigans: prognostic_fields
using Oceananigans.AbstractOperations: KernelFunctionOperation
using MPI
using Test

# Rounding differs between CPU and GPU, so the comparison with the serial CPU run is looser on GPU.
const rtol = use_gpu ? 1e-6 : 1e-8

const Lx, Ly, Lz = 10000, 10000, 5000
const forward_weight = 0.65

function terrain_grid(arch)
    Nx, Ny, Nz = 16, 16, 8
    z = TerrainFollowingVerticalDiscretization(collect(range(0, Lz, length=Nz+1)); formulation=LinearDecay())
    grid = RectilinearGrid(arch; size = (Nx, Ny, Nz), halo = (5, 5, 5),
                           x = (-Lx/2, Lx/2), y = (-Ly/2, Ly/2), z,
                           topology = (Periodic, Periodic, Bounded))

    hill(x, y) = 450 * exp(-((x - 2500)^2 + (y + 2500)^2) / 1000^2)
    swell(x, y) = 60 + 60 * sin(2π * x / Lx) * cos(2π * y / Ly)
    materialize_terrain!(grid, (x, y) -> hill(x, y) + swell(x, y))
    return grid
end

function terrain_model(arch, configuration; stop_iteration=3)
    (; terrain_discretization, vertical_update, horizontal_momentum_update) = configuration
    time_discretization = SplitExplicitTimeDiscretization(; substeps=6, forward_weight, vertical_update, horizontal_momentum_update)
    dynamics = CompressibleDynamics(time_discretization; terrain_discretization, reference_potential_temperature=300)
    model = AtmosphereModel(terrain_grid(arch); dynamics, advection=WENO(order=5))
    constants = model.thermodynamic_constants

    ρᵢ(x, y, z) = adiabatic_hydrostatic_density(z, 101325, 300, 1e5, constants)
    uᵢ(x, y, z) = 10 + sin(2π * y / Ly)
    vᵢ(x, y, z) = 5 + cos(2π * x / Lx)
    θᵢ(x, y, z) = 300 + 0.004 * z + 0.5 * exp(-(x^2 + y^2) / 1500^2)
    set!(model, ρ=ρᵢ, θ=θᵢ, u=uᵢ, v=vᵢ)

    simulation = Simulation(model; Δt=1, stop_iteration, verbose=false)
    run!(simulation)
    return model
end

const configurations = ((terrain_discretization = SlopeOutsideInterpolation(), vertical_update = SeparateColumnLaunches(), horizontal_momentum_update = nothing),
                        (terrain_discretization = SlopeInsideInterpolation(), vertical_update = TwoSweepColumn(), horizontal_momentum_update = nothing),
                        (terrain_discretization = AdjointPressureFlux(), vertical_update = ThreeSweepColumn(), horizontal_momentum_update = FusedHorizontalMomentumUpdate()))

serial_solution(configuration) = host_solution(prognostic_fields(terrain_model(CPU(), configuration)))

function test_configuration(configuration, layout, serial)
    name = nameof(typeof(configuration.terrain_discretization))
    column = nameof(typeof(configuration.vertical_update))
    @testset "Steep terrain seams, $name, $column on $(description(layout))" begin
        model = terrain_model(distributed_architecture(layout), configuration)

        # Every rank takes the added mass, and not every rank has the slopes that need it.
        squared_slope = Field(KernelFunctionOperation{Center, Center, Face}(squared_slope_ccf, model.grid))
        steep = sqrt(maximum(Array(interior(squared_slope)))) > added_mass_slope_threshold(forward_weight)
        steep_ranks = MPI.Allreduce(Int(steep), +, layout.communicator)
        @test 0 < steep_ranks < MPI.Comm_size(layout.communicator)
        @test model.timestepper.substepper.added_mass isa TerrainAddedMass

        distributed = global_solution(prognostic_fields(model))
        if is_root(layout)
            for field in keys(prognostic_fields(model))
                @test !any(isnan, distributed[field])
                @test distributed[field] ≈ serial[field] rtol=rtol
            end
        end
    end
end

end # module
