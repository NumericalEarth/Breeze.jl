#####
##### One of the cases that the MPI worker script `all_cases.jl` runs on several ranks.
#####
##### Runs a terrain-following, split-explicit `CompressibleDynamics` case with WENO momentum
##### advection and a turbulence closure on a `Distributed` grid, and compares the reconstructed
##### global solution with the same simulation on a single (serial) grid. Values read across a seam
##### between ranks that are neither computed nor exchanged make the two runs differ there:
##### the horizontal momentum on the face past the interior (read by the terrain flux), the bottom
##### and top flux boundary conditions on that face, and closure fields in the halos (read by the
##### closure fluxes).
#####
##### Every terrain discretization also runs over steep terrain, with one of the column solves each: the
##### ground constraint of `AdjointPressureFlux` iterates across the seams, and all ranks must take or leave
##### the added mass of the column solve together.
#####

module TerrainSeams

using ..DistributedTestSetup

using Breeze
using Breeze.CompressibleEquations: AdjointPressureFlux, SeparateVerticalKernels,
                                    ThreeSweepColumn, SteepTerrain, added_mass_slope_threshold, squared_slope_ccf
using Oceananigans
using Oceananigans: prognostic_fields
using Oceananigans.DistributedComputations: reconstruct_global_grid
using Oceananigans.AbstractOperations: KernelFunctionOperation
using MPI
using Test

# Rounding differs between CPU and GPU, so the comparison with the serial CPU run is looser on GPU.
const rtol = use_gpu ? 1e-6 : 1e-8

const Lx, Ly, Lz = 10000, 10000, 5000

# Off-center and anisotropic, so the slopes differ on every seam
hill(x, y) = 400 * exp(-((x - 1000)^2 + (y + 500)^2 / 2) / 2000^2)

# Gentle ground across every seam, and a steep hill on one rank
steep_hill(x, y) = 450 * exp(-((x - 2500)^2 + (y + 2500)^2) / 1000^2) + 60 + 60 * sin(2π * x / Lx) * cos(2π * y / Ly)

function terrain_grid(arch, topography=hill)
    Nx, Ny, Nz = 16, 16, 8
    z = TerrainFollowingVerticalDiscretization(collect(range(0, Lz, length=Nz+1)); formulation=LinearDecay())
    grid = RectilinearGrid(arch; size = (Nx, Ny, Nz), halo = (5, 5, 5),
                           x = (-Lx/2, Lx/2), y = (-Ly/2, Ly/2), z,
                           topology = (Periodic, Periodic, Bounded))

    materialize_terrain!(grid, topography)
    return grid
end

terrain_dynamics(terrain_discretization=SlopeOutsideInterpolation(); options...) =
    CompressibleDynamics(SplitExplicitTimeDiscretization(; substeps=6, options...); terrain_discretization,
                         reference_potential_temperature = 300)

function terrain_simulation(arch, closure; stop_iteration=3, boundary_conditions=NamedTuple(),
                            topography=hill, dynamics=terrain_dynamics())
    grid = terrain_grid(arch, topography)
    model = AtmosphereModel(grid; dynamics, closure, advection=WENO(order=5), boundary_conditions)
    constants = model.thermodynamic_constants

    ρᵢ(x, y, z) = adiabatic_hydrostatic_density(z, 101325, 300, 1e5, constants)
    uᵢ(x, y, z) = 10 + sin(2π * y / Ly)
    vᵢ(x, y, z) = 5 + cos(2π * x / Lx)
    θᵢ(x, y, z) = 300 + 0.004 * z + 0.5 * exp(-(x^2 + y^2) / 1500^2)
    set!(model, ρ=ρᵢ, θ=θᵢ, u=uᵢ, v=vᵢ)

    if :ρe in keys(model.tracers)
        eᵢ(x, y, z) = 0.5 + 0.4 * sin(2π * x / Lx) * cos(2π * y / Ly)
        set!(model, ρe = (x, y, z) -> ρᵢ(x, y, z) * eᵢ(x, y, z))
    end

    simulation = Simulation(model; Δt=1, stop_iteration, verbose=false)
    run!(simulation)
    return model
end

# Bottom momentum fluxes that vary in x and y, so each seam face carries its own flux. The face past
# the interior on a seam is computed locally, so its flux boundary conditions must be added there too.
ρu_flux(x, y, t) = -(1 + sin(2π * x / Lx) * cos(2π * y / Ly) / 2) / 2
ρv_flux(x, y, t) = -(1 + cos(2π * x / Lx) * sin(2π * y / Ly) / 2) / 4
momentum_flux_bcs() = (; ρu = FieldBoundaryConditions(bottom=FluxBoundaryCondition(ρu_flux)),
                         ρv = FieldBoundaryConditions(bottom=FluxBoundaryCondition(ρv_flux)))

const steep_configurations =
    ((SlopeOutsideInterpolation(), SeparateVerticalKernels()),
     (SlopeInsideInterpolation(), ThreeSweepColumn()),
     (AdjointPressureFlux(), ThreeSweepColumn()))

# The closures, the discretizations over steep terrain, and, last, the constructor error, which steps nothing
const configurations = (nothing, SmagorinskyLilly(), TKEBasedTurbulenceClosure(; subgrid_distribution=nothing), steep_configurations...,
                       :halo_too_small)

# The case without a closure also carries the bottom momentum fluxes.
seam_boundary_conditions(closure) = isnothing(closure) ? momentum_flux_bcs() : NamedTuple()

terrain_model(arch, closure) = terrain_simulation(arch, closure; boundary_conditions = seam_boundary_conditions(closure))

const forward_weight = 0.65

function terrain_model(arch, (terrain_discretization, vertical_update)::Tuple)
    dynamics = terrain_dynamics(terrain_discretization; forward_weight, vertical_update)
    return terrain_simulation(arch, nothing; topography = steep_hill, dynamics)
end

serial_solution(closure) = host_solution(prognostic_fields(terrain_model(CPU(), closure)))
serial_solution(::Symbol) = Solution()

# Every rank takes the added mass, and not every rank has the slopes that need it.
test_added_mass(model, closure, layout) = nothing

function test_added_mass(model, ::Tuple, layout)
    squared_slope = Field(KernelFunctionOperation{Center, Center, Face}(squared_slope_ccf, model.grid))
    steep = sqrt(maximum(Array(interior(squared_slope)))) > added_mass_slope_threshold(forward_weight)
    steep_ranks = MPI.Allreduce(Int(steep), +, layout.communicator)
    @test 0 < steep_ranks < MPI.Comm_size(layout.communicator)
    @test model.timestepper.substepper.steep_terrain isa SteepTerrain
    return nothing
end

configuration_name(closure) = nameof(typeof(closure))
configuration_name(steep::Tuple) = join((nameof(typeof(option)) for option in steep), ", ") * " over steep terrain"

function test_configuration(configuration, layout, serial)
    @testset "Terrain seams with $(configuration_name(configuration)) on $(description(layout))" begin
        model = terrain_model(distributed_architecture(layout), configuration)
        @test model.clock.iteration == 3
        test_added_mass(model, configuration, layout)

        # Gathering a field also reconstructs its grid. Check the terrain itself,
        # including the exterior halos and the slopes at the old rank boundaries.
        if isnothing(configuration)
            terrain = reconstruct_global_grid(model.grid).z.formulation
            if is_root(layout)
                reference = terrain_grid(CPU()).z.formulation
                for name in (:h, :∂x_h, :∂y_h)
                    actual, expected = getproperty(terrain, name), getproperty(reference, name)
                    @test axes(actual) == axes(expected)
                    @test Array(parent(actual)) ≈ parent(expected) rtol=rtol
                end
            end
        end

        distributed = global_solution(prognostic_fields(model))
        if is_root(layout)
            for name in keys(prognostic_fields(model))
                @test !any(isnan, distributed[name])
                @info "$(name): max difference $(maximum(abs, distributed[name] .- serial[name]))"
                @test distributed[name] ≈ serial[name] rtol=rtol
            end
        end
    end
end

# WENO(order=9) fits a halo of 5 in the interior, but not at face N + 1 on a seam between ranks.
function test_configuration(::Symbol, layout, serial)
    @testset "Terrain halo too small for seams on $(description(layout))" begin
        grid = terrain_grid(distributed_architecture(layout))
        @test_throws ArgumentError AtmosphereModel(grid; dynamics=terrain_dynamics(), advection=WENO(order=9))
    end
end

end # module
