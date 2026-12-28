#####
##### One of the cases that the MPI worker script `all_cases.jl` runs on several ranks.
#####
##### Runs a terrain-following, split-explicit `CompressibleDynamics` case with WENO momentum
##### advection and a turbulence closure on a `Distributed` grid, and compares the reconstructed
##### global solution with the same simulation on a single (serial) grid. Values read across a seam
##### between ranks that are neither computed nor exchanged make the two runs differ there:
##### momentum tendencies on the face past the interior (read by the terrain slow vertical-momentum
##### tendency), the bottom and top flux boundary conditions on that face, and closure fields in the
##### halos (read by the closure fluxes).
#####

module TerrainSeams

using ..DistributedTestSetup

using Breeze
using Breeze.BoundaryConditions: BulkDrag, BulkSensibleHeatFlux, BulkVaporFlux
using Oceananigans
using Oceananigans: prognostic_fields
using Test

# Rounding differs between CPU and GPU, so the comparison with the serial CPU run is looser on GPU.
const rtol = use_gpu ? 1e-6 : 1e-8

const Lx, Ly, Lz = 10000, 10000, 5000

function terrain_grid(arch)
    Nx, Ny, Nz = 16, 16, 8
    z = TerrainFollowingVerticalDiscretization(collect(range(0, Lz, length=Nz+1)); formulation=LinearDecay())
    grid = RectilinearGrid(arch; size = (Nx, Ny, Nz), halo = (5, 5, 5),
                           x = (-Lx/2, Lx/2), y = (-Ly/2, Ly/2), z,
                           topology = (Periodic, Periodic, Bounded))

    # Off-center and anisotropic, so the slopes differ on every seam
    materialize_terrain!(grid, (x, y) -> 400 * exp(-((x - 1000)^2 + (y + 500)^2 / 2) / 2000^2))
    return grid
end

terrain_dynamics() = CompressibleDynamics(SplitExplicitTimeDiscretization(substeps=6);
                                          reference_potential_temperature = 300)

function terrain_simulation(arch, closure; stop_iteration=3, boundary_conditions=NamedTuple())
    grid = terrain_grid(arch)
    model = AtmosphereModel(grid; dynamics=terrain_dynamics(), closure, advection=WENO(order=5), boundary_conditions)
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

# Spatially varying bulk and explicit vertical boundary fluxes, which a vertically implicit closure
# defers to the post-loop implicit solve: seam face N + 1 is solved as face 1 on the neighboring rank
# and exchanged by `fill_horizontal_velocity_halos!`.
Tˢ_seam(x, y, t) = 302 + 2 * sin(2π * x / Lx) * cos(2π * y / Ly)
deferred_seam_bcs() = (; ρu  = FieldBoundaryConditions(bottom=BulkDrag(coefficient=5e-3, surface_temperature=Tˢ_seam),
                                                       top=FluxBoundaryCondition(ρu_flux)),
                         ρv  = FieldBoundaryConditions(bottom=BulkDrag(coefficient=5e-3, surface_temperature=Tˢ_seam),
                                                       top=FluxBoundaryCondition(ρv_flux)),
                         ρE  = FieldBoundaryConditions(bottom=BulkSensibleHeatFlux(coefficient=5e-3, surface_temperature=Tˢ_seam)),
                         ρqᵗ = FieldBoundaryConditions(bottom=BulkVaporFlux(coefficient=5e-3, surface_temperature=Tˢ_seam)))

# A closure run with the deferred vertical boundary fluxes
struct WithDeferredFluxes{C}
    closure :: C
end

# The closures, and, last, the constructor error, which steps nothing
const configurations = (nothing, SmagorinskyLilly(), TKEBasedTurbulenceClosure(),
                        WithDeferredFluxes(TKEBasedTurbulenceClosure()), :halo_too_small)

# The case without a closure also carries the bottom momentum fluxes.
seam_boundary_conditions(closure) = isnothing(closure) ? momentum_flux_bcs() : NamedTuple()
seam_boundary_conditions(::WithDeferredFluxes) = deferred_seam_bcs()

model_closure(closure) = closure
model_closure(configuration::WithDeferredFluxes) = configuration.closure

configuration_name(closure) = nameof(typeof(closure))
configuration_name(configuration::WithDeferredFluxes) = "$(configuration_name(configuration.closure)) and deferred vertical fluxes"

terrain_model(arch, configuration) =
    terrain_simulation(arch, model_closure(configuration); boundary_conditions = seam_boundary_conditions(configuration))

serial_solution(closure) = host_solution(prognostic_fields(terrain_model(CPU(), closure)))
serial_solution(::Symbol) = Solution()

function test_configuration(closure, layout, serial)
    @testset "Terrain seams with $(configuration_name(closure)) on $(description(layout))" begin
        model = terrain_model(distributed_architecture(layout), closure)
        @test model.clock.iteration == 3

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
