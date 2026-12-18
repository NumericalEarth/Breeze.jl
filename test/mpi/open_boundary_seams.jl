#####
##### One of the cases that the MPI worker script `all_cases.jl` runs on several ranks.
#####
##### Runs a cloudy, split-explicit `CompressibleDynamics` case with prescribed normal flow on every
##### lateral side on a `Distributed` grid, and compares the reconstructed global solution with the
##### same simulation on a single (serial) grid. A seam between ranks reaches the lateral boundaries,
##### where the acoustic loop zeroes the wall-normal momentum perturbations and relaxes the outermost
##### cells toward the prescribed flow; both must act on a rank as they do on the serial grid. The
##### moisture is what reads the loop's integrated mass flux: the transport velocities and, with
##### condensate, the moisture content of the loop's pressure.
#####

module OpenBoundarySeams

using ..DistributedTestSetup

using Breeze
using Oceananigans
using Oceananigans: prognostic_fields
using Test

function open_boundary_simulation(arch; stop_iteration=1)
    Nx, Ny, Nz = 16, 16, 8
    Lx, Ly, Lz = 10000, 10000, 5000

    grid = RectilinearGrid(arch; size = (Nx, Ny, Nz), halo = (5, 5, 5),
                           x = (0, Lx), y = (0, Ly), z = (0, Lz),
                           topology = (Bounded, Bounded, Bounded))

    # Inflow through the west and south sides, outflow through the east and north sides
    ρU, ρV = 12, 6
    boundary_conditions = (ρu = FieldBoundaryConditions(west = NormalFlowBoundaryCondition(ρU),
                                                        east = NormalFlowBoundaryCondition(ρU)),
                           ρv = FieldBoundaryConditions(south = NormalFlowBoundaryCondition(ρV),
                                                        north = NormalFlowBoundaryCondition(ρV)))

    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(substeps=6);
                                    reference_potential_temperature = 300)
    microphysics = SaturationAdjustment(equilibrium=WarmPhaseEquilibrium())
    model = AtmosphereModel(grid; dynamics, microphysics, boundary_conditions, advection=WENO(order=5))
    constants = model.thermodynamic_constants

    # Off-center, so the perturbation differs on every seam
    ρᵢ(x, y, z) = adiabatic_hydrostatic_density(z, 101325, 300, 1e5, constants)
    θᵢ(x, y, z) = 300 + 0.5 * exp(-((x - 4000)^2 + (y - 6000)^2) / 1500^2)
    qᵢ(x, y, z) = 0.012 * exp(-z / 3000) # saturated aloft, so the case is cloudy
    set!(model, ρ=ρᵢ, θ=θᵢ, qᵗ=qᵢ, u=10, v=5)

    simulation = Simulation(model; Δt=1, stop_iteration, verbose=false)
    run!(simulation)
    return model
end

const configurations = (nothing,) # only one

function serial_solution(::Nothing)
    model = open_boundary_simulation(child_architecture)
    return host_solution((; prognostic_fields(model)..., qˡ = model.microphysical_fields.qˡ))
end

function test_configuration(::Nothing, layout, serial)
    @testset "Open-boundary seams on $(description(layout))" begin
        model = open_boundary_simulation(distributed_architecture(layout))
        @test model.clock.iteration == 1

        distributed = global_solution(prognostic_fields(model))
        if is_root(layout)
            @test maximum(serial[:qˡ]) > 0
            for name in keys(prognostic_fields(model))
                @test !any(isnan, distributed[name])
                @info "$(name): max difference $(maximum(abs, distributed[name] .- serial[name]))"
                @test distributed[name] ≈ serial[name] rtol=1e-8
            end
        end
    end
end

end # module
