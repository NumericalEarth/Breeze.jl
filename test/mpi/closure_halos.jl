#####
##### One of the cases that the MPI worker script `all_cases.jl` runs on several ranks.
#####
##### Runs a cloudy boundary layer with `SimplifiedHigherOrderClosure` on a `Distributed` grid. The diffusivities next to a
##### rank boundary are computed in the halos, not exchanged, so that everything they read must be evaluated there too. The
##### reconstructed global solution is compared against the same simulation run on a single (serial) grid.
#####

module ClosureHalos

using ..DistributedTestSetup

using Breeze
using Oceananigans
using Oceananigans: prognostic_fields
using Test

# Rounding differs between CPU and GPU, so the comparison with the serial CPU run is looser on GPU.
const rtol = use_gpu ? 1e-6 : 1e-8

function cloudy_boundary_layer(arch)
    grid = RectilinearGrid(arch; size = (16, 16, 24), halo = (5, 5, 5), x = (0, 32000), y = (0, 32000), z = (0, 2400),
                           topology = (Periodic, Periodic, Bounded))
    reference_state = ReferenceState(grid, ThermodynamicConstants(); base_pressure = 101500, potential_temperature = 299)
    flux(J) = FieldBoundaryConditions(bottom = FluxBoundaryCondition(J))
    model = AtmosphereModel(grid; dynamics = AnelasticDynamics(reference_state), closure = SimplifiedHigherOrderClosure(),
                            microphysics = SaturationAdjustment(equilibrium = WarmPhaseEquilibrium()), advection = WENO(order = 5),
                            boundary_conditions = (ρθ = flux(1e-2), ρqᵗ = flux(6e-5)))
    δ(x, y) = sin(2π * x / 32000 + 1) * sin(4π * y / 32000 + 2)
    set!(model; θ = (x, y, z) -> 298.7 + 3.6e-3 * max(z - 520, 0) + 0.2 * δ(x, y),
                qᵗ = (x, y, z) -> 1.7e-2 * exp(-z / 6000) * (1 + 0.05 * δ(x, y)), u = (x, y, z) -> -8 + 2e-3 * z,
                ρe = (x, y, z) -> 0.6 * exp(-z / 500))
    foreach(_ -> time_step!(model, 10), 1:20)
    return model
end

const configurations = ((; name = "SimplifiedHigherOrderClosure"),)

function serial_solution(configuration)
    model = cloudy_boundary_layer(CPU())
    maximum(model.closure_fields.subgrid_cloud.cloud.aᶜ) > 0 || error("The case has no cloud, so that it does not test the distribution")
    return host_solution(prognostic_fields(model))
end

function test_configuration(configuration, layout, serial)
    @testset "$(configuration.name) on $(description(layout))" begin
        model = cloudy_boundary_layer(distributed_architecture(layout))
        distributed = global_solution(prognostic_fields(model))
        if is_root(layout)
            for name in keys(prognostic_fields(model))
                @testset "$name" begin
                    @test all(isfinite, distributed[name])
                    @test distributed[name] ≈ serial[name] rtol=rtol atol=1e-12
                end
            end
        end
    end
end

end # module
