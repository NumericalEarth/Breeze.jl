#####
##### One of the cases that the MPI worker script `all_cases.jl` runs on several ranks.
#####
##### Runs the acoustic wave setup of `examples/acoustic_wave.jl` (a Gaussian density pulse in a
##### log-layer wind shear, with `CompressibleDynamics`, explicit and split-explicit), extended to three
##### dimensions so it can be partitioned in both x and y, on a `Distributed` grid. The reconstructed global solution is
##### compared against the same simulation run on a single (serial) grid.
#####

module AcousticWave

using ..DistributedTestSetup

using Breeze
using Oceananigans
using Oceananigans.DistributedComputations: Distributed
using Test

# Rounding differs between CPU and GPU, so the comparison with the serial CPU run is looser on GPU.
const rtol = use_gpu ? 1e-6 : 1e-8

function acoustic_wave_simulation(arch, time_discretization; stop_iteration=10)
    Nx, Ny, Nz = 32, 32, 16
    Lx, Ly, Lz = 500, 500, 200  # (m)

    grid = RectilinearGrid(arch; size = (Nx, Ny, Nz),
                           x = (-Lx/2, Lx/2), y = (-Ly/2, Ly/2), z = (0, Lz),
                           topology = (Periodic, Periodic, Bounded))

    model = AtmosphereModel(grid; dynamics = CompressibleDynamics(time_discretization; reference_state = nothing))
    constants = model.thermodynamic_constants

    θ₀ = 300      # Reference potential temperature (K)
    p₀ = 101325   # Surface pressure (Pa)
    pˢᵗ = 1e5     # Standard pressure (Pa)

    Rᵈ = constants.molar_gas_constant / constants.dry_air.molar_mass
    cᵖᵈ = constants.dry_air.heat_capacity
    γ = cᵖᵈ / (cᵖᵈ - Rᵈ)
    cᵃᶜ = sqrt(γ * Rᵈ * θ₀)

    # Log-law wind profile of the atmospheric surface layer
    U₀ = 20 # Surface velocity (m/s)
    ℓ = 1   # Roughness length (m)
    Uᵢ(z) = U₀ * log((z + ℓ) / ℓ)

    # Gaussian density pulse on top of the hydrostatic background
    δρ = 0.01    # Density perturbation amplitude (kg/m³)
    σ = 20       # Pulse width (m)
    gaussian(x, y, z) = exp(-(x^2 + y^2 + z^2) / 2σ^2)

    ρᵢ(x, y, z) = adiabatic_hydrostatic_density(z, p₀, θ₀, pˢᵗ, constants) + δρ * gaussian(x, y, z)
    uᵢ(x, y, z) = Uᵢ(z)

    set!(model, ρ=ρᵢ, θ=θ₀, u=uᵢ)

    Δx, Δz = Lx / Nx, Lz / Nz
    Δt = 0.5 * min(Δx, Δz) / (cᵃᶜ + Uᵢ(Lz))

    simulation = Simulation(model; Δt, stop_iteration, verbose=false)
    run!(simulation)
    return model
end

# Explicit time stepping, which no other distributed test steps; the split-explicit core is compared
# with the serial one in `tracer_transport.jl`, `terrain_seams.jl` and `open_boundary_seams.jl`.
const configurations = (ExplicitTimeStepping(),)

compared_fields(model) = (; model.momentum..., ρᵈ = model.dynamics.dry_density)

serial_solution(time_discretization) = host_solution(compared_fields(acoustic_wave_simulation(CPU(), time_discretization)))

function test_configuration(time_discretization, layout, serial)
    @testset "Acoustic wave with $(nameof(typeof(time_discretization))) on $(description(layout))" begin
        model = acoustic_wave_simulation(distributed_architecture(layout), time_discretization)
        @test model.clock.iteration == 10
        @test model.grid.architecture isa Distributed

        distributed = global_solution(compared_fields(model))
        if is_root(layout)
            for name in (:ρu, :ρv, :ρw, :ρᵈ)
                @test !any(isnan, distributed[name])
                @test distributed[name] ≈ serial[name] rtol=rtol
            end
        end
    end
end

end # module
