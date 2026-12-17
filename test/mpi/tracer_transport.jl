#####
##### One of the cases that the MPI worker script `all_cases.jl` runs on several ranks.
#####
##### Transports two passive tracers, one with a uniform mass fraction and one with a bubble of it,
##### through a rising thermal with split-explicit `CompressibleDynamics` on a `Distributed` grid,
##### with each acoustically substepped time stepper and with the scalar tendencies built before and
##### after the acoustic loop. Every prognostic field of the reconstructed global solution is
##### compared against the same simulation run on a single (serial) grid.
#####
##### Each ingredient reads halos that nothing else exchanges between ranks:
#####
#####   - a tracer is the one prognostic whose own halos the tendencies read: `update_state!` turns
#####     it into a mass fraction in place and advects that, whereas momentum, density and the
#####     thermodynamic variable have their halos filled again where they are used and moisture is
#####     advected through a separate mass fraction field;
#####   - with condensate, the end of an acoustic loop differentiates the mass flux the loop summed
#####     (`remove_moisture_content!`), a term that vanishes identically in clear air;
#####   - an eddy viscosity is computed in the interior and read across cell faces.
#####
##### The last configurations close the domain with walls in `y`. A rank of a partitioned `Bounded` direction
##### has a wall on one side at most, so its own topology is not `Bounded`, and the acoustic loop has
##### to hold the wall-normal momentum perturbation at zero on the wall it does have.
#####

module TracerTransport

using ..DistributedTestSetup

using Breeze
using Breeze.AtmosphereModels: total_density
using Oceananigans
using Oceananigans: prognostic_fields
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.DistributedComputations: Distributed
using Test

# No operation of a step is reduced across ranks, so on the CPU the distributed and serial runs are
# bitwise identical. Rounding differs between CPU and GPU, so GPU runs are compared with the serial
# CPU run to a tolerance far below the error of a stale halo (10⁻⁴ to 10⁻² here).
const tolerance = use_gpu ? 1e-6 : 0

relative_difference(distributed, serial) = maximum(abs, distributed .- serial) / maximum(abs, serial)

const c₀ = 1e-3 # tracer mass fraction

bubble(x, y, z) = cos(π * min(1, sqrt(x^2 + y^2 + (z - 1500)^2) / 1e3) / 2)^2

# With `cloudy = true`, a saturated bubble with saturation adjustment and an eddy viscosity.
function tracer_transport_model(arch; timestepper, timestepper_kwargs, cloudy=false, walls=false, stop_iteration=3)
    grid = RectilinearGrid(arch; size = (16, 16, 16), halo = (5, 5, 5),
                           x = (-4e3, 4e3), y = (-4e3, 4e3), z = (0, 4e3),
                           topology = (Periodic, walls ? Bounded : Periodic, Bounded))

    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization();
                                    base_pressure = 1e5, reference_potential_temperature = 300)

    microphysics = cloudy ? SaturationAdjustment(equilibrium=WarmPhaseEquilibrium()) : nothing
    closure = cloudy ? SmagorinskyLilly() : nothing

    model = AtmosphereModel(grid; dynamics, microphysics, closure, advection = WENO(order=5),
                            tracers = (:ρa, :ρb), timestepper, timestepper_kwargs)

    # Uniform moisture unless `cloudy`: a serial run with a bubble of vapor does not keep a uniform
    # tracer mass fraction (of the total density, vapor included) uniform to round-off either.
    θᵢ(x, y, z) = 300 + 2 * bubble(x, y, z)
    uᵢ(x, y, z) = 10 * z / 4e3
    wᵢ(x, y, z) = 4 * bubble(x, y, z)
    vᵢ(x, y, z) = walls ? 5 * cos(π * y / 8e3) : 5 # no flow through the walls at y = ±4 km
    set!(model; θ=θᵢ, qᵗ=0.004, u=uᵢ, v=vᵢ, w=wᵢ, ρ=HydrostaticallyBalancedDensity())

    # `HydrostaticallyBalancedDensity` takes no condensate, so the cloud is added afterwards.
    qᵗᵢ(x, y, z) = 0.012 + 0.012 * bubble(x - 500, y + 300, z)
    cloudy && set!(model; qᵗ=qᵗᵢ)

    # A uniform mass fraction `a` and a bubble of `b`, off the centre of the thermal
    ρ = total_density(model.dynamics)
    bᵢ(x, y, z) = c₀ * (1 + bubble(x + 700, y - 400, z - 300))
    set!(model.tracers.ρa, c₀)
    set!(model.tracers.ρb, bᵢ)
    interior(model.tracers.ρa) .*= interior(ρ)
    interior(model.tracers.ρb) .*= interior(ρ)
    fill_halo_regions!(model.tracers)

    simulation = Simulation(model; Δt=5, stop_iteration, verbose=false)
    run!(simulation)
    return model
end

const ark3 = :AcousticRungeKutta3
const mis = :MultirateInfinitesimalStep
const mis_kwargs = NamedTuple() # the default coefficients

# Each configuration compiles its own model on every rank. The clear, periodic ones cover the seams
# of a periodic y, where with two ranks in y both neighbours of a rank are the same rank, and the
# multirate step with pre-loop scalar tendencies, its only distributed run; the walled ones cover a
# seam next to a wall, the pre-loop scalar tendencies of the Wicker–Skamarock step, and the
# condensate and the eddy viscosity, whose halos are read across the seam in y between the two walls
# and across the periodic seam in x just as across any other.
const configurations = (
    (timestepper = ark3, timestepper_kwargs = (; post_loop_scalar_tendencies = true), cloudy = false, walls = false),
    (timestepper = mis, timestepper_kwargs = (; mis_kwargs..., post_loop_scalar_tendencies = false), cloudy = false, walls = false),
    (timestepper = mis, timestepper_kwargs = (; mis_kwargs..., post_loop_scalar_tendencies = true), cloudy = false, walls = false),
    (timestepper = ark3, timestepper_kwargs = (; post_loop_scalar_tendencies = false), cloudy = false, walls = true),
    (timestepper = mis, timestepper_kwargs = (; mis_kwargs..., post_loop_scalar_tendencies = true), cloudy = true, walls = true))

serial_solution(configuration) = host_solution(prognostic_fields(tracer_transport_model(CPU(); configuration...)))

function test_configuration(configuration, layout, serial)
    (; timestepper, cloudy, walls) = configuration
    post_loop_scalar_tendencies = configuration.timestepper_kwargs.post_loop_scalar_tendencies
    timing = post_loop_scalar_tendencies ? "post-loop" : "pre-loop"
    air = cloudy ? "cloudy, with an eddy viscosity" : "clear"
    sides = walls ? "walls in y" : "periodic in y"
    @testset "Tracer transport with $(timestepper), $(timing) scalar tendencies, $(air), $(sides) on $(description(layout))" begin
        model = tracer_transport_model(distributed_architecture(layout); configuration...)
        @test model.clock.iteration == 3
        @test model.grid.architecture isa Distributed

        distributed = global_solution(prognostic_fields(model))
        ρ = global_solution((; ρ = total_density(model.dynamics)))[:ρ]

        if is_root(layout)
            for name in keys(prognostic_fields(model))
                @testset "$(name)" begin
                    @test !any(isnan, distributed[name])
                    @test relative_difference(distributed[name], serial[name]) <= tolerance
                end
            end

            # A uniform mass fraction stays uniform to round-off when each stage transports it with
            # its own loop's mass flux, which a stale halo across a rank boundary would break.
            if post_loop_scalar_tendencies && !cloudy
                a = distributed[:ρa] ./ ρ
                @test maximum(abs, a .- c₀) / c₀ < 1e-12
            end
        end
    end
end

end # module
