include(joinpath(dirname(@__DIR__), "setup.jl"))

#####
##### Reactant compilation tests — LatitudeLongitudeGrid (Periodic, Bounded, Bounded)
#####
#
# Phase structure per dynamics variant:
#   (a)   Build model on ReactantState
#   (b)   Compile + raise backward (Enzyme reverse mode)
#   (c)   Compile + raise forward (Enzyme forward mode), checked against (b)
#   (d)   FD validation of AD gradients

using Breeze
using Oceananigans
using Oceananigans.Architectures: ReactantState
using Reactant
using Enzyme
using GPUArraysCore: @allowscalar
using Statistics: mean
using Test
using CUDA

if get(ENV, "GITHUB_ACTIONS", "false") == "true"
    Reactant.MLIR.IR.DUMP_MLIR_ALWAYS[] = true
    ENV["TMPDIR"] = mkpath(joinpath(@__DIR__, "..", "tmp"))
end

if default_arch isa GPU
    Reactant.set_default_backend("gpu")
else
    Reactant.set_default_backend("cpu")
end

#####
##### Dynamics variants
#####

dynamics_variants = [
    ("ExplicitTimeStepping",            () -> CompressibleDynamics(ExplicitTimeStepping())),
    ("SplitExplicitTimeDiscretization", () -> CompressibleDynamics(
        SplitExplicitTimeDiscretization(substeps=3))),
]

#####
##### Helpers
#####

function make_grid(; arch=ReactantState())
    return LatitudeLongitudeGrid(arch;
                                 size = (8, 6, 4),
                                 halo = (5, 5, 5),
                                 longitude = (0, 360),
                                 latitude = (-85, 85),
                                 z = (0, 10_000.0),
                                 topology = (Periodic, Bounded, Bounded))
end

function make_init_fields(grid)
    θ_init  = CenterField(grid); set!(θ_init,  (args...) -> 300.0)
    dθ_init = CenterField(grid); set!(dθ_init, 0)
    return θ_init, dθ_init
end

# A deterministic, nonzero and non-uniform direction for the tangent of θ_init. `set!` with a
# function writes only the interior, so the halos stay zero and the dot product of the direction
# with the interior of the reverse gradient is the whole directional derivative.
function make_tangent_direction(grid)
    δθ = CenterField(grid); set!(δθ, (args...) -> 1 + sin(sum(args) / 100))
    return δθ
end

function initial_density(model)
    FT = eltype(model.grid)
    ref = model.dynamics.reference_state
    return isnothing(ref) ? one(FT) : ref.density
end

# The simulation carries Δt and the number of steps; `run!` reinitializes it each call.
function loss(simulation, θ_init)
    model = simulation.model
    set!(model; θ=θ_init, ρ=initial_density(model))
    run!(simulation)
    return mean(interior(model.temperature) .^ 2)
end

function grad_loss(simulation, θ_init, dθ_init)
    parent(dθ_init) .= 0
    dsimulation = Enzyme.make_zero(simulation)
    _, loss_value = Enzyme.autodiff(
        Enzyme.set_strong_zero(Enzyme.ReverseWithPrimal),
        loss, Enzyme.Active,
        Enzyme.Duplicated(simulation, dsimulation),
        Enzyme.Duplicated(θ_init, dθ_init))
    return dθ_init, loss_value
end

# The directional derivative J'(θ_init)⋅δθ and J(θ_init), by forward mode. `loss` serves as is:
# `run!` traces its loop with the simulation's `checkpointing`, `false` by default.
function jvp_loss(simulation, θ_init, δθ)
    dsimulation = Enzyme.make_zero(simulation)
    jvp, loss_value = Enzyme.autodiff(
        Enzyme.set_strong_zero(Enzyme.ForwardWithPrimal),
        loss, Enzyme.Duplicated,
        Enzyme.Duplicated(simulation, dsimulation),
        Enzyme.Duplicated(θ_init, δθ))
    return jvp, loss_value
end

#####
##### Tests
#####

@testset "Reactant CompressibleDynamics — LatitudeLongitudeGrid (PBB)" begin
    Δt = 0.02

    @testset "$label" for (label, make_dynamics) in dynamics_variants
        grid = make_grid()

        # ── Build ──
        @testset "Build" begin
            model = AtmosphereModel(grid; dynamics=make_dynamics(), coriolis=SphericalCoriolis())
            @test model isa AtmosphereModel
            @test model.dynamics isa CompressibleDynamics
        end

        Ns = 1
        model = AtmosphereModel(grid; dynamics=make_dynamics(), coriolis=SphericalCoriolis())
        simulation = Simulation(model; Δt, stop_iteration=Ns, verbose=false)
        θ_init, dθ_init = make_init_fields(grid)

        compiled_grad = @with_stack_size Reactant.@compile raise=true raise_first=true sync=true grad_loss(
            simulation, θ_init, dθ_init)
        dθ, loss_val = @with_stack_size compiled_grad(simulation, θ_init, dθ_init)
        ad_grad = @allowscalar Array(interior(dθ))

        # ── Raise backward ──
        @testset "Raise backward" begin
            @test loss_val > 0
            @test isfinite(loss_val)
            @test maximum(abs, ad_grad) > 0
            @test !any(isnan, ad_grad)
        end

        # ── Raise forward ──
        # Forward and reverse mode differentiate the same discrete program, so they agree up to
        # the roundoff of different operation orders: over one step, orders of magnitude below
        # sqrt(eps(FT)), 1.5e-8 in Float64, while a wrong tangent or adjoint is off by O(1). The
        # absolute tolerance scales with Σ|gᵢ δθᵢ|, the rounding error of the sum if it cancels.
        @testset "Raise forward" begin
            # A fresh simulation: the compiled gradient stepped `simulation`, and the forward
            # program must start from the same state as the reverse one.
            model_forward = AtmosphereModel(grid; dynamics=make_dynamics(), coriolis=SphericalCoriolis())
            simulation_forward = Simulation(model_forward; Δt, stop_iteration=Ns, verbose=false)
            δθ = make_tangent_direction(grid)
            compiled_jvp = @with_stack_size Reactant.@compile raise=true raise_first=true sync=true jvp_loss(
                simulation_forward, θ_init, δθ)
            jvp, loss_val_forward = @with_stack_size compiled_jvp(simulation_forward, θ_init, δθ)

            FT = eltype(grid)
            rtol = sqrt(eps(FT))
            gδθ = ad_grad .* @allowscalar Array(interior(δθ))
            @test isfinite(jvp)
            @test loss_val_forward ≈ loss_val rtol=rtol
            @test jvp ≈ sum(gδθ) rtol=rtol atol=rtol * sum(abs, gδθ)
        end

        # ── FD validation ──
        @testset "FD validation" begin
            grid_fd = make_grid(arch=default_arch)
            make_fd_simulation() = Simulation(AtmosphereModel(grid_fd; dynamics=make_dynamics(), coriolis=SphericalCoriolis());
                                              Δt, stop_iteration=Ns, verbose=false)

            θ₀_fd = CenterField(grid_fd); set!(θ₀_fd, (args...) -> 300.0)
            J₀ = loss(make_fd_simulation(), θ₀_fd)

            for ε in (1e-4, 1e-6), (ic, jc, kc) in [(1,1,1), (4,4,4)]
                @testset let ε=ε, (ic, jc, kc)=(ic, jc, kc)
                    θ_fd = CenterField(grid_fd); set!(θ_fd, (args...) -> 300.0)
                    @allowscalar interior(θ_fd, ic, jc, kc)[] += ε
                    J₊ = loss(make_fd_simulation(), θ_fd)
                    fd = (J₊ - J₀) / ε
                    ad = ad_grad[ic, jc, kc]
                    @test ad ≈ fd rtol=0.001
                end
            end
        end
    end
end
