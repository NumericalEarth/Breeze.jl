include(joinpath(dirname(@__DIR__), "setup.jl"))

#####
##### Reactant compilation tests — WENO advection
#####
#
# Phase structure per topology:
#   (a)   Build model on ReactantState
#   (b)   Compile + raise backward (Enzyme reverse mode)
#   (c)   Compile + raise forward (Enzyme forward mode), checked against (b)
#   (d)   FD validation of AD gradients

using Breeze
using Oceananigans
using Oceananigans.Architectures: ReactantState
using Reactant
using Reactant: @trace
using Enzyme
using GPUArraysCore: @allowscalar
using Statistics: mean
using Test
using CUDA

if get(ENV, "GITHUB_ACTIONS", "false") == "true"
    Reactant.MLIR.IR.DUMP_MLIR_ALWAYS[] = true
end

if default_arch isa GPU
    Reactant.set_default_backend("gpu")
else
    Reactant.set_default_backend("cpu")
end

#####
##### Configurations
#####

topologies = [
    ("Periodic, Bounded, Bounded",  (Periodic, Bounded,  Bounded), 3),
    ("Periodic, Periodic, Bounded",     (Periodic, Periodic, Bounded),   3),
    ("Bounded, Bounded, Bounded",   (Bounded, Bounded, Bounded), 3),
]

#####
##### Helpers
#####

function make_grid(topo, nd; arch=ReactantState())
    sz  = nd == 2 ? (20, 20)   : (20, 20, 20)
    ext = nd == 2 ? (1e3, 1e3) : (1e3, 1e3, 1e3)
    hl  = nd == 2 ? (5, 5)     : (5, 5, 5)
    return RectilinearGrid(arch; size=sz, extent=ext, halo=hl, topology=topo)
end

get_temperature(model) = Array(interior(model.temperature))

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

function loss(model, θ_init, Δt, Nsteps)
    set!(model; θ=θ_init, ρ=initial_density(model))
    @trace mincut=true checkpointing=true track_numbers=false for _ in 1:Nsteps
        time_step!(model, Δt)
    end
    return mean(interior(model.temperature) .^ 2)
end

function grad_loss(model, θ_init, dθ_init, Δt, Nsteps)
    parent(dθ_init) .= 0
    dmodel = Enzyme.make_zero(model)
    _, loss_value = Enzyme.autodiff(
        Enzyme.set_strong_zero(Enzyme.ReverseWithPrimal),
        loss, Enzyme.Active,
        Enzyme.Duplicated(model, dmodel),
        Enzyme.Duplicated(θ_init, dθ_init),
        Enzyme.Const(Δt),
        Enzyme.Const(Nsteps))
    return dθ_init, loss_value
end

# `loss` with its loop traced without checkpointing, which only the reverse pass uses.
# `@trace` reads `checkpointing=true` only as a literal (as `Periodic(isqrt(Nsteps))`), so a
# second function, rather than an argument, keeps `loss` and the reverse program unchanged.
function loss_forward(model, θ_init, Δt, Nsteps)
    set!(model; θ=θ_init, ρ=initial_density(model))
    @trace mincut=true checkpointing=false track_numbers=false for _ in 1:Nsteps
        time_step!(model, Δt)
    end
    return mean(interior(model.temperature) .^ 2)
end

# The directional derivative J'(θ_init)⋅δθ and J(θ_init), by forward mode
function jvp_loss(model, θ_init, δθ, Δt, Nsteps)
    dmodel = Enzyme.make_zero(model)
    jvp, loss_value = Enzyme.autodiff(
        Enzyme.set_strong_zero(Enzyme.ForwardWithPrimal),
        loss_forward, Enzyme.Duplicated,
        Enzyme.Duplicated(model, dmodel),
        Enzyme.Duplicated(θ_init, δθ),
        Enzyme.Const(Δt),
        Enzyme.Const(Nsteps))
    return jvp, loss_value
end

#####
##### Tests
#####

function run_weno_tests(scheme_label, scheme)
    @testset "reactant_weno_compilation - $scheme_label" begin
        Δt = 0.02

        @testset "$label" for (label, topo, nd) in topologies
            # Force release of memory
            GC.gc(true); GC.gc(false); GC.gc(true)

            grid = make_grid(topo, nd)

            # ── Build ──
            @testset "Build" begin
                model = AtmosphereModel(grid; dynamics=CompressibleDynamics(), advection=scheme)
                @test model isa AtmosphereModel
                @test model.dynamics isa CompressibleDynamics

                set!(model; θ=300.0, ρ=1.0)
                T = get_temperature(model)
                @test all(isfinite, T)
                @test all(T .> 0)
            end

            # Reconstruct for backward + FD phases
            model = AtmosphereModel(grid; dynamics=CompressibleDynamics(), advection=scheme)

            θ_init, dθ_init = make_init_fields(grid)
            Ns = 1

            compiled_grad = @with_stack_size Reactant.@compile raise=true raise_first=true sync=true grad_loss(
                model, θ_init, dθ_init, Δt, Ns)
            dθ, loss_val = compiled_grad(model, θ_init, dθ_init, Δt, Ns)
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
                # A fresh model: the compiled gradient stepped `model`, and the forward program
                # must start from the same state as the reverse one.
                model_forward = AtmosphereModel(grid; dynamics=CompressibleDynamics(), advection=scheme)
                δθ = make_tangent_direction(grid)
                compiled_jvp = @with_stack_size Reactant.@compile raise=true raise_first=true sync=true jvp_loss(
                    model_forward, θ_init, δθ, Δt, Ns)
                jvp, loss_val_forward = compiled_jvp(model_forward, θ_init, δθ, Δt, Ns)

                FT = eltype(grid)
                rtol = sqrt(eps(FT))
                gδθ = ad_grad .* @allowscalar Array(interior(δθ))
                @test isfinite(jvp)
                @test loss_val_forward ≈ loss_val rtol=rtol
                @test jvp ≈ sum(gδθ) rtol=rtol atol=rtol * sum(abs, gδθ)
            end

            # ── FD validation ──
            # Verify AD gradients against one-sided finite differences:
            #   ∂J/∂θ(i,j,k) ≈ (J(θ + ε·eᵢⱼₖ) - J(θ)) / ε
            # Checked at two grid cells and two step sizes to confirm
            # convergence is not an artifact of a particular ε.
            @testset "FD validation" begin
                grid_fd = make_grid(topo, nd; arch=default_arch)
                make_fd_model() = AtmosphereModel(grid_fd; dynamics=CompressibleDynamics(), advection=scheme)

                θ₀_fd = CenterField(grid_fd); set!(θ₀_fd, (args...) -> 300.0)
                J₀ = loss(make_fd_model(), θ₀_fd, Δt, Ns)

                test_cells = nd == 2 ? [(1,1,1), (4,4,1)] : [(1,1,1), (4,4,4)]

                for ε in (1e-4, 1e-6), (ic, jc, kc) in test_cells
                    @testset let ε=ε, (ic, jc, kc)=(ic, jc, kc)
                        θ_fd = CenterField(grid_fd); set!(θ_fd, (args...) -> 300.0)
                        @allowscalar interior(θ_fd, ic, jc, kc)[] += ε
                        J₊ = loss(make_fd_model(), θ_fd, Δt, Ns)
                        fd = (J₊ - J₀) / ε
                        ad = ad_grad[ic, jc, kc]
                        @test ad ≈ fd rtol=0.001
                    end
                end
            end
        end
    end
end
