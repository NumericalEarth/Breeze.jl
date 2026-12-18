include(joinpath(dirname(@__DIR__), "setup.jl"))

#####
##### Reactant compilation tests — advection schemes
#####
#
# Phase structure per topology:
#   (a)   Build model on ReactantState
#   (b)   Compile + raise backward (Enzyme reverse mode)
#   (c)   FD validation of AD gradients
#
# Each scheme is exercised by its own driver file (`centered_compilation.jl`, `weno5.jl`), which
# includes this setup and calls `run_advection_tests(label, model_kwargs, topologies)`.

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

const OceananigansReactantExt = Base.get_extension(Oceananigans, :OceananigansReactantExt)

if get(ENV, "GITHUB_ACTIONS", "false") == "true"
    Reactant.MLIR.IR.DUMP_MLIR_ALWAYS[] = true
end

if default_arch isa GPU
    Reactant.set_default_backend("gpu")
else
    Reactant.set_default_backend("cpu")
end

# Keep the traced loop over the three RK3 stages a loop: by default Enzyme-JAX unrolls it, which is
# slower to compile.
Reactant.Compiler.WHILE_UNROLL_THRESHOLD[] = 2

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

#####
##### Tests
#####

# `topologies` holds `(label, topology, number of dimensions)`, and `model_kwargs` the keyword
# arguments of `AtmosphereModel` that select the advection scheme. `excluded_passes` names the
# rewrites that Reactant leaves out when it optimizes the gradient.
function run_advection_tests(scheme_label, model_kwargs, topologies; excluded_passes = OceananigansReactantExt.disabled_passes)
    @testset "reactant_advection_compilation - $scheme_label" begin
        Δt = 0.02

        @testset "$label" for (label, topo, nd) in topologies
            # Force release of memory
            GC.gc(true); GC.gc(false); GC.gc(true)

            grid = make_grid(topo, nd)

            model = AtmosphereModel(grid; dynamics=CompressibleDynamics(), model_kwargs...)

            # ── Build ──
            @testset "Build" begin
                @test model isa AtmosphereModel
                @test model.dynamics isa CompressibleDynamics

                set!(model; θ=300.0, ρ=1.0)
                T = get_temperature(model)
                @test all(isfinite, T)
                @test all(T .> 0)
            end

            θ_init, dθ_init = make_init_fields(grid)
            Ns = 1

            compile_options = OceananigansReactantExt.reactant_compile_options(; excluded_passes)
            compiled_grad = @with_stack_size Reactant.@compile compile_options=compile_options grad_loss(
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

            # ── FD validation ──
            # Verify AD gradients against one-sided finite differences:
            #   ∂J/∂θ(i,j,k) ≈ (J(θ + ε·eᵢⱼₖ) - J(θ)) / ε
            # Checked at two grid cells and two step sizes to confirm
            # convergence is not an artifact of a particular ε.
            @testset "FD validation" begin
                grid_fd = make_grid(topo, nd; arch=default_arch)
                make_fd_model() = AtmosphereModel(grid_fd; dynamics=CompressibleDynamics(), model_kwargs...)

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
