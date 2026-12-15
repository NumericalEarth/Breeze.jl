include(joinpath(dirname(@__DIR__), "setup.jl"))

#####
##### Reactant compilation tests — microphysics schemes
#####
#
# Phase structure per grid type:
#   (a)   Build model on ReactantState with the given microphysics scheme
#   (b)   Compile + raise backward (Enzyme reverse mode)
#   (c)   Compile + raise forward (Enzyme forward mode), checked against (b)
#
# Each scheme is exercised by its own driver file (e.g. `1m_microphysics.jl`,
# `p3_microphysics.jl`) which includes this setup and calls
# `run_microphysics_tests(label, microphysics, initial_state)`, where
# `initial_state` holds the scheme-specific moisture fields passed to `set!`.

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
##### Grid configurations
#####

grid_configs = [
    ("RectilinearGrid (PPB)",
     arch -> RectilinearGrid(arch; size=(8, 8, 8), extent=(1e3, 1e3, 1e3),
                             topology=(Periodic, Periodic, Bounded))),
    ("LatitudeLongitudeGrid (PBB)",
     arch -> LatitudeLongitudeGrid(arch; size=(8, 8, 8),
                                   longitude=(-10, 10), latitude=(-10, 10), z=(-1e3, 0),
                                   topology=(Periodic, Bounded, Bounded))),
]

#####
##### Helpers
#####

function loss(model, θ_init, initial_state, Δt, Nsteps)
    set!(model; θ=θ_init, ρ=1.0, initial_state...)
    @trace mincut=true checkpointing=true track_numbers=false for _ in 1:Nsteps
        time_step!(model, Δt)
    end
    return mean(interior(model.temperature) .^ 2)
end

function grad_loss(model, θ_init, dθ_init, initial_state, Δt, Nsteps)
    parent(dθ_init) .= 0
    dmodel = Enzyme.make_zero(model)
    _, loss_value = Enzyme.autodiff(
        Enzyme.set_strong_zero(Enzyme.ReverseWithPrimal),
        loss, Enzyme.Active,
        Enzyme.Duplicated(model, dmodel),
        Enzyme.Duplicated(θ_init, dθ_init),
        Enzyme.Const(initial_state),
        Enzyme.Const(Δt),
        Enzyme.Const(Nsteps))
    return dθ_init, loss_value
end

# `loss` with its loop traced without checkpointing, which only the reverse pass uses.
# `@trace` reads `checkpointing=true` only as a literal (as `Periodic(isqrt(Nsteps))`), so a
# second function, rather than an argument, keeps `loss` and the reverse program unchanged.
function loss_forward(model, θ_init, initial_state, Δt, Nsteps)
    set!(model; θ=θ_init, ρ=1.0, initial_state...)
    @trace mincut=true checkpointing=false track_numbers=false for _ in 1:Nsteps
        time_step!(model, Δt)
    end
    return mean(interior(model.temperature) .^ 2)
end

# The directional derivative J'(θ_init)⋅δθ and J(θ_init), by forward mode
function jvp_loss(model, θ_init, δθ, initial_state, Δt, Nsteps)
    dmodel = Enzyme.make_zero(model)
    jvp, loss_value = Enzyme.autodiff(
        Enzyme.set_strong_zero(Enzyme.ForwardWithPrimal),
        loss_forward, Enzyme.Duplicated,
        Enzyme.Duplicated(model, dmodel),
        Enzyme.Duplicated(θ_init, δθ),
        Enzyme.Const(initial_state),
        Enzyme.Const(Δt),
        Enzyme.Const(Nsteps))
    return jvp, loss_value
end

# A deterministic, nonzero and non-uniform direction for the tangent of θ_init. `set!` with a
# function writes only the interior, so the halos stay zero and the dot product of the direction
# with the interior of the reverse gradient is the whole directional derivative.
function make_tangent_direction(grid)
    δθ = CenterField(grid); set!(δθ, (args...) -> 1 + sin(sum(args) / 100))
    return δθ
end

#####
##### Tests
#####

function run_microphysics_tests(scheme_label, microphysics, initial_state)
    @testset "reactant_microphysics_compilation - $scheme_label" begin
        Δt = 0.02
        Ns = 1

        @testset "$label" for (label, make_grid) in grid_configs
            GC.gc(true); GC.gc(false); GC.gc(true)

            grid = make_grid(ReactantState())

            @testset "Build" begin
                model = AtmosphereModel(grid; dynamics=CompressibleDynamics(), microphysics)
                @test model isa AtmosphereModel
                @test model.dynamics isa CompressibleDynamics
            end

            model = AtmosphereModel(grid; dynamics=CompressibleDynamics(), microphysics)
            θ_init  = CenterField(grid); set!(θ_init,  (args...) -> 300.0)
            dθ_init = CenterField(grid); set!(dθ_init, 0)

            compiled_grad = @with_stack_size Reactant.@compile raise=true raise_first=true sync=true grad_loss(
                model, θ_init, dθ_init, initial_state, Δt, Ns)
            dθ, loss_val = @with_stack_size compiled_grad(model, θ_init, dθ_init, initial_state, Δt, Ns)
            ad_grad = @allowscalar Array(interior(dθ))

            @testset "Raise backward" begin
                @test loss_val > 0
                @test isfinite(loss_val)
                @test any(!iszero, ad_grad)
                @test all(isfinite, ad_grad)
            end

            # Forward and reverse mode differentiate the same discrete program, so they agree up to
            # the roundoff of different operation orders: over one step, orders of magnitude below
            # sqrt(eps(FT)), 1.5e-8 in Float64, while a wrong tangent or adjoint is off by O(1). The
            # absolute tolerance scales with Σ|gᵢ δθᵢ|, the rounding error of the sum if it cancels.
            @testset "Raise forward" begin
                # A fresh model: the compiled gradient stepped `model`, and the forward program
                # must start from the same state as the reverse one.
                model_forward = AtmosphereModel(grid; dynamics=CompressibleDynamics(), microphysics)
                δθ = make_tangent_direction(grid)
                compiled_jvp = @with_stack_size Reactant.@compile raise=true raise_first=true sync=true jvp_loss(
                    model_forward, θ_init, δθ, initial_state, Δt, Ns)
                jvp, loss_val_forward = @with_stack_size compiled_jvp(model_forward, θ_init, δθ, initial_state, Δt, Ns)

                FT = eltype(grid)
                rtol = sqrt(eps(FT))
                gδθ = ad_grad .* @allowscalar Array(interior(δθ))
                @test isfinite(jvp)
                @test loss_val_forward ≈ loss_val rtol=rtol
                @test jvp ≈ sum(gδθ) rtol=rtol atol=rtol * sum(abs, gδθ)
            end
        end
    end
end
