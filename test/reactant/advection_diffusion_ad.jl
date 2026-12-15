include(joinpath(dirname(@__DIR__), "setup.jl"))

using Breeze
using Oceananigans
using Oceananigans.Architectures: ReactantState
using Oceananigans.TurbulenceClosures: ScalarDiffusivity
using Oceananigans.Grids: xnodes, ynodes
using CUDA
using Reactant
using Reactant: @trace
using GPUArraysCore: @allowscalar
using Enzyme
using Test

if get(ENV, "GITHUB_ACTIONS", "false") == "true"
    Reactant.MLIR.IR.DUMP_MLIR_ALWAYS[] = true
end
Reactant.Compiler.SROA_ATTRIBUTOR[] = true

if default_arch isa GPU
    Reactant.set_default_backend("gpu")
else
    Reactant.set_default_backend("cpu")
end

#####
##### Physical parameters
#####

const _A   = 2.0
const _σ₀  = 20.0
const _κ   = 40.0
const _U₀  = 10.0
const _L   = 200.0
const _t_f = 1.0
const _CFL = 0.5
const _c_s = sqrt(1.4 * 287.0 * 300.0)

#####
##### Analytical reference
#####
#
# For ∂T/∂t + U₀ ∂T/∂x = κ ∇²T with Gaussian IC, the L² objective
# J = ∫ T² dx dy = π A² σ₀⁴ / s_f (s_f = σ₀² + 2κ t_f) has exact gradients:
#   ∂J/∂A  = 2J/A
#   ∂J/∂σ₀ = 2π A² σ₀³ (σ₀² + 4κ t_f) / s_f²
#   ∂J/∂U₀ = 0  (L² norm is translation-invariant)

function analytical_values(A, σ₀, κ, t_f)
    s_f    = σ₀^2 + 2κ * t_f
    J      = π * A^2 * σ₀^4 / s_f
    ∂J_∂A  =  2π * A   * σ₀^4 / s_f
    ∂J_∂σ₀ =  2π * A^2 * σ₀^3 * (σ₀^2 + 4κ * t_f) / s_f^2
    ∂J_∂U₀ =  0.0
    return (; J, ∂J_∂A, ∂J_∂σ₀, ∂J_∂U₀)
end

#####
##### Model builders and loss
#####

function build_case(N, L, κ)
    grid = RectilinearGrid(ReactantState();
        size = (N, N), x = (-L/2, L/2), y = (-L/2, L/2),
        topology = (Periodic, Periodic, Flat))

    model = AtmosphereModel(grid;
        dynamics  = CompressibleDynamics(),
        advection = WENO(order = 5),
        closure   = ScalarDiffusivity(κ = Float64(κ)),
        tracers   = :ρc)

    T⁰  = CenterField(grid)
    dT⁰ = CenterField(grid)
    set!(dT⁰, 0.0)

    xc = Reactant.to_rarray(Array(xnodes(grid, Center())))
    yc = Reactant.to_rarray(Array(ynodes(grid, Center())))

    return model, T⁰, dT⁰, xc, yc, L / N
end

function loss(model, T⁰, θ, xc, yc, Δt, Nₛ, Δx)
    A_  = @allowscalar θ[1]
    σ₀_ = @allowscalar θ[2]
    U₀_ = @allowscalar θ[3]

    X = reshape(xc, :, 1)
    Y = reshape(yc, 1, :)
    r² = X .^ 2 .+ Y .^ 2
    T_vals = A_ .* exp.(-r² ./ (2 * σ₀_^2))
    interior(T⁰) .= reshape(T_vals, size(interior(T⁰)))

    set!(model; ρc = T⁰, ρ = 1.0, θ = 300.0, u = U₀_, v = 0.0, w = 0.0)
    @trace track_numbers = false mincut = true checkpointing = false for _ in 1:Nₛ
        time_step!(model, Δt)
    end
    return Δx^2 * sum(interior(model.tracers.ρc) .^ 2)
end

function grad_loss(model, T⁰, dT⁰, θ, dθ, xc, yc, Δt, Nₛ, Δx)
    parent(dT⁰) .= 0
    dθ .= 0
    dmodel = Enzyme.make_zero(model)
    _, J = Enzyme.autodiff(
        Enzyme.set_strong_zero(Enzyme.ReverseWithPrimal),
        loss, Enzyme.Active,
        Enzyme.Duplicated(model, dmodel),
        Enzyme.Duplicated(T⁰,   dT⁰),
        Enzyme.Duplicated(θ, dθ),
        Enzyme.Const(xc),
        Enzyme.Const(yc),
        Enzyme.Const(Δt),
        Enzyme.Const(Nₛ),
        Enzyme.Const(Δx))
    return dθ, J
end

# The directional derivative J'(θ)⋅δθ and J(θ), by forward mode. `loss` serves as is: its loop
# is traced without checkpointing, which only the reverse pass would use.
function jvp_loss(model, T⁰, θ, δθ, xc, yc, Δt, Nₛ, Δx)
    dmodel = Enzyme.make_zero(model)
    dT⁰ = Enzyme.make_zero(T⁰)
    jvp, J = Enzyme.autodiff(
        Enzyme.set_strong_zero(Enzyme.ForwardWithPrimal),
        loss, Enzyme.Duplicated,
        Enzyme.Duplicated(model, dmodel),
        Enzyme.Duplicated(T⁰,   dT⁰),
        Enzyme.Duplicated(θ, δθ),
        Enzyme.Const(xc),
        Enzyme.Const(yc),
        Enzyme.Const(Δt),
        Enzyme.Const(Nₛ),
        Enzyme.Const(Δx))
    return jvp, J
end

#####
##### Test
#####

@testset "advection_diffusion_ad" begin
    N_list = [16, 32, 64]
    exact  = analytical_values(_A, _σ₀, _κ, _t_f)

    results = map(N_list) do N
        Δx = _L / N
        Δt = _CFL * Δx / (_c_s + _U₀)
        Nₛ = ceil(Int, _t_f / Δt)
        Δt = _t_f / Nₛ

        model, T⁰, dT⁰, xc, yc, _ = build_case(N, _L, _κ)
        θ  = Reactant.to_rarray(Float64[_A, _σ₀, _U₀])
        dθ = Reactant.to_rarray(zeros(3))

        compile_options = CompileOptions(; raise_first = true, raise = true, sync = true)
        compiled = @with_stack_size Reactant.@compile compile_options=compile_options grad_loss(
                model, T⁰, dT⁰, θ, dθ, xc, yc, Δt, Nₛ, Δx)

        dθ_result, J_ad = compiled(model, T⁰, dT⁰, θ, dθ, xc, yc, Δt, Nₛ, Δx)
        J_ad  = Float64(J_ad)
        grads = Array(dθ_result)

        rel_J  = abs(J_ad - exact.J) / abs(exact.J)
        rel_A  = abs(grads[1] - exact.∂J_∂A)  / abs(exact.∂J_∂A)
        rel_σ₀ = abs(grads[2] - exact.∂J_∂σ₀) / abs(exact.∂J_∂σ₀)
        rel_U₀ = abs(grads[3]) / abs(exact.J / _U₀)

        (; N, Δx, Δt, Nₛ, J_ad, grads, rel_J, rel_A, rel_σ₀, rel_U₀)
    end

    # Sanity checks on the finest-grid result
    @testset "Raise backward (N=$(N_list[end]))" begin
        r = results[end]
        @test isfinite(r.J_ad)
        @test r.J_ad > 0
        @test all(isfinite, r.grads)
        @test maximum(abs, r.grads) > 0
    end

    # Forward and reverse mode differentiate the same discrete program, so they agree up to the
    # roundoff of different operation orders, orders of magnitude below sqrt(eps(Float64)) ≈ 1.5e-8,
    # while a wrong tangent or adjoint is off by O(1). The absolute tolerance scales with
    # Σ|gᵢ δθᵢ|, the rounding error of the sum if it cancels.
    @testset "Raise forward (N=$(r.N))" for r in results
        # A fresh model: the forward program must start from the state the reverse one started from.
        model, T⁰, _, xc, yc, _ = build_case(r.N, _L, _κ)
        θ  = Reactant.to_rarray(Float64[_A, _σ₀, _U₀])
        δθ = Float64[1.0, -0.5, 0.25] # deterministic, nonzero and non-uniform
        δθ_device = Reactant.to_rarray(δθ)

        compile_options = CompileOptions(; raise_first = true, raise = true, sync = true)
        compiled_jvp = @with_stack_size Reactant.@compile compile_options=compile_options jvp_loss(
                model, T⁰, θ, δθ_device, xc, yc, r.Δt, r.Nₛ, r.Δx)

        jvp, J = compiled_jvp(model, T⁰, θ, δθ_device, xc, yc, r.Δt, r.Nₛ, r.Δx)
        jvp = Float64(jvp)
        rtol = sqrt(eps(Float64))
        gδθ = r.grads .* δθ

        @test isfinite(jvp)
        @test Float64(J) ≈ r.J_ad rtol=rtol
        @test jvp ≈ sum(gδθ) rtol=rtol atol=rtol * sum(abs, gδθ)
    end

    # AD gradients are exact for the discrete system; errors come only from the
    # spatial discretisation of the continuous PDE.  Halving Δx must strictly
    # reduce each relative error — a broken adjoint would violate this.
    @testset "Convergence" begin
        for i in 1:length(N_list)-1
            lo, hi = results[i], results[i+1]
            @testset "N=$(lo.N) → N=$(hi.N)" begin
                @test hi.rel_J  < lo.rel_J
                @test hi.rel_A  < lo.rel_A
                @test hi.rel_σ₀ < lo.rel_σ₀
                @test hi.rel_U₀ < lo.rel_U₀
            end
        end
    end
end
