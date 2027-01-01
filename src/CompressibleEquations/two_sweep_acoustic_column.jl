#####
##### Two-sweep acoustic column (`TwoSweepColumn`)
#####
##### Steps C and D of a substep as one launch with one thread per column. `SeparateColumnLaunches`
##### stores the right-hand side f of the (ρw)′ system (`_build_vertical_rhs!`), substitutes it
##### through the stage's factorization (`solve!`), and reloads the solution with the predictors to
##### recover ρ′ and (ρθ)′ (`_post_solve_recovery!`). Each of the three reads and writes only its own
##### column of what the others write: (ρw)′, f, ρ′, (ρθ)′ and the accumulators, and the right-hand side
##### takes vertical forces only, over terrain too. So one thread can run a column from start to end:
#####
#####   - Upward, k = 2…Nz: the right-hand side of face k from the values of centers k − 1 and k,
#####     those of k − 1 carried from the level before (`column_center_state`), then its elimination
#####     with the stored pivot and sub-diagonal. The intermediate solution is stored in (ρw)′ after
#####     the old (ρw)′ of faces k and k + 1 has been read: the explicit halves of the vertical
#####     damping and of the sponge read the old values.
#####   - Downward, k = Nz…1: the back substitution of face k, then the recovery of ρ′, (ρθ)′ and the
#####     transport averages of cell k from the solutions of faces k and k + 1, both in hand.
#####
##### f is never stored. Per level the upward sweep loads each array once, where the face launch loads two levels, and the downward
##### sweep does not reload the solution. The expressions are those of the three launches with the
##### same operands in the same order and types, so the results are identical bit for bit on a CPU.
##### A GPU compiler contracts a * b + c differently in the two kernels: there they agree to rounding.
#####
##### Not in the sweeps, because they read what neighbouring columns write in the same launch: the
##### predictors (see `ThreeSweepColumn` for a column that takes them in), the open-boundary relaxation, and the horizontal divergence damping,
##### which reads the new (ρθ)′ of the neighbours. The implicit vertical damping and the sponge are
##### in the sweeps: their implicit halves in the factorization, their explicit halves in f.
#####

using KernelAbstractions: KernelAbstractions
using Oceananigans.Architectures: device, convert_to_device
using Oceananigans.Solvers: masked_multiply

# What the right-hand side of the faces below and above center k takes from that center, loaded
# once: the two pressures p′ = Cᴸ (ρθ)′ and the two densities.
@inline function column_center_state(i, j, k, grid, ρ′★, ρθ′★, ρ′, ρθ′, Cᴸ)
    p′★ = δpᴸ(i, j, k, grid, ρθ′★, Cᴸ)
    p′ˢ⁻ = δpᴸ(i, j, k, grid, ρθ′, Cᴸ)
    ρ★ = @inbounds ρ′★[i, j, k]
    ρˢ⁻ = @inbounds ρ′[i, j, k]
    return (; p′★, p′ˢ⁻, ρ′★ = ρ★, ρ′ˢ⁻ = ρˢ⁻)
end

# `vertical_pressure_force′` at a face from the pressures of the centers below and above
@inline column_pressure_force′(qᵈ, Δz⁻¹ᶠ, p′⁻, p′⁺) = qᵈ * ((p′⁺ - p′⁻) * Δz⁻¹ᶠ)

# The right-hand side of `_build_vertical_rhs!` at the interior face k, from the states of the
# centers below (`c⁻`) and above (`c⁺`), the old (ρw)′ of the face (`wᵏ`) and the old ∂z (ρw)′ of
# the two centers (`∂z_w⁻`, `∂z_w⁺`).
@inline function column_vertical_rhs(i, j, k, grid::AbstractGrid{FT}, dynamics, c⁻, c⁺, wᵏ, ∂z_w⁻, ∂z_w⁺,
                                     Δτ, δτᵐ⁺, δτˢ⁻, g, dˢ⁻, fw, Gˢρw, sponge, κ) where FT
    Δz⁻¹ᶠ = Δz⁻¹ᶜᶜᶠ(i, j, k, grid)
    qᵈ = AtmosphereModels.dynamics_mass_fractionᶜᶜᶠ(i, j, k, grid, dynamics)

    ∂r_p′★  = column_pressure_force′(qᵈ, Δz⁻¹ᶠ, c⁻.p′★,  c⁺.p′★)
    ∂r_p′ˢ⁻ = column_pressure_force′(qᵈ, Δz⁻¹ᶠ, c⁻.p′ˢ⁻, c⁺.p′ˢ⁻)
    Gρwᵖ = δτˢ⁻ * ∂r_p′ˢ⁻ + δτᵐ⁺ * ∂r_p′★ # pressure gradient
    Gρwᵖ = with_added_mass_force(Gρwᵖ, κ, δτᵐ⁺, ∂r_p′★, ∂r_p′ˢ⁻)

    ρ′ᶜᶜᶠ★  = FT(0.5) * (c⁻.ρ′★ + c⁺.ρ′★)
    ρ′ᶜᶜᶠˢ⁻ = FT(0.5) * (c⁻.ρ′ˢ⁻ + c⁺.ρ′ˢ⁻)
    Gρwᵇ = qᵈ * g * (δτˢ⁻ * ρ′ᶜᶜᶠˢ⁻ + δτᵐ⁺ * ρ′ᶜᶜᶠ★) # buoyancy

    ∂z²_ρw′ˢ⁻ = (∂z_w⁺ - ∂z_w⁻) * Δz⁻¹ᶠ
    Gρwᵈ = - dˢ⁻ * ∂z²_ρw′ˢ⁻ # damping

    Gρwˢ = abs(δτˢ⁻) * sponge_damping(i, j, k, grid, sponge) * wᵏ

    return @inbounds wᵏ + Δτ * fw * Gˢρw[i, j, k] - Gρwᵖ - Gρwᵇ - Gρwᵈ - Gρwˢ
end

# `_post_solve_recovery!` at cell k, from the solutions of its faces and their θᴸ. Returns the change
# of the cell's pressure over the substep where the column has an added mass, `nothing` otherwise.
@inline function recover_column_cell!(i, j, k, grid, ρ′, ρθ′, ρu′, ρv′, ρ′★, ρθ′★, avg, δτᵐ⁺, wᵏ, wᵏ⁺, θᵏ, θᵏ⁺, Cᴸ, added_mass)
    Δz⁻¹ᶜ = Δz⁻¹ᶜᶜᶜ(i, j, k, grid)
    @inbounds begin
        ρ′[i, j, k]  = ρ′★[i, j, k]  - δτᵐ⁺ * ((wᵏ⁺ - wᵏ) * Δz⁻¹ᶜ)
        ρθ′ᵐ⁺ = ρθ′★[i, j, k] - δτᵐ⁺ * ((θᵏ⁺ * wᵏ⁺ - θᵏ * wᵏ) * Δz⁻¹ᶜ)
        δp′ = pressure_change(i, j, k, added_mass, Cᴸ, ρθ′, ρθ′ᵐ⁺)
        ρθ′[i, j, k] = ρθ′ᵐ⁺
        avg.u[i, j, k] += ρu′[i, j, k]
        avg.v[i, j, k] += ρv′[i, j, k]
        avg.w[i, j, k] += wᵏ
    end
    return δp′
end

# Cᴸ times the change of (ρθ)′ of cell k, read before the new value is stored
@inline pressure_change(i, j, k, ::Nothing, Cᴸ, ρθ′, ρθ′ᵐ⁺) = nothing
@inline pressure_change(i, j, k, added_mass, Cᴸ, ρθ′, ρθ′ᵐ⁺) = @inbounds Cᴸ[i, j, k] * (ρθ′ᵐ⁺ - ρθ′[i, j, k])

# The Cartesian momentum of the interior face k from the flux `Fᵏ` that the sweeps solved for, which
# the face holds and the transport average has taken (see `recover_vertical_momentum!`)
@inline store_cartesian_momentum!(ρw′, Σρw′, i, j, k, grid, ::Nothing, dynamics, δτᵐ⁺, Fᵏ, δp′⁻, δp′⁺) = nothing

@inline function store_cartesian_momentum!(ρw′, Σρw′, i, j, k, grid, added_mass, dynamics, δτᵐ⁺, Fᵏ, δp′⁻, δp′⁺)
    κ = added_mass_ratio(i, j, k, grid, added_mass)
    qᵈ = AtmosphereModels.dynamics_mass_fractionᶜᶜᶠ(i, j, k, grid, dynamics)
    δw = added_mass_momentum(κ, δτᵐ⁺, qᵈ, Δz⁻¹ᶜᶜᶠ(i, j, k, grid), δp′⁻, δp′⁺)
    @inbounds begin
        ρw′[i, j, k] = Fᵏ + δw
        Σρw′[i, j, k] += added_mass.explicit_weight * δw
    end
    return nothing
end

@kernel function _two_sweep_acoustic_column!(ρw′, ρ′, ρθ′, ρu′, ρv′, ρ′★, ρθ′★, avg, β, a, t, ::Type{F},
                                             grid, dynamics, Δτ, δτᵐ⁺, δτˢ⁻, Cᴸ, θᴸ, g, dˢ⁻,
                                             fw, Gˢρw, sponge, added_mass) where F
    i, j = @index(Global, NTuple)
    Nz = size(grid, 3)
    Φ = eltype(ρw′)
    ε = 10 * eps(Φ)

    @inbounds begin
        # Row 1 is the bottom face: f = 0, as `_build_vertical_rhs!` stores it.
        wᵏ = ρw′[i, j, 1] # old (ρw)′ of the face the sweep is at
        ϕ⁻ = convert(Φ, zero(F) / β[i, j, 1])
        ρw′[i, j, 1] = ϕ⁻

        # Upward: the right-hand side of face k and its elimination
        c⁻ = column_center_state(i, j, 1, grid, ρ′★, ρθ′★, ρ′, ρθ′, Cᴸ)
        wᵏ⁺ = ρw′[i, j, min(2, Nz + 1)]
        ∂z_w⁻ = (wᵏ⁺ - wᵏ) * Δz⁻¹ᶜᶜᶜ(i, j, 1, grid)

        for k = 2:Nz
            wᵏ = wᵏ⁺
            wᵏ⁺ = ρw′[i, j, k + 1]
            ∂z_w⁺ = (wᵏ⁺ - wᵏ) * Δz⁻¹ᶜᶜᶜ(i, j, k, grid)
            c⁺ = column_center_state(i, j, k, grid, ρ′★, ρθ′★, ρ′, ρθ′, Cᴸ)

            rhs = column_vertical_rhs(i, j, k, grid, dynamics, c⁻, c⁺, wᵏ, ∂z_w⁻, ∂z_w⁺,
                                      Δτ, δτᵐ⁺, δτˢ⁻, g, dˢ⁻, fw, Gˢρw, sponge,
                                      added_mass_ratio(i, j, k, grid, added_mass))
            fᵏ = convert(F, rhs) # rounded as the store into the source term rounds it

            # As `Oceananigans.Solvers.solve_batched_tridiagonal_system!` with a stored factorization
            βᵏ = β[i, j, k]
            ϕ★ = (fᵏ - masked_multiply(a[i, j, k - 1], ϕ⁻)) / βᵏ
            ϕ⁻ = convert(Φ, ifelse(abs(βᵏ) > ε, ϕ★, fᵏ))
            ρw′[i, j, k] = ϕ⁻

            c⁻ = c⁺
            ∂z_w⁻ = ∂z_w⁺
        end

        # Downward: back substitution of face k and recovery of cell k. The top face, outside the
        # system, keeps its value.
        wᵏ = ϕ⁻
        wᵏ⁺ = ρw′[i, j, Nz + 1]
        θᵏ = ℑbzᵃᵃᶠ(i, j, Nz, grid, θᴸ)
        θᵏ⁺ = ℑbzᵃᵃᶠ(i, j, Nz + 1, grid, θᴸ)
        δp′⁺ = recover_column_cell!(i, j, Nz, grid, ρ′, ρθ′, ρu′, ρv′, ρ′★, ρθ′★, avg, δτᵐ⁺, wᵏ, wᵏ⁺, θᵏ, θᵏ⁺, Cᴸ, added_mass)

        for k = Nz-1:-1:1
            wᵏ⁺ = wᵏ
            θᵏ⁺ = θᵏ
            wᵏ = convert(Φ, ρw′[i, j, k] - masked_multiply(t[i, j, k + 1], wᵏ⁺))
            ρw′[i, j, k] = wᵏ
            θᵏ = ℑbzᵃᵃᶠ(i, j, k, grid, θᴸ)
            δp′ = recover_column_cell!(i, j, k, grid, ρ′, ρθ′, ρu′, ρv′, ρ′★, ρθ′★, avg, δτᵐ⁺, wᵏ, wᵏ⁺, θᵏ, θᵏ⁺, Cᴸ, added_mass)
            # With an added mass the face above, whose two cells are now recovered, takes its Cartesian momentum
            store_cartesian_momentum!(ρw′, avg.w, i, j, k + 1, grid, added_mass, dynamics, δτᵐ⁺, wᵏ⁺, δp′, δp′⁺)
            δp′⁺ = δp′
        end
    end
end

function launch_column_solve!(vertical_update::TwoSweepColumn, substepper, model, stage, g, dˢ⁻)
    grid = model.grid
    arch = architecture(grid)
    (; Δτ, δτᵐ⁺, δτˢ⁻) = stage
    solver = substepper.vertical_solver
    factors = solver.factors

    launch_column_sweeps!(vertical_update, arch, grid, _two_sweep_acoustic_column!,
                          substepper.momentum_perturbation.w,
                          substepper.density_perturbation,
                          substepper.density_potential_temperature_perturbation,
                          substepper.momentum_perturbation.u,
                          substepper.momentum_perturbation.v,
                          substepper.density_predictor,
                          substepper.density_potential_temperature_predictor,
                          substepper.time_averaged_velocities,
                          factors.β, factors.a, solver.t,
                          eltype(substepper.vertical_solver_source_term),
                          grid, model.dynamics, Δτ, δτᵐ⁺, δτˢ⁻,
                          substepper.linearization_pressure_coefficient,
                          substepper.linearization_potential_temperature,
                          g, dˢ⁻, substepper.vertical_momentum_tendency_factor,
                          substepper.slow_vertical_momentum_tendency,
                          substepper.sponge,
                          substepper.added_mass)

    return nothing
end

#####
##### Launch configuration
#####
##### The sweeps are two chains of Nz dependent levels per thread, so the launch is as fast as the
##### number of columns the device keeps in flight, which the registers per thread bound: the fewer
##### registers a block of threads takes, the more blocks are resident. Blocks of at most 128
##### threads along x, rather than the 16 × 16 of Oceananigans' horizontal launches, fit more of them
##### and keep the loads of a block contiguous: on an A100 at 750 × 750 × 94 the launch takes 7.9 ms
##### against 9.9 ms, and 6.9 ms with the registers capped at 64 (`maximum_registers`).
#####

# `launch!` takes neither a workgroup nor compiler options, so the launch is configured here.
# TODO: an Oceananigans `launch!` that takes a workgroup and compiler options would replace this.
function launch_column_sweeps!(vertical_update, arch, grid, kernel!, args...)
    Nx, Ny, _ = size(grid)
    workgroup = two_sweep_workgroup(vertical_update.workgroup, Nx, Ny)
    configured_launch!(arch, kernel!, workgroup, (Nx, Ny), vertical_update.maximum_registers, args...)
    return nothing
end

# `kernel!` over the indices 1:ndrange[d] with blocks of `workgroup` threads and at most
# `maximum_registers` registers per thread on CUDA devices (`nothing`: no cap).
function configured_launch!(arch, kernel!, workgroup, ndrange, maximum_registers, args...)
    loop! = kernel!(device(arch), KernelAbstractions.StaticSize(workgroup), KernelAbstractions.StaticSize(ndrange))
    launch_with_register_cap!(register_capping_module(loop!, maximum_registers), loop!,
                              maximum_registers, convert_to_device(arch, args))
    return nothing
end

#####
##### Launch configuration of the horizontal momentum update (`LaunchConfiguration`)
#####
##### The default, `nothing`, is Oceananigans' `launch!`. A `LaunchConfiguration` launches the same
##### kernels over the same indices with other blocks,
##### and caps the registers of the step: the results are identical.
#####

launch_horizontal_momentum_update!(::Nothing, grid, kernel!, args...) =
    launch!(architecture(grid), grid, :xyz, kernel!, args...)

function launch_horizontal_momentum_update!(config::LaunchConfiguration, grid, kernel!, args...)
    ndrange = size(grid)
    configured_launch!(architecture(grid), kernel!, min.(config.workgroup, ndrange), ndrange,
                       config.maximum_registers, args...)
    return nothing
end

const two_sweep_block_size = 128

two_sweep_workgroup(::Nothing, Nx, Ny) = Nx == 1 ? (1, min(two_sweep_block_size, Ny)) : (min(two_sweep_block_size, Nx), 1)
two_sweep_workgroup(workgroup, Nx, Ny) = min.(workgroup, (Nx, Ny))

register_capping_module(loop!, ::Nothing) = nothing

# The CUDA module when `loop!` is a CUDA kernel, found through Oceananigans' CUDA extension so that
# Breeze takes no dependency on CUDA; `nothing` otherwise.
function register_capping_module(loop!, maximum_registers)
    backend = KernelAbstractions.backend(loop!)
    nameof(typeof(backend)) === :CUDABackend || return nothing
    extension = Base.get_extension(Oceananigans, :OceananigansCUDAExt)
    isnothing(extension) && return nothing
    CUDA = extension.CUDA
    return isdefined(CUDA, :CUDACore) ? CUDA.CUDACore : CUDA
end

launch_with_register_cap!(::Nothing, loop!, maximum_registers, args) = loop!(args...)

# KernelAbstractions has no register option, so this repeats what its CUDA backend does to launch a
# kernel of static size, with `maxregs`.
function launch_with_register_cap!(cuda::Module, loop!, maximum_registers, args)
    ndrange, workgroupsize, iterspace, dynamic = KernelAbstractions.launch_config(loop!, nothing, nothing)
    context = KernelAbstractions.mkcontext(loop!, ndrange, iterspace)
    threads = length(KernelAbstractions.workitems(iterspace))
    blocks = length(KernelAbstractions.blocks(iterspace))
    blocks == 0 && return nothing
    kernel_args = map(cuda.cudaconvert, (context, args...))
    kernel_types = Tuple{map(Core.Typeof, kernel_args)...}
    backend = KernelAbstractions.backend(loop!)
    kernel = cuda.cufunction(loop!.f, kernel_types; always_inline = backend.always_inline,
                             maxthreads = threads, maxregs = maximum_registers)
    kernel(kernel_args...; threads, blocks)
    return nothing
end
