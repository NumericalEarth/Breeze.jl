#####
##### MIS3C with an exact (exponential) fast gravity-wave solve in spectral × vertical-mode space
#####
##### design/mis3c_exponential_fast_operator.md (HSD decision 18). The fast operator is the linearization of
##### the discrete σ equations of HydrostaticDynamics about a resting isothermal state at `reference_temperature`,
##### in the variables δ (divergence), 𝒯 = Πⁿ ρθ′/ρⁿ, μ = pˢ′/pˢⁿ and P = H̃ 𝒯 + b̃ μ, which decouple per spherical
##### harmonic and vertical mode into oscillators x′ = c_l y + f, y′ = -λ x + h with c_l = l(l+1)/a².
##### In moist air the operator acts on the buoyancy: 𝒯 = Πⁿ (ρθᵨ)′/ρⁿ, with (ρθᵨ)′ from the increments of
##### the thermodynamic density, of the water and of the surface pressure through the tangent of the
##### formulation, frozen at the start of the step (design/moist_dynamics.md §3).
##### Each MIS stage is the plain multirate recombination of the full tendencies on the grid plus a spectral
##### correction ("correction form", §3 of the design): a divergent wind correction, and for the surface
##### pressure and the scalars the transport by the net displacement of that correction, in the flux form of
##### the model on the state frozen at the start of the step (design/moist_dynamics.md §2.3).
#####

using Breeze.TimeSteppers: multirate_infinitesimal_step_tableau, maybe_prepare_first_time_step!, store_initial_state!,
                           SSPRungeKutta3, layer_mass_scalar_names, convert_tendencies_to_layer_mass!, set_scalar_sum!
using Breeze.PressureLevelDiscretization: store_previous_surface_pressure!
using Breeze.AtmosphereModels: copy_parent!, microphysics_model_update!, end_of_microphysics_update!
using Oceananigans: prognostic_fields
using Oceananigans.TimeSteppers: TimeSteppers as OceananigansTimeSteppers, AbstractTimeStepper, tick_stage!,
                                 update_state!, compute_flux_bc_tendencies!
using Oceananigans.Utils: time_difference_in_seconds
# LinearAlgebra through SpeedyWeather, which imports it: Breeze does not depend on it
const LinearAlgebra = SpeedyWeather.LinearAlgebra
using .LinearAlgebra: eigen, inv, cond, mul!, transpose

# Internal switches of the prototype ladder (not public API).
# `FAST_CORRECTION`: `:flux`, the corrections of the surface pressure and of the scalars are the flux
# divergences of the correction transport on the frozen state; `:reference`, they are the column operators
# of the resting reference, Δσᵀ and 𝒜, applied to the net integrated divergence.
# `FAST_RESYNC`: with `:flux`, the modal pressure of a stage is recomputed from the increments that the
# stage has made, whose scalars the reference operator did not make.
# `WATER_CORRECTION`: the transported densities (the water, the other moments of the microphysics and the
# tracers) take the correction of the stage with the mass and the thermodynamic density (in flux form, or with `:reference` at the mass fraction of the frozen state);
# `false` leaves them to the plain recombination, which does not keep a uniform mass fraction uniform.
# `BUOYANCY_TANGENT`: in moist air, the modal pressure is that of the buoyancy m θᵨ, through its tangent:
# `:equilibrium`, along the adjusted partition of the water in the cloudy cells of a scheme that adjusts
# to saturation, and with the partition held elsewhere; `:held`, with the partition held everywhere;
# `:none`, the modal pressure is that of the thermodynamic density alone, as in dry air.
const FAST_CORRECTION = Ref(:flux)
const FAST_RESYNC = Ref(true)
const WATER_CORRECTION = Ref(true)
const BUOYANCY_TANGENT = Ref(:equilibrium)

struct ExponentialMultirateInfinitesimalStep{TB, U0, TG, RG, RY, TI, FT} <: AbstractTimeStepper
    tableau :: TB
    U⁰ :: U0
    Gⁿ :: TG
    stage_tendencies :: RG    # G(Yᵢ₋₁) of each stage
    stage_increments :: RY    # ΔYᵢ of each stage
    implicit_solver :: TI
    reference_temperature :: FT
    fast :: Base.RefValue{Any}  # the SpectralGravityWaveOperator, built at the first step
    validates_state :: Base.RefValue{Bool}  # whether `update_state!` checks the state: not after the stages of a step
end

# The state is checked once per step, when it is updated at the end of the step
HydrostaticEquations.validates_state(ts::ExponentialMultirateInfinitesimalStep) = ts.validates_state[]

Base.summary(::ExponentialMultirateInfinitesimalStep) = "ExponentialMultirateInfinitesimalStep(MIS3C)"

function ExponentialMultirateInfinitesimalStep(grid, prognostic_fields; reference_temperature = 240, kwargs...)
    ssp = SSPRungeKutta3(grid, prognostic_fields; kwargs...)
    FT = eltype(grid)
    copies() = map(f -> similar(f), ssp.Gⁿ)
    tableau = multirate_infinitesimal_step_tableau(Val(:MIS3C), FT)
    return ExponentialMultirateInfinitesimalStep(tableau, ssp.U⁰, ssp.Gⁿ, Tuple(copies() for _ in 1:3),
                                                 Tuple(copies() for _ in 1:3), ssp.implicit_solver,
                                                 convert(FT, reference_temperature), Ref{Any}(nothing), Ref(true))
end

OceananigansTimeSteppers.TimeStepper(::Val{:ExponentialMultirateInfinitesimalStep}, grid, prognostic_fields;
                                     reference_temperature = 240, dynamics = nothing, kwargs...) =
    ExponentialMultirateInfinitesimalStep(grid, prognostic_fields; reference_temperature, dynamics, kwargs...)

AtmosphereModels.timestepper_uses_dynamics(::Val{:ExponentialMultirateInfinitesimalStep}) = true
AtmosphereModels.validate_timestepper(::Val{:ExponentialMultirateInfinitesimalStep}, ::HydrostaticDynamics) = nothing

# The weights of the tendencies of the stages in the state at the end of a step, for what the stages do
# not correct: ΔYᵢ = Σₗ (αᵢₗ + γᵢₗ) ΔYₗ + Δt Σⱼ βᵢⱼ Gⱼ, so that the weight of Gⱼ in ΔYᵢ is
# bᵢⱼ = βᵢⱼ + Σₗ (αᵢₗ + γᵢₗ) bₗⱼ. The sedimentation of the stages books what it moved with them.
function HydrostaticEquations.stage_tendency_weights(ts::ExponentialMultirateInfinitesimalStep)
    (; α, β, γ) = ts.tableau
    b = zeros(eltype(β), 3, 3)
    for i in 1:3, j in 1:i
        b[i, j] = β[i, j]
        for l in j:i-1
            b[i, j] += (α[i, l] + γ[i, l]) * b[l, j]
        end
    end
    return (b[3, 1], b[3, 2], b[3, 3])
end

# The stages of MIS3C recombine the tendencies with weights of both signs: the condensate falls once
# per time step, after the stages (design/mis_sedimentation.md)
HydrostaticEquations.sedimentation_in_stages(::ExponentialMultirateInfinitesimalStep) = false

Oceananigans.prognostic_state(::ExponentialMultirateInfinitesimalStep) = nothing
Oceananigans.restore_prognostic_state!(ts::ExponentialMultirateInfinitesimalStep, ::Nothing) = ts

#####
##### The vertical operator (§1 of the design), built on the CPU in Float64
#####

# Layer and face Exner functions of `layer_exner_function` at the surface pressure pˢ in pure σ
function reference_exner_functions(σ, pˢ, pˢᵗ, κ)
    Nz = length(σ) - 1
    Πᶠ = [(σ[k] * pˢ / pˢᵗ)^κ for k in 1:Nz+1]
    Π = [(σ[k] * Πᶠ[k] - σ[k+1] * Πᶠ[k+1]) / ((1 + κ) * (σ[k] - σ[k+1])) for k in 1:Nz]
    return Π, Πᶠ
end

"""
    vertical_gravity_wave_matrices(σ, Tr; κ, cᵖᵈ, pˢᵗ = 1e5, pˢ = 1e5)

Return `(; M, H̃, 𝒜, b̃, Δσ)` of the linear gravity-wave operator about a resting state with layer
temperatures `Tr` (a vector, or a number for isothermal) on the σ faces `σ` (ground first).
"""
function vertical_gravity_wave_matrices(σ, Tr; κ, cᵖᵈ, pˢᵗ = 1e5, pˢ = 1e5)
    σ = collect(Float64, σ)
    Nz = length(σ) - 1
    Tr = Tr isa Number ? fill(Float64(Tr), Nz) : collect(Float64, Tr)
    Δσ = [σ[k] - σ[k+1] for k in 1:Nz]
    Π, Πᶠ = reference_exner_functions(σ, pˢ, pˢᵗ, κ)
    θ = Tr ./ Π

    H = zeros(Nz, Nz)
    for k in 1:Nz
        for j in 1:k-1
            H[k, j] = cᵖᵈ * (Πᶠ[j] - Πᶠ[j+1])
        end
        H[k, k] = cᵖᵈ * (Πᶠ[k] - Π[k])
    end

    # Running sums of continuity, W = S δ on faces 1..Nz+1
    S = zeros(Nz + 1, Nz)
    for k in 2:Nz, j in 1:Nz
        S[k, j] = Δσ[j] * ((1 - σ[k]) - (j < k ? 1 : 0))
    end

    # Interface θ of `interface_potential_temperature`
    θᶠ = zeros(Nz + 1)
    for k in 2:Nz
        ΔΠ⁻ = Π[k-1] - Πᶠ[k]
        ΔΠ⁺ = Πᶠ[k] - Π[k]
        θᶠ[k] = (ΔΠ⁻ * θ[k-1] + ΔΠ⁺ * θ[k]) / (ΔΠ⁻ + ΔΠ⁺)
    end

    A = zeros(Nz, Nz + 1)
    for k in 1:Nz
        k > 1 && (A[k, k] = (θ[k] - θᶠ[k]) / Δσ[k])
        k < Nz && (A[k, k+1] = (θᶠ[k+1] - θ[k]) / Δσ[k])
    end

    H̃ = H * LinearAlgebra.Diagonal(1 ./ Π)
    𝒜 = LinearAlgebra.Diagonal(Π) * A * S + Tr * transpose(Δσ)
    b̃ = κ * cᵖᵈ .* Tr .- (1 - κ) .* (H * θ)
    M = H̃ * 𝒜 + b̃ * transpose(Δσ)

    return (; M, H̃, 𝒜, b̃, Δσ)
end

# The matrices of the grid, from its σ faces z = 1 - σ
function grid_gravity_wave_matrices(grid, model, Tr; κ, cᵖᵈ, pˢᵗ)
    σ = 1 .- collect(Float64, Array(Oceananigans.Grids.znodes(on_architecture(CPU(), grid), Face())))
    return vertical_gravity_wave_matrices(σ, Tr; κ, cᵖᵈ, pˢᵗ)
end

# On a pressure-level grid, whose model top is at pᵗ > 0, the reference is the σ operator of the mass
# above the model top taken out (design/moist_spectral_path.md §1.3): σ = (p - pᵗ) / (pˢ - pᵗ) on the
# faces, with μ = pˢ′ / (pˢ - pᵗ) and the layer mass Δp / g in the place of ρ. For p = pᵗ + σ (pˢ - pᵗ),
# that is A = pᵗ (1 - σ) and B = σ, the continuity and the potential temperature parts of the operator are
# those of the model at any surface pressure, and its Exner functions are those of σ (pˢ - pᵗ), which
# differ from the model's by O(pᵗ / p). For other hybrid coefficients σ is taken at the standard
# pressure, and the operator is a reference only: the stages are consistent with any reference
# (correction form), and their stability is to be checked.
function grid_gravity_wave_matrices(grid::PressureLevelGrid, model, Tr; κ, cᵖᵈ, pˢᵗ)
    Nz = size(grid, 3)
    z = on_architecture(CPU(), grid.z)
    p = [Float64(z.pressure_coefficient[k]) + Float64(z.surface_pressure_coefficient[k]) * Float64(pˢᵗ) for k in 1:Nz+1]
    σ = (p .- p[end]) ./ (p[1] - p[end])
    σ[1] = 1
    σ[end] = 0
    return vertical_gravity_wave_matrices(σ, Tr; κ, cᵖᵈ, pˢᵗ)
end

#####
##### The φ-functions of the exact propagator (§2)
#####

function propagator_functions(z::Float64)
    z₀ = 1e-2
    if abs(z) ≤ z₀
        C  = 1 - z/2 + z^2/24 - z^3/720
        φ₁ = 1 - z/6 + z^2/120 - z^3/5040
        φ₂ = 1/2 - z/24 + z^2/720 - z^3/40320
        φ₃ = 1/6 - z/120 + z^2/5040 - z^3/362880
    elseif z > 0
        s = sqrt(z)
        C = cos(s)
        φ₁ = sin(s) / s
        φ₂ = (sin(s/2) / (s/2))^2 / 2
        φ₃ = (1 - φ₁) / z
    else
        s = sqrt(-z)
        C = cosh(s)
        φ₁ = sinh(s) / s
        φ₂ = (C - 1) / (-z)
        φ₃ = (φ₁ - 1) / (-z)
    end
    return C, φ₁, φ₂, φ₃
end

#####
##### The operator
#####

struct SpectralGravityWaveOperator{FT, CM, RM, RV, TB, CL, LV, MS, GA, SA, MS2, GW, BT, BM}
    Δt :: FT
    Eᵀ :: CM            # complex Nz × Nz: layer = modal * Eᵀ
    E⁻ᵀ :: CM           # modal = layer * E⁻ᵀ
    E⁻¹H̃ᵀ :: CM
    E⁻¹b̃ :: CM          # 1 × Nz
    𝒜ᵀ :: RM            # real Nz × Nz, for grid GEMMs
    Δσ :: RV            # real Nz × 1
    tables :: TB        # per stage (C, τφ₁, τ²φ₂, τ³φ₃), nlm × Nz
    c_l :: CL           # nlm × 1
    λ :: LV             # 1 × Nz
    modal :: MS         # (x, y, gδ, gP) per stage: nlm × Nz complex
    frozen :: GA        # (pˢ = N × 1, ρ = N × Nz, Π = N × Nz, Πᶠ = N × (Nz + 1)) at the start of the step; on a
                        # pressure-level grid pˢ is pˢ - pᵗ and ρ the layer mass Δp / g, the units of the
                        # increments of the scalars
    spectral :: SA      # scratch: (zero, work) spectral variables, or nothing for the batched stage
    scratch :: MS2      # modal scratch of a stage, nlm × Nz complex (`modal_scratch_names`)
    correction_mass_flux :: GW   # N × (Nz + 1): the mass flux of the correction transport through the z-faces
    tangent :: BT       # moist air: the tangent (a, e, sᵖ) of the buoyancy at the start of the step, in the
                        # units of the increments of the scalars; `nothing` in dry air
    batched :: BM       # (Eᵀ, E⁻ᵀ, E⁻¹H̃ᵀ, E⁻¹b̃) real, for the kernels of the batched stage, or nothing
end

# The tangent of the buoyancy of the frozen state: moist air only
buoyancy_tangent(model) = nothing
buoyancy_tangent(model::MoistSpectralHydrostaticModel) = buoyancy_tangent_fields(model)

# What the stage needs for the transform of the operator. Field by field: nine modal arrays and two spectral
# variables; the batched stage has methods for its two modal arrays and the real matrices of its kernels.
modal_scratch_names(transform) = (:x₀, :y₀, :fG, :f, :hG, :h, :Σβx, :Σβy, :X)
batched_modal_matrices(transform, matrices) = nothing
stage_spectral_scratch(::Nothing) = nothing

function stage_spectral_scratch(S)
    spectral = (; zero = similar(S.a), work = similar(S.a))
    fill!(spectral.zero.data, 0)
    return spectral
end

function build_fast_operator(ts, model, Δt)
    op = model.dynamics.horizontal_operator
    grid = model.grid
    arch = grid.architecture
    FT = eltype(grid)
    Nz = size(grid, 3)
    N = size(grid, 1)

    constants = model.thermodynamic_constants
    cᵖᵈ = constants.dry_air.heat_capacity
    κ = Breeze.Thermodynamics.dry_air_gas_constant(constants) / cᵖᵈ
    pˢᵗ = model.dynamics.standard_pressure

    V = grid_gravity_wave_matrices(grid, model, Float64(ts.reference_temperature); κ, cᵖᵈ, pˢᵗ)
    decomposition = eigen(V.M)
    λ = decomposition.values
    maximum(abs, imag.(λ)) ≤ 1e-10 * maximum(abs, λ) ||
        error("The gravity-wave operator of the reference has complex eigenvalues")
    λ = real.(λ)
    E = real.(decomposition.vectors)
    cond(E) < 1e4 || error("The vertical modes of the gravity-wave operator are ill-conditioned: cond(E) = $(cond(E))")
    minimum(λ) > -1e-10 * maximum(λ) || error("The reference is statically unstable: λ = $(minimum(λ))")
    E⁻¹ = inv(E)

    on_device(x) = on_architecture(arch, x)
    CT = Complex{FT}
    Eᵀ = on_device(CT.(transpose(E)))
    E⁻ᵀ = on_device(CT.(transpose(E⁻¹)))
    E⁻¹H̃ᵀ = on_device(CT.(transpose(E⁻¹ * V.H̃)))
    E⁻¹b̃ = on_device(CT.(reshape(E⁻¹ * V.b̃, 1, Nz)))
    𝒜ᵀ = on_device(FT.(transpose(V.𝒜)))
    Δσ = on_device(FT.(reshape(V.Δσ, Nz, 1)))

    spectrum = op.spectral_surface.spectrum
    l = Array(spectrum.l_indices) .- 1
    a = Float64(op.radius)
    c_l = l .* (l .+ 1) ./ a^2
    nlm = length(c_l)
    d = ts.tableau.d

    tables = map(1:3) do i
        τ = Float64(d[i] * Δt)
        C = zeros(nlm, Nz); τφ₁ = zeros(nlm, Nz); τ²φ₂ = zeros(nlm, Nz); τ³φ₃ = zeros(nlm, Nz)
        for m in 1:Nz, lm in 1:nlm
            Cᵢ, φ₁, φ₂, φ₃ = propagator_functions(c_l[lm] * λ[m] * τ^2)
            C[lm, m] = Cᵢ; τφ₁[lm, m] = τ * φ₁; τ²φ₂[lm, m] = τ^2 * φ₂; τ³φ₃[lm, m] = τ^3 * φ₃
        end
        (; C = on_device(FT.(C)), τφ₁ = on_device(FT.(τφ₁)), τ²φ₂ = on_device(FT.(τ²φ₂)), τ³φ₃ = on_device(FT.(τ³φ₃)))
    end

    real_matrices = (; Eᵀ = FT.(transpose(E)), E⁻ᵀ = FT.(transpose(E⁻¹)),
                       E⁻¹H̃ᵀ = FT.(transpose(E⁻¹ * V.H̃)), E⁻¹b̃ = FT.(reshape(E⁻¹ * V.b̃, 1, Nz)))
    batched = batched_modal_matrices(op.transform, map(on_device, real_matrices))

    modal_array() = on_device(zeros(CT, nlm, Nz))
    modal = Tuple((; x = modal_array(), y = modal_array(), gδ = modal_array(), gP = modal_array()) for _ in 1:3)
    frozen = (; pˢ = on_device(zeros(FT, N, 1)), ρ = on_device(zeros(FT, N, Nz)), Π = on_device(zeros(FT, N, Nz)),
                Πᶠ = on_device(zeros(FT, N, Nz + 1)))

    spectral = stage_spectral_scratch(op.spectral_scratch)
    scratch_names = modal_scratch_names(op.transform)

    return SpectralGravityWaveOperator(convert(FT, Δt), Eᵀ, E⁻ᵀ, E⁻¹H̃ᵀ, E⁻¹b̃, 𝒜ᵀ, Δσ, Tuple(tables),
                                       on_device(FT.(reshape(c_l, :, 1))), on_device(FT.(reshape(λ, 1, :))),
                                       modal, frozen, spectral,
                                       NamedTuple{scratch_names}(Tuple(modal_array() for _ in scratch_names)),
                                       on_device(zeros(FT, N, Nz + 1)), buoyancy_tangent(model),
                                       batched)
end

function fast_operator(ts, model, Δt)
    fast = ts.fast[]
    if isnothing(fast) || fast.Δt != Δt
        fast = build_fast_operator(ts, model, Δt)
        ts.fast[] = fast
    end
    return fast
end

freeze_linearization!(fast, model) = freeze_linearization!(model.grid, fast, model)

function freeze_linearization!(grid, fast, model)
    fast.frozen.pˢ .= surface(model.dynamics.surface_pressure)
    fast.frozen.ρ .= columns(model.dynamics.density)
    fast.frozen.Π .= columns(model.dynamics.exner_function)
    fast.frozen.Πᶠ .= columns(model.dynamics.interface_exner_function)
    freeze_buoyancy_tangent!(fast, model)
    return nothing
end

# On a pressure-level grid the model top is at pᵗ > 0, so that the mass of a column is (pˢ - pᵗ) / g,
# and the stages advance ρθ through its mass per unit area: the mass scale of a layer is Δp / g
function freeze_linearization!(grid::PressureLevelGrid, fast, model)
    dynamics = model.dynamics
    g = model.thermodynamic_constants.gravitational_acceleration
    fast.frozen.pˢ .= surface(dynamics.surface_pressure) .- dynamics.top_pressure
    launch!(grid.architecture, grid, :xyz, _compute_layer_mass!, fast.frozen.ρ,
            dynamics.pressure_coefficient, dynamics.surface_pressure_coefficient, dynamics.surface_pressure, g)
    fast.frozen.Π .= columns(dynamics.exner_function)
    fast.frozen.Πᶠ .= columns(dynamics.interface_exner_function)
    freeze_buoyancy_tangent!(fast, model)
    return nothing
end

# The tangent of the buoyancy at the state the step starts from, which `update_state!` has diagnosed.
# The formulation gives sᵖ for the mass of a layer per unit area; on the σ grid the increments of the
# scalars are per unit of the coordinate.
freeze_buoyancy_tangent!(fast, model) = nothing

function freeze_buoyancy_tangent!(fast, model::MoistSpectralHydrostaticModel)
    use_buoyancy_tangent() || return nothing
    microphysics = model.microphysics
    equilibrium = BUOYANCY_TANGENT[] === :equilibrium ? AtmosphereModels.saturation_adjusted_equilibrium(microphysics) : nothing
    compute_buoyancy_tangent!(fast.tangent, model.formulation, microphysics, model, equilibrium)
    scale_to_stage_units!(model.grid, fast.tangent.sᵖ, model.dynamics.horizontal_operator)
    return nothing
end

use_buoyancy_tangent() = BUOYANCY_TANGENT[] !== :none

scale_to_stage_units!(grid, sᵖ, op) = (columns(sᵖ) ./= op.layer_thickness; nothing)
scale_to_stage_units!(grid::PressureLevelGrid, sᵖ, op) = nothing

# The state of a stage from the initial state and the increment of the stage. On a pressure-level
# grid the scalars are recombined as masses per unit area (see `layer_mass_scalar_stages.jl`).
set_stage_state!(grid, u, u⁰, δ, scalar) = (parent(u) .= parent(u⁰) .+ parent(δ); nothing)
set_stage_state!(grid::PressureLevelGrid, u, u⁰, δ, ::Val{true}) = set_scalar_sum!(u, u⁰, δ)

#####
##### A stage
#####

# Transform the gravity-wave tendencies G of stage i to modal space: ĝδ and ĝP
function modal_tendencies!(fast, op, model, G, i, ρχ_name)
    Gs = op.grid_scratch
    S = op.spectral_scratch
    c = op.coslat
    m = fast.modal[i]
    frozen = fast.frozen

    grid_data(Gs.U) .= columns(G.u) ./ c
    grid_data(Gs.V) .= columns(G.v) ./ c
    to_spectral!(S.a, Gs.U, op)
    to_spectral!(S.b, Gs.V, op)
    divergence!(S.c, S.a, S.b, op.transform; radius = op.radius)
    mul!(m.gδ, S.c.data, fast.E⁻ᵀ)

    modal_pressure!(m.gP, fast, op, model, G, ρχ_name)
    return nothing
end

# 𝒯 = Πⁿ δ(ρθᵨ) / ρⁿ of the tendencies or of the increments δ of the prognostic variables. In dry air
# θᵨ is the potential temperature; in moist air δ(ρθᵨ) is the increment of the buoyancy, from those of
# the thermodynamic density, of the water and of the surface pressure.
function buoyancy_temperature!(𝒯, fast, model, δ, ρχ_name)
    𝒯 .= fast.frozen.Π .* columns(δ[ρχ_name]) ./ fast.frozen.ρ
    return nothing
end

function buoyancy_temperature!(𝒯, fast, model::MoistSpectralHydrostaticModel, δ, ρχ_name)
    if use_buoyancy_tangent()
        grid = model.grid
        δρq = map(name -> δ[name], water_mass_names(model))
        launch!(grid.architecture, grid, :xyz, _compute_buoyancy_temperature!, 𝒯, fast.frozen.Π, fast.frozen.ρ,
                fast.tangent, δ[ρχ_name], δρq, δ.pˢ)
    else
        𝒯 .= fast.frozen.Π .* columns(δ[ρχ_name]) ./ fast.frozen.ρ
    end
    return nothing
end

@kernel function _compute_buoyancy_temperature!(𝒯, Π⁰, ρ⁰, tangent, δρχ, δρq, δpˢ)
    i, j, k = @index(Global, NTuple)
    @inbounds 𝒯[i, k] = Π⁰[i, k] * buoyancy_increment(i, j, k, tangent, δρχ, δρq, δpˢ) / ρ⁰[i, k]
end

# The modal pressure P̂ = E⁻¹ [H̃ Πⁿ δ(ρθᵨ) / ρⁿ + b̃ δpˢ / pˢⁿ] of the tendencies or of the increments δ of
# the prognostic variables, in the units of the stages
function modal_pressure!(P̂, fast, op, model, δ, ρχ_name)
    Gs = op.grid_scratch
    S = op.spectral_scratch
    frozen = fast.frozen
    δpˢ = δ.pˢ

    buoyancy_temperature!(grid_data(Gs.work), fast, model, δ, ρχ_name)
    to_spectral!(S.d, Gs.work, op)
    grid_data(op.grid_surface) .= surface(δpˢ) ./ frozen.pˢ
    to_spectral!(op.spectral_surface, op.grid_surface, op)
    mul!(P̂, S.d.data, fast.E⁻¹H̃ᵀ)
    P̂ .+= op.spectral_surface.data .* fast.E⁻¹b̃
    return nothing
end

# The exact solve of stage i in modal space; returns the spectral layer-space correction of the
# divergence δ̂ᶜ in S.c and the net integrated divergence Î in S.d
function modal_stage!(fast, op, tableau, i, Δt)
    (; α, β, γ, d) = tableau
    m = fast.modal
    T = fast.tables[i]
    c_l = fast.c_l
    λ = fast.λ
    S = op.spectral_scratch

    (; x₀, y₀, fG, f, hG, h, Σβx, Σβy, X) = fast.scratch
    fill!(x₀, 0); fill!(y₀, 0); fill!(Σβx, 0); fill!(Σβy, 0)
    fill!(fG, 0); fill!(hG, 0)

    # The coefficients of the tableau are Float64: converted to the float type of the arrays on the host,
    # so that the broadcasts compute in that type alone (a device may have no Float64)
    FT = real(eltype(x₀))
    dᵢ = convert(FT, d[i])
    τ = convert(FT, d[i] * Δt)
    Δtᶠ = convert(FT, Δt)
    for j in 1:i-1
        αᵢⱼ = convert(FT, α[i, j])
        γᵢⱼ = convert(FT, γ[i, j] / Δt)
        x₀ .+= αᵢⱼ .* m[j].x
        y₀ .+= αᵢⱼ .* m[j].y
        fG .+= γᵢⱼ .* m[j].x
        hG .+= γᵢⱼ .* m[j].y
    end
    for j in 1:i
        βᵢⱼ = convert(FT, β[i, j])
        fG .+= βᵢⱼ .* m[j].gδ
        hG .+= βᵢⱼ .* m[j].gP
        if j > 1
            Σβx .+= βᵢⱼ .* m[j-1].x
            Σβy .+= βᵢⱼ .* m[j-1].y
        end
    end
    fG ./= dᵢ
    hG ./= dᵢ
    f .= fG .- c_l .* Σβy ./ dᵢ
    h .= hG .+ λ .* Σβx ./ dᵢ

    x = m[i].x
    y = m[i].y
    @. x = T.C * x₀ + c_l * T.τφ₁ * y₀ + T.τφ₁ * f + c_l * T.τ²φ₂ * h
    @. X = T.τφ₁ * x₀ + c_l * T.τ²φ₂ * y₀ + T.τ²φ₂ * f + c_l * T.τ³φ₃ * h
    @. y = y₀ + τ * h - λ * X

    # Corrections: xᶜ = xᵢ - x₀ - τ fᴳ, X̃ = X - Δt Σβ xⱼ₋₁, back to layers
    xᶜ = fG
    @. xᶜ = x - x₀ - τ * fG
    @. X = X - Δtᶠ * Σβx
    mul!(S.c.data, xᶜ, fast.Eᵀ)
    mul!(S.d.data, X, fast.Eᵀ)
    return nothing
end

# The grid corrections of stage i from the spectral δ̂ᶜ (S.c) and Î (S.d), added to the increments ΔY,
# with the column operators of the reference (`FAST_CORRECTION[] = :reference`)
function add_spectral_corrections!(ΔY, fast, op, ρχ_name)
    Gs = op.grid_scratch
    S = op.spectral_scratch
    frozen = fast.frozen

    UV_from_vordiv!(S.a, S.b, fast.spectral.zero, S.c, op.transform; radius = op.radius)
    to_grid!(Gs.U, S.a, op; unscale_coslat = true)
    to_grid!(Gs.V, S.b, op; unscale_coslat = true)
    to_grid!(Gs.work, S.d, op)
    Ĩ = grid_data(Gs.work)

    columns(ΔY.u) .+= grid_data(Gs.U)
    columns(ΔY.v) .+= grid_data(Gs.V)

    # ρθ: -(ρⁿ/Πⁿ) 𝒜 Ĩ (column GEMM), pˢ: -pˢⁿ Δσᵀ Ĩ
    𝒜Ĩ = grid_data(Gs.D)   # free scratch until the next tendency evaluation
    mul!(𝒜Ĩ, Ĩ, fast.𝒜ᵀ)
    columns(ΔY[ρχ_name]) .-= frozen.ρ ./ frozen.Π .* 𝒜Ĩ
    ΣĨ = view(grid_data(Gs.Fθ), :, 1:1)
    mul!(ΣĨ, Ĩ, fast.Δσ)
    # The correction of pˢ without its global mean (l = 0): Ĩ has none, but pˢⁿ Ĩ does where
    # pˢⁿ varies, and the fast waves move mass without creating it
    grid_data(op.grid_surface) .= .- frozen.pˢ .* ΣĨ
    to_spectral!(op.spectral_surface, op.grid_surface, op)
    fill!(view(op.spectral_surface.data, 1:1, :), 0)
    truncate_last_degree!(op.spectral_surface)
    to_grid!(op.grid_surface, op.spectral_surface, op)
    surface(ΔY.pˢ) .+= grid_data(op.grid_surface)
    return nothing
end

#####
##### The corrections in flux form (design/moist_dynamics.md §2.3)
#####
##### The exact solve gives the divergence correction δ̂ᶜ and the net integrated divergence Î of the
##### correction. The surface pressure and the scalars take the transport by the displacement
##### 𝐔ᶜ = ∇ ∇⁻² Î of the state frozen at the start of the step, with the operators of the model:
#####
#####   Dᶜ = ∇·(mⁿ 𝐔ᶜ),   Wᶜ the vertical mass flux of continuity for Dᶜ,   δpˢ = - g Σₖ Dᶜ,
#####   δ(m c) = - ∇·(mⁿ cⁿ 𝐔ᶜ) - (Wᶜ⁺ cᶠ⁺ - Wᶜ⁻ cᶠ⁻)   for every scalar c,
#####
##### so that the mass of a layer changes by ΔB δpˢ / g = - Dᶜ - (Wᶜ⁺ - Wᶜ⁻), a uniform c stays uniform,
##### and the integral of every scalar and of the surface pressure is kept: every term is a horizontal
##### divergence or a difference of vertical fluxes.
#####

# The value on the z-faces of the specific scalar of the frozen state: with the weights of
# `interface_potential_temperature` for the thermodynamic variable, centered for the others
struct ExnerWeightedInterface end
struct CenteredInterface end

@inline function frozen_interface_value(i, j, k, Nz, ::CenteredInterface, ρc⁰, ρ⁰, Π⁰, Πᶠ⁰)
    k⁻ = max(k - 1, 1)
    k⁺ = min(k, Nz)
    return @inbounds (ρc⁰[i, j, k⁻] / ρ⁰[i, k⁻] + ρc⁰[i, j, k⁺] / ρ⁰[i, k⁺]) / 2
end

@inline function frozen_interface_value(i, j, k, Nz, ::ExnerWeightedInterface, ρc⁰, ρ⁰, Π⁰, Πᶠ⁰)
    k⁻ = max(k - 1, 1)
    k⁺ = min(k, Nz)
    @inbounds begin
        c⁻ = ρc⁰[i, j, k⁻] / ρ⁰[i, k⁻]
        c⁺ = ρc⁰[i, j, k⁺] / ρ⁰[i, k⁺]
        ΔΠ⁻ = Π⁰[i, k⁻] - Πᶠ⁰[i, k]
        ΔΠ⁺ = Πᶠ⁰[i, k] - Π⁰[i, k⁺]
    end
    ΔΠ = ΔΠ⁻ + ΔΠ⁺
    boundary = ΔΠ == 0
    safe_ΔΠ = ifelse(boundary, one(ΔΠ), ΔΠ)
    return ifelse(boundary, c⁺, (ΔΠ⁻ * c⁻ + ΔΠ⁺ * c⁺) / safe_ΔΠ)
end

# The mass flux Wᶜ of the correction through the z-faces of a column from its divergence Dᶜ, as
# `_compute_spectral_vertical_mass_flux!`. Returns the divergence summed over the column.
@inline function correction_mass_flux!(Wᶜ, i, j, grid, B, Dᶜ)
    Nz = size(grid, 3)

    ΣD = zero(grid)
    for k in 1:Nz
        @inbounds ΣD += Dᶜ[i, k]
    end

    @inbounds begin
        Wᶜ[i, 1] = zero(grid)
        for k in 1:Nz-1
            ΔB = B[i, j, k] - B[i, j, k+1]
            Wᶜ[i, k+1] = Wᶜ[i, k] - Dᶜ[i, k] + ΔB * ΣD
        end
        Wᶜ[i, Nz+1] = zero(grid)
    end

    return ΣD
end

# The mass flux of the correction, and the correction of the surface pressure
@kernel function _compute_correction_mass_flux!(Wᶜ, δpˢ, grid, B, Dᶜ, g)
    i, j = @index(Global, NTuple)
    ΣD = correction_mass_flux!(Wᶜ, i, j, grid, B, Dᶜ)
    @inbounds δpˢ[i, 1] = - g * ΣD
end

@kernel function _add_flux_form_correction!(δρc, grid, Fᶜ, Wᶜ, ρc⁰, ρ⁰, Π⁰, Πᶠ⁰, interface)
    i, j, k = @index(Global, NTuple)
    Nz = size(grid, 3)
    c⁻ = frozen_interface_value(i, j, k, Nz, interface, ρc⁰, ρ⁰, Π⁰, Πᶠ⁰)
    c⁺ = frozen_interface_value(i, j, k + 1, Nz, interface, ρc⁰, ρ⁰, Π⁰, Πᶠ⁰)
    @inbounds δρc[i, j, k] -= (Fᶜ[i, k] + Wᶜ[i, k+1] * c⁺ - Wᶜ[i, k] * c⁻) / stage_layer_depth(i, j, k, grid)
end

# The mass per unit area of the layers of the frozen state
frozen_layer_mass!(m, grid, fast, op) = (m .= fast.frozen.ρ .* op.layer_thickness; nothing)
frozen_layer_mass!(m, grid::PressureLevelGrid, fast, op) = (m .= fast.frozen.ρ; nothing)

# The grid corrections of stage i from the spectral δ̂ᶜ (S.c) and Î (S.d), added to the increments ΔY:
# the divergent wind, and the flux form for the surface pressure and the scalars `names`, whose initial
# state `U⁰` and increments are in the units of the stages. Leaves the correction of the surface
# pressure in `op.grid_surface`.
function add_flux_form_corrections!(ΔY, U⁰, fast, op, model, names, ρχ_name)
    grid = model.grid
    arch = grid.architecture
    Gs = op.grid_scratch
    S = op.spectral_scratch
    frozen = fast.frozen
    c = op.coslat
    g = model.thermodynamic_constants.gravitational_acceleration
    B = model.dynamics.surface_pressure_coefficient

    UV_from_vordiv!(S.a, S.b, fast.spectral.zero, S.c, op.transform; radius = op.radius)
    to_grid!(Gs.U, S.a, op; unscale_coslat = true)
    to_grid!(Gs.V, S.b, op; unscale_coslat = true)
    columns(ΔY.u) .+= grid_data(Gs.U)
    columns(ΔY.v) .+= grid_data(Gs.V)

    # The mass flux of the correction transport, mⁿ 𝐔ᶜ / cos φ (free scratch until the next tendencies)
    UV_from_vordiv!(S.a, S.b, fast.spectral.zero, S.d, op.transform; radius = op.radius)
    to_grid!(Gs.Eˣ, S.a, op; unscale_coslat = true)
    to_grid!(Gs.Eʸ, S.b, op; unscale_coslat = true)
    m = grid_data(Gs.work)
    frozen_layer_mass!(m, grid, fast, op)
    mUᶜ = grid_data(Gs.Eˣ)
    mVᶜ = grid_data(Gs.Eʸ)
    mUᶜ .*= m ./ c
    mVᶜ .*= m ./ c

    # Mass: Dᶜ, Wᶜ and the correction of the surface pressure
    grid_data(Gs.U) .= mUᶜ
    grid_data(Gs.V) .= mVᶜ
    grid_divergence!(Gs.D, Gs.U, Gs.V, op)
    Wᶜ = fast.correction_mass_flux
    δpˢ = grid_data(op.grid_surface)
    launch!(arch, grid, :xy, _compute_correction_mass_flux!, Wᶜ, δpˢ, grid, B, grid_data(Gs.D), g)
    surface(ΔY.pˢ) .+= δpˢ

    # The scalars, each with the same operator on its specific value of the frozen state
    for name in names
        ρc⁰ = U⁰[name]
        interface = name === ρχ_name ? ExnerWeightedInterface() : CenteredInterface()
        grid_data(Gs.U) .= mUᶜ .* columns(ρc⁰) ./ frozen.ρ
        grid_data(Gs.V) .= mVᶜ .* columns(ρc⁰) ./ frozen.ρ
        grid_divergence!(Gs.Fθ, Gs.U, Gs.V, op)
        launch!(arch, grid, :xyz, _add_flux_form_correction!, ΔY[name], grid, grid_data(Gs.Fθ), Wᶜ,
                ρc⁰, frozen.ρ, frozen.Π, frozen.Πᶠ, interface)
    end

    return nothing
end

# The correction of the water with the column operators of the reference (design/moist_spectral_path.md
# §2.5 has the stages recombine the water as ρθ; this is what that takes). The exact fast solve corrects
# the surface pressure of the stage by δpˢ, which is in `op.grid_surface`, and with it the mass of every
# layer by ΔB δpˢ / g. The water of the layer takes the same correction at its mass fraction qⁿ of the
# start of the step,
#
#   δ(m q) = qⁿ ΔB δpˢ / g ,
#
# so that the water follows the continuity that the stage has: without it a uniform mass fraction does
# not stay uniform, because the plain recombination of the flux-form tendencies carries the water with
# the mass that the stage would have without its fast correction. The correction is not in flux form (as
# that of the surface pressure, whose global mean is removed): for a mass fraction that is not uniform
# it changes the global water at second order in the departures from the reference.
@inline stage_layer_depth(i, j, k, grid) = Δzᶜᶜᶜ(i, j, k, grid)
@inline stage_layer_depth(i, j, k, grid::PressureLevelGrid) = one(eltype(grid))

@kernel function _add_water_correction!(δρq, grid, ρq⁰, ρ⁰, B, δpˢ, g)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        δm = (B[i, j, k] - B[i, j, k+1]) * δpˢ[i, 1] / (g * stage_layer_depth(i, j, k, grid))
        δρq[i, j, k] += ρq⁰[i, j, k] / ρ⁰[i, k] * δm
    end
end

# `U⁰` and the increments are in the units of the stages (on a pressure-level grid masses per unit area,
# as `fast.frozen.ρ`; on the σ grid densities per unit of the coordinate)
function add_water_corrections!(ΔY, U⁰, fast, op, model, names)
    grid = model.grid
    g = model.thermodynamic_constants.gravitational_acceleration
    B = model.dynamics.surface_pressure_coefficient
    for name in names
        launch!(grid.architecture, grid, :xyz, _add_water_correction!,
                ΔY[name], grid, U⁰[name], fast.frozen.ρ, B, grid_data(op.grid_surface), g)
    end
    return nothing
end

# Stage i of the step with the transforms of SpeedyTransforms, field by field: the gravity-wave
# tendencies of the stage, the exact modal solve, the multirate recombination and its corrections
function exponential_stage!(model, ts, fast, op, transform, i, Δt, prognostic, names, scalar_names)
    grid = model.grid
    tableau = ts.tableau
    (; α, β, γ) = tableau
    ρχ_name = thermodynamic_density_name(model.formulation)
    flux_form = FAST_CORRECTION[] === :flux
    carried_names = WATER_CORRECTION[] ? transported_scalar_names(model) : ()

    Gᵢ = ts.stage_tendencies[i]
    for name in names
        copy_parent!(Gᵢ[name], ts.Gⁿ[name])
    end
    # On a pressure-level grid the tendencies of the scalars become those of their masses per
    # unit area, with the depths of the state they were computed on (nothing on the σ grid)
    store_previous_surface_pressure!(grid)
    convert_tendencies_to_layer_mass!(grid, Gᵢ, scalar_names)

    modal_tendencies!(fast, op, model, Gᵢ, i, ρχ_name)
    modal_stage!(fast, op, tableau, i, Δt)

    # Plain multirate recombination on the grid
    ΔYᵢ = ts.stage_increments[i]
    for name in names
        Y = parent(ΔYᵢ[name])
        FT = eltype(Y) # the coefficients enter the broadcasts in the float type of the fields
        Y .= convert(FT, Δt * β[i, 1]) .* parent(ts.stage_tendencies[1][name])
        for j in 2:i
            Y .+= convert(FT, Δt * β[i, j]) .* parent(ts.stage_tendencies[j][name])
        end
        for j in 1:i-1
            Y .+= convert(FT, α[i, j] + γ[i, j]) .* parent(ts.stage_increments[j][name])
        end
    end

    # Every transported density (the water, the other moments of the microphysics, the tracers) takes
    # the correction of the mass and of the thermodynamic density: the same transport, so that its
    # value per unit mass follows the continuity that the stage has
    if flux_form
        add_flux_form_corrections!(ΔYᵢ, ts.U⁰, fast, op, model, (ρχ_name, carried_names...), ρχ_name)
    else
        add_spectral_corrections!(ΔYᵢ, fast, op, ρχ_name)
        add_water_corrections!(ΔYᵢ, ts.U⁰, fast, op, model, carried_names)
    end

    # The modal pressure of the stage, from the increments it has made: their scalars are those of
    # the frozen state, not of the reference that the modal solve advanced
    flux_form && FAST_RESYNC[] && i < 3 && modal_pressure!(fast.modal[i].y, fast, op, model, ΔYᵢ, ρχ_name)

    # The surface pressure and the velocities first: the scalars of a pressure-level grid take
    # their density from their mass per unit area at the new surface pressure
    for name in names
        name ∈ scalar_names || set_stage_state!(grid, prognostic[name], ts.U⁰[name], ΔYᵢ[name], Val(false))
    end
    for name in scalar_names
        set_stage_state!(grid, prognostic[name], ts.U⁰[name], ΔYᵢ[name], Val(true))
    end

    return nothing
end

#####
##### Time stepping
#####

const ExponentialMultirateModel = AtmosphereModel{<:SpectralHydrostaticDynamics, <:Any, <:Any, <:ExponentialMultirateInfinitesimalStep}

function OceananigansTimeSteppers.time_step!(model::ExponentialMultirateModel, Δt; callbacks = [])
    maybe_prepare_first_time_step!(model, Δt, callbacks)

    ts = model.timestepper
    c = ts.tableau.c
    op = model.dynamics.horizontal_operator
    fast = fast_operator(ts, model, Δt)
    prognostic = prognostic_fields(model)
    names = keys(prognostic)
    scalar_names = layer_mass_scalar_names(model)

    tⁿ⁺¹ = model.clock.time + Δt
    store_initial_state!(model)
    freeze_linearization!(fast, model)

    for i in 1:3
        compute_flux_bc_tendencies!(model)
        exponential_stage!(model, ts, fast, op, op.transform, i, Δt, prognostic, names, scalar_names)

        if i < 3
            cⁱ⁻¹ = i == 1 ? zero(eltype(c)) : c[i-1]
            tick_stage!(model.clock, (c[i] - cⁱ⁻¹) * Δt)

            # The state is checked once, when it is updated at the end of the step
            ts.validates_state[] = false
            try
                update_state!(model, callbacks; compute_tendencies = true)
            finally
                ts.validates_state[] = true
            end
        end
    end

    corrected_Δt = time_difference_in_seconds(tⁿ⁺¹, model.clock.time)
    tick_stage!(model.clock, corrected_Δt, Δt)

    # The filter of moist air diagnoses the state that the last stage has left: it is checked below, projected
    ts.validates_state[] = false
    try
        AtmosphereModels.implicit_dynamics_step!(model.dynamics, model, Δt)
    finally
        ts.validates_state[] = true
    end
    update_state!(model, callbacks; compute_tendencies = true)

    # The fall of the condensate over the step, which the end of the microphysics update takes out of the column
    sediment_stage_fallout!(model, Δt)
    microphysics_model_update!(model.microphysics, model)
    end_of_microphysics_update!(model.dynamics, model)

    return nothing
end
