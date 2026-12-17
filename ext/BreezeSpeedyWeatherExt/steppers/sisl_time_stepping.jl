#####
##### Two-time-level semi-implicit semi-Lagrangian (SISL) stepper for HydrostaticSpectralDynamics
#####
# Design: hsd/design/spectral_ext_layout.md (sections 3 and 5, answers to Q1-Q11) and the slbench prototype
# (~/slbench-work/src/SISL.jl, moist BW in dycorebench/moistbw/sisl_in). Status: SKELETON on slbench/sisl-stepper.
# Registration and storage are complete; the stages marked TODO(commit 2) need hsd's transport dispatch
# (`transport(::Stepper)` trait, `SemiLagrangianTransport` methods of the six functions of table 3.1).
#
# One step, Δt (SETTLS, Hortal 2002; Diamantakis 2014):
#   1. tendencies without transport at time n (`compute_tendencies!` under `SemiLagrangianTransport`:
#      D, ∇Φ, ∇Π; no ζ, no flux divergences, no Coriolis; vertical_mass_flux = 0 and the full W deferred)
#   2. nonlinear part N = G − L x (L: the linear gravity-wave operator of the shared matrices, isothermal T_r)
#   3. departure points from V^{n+½} = 1.5 Vⁿ − 0.5 Vⁿ⁻¹ (horizontal) and W (vertical, as σ̇ or η̇)
#   4. X = x + Δt/2 (N + 2Nⁿ − Nⁿ⁻¹)… interpolated to the departure point (SETTLS); u, v by Rodrigues transport of the
#      vector plus the exact Coriolis rotation; χ and the mixing ratios per dry air (decisions 30, Q1/Q2) with the
#      BS limiter and the BC fixer
#   5. arrival: R = X_d + Δt/2 Nⁿ (as the prototype's `_arrival!`), then the per-ℓ Helmholtz solve for δ and
#      the back-substitution for ζ, χ, ln pˢ (β-off-centred, XIDT)
#   6. densities rebuilt from the new layer mass; shared end of step:
#      implicit_dynamics_step! → update_state! → microphysics_model_update! → end_of_microphysics_update!
#      (microphysics sequential, no stage microphysics: Q9)

struct SemiLagrangianSemiImplicitStep{FT, U0, TG, TI, V, S, W, I} <: AbstractTimeStepper
    U⁰ :: U0                        # state at time n (as MIS: from an inner SSPRungeKutta3)
    Gⁿ :: TG                        # tendencies without transport (transport/semilagrangian_transport.jl)
    implicit_solver :: TI
    off_centring :: FT              # β = (1 + ε)/2 of the implicit average (prototype default ε = 0)
    reference_temperature :: FT     # isothermal T_r of the linear operator (prototype: 300 K)
    departure_iterations :: Int
    interpolation :: I              # QuasiCubicSemiLagrangian() etc., semi_lagrangian_kernels.jl
    previous_state :: V             # xⁿ⁻¹ of every prognostic (correction form, SISL_INTERFACE.md)
    previous_tendencies :: S        # Gⁿ⁻¹ of every prognostic, for SETTLS
    workspace :: W                  # (geometry, buffers) of the SL kernels, built at the first step (grid-dependent)
    helmholtz :: Base.RefValue{Any} # the modal SI operator, built at the first step and when Δt changes
    first_step :: Base.RefValue{Bool}
end

Base.summary(::SemiLagrangianSemiImplicitStep) = "SemiLagrangianSemiImplicitStep(SETTLS)"

function SemiLagrangianSemiImplicitStep(grid, prognostic_fields; off_centring = 0, reference_temperature = 300,
                                        departure_iterations = 2, interpolation = SISL_DEFAULT_INTERPOLATION[], kwargs...)
    ssp = SSPRungeKutta3(grid, prognostic_fields; kwargs...)   # kwargs include `dynamics`, as for MIS
    FT = eltype(grid)
    previous_state = map(similar, prognostic_fields)
    previous_tendencies = map(similar, prognostic_fields)
    return SemiLagrangianSemiImplicitStep(ssp.U⁰, ssp.Gⁿ, ssp.implicit_solver, convert(FT, (1 + off_centring) / 2), convert(FT, reference_temperature),
                                          departure_iterations, interpolation, previous_state,
                                          previous_tendencies, Ref{Any}(nothing), Ref{Any}(nothing), Ref(true))
end

OceananigansTimeSteppers.TimeStepper(::Val{:SemiLagrangianSemiImplicitStep}, grid, prognostic_fields; dynamics = nothing, kwargs...) =
    SemiLagrangianSemiImplicitStep(grid, prognostic_fields; dynamics, kwargs...)

AtmosphereModels.timestepper_uses_dynamics(::Val{:SemiLagrangianSemiImplicitStep}) = true
AtmosphereModels.validate_timestepper(::Val{:SemiLagrangianSemiImplicitStep}, ::HydrostaticDynamics) = nothing

# Restart: what SISL carries from one step to the next. Nⁿ⁻¹ of every prognostic (SETTLS), the first-step flag,
# Vⁿ⁻¹ of the departure points (u, v, σ̇ in kernel layout) and the water totals of the final fixer. The modal
# operator and the kernel geometry are rebuilt from the model. The workspace is built lazily at the first step after
# the restart, so Vⁿ⁻¹ and the water totals wait in SISL_PENDING_RESTORE until then.
const SISL_PENDING_RESTORE = IdDict{Any, Any}()
function Oceananigans.prognostic_state(ts::SemiLagrangianSemiImplicitStep)
    ws = ts.workspace[]
    V⁻ = isnothing(ws) ? nothing : (Array(ws.buffers.u⁻), Array(ws.buffers.v⁻), Array(ws.buffers.σ̇⁻))
    water = isnothing(ws) ? nothing : ws.water[]
    return (; first_step = ts.first_step[], N⁻ = Tuple(Array(parent(f)) for f in ts.previous_tendencies),
              x⁻ = Tuple(Array(parent(f)) for f in ts.previous_state), V⁻, water)
end
Oceananigans.restore_prognostic_state!(ts::SemiLagrangianSemiImplicitStep, ::Nothing) = ts
function Oceananigans.restore_prognostic_state!(ts::SemiLagrangianSemiImplicitStep, state)
    ts.first_step[] = state.first_step
    for (f, a) in zip(ts.previous_tendencies, state.N⁻); copyto!(parent(f), a); end
    for (f, a) in zip(ts.previous_state, state.x⁻); copyto!(parent(f), a); end
    SISL_PENDING_RESTORE[ts] = (state.V⁻, state.water)
    ws = ts.workspace[]; isnothing(ws) || apply_pending_restore!(ts, ws)
    return ts
end
function apply_pending_restore!(ts, ws)
    haskey(SISL_PENDING_RESTORE, ts) || return nothing
    V⁻, water = pop!(SISL_PENDING_RESTORE, ts)
    if !isnothing(V⁻)
        copyto!(ws.buffers.u⁻, V⁻[1]); copyto!(ws.buffers.v⁻, V⁻[2]); copyto!(ws.buffers.σ̇⁻, V⁻[3])
    end
    ws.water[] = water
    return nothing
end

# Q9: microphysics runs sequentially after the dynamics, not in stages.
sedimentation_in_stages(::SemiLagrangianSemiImplicitStep) = false   # the fall over the whole step, in the shared end of step (Q9)

# The stepper is chosen by the momentum advection (decision 39 and its amendment): `advection = SemiLagrangian()` with
# `timestepper = nothing` (or `:SemiLagrangianSemiImplicitStep`) builds the SISL stepper; any other explicit choice is an error.
function AtmosphereModels.materialize_timestepper(timestepper::Union{Nothing, Symbol}, dynamics::SpectralHydrostaticDynamics,
                                                  ::SemiLagrangian, grid, prognostic_fields;
                                                  implicit_solver = nothing, dynamics_stepper_kwargs = NamedTuple(), timestepper_kwargs...)
    isnothing(timestepper) && (timestepper = :SemiLagrangianSemiImplicitStep)
    timestepper === :SemiLagrangianSemiImplicitStep ||
        throw(ArgumentError("advection = SemiLagrangian() needs the semi-Lagrangian semi-implicit step: got timestepper = :$timestepper " *
                            "(leave timestepper unset, or use :SemiLagrangianSemiImplicitStep)"))
    return OceananigansTimeSteppers.TimeStepper(Val(:SemiLagrangianSemiImplicitStep), grid, prognostic_fields; dynamics, implicit_solver,
                                                dynamics_stepper_kwargs..., timestepper_kwargs...)
end

#####
##### Semi-implicit Helmholtz operator (independent of the transport dispatch)
#####

"""
    sisl_helmholtz_inverses(V, Δt, β, radius, ℓmax)

Per-degree inverses `(I + (βΔt)² ℓ(ℓ+1)/a² M)⁻¹` of the semi-implicit divergence equation, for ℓ = 0…ℓmax, from
the gravity-wave operator `V.M` of `vertical_gravity_wave_matrices` (shared with MIS3C-exp; isothermal T_r of the
stepper). Built on the CPU in Float64; returns an `Nz × Nz × (ℓmax + 1)` array.
"""
function sisl_helmholtz_inverses(V, Δt, β, radius, ℓmax)
    M = Matrix{Float64}(V.M)
    Nz = size(M, 1)
    inverses = zeros(Nz, Nz, ℓmax + 1)
    for ℓ in 0:ℓmax
        λ = ℓ * (ℓ + 1) / radius^2
        inverses[:, :, ℓ + 1] = inv(LinearAlgebra.I + (β * Δt)^2 * λ * M)
    end
    return inverses
end

#####
##### Fields in the layout of the semi-Lagrangian kernels: (N, Nz), k = 1 at the top
#####

# Breeze stores (N, 1, Nz) with k = 1 at the ground; the kernels take (N, Nz) with k = 1 at the top.
pack_levels!(dst, field) = (dst .= reverse(view(interior(field), :, 1, :), dims = 2); dst)
unpack_levels!(field, src) = (view(interior(field), :, 1, :) .= reverse(src, dims = 2); field)

"""
    sigma_velocity!(σ̇, W, pˢ, g)

Layer-centre σ̇ (s⁻¹, positive downward as σ) in the kernel layout (N, Nz; k = 1 at the top), from the vertical mass flux
`W` (kg m⁻² s⁻¹ on the Nz + 1 faces, k = 1 at the ground, positive upward) and the surface pressure `pˢ` (N): on σ levels
the mass per unit σ is pˢ/g, so σ̇ = −g W / pˢ, averaged from the two faces of each layer.
"""
function sigma_velocity!(σ̇, W, pˢ, g, pᵗ = 0)
    Nz = size(σ̇, 2)
    Wc = (view(W, :, 1:Nz) .+ view(W, :, 2:Nz+1)) ./ 2           # layer centres, ground first
    σ̇ .= SISL_VERTICAL_SIGN[] .* reverse(-g .* Wc ./ (reshape(pˢ, :, 1) .- pᵗ), dims = 2)   # mass per unit σ: (pˢ − pᵗ)/g
    return σ̇
end

#####
##### Departure points from the model state
#####

"""
    SemiLagrangianBuffers(geometry, ntracers; ArrayType, FT)

Kernel-layout (N, Nz) buffers of the SISL step: u, v, σ̇ at time n and n − 1 (for V^{n+½} = 1.5 Vⁿ − 0.5 Vⁿ⁻¹), the
semi-Lagrangian workspace, and the per-column surface pressure.
"""
function SemiLagrangianBuffers(geometry, ntracers; ArrayType = Array, FT = Float64)
    z() = ArrayType(zeros(FT, geometry.npoints, geometry.Nz))
    return (; u = z(), v = z(), σ̇ = z(), u⁻ = z(), v⁻ = z(), σ̇⁻ = z(), pˢ = ArrayType(zeros(FT, geometry.npoints)),
              workspace = SemiLagrangianWorkspace(geometry, max(ntracers, 3); ArrayType))   # ≥ 3: the velocity is interpolated as 3 Cartesian components
end

"""
    sisl_departure_points!(buffers, geometry, u, v, W, pˢ, g, Δt; first = false, iterations = 2)

Departure points of the step from Breeze fields `u`, `v` (m s⁻¹, centres), the vertical mass flux `W` (kg m⁻² s⁻¹,
faces, an (N, Nz + 1) array) and `pˢ` (Pa, N). Writes them into `buffers.workspace` (θd, λd, sd) and keeps the
current velocities as time n − 1 for the next step. At the first step Vⁿ⁻¹ = Vⁿ.
"""
function sisl_departure_points!(b, geometry, u, v, W, pˢ, g, Δt; first = false, iterations = 2, pᵗ = 0)
    pack_levels!(b.u, u); pack_levels!(b.v, v)
    sigma_velocity!(b.σ̇, W, pˢ, g, pᵗ)
    if first
        b.u⁻ .= b.u; b.v⁻ .= b.v; b.σ̇⁻ .= b.σ̇
    end
    cartesian_wind!(b.workspace, geometry, b.u, b.v, b.σ̇, b.u⁻, b.v⁻, b.σ̇⁻, 1.5, -0.5)
    departure_points!(b.workspace, geometry, Δt; niter = iterations)
    b.u⁻ .= b.u; b.v⁻ .= b.v; b.σ̇⁻ .= b.σ̇
    return b.workspace
end

#####
##### Interpolation of carried scalars (χ, mixing ratios per dry air: Q1, Q2)
#####

"""
    sisl_interpolate_scalars!(fields, buffers, geometry, interpolation, pˢ_old, pˢ_new; limiter = true, fixer = true)

Interpolate every field of the tuple `fields` (Breeze centre fields) to the departure points held in
`buffers.workspace`, in one call of the kernels (all fields as tracers of one array). The Bermejo–Conde fixer
conserves Σ area dσ pˢ q with `pˢ_old` at departure and `pˢ_new` at arrival (per field). Results overwrite `fields`.
"""
function sisl_interpolate_scalars!(fields, b, geometry, interpolation, pˢ_old, pˢ_new; limiter = true, fixer = true)
    N = geometry.npoints; Nz = geometry.Nz; n = length(fields)
    FT = eltype(b.u)
    q = similar(b.u, N, Nz, n); qn = similar(q)
    for (t, f) in enumerate(fields)
        pack_levels!(view(q, :, :, t), f)
    end
    semi_lagrangian_interpolate!(qn, q, b.workspace, geometry, interpolation, pˢ_old, pˢ_new; limiter, fixer)
    for (t, f) in enumerate(fields)
        unpack_levels!(f, view(qn, :, :, t))
    end
    return fields
end

#####
##### The semi-implicit operator: MIS3C-exp's modal gravity-wave operator at the SISL reference, without stage tables
#####

"""
    sisl_gravity_wave_operator(ts, model, Δt)

A `SpectralGravityWaveOperator` (steppers/exponential_multirate_infinitesimal_step.jl) built from the shared gravity-wave matrices at
the isothermal reference `ts.reference_temperature`, with one set of modal arrays and no stage tables. MIS's `modal_tendencies!`,
`modal_pressure!`, `buoyancy_temperature!`, `add_spectral_corrections!` and `freeze_linearization!` read only these fields, so SISL
calls them unchanged with stage index 1. `c_l` (nlm × 1) and `λ` (1 × Nz) give the scalar SI division per (ℓ, mode).
"""
function sisl_gravity_wave_operator(ts, model, Δt)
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
    λ = real.(decomposition.values)
    E = real.(decomposition.vectors)
    minimum(λ) > -1e-10 * maximum(λ) || error("SISL: the reference is statically unstable: λ = $(minimum(λ))")
    E⁻¹ = inv(E)

    device(x) = on_architecture(arch, x)
    CT = Complex{FT}
    spectrum = op.spectral_surface.spectrum
    l = Array(spectrum.l_indices) .- 1
    c_l = l .* (l .+ 1) ./ Float64(op.radius)^2
    nlm = length(c_l)
    modal_array() = device(zeros(CT, nlm, Nz))
    modal = ((; x = modal_array(), y = modal_array(), gδ = modal_array(), gP = modal_array()),)
    frozen = (; pˢ = device(zeros(FT, N, 1)), ρ = device(zeros(FT, N, Nz)), Π = device(zeros(FT, N, Nz)),
                Πᶠ = device(zeros(FT, N, Nz + 1)))
    S = op.spectral_scratch
    spectral = (; zero = similar(S.a), work = similar(S.a))
    fill!(spectral.zero.data, 0)

    return SpectralGravityWaveOperator(convert(FT, Δt), device(CT.(transpose(E))), device(CT.(transpose(E⁻¹))),
                                       device(CT.(transpose(E⁻¹ * V.H̃))), device(CT.(reshape(E⁻¹ * V.b̃, 1, Nz))),
                                       device(FT.(transpose(V.𝒜))), device(FT.(reshape(V.Δσ, Nz, 1))), nothing,
                                       device(FT.(reshape(c_l, :, 1))), device(FT.(reshape(λ, 1, :))),
                                       modal, frozen, spectral,
                                       NamedTuple{(:x₀, :y₀, :fG, :f, :hG, :h, :Σβx, :Σβy, :X)}(Tuple(modal_array() for _ in 1:9)),
                                       device(zeros(FT, N, Nz + 1)), buoyancy_tangent(model))
end

# Built at the first step, rebuilt when Δt changes (decision 39 amendment: lazy, as MIS's fast operator)
function sisl_operator(ts, model, Δt)
    fast = ts.helmholtz[]
    if isnothing(fast) || fast.Δt != Δt
        fast = sisl_gravity_wave_operator(ts, model, Δt)
        ts.helmholtz[] = fast
    end
    return fast
end

#####
##### Interpolation of the velocity: Cartesian components to the departure points, Rodrigues transport to the arrival point,
##### exact Coriolis rotation (Q5; the prototype's `_arrival!`)
#####

@kernel inbounds = true function _velocity_to_cartesian!(X, u, v, lon, lat, np, Nz)
    I = @index(Global, Linear)
    i = (I - 1) % np + 1
    N = np * Nz
    X[I], X[I + N], X[I + 2N] = local_to_cartesian(u[I], v[I], lon[i], lat[i])
end

@kernel inbounds = true function _velocity_at_arrival!(u, v, Xd, θd, λd, lon, lat, Ω, Δt, np, Nz)
    I = @index(Global, Linear)
    i = (I - 1) % np + 1
    N = np * Nz
    FT = eltype(u)
    sλ, cλ = sincos(lon[i]); sφ, cφ = sincos(lat[i])
    x = Xd[I]; y = Xd[I + N]; z = Xd[I + 2N]
    # parallel transport d → a along the great circle (Rodrigues rotation about n = x_d × x_a): R w = c w + n×w + (n·w) n /(1 + c)
    sθd, cθd = sincos(θd[I]); sλd, cλd = sincos(λd[I])
    xd = sθd * cλd; yd = sθd * sλd; zd = cθd
    xa = cφ * cλ; ya = cφ * sλ; za = sφ
    nx = yd * za - zd * ya; ny = zd * xa - xd * za; nz = xd * ya - yd * xa
    cc = xd * xa + yd * ya + zd * za
    f1 = (nx * x + ny * y + nz * z) / (1 + cc)
    rx = cc * x + (ny * z - nz * y) + f1 * nx
    ry = cc * y + (nz * x - nx * z) + f1 * ny
    rz = cc * z + (nx * y - ny * x) + f1 * nz
    ul = -sλ * rx + cλ * ry
    vl = -sφ * cλ * rx - sφ * sλ * ry + cφ * rz
    # Coriolis: exact inertial rotation by f̄Δt, f̄ = Ω (sin φ_d + sin φ_a) (shallow atmosphere)
    sα, cα = sincos(Ω * (cθd + sφ) * Δt)
    u[I] = ul * cα + vl * sα
    v[I] = -ul * sα + vl * cα
end

"""
    sisl_interpolate_velocity!(u, v, buffers, geometry, interpolation, Ω, Δt)

Interpolate the horizontal velocity (Breeze fields, m s⁻¹) to the departure points of `buffers.workspace`. The three Cartesian
components are interpolated without limiter or fixer, transported to the arrival point by the Rodrigues rotation, projected on the
local (east, north) basis, and rotated by the exact Coriolis angle Ω (sin φ_d + sin φ_a) Δt. Results overwrite `u`, `v`.
"""
function sisl_interpolate_velocity!(u, v, b, geometry, interpolation, Ω, Δt)
    be = get_backend(b.u)
    np = geometry.npoints; Nz = geometry.Nz; FT = eltype(b.u)
    pack_levels!(b.u, u); pack_levels!(b.v, v)
    X = similar(b.u, np, Nz, 3); Xd = similar(X)
    _velocity_to_cartesian!(be, 256)(X, b.u, b.v, geometry.lon, geometry.lat, np, Nz; ndrange = np * Nz)
    ones_ = similar(b.pˢ); fill!(ones_, 1)
    semi_lagrangian_interpolate!(Xd, X, b.workspace, geometry, interpolation, ones_, ones_; limiter = false, fixer = false)
    _velocity_at_arrival!(be, 256)(b.u, b.v, Xd, b.workspace.θd, b.workspace.λd, geometry.lon, geometry.lat, FT(Ω), FT(Δt), np, Nz;
                                    ndrange = np * Nz)
    unpack_levels!(u, b.u); unpack_levels!(v, b.v)
    return u, v
end

#####
##### The semi-implicit correction (SISL_INTERFACE.md, "SISL step in correction form")
#####

"""
    sisl_semi_implicit_correction!(x, y, fast, op, model, Δt, β, ρχ_name)

Solve (I − βΔt L) δx = βΔt L y in vertical modes and add δx to the state `x` (u, v, ρχ, pˢ fields; the explicit SETTLS predictor
x*). Here `y = x* − 2xⁿ + xⁿ⁻¹` holds increments of the same fields, and L is the linear gravity-wave operator of `fast`
(∂ₜδ = c_ℓ P, ∂ₜP = −λ_m δ; MIS's conventions). Per (ℓ, m):
    δδ = βΔt c (P_y − βΔt λ δ_y) / (1 + (βΔt)² c λ),    Ĩ = βΔt (δ_y + δδ),    δP = −λ Ĩ,
mapped back to the fields by MIS's `add_spectral_corrections!` (S.c = layer δδ, S.d = layer Ĩ).
"""
function sisl_semi_implicit_correction!(x, y, fast, op, model, Δt, β, ρχ_name)
    S = op.spectral_scratch
    m = fast.modal[1]
    modal_tendencies!(fast, op, model, y, 1, ρχ_name)        # m.gδ = δ̂_y, m.gP = P̂_y (increments)
    FT = real(eltype(m.gδ))
    b = convert(FT, β * Δt)
    c = fast.c_l; λ = fast.λ
    δδ = m.x; Ĩ = m.y
    @. δδ = b * c * (m.gP - b * λ * m.gδ) / (1 + b^2 * c * λ)
    @. Ĩ = b * (m.gδ + δδ)
    mul!(S.c.data, δδ, fast.Eᵀ)
    mul!(S.d.data, Ĩ, fast.Eᵀ)
    add_spectral_corrections!(x, fast, op, ρχ_name)
    return x
end

# Switch for diagnosis: the semi-implicit correction of the fast part (on by default)
const SISL_SEMI_IMPLICIT = Ref(true)
# Diagnosis: the interpolation of a newly built stepper (QuasiCubic default; Cubic = full tricubic, less damping)
const SISL_DEFAULT_INTERPOLATION = Ref{Any}(QuasiCubicSemiLagrangian())
# Diagnosis: the θ-reference pair (stratification tendency in Gρχ + interpolation of χ − θ_ref), on by default
const SISL_THETA_REFERENCE = Ref(true)
# Diagnosis (hsd 2026-12-09): the reference advection in Gρχ with the trajectories' own σ̇ (−ρ σ̇ ∂θ_ref/∂σ) instead of the linear −ρ(AS)δ
const SISL_TRAJECTORY_REFERENCE = Ref(false)
# Diagnosis (hsd): the θ_ref subtracted before / added after the interpolation: :profile (default), :constant (its mean) or :linear (linear in σ)
const SISL_INTERP_REFERENCE = Ref(:profile)
# Diagnosis: remove the pair's curvature remainder θ_ref(σ_a) − interp(θ_ref)(σ_d) − Δt σ̇ θ_ref′ exactly after the interpolation
const SISL_REMOVE_REMAINDER = Ref(false)
# Option (B), lead 2026-12-09T11:44Z: carry T = θ Π (per mass) in the trajectories, with the source θ DΠ/Dt (κTω/p) in N and its
# linear part through L (L_T = Π L_θ); the isothermal T_r has no vertical gradient, so there is no reference pair. Test switch.
const SISL_TEMPERATURE_FORM = Ref(false)
# σ grids with the fixed-c treatment of PLVD (hsd/slbench 2026-12-09): no mass term in G, the correction converted per unit mass with θ_r,
# and the densities rescaled by pˢ_final / pˢⁿ at the end (σ: ρ ∝ pˢ in each column). Test switch.
const SISL_SIGMA_FIXED_C = Ref(true)
# with fixed c (PLVD, or σ with SISL_SIGMA_FIXED_C): scale ρχ by m(pˢ*)/m(pˢⁿ) for the operator's deviation (test switch)
const SISL_PREDICTED_MASS = Ref(true)
# the water fixer with the arrival (predicted) pˢ instead of pˢⁿ for both ends (test switch, gate-3 water budget)
const SISL_FIXER_PREDICTED_PS = Ref(false)
# Diagnosis: print which fields are non-finite after each stage of the step
const SISL_DEBUG_STAGES = Ref(false)
# Twin diagnosis (hsd): when SISL_SNAPSHOTS[] is a Dict, store a CPU copy of every field at every stage (stage => name => array)
const SISL_SNAPSHOTS = Ref{Any}(nothing)
function sisl_debug(stage, fields)
    if SISL_SNAPSHOTS[] isa AbstractDict
        SISL_SNAPSHOTS[][stage] = Dict(n => copy(Array(interior(f))) for (n, f) in pairs(fields))
    end
    SISL_DEBUG_STAGES[] || return nothing
    bad = [string(n) for (n, f) in pairs(fields) if !all(isfinite, Array(parent(f)))]
    println("SISLDEBUG ", stage, ": non-finite ", isempty(bad) ? "none" : join(bad, ","))
    return nothing
end
# Freeze the uniform reference of L once instead of every step (test of the first-order Δt dependence)
const SISL_FIXED_REFERENCE = Ref(false)
# Rescale the densities by the predicted pˢ (the correction form's rebuild); off in the split, which carries the mass term in G and L
const SISL_RESCALE_DENSITY = Ref(false)
# Diagnosis: multiplies σ̇ of the trajectories (1 = as derived, 0 = horizontal trajectories only, −1 = sign test)
const SISL_VERTICAL_SIGN = Ref(1.0)

const SemiLagrangianModel = AtmosphereModel{<:SpectralHydrostaticDynamics, <:Any, <:Any, <:SemiLagrangianSemiImplicitStep}

# σ faces (ground first) of the SI operator: on σ grids 1 − z; on a PressureLevelGrid σ = (p − p_top)/(p_surf − p_top) at the faces
# p = A + B pˢᵗ, exactly as grid_gravity_wave_matrices(::PressureLevelGrid) builds them (hsd, 2026-12-09)
sisl_sigma_faces(grid, pˢᵗ) = 1 .- collect(Float64, Array(Oceananigans.Grids.znodes(on_architecture(CPU(), grid), Face())))
function sisl_sigma_faces(grid::PressureLevelGrid, pˢᵗ)
    Nz = size(grid, 3)
    z = on_architecture(CPU(), grid.z)
    p = [Float64(z.pressure_coefficient[k]) + Float64(z.surface_pressure_coefficient[k]) * Float64(pˢᵗ) for k in 1:Nz+1]
    σ = (p .- p[end]) ./ (p[1] - p[end]); σ[1] = 1; σ[end] = 0
    return σ
end
# per-layer (ΔA, ΔB), top → ground, for the water fixer's layer mass; σ grids keep dσ pˢ
sisl_layer_AB(grid) = nothing
function sisl_layer_AB(grid::PressureLevelGrid)
    z = on_architecture(CPU(), grid.z); Nz = size(grid, 3)
    A = [Float64(z.pressure_coefficient[k]) for k in 1:Nz+1]; B = [Float64(z.surface_pressure_coefficient[k]) for k in 1:Nz+1]
    return reverse(A[1:Nz] .- A[2:Nz+1]), reverse(B[1:Nz] .- B[2:Nz+1])   # k = 1 at the ground in Breeze; kernel k = 1 at the top
end
sisl_top_pressure(grid, model) = zero(eltype(grid))
sisl_top_pressure(grid::PressureLevelGrid, model) = convert(eltype(grid), model.dynamics.top_pressure)

# Layer mass per unit area m = (ΔA + ΔB pˢ)/g (MIS's _compute_layer_mass!), and the conversion factor Δz = m/ρ from the physical
# density form of ρχ to the layer-mass form the modal operator uses on PLVD (fast.frozen.ρ = m there). On σ grids the factor is 1.
function sisl_layer_mass_factor!(F, m, grid, model)
    fill!(F, 1)
    return F
end
function sisl_layer_mass_factor!(F, m, grid::PressureLevelGrid, model)
    dynamics = model.dynamics
    g = model.thermodynamic_constants.gravitational_acceleration
    launch!(grid.architecture, grid, :xyz, _compute_layer_mass!, m,
            dynamics.pressure_coefficient, dynamics.surface_pressure_coefficient, dynamics.surface_pressure, g)
    F .= m ./ density_columns(sisl_density(model), grid)      # m is already an N × Nz array; the contract density (grid.z.density)
    return F
end

# The density of the fixed-c contract: on a PressureLevelGrid Breeze writes ρc = grid.z.density · M / m (scalar_density_from_layer_mass),
# which need not be the same field as dynamics.density (hsd check (1), 2026-12-09); on σ grids dynamics.density
sisl_density(model) = sisl_density(model.grid, model)
sisl_density(grid, model) = model.dynamics.density
sisl_density(grid::PressureLevelGrid, model) = grid.z.density

# Interior (N, 1, Nz) and column (N, Nz) views of the density, a Field on σ grids and a halo-padded offset array on PLVD
density_interior(ρ, grid) = density_interior(ρ, model.grid)
density_interior(ρ::AbstractArray, grid) = view(ρ, :, :, 1:size(grid, 3))
density_columns(ρ, grid) = columns(ρ)
density_columns(ρ::AbstractArray, grid) = view(ρ, :, 1, 1:size(grid, 3))

# Diagnosis (hsd's check): global ρχ mass Σ ρχ Δz (Δz = m/ρ of the start of the step, F) and mean c = ρχ/ρ at a stage
# Water bookkeeping per sub-step from iteration SISL_DEBUG_WATER_FROM[] on: Σ ρq·F for each moisture density (F the
# thickness weights of the step), and the column-sum fallout P accumulated by the microphysics if present.
const SISL_DEBUG_WATER_FROM = Ref(typemax(Int))
const SISL_DEBUG_WATER_F = Ref{Any}(nothing)
# Global water fixer at the final layer masses (gate 3): the SL fixer conserves Σ m(pˢⁿ) q before the correction
# changes pˢ and ρ, so the step's water is restored per moisture field at the final state, proportionally (positivity kept).
const SISL_FINAL_WATER_FIXER = Ref(true)
# water and tracers move with the trajectory only (no SETTLS N on ρq; sources in the end-of-step physics), hsd recipe
const SISL_SCALAR_PURE_TRAJECTORY = Ref(true)
const SISL_SCALAR_LIMITER = Ref(true)    # test: the limiter and local fixer of the water interpolation
const SISL_SCALAR_FINAL_PS = Ref(false)   # test: scalars × m(pˢ_final)/m(pˢ_predicted) after the correction
# PLVD: moisture densities rescaled by m(pˢ_final)/m(pˢⁿ) after the correction (constant-mixing-ratio test)
const SISL_SCALAR_MASS_RESCALE = Ref(false)
function sisl_water_totals(model)
    ws = model.timestepper.workspace[]; grid = model.grid; Nz = size(grid, 3)
    area = ws.geometry.area; ps = vec(surface(model.dynamics.surface_pressure))
    AB = sisl_layer_AB(grid)
    dA, dB = isnothing(AB) ? (zeros(Nz), -diff(Float64.(sisl_sigma_faces(grid, model.dynamics.standard_pressure)))) : (reverse(AB[1]), reverse(AB[2]))
    FT = eltype(grid); arch = grid.architecture
    m = reshape(on_architecture(arch, FT.(dA)), 1, Nz) .+ reshape(on_architecture(arch, FT.(dB)), 1, Nz) .* ps
    ρ = columns(model.dynamics.density)
    names = [n for n in keys(prognostic_fields(model)) if occursin("q", string(n))]
    return names, [sum(Float64.(area .* sum(columns(prognostic_fields(model)[n]) ./ ρ .* m, dims = 2))) for n in names]
end
function sisl_final_water_fix!(model)
    SISL_FINAL_WATER_FIXER[] || return nothing
    old = model.timestepper.workspace[].water[]; isnothing(old) && return nothing
    names, new = sisl_water_totals(model)
    for (n, wo, wn) in zip(names, old[2], new)
        wn > 0 && (parent(prognostic_fields(model)[n]) .*= convert(eltype(model.grid), wo / wn))
    end
    return nothing
end
store_water_totals!(model) = (SISL_FINAL_WATER_FIXER[] && (model.timestepper.workspace[].water[] = sisl_water_totals(model)); nothing)

function sisl_debug_water(stage, model)
    model.clock.iteration >= SISL_DEBUG_WATER_FROM[] || return nothing
    ws = model.timestepper.workspace[]; isnothing(ws) && return nothing
    grid = model.grid; Nz = size(grid, 3)
    area = Float64.(Array(ws.geometry.area)); ps = Float64.(vec(Array(surface(model.dynamics.surface_pressure))))
    AB = sisl_layer_AB(grid)
    dA, dB = isnothing(AB) ? (zeros(Nz), -diff(Float64.(sisl_sigma_faces(grid, model.dynamics.standard_pressure)))) : (reverse(AB[1]), reverse(AB[2]))
    m = (reshape(dA, 1, Nz) .+ reshape(dB, 1, Nz) .* ps) ./ 9.80616                 # kg m⁻², ground first, at the current pˢ
    ρ = Float64.(Array(columns(model.dynamics.density)))
    out = String[]; tot = 0.0
    for (n, f) in pairs(prognostic_fields(model))
        occursin("q", string(n)) || continue
        w = sum(area .* sum(Float64.(Array(columns(f))) ./ ρ .* m, dims = 2)); tot += w; push!(out, string(n, "=", w))
    end
    P = try; sum(area .* Float64.(vec(Array(interior(model.dynamics.moisture.ledger.surface_rain))))); catch; NaN; end
    println("SISLWATER it=", model.clock.iteration, " ", stage, " W=", tot, " P=", P, " W+P=", tot + P, " ", join(out, " "))
    return nothing
end

function sisl_debug_mass(stage, model, ρχ_name, F)
    SISL_DEBUG_STAGES[] || return nothing
    ρχ = Array(columns(prognostic_fields(model)[ρχ_name])); ρ = Array(density_columns(sisl_density(model), model.grid)); pˢ = Array(surface(model.dynamics.surface_pressure))
    println("SISLMASS ", stage, ": Σρχ·Δz = ", sum(ρχ .* Array(F)), "  mean c = ", sum(ρχ ./ ρ) / length(ρ), "  mean pˢ = ", sum(pˢ) / length(pˢ))
    return nothing
end

#####
##### The classical SISL split (SISL_INTERFACE.md, "3600 s instability"): L about a horizontally uniform reference
#####

# The reference of L: the horizontal means of pˢ, ρ, Π, Πᶠ of the state (a field that is the same at the departure and
# arrival points, unlike MIS's per-column frozen state), and of ρχ for the deviation of the thermodynamic density.
function freeze_uniform_reference!(fast, model, ρχ_ref, ρχ_name, F = 1)
    mean_rows(A) = sum(A, dims = 1) ./ size(A, 1)
    pᵗ = sisl_top_pressure(model.grid, model)
    fast.frozen.pˢ .= mean_rows(surface(model.dynamics.surface_pressure) .- pᵗ)
    fast.frozen.ρ .= mean_rows(columns(model.dynamics.density) .* F)          # layer mass on PLVD (F = Δz), ρ on σ grids
    fast.frozen.Π .= mean_rows(columns(model.dynamics.exner_function))
    fast.frozen.Πᶠ .= mean_rows(columns(model.dynamics.interface_exner_function))
    ρχ_ref .= mean_rows(columns(prognostic_fields(model)[ρχ_name]) .* F)      # in the operator's (layer-mass) units
    freeze_buoyancy_tangent!(fast, model)        # moist air: the tangent the modal pressure reads (as MIS's freeze_linearization!)
    return nothing
end

# e = x − x_ref (u, v about rest; ρχ about its level means; pˢ about its mean), in `e`'s storage
function deviation_from_reference!(e, x, fast, ρχ_ref, ρχ_name, F = 1, pᵗ = 0)
    for (name, f) in pairs(x); parent(e[name]) .= parent(f); end
    columns(e[ρχ_name]) .*= F
    columns(e[ρχ_name]) .-= ρχ_ref
    surface(e.pˢ) .-= pᵗ
    surface(e.pˢ) .-= fast.frozen.pˢ
    return e
end

"""
    linear_tendency!(Lx, e, fast, op, model, ρχ_name)

The linear gravity-wave tendency L e of the deviation `e` from the uniform reference, as fields (u, v, ρχ, pˢ): in modes
∂ₜδ = c_ℓ P and ∂ₜP = −λ_m δ, i.e. MIS's back-transform with S.c = c P̂ (the divergence tendency) and S.d = δ̂ (Ĩ, whose
image in P is −λ δ̂). `Lx` is zeroed first.
"""
function linear_tendency!(Lx, e, fast, op, model, ρχ_name, F = 1, m = nothing, θ_ref = nothing)
    S = op.spectral_scratch
    md = fast.modal[1]   # modal scratch (`m` is the layer mass argument)
    for f in Lx; fill!(parent(f), 0); end
    modal_tendencies!(fast, op, model, e, 1, ρχ_name)
    md.x .= fast.c_l .* md.gP
    mul!(S.c.data, md.x, fast.Eᵀ)
    mul!(S.d.data, md.gδ, fast.Eᵀ)
    add_spectral_corrections!(Lx, fast, op, ρχ_name)
    from_operator_units!(Lx, model, ρχ_name, F, m, θ_ref)
    return Lx
end

# The modal operator works in layer-mass units (δM = δ(m χ), m = Δp/g on PLVD). Back to the prognostic ρχ:
# σ grids: δ(ρχ) = δM / F (F = 1; density form, the mass part stays in ρχ, consistent with ρ(pˢ) re-diagnosis);
# PLVD: per-mass, δc = (δM − c δm)/m with δm = ΔB δpˢ/g, written as ρⁿ δc (the fixed-c contract of update_state!)
from_operator_units!(X, model, ρχ_name, F, m, θ_ref = nothing) = from_operator_units!(model.grid, X, model, ρχ_name, F, m, θ_ref)
function from_operator_units!(grid, X, model, ρχ_name, F, m, θ_ref)
    columns(X[ρχ_name]) ./= F
    if SISL_SIGMA_FIXED_C[]        # remove the mass block θ_r ρ δpˢ/pˢ: per-mass increment, written as ρⁿ δc
        θ_r = dropdims(θ_ref, dims = 1)
        pˢ = reshape(vec(surface(model.dynamics.surface_pressure)), :, 1)
        columns(X[ρχ_name]) .-= θ_r .* columns(model.dynamics.density) .* reshape(vec(surface(X.pˢ)), :, 1) ./ pˢ
    end
    return X
end
function from_operator_units!(::PressureLevelGrid, X, model, ρχ_name, F, m, θ_ref)
    dynamics = model.dynamics
    g = model.thermodynamic_constants.gravitational_acceleration
    B = Array(interior(dynamics.surface_pressure_coefficient))
    ΔB = on_architecture(model.grid.architecture, eltype(model.grid).(reshape(B[1, 1, 1:end-1] .- B[1, 1, 2:end], 1, :)))
    ρ = density_columns(sisl_density(model), model.grid)
    # the operator's mass block is θ_r δm (MIS's Tr Δσᵀ / Π): remove it with the operator's own reference θ_r, so that L stays a
    # constant-coefficient operator; the state's c would leave (θ_r − c) δm/m inside L (linear test: ρθ corr 0.9953, 20 %)
    θ_r = dropdims(θ_ref, dims = 1)                     # (1, Nz)
    columns(X[ρχ_name]) .= ρ .* (columns(X[ρχ_name]) .- θ_r .* ΔB .* surface(X.pˢ) ./ g) ./ m
    return X
end

# The linear stratification tendency of ρχ, −ρ (A S) δ (δ: layer velocity divergence of the state), added to Gρχ, so that G = L x + N
# holds for χ as it does for u, v, pˢ, and the correction form treats the buoyancy coupling implicitly (SISL_INTERFACE.md, update 3)
# DΠ/Dt at layer centres (N × Nz, ground first) = κΠ/p [B Gpˢ + σ̇ Δp/Δσ] + u ∂ₓΠ + v ∂ᵧΠ, from the state of the start of the step
function exner_lagrangian_rate(model, W, Gpˢ, g, pᵗ, σᶠ)
    grid = model.grid; Nz = size(grid, 3)
    op = model.dynamics.horizontal_operator
    constants = model.thermodynamic_constants
    κ = Breeze.Thermodynamics.dry_air_gas_constant(constants) / constants.dry_air.heat_capacity
    pˢᵗ = model.dynamics.standard_pressure
    Π = columns(model.dynamics.exner_function)
    p = pˢᵗ .* Π .^ (1 / κ)
    z = grid.z
    A = reshape(view(z.pressure_coefficient, 1:Nz+1), 1, :); B = reshape(view(z.surface_pressure_coefficient, 1:Nz+1), 1, :)
    Bc = (view(B, :, 1:Nz) .+ view(B, :, 2:Nz+1)) ./ 2
    pˢ = reshape(vec(surface(model.dynamics.surface_pressure)), :, 1)
    Δp = (view(A, :, 1:Nz) .- view(A, :, 2:Nz+1)) .+ (view(B, :, 1:Nz) .- view(B, :, 2:Nz+1)) .* pˢ
    Δσ = reshape(convert.(eltype(grid), σᶠ[1:Nz] .- σᶠ[2:Nz+1]), 1, Nz) |> x -> on_architecture(architecture(grid), x)
    σ̇ = trajectory_sigma_velocity(model, W, g, pᵗ)
    Gp = reshape(vec(Gpˢ), :, 1)
    ω = Bc .* Gp .+ σ̇ .* Δp ./ Δσ
    Gs = op.grid_scratch
    return κ .* Π ./ p .* ω .+ columns(model.velocities.u) .* grid_data(Gs.Πˣ) .+ columns(model.velocities.v) .* grid_data(Gs.Πʸ)
end

# σ̇ (s⁻¹) at layer centres, ground first, N × Nz: the same −gW/(pˢ − pᵗ) as the trajectories (sigma_velocity!), not reversed
function trajectory_sigma_velocity(model, W, g, pᵗ)
    Nz = size(model.grid, 3)
    W2 = reshape(W, size(W, 1), :)
    pˢ = reshape(vec(surface(model.dynamics.surface_pressure)), :, 1)
    Wc = (view(W2, :, 1:Nz) .+ view(W2, :, 2:Nz+1)) ./ 2
    return SISL_VERTICAL_SIGN[] .* (-g .* Wc ./ (pˢ .- pᵗ))
end

# −ρ σ̇ ∂θ_ref/∂σ at layer centres with the σ̇ the trajectories use (σ̇ = −g W/(pˢ − pᵗ), W the deferred mass flux on faces, ground first)
function sisl_interp_reference(θ_ref, geometry)
    SISL_INTERP_REFERENCE[] === :profile && return θ_ref
    SISL_INTERP_REFERENCE[] === :none && return zero(θ_ref)          # hsd: interpolate the full χ (pair = identity), (AS)δ stays in G and L
    h = vec(Array(θ_ref)); Nz = length(h)
    SISL_INTERP_REFERENCE[] === :constant && return similar(θ_ref) .= sum(h) / Nz
    σc = collect(range(1 - 0.5 / Nz, 0.5 / Nz, length = Nz))       # test only: uniform σ (the ext_sisl_step grid)
    lin = 300 .+ 100 .* (1 .- σc)
    out = similar(θ_ref); copyto!(out, reshape(lin, 1, 1, Nz)); return out
end

function add_trajectory_reference_advection!(Gρχ, model, W, dθdσ, g, pᵗ)
    σ̇ = trajectory_sigma_velocity(model, W, g, pᵗ)
    columns(Gρχ) .-= density_columns(sisl_density(model), model.grid) .* σ̇ .* dθdσ
    return nothing
end

function add_stratification_tendency!(Gρχ, model, op, ASᵀ)
    Gs = op.grid_scratch
    S = op.spectral_scratch
    c = op.coslat
    grid_data(Gs.U) .= columns(model.velocities.u) ./ c
    grid_data(Gs.V) .= columns(model.velocities.v) ./ c
    to_spectral!(S.a, Gs.U, op)
    to_spectral!(S.b, Gs.V, op)
    divergence!(S.c, S.a, S.b, op.transform; radius = op.radius)
    to_grid!(Gs.work, S.c, op)
    ASδ = grid_data(Gs.D)          # free scratch until the next tendency evaluation (as in MIS's add_spectral_corrections!)
    mul!(ASδ, grid_data(Gs.work), ASᵀ)
    columns(Gρχ) .-= columns(model.dynamics.density) .* ASδ
    return nothing
end

# The mass part of the linear ρχ tendency in density form, θ ∂ₜρ = (ρχ / pˢ) Gpˢ on σ levels (ρ ∝ pˢ in each column): added to Gρχ in
# the split step, so that G = L x + N holds for ρχ including the mass term of MIS's 𝒜 (Tr Δσᵀ), and the density is NOT rescaled by pˢ
@kernel function _add_mass_tendency!(Gρχ, ρχ, A, B, pˢ, Gpˢ)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        ΔB = B[i, j, k] - B[i, j, k+1]
        Δp = layer_pressure_thickness(i, j, k, A, B, pˢ)
        Gρχ[i, j, k] += ρχ[i, j, k] * ΔB / Δp * Gpˢ[i, j, 1]
    end
end

# On a PressureLevelGrid, Breeze carries ρc at FIXED c through update_state! (scalar_density_from_layer_mass contract, hsd 2026-12-09):
# a change of layer mass changes ρ, not χ, so no mass term belongs in Gρχ there
add_mass_tendency!(Gρχ, model, ρχ, Gpˢ) = add_mass_tendency!(model.grid, Gρχ, model, ρχ, Gpˢ)
add_mass_tendency!(::PressureLevelGrid, Gρχ, model, ρχ, Gpˢ) = nothing

function add_mass_tendency!(grid, Gρχ, model, ρχ, Gpˢ)
    SISL_SIGMA_FIXED_C[] && return nothing
    # θ ∂ₜρ with ρ = (ΔA + ΔB pˢ)/(g Δz): ρχ ΔB Gpˢ / (ΔA + ΔB pˢ); on σ grids (ΔA = 0) this is ρχ Gpˢ / pˢ
    dynamics = model.dynamics
    grid = model.grid
    launch!(grid.architecture, grid, :xyz, _add_mass_tendency!, Gρχ, ρχ, dynamics.pressure_coefficient,
            dynamics.surface_pressure_coefficient, dynamics.surface_pressure, Gpˢ)
    return nothing
end

function sisl_kernels(ts, model)
    ws = ts.workspace[]
    if isnothing(ws)
        grid = model.grid
        arch = grid.architecture
        AT = typeof(on_architecture(arch, zeros(1))).name.wrapper
        constants = model.thermodynamic_constants
        cᵖᵈ = constants.dry_air.heat_capacity
        κ = Breeze.Thermodynamics.dry_air_gas_constant(constants) / cᵖᵈ
        pˢᵗ = model.dynamics.standard_pressure
        Tr = Float64(ts.reference_temperature)
        σᶠ = sisl_sigma_faces(grid, pˢᵗ)                 # ground first; the operator's σ on σ grids and on PLVD (hsd recipe)
        geometry = SemiLagrangianGeometry(grid; ArrayType = AT, σ_faces_ground_first = σᶠ, layer_AB = sisl_layer_AB(grid))
        buffers = SemiLagrangianBuffers(geometry, length(transported_scalar_names(model)) + 1; ArrayType = AT, FT = eltype(grid))
        V = vertical_gravity_wave_matrices(σᶠ, Tr; κ, cᵖᵈ, pˢᵗ)
        Π, _ = reference_exner_functions(σᶠ, 1e5, pˢᵗ, κ)
        Nz = size(grid, 3)
        AS = LinearAlgebra.Diagonal(1 ./ Π) * (V.𝒜 .- Tr .* ones(Nz) * transpose(V.Δσ))   # the stratification block of 𝒜, per Π
        θ_ref = on_architecture(arch, eltype(grid).(reshape(Tr ./ Π, 1, 1, Nz)))
        ASᵀ = on_architecture(arch, eltype(grid).(transpose(AS)))
        σc = (σᶠ[1:Nz] .+ σᶠ[2:Nz+1]) ./ 2; θc = Tr ./ Π
        dθdσ_h = [k == 1 ? (θc[2] - θc[1]) / (σc[2] - σc[1]) : k == Nz ? (θc[Nz] - θc[Nz-1]) / (σc[Nz] - σc[Nz-1]) :
                  (θc[k+1] - θc[k-1]) / (σc[k+1] - σc[k-1]) for k in 1:Nz]
        dθdσ = on_architecture(arch, eltype(grid).(reshape(dθdσ_h, 1, Nz)))
        prognostic = prognostic_fields(model)
        scratch() = map(similar, prognostic)
        ρχ_ref = on_architecture(arch, zeros(eltype(grid), 1, Nz))
        F = on_architecture(arch, ones(eltype(grid), size(grid, 1), Nz)); m = on_architecture(arch, zeros(eltype(grid), size(grid, 1), Nz))
        ws = (; geometry, buffers, θ_ref, ASᵀ, dθdσ, Lx = scratch(), e = scratch(), N = scratch(), ρχ_ref, F, m, water = Ref{Any}(nothing))
        ts.workspace[] = ws
        apply_pending_restore!(ts, ws)
    end
    return ws
end

# φ ← φ + a Gⁿ + b Gⁿ⁻¹ on the parents (same layout)
axpby!(φ, Gⁿ, G⁻, a, b) = (parent(φ) .+= a .* parent(Gⁿ) .+ b .* parent(G⁻); φ)

"""
    time_step!(model::SemiLagrangianModel, Δt; callbacks = [])

One two-time-level SETTLS semi-implicit semi-Lagrangian step with the classical split (SISL_INTERFACE.md): L is the linear
gravity-wave operator about a horizontally uniform reference, N = G − L x the rest of the transport-free tendency (physics
included), and
    x⁺ − βΔt L x⁺ = [x + (1 − β)Δt L x + ½Δt (2Nⁿ − Nⁿ⁻¹)]_d + ½Δt Nⁿ,
with the right side R built by interpolation (u, v as a vector with Rodrigues + exact Coriolis; χ and the water mixing ratios per
unit mass, the latter limited and mass-fixed; pˢ at the arrival point) and the implicit part solved in vertical modes for the
deviation R − x_ref. The densities are rebuilt with the predicted layer mass; the end of the step is the shared one.
"""
function OceananigansTimeSteppers.time_step!(model::SemiLagrangianModel, Δt; callbacks = [])
    maybe_prepare_first_time_step!(model, Δt, callbacks)
    ts = model.timestepper
    op = model.dynamics.horizontal_operator
    prognostic = prognostic_fields(model)
    Gⁿ = ts.Gⁿ; N⁻ = ts.previous_tendencies
    ρχ_name = thermodynamic_density_name(model.formulation)
    scalar_names = transported_scalar_names(model)
    ρ = sisl_density(model)
    g = model.thermodynamic_constants.gravitational_acceleration
    FT = eltype(model.grid)
    h = convert(FT, Δt / 2)
    β = ts.off_centring
    c₁ = convert(FT, (1 - β) * Δt)

    # U⁰ = xⁿ, the plain state. Not store_initial_state!: on PLVD it also turns the scalars of U⁰ into layer masses for MIS's stages
    # (store_initial_layer_masses!), and SISL reads U⁰ as the state itself (hsd, PLVD conventions (3))
    for (u⁰, u) in zip(ts.U⁰, prognostic_fields(model)); copy_parent!(u⁰, u); end
    xⁿ = ts.U⁰
    store_previous_surface_pressure!(model.grid)      # PLVD: the layer thicknesses of the start of the step (as MIS's stages); no-op on σ
    fast = sisl_operator(ts, model, Δt)
    (; geometry, buffers, Lx, e, N, ρχ_ref, θ_ref, ASᵀ, dθdσ, F, m) = sisl_kernels(ts, model)
    ts.first_step[] && store_water_totals!(model)     # the water totals of the initial state, so the first step is fixed too
    sisl_layer_mass_factor!(F, m, model.grid, model)      # Δz = m/ρ on PLVD, 1 on σ grids
    pᵗ = sisl_top_pressure(model.grid, model)
    # the reference of L: frozen once (first step) when SISL_FIXED_REFERENCE, so that Nⁿ and Nⁿ⁻¹ are relative to the same L
    (ts.first_step[] || !SISL_FIXED_REFERENCE[]) && freeze_uniform_reference!(fast, model, ρχ_ref, ρχ_name, F)
    if SISL_THETA_REFERENCE[] && !SISL_TEMPERATURE_FORM[]
        if SISL_TRAJECTORY_REFERENCE[]
            add_trajectory_reference_advection!(Gⁿ[ρχ_name], model, op.implicit_advection.mass_flux, dθdσ, g, pᵗ)
        else
            add_stratification_tendency!(Gⁿ[ρχ_name], model, op, ASᵀ)   # G = L x + N for χ as well (update 3)
        end
    end
    add_mass_tendency!(Gⁿ[ρχ_name], model, prognostic[ρχ_name], Gⁿ.pˢ)

    DΠ = SISL_TEMPERATURE_FORM[] ? exner_lagrangian_rate(model, op.implicit_advection.mass_flux, surface(Gⁿ.pˢ), g, pᵗ, geometry_σ_faces(ts, model)) : nothing
    # Nⁿ = Gⁿ − L xⁿ
    deviation_from_reference!(e, xⁿ, fast, ρχ_ref, ρχ_name, F, pᵗ)
    linear_tendency!(Lx, e, fast, op, model, ρχ_name, F, m, θ_ref)
    for (n, G, L) in zip(N, Gⁿ, Lx); parent(n) .= parent(G) .- parent(L); end
    if SISL_TEMPERATURE_FORM[]       # N_T = Π G/ρ + θ DΠ/Dt − Π L/ρ (per mass, T units) in the ρχ slot
        ρc = density_columns(ρ, model.grid); Πc = columns(model.dynamics.exner_function)
        columns(N[ρχ_name]) .= Πc .* columns(Gⁿ[ρχ_name]) ./ ρc .+ columns(xⁿ[ρχ_name]) ./ ρc .* DΠ .- Πc .* columns(Lx[ρχ_name]) ./ ρc
    end
    if ts.first_step[]
    for (a, b) in zip(N⁻, N); parent(a) .= parent(b); end
    end

    # departure points from Vⁿ, Vⁿ⁻¹ and the deferred full mass flux of continuity
    W = op.implicit_advection.mass_flux
    pˢⁿ = vec(surface(model.dynamics.surface_pressure))
    sisl_debug("G", Gⁿ); sisl_debug("e", e); sisl_debug("Lx", Lx); sisl_debug("N", N); sisl_debug("start", prognostic)
    sisl_departure_points!(buffers, geometry, prognostic.u, prognostic.v, W, pˢⁿ, g, Δt;
                           first = ts.first_step[], iterations = ts.departure_iterations, pᵗ)

    # the departure-point part: x + (1 − β)Δt L x + ½Δt (2Nⁿ − Nⁿ⁻¹)
    departure_value!(f, x, L, n, n⁻) = (parent(f) .= parent(x) .+ c₁ .* parent(L) .+ 2h .* parent(n) .- h .* parent(n⁻); f)
    departure_value!(prognostic.u, xⁿ.u, Lx.u, N.u, N⁻.u); departure_value!(prognostic.v, xⁿ.v, Lx.v, N.v, N⁻.v)
    sisl_interpolate_velocity!(prognostic.u, prognostic.v, buffers, geometry, ts.interpolation, ΩEarth, Δt)
    sisl_debug("velocity", prognostic)
    parent(prognostic.u) .+= h .* parent(N.u); parent(prognostic.v) .+= h .* parent(N.v)

    if model.clock.iteration == SISL_DEBUG_WATER_FROM[]
        for n in scalar_names
            mx(f) = maximum(abs, Array(parent(f)))
            println("SISLSCALAR it=", model.clock.iteration, " ", n, " max|x|=", mx(xⁿ[n]), " max|G|=", mx(Gⁿ[n]), " max|N|=", mx(N[n]),
                    " max|N⁻|=", mx(N⁻[n]), " max|Lx|=", mx(Lx[n]), " Δt·max|N|/max|x|=", Δt * mx(N[n]) / mx(xⁿ[n]))
        end
    end
    names = (ρχ_name, scalar_names...)
    for name in names
        if SISL_SCALAR_PURE_TRAJECTORY[] && name !== ρχ_name
            parent(prognostic[name]) .= parent(xⁿ[name])        # water and tracers: q = ρq/ρ carried along the trajectory, no N (hsd)
        else
            departure_value!(prognostic[name], xⁿ[name], Lx[name], N[name], N⁻[name])
        end
        parent(prognostic[name]) ./= parent(ρ)                                   # per unit mass
    end
    if SISL_TEMPERATURE_FORM[]
        ρc = density_columns(ρ, model.grid); Πc = columns(model.dynamics.exner_function)
        columns(prognostic[ρχ_name]) .= Πc .* (columns(xⁿ[ρχ_name]) .+ c₁ .* columns(Lx[ρχ_name])) ./ ρc .+ 2h .* columns(N[ρχ_name]) .- h .* columns(N⁻[ρχ_name])
    end
    θᵢ = SISL_TEMPERATURE_FORM[] ? zero(θ_ref) : sisl_interp_reference(θ_ref, geometry)
    SISL_THETA_REFERENCE[] && (interior(prognostic[ρχ_name]) .-= θᵢ)      # χ − θ_ref: the reference stratification is in L, not in the trajectories
    sisl_interpolate_scalars!((prognostic[ρχ_name],), buffers, geometry, ts.interpolation, pˢⁿ, pˢⁿ; limiter = false, fixer = false)
    SISL_THETA_REFERENCE[] && (interior(prognostic[ρχ_name]) .+= θᵢ)
    if SISL_THETA_REFERENCE[] && SISL_REMOVE_REMAINDER[]
        θd = e[ρχ_name]                                        # scratch: e is recomputed by linear_tendency! in the correction
        interior(θd) .= θ_ref
        sisl_interpolate_scalars!((θd,), buffers, geometry, ts.interpolation, pˢⁿ, pˢⁿ; limiter = false, fixer = false)
        # hsd refinement: the trajectory's own displacement σ_a − σ_d (kernel layout, top first) instead of Δt σ̇ⁿ
        Np, Nzk = geometry.npoints, geometry.Nz
        σa = reshape(geometry.σ, 1, Nzk)
        Δσ_top = σa .- reshape(buffers.workspace.sd, Np, Nzk)
        Δσ = reverse(Δσ_top, dims = 2)                         # ground first
        view(interior(prognostic[ρχ_name]), :, 1, :) .-= (view(θ_ref, 1:1, 1, :) .- view(interior(θd), :, 1, :)) .- Δσ .* dθdσ
    end
    if SISL_THETA_REFERENCE[] && SISL_TRAJECTORY_REFERENCE[] && SISL_INTERP_REFERENCE[] === :none
        # hsd option (a): cancel the explicit −σ̇θ_ref′ of G exactly, so the stratification acts only through the implicit L
        σ̇θ = trajectory_sigma_velocity(model, op.implicit_advection.mass_flux, g, pᵗ) .* dθdσ
        view(interior(prognostic[ρχ_name]), :, 1, :) .+= convert(FT, Δt) .* σ̇θ
    end
    # the water fixer conserves Σ m(pˢ) q between the departure state (pˢⁿ) and the arrival layer masses (predicted pˢ)
    pˢ⁺ = SISL_FIXER_PREDICTED_PS[] ? (parent(prognostic.pˢ) .= parent(xⁿ.pˢ) .+ c₁ .* parent(Lx.pˢ) .+ 3h .* parent(N.pˢ) .- h .* parent(N⁻.pˢ);
                                       vec(surface(prognostic.pˢ))) : pˢⁿ
    isempty(scalar_names) || sisl_interpolate_scalars!(Tuple(prognostic[n] for n in scalar_names), buffers, geometry,
                                                       ts.interpolation, pˢⁿ, pˢ⁺; limiter = SISL_SCALAR_LIMITER[], fixer = SISL_SCALAR_LIMITER[])

    sisl_debug("scalars", prognostic)
    # pˢ at the arrival point (its tendency −g ΣD is the full one, so there is no departure point)
    parent(prognostic.pˢ) .= parent(xⁿ.pˢ) .+ c₁ .* parent(Lx.pˢ) .+ 3h .* parent(N.pˢ) .- h .* parent(N⁻.pˢ)

    pˢ_pred = SISL_SCALAR_FINAL_PS[] ? copy(parent(prognostic.pˢ)) : nothing
    # densities rebuilt with the layer mass of the predicted pˢ (σ levels: ρ ∝ pˢ in each column), plus ½Δt Nⁿ at arrival
    r = SISL_RESCALE_DENSITY[] ? interior(prognostic.pˢ) ./ interior(xⁿ.pˢ) : 1   # density form: the mass term is in G and L (not rescaled)
    for name in names
        SISL_TEMPERATURE_FORM[] && name === ρχ_name && continue
        if SISL_SCALAR_PURE_TRAJECTORY[] && name !== ρχ_name
            interior(prognostic[name]) .= interior(prognostic[name]) .* density_interior(ρ, model.grid) .* r
        else
            interior(prognostic[name]) .= interior(prognostic[name]) .* density_interior(ρ, model.grid) .* r .+ h .* interior(N[name])
        end
    end
    if SISL_TEMPERATURE_FORM[]        # θ = (T + ½Δt N_T)/Π at the arrival point (Π of time n), as ρχ = ρⁿ θ
        Π⁺ = columns(model.dynamics.exner_function) .* predicted_exner_ratio(model, surface(xⁿ.pˢ), surface(prognostic.pˢ))
        columns(prognostic[ρχ_name]) .= density_columns(ρ, model.grid) .* (columns(prognostic[ρχ_name]) .+ h .* columns(N[ρχ_name])) ./ Π⁺
    end

    sisl_debug("predictor", prognostic)
    # implicit part: (I − βΔt L) δ = βΔt L (R − x_ref)
    # the correction is computed in the operator's units into Lx (zeroed), its ρχ part converted back (÷ F), then added
    # fixed-c: the operator sees ρχ with the layer mass of the PREDICTED pˢ (m(pˢ*) c), not ρⁿ c (test switch)
    rpred = SISL_PREDICTED_MASS[] ? predicted_mass_ratio(model, xⁿ.pˢ, prognostic.pˢ) : nothing
    isnothing(rpred) || (columns(prognostic[ρχ_name]) .*= rpred)
    deviation_from_reference!(e, prognostic, fast, ρχ_ref, ρχ_name, F, pᵗ)
    isnothing(rpred) || (columns(prognostic[ρχ_name]) ./= rpred)
    if SISL_SEMI_IMPLICIT[]
        for f in Lx; fill!(parent(f), 0); end
        sisl_semi_implicit_correction!(Lx, e, fast, op, model, Δt, β, ρχ_name)
        from_operator_units!(Lx, model, ρχ_name, F, m, θ_ref)
        for (f, d) in zip(prognostic, Lx); parent(f) .+= parent(d); end
    end
    sisl_debug("correction", prognostic)
    if SISL_SIGMA_FIXED_C[] && !(model.grid isa PressureLevelGrid)    # ρ ∝ pˢ: the carried c at the final pˢ
        rfin = interior(prognostic.pˢ) ./ interior(xⁿ.pˢ)
        for name in names; interior(prognostic[name]) .*= rfin; end
    end
    if !isnothing(pˢ_pred) && model.grid isa PressureLevelGrid && !isempty(scalar_names)
        # the scalars at the layer mass of the FINAL pˢ (the correction moves pˢ from its predicted value)
        tmp = similar(prognostic.pˢ); parent(tmp) .= pˢ_pred
        rq = predicted_mass_ratio(model, tmp, prognostic.pˢ)
        for name in scalar_names; columns(prognostic[name]) .*= rq; end
    end
    if SISL_SCALAR_MASS_RESCALE[] && model.grid isa PressureLevelGrid && !isempty(scalar_names)
        # q carried per mass at the arrival: ρq follows the layer mass of the final pˢ (ρχ has it in the fixed-c contract)
        rq = predicted_mass_ratio(model, xⁿ.pˢ, prognostic.pˢ)
        for name in scalar_names; columns(prognostic[name]) .*= rq; end
    end
    sisl_debug_mass("(i) state set", model, ρχ_name, F)
    sisl_debug_water("(i) after SL + correction", model)

    for (a, b) in zip(N⁻, N); parent(a) .= parent(b); end
    ts.first_step[] = false

    tick_stage!(model.clock, Δt, Δt)
    AtmosphereModels.implicit_dynamics_step!(model.dynamics, model, Δt)
    sisl_debug("projection", prognostic)
    sisl_debug_mass("(ii) after projection", model, ρχ_name, F)
    sisl_final_water_fix!(model)        # after the projection: on σ it changes ρ (and so ρq/ρ), on PLVD it leaves the water alone
    sisl_debug_water("(ii) after projection", model)
    update_state!(model, callbacks; compute_tendencies = true)
    sisl_debug("update_state", prognostic)
    sisl_debug_mass("(iii) after update_state!", model, ρχ_name, F)
    sisl_debug_water("(iii) after update_state!", model)
    sediment_stage_fallout!(model, Δt)
    sisl_debug_water("(iv) after fallout", model)
    microphysics_model_update!(model.microphysics, model)
    end_of_microphysics_update!(model.dynamics, model)
    sisl_debug_water("(v) after microphysics", model)
    store_water_totals!(model)
    return nothing
end

# The SISL step needs the tendencies without transport: an Eulerian transport would count the transport twice
check_transport(::EulerianSpectralTransport, timestepper::SemiLagrangianSemiImplicitStep) =
    throw(ArgumentError("SemiLagrangianSemiImplicitStep needs semi-Lagrangian transport: build the model with " *
                        "advection = SemiLagrangian()"))

geometry_σ_faces(ts, model) = sisl_sigma_faces(model.grid, model.dynamics.standard_pressure)

# (p⁺/pⁿ)^κ at layer centres (mid-face pressures), for θ = T/Π⁺ with the Π of the predicted pˢ (the source holds B ∂ₜpˢ)
function predicted_exner_ratio(model, pˢⁿ, pˢ⁺)
    grid = model.grid; Nz = size(grid, 3); z = grid.z
    constants = model.thermodynamic_constants
    κ = Breeze.Thermodynamics.dry_air_gas_constant(constants) / constants.dry_air.heat_capacity
    A = reshape(view(z.pressure_coefficient, 1:Nz+1), 1, :); B = reshape(view(z.surface_pressure_coefficient, 1:Nz+1), 1, :)
    Ac = (view(A, :, 1:Nz) .+ view(A, :, 2:Nz+1)) ./ 2; Bc = (view(B, :, 1:Nz) .+ view(B, :, 2:Nz+1)) ./ 2
    return ((Ac .+ Bc .* reshape(vec(pˢ⁺), :, 1)) ./ (Ac .+ Bc .* reshape(vec(pˢⁿ), :, 1))) .^ κ
end

# m(pˢ*)/m(pˢⁿ) per layer (N × Nz): Δp ratio on PLVD, pˢ ratio on σ
function predicted_mass_ratio(model, pˢⁿ, pˢ⁺)
    grid = model.grid; Nz = size(grid, 3)
    a = reshape(vec(interior(pˢⁿ)), :, 1); b = reshape(vec(interior(pˢ⁺)), :, 1)
    grid isa PressureLevelGrid || return repeat(b ./ a, 1, Nz)
    z = on_architecture(CPU(), grid.z)       # GPU: the coefficients are offset device arrays; take the Nz + 1 faces on the host
    Ah = [z.pressure_coefficient[k] for k in 1:Nz+1]; Bh = [z.surface_pressure_coefficient[k] for k in 1:Nz+1]
    arch = architecture(grid)
    ΔA = on_architecture(arch, reshape(eltype(grid).(Ah[1:Nz] .- Ah[2:Nz+1]), 1, Nz))
    ΔB = on_architecture(arch, reshape(eltype(grid).(Bh[1:Nz] .- Bh[2:Nz+1]), 1, Nz))
    return (ΔA .+ ΔB .* b) ./ (ΔA .+ ΔB .* a)
end
