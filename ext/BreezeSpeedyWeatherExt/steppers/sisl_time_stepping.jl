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

# Whether the water and tracers are carried as q = ρq/ρ along the trajectory with no source term (`pure`) and whether the stage
# sources of the 1M scheme are added to them (`sources`): the two switches SISL_SCALAR_PURE_TRAJECTORY and SISL_SCALAR_SOURCES, read ONCE
# when the stepper is built and carried in its type, so that the shared code can dispatch on them (`uses_scalar_tendencies`).
struct SISLScalarMode{Pure, Sources} end
scalar_pure(::SISLScalarMode{P}) where P = P
scalar_sources(::SISLScalarMode{P, S}) where {P, S} = S

# Whether the `update_state!`s without tendencies leave out the spectral-derivative block (`Deferred = true`;
# `defers_transport_derivatives`, dynamics/diagnostics.jl). Decided ONCE, when the stepper is built, from the values of
# the microphysics' parameters (`AtmosphereModels.reads_vertical_velocity`) and the split switches; never read from a
# checkpoint: a restarted model builds it again from its own microphysics.
struct SISLDerivativeMode{Deferred} end
deferred_derivatives(::SISLDerivativeMode{D}) where D = D
sisl_derivative_mode(reads_vertical_velocity::Bool) =
    SISLDerivativeMode{!reads_vertical_velocity && SISL_SPLIT_PHYSICS[] && !SISL_SUBSTEP_ONE_UPDATE[]}()

struct SemiLagrangianSemiImplicitStep{FT, U0, TG, TI, V, S, W, I, C, M <: SISLScalarMode, DM <: SISLDerivativeMode} <: AbstractTimeStepper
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
    nesc_top_levels :: Int                 # no SETTLS extrapolation in the top k levels, ½ blend at k + 1 (`default_nesc_top_levels`)
    cache :: C                             # SISLCache: SISL's per-model state and caches (no module globals: ensembles,
                                           # several models per process)
    scalar_mode :: M                       # SISLScalarMode{pure, sources}: the values of the two Refs at construction
    derivative_mode :: DM                  # SISLDerivativeMode{deferred}: decided at construction (no runtime branch)
end

# SISL's per-model state (hsd: concretely typed, built with the stepper): only SISL-specific state, no transform scratch (D89).
# sllnps_N⁻ is SISL_SL_LNPS's N′ⁿ⁻¹ (checkpointed); sllnps, the lazily built constants of the SL ln pS term, is only touched
# inside `_sllnps_cache`, which returns it across a function barrier.
mutable struct SISLCache{V}
    sllnps_N⁻ :: Union{Nothing, V}
    sllnps :: Any
    dpdeta :: Any             # (ΔA, ΔB, Δη) rows of a hybrid grid, or nothing (the vertical mass density of the trajectories)
    store :: Dict{Any, Any}   # scratch and constant rows built lazily by the step (device arrays); they live and die with the model, are not state,
                              # and are never read from or written to a checkpoint
    pending :: Any            # (Vⁿ⁻¹, water total) of a restart, until the workspace exists
end
function sisl_cache(prognostic_array, FT)   # (not a SISLCache method: two fields, so it would replace the default constructor)
    v = similar(prognostic_array, FT, 0)
    return SISLCache{typeof(v)}(nothing, nothing, nothing, Dict{Any, Any}(), nothing)
end

Base.summary(::SemiLagrangianSemiImplicitStep) = "SemiLagrangianSemiImplicitStep(SETTLS)"

function SemiLagrangianSemiImplicitStep(grid, prognostic_fields; off_centring = 0, reference_temperature = nothing,
                                        departure_iterations = 2, interpolation = SISL_DEFAULT_INTERPOLATION[],
                                        nesc_top_pressure = NESC_TOP_PRESSURE, nesc_top_levels = nothing,
                                        scalar_mode = SISLScalarMode{SISL_SCALAR_PURE_TRAJECTORY[], SISL_SCALAR_SOURCES[]}(),
                                        derivative_mode = SISLDerivativeMode{false}(), kwargs...)
    off_centring = haskey(ENV, "SISL_EPS") ? parse(Float64, ENV["SISL_EPS"]) : off_centring   # test switch (gate-3 lid check)
    # decision 60 (lead 2026-12-12, D29 σ-first): T_r 375 K on σ grids; PLVD keeps 400 K until its restart gap is closed
    # IFS SI (default): IFS's isothermal 300 K (CY48R1 Part III). The θ-based operator needs T_r ≥ 375 (σ) / 400 (PLVD) to stay
    # statically stable: a run that turns SISL_IFS_SI off must do so BEFORE construction (or pass reference_temperature / SISL_TR)
    isnothing(reference_temperature) && (reference_temperature = SISL_IFS_SI[] ? 300 : grid isa PressureLevelGrid ? 400 : 375)
    reference_temperature = haskey(ENV, "SISL_TR") ? parse(Float64, ENV["SISL_TR"]) : reference_temperature   # test switch (hsd: IFS 350 K)
    ssp = SSPRungeKutta3(grid, prognostic_fields; kwargs...)   # kwargs include `dynamics`, as for MIS
    FT = eltype(grid)
    previous_state = map(similar, prognostic_fields)
    previous_tendencies = map(similar, prognostic_fields)
    p₀ = haskey(kwargs, :dynamics) ? Float64(kwargs[:dynamics].standard_pressure) : 1e5
    nesc_top_levels = something(nesc_top_levels, default_nesc_top_levels(grid, p₀; pressure = nesc_top_pressure))
    return SemiLagrangianSemiImplicitStep(ssp.U⁰, ssp.Gⁿ, ssp.implicit_solver, convert(FT, (1 + off_centring) / 2), convert(FT, reference_temperature),
                                          departure_iterations, interpolation, previous_state,
                                          previous_tendencies, Ref{Any}(nothing), Ref{Any}(nothing), Ref(true),
                                          nesc_top_levels, sisl_cache(parent(first(previous_state)), FT), scalar_mode, derivative_mode)
end

# The semi-Lagrangian transport under this stepper reads D, ∇Φ, ∇Π, W, ρw and `w` only from `update_state!`s with tendencies
defers_transport_derivatives(::SemiLagrangianTransport, ts::SemiLagrangianSemiImplicitStep) = deferred_derivatives(ts.derivative_mode)

# The two Refs are construction-time defaults of `scalar_mode`: flipping one afterwards used to change a running model, and now is an error
function check_scalar_mode(ts::SemiLagrangianSemiImplicitStep)
    m = ts.scalar_mode
    (SISL_SCALAR_PURE_TRAJECTORY[] == scalar_pure(m) && SISL_SCALAR_SOURCES[] == scalar_sources(m)) && return nothing
    throw(ArgumentError("SISL_SCALAR_PURE_TRAJECTORY / SISL_SCALAR_SOURCES changed after the stepper was built (it carries " *
                        "$(typeof(m)) in its type): set them before building the model, or pass scalar_mode = SISLScalarMode{pure, sources}()"))
end

# Under pure trajectories without sources SISL never reads the scalar tendencies of update_state! (ρqᵉ, ρqʳ, ρqˢⁿ, ρe): the shared code skips them
AtmosphereModels.uses_scalar_tendencies(::SemiLagrangianSemiImplicitStep{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, SISLScalarMode{true, false}}) = false

OceananigansTimeSteppers.TimeStepper(::Val{:SemiLagrangianSemiImplicitStep}, grid, prognostic_fields; dynamics = nothing, kwargs...) =
    SemiLagrangianSemiImplicitStep(grid, prognostic_fields; dynamics, kwargs...)

AtmosphereModels.timestepper_uses_dynamics(::Val{:SemiLagrangianSemiImplicitStep}) = true
AtmosphereModels.validate_timestepper(::Val{:SemiLagrangianSemiImplicitStep}, ::HydrostaticDynamics) = nothing

# Restart: what SISL carries from one step to the next. Nⁿ⁻¹ of every prognostic (SETTLS), the first-step flag,
# Vⁿ⁻¹ of the departure points (u, v, σ̇ in kernel layout) and the water totals of the final fixer. The modal
# operator and the kernel geometry are rebuilt from the model. The workspace is built lazily at the first step after
# the restart, so Vⁿ⁻¹ and the water totals wait in the stepper cache (`cache.pending`) until then.
# the per-model store of the lazily built device arrays (a model of another stepper: nothing is kept)
sisl_store(model) = model.timestepper isa SemiLagrangianSemiImplicitStep ? model.timestepper.cache.store : Dict{Any, Any}()
function Oceananigans.prognostic_state(ts::SemiLagrangianSemiImplicitStep)
    ws = ts.workspace[]
    V⁻ = isnothing(ws) ? nothing : (Array(ws.buffers.u⁻), Array(ws.buffers.v⁻), Array(ws.buffers.σ̇⁻))
    water = isnothing(ws) || isnothing(ws.water[]) ? nothing : Array(ws.water[])   # the 1 × 1 water total, to the host
    return (; first_step = ts.first_step[], N⁻ = Tuple(Array(parent(f)) for f in ts.previous_tendencies),
              x⁻ = Tuple(Array(parent(f)) for f in ts.previous_state), V⁻, water,
              sl_lnps_N⁻ = (N⁻ = ts.cache.sllnps_N⁻; isnothing(N⁻) ? nothing : Array(N⁻)))   # SISL_SL_LNPS's N′ⁿ⁻¹
end
Oceananigans.restore_prognostic_state!(ts::SemiLagrangianSemiImplicitStep, ::Nothing) = ts
function Oceananigans.restore_prognostic_state!(ts::SemiLagrangianSemiImplicitStep, state)
    ts.first_step[] = state.first_step
    for (f, a) in zip(ts.previous_tendencies, state.N⁻); copyto!(parent(f), a); end
    for (f, a) in zip(ts.previous_state, state.x⁻); copyto!(parent(f), a); end
    N⁻ = hasproperty(state, :sl_lnps_N⁻) ? state.sl_lnps_N⁻ : nothing
    ts.cache.sllnps_N⁻ = isnothing(N⁻) ? nothing : copyto!(similar(parent(first(ts.previous_state)), eltype(N⁻), length(N⁻)), N⁻)   # to the device
    ts.cache.pending = (state.V⁻, state.water)
    ws = ts.workspace[]; isnothing(ws) || apply_pending_restore!(ts, ws)
    return ts
end
function apply_pending_restore!(ts, ws)
    isnothing(ts.cache.pending) && return nothing
    V⁻, water = ts.cache.pending; ts.cache.pending = nothing
    if !isnothing(V⁻)
        copyto!(ws.buffers.u⁻, V⁻[1]); copyto!(ws.buffers.v⁻, V⁻[2]); copyto!(ws.buffers.σ̇⁻, V⁻[3])
    end
    # the water total, to the device (older checkpoints hold (names, per-species totals): their sum)
    W = water isa Tuple ? sum(water[2]) : water
    ws.water[] = isnothing(W) ? nothing : copyto!(similar(ws.geometry.area, Float64, 1, 1), reshape(Float64[sum(W)], 1, 1))
    return nothing
end

# Q9: microphysics runs sequentially after the dynamics, not in stages.
sedimentation_in_stages(::SemiLagrangianSemiImplicitStep) = false   # the fall over the whole step, in the shared end of step (Q9)
# hsd 2026-12-10: the microphysics' sink budgets (Patankar fraction) limit each sink over stage_time_step; SISL applies
# Gⁿ (and its scalar sources Δt Gⁿ) over the whole next step, so the stage interval is the step itself. The generic
# fallback (adaptive_advection_timestep) did not know it, which let the 1M sinks overshoot over 2400 s.
const SISL_STAGE_DT = Ref(true)
const SISL_STAGE_DT_REPORTED = Ref(false)
@inline function AtmosphereModels.stage_time_step(ts::SemiLagrangianSemiImplicitStep, clock)
    generic = Oceananigans.Advection.adaptive_advection_timestep(ts, clock)
    if !SISL_STAGE_DT_REPORTED[] && clock.iteration > 0
        SISL_STAGE_DT_REPORTED[] = true; println("SISL stage_time_step: generic = ", generic, " s, last_Δt = ", clock.last_Δt, " s, using ", SISL_STAGE_DT[] ? "last_Δt" : "generic")
    end
    return SISL_STAGE_DT[] ? clock.last_Δt : generic
end

# The end of the SL step: the shared `implicit_dynamics_step!` (water fill, projection, vertical diffusion) on the dynamics'
# operator, as for every stepper (D89: one transform object, owned by the dynamics)
sisl_end_of_step!(model, Δt) = AtmosphereModels.implicit_dynamics_step!(model.dynamics, model, Δt)

# The stepper is chosen by the momentum advection (decision 39 and its amendment): `advection = SemiLagrangian()` with
# `timestepper = nothing` (or `:SemiLagrangianSemiImplicitStep`) builds the SISL stepper; any other explicit choice is an error.
function AtmosphereModels.materialize_timestepper(timestepper::Union{Nothing, Symbol}, dynamics::SpectralDynamics,
                                                  ::SemiLagrangian, grid, prognostic_fields;
                                                  implicit_solver = nothing, dynamics_stepper_kwargs = NamedTuple(),
                                                  microphysics_reads_vertical_velocity = true, timestepper_kwargs...)
    isnothing(timestepper) && (timestepper = :SemiLagrangianSemiImplicitStep)
    timestepper === :SemiLagrangianSemiImplicitStep ||
        throw(ArgumentError("advection = SemiLagrangian() needs the semi-Lagrangian semi-implicit step: got timestepper = :$timestepper " *
                            "(leave timestepper unset, or use :SemiLagrangianSemiImplicitStep)"))
    # (an internal `derivative_mode` in `timestepper_kwargs`, as for `scalar_mode`, overrides the choice: tests of the full path)
    stepper_kwargs = merge((; derivative_mode = sisl_derivative_mode(microphysics_reads_vertical_velocity)), timestepper_kwargs)
    return OceananigansTimeSteppers.TimeStepper(Val(:SemiLagrangianSemiImplicitStep), grid, prognostic_fields; dynamics, implicit_solver,
                                                dynamics_stepper_kwargs..., stepper_kwargs...)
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
# One kernel for any number of fields, and no reversed temporary (the broadcast of reverse(...) allocated one per field).
@inline _pack_each!(q, i, k, Nz, t) = nothing
@inline function _pack_each!(q, i, k, Nz, t, f, rest...)
    @inbounds q[i, k, t] = f[i, 1, Nz + 1 - k]
    _pack_each!(q, i, k, Nz, t + 1, rest...)
end
@inline _unpack_each!(q, i, k, Nz, t) = nothing
@inline function _unpack_each!(q, i, k, Nz, t, f, rest...)
    @inbounds f[i, 1, Nz + 1 - k] = q[i, k, t]
    _unpack_each!(q, i, k, Nz, t + 1, rest...)
end
@kernel function _pack_levels!(q, Nz, fs)
    i, k = @index(Global, NTuple)
    _pack_each!(q, i, k, Nz, 1, fs...)
end
@kernel function _unpack_levels!(q, Nz, fs)
    i, k = @index(Global, NTuple)
    _unpack_each!(q, i, k, Nz, 1, fs...)
end
as3(a) = ndims(a) == 3 ? a : reshape(a, size(a, 1), size(a, 2), 1)
function pack_levels!(dst, fields::Tuple)
    q = as3(dst); N, Nz = size(q, 1), size(q, 2)
    _pack_levels!(get_backend(q), (16, 16))(q, Nz, map(interior, fields); ndrange = (N, Nz))
    return dst
end
function unpack_levels!(fields::Tuple, src)
    q = as3(src); N, Nz = size(q, 1), size(q, 2)
    _unpack_levels!(get_backend(q), (16, 16))(q, Nz, map(interior, fields); ndrange = (N, Nz))
    return fields
end
pack_levels!(dst, field) = pack_levels!(dst, (field,))
unpack_levels!(field, src) = (unpack_levels!((field,), src); field)

"""
    sigma_velocity!(σ̇, W, pˢ, g)

Layer-centre σ̇ (s⁻¹, positive downward as σ) in the kernel layout (N, Nz; k = 1 at the top), from the vertical mass flux
`W` (kg m⁻² s⁻¹ on the Nz + 1 faces, k = 1 at the ground, positive upward) and the surface pressure `pˢ` (N): on σ levels
the mass per unit σ is pˢ/g, so σ̇ = −g W / pˢ, averaged from the two faces of each layer.
"""
function sigma_velocity!(σ̇, W, pˢ, g, pᵗ = 0; dpdeta = nothing)
    Nz = size(σ̇, 2)
    Wc = (view(W, :, 1:Nz) .+ view(W, :, 2:Nz+1)) ./ 2           # layer centres, ground first
    SISL_WTOP[] && println("SISL_WTOP max|W| top face=", maximum(abs, view(W, :, Nz+1)), " face below=", maximum(abs, view(W, :, Nz)), " ground face=", maximum(abs, view(W, :, 1)), " mid=", maximum(abs, view(W, :, Nz ÷ 2)))
    SISL_WTOP_ZERO[] && (view(W, :, Nz+1) .= 0)
    SISL_WTOP_ZERO[] && (Wc = (view(W, :, 1:Nz) .+ view(W, :, 2:Nz+1)) ./ 2)
    σ̇ .= SISL_VERTICAL_SIGN[] .* reverse(-g .* Wc ./ vertical_mass_density(dpdeta, pˢ, pᵗ, eltype(σ̇)), dims = 2)
    SISL_TOP_SIGDOT_ZERO[] && (view(σ̇, :, 1) .= 0)      # test (hsd suspect 3): no vertical trajectory in the top layer (kernel k = 1)
    return σ̇
end

# ∂p/∂η per layer (Pa per unit of the geometry's vertical coordinate), ground first, N × Nz. σ grids: pˢ − pᵗ. Hybrid (PLVD) grids:
# (ΔA + ΔB pˢ)/Δη with η the geometry's faces (A + B pˢᵗ normalised): the σ form overstates η̇ by pˢᵗ/pˢ in the pressure layers
# aloft over high ground (Tibet: ×1.8 at the model top), which made SISL unstable over orography (2026-12-10).
# hsd fix (2), 2026-12-10: the SISL solve in s = p̄ ln((pˢ − pᵗ)/p̄) instead of pˢ − pᵗ (IFS: ln pˢ), so that the explicit
# remainder of the pressure-gradient coupling over high ground is O(T/T_r), not O(p̄/pˢ). pˢ stays the model's prognostic.
# Over the CESM 2° orography the pˢ form blows up within a day at any Δt; ln pˢ runs 10 d with full physics.
const SISL_WTOP = Ref(false)
const SISL_TOP_SIGDOT_ZERO = Ref(false)        # diagnostic: max |W| at the lid face
const SISL_WTOP_ZERO = Ref(false)   # test: pin W = 0 at the lid face
const SISL_LOG_PS = Ref(true)
# The scalars' G holds only their sources under SL transport (e.g. 1M autoconversion): added at arrival as Δt Gⁿ
# OPT-IN, off by default: a driver that recomputes the tendencies itself after its last state change of the step (TKE, fixers: the
# AMIP driver ends every step with update_state!(model; compute_tendencies = true)) does not need the end-of-step tendencies of this
# stepper: set true to skip them (the diagnosis of the state, which the TKE step needs, is kept). Only valid if nothing reads
# `Gⁿ` between the end of this step and that call; the next SISL step reads the tendencies that call leaves.
const SISL_SKIP_END_TENDENCIES = Ref(false)
const SISL_SCALAR_SOURCES = Ref(false)
const SISL_SCALAR_CLIP = Ref(true)
const SISL_THETA_NO_EXTRAP = Ref(false)
const SISL_SPLIT_PHYSICS = Ref(true)
const SISL_NO_FALLOUT = Ref(false)   # diagnostic: skip the end-of-step fallout
# The column physics (1M sources + fallout) SUB-STEPPED at ≤ SISL_PHYSICS_DTMAX on the arrival state, as the standalone
# prototype that rained stably for 15 d (v4 ed24ed1, src/BreezeMicrophysics.jl): "one forward step over a 1-h dynamics step
# lets rain pile up near the surface and evaporate all at once (T < 0, NaN at T63 day 8)", which is the ext's failure mode.
# lead decision 2026-12-12 17:14Z: 1200 s on σ grids (2 sub-steps at Δt 2400; H100 126 vs 53.5 SYPD); PLVD keeps 300 s.
# :auto resolves per grid; a number forces it.
const SISL_PHYSICS_DTMAX = Ref{Any}(:auto)
sisl_physics_dtmax(flag::Real, grid) = Float64(flag)
sisl_physics_dtmax(flag::Symbol, grid) = flag === :auto ? (grid isa PressureLevelGrid ? 300.0 : 1200.0) : throw(ArgumentError("SISL_PHYSICS_DTMAX: a number or :auto"))
const SISL_PROJECTION_RESCALE = Ref(true)    # rescale the σ scalars by the projection's pˢ change
const SISL_FALLOUT_ACCUMULATE = Ref(true)
const SISL_SUBSTEP_ONE_UPDATE = Ref(false)   # perf test: the fallout on the state diagnosed before the sub-step's sources
# Launch-count helpers of the split physics (one kernel per group of equal-length arrays, sisl_pair_update!): the element-wise
# expressions are those of the broadcasts they replace, so the results are bitwise the same
struct _AddScaled{T}; c::T; end
@inline (o::_AddScaled)(d, s) = d + o.c * s           # d .+= c .* s
@inline _zero_pair(d, s) = zero(d)                    # fill!(d, 0)
struct _QuotientBy{T}; n::T; end
@inline (o::_QuotientBy)(d, s) = s / o.n              # d .= s ./ n
function sisl_split_microphysics!(model, Δt, callbacks = [])
    G = model.timestepper.Gⁿ
    Gp = map(parent, values(G))
    saved = get!(() -> map(similar, Gp), sisl_store(model), :split_saved)   # reused every step, freed with the model
    sisl_pair_update!(_second, saved, Gp)                      # saved ← G, one launch per shape
    FT = eltype(model.grid)
    nsub = max(1, ceil(Int, Δt / sisl_physics_dtmax(SISL_PHYSICS_DTMAX[], model.grid))); δt = Δt / nsub
    mode = STAGE_MICROPHYSICS[]; STAGE_MICROPHYSICS[] = :all
    # sediment_over_time_step! zeroes the fallout registers (surface water/enthalpy fluxes, θ increment) on every call:
    # accumulate them over the sub-steps and leave their mean, so the step's ledger (flux × Δt) holds the whole fall
    # (one sub-step: the mean of one is the register itself, nothing to accumulate)
    fo = model.dynamics.moisture.fallout
    regs = (fo.water_flux, fo.enthalpy_flux, fo.potential_temperature_increment, fo.frozen_surface_water_flux)
    accumulate = SISL_FALLOUT_ACCUMULATE[] && nsub > 1
    rp = map(parent, regs)
    acc = accumulate ? map(zero, rp) : ()
    pf = Base.structdiff(prognostic_fields(model), NamedTuple{(:pˢ,)})     # every prognostic field but pˢ (compile-time key set)
    fp = map(parent, values(pf))
    gp = map(parent, values(NamedTuple{keys(pf)}(G)))
    for n in 1:nsub
        n > 1 && update_state!(model, callbacks; compute_tendencies = false)
        sisl_pair_update!(_zero_pair, Gp, Gp)                  # G ← 0
        add_stage_microphysics!(model.microphysics, model)
        sisl_pair_update!(_AddScaled(convert(FT, δt)), fp, gp) # f += δt G for every prognostic field but pˢ
        SISL_SUBSTEP_ONE_UPDATE[] || update_state!(model, callbacks; compute_tendencies = false)
        sediment_stage_fallout!(model, δt)
        accumulate && sisl_pair_update!(+, acc, rp)            # acc += r
    end
    accumulate && sisl_pair_update!(_QuotientBy(nsub), rp, acc)   # r ← acc / nsub
    STAGE_MICROPHYSICS[] = mode
    sisl_pair_update!(_second, Gp, saved)                      # G ← saved
    return nothing
end
const SISL_SETTLS_LIMITER = Ref(-1.0)   # IFS §3.2.4 pointwise vertical SETTLS limiter, β/2 ∈ [0, 1]; negative = off
"""
    NESC_TOP_PRESSURE = 11500.0 (Pa)

The pressure (at the reference surface pressure) above which SISL does not extrapolate in time (NESC: no SETTLS extrapolation
of the trajectory or of the nonlinear remainder), with a ½ blend in the level below. SETTLS's extrapolation drove the lid
storms of the hybrid AMIP (D83/D88: storm-free in 3 of 3 production windows with the top 12 levels NESC, against 3 of 3 failures
with 5). 115 hPa gives exactly 12 levels on the L49 hybrid grid (D506b: level centres 100 hPa (12th from the top) and
128 hPa (13th)). PROVISIONAL on other grids: validated only on L49 D506b.
"""
const NESC_TOP_PRESSURE = 11500.0

"""
    default_nesc_top_levels(grid, p₀; pressure = NESC_TOP_PRESSURE)

The number of levels whose centre lies above `pressure` when the surface pressure is `p₀` (12 on the L49 hybrid grid D506b).
The threshold is provisional on grids other than L49 D506b.
"""
function default_nesc_top_levels(grid, p₀; pressure = NESC_TOP_PRESSURE)
    σ = sisl_sigma_faces(grid, p₀)          # faces, bottom (1) to top (0)
    pᶠ = reference_face_pressures(grid, p₀, σ)
    pᶜ = (pᶠ[1:end-1] .+ pᶠ[2:end]) ./ 2
    return count(<(pressure), pᶜ)
end
reference_face_pressures(grid, p₀, σ) = σ .* p₀
function reference_face_pressures(grid::PressureLevelGrid, p₀, σ)
    z = on_architecture(CPU(), grid.z)
    return [Float64(z.pressure_coefficient[k]) + Float64(z.surface_pressure_coefficient[k]) * p₀ for k in 1:size(grid, 3)+1]
end
const SISL_NESC = Ref(false)   # hsd diagnostic: no SETTLS extrapolation (departure V = Vⁿ, N non-extrapolated)
function sisl_predict_surface!(pˢ, pˢⁿ, Lˢ, Nˢ, N⁻ˢ, c₁, h, p̄, pᵗ)
    if SISL_LOG_PS[]
        surface(pˢ) .= exp_surface(log_surface(surface(pˢⁿ), p̄, pᵗ) .+ c₁ .* surface(Lˢ) .+ 3h .* surface(Nˢ) .- h .* surface(N⁻ˢ), p̄, pᵗ)
    else
        parent(pˢ) .= parent(pˢⁿ) .+ c₁ .* parent(Lˢ) .+ 3h .* parent(Nˢ) .- h .* parent(N⁻ˢ)
    end
    return pˢ
end
log_surface(pˢ, p̄, pᵗ) = p̄ .* log.((pˢ .- pᵗ) ./ p̄)              # s, Pa units, from pˢ

# Semi-Lagrangian ln pˢ with the Ritchie–Tanguay (1996) orographic split (IFS CY48R1 Part III §3.2 (b), eqs. 3.31–3.36).
# sisl_predict_surface! advances s = p̄ ln((pˢ − pᵗ)/p̄) at the ARRIVAL point, its advection inside the explicit N: at
# Courant > 1 over steep terrain that is unstable. Here, with Δp_k = ΔA_k + ΔB_k pˢ, the advective part of ∂ₜs is
# −v̄·∇s with v̄ = Σ ΔB_k v_k (ΣΔB = 1), and the orographic part is split off: s′ = s + p̄ Φs/(R T̄) is carried along the
# lowest-level trajectory, N′ = N + v̄·∇s′ (N without the advection of s′; the Eulerian orographic term is in it).
const SISL_SL_LNPS = Ref(true)    # default since 2026-12-13 (target design; gates in slbench STATUS)
const SISL_SL_LNPS_TBAR = Ref(288.0)
const SISL_SL_LNPS_WIND = Ref(:bottom)   # the wind whose advection the residual removes (see _sllnps_residual)
function _sllnps_cache(model, pᵗ)
    c = model.timestepper.cache.sllnps; grid = model.grid
    c !== nothing && c.grid === grid && return c
    Nz = size(grid, 3); FT = eltype(grid); arch = grid.architecture
    ΔB = if grid isa PressureLevelGrid
        z = on_architecture(CPU(), grid.z); B = [Float64(z.surface_pressure_coefficient[k]) for k in 1:Nz+1]; B[1:Nz] .- B[2:Nz+1]
    else
        σᶠ = sisl_sigma_faces(grid, model.dynamics.standard_pressure); σᶠ[1:Nz] .- σᶠ[2:Nz+1]
    end
    c = (; grid, ΔB = on_architecture(arch, reshape(FT.(ΔB ./ sum(ΔB)), Nz, 1)))
    model.timestepper.cache.sllnps = c
    return c
end
# N′ = N + v̄·∇s′ for one time level (u, v fields; pˢ; N's pˢ slot), in s units
function _sllnps_residual(Nps, u, v, pˢ, model, op, c, p̄, pᵗ, Tbar)
    R = Breeze.Thermodynamics.dry_air_gas_constant(model.thermodynamic_constants)
    Φs = vec(surface(model.dynamics.surface_geopotential))
    s′ = log_surface(vec(surface(pˢ)), vec(p̄), pᵗ) .+ vec(p̄) .* Φs ./ (R * Tbar)
    ∂ₓs, ∂ᵧs = surface_gradient(op, s′)                           # operator/modal_passes.jl
    # the residual must remove the advection by the SAME wind as the trajectory (the lowest level's departure points):
    # :bottom (default) uses the lowest-level wind; :mean, the original, uses v̄ = ΣΔB v, which leaves (v_bottom − v̄)·∇s′
    # double-counted (advected along v_bottom AND removed as v̄), a bias in the pS equation (JW: 17 hPa too deep at d10)
    ūx, ūy = SISL_SL_LNPS_WIND[] === :mean ? (columns(u) * c.ΔB, columns(v) * c.ΔB) :
                                            (view(columns(u), :, 1), view(columns(v), :, 1))
    return vec(surface(Nps)) .+ vec(ūx) .* ∂ₓs .+ vec(ūy) .* ∂ᵧs, s′
end
# Work arrays of the interpolations, kept per buffer set and shape (they were allocated every step). The ones are never
# written: they are the unit pˢ pair of an interpolation without the fixer.
sisl_scratch(b, key, dims...) = get!(() -> similar(b.u, dims...), b.scratch, (key, dims))
sisl_ones(b) = get!(() -> fill!(similar(b.pˢ), 1), b.scratch, :ones)
# Field-by-field updates of the step in one launch per group of equal-length arrays (the same arithmetic, bitwise):
# dᵢ = op(dᵢ, sᵢ) for every pair, or dᵢ = sᵢ / ρ. A broadcast per field launched a kernel per field.
# Recursively unrolled over the fields: foreach over a tuple of same-typed arrays is not unrolled on the device (dynamic tuple
# indexing: 7-12x slower than separate kernels in the A100 microbenchmark scripts/fuse_bench.jl; this form runs at the
# bandwidth bound).
@inline _pairs!(op, i) = nothing
@inline function _pairs!(op, i, d, s, rest...)
    @inbounds d[i] = op(d[i], s[i])
    _pairs!(op, i, rest...)
end
@inline _quots!(i, r) = nothing
@inline function _quots!(i, r, d, s, rest...)
    @inbounds d[i] = s[i] / r
    _quots!(i, r, rest...)
end
@inline _diffs!(i) = nothing
@inline function _diffs!(i, d, a, b, rest...)
    @inbounds d[i] = a[i] - b[i]
    _diffs!(i, rest...)
end
@kernel function _pair_update!(op, args)
    i = @index(Global, Linear)
    _pairs!(op, i, args...)
end
@kernel function _divide_into!(ρ, args)
    i = @index(Global, Linear)
    _quots!(i, @inbounds(ρ[i]), args...)
end
@kernel function _difference_into!(args)
    i = @index(Global, Linear)
    _diffs!(i, args...)
end
# Type-stable interleaving of the argument tuples of the batched kernels (the arguments are concrete tuples of arrays, so the
# kernel launch below is resolved at compile time: no argument tuple is built at run time, no dynamic dispatch)
@inline _il2(::Tuple{}, ::Tuple{}) = ()
@inline _il2(a, b) = (first(a), first(b), _il2(Base.tail(a), Base.tail(b))...)
@inline _il3(::Tuple{}, ::Tuple{}, ::Tuple{}) = ()
@inline _il3(a, b, c) = (first(a), first(b), first(c), _il3(Base.tail(a), Base.tail(b), Base.tail(c))...)
@inline _il5(::Tuple{}, ::Tuple{}, ::Tuple{}, ::Tuple{}, ::Tuple{}) = ()
@inline _il5(a, b, c, d, e) = (first(a), first(b), first(c), first(d), first(e), _il5(Base.tail(a), Base.tail(b), Base.tail(c), Base.tail(d), Base.tail(e))...)
_interleave(a, b) = _il2(a, b)
_interleave3(a, b, c) = _il3(a, b, c)
_interleave5(a, b, c, d, e) = _il5(a, b, c, d, e)
_second(a, b) = b
# Group the tuples `ts` (equal lengths, paired by position) by the TYPE of the elements of the first, at compile time, and call
# `launch!` on the selected sub-tuples of each group. Arrays of one type may still differ in length: `launch!` checks it.
@generated function _by_type(launch!, ts::Tuple...)
    T1 = ts[1]
    groups = Vector{Vector{Int}}(); seen = Any[]
    for i in 1:fieldcount(T1)
        t = fieldtype(T1, i); j = findfirst(==(t), seen)
        if j === nothing; push!(seen, t); push!(groups, [i]) else push!(groups[j], i) end
    end
    stmts = Any[]
    for idx in groups
        args = [Expr(:tuple, [:(ts[$k][$i]) for i in idx]...) for k in 1:length(ts)]
        push!(stmts, :(launch!($(args...))))
    end
    return Expr(:block, stmts..., :(nothing))
end
@inline _same_length(ds) = (n = length(first(ds)); all(d -> length(d) == n, ds))
# f = ((x + c₁ L) + 2h n) − h n⁻ for every group of five arrays (the departure-point part; the expression and its order are those of
# `departure_value!`'s broadcast), one launch per group of equal length
@inline _deps!(i, c₁, h) = nothing
@inline function _deps!(i, c₁, h, f, x, L, n, n⁻, rest...)
    @inbounds f[i] = ((x[i] + c₁ * L[i]) + (2h) * n[i]) - h * n⁻[i]
    _deps!(i, c₁, h, rest...)
end
@kernel function _departure_value!(c₁, h, args)
    i = @index(Global, Linear)
    _deps!(i, c₁, h, args...)
end
function _launch_departure!(c₁, h, fs, xs, Ls, ns, n⁻s)
    if _same_length(fs)
        _departure_value!(get_backend(first(fs)), 256)(c₁, h, _il5(fs, xs, Ls, ns, n⁻s); ndrange = length(first(fs)))
    else   # arrays of one type but different lengths: one launch per length (the rare path)
        for n in unique(length.(fs))
            k = findall(f -> length(f) == n, collect(fs))
            _departure_value!(get_backend(fs[first(k)]), 256)(c₁, h, _interleave5(Tuple(fs[j] for j in k), Tuple(xs[j] for j in k), Tuple(Ls[j] for j in k),
                                                                                  Tuple(ns[j] for j in k), Tuple(n⁻s[j] for j in k)); ndrange = n)
        end
    end
    return nothing
end
sisl_departure_value!(fs, xs, Ls, ns, n⁻s, c₁, h) =
    _by_type((a, b, c, d, e) -> _launch_departure!(c₁, h, a, b, c, d, e), fs, xs, Ls, ns, n⁻s)
sisl_zero!(fields) = (ps = map(parent, values(fields)); sisl_pair_update!(_zero_pair, ps, ps); nothing)   # fill!(·, 0), one launch per shape
function _launch_pairs!(op, ds, ss)
    if _same_length(ds)
        _pair_update!(get_backend(first(ds)), 256)(op, _il2(ds, ss); ndrange = length(first(ds)))
    else
        for n in unique(length.(ds))
            k = findall(d -> length(d) == n, collect(ds))
            _pair_update!(get_backend(ds[first(k)]), 256)(op, _interleave(Tuple(ds[j] for j in k), Tuple(ss[j] for j in k)); ndrange = n)
        end
    end
    return nothing
end
function sisl_pair_update!(op, ds, ss)
    isempty(ds) && return nothing
    _by_type((d, s) -> _launch_pairs!(op, d, s), ds, ss)
    return nothing
end
# dᵢ = aᵢ − bᵢ for every triple, one launch per group of equal-length arrays
function _launch_differences!(ds, as, bs)
    if _same_length(ds)
        _difference_into!(get_backend(first(ds)), 256)(_il3(ds, as, bs); ndrange = length(first(ds)))
    else
        for n in unique(length.(ds))
            k = findall(d -> length(d) == n, collect(ds))
            _difference_into!(get_backend(ds[first(k)]), 256)(_interleave3(Tuple(ds[j] for j in k), Tuple(as[j] for j in k), Tuple(bs[j] for j in k)); ndrange = n)
        end
    end
    return nothing
end
function sisl_difference_into!(ds, as, bs)
    isempty(ds) && return nothing
    _by_type(_launch_differences!, ds, as, bs)
    return nothing
end
function sisl_divide_into!(ds, ss, ρ)
    isempty(ds) && return nothing
    all(d -> length(d) == length(ρ), ds) || (foreach((d, s) -> (d .= s ./ ρ), ds, ss); return nothing)
    _divide_into!(get_backend(ρ), 256)(ρ, _interleave(ds, ss); ndrange = length(ρ))
    return nothing
end

function sisl_sl_lnps!(pˢ, xⁿ, x⁻, Lx, N, N⁻, c₁, h, p̄, pᵗ, model, buffers, geometry, interpolation; first = false, commit = true)
    op = model.dynamics.discretization; c = _sllnps_cache(model, pᵗ); Tbar = SISL_SL_LNPS_TBAR[]
    R = Breeze.Thermodynamics.dry_air_gas_constant(model.thermodynamic_constants)
    N′, s′ = _sllnps_residual(N.pˢ, xⁿ.u, xⁿ.v, xⁿ.pˢ, model, op, c, p̄, pᵗ, Tbar)
    # N′ⁿ⁻¹: kept from the previous step (ts.previous_state is not maintained during the step, and V⁻ is overwritten by then);
    # first step: N′ⁿ⁻¹ = N′ⁿ, as SISL does for N. Checkpointed as prognostic_state(ts).sl_lnps_N⁻.
    Nprev = model.timestepper.cache.sllnps_N⁻
    N⁻′ = (first || Nprev === nothing || length(Nprev) != length(N′)) ? copy(N′) : Nprev
    F = s′ .+ c₁ .* vec(surface(Lx.pˢ)) .+ 2h .* N′ .- h .* N⁻′    # the departure value (as departure_value!)
    np = geometry.npoints; Nz = geometry.Nz
    X = sisl_scratch(buffers, :lnps_X, np, Nz, 1); Xd = sisl_scratch(buffers, :lnps_Xd, np, Nz, 1)
    X .= reshape(F, np, 1, 1)                                     # the 2-D field on every level; the bottom level's departure points
    ones_ = sisl_ones(buffers)
    # only the lowest level's departure points (kernel level Nz): the stencil reads the levels above, the rest was discarded
    semi_lagrangian_interpolate!(Xd, X, buffers.workspace, geometry, interpolation, ones_, ones_; limiter = false, fixer = false, levels = Nz:Nz)
    Fd = view(Xd, :, Nz, 1)                                       # kernel layout: top first, so Nz is the lowest level
    Φs = vec(surface(model.dynamics.surface_geopotential))
    s_new = Fd .+ h .* N′ .- vec(p̄) .* Φs ./ (R * Tbar)
    surface(pˢ) .= reshape(exp_surface(s_new, vec(p̄), pᵗ), size(surface(pˢ)))
    commit && (model.timestepper.cache.sllnps_N⁻ = N′)
    return pˢ
end
exp_surface(s, p̄, pᵗ) = pᵗ .+ p̄ .* exp.(s ./ p̄)                   # pˢ from s
const SISL_HYBRID_ETADOT = Ref(true)
# the (ΔA, ΔB, Δη) rows of a hybrid grid (ground first, 1 × Nz each, on the device), `nothing` otherwise: kept in the stepper cache of the
# model (`cache.dpdeta`, set when the workspace is built) and passed down, never read from a global
function vertical_mass_density(c, pˢ, pᵗ, FT)
    P = reshape(pˢ, :, 1)
    (SISL_HYBRID_ETADOT[] && !isnothing(c)) || return P .- pᵗ
    ΔA, ΔB, Δη = c
    return (ΔA .+ ΔB .* P) ./ Δη
end
function set_hybrid_dpdeta!(ts, grid, σᶠ, AT, FT)
    ts.cache.dpdeta = nothing
    grid isa PressureLevelGrid || return nothing
    z = on_architecture(CPU(), grid.z); Nz = size(grid, 3)
    A = [Float64(z.pressure_coefficient[k]) for k in 1:Nz+1]; B = [Float64(z.surface_pressure_coefficient[k]) for k in 1:Nz+1]
    row(x) = AT(reshape(FT.(x), 1, Nz))
    ts.cache.dpdeta = (row(A[1:Nz] .- A[2:Nz+1]), row(B[1:Nz] .- B[2:Nz+1]), row(σᶠ[1:Nz] .- σᶠ[2:Nz+1]))
    return nothing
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
              workspace = SemiLagrangianWorkspace(geometry, max(ntracers, 3); ArrayType), scratch = Dict{Any, Any}())   # ≥ 3: the velocity is interpolated as 3 Cartesian components
end

"""
    sisl_departure_points!(buffers, geometry, u, v, W, pˢ, g, Δt; first = false, iterations = 2)

Departure points of the step from Breeze fields `u`, `v` (m s⁻¹, centres), the vertical mass flux `W` (kg m⁻² s⁻¹,
faces, an (N, Nz + 1) array) and `pˢ` (Pa, N). Writes them into `buffers.workspace` (θd, λd, sd) and keeps the
current velocities as time n − 1 for the next step. At the first step Vⁿ⁻¹ = Vⁿ.
"""
function sisl_departure_points!(b, geometry, u, v, W, pˢ, g, Δt; first = false, iterations = 2, pᵗ = 0, nesc_top_levels = 0, dpdeta = nothing)
    pack_levels!(b.u, u); pack_levels!(b.v, v)
    sigma_velocity!(b.σ̇, W, pˢ, g, pᵗ; dpdeta)
    if first
        b.u⁻ .= b.u; b.v⁻ .= b.v; b.σ̇⁻ .= b.σ̇
    end
    k = nesc_top_levels
    if k > 0 && !SISL_NESC[]     # hsd: NESC in the top k levels (V⁻ := Vⁿ, so 1.5Vⁿ − 0.5V⁻ = Vⁿ), ½ blend at level k + 1 (kernel layout: top first)
        for (x, x⁻) in ((b.u, b.u⁻), (b.v, b.v⁻), (b.σ̇, b.σ̇⁻))
            view(x⁻, :, 1:k) .= view(x, :, 1:k)
            view(x⁻, :, k+1) .= (view(x, :, k+1) .+ view(x⁻, :, k+1)) ./ 2
        end
    end
    if SISL_SETTLS_LIMITER[] >= 0 && !first
        # IFS CY48R1 Part III §3.2.4, eq. (3.63): keep the SETTLS extrapolation of the vertical velocity only where
        # |σ̇ⁿ − σ̇ⁿ⁻¹| ≤ (β/2)(|σ̇ⁿ| + |σ̇ⁿ⁻¹|); elsewhere σ̇ⁿ⁻¹ := σ̇ⁿ, i.e. the first-order non-extrapolating trajectory (3.62).
        # Applied pointwise at ALL levels (IFS applies it in the stratosphere); β/2 ∈ [0, 1] is SISL_SETTLS_LIMITER.
        βh = convert(eltype(b.σ̇), SISL_SETTLS_LIMITER[])
        @. b.σ̇⁻ = ifelse(abs(b.σ̇ - b.σ̇⁻) > βh * (abs(b.σ̇) + abs(b.σ̇⁻)), b.σ̇, b.σ̇⁻)
    end
    cartesian_wind!(b.workspace, geometry, b.u, b.v, b.σ̇, b.u⁻, b.v⁻, b.σ̇⁻, SISL_NESC[] ? 1.0 : 1.5, SISL_NESC[] ? 0.0 : -0.5)   # NESC test: V = Vⁿ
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
    q = sisl_scratch(b, :scalars_q, N, Nz, n); qn = sisl_scratch(b, :scalars_qn, N, Nz, n)
    pack_levels!(q, Tuple(fields))
    semi_lagrangian_interpolate!(qn, q, b.workspace, geometry, interpolation, pˢ_old, pˢ_new; limiter, fixer)
    unpack_levels!(Tuple(fields), qn)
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
    op = model.dynamics.discretization
    grid = model.grid
    arch = grid.architecture
    FT = eltype(grid)
    Nz = size(grid, 3)
    N = size(grid, 1)
    constants = model.thermodynamic_constants
    cᵖᵈ = constants.dry_air.heat_capacity
    κ = Breeze.Thermodynamics.dry_air_gas_constant(constants) / cᵖᵈ
    pˢᵗ = model.dynamics.standard_pressure

    V = SISL_IFS_SI[] ? sisl_ifs_matrices(sisl_sigma_faces(grid, pˢᵗ), Float64(ts.reference_temperature); κ, cᵖᵈ) :
                        grid_gravity_wave_matrices(grid, model, Float64(ts.reference_temperature); κ, cᵖᵈ, pˢᵗ, sisl_gw_kwargs()...)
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
    spectral = stage_spectral_scratch(op.spectral_scratch)   # as MIS (nothing under the batched transform)
    scratch_names = modal_scratch_names(op.transform)
    real_matrices = (; Eᵀ = FT.(transpose(E)), E⁻ᵀ = FT.(transpose(E⁻¹)),
                       E⁻¹H̃ᵀ = FT.(transpose(E⁻¹ * V.H̃)), E⁻¹b̃ = FT.(reshape(E⁻¹ * V.b̃, 1, Nz)))
    batched = batched_modal_matrices(op.transform, map(device, real_matrices))   # as MIS: the real modal matrices of the batched passes

    return SpectralGravityWaveOperator(convert(FT, Δt), device(CT.(transpose(E))), device(CT.(transpose(E⁻¹))),
                                       device(CT.(transpose(E⁻¹ * V.H̃))), device(CT.(reshape(E⁻¹ * V.b̃, 1, Nz))),
                                       device(FT.(transpose(V.𝒜))), device(FT.(reshape(V.Δσ, Nz, 1))), nothing,
                                       device(FT.(reshape(c_l, :, 1))), device(FT.(reshape(λ, 1, :))),
                                       modal, frozen, spectral,
                                       NamedTuple{scratch_names}(Tuple(modal_array() for _ in scratch_names)),
                                       device(zeros(FT, N, Nz + 1)), buoyancy_tangent(model),
                                       batched)
end

# Built at the first step, rebuilt when Δt changes (decision 39 amendment: lazy, as MIS's fast operator)
function sisl_fast_operator(ts, model, Δt)
    # hsd guard: the θ_ref machinery assumes the ρχ slot holds θ; in the T form it holds T, and combining them blew up at iter ~11
    SISL_TEMPERATURE_FORM[] && SISL_THETA_REFERENCE[] &&
        throw(ArgumentError("SISL_TEMPERATURE_FORM requires SISL_THETA_REFERENCE = false (the θ_ref pair acts on a θ-valued slot)"))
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
    X = sisl_scratch(b, :velocity_X, np, Nz, 3); Xd = sisl_scratch(b, :velocity_Xd, np, Nz, 3)
    _velocity_to_cartesian!(be, 256)(X, b.u, b.v, geometry.lon, geometry.lat, np, Nz; ndrange = np * Nz)
    ones_ = sisl_ones(b)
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
    b = convert(real(eltype(fast.modal[1].gδ)), β * Δt)
    return modal_pass!(x, y, fast, op, model, ρχ_name; solve = b)   # operator/modal_passes.jl
end

# Switch for diagnosis: the semi-implicit correction of the fast part (on by default)
const SISL_SEMI_IMPLICIT = Ref(true)
# Diagnosis: the interpolation of a newly built stepper (QuasiCubic default; Cubic = full tricubic, less damping)
const SISL_DEFAULT_INTERPOLATION = Ref{Any}(QuasiCubicSemiLagrangian())
# Diagnosis: the θ-reference pair (stratification tendency in Gρχ + interpolation of χ − θ_ref), on by default
const SISL_THETA_REFERENCE = Ref(false)
const SISL_THETA_REF_DYN_EXNER = Ref(false)   # test (hsd A): θ_ref from the dynamics' own layer Π
# Diagnosis (hsd 2026-12-09): the reference advection in Gρχ with the trajectories' own σ̇ (−ρ σ̇ ∂θ_ref/∂σ) instead of the linear −ρ(AS)δ
const SISL_TRAJECTORY_REFERENCE = Ref(false)
# Diagnosis (hsd): the θ_ref subtracted before / added after the interpolation: :profile (default), :constant (its mean) or :linear (linear in σ)
const SISL_INTERP_REFERENCE = Ref(:profile)
# Diagnosis: remove the pair's curvature remainder θ_ref(σ_a) − interp(θ_ref)(σ_d) − Δt σ̇ θ_ref′ exactly after the interpolation
const SISL_REMOVE_REMAINDER = Ref(true)
# Option (B), lead 2026-12-09T11:44Z: carry T = θ Π (per mass) in the trajectories, with the source θ DΠ/Dt (κTω/p) in N and its
# linear part through L (L_T = Π L_θ); the isothermal T_r has no vertical gradient, so there is no reference pair. Test switch.
const SISL_TEMPERATURE_FORM = Ref(false)
const SISL_TFORM_SIZES = Ref(false)
const SISL_TFORM_TOP_DPI_ZERO = Ref(0)
const SISL_TFORM_DEPART_EXNER = Ref(false)
const SISL_PS_FIX_AFTER_PROJECTION = Ref(true)    # PLVD: the quantised post-projection pˢ correction (slbench 2026-12-13: dry Md drift 4.7e-6 → 8.6e-9 per 10 d, JW unchanged)
const SISL_PS_FIX_AFTER_PROJECTION_SIGMA = Ref(true)    # the same quantised correction on σ grids (dry-mass drift ~140× MIS), with the σ scalar rescale   # diagnostic (PLVD dry-mass drift): restore the global mean pˢ after the projection too
const SISL_PS_PROJ_PRINT = Ref(false)
# Debug dump (σ0 full-physics smoke): at the step whose clock iteration (after tick_stage!) equals SISL_DUMP_ITERATION,
# write every prognostic field, every Field of model.dynamics and the timestepper's U⁰ to <SISL_DUMP_PATH>_<stage>.bin, as
# blocks "name eltype dims\n" followed by the raw column-major bytes of the parent array (halos included).
const SISL_DUMP_ITERATION = Ref(-1)
const SISL_DUMP_PATH = Ref("sisl_dump")
function sisl_dump_state(model, stage)
    SISL_DUMP_ITERATION[] >= 0 && round(Int, model.clock.iteration) == SISL_DUMP_ITERATION[] || return nothing
    file = string(SISL_DUMP_PATH[], "_", stage, ".bin")
    fields = Pair{String, Any}[]
    for (n, f) in pairs(prognostic_fields(model)); push!(fields, "prognostic." * string(n) => f); end
    for n in fieldnames(typeof(model.dynamics))
        f = getfield(model.dynamics, n); f isa AbstractField && push!(fields, "dynamics." * string(n) => f)
    end
    for (n, f) in pairs(model.timestepper.U⁰); push!(fields, "U0." * string(n) => f); end
    open(file, "w") do io
        for (name, f) in fields
            a = Array(parent(f))
            println(io, name, " ", eltype(a), " ", join(size(a), "x"))
            write(io, a)
        end
    end
    @info "SISL dump written" file stage iteration = model.clock.iteration
    return nothing
end
const _PS_INDEX_CACHE = Ref{Any}(nothing)   # a pure cache: 0:N-1 by length and array type, no model state (safe to share)
function _ps_index_vector(ps)   # device vector 0:N-1 (cached), for the quantised pˢ correction
    c = _PS_INDEX_CACHE[]
    if c === nothing || length(c) != length(ps) || typeof(c) != typeof(similar(ps, Int32))
        c = similar(ps, Int32); copyto!(c, Int32.(0:length(ps)-1)); _PS_INDEX_CACHE[] = c
    end
    return c
end
const SISL_PS_GLOBAL_FIX = Ref(true)   # restore the global mean pˢ after the log-pˢ update (dry-mass leak)
const SISL_TFORM_PI_FROM_PRESSURE = Ref(false)   # option C with Π_d from the departure pressure (hsd check 2)   # T form option C (see STATUS 2026-12-11)
const SISL_TFORM_DPI_PRINT = Ref(false)
const SISL_TFORM_SIZES2 = Ref(false)   # one-time size print of the DΠ/Dt terms (T-form debug)
# σ grids with the fixed-c treatment of PLVD (hsd/slbench 2026-12-09): no mass term in G, the correction converted per unit mass with θ_r,
# and the densities rescaled by pˢ_final / pˢⁿ at the end (σ: ρ ∝ pˢ in each column). Test switch.
const SISL_SIGMA_FIXED_C = Ref(true)
# 2400-s fix candidates over high terrain (lead GO 2026-12-13): SISL's copy of the gravity-wave matrices only (MIS unchanged).
const SISL_SI_EXNER_TOP_FLOOR = Ref(0.0)    # σ floor of the top face for the reference Π (0 = off; e.g. 0.0024 = D506b's own top face)
const SISL_SI_STRAT_SCALE_TOP = Ref(1.0)    # scale of the stratification rows of the top SISL_SI_NTOP layers (1 = off, 0 = explicit)
const SISL_SI_NTOP = Ref(0)
const SISL_SI_PS = Ref(1e5)                 # the surface pressure the SISL matrices are built at (1e5 = off)
# IFS-faithful semi-implicit operator (lead 2026-12-13; IFS Documentation CY48R1 Part III, ECMWF 2023, DOI 10.21957/26f0ad3473):
# the SI in (D, T, ln pˢ) about an isothermal T_ref, with the Simmons–Burridge (1981) [γ] (eq. 2.35) and [τ] (eq. 2.36), α_1 = ln 2
# at a top half level of zero pressure and α_k = 1 − p_{k−1/2}/Δp_k ln(p_{k+1/2}/p_{k−1/2}) otherwise (eqs. 2.22–2.25), on the
# reference half levels p = σ p_s^ref. In the plumbing of the modal solve (P = H̃ 𝒯 + b̃ δpˢ/pˢ with 𝒯 = Π δθ, and the
# correction 𝒯 = −𝒜 Ĩ, δ ln pˢ = −Δσᵀ Ĩ, with the stepper's 𝒯 = Πⁿ δ(ρθ)/ρⁿ = Π δθ + T_ref δ ln pˢ on σ): δT = 𝒯 − (1 − κ) T_ref δ ln pˢ,
#     H̃ = [γ],   b̃ = R T_ref 1 − (1 − κ) T_ref [γ] 1,   𝒜 = [τ] + (1 − κ) T_ref 1 Δσᵀ,   M = H̃ 𝒜 + b̃ Δσᵀ = [γ][τ] + R T_ref 1 Δσᵀ.
# No θ_ref = T_r/Π enters, so a σ0 top face at p = 0 does not inflate the top rows (max|𝒜| 71–89 vs 243–304; scripts/ifs_si_check.jl).
# SISL-local: the shared gravity_wave_matrices (MIS) are not touched.
const SISL_IFS_SI = Ref(true)    # default since 2026-12-13 (target design; gates in slbench STATUS)
const SISL_IFS_PSREF = Ref(8e4)              # IFS p_s^ref = 800 hPa (CY48R1 Part III, text after eq. 2.36); on pure σ it cancels
function sisl_ifs_matrices(σ, Tr; κ, cᵖᵈ, pref = SISL_IFS_PSREF[])
    σ = collect(Float64, σ); Nz = length(σ) - 1; R = κ * cᵖᵈ; Tr = Float64(Tr)
    ph = reverse(σ) .* pref                                   # top-first half levels p_{1/2} … p_{Nz+1/2}
    Δp = [ph[k+1] - ph[k] for k in 1:Nz]
    lr(k) = log(ph[k+1] / ph[k])
    α = [ph[k] > 0 ? 1 - ph[k] / Δp[k] * lr(k) : log(2.0) for k in 1:Nz]
    γt = zeros(Nz, Nz); τt = zeros(Nz, Nz)
    for k in 1:Nz
        γt[k, k] = α[k] * R
        for j in k+1:Nz; γt[k, j] = R * lr(j); end
        τt[k, k] = κ * Tr * α[k]
        for j in 1:k-1; τt[k, j] = κ * Tr * lr(k) * Δp[j] / Δp[k]; end
    end
    P = reverse(Matrix(1.0LinearAlgebra.I, Nz, Nz), dims = 1)
    γ = P * γt * P; τ = P * τt * P
    Δσ = [σ[k] - σ[k+1] for k in 1:Nz]; o = ones(Nz)
    # the stepper's temperature variable is 𝒯 = Πⁿ δ(ρθ)/ρⁿ = Π δθ + T_r δ ln pˢ (σ: δρ/ρ = δpˢ/pˢ), so δT = 𝒯 − (1 − κ) T_r δ ln pˢ
    H̃ = γ; 𝒜 = τ .+ (1 - κ) * Tr .* o * transpose(Δσ); b̃ = R * Tr .* o .- (1 - κ) * Tr .* (γ * o)
    return (; M = H̃ * 𝒜 + b̃ * transpose(Δσ), H̃, 𝒜, b̃, Δσ, σ)
end
const SISL_SI_TR_TOP = Ref{Any}(nothing)     # reference temperature of the top SISL_SI_NTOP layers (nothing = off)
sisl_gw_kwargs() = (; exner_top_floor = SISL_SI_EXNER_TOP_FLOOR[], strat_scale_top = SISL_SI_STRAT_SCALE_TOP[], ntop = SISL_SI_NTOP[], pˢ = SISL_SI_PS[], tr_top = SISL_SI_TR_TOP[])
# with fixed c (PLVD, or σ with SISL_SIGMA_FIXED_C): scale ρχ by m(pˢ*)/m(pˢⁿ) for the operator's deviation (test switch)
const SISL_PREDICTED_MASS = Ref(true)
# the water fixer with the arrival (predicted) pˢ instead of pˢⁿ for both ends (test switch, gate-3 water budget)
const SISL_FIXER_PREDICTED_PS = Ref(false)
# Diagnosis: print which fields are non-finite after each stage of the step
const SISL_DEBUG_STAGES = Ref(false)
# Twin diagnosis (hsd): when SISL_SNAPSHOTS[] is a Dict, store a CPU copy of every field at every stage (stage => name => array)
const SISL_SNAPSHOTS = Ref{Any}(nothing)
const SISL_TOPTRACE = Ref(0)     # diagnostic: every N steps, the top layer's ρθ (sum over columns) after each stage
const SISL_TOPTRACE_MODEL = Ref{Any}(nothing)
function sisl_toptrace(stage, fields)
    m = SISL_TOPTRACE_MODEL[]; (SISL_TOPTRACE[] > 0 && m !== nothing && haskey(fields, :ρθ)) || return nothing
    m.clock.iteration % SISL_TOPTRACE[] == 0 || return nothing
    Nz = size(m.grid, 3); x = Array(interior(fields[:ρθ]))
    a = view(x, :, :, Nz); b = view(x, :, :, Nz - 1)
    println("TOPTRACE it=", m.clock.iteration, " ", rpad(stage, 11), " ρθ[k=Nz] sum=", round(sum(a), sigdigits = 8), " min=", round(minimum(a), sigdigits = 6),
            " | ρθ[k=Nz-1] sum=", round(sum(b), sigdigits = 8))
end
function sisl_debug(stage, fields)
    sisl_toptrace(stage, fields)
    if SISL_SNAPSHOTS[] isa AbstractDict
        SISL_SNAPSHOTS[][stage] = Dict(n => copy(Array(interior(f))) for (n, f) in pairs(fields))
    end
    SISL_DEBUG_STAGES[] || return nothing
    bad = [string(n) for (n, f) in pairs(fields) if !all(isfinite, Array(interior(f)))]   # interior: halos may hold NaN by design
    println("SISLDEBUG ", stage, ": non-finite ", isempty(bad) ? "none" : join(bad, ","))
    return nothing
end
# Freeze the uniform reference of L once instead of every step (test of the first-order Δt dependence)
const SISL_FIXED_REFERENCE = Ref(false)
# Rescale the densities by the predicted pˢ (the correction form's rebuild); off in the split, which carries the mass term in G and L
const SISL_RESCALE_DENSITY = Ref(false)
# Diagnosis: multiplies σ̇ of the trajectories (1 = as derived, 0 = horizontal trajectories only, −1 = sign test)
const SISL_VERTICAL_SIGN = Ref(1.0)

const SemiLagrangianModel = AtmosphereModel{<:SpectralDynamics, <:Any, <:Any, <:SemiLagrangianSemiImplicitStep}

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
# The total water mass Σ area Σₖ m q of the water species, as a 1 × 1 device array (no host synchronisation in the step):
# one kernel sums every species of a column in Float64 (one thread per column), then one sum over the columns. The column
# buffer is kept per grid, so the fixer allocates nothing in the step but the 1 × 1 total.
# w += Σ_q q[i, k] r m in the order of the tuple, by recursive peeling: a `for q in qs` over a tuple of arrays of one type is
# not unrolled on the device (dynamic tuple indexing), which made the column loop latency-bound (the same cause as the fused
# field loops). The expression and the order of the additions are the loop's: the result is bitwise the same.
@inline _water_acc(w, ::Tuple{}, i, k, r, m) = w
@inline _water_acc(w, qs::Tuple, i, k, r, m) = _water_acc(w + Float64(first(qs)[i, k]) * r * m, Base.tail(qs), i, k, r, m)
@kernel function _water_column_sums!(colw, qs, ρ, ps, ΔA, ΔB, area)
    i = @index(Global, Linear)
    @inbounds begin
        p = Float64(ps[i]); w = 0.0
        for k in axes(ρ, 2)
            m = Float64(ΔA[1, k]) + Float64(ΔB[1, k]) * p
            r = 1 / Float64(ρ[i, k])
            w = _water_acc(w, qs, i, k, r, m)
        end
        colw[i] = Float64(area[i]) * w
    end
end
function sisl_water_totals(model)
    ws = model.timestepper.workspace[]; grid = model.grid
    area = ws.geometry.area; ps = vec(surface(model.dynamics.surface_pressure))
    ΔA, ΔB = sisl_layer_rows(grid, model, :float64)  # cached on the device: no host read of grid.z per step
    ρ = columns(model.dynamics.density)
    qs = Tuple(columns(f) for (n, f) in pairs(prognostic_fields(model)) if occursin("q", string(n)))
    colw = get!(() -> similar(area, Float64, length(area)), sisl_store(model), :water_column_sums)
    _water_column_sums!(get_backend(colw), 256)(colw, qs, ρ, ps, ΔA, ΔB, area; ndrange = length(colw))
    return sum(reshape(colw, :, 1); dims = 1)        # 1 × 1, on the device
end
function sisl_final_water_fix!(model)
    SISL_FINAL_WATER_FIXER[] || return nothing
    Wo = model.timestepper.workspace[].water[]; isnothing(Wo) && return nothing
    Wn = sisl_water_totals(model)
    # one factor for all water species: the step's sources convert between species and keep the total; a per-species
    # factor reset every species to its old total (rain 0 → 0: nothing rained in the AMIP smoke). On the device: no sync.
    FT = eltype(model.grid)
    r = reshape(FT.(ifelse.(Wn .> 0, Wo ./ Wn, 1.0)), 1, 1, 1)   # the factor in the field type once, not per species
    for n in keys(prognostic_fields(model))
        occursin("q", string(n)) && (parent(prognostic_fields(model)[n]) .*= r)
    end
    return nothing
end
store_water_totals!(model) = (SISL_FINAL_WATER_FIXER[] && (model.timestepper.workspace[].water[] = sisl_water_totals(model)); nothing)

# The global area-weighted mean shift δ = (Σa psⁿ − Σa ps⁺)/Σa of pˢ, as a 1-element device array (no host synchronisation)
# The products go into a buffer kept per area vector (no temporaries), and Σa, fixed by the grid, is computed once.
function global_ps_shift(store, a, psⁿ, ps⁺)
    Σa, w = get!(() -> (sum(Float64.(a); dims = 1), similar(a, Float64, length(a))), store, :area_sums)
    w .= Float64.(a) .* Float64.(psⁿ); sⁿ = sum(w; dims = 1)
    w .= Float64.(a) .* Float64.(ps⁺); s⁺ = sum(w; dims = 1)
    return (sⁿ .- s⁺) ./ Σa
end

# Float32: δ (~3e-3 Pa per step) is below half an ulp of pˢ (2^-7 Pa for 32768 ≤ pˢ < 131072), so a uniform add rounds to
# zero. Add one quantum q = 2^-7 Pa at K = round(|δ| N / q) points that rotate with the iteration (stateless: restart-bitwise),
# conserving the mean to q/N per step. A non-finite δ adds nothing (the state validation reports it at its source).
@inline function quantised_ps_correction(i, δ, s0, N)
    q = 2.0^-7
    K = min(round(abs(δ) / q * N), Float64(N))
    return ifelse(isfinite(δ) & (mod(i - s0, N) < K), Float32(sign(δ) * q), 0f0)
end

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

const SISL_DEBUG_MASS = Ref(false)   # host-side PLVD mass diagnostics (scalar indexing; CPU or allowscalar only), separate from SISL_DEBUG_STAGES
function sisl_debug_mass(stage, model, ρχ_name, F)
    SISL_DEBUG_MASS[] || return nothing
    model.grid isa PressureLevelGrid || return nothing   # σ: density accessors index on the host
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
    sisl_pair_update!(_second, map(parent, values(NamedTuple{keys(x)}(e))), map(parent, values(x)))   # e ← x, one launch per shape
    columns(e[ρχ_name]) .*= F
    columns(e[ρχ_name]) .-= ρχ_ref   # kept as two passes: fused, the intermediate x·F is not rounded to the field type (not bitwise)
    if SISL_LOG_PS[]
        surface(e.pˢ) .= log_surface(surface(x.pˢ), fast.frozen.pˢ, pᵗ)
    else
        surface(e.pˢ) .-= pᵗ
        surface(e.pˢ) .-= fast.frozen.pˢ
    end
    return e
end

"""
    linear_tendency!(Lx, e, fast, op, model, ρχ_name)

The linear gravity-wave tendency L e of the deviation `e` from the uniform reference, as fields (u, v, ρχ, pˢ): in modes
∂ₜδ = c_ℓ P and ∂ₜP = −λ_m δ, i.e. MIS's back-transform with S.c = c P̂ (the divergence tendency) and S.d = δ̂ (Ĩ, whose
image in P is −λ δ̂). `Lx` is zeroed first.
"""
function linear_tendency!(Lx, e, fast, op, model, ρχ_name, F = 1, m = nothing, θ_ref = nothing)
    sisl_zero!(Lx)
    modal_pass!(Lx, e, fast, op, model, ρχ_name)                  # operator/modal_passes.jl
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
# ΔB_k = B_k − B_{k+1} of the dynamics' surface pressure coefficient, (1, Nz) on the grid's device, built once per field
function surface_coefficient_row(model)
    c = model.dynamics.surface_pressure_coefficient; grid = model.grid
    return get!(sisl_store(model), :surface_coefficient_row) do
        B = Array(interior(c))
        on_architecture(grid.architecture, eltype(grid).(reshape(B[1, 1, 1:end-1] .- B[1, 1, 2:end], 1, :)))
    end
end
function from_operator_units!(::PressureLevelGrid, X, model, ρχ_name, F, m, θ_ref)
    dynamics = model.dynamics
    g = model.thermodynamic_constants.gravitational_acceleration
    ΔB = surface_coefficient_row(model)   # cached on the device: no host read per step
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
    op = model.dynamics.discretization
    constants = model.thermodynamic_constants
    κ = Breeze.Thermodynamics.dry_air_gas_constant(constants) / constants.dry_air.heat_capacity
    pˢᵗ = model.dynamics.standard_pressure
    Π = columns(model.dynamics.exner_function)
    p = pˢᵗ .* Π .^ (1 / κ)
    z = grid.z
    A, B = face_coefficients(model)
    Bc = (view(B, :, 1:Nz) .+ view(B, :, 2:Nz+1)) ./ 2
    pˢ = reshape(vec(surface(model.dynamics.surface_pressure)), :, 1)
    Δp = (view(A, :, 1:Nz) .- view(A, :, 2:Nz+1)) .+ (view(B, :, 1:Nz) .- view(B, :, 2:Nz+1)) .* pˢ
    Δσ = reshape(convert.(eltype(grid), σᶠ[1:Nz] .- σᶠ[2:Nz+1]), 1, Nz) |> x -> on_architecture(architecture(grid), x)
    σ̇ = trajectory_sigma_velocity(model, W, g, pᵗ)
    Gp = reshape(vec(Gpˢ), :, 1)
    ω = Bc .* Gp .+ σ̇ .* Δp ./ Δσ
    Πˣ, Πʸ = exner_gradient_fields(op)
    Πˣ isa AbstractArray || error("SISL_TEMPERATURE_FORM (a test switch) needs a field-by-field transform")
    SISL_TFORM_SIZES[] && (println("SISLTFORM sizes Π=", size(Π), " p=", size(p), " ω=", size(ω), " u=", size(columns(model.velocities.u)), " Πˣ=", size(Πˣ), " Πʸ=", size(Πʸ)); SISL_TFORM_SIZES[] = false)
    return κ .* Π ./ p .* ω .+ columns(model.velocities.u) .* Πˣ .+ columns(model.velocities.v) .* Πʸ
end

# σ̇ (s⁻¹) at layer centres, ground first, N × Nz: the same −gW/(pˢ − pᵗ) as the trajectories (sigma_velocity!), not reversed
function trajectory_sigma_velocity(model, W, g, pᵗ)
    Nz = size(model.grid, 3)
    W2 = reshape(W, size(W, 1), :)
    pˢ = reshape(vec(surface(model.dynamics.surface_pressure)), :, 1)
    Wc = (view(W2, :, 1:Nz) .+ view(W2, :, 2:Nz+1)) ./ 2
    return SISL_VERTICAL_SIGN[] .* (-g .* Wc ./ vertical_mass_density(model.timestepper.cache.dpdeta, pˢ, pᵗ, eltype(Wc)))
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
    u = columns(model.velocities.u); v = columns(model.velocities.v)
    δ = layer_velocity_divergence!(similar(u), op, u, v)          # operator/modal_passes.jl
    columns(Gρχ) .-= columns(model.dynamics.density) .* (δ * ASᵀ)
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
        set_hybrid_dpdeta!(ts, grid, σᶠ, AT, eltype(grid))
        geometry = SemiLagrangianGeometry(grid; ArrayType = AT, σ_faces_ground_first = σᶠ, layer_AB = sisl_layer_AB(grid))
        buffers = SemiLagrangianBuffers(geometry, length(transported_scalar_names(model)) + 1; ArrayType = AT, FT = eltype(grid))
        V = vertical_gravity_wave_matrices(σᶠ, Tr; κ, cᵖᵈ, pˢᵗ, sisl_gw_kwargs()...)
        Π = V.Π                                           # the operator's own layer Exner functions (identical by default)
        Nz = size(grid, 3)
        Trv = fill(Tr, Nz); isnothing(SISL_SI_TR_TOP[]) || (Trv[Nz-SISL_SI_NTOP[]+1:Nz] .= Float64(SISL_SI_TR_TOP[]))   # as the operator's T_r
        AS = LinearAlgebra.Diagonal(1 ./ Π) * (V.𝒜 .- Trv * transpose(V.Δσ))   # the stratification block of 𝒜, per Π
        if SISL_THETA_REF_DYN_EXNER[]   # hsd (A): θ_ref with exactly the dynamics' layer Π at pˢᵗ (its faces and its layer_exner_function)
            Ad, Bd = map(Array, face_coefficients(model))
            pf = [Float64(Ad[1, k] + Bd[1, k] * pˢᵗ) for k in 1:Nz+1]
            Πd = [Float64(Breeze.HydrostaticEquations.layer_exner_function(eltype(grid)(pf[k]), eltype(grid)((pf[k] / pˢᵗ)^κ), eltype(grid)(pf[k+1]),
                      eltype(grid)((pf[k+1] / pˢᵗ)^κ), eltype(grid)(pf[k] - pf[k+1]), eltype(grid)(κ))) for k in 1:Nz]
            println("SISL θ_ref from the dynamics' Π: top 3 Π_dyn = ", Πd[end-2:end], " vs Π_op = ", Π[end-2:end])
            Π_θ = Πd
        else
            Π_θ = Π
        end
        θ_ref = on_architecture(arch, eltype(grid).(reshape(Tr ./ Π_θ, 1, 1, Nz)))
        ASᵀ = on_architecture(arch, eltype(grid).(transpose(AS)))
        σc = (σᶠ[1:Nz] .+ σᶠ[2:Nz+1]) ./ 2; θc = Tr ./ Π_θ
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
# Step breakdown (gate 4): with SISL_TIMING[] on, the device is synchronised at each mark and the time since the
# previous mark is added to SISL_TIMES[label]. Off by default (no synchronisation).
const SISL_TIMING = Ref(false)
const SISL_TIMES = Dict{String, Float64}()
const SISL_LAST_MARK = Ref(UInt64(0))
function sisl_mark!(model, label)
    SISL_TIMING[] || return nothing
    KernelAbstractions.synchronize(get_backend(parent(model.velocities.u)))
    t = time_ns()
    isempty(label) || (SISL_TIMES[label] = get(SISL_TIMES, label, 0.0) + (t - SISL_LAST_MARK[]) / 1e9)
    SISL_LAST_MARK[] = t
    return nothing
end

function OceananigansTimeSteppers.time_step!(model::SemiLagrangianModel, Δt; callbacks = [])
    _SL_LID_ACTIVE[] = sl_lid_active(SL_LID_EXTRAP[], model.grid)
    check_scalar_mode(model.timestepper)
    sisl_mark!(model, "")
    maybe_prepare_first_time_step!(model, Δt, callbacks)
    ts = model.timestepper
    op = model.dynamics.discretization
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
    fast = sisl_fast_operator(ts, model, Δt)
    # function barrier: the operator and the workspace are held untyped (built lazily), so the step body is compiled for
    # their concrete types instead of dispatching dynamically on every call that touches them
    return sisl_step_body!(model, Δt, callbacks, ts, op, prognostic, Gⁿ, N⁻, ρχ_name, scalar_names, ρ, g, FT, h, β, c₁, xⁿ,
                           fast, sisl_kernels(ts, model))
end

function sisl_step_body!(model, Δt, callbacks, ts, op, prognostic, Gⁿ, N⁻, ρχ_name, scalar_names, ρ, g, ::Type{FT}, h, β, c₁, xⁿ,
                         fast, workspace) where FT
    (; geometry, buffers, Lx, e, N, ρχ_ref, θ_ref, ASᵀ, dθdσ, F, m) = workspace
    store_water_totals!(model)     # the water at the START of this step (after the driver's surface fluxes), so the fixer restores
                                   # only what the transport did, not the evaporation or the fallout outside it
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
    DΠ !== nothing && SISL_TFORM_DEPART_EXNER[] && (DΠ .= 0)   # option C: θ conserved along the trajectory, no conversion term
    if DΠ !== nothing && SISL_TFORM_TOP_DPI_ZERO[] > 0     # test: no DΠ/Dt source in the top n layers (ground first: k = Nz−n+1:Nz)
        n = SISL_TFORM_TOP_DPI_ZERO[]; view(DΠ, :, size(DΠ, 2)-n+1:size(DΠ, 2)) .= 0
    end
    SISL_TFORM_DPI_PRINT[] && DΠ !== nothing && println("SISLTFORM it=", model.clock.iteration, " max|DΠ| per level (top 4, then mid) ",
        [round(maximum(abs, view(DΠ, :, k)), sigdigits = 3) for k in size(DΠ, 2):-1:size(DΠ, 2)-3], " ", round(maximum(abs, view(DΠ, :, size(DΠ, 2) ÷ 2)), sigdigits = 3))
    # Nⁿ = Gⁿ − L xⁿ
    deviation_from_reference!(e, xⁿ, fast, ρχ_ref, ρχ_name, F, pᵗ)
    linear_tendency!(Lx, e, fast, op, model, ρχ_name, F, m, θ_ref)
    sisl_difference_into!(map(parent, values(N)), map(parent, values(Gⁿ)), map(parent, values(Lx)))   # N = G − L
    # test (2026-12-10, rain instability): no SETTLS extrapolation of the ρχ remainder (it holds the latent heating of the
    # microphysics, whose water sources are added forward): ½Δt N at departure and at arrival instead of 2Nⁿ − Nⁿ⁻¹
    SISL_THETA_NO_EXTRAP[] && (parent(N⁻[ρχ_name]) .= parent(N[ρχ_name]))
    SISL_NESC[] && for (a, b) in zip(N⁻, N); parent(a) .= parent(b); end   # NESC test: no extrapolation of N (½Δt N at both ends)
    if ts.nesc_top_levels > 0 && !SISL_NESC[]   # the same split for N: no extrapolation in the top k levels, ½ blend at k + 1 (ground first: Nz − k + 1:Nz)
        k = ts.nesc_top_levels
        for (name, a) in pairs(N⁻)
            name === :pˢ && continue
            ca = columns(a); cb = columns(N[name]); nz = size(ca, 2)
            view(ca, :, nz-k+1:nz) .= view(cb, :, nz-k+1:nz)
            view(ca, :, nz-k) .= (view(ca, :, nz-k) .+ view(cb, :, nz-k)) ./ 2
        end
    end
    SISL_LOG_PS[] && (surface(N.pˢ) .= fast.frozen.pˢ .* surface(Gⁿ.pˢ) ./ (surface(xⁿ.pˢ) .- pᵗ) .- surface(Lx.pˢ))   # Gˢ = p̄ Gpˢ/(pˢ − pᵗ)
    if SISL_TEMPERATURE_FORM[]       # N_T = Π G/ρ + θ DΠ/Dt − Π L/ρ (per mass, T units) in the ρχ slot
        ρc = density_columns(ρ, model.grid); ρc = length(size(ρc)) == 3 ? reshape(ρc, size(ρc, 1), size(ρc, 3)) : ρc; Πc = columns(model.dynamics.exner_function)
        SISL_TFORM_SIZES2[] && (println("SISLTFORM N-line sizes N=", size(columns(N[ρχ_name])), " Π=", size(Πc), " G=", size(columns(Gⁿ[ρχ_name])), " ρ=", size(ρc), " typeof(ρ)=", typeof(ρ).name.name, " x=", size(columns(xⁿ[ρχ_name])), " DΠ=", size(DΠ), " L=", size(columns(Lx[ρχ_name]))); SISL_TFORM_SIZES2[] = false)
        columns(N[ρχ_name]) .= Πc .* columns(Gⁿ[ρχ_name]) ./ ρc .+ columns(xⁿ[ρχ_name]) ./ ρc .* DΠ .- Πc .* columns(Lx[ρχ_name]) ./ ρc
    end
    if ts.first_step[]
    for (a, b) in zip(N⁻, N); parent(a) .= parent(b); end
    end

    # departure points from Vⁿ, Vⁿ⁻¹ and the deferred full mass flux of continuity
    W = op.implicit_advection.mass_flux
    pˢⁿ = vec(surface(model.dynamics.surface_pressure))
    sisl_debug("G", Gⁿ); sisl_debug("e", e); sisl_debug("Lx", Lx); sisl_debug("N", N); sisl_debug("start", prognostic)
    sisl_mark!(model, "1 tendencies G, L x, N")
    sisl_departure_points!(buffers, geometry, prognostic.u, prognostic.v, W, pˢⁿ, g, Δt;
                           first = ts.first_step[], iterations = ts.departure_iterations, pᵗ, nesc_top_levels = ts.nesc_top_levels, dpdeta = ts.cache.dpdeta)

    # the departure-point part: x + (1 − β)Δt L x + ½Δt (2Nⁿ − Nⁿ⁻¹)
    departure_value!(f, x, L, n, n⁻) = (parent(f) .= parent(x) .+ c₁ .* parent(L) .+ 2h .* parent(n) .- h .* parent(n⁻); f)
    sisl_departure_value!((parent(prognostic.u), parent(prognostic.v)), (parent(xⁿ.u), parent(xⁿ.v)), (parent(Lx.u), parent(Lx.v)), (parent(N.u), parent(N.v)),
                          (parent(N⁻.u), parent(N⁻.v)), c₁, h)   # u and v in one launch
    sisl_interpolate_velocity!(prognostic.u, prognostic.v, buffers, geometry, ts.interpolation, ΩEarth, Δt)
    sisl_mark!(model, "2 departure points + velocity interpolation")
    SISL_TOPTRACE[] > 0 && (SISL_TOPTRACE_MODEL[] = model)   # (a diagnostic: otherwise the last model would stay referenced)
    sisl_debug("start", prognostic)
    sisl_debug("velocity", prognostic)
    sisl_pair_update!(_AddScaled(h), (parent(prognostic.u), parent(prognostic.v)), (parent(N.u), parent(N.v)))   # u, v += h N

    if model.clock.iteration == SISL_DEBUG_WATER_FROM[]
        for n in scalar_names
            mx(f) = maximum(abs, Array(parent(f)))
            println("SISLSCALAR it=", model.clock.iteration, " ", n, " max|x|=", mx(xⁿ[n]), " max|G|=", mx(Gⁿ[n]), " max|N|=", mx(N[n]),
                    " max|N⁻|=", mx(N⁻[n]), " max|Lx|=", mx(Lx[n]), " Δt·max|N|/max|x|=", Δt * mx(N[n]) / mx(xⁿ[n]))
        end
    end
    names = (ρχ_name, scalar_names...)
    pure = scalar_pure(ts.scalar_mode) ? Tuple(n for n in scalar_names) : ()
    # water and tracers: q = ρq/ρ carried along the trajectory, no N (hsd); per unit mass. One launch for all of them.
    sisl_divide_into!(Tuple(parent(prognostic[n]) for n in pure), Tuple(parent(xⁿ[n]) for n in pure), parent(ρ))
    for name in names
        name in pure && continue
        departure_value!(prognostic[name], xⁿ[name], Lx[name], N[name], N⁻[name])
        parent(prognostic[name]) ./= parent(ρ)                               # per unit mass
    end
    if SISL_TEMPERATURE_FORM[]
        ρc = density_columns(ρ, model.grid); ρc = length(size(ρc)) == 3 ? reshape(ρc, size(ρc, 1), size(ρc, 3)) : ρc; Πc = columns(model.dynamics.exner_function)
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
    if SISL_TEMPERATURE_FORM[] && SISL_TFORM_DEPART_EXNER[]   # option C: Π at the departure point too, θ_d = T_d/Π_d (no DΠ/Dt term)
        Πd = e[ρχ_name]                                         # scratch: e is recomputed by deviation_from_reference! below
        if SISL_TFORM_PI_FROM_PRESSURE[]
            # hsd check 2: Π_d from the departure PRESSURE. On σ, p = σ pˢ, so Π_d = Π_k ((σ̃_k − Δσ)/σ̃_k)^κ (pˢ_d/pˢ)^κ with σ̃_k the
            # σ of the arrival layer Π (Π_k = (σ̃_k pˢ/p₀)^κ), Δσ the trajectory's own displacement, and (pˢ_d)^κ interpolated
            # horizontally (smooth) instead of the curved Π in the vertical
            κ = convert(FT, 287.0 / 1004.5); p₀ = convert(FT, 1e5)
            Πa = columns(model.dynamics.exner_function); pˢa = reshape(surface(xⁿ.pˢ), :, 1)
            columns(Πd) .= pˢa .^ κ                              # interpolate pˢ^κ (the same value on every level of a column)
            sisl_interpolate_scalars!((Πd,), buffers, geometry, ts.interpolation, pˢⁿ, pˢⁿ; limiter = false, fixer = false)
            Np, Nzk = geometry.npoints, geometry.Nz
            Δσ = reverse(reshape(geometry.σ, 1, Nzk) .- reshape(buffers.workspace.sd, Np, Nzk), dims = 2)   # σ_a − σ_d, ground first
            σ̃ = Πa .^ (1 / κ) .* p₀ ./ pˢa                       # σ of the arrival layer Π: Π_k = (σ̃_k pˢ/p₀)^κ
            columns(Πd) .= Πa .* (max.(σ̃ .- Δσ, eps(FT)) ./ σ̃) .^ κ .* columns(Πd) ./ pˢa .^ κ
        else
            columns(Πd) .= columns(model.dynamics.exner_function)
            sisl_interpolate_scalars!((Πd,), buffers, geometry, ts.interpolation, pˢⁿ, pˢⁿ; limiter = false, fixer = false)
        end
    end
    if SISL_THETA_REFERENCE[] && SISL_TRAJECTORY_REFERENCE[] && SISL_INTERP_REFERENCE[] === :none
        # hsd option (a): cancel the explicit −σ̇θ_ref′ of G exactly, so the stratification acts only through the implicit L
        σ̇θ = trajectory_sigma_velocity(model, op.implicit_advection.mass_flux, g, pᵗ) .* dθdσ
        view(interior(prognostic[ρχ_name]), :, 1, :) .+= convert(FT, Δt) .* σ̇θ
    end
    # the water fixer conserves Σ m(pˢ) q between the departure state (pˢⁿ) and the arrival layer masses (predicted pˢ)
    surface_step!(commit = true) = SISL_SL_LNPS[] ?
        sisl_sl_lnps!(prognostic.pˢ, xⁿ, nothing, Lx, N, N⁻, c₁, h, fast.frozen.pˢ, pᵗ, model, buffers, geometry, ts.interpolation; first = ts.first_step[], commit) :
        sisl_predict_surface!(prognostic.pˢ, xⁿ.pˢ, Lx.pˢ, N.pˢ, N⁻.pˢ, c₁, h, fast.frozen.pˢ, pᵗ)
    pˢ⁺ = SISL_FIXER_PREDICTED_PS[] ? (surface_step!(false); vec(surface(prognostic.pˢ))) : pˢⁿ
    isempty(scalar_names) || sisl_interpolate_scalars!(Tuple(prognostic[n] for n in scalar_names), buffers, geometry,
                                                       ts.interpolation, pˢⁿ, pˢ⁺; limiter = SISL_SCALAR_LIMITER[], fixer = SISL_SCALAR_LIMITER[])

    sisl_debug("scalars", prognostic)
    # pˢ at the arrival point (its tendency −g ΣD is the full one, so there is no departure point), or with SISL_SL_LNPS
    # semi-Lagrangian in s′ = s + p̄ Φs/(R T̄) along the lowest-level trajectory (Ritchie–Tanguay; IFS Part III §3.2 (b))
    surface_step!()

    pˢ_pred = SISL_SCALAR_FINAL_PS[] ? copy(parent(prognostic.pˢ)) : nothing
    # densities rebuilt with the layer mass of the predicted pˢ (σ levels: ρ ∝ pˢ in each column), plus ½Δt Nⁿ at arrival
    r = SISL_RESCALE_DENSITY[] ? interior(prognostic.pˢ) ./ interior(xⁿ.pˢ) : 1   # density form: the mass term is in G and L (not rescaled)
    for name in names
        SISL_TEMPERATURE_FORM[] && name === ρχ_name && continue
        if scalar_pure(ts.scalar_mode) && name !== ρχ_name
            interior(prognostic[name]) .= interior(prognostic[name]) .* density_interior(ρ, model.grid) .* r
            if scalar_sources(ts.scalar_mode)
                interior(prognostic[name]) .+= convert(FT, Δt) .* interior(Gⁿ[name])
                # forward Δt G of the stiff 1M sources overshoots below 0 at Δt 2400 (gate 3 blew up at rain onset): clip, the
                # common-factor water fixer then restores the step's total
                SISL_SCALAR_CLIP[] && (interior(prognostic[name]) .= max.(interior(prognostic[name]), zero(FT)))
            end
        else
            interior(prognostic[name]) .= interior(prognostic[name]) .* density_interior(ρ, model.grid) .* r .+ h .* interior(N[name])
        end
    end
    if SISL_TEMPERATURE_FORM[]        # θ = (T + ½Δt N_T)/Π at the arrival point (Π of time n), as ρχ = ρⁿ θ
        Π⁺ = SISL_TFORM_DEPART_EXNER[] ? columns(e[ρχ_name]) :
             columns(model.dynamics.exner_function) .* predicted_exner_ratio(model, surface(xⁿ.pˢ), surface(prognostic.pˢ))
        columns(prognostic[ρχ_name]) .= (c = density_columns(ρ, model.grid); length(size(c)) == 3 ? reshape(c, size(c, 1), size(c, 3)) : c) .* (columns(prognostic[ρχ_name]) .+ h .* columns(N[ρχ_name])) ./ Π⁺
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
        sisl_zero!(Lx)
        sisl_semi_implicit_correction!(Lx, e, fast, op, model, Δt, β, ρχ_name)
        from_operator_units!(Lx, model, ρχ_name, F, m, θ_ref)
        if SISL_LOG_PS[]       # s* + δs → pˢ, the other fields additively
            surface(prognostic.pˢ) .= pᵗ .+ (surface(prognostic.pˢ) .- pᵗ) .* exp.(surface(Lx.pˢ) ./ fast.frozen.pˢ)
            if SISL_PS_GLOBAL_FIX[]    # the exp update does not keep the global mean of pˢ (dry mass +3.9e-6/day): restore it
                δ = global_ps_shift(buffers.scratch, geometry.area, vec(surface(xⁿ.pˢ)), vec(surface(prognostic.pˢ)))   # device, 1 element
                surface(prognostic.pˢ) .+= FT.(reshape(δ, 1, 1))
            end
            pf = Base.structdiff(prognostic, NamedTuple{(:pˢ,)})
            sisl_pair_update!(+, map(parent, values(pf)), map(parent, values(NamedTuple{keys(pf)}(Lx))))
        else
            sisl_pair_update!(+, map(parent, values(prognostic)), map(parent, values(Lx)))
        end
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

    sisl_pair_update!(_second, map(parent, values(N⁻)), map(parent, values(N)))   # N⁻ ← N
    ts.first_step[] = false

    sisl_mark!(model, "3 scalar interpolation + SI correction + fixers")
    tick_stage!(model.clock, Δt, Δt)
    pˢ_proj = SISL_PROJECTION_RESCALE[] && !(model.grid isa PressureLevelGrid) ? copy(interior(prognostic.pˢ)) : nothing
    sisl_dump_state(model, "pre_projection")
    sisl_end_of_step!(model, Δt)
    sisl_dump_state(model, "post_projection")
    if !isnothing(pˢ_proj)     # σ: ρ ∝ pˢ, so a pˢ change in the projection must carry the scalars' mass with it (constant q)
        rproj = interior(prognostic.pˢ) ./ pˢ_proj
        for name in scalar_names; interior(prognostic[name]) .*= rproj; end
    end
    σfix = SISL_PS_FIX_AFTER_PROJECTION_SIGMA[] && !(model.grid isa PressureLevelGrid)
    pˢ_before_fix = σfix ? copy(interior(prognostic.pˢ)) : nothing
    if (SISL_PS_FIX_AFTER_PROJECTION[] && model.grid isa PressureLevelGrid) || σfix   # the projection's change of the global mean pˢ
        ps⁺ = vec(surface(prognostic.pˢ))
        δ = global_ps_shift(buffers.scratch, geometry.area, vec(surface(xⁿ.pˢ)), ps⁺)       # device, 1 element: no host synchronisation
        SISL_PS_PROJ_PRINT[] && model.clock.iteration % 36 == 0 && @info "SISL pˢ projection mean shift" δ = Array(δ)[1]
        if eltype(ps⁺) == Float32
            N = length(ps⁺); s0 = mod(model.clock.iteration * 7919, N)
            ps⁺ .+= quantised_ps_correction.(_ps_index_vector(ps⁺), δ, s0, N)
        else
            ps⁺ .+= ifelse.(isfinite.(δ), δ, 0.0)
        end
    end
    if σfix && !isempty(scalar_names)   # σ: ρ ∝ pˢ, so the scalars follow the corrected points (constant q)
        rfix = interior(prognostic.pˢ) ./ pˢ_before_fix
        for name in scalar_names; interior(prognostic[name]) .*= rfix; end
    end
    sisl_mark!(model, "4 projection")
    sisl_debug("projection", prognostic)
    sisl_debug_mass("(ii) after projection", model, ρχ_name, F)
    sisl_final_water_fix!(model)        # after the projection: on σ it changes ρ (and so ρq/ρ), on PLVD it leaves the water alone
    if SISL_SPLIT_PHYSICS[] && !isnothing(model.dynamics.moisture)   # dry air (#1328: moisture = nothing) has no column microphysics
        # hsd 2026-12-10 (IFS sequential splitting): the column microphysics evaluated on the ADVECTED arrival state, with its
        # sink budgets over Δt, and applied there; Gⁿ of the SL step carried none of it (sized at the grid point, applied to the
        # departure value, it drained rain cells and made spurious evaporation cooling in ρθ)
        sisl_mark!(model, "4b final water fix")
        update_state!(model, callbacks; compute_tendencies = false)
        sisl_mark!(model, "5a split: update_state! (no tendencies)")
        sisl_split_microphysics!(model, Δt, callbacks)
        sisl_mark!(model, "5b split: column microphysics")
    end
    sisl_debug_water("(ii) after projection", model)
    mode = STAGE_MICROPHYSICS[]; SISL_SPLIT_PHYSICS[] && (STAGE_MICROPHYSICS[] = :none)   # Gⁿ of the next SL step without the column microphysics (split); the fallout and end-of-step update still see it
    update_state!(model, callbacks; compute_tendencies = !SISL_SKIP_END_TENDENCIES[])
    STAGE_MICROPHYSICS[] = mode
    sisl_mark!(model, "5c update_state! (incl. next tendencies)")
    sisl_debug("update_state", prognostic)
    sisl_debug_mass("(iii) after update_state!", model, ρχ_name, F)
    sisl_debug_water("(iii) after update_state!", model)
    (SISL_NO_FALLOUT[] || SISL_SPLIT_PHYSICS[]) || sediment_stage_fallout!(model, Δt)   # split: the fallout is in the sub-steps
    sisl_debug_water("(iv) after fallout", model)
    microphysics_model_update!(model.microphysics, model)
    end_of_microphysics_update!(model.dynamics, model)
    sisl_mark!(model, "6 sedimentation + microphysics")
    sisl_debug_water("(v) after microphysics", model)
    SISL_ULOC[] && sisl_uloc(model, prognostic, geometry, buffers)
    SISL_STEPDUMP[] > 0 && model.clock.iteration >= SISL_STEPDUMP[] && sisl_stepdump(model, prognostic)
    return nothing
end

const SISL_ULOC = Ref(false)
const SISL_STEPDUMP = Ref(0.0)
const SISL_STEPDUMP_WHERE = Ref(false)
const SISL_STEPDUMP_TMIN = Ref(false)
function sisl_stepdump(model, prognostic)
    ρ = Array(columns(model.dynamics.density)); Nz = size(ρ, 2)
    q(n) = maximum(Array(columns(prognostic[n])) ./ ρ)
    ns = [n for n in keys(prognostic) if occursin("q", string(n))]
    T = Array(columns(model.temperature)); sp = hypot.(Array(columns(prognostic.u)), Array(columns(prognostic.v)))
    println("DUMP ext step=", model.clock.iteration, " ", join([string(n, "=", round(q(n), sigdigits = 4)) for n in ns], " "),
            " T=", round(minimum(T), digits = 2), "..", round(maximum(T), digits = 2), " |u|max=", round(maximum(sp), digits = 2),
            " |u|top3=", round(maximum(view(sp, :, Nz-2:Nz)), digits = 2))
    if SISL_STEPDUMP_WHERE[]
        qe = Array(columns(prognostic[first(ns)])) ./ ρ; _, I = findmax(qe); i = I[1]
        _, J = findmax(T); _, Jm = findmin(T)
        println("WHERE qe_max at col=", i, " k=", I[2], " | T_max at col=", J[1], " k=", J[2], " | T_min ", round(T[Jm], digits = 2), " at col=", Jm[1], " k=", Jm[2])
        if SISL_STEPDUMP_TMIN[]
            c = Jm[1]; println("TMINCOL col=", c, " (top 8 levels, k: T qᵉ |u|) ", join([string(k, ": ", round(T[c, k], digits = 1), " ", round(qe[c, k], sigdigits = 3), " ", round(sp[c, k], digits = 1)) for k in Nz:-1:Nz-7], " | "))
            for n in ns
                q = Array(columns(prognostic[n])) ./ ρ
                println("TMINCOL   ", n, ": ", join([string(round(q[c, k], sigdigits = 3)) for k in Nz:-1:Nz-7], " "))
            end
        end
        for k in Nz:-1:1
            println("  k=", k, " T=", round(T[i, k], digits = 2), " qe=", round(qe[i, k], sigdigits = 4),
                    " ρ=", round(ρ[i, k], sigdigits = 4), " |u|=", round(sp[i, k], digits = 2))
        end
    end
end
function sisl_uloc(model, prognostic, geometry, buffers)
    u = Array(columns(prognostic.u)); v = Array(columns(prognostic.v))
    sp = hypot.(u, v); I = argmax(sp); i, k = I[1], I[2]
    lat = Array(geometry.lat); lon = Array(geometry.lon); ps = vec(Array(surface(model.dynamics.surface_pressure)))
    sd = Array(buffers.workspace.sd)
    println("SISL_ULOC iter=", model.clock.iteration, " |u|max=", round(sp[I], digits = 2), " at col ", i, " k=", k, "/", size(u, 2),
            " lat=", round(rad2deg(lat[i]) , digits = 1), " lon=", round(rad2deg(lon[i]), digits = 1), " pˢ=", round(ps[i]), " Pa",
            "  sd∈[", minimum(sd), ", ", maximum(sd), "]  n|u|>60: ", count(>(60), sp))
    ρ = Array(columns(model.dynamics.density)); Nz = size(ρ, 2)
    Gθ = Array(columns(model.timestepper.Gⁿ[thermodynamic_density_name(model.formulation)])); J = argmax(abs.(Gθ))
    println("SISL_GTH iter=", model.clock.iteration, " max|Gρθ|=", Gθ[J], " at lat=", round(rad2deg(lat[J[1]]), digits = 1), " k=", J[2], "/", Nz)
    for n in keys(prognostic)
        occursin("q", string(n)) || continue
        q = Array(columns(prognostic[n])) ./ ρ
        println("SISL_QMIN iter=", model.clock.iteration, " ", n, " min ρq=", minimum(Array(columns(prognostic[n]))))
        println("SISL_QTOP iter=", model.clock.iteration, " ", n, " max q k=", Nz-2, ":", Nz, " = ", [round(maximum(view(q, :, k)), sigdigits = 3) for k in Nz-2:Nz])
    end
end

# The SISL step needs the tendencies without transport: an Eulerian transport would count the transport twice
check_transport(::EulerianSpectralTransport, timestepper::SemiLagrangianSemiImplicitStep) =
    throw(ArgumentError("SemiLagrangianSemiImplicitStep needs semi-Lagrangian transport: build the model with " *
                        "advection = SemiLagrangian()"))

geometry_σ_faces(ts, model) = sisl_sigma_faces(model.grid, model.dynamics.standard_pressure)

# the hybrid face coefficients A, B as dense (1, Nz + 1) device arrays, from the dynamics (σ grids too: A = 0, B = σ), built on the
# host: the grid's offset device vectors cannot be viewed and broadcast on the GPU without scalar indexing (temperature form)
function face_coefficients(model)
    d = model.dynamics; Nz = size(model.grid, 3); arch = architecture(model.grid); FT = eltype(model.grid)
    # one column: on a grid with Flat horizontal directions the z-face column fields keep every column (z_face_column_field)
    A = Array(interior(d.pressure_coefficient))[1, 1, 1:Nz+1]; B = Array(interior(d.surface_pressure_coefficient))[1, 1, 1:Nz+1]
    return on_architecture(arch, reshape(FT.(A), 1, :)), on_architecture(arch, reshape(FT.(B), 1, :))
end

# (p⁺/pⁿ)^κ at layer centres (mid-face pressures), for θ = T/Π⁺ with the Π of the predicted pˢ (the source holds B ∂ₜpˢ)
function predicted_exner_ratio(model, pˢⁿ, pˢ⁺)
    grid = model.grid; Nz = size(grid, 3); z = grid.z
    constants = model.thermodynamic_constants
    κ = Breeze.Thermodynamics.dry_air_gas_constant(constants) / constants.dry_air.heat_capacity
    A, B = face_coefficients(model)
    Ac = (view(A, :, 1:Nz) .+ view(A, :, 2:Nz+1)) ./ 2; Bc = (view(B, :, 1:Nz) .+ view(B, :, 2:Nz+1)) ./ 2
    return ((Ac .+ Bc .* reshape(vec(pˢ⁺), :, 1)) ./ (Ac .+ Bc .* reshape(vec(pˢⁿ), :, 1))) .^ κ
end

# The layer coefficient rows ΔA, ΔB (1 × Nz, Breeze order: k = 1 at the ground) on the grid's device, built once per grid.
# Reading grid.z on the host costs ~6 small device→host copies, and the step needs these rows four times (two mass
# ratios, two water totals). Two variants keep each caller's arithmetic: :native subtracts in eltype(grid) (the mass
# ratio), :float64 subtracts in Float64 and then rounds (the water totals; on σ grids ΔA = 0, ΔB = −Δσ).
function sisl_layer_rows(grid, model, variant::Symbol)
    store = sisl_store(model); key = (:layer_rows, variant)
    haskey(store, key) && return store[key]
    Nz = size(grid, 3); FT = eltype(grid); arch = architecture(grid)
    if variant === :native
        z = on_architecture(CPU(), grid.z)
        Ah = [z.pressure_coefficient[k] for k in 1:Nz+1]; Bh = [z.surface_pressure_coefficient[k] for k in 1:Nz+1]
        ΔA = FT.(Ah[1:Nz] .- Ah[2:Nz+1]); ΔB = FT.(Bh[1:Nz] .- Bh[2:Nz+1])
    else
        AB = sisl_layer_AB(grid)
        dA, dB = isnothing(AB) ? (zeros(Nz), -diff(Float64.(sisl_sigma_faces(grid, model.dynamics.standard_pressure)))) : (reverse(AB[1]), reverse(AB[2]))
        ΔA = FT.(dA); ΔB = FT.(dB)
    end
    rows = (on_architecture(arch, reshape(ΔA, 1, Nz)), on_architecture(arch, reshape(ΔB, 1, Nz)))
    store[key] = rows
    return rows
end

# m(pˢ*)/m(pˢⁿ) per layer (N × Nz): Δp ratio on PLVD, pˢ ratio on σ
function predicted_mass_ratio(model, pˢⁿ, pˢ⁺)
    grid = model.grid; Nz = size(grid, 3)
    a = reshape(vec(interior(pˢⁿ)), :, 1); b = reshape(vec(interior(pˢ⁺)), :, 1)
    grid isa PressureLevelGrid || return repeat(b ./ a, 1, Nz)
    ΔA, ΔB = sisl_layer_rows(grid, model, :native)   # cached on the device: no host read of grid.z per step
    return (ΔA .+ ΔB .* b) ./ (ΔA .+ ΔB .* a)
end
