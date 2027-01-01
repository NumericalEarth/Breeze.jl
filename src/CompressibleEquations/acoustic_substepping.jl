#####
##### Acoustic substepping for CompressibleDynamics
#####
##### Evolves linearized acoustic perturbations (primes) about the stage-entry state Uᴸ, refreshed each
##### outer stage (Skamarock & Klemp 2008):  ρ′=ρ−ρᴸ, (ρθ)′=ρθ−ρθᴸ, (ρu)′=ρu−ρuᴸ (and v,w).
##### θᴸ=ρθᴸ/ρᴸ and the pressure coefficient Cᴸ=∂p/∂(ρθ) (see `refresh_linearization_basic_state!`) are
##### cached per stage; ρᴸ,ρθᴸ,pᴸ,(ρu/v/w)ᴸ are read live (the loop never mutates them) and are the
##### recovery base.  Linearized equations integrated by the loop:
#####
#####   ∂t ρ′    + ∇·((ρu)′,(ρv)′,(ρw)′)      = Gˢρ
#####   ∂t (ρθ)′ + ∇·(θᴸ·((ρu)′,(ρv)′,(ρw)′)) = Gˢρθ
#####   ∂t (ρu)′ + ∂x pᴸ + ∂x(Cᴸ(ρθ)′)        = Gˢρu     (PGF = gradient of cell-centered Cᴸ(ρθ)′)
#####   ∂t (ρv)′ + ∂y pᴸ + ∂y(Cᴸ(ρθ)′)        = Gˢρv
#####   ∂t (ρw)′ +         ∂z(Cᴸ(ρθ)′) + g·ρ′ = Gˢρw
#####
##### Time discretization: horizontal momentum is forward-Euler, with the frozen ∇pᴸ and the
##### perturbation horizontal PGF applied on every substep. Vertical ((ρw)′,(ρθ)′,ρ′) coupling is off-centered Crank-Nicolson (`forward_weight` ω:
##### 0.5 = centered, >0.5 = dissipative), reducing to a tridiagonal Schur solve for (ρw)′ at z-faces.
##### Each stage then recovers ρ=ρᴸ+ρ′, ρθ=ρθᴸ+(ρθ)′, … and diagnoses velocities.
#####
##### Kernel args ρ′, ρθ′, ρu′, ρv′, ρw′ map to struct fields density_perturbation,
##### density_potential_temperature_perturbation, momentum_perturbation.{u,v,w}; predictors carry ★
##### (ρ′★, ρθ′★). (σ, η are reserved for vertical coordinates, so primes are used throughout.)
##### Public derivation: docs/src/compressible_dynamics.md.
##### Refs: Wicker & Skamarock 2002 (MWR 130, 2088); Klemp et al. 2018 (MWR 146, 1911).
#####

using KernelAbstractions: @kernel, @index

using Oceananigans: Field, CenterField, XFaceField, YFaceField, ZFaceField, architecture, location
using Oceananigans.Models: boundary_condition_args
using Oceananigans.MultiRegion: MultiRegionField, MultiRegionGrids, YinYangGridOfSomeKind
using Oceananigans: fields
using Oceananigans.Advection: AdaptiveImplicitVerticalAdvection
using Oceananigans.ImmersedBoundaries: MutableGridOfSomeKind
using Oceananigans.Grids: ZDirection, rnode, znode, node, Periodic, TwoSided, Closed
using Oceananigans.Solvers: BatchedTridiagonalSolver, compute_factorization!, solve!
using Oceananigans.TurbulenceClosures: vertically_implicit_closures, VerticallyImplicitDiffusionLowerDiagonal,
                                      VerticallyImplicitDiffusionDiagonal, VerticallyImplicitDiffusionUpperDiagonal
using Oceananigans.Operators: Operators
using Oceananigans.Operators:
    ∂xᶠᶜᶜ, ∂yᶜᶠᶜ, ∂zᶜᶜᶠ,
    ℑxᶠᵃᵃ, ℑyᵃᶠᵃ, ℑzᵃᵃᶠ,
    δxᶠᵃᵃ, δyᵃᶠᵃ, δzᵃᵃᶠ, δxᶜᵃᵃ, δyᵃᶜᵃ,
    Δx⁻¹ᶠᶜᶜ, Δy⁻¹ᶜᶠᶜ,
    Ax_qᶠᶜᶜ, Ay_qᶜᶠᶜ,
    Δz⁻¹ᶜᶜᶜ, Δz⁻¹ᶜᶜᶠ,
    Δxᶠᶜᶜ,
    Δyᶜᶠᶜ,
    Axᶠᶜᶜ, Ayᶜᶠᶜ, V⁻¹ᶜᶜᶜ

using Oceananigans.Utils: launch!
using Oceananigans.BoundaryConditions: fill_halo_regions!, BoundaryCondition, NormalFlow, needs_implicit_solver

using Oceananigans.Architectures: AbstractSerialArchitecture
using Oceananigans.Grids: AbstractGrid, Flat, Bounded, Center, Face, peripheral_node,
                          topology,
                          minimum_xspacing, minimum_yspacing, minimum_zspacing

using Adapt: Adapt, adapt

#####
##### Section 1 — Substepper struct
#####

"""
$(TYPEDEF)

Storage and parameters for the split-explicit acoustic substepper (scheme described in the module
header). θᴸ=ρθᴸ/ρᴸ and Cᴸ are cached once per stage (recomputing inline per call is much slower on
H100); ρᴸ, ρθᴸ, pᴸ and the stage-entry momenta are read live from `model.dynamics.*` /
`model.momentum.*` (untouched by the loop) and are the recovery base for `_recover_full_state!` — no
snapshot fields. The vertical solve is a (possibly off-centered) Crank-Nicolson tridiagonal Schur system
for (ρw)′.

Fields:
- `substeps`: acoustic substeps N per Δt (`nothing` ⇒ adaptive via `acoustic_cfl`).
- `acoustic_cfl`: target horizontal acoustic Courant number for the adaptive count (default 0.5).
- `minimum_horizontal_spacing`: the grid's smallest horizontal spacing, which the adaptive count
  measures the acoustic Courant number against; computed once, when the substepper is built.
- `forward_weight`: CN off-centering ω (0.5 = centered; default 0.65).
- `damping`, `substep_distribution`: divergence-damping strategy; substep allocation across the outer stages.
- `linearization_potential_temperature` (θᴸ), `linearization_pressure_coefficient` (Cᴸ, the slope
  ∂p/∂(ρθ) of the equation of state at the stage-entry state): per-stage caches, see
  `refresh_linearization_basic_state!`.
- `density_perturbation` (ρ′), `density_potential_temperature_perturbation` ((ρθ)′),
  `momentum_perturbation` ((ρu/v/w)′ as `.u/.v/.w`): perturbation prognostics advanced in the loop.
- `density_predictor`, `density_potential_temperature_predictor`: explicit predictors before the vertical solve.
- `previous_density_potential_temperature_perturbation`: prior-substep (ρθ)′, for Klemp 2018 damping.
- `time_averaged_velocities`: acoustic-mean velocity for non-acoustic scalar transport (moisture/tracers/
  chemistry/TKE); the slow ρθ tendency uses the current RK predictor velocity instead, not this cache.
- `slow_vertical_momentum_tendency` (Gˢρw, z-faces): advection+Coriolis+closure+forcing (PGF/buoyancy
  excluded — those are in the fast operator).
- `vertical_solver_source_term` (z-faces): explicit RHS of the (ρw)′ tridiagonal system.
- `vertical_solver`: factorized `BatchedTridiagonalSolver` of the implicit (ρw)′ update, factored once
  per stage (`factor_vertical_solver!`) so that each substep solves by substitution.
- `vertical_velocity_cache`, `density_cache`: the stage-entry predictor velocity and the dry
  density that weights it, frozen for `implicit_substep!` (see `cache_advecting_state!`); `nothing` without
  adaptive-implicit advection.
- `time_averaged_vertical_velocity_cache`: the acoustic-mean transport velocity the moisture and
  tracer tendencies were built with, frozen for `scalar_substep!` and for the thermodynamic
  tendency's condensate sedimentation term (see `cache_transport_velocity!`).
- `boundary_density_increments`: the net dry density added by each open wall during the stage,
  stored on four lateral strips. `nothing` without open boundaries.
- `seam_face_velocities`: the time-averaged velocities at the faces between the panels of a Yin-Yang grid,
  kept across the halo fill of `time_averaged_velocities` (see `compute_seam_face_velocities!`); `nothing`
  on other grids.
- `perturbation_pressure_gradient`: on terrain-following grids, the dry-mass-weighted ∂x p′, ∂y p′ of the
  predictor (ρθ)′★ (`.predictor.x/.y`) and of the substep's old (ρθ)′ (`.old.x/.y`), evaluated once per
  face per substep and interpolated by `_build_vertical_rhs!` (see `store_perturbation_pressure_gradients!`);
  `nothing` on other grids.
- `column_solve`: the `AcousticColumnSolve` of the substeps' vertically implicit part
  (`SeparateColumnLaunches` or `TwoSweepColumn`).
- `launch_configuration`: the launch configuration of the explicit update of the horizontal momentum and of the stores of the
  perturbation pressure gradients: `nothing` (Oceananigans' `launch!`) or a `LaunchConfiguration`.
"""
struct AcousticSubstepper{N, FT, D, AD, US, CF, TD, MP, TAV, GT, TS, WC, DC, TWC, IS, SV, PG, BI, PPG, CS, HL, AM}
    substeps :: N
    acoustic_cfl :: FT
    minimum_horizontal_spacing :: FT
    forward_weight :: FT
    thermodynamic_tendency_factor :: FT
    vertical_momentum_tendency_factor :: FT
    vertical_pressure_tendency_factor :: FT
    final_stage_vertical_pressure_tendency_factor :: FT
    damping :: D
    substep_distribution :: AD
    sponge :: US
    # Open-boundary relaxation factor α for `ρ′,(ρθ)′` (issue #738).
    open_boundary_relaxation :: FT
    boundary_density_increments :: BI

    # Linearization basic state θᴸ and Cᴸ, derived per stage from live model fields
    # (`model.dynamics.dry_density`, `model.dynamics.total_density`, the moisture and the
    # formulation's prognostic ρθ field — untouched by the substep loop, so they hold the
    # stage-entry state throughout and serve as the recovery base in `_recover_full_state!`).
    linearization_potential_temperature :: CF     # θᴸ + Λᴴ, what the loop's flux of its pressure carries (see Section 3b)
    linearization_pressure_coefficient :: CF
    fixed_composition_sensitivity :: CF           # Λᴴ, cached with θᴸ and Cᴸ
    transport_density_tendency :: TD              # dry air's share of the divergence of the moisture's transport mass flux
    scaled_thermodynamic_tendency :: TD           # ς (Gρᵡ + Gᵂ), the slow forcing of the loop's pressure, rebuilt at each stage start
    stage_end_moisture_content :: TD              # what the loop's pressure holds at the stage's end besides (ρᵡ)′ and the loop's own flux

    density_perturbation :: CF
    density_potential_temperature_perturbation :: CF
    momentum_perturbation :: MP

    density_predictor :: CF
    density_potential_temperature_predictor :: CF
    previous_density_potential_temperature_perturbation :: CF

    # Acoustic-mean velocity for non-acoustic scalar transport (WRF/MPAS split; see docstring).
    time_averaged_velocities :: TAV

    slow_vertical_momentum_tendency :: GT
    vertical_solver_source_term :: GT
    vertical_solver :: TS

    vertical_velocity_cache :: WC                 # stage-entry predictor w, split by momentum and ρθ
    density_cache :: DC                           # stage-entry ρᵈ; `nothing` without adaptive-implicit advection
    time_averaged_vertical_velocity_cache :: TWC  # acoustic-mean w the moisture and tracer tendencies were built with
    implicit_advection_solver :: IS               # factorized solver of the (ρθ)′ implicit-advection system, factored per stage; `nothing` without AIVA
    seam_face_velocities :: SV                    # acoustic-mean u, v at the east and north faces of Yin-Yang panels; `nothing` on other grids
    stage_pressure_gradient :: PG                 # stage-entry ∂p/∂x, ∂p/∂y, computed once per stage on terrain grids; `nothing` on other grids
    perturbation_pressure_gradient :: PPG         # qᵈ ∂x p′, qᵈ ∂y p′ of (ρθ)′★ and of the old (ρθ)′, stored once per substep on terrain grids; `nothing` on other grids
    column_solve :: CS                            # how a substep launches the (ρw)′ rhs, solve and recovery (`AcousticColumnSolve`)
    launch_configuration :: HL                    # launch of the horizontal momentum update and the gradient stores: `nothing` or a `LaunchConfiguration`
    added_mass :: AM                              # `TerrainAddedMass` of the column solve over steep terrain with `CartesianVerticalMomentum`, else `nothing`
end

Adapt.adapt_structure(to, a::AcousticSubstepper) =
    AcousticSubstepper(a.substeps,
                       a.acoustic_cfl,
                       a.minimum_horizontal_spacing,
                       a.forward_weight,
                       a.thermodynamic_tendency_factor,
                       a.vertical_momentum_tendency_factor,
                       a.vertical_pressure_tendency_factor,
                       a.final_stage_vertical_pressure_tendency_factor,
                       adapt(to, a.damping),
                       a.substep_distribution,
                       adapt(to, a.sponge),
                       a.open_boundary_relaxation,
                       adapt(to, a.boundary_density_increments),
                       adapt(to, a.linearization_potential_temperature),
                       adapt(to, a.linearization_pressure_coefficient),
                       adapt(to, a.fixed_composition_sensitivity),
                       adapt(to, a.transport_density_tendency),
                       adapt(to, a.scaled_thermodynamic_tendency),
                       adapt(to, a.stage_end_moisture_content),
                       adapt(to, a.density_perturbation),
                       adapt(to, a.density_potential_temperature_perturbation),
                       adapt(to, a.momentum_perturbation),
                       adapt(to, a.density_predictor),
                       adapt(to, a.density_potential_temperature_predictor),
                       adapt(to, a.previous_density_potential_temperature_perturbation),
                       adapt(to, a.time_averaged_velocities),
                       adapt(to, a.slow_vertical_momentum_tendency),
                       adapt(to, a.vertical_solver_source_term),
                       adapt(to, a.vertical_solver),
                       adapt(to, a.vertical_velocity_cache),
                       adapt(to, a.density_cache),
                       adapt(to, a.time_averaged_vertical_velocity_cache),
                       adapt(to, a.implicit_advection_solver),
                       adapt(to, a.seam_face_velocities),
                       adapt(to, a.stage_pressure_gradient),
                       adapt(to, a.perturbation_pressure_gradient),
                       a.column_solve,
                       a.launch_configuration,
                       a.added_mass)

@regional AcousticSubstepper

#####
##### Halo fills of the substep loop
#####

# The substep kernels differentiate and interpolate with the topology-aware operators below, which
# wrap periodic indices and reproduce the default halo images on bounded sides (zero scalar
# gradients; terrain metrics read the grid's own, static halos). Wall-normal momentum perturbations
# are zeroed explicitly, including for prescribed flow. So only distributed connections need
# substep halo exchanges.

fill_substep_halos!(fields, model) = fill_substep_halos!(fields, model.grid)
fill_substep_halos!(fields, grid::AbstractGrid) = fill_architecture_halos!(fields, architecture(grid))
fill_architecture_halos!(fields, ::AbstractSerialArchitecture) = nothing
fill_architecture_halos!(fields, arch) = fill_halo_regions!(fields)

# The regions of a multi-region grid are connected through their halos, which the kernels read
# like those of distributed ranks. Horizontal momentum is filled as a pair, `(ρu′, ρv′)`, since a
# Yin-Yang grid rotates it across panels.
fill_substep_halos!(fields, grid::MultiRegionGrids) = fill_halo_regions!(fields)

# TODO: delete this block once Oceananigans' topology-aware operators dispatch on every `AbstractGrid`
# and include the interpolations (CliMA/Oceananigans.jl#6520), and import `δxTᶠᵃᵃ`, `δyTᵃᶠᵃ`,
# `δxTᶜᵃᵃ`, `δyTᵃᶜᵃ`, `ℑxTᶠᵃᵃ`, `ℑyTᵃᶠᵃ`, `ℑxTᶜᵃᵃ`, `ℑyTᵃᶜᵃ` from Oceananigans.Operators. Oceananigans
# 0.118 defines the differences for underlying grids only, so an immersed grid falls back to the
# halo-reading `δx`, `δy`. These copies dispatch on `AbstractGrid` (so `f` is evaluated on the
# immersed grid itself), and the x-face operators also treat a `Closed` right wall, where the terrain
# correction evaluates them (i = Nx + 1). Convention: `δxTᶠᵃᵃ`, `ℑxTᶠᵃᵃ` take a cell-centered `f`,
# whose difference vanishes and whose image is the wall cell at a `Closed` wall; `δxTᶜᵃᵃ`, `ℑxTᶜᵃᵃ`
# take an x-face `f`, which vanishes at a `Closed` wall.
const AGXP = AbstractGrid{FT, Periodic} where FT
const AGXS = AbstractGrid{FT, TwoSided{L, R}} where {FT, L, R}
const AGYP = AbstractGrid{FT, <:Any, Periodic} where FT
const AGYS = AbstractGrid{FT, <:Any, TwoSided{L, R}} where {FT, L, R}

# Fallbacks (Flat; folded topologies of underlying grids, which Oceananigans treats)
@inline δxTᶠᵃᵃ(i, j, k, grid, f, args...) = Operators.δxTᶠᵃᵃ(i, j, k, grid, f, args...)
@inline δyTᵃᶠᵃ(i, j, k, grid, f, args...) = Operators.δyTᵃᶠᵃ(i, j, k, grid, f, args...)
@inline δxTᶜᵃᵃ(i, j, k, grid, f, args...) = Operators.δxTᶜᵃᵃ(i, j, k, grid, f, args...)
@inline δyTᵃᶜᵃ(i, j, k, grid, f, args...) = Operators.δyTᵃᶜᵃ(i, j, k, grid, f, args...)

@inline ℑxTᶠᵃᵃ(i, j, k, grid, f, args...) = ℑxᶠᵃᵃ(i, j, k, grid, f, args...)
@inline ℑyTᵃᶠᵃ(i, j, k, grid, f, args...) = ℑyᵃᶠᵃ(i, j, k, grid, f, args...)
@inline ℑxTᶜᵃᵃ(i, j, k, grid, f, args...) = ℑxᶜᵃᵃ(i, j, k, grid, f, args...)
@inline ℑyTᵃᶜᵃ(i, j, k, grid, f, args...) = ℑyᵃᶜᵃ(i, j, k, grid, f, args...)

# Periodic: wrap the indices
@inline δxTᶠᵃᵃ(i, j, k, grid::AGXP, f, args...) = f(i, j, k, grid, args...) - f(ifelse(i == 1, grid.Nx, i - 1), j, k, grid, args...)
@inline δyTᵃᶠᵃ(i, j, k, grid::AGYP, f, args...) = f(i, j, k, grid, args...) - f(i, ifelse(j == 1, grid.Ny, j - 1), k, grid, args...)

@inline δxTᶠᵃᵃ(i, j, k, grid::AGXP, c::AbstractArray) = @inbounds c[i, j, k] - c[ifelse(i == 1, grid.Nx, i - 1), j, k]
@inline δyTᵃᶠᵃ(i, j, k, grid::AGYP, c::AbstractArray) = @inbounds c[i, j, k] - c[i, ifelse(j == 1, grid.Ny, j - 1), k]

@inline δxTᶜᵃᵃ(i, j, k, grid::AGXP, f, args...) = f(ifelse(i == grid.Nx, 1, i + 1), j, k, grid, args...) - f(i, j, k, grid, args...)
@inline δyTᵃᶜᵃ(i, j, k, grid::AGYP, f, args...) = f(i, ifelse(j == grid.Ny, 1, j + 1), k, grid, args...) - f(i, j, k, grid, args...)

@inline δxTᶜᵃᵃ(i, j, k, grid::AGXP, u::AbstractArray) = @inbounds u[ifelse(i == grid.Nx, 1, i + 1), j, k] - u[i, j, k]
@inline δyTᵃᶜᵃ(i, j, k, grid::AGYP, v::AbstractArray) = @inbounds v[i, ifelse(j == grid.Ny, 1, j + 1), k] - v[i, j, k]

@inline ℑxTᶠᵃᵃ(i, j, k, grid::AGXP{FT}, f, args...) where FT = FT(0.5) * (f(ifelse(i == 1, grid.Nx, i - 1), j, k, grid, args...) + f(i, j, k, grid, args...))
@inline ℑyTᵃᶠᵃ(i, j, k, grid::AGYP{FT}, f, args...) where FT = FT(0.5) * (f(i, ifelse(j == 1, grid.Ny, j - 1), k, grid, args...) + f(i, j, k, grid, args...))

@inline ℑxTᶠᵃᵃ(i, j, k, grid::AGXP{FT}, c::AbstractArray) where FT = @inbounds FT(0.5) * (c[ifelse(i == 1, grid.Nx, i - 1), j, k] + c[i, j, k])
@inline ℑyTᵃᶠᵃ(i, j, k, grid::AGYP{FT}, c::AbstractArray) where FT = @inbounds FT(0.5) * (c[i, ifelse(j == 1, grid.Ny, j - 1), k] + c[i, j, k])

@inline ℑxTᶜᵃᵃ(i, j, k, grid::AGXP{FT}, f, args...) where FT = FT(0.5) * (f(i, j, k, grid, args...) + f(ifelse(i == grid.Nx, 1, i + 1), j, k, grid, args...))
@inline ℑyTᵃᶜᵃ(i, j, k, grid::AGYP{FT}, f, args...) where FT = FT(0.5) * (f(i, j, k, grid, args...) + f(i, ifelse(j == grid.Ny, 1, j + 1), k, grid, args...))

@inline ℑxTᶜᵃᵃ(i, j, k, grid::AGXP{FT}, u::AbstractArray) where FT = @inbounds FT(0.5) * (u[i, j, k] + u[ifelse(i == grid.Nx, 1, i + 1), j, k])
@inline ℑyTᵃᶜᵃ(i, j, k, grid::AGYP{FT}, v::AbstractArray) where FT = @inbounds FT(0.5) * (v[i, j, k] + v[i, ifelse(j == grid.Ny, 1, j + 1), k])

# Closed walls: no flux across either wall for a cell-centered `f` (`δ`), whose image across the
# wall is the wall cell (`ℑ`); no penetration for an x-face `f` (`impenetrable_difference`).
@inline δxTᶠᵃᵃ(i, j, k, grid::AGXS{FT, L, R}, f, args...) where {FT, L, R} =
    ifelse(((L === Closed) & (i == 1)) | ((R === Closed) & (i == grid.Nx + 1)), zero(FT), δxᶠᵃᵃ(i, j, k, grid, f, args...))
@inline δyTᵃᶠᵃ(i, j, k, grid::AGYS{FT, L, R}, f, args...) where {FT, L, R} =
    ifelse(((L === Closed) & (j == 1)) | ((R === Closed) & (j == grid.Ny + 1)), zero(FT), δyᵃᶠᵃ(i, j, k, grid, f, args...))

@inline ℑxTᶠᵃᵃ(i, j, k, grid::AGXS{FT, L, R}, f, args...) where {FT, L, R} =
    FT(0.5) * (f(ifelse((L === Closed) & (i == 1), i, i - 1), j, k, grid, args...) +
               f(ifelse((R === Closed) & (i == grid.Nx + 1), i - 1, i), j, k, grid, args...))
@inline ℑyTᵃᶠᵃ(i, j, k, grid::AGYS{FT, L, R}, f, args...) where {FT, L, R} =
    FT(0.5) * (f(i, ifelse((L === Closed) & (j == 1), j, j - 1), k, grid, args...) +
               f(i, ifelse((R === Closed) & (j == grid.Ny + 1), j - 1, j), k, grid, args...))

@inline ℑxTᶠᵃᵃ(i, j, k, grid::AGXS{FT, L, R}, c::AbstractArray) where {FT, L, R} =
    @inbounds FT(0.5) * (c[ifelse((L === Closed) & (i == 1), i, i - 1), j, k] + c[ifelse((R === Closed) & (i == grid.Nx + 1), i - 1, i), j, k])
@inline ℑyTᵃᶠᵃ(i, j, k, grid::AGYS{FT, L, R}, c::AbstractArray) where {FT, L, R} =
    @inbounds FT(0.5) * (c[i, ifelse((L === Closed) & (j == 1), j, j - 1), k] + c[i, ifelse((R === Closed) & (j == grid.Ny + 1), j - 1, j), k])

@inline δxTᶜᵃᵃ(i, j, k, grid::AGXS{<:Any, L, R}, f, args...) where {L, R} =
    Operators.impenetrable_difference(f(i + 1, j, k, grid, args...), f(i, j, k, grid, args...),
                                      (L === Closed) & (i == 1), (R === Closed) & (i == grid.Nx))
@inline δyTᵃᶜᵃ(i, j, k, grid::AGYS{<:Any, L, R}, f, args...) where {L, R} =
    Operators.impenetrable_difference(f(i, j + 1, k, grid, args...), f(i, j, k, grid, args...),
                                      (L === Closed) & (j == 1), (R === Closed) & (j == grid.Ny))

@inline δxTᶜᵃᵃ(i, j, k, grid::AGXS{<:Any, L, R}, u::AbstractArray) where {L, R} =
    @inbounds Operators.impenetrable_difference(u[i + 1, j, k], u[i, j, k], (L === Closed) & (i == 1), (R === Closed) & (i == grid.Nx))
@inline δyTᵃᶜᵃ(i, j, k, grid::AGYS{<:Any, L, R}, v::AbstractArray) where {L, R} =
    @inbounds Operators.impenetrable_difference(v[i, j + 1, k], v[i, j, k], (L === Closed) & (j == 1), (R === Closed) & (j == grid.Ny))

# Vertical counterparts on a `Bounded` z, which Oceananigans has no convention for: a cell-centered
# `f` has zero-gradient images across the bottom and top faces, the images `fill_halo_regions!`
# makes with the default no-flux conditions of the substep fields, so `δzTᵃᵃᶠ` vanishes on those
# faces and `ℑzTᵃᵃᶠ` returns the boundary cell there. Nothing reads past k = 1 or k = Nz + 1.
# TODO: move to Oceananigans with the block above.
const AGZB = AbstractGrid{FT, <:Any, <:Any, Bounded} where FT

@inline ℑzTᵃᵃᶠ(i, j, k, grid, f, args...) = ℑzᵃᵃᶠ(i, j, k, grid, f, args...)
@inline δzTᵃᵃᶠ(i, j, k, grid, f, args...) = δzᵃᵃᶠ(i, j, k, grid, f, args...)

@inline ℑzTᵃᵃᶠ(i, j, k, grid::AGZB{FT}, f, args...) where FT =
    FT(0.5) * (f(i, j, ifelse(k == 1, k, k - 1), grid, args...) + f(i, j, ifelse(k == grid.Nz + 1, k - 1, k), grid, args...))
@inline ℑzTᵃᵃᶠ(i, j, k, grid::AGZB{FT}, c::AbstractArray) where FT =
    @inbounds FT(0.5) * (c[i, j, ifelse(k == 1, k, k - 1)] + c[i, j, ifelse(k == grid.Nz + 1, k - 1, k)])

@inline δzTᵃᵃᶠ(i, j, k, grid::AGZB, f, args...) =
    f(i, j, ifelse(k == grid.Nz + 1, k - 1, k), grid, args...) - f(i, j, ifelse(k == 1, k, k - 1), grid, args...)
@inline δzTᵃᵃᶠ(i, j, k, grid::AGZB, c::AbstractArray) =
    @inbounds c[i, j, ifelse(k == grid.Nz + 1, k - 1, k)] - c[i, j, ifelse(k == 1, k, k - 1)]

@inline ∂zTᶜᶜᶠ(i, j, k, grid, f, args...) = δzTᵃᵃᶠ(i, j, k, grid, f, args...) * Δz⁻¹ᶜᶜᶠ(i, j, k, grid)

#####
##### Section 2 — Constructor
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Construct an `AcousticSubstepper`. Users do not call this: they build a
[`SplitExplicitTimeDiscretization`](@ref), whose options hold no arrays, and `AtmosphereModel` materializes
it here, through its time stepper, once the grid and `dynamics` are known.

The substepper has auxiliary BCs for perturbations and transport velocities.
Bounded normal faces default to `nothing`; the loop explicitly zeros lateral momentum perturbations.
Prescribed flow stays in the stage-entry state, with prognostic BCs reapplied after stage recovery.
Inheriting momentum BCs would impose full-state targets on perturbations (issue \\#716) and velocities.
The boundary conditions of `prognostic_momentum` determine whether to allocate open-wall storage.
`dynamics` determines whether a [`FusedHorizontalMomentumUpdate`](@ref) applies, and its storage is then
allocated here. Without `dynamics` it stays without storage, and the momentum update takes one
thread per grid point.
"""
function AcousticSubstepper(grid, split_explicit::SplitExplicitTimeDiscretization;
                            prognostic_momentum = nothing, substep_floattype = eltype(grid),
                            cache_advecting_state = false, dynamics = nothing)
    Ns = split_explicit.substeps
    FT = eltype(grid)
    ω = convert(FT, split_explicit.forward_weight)

    acoustic_cfl = convert(FT, split_explicit.acoustic_cfl)
    Δx_min = convert(FT, minimum_horizontal_spacing(grid))
    thermodynamic_tendency_factor = convert(FT, split_explicit.thermodynamic_tendency_factor)
    vertical_momentum_tendency_factor = convert(FT, split_explicit.vertical_momentum_tendency_factor)
    vertical_pressure_tendency_factor = convert(FT, split_explicit.vertical_pressure_tendency_factor)
    final_stage_vertical_pressure_tendency_factor = convert(FT, split_explicit.final_stage_vertical_pressure_tendency_factor)

    # Store the minimum vertical spacing of the implicit vertical damping (`materialize_damping`).
    damping = materialize_damping(grid, split_explicit.damping)
    # Evaluate the ramp into a 1D z-face profile now, so the substep kernels never touch it.
    sponge = materialize_sponge(grid, split_explicit.sponge)
    substep_distribution = split_explicit.substep_distribution
    open_boundary_relaxation = convert(FT, split_explicit.open_boundary_relaxation)

    # `substep_floattype` (default `eltype(grid)`) is the storage type for the acoustic perturbation/predictor/
    # linearization working fields below. Pass a reduced-precision type (e.g. `BFloat16`, where the
    # grid/field types support it) to halve their HBM traffic in the bandwidth-bound substep kernels:
    # kernels read substep_floattype, promote to FT, compute in FT, store substep_floattype. The (ρw)′ solve target, tridiag scratch,
    # primary prognostics, and WENO tendencies stay FT regardless (the solver recurrence and WENO
    # degrade in low precision).

    # Linearization basic state — θᴸ and Cᴸ derived from live model fields once per stage.
    linearization_potential_temperature = CenterField(grid, substep_floattype)
    linearization_pressure_coefficient = CenterField(grid, substep_floattype)
    fixed_composition_sensitivity = CenterField(grid, substep_floattype)
    transport_density_tendency = CenterField(grid)

    # Written by the kernel that starts a stage and read until the stage ends, so that the sensitivities
    # of the pressure to the moisture are evaluated once per stage (see Section 3b). They hold sums of
    # the model's own tendencies and densities, so they stay FT like those.
    scaled_thermodynamic_tendency = CenterField(grid)
    stage_end_moisture_content = CenterField(grid)

    density_perturbation = CenterField(grid, substep_floattype)
    density_potential_temperature_perturbation = CenterField(grid, substep_floattype)

    momentum_perturbation = (u = XFaceField(grid, substep_floattype),
                             v = YFaceField(grid, substep_floattype),
                             w = ZFaceField(grid)) # (ρw)′ stays FT — it is the tridiag solve target

    density_predictor = CenterField(grid, substep_floattype)
    density_potential_temperature_predictor = CenterField(grid, substep_floattype)
    previous_density_potential_temperature_perturbation = CenterField(grid, substep_floattype)

    # Substep-averaged velocities for scalar transport.
    time_averaged_velocities = (u = XFaceField(grid),
                                v = YFaceField(grid),
                                w = ZFaceField(grid))

    slow_vertical_momentum_tendency = ZFaceField(grid)
    vertical_solver_source_term = ZFaceField(grid) # RHS stays FT, like the (ρw)′ solve target

    # Factored once per stage; the substeps solve by substitution. The column solvers are sized by the
    # region they solve on, so one is built per region.
    vertical_solver = construct_regionally(acoustic_vertical_solver, grid)

    vertical_velocity_cache = cache_advecting_state ? ZFaceField(grid) : nothing
    density_cache = cache_advecting_state ? CenterField(grid) : nothing
    time_averaged_vertical_velocity_cache = ZFaceField(grid)
    # The coefficients of the model's implicit solver (`implicit_diffusion_solver`), in a factorized solver of its own
    implicit_advection_solver = cache_advecting_state ? construct_regionally(factorized_implicit_solver, grid) : nothing
    boundary_density_increments = open_boundary_storage(grid, prognostic_momentum)
    seam_face_velocities = seam_face_velocity_storage(grid)
    stage_pressure_gradient = stage_pressure_gradient_storage(grid)
    perturbation_pressure_gradient = perturbation_pressure_gradient_storage(grid, split_explicit.substep_ordering)

    return AcousticSubstepper(Ns, acoustic_cfl, Δx_min, ω, thermodynamic_tendency_factor,
                              vertical_momentum_tendency_factor,
                              vertical_pressure_tendency_factor,
                              final_stage_vertical_pressure_tendency_factor,
                              damping, substep_distribution,
                              sponge, open_boundary_relaxation, boundary_density_increments,
                              linearization_potential_temperature,
                              linearization_pressure_coefficient,
                              fixed_composition_sensitivity,
                              transport_density_tendency,
                              scaled_thermodynamic_tendency,
                              stage_end_moisture_content,
                              density_perturbation,
                              density_potential_temperature_perturbation,
                              momentum_perturbation,
                              density_predictor,
                              density_potential_temperature_predictor,
                              previous_density_potential_temperature_perturbation,
                              time_averaged_velocities,
                              slow_vertical_momentum_tendency,
                              vertical_solver_source_term,
                              vertical_solver,
                              vertical_velocity_cache,
                              density_cache,
                              time_averaged_vertical_velocity_cache,
                              implicit_advection_solver,
                              seam_face_velocities,
                              stage_pressure_gradient,
                              perturbation_pressure_gradient,
                              split_explicit.column_solve,
                              materialize_launch_configuration(split_explicit.launch_configuration, grid, dynamics),
                              terrain_added_mass(grid, split_explicit.substep_ordering, ω))
end

# The stage-entry horizontal pressure gradient is frozen over a stage. On terrain grids, where it is
# expensive, it is computed once per stage (`assemble_slow_vertical_momentum_tendency!`) and read by
# the substeps; elsewhere the substeps evaluate it directly.
stage_pressure_gradient_storage(grid) = nothing

@inline stage_x_pressure_gradient(i, j, k, grid, dynamics, ::Nothing) = AtmosphereModels.x_pressure_gradient(i, j, k, grid, dynamics)
@inline stage_y_pressure_gradient(i, j, k, grid, dynamics, ::Nothing) = AtmosphereModels.y_pressure_gradient(i, j, k, grid, dynamics)
@inline stage_x_pressure_gradient(i, j, k, grid, dynamics, ∇p) = @inbounds ∇p.x[i, j, k]
@inline stage_y_pressure_gradient(i, j, k, grid, dynamics, ∇p) = @inbounds ∇p.y[i, j, k]

# On terrain grids `_build_vertical_rhs!` projects the horizontal perturbation pressure force onto
# ρw̃ at every z-face: slopeₓ ℑz(ℑx(qᵈ ∂x p′)) + slopeᵧ ℑz(ℑy(qᵈ ∂y p′)), for the predictor (ρθ)′★ and
# for the old (ρθ)′. Evaluated in place, each face evaluates the chain-rule gradient at four x-faces
# and four y-faces per pressure, and every x- and y-face gradient is evaluated by four z-faces.
# With this storage each face gradient is evaluated once per substep
# (`store_perturbation_pressure_gradients!`, terrain_compressible_physics.jl) and the rhs interpolates
# the stored values: the same expressions on the same operands, stored in the grid's float type.
perturbation_pressure_gradient_storage(grid) = nothing
perturbation_pressure_gradient_storage(grid, ::TerrainRelativeFlux) = perturbation_pressure_gradient_storage(grid)
perturbation_pressure_gradient_storage(grid, ::CartesianVerticalMomentum) = nothing # no horizontal force enters ρw

#####
##### Ordering of the terrain coupling (`AcousticSubstepOrdering`)
#####
##### `TerrainRelativeFlux`: the loop's vertical momentum (ρw)′ is the flux through the coordinate
##### surfaces, W̃ = W − B U, forced by the vertical force less B applied to the horizontal force.
#####
##### `CartesianVerticalMomentum`: (ρw)′ is the Cartesian W at the interior faces, forced by vertical
##### terms only, and the flux through the coordinate surfaces is diagnosed from the horizontal
##### momentum the substep has already advanced. With A = D_h − D_z B and forward weight ω:
#####
#####   U⁺ = U − Δτ G_h pⁿ
#####   p★ = pⁿ − Δτ c² A U⁺ − (1 − ω) Δτ c² D_z Wⁿ          (B acts once, on U⁺)
#####   (I − ω² Δτ² c² G_z D_z) W⁺ = Wⁿ − (1 − ω) Δτ G_z pⁿ − ω Δτ G_z p★
#####   p⁺ = p★ − ω Δτ c² D_z W⁺
#####
##### The terrain enters the predictors (`terrain_flux_divergences`) and, as an added mass, the column
##### system (below). The bottom face of (ρw)′ stays zero in the loop, as the relative flux through
##### the ground is: the Cartesian momentum there is diagnosed from the horizontal momentum when the
##### state is recovered.
#####
##### Added mass. The loop between U and p above is explicit, and over a slope s it sees the
##### horizontal wavenumber k − s m of a wave with vertical wavenumber m: its stiffness holds the
##### terrain part (c Δτ s m)², which only the off-centring of the column solve restrains. A Fourier
##### mode is stable where a² ≤ 4 + (2ω − 1)² b², with a = c Δτ (k − s m) and b = c Δτ m, so steep
##### slopes over thin layers are unstable at the forward weights in use. The column solve therefore
##### takes θ s² b² of the terrain part implicitly: it solves for the flux F through the faces with
##### ω² + θ s² in place of ω² on its elastic entries, that is with κ = θ s² / ω² at each face,
#####
#####   (I − ω² (1 + κ) Δτ² c² G_z D_z) F = Wⁿ − (1 − ω) Δτ G_z pⁿ − ω Δτ G_z p★ − κ ω Δτ G_z (p★ − pⁿ)
#####   p⁺ = p★ − ω Δτ c² D_z F
#####   W⁺ = F + κ ω Δτ G_z (p⁺ − pⁿ)        (= Wⁿ − Δτ G_z [(1 − ω) pⁿ + ω p⁺], the momentum equation)
#####
##### Density and pressure take the same flux F, and so does the transport average. The mode above is
##### then stable where a² ≤ 4 + ((2ω − 1)² + 4 θ s²) b², which holds for every m and s, at any weight
##### ω ≥ 1/2, where θ ≥ 1 / (4 − a_h²), a_h = c Δτ k being the horizontal Courant number of the mode. In
##### p the change is the symmetric term θ Δτ² c² D_z s² G_z (p⁺ − pⁿ): it adds no damping, and at
##### ω = 1/2 with the transposed pairing the substep conserves the acoustic energy plus
##### (θ Δτ² / 2) ‖s G_z p‖². It slows the acoustic modes whose phase changes over a slope, and leaves
##### flat ground untouched. The gravity entries of the system keep their form: they act on the flux
##### F, as before, and the added mass is that of the pressure force alone (with the buoyancy
##### included the gravity waves of the Fourier mode change by less than 1e-5 of their frequency).
#####
##### The ordering only matters over terrain: every other dynamics takes `TerrainRelativeFlux`,
##### whose methods are the ones a grid without terrain has always used.
#####

@inline substep_ordering(dynamics) = TerrainRelativeFlux()

# θ of the added mass. The Fourier mode needs θ ≥ 1 / (4 − a_h²): 1/2 covers horizontal Courant numbers
# a_h up to √2, the largest of a grid-scale wave in two horizontal directions at an acoustic CFL of
# 0.5 (1/3 would cover an x–z section at that CFL, and no θ covers a_h = 2, the limit of flat ground).
# The matrices of a substep of a stratified atmosphere at rest agree (x–z, slopes 0.46 to 1, slope
# Δx / Δz of 5 to 30, a_h up to 1.4, all three pressure stencils): no growing mode from θ = 0.3 on at
# ω = 0.65; at ω = 1/2 with the transposed pairing, growth at θ = 0.36 and none from 0.4 on.
const terrain_added_mass_coefficient = 1//2

"""
$(TYPEDEF)

The added mass of the terrain flux in the column solve of [`CartesianVerticalMomentum`](@ref):
`ratio` is θ / ω², which times the squared slope of a face gives κ there (`added_mass_ratio`), and
`old_weight` is 1 − ω.
"""
struct TerrainAddedMass{FT}
    ratio :: FT
    old_weight :: FT
end

# Decided once, when the substepper is built: `nothing` where the loop's vertical momentum carries
# the terrain flux itself, without terrain, and over terrain that needs none (see
# `added_mass_slope_threshold`; the method for terrain is in terrain_compressible_physics.jl).
terrain_added_mass(grid, ordering, ω) = nothing

function terrain_added_mass(::CartesianVerticalMomentum, ω)
    θ = convert(typeof(ω), terrain_added_mass_coefficient)
    ratio = ifelse(ω == 0, zero(ω), θ / ω^2) # without an implicit half there is no solve to take it
    return TerrainAddedMass(ratio, 1 - ω)
end

# The largest slope s that needs no added mass. Without one the mode above is stable where
# (a_h + s b)² ≤ 4 + (2ω − 1)² b², which holds for every b where s ≤ (2ω − 1) √(1 − a_h² / 4). Half the
# off-centring, (2ω − 1) / 2, covers horizontal Courant numbers a_h up to √3 (√2 is the largest at an
# acoustic CFL of 0.5), whatever the time step and the layer depths: 0.15 at the default ω = 0.65,
# where rest-state runs fail from slope 0.46 and matrices from 0.4. With the centred weight there
# is no such slope, and every terrain takes the added mass.
added_mass_slope_threshold(ω) = (2ω - 1) / 2

# κ at the z-face k: `nothing` without an added mass. The methods for terrain are in
# terrain_compressible_physics.jl.
@inline added_mass_ratio(i, j, k, grid, ::Nothing) = nothing

# What a column thread keeps of the added mass at all levels (see `added_mass_ratio`)
@inline column_added_mass(i, j, grid, added_mass) = added_mass

# x (1 + κ): the elastic entries of the column system
@inline with_added_mass(x, ::Nothing) = x
@inline with_added_mass(x, κ) = (1 + κ) * x

# The pressure force of the right-hand side, δτˢ⁻ G p′ⁿ + δτᵐ⁺ G p′★, with the added mass's
# κ δτᵐ⁺ G (p′★ − p′ⁿ)
@inline with_added_mass_force(Gρwᵖ, ::Nothing, δτᵐ⁺, ∂z_p′★, ∂z_p′ˢ⁻) = Gρwᵖ
@inline with_added_mass_force(Gρwᵖ, κ, δτᵐ⁺, ∂z_p′★, ∂z_p′ˢ⁻) = Gρwᵖ + κ * δτᵐ⁺ * (∂z_p′★ - ∂z_p′ˢ⁻)

# What the Cartesian momentum W⁺ of a face has over the flux F the column solve returns,
# κ δτᵐ⁺ qᵈ ∂z (p′⁺ − p′ⁿ), from the pressure changes of the cells below and above
@inline added_mass_momentum(κ, δτᵐ⁺, qᵈ, Δz⁻¹ᶠ, δp′⁻, δp′⁺) = κ * δτᵐ⁺ * qᵈ * ((δp′⁺ - δp′⁻) * Δz⁻¹ᶠ)

"""
$(TYPEDEF)

Marks a substep whose vertical momentum takes no projection of the horizontal pressure force
([`CartesianVerticalMomentum`](@ref)), in place of the stored gradients that projection is formed from.
"""
struct NoTerrainProjection end

@inline predictor_pressure_gradient(P::NoTerrainProjection) = P
@inline old_pressure_gradient(P::NoTerrainProjection) = P

# The terrain flux B(ρu′, ρv′) at the z-face k: what the horizontal momentum carries through the
# coordinate surface. Zero without terrain and on the bottom and top faces.
@inline terrain_momentum_flux(i, j, k, grid, dynamics, ρu′, ρv′) = zero(grid)

# What the terrain flux of the updated horizontal momentum adds to the horizontal divergences of
# the predictors, − ∂z B(ρu′, ρv′) and − ∂z (θᴸ B(ρu′, ρv′)): with them the divergences are taken
# at constant height. `nothing` where the loop's vertical momentum carries the terrain flux itself.
@inline terrain_flux_divergences(i, j, k, grid, ::TerrainRelativeFlux, dynamics, θᴸ, ρu′, ρv′) = nothing, nothing

@inline function terrain_flux_divergences(i, j, k, grid, ::CartesianVerticalMomentum, dynamics, θᴸ, ρu′, ρv′)
    # The terrain flux of each face once, for both divergences
    M⁻ = terrain_momentum_flux(i, j, k, grid, dynamics, ρu′, ρv′)
    M⁺ = terrain_momentum_flux(i, j, k + 1, grid, dynamics, ρu′, ρv′)
    θ⁻ = ℑbzᵃᵃᶠ(i, j, k, grid, θᴸ)
    θ⁺ = ℑbzᵃᵃᶠ(i, j, k + 1, grid, θᴸ)
    Δz⁻¹ = Δz⁻¹ᶜᶜᶜ(i, j, k, grid)
    ∂z_M = - (M⁺ - M⁻) * Δz⁻¹
    ∂z_θM = - (θ⁺ * M⁺ - θ⁻ * M⁻) * Δz⁻¹
    return ∂z_M, ∂z_θM
end

@inline constant_height_divergence(∇ʰ, ::Nothing) = ∇ʰ
@inline constant_height_divergence(∇ʰ, ∂z_terrain) = ∇ʰ + ∂z_terrain

# The loop's vertical momentum of a state, and the perturbation a stage starts from.
@inline loop_vertical_momentum(i, j, k, grid, ::TerrainRelativeFlux, dynamics, ρu, ρv, ρw) =
    transport_ρw(i, j, k, grid, dynamics, ρu, ρv, ρw)
@inline loop_vertical_momentum(i, j, k, grid, ::CartesianVerticalMomentum, dynamics, ρu, ρv, ρw) =
    @inbounds ifelse(k == 1, zero(grid), ρw[i, j, k])

@inline loop_vertical_momentum_rewind(i, j, k, grid, dynamics, ρu⁰, ρv⁰, ρw⁰, ρuᴸ, ρvᴸ, ρwᴸ) =
    loop_vertical_momentum(i, j, k, grid, substep_ordering(dynamics), dynamics, ρu⁰, ρv⁰, ρw⁰) -
    loop_vertical_momentum(i, j, k, grid, substep_ordering(dynamics), dynamics, ρuᴸ, ρvᴸ, ρwᴸ)

# The Cartesian vertical momentum a stage recovers from the loop's perturbations
@inline loop_recovered_vertical_momentum(i, j, k, grid, dynamics, ρwᴸ_ccf, ρu′, ρv′, ρw′) =
    loop_recovered_vertical_momentum(i, j, k, grid, substep_ordering(dynamics), dynamics, ρwᴸ_ccf, ρu′, ρv′, ρw′)

@inline loop_recovered_vertical_momentum(i, j, k, grid, ::TerrainRelativeFlux, dynamics, ρwᴸ_ccf, ρu′, ρv′, ρw′) =
    acoustic_recovered_vertical_momentum(i, j, k, grid, dynamics, ρwᴸ_ccf, ρu′, ρv′, ρw′)

# The bottom face holds no perturbation of its own ((ρw)′ = 0 there): its momentum is the terrain
# flux of the horizontal perturbations, as with `TerrainRelativeFlux`.
@inline function loop_recovered_vertical_momentum(i, j, k, grid, ::CartesianVerticalMomentum, dynamics, ρwᴸ_ccf, ρu′, ρv′, ρw′)
    bottom = acoustic_recovered_vertical_momentum(i, j, 1, grid, dynamics, ρwᴸ_ccf, ρu′, ρv′, ρw′)
    return @inbounds ifelse(k == 1, bottom, ρwᴸ_ccf + ρw′[i, j, k])
end

# The sum of (ρw)′ over the substeps becomes the sum of the flux through the coordinate surfaces
# with the terrain flux of the summed horizontal momentum (B is linear). Each substep's predictor
# took the terrain flux of the horizontal momentum that the recovery then added to the sums.
integrate_terrain_flux!(substepper, model) = integrate_terrain_flux!(substep_ordering(model.dynamics), substepper, model)
integrate_terrain_flux!(::TerrainRelativeFlux, substepper, model) = nothing

function integrate_terrain_flux!(::CartesianVerticalMomentum, substepper, model)
    fill_integrated_momentum_halos!(substepper, model)
    Σ = substepper.time_averaged_velocities
    @apply_regionally launch!(architecture(model.grid), model.grid, :xyz, _subtract_terrain_flux!,
                              Σ.w, model.grid, model.dynamics, Σ.u, Σ.v)
    return nothing
end

@kernel function _subtract_terrain_flux!(Σρw′, grid, dynamics, Σρu′, Σρv′)
    i, j, k = @index(Global, NTuple)
    @inbounds Σρw′[i, j, k] -= terrain_momentum_flux(i, j, k, grid, dynamics, Σρu′, Σρv′)
end

@inline predictor_pressure_gradient(::Nothing) = nothing
@inline predictor_pressure_gradient(P) = P.predictor
@inline old_pressure_gradient(::Nothing) = nothing
@inline old_pressure_gradient(P) = P.old

# Nothing to store off terrain grids. The terrain method is in
# terrain_compressible_physics.jl.
store_perturbation_pressure_gradients!(::Nothing, substepper, model, launch = nothing) = nothing

# What `_build_vertical_rhs!` forms the terrain projection of the horizontal perturbation pressure
# force from, made ready for this substep's predictor: the stored face gradients, or the
# force caches of `AdjointPressureFlux` (adjoint_pressure_flux.jl). Both hold `.predictor` and `.old`.
prepare_terrain_force_projection!(dynamics, substepper, model) =
    prepare_terrain_force_projection!(substep_ordering(dynamics), dynamics, substepper, model)

prepare_terrain_force_projection!(::CartesianVerticalMomentum, dynamics, substepper, model) = NoTerrainProjection()

function prepare_terrain_force_projection!(::TerrainRelativeFlux, dynamics, substepper, model)
    P = substepper.perturbation_pressure_gradient
    store_perturbation_pressure_gradients!(P, substepper, model, substepper.launch_configuration)
    return P
end

# One layer of faces per panel edge, where the halo fill of the time-averaged velocities is replaced
seam_face_velocity_storage(grid) = nothing
seam_face_velocity_storage(grid::YinYangGridOfSomeKind) = (u = Field{Nothing, Center, Center}(grid),
                                                           v = Field{Center, Nothing, Center}(grid))

# The factorized tridiagonal Schur solver for (ρw)′ on `grid` (a single region).
acoustic_vertical_solver(grid) =
    BatchedTridiagonalSolver(grid;
                             lower_diagonal = AcousticTridiagLower(),
                             diagonal       = AcousticTridiagDiagonal(),
                             upper_diagonal = AcousticTridiagUpper(),
                             tridiagonal_direction = ZDirection(),
                             factorized = true)

#####
##### Section 3 — Stage-entry linearization
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Compute the background quantities used by the substepper as the first
linearization point of an outer step. Subsequent RK stages call
[`prepare_acoustic_cache!`](@ref), which refreshes the same cached
quantities to the stage-entry state.

After this call:
  - `linearization_potential_temperature` = θᴸ = ρθᴸ/ρᴸ derived from `model.dynamics.dry_density` + ρθ
  - `linearization_pressure_coefficient`  = Cᴸ, the slope ∂p/∂(ρθ) of the equation of state at that
                                            state (see `refresh_linearization_basic_state!`)
"""
function freeze_linearization_state!(substepper::AcousticSubstepper, model)
    refresh_linearization_basic_state!(substepper, model)
    seed_time_averaged_velocities!(substepper, model)
    return nothing
end

# Stage 1 has no prior acoustic loop to average over, so the time-averaged transport velocity is
# seeded with the outer-step-start velocities. Also called by `maybe_prepare_first_time_step!`
# before the first tendency computation, so the first stage splits a physical velocity, not zeros.
function seed_time_averaged_velocities!(substepper::AcousticSubstepper, model)
    velocities = outer_step_start_transport_velocities(model)

    # Full parent arrays, halos included. The three staggered components have different array
    # sizes, so each is copied over its own bounds. `map` unrolls over the components, of different
    # types, where a `for` loop would dispatch on each at run time.
    map(copy_parent!, values(substepper.time_averaged_velocities), values(velocities))

    return nothing
end

outer_step_start_transport_velocities(model) = model.velocities

# Refresh the cached linearization quantities (θᴸ, Cᴸ) from the live model state. Called at
# outer-step start by `freeze_linearization_state!` and at every RK stage by
# `prepare_acoustic_cache!`. The base-state fields ρᴸ, ρθᴸ, pᴸ are `model.dynamics.dry_density`,
# the formulation's ρθ field, and `model.dynamics.pressure` — read directly by the substep kernels.
#
# The loop's pressure perturbation is p′ = Cᴸ (ρθ)′, so Cᴸ is the slope ∂p/∂(ρθ), at fixed dry
# density and composition, of the equation of state p = ρ Rᵐ T that the core closes with
# `compressible_density_state`. The kernel differentiates the selected temperature inversion, so
# stopped and non-iterated solves use the slope of the temperature they return. Where the
# microphysics adjusts the partition of the moisture to saturation, the pressure the core
# re-diagnoses is that of the adjusted partition, and Cᴸ is its slope along the loop's own flux
# (`adjusted_partition_response`, Section 3b). Derivation, closed forms and the limits of this
# linearization: docs/src/compressible_dynamics.md.
# TODO: carry ∂p/∂ρᵈ = Cᴸ θ Hᶜ / (cᵖᵐ T − Hᶜ), which the loop omits in cloud, as a ρ′ term of p′
# (cached per stage next to Cᴸ, differentiated through the selected inversion). It enters the
# horizontal pressure gradient and the vertical Schur complement next to Cᴸ θᴸ.
# The pressure gradient and gravity on ρᵈu carry qᵈ = ρᵈ / ρ (`dynamics_mass_fraction*`), so the
# acoustic inertia is ρ and the loop's sound speed is (qᵈ Cᴸ θ)^½ = (γᵉ Rᵐ T)^½.
function refresh_linearization_basic_state!(substepper::AcousticSubstepper, model)
    @apply_regionally launch_linearization_basic_state!(substepper, model)

    # One tuple fill: fields that share a location and halo-filling kernels fill in one launch per side.
    fill_halo_regions!((substepper.linearization_potential_temperature,
                        substepper.linearization_pressure_coefficient,
                        substepper.fixed_composition_sensitivity))

    # What `FusedHorizontalMomentumUpdate` folded from the old linearization is stale
    expire_linearization_folds!(substepper.launch_configuration)

    return nothing
end

expire_linearization_folds!(launch) = nothing

function launch_linearization_basic_state!(substepper, model)
    grid = model.grid
    arch = architecture(grid)

    launch!(arch, grid, :xyz, _compute_linearization_basic_state!,
            substepper.linearization_potential_temperature,
            substepper.linearization_pressure_coefficient,
            substepper.fixed_composition_sensitivity,
            grid,
            model.formulation,
            model.dynamics,
            model.dynamics.dry_density,
            model.dynamics.total_density,
            specific_prognostic_moisture(model),
            model.microphysics,
            model.microphysical_fields,
            model.thermodynamic_constants)

    # The horizontal pressure-gradient force in `_explicit_horizontal_step!`
    # uses ∂x(pᴸ) directly. With `ExnerReferenceState` the reference depends
    # only on z so ∂x pᵣ ≡ 0, and ∂x(pᴸ − pᵣ) = ∂x pᴸ; with no reference
    # state pᵣ = 0. In both cases no separate `pressure_perturbation` field
    # is needed for the horizontal direction. Vertical reference subtraction
    # for the slow tendency is handled by `assemble_slow_vertical_momentum_tendency!`.

    return nothing
end

# θᴸ and Cᴸ = ρ Rᵐ (θ ∂T/∂θ) / (ρᵈ θ) per cell, from the same moisture and state the core closes
# the thermodynamics with (`_compute_temperature_and_pressure!`). In saturated cells of a scheme
# that adjusts the partition of its moisture, Cᴸ is the slope of the adjusted pressure along the
# loop's flux instead. The divisors are zero only before `set!`; there they are replaced by one,
# and θ = 0 has zero sensitivity.
@kernel function _compute_linearization_basic_state!(θᴸ, Cᴸ, Λᴴ, grid, formulation, dynamics, dry_density,
                                                     total_density, specific_prognostic_moisture,
                                                     microphysics, microphysical_fields, constants)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        ρᵈ  = dry_density[i, j, k]
        ρ   = total_density[i, j, k]
        qᵛᵉ = specific_prognostic_moisture[i, j, k]
    end

    q  = grid_moisture_fractions(i, j, k, grid, microphysics, ρ, qᵛᵉ, microphysical_fields)
    ρ̂ᵈ = ifelse(ρᵈ == 0, one(ρᵈ), ρᵈ)
    𝒰  = compressible_density_state(i, j, k, formulation, dynamics, ρ̂ᵈ, ρ, q)
    θ  = 𝒰.potential_temperature
    θ̂  = ifelse(θ == 0, one(θ), θ)
    T, θ∂T∂θ = temperature_and_sensitivity(𝒰, constants)
    Rᵐ = mixture_gas_constant(q, constants)
    C  = ρ * Rᵐ * θ∂T∂θ / (ρ̂ᵈ * θ̂)
    λᴴ = fixed_composition_sensitivity(formulation, 𝒰, T, constants)

    # Where the scheme adjusts the partition of its moisture and the cell holds cloud, the
    # pressure of the adjusted partition: its slope ζ C at fixed densities, and E more in the
    # dry density than Λᴴ, both along the loop's flux (Section 3b). Elsewhere ζ = 1 and E = 0.
    equilibrium = saturation_adjusted_equilibrium(microphysics)
    σ, E = adjusted_partition_response(equilibrium, formulation, i, j, k, grid, 𝒰, T, ρᵈ, qᵛᵉ,
                                       microphysics, microphysical_fields, constants)
    ζ = 1 / (1 + C * σ)
    θ⁺ = θ + λᴴ
    θ̂⁺ = ifelse(θ⁺ == 0, one(θ⁺), θ⁺)

    @inbounds begin
        # The loop's flux of its pressure carries θᴸ + Λᴴ per unit of its own mass flux (Section 3b).
        θᴸ[i, j, k] = θ⁺
        Λᴴ[i, j, k] = λᴴ
        Cᴸ[i, j, k] = ζ * C * (1 + E / θ̂⁺)
    end
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Stage-start cache preparation. Refreshes the cached linearization
quantities (θᴸ, Cᴸ) to the **stage-entry state** ``Uᴸ_\\mathrm{stage}``
(per [Skamarock & Klemp 2008](@cite SkamarockKlemp2008) above eq. 16),
recomputing them from the live `model.dynamics.*`. The rewind-perturbation
initialization (`initialize_stage_perturbations!`, called next) handles
the stage start state by setting ``(ρ)′_\\mathrm{init} = U⁰ − Uᴸ_\\mathrm{stage}`` (zero for stage 1),
where ``U⁰`` is the state the stage starts from (``Uⁿ`` under Wicker–Skamarock RK3).
"""
prepare_acoustic_cache!(substepper::AcousticSubstepper, model) =
    refresh_linearization_basic_state!(substepper, model)

#####
##### Section 3b — The moisture's part of the pressure the loop integrates
#####
##### The equation of state p = (ρᵈ Rᵈ + ρᵛ Rᵛ) T, linearized at the stage-entry state in every
##### prognostic density, is
#####
#####   p′ = Cᴸ ϖ ,    ϖ = (ρθ)′ + W ,    W = − Σₐ Λₐ (ρqₐ)′ + Λᵈ ρᵈ′ ,    Λᵈ = Λᴴ + Σₐ Λₐ rₐ ,
#####
##### with Λₐ the thermodynamic density that a unit of the moisture density ρqₐ holds at fixed
##### pressure, rₐ = ρqₐ / ρᵈ, and Λᴴ = θ Hᶜ / (cᵖᵐ T − Hᶜ) the dependence on the dry density at
##### fixed composition (the sensitivities and the idea of integrating the pressure are those of
##### NumericalEarth/Breeze.jl#1253). The loop integrates ϖ in the field that holds (ρθ)′:
#####
#####   - The loop moves no water. With the moisture moving with the air, the dilution Σₐ Λₐ rₐ of
#####     Λᵈ cancels the compression of the moisture, so the loop's own mass flux changes the
#####     pressure through θᴸ and Λᴴ only: the flux of ϖ carries θᴸ + Λᴴ, which is what
#####     `linearization_potential_temperature` holds. No loop kernel changes.
#####   - The slow path of the moisture enters as one forcing, added to the thermodynamic
#####     tendency: Gᵂ = − Σₐ Λₐ Gˢρqₐ + (Σₐ Λₐ rₐ) Gᵗρᵈ + Λᴴ Gˢρᵈ. The dilution is paired with
#####     Gᵗρᵈ, the dry air's share of the divergence of the mass flux the moisture tendencies
#####     were built with (`compute_transport_density_tendency!`): the two cancel only if they
#####     are built from one flux, and the moisture is advected with the transport velocity, the
#####     average over the preceding loop, not with the stage-entry momentum. A time stepper
#####     that builds the moisture tendencies after the loop gives the loop those of the stage
#####     before, with the divergence of their mass flux (`moisture_forcing`).
#####   - The stage starts from ϖ = (ρθ)′ + W⁰, W⁰ the content of the start state relative to
#####     the stage-entry state, and ends by taking the content off: W⁰, the ramp of Gᵂ, and
#####     − ∇·(Λᴴ M), the content the loop's flux M built. The thermodynamic density is left
#####     with its own tendency and the flux divergence − ∇·(θᴸ M).
#####
##### The Λₐ are evaluated once per stage, at the stage-entry state, by the kernel that adds the
##### content (`_initialize_stage_perturbations!`). The forcing interval the stage ends at is known
##### then, so that kernel also stores the part of the content the end of the stage takes off that
##### does not depend on the loop (`stage_end_moisture_content`), and the forcing it gives the loop
##### in a field of its own (`scaled_thermodynamic_tendency`), which leaves the thermodynamic
##### tendency as it was. The end of the stage then only adds the divergence of Λᴴ M, for which
##### Λᴴ, which the loop's flux needs at neighbors too, is stored. Without moisture every term is
##### exactly zero.
#####
##### Where the microphysics adjusts the partition of its moisture density to saturation
##### (`saturation_adjusted_equilibrium`) and the cell holds cloud, the pressure the core
##### re-diagnoses is that of the adjusted partition, in which warming evaporates condensate
##### (`adjusted_partition_response`). Its slope in ρθ at fixed densities is ζ ≈ 0.4 of the slope
##### C̄ at the held partition, the moisture density keeps the cloud condensate's sensitivity, and
##### the dry density holds E more than Λᴴ: what the vapor it carries along is worth as
##### condensate, and the rest of the dry air's partial pressure, (1 − ζ) Rᵈ T / (ζ C̄), which is
##### about as large as θ. Carried in the flux like Λᴴ, E would jump by that much across a cloud
##### edge, and the flux of the loop's pressure with it. It is folded into the coefficient
##### instead: the loop's own flux compresses the air at fixed θ and mixing ratios, where the
##### adjusted pressure changes by ζ C̄ (θᴸ + Λᴴ + E) ρᵈ′, so
#####
#####   Cᴸ = ζ C̄ (1 + E / (θᴸ + Λᴴ))
#####
##### is its slope along the loop's flux, that of the moist adiabat: 10 to 15% below C̄, the
##### mismatch of NumericalEarth/Breeze.jl#1086. The slow path, which is not a compression at
##### fixed θ, enters in the units of that slope: the start state's perturbation of ρθ plus its
##### content, and the thermodynamic tendency plus Gᵂ, both with E added to Λᴴ in their dry
##### density terms, are scaled by ς = ζ C̄ / Cᴸ = (θᴸ + Λᴴ) / (θᴸ + Λᴴ + E). The end of the stage
##### takes off what that scaling added along with the content.
#####

# Λᴴ = θ Hᶜ / (cᵖᵐ T − Hᶜ): ∂p/∂ρᵈ = Cᴸ Λᴴ at fixed composition and thermodynamic density.
@inline function fixed_composition_sensitivity(::LiquidIcePotentialTemperatureFormulation, 𝒰, T, constants)
    q = 𝒰.moisture_mass_fractions
    Hᶜ = condensate_latent_energy(q, constants)
    H = mixture_heat_capacity(q, constants) * T - Hᶜ
    return 𝒰.potential_temperature * Hᶜ / ifelse(H == 0, one(H), H)
end

@inline fixed_composition_sensitivity(formulation, 𝒰, T, constants) = zero(T)

# The response (σ, E) of the pressure that the core re-diagnoses where the scheme adjusts the
# partition of its moisture density to the phase `equilibrium`: in a cell that holds cloud, the
# vapor density is the saturation one, ρᵛ⁺(T), and the cloud condensate takes up the rest of the
# moisture density, a fraction λ(T) of it as liquid. Elsewhere, and for a scheme that adjusts no
# partition (`equilibrium = nothing`), both are zero.
#
# Derivation, with C̄ and Λᴴ the slopes at the held partition. A change at the held temperature
# puts the moisture into the cloud condensate, so the pressure changes by
# dp₀ = C̄ [d(ρθ) − Λᶜ d(ρqᵉ) + …], Λᶜ = λ Λˡ + (1 − λ) Λⁱ. The temperature then moves by dT, and
# with it the partition: the vapor density by sᵛ dT, sᵛ = dρᵛ⁺/dT, at the cost of the condensate,
# and the liquid by ρᶜ (dλ/dT) dT at the cost of the ice, with ρᶜ the cloud condensate density.
# Hence dp = dp₀ − C̄ S dT with S = (Λᵛ − Λᶜ) sᵛ + (Λˡ − Λⁱ) ρᶜ dλ/dT. The equation of state
# p = (ρᵈ Rᵈ + ρᵛ Rᵛ) T closes it, N dT = dp − Rᵈ T dρᵈ with N = ρ Rᵐ + Rᵛ T sᵛ, so that
#
#   dp = ζ dp₀ + (1 − ζ) Rᵈ T dρᵈ ,        ζ = 1 / (1 + C̄ σ) ,        σ = S / N .
#
# Warming evaporates condensate, which takes up most of the heat: ζ is about 0.4 at 290 K, and a
# unit of dry air adds the rest of its partial pressure. At fixed mixing ratios the dry air also
# carries the vapor along, which the held-temperature change counts as condensate. In units of
# the adjusted slope ζ C̄, the dry density therefore holds, beyond Λᴴ,
#
#   E = (Λᵛ − Λᶜ) ρᵛ / ρᵈ + Rᵈ T σ ,
#
# and the moisture density keeps the sensitivity Λᶜ that `prognostic_moisture_phase_fractions`
# gives it. sᵛ and dλ/dT are centered differences over ± 1/8 K of the saturation vapor density
# and liquid fraction the adjustment itself uses, so they follow the selected saturation vapor
# pressure and phase equilibrium; the truncation is 10⁻⁵ of sᵛ.
@inline adjusted_partition_response(::Nothing, 𝒰, T, ρᵈ, qᵛᵉ, fᵛ, fˡ, fⁱ, λᵛ, λˡ, λⁱ, constants) = zero(T), zero(T)

@inline function adjusted_partition_response(equilibrium, 𝒰, T, ρᵈ, qᵛᵉ, fᵛ, fˡ, fⁱ, λᵛ, λˡ, λⁱ, constants)
    q = 𝒰.moisture_mass_fractions
    ρ = 𝒰.density
    T̂ = ifelse(T == 0, one(T), T)
    ρ̂ᵈ = ifelse(ρᵈ == 0, one(ρᵈ), ρᵈ)
    Rᵈ = dry_air_gas_constant(constants)
    Rᵛ = vapor_gas_constant(constants)
    Rᵐ = mixture_gas_constant(q, constants)

    # The cloud condensate takes the moisture's changes where the vapor takes none, and is the
    # moisture the vapor leaves.
    adjusted = fᵛ == 0
    ρᶜ = ρ * max(0, qᵛᵉ - q.vapor)
    λᶜ = fˡ * λˡ + fⁱ * λⁱ

    δ = convert(typeof(T̂), 1//8)
    ρᵛ₊, λ₊ = equilibrium_partition(T̂ + δ, equilibrium, constants)
    ρᵛ₋, λ₋ = equilibrium_partition(T̂ - δ, equilibrium, constants)
    sᵛ = (ρᵛ₊ - ρᵛ₋) / 2δ
    ∂λ∂T = (λ₊ - λ₋) / 2δ

    S = (λᵛ - λᶜ) * sᵛ + (λˡ - λⁱ) * ρᶜ * ∂λ∂T
    N = ρ * Rᵐ + Rᵛ * T̂ * sᵛ
    σ = S / ifelse(N == 0, one(N), N)
    E = (λᵛ - λᶜ) * ρ * q.vapor / ρ̂ᵈ + Rᵈ * T̂ * σ

    return ifelse(adjusted, σ, zero(σ)), ifelse(adjusted, E, zero(E))
end

# The same, from the cell: the sensitivities and the phases of the moisture are evaluated only
# for a scheme that adjusts a partition.
@inline adjusted_partition_response(::Nothing, formulation, i, j, k, grid, 𝒰, T, ρᵈ, qᵛᵉ,
                                    microphysics, microphysical_fields, constants) = zero(T), zero(T)

@inline function adjusted_partition_response(equilibrium, formulation, i, j, k, grid, 𝒰, T, ρᵈ, qᵛᵉ,
                                             microphysics, microphysical_fields, constants)
    q = 𝒰.moisture_mass_fractions
    fᵛ, fˡ, fⁱ = prognostic_moisture_phase_fractions(i, j, k, grid, microphysics, microphysical_fields, q)
    λᵛ, λˡ, λⁱ = moisture_pressure_sensitivities(formulation, 𝒰, T, ρᵈ, constants)
    return adjusted_partition_response(equilibrium, 𝒰, T, ρᵈ, qᵛᵉ, fᵛ, fˡ, fⁱ, λᵛ, λˡ, λⁱ, constants)
end

# The saturation vapor density and the liquid fraction of the cloud condensate that the phase
# equilibrium adjusts to at temperature T.
@inline function equilibrium_partition(T, equilibrium, constants)
    surface = equilibrated_surface(equilibrium, T)
    ρᵛ⁺ = saturation_vapor_pressure(T, constants, surface) / (vapor_gas_constant(constants) * T)
    return ρᵛ⁺, surface_liquid_fraction(surface)
end

@inline surface_liquid_fraction(::PlanarLiquidSurface) = true
@inline surface_liquid_fraction(::PlanarIceSurface) = false
@inline surface_liquid_fraction(surface::PlanarMixedPhaseSurface) = surface.liquid_fraction

# The sensitivities (Λᵛ, Λˡ, Λⁱ) of the pressure to the partial densities of vapor, liquid and
# ice at fixed dry and thermodynamic densities, dp = Cᴸ [d(ρθ) − Σₓ Λˣ dρˣ] (from #1253):
# Λˣ = (ρᵈ / ρ) [χˣ − δˣᵛ θ (cᵖᵐ T / H) Rᵛ / Rᵐ], with χˣ the derivative of θˡⁱ at fixed T and p
# along the change of the mass fractions when a unit of phase x is added to a unit of mass.
@inline function moisture_pressure_sensitivities(::LiquidIcePotentialTemperatureFormulation, 𝒰, T, ρᵈ, constants)
    q = 𝒰.moisture_mass_fractions
    θ = 𝒰.potential_temperature
    ρ = 𝒰.density
    κ̂ = 𝒰.exner_exponent

    ĉᵖ = vapor_equivalent_heat_capacity(q, constants)
    cᵖᵐ = mixture_heat_capacity(q, constants)
    Rᵐ = mixture_gas_constant(q, constants)
    H = cᵖᵐ * T - condensate_latent_energy(q, constants)
    Ĥ = ifelse(H == 0, one(H), H)
    θ̂ = ifelse(θ == 0, one(θ), θ)
    ρ̂ = ifelse(ρ == 0, one(ρ), ρ)
    Π = Ĥ / (ĉᵖ * θ̂)

    χᵛ = phase_potential_temperature_content(MoistureMassFractions(1 - q.vapor, - q.liquid, - q.ice), κ̂, q, constants, T, θ, ĉᵖ, Π)
    χˡ = phase_potential_temperature_content(MoistureMassFractions(- q.vapor, 1 - q.liquid, - q.ice), κ̂, q, constants, T, θ, ĉᵖ, Π)
    χⁱ = phase_potential_temperature_content(MoistureMassFractions(- q.vapor, - q.liquid, 1 - q.ice), κ̂, q, constants, T, θ, ĉᵖ, Π)

    density_ratio = ρᵈ / ρ̂
    gas_pressure_content = θ * (cᵖᵐ * T / Ĥ) * vapor_gas_constant(constants) / Rᵐ

    return density_ratio * (χᵛ - gas_pressure_content), density_ratio * χˡ, density_ratio * χⁱ
end

@inline phase_potential_temperature_content(Δq, κ̂, q, constants, T, θ, ĉᵖ, Π) =
    PotentialTemperatureFormulations.potential_temperature_content(Δq, κ̂, q, constants, T, θ, ĉᵖ, Π)

# The liquid fraction of each condensate mass the scheme carries: the phase its sensitivity is
# that of. A scheme declares it per mass with `condensate_liquid_fraction`. The names are passed as
# `Val`s, so that each fraction is known at compile time.
condensate_liquid_fractions(microphysics, names) =
    map(name -> declared_condensate_liquid_fraction(microphysics, name), names)

function declared_condensate_liquid_fraction(microphysics, name::Val)
    fraction = condensate_liquid_fraction(microphysics, name)
    isnothing(fraction) &&
        throw(ArgumentError("The condensate mass $(unval(name)) of $(nameof(typeof(microphysics))) declares no " *
                            "condensate_liquid_fraction, which the acoustic substep loop needs to " *
                            "project its tendency onto the pressure: define " *
                            "AtmosphereModels.condensate_liquid_fraction(microphysics, ::Val{:$(unval(name))})."))
    return fraction
end

# Σ over the condensate masses of their sensitivity times the value of `fields` at (i, j, k). A
# mass with liquid fraction f holds f Λˡ + (1 − f) Λⁱ.
@inline condensate_sensitivity_sum(i, j, k, λˡ, λⁱ, ::Tuple{}, ::Tuple{}) = zero(λˡ)

@inline function condensate_sensitivity_sum(i, j, k, λˡ, λⁱ, liquid_fractions::Tuple, fields::Tuple)
    f = first(liquid_fractions)
    c = @inbounds first(fields)[i, j, k]
    return (f * λˡ + (1 - f) * λⁱ) * c +
           condensate_sensitivity_sum(i, j, k, λˡ, λⁱ, Base.tail(liquid_fractions), Base.tail(fields))
end

# Everything the content of a stage is evaluated from: the stage-entry state the sensitivities are
# evaluated at (`moisture_content_state`), and the start state and the slow tendencies
# (`moisture_content_densities`).
moisture_content_arguments(substepper, model, U⁰) =
    moisture_content_state(substepper, model), moisture_content_densities(substepper, model, U⁰)

# The condensate names are mapped as `Val`s below, so that the calls for each are compiled for it.
function moisture_content_state(substepper, model)
    microphysics = model.microphysics
    condensate_vals = map(Val, condensate_field_names(microphysics))
    return (; formulation = model.formulation, dynamics = model.dynamics, microphysics,
            equilibrium = saturation_adjusted_equilibrium(microphysics),
            microphysical_fields = model.microphysical_fields, constants = model.thermodynamic_constants,
            ρᵈ = model.dynamics.dry_density, ρ = model.dynamics.total_density,
            qᵛᵉ = specific_prognostic_moisture(model), Λᴴ = substepper.fixed_composition_sensitivity,
            liquid_fractions = condensate_liquid_fractions(microphysics, condensate_vals))
end

function moisture_content_densities(substepper, model, U⁰)
    microphysics = model.microphysics
    Gⁿ = model.timestepper.Gⁿ
    moisture_name = moisture_prognostic_name(microphysics)
    condensate_names = condensate_field_names(microphysics)
    condensate_vals = map(Val, condensate_names)
    timestepper = model.timestepper
    return (; ρᵈ⁰ = U⁰.ρᵈ, Gᵗρᵈ = substepper.transport_density_tendency, Gˢρᵈ = Gⁿ.ρᵈ,
              ρqᵐ⁰ = U⁰[moisture_name], ρqᵐ = model.moisture_density,
              Gρqᵐ = moisture_forcing(timestepper, model, moisture_name),
              ρqᶜ⁰ = values(U⁰[condensate_names]),
              ρqᶜ = values(model.microphysical_fields[condensate_names]),
              Gρqᶜ = map(name -> moisture_forcing(timestepper, model, unval(name)), condensate_vals))
end

# The slow tendency of the moisture or condensate density `name` that the content ramps with over
# a stage: the stage's forcing of that density, which the tendency storage holds when the loop
# starts unless the time stepper builds the scalar tendencies after the loop, and then predicts it.
moisture_forcing(timestepper, model, name) = timestepper.Gⁿ[name]

# The sensitivities at the stage-entry state: λᵐ of the prognostic moisture density, λˡ and λⁱ of the
# condensate phases, the dilution Σₐ λₐ rₐ, what the dry density holds beyond the dilution (the
# cached Λᴴ, plus E where the scheme adjusts the partition of its moisture), and the scale ς of the
# slow path in the units of the loop's coefficient: one, except where the partition is adjusted
# (Section 3b).
@inline function stage_entry_sensitivities(i, j, k, grid, s, ρqᶜ)
    @inbounds begin
        ρᵈ = s.ρᵈ[i, j, k]
        ρ = s.ρ[i, j, k]
        qᵛᵉ = s.qᵛᵉ[i, j, k]
        λᴴ = s.Λᴴ[i, j, k]
    end

    q = grid_moisture_fractions(i, j, k, grid, s.microphysics, ρ, qᵛᵉ, s.microphysical_fields)
    ρ̂ᵈ = ifelse(ρᵈ == 0, one(ρᵈ), ρᵈ)
    𝒰 = compressible_density_state(i, j, k, s.formulation, s.dynamics, ρ̂ᵈ, ρ, q)
    T = temperature(𝒰, s.constants)
    λᵛ, λˡ, λⁱ = moisture_pressure_sensitivities(s.formulation, 𝒰, T, ρᵈ, s.constants)

    # The moisture density holds the phases a change of it takes: the vapor, unless the scheme
    # diagnoses condensate from it (`prognostic_moisture_phase_fractions`).
    fᵛ, fˡ, fⁱ = prognostic_moisture_phase_fractions(i, j, k, grid, s.microphysics, s.microphysical_fields, q)
    λᵐ = fᵛ * λᵛ + fˡ * λˡ + fⁱ * λⁱ
    Σλr = (λᵐ * ρ * qᵛᵉ + condensate_sensitivity_sum(i, j, k, λˡ, λⁱ, s.liquid_fractions, ρqᶜ)) / ρ̂ᵈ

    # Where the partition is adjusted, the dry density holds E more than Λᴴ, and the slow path
    # is scaled to the loop's coefficient, the slope along its own flux.
    _, E = adjusted_partition_response(s.equilibrium, 𝒰, T, ρᵈ, qᵛᵉ, fᵛ, fˡ, fⁱ, λᵛ, λˡ, λⁱ, s.constants)
    θ⁺ = 𝒰.potential_temperature + λᴴ
    θ⁺ᴱ = θ⁺ + E
    ς = ifelse(θ⁺ᴱ == 0, one(θ⁺), θ⁺ / ifelse(θ⁺ᴱ == 0, one(θ⁺), θ⁺ᴱ))

    return λᵐ, λˡ, λⁱ, Σλr, λᴴ + E, ς
end

# The content of the state with dry density `ρᵈ⁰`, moisture density `ρqᵐ⁰` and condensate masses
# `ρqᶜ⁰` relative to the stage-entry state, at the stage-entry sensitivities: W(U⁰) − W(Yᵢ₋₁).
@inline function relative_moisture_content(i, j, k, grid, s, sensitivities, ρᵈ⁰, ρqᵐ⁰, ρqᶜ⁰, ρqᵐ, ρqᶜ)
    λᵐ, λˡ, λⁱ, Σλr, λᴴᴱ, ς = sensitivities
    @inbounds begin
        Δρᵈ = ρᵈ⁰[i, j, k] - s.ρᵈ[i, j, k]
        W⁰ = - λᵐ * (ρqᵐ⁰[i, j, k] - ρqᵐ[i, j, k]) -
               (condensate_sensitivity_sum(i, j, k, λˡ, λⁱ, s.liquid_fractions, ρqᶜ⁰) -
                condensate_sensitivity_sum(i, j, k, λˡ, λⁱ, s.liquid_fractions, ρqᶜ)) +
               (Σλr + λᴴᴱ) * Δρᵈ
    end
    return W⁰
end

# The content W⁰ of the start state relative to the stage-entry state, its slow rate Gᵂ, and the
# scale ς of the slow path.
@inline function moisture_content_and_tendency(i, j, k, grid, s, d)
    sensitivities = stage_entry_sensitivities(i, j, k, grid, s, d.ρqᶜ)
    λᵐ, λˡ, λⁱ, Σλr, λᴴᴱ, ς = sensitivities
    W⁰ = relative_moisture_content(i, j, k, grid, s, sensitivities, d.ρᵈ⁰, d.ρqᵐ⁰, d.ρqᶜ⁰, d.ρqᵐ, d.ρqᶜ)

    @inbounds begin
        Gᵂ = - λᵐ * d.Gρqᵐ[i, j, k] - condensate_sensitivity_sum(i, j, k, λˡ, λⁱ, s.liquid_fractions, d.Gρqᶜ) +
               Σλr * d.Gᵗρᵈ[i, j, k] + λᴴᴱ * d.Gˢρᵈ[i, j, k]
    end

    return W⁰, Gᵂ, ς
end

# Take the moisture content off the loop's pressure at the end of a stage, which leaves the
# perturbation of the thermodynamic density for `_recover_full_state!`: the part the start of the
# stage evaluated (`stage_end_moisture_content`: the content of the start state and the ramp of its
# slow rate over the stage's forcing interval), and the content `− ∇·(Λᴴ M)` that the loop's own
# mass flux built, with `M` that flux integrated over the stage's substeps of size `Δτ`. `M` is the
# sum the transport velocity is averaged from, so this runs before
# `finalize_time_averaged_velocity!` normalizes it (see Section 10).
function remove_moisture_content!(substepper::AcousticSubstepper, model, U⁰, Δτ)
    grid = model.grid
    fill_integrated_momentum_halos!(substepper, model)
    @apply_regionally launch!(architecture(grid), grid, :xyz, _remove_moisture_content!,
                              substepper.density_potential_temperature_perturbation,
                              substepper.stage_end_moisture_content,
                              fast_content_arguments(substepper, model, U⁰)..., Δτ, 1 - substepper.forward_weight)
    return nothing
end

# `fast_content_divergence` reads the horizontal sums `M` across the east and north faces of a cell,
# and the substeps accumulate them in the interior only: on distributed grids, exchange them first.
function fill_integrated_momentum_halos!(substepper, model)
    M = substepper.time_averaged_velocities
    fill_substep_halos!((M.u, M.v), model)
    return nothing
end

# The arguments of `fast_content_divergence` after the indices, up to the substep size.
function fast_content_arguments(substepper, model, U⁰)
    M = substepper.time_averaged_velocities
    return (model.grid, substepper.fixed_composition_sensitivity, model.dynamics,
            M.u, M.v, M.w, substepper.momentum_perturbation.w, U⁰.ρu, U⁰.ρv, U⁰.ρw, model.momentum)
end

@kernel function _remove_moisture_content!(ϖ, content, grid, Λᴴ, dynamics, Σρu′, Σρv′, Σρw′, ρw′, ρu⁰, ρv⁰, ρw⁰, ρ𝐮ᴸ,
                                           Δτ, ωˢ⁻)
    i, j, k = @index(Global, NTuple)
    ∇_ΛM = fast_content_divergence(i, j, k, grid, Λᴴ, dynamics, Σρu′, Σρv′, Σρw′, ρw′, ρu⁰, ρv⁰, ρw⁰, ρ𝐮ᴸ, ωˢ⁻)
    @inbounds ϖ[i, j, k] -= content[i, j, k] - Δτ * ∇_ΛM
end

# The divergence of Λᴴ times the mass flux the loop has summed to `Σρu′, Σρv′, Σρw′`: less `Δτ`
# times this is the content the loop's own flux has built in its pressure variable.
@inline function fast_content_divergence(i, j, k, grid, Λᴴ, dynamics, Σρu′, Σρv′, Σρw′, ρw′, ρu⁰, ρv⁰, ρw⁰, ρ𝐮ᴸ, ωˢ⁻)
    ∇ʰ_ΛM = V⁻¹ᶜᶜᶜ(i, j, k, grid) * (δxTᶜᵃᵃ(i, j, k, grid, θFˣ, Λᴴ, Σρu′) + δyTᵃᶜᵃ(i, j, k, grid, θFʸ, Λᴴ, Σρv′))
    ∂z_ΛM = ∂zᶜᶜᶜ(i, j, k, grid, fast_content_flux_z, Λᴴ, dynamics, Σρw′, ρw′, ρu⁰, ρv⁰, ρw⁰, ρ𝐮ᴸ, ωˢ⁻)
    return ∇ʰ_ΛM + ∂z_ΛM
end

# Λᴴ times the vertical mass flux the loop integrated: the sum of (ρw)′ over the substeps, less the
# off-centering's share of its change over the stage (Section 10). (ρw)′ is the loop's vertical
# momentum, which is the contravariant one over terrain, so the rewind it started from is the
# difference of `transport_ρw`, as in `_finalize_time_averaged_velocity!`. The top face, which
# `initialize_vertical_momentum_perturbation!` does not reach, starts from zero.
@inline function fast_content_flux_z(i, j, k, grid, Λᴴ, dynamics, Σρw′, ρw′, ρu⁰, ρv⁰, ρw⁰, ρ𝐮ᴸ, ωˢ⁻)
    rewind = loop_vertical_momentum_rewind(i, j, k, grid, dynamics, ρu⁰, ρv⁰, ρw⁰, ρ𝐮ᴸ.ρu, ρ𝐮ᴸ.ρv, ρ𝐮ᴸ.ρw)
    ρw′⁰ = ifelse(k > size(grid, 3), zero(rewind), rewind)
    return @inbounds ℑbzᵃᵃᶠ(i, j, k, grid, Λᴴ) * (Σρw′[i, j, k] - ωˢ⁻ * (ρw′[i, j, k] - ρw′⁰))
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Compute the dry air's share, `ρᵈ / ρ`, of the divergence of the mass flux `ρ 𝐮` that the
moisture tendencies were built with, where `velocities` are their transport velocities: the dry
density tendency that the dilution part of the moisture content ramps with (Section 3b). Call
this whenever the moisture tendencies are built, with the velocities they were built with, and
with `ρᵈ` the dry density of the state they were built from: after the acoustic loop has
recovered the stage-end continuity density, that is [`scalar_state_dry_density`](@ref).
"""
function compute_transport_density_tendency!(substepper::AcousticSubstepper, model, velocities,
                                             ρᵈ=model.dynamics.dry_density)
    grid = model.grid
    @apply_regionally launch!(architecture(grid), grid, :xyz, _compute_transport_density_tendency!,
                              substepper.transport_density_tendency, grid,
                              ρᵈ, model.dynamics.total_density, velocities.u, velocities.v, velocities.w)
    return nothing
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the dry density of the state the scalars hold, `ρ - Σρˣ`: the total density, diagnosed
at stage entry, less the water densities. Between the acoustic loop's recovery of the stage-end
continuity density and the scalars' update, this is the stage-entry dry density, which the
scalar tendencies built then pair with. The stage-end `ρᵈ` would make the dry share of their mass
flux `ρᵈ⁺ / ρᵈ⁻` times too large, so the dilution no longer cancels the compression of moisture
that moves with the air.
"""
scalar_state_dry_density(model) =
    KernelFunctionOperation{Center, Center, Center}(total_less_water_density, model.grid,
                                                    model.dynamics.total_density, model.microphysics,
                                                    model.moisture_density, model.microphysical_fields)

@inline total_less_water_density(i, j, k, grid, ρ, microphysics, moisture_density, microphysical_fields) =
    @inbounds ρ[i, j, k] - total_condensate_density(i, j, k, microphysics, moisture_density, microphysical_fields)

@kernel function _compute_transport_density_tendency!(Gᵗρᵈ, grid, ρᵈ, ρ, u, v, w)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        ρ̂ = ifelse(ρ[i, j, k] == 0, one(eltype(ρ)), ρ[i, j, k])
        ∇_ρu = V⁻¹ᶜᶜᶜ(i, j, k, grid) * (δxᶜᵃᵃ(i, j, k, grid, transport_mass_flux_x, ρ, u) +
                                        δyᵃᶜᵃ(i, j, k, grid, transport_mass_flux_y, ρ, v)) +
               ∂zᶜᶜᶜ(i, j, k, grid, transport_mass_flux_z, ρ, w)
        Gᵗρᵈ[i, j, k] = - ρᵈ[i, j, k] / ρ̂ * ∇_ρu
    end
end

@inline transport_mass_flux_x(i, j, k, grid, ρ, u) = @inbounds Axᶠᶜᶜ(i, j, k, grid) * ℑxᶠᵃᵃ(i, j, k, grid, ρ) * u[i, j, k]
@inline transport_mass_flux_y(i, j, k, grid, ρ, v) = @inbounds Ayᶜᶠᶜ(i, j, k, grid) * ℑyᵃᶠᵃ(i, j, k, grid, ρ) * v[i, j, k]
@inline transport_mass_flux_z(i, j, k, grid, ρ, w) = @inbounds ℑzᵃᵃᶠ(i, j, k, grid, ρ) * w[i, j, k]

#####
##### Section 4 — Adaptive substep computation (acoustic CFL)
#####

# Acoustic substep count from the horizontal acoustic CFL, N ≈ ⌈|Δt| cᵃᶜ / (ν Δx_min)⌉, with
# cᵃᶜ = √(γᵈ Rᵈ Tᵣ) at a nominal Tᵣ = 300 K and ν the target Courant number `acoustic_cfl`
# (0.5 is the conventional ERF/WRF target). The substepper computes Δx_min once (a GPU reduction).
function compute_acoustic_substeps(Δx_min::Number, Δt, thermodynamic_constants, acoustic_cfl)
    FT   = typeof(Δx_min)
    Rᵈ   = dry_air_gas_constant(thermodynamic_constants)
    cᵖᵈ  = thermodynamic_constants.dry_air.heat_capacity
    γᵈ   = cᵖᵈ / (cᵖᵈ - Rᵈ)
    cᵃᶜ  = sqrt(γᵈ * Rᵈ * FT(300))

    return max(1, ceil(Int, abs(Δt) * cᵃᶜ / (acoustic_cfl * Δx_min)))
end

compute_acoustic_substeps(grid, Δt, thermodynamic_constants, acoustic_cfl) =
    compute_acoustic_substeps(minimum_horizontal_spacing(grid), Δt, thermodynamic_constants, acoustic_cfl)

# A `Flat` direction has no spacing and drops out of the minimum.
function minimum_horizontal_spacing(grid)
    FT = eltype(grid)
    TX, TY, _ = topology(grid)
    Δx = TX === Flat ? typemax(FT) : minimum_xspacing(grid)
    Δy = TY === Flat ? typemax(FT) : minimum_yspacing(grid)
    return min(Δx, Δy)
end

@inline acoustic_substeps(N::Int, Δx_min, Δt, constants, acoustic_cfl) = N
@inline acoustic_substeps(::Nothing, Δx_min, Δt, constants, acoustic_cfl) =
    compute_acoustic_substeps(Δx_min, Δt, constants, acoustic_cfl)

#####
##### Section 5 — Stage substep distribution
#####

# Substeps for a stage covering Δt_stage = β·Δt: ⌈β·N⌉ for a fixed full-step count N,
# or the acoustic-CFL count for the stage interval when adaptive (substeps = nothing).
#
# When adaptive, a stage covering more than half of Δt takes at least two substeps. A single
# acoustic substep over most of the outer step is unstable even below the acoustic CFL target:
# SSPMIS43 (first stage 0.56 Δt) on a 5 km tropical-cyclone grid grew a near-surface mode and
# failed for every Δt between 11 and 12.5 s, where its first stage got one substep of 6.2–7 s,
# while Δt ≥ 13 s, with two substeps, ran 6 h. Short stages keep the CFL count.
@inline minimum_stage_substeps(β) = ifelse(β > 1//2, 2, 1)

@inline _stage_substeps(N::Integer, β, Δt_stage, Δx_min, constants, acoustic_cfl) = max(1, ceil(Int, β * N))
@inline _stage_substeps(::Nothing, β, Δt_stage, Δx_min, constants, acoustic_cfl) =
    max(minimum_stage_substeps(β), compute_acoustic_substeps(Δx_min, Δt_stage, constants, acoustic_cfl))

# Uniform full-step count N rounded up to a multiple of 6 so β·N is integral (ConstantSubstepSize,
# MonolithicFirstStage stages 2–3).
@inline function _uniform_substep_count(Δt, Δx_min, constants, acoustic_cfl, substeps)
    N_raw = acoustic_substeps(substeps, Δx_min, Δt, constants, acoustic_cfl)
    return max(6, 6 * cld(N_raw, 6))
end

# ProportionalSubsteps: each stage covers its own interval β·Δt with ⌈β·N⌉ substeps sized to tile
# it exactly (Δτ = β·Δt/Nτ). Exact coverage at the minimum count; Δτ may differ slightly by stage.
@inline function stage_substep_count_and_size(::ProportionalSubsteps, β_stage, Δt, Δx_min, constants, acoustic_cfl, substeps)
    Δt_stage = β_stage * Δt
    Nτ = _stage_substeps(substeps, β_stage, Δt_stage, Δx_min, constants, acoustic_cfl)
    return Nτ, Δt_stage / Nτ
end

# ConstantSubstepSize: about one substep size Δt/N for all stages. N is a multiple of 6, so the WS-RK3
# stages (β = 1/3, 1/2, 1) take exactly β·N substeps of Δt/N. A stage whose β·N is not an integer (the
# MIS tableaux) takes round(β·N) substeps sized to cover its interval β·Δt exactly.
@inline function stage_substep_count_and_size(::ConstantSubstepSize, β_stage, Δt, Δx_min, constants, acoustic_cfl, substeps)
    N = _uniform_substep_count(Δt, Δx_min, constants, acoustic_cfl, substeps)
    return uniform_stage_substeps(β_stage, Δt, N)
end

# MonolithicFirstStage: a stage shorter than 5/12 of the step (the first WS-RK3 stage, β = 1/3) takes a
# single substep over its interval β·Δt; longer stages are the same as ConstantSubstepSize.
@inline function stage_substep_count_and_size(::MonolithicFirstStage, β_stage, Δt, Δx_min, constants, acoustic_cfl, substeps)
    β_stage < (1//3 + 1//2) / 2 && return 1, β_stage * Δt
    N = _uniform_substep_count(Δt, Δx_min, constants, acoustic_cfl, substeps)
    return uniform_stage_substeps(β_stage, Δt, N)
end

@inline function uniform_stage_substeps(β_stage, Δt, N)
    Nτ = max(1, round(Int, β_stage * N))
    Δτ = Nτ == β_stage * N ? Δt / N : β_stage * Δt / Nτ
    return Nτ, Δτ
end

#####
##### Section 6 — Tridiagonal solver coefficient tag types
#####
##### These are stateless tags. The BatchedTridiagonalSolver dispatches on
##### them via `get_coefficient(...)` and computes the entry on the fly.
#####
##### Solver row index k_s aligns with face index k:
#####  - row 1     = bottom-boundary face (b = 1, c = 0, RHS = 0 → (ρw)′[1] = 0)
#####  - rows 2..Nz = interior faces; tridiagonal couples neighbours
#####  - top face (Nz+1) lives outside the solver and is held at 0
#####

struct AcousticTridiagLower    end
struct AcousticTridiagDiagonal end
struct AcousticTridiagUpper    end

import Oceananigans.Solvers: get_coefficient

# At face k, the implicit centered-CN system for `(ρw)′` couples to
# `(ρθ)′` at centers k and k-1 (above and below the face) and to `ρ′`
# at the same centers. Inline coefficient functions:

# Boundary-aware center-to-face z interpolation. At an interior face
# (both adjacent centers are active) this is the standard 2-point average.
# At a boundary face (one of the two adjacent centers is peripheral) the
# peripheral neighbor is replaced by the interior one before averaging,
# giving a one-sided interpolation that returns the interior cell value.
# Mirrors the `ℑbzᵃᵃᶜ` pattern used in Oceananigans CATKE
# (`TKEBasedVerticalDiffusivities.jl`).
@inline function ℑbzᵃᵃᶠ(i, j, k, grid, ψ)
    @inbounds f⁺ = ψ[i, j, k]      # cell ABOVE face k (cell index k)
    @inbounds f⁻ = ψ[i, j, k - 1]  # cell BELOW face k (cell index k-1)

    p⁺ = peripheral_node(i, j, k,     grid, Center(), Center(), Center())
    p⁻ = peripheral_node(i, j, k - 1, grid, Center(), Center(), Center())

    f⁺ = ifelse(p⁺, f⁻, f⁺)
    f⁻ = ifelse(p⁻, f⁺, f⁻)

    return (f⁺ + f⁻) / 2
end

#####
##### Off-centered CN tridiag derivation
#####

# At face k the (ρw)′ CN update is
#
#   (ρw)′ₙ(k) = (ρw)′ₒ(k) + Δτ Gˢρw(k) − Δτ(ωˢ⁻ ∂z p′ₒ + ωᵐ⁺ ∂z p′ₙ) − Δτ g(ωˢ⁻ ρ′_faceₒ + ωᵐ⁺ ρ′_faceₙ),
#
# with ωᵐ⁺=(1+ε)/2, ωˢ⁻=(1−ε)/2 (ε=0 centered). p′ = Cᴸ(ρθ)′ with the cell-centered Cᴸ, so the
# discrete PGF is the gradient of the product Cᴸ·(ρθ)′ (not Cᴸ_face·∂z(ρθ)′). Post-solve
# substitution (δτᵐ⁺=ωᵐ⁺Δτ):
#
#   ρ′ₙ(k)    = ρ′★(k)  − δτᵐ⁺((ρw)′ₙ(k+1) − (ρw)′ₙ(k))/Δz_c(k)
#   (ρθ)′ₙ(k) = ρθ′★(k) − δτᵐ⁺(θᴸ_face(k+1)(ρw)′ₙ(k+1) − θᴸ_face(k)(ρw)′ₙ(k))/Δz_c(k)
#
# yields the tridiag coefficients (ω≡ωᵐ⁺). Every PGF and buoyancy entry carries the face dry-mass
# fraction qᵈ(k) (`dynamics_mass_fractionᶜᶜᶠ`), matching the explicit halves in
# `_build_vertical_rhs!`. Damping and sponge act on (ρw)′ itself and take no factor:
#
#   A[k,k+1] = qᵈ(k)[−(ωΔτ)² Cᴸ(k)  θᴸ_face(k+1) rdz_c(k)   /Δzᶠ(k) − (ωΔτ)² g rdz_c(k)/2]
#   A[k,k]   = 1 + qᵈ(k)[(ωΔτ)² θᴸ_face(k)(Cᴸ(k)rdz_c(k)+Cᴸ(k−1)rdz_c(k−1))/Δzᶠ(k) + (ωΔτ)² g(rdz_c(k)−rdz_c(k−1))/2]
#   A[k,k−1] = qᵈ(k)[−(ωΔτ)² Cᴸ(k−1)θᴸ_face(k−1)rdz_c(k−1)/Δzᶠ(k) + (ωΔτ)² g rdz_c(k−1)/2]
#
# Implicit vertical damping: for `ThermalDivergenceDamping(damp_vertical=true)`, the vertical divergence
# damping folds into the same tridiag via a discrete vertical Laplacian on (ρw)′:
#
#   (ρw)′ₙ − ωαΔz² ∂z²(ρw)′ₙ = (ρw)′ₒ + (1−ω)αΔz² ∂z²(ρw)′ₒ.
#
# With dᵐ⁺≡ωαΔz², the −∂z² stencil adds  A[k,k±1] += −dᵐ⁺ rdz_c(k or k−1)/Δzᶠ(k),  A[k,k] += +dᵐ⁺(rdz_c(k)
# + rdz_c(k−1))/Δzᶠ(k); the matching (1−ω) term goes on the predictor RHS in `_build_vertical_rhs!`.
# Constant-Courant scaling γ_z=αΔz²/Δτ makes dᵐ⁺ Δτ-independent. `damp_vertical=false`/`NoDivergenceDamping` ⇒ 0.

# Implicit upper Rayleigh sponge (Klemp, Dudhia & Hassiotis 2008): a layer of thickness `depth`
# below the lid damps the **total** vertical momentum at peak `damping_rate` (1/s) × ramp shape,
# using the reference face coordinate `rnode` (terrain-following grids get a horizontally uniform
# sponge in r). Outside the layer the ramp vanishes and nothing is touched.
#
# Within a substep the total splits as ρw = ρwᴸ + (ρw)′, so the damping −γ(ρwᴸ + (ρw)′) splits too:
#
#   * the stage-entry part −γ ρwᴸ is a *known* constant over the substep loop, so it rides along in
#     the slow tendency Gˢρw (`sponge_slow_tendency`, assembled once per stage);
#   * the acoustic part −γ (ρw)′ is CN-weighted into the column tridiag: `|δτᵐ⁺|·γ` on the LHS
#     diagonal (`sponge_term_diag`), matched by `|δτˢ⁻|·γ·ρw_old` on the RHS in
#     `_build_vertical_rhs!` (`sponge_rhs`). Local in z, so no off-diagonal coupling.
#
# Damping only the perturbation would leave an established (quasi-steady) gravity wave untouched —
# (ρw)′ measures the *change* over a stage, not the wave itself — and the absorbing layer would be a
# no-op at the very moment it is needed. `|δτ|` (not δτ) makes the acoustic half a one-sided
# dissipative regularizer for either integration direction (forward through a sponge is
# intentionally not exactly invertible).
#
# γ = rate × ramp(z) is a function of the reference face coordinate alone, so it is precomputed
# once per z-face by `materialize_sponge` and read here with a single load. It is read twice per
# face per acoustic substep: from the tridiag diagonal, inside the serial-in-k Thomas sweep, and
# from `_build_vertical_rhs!`.
@inline sponge_damping(i, j, k, grid, ::Nothing) = zero(grid)
@inline sponge_damping(i, j, k, grid, sponge::UpperSponge) = @inbounds sponge.damping_profile[i, j, k]

materialize_sponge(grid, ::Nothing) = nothing

# Materialize the grid-free `UpperSponge` skeleton: evaluate its ramp once per z-face into the
# 1D damping-rate profile γ(z) = rate × ramp(z).
function materialize_sponge(grid, sponge::UpperSponge)
    isnothing(sponge.mask) || return materialize_masked_sponge(grid, sponge)

    # Converting to the *grid* float type is what keeps γ out of the tridiag's promotion path: a
    # Float64 γ on a Float32 grid would widen the whole Thomas recurrence, per column per substep.
    FT = eltype(grid)
    damping_rate = convert(FT, sponge.damping_rate)
    depth = convert(FT, sponge.depth)

    # Faces 1:Nz+1 are the whole read range (the tridiag covers 1:Nz and `_build_vertical_rhs!`
    # is launched over 1:Nz+1), so the halo values are left at the field's initial zero.
    damping_profile = Field{Nothing, Nothing, Face}(grid)

    @apply_regionally launch_sponge_damping_profile!(damping_profile, grid, damping_rate, depth, sponge.ramp)

    return UpperSponge(damping_rate, depth, sponge.ramp, nothing, damping_profile)
end

# With a `mask` the damping rate varies horizontally, so it is evaluated into a full z-face field:
# γ = rate × max(ramp(r), mask(x, y, z)), read at the same (i, j, k) as the 1D profile.
function materialize_masked_sponge(grid, sponge::UpperSponge)
    FT = eltype(grid)
    damping_rate = convert(FT, sponge.damping_rate)
    depth = convert(FT, sponge.depth)
    damping_profile = ZFaceField(grid)

    @apply_regionally launch_masked_sponge_damping!(damping_profile, grid, damping_rate, depth, sponge.ramp, sponge.mask)

    return UpperSponge(damping_rate, depth, sponge.ramp, nothing, damping_profile)
end

# Per-region launchers: the kernel extents come from the regional grid.
launch_sponge_damping_profile!(γ, grid, damping_rate, depth, ramp) =
    launch!(architecture(grid), grid, tuple(size(grid, 3) + 1), _compute_sponge_damping_profile!,
            γ, grid, damping_rate, depth, ramp)

function launch_masked_sponge_damping!(γ, grid, damping_rate, depth, ramp, mask)
    Nx, Ny, Nz = size(grid)
    launch!(architecture(grid), grid, (Nx, Ny, Nz + 1), _compute_masked_sponge_damping!,
            γ, grid, damping_rate, depth, ramp, mask)
    return nothing
end

@kernel function _compute_masked_sponge_damping!(γ, grid, damping_rate, depth, ramp, mask)
    i, j, k = @index(Global, NTuple)
    r = rnode(i, j, k, grid, Center(), Center(), Face())
    # `node` gives the coordinates `set!` passes to functions: (λ, φ, z) on a LatitudeLongitudeGrid
    # (`xnode`/`ynode` would give distances in metres there), (x, y, z) on a RectilinearGrid.
    m = mask(node(i, j, k, grid, Center(), Center(), Face())...)
    @inbounds γ[i, j, k] = damping_rate * max(ramp(r, grid.Lz, depth), m)
end

# `ramp` is an arbitrary user-supplied callable, so this is the only place it is evaluated,
# once per face at construction rather than per substep.
@kernel function _compute_sponge_damping_profile!(γ, grid, damping_rate, depth, ramp)
    k = @index(Global)
    z = rnode(1, 1, k, grid, Center(), Center(), Face())
    @inbounds γ[1, 1, k] = damping_rate * ramp(z, grid.Lz, depth)
end

@inline sponge_term_diag(i, j, k, grid, sponge, δτᵐ⁺) =
    abs(δτᵐ⁺) * sponge_damping(i, j, k, grid, sponge)

# `_build_vertical_rhs!` loads ρw′ at this face anyway, so there is nothing for a `::Nothing`
# specialization to save here (unlike `sponge_slow_tendency` below).
@inline sponge_rhs(i, j, k, grid, sponge, δτˢ⁻, ρw_old) =
    @inbounds abs(δτˢ⁻) * sponge_damping(i, j, k, grid, sponge) * ρw_old[i, j, k]

# Rayleigh damping of the stage-entry vertical momentum, folded into the slow tendency Gˢρw. `ρwᴸ`
# is the **Cartesian** ρw on both height-coordinate and terrain-following grids (see the terrain
# assembly for why targeting ρw̃ would force the mean flow). `direction = sign(Δτ)` keeps the term
# dissipative when integrating backwards, since `_build_vertical_rhs!` scales Gˢρw by the *signed*
# Δτ (the acoustic half gets the same treatment through its `abs(δτ)` weights). Riding in Gˢρw also
# means this half is scaled by `vertical_momentum_tendency_factor` along with the rest of the slow
# tendency — irrelevant at its default of 1, but worth knowing if that knob is ever turned down.
# The `::Nothing` method is what keeps ρwᴸ out of the sponge-free assembly kernels entirely.
@inline sponge_slow_tendency(i, j, k, grid, ::Nothing, ρwᴸ, direction) = zero(grid)

@inline sponge_slow_tendency(i, j, k, grid, sponge::UpperSponge, ρwᴸ, direction) =
    @inbounds -direction * sponge_damping(i, j, k, grid, sponge) * ρwᴸ[i, j, k]

# Without the last argument: no added mass
const AcousticTridiagEntry = Union{AcousticTridiagLower, AcousticTridiagDiagonal, AcousticTridiagUpper}

@inline get_coefficient(i, j, k, grid, entry::AcousticTridiagEntry, p, direction::ZDirection,
                        θᴸ, Cᴸ, g, δτᵐ⁺, dᵐ⁺, sponge, dynamics) =
    get_coefficient(i, j, k, grid, entry, p, direction, θᴸ, Cᴸ, g, δτᵐ⁺, dᵐ⁺, sponge, dynamics, nothing)

@inline function get_coefficient(i, j, k, grid, ::AcousticTridiagLower, p, ::ZDirection,
                                 θᴸ, Cᴸ, g, δτᵐ⁺, dᵐ⁺, sponge, dynamics, added_mass)
    kᶠ     = k + 1
    Δz⁻¹ᶠ  = Δz⁻¹ᶜᶜᶠ(i, j, kᶠ, grid)
    Δz⁻¹ᵏ⁻ = Δz⁻¹ᶜᶜᶜ(i, j, kᶠ - 1, grid)

    @inbounds Cᵏ⁻ = Cᴸ[i, j, kᶠ - 1]
    θᵏ⁻ = ℑbzᵃᵃᶠ(i, j, kᶠ - 1, grid, θᴸ)

    # Solver index k is the lower-diagonal entry of row (face) kᶠ = k + 1.
    qᵈ = AtmosphereModels.dynamics_mass_fractionᶜᶜᶠ(i, j, kᶠ, grid, dynamics)

    pgf_term  = - δτᵐ⁺^2 * Cᵏ⁻ * θᵏ⁻ * Δz⁻¹ᵏ⁻ * Δz⁻¹ᶠ
    pgf_term  = with_added_mass(pgf_term, added_mass_ratio(i, j, kᶠ, grid, added_mass))
    buoy_term = + δτᵐ⁺^2 * g * Δz⁻¹ᵏ⁻ / 2
    damp_term = - dᵐ⁺ * Δz⁻¹ᵏ⁻ * Δz⁻¹ᶠ

    # Upper sponge is local in z (Rayleigh-type), so no off-diagonal coupling.
    return qᵈ * (pgf_term + buoy_term) + damp_term
end

@inline function get_coefficient(i, j, k, grid, ::AcousticTridiagDiagonal, p, ::ZDirection,
                                 θᴸ, Cᴸ, g, δτᵐ⁺, dᵐ⁺, sponge, dynamics, added_mass)

    Δz⁻¹ᶠ  = Δz⁻¹ᶜᶜᶠ(i, j, k, grid)
    Δz⁻¹ᵏ⁺ = Δz⁻¹ᶜᶜᶜ(i, j, k,     grid)
    Δz⁻¹ᵏ⁻ = Δz⁻¹ᶜᶜᶜ(i, j, k - 1, grid)

    @inbounds begin
        Cᵏ⁺ = Cᴸ[i, j, k]
        Cᵏ⁻ = Cᴸ[i, j, k - 1]
    end

    θᶜᶜᶠ = ℑbzᵃᵃᶠ(i, j, k, grid, θᴸ)
    qᵈ = AtmosphereModels.dynamics_mass_fractionᶜᶜᶠ(i, j, k, grid, dynamics)

    pgf_diag   = δτᵐ⁺^2 * θᶜᶜᶠ * (Cᵏ⁺ * Δz⁻¹ᵏ⁺ + Cᵏ⁻ * Δz⁻¹ᵏ⁻) * Δz⁻¹ᶠ
    pgf_diag   = with_added_mass(pgf_diag, added_mass_ratio(i, j, k, grid, added_mass))
    buoy_diag  = δτᵐ⁺^2 * g * (Δz⁻¹ᵏ⁺ - Δz⁻¹ᵏ⁻) / 2
    damp_diag  = dᵐ⁺ * (Δz⁻¹ᵏ⁺ + Δz⁻¹ᵏ⁻) * Δz⁻¹ᶠ
    spnge_diag = sponge_term_diag(i, j, k, grid, sponge, δτᵐ⁺)

    return 1 + (qᵈ * (pgf_diag + buoy_diag) + damp_diag + spnge_diag) * (k > 1)
end

@inline function get_coefficient(i, j, k, grid, ::AcousticTridiagUpper, p, ::ZDirection,
                                 θᴸ, Cᴸ, g, δτᵐ⁺, dᵐ⁺, sponge, dynamics, added_mass)

    Δz⁻¹ᶠ  = Δz⁻¹ᶜᶜᶠ(i, j, k, grid)
    Δz⁻¹ᵏ⁺ = Δz⁻¹ᶜᶜᶜ(i, j, k, grid)

    @inbounds Cᵏ⁺ = Cᴸ[i, j, k]
    θᵏ⁺ = ℑbzᵃᵃᶠ(i, j, k + 1, grid, θᴸ)
    qᵈ = AtmosphereModels.dynamics_mass_fractionᶜᶜᶠ(i, j, k, grid, dynamics)

    pgf_term  = - δτᵐ⁺^2 * Cᵏ⁺ * θᵏ⁺ * Δz⁻¹ᵏ⁺ * Δz⁻¹ᶠ
    pgf_term  = with_added_mass(pgf_term, added_mass_ratio(i, j, k, grid, added_mass))
    buoy_term = - δτᵐ⁺^2 * g * Δz⁻¹ᵏ⁺ / 2
    damp_term = - dᵐ⁺ * Δz⁻¹ᵏ⁺ * Δz⁻¹ᶠ

    # Upper sponge is local in z (Rayleigh-type), so no off-diagonal coupling.
    return (qᵈ * (pgf_term + buoy_term) + damp_term) * (k > 1)
end

#####
##### Section 7 — Slow vertical-momentum tendency assembly
#####

# The full vertical-momentum equation is
#
# ∂t (ρw) + ∇·(ρw u) + ∂z p + g ρ = 0
#
# The dynamics kernel runs with `SlowDynamics` for SplitExplicit,
# which zeroes the PGF and buoyancy in `Gⁿρw`. We reinstate the
# **Uᴸ-state** PGF and buoyancy here so the slow ρw tendency has the
# form
#
#   Gˢρw = -∇·(ρw u)  -  ∂z(pᴸ - pᵣ)  -  g · (ρᴸ - ρᵣ)   (with reference)
#   Gˢρw = -∇·(ρw u)  -  ∂z pᴸ        -  g · ρᴸ           (no reference)
#
# and the per-substep linearized forces operate on the perturbations:
#
#   ∂t (ρw)′ = Gˢρw - ∂z(Cᴸ · (ρθ)′)  -  g · ρ′
#
# Total force = Gˢρw + perturbation force = full ∂t(ρw) at the
# linearization-consistent level. With a hydrostatic-balanced reference
# state, the reference subtraction makes Gˢρw vanish identically on a
# resting atmosphere (no FP-rounding noise).

# Height-coordinate (non-terrain) slow vertical-momentum tendency. The terrain method is dispatched
# separately (`::TerrainCompressibleModel`), so here the single `reference_state`, when present, is
# a 1D-column `ExnerReferenceState`; `nothing` selects the full-pressure fallback.
function assemble_slow_vertical_momentum_tendency!(substepper::AcousticSubstepper, model,
                                                  β_stage = nothing, Δτ = one(eltype(model.grid)))
    grid = model.grid
    arch = architecture(grid)
    FT   = eltype(grid)
    g    = convert(FT, model.thermodynamic_constants.gravitational_acceleration)
    Gⁿρw = model.timestepper.Gⁿ.ρw
    direction = sign(kernel_time_step(arch, grid, Δτ))

    ref = model.dynamics.reference_state

    if ref isa Nothing
        launch!(arch, grid, :xyz, _assemble_slow_vertical_momentum_tendency_no_ref!,
                substepper.slow_vertical_momentum_tendency,
                Gⁿρw,
                model.dynamics.pressure,
                model.dynamics.total_density,
                model.momentum.ρw,
                grid, model.dynamics, g, substepper.sponge, direction)
    else
        launch!(arch, grid, :xyz, _assemble_slow_vertical_momentum_tendency!,
                substepper.slow_vertical_momentum_tendency,
                Gⁿρw,
                model.dynamics.pressure,
                model.dynamics.total_density,
                ref.pressure, ref.density,
                model.momentum.ρw,
                grid, model.dynamics, g, substepper.sponge, direction)
    end

    return nothing
end

# Slow-tendency assembly with reference state. Buoyancy uses the diagnosed TOTAL density
# `ρ = ρᵈ + Σρˣ` as `ρᴸ` (no virtual-density factor): in the mixture momentum balance
# `ρ Dw/Dt = -∂z p - g ρ`, gravity acts on the total mass of all species. The prognostic mass
# variable is the dry density ρᵈ (its continuity has no sedimentation source); total ρ is
# reconstructed each update. Across the acoustic substeps the water densities are frozen, so the
# evolving density perturbation `ρ′ = ρᵈ′` is also the total-density perturbation, and the
# moisture loading enters exactly once — here, through the stage-entry total `ρᴸ`.
#
# `qᵈ` converts the mixture force `-∂z p - g ρ` onto the dry-air momentum ρw (see
# `dynamics_mass_fractionᶜᶜᶠ`); without a reference state its buoyancy part is exactly `-g ℑᶻ(ρᵈ)`.
@kernel function _assemble_slow_vertical_momentum_tendency!(Gˢρw, Gⁿρw, pᴸ, ρᴸ, pᵣ, ρᵣ, ρwᴸ,
                                                            grid, dynamics, g, sponge, direction)
    i, j, k = @index(Global, NTuple)

    qᵈ = AtmosphereModels.dynamics_mass_fractionᶜᶜᶠ(i, j, k, grid, dynamics)

    @inbounds begin
        # Reference-subtracted PGF and buoyancy: at Uᴸ = reference state
        # both terms are exactly zero by construction of the reference.
        ∂z_p′ = ∂zᶜᶜᶠ(i, j, k, grid, δϕ, pᴸ, pᵣ)
        ρ′ᶜᶜᶠ = ℑzᵃᵃᶠ(i, j, k, grid, δϕ, ρᴸ, ρᵣ)
        Gˢρwˢᵖ = sponge_slow_tendency(i, j, k, grid, sponge, ρwᴸ, direction)

        Gˢρw[i, j, k] = (Gⁿρw[i, j, k] - qᵈ * (∂z_p′ + g * ρ′ᶜᶜᶠ) + Gˢρwˢᵖ) * (k > 1)
    end
end

# Field perturbation about a reference (used for both pressure and density).
@inline δϕ(i, j, k, grid, ϕᴸ, ϕᵣ) = @inbounds ϕᴸ[i, j, k] - ϕᵣ[i, j, k]

@kernel function _assemble_slow_vertical_momentum_tendency_no_ref!(Gˢρw, Gⁿρw, pᴸ, ρᴸ, ρwᴸ,
                                                                   grid, dynamics, g, sponge, direction)
    i, j, k = @index(Global, NTuple)

    qᵈ = AtmosphereModels.dynamics_mass_fractionᶜᶜᶠ(i, j, k, grid, dynamics)

    @inbounds begin
        ∂z_pᴸ  = ∂zᶜᶜᶠ(i, j, k, grid, pᴸ)
        ρᴸᶜᶜᶠ = ℑzᵃᵃᶠ(i, j, k, grid, ρᴸ)
        Gˢρwˢᵖ = sponge_slow_tendency(i, j, k, grid, sponge, ρwᴸ, direction)
        Gˢρw[i, j, k] = (Gⁿρw[i, j, k] - qᵈ * (∂z_pᴸ + g * ρᴸᶜᶜᶠ) + Gˢρwˢᵖ) * (k > 1)
    end
end

#####
##### Section 8 — Substep kernels
#####

# Initialize perturbation prognostics at each outer stage start (Skamarock
# & Klemp 2008, above eq. 16): substep variables are deviations from the
# linearization base Uᴸ (refreshed by `prepare_acoustic_cache!` just before).
# Each stage integrates from its start state U⁰: Uⁿ under WS-RK3, whose invariant is
# ``U^{(k)} = Uⁿ + β_k Δt R(U^{(k-1)})``, and ``Uⁿ + Σⱼ αᵢⱼ (Yⱼ − Uⁿ)`` under a multirate
# infinitesimal step. The WRF/MPAS trick: init the perturbations to the rewind
# ``(U⁰ − Uᴸ)`` so the substep's starting full state ``Uᴸ + (U⁰ − Uᴸ) = U⁰``
# regardless of Uᴸ. Stage 1 rewind = 0; later stages pick up the previous-stage update. `_recover_full_state!`
# then uses per-stage Uᴸ as base, collapsing back to ``U_outer + Δevolved`` —
# preserving the invariant. Auxiliary fields (predictors, divergence/damping
# workspace) reset to zero; they carry no stage-to-stage history.
function initialize_stage_perturbations!(substepper, model, Uᴸ_outer, forcing_interval, residual = nothing)
    @apply_regionally launch_stage_perturbations!(substepper, model, Uᴸ_outer, forcing_interval, residual)

    # The only fill of the ρ′ halos in the stage: no substep kernel reads ρ′ off its own column, and the
    # k = 0, Nz+1 values that `_build_vertical_rhs!` reads only feed its discarded boundary rows. Filled
    # here, with (ρθ)′ and its stash in one launch per side, so those discarded reads stay finite.
    fill_halo_regions!((substepper.density_perturbation,
                        substepper.density_potential_temperature_perturbation,
                        substepper.previous_density_potential_temperature_perturbation))
    fill_horizontal_velocity_halos!(substepper.momentum_perturbation)

    return nothing
end

function launch_stage_perturbations!(substepper, model, Uᴸ_outer, forcing_interval, residual)
    grid = model.grid
    arch = architecture(grid)

    # Zero the auxiliary workspaces (predictor/damping scratch) and the
    # time-averaged-velocity accumulator slots in one launch. The velocity slots
    # then accumulate raw `momentum_perturbation` each substep and are normalized
    # by `finalize_time_averaged_velocity!` at stage end. The launch covers the east,
    # north and top faces of a bounded grid, whose sums the stage end reads too.
    launch!(arch, grid, face_extent(grid), _zero_stage_workspaces!,
            substepper.density_predictor,
            substepper.density_potential_temperature_predictor,
            substepper.time_averaged_velocities.u,
            substepper.time_averaged_velocities.v,
            substepper.time_averaged_velocities.w,
            grid)

    # Prognostic perturbations: rewind init (`launch_initialize_stage_perturbations!`).
    # The loop integrates the pressure, so the thermodynamic perturbation (and the copy the divergence
    # damping differences) also gains the moisture content of the start state, and the slow forcing the
    # rate of that content (Section 3b). Both are added in the same launch as the rewind, which also
    # evaluates what the end of the stage takes off again, after the slow tendencies have ramped over
    # `forcing_interval` (`remove_moisture_content!`).
    state, densities = moisture_content_arguments(substepper, model, Uᴸ_outer)
    launch_initialize_stage_perturbations!(substepper, model, Uᴸ_outer, state, densities, forcing_interval, residual)
    # ρw is dispatched: terrain models initialize the contravariant ρw̃ instead.
    initialize_vertical_momentum_perturbation!(substepper, model, Uᴸ_outer, residual)

    return nothing
end

# A function barrier: the slow tendencies in `densities` are of a different type at each stage of a
# multirate step (`moisture_forcing`), so their type is not known in the caller. Behind the barrier
# it is, and the launch is compiled for it rather than dispatched argument by argument.
function launch_initialize_stage_perturbations!(substepper, model, Uᴸ_outer, state, densities, forcing_interval, residual)
    grid = model.grid
    # The per-stage Uᴸ for ρ and ρθ is held in `model.dynamics.dry_density` and the formulation's ρθ
    # field — untouched by the substep loop, so they equal the per-stage linearization base.
    # The stashed (ρθ)′ˢ⁻ starts equal to (ρθ)′: the divergence damping measures the change of
    # (ρθ)′ over a substep, and none has run. A damping applied at the start of the first
    # substep (see `fused_divergence_damping`) then adds exactly zero.
    ρᵡ = thermodynamic_density(model.formulation)
    ρᵡ_name = thermodynamic_density_name(model.formulation)
    launch!(architecture(grid), grid, :xyz, _initialize_stage_perturbations!,
            substepper.density_perturbation,
            substepper.density_potential_temperature_perturbation,
            substepper.previous_density_potential_temperature_perturbation,
            substepper.momentum_perturbation.u,
            substepper.momentum_perturbation.v,
            substepper.scaled_thermodynamic_tendency,
            substepper.stage_end_moisture_content,
            model.timestepper.Gⁿ[ρᵡ_name],
            Uᴸ_outer.ρᵈ, Uᴸ_outer[ρᵡ_name], Uᴸ_outer.ρu, Uᴸ_outer.ρv,
            model.dynamics.dry_density, ρᵡ, model.momentum.ρu, model.momentum.ρv,
            grid, state, densities, forcing_interval, residual_fields(residual))
    return nothing
end

# The extent of a launch that visits the interior nodes of all three face fields: along a bounded
# dimension a face field has a node on either side of the domain, N + 1 in all.
face_extent(grid) = size(grid, (Face(), Face(), Face()))

# Which of the cell centers, x, y and z faces of `grid` the node (i, j, k) of a `face_extent` launch is.
@inline function interior_nodes(i, j, k, grid)
    Nx, Ny, Nz = size(grid)
    return (i <= Nx) & (j <= Ny) & (k <= Nz), (j <= Ny) & (k <= Nz), (i <= Nx) & (k <= Nz), (i <= Nx) & (j <= Ny)
end

# Zero the five stage-start workspace/accumulator fields in one launch over `face_extent(grid)`:
# the two cell-centered workspaces and the x, y and z face accumulators, each over its own nodes.
@kernel function _zero_stage_workspaces!(b, c, d, e, f, grid)
    i, j, k = @index(Global, NTuple)
    center, x_face, y_face, z_face = interior_nodes(i, j, k, grid)
    @inbounds begin
        if center
            b[i, j, k] = 0
            c[i, j, k] = 0
        end
        x_face && (d[i, j, k] = 0)
        y_face && (e[i, j, k] = 0)
        z_face && (f[i, j, k] = 0)
    end
end

# Rewind-initialize the four non-vertical perturbations (ρ′, ρθ′, ρu′, ρv′) in one launch, and add the
# moisture content W⁰ of the start state to ρθ′ and its stash and its slow rate Gᵂ to the thermodynamic
# tendency (see `moisture_content_and_tendency`). ρθ′ is the rewind plus W⁰, evaluated in that order,
# and both sums are scaled by ς, which is one except where the partition of the moisture is adjusted.
# The scaled tendency `Gˢρᵡ` is what the loop is forced with; the thermodynamic tendency `Gρᵡ` is
# left as it is.
#
# The same launch evaluates `content`, what the loop's pressure variable holds beyond the
# perturbation of the thermodynamic density and the content of the loop's own mass flux once the
# slow tendencies have ramped over `forcing_interval`: the content of the start state and the ramp
# of its rate, and, where the slow path was scaled to the loop's coefficient (a scheme that adjusts
# the partition of its moisture, Section 3b), what the scaling added to the slow path ρᵡˢ of the
# thermodynamic density. The end of the stage takes it off (`_remove_moisture_content!`).
@kernel function _initialize_stage_perturbations!(ρ′, ρθ′, ρθ′ˢ⁻, ρu′, ρv′, Gˢρᵡ, content, Gρᵡ,
                                                  ρ_outer, ρθ_outer, ρu_outer, ρv_outer,
                                                  ρ_stage, ρθ_stage, ρu_stage, ρv_stage,
                                                  grid, state, densities, forcing_interval, residual)
    i, j, k = @index(Global, NTuple)
    W⁰, Gᵂ, ς = moisture_content_and_tendency(i, j, k, grid, state, densities)
    @inbounds begin
        δρᵡ = with_residual(ρθ_outer[i, j, k] - ρθ_stage[i, j, k], residual.ρᵡ, i, j, k)
        ρ′[i, j, k]  = with_residual(ρ_outer[i, j, k] - ρ_stage[i, j, k], residual.ρ, i, j, k)
        ρθ′[i, j, k] = ς * (δρᵡ + W⁰)
        ρθ′ˢ⁻[i, j, k] = ς * (δρᵡ + W⁰)
        ρu′[i, j, k] = with_residual(ρu_outer[i, j, k] - ρu_stage[i, j, k], residual.ρu, i, j, k)
        ρv′[i, j, k] = with_residual(ρv_outer[i, j, k] - ρv_stage[i, j, k], residual.ρv, i, j, k)

        Gˢ = ς * (Gρᵡ[i, j, k] + Gᵂ)
        Gˢρᵡ[i, j, k] = Gˢ

        # The thermodynamic tendency as the scaled sum holds it, and the slow path of the
        # thermodynamic density it ramps from the start state.
        Gᵡ = Gˢ / ς - Gᵂ
        ρᵡˢ = δρᵡ + forcing_interval * Gᵡ
        content[i, j, k] = (ς - 1) * ρᵡˢ + ς * (W⁰ + forcing_interval * Gᵂ)
    end
end

@kernel function _initialize_perturbation_with_rewind!(perturbation, Uᴸ_outer, Uᴸ_stage, residual)
    i, j, k = @index(Global, NTuple)
    @inbounds perturbation[i, j, k] = with_residual(Uᴸ_outer[i, j, k] - Uᴸ_stage[i, j, k], residual, i, j, k)
end

function initialize_vertical_momentum_perturbation!(substepper, model, Uᴸ_outer, residual = nothing)
    grid = model.grid
    arch = architecture(grid)
    launch!(arch, grid, :xyz, _initialize_perturbation_with_rewind!,
            substepper.momentum_perturbation.w,
            Uᴸ_outer.ρw, model.momentum.ρw, vertical_residual(residual))
    return nothing
end

#####
##### What the rounded state lacks of the exact one
#####
##### A multirate infinitesimal step forms states of the size of Uⁿ from small increments at the end of
##### a stage, at the start of the next and at Uⁿ⁺¹. The loop integrates perturbations, so the rounding
##### errors of the first two sums (exact in floating point, `rounding_error`) are added back to the
##### small quantity formed next from the rounded state, and only the last recovery rounds, with the
##### time stepper's round-off treatment (see the Round-off section of the documentation):
#####
#####   end of stage j:      Yⱼ = fl(Yⱼ₋₁ + U′),           residual = (Yⱼ₋₁ + U′) − Yⱼ
#####   assembly of stage i: ΔYⱼ = (Yⱼ − Uⁿ) + residual
#####   start of stage i:    U⁰ = fl(Uⁿ + Zᵢ),   U′ = (U⁰ − Yᵢ₋₁) + [(Uⁿ + Zᵢ) − U⁰]
#####
##### The residual of a stage's state is kept in a field per acoustic prognostic until the next stage is
##### assembled; that of a start state is evaluated from its two terms where the loop starts. The
##### differences in parentheses are exact (the states are within a factor of two of each other).
#####

# The residuals of the start state of the current stage of `timestepper`, a `NamedTuple` with keys
# `(ρ, ρᵡ, ρu, ρv, ρw)` of arrays, which need not be stored: the residual of a sum can be evaluated
# from its two terms where it is read. And the fields that take the residual of the state this
# stage recovers. `nothing` where no residual is carried.
start_state_residual(timestepper, model) = nothing
recovered_state_residual(timestepper) = nothing

@inline with_residual(x, ::Nothing, i, j, k) = x
@inline with_residual(x, residual, i, j, k) = @inbounds x + residual[i, j, k]

@inline store_rounding_error!(::Nothing, i, j, k, a, b, s) = nothing
@inline store_rounding_error!(residual, i, j, k, a, b, s) = @inbounds residual[i, j, k] = rounding_error(a, b, s)

const no_residual = (ρ = nothing, ρᵡ = nothing, ρu = nothing, ρv = nothing, ρw = nothing)

residual_fields(::Nothing) = no_residual
residual_fields(residual) = residual
vertical_residual(::Nothing) = nothing
vertical_residual(residual) = residual.ρw

# The assembly of a stage reads the residual of the recovered state wherever it assembles, which
# over terrain includes the halos (`stage_assembly_parameters`).
fill_residual_halos!(residual, model) = nothing

# Explicit forward step for horizontal momentum perturbations (ρu)′, (ρv)′.
# Linearized at Uᴸ, the horizontal pressure gradient splits as
#
#   ∂x p_full = ∂x pᴸ + ∂x(Cᴸ (ρθ)′)
#
# the first piece frozen at the linearization point, the second the
# perturbation force. `ExnerReferenceState` depends only on z, so ∂x pᵣ ≡ 0
# and no horizontal pressure-perturbation field is needed.
#
#   (ρu)′^{τ+Δτ} = (ρu)′^τ + Δτ (Gⁿρu − qᵈ [∂x pᴸ + ∂x(Cᴸ (ρθ)′)])
#   (ρv)′^{τ+Δτ} = (ρv)′^τ + Δτ (Gⁿρv − qᵈ [∂y pᴸ + ∂y(Cᴸ (ρθ)′)])
#
# `Gⁿρu` (SlowDynamics) carries non-pressure slow terms with PGF zeroed;
# we reinstate the frozen large-step PGF here (MPAS keeps it in `tend_u_euler`).
@inline function substep_pressure_forces(i, j, k, grid, dynamics, ∇pᴸ, ρθ′, Cᴸ)
    qᵈˣ = AtmosphereModels.dynamics_mass_fractionᶠᶜᶜ(i, j, k, grid, dynamics)
    qᵈʸ = AtmosphereModels.dynamics_mass_fractionᶜᶠᶜ(i, j, k, grid, dynamics)

    @inbounds begin
        ∂x_pᴸ  = stage_x_pressure_gradient(i, j, k, grid, dynamics, ∇pᴸ)
        ∂x_p′  = ∇ˣp′(i, j, k, grid, dynamics, ρθ′, Cᴸ)
        ∂y_pᴸ  = stage_y_pressure_gradient(i, j, k, grid, dynamics, ∇pᴸ)
        ∂y_p′  = ∇ʸp′(i, j, k, grid, dynamics, ρθ′, Cᴸ)

        ∂x_p = ∂x_pᴸ + ∂x_p′
        ∂y_p = ∂y_pᴸ + ∂y_p′
        return qᵈˣ * ∂x_p, qᵈʸ * ∂y_p
    end
end

cache_substep_forces!(grid, dynamics, substepper, stage) = nothing

# The momentum update (Step A) in the form of a `FusedHorizontalMomentumUpdate` (fused_horizontal_momentum_update.jl) where it applies:
# returns whether the step was taken.
fused_horizontal_momentum_update!(launch, damping, substepper, model, Δτ, Δτᵐ) = false

@kernel function _explicit_horizontal_step!(ρu′, ρv′, grid, dynamics, Δτᵐ, ρθ′, Cᴸ, Gⁿρu, Gⁿρv, ∇pᴸ)
    i, j, k = @index(Global, NTuple)

    @inbounds begin
        Fx, Fy = substep_pressure_forces(i, j, k, grid, dynamics, ∇pᴸ, ρθ′, Cᴸ)
        ρu′[i, j, k] += Δτᵐ * (Gⁿρu[i, j, k] - Fx)
        ρv′[i, j, k] += Δτᵐ * (Gⁿρv[i, j, k] - Fy)
    end
end

# The same step preceded by the `ThermalDivergenceDamping` correction of the substep before,
#
#   (ρu)′^{τ+Δτ} = [(ρu)′^τ − γˣ ∂x D / θᴸ] + Δτ (Gⁿρu − qᵈ [∂x pᴸ + ∂x(Cᴸ (ρθ)′)]),   D = (ρθ)′ − (ρθ)′ˢ⁻,
#
# in the order the two separate kernels apply them, so the result is the same. Nothing reads
# (ρu)′, (ρv)′ between that damping and this step, and (ρθ)′, (ρθ)′ˢ⁻ and θᴸ do not change in
# between, so the damping can wait for this kernel, which already reads and writes (ρu)′, (ρv)′.
# The first substep of a stage finds D = 0 (`initialize_stage_perturbations!`); the damping of
# the last is applied by `finish_horizontal_momentum_perturbations!`. The damping is that of a
# substep Δτ, whatever interval Δτᵐ the momentum is advanced over (`momentum_substep`).
@kernel function _damped_explicit_horizontal_step!(ρu′, ρv′, grid, dynamics, Δτ, Δτᵐ, ρθ′, Cᴸ, Gⁿρu, Gⁿρv,
                                                   ρθ′ˢ⁻, θᴸ, x_damping_scale, y_damping_scale, ∇pᴸ)
    i, j, k = @index(Global, NTuple)

    @inbounds begin
        Fx, Fy = substep_pressure_forces(i, j, k, grid, dynamics, ∇pᴸ, ρθ′, Cᴸ)
        ρu′ᵈ = ρu′[i, j, k] - x_thermal_divergence_damping(i, j, k, grid, ρθ′, ρθ′ˢ⁻, θᴸ, Δτ, x_damping_scale)
        ρv′ᵈ = ρv′[i, j, k] - y_thermal_divergence_damping(i, j, k, grid, ρθ′, ρθ′ˢ⁻, θᴸ, Δτ, y_damping_scale)

        ρu′[i, j, k] = ρu′ᵈ + Δτᵐ * (Gⁿρu[i, j, k] - Fx)
        ρv′[i, j, k] = ρv′ᵈ + Δτᵐ * (Gⁿρv[i, j, k] - Fy)
    end
end

# Step A of a substep, with the damping of the substep before fused in
# (`fused_divergence_damping`). The momentum is advanced over Δτᵐ, the damping is that of a substep Δτ.
function explicit_horizontal_step!(::NoDivergenceDamping, substepper, model, Δτ, Δτᵐ=Δτ)
    grid = model.grid
    Gⁿ = model.timestepper.Gⁿ
    fused_horizontal_momentum_update!(substepper.launch_configuration, nothing, substepper, model, Δτ, Δτᵐ) && return nothing
    cache_substep_forces!(grid, model.dynamics, substepper, Val(:old))
    launch_horizontal_momentum_update!(substepper.launch_configuration, grid, _explicit_horizontal_step!,
                                       substepper.momentum_perturbation.u,
                                       substepper.momentum_perturbation.v,
                                       grid, model.dynamics, Δτᵐ,
                                       substepper.density_potential_temperature_perturbation,
                                       substepper.linearization_pressure_coefficient,
                                       Gⁿ.ρu, Gⁿ.ρv,
                                       substepper.stage_pressure_gradient)
    return nothing
end

function explicit_horizontal_step!(damping::ThermalDivergenceDamping, substepper, model, Δτ, Δτᵐ=Δτ)
    grid = model.grid
    Gⁿ = model.timestepper.Gⁿ
    x_damping_scale, y_damping_scale = horizontal_damping_scales(damping, grid, model.dynamics)
    fused_horizontal_momentum_update!(substepper.launch_configuration, damping, substepper, model, Δτ, Δτᵐ) && return nothing
    cache_substep_forces!(grid, model.dynamics, substepper, Val(:old))
    launch_horizontal_momentum_update!(substepper.launch_configuration, grid, _damped_explicit_horizontal_step!,
                                       substepper.momentum_perturbation.u,
                                       substepper.momentum_perturbation.v,
                                       grid, model.dynamics, Δτ, Δτᵐ,
                                       substepper.density_potential_temperature_perturbation,
                                       substepper.linearization_pressure_coefficient,
                                       Gⁿ.ρu, Gⁿ.ρv,
                                       substepper.previous_density_potential_temperature_perturbation,
                                       substepper.linearization_potential_temperature,
                                       x_damping_scale, y_damping_scale,
                                       substepper.stage_pressure_gradient)
    return nothing
end

# How the substeps of a stage order the horizontal momentum and the pressure it is coupled to.
#
# `ForwardBackwardSubsteps` advance the momentum over Δτ with the old pressure, then the pressure
# with the new momentum. `N` of them are `N` centered (leapfrog) substeps of a state whose momentum
# lags its pressure by Δτ/2, so the state a stage starts from and the one it returns are read
# half a substep askew, an error of first order in the acoustic Courant number of the substep.
# A stage that starts from Uⁿ and is used through its tendency alone (Wicker–Skamarock) tolerates it.
# A multirate infinitesimal step whose stages start from, and are forced with, combinations of
# earlier stages' increments does not: the pure acoustic mode, which the exact fast integration
# leaves neutral or damped, is amplified at almost every Courant number c Δt / Δx above 0.7 (by up
# to 1.4 per step for `:SSPMIS43`), unless the divergence damping removes it.
#
# `SymmetricSubsteps` remove the skew: the first substep of a stage advances the momentum over
# Δτ/2 and the stage ends with another Δτ/2 (`finish_horizontal_momentum_perturbations!`), so the
# stage is `N` substeps of momentum over Δτ/2, pressure over Δτ, momentum over Δτ/2. The momentum
# the pressure and the time-averaged velocities see inside the loop is the same in both forms.
struct ForwardBackwardSubsteps end
struct SymmetricSubsteps end

# The form the substeps of `timestepper`'s stages take.
horizontal_substep_form(timestepper) = ForwardBackwardSubsteps()

# The interval substep `n` of a stage advances the horizontal momentum over.
@inline momentum_substep(::ForwardBackwardSubsteps, Δτ, n) = Δτ
@inline momentum_substep(::SymmetricSubsteps, Δτ, n) = ifelse(n == 1, Δτ / 2, Δτ)

@inline δpᴸ(i, j, k, grid, ρθ′, Cᴸ) = @inbounds Cᴸ[i, j, k] * ρθ′[i, j, k]

@inline ∇ˣp′(i, j, k, grid, dynamics, ρθ′, Cᴸ) = δxTᶠᵃᵃ(i, j, k, grid, δpᴸ, ρθ′, Cᴸ) * Δx⁻¹ᶠᶜᶜ(i, j, k, grid)
@inline ∇ʸp′(i, j, k, grid, dynamics, ρθ′, Cᴸ) = δyTᵃᶠᵃ(i, j, k, grid, δpᴸ, ρθ′, Cᴸ) * Δy⁻¹ᶜᶠᶜ(i, j, k, grid)
@inline ∇ᶻp′(i, j, k, grid, dynamics, ρθ′, Cᴸ) = ∂zᶜᶜᶠ(i, j, k, grid, δpᴸ, ρθ′, Cᴸ)

# The perturbation pressure force that the (ρw)′ solve subtracts: `qᵈ ∂z p′` on the dry-air ρw.
# On terrain-following grids it acts on ρw̃ = ρw − slopeₓ·ρu − slopeᵧ·ρv, so it also subtracts the
# slope projection of the horizontal forces on ρu and ρv (zero on other grids).
@inline vertical_pressure_force′(i, j, k, grid, dynamics, ρθ′, Cᴸ) =
    AtmosphereModels.dynamics_mass_fractionᶜᶜᶠ(i, j, k, grid, dynamics) * ∇ᶻp′(i, j, k, grid, dynamics, ρθ′, Cᴸ) -
    terrain_horizontal_linearized_pressure_gradient_correction(i, j, k, grid, dynamics, ρθ′, Cᴸ)

@inline terrain_horizontal_linearized_pressure_gradient_correction(i, j, k, grid, dynamics, ρθ′, Cᴸ) = zero(grid)

# The same force with the slope projection interpolated from stored face gradients `P` (`.x`, `.y`:
# qᵈ ∂x p′, qᵈ ∂y p′ of this `ρθ′`, see `perturbation_pressure_gradient_storage`); `nothing` evaluates in place.
@inline vertical_pressure_force′(i, j, k, grid, dynamics, ρθ′, Cᴸ, ::Nothing) =
    vertical_pressure_force′(i, j, k, grid, dynamics, ρθ′, Cᴸ)

@inline vertical_pressure_force′(i, j, k, grid, dynamics, ρθ′, Cᴸ, P) =
    AtmosphereModels.dynamics_mass_fractionᶜᶜᶠ(i, j, k, grid, dynamics) * ∇ᶻp′(i, j, k, grid, dynamics, ρθ′, Cᴸ) -
    stored_horizontal_linearized_pressure_gradient_correction(i, j, k, grid, P)

# The force on the Cartesian ρw (`CartesianVerticalMomentum`): no slope projection
@inline vertical_pressure_force′(i, j, k, grid, dynamics, ρθ′, Cᴸ, ::NoTerrainProjection) =
    AtmosphereModels.dynamics_mass_fractionᶜᶜᶠ(i, j, k, grid, dynamics) * ∇ᶻp′(i, j, k, grid, dynamics, ρθ′, Cᴸ)


#####
##### The part of the stage-entry momentum force that the loop's linear operator does not carry
#####

# R(U) - R(Uⁿ), where R(U) = P(U) - 𝖫 U is the pressure gradient and buoyancy less the loop's linear
# operator. Differencing from the step-start state Uⁿ cancels the hydrostatic parts exactly.
struct StageEntryForceRemainder{D, S, P, R, RD, MN, Q, TC}
    direction :: D
    pressure_gradient_stencil :: S           # of the horizontal gradients; `nothing` in height coordinates
    pressure_remainder :: P                  # Cᴸ [(ρθ − ρθⁿ) − Wⁿ] − (p − pⁿ); see `compute_pressure_remainder!`
    total_density :: R                       # ρ
    dry_density :: RD                        # ρᵈ
    step_start_total_moisture_density :: MN  # (ρ - ρᵈ)ⁿ
    dry_mass_fraction :: Q                   # qᵈ = ρᵈ/ρ at the momentum faces (`dynamics.dry_mass_fraction`)
    thermodynamic_constants :: TC
end

const SEFR = StageEntryForceRemainder

Adapt.adapt_structure(to, r::SEFR) =
    StageEntryForceRemainder(r.direction, adapt(to, r.pressure_gradient_stencil),
                             adapt(to, r.pressure_remainder),
                             adapt(to, r.total_density), adapt(to, r.dry_density),
                             adapt(to, r.step_start_total_moisture_density),
                             adapt(to, r.dry_mass_fraction),
                             r.thermodynamic_constants)

# Fields holding the outer-step-start state that a `StageEntryForceRemainder` is measured from, and
# the pressure remainder of the current stage-entry state relative to it. The step-start
# thermodynamic and dry densities are the time stepper's own copies of the step-start state.
#
# The pressure remainder is evaluated and read while a stage is assembled, between two acoustic
# loops, so it shares the storage of `substepper`'s scaled thermodynamic tendency, which each loop
# rebuilds when it starts and nothing reads once the loop has ended.
step_start_force_state(grid, substepper) = (pressure = CenterField(grid),
                                            total_moisture_density = CenterField(grid),
                                            condensate_mass_fraction = CenterField(grid),
                                            pressure_remainder = substepper.scaled_thermodynamic_tendency)

function store_step_start_force_state!(step_start, model)
    grid = model.grid
    parent(step_start.pressure) .= parent(model.dynamics.pressure)
    parent(step_start.total_moisture_density) .= parent(model.dynamics.total_density) .- parent(model.dynamics.dry_density)
    fill!(parent(step_start.pressure_remainder), 0)
    launch!(architecture(grid), grid, :xyz, _store_condensate_mass_fraction!,
            step_start.condensate_mass_fraction, grid, model.microphysics, model.dynamics.total_density,
            specific_prognostic_moisture(model), model.microphysical_fields)
    return nothing
end

@kernel function _store_condensate_mass_fraction!(qᶜ, grid, microphysics, ρ, qᵛᵉ, microphysical_fields)
    i, j, k = @index(Global, NTuple)
    q = @inbounds grid_moisture_fractions(i, j, k, grid, microphysics, ρ[i, j, k], qᵛᵉ[i, j, k], microphysical_fields)
    @inbounds qᶜ[i, j, k] = abs(q.liquid) + abs(q.ice)
end

# Stores the pressure remainder Cᴸ [(ρθ − ρθⁿ) − Wⁿ] − (p − pⁿ) of the stage-entry state, whose
# gradient is the pressure-gradient remainder relative to the step start. Cᴸ [(ρθ − ρθⁿ) − Wⁿ] is
# the change of the loop's own linear pressure Cᴸ ϖ, which carries the moisture content W:
# Wⁿ is (1 − ς) (ρθ − ρθⁿ) + ς W, with W = W(Uⁿ) − W(Yᵢ₋₁) the moisture content of the step-start
# state relative to the stage-entry state, and ς = 1 where microphysics does not adjust the moisture
# partition. The substepper's cached pressure coefficient must be the one frozen at the outer-step start.
function compute_pressure_remainder!(step_start, substepper, model, Uⁿ)
    grid = model.grid
    state = moisture_content_state(substepper, model)
    moisture_name = moisture_prognostic_name(model.microphysics)
    condensate_names = condensate_field_names(model.microphysics)
    ρᵡ_name = thermodynamic_density_name(model.formulation)
    launch!(architecture(grid), grid, :xyz, _compute_pressure_remainder!,
            step_start.pressure_remainder, grid, state, substepper.linearization_pressure_coefficient,
            model.dynamics.pressure, step_start.pressure, step_start.condensate_mass_fraction,
            Uⁿ[ρᵡ_name], thermodynamic_density(model.formulation),
            Uⁿ.ρᵈ, Uⁿ[moisture_name], values(Uⁿ[condensate_names]),
            model.moisture_density, values(model.microphysical_fields[condensate_names]))
    fill_halo_regions!(step_start.pressure_remainder)
    # With `AdjointPressureFlux` the horizontal force of the remainder must agree with its vertical force
    # at the ground, where the vertical momentum is diagnosed from the horizontal momentum.
    impose_ground_constraint_on_force_remainder!(model.dynamics, step_start, substepper, model)
    return nothing
end

compute_pressure_remainder!(::Nothing, substepper, model, Uⁿ) = nothing
impose_ground_constraint_on_force_remainder!(dynamics, step_start, substepper, model) = nothing

@kernel function _compute_pressure_remainder!(R, grid, state, Cᴸ, p, pⁿ, qᶜⁿ, ρᵡⁿ, ρᵡ, ρᵈⁿ, ρqᵐⁿ, ρqᶜⁿ, ρqᵐ, ρqᶜ)
    i, j, k = @index(Global, NTuple)
    sensitivities = stage_entry_sensitivities(i, j, k, grid, state, ρqᶜ)
    ς = last(sensitivities)
    W = relative_moisture_content(i, j, k, grid, state, sensitivities, ρᵈⁿ, ρqᵐⁿ, ρqᶜⁿ, ρqᵐ, ρqᶜ)
    δp = pressure_change(i, j, k, grid, state, p, pⁿ, qᶜⁿ, ρᵡⁿ, ρᵡ, ρᵈⁿ, ρqᵐⁿ, ρqᵐ)
    @inbounds begin
        δρᵡ = ρᵡ[i, j, k] - ρᵡⁿ[i, j, k]
        Wⁿ = (1 - ς) * δρᵡ + ς * W
        R[i, j, k] = Cᴸ[i, j, k] * (δρᵡ - Wⁿ) - δp
    end
end

# p(Yᵢ₋₁) − p(Uⁿ), the change of the diagnosed pressure since the step start.
#
# The remainder is what is left of this change after the loop's linear pressure is taken off: a
# term of second order in the change of the state, below 10⁻² Pa in most cells. Each diagnosed
# pressure is rounded to its own unit in the last place, 0.008 Pa near 10⁵ Pa in `Float32`, so the
# difference of two of them is mostly that rounding, which a stage then applies with the weight
# βᵢⱼ / dᵢ of its tableau (up to 3.3 for `:SSPMIS43`): the largest source of round-off noise in the
# momentum of a multirate infinitesimal step. Where the equation of state has a closed form, the
# change is evaluated from the changes of the densities instead, in a form that is small when they
# are and loses nothing to the size of the pressure (`clear_air_pressure_change`). Elsewhere it is
# the difference of the diagnosed pressures.
@inline function pressure_change(i, j, k, grid, s, p, pⁿ, qᶜⁿ, ρᵡⁿ, ρᵡ, ρᵈⁿ, ρqᵐⁿ, ρqᵐ)
    @inbounds begin
        ρ = s.ρ[i, j, k]
        qᵛᵉ = s.qᵛᵉ[i, j, k]
        δp = p[i, j, k] - pⁿ[i, j, k]
        clearⁿ = qᶜⁿ[i, j, k] == 0
    end

    q = grid_moisture_fractions(i, j, k, grid, s.microphysics, ρ, qᵛᵉ, s.microphysical_fields)
    clear = clearⁿ & (q.liquid == 0) & (q.ice == 0)
    δpᶜ = clear_air_pressure_change(i, j, k, grid, s.formulation, s, pⁿ, ρᵡⁿ, ρᵡ, ρᵈⁿ, ρqᵐⁿ, ρqᵐ)

    return ifelse(clear, δpᶜ, δp)
end

# Without a closed form, the difference of the diagnosed pressures is used everywhere.
@inline clear_air_pressure_change(i, j, k, grid, formulation, s, pⁿ, ρᵡⁿ, ρᵡ, ρᵈⁿ, ρqᵐⁿ, ρqᵐ) =
    @inbounds s.dynamics.pressure[i, j, k] - pⁿ[i, j, k]

# In air without condensate the temperature inversion of `LiquidIceDensityState` is its closed form
# for every solver, and the pressure is
#
#   p = pˢᵗ (ρθ m / pˢᵗ)^γ ,    m = Rᵈ + r Rᵛ ,    γ = 1 / (1 − κ) ,
#
# with r = ρᵛ / ρᵈ the mixing ratio and κ the Exner exponent, a function of r. Between the step-start
# state (subscript ₀) and the stage-entry state, therefore,
#
#   δ ln p = γ [ln(1 + δρθ / ρθ₀) + ln(1 + Rᵛ δr / m₀)] + (γ − γ₀) ln(p₀ / pˢᵗ) / γ₀ ,
#
# and δp = p₀ (exp(δ ln p) − 1). δρθ, δρᵛ and δρᵈ are exact differences of the prognostic densities,
# δr and γ − γ₀ are formed from them without cancellation, and the logarithm and exponential are
# `log1p` and `expm1`, so δp has the relative accuracy of the
# arithmetic rather than that of p. It equals the difference of the diagnosed pressures up to the
# rounding of those.
@inline function clear_air_pressure_change(i, j, k, grid, formulation::LiquidIcePotentialTemperatureFormulation,
                                           s, pⁿ, ρᵡⁿ, ρᵡ, ρᵈⁿ, ρqᵐⁿ, ρqᵐ)
    constants = s.constants
    Rᵈ = dry_air_gas_constant(constants)
    Rᵛ = vapor_gas_constant(constants)
    pˢᵗ = standard_pressure(s.dynamics)

    @inbounds begin
        p₀ = pⁿ[i, j, k]
        ρᵡ₀ = ρᵡⁿ[i, j, k]
        ρᵈ₀ = ρᵈⁿ[i, j, k]
        ρᵛ₀ = ρqᵐⁿ[i, j, k]
        δρᵡ = ρᵡ[i, j, k] - ρᵡ₀
        δρᵈ = s.ρᵈ[i, j, k] - ρᵈ₀
        δρᵛ = ρqᵐ[i, j, k] - ρᵛ₀
        ρᵈ = s.ρᵈ[i, j, k]
    end

    # The divisors are zero only before `set!`.
    p̂₀ = ifelse(p₀ == 0, one(p₀), p₀)
    ρ̂ᵡ₀ = ifelse(ρᵡ₀ == 0, one(ρᵡ₀), ρᵡ₀)
    ρ̂ᵈ₀ = ifelse(ρᵈ₀ == 0, one(ρᵈ₀), ρᵈ₀)
    ρ̂ᵈ = ifelse(ρᵈ == 0, one(ρᵈ), ρᵈ)

    r₀ = ρᵛ₀ / ρ̂ᵈ₀
    δr = (δρᵛ * ρᵈ₀ - ρᵛ₀ * δρᵈ) / (ρ̂ᵈ * ρ̂ᵈ₀)
    r = r₀ + δr

    κ̂ = formulation.exner_exponent
    κ₀ = clear_air_exner_exponent(κ̂, r₀, constants)
    κ = clear_air_exner_exponent(κ̂, r, constants)
    γ₀ = 1 / (1 - κ₀)
    γ = 1 / (1 - κ)
    δγ = γ * γ₀ * clear_air_exner_exponent_change(κ̂, r, r₀, δr, constants)

    δlnm = log1p(Rᵛ * δr / (Rᵈ + r₀ * Rᵛ))
    δlnp = γ * (log1p(δρᵡ / ρ̂ᵡ₀) + δlnm) + δγ * log(p̂₀ / pˢᵗ) / γ₀

    return p₀ * expm1(δlnp)
end

# The Exner exponent of air with vapor mixing ratio r and no condensate (`exner_exponent`), where
# the vapor-equivalent gas constant and heat capacity are those of the mixture, and its change
# κ(r) − κ(r₀) for δr = r − r₀.
@inline clear_air_exner_exponent(::DryExponent, r, constants) =
    dry_air_gas_constant(constants) / constants.dry_air.heat_capacity

@inline clear_air_exner_exponent(::VaporEquivalentExponent, r, constants) =
    (dry_air_gas_constant(constants) + r * vapor_gas_constant(constants)) /
    (constants.dry_air.heat_capacity + r * constants.vapor.heat_capacity)

@inline clear_air_exner_exponent_change(::DryExponent, r, r₀, δr, constants) = zero(δr)

@inline function clear_air_exner_exponent_change(::VaporEquivalentExponent, r, r₀, δr, constants)
    Rᵈ = dry_air_gas_constant(constants)
    Rᵛ = vapor_gas_constant(constants)
    cᵖᵈ = constants.dry_air.heat_capacity
    cᵖᵛ = constants.vapor.heat_capacity
    return δr * (Rᵛ * cᵖᵈ - Rᵈ * cᵖᵛ) / ((cᵖᵈ + r * cᵖᵛ) * (cᵖᵈ + r₀ * cᵖᵛ))
end

function StageEntryForceRemainder(direction, substepper::AcousticSubstepper, model, step_start)
    dynamics = model.dynamics

    return StageEntryForceRemainder(direction,
                                    pressure_gradient_stencil(dynamics),
                                    step_start.pressure_remainder,
                                    dynamics.total_density,
                                    dynamics.dry_density,
                                    step_start.total_moisture_density,
                                    dynamics.dry_mass_fraction,
                                    model.thermodynamic_constants)
end

@inline linearized_pressure_remainder(i, j, k, grid, r) = @inbounds r.pressure_remainder[i, j, k]

# (ρ − ρᵈ) − (ρ − ρᵈ)ⁿ: the change of the moisture loading since the step start.
@inline function total_moisture_density_change(i, j, k, grid, r)
    @inbounds begin
        ρ = r.total_density[i, j, k]
        ρᵈ = r.dry_density[i, j, k]
        ρˣⁿ = r.step_start_total_moisture_density[i, j, k]
    end
    return (ρ - ρᵈ) - ρˣⁿ
end

# The horizontal gradients are those of the loop's own stage-entry pressure gradient: over terrain,
# the constant-height gradient of the model's `pressure_gradient_stencil` (see
# terrain_compressible_physics.jl), whose metric terms the remainder then carries. The vertical
# component is the remainder of the Cartesian vertical force in either coordinate: the terrain
# loop forms its contravariant force from the assembled Cartesian tendencies.
pressure_gradient_stencil(dynamics) = nothing

@inline remainder_x_gradient(i, j, k, grid, ::Nothing, args...) = ∂xᶠᶜᶜ(i, j, k, grid, args...)
@inline remainder_y_gradient(i, j, k, grid, ::Nothing, args...) = ∂yᶜᶠᶜ(i, j, k, grid, args...)

@inline stage_entry_force_remainder(i, j, k, grid, r::SEFR) = stage_entry_force_remainder(i, j, k, grid, r.pressure_gradient_stencil, r)
@inline stage_entry_force_remainder(i, j, k, grid, ::Nothing, r::SEFR) = force_remainder(i, j, k, grid, r)

# The remainder is a mixture force like the pressure gradient and gravity it is the remainder of,
# so it lands on the dry-air momentum with the face dry-air mass fraction qᵈ = ρᵈ/ρ, as they do
# (`dynamics_mass_fraction*`).
@inline force_remainder(i, j, k, grid, r::SEFR{Val{:x}}) =
    @inbounds r.dry_mass_fraction.x[i, j, k] * remainder_x_gradient(i, j, k, grid, r.pressure_gradient_stencil, linearized_pressure_remainder, r)
@inline force_remainder(i, j, k, grid, r::SEFR{Val{:y}}) =
    @inbounds r.dry_mass_fraction.y[i, j, k] * remainder_y_gradient(i, j, k, grid, r.pressure_gradient_stencil, linearized_pressure_remainder, r)

# The bottom and top faces carry no vertical momentum tendency (see `_build_vertical_rhs!`).
@inline function force_remainder(i, j, k, grid, r::SEFR{Val{:z}})
    g = r.thermodynamic_constants.gravitational_acceleration
    ∂z_R = ∂zᶜᶜᶠ(i, j, k, grid, linearized_pressure_remainder, r)
    δρˣ = ℑzᵃᵃᶠ(i, j, k, grid, total_moisture_density_change, r)
    qᵈ = @inbounds r.dry_mass_fraction.z[i, j, k]
    interior_face = (k > 1) & (k < size(grid, 3) + 1)
    return ifelse(interior_face, qᵈ * (∂z_R - g * δρˣ), zero(grid))
end

# The substeps run under `ReactantCore.@trace`: a plain loop on ordinary arrays, a single traced
# `while` loop under Reactant, so the compiled program holds one copy of the substep body rather
# than `Nτ`. Reverse-mode differentiation of that loop stores its state at two binomial checkpoints
# and recomputes the substeps between them, caching a minimal cut of their values (`mincut`).
# Checkpointing also lets `Nτ` be traced, as it is in Reactant's traced loop over the RK3 stages:
# without it, reverse mode caches every substep, which needs a static trip count ("must be
# statically shaped tensor").
function acoustic_substep_loop!(Nτ, model, substepper, stage, advection)
    @trace mincut=true checkpointing=Binomial(2) track_numbers=false for n in 1:Nτ
        acoustic_substep!(model, substepper, stage, advection, n)
    end
    finish_horizontal_momentum_perturbations!(model, substepper, stage)
    return nothing
end

# Apply the last substep's fused divergence damping and, for `SymmetricSubsteps`, the half substep
# of the momentum that closes the stage; exchange the halos of (ρu)′, (ρv)′ on distributed and
# multi-region grids, and enforce impenetrability, as the loop does after its explicit horizontal step.
function finish_horizontal_momentum_perturbations!(model, substepper, stage)
    close_horizontal_momentum_substeps!(horizontal_substep_form(model.timestepper), substepper, model, stage.Δτ)
    fill_substep_halos!((substepper.momentum_perturbation.u, substepper.momentum_perturbation.v), model)
    @apply_regionally enforce_wall_impenetrability!(substepper, regional_substep_view(model))
    return nothing
end

close_horizontal_momentum_substeps!(::ForwardBackwardSubsteps, substepper, model, Δτ) =
    apply_divergence_damping!(fused_divergence_damping(substepper.damping), substepper, model.grid, Δτ,
                              model.thermodynamic_constants, model.dynamics)

close_horizontal_momentum_substeps!(::SymmetricSubsteps, substepper, model, Δτ) =
    @apply_regionally explicit_horizontal_step!(fused_divergence_damping(substepper.damping), substepper,
                                                regional_substep_view(model), Δτ, Δτ / 2)

# Build per-column predictors `ρ′★`, `ρθ′★` (cell centers) AND
# the explicit RHS for the tridiagonal `(ρw)′ᵐ⁺` solve at z-faces.
#
# Off-centered Crank–Nicolson with
#     - ω = forward_weight = "new side" weight
#     - 1 - ω = "old side" weight
#     - δτˢ⁻ = (1 − ω) Δτ
#
# See derivation in the split-explicit derivation in `docs/src/compressible_dynamics.md`.
@kernel function _build_predictors!(ρ′★, ρθ′★, ρθ′ˢ⁻, ρ′, ρθ′, ρw′, ρu′, ρv′,
                                    grid, dynamics, Δτ, δτˢ⁻, Gˢρ, Gˢρᵡ, fθ, θᴸ)

    i, j, k = @index(Global, NTuple)

    @inbounds begin
        ρθ′ˢ⁻[i, j, k] = ρθ′[i, j, k] # stash old (ρθ)′ for the divergence damping

        V⁻¹ = V⁻¹ᶜᶜᶜ(i, j, k, grid)
        ∇ʰ_M  = V⁻¹ * (δxTᶜᵃᵃ(i, j, k, grid, Ax_qᶠᶜᶜ, ρu′) + δyTᵃᶜᵃ(i, j, k, grid, Ay_qᶜᶠᶜ, ρv′))
        ∇ʰ_θM = div_xy_ρUθ(i, j, k, grid, θᴸ, ρu′, ρv′)

        # With `CartesianVerticalMomentum` over terrain, the divergences at constant height: less the
        # divergence of the terrain flux of the horizontal momentum, which Step A has advanced.
        ∂z_M̃, ∂z_θM̃ = terrain_flux_divergences(i, j, k, grid, substep_ordering(dynamics), dynamics, θᴸ, ρu′, ρv′)
        ∇ʰ_M = constant_height_divergence(∇ʰ_M, ∂z_M̃)
        ∇ʰ_θM = constant_height_divergence(∇ʰ_θM, ∂z_θM̃)

        ρ′★[i, j, k] = ρ′[i, j, k] +
            Δτ * (Gˢρ[i, j, k] - ∇ʰ_M) - δτˢ⁻ * ∂zᶜᶜᶜ(i, j, k, grid, Fʷ, dynamics, ρu′, ρv′, ρw′)

        ρθ′★[i, j, k] = ρθ′[i, j, k] +
            Δτ * (fθ * Gˢρᵡ[i, j, k] - ∇ʰ_θM) - δτˢ⁻ * ∂zᶜᶜᶜ(i, j, k, grid, θFᶻ, θᴸ, dynamics, ρu′, ρv′, ρw′)
    end
end

# Face-level RHS for `(ρw)′ᵐ⁺`: split weights δτᵐ⁺ (predictor) and δτˢ⁻ (old-step) per
# derivation (15). `dˢ⁻ = (1−ω) α Δz²` is the explicit half of the implicit vertical
# damping (0 when damping off). Boundary rows: f[1] = 0 (matches b[1] = 1 ⇒ (ρw)′[1] = 0);
# top face Nz+1 lives outside the solver (impenetrability w(top) = 0).
@kernel function _build_vertical_rhs!(ρw′_rhs, ρ′★, ρθ′★, ρ′, ρθ′, ρw′,
                                      grid, dynamics, Δτ, δτᵐ⁺, δτˢ⁻, Cᴸ, g, dˢ⁻,
                                      fw, Gˢρw, sponge, P★, Pˢ⁻, added_mass)
    i, j, k = @index(Global, NTuple)
    Nz = size(grid, 3)

    @inbounds begin
        # `P★`, `Pˢ⁻`: what the terrain projection of the horizontal force is formed from. The stored
        # face gradients of (ρθ)′★ and of the old (ρθ)′ (`store_perturbation_pressure_gradients!`),
        # the projected force caches of `AdjointPressureFlux`, or `nothing` to evaluate in place.
        ∂r_p′★  = vertical_pressure_force′(i, j, k, grid, dynamics, ρθ′★, Cᴸ, P★)
        ∂r_p′ˢ⁻ = vertical_pressure_force′(i, j, k, grid, dynamics, ρθ′,  Cᴸ, Pˢ⁻)
        Gρwᵖ = δτˢ⁻ * ∂r_p′ˢ⁻ + δτᵐ⁺ * ∂r_p′★ # pressure gradient
        κ = added_mass_ratio(i, j, k, grid, added_mass)
        Gρwᵖ = with_added_mass_force(Gρwᵖ, κ, δτᵐ⁺, ∂r_p′★, ∂r_p′ˢ⁻)

        qᵈ = AtmosphereModels.dynamics_mass_fractionᶜᶜᶠ(i, j, k, grid, dynamics)
        ρ′ᶜᶜᶠ★  = ℑzᵃᵃᶠ(i, j, k, grid, ρ′★)
        ρ′ᶜᶜᶠˢ⁻ = ℑzᵃᵃᶠ(i, j, k, grid, ρ′)
        Gρwᵇ = qᵈ * g * (δτˢ⁻ * ρ′ᶜᶜᶠˢ⁻ + δτᵐ⁺ * ρ′ᶜᶜᶠ★) # buoyancy

        ∂z²_ρw′ˢ⁻ = ∂zᶜᶜᶠ(i, j, k, grid, ∂zᶜᶜᶜ, ρw′)
        Gρwᵈ = - dˢ⁻ * ∂z²_ρw′ˢ⁻ # damping

        Gρwˢ = sponge_rhs(i, j, k, grid, sponge, δτˢ⁻, ρw′)

        rhs = ρw′[i, j, k] + Δτ * fw * Gˢρw[i, j, k] - Gρwᵖ - Gρwᵇ - Gρwᵈ - Gρwˢ

        # Interior faces 2:Nz carry the acoustic RHS; boundary faces 1 and Nz+1 are pinned to 0
        # (tridiag b[1] = 1 ⇒ (ρw)′[1] = 0; impenetrability w(top) = 0). Branchless (launched over
        # 1:Nz+1, no warp divergence); the boundary stencils read unfilled k=0/Nz+1 halos but the
        # result is discarded.
        ρw′_rhs[i, j, k] = ifelse((k != 1) & (k != Nz + 1), rhs, zero(rhs))
    end
end

# θᴸ · (ρu)′ at an x-face. Used in the area-weighted horizontal
# divergence of the perturbation θ-flux.
@inline θFˣ(i, j, k, grid, θᴸ, ρu′) = @inbounds Axᶠᶜᶜ(i, j, k, grid) * ℑxᶠᵃᵃ(i, j, k, grid, θᴸ) * ρu′[i, j, k]
@inline θFʸ(i, j, k, grid, θᴸ, ρv′) = @inbounds Ayᶜᶠᶜ(i, j, k, grid) * ℑyᵃᶠᵃ(i, j, k, grid, θᴸ) * ρv′[i, j, k]

# ∇ʰ·(θᴸ (ρ𝐮)′), the horizontal divergence of the Θ flux
@inline div_xy_ρUθ(i, j, k, grid, θᴸ, ρu′, ρv′) =
    (δxTᶜᵃᵃ(i, j, k, grid, θFˣ, θᴸ, ρu′) + δyTᵃᶜᵃ(i, j, k, grid, θFʸ, θᴸ, ρv′)) * V⁻¹ᶜᶜᶜ(i, j, k, grid)

# θᴸ · (ρw)′ at a z-face. Used in the vertical part of the perturbation
# θ-flux divergence; passed to `∂zᶜᶜᶜ` so the divergence is computed at
# cell centers from the face-located product.
@inline Fʷ(i, j, k, grid, dynamics, ρu′, ρv′, ρw′) = @inbounds ρw′[i, j, k]
@inline θFᶻ(i, j, k, grid, θᴸ, dynamics, ρu′, ρv′, ρw′) = ℑbzᵃᵃᶠ(i, j, k, grid, θᴸ) * Fʷ(i, j, k, grid, dynamics, ρu′, ρv′, ρw′)
@inline ℑb_wθ(i, j, k, grid, w, θ) = @inbounds w[i, j, k] * ℑbzᵃᵃᶠ(i, j, k, grid, θ)

# Post-solve recovery: substitute the tridiag-solved `(ρw)′ᵐ⁺` back
# into the `ρ′★`, `ρθ′★` predictors to get `ρ′ᵐ⁺`, `ρθ′ᵐ⁺`
#
# NOTE: this runs *before* the divergence damping, so `avg` accumulates the pre-damping (ρu)′,(ρv)′.
# Identical for dry runs (the transport velocity is unused without scalars); for moist
# runs it omits the per-substep damping increment from the transport average.
#
# `F` is the flux through the z-faces that the solve returned: (ρw)′ itself, or with an added mass
# (`flux_recovery`) the field the system was solved in, from which the Cartesian (ρw)′ is formed here.
@kernel function _post_solve_recovery!(ρ′, ρθ′, ρw′, ρu′, ρv′, ρ′★, ρθ′★, avg, grid, dynamics, δτᵐ⁺, θᴸ, F, recovery)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        ρ′[i, j, k]  = ρ′★[i, j, k]  - δτᵐ⁺ * ∂zᶜᶜᶜ(i, j, k, grid, Fʷ, dynamics, ρu′, ρv′, F)
        ρθ′ᵐ⁺ = ρθ′★[i, j, k] - δτᵐ⁺ * ∂zᶜᶜᶜ(i, j, k, grid, θFᶻ, θᴸ, dynamics, ρu′, ρv′, F)
        ρθ′[i, j, k] = ρθ′ᵐ⁺
        avg.u[i, j, k] += ρu′[i, j, k]
        avg.v[i, j, k] += ρv′[i, j, k]
        recover_vertical_momentum!(ρw′, avg.w, i, j, k, grid, recovery, dynamics, δτᵐ⁺, θᴸ, ρu′, ρv′, ρθ′★, ρθ′ᵐ⁺, F)
    end
end

@inline function recover_vertical_momentum!(ρw′, Σρw′, i, j, k, grid, ::Nothing, dynamics, δτᵐ⁺, θᴸ, ρu′, ρv′, ρθ′★, ρθ′ᵐ⁺, F)
    @inbounds Σρw′[i, j, k] += ρw′[i, j, k]
    return nothing
end

# With an added mass: the Cartesian momentum of the face below cell k from the flux, with the
# pressure changes of the cells k − 1 and k. That of cell k − 1 is formed again, from the old (ρθ)′
# the predictor stashed: its own thread is writing it. The transport average takes the flux the
# density took, (1 − ω) (ρw)′ⁿ + ω F, which is how `_finalize_time_averaged_velocity!` reads the sum.
@inline function recover_vertical_momentum!(ρw′, Σρw′, i, j, k, grid, r::NamedTuple, dynamics, δτᵐ⁺, θᴸ, ρu′, ρv′, ρθ′★, ρθ′ᵐ⁺, F)
    Cᴸ, ρθ′ˢ⁻ = r.Cᴸ, r.ρθ′ˢ⁻
    κ = added_mass_ratio(i, j, k, grid, r.added_mass)
    @inbounds begin
        ρθ′ᵐ⁺_below = ρθ′★[i, j, k-1] - δτᵐ⁺ * ∂zᶜᶜᶜ(i, j, k-1, grid, θFᶻ, θᴸ, dynamics, ρu′, ρv′, F)
        δp′⁺ = Cᴸ[i, j, k] * (ρθ′ᵐ⁺ - ρθ′ˢ⁻[i, j, k])
        δp′⁻ = Cᴸ[i, j, k-1] * (ρθ′ᵐ⁺_below - ρθ′ˢ⁻[i, j, k-1])
        qᵈ = AtmosphereModels.dynamics_mass_fractionᶜᶜᶠ(i, j, k, grid, dynamics)
        δw = added_mass_momentum(κ, δτᵐ⁺, qᵈ, Δz⁻¹ᶜᶜᶠ(i, j, k, grid), δp′⁻, δp′⁺)
        δw = ifelse(k == 1, zero(δw), δw) # the bottom face is pinned
        Fᵏ = F[i, j, k]
        ρw′[i, j, k] = Fᵏ + δw
        Σρw′[i, j, k] = (Σρw′[i, j, k] + Fᵏ) + r.added_mass.old_weight * δw
    end
    return nothing
end

# Where the separate launches solve the column system and what the recovery then needs: in (ρw)′
# itself without an added mass, in the field of the right-hand side with one
flux_recovery(::Nothing, substepper) = substepper.momentum_perturbation.w, nothing

flux_recovery(added_mass, substepper) =
    substepper.vertical_solver_source_term,
    (; added_mass,
       Cᴸ = substepper.linearization_pressure_coefficient,
       ρθ′ˢ⁻ = substepper.previous_density_potential_temperature_perturbation)

#####
##### Section 9 — Damping
#####

# Terrain grids specialize these gradients to retain the constant-height chain rule.
@inline x_damping_gradient(i, j, k, grid, args...) = δxTᶠᵃᵃ(i, j, k, grid, args...) * Δx⁻¹ᶠᶜᶜ(i, j, k, grid)
@inline y_damping_gradient(i, j, k, grid, args...) = δyTᵃᶠᵃ(i, j, k, grid, args...) * Δy⁻¹ᶜᶠᶜ(i, j, k, grid)

# No-op default
@inline apply_divergence_damping!(::NoDivergenceDamping, args...) = nothing

# Divergence damping is applied either in its own kernel right after each substep (separate), or
# fused into the next substep's explicit horizontal step (`explicit_horizontal_step!`). Both compute
# the same correction; fusing saves a kernel launch and a halo fill per substep. One of the two
# functions below returns `NoDivergenceDamping`. Only `ThermalDivergenceDamping` can be fused: its
# correction is a single pass over fields that stay put until the next substep's predictors.
fused_divergence_damping(damping) = NoDivergenceDamping()
fused_divergence_damping(damping::ThermalDivergenceDamping) = damping

separate_divergence_damping(damping) = damping
separate_divergence_damping(::ThermalDivergenceDamping) = NoDivergenceDamping()

# The fields whose halos are exchanged after `_post_solve_recovery!` on a distributed grid, in one
# launch per side: (ρθ)′, whose horizontal and vertical neighbors the next substep reads, and what
# the damping reads next to it. Nothing else read off-column is written in a substep except (ρu)′, (ρv)′.
post_recovery_halo_fields(damping, substepper) = (substepper.density_potential_temperature_perturbation,)

# `ThermalDivergenceDamping` differentiates (ρθ)′ − (ρθ)′ˢ⁻ horizontally, and reads no halo of
# (ρθ)′ˢ⁻ before this fill.
post_recovery_halo_fields(::ThermalDivergenceDamping, substepper) =
    (substepper.density_potential_temperature_perturbation,
     substepper.previous_density_potential_temperature_perturbation)

# Implicit-vertical-damping prefactors threaded into the column tridiag and
# its RHS. Returns `(dᵐ⁺, dˢ⁻) = (ω, 1−ω) · α · Δz²` for
# `ThermalDivergenceDamping` with `damp_vertical = true`, and `(0, 0)` for
# `NoDivergenceDamping` or when the user opts out via `damp_vertical = false`
# — which makes the tridiag and predictor-RHS additions vanish, recovering
# the pure off-centered CN acoustic system. In the latter case the off-
# centering itself supplies the vertical damping (Klemp et al. 2018 eq. 32).
@inline implicit_damping_factors(::AcousticDampingStrategy, ω, grid, FT) = (zero(FT), zero(FT))

@inline function implicit_damping_factors(damping::ThermalDivergenceDamping, ω, grid, FT)
    damping.damp_vertical || return (zero(FT), zero(FT))
    α    = convert(FT, damping.coefficient)
    Δz   = damping_vertical_spacing(damping.minimum_vertical_spacing, grid, FT)
    base = α * Δz^2
    return (convert(FT, ω) * base, convert(FT, 1 - ω) * base)
end

# The minimum vertical spacing Δz of the implicit vertical damping: stored when the substepper is
# built (`materialize_damping`), or computed on every call where it is not.
# TODO: `minimum_zspacing` is not inferred in Oceananigans (the keyword method of `minimum` on a
# `KernelFunctionOperation` returns `Any`). The assertion keeps the launches that take the damping
# factors inferred.
@inline damping_vertical_spacing(::Nothing, grid, FT) = convert(FT, minimum_zspacing(grid))::FT
@inline damping_vertical_spacing(Δz, grid, FT) = convert(FT, Δz)

# Store the minimum vertical spacing of the implicit vertical damping, which otherwise reduces over
# the grid on every substep (`implicit_damping_factors`). Only a damping that folds the vertical part
# into the column solve needs it.
materialize_damping(grid, damping) = damping

function materialize_damping(grid, damping::ThermalDivergenceDamping)
    damping.damp_vertical || return damping
    Δz = static_minimum_zspacing(grid)
    return ThermalDivergenceDamping(damping.coefficient, damping.length_scale, damping.damp_vertical, Δz)
end

# The minimum vertical spacing of a grid whose vertical spacing is fixed, or `nothing` where it changes
# in time (a `MutableVerticalDiscretization`): then it is computed on every substep.
static_minimum_zspacing(grid) = convert(eltype(grid), minimum_zspacing(grid))
static_minimum_zspacing(::MutableGridOfSomeKind) = nothing

# The regions of a multi-region grid share their vertical discretization.
static_minimum_zspacing(grid::MultiRegionGrids) =
    isnothing(static_minimum_zspacing(grid[1])) ? nothing : convert(eltype(grid), minimum_zspacing(grid))

# Klemp, Skamarock & Ha (2018) acoustic divergence damping (MPAS form).
# In the linearized acoustic mode,
#
#   (ρθ)′ − (ρθ)′ˢ⁻ ≈ −Δτ · θᴸ · ∇·((ρu)′, (ρv)′, (ρw)′)
#
# so D ≡ ((ρθ)′ − (ρθ)′ˢ⁻) / θᴸ is a discrete proxy for −Δτ · ∇·(ρu)′.
# The default per-substep momentum correction is horizontal:
#
#   Δ(ρu)′ = −γ · ∂x D , Δ(ρv)′ = −γ · ∂y D
#
# with per-direction horizontal diffusivities:
#
#   γˣ = α · Δx² / Δτ,   γʸ = α · Δy² / Δτ
#
# or, when `length_scale = ℓ` is specified, fixed diffusivity
#
#   γ = α · ℓ² / Δτ
#
# in both horizontal directions.
# If `damp_vertical = true`, the vertical contribution
#
#   γ_z = α · Δz² / Δτ
#
# is folded into the column tridiag instead of applied as a post-substep
# correction.
# `α` is the dimensionless Klemp 2018 coefficient (`config_smdiv` in MPAS,
# default 0.1). Linear stability of the explicit forward-Euler horizontal
# step gives `A(k) = 1 − 4α · Σᵢ sin²(kᵢ Δxᵢ/2)`; worst case (2-D Nyquist)
# is `8α ≤ 2 → α ≤ 0.25`; we default to 0.1 for margin. The optional
# vertical component is not applied by default; the default vertical acoustic
# damping comes from off-centering (`forward_weight > 0.5`) in the implicit
# column solve.
function apply_divergence_damping!(damping::ThermalDivergenceDamping, substepper, grid, Δτ, thermodynamic_constants,
                                   dynamics = nothing)
    FT   = eltype(grid)
    arch = architecture(grid)
    x_damping_scale, y_damping_scale = horizontal_damping_scales(damping, grid, dynamics)

    @apply_regionally launch!(arch, grid, :xyz, _thermal_divergence_damping!,
                              substepper.momentum_perturbation.u,
                              substepper.momentum_perturbation.v,
                              substepper.density_potential_temperature_perturbation,
                              substepper.previous_density_potential_temperature_perturbation,
                              substepper.linearization_potential_temperature,
                              grid, kernel_time_step(arch, grid, Δτ), x_damping_scale, y_damping_scale)

    return nothing
end

function horizontal_damping_scales(damping::ThermalDivergenceDamping, grid)
    α = damping.coefficient
    TX, TY, _ = topology(grid)
    x_damping_scale = TX === Flat ? NoHorizontalDampingScale() : horizontal_damping_scale(damping, α)
    y_damping_scale = TY === Flat ? NoHorizontalDampingScale() : horizontal_damping_scale(damping, α)
    return x_damping_scale, y_damping_scale
end

# With `CartesianVerticalMomentum` over terrain the damped momentum feeds back on D through the
# divergence at constant height, A = D_h − D_z B, whose norm grows with the steepness
# r = |∂x z| Δx / Δz of the coordinate surfaces: the explicit damping is stable for α Δx² ‖A‖² ≲ 2,
# and ‖A‖² Δx² ≈ 4 (1 + r²). The scales are therefore limited by 1 / (1 + r²) there
# (terrain_compressible_physics.jl). With `TerrainRelativeFlux` the relative momentum does not
# see the damping increment, the loop closes through D_h alone, and the scales are not limited.
horizontal_damping_scales(damping, grid, dynamics) =
    limit_damping_scales(substep_ordering(dynamics), horizontal_damping_scales(damping, grid))

limit_damping_scales(::TerrainRelativeFlux, scales) = scales
limit_damping_scales(::CartesianVerticalMomentum, scales) = map(steepness_limited_scale, scales)

@inline dρθ′(i, j, k, grid, ρθ′, ρθ′ˢ⁻) = @inbounds ρθ′[i, j, k] - ρθ′ˢ⁻[i, j, k]

struct NoHorizontalDampingScale end

struct SteepnessLimitedDampingScale{S}
    scale :: S
end

steepness_limited_scale(scale::NoHorizontalDampingScale) = scale
steepness_limited_scale(scale) = SteepnessLimitedDampingScale(scale)

# Stores only the dimensionless Klemp coefficient α. Δτ is excluded from the
# struct so that a TracedRNumber substep size never ends up as a struct field
# (embedding traced values in structs causes invalid LLVM IR in Reactant kernels).
# Δτ is passed as a direct scalar argument to the kernel instead.
struct LocalHorizontalDampingScale{FT}
    α :: FT
end

# Stores α · ℓ² (without the 1/Δτ factor) for the same reason.
struct FixedHorizontalDampingScale{FT}
    coefficient :: FT
end

@inline horizontal_damping_scale(damping::ThermalDivergenceDamping{FT, Nothing}, α) where FT =
    LocalHorizontalDampingScale(α)

@inline function horizontal_damping_scale(damping::ThermalDivergenceDamping, α)
    ℓ = convert(typeof(α), damping.length_scale)
    return FixedHorizontalDampingScale(α * ℓ^2)
end

@inline κˣ(i, j, k, grid, ::NoHorizontalDampingScale, Δτ) = zero(grid)
@inline κʸ(i, j, k, grid, ::NoHorizontalDampingScale, Δτ) = zero(grid)

@inline κˣ(i, j, k, grid, scale::FixedHorizontalDampingScale, Δτ) = scale.coefficient / Δτ
@inline κʸ(i, j, k, grid, scale::FixedHorizontalDampingScale, Δτ) = scale.coefficient / Δτ

# Isotropic, mesh-varying horizontal damping (MPAS-style): a single scalar diffusivity
# κ = α/Δτ · ℓ² applied identically in x and y, with ℓ the *smallest* local horizontal
# spacing.  Using min(Δx, Δy) (rather than Δx, Δy separately, or the geometric mean
# √(ΔxΔy), or cbrt(V) which is dragged down by the thin Δz) keeps the explicit-diffusion
# number κΔτ/Δ² ≤ α in both directions everywhere — including the converging meridians at
# high latitude, where √(ΔxΔy) would push it past the α ≤ 0.25 stability bound.
# Smallest local horizontal spacing, excluding Flat dimensions. A Flat direction has degenerate
# unit spacing (Δ = 1), which must not enter the min — otherwise it collapses the diffusivity in the
# non-Flat direction(s). Treating Flat dims as +∞ makes `min` select the physical spacing.
@inline function _min_horizontal_spacing(i, j, k, grid)
    FT = eltype(grid)
    TX, TY, _ = topology(grid)
    Δx = TX === Flat ? FT(Inf) : Δxᶠᶜᶜ(i, j, k, grid)
    Δy = TY === Flat ? FT(Inf) : Δyᶜᶠᶜ(i, j, k, grid)
    return min(Δx, Δy)
end

@inline _κ_local(i, j, k, grid, scale::LocalHorizontalDampingScale, Δτ) =
    scale.α * _min_horizontal_spacing(i, j, k, grid)^2 / Δτ
@inline κˣ(i, j, k, grid, scale::LocalHorizontalDampingScale, Δτ) = _κ_local(i, j, k, grid, scale, Δτ)
@inline κʸ(i, j, k, grid, scale::LocalHorizontalDampingScale, Δτ) = _κ_local(i, j, k, grid, scale, Δτ)


# Horizontal divergence damping in the form of Klemp, Skamarock & Ha (2018)
# eq. (36): per-substep momentum correction is the gradient of the (ρθ)′
# tendency, divided by θᴸ at the face,
#   Δ(ρu)′ = −γˣ · ∂x[(ρθ)′ − (ρθ)′ˢ⁻] / ℑxᶠᵃᵃ(θᴸ)
#   Δ(ρv)′ = −γʸ · ∂y[(ρθ)′ − (ρθ)′ˢ⁻] / ℑyᵃᶠᵃ(θᴸ)
# with local default diffusivities γˣ = α Δx² / Δτ and γʸ = α Δy² / Δτ.
# If the user passes a fixed `length_scale`, both directions use the fixed
# diffusivity γ = α length_scale² / Δτ for backwards-compatible tuning.
# The vertical component lives in the column tridiag (it's a Laplacian on
# (ρw)′ folded into the implicit acoustic solve), not here.
@kernel function _thermal_divergence_damping!(ρu′, ρv′, ρθ′, ρθ′ˢ⁻, θᴸ, grid, Δτ,
                                              x_damping_scale, y_damping_scale)
    i, j, k = @index(Global, NTuple)

    @inbounds begin
        ρu′[i, j, k] -= x_thermal_divergence_damping(i, j, k, grid, ρθ′, ρθ′ˢ⁻, θᴸ, Δτ, x_damping_scale)
        ρv′[i, j, k] -= y_thermal_divergence_damping(i, j, k, grid, ρθ′, ρθ′ˢ⁻, θᴸ, Δτ, y_damping_scale)
    end
end

# The corrections γˣ ∂x D / θᴸ and γʸ ∂y D / θᴸ that the damping subtracts from (ρu)′ and (ρv)′.
@inline function x_thermal_divergence_damping(i, j, k, grid, ρθ′, ρθ′ˢ⁻, θᴸ, Δτ, x_damping_scale)
    ∂x_div = x_damping_gradient(i, j, k, grid, dρθ′, ρθ′, ρθ′ˢ⁻)
    θᴸᶠᶜᶜ  = ℑxᶠᵃᵃ(i, j, k, grid, θᴸ)
    γˣ = κˣ(i, j, k, grid, x_damping_scale, Δτ)
    return γˣ * ∂x_div / θᴸᶠᶜᶜ
end

@inline function y_thermal_divergence_damping(i, j, k, grid, ρθ′, ρθ′ˢ⁻, θᴸ, Δτ, y_damping_scale)
    ∂y_div = y_damping_gradient(i, j, k, grid, dρθ′, ρθ′, ρθ′ˢ⁻)
    θᴸᶜᶠᶜ  = ℑyᵃᶠᵃ(i, j, k, grid, θᴸ)
    γʸ = κʸ(i, j, k, grid, y_damping_scale, Δτ)
    return γʸ * ∂y_div / θᴸᶜᶠᶜ
end

# Direct divergence damping (`DirectDivergenceDamping`): form the *horizontal* Θ-flux divergence
# δ = ∂x(θᴸ(ρu)′) + ∂y(θᴸ(ρv)′) directly from the velocity — the divergence carried by the (ρθ)′
# continuity equation (Klemp, Skamarock & Ha 2018, eq. 36) — rather than approximating it through the
# (ρθ)′ tendency as `ThermalDivergenceDamping` does. The horizontal momentum is then corrected by the
# θᴸ-scaled gradient:
#   Δ(ρu)′ = α Δx² ∂x[δ] / θᴸ,   Δ(ρv)′ = α Δy² ∂y[δ] / θᴸ,   δ = ∇ʰ·(θᴸ(ρ𝐮)′).
# Horizontal only — by design. Folding the vertical Θ-flux divergence ∂z(θᴸ(ρw)′) into δ damps the
# *resolved* vertical flux and blows up the baroclinic wave; the horizontal divergence is the correct
# quantity for the horizontal filter (cf. PR #794, which fixes the same cold-start blow-up this way).
# Two launches: materialize δ into the (now-free, post-recovery) density-predictor scratch, halo-fill it,
# then take its gradient. The local diffusivity α Δx² carries no 1/Δτ — δ is the divergence itself, not
# the Δτ-scaled (ρθ)′ tendency — which also removes the thermal form's cold-start ∝ α/Δτ spurious force.
function apply_divergence_damping!(damping::DirectDivergenceDamping, substepper, grid, Δτ, thermodynamic_constants)
    arch = architecture(grid)
    α = convert(eltype(grid), damping.coefficient)

    δ   = substepper.density_predictor   # free between recovery and the next predictor build
    θᴸ  = substepper.linearization_potential_temperature
    ρu′ = substepper.momentum_perturbation.u
    ρv′ = substepper.momentum_perturbation.v

    @apply_regionally launch!(arch, grid, :xyz, _compute_div_xy_ρUθ!, δ, grid, θᴸ, ρu′, ρv′)
    fill_substep_halos!(δ, grid)
    @apply_regionally launch!(arch, grid, :xyz, _apply_direct_divergence_damping!, ρu′, ρv′, grid, δ, θᴸ, α)

    return nothing
end

# δ = ∇ʰ·(θᴸ(ρ𝐮)′), the divergence `_build_predictors!` uses, so the damped divergence matches the Θ equation's
@kernel function _compute_div_xy_ρUθ!(δ, grid, θᴸ, ρu′, ρv′)
    i, j, k = @index(Global, NTuple)
    @inbounds δ[i, j, k] = div_xy_ρUθ(i, j, k, grid, θᴸ, ρu′, ρv′)
end

@kernel function _apply_direct_divergence_damping!(ρu′, ρv′, grid, δ, θᴸ, α)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        ρu′[i, j, k] += α * Δxᶠᶜᶜ(i, j, k, grid)^2 * x_damping_gradient(i, j, k, grid, δ) / ℑxᶠᵃᵃ(i, j, k, grid, θᴸ)
        ρv′[i, j, k] += α * Δyᶜᶠᶜ(i, j, k, grid)^2 * y_damping_gradient(i, j, k, grid, δ) / ℑyᵃᶠᵃ(i, j, k, grid, θᴸ)
    end
end

#####
##### Section 10 — Time-averaged velocity for non-acoustic scalar transport
#####
##### WRF/MPAS dynamics-transport split: non-acoustic scalars (moisture,
##### tracers, chemistry, TKE) advect against the substep-loop-averaged
##### velocity, not a snapshot. (The slow `ρθ` tendency is part of the
##### acoustic system, computed separately before the loop.) We accumulate
##### raw `momentum_perturbation` each substep, then normalize at stage end:
#####
#####   ⟨ρu⟩ = ρuᴸ + (1/Nτ) ∑ₙ (ρu)′(n) = model.momentum.ρu + accum/Nτ
#####   ⟨u⟩  ≈ ⟨ρu⟩ / ρᴸ_face
#####
##### ρ′ sees the off-centered vertical flux (1 − ω)(ρw)′(n−1) + ω(ρw)′(n), so ⟨ρw⟩ must too.
##### The vertical solve is the only writer of (ρw)′ inside the loop, so the sum of that flux over
##### n = 1…Nτ telescopes onto the raw accumulation:
#####
#####   ∑ₙ [(1 − ω)(ρw)′(n−1) + ω(ρw)′(n)] = ∑ₙ (ρw)′(n) − (1 − ω)[(ρw)′(Nτ) − (ρw)′(0)]
#####
##### The rewind (ρw)′(0) is zero in stage 1 but not in stages 2–3, so it is recomputed
##### from Uᴸ_outer.
#####
##### `model.momentum.*` and `model.dynamics.dry_density` are still the stage-entry
##### (Uᴸ_stage) values here. Dividing by ρᴸ ignores ρ's variation over the
##### loop, small for acoustic perturbations.
#####

function finalize_time_averaged_velocity!(substepper, model, Nτ, Uᴸ_outer)
    grid = model.grid
    arch = architecture(grid)
    FT   = eltype(grid)
    inv_Nτ = one(FT) / Nτ
    ωˢ⁻ = 1 - substepper.forward_weight

    # The velocities at the faces between the panels of a Yin-Yang grid, from the accumulated momentum
    compute_time_averaged_seam_face_velocities!(substepper.seam_face_velocities, substepper, model, inv_Nτ)

    # `model.dynamics.dry_density` and `model.momentum.*` are still the
    # stage-entry (Uᴸ) values here — the substep loop only touched
    # substepper-owned perturbation fields. They serve as ρᴸ and ρu/v/wᴸ.
    @apply_regionally launch_finalize_time_averaged_velocity!(substepper.time_averaged_velocities,
                                                              model.momentum, model.dynamics.dry_density,
                                                              substepper.momentum_perturbation.w,
                                                              Uᴸ_outer.ρu, Uᴸ_outer.ρv, Uᴸ_outer.ρw,
                                                              grid, model.dynamics, inv_Nτ, ωˢ⁻)

    fill_horizontal_velocity_halos!(substepper.time_averaged_velocities)
    set_seam_face_velocities!(substepper.time_averaged_velocities, substepper.seam_face_velocities, grid)

    return nothing
end

# The east and north faces of a Yin-Yang panel are halo nodes, where the halo fill above interpolates ⟨u⟩ and
# ⟨v⟩ from the other panel. Every substep moved the density through those faces with the halo-filled momentum
# perturbation, though, and the halo fill is linear: the mass the loop moved is the stage-entry momentum plus
# the halo fill of the accumulated perturbation, and the velocities at those faces are that mean momentum
# divided by the stage-entry density, as at the interior faces (see `compute_seam_face_velocities!` in
# `AtmosphereModels`). They are computed while the accumulation is still in `time_averaged_velocities`, and
# kept in `seam_face_velocities` across the halo fill of the velocities.
compute_time_averaged_seam_face_velocities!(::Nothing, substepper, model, inv_Nτ) = nothing

function compute_time_averaged_seam_face_velocities!(seam_face_velocities, substepper, model, inv_Nτ)
    Σρu′, Σρv′, _ = substepper.time_averaged_velocities
    fill_halo_regions!((Σρu′, Σρv′))

    @apply_regionally launch_time_averaged_seam_face_velocities!(seam_face_velocities.u, seam_face_velocities.v, Σρu′, Σρv′,
                                                   model.momentum.ρu, model.momentum.ρv,
                                                   model.dynamics.dry_density, model.grid, inv_Nτ)

    return nothing
end

function launch_time_averaged_seam_face_velocities!(uˢ, vˢ, Σρu′, Σρv′, ρu, ρv, ρᴸ, grid, inv_Nτ)
    arch = architecture(grid)
    Nx, Ny, Nz = size(grid)
    launch!(arch, grid, KernelParameters(1:1, 1:Ny, 1:Nz), _compute_x_seam_face_velocity!, uˢ, Σρu′, ρu, ρᴸ, grid, Nx + 1, inv_Nτ)
    launch!(arch, grid, KernelParameters(1:Nx, 1:1, 1:Nz), _compute_y_seam_face_velocity!, vˢ, Σρv′, ρv, ρᴸ, grid, Ny + 1, inv_Nτ)
    return nothing
end

@kernel function _compute_x_seam_face_velocity!(uˢ, Σρu′, ρu, ρᴸ, grid, i, inv_Nτ)
    _, j, k = @index(Global, NTuple)
    @inbounds uˢ[1, j, k] = (ρu[i, j, k] + Σρu′[i, j, k] * inv_Nτ) / ℑxᶠᵃᵃ(i, j, k, grid, ρᴸ)
end

@kernel function _compute_y_seam_face_velocity!(vˢ, Σρv′, ρv, ρᴸ, grid, j, inv_Nτ)
    i, _, k = @index(Global, NTuple)
    @inbounds vˢ[i, 1, k] = (ρv[i, j, k] + Σρv′[i, j, k] * inv_Nτ) / ℑyᵃᶠᵃ(i, j, k, grid, ρᴸ)
end

set_seam_face_velocities!(velocities, ::Nothing, grid) = nothing

function set_seam_face_velocities!(velocities, seam_face_velocities, grid)
    @apply_regionally launch_set_seam_face_velocities!(velocities.u, velocities.v,
                                                       seam_face_velocities.u, seam_face_velocities.v, grid)
    return nothing
end

function launch_set_seam_face_velocities!(u, v, uˢ, vˢ, grid)
    arch = architecture(grid)
    Nx, Ny, Nz = size(grid)
    launch!(arch, grid, KernelParameters(1:1, 1:Ny, 1:Nz), _set_x_seam_face_velocity!, u, uˢ, Nx + 1)
    launch!(arch, grid, KernelParameters(1:Nx, 1:1, 1:Nz), _set_y_seam_face_velocity!, v, vˢ, Ny + 1)
    return nothing
end

@kernel function _set_x_seam_face_velocity!(u, uˢ, i)
    _, j, k = @index(Global, NTuple)
    @inbounds u[i, j, k] = uˢ[1, j, k]
end

@kernel function _set_y_seam_face_velocity!(v, vˢ, j)
    i, _, k = @index(Global, NTuple)
    @inbounds v[i, j, k] = vˢ[i, 1, k]
end

# Over `face_extent(grid)`, so that the east and north faces of a bounded grid, through which an open
# boundary carries the prescribed stage-entry momentum, take its velocity like every other face. The top
# face, the impermeable lid, keeps the zero the start of the stage gave it.
function launch_finalize_time_averaged_velocity!(averages, momentum, ρᴸ, ρw′, ρu_outer, ρv_outer, ρw_outer,
                                                 grid, dynamics, inv_Nτ, ωˢ⁻)
    launch!(architecture(grid), grid, face_extent(grid), _finalize_time_averaged_velocity!,
            averages.u, averages.v, averages.w, momentum.ρu, momentum.ρv, momentum.ρw,
            ρᴸ, ρw′, ρu_outer, ρv_outer, ρw_outer, grid, dynamics, inv_Nτ, ωˢ⁻)
    return nothing
end

@kernel function _finalize_time_averaged_velocity!(u_avg, v_avg, w_avg,
                                                   ρu_stage, ρv_stage, ρw_stage,
                                                   ρᴸ, ρw′, ρu_outer, ρv_outer, ρw_outer,
                                                   grid, dynamics, inv_Nτ, ωˢ⁻)
    i, j, k = @index(Global, NTuple)
    _, x_face, y_face, z_face = interior_nodes(i, j, k, grid)
    z_face &= k <= size(grid, 3)

    @inbounds begin
        if x_face
            ρu_total = ρu_stage[i, j, k] + u_avg[i, j, k] * inv_Nτ
            ρᶠᶜᶜ = ℑxᶠᵃᵃ(i, j, k, grid, ρᴸ)
            ρ̂ᶠᶜᶜ = ifelse(ρᶠᶜᶜ == 0, one(ρᶠᶜᶜ), ρᶠᶜᶜ)
            u_avg[i, j, k] = ρu_total / ρ̂ᶠᶜᶜ
        end

        if y_face
            ρv_total = ρv_stage[i, j, k] + v_avg[i, j, k] * inv_Nτ
            ρᶜᶠᶜ = ℑyᵃᶠᵃ(i, j, k, grid, ρᴸ)
            ρ̂ᶜᶠᶜ = ifelse(ρᶜᶠᶜ == 0, one(ρᶜᶠᶜ), ρᶜᶠᶜ)
            v_avg[i, j, k] = ρv_total / ρ̂ᶜᶠᶜ
        end

        if z_face
            ρwᴸ = transport_ρw(i, j, k, grid, dynamics, ρu_stage, ρv_stage, ρw_stage)
            ρw′⁰ = loop_vertical_momentum_rewind(i, j, k, grid, dynamics, ρu_outer, ρv_outer, ρw_outer,
                                                 ρu_stage, ρv_stage, ρw_stage)
            ρw_total = ρwᴸ + (w_avg[i, j, k] - ωˢ⁻ * (ρw′[i, j, k] - ρw′⁰)) * inv_Nτ
            ρᶜᶜᶠ = ℑzᵃᵃᶠ(i, j, k, grid, ρᴸ)
            ρ̂ᶜᶜᶠ = ifelse(ρᶜᶜᶠ == 0, one(ρᶜᶜᶠ), ρᶜᶜᶠ)
            w_avg[i, j, k] = ρw_total / ρ̂ᶜᶜᶠ * (k > 1)
        end
    end
end

@inline transport_ρw(i, j, k, grid, dynamics, ρu_stage, ρv_stage, ρw_stage) =
    @inbounds ρw_stage[i, j, k]

#####
##### Section 11 — Full-state recovery at stage end
#####

# After the substep loop completes for a stage, reconstruct the full
# prognostic state ρ, ρu, ρv, ρw, ρθ from the stage-entry linearization
# state plus the accumulated perturbations:
#   ρᵐ⁺  = ρᴸ  + ρ′
#   ρθᵐ⁺ = ρθᴸ + (ρθ)′
#   ρuᵐ⁺ = ρuᴸ + (ρu)′, etc.
#
# Velocity diagnosis is deliberately not done in this kernel. Face velocities
# require neighbor-cell density interpolation; computing them while this same
# kernel writes ρ can read a GPU-scheduling-dependent mix of old and new
# neighbor values. The driver calls AtmosphereModels.compute_velocities! after
# recovery and halo fill.
#
# Each sum is rounded with the round-off treatment `rounding` (see `RoundingTreatments`);
# `key` seeds its random numbers, offset by one per prognostic with `offset_rounding_key`.
@kernel function _recover_full_state!(ρ, ρθ, m,
                                      ρ′, ρθ′, ρu′, ρv′, ρw′,
                                      ρᴸ, ρuᴸ, ρvᴸ, ρwᴸ, ρθᴸ,
                                      grid, dynamics, rounding, key, residual)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        ρᵐ⁺  = rounded_add(rounding, ρᴸ[i, j, k],  ρ′[i, j, k],  i, j, k, offset_rounding_key(key, 1))
        ρθᵐ⁺ = rounded_add(rounding, ρθᴸ[i, j, k], ρθ′[i, j, k], i, j, k, offset_rounding_key(key, 2))
        ρuᵐ⁺ = rounded_add(rounding, ρuᴸ[i, j, k], ρu′[i, j, k], i, j, k, offset_rounding_key(key, 3))
        ρvᵐ⁺ = rounded_add(rounding, ρvᴸ[i, j, k], ρv′[i, j, k], i, j, k, offset_rounding_key(key, 4))
        ρwᵐ⁺ = recovered_vertical_momentum(residual.ρw, rounding, i, j, k, grid, dynamics, ρwᴸ[i, j, k],
                                           ρu′, ρv′, ρw′, offset_rounding_key(key, 5))

        # The residuals are those of round-to-nearest sums: a stage that carries them rounds to nearest.
        store_rounding_error!(residual.ρ,  i, j, k, ρᴸ[i, j, k],  ρ′[i, j, k],  ρᵐ⁺)
        store_rounding_error!(residual.ρᵡ, i, j, k, ρθᴸ[i, j, k], ρθ′[i, j, k], ρθᵐ⁺)
        store_rounding_error!(residual.ρu, i, j, k, ρuᴸ[i, j, k], ρu′[i, j, k], ρuᵐ⁺)
        store_rounding_error!(residual.ρv, i, j, k, ρvᴸ[i, j, k], ρv′[i, j, k], ρvᵐ⁺)

        ρ[i, j, k]  = ρᵐ⁺
        ρθ[i, j, k] = ρθᵐ⁺

        m.ρu[i, j, k] = ρuᵐ⁺
        m.ρv[i, j, k] = ρvᵐ⁺
        m.ρw[i, j, k] = ρwᵐ⁺
    end
end

@inline acoustic_recovered_vertical_momentum(i, j, k, grid, dynamics, ρwᴸ_ccf, ρu′, ρv′, ρw′) =
    @inbounds ρwᴸ_ccf + ρw′[i, j, k]

# Round-to-nearest keeps the original summation order (bitwise unchanged); other treatments
# round the sum of the stage-entry value and the whole recovered increment.
@inline rounded_recovered_vertical_momentum(::RoundToNearest, i, j, k, grid, dynamics, ρwᴸ_ccf, ρu′, ρv′, ρw′, key) =
    loop_recovered_vertical_momentum(i, j, k, grid, dynamics, ρwᴸ_ccf, ρu′, ρv′, ρw′)

@inline function rounded_recovered_vertical_momentum(rounding, i, j, k, grid, dynamics, ρwᴸ_ccf, ρu′, ρv′, ρw′, key)
    δ = loop_recovered_vertical_momentum(i, j, k, grid, dynamics, 0, ρu′, ρv′, ρw′)
    return rounded_add(rounding, ρwᴸ_ccf, δ, i, j, k, key)
end

@inline recovered_vertical_momentum(::Nothing, rounding, i, j, k, grid, dynamics, ρwᴸ_ccf, ρu′, ρv′, ρw′, key) =
    rounded_recovered_vertical_momentum(rounding, i, j, k, grid, dynamics, ρwᴸ_ccf, ρu′, ρv′, ρw′, key)

# With a residual to keep, the sum is that of the stage-entry value and the whole recovered increment.
@inline function recovered_vertical_momentum(residual, rounding, i, j, k, grid, dynamics, ρwᴸ_ccf, ρu′, ρv′, ρw′, key)
    δ = loop_recovered_vertical_momentum(i, j, k, grid, dynamics, 0, ρu′, ρv′, ρw′)
    ρwᵐ⁺ = ρwᴸ_ccf + δ
    store_rounding_error!(residual, i, j, k, ρwᴸ_ccf, δ, ρwᵐ⁺)
    return ρwᵐ⁺
end

#####
##### Section 12 — Substep loop driver
#####

# Per-substep open-boundary enforcement (Breeze.jl issue #738).
# The perturbation scalars `ρ′,(ρθ)′` carry zero-gradient halos on `Bounded`
# dims, so an open lateral boundary reflects the acoustic pressure perturbation
# back inward — the boundary mass flux is then carried only by the frozen slow
# tendency `Gˢρ`, biasing mass balance under transient inflow. WRF/ERF/MPAS
# instead enforce the specified lateral boundary every substep.
# We mirror that by relaxing the outermost open-boundary cell of `ρ′`, `(ρθ)′`
# toward the prescribed wall value `v` each substep. `update_state!` applied the
# prognostic `ValueBoundaryCondition` to the base at stage entry, so
# `ρᴸ[halo] = 2v − ρᴸ[cell]` and the target perturbation is
# `v − ρᴸ[cell] = (ρᴸ[halo] − ρᴸ[cell]) / 2`, read straight from the base field.
# The loop's `(ρθ)′` is its pressure variable ϖ, which holds the moisture content
# besides the perturbation of the thermodynamic density (Section 3b), and the end
# of the stage takes that content off the boundary cell like any other. Its target
# is therefore the prescribed perturbation plus the content the cell holds after
# this substep (the content at the forcing interval the substep has reached),
# so that the relaxed cell is the prescribed thermodynamic density once the
# content comes off. The content is zero in dry air.
# Relaxation factor `α ∈ (0, 1]` (default 0.5, via
# `SplitExplicitTimeDiscretization(; open_boundary_relaxation = α)`). No-op on any
# side without an active `NormalFlowBoundaryCondition` (periodic/walls/`nothing`
# all skip it) — zero cost when no open lateral BC is present.

@inline is_active_open_bc(bc) = (bc isa BoundaryCondition{<:NormalFlow}) && !(bc.condition isa Nothing)

# Relax ρ′ and (ρθ)′ at the outermost open-boundary cell toward the prescribed
# wall value in a single kernel: target = v − cᴸ[iᴮ] = (cᴸ[iᴴ] − cᴸ[iᴮ]) / 2, plus
# the content of the loop's (ρθ)′ there (`content_arguments` are those of `substep_content`).
# `iᴮ` is the outermost interior cell index, `iᴴ` the adjacent halo cell index.
# Only the acoustic change in (ρθ)′ measures divergence here. The imposed wall
# increment is independent of Δτ and later MIS stages also carry it in their
# forcing. Subtract both from the change used by thermal divergence damping.
@inline function relax_open_boundary_cell!(i, j, k, iᴴ, jᴴ, interval, ρ′, ρθ′, ρθ′ˢ⁻, ρᴸ, ρθᴸ, α, Gˢρᵡ, content_arguments)
    content = substep_content(i, j, k, content_arguments...)
    @inbounds begin
        Δρ = α * ((ρᴸ[iᴴ, jᴴ, k] - ρᴸ[i, j, k]) / 2 - ρ′[i, j, k])
        ρ′[i, j, k] += Δρ
        increment = α * ((ρθᴸ[iᴴ, jᴴ, k] - ρθᴸ[i, j, k]) / 2 + content - ρθ′[i, j, k])
        ρθ′[i, j, k] += increment
        ρθ′ˢ⁻[i, j, k] += increment + interval * Gˢρᵡ[i, j, k]
    end
    return Δρ
end

@kernel function _relax_open_boundary_x!(iᴮ, iᴴ, interval, δρ, n, args)
    j, k = @index(Global, NTuple)
    Δρ = relax_open_boundary_cell!(iᴮ, j, k, iᴴ, j, interval, args...)
    @inbounds δρ[1, j, k] = ifelse(n == 1, zero(Δρ), δρ[1, j, k]) + Δρ
end

@kernel function _relax_open_boundary_y!(jᴮ, jᴴ, interval, west, east, Nx, δρ, n, args)
    i, k = @index(Global, NTuple)
    # Count the forcing once at a corner, even though both walls relax it.
    corner = (west & (i == 1)) | (east & (i == Nx))
    Δρ = relax_open_boundary_cell!(i, jᴮ, k, i, jᴴ, ifelse(corner, zero(interval), interval), args...)
    @inbounds δρ[i, 1, k] = ifelse(n == 1, zero(Δρ), δρ[i, 1, k]) + Δρ
end

# What the loop's pressure variable holds beyond the perturbation of the thermodynamic density with
# `remaining_interval` of the stage's forcing interval still to run: the content the end of the
# stage takes off (`_remove_moisture_content!`), less the ramp over the remaining interval. The
# rate of that ramp, (ς − 1) Gρᵡ + ς Gᵂ, is the difference of the scaled and the thermodynamic
# tendency, so the sensitivities are not evaluated again.
@inline function substep_content(i, j, k, content, Gˢρᵡ, Gρᵡ, remaining_interval, grid, Λᴴ, dynamics,
                                 Σρu′, Σρv′, Σρw′, ρw′, ρu⁰, ρv⁰, ρw⁰, ρ𝐮ᴸ, Δτ, ωˢ⁻)
    ∇_ΛM = fast_content_divergence(i, j, k, grid, Λᴴ, dynamics, Σρu′, Σρv′, Σρw′, ρw′, ρu⁰, ρv⁰, ρw⁰, ρ𝐮ᴸ, ωˢ⁻)
    return @inbounds content[i, j, k] - remaining_interval * (Gˢρᵡ[i, j, k] - Gρᵡ[i, j, k]) - Δτ * ∇_ΛM
end

# The west, east, south and north sides at which the substeps relax ρ′ and (ρθ)′ toward the open boundary
open_sides(ρu, ρv) = (is_active_open_bc(ρu.boundary_conditions.west), is_active_open_bc(ρu.boundary_conditions.east),
                      is_active_open_bc(ρv.boundary_conditions.south), is_active_open_bc(ρv.boundary_conditions.north))

# Whether any side of any region is open: a multi-region field holds the boundary conditions of each region
has_open_sides(ρu, ρv) = any(open_sides(ρu, ρv))
has_open_sides(ρu::MultiRegionField, ρv) = any(any, construct_regionally(open_sides, ρu, ρv).regional_objects)

# Relaxation changes dry mass without a corresponding face flux. Keep the four contributions
# separate so both walls can act at a corner, with no volume-sized storage or reset kernel.
function open_boundary_storage(grid, momentum)
    isnothing(momentum) && return nothing
    has_open_sides(momentum.ρu, momentum.ρv) || return nothing
    return (west  = Field{Nothing, Center, Center}(grid),
            east  = Field{Nothing, Center, Center}(grid),
            south = Field{Center, Nothing, Center}(grid),
            north = Field{Center, Nothing, Center}(grid))
end

# `n` substeps of the stage have run.
function apply_open_boundary_relaxation!(substepper, model, stage, n)
    has_open_sides(model.momentum.ρu, model.momentum.ρv) || return nothing
    fill_integrated_momentum_halos!(substepper, model)
    @apply_regionally launch_open_boundary_relaxation!(substepper, model, stage, n)
    return nothing
end

function launch_open_boundary_relaxation!(substepper, model, stage, n)
    grid = model.grid
    arch = architecture(grid)
    west, east, south, north = open_sides(model.momentum.ρu, model.momentum.ρv)
    Nx, Ny, _ = size(grid)
    α   = substepper.open_boundary_relaxation
    ρ′  = substepper.density_perturbation
    ρθ′ = substepper.density_potential_temperature_perturbation
    ρᴸ  = model.dynamics.dry_density
    ρθᴸ = thermodynamic_density(model.formulation)
    ρθ′ˢ⁻ = substepper.previous_density_potential_temperature_perturbation

    # The forcing interval this substep has reached falls short of the stage's by this much.
    (; Δτ, Gˢρᵡ, U⁰, forcing_interval) = stage
    remaining_interval = forcing_interval - n * Δτ * substepper.thermodynamic_tendency_factor
    Gρᵡ = model.timestepper.Gⁿ[thermodynamic_density_name(model.formulation)]
    content_arguments = (substepper.stage_end_moisture_content, Gˢρᵡ, Gρᵡ, remaining_interval,
                         fast_content_arguments(substepper, model, U⁰)..., Δτ, 1 - substepper.forward_weight)

    interval = Δτ * substepper.thermodynamic_tendency_factor
    args = (ρ′, ρθ′, ρθ′ˢ⁻, ρᴸ, ρθᴸ, α, Gˢρᵡ, content_arguments)
    δρ = substepper.boundary_density_increments
    west  && launch!(arch, grid, :yz, _relax_open_boundary_x!, 1, 0, interval, δρ.west, n, args)
    east  && launch!(arch, grid, :yz, _relax_open_boundary_x!, Nx, Nx + 1, interval, δρ.east, n, args)
    south && launch!(arch, grid, :xz, _relax_open_boundary_y!, 1, 0, interval, west, east, Nx, δρ.south, n, args)
    north && launch!(arch, grid, :xz, _relax_open_boundary_y!, Ny, Ny + 1, interval, west, east, Nx, δρ.north, n, args)
    return nothing
end

# Zero normal perturbations at walls and prescribed-flow faces.

@kernel function _zero_x_wall_faces!(ρu′, Nx, left, right)
    j, k = @index(Global, NTuple)
    @inbounds begin
        left && (ρu′[1, j, k] = 0)
        right && (ρu′[Nx + 1, j, k] = 0)
    end
end

@kernel function _zero_y_wall_faces!(ρv′, Ny, left, right)
    i, k = @index(Global, NTuple)
    @inbounds begin
        left && (ρv′[i, 1, k] = 0)
        right && (ρv′[i, Ny + 1, k] = 0)
    end
end

# Whether the left and right sides of a dimension are walls. On a distributed grid either side
# may be a seam with another rank, and on a multi-region grid with another region, instead.
closed_sides(::Type{TwoSided{L, R}}) where {L, R} = (L === Closed, R === Closed)
closed_sides(topology) = (false, false)

function enforce_wall_impenetrability!(substepper, model)
    grid = model.grid
    arch = architecture(grid)
    TX, TY, _ = topology(grid)
    Nx, Ny, _ = size(grid)
    ρu′ = substepper.momentum_perturbation.u
    ρv′ = substepper.momentum_perturbation.v
    west, east = closed_sides(TX)
    south, north = closed_sides(TY)
    # Auxiliary `nothing` BCs do not zero faces. Enforce zero perturbations explicitly
    # to match the topology-aware divergence and hold prescribed flow in the stage-entry state.
    (west || east) && launch!(arch, grid, :yz, _zero_x_wall_faces!, ρu′, Nx, west, east)
    (south || north) && launch!(arch, grid, :xz, _zero_y_wall_faces!, ρv′, Ny, south, north)
    return nothing
end

# Implicit half of the IMEX split for the thermodynamic perturbation over one substep,
# (I + Δτ Lⁱ) ρθ′★ⁿᵉʷ = ρθ′★, solved on the θ predictor between Step B and Step C so the pressure
# solve and recovery act on a transport-consistent predictor. Coefficients read the frozen
# stage-entry state; the base-state part rides Gˢρθ (see `add_implicit_advection_tendency!`).
implicit_advection_substep!(model, substepper, advection, Δτ) = nothing

function implicit_advection_substep!(model, substepper, advection::AdaptiveImplicitVerticalAdvection, Δτ)
    ρθ′ = substepper.density_potential_temperature_predictor
    ρ′ = substepper.density_predictor
    θᴸ = substepper.linearization_potential_temperature
    grid = model.grid
    arch = architecture(grid)

    # The withheld transport acts on the potential-temperature part of (ρθ)′ only. Its mass part
    # θᴸ ρ′ is already carried by the acoustic mass flux, and ρ′ takes no implicit transport, so
    # solving for the whole (ρθ)′ would move θᴸ ρ′ a second time and spoil θ = ρθ / ρᵈ even in a
    # uniform-θ atmosphere, by an amount that grows with the implicit Courant number.
    launch!(arch, grid, :xyz, _add_scaled_density!, ρθ′, θᴸ, ρ′, -1)
    solve!(ρθ′, substepper.implicit_advection_solver, ρθ′)
    launch!(arch, grid, :xyz, _add_scaled_density!, ρθ′, θᴸ, ρ′, +1)
    return nothing
end

@kernel function _add_scaled_density!(ρθ′, θᴸ, ρ′, sign)
    i, j, k = @index(Global, NTuple)
    @inbounds ρθ′[i, j, k] += sign * θᴸ[i, j, k] * ρ′[i, j, k]
end

# The (ρθ)′ implicit-advection system is the same on every substep of a stage — its coefficients depend only on
# the frozen stage-entry w and ρᵈ caches and on Δτ — so it is factored once per stage (`factor_implicit_advection!`)
# and each substep only substitutes. The factorization reproduces `implicit_step!` bitwise: it evaluates the
# implicit solver's own coefficients with the arguments `implicit_step!` passes.
factor_implicit_advection!(model, substepper, advection, Δτ) = nothing

function factor_implicit_advection!(model, substepper, advection::AdaptiveImplicitVerticalAdvection, Δτ)
    field = substepper.density_potential_temperature_predictor
    args = implicit_step_solver_arguments(field, nothing, nothing, nothing, model.clock, fields(model),
                                          Δτ, advection, substepper.vertical_velocity_cache, substepper.density_cache)
    compute_factorization!(substepper.implicit_advection_solver, args...)
    return nothing
end

# A factorized solver with the coefficients of the model's implicit solver (`implicit_diffusion_solver`)
factorized_implicit_solver(grid) =
    BatchedTridiagonalSolver(grid;
                             lower_diagonal = VerticallyImplicitDiffusionLowerDiagonal(),
                             diagonal       = VerticallyImplicitDiffusionDiagonal(),
                             upper_diagonal = VerticallyImplicitDiffusionUpperDiagonal(),
                             factorized = true)

# The coefficient arguments `Oceananigans.TimeSteppers.implicit_step!` passes to `solve!`: the vertically
# implicit closures (`nothing` for the substep's solve, which integrates advection alone), the advection
# scheme with its velocity and density, the boundary conditions of `field`, and the forcing (`nothing`: the
# solve has no implicit forcing).
# TODO: this mirrors `implicit_step!`; an Oceananigans helper returning these arguments would remove the duplication.
function implicit_step_solver_arguments(field, closure, closure_fields, tracer_index, clock, model_fields, Δt,
                                        advection, w, density)
    implicit_closure, implicit_closure_fields = implicit_step_closures(closure, closure_fields)
    LX, LY, LZ = location(field)
    bcs = field.boundary_conditions
    return (implicit_closure, implicit_closure_fields, tracer_index, LX(), LY(), LZ(), Δt, clock, model_fields,
            advection, w, density, bcs.top, bcs.bottom, bcs.immersed, field, nothing)
end

# The vertically implicit closures among `closure`, as `implicit_step!` selects them: `nothing` when there are none.
function implicit_step_closures(closure, closure_fields)
    implicit_closure, implicit_closure_fields = vertically_implicit_closures(closure, closure_fields)
    return implicit_closure === () ? (nothing, nothing) : (implicit_closure, implicit_closure_fields)
end

# The per-stage implicit steps (scalars; momentum and the thermodynamic variable) solve up to this
# many fields per column thread (`solve_tridiagonal_columns_in_place!`); 1 solves each field with a
# kernel of its own. The limits are the number of scratch arrays (`implicit_step_scratch`, 4) and
# the size of a GPU kernel's arguments, which each field of a batch adds to (CUDA allows 4 KiB,
# and the model's fields, passed once, take much of that): lower it if a kernel fails to compile
# with a formal-parameter-space overflow.
const column_solve_batch_size = 3

# `Oceananigans.TimeSteppers.implicit_step!` for several fields per column thread, same coefficients
# and arithmetic; a request is `(field, tracer_index, advection, velocities)`. Invariants: no field's
# coefficients may depend on another field of `requests`, and `Δt` must be in the grid's float type
# (`kernel_time_step`) since it enters every coefficient of the sweep.
function implicit_steps_in_place!(requests, implicit_solver::BatchedTridiagonalSolver, scratch,
                                  closure, closure_fields, clock, model_fields, Δt, density)
    implicit_closure, implicit_closure_fields = implicit_step_closures(closure, closure_fields)
    shared = (; closure = implicit_closure, closure_fields = implicit_closure_fields,
                Δt, clock, model_fields, density)

    needed = filter(request -> needs_implicit_step(implicit_closure, request...), requests)
    isempty(needed) && return nothing

    batch_size = min(column_solve_batch_size, length(scratch))
    one_by_one = batch_size == 1 || size(implicit_solver.grid, 3) < 2

    for batch in Iterators.partition(needed, one_by_one ? 1 : batch_size)
        fields = Tuple(Any[first(request) for request in batch])
        columns = Tuple(Any[implicit_step_column(request...) for request in batch])
        if one_by_one
            args = implicit_step_arguments(shared, first(columns), first(fields))
            ϕ = first(fields)
            solve!(ϕ, implicit_solver, ϕ, args...)
        else
            solve_tridiagonal_columns_in_place!(fields, implicit_solver, scratch, implicit_step_arguments,
                                                shared, columns)
        end
    end

    return nothing
end

implicit_steps_in_place!(requests, ::Nothing, args...) = nothing

needs_implicit_step(implicit_closure, field, tracer_index, advection, velocities) =
    !isnothing(implicit_closure) || needs_implicit_solver(advection) || needs_implicit_solver(field.boundary_conditions)

# What the coefficients of one field's implicit step take beyond the arguments common to a batch.
function implicit_step_column(field, tracer_index, advection, velocities)
    LX, LY, LZ = location(field)
    bcs = field.boundary_conditions
    w = isnothing(velocities) ? nothing : velocities.w
    return (; tracer_index, ℓx = LX(), ℓy = LY(), ℓz = LZ(), advection, w,
              top = bcs.top, bottom = bcs.bottom, immersed = bcs.immersed)
end

# The coefficient arguments `implicit_step!` passes to `solve!` (see `implicit_step_solver_arguments`),
# from the arguments common to a batch and those of one field.
@inline implicit_step_arguments(shared, column, ϕ) =
    (shared.closure, shared.closure_fields, column.tracer_index, column.ℓx, column.ℓy, column.ℓz,
     shared.Δt, shared.clock, shared.model_fields, column.advection, column.w, shared.density,
     column.top, column.bottom, column.immersed, ϕ, nothing)

# Scratch for the post-loop column sweeps: the implicit solver's own array plus the stored
# factorization of the loop's (ρw)′ solver, free once the loop has run and recomputed before the
# next one (`factor_vertical_solver!`).
function implicit_step_scratch(substepper, implicit_solver)
    solver = substepper.vertical_solver
    return (implicit_solver.t, solver.factors.β, solver.t, solver.factors.a)
end

# The implicit (ρw)′ column system depends only on θᴸ, Cᴸ, δτᵐ⁺, the vertical damping, the
# sponge and the dry-air mass fraction qᵈ, all fixed over a stage's substeps (qᵈ is cached by
# `update_state!`), so it is factored once per stage and each substep only substitutes.
function factor_vertical_solver!(substepper, grid, dynamics, thermodynamic_constants, δτᵐ⁺)
    FT = eltype(grid)
    g = convert(FT, thermodynamic_constants.gravitational_acceleration)
    ω = FT(substepper.forward_weight)
    dᵐ⁺, _ = implicit_damping_factors(substepper.damping, ω, grid, FT)
    args = (substepper.linearization_potential_temperature,
            substepper.linearization_pressure_coefficient, g, δτᵐ⁺, dᵐ⁺,
            substepper.sponge, dynamics, substepper.added_mass)
    factor_vertical_system!(substepper.column_solve, substepper.vertical_solver, args...)
    return nothing
end

factor_vertical_system!(column_solve, solver, args...) = compute_factorization!(solver, args...)

# Substep `n` of the stage, of size `stage.Δτ`. `stage` holds the loop-invariant quantities of the outer
# stage (Δτ, the Crank–Nicolson weights δτᵐ⁺ and δτˢ⁻, the slow thermodynamic tendency Gˢρᵡ, the
# state U⁰ the stage starts from, the forcing interval it ends at); everything is passed explicitly so
# Reactant can trace the calling loop with no captured state.
function acoustic_substep!(model, substepper, stage, advection, n)
    grid = model.grid
    constants = model.thermodynamic_constants
    # The interval the horizontal momentum takes in this substep (`SymmetricSubsteps` halve the
    # first), read off the time stepper before the regional view below leaves it out
    Δτᵐ = momentum_substep(horizontal_substep_form(model.timestepper), stage.Δτ, n)
    model = regional_substep_view(model)
    ρu′ = substepper.momentum_perturbation.u
    ρv′ = substepper.momentum_perturbation.v

    # Step A: explicit horizontal forward of (ρu)′, (ρv)′, after the divergence damping of the
    # substep before when that is fused into this step.
    @apply_regionally explicit_horizontal_step!(fused_divergence_damping(substepper.damping), substepper, model,
                                                stage.Δτ, Δτᵐ)

    # Distributed and multi-region exchanges only (`fill_substep_halos!`), here and below: the kernels
    # read no other halos.
    fill_substep_halos!((ρu′, ρv′), model)

    # Impenetrability on the wall-normal momentum perturbations, before the
    # predictor takes their horizontal divergence (mass conservation).
    @apply_regionally enforce_wall_impenetrability!(substepper, model)

    # (old (ρθ)′ is stashed into ρθ′ˢ⁻ inside `_build_predictors!`; its halos are filled with
    # those of the new (ρθ)′ after Step D, before the damping that reads them.)

    # Steps B, C and D, all vertical: the predictors, the implicit (ρw)′ solve and the recovery.
    advance_acoustic_columns!(substepper.column_solve, substepper, model, stage, advection)

    # Per-substep open-boundary enforcement (issue #738): relax the outermost
    # open-boundary cell of ρ′, (ρθ)′ toward the prescribed wall value, before
    # the halo fill, so the boundary cell tracks the prescribed inflow state.
    apply_open_boundary_relaxation!(substepper, model, stage, n)

    # ρ′ takes no fill: nothing in the loop reads its halos (see `initialize_stage_perturbations!`).
    fill_substep_halos!(post_recovery_halo_fields(substepper.damping, substepper), model)

    # Step E: optional Klemp 2018 post-substep damping (no-op for
    # `NoDivergenceDamping`). It writes (ρu)′, (ρv)′, including the south/west wall face, after
    # this substep's last reader of them: the next substep's explicit step adds to them and then
    # fills their halos and enforces impenetrability, and the last substep's are finished by
    # `finish_horizontal_momentum_perturbations!`.
    apply_divergence_damping!(separate_divergence_damping(substepper.damping), substepper, grid, stage.Δτ, constants)
    # (time-averaged velocity accumulation is fused into `_post_solve_recovery!`)
    return nothing
end

function advance_acoustic_columns!(column_solve, substepper, model, stage, advection)
    # Step B: the predictors ρ′★, ρθ′★, with the implicit half of the thermodynamic perturbation's
    # vertical advection applied to ρθ′★.
    @apply_regionally launch_acoustic_predictors!(substepper, model, stage, advection)
    fill_halo_regions!(substepper.density_potential_temperature_predictor)

    # Steps C and D: the implicit (ρw)′ column solve and the recovery of ρ′, (ρθ)′.
    @apply_regionally launch_acoustic_column_solve!(substepper, model, stage)
    return nothing
end

# The parts of `model` that the regional substep launches read. Passing these instead of the
# model keeps `getregion` from rebuilding the whole model per region on every substep, which
# needs several MB of stack on a `YinYangGrid`.
regional_substep_view(model) =
    (; grid = model.grid, dynamics = model.dynamics, formulation = model.formulation,
       thermodynamic_constants = model.thermodynamic_constants, momentum = model.momentum,
       timestepper = (; Gⁿ = model.timestepper.Gⁿ))

# Step B on one region: the column predictors, then the implicit half of the IMEX vertical-advection
# split for the thermodynamic perturbation, applied to the predictor before Step C so the pressure
# solve and recovery substitution see a transport-consistent ρθ′★ (issue #897).
function launch_acoustic_predictors!(substepper, model, stage, advection)
    grid = model.grid
    arch = architecture(grid)
    Gⁿ = model.timestepper.Gⁿ
    (; Δτ, δτˢ⁻, Gˢρᵡ) = stage

    # `_build_predictors!` also stashes old (ρθ)′ into ρθ′ˢ⁻.
    launch!(arch, grid, :xyz, _build_predictors!,
            substepper.density_predictor,
            substepper.density_potential_temperature_predictor,
            substepper.previous_density_potential_temperature_perturbation,
            substepper.density_perturbation,
            substepper.density_potential_temperature_perturbation,
            substepper.momentum_perturbation.w,
            substepper.momentum_perturbation.u, substepper.momentum_perturbation.v,
            grid, model.dynamics, Δτ, δτˢ⁻,
            Gⁿ.ρᵈ, Gˢρᵡ, substepper.thermodynamic_tendency_factor,
            substepper.linearization_potential_temperature)

    implicit_advection_substep!(model, substepper, advection, Δτ)

    return nothing
end

# Steps C and D on one region: the (ρw)′ tridiagonal RHS and solve, and the post-solve recovery,
# which are local to each column. The caller fills the halos.
function launch_acoustic_column_solve!(substepper, model, stage)
    grid = model.grid
    arch = architecture(grid)
    FT = eltype(grid)
    g = convert(FT, model.thermodynamic_constants.gravitational_acceleration)
    ω = FT(substepper.forward_weight)
    (; Δτ, δτᵐ⁺, δτˢ⁻) = stage

    # Implicit-vertical-damping prefactors. When the damping strategy
    # is `ThermalDivergenceDamping(damp_vertical=true)`, the
    # vertical part of the divergence damping is folded into the
    # tridiag with `dᵐ⁺ = ω·α·Δz²` on the LHS and
    # `dˢ⁻ = (1−ω)·α·Δz²` on the predictor RHS. Both reduce to
    # zero for `NoDivergenceDamping` or when the user opts out via
    # `damp_vertical=false`.
    _, dˢ⁻ = implicit_damping_factors(substepper.damping, ω, grid, FT)

    # On terrain grids: qᵈ ∂x p′, qᵈ ∂y p′ of the predictor (after its implicit advection and halo
    # fill) and of the old (ρθ)′, once per face, for the slope projection of the rhs below. The
    # stores read exactly what the rhs would read in place, at the same point of the substep.
    # With `AdjointPressureFlux`: the projected force cache of the predictor instead.
    P = prepare_terrain_force_projection!(model.dynamics, substepper, model)

    launch_column_solve!(substepper.column_solve, substepper, model, stage, g, dˢ⁻, P)

    return nothing
end

# The rhs, the substitution and the recovery as three launches
function launch_column_solve!(::SeparateColumnLaunches, substepper, model, stage, g, dˢ⁻, P)
    grid = model.grid
    arch = architecture(grid)
    (; Δτ, δτᵐ⁺, δτˢ⁻) = stage
    added_mass = substepper.added_mass
    F, recovery = flux_recovery(added_mass, substepper)

    launch!(arch, grid, KernelParameters(1:size(grid, 1), 1:size(grid, 2), 1:size(grid, 3) + 1),
            _build_vertical_rhs!,
            substepper.vertical_solver_source_term,
            substepper.density_predictor,
            substepper.density_potential_temperature_predictor,
            substepper.density_perturbation,
            substepper.density_potential_temperature_perturbation,
            substepper.momentum_perturbation.w,
            grid, model.dynamics, Δτ, δτᵐ⁺, δτˢ⁻,
            substepper.linearization_pressure_coefficient,
            g, dˢ⁻, substepper.vertical_momentum_tendency_factor,
            substepper.slow_vertical_momentum_tendency,
            substepper.sponge,
            predictor_pressure_gradient(P), old_pressure_gradient(P), added_mass)

    # Step C: implicit tridiag solve for (ρw)′ with implicit-half δτᵐ⁺
    # and (when active) implicit vertical damping prefactor `dᵐ⁺`.
    # `sponge` may add an implicit Rayleigh contribution on the
    # diagonal in a layer below the lid. The system is the same on every substep
    # of the stage, so it was factored once (`factor_vertical_solver!`).
    # With an added mass the solution is the flux through the faces, left in the source term's field
    # (the substitution reads each right-hand side before it writes that solution).
    solve!(F, substepper.vertical_solver, substepper.vertical_solver_source_term)

    # Step D: post-solve recovery of ρ′, (ρθ)′ using new (ρw)′
    launch!(arch, grid, :xyz, _post_solve_recovery!,
            substepper.density_perturbation,
            substepper.density_potential_temperature_perturbation,
            substepper.momentum_perturbation.w,
            substepper.momentum_perturbation.u,
            substepper.momentum_perturbation.v,
            substepper.density_predictor,
            substepper.density_potential_temperature_predictor,
            substepper.time_averaged_velocities,
            grid, model.dynamics, δτᵐ⁺,
            substepper.linearization_potential_temperature, F, recovery)

    return nothing
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Execute the linearized acoustic substep loop of one stage of the outer scheme, over the
interval `β_stage * Δt` and starting from the state `Uᴸ`. Number and size of substeps in this
stage depend on `substepper.substep_distribution`. `advection` is the advection scheme of the
thermodynamic density. The recovery of the full state from the stage-entry state and
the accumulated perturbations is rounded with the round-off treatment `rounding`.
"""
function acoustic_rk3_substep_loop!(model::AtmosphereModel, substepper, Δt, β_stage, Uᴸ, advection, rounding)
    grid = model.grid
    arch = architecture(grid)
    FT = eltype(grid)
    constants = model.thermodynamic_constants

    # Substep count Nτ and size Δτ for this stage, which covers β·Δt (β = dᵢ of the outer tableau;
    # 1/3, 1/2, 1 under WS-RK3). The distribution decides how to split: ProportionalSubsteps fits
    # ⌈β·N⌉ substeps to each stage's interval; ConstantSubstepSize/MonolithicFirstStage share Δτ ≈ Δt/N.
    Δt_FT = kernel_time_step(arch, grid, Δt)
    Nτ, Δτ = stage_substep_count_and_size(substepper.substep_distribution, β_stage, Δt_FT,
                                          substepper.minimum_horizontal_spacing, constants,
                                          substepper.acoustic_cfl, substepper.substeps)

    # CN time-step weights for this substep. δτᵐ⁺ = ω·Δτ is the
    # new-side weight (used by the matrix and the post-solve);
    # δτˢ⁻ = (1−ω)·Δτ is the old-side weight (used by the
    # predictor's old-flux contribution and the old part of the
    # vertical RHS). See `docs/src/compressible_dynamics.md`.
    ω = FT(substepper.forward_weight) # CN weight on the new side
    δτᵐ⁺ = ω * Δτ
    δτˢ⁻ = (1 - ω) * Δτ

    # Build the slow vertical-momentum tendency Gˢρw at z-faces:
    #   Gˢρw = Gⁿρw − ∂z(pᴸ − pᵣ) − g (ρᴸ − ρᵣ)        (with reference state)
    #   Gˢρw = Gⁿρw − ∂z pᴸ − g ρᴸ                     (no reference state)
    # which the per-substep linearized acoustic forces add to.
    @apply_regionally assemble_slow_vertical_momentum_tendency!(substepper, model, β_stage, Δτ)

    # Initialize perturbations with the SK08 rewind term so the substep
    # effectively starts from U(t) = Uᴸ (the outer-step-start state). The slow thermodynamic
    # tendency ramps over `forcing_interval` in the stage.
    forcing_interval = Nτ * Δτ * substepper.thermodynamic_tendency_factor
    initialize_stage_perturbations!(substepper, model, Uᴸ, forcing_interval, start_state_residual(model.timestepper, model))

    Gˢρᵡ = substepper.scaled_thermodynamic_tendency
    stage = (; Δτ, δτᵐ⁺, δτˢ⁻, Gˢρᵡ, U⁰ = Uᴸ, forcing_interval)
    # The column solvers are per region, and so are their factorizations
    @apply_regionally factor_implicit_advection!(model, substepper, advection, Δτ)
    @apply_regionally factor_vertical_solver!(substepper, grid, model.dynamics, constants, δτᵐ⁺)
    prepare_fused_horizontal_momentum_update!(substepper.launch_configuration, substepper, model, Δτ)
    acoustic_substep_loop!(Nτ, model, substepper, stage, advection)

    # Stage-end: convert the accumulated momentum perturbations into a
    # time-averaged velocity field. Read by `update_state!` through
    # `transport_velocities(model)` for moisture/tracer tendencies.
    # Done BEFORE `_recover_full_state!` so we read the stage-entry
    # `model.momentum.*` (substep loop hasn't touched it) and stage-entry
    # `model.dynamics.dry_density` as the Uᴸ_stage reference.
    integrate_terrain_flux!(substepper, model)
    remove_moisture_content!(substepper, model, Uᴸ, Δτ)
    finalize_time_averaged_velocity!(substepper, model, Nτ, Uᴸ)

    # Stage-end: recover the full prognostic state in-place. `model.dynamics.dry_density`,
    # `ρᵡ`, and `model.momentum.*` are still the stage-entry Uᴸ values here
    # (the substep loop only touched substepper.* perturbation fields). The
    # recovery kernel reads them as Uᴸ AND writes the full state back to the
    # same fields; per-thread read-before-write makes this aliasing safe
    # because all reads are local to the same grid point. The sums are rounded with `rounding`;
    # field numbers from 0x8000 keep their keys apart from those of the scalar updates.
    ρᵡ = thermodynamic_density(model.formulation)
    key = rounding_key(rounding, model.clock.iteration, model.clock.stage, 0x8000)
    residual = recovered_state_residual(model.timestepper)
    @apply_regionally launch!(arch, grid, :xyz, _recover_full_state!,
                              model.dynamics.dry_density, ρᵡ,
                              model.momentum,
                              substepper.density_perturbation,
                              substepper.density_potential_temperature_perturbation,
                              substepper.momentum_perturbation.u,
                              substepper.momentum_perturbation.v,
                              substepper.momentum_perturbation.w,
                              model.dynamics.dry_density,
                              model.momentum.ρu, model.momentum.ρv, model.momentum.ρw,
                              ρᵡ,
                              grid, model.dynamics, rounding, key, residual_fields(residual))
    fill_residual_halos!(residual, model)

    # Thread clock + model fields so time-dependent Open BCs on the recovered
    # prognostic state dispatch correctly in `getbc` (see #717).
    fill_halo_regions!((model.dynamics.dry_density, ρᵡ), boundary_condition_args(model)...)
    fill_horizontal_velocity_halos!(model.momentum, boundary_condition_args(model)...)
    AtmosphereModels.compute_velocities!(model; fill_momentum = false, fill_density = false) # filled just above

    return nothing
end

# C = -∇·(θᴸ (ρu)ᴸ), the part of the thermodynamic tendency that the acoustic loop integrates as fast.
# `prepare_acoustic_cache!` must have run for this stage.
function compute_linearized_thermodynamic_flux_divergence!(C, substepper::AcousticSubstepper, model)
    grid = model.grid
    # On terrain the flux through the z-faces is that of the contravariant momentum, as in the loop
    # and in the full tendency that `C` is taken off.
    ρu, ρv, ρw = AtmosphereModels.advecting_momentum(model)
    launch!(architecture(grid), grid, :xyz, _linearized_thermodynamic_flux_divergence!,
            C, grid, model.dynamics, substepper.linearization_potential_temperature,
            substepper.fixed_composition_sensitivity,
            ρu, ρv, ρw)
    return nothing
end

# The cached θᴸ field holds θᴸ + Λᴴ (Section 3b); the thermodynamic density's own flux carries θᴸ,
# so the flux of Λᴴ, which is exactly zero without condensate, is taken off.
@kernel function _linearized_thermodynamic_flux_divergence!(C, grid, dynamics, θᴸ, Λᴴ, ρu, ρv, ρw)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        V⁻¹ = V⁻¹ᶜᶜᶜ(i, j, k, grid)
        ∇ʰ_θM = V⁻¹ * (δxTᶜᵃᵃ(i, j, k, grid, θFˣ, θᴸ, ρu) + δyTᵃᶜᵃ(i, j, k, grid, θFʸ, θᴸ, ρv))
        ∇ʰ_ΛM = V⁻¹ * (δxTᶜᵃᵃ(i, j, k, grid, θFˣ, Λᴴ, ρu) + δyTᵃᶜᵃ(i, j, k, grid, θFʸ, Λᴴ, ρv))
        ∇_ΛM = ∇ʰ_ΛM + ∂zᶜᶜᶜ(i, j, k, grid, θFᶻ, Λᴴ, dynamics, ρu, ρv, ρw)
        C[i, j, k] = - ∇ʰ_θM - ∂zᶜᶜᶜ(i, j, k, grid, θFᶻ, θᴸ, dynamics, ρu, ρv, ρw) + ∇_ΛM
    end
end

Oceananigans.prognostic_state(substepper::AcousticSubstepper) =
    (time_averaged_velocities = Oceananigans.prognostic_state(substepper.time_averaged_velocities),
     time_averaged_vertical_velocity_cache = Oceananigans.prognostic_state(substepper.time_averaged_vertical_velocity_cache),
     transport_density_tendency = Oceananigans.prognostic_state(substepper.transport_density_tendency))

function Oceananigans.restore_prognostic_state!(restored::AcousticSubstepper, from)
    Oceananigans.restore_prognostic_state!(restored.time_averaged_velocities, from.time_averaged_velocities)
    Oceananigans.restore_prognostic_state!(restored.time_averaged_vertical_velocity_cache,
                                           from.time_averaged_vertical_velocity_cache)
    # The pressure projection pairs the first stage's moisture tendencies with this divergence,
    # which `cache_transport_velocity!` only refreshes after a tendency build.
    hasproperty(from, :transport_density_tendency) &&
        Oceananigans.restore_prognostic_state!(restored.transport_density_tendency, from.transport_density_tendency)
    return restored
end

Oceananigans.restore_prognostic_state!(substepper::AcousticSubstepper, ::Nothing) = substepper
