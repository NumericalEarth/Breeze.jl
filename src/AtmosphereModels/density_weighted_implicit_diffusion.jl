#####
##### Density weighting of the vertically-implicit diffusion coefficients
#####
##### The prognostic is `q = ρ c`, but the flux the explicit path forms is `ρ κ ∂z c`
##### (`Jᶜz`/`𝒯_uz` in src/TurbulenceClosures/TurbulenceClosures.jl weight the kinematic flux by
##### `ℑz(ρ)`). Backward Euler on `∂t q = ∂z(ρ κ ∂z (q/ρ))` gives row k
#####
#####   du(k)  = - Δt κₖ₊₁ (ρᶠₖ₊₁ / ρᶜₖ₊₁) Δz⁻¹ᶜₖ Δz⁻¹ᶠₖ₊₁
#####   dl(k′) = - Δt κₖ   (ρᶠₖ   / ρᶜₖ₋₁) Δz⁻¹ᶜₖ Δz⁻¹ᶠₖ,          k = k′ + 1
#####   d(k)   =   1 + Δt Δz⁻¹ᶜₖ [κₖ₊₁ ρᶠₖ₊₁ Δz⁻¹ᶠₖ₊₁ + κₖ ρᶠₖ Δz⁻¹ᶠₖ] / ρᶜₖ
#####
##### The density ratio is the *only* difference from upstream, and it multiplies the whole
##### κ-sum — so each coefficient is the upstream one times a ratio, and closure tuples (whose
##### κ-sum happens inside `_ivd_*_diagonal`, see Oceananigans' closure_tuples.jl) and
##### `closure === nothing` keep working unchanged.
#####
##### The `ρᶜ` factor belongs to the *column*, not the row: `du(k)` divides by `ρᶜₖ₊₁` while the
##### diagonal divides by `ρᶜₖ`. So the diagonal must be written out explicitly rather than as
##### `1 - du - dl`, which is only conservative when the off-diagonals carry no location-dependent
##### prefactor.
#####
##### `ρw` (z-Face) takes the same rule with the locations exchanged. Its specific variable is
##### `w = ρw / ρᶠ`, reconstructed at faces, and its stress `ρ ν ∂z w` lives at centers — the
##### opposite of a tracer — so where the z-Center rows carry `ρᶠ / ρᶜ`, the z-Face rows carry
##### `ρᶜ / ρᶠ`. Backward Euler on `∂t q = ∂z(ρ ν ∂z (q/ρ))` at face k gives
#####
#####   du(k)  = - Δt νₖ (ρᶜₖ   / ρᶠₖ₊₁) Δz⁻¹ᶜₖ Δz⁻¹ᶠₖ
#####   dl(m)  = - Δt νₘ (ρᶜₘ   / ρᶠₘ)   Δz⁻¹ᶜₘ Δz⁻¹ᶠₘ₊₁,        k = m + 1
#####   d(k)   =   1 + Δt Δz⁻¹ᶠₖ [νₖ ρᶜₖ Δz⁻¹ᶜₖ + νₖ₋₁ ρᶜₖ₋₁ Δz⁻¹ᶜₖ₋₁] / ρᶠₖ
#####
##### which is the same `ρᶜ / ρᶠ` placement upstream's z-Face *advection* coefficients already use.
##### The diagonal is written out for the same reason as at z-Centers, with `ρᶠ` in place of `ρᶜ`.
#####
##### The row also carries the implicit-advection contribution for adaptive-implicit schemes, so
##### this file is included after `implicit_vertical_advection.jl`, whose `AIVA` alias it uses.
#####

using Oceananigans.Advection:
    densityᶜᶜᶜ,
    densityᶜᶜᶠ,
    implicit_vertical_velocity,
    implicit_vertical_velocityᶜᶜᶠ,
    implicit_advection_upper_diagonal,
    implicit_advection_lower_diagonal,
    implicit_advection_diagonal

using Oceananigans.Grids: Center, Face, ZDirection, peripheral_node
using Oceananigans.Operators: Az, Azᶜᶜᶠ, volume, ℑxᶠᵃᵃ, ℑyᵃᶠᵃ
using Oceananigans.Utils: SumOfArrays
using Oceananigans.TurbulenceClosures:
    VerticallyImplicitDiffusionLowerDiagonal,
    VerticallyImplicitDiffusionDiagonal,
    VerticallyImplicitDiffusionUpperDiagonal,
    _implicit_linear_coefficient,
    _ivd_lower_diagonal,
    _ivd_upper_diagonal,
    boundary_flux_diagonal

# Breeze-owned wrapper routing a prognostic's implicit solve to the density-weighted
# coefficients below. Wrapping the scheme puts a Breeze-owned type in the `get_coefficient`
# signature, so these methods are neither type piracy nor ambiguous with Oceananigans' own.
#
# `density` weights the diffusion half of the row, leaving the density the solve is
# called with to the advection half. The two are the same field everywhere except in
# `dynamical_implicit_steps!`, which freezes the stage-entry `(w, ρᵈ)` so that the explicit and implicit
# halves of the *advective* flux partition one transport (see `cache_advecting_state!`). The
# diffusion half has no such pairing to keep: it reconstructs the specific variable as `q / ρᵈ`
# from the field it is solving for, which the acoustic loop has already advanced, so it needs the
# live `ρᵈ`. `nothing` means "use the density the solve was called with".
struct DensityWeightedImplicitOperator{A, D, B, T}
    scheme :: A
    density :: D
    bottom_damping :: B
    top_damping :: T
end

DensityWeightedImplicitOperator(scheme, density=nothing) =
    DensityWeightedImplicitOperator(scheme, density, nothing, nothing)

Adapt.adapt_structure(to, a::DensityWeightedImplicitOperator) =
    DensityWeightedImplicitOperator(adapt(to, a.scheme),
                                    adapt(to, a.density),
                                    adapt(to, a.bottom_damping),
                                    adapt(to, a.top_damping))

# `implicit_step!` sees the wrapper, not the scheme, when it decides whether to solve at all.
BoundaryConditions.needs_implicit_solver(a::DensityWeightedImplicitOperator) =
    BoundaryConditions.needs_implicit_solver(a.scheme) ||
    !isnothing(a.bottom_damping) ||
    !isnothing(a.top_damping)

# Dispatch rather than a branch: `nothing` defers to the density the solve was called with.
@inline weighting_density(::Nothing, ρ) = ρ
@inline weighting_density(ρ_diff, ρ) = ρ_diff

# The density a scalar's implicit solve is weighted with after an acoustic substep loop, which has
# advanced the continuity density since the total density `ρ` was diagnosed at stage entry. The
# mass flux through a face is the one the explicit fraction applied, so the face density is the
# stage-entry one. The mass fraction of a cell is its solved density over the cell's density at
# the end of the stage, `ρ ρᵈ⁺ / ρᵈ⁻`, the stage-entry total density compressed as the loop
# compressed the dry air: divided by the stage-entry density instead, a uniform mass fraction
# enters the solve as `ρᵈ⁺ / ρᵈ⁻` times itself and the implicit fluxes spread that pattern.
struct StageEndDensity{R, D, E}
    stage_entry_density :: R            # total density ρ, diagnosed at stage entry
    continuity_density :: D             # continuity density ρᵈ⁺ at the end of the stage
    stage_entry_continuity_density :: E # continuity density ρᵈ⁻ at stage entry
end

Adapt.adapt_structure(to, ρ::StageEndDensity) =
    StageEndDensity(adapt(to, ρ.stage_entry_density), adapt(to, ρ.continuity_density),
                    adapt(to, ρ.stage_entry_continuity_density))

@inline function Oceananigans.Advection.densityᶜᶜᶜ(i, j, k, grid, ρ::StageEndDensity)
    @inbounds begin
        ρ⁻ = ρ.stage_entry_density[i, j, k]
        ρᵈ⁺ = ρ.continuity_density[i, j, k]
        ρᵈ⁻ = ρ.stage_entry_continuity_density[i, j, k]
    end
    return ifelse(ρᵈ⁻ == 0, ρ⁻, ρ⁻ * ρᵈ⁺ / ρᵈ⁻)
end

@inline Oceananigans.Advection.densityᶜᶜᶠ(i, j, k, grid, ρ::StageEndDensity) =
    ℑzᵃᵃᶠ(i, j, k, grid, ρ.stage_entry_density)

# The implicit-advection contribution, which is present only for adaptive-implicit schemes.
@inline density_weighted_advection_upper_diagonal(i, j, k, grid, scheme, w, Δt, ℓx, ℓy, ℓz, ρ) = zero(grid)
@inline density_weighted_advection_lower_diagonal(i, j, k, grid, scheme, w, Δt, ℓx, ℓy, ℓz, ρ) = zero(grid)
@inline density_weighted_advection_diagonal(i, j, k, grid, scheme, w, Δt, ℓx, ℓy, ℓz, ρ) = zero(grid)

@inline density_weighted_advection_upper_diagonal(i, j, k, grid, scheme::AIVA, w, Δt, ℓx, ℓy, ℓz, ρ) =
    implicit_advection_upper_diagonal(i, j, k, grid, scheme, w, Δt, ℓx, ℓy, ℓz, ρ)
@inline density_weighted_advection_lower_diagonal(i, j, k, grid, scheme::AIVA, w, Δt, ℓx, ℓy, ℓz, ρ) =
    implicit_advection_lower_diagonal(i, j, k, grid, scheme, w, Δt, ℓx, ℓy, ℓz, ρ)
@inline density_weighted_advection_diagonal(i, j, k, grid, scheme::AIVA, w, Δt, ℓx, ℓy, ℓz, ρ) =
    implicit_advection_diagonal(i, j, k, grid, scheme, w, Δt, ℓx, ℓy, ℓz, ρ)

# Oceananigans masks peripheral faces out of the AIVA diagonal, assuming impermeable boundaries.
# A sedimenting tracer (velocity wrapped in `OutflowEnabledVelocity` by
# `implicit_advection_velocities`) leaves through the open bottom instead, so its diagonal is the
# upstream one without the peripheral masks: keeping the outflow term makes the implicit
# first-order flux conservative and positivity-preserving. The off-diagonals couple interior
# faces only and need no change.
#
# The masks are dropped at immersed faces too. Harmless at an immersed upper face, where the
# inflow term `max(wⁱ⁺, 0)` vanishes for a negative sedimentation velocity, and intended at an
# immersed bottom, where precipitation leaves the lowest fluid cell onto the terrain. Untested.
#
# TODO: upstream as a predicate `active_implicit_face(i, j, k, grid, w, ℓx, ℓy)`, defaulting to
# `!peripheral_node(...)` and `true` for a velocity that permits outflow. Until then this body
# duplicates `Oceananigans.Advection.implicit_advection_diagonal` and must track it (the `ρᶠ/ρᶜ`
# weighting in particular).
@inline function density_weighted_advection_diagonal(i, j, k, grid, advection::AIVA, w::OutflowEnabledVelocity, Δt, ℓx, ℓy, ℓz::Center, ρ)
    scheme = vertical_scheme(advection)
    td = time_discretization(scheme)
    wⁱ⁺ = implicit_vertical_velocity(ℓx, ℓy, i, j, k+1, grid, scheme, td, w)
    wⁱ⁻ = implicit_vertical_velocity(ℓx, ℓy, i, j, k,   grid, scheme, td, w)

    Az⁺ = Az(i, j, k+1, grid, ℓx, ℓy, Face())
    Az⁻ = Az(i, j, k,   grid, ℓx, ℓy, Face())
    ρᶠ⁺ = densityᶜᶜᶠ(i, j, k+1, grid, ρ)
    ρᶠ⁻ = densityᶜᶜᶠ(i, j, k,   grid, ρ)
    ρᶜ = densityᶜᶜᶜ(i, j, k, grid, ρ)
    V⁻¹ = 1 / volume(i, j, k, grid, ℓx, ℓy, Center())

    return Δt * V⁻¹ / ρᶜ * (Az⁺ * ρᶠ⁺ * max(wⁱ⁺, 0) - Az⁻ * ρᶠ⁻ * min(wⁱ⁻, 0))
end

# Staggered density matching `_compute_velocities!` and the explicit dynamic fluxes (`Jᶜz`, `𝒯_uz`,
# `𝒯_vz` in src/TurbulenceClosures/TurbulenceClosures.jl), so both the implicit diffusion rows and
# the implicit boundary damping reconstruct the same specific variable `ϕ / ρ_stag` at each field
# location. The batched solver evaluates the off-diagonals only for k = 1 … Nz-1, so the divisions
# below never reach a z-halo value of `ρ`; the diagonal's `ρᶠ⁺` at k = Nz+1 does, but it only
# multiplies a `du` that the peripheral-node mask has already zeroed. Horizontal interpolations at
# `i = 1` and `j = 1` read `ρ`'s `i - 1` and `j - 1` halos, which the time steppers fill after
# advancing a prognostic continuity density (`acoustic_rk3_substep_loop!`, `ssp_rk3_substep!`).
@inline staggered_density(i, j, k, grid, ::Center, ::Center, ::Center, ρ) = densityᶜᶜᶜ(i, j, k, grid, ρ)
@inline staggered_density(i, j, k, grid, ::Face,   ::Center, ::Center, ρ) = ℑxᶠᵃᵃ(i, j, k, grid, densityᶜᶜᶜ, ρ)
@inline staggered_density(i, j, k, grid, ::Center, ::Face,   ::Center, ρ) = ℑyᵃᶠᵃ(i, j, k, grid, densityᶜᶜᶜ, ρ)
@inline staggered_density(i, j, k, grid, ::Center, ::Center, ::Face,   ρ) = densityᶜᶜᶠ(i, j, k, grid, ρ)
@inline staggered_density(i, j, k, grid, ::Face,   ::Center, ::Face,   ρ) = ℑxᶠᵃᵃ(i, j, k, grid, densityᶜᶜᶠ, ρ)
@inline staggered_density(i, j, k, grid, ::Center, ::Face,   ::Face,   ρ) = ℑyᵃᶠᵃ(i, j, k, grid, densityᶜᶜᶠ, ρ)

@inline function density_weighted_ivd_upper_diagonal(i, j, k, grid, clo, K, id, ℓx, ℓy, ℓz::Center, Δt, clk, fields, ρ)
    du = _ivd_upper_diagonal(i, j, k, grid, clo, K, id, ℓx, ℓy, ℓz, Δt, clk, fields)
    ρᶠ = staggered_density(i, j, k+1, grid, ℓx, ℓy, Face(),   ρ)   # where κₖ₊₁ / νₖ₊₁ weights the flux
    ρᶜ = staggered_density(i, j, k+1, grid, ℓx, ℓy, Center(), ρ)   # where qₖ₊₁ is reconstructed as cₖ₊₁ = qₖ₊₁/ρᶜₖ₊₁
    return du * safe_divide(ρᶠ, ρᶜ, zero(ρᶠ))
end

# `k′ = k - 1` (LinearAlgebra.Tridiagonal convention): the coefficient of `q(k′)` in row `k′ + 1`.
@inline function density_weighted_ivd_lower_diagonal(i, j, k′, grid, clo, K, id, ℓx, ℓy, ℓz::Center, Δt, clk, fields, ρ)
    dl = _ivd_lower_diagonal(i, j, k′, grid, clo, K, id, ℓx, ℓy, ℓz, Δt, clk, fields)
    ρᶠ = staggered_density(i, j, k′+1, grid, ℓx, ℓy, Face(),   ρ)
    ρᶜ = staggered_density(i, j, k′,   grid, ℓx, ℓy, Center(), ρ)
    return dl * safe_divide(ρᶠ, ρᶜ, zero(ρᶠ))
end

@inline function density_weighted_ivd_diagonal(i, j, k, grid, clo, K, id, ℓx, ℓy, ℓz::Center, Δt, clk, fields, ρ)
    du  = _ivd_upper_diagonal(i, j, k,   grid, clo, K, id, ℓx, ℓy, ℓz, Δt, clk, fields)
    dl  = _ivd_lower_diagonal(i, j, k-1, grid, clo, K, id, ℓx, ℓy, ℓz, Δt, clk, fields)
    lin = _implicit_linear_coefficient(i, j, k, grid, clo, K, id, ℓx, ℓy, ℓz, Δt, clk, fields)

    ρᶜ  = staggered_density(i, j, k,   grid, ℓx, ℓy, Center(), ρ)
    ρᶠ⁺ = staggered_density(i, j, k+1, grid, ℓx, ℓy, Face(),   ρ)
    ρᶠ⁻ = staggered_density(i, j, k,   grid, ℓx, ℓy, Face(),   ρ)

    # Both off-diagonal fluxes act on qₖ here, so both divide by ρᶜₖ — not by the neighbors'
    # ρᶜ, which is why this is not `1 - du - dl`. A linear coefficient damps q and c at the
    # same rate, so it is unweighted.
    off_diagonals = du * ρᶠ⁺ + dl * ρᶠ⁻
    return one(grid) - Δt * lin - safe_divide(off_diagonals, ρᶜ, zero(off_diagonals))
end

#####
##### z-Face mirrors (`ρw`). Locations exchange: `ρᶜ` where the stress lives, `ρᶠ` where `w` is
##### reconstructed. Row 1's `ρᶜ` at k-1 = 0 multiplies a `dl` the peripheral-node mask has already
##### zeroed, but its `ρᶠ₁` divides, so that row reads `ρ`'s bottom halo unmasked — as upstream's
##### z-Face advection diagonal already does.
#####

@inline function density_weighted_ivd_upper_diagonal(i, j, k, grid, clo, K, id, ℓx, ℓy, ℓz::Face, Δt, clk, fields, ρ)
    du = _ivd_upper_diagonal(i, j, k, grid, clo, K, id, ℓx, ℓy, ℓz, Δt, clk, fields)
    ρᶜ = densityᶜᶜᶜ(i, j, k,   grid, ρ)   # where νₖ weights the stress
    ρᶠ = densityᶜᶜᶠ(i, j, k+1, grid, ρ)   # where qₖ₊₁ is reconstructed as wₖ₊₁ = qₖ₊₁/ρᶠₖ₊₁
    return du * ρᶜ / ρᶠ
end

# `m = k - 1` (LinearAlgebra.Tridiagonal convention): the stress between faces `m` and `m + 1`
# sits at center `m`, which is also where `qₘ`'s reconstruction divides by `ρᶠₘ`.
@inline function density_weighted_ivd_lower_diagonal(i, j, m, grid, clo, K, id, ℓx, ℓy, ℓz::Face, Δt, clk, fields, ρ)
    dl = _ivd_lower_diagonal(i, j, m, grid, clo, K, id, ℓx, ℓy, ℓz, Δt, clk, fields)
    ρᶜ = densityᶜᶜᶜ(i, j, m, grid, ρ)
    ρᶠ = densityᶜᶜᶠ(i, j, m, grid, ρ)
    return dl * ρᶜ / ρᶠ
end

@inline function density_weighted_ivd_diagonal(i, j, k, grid, clo, K, id, ℓx, ℓy, ℓz::Face, Δt, clk, fields, ρ)
    du  = _ivd_upper_diagonal(i, j, k,   grid, clo, K, id, ℓx, ℓy, ℓz, Δt, clk, fields)
    dl  = _ivd_lower_diagonal(i, j, k-1, grid, clo, K, id, ℓx, ℓy, ℓz, Δt, clk, fields)
    lin = _implicit_linear_coefficient(i, j, k, grid, clo, K, id, ℓx, ℓy, ℓz, Δt, clk, fields)

    ρᶠ  = densityᶜᶜᶠ(i, j, k,   grid, ρ)
    ρᶜ⁺ = densityᶜᶜᶜ(i, j, k,   grid, ρ)
    ρᶜ⁻ = densityᶜᶜᶜ(i, j, k-1, grid, ρ)

    # Boundary and immersed faces carry Dirichlet / NormalFlow values, so mask them to exact
    # identity rows (`b = 1`, with `c = 0` from `ivd_upper_diagonal`) and guard `ρᶠ = 0`.
    active = !peripheral_node(i, j, k, grid, ℓx, ℓy, ℓz)
    off_diagonals = du * ρᶜ⁺ + dl * ρᶜ⁻
    return one(grid) - (Δt * lin + safe_divide(off_diagonals, ρᶠ, zero(off_diagonals))) * active
end

#####
##### Closure-supplied implicit vertical transport
#####
##### A closure whose vertical transport is not a diffusivity, such as the compensating (return-flow)
##### subsidence of a mass-flux closure, which is upwind advection by a velocity the closure diagnoses,
##### adds its own tridiagonal coefficients to the solve. As in Oceananigans'
##### `vertically_implicit_diffusion_solver.jl`, where
#####
#####   ivd_diagonal(k) = 1 - Δt * implicit_linear_coefficient(k) - ivd_upper_diagonal(k) - ivd_lower_diagonal(k - 1),
#####
##### the closure supplies an upper off-diagonal, a lower off-diagonal and a linear coefficient, and
##### its diagonal contribution is derived:
#####
#####   d_closure(k) = - Δt * λ(k) - du(k) - dl(k - 1).
#####
##### With λ = 0 the rows sum to one, so a constant `q` is preserved, but that is the *advective* form
##### `∂t q = - ŵ ∂z q`. For a divergent velocity the flux form `∂t q = - ∂z(ŵ q)` differs from it by
##### `- q ∂z ŵ`, and only the flux form conserves the column. So a closure that transports in flux
##### form must return λ = - ∂z ŵ, discretized consistently with its off-diagonals (see
##### `closure_implicit_linear_coefficient`). The defaults are zero; the off-diagonals then add `+0`
##### where the advection part already adds `zero(grid)`, and the diagonal adds `-0`, which is an
##### exact identity, so every existing coefficient is bitwise unchanged.
#####
##### TODO: move `closure_implicit_upper_diagonal`, `closure_implicit_lower_diagonal` and
##### `closure_implicit_linear_coefficient` into Oceananigans' `vertically_implicit_diffusion_solver.jl`,
##### next to `implicit_linear_coefficient` (which already plays the role of the third), as generic
##### non-diffusive off-diagonal hooks summed over closure tuples in `closure_tuples.jl` and folded into
##### `ivd_upper_diagonal`, `ivd_lower_diagonal` and `ivd_diagonal` with the same derived diagonal.
##### Breeze would then keep only the density weighting below (the `ρ` passed to the hooks, and the
##### per-column `ρᶜ` factors of the diffusive part), and these three functions and the tuple
##### recursion could be deleted here.
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The coefficient of ``q_{k+1}`` in row `k` of the vertically implicit solve of the prognostic `q`
contributed by `closure` with fields `closure_fields`, for the closure scalar `id` (a `Val` index
into the closure's scalar names, or `nothing` for momentum) at the vertical location `ℓz`.
`Δt` is the interval of the solve, and `ρ` the density that reconstructs the specific value
``c = q / ρ`` of the field being solved for. The coefficient multiplies `q` (the density-weighted
prognostic), already includes `Δt`, and is added to the coefficients of the vertically implicit
diffusion and advection. The default is zero; tuples of closures sum their members'.

The closure's contribution to the diagonal is not supplied separately: it is derived as
``-Δt λₖ - du_k - dl_{k-1}``, as in Oceananigans' `ivd_diagonal`, with `λ` from
[`closure_implicit_linear_coefficient`](@ref). The solver also evaluates this function at
`k = Nz` for the diagonal, so a closure must return zero across the top boundary face.
"""
@inline closure_implicit_upper_diagonal(i, j, k, grid, closure, closure_fields, id, ℓx, ℓy, ℓz, Δt, clock, fields, ρ) = zero(grid)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The coefficient of ``q_{k′}`` in row `k′ + 1` of the vertically implicit solve contributed by
`closure` (the `LinearAlgebra.Tridiagonal` convention, as in Oceananigans' `ivd_lower_diagonal`).
The arguments and conventions are those of [`closure_implicit_upper_diagonal`](@ref). The solver
also evaluates this function at `k′ = 0` for the diagonal of row 1, so a closure must return zero
across the bottom boundary face. The default is zero.
"""
@inline closure_implicit_lower_diagonal(i, j, k′, grid, closure, closure_fields, id, ℓx, ℓy, ℓz, Δt, clock, fields, ρ) = zero(grid)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The linear coefficient `λ` of row `k` contributed by `closure`, the Breeze analogue of
Oceananigans' `implicit_linear_coefficient` for the closure-supplied transport: the solve treats
``∂t q = λ q`` implicitly, and the closure's diagonal is ``-Δt λₖ - du_k - dl_{k-1}`` with the
off-diagonals of [`closure_implicit_upper_diagonal`](@ref) and
[`closure_implicit_lower_diagonal`](@ref). Unlike those, `λ` excludes `Δt`. The default is zero.

With `λ = 0` the derived diagonal makes every row sum to one, which is the advective form: it
preserves a constant `q` but, for a velocity that varies with height (a mass-flux return flow, for
instance), it does not conserve the column. Conservation of the flux form requires `λ` to be minus
the discrete divergence of the closure's velocity in the density-weighted sense used here. For
first-order upwind transport by a face velocity `w` with flux
``Fₖ = ρᶠₖ [max(wₖ, 0) qₖ₋₁ / ρᶜₖ₋₁ + min(wₖ, 0) qₖ / ρᶜₖ]``, the effective velocity of `q` across
face `k` is ``ŵₖ = ρᶠₖ wₖ / ρᶜ_{upwind}``, and

```
λₖ = - (ŵ⁻ₖ₊₁ - ŵ⁺ₖ) / Δzᶜₖ,
ŵ⁻ₖ₊₁ = ρᶠₖ₊₁ [max(wₖ₊₁, 0) / ρᶜₖ + min(wₖ₊₁, 0) / ρᶜₖ₊₁],
ŵ⁺ₖ   = ρᶠₖ   [max(wₖ,   0) / ρᶜₖ₋₁ + min(wₖ, 0) / ρᶜₖ],
```

with `w` zero on the boundary faces: that is, `λ = -∂ŵ/∂z`, which reduces to `-∂w/∂z` for
uniform density. Each column of the resulting matrix then sums to one with `Δz` weights, so
``∑ₖ qₖ Δzᶜₖ`` is conserved exactly.
"""
@inline closure_implicit_linear_coefficient(i, j, k, grid, closure, closure_fields, id, ℓx, ℓy, ℓz, Δt, clock, fields, ρ) =
    zero(grid)

for coefficient in (:closure_implicit_upper_diagonal, :closure_implicit_lower_diagonal, :closure_implicit_linear_coefficient)
    @eval begin
        @inline $coefficient(i, j, k, grid, ::Tuple{}, ::Tuple{}, args...) = zero(grid)

        @inline $coefficient(i, j, k, grid, closures::Tuple, closure_fields::Tuple, args...) =
            $coefficient(i, j, k, grid, first(closures), first(closure_fields), args...) +
            $coefficient(i, j, k, grid, Base.tail(closures), Base.tail(closure_fields), args...)
    end
end

# The closure's diagonal, derived from its off-diagonals and linear coefficient as in Oceananigans'
# `ivd_diagonal` (without the identity, which the diffusive part supplies)
@inline function closure_implicit_diagonal(i, j, k, grid, closure, closure_fields, id, ℓx, ℓy, ℓz, Δt, clock, fields, ρ)
    λ  = closure_implicit_linear_coefficient(i, j, k,   grid, closure, closure_fields, id, ℓx, ℓy, ℓz, Δt, clock, fields, ρ)
    du = closure_implicit_upper_diagonal(i, j, k,       grid, closure, closure_fields, id, ℓx, ℓy, ℓz, Δt, clock, fields, ρ)
    dl = closure_implicit_lower_diagonal(i, j, k - 1,   grid, closure, closure_fields, id, ℓx, ℓy, ℓz, Δt, clock, fields, ρ)
    return - Δt * λ - du - dl
end

#####
##### get_coefficient seam: density-weighted diffusion + implicit advection + closure-supplied
##### coefficients, at both z-locations
#####
##### Oceananigans ≥ 0.110.20 appends the field's top, bottom and immersed boundary conditions after
##### `(advection, w, density)`, and its own fallbacks absorb them with `args...`. A method that
##### fixes the trailing count at three stops matching, and the solve silently falls through to the
##### *unweighted* diffusion-only fallback — the weighting vanishes with no error. These signatures
##### mirror upstream's AIVA methods, including the implicit-explicit boundary-flux diagonal.
#####

@inline function Solvers.get_coefficient(i, j, k, grid, ::VerticallyImplicitDiffusionUpperDiagonal, p, ::ZDirection,
                                         clo, K, id, ℓx, ℓy, ℓz, Δt, clk, fields,
                                         operator::DensityWeightedImplicitOperator, w, ρ, args...)
    ρ_diff = weighting_density(operator.density, ρ)
    du_diff = density_weighted_ivd_upper_diagonal(i, j, k, grid, clo, K, id, ℓx, ℓy, ℓz, Δt, clk, fields, ρ_diff)
    du_adv  = density_weighted_advection_upper_diagonal(i, j, k, grid, operator.scheme, w, Δt, ℓx, ℓy, ℓz, ρ)
    du_clo  = closure_implicit_upper_diagonal(i, j, k, grid, clo, K, id, ℓx, ℓy, ℓz, Δt, clk, fields, ρ_diff)
    return du_diff + du_adv + du_clo
end

@inline function Solvers.get_coefficient(i, j, k, grid, ::VerticallyImplicitDiffusionLowerDiagonal, p, ::ZDirection,
                                         clo, K, id, ℓx, ℓy, ℓz, Δt, clk, fields,
                                         operator::DensityWeightedImplicitOperator, w, ρ, args...)
    ρ_diff = weighting_density(operator.density, ρ)
    dl_diff = density_weighted_ivd_lower_diagonal(i, j, k, grid, clo, K, id, ℓx, ℓy, ℓz, Δt, clk, fields, ρ_diff)
    dl_adv  = density_weighted_advection_lower_diagonal(i, j, k, grid, operator.scheme, w, Δt, ℓx, ℓy, ℓz, ρ)
    dl_clo  = closure_implicit_lower_diagonal(i, j, k, grid, clo, K, id, ℓx, ℓy, ℓz, Δt, clk, fields, ρ_diff)
    return dl_diff + dl_adv + dl_clo
end

# For a vertically implicit rate Lϕ + b, the tendency D of the backward Euler step
# satisfies (I - Δt L) D = Lϕ + b. Build the right-hand side in differences of the
# specific variable. This avoids subtracting two nearly equal densities after a solve.
# ϕ is the stage start plus slow forcing, with compression removed. A uniform specific
# value advected with its carrier has zero diffusive tendency even when Gρ is nonzero.
@inline function predicted_specific_value(i, j, k, grid, state)
    (; loc, ρ, ρᵈ⁰, water, ϕ⁰, Gρᵈ, Gϕ, Δt, withheld) = state
    ρᵈ = staggered_density(i, j, k, grid, loc..., ρᵈ⁰)
    ρ⁰ = ρᵈ + sum_microphysical_densities(i, j, k, water, keys(water))
    ρₖ = staggered_density(i, j, k, grid, loc..., ρ)
    Gρ = staggered_density(i, j, k, grid, loc..., Gρᵈ)
    @inbounds begin
        ψ = safe_divide(ϕ⁰[i, j, k], ρ⁰, zero(grid))
        r = safe_divide(ϕ⁰[i, j, k], ρᵈ, zero(grid))
        G = Gϕ[i, j, k] - r * Gρ
    end
    δϕ = withheld_advection_increment(i, j, k, grid, loc..., Δt, withheld)
    return ψ + safe_divide(Δt * G + δϕ, ρₖ, zero(grid))
end

# Adaptive-implicit vertical advection leaves the flux of wⁱ = (1 - s) w to the column solve, so Gϕ
# lacks it while Gρ is the divergence of the whole mass flux. The predicted value needs both parts,
# or a uniform specific value is predicted to change and diffuse. The increment over Δt is formed
# from the coefficients of that solve, at the state ϕ the explicit fraction was evaluated at.
# `nothing` where the advection withholds nothing.
withheld_vertical_advection(scheme, w, ρ, ϕ) = nothing
withheld_vertical_advection(scheme::AIVA, w, ρ, ϕ) = (; scheme, w, ρ, ϕ)

@inline withheld_advection_increment(i, j, k, grid, ℓx, ℓy, ℓz, Δt, ::Nothing) = zero(grid)

# The change of ϕ = ρψ is ψ times that of the carrier mass, plus the advection of ψ by the inflow. The
# second is bounded by the inflow neighbors where the inflow replaces more than the cell's mass over Δt.
@inline function withheld_advection_increment(i, j, k, grid, ℓx, ℓy, ℓz, Δt, withheld)
    (; scheme, w, ρ, ϕ) = withheld
    k⁺ = clamp_level(k + 1, 1, last_level(grid, ℓz), grid)
    k⁻ = clamp_level(k - 1, 1, last_level(grid, ℓz), grid)

    d  = density_weighted_advection_diagonal(i, j, k, grid, scheme, w, Δt, ℓx, ℓy, ℓz, ρ)
    du = density_weighted_advection_upper_diagonal(i, j, k,  grid, scheme, w, Δt, ℓx, ℓy, ℓz, ρ)
    dl = density_weighted_advection_lower_diagonal(i, j, k⁻, grid, scheme, w, Δt, ℓx, ℓy, ℓz, ρ) * (k > 1)

    ρₖ = staggered_density(i, j, k,  grid, ℓx, ℓy, ℓz, ρ)
    ρ⁺ = staggered_density(i, j, k⁺, grid, ℓx, ℓy, ℓz, ρ)
    ρ⁻ = staggered_density(i, j, k⁻, grid, ℓx, ℓy, ℓz, ρ)
    @inbounds begin
        ψ  = safe_divide(ϕ[i, j, k],  ρₖ, zero(grid))
        ψ⁺ = safe_divide(ϕ[i, j, k⁺], ρ⁺, zero(grid))
        ψ⁻ = safe_divide(ϕ[i, j, k⁻], ρ⁻, zero(grid))
    end

    inflow = - du * ρ⁺ - dl * ρ⁻ # du, dl ≤ 0
    δρ = inflow - d * ρₖ
    advection = du * ρ⁺ * (ψ - ψ⁺) + dl * ρ⁻ * (ψ - ψ⁻)
    return ψ * δρ + advection / max(1, safe_divide(inflow, ρₖ, zero(grid)))
end

# The last level of a column that holds a value: a field on z-faces has one at the lid.
@inline last_level(grid, ::Center) = grid.Nz
@inline last_level(grid, ::Face) = grid.Nz + 1

@inline predicted_wall_tendency(i, j, k, k_wall, ψ, source, ::Nothing) = zero(ψ)

@inline function predicted_wall_tendency(i, j, k, k_wall, ψ, source, damping)
    @inbounds begin
        b = isnothing(source) ? zero(ψ) : source[i, j, 1]
        return ifelse(k == k_wall, b - damping[i, j, 1] * ψ, zero(ψ))
    end
end

# Oceananigans IMEX walls act on the density, while the specific Robin coefficients
# above act on ψ. Use the same diagonal and units as the final column solve.
@inline density_wall_diagonal(i, j, k, grid, loc, clock, fields, ::Nothing) = zero(grid)
@inline density_wall_diagonal(i, j, k, grid, loc, clock, fields, bc) =
    boundary_flux_diagonal(i, j, k, grid, loc..., one(grid), clock, fields,
                           bc.top, bc.bottom, bc.immersed, bc.field)

# The densities where the fluxes above and below ϕ live: faces for a field on z-centers, centers for
# one on z-faces.
@inline flux_densities(i, j, k, grid, ℓx, ℓy, ::Center, ρ) =
    staggered_density(i, j, k+1, grid, ℓx, ℓy, Face(), ρ), staggered_density(i, j, k, grid, ℓx, ℓy, Face(), ρ)
@inline flux_densities(i, j, k, grid, ℓx, ℓy, ::Face, ρ) =
    staggered_density(i, j, k, grid, ℓx, ℓy, Center(), ρ), staggered_density(i, j, k-1, grid, ℓx, ℓy, Center(), ρ)

# The predicted value above. The vertical momentum vanishes at the lid.
@inline value_above(i, j, k, grid, state, ::Center) = predicted_specific_value(i, j, clamp_level(k+1, 1, grid.Nz, grid), grid, state)
@inline function value_above(i, j, k, grid, state, ::Face)
    ψ⁺ = predicted_specific_value(i, j, clamp_level(k+1, 1, grid.Nz, grid), grid, state)
    return ifelse(k == grid.Nz, zero(ψ⁺), ψ⁺)
end

# The rate Lϕ of the vertically implicit closures at the predicted state, and the predicted value.
@inline function predicted_closure_tendency(i, j, k, grid, state, closure, K, id, clock, fields)
    ψ = predicted_specific_value(i, j, k, grid, state)
    ψ⁺ = value_above(i, j, k, grid, state, state.loc[3])
    ψ⁻ = predicted_specific_value(i, j, clamp_level(k-1, 1, grid.Nz, grid), grid, state)
    return closure_tendency(i, j, k, grid, ψ⁻, ψ, ψ⁺, state, closure, K, id, clock, fields), ψ
end

# The rate Lϕ of the vertically implicit closures at the values ψ⁻, ψ, ψ⁺ of levels k - 1, k, k + 1.
@inline function closure_tendency(i, j, k, grid, ψ⁻, ψ, ψ⁺, state, closure, K, id, clock, fields)
    ℓx, ℓy, ℓz = state.loc
    du = _ivd_upper_diagonal(i, j, k,   grid, closure, K, id, ℓx, ℓy, ℓz, one(grid), clock, fields)
    dl = _ivd_lower_diagonal(i, j, k-1, grid, closure, K, id, ℓx, ℓy, ℓz, one(grid), clock, fields)
    lin = _implicit_linear_coefficient(i, j, k, grid, closure, K, id, ℓx, ℓy, ℓz, state.Δt, clock, fields)
    ρ⁺, ρ⁻ = flux_densities(i, j, k, grid, ℓx, ℓy, ℓz, state.ρ)
    ρ = staggered_density(i, j, k, grid, ℓx, ℓy, ℓz, state.ρ)
    return du * ρ⁺ * (ψ - ψ⁺) + dl * ρ⁻ * (ψ - ψ⁻) + lin * ρ * ψ
end

# Three levels need each predicted value, and its withheld advection is the costly part of the source, so
# the values are stored once, in `ψ★`, before `_column_tendency_source!` reads them. For fields on z-centers.
@kernel function _store_predicted_values!(ψ★, grid, state)
    i, j, k = @index(Global, NTuple)
    @inbounds ψ★[i, j, k] = predicted_specific_value(i, j, k, grid, state)
end

BreezeUtils.clamps_levels(::typeof(_store_predicted_values!)) = true

@kernel function _column_tendency_source!(D, ψ★, grid, state, closure, K, id, clock, fields, flux, boundary)
    i, j, k = @index(Global, NTuple)
    @inbounds ψ⁻, ψ, ψ⁺ = ψ★[i, j, clamp_level(k-1, 1, grid.Nz, grid)], ψ★[i, j, k], ψ★[i, j, clamp_level(k+1, 1, grid.Nz, grid)]
    Lϕ = closure_tendency(i, j, k, grid, ψ⁻, ψ, ψ⁺, state, closure, K, id, clock, fields)
    bottom = predicted_wall_tendency(i, j, k, 1,       ψ, flux.bottom_explicit, flux.bottom_damping)
    top    = predicted_wall_tendency(i, j, k, grid.Nz, ψ, flux.top_explicit,    flux.top_damping)
    d = density_wall_diagonal(i, j, k, grid, state.loc, clock, fields, boundary)
    ρ = staggered_density(i, j, k, grid, state.loc..., state.ρ)
    @inbounds D[i, j, k] = Lϕ - d * ρ * ψ + bottom + top
end

BreezeUtils.clamps_levels(::typeof(_column_tendency_source!)) = true

# The deferred damping rate `Γ` of one side (see `flux_split_tendency`) acts on the specific value of
# its boundary cell `k_boundary`, so it enters that row divided by the live staggered density.
# TODO: this parallels Oceananigans' `boundary_flux_diagonal`, which multiplies the boundary-cell value
# of the field being solved for. If `implicit_flux_coefficient` could take a weight on that value
# (here `1 / ρ_stag`), `λ` would go through the upstream path and these methods and the operator's
# `bottom_damping` and `top_damping` could be removed.
@inline deferred_side_damping(i, j, k, k_boundary, grid, ℓx, ℓy, ℓz::Center, Δt, ::Nothing, ρ_diff) = zero(grid)

@inline function deferred_side_damping(i, j, k, k_boundary, grid, ℓx, ℓy, ℓz::Center, Δt, damping, ρ_diff)
    Γ = @inbounds damping[i, j, 1]
    ρ_stag = staggered_density(i, j, k, grid, ℓx, ℓy, ℓz, ρ_diff)
    d = safe_divide(Δt * Γ, ρ_stag, zero(grid))
    return ifelse(k == k_boundary, d, zero(d))
end

# Only z-Center fields defer boundary fluxes; the second method resolves the ambiguity of the
# first with the general one for a z-Center field that defers none.
@inline deferred_boundary_damping_diagonal(i, j, k, grid, ℓx, ℓy, ℓz,         Δt, ::Nothing, ::Nothing, ρ_diff) = zero(grid)
@inline deferred_boundary_damping_diagonal(i, j, k, grid, ℓx, ℓy, ℓz::Center, Δt, ::Nothing, ::Nothing, ρ_diff) = zero(grid)

@inline function deferred_boundary_damping_diagonal(i, j, k, grid, ℓx, ℓy, ℓz::Center, Δt, bottom_damping, top_damping, ρ_diff)
    d_bottom = deferred_side_damping(i, j, k, 1,       grid, ℓx, ℓy, ℓz, Δt, bottom_damping, ρ_diff)
    d_top    = deferred_side_damping(i, j, k, grid.Nz, grid, ℓx, ℓy, ℓz, Δt, top_damping,    ρ_diff)
    return d_bottom + d_top
end

@inline function Solvers.get_coefficient(i, j, k, grid, ::VerticallyImplicitDiffusionDiagonal, p, ::ZDirection,
                                         clo, K, id, ℓx, ℓy, ℓz, Δt, clk, fields,
                                         operator::DensityWeightedImplicitOperator, w, ρ,
                                         top_bc, bottom_bc, immersed_bc, ϕ, args...)
    ρ_diff = weighting_density(operator.density, ρ)
    d_diff = density_weighted_ivd_diagonal(i, j, k, grid, clo, K, id, ℓx, ℓy, ℓz, Δt, clk, fields, ρ_diff)
    d_adv  = density_weighted_advection_diagonal(i, j, k, grid, operator.scheme, w, Δt, ℓx, ℓy, ℓz, ρ)
    d_bc   = boundary_flux_diagonal(i, j, k, grid, ℓx, ℓy, ℓz, Δt, clk, fields, top_bc, bottom_bc, immersed_bc, ϕ)
    d_clo  = closure_implicit_diagonal(i, j, k, grid, clo, K, id, ℓx, ℓy, ℓz, Δt, clk, fields, ρ_diff)
    d_def  = deferred_boundary_damping_diagonal(i, j, k, grid, ℓx, ℓy, ℓz, Δt,
                                                operator.bottom_damping, operator.top_damping, ρ_diff)
    return d_diff + d_adv + d_bc + d_clo + d_def
end

#####
##### Sedimentation of condensate content by the implicit remainder
#####
##### The thermodynamic tendencies move the condensate part of ρθ / ρs with the explicit fraction
##### of each condensate's sedimentation mass flux. The remainder the tridiagonal solve applies to
##### the tracer depends on the solved state, so its content is moved here, after the tracers'
##### solves of a stage, from the fluxes the solve actually applied: the first-order upwind fluxes
##### of the implicit velocity at the solved humidity ρq / ρ, mirroring
##### `density_weighted_advection_diagonal` above (outflow through the bottom face kept, no inflow
##### through the top or bottom face). Estimating the remainder at the pre-solve state instead
##### overstates a one-cell loss by the factor 1 + C at implicit Courant number C, the regime the
##### solve exists for.
#####
##### The content is added before the thermodynamic variable's own solve. With Lᵠ its implicit
##### operator (upwind remainder at the transport velocity plus implicit diffusion) and Lq the
##### tracer's (the same at the transport-plus-fall velocity), the tracer's solve reads
#####
#####   (I + Δt Lᵠ) q = q* − Δt (Lq − Lᵠ) q ,
#####
##### whose last term is the implicit sedimentation divergence at the solved state. Adding its
##### content to φ* and solving (I + Δt Lᵠ) φ = φ* keeps φ = χ q exactly for a uniform content χ;
##### adding it after the solve would exempt it from the transport and diffusion that acted on the
##### rest of φ. The SSP stepper therefore orders a stage: the tracers' solves, this step, the
##### thermodynamic variable's solve. The acoustic stepper solves the thermodynamic variable's
##### implicit vertical transport inside its substep loop, before the tracers' solves, so there
##### the content added here takes only the post-loop diffusion solve — a first-order splitting
##### difference; the mass the content follows is still the mass the tracers' solves moved.
#####

@inline function implicit_sedimentation_mass_fluxes(i, j, k, grid, advection::AIVA, wᵗ, wˢ, ρq, ρ)
    w = SumOfArrays{2}(wᵗ, wˢ)
    F⁻ = (implicit_sedimentation_mass_flux(i, j, k,   grid, advection, w,  ρq, ρ),
          implicit_sedimentation_mass_flux(i, j, k,   grid, advection, wᵗ, ρq, ρ))
    F⁺ = (implicit_sedimentation_mass_flux(i, j, k+1, grid, advection, w,  ρq, ρ),
          implicit_sedimentation_mass_flux(i, j, k+1, grid, advection, wᵗ, ρq, ρ))
    return F⁻, F⁺
end

# The solve's flux through face k per unit face density, `Az [max(wⁱ, 0) qₖ₋₁ + min(wⁱ, 0) qₖ]`
# with q = ρq / ρ: the row of cell k couples the cell below only when there is one (k > 1) and
# the row of cell k − 1 couples the cell above only when there is one (k ≤ Nz), while outflow
# through either boundary face is kept (see `density_weighted_advection_diagonal`). The clamped
# indices keep the boundary faces from reading halos; the clamped value is multiplied by zero.
@inline function implicit_sedimentation_mass_flux(i, j, k, grid, advection, w, ρq, ρ)
    scheme = vertical_scheme(advection)
    td = time_discretization(scheme)
    wⁱ = implicit_vertical_velocityᶜᶜᶠ(i, j, k, grid, scheme, td, w)
    k⁻ = clamp_level(k - 1, 1, grid.Nz, grid)
    k⁺ = clamp_level(k, 1, grid.Nz, grid)
    @inbounds q⁻ = ρq[i, j, k⁻] / densityᶜᶜᶜ(i, j, k⁻, grid, ρ)
    @inbounds q⁺ = ρq[i, j, k⁺] / densityᶜᶜᶜ(i, j, k⁺, grid, ρ)
    upward   = max(wⁱ, 0) * q⁻ * (k > 1)
    downward = min(wⁱ, 0) * q⁺ * (k <= grid.Nz)
    return Azᶜᶜᶠ(i, j, k, grid) * (upward + downward)
end

# Whether the implicit solve advances any condensate's mass at all.
implicit_sedimentation(condensates) = any(c -> c.advection isa AIVA, condensates)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Move the condensate content of the thermodynamic variable with the sedimentation mass that the
adaptive implicit vertical solve has just applied to the tracers: add `Δt` times the
sedimentation tendency of the first-order remainder the solves applied, at the solved state, to
the [`thermodynamic_density`](@ref) (the tendency of [`sedimentation_tendency`](@ref) formed
from [`implicit_sedimentation_mass_fluxes`](@ref)). `velocities` are the transport velocities
whose vertical component the tracers' solves split, `Δt` the interval they solved over, and
`formulation` selects the [`condensate_content`](@ref) methods, defaulting to the model's.
`ρ` is the density that weighted the tracers' solves, defaulting to the model's total density;
after an acoustic substep loop the two differ. The time steppers call this between the tracers' solves of a stage and the thermodynamic
variable's post-loop solve, so the moved content takes the same implicit diffusion as the rest of
the field, and on the SSP path its implicit vertical transport too; the acoustic stepper applies
that transport inside its substep loop, before this step (see the note above). A no-op when no
condensate is advected adaptively implicitly.

For potential temperature this is a derivative-times-increment update, not an exact finite
thermal-energy reconstruction. Matching the implicit mass flux alone does not remove that
finite-step error.
"""
function implicit_sedimentation_step!(model, Δt, velocities, formulation = model.formulation,
                                      ρ = total_density(model.dynamics))
    condensates = values(model.sedimentation)
    implicit_sedimentation(condensates) || return nothing
    grid = model.grid
    arch = grid.architecture
    φ = thermodynamic_density(model.formulation)
    launch!(arch, grid, :xyz, _implicit_sedimentation_step!,
            φ, grid, kernel_time_step(arch, grid, Δt), condensates, velocities.w, ρ,
            formulation, model.dynamics, model.thermodynamic_constants, model.microphysics,
            model.microphysical_fields, specific_prognostic_moisture(model),
            content_temperature(formulation, model.temperature))
    return nothing
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Add the explicit condensate [`sedimentation_tendency`](@ref) of the thermodynamic variable to its
tendency `G`, with `tracer_transport_velocity` the vertical velocity the moisture and tracer
tendencies advect with. The term runs in a kernel of its own rather than inside the thermodynamic
tendency kernel: fused, its per-constituent flux reconstructions and condensate contents raise that
kernel's register use and cut its occupancy for every cell, whether or not anything sediments
there. A no-op when no condensate sediments.
"""
function add_sedimentation_tendency!(G, model, tracer_transport_velocity)
    condensates = values(model.sedimentation)
    isempty(condensates) && return nothing
    grid = model.grid
    launch!(grid.architecture, grid, :xyz, _add_sedimentation_tendency!,
            G, grid, condensates, tracer_transport_velocity, model.formulation, model.dynamics,
            model.thermodynamic_constants, model.microphysics, model.microphysical_fields,
            specific_prognostic_moisture(model), model.temperature)
    return nothing
end

@kernel function _add_sedimentation_tendency!(G, grid, condensates, wᵗ, formulation, dynamics, constants,
                                              microphysics, microphysical_fields, specific_prognostic_moisture, temperature)
    i, j, k = @index(Global, NTuple)
    @inbounds G[i, j, k] += sedimentation_tendency(i, j, k, grid, condensates, wᵗ, formulation, dynamics, constants,
                                                   microphysics, microphysical_fields, specific_prognostic_moisture,
                                                   temperature)
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the temperature argument `implicit_sedimentation_step!` passes to
[`condensate_content`](@ref) for `formulation`: the model's `temperature_field` by default, or
`nothing` for a formulation whose content rediagnoses the temperature from the post-solve state,
which the tracers' solves have moved away from the one the temperature field was diagnosed from.
"""
content_temperature(formulation, temperature_field) = temperature_field

@kernel function _implicit_sedimentation_step!(φ, grid, Δt, condensates, wᵗ, ρ, formulation, dynamics, constants,
                                               microphysics, microphysical_fields, specific_prognostic_moisture, temperature)
    i, j, k = @index(Global, NTuple)
    tendency = sedimentation_content_tendency(i, j, k, grid, condensates, wᵗ, implicit_condensate_mass_fluxes,
                                              ρ, formulation, dynamics, constants, microphysics, microphysical_fields,
                                              specific_prognostic_moisture, temperature)
    @inbounds φ[i, j, k] += Δt * tendency
end

BreezeUtils.clamps_levels(::typeof(_implicit_sedimentation_step!)) = true
