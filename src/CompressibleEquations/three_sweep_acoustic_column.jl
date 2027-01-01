#####
##### Three-sweep acoustic column (`ThreeSweepColumn`)
#####
##### Steps B, C and D of a substep as one launch with one thread per column: the predictors with the
##### terrain flux and their implicit vertical advection, the implicit (ρw)′ solve, and the recovery.
##### The loop's vertical momentum is Cartesian, so the horizontal momentum is the only thing a column
##### reads from its neighbours after Step A, besides the frozen θᴸ, and none of the steps writes
##### either. So a thread can run a column from start to end:
#####
#####   - Upward: the predictors ρ′★, (ρθ)′★ of cell k from the fluxes through its faces, the lower of
#####     which is carried, with the elimination of the implicit advection. The state at the substep's
#####     start is in hand, so its half of the right-hand side of the (ρw)′ system is formed here and
#####     stored, as is the sum of the horizontal momentum for the transport average.
#####   - Downward: the back substitution of the implicit advection gives (ρθ)′★ of cell k; with that of
#####     the cell above it completes the right-hand side of the face between them, which is eliminated
#####     at once. The (ρw)′ system is therefore factored from the lid down, A = U L
#####     (`factor_vertical_solver!`), where the other column solves factor it from the ground up.
#####   - Upward: the substitution of (ρw)′ and the recovery of ρ′ and (ρθ)′.
#####
##### The equations are those of `SeparateColumnLaunches`; the results agree to rounding.
#####

using Oceananigans.Advection: implicit_vertical_velocityᶜᶜᶠ, vertical_scheme
using Oceananigans.TimeSteppers: time_discretization
using Oceananigans.Operators: Az⁻¹ᶜᶜᶜ, Δr⁻¹ᵃᵃᶜ, Δr⁻¹ᵃᵃᶠ, σⁿ
using Breeze.TerrainFollowingDiscretization: TerrainFollowingGrid, LinearDecay

# What the terrain flux through the z-faces takes from the horizontal momentum of level k, and the
# flux (ρ𝒰)′ through the interior face k from that of the levels below and above. (ρ𝒰)′ is
# `terrain_momentum_flux`; here each level is evaluated once for the two faces that share it.
@inline terrain_level_momentum(i, j, k, grid, dynamics, ρu′, ρv′) = nothing
@inline terrain_face_flux(i, j, k, grid, dynamics, ρu′, ρv′, ::Nothing, ::Nothing) = zero(grid)

# The stored factorization of the implicit vertical advection, `nothing` where there is none
implicit_advection_factors(substepper, advection) = nothing

function implicit_advection_factors(substepper, ::AdaptiveImplicitVerticalAdvection)
    solver = substepper.implicit_advection_solver
    β = solver.factors.β
    a = solver.factors.a
    t = solver.t
    return (; β, a, t)
end

# The highest level whose row the implicit advection couples to another, zero in a column without any.
# The explicit advection carries the whole flux where the vertical Courant number is small, so the sweeps
# leave the levels above, and most columns, alone and load nothing of the factorization there. The
# factorization stores it in `t` at the first level, which has no elimination ratio.
@inline implicit_advection_top(i, j, ::Nothing) = 0
@inline implicit_advection_top(i, j, factors) = unsafe_trunc(Int, @inbounds factors.t[i, j, 1])

# The implicit advection acts on χ = (ρθ)′★ − θᴸ ρ′★ (see `implicit_advection_substep!`)
@inline eliminate_implicit_advection(i, j, k, grid, ::Nothing, χ, χ⁻) = χ

@inline function eliminate_implicit_advection(i, j, k, grid, factors, χ, χ⁻)
    if k > 1
        @inbounds χ -= factors.a[i, j, k-1] * χ⁻
    end
    return @inbounds χ / factors.β[i, j, k]
end

@inline substitute_implicit_advection(i, j, k, grid, ::Nothing, χ, χ⁺) = χ

@inline function substitute_implicit_advection(i, j, k, grid, factors, χ, χ⁺)
    if k < size(grid, 3)
        @inbounds χ -= factors.t[i, j, k+1] * χ⁺
    end
    return χ
end

# Under `LinearDecay` the vertical spacing is the reference spacing times a stretching that a column
# keeps at all levels, Δz = Δr (1 − h / H): inverted once per column or edge, it leaves no division per
# level. Other formulations, and grids without terrain, return `nothing` and take the grid's own spacing.
@inline inverse_stretching(i, j, grid) = nothing
@inline inverse_stretching(i, j, grid::TerrainFollowingGrid) = inverse_stretching(i, j, grid, Center(), Center())
@inline inverse_stretching(i, j, grid, ℓx, ℓy) = inverse_stretching(i, j, grid, grid.z.formulation, ℓx, ℓy)
@inline inverse_stretching(i, j, grid, formulation, ℓx, ℓy) = nothing
@inline inverse_stretching(i, j, grid, ::LinearDecay, ℓx, ℓy) = 1 / σⁿ(i, j, 1, grid, ℓx, ℓy, Center())

@inline inverse_center_spacing(i, j, k, grid, ::Nothing) = Δz⁻¹ᶜᶜᶜ(i, j, k, grid)
@inline inverse_center_spacing(i, j, k, grid, ς) = Δr⁻¹ᵃᵃᶜ(i, j, k, grid) * ς
@inline inverse_face_spacing(i, j, k, grid, ::Nothing) = Δz⁻¹ᶜᶜᶠ(i, j, k, grid)
@inline inverse_face_spacing(i, j, k, grid, ς) = Δr⁻¹ᵃᵃᶠ(i, j, k, grid) * ς

# What `terrain_level_momentum` and `terrain_face_flux` read, with shared layouts where it has arrays
@inline column_terrain(dynamics, center, xface, yface) = dynamics

# The same with what the column keeps at all levels taken once, where the terrain flux has such parts
@inline column_terrain_factors(i, j, grid, terrain, ρu′, ρv′) = terrain

@inline share_factors(layout, ::Nothing) = nothing
@inline share_factors(layout, factors) = map(a -> share_layout(layout, a), factors)

@kernel function _three_sweep_acoustic_column!(ρw′, ρ′, ρθ′, ρu′, ρv′, ρ′★, ρθ′★, ρθ′ˢ⁻, avg, f,
                                               β⁻¹, β⁻¹c, γ, advection_factors, grid, dynamics,
                                               Δτ, δτᵐ⁺, δτˢ⁻, Cᴸ, θᴸ, g, dˢ⁻,
                                               Gˢρ, Gˢρᵡ, fθ, fw, Gˢρw, sponge, added_mass)
    i, j = @index(Global, NTuple)
    three_sweep_column!(i, j, grid, ρw′, ρ′, ρθ′, ρu′, ρv′, ρ′★, ρθ′★, ρθ′ˢ⁻, avg, f, β⁻¹, β⁻¹c, γ, advection_factors,
                        dynamics, dynamics, Δτ, δτᵐ⁺, δτˢ⁻, Cᴸ, θᴸ, g, dˢ⁻, Gˢρ, Gˢρᵡ, fθ, fw, Gˢρw, sponge, added_mass)
end

# The same with one linear index for all arrays of a location (`SharedLayoutArray`)
@kernel function _three_sweep_shared_layout_column!(ρw′, ρ′, ρθ′, ρu′, ρv′, ρ′★, ρθ′★, ρθ′ˢ⁻, avg, f,
                                                    β⁻¹, β⁻¹c, γ, advection_factors, grid, dynamics,
                                                    Δτ, δτᵐ⁺, δτˢ⁻, Cᴸ, θᴸ, g, dˢ⁻,
                                                    Gˢρ, Gˢρᵡ, fθ, fw, Gˢρw, sponge, added_mass)
    i, j = @index(Global, NTuple)
    center = index_layout(ρ′)
    xface = index_layout(ρu′)
    yface = index_layout(ρv′)
    scratch = index_layout(β⁻¹) # the solver's arrays have no halos

    avg_u = share_layout(xface, avg.u)
    avg_v = share_layout(yface, avg.v)
    avg_w = share_layout(center, avg.w)
    shared_avg = (u = avg_u, v = avg_v, w = avg_w)

    three_sweep_column!(i, j, grid, share_layout(center, ρw′), share_layout(center, ρ′), share_layout(center, ρθ′),
                        share_layout(xface, ρu′), share_layout(yface, ρv′),
                        share_layout(center, ρ′★), share_layout(center, ρθ′★), share_layout(center, ρθ′ˢ⁻),
                        shared_avg, share_layout(center, f),
                        share_layout(scratch, β⁻¹), share_layout(scratch, β⁻¹c), share_layout(scratch, γ),
                        share_factors(scratch, advection_factors),
                        dynamics, column_terrain(dynamics, center, xface, yface), Δτ, δτᵐ⁺, δτˢ⁻,
                        share_layout(center, Cᴸ), share_layout(center, θᴸ), g, dˢ⁻,
                        share_layout(center, Gˢρ), share_layout(center, Gˢρᵡ), fθ, fw,
                        share_layout(center, Gˢρw), sponge, added_mass)
end

@inline function three_sweep_column!(i, j, grid, ρw′, ρ′, ρθ′, ρu′, ρv′, ρ′★, ρθ′★, ρθ′ˢ⁻, avg, f,
                                     β⁻¹, β⁻¹c, γ, advection_factors, dynamics, terrain,
                                     Δτ, δτᵐ⁺, δτˢ⁻, Cᴸ, θᴸ, g, dˢ⁻, Gˢρ, Gˢρᵡ, fθ, fw, Gˢρw, sponge, added_mass)
    Nz = size(grid, 3)
    ς = inverse_stretching(i, j, grid)
    Az⁻¹ = Az⁻¹ᶜᶜᶜ(i, j, 1, grid)
    terrain = column_terrain_factors(i, j, grid, terrain, ρu′, ρv′)
    added_mass = column_added_mass(i, j, grid, added_mass)
    advection_top = implicit_advection_top(i, j, advection_factors)

    @inbounds begin
        #####
        ##### Upward: predictors, elimination of the implicit advection, explicit half of f
        #####

        ρ′ᵏ⁻ = zero(grid)
        p′ᵏ⁻ = zero(grid)
        ∂z_w⁻ = zero(grid)
        F⁻ = zero(grid)
        θF⁻ = zero(grid)
        χ = zero(grid)
        wᵏ = ρw′[i, j, 1]
        L = terrain_level_momentum(i, j, 1, grid, terrain, ρu′, ρv′)

        for k = 1:Nz
            Δz⁻¹ᶜ = inverse_center_spacing(i, j, k, grid, ς)
            wᵏ⁺ = ρw′[i, j, k+1]

            # What crosses the face above in the predictor: the substep's initial vertical momentum over δτˢ⁻, less
            # the terrain flux of the advanced horizontal momentum over the whole substep.
            F⁺ = δτˢ⁻ * wᵏ⁺
            if k < Nz
                L⁺ = terrain_level_momentum(i, j, k+1, grid, terrain, ρu′, ρv′)
                F⁺ -= Δτ * terrain_face_flux(i, j, k+1, grid, terrain, ρu′, ρv′, L, L⁺)
                L = L⁺
            end
            θF⁺ = ℑbzᵃᵃᶠ(i, j, k+1, grid, θᴸ) * F⁺

            V⁻¹ = Az⁻¹ * Δz⁻¹ᶜ
            ∇ʰ_M  = V⁻¹ * (δxTᶜᵃᵃ(i, j, k, grid, Ax_qᶠᶜᶜ, ρu′) + δyTᵃᶜᵃ(i, j, k, grid, Ay_qᶜᶠᶜ, ρv′))
            ∇ʰ_θM = V⁻¹ * (δxTᶜᵃᵃ(i, j, k, grid, θFˣ, θᴸ, ρu′) + δyTᵃᶜᵃ(i, j, k, grid, θFʸ, θᴸ, ρv′))

            ρ′ᵏ = ρ′[i, j, k]
            ρθ′ᵏ = ρθ′[i, j, k]
            ρ★ = ρ′ᵏ + Δτ * (Gˢρ[i, j, k] - ∇ʰ_M) - (F⁺ - F⁻) * Δz⁻¹ᶜ
            ρθ★ = ρθ′ᵏ + Δτ * (fθ * Gˢρᵡ[i, j, k] - ∇ʰ_θM) - (θF⁺ - θF⁻) * Δz⁻¹ᶜ
            if k ≤ advection_top
                χ = eliminate_implicit_advection(i, j, k, grid, advection_factors, ρθ★ - θᴸ[i, j, k] * ρ★, χ)
                ρθ★ = χ
            end

            p′ᵏ = Cᴸ[i, j, k] * ρθ′ᵏ
            ∂z_w⁺ = (wᵏ⁺ - wᵏ) * Δz⁻¹ᶜ
            if k > 1
                Δz⁻¹ᶠ = inverse_face_spacing(i, j, k, grid, ς)
                qᵈ = AtmosphereModels.dynamics_mass_fractionᶜᶜᶠ(i, j, k, grid, dynamics)
                ∂z_p′ = (p′ᵏ - p′ᵏ⁻) * Δz⁻¹ᶠ
                fᵏ = wᵏ + Δτ * fw * Gˢρw[i, j, k] -
                    δτˢ⁻ * qᵈ * (∂z_p′ + g * (ρ′ᵏ + ρ′ᵏ⁻) / 2) +
                    dˢ⁻ * (∂z_w⁺ - ∂z_w⁻) * Δz⁻¹ᶠ -
                    abs(δτˢ⁻) * sponge_damping(i, j, k, grid, sponge) * wᵏ
                # With an added mass: plus κ δτᵐ⁺ times the initial pressure force
                f[i, j, k] = with_added_mass_force(fᵏ, added_mass_ratio(i, j, k, grid, added_mass), δτᵐ⁺ * qᵈ * ∂z_p′)
            end

            ρ′★[i, j, k] = ρ★
            ρθ′★[i, j, k] = ρθ★
            ρθ′ˢ⁻[i, j, k] = ρθ′ᵏ # stash the initial (ρθ)′ for the divergence damping
            avg.u[i, j, k] += ρu′[i, j, k]
            avg.v[i, j, k] += ρv′[i, j, k]

            ρ′ᵏ⁻ = ρ′ᵏ
            p′ᵏ⁻ = p′ᵏ
            ∂z_w⁻ = ∂z_w⁺
            F⁻ = F⁺
            θF⁻ = θF⁺
            wᵏ = wᵏ⁺
        end

        #####
        ##### Downward: (ρθ)′★, the new half of f, and its elimination
        #####

        ρ★⁺ = zero(grid)
        p★⁺ = zero(grid)
        φ = zero(grid)
        χ = zero(grid)

        for k = Nz:-1:1
            ρ★ = ρ′★[i, j, k]
            ρθ★ = ρθ′★[i, j, k]
            if k ≤ advection_top
                χ = substitute_implicit_advection(i, j, k, grid, advection_factors, ρθ★, χ)
                ρθ★ = χ + θᴸ[i, j, k] * ρ★
                ρθ′★[i, j, k] = ρθ★
            end
            p★ = Cᴸ[i, j, k] * ρθ★

            if k < Nz
                qᵈ = AtmosphereModels.dynamics_mass_fractionᶜᶜᶠ(i, j, k+1, grid, dynamics)
                ∂z_p★ = (p★⁺ - p★) * inverse_face_spacing(i, j, k+1, grid, ς)
                fᵏ = f[i, j, k+1] - δτᵐ⁺ * qᵈ * (∂z_p★ + g * (ρ★⁺ + ρ★) / 2)
                # With an added mass: less κ δτᵐ⁺ times the predictor's pressure force
                fᵏ = with_added_mass_force(fᵏ, added_mass_ratio(i, j, k+1, grid, added_mass), - δτᵐ⁺ * qᵈ * ∂z_p★)
                φ = fᵏ * β⁻¹[i, j, k+1] - β⁻¹c[i, j, k+1] * φ
                ρw′[i, j, k+1] = φ
            end

            ρ★⁺ = ρ★
            p★⁺ = p★
        end

        #####
        ##### Upward: (ρw)′ and the recovery
        #####

        # The bottom and top faces are pinned to zero.
        wᵏ = zero(grid)
        θw⁻ = zero(grid)
        ρw′[i, j, 1] = wᵏ
        δp′⁻ = zero(grid)

        for k = 1:Nz
            wᵏ⁺ = zero(grid)
            if k < Nz
                wᵏ⁺ = ρw′[i, j, k+1] - γ[i, j, k+1] * wᵏ
                store_column_flux!(ρw′, avg.w, i, j, k+1, added_mass, wᵏ⁺)
            end
            θw⁺ = ℑbzᵃᵃᶠ(i, j, k+1, grid, θᴸ) * wᵏ⁺
            δτ_Δz = δτᵐ⁺ * inverse_center_spacing(i, j, k, grid, ς)
            ρ′[i, j, k]  = ρ′★[i, j, k]  - δτ_Δz * (wᵏ⁺ - wᵏ)
            ρθ′ᵐ⁺ = ρθ′★[i, j, k] - δτ_Δz * (θw⁺ - θw⁻)
            # With an added mass the face below, whose two cells are now recovered, takes its Cartesian momentum
            δp′⁻ = store_column_momentum!(ρw′, avg.w, i, j, k, grid, added_mass, dynamics, ς, δτᵐ⁺, wᵏ,
                                          δp′⁻, Cᴸ, ρθ′, ρθ′ᵐ⁺)
            ρθ′[i, j, k] = ρθ′ᵐ⁺
            wᵏ = wᵏ⁺
            θw⁻ = θw⁺
        end
    end

    return nothing
end

# The solution of the interior face k: (ρw)′ and its share of the transport average. With an added
# mass it is the flux through the face, and both are stored once the cells of the face are recovered.
@inline function store_column_flux!(ρw′, Σρw′, i, j, k, ::Nothing, wᵏ)
    @inbounds begin
        ρw′[i, j, k] = wᵏ
        Σρw′[i, j, k] += wᵏ
    end
    return nothing
end

@inline store_column_flux!(ρw′, Σρw′, i, j, k, added_mass, Fᵏ) = nothing

@inline store_column_momentum!(ρw′, Σρw′, i, j, k, grid, ::Nothing, dynamics, ς, δτᵐ⁺, Fᵏ, δp′⁻, Cᴸ, ρθ′, ρθ′ᵐ⁺) = δp′⁻

# The Cartesian momentum of the face below cell k from its flux `Fᵏ` and the pressure changes of the
# cells k − 1 (`δp′⁻`) and k, as `recover_vertical_momentum!`. Called before the new (ρθ)′ of cell k,
# `ρθ′ᵐ⁺`, is stored; returns the pressure change of cell k.
@inline function store_column_momentum!(ρw′, Σρw′, i, j, k, grid, added_mass, dynamics, ς, δτᵐ⁺, Fᵏ,
                                        δp′⁻, Cᴸ, ρθ′, ρθ′ᵐ⁺)
    @inbounds δp′ = Cᴸ[i, j, k] * (ρθ′ᵐ⁺ - ρθ′[i, j, k])
    if k > 1
        κ = added_mass_ratio(i, j, k, grid, added_mass)
        qᵈ = AtmosphereModels.dynamics_mass_fractionᶜᶜᶠ(i, j, k, grid, dynamics)
        δw = added_mass_momentum(κ, δτᵐ⁺, qᵈ, inverse_face_spacing(i, j, k, grid, ς), δp′⁻, δp′)
        @inbounds begin
            ρw′[i, j, k] = Fᵏ + δw
            Σρw′[i, j, k] += Fᵏ + added_mass.explicit_weight * δw
        end
    end
    return δp′
end

# A = U L of the (ρw)′ system, from the lid down: with row k reading aᵏ⁻¹ wᵏ⁻¹ + bᵏ wᵏ + cᵏ wᵏ⁺¹ = fᵏ,
#
#   βᵏ = bᵏ − cᵏ γᵏ⁺¹,   γᵏ = aᵏ⁻¹ / βᵏ,   φᵏ = (fᵏ − cᵏ φᵏ⁺¹) / βᵏ,   wᵏ = φᵏ − γᵏ wᵏ⁻¹.
#
# 1/β and c/β take the place of the pivots and the lower diagonal of the solver's own factorization,
# and γ that of its elimination ratios.
#
# The coefficients are those of `get_coefficient` for `AcousticTridiagEntry`, with what two faces or two
# diagonals share evaluated once.
@kernel function _factor_vertical_solver_from_lid!(β⁻¹, β⁻¹c, γ, grid, θᴸ, Cᴸ, g, δτᵐ⁺, dᵐ⁺, sponge,
                                                   dynamics, added_mass)
    i, j = @index(Global, NTuple)
    Nz = size(grid, 3)
    ς = inverse_stretching(i, j, grid)
    # under its own name: a CPU kernel keeps the value of a reassigned argument for its next column
    column_mass = column_added_mass(i, j, grid, added_mass)
    δτ² = δτᵐ⁺^2

    @inbounds begin
        # Of the cell above the face and of the face itself
        Δz⁻¹⁺ = inverse_center_spacing(i, j, Nz, grid, ς)
        C⁺ = Cᴸ[i, j, Nz]
        θ⁺ = zero(grid)
        θᵏ = ℑbzᵃᵃᶠ(i, j, Nz, grid, θᴸ)
        γ⁺ = zero(grid)

        for k = Nz:-1:2
            Δz⁻¹ᶠ = inverse_face_spacing(i, j, k, grid, ς)
            Δz⁻¹⁻ = inverse_center_spacing(i, j, k-1, grid, ς)
            C⁻ = Cᴸ[i, j, k-1]
            θ⁻ = ℑbzᵃᵃᶠ(i, j, k-1, grid, θᴸ)
            qᵈ = AtmosphereModels.dynamics_mass_fractionᶜᶜᶠ(i, j, k, grid, dynamics)
            κ = added_mass_ratio(i, j, k, grid, column_mass)

            # Pressure, buoyancy and damping through the cells above and below the face
            P⁺ = with_added_mass(δτ² * C⁺ * Δz⁻¹⁺ * Δz⁻¹ᶠ, κ)
            P⁻ = with_added_mass(δτ² * C⁻ * Δz⁻¹⁻ * Δz⁻¹ᶠ, κ)
            B⁺ = δτ² * g * Δz⁻¹⁺ / 2
            B⁻ = δτ² * g * Δz⁻¹⁻ / 2
            D⁺ = dᵐ⁺ * Δz⁻¹⁺ * Δz⁻¹ᶠ
            D⁻ = dᵐ⁺ * Δz⁻¹⁻ * Δz⁻¹ᶠ

            # The lid above face Nz has no momentum
            cᵏ = k < Nz ? - qᵈ * (P⁺ * θ⁺ + B⁺) - D⁺ : zero(grid)
            aᵏ⁻ = - qᵈ * (P⁻ * θ⁻ - B⁻) - D⁻
            bᵏ = 1 + qᵈ * (θᵏ * (P⁺ + P⁻) + B⁺ - B⁻) + D⁺ + D⁻ + sponge_term_diag(i, j, k, grid, sponge, δτᵐ⁺)

            r = 1 / (bᵏ - cᵏ * γ⁺)
            γ⁺ = aᵏ⁻ * r
            β⁻¹[i, j, k] = r
            β⁻¹c[i, j, k] = cᵏ * r
            γ[i, j, k] = γ⁺

            Δz⁻¹⁺ = Δz⁻¹⁻
            C⁺ = C⁻
            θ⁺ = θᵏ
            θᵏ = θ⁻
        end
    end
end

function factor_vertical_system!(vertical_update::ThreeSweepColumn, solver, args...)
    grid = solver.grid
    launch_columns!(vertical_update.launch, grid, _factor_vertical_solver_from_lid!,
                    solver.factors.β, solver.factors.a, solver.t, grid, args...)
    return nothing
end

# The system of the implicit vertical advection, from the ground up, with the coefficients of Oceananigans'
# `implicit_advection_diagonal` and its neighbors for a field at cell centers: first-order upwind with
# the part wⁱ of the vertical velocity that the explicit advection leaves out. What crosses a face
# enters the rows of the two cells it separates and is evaluated once. No flux crosses the end faces.
@kernel function _factor_implicit_advection_from_ground!(β, a, t, grid, advection, w, ρ, Δτ)
    i, j = @index(Global, NTuple)
    Nz = size(grid, 3)
    scheme = vertical_scheme(advection)
    td = time_discretization(scheme)
    ς = inverse_stretching(i, j, grid)

    @inbounds begin
        ρᵏ = ρ[i, j, 1]
        ρ⁻ = ρᵏ
        ρwⁱ⁻ = zero(grid) # through the face below cell k
        c⁻ = zero(grid)   # the entry of cell k in the row of the cell below
        β⁻ = one(grid)
        top = 0

        for k = 1:Nz
            ρ⁺ = k < Nz ? ρ[i, j, k+1] : ρᵏ
            ρwⁱ⁺ = k < Nz ? (ρᵏ + ρ⁺) / 2 * implicit_vertical_velocityᶜᶜᶠ(i, j, k+1, grid, scheme, td, w) : zero(grid)
            Δτ_Δz = Δτ * inverse_center_spacing(i, j, k, grid, ς)

            aᵏ⁻ = - Δτ_Δz * max(0, ρwⁱ⁻) / ρ⁻
            tᵏ = c⁻ / β⁻
            β⁻ = 1 + Δτ_Δz * (max(0, ρwⁱ⁺) - min(0, ρwⁱ⁻)) / ρᵏ - aᵏ⁻ * tᵏ
            c⁻ = Δτ_Δz * min(0, ρwⁱ⁺) / ρ⁺

            β[i, j, k] = β⁻
            if k > 1
                a[i, j, k-1] = aᵏ⁻
                t[i, j, k] = tᵏ
            end

            top = ifelse(ρwⁱ⁻ == 0, top, k)
            ρ⁻ = ρᵏ
            ρᵏ = ρ⁺
            ρwⁱ⁻ = ρwⁱ⁺
        end

        t[i, j, 1] = top # see `implicit_advection_top`
    end
end

function factor_implicit_advection_system!(vertical_update::ThreeSweepColumn, model, substepper, advection, Δτ)
    grid = model.grid
    solver = substepper.implicit_advection_solver
    launch_columns!(vertical_update.launch, grid, _factor_implicit_advection_from_ground!,
                    solver.factors.β, solver.factors.a, solver.t,
                    grid, advection, substepper.vertical_velocity_cache, substepper.density_cache, Δτ)
    return nothing
end

function advance_acoustic_columns!(vertical_update::ThreeSweepColumn, substepper, model, stage, advection)
    @apply_regionally launch_three_sweep_column!(vertical_update, substepper, model, stage, advection)
    return nothing
end

function launch_three_sweep_column!(vertical_update, substepper, model, stage, advection)
    grid = model.grid
    FT = eltype(grid)
    g = convert(FT, model.thermodynamic_constants.gravitational_acceleration)
    _, dˢ⁻ = implicit_damping_factors(substepper.damping, FT(substepper.forward_weight), grid, FT)
    solver = substepper.vertical_solver

    factors = implicit_advection_factors(substepper, advection)
    shares_layout = columns_share_layout(substepper, model, stage, factors)
    kernel! = shares_layout ? _three_sweep_shared_layout_column! : _three_sweep_acoustic_column!

    launch_columns!(vertical_update.launch, grid, kernel!,
                    substepper.momentum_perturbation.w,
                    substepper.density_perturbation,
                    substepper.density_potential_temperature_perturbation,
                    substepper.momentum_perturbation.u,
                    substepper.momentum_perturbation.v,
                    substepper.density_predictor,
                    substepper.density_potential_temperature_predictor,
                    substepper.previous_density_potential_temperature_perturbation,
                    substepper.time_averaged_velocities,
                    substepper.vertical_solver_source_term,
                    solver.factors.β, solver.factors.a, solver.t,
                    factors,
                    grid, model.dynamics, stage.Δτ, stage.δτᵐ⁺, stage.δτˢ⁻,
                    substepper.linearization_pressure_coefficient,
                    substepper.linearization_potential_temperature,
                    g, dˢ⁻,
                    model.timestepper.Gⁿ.ρᵈ, stage.Gˢρᵡ,
                    substepper.thermodynamic_tendency_factor,
                    substepper.vertical_momentum_tendency_factor,
                    substepper.slow_vertical_momentum_tendency,
                    substepper.sponge,
                    substepper.added_mass)
    return nothing
end

column_terrain_shares_layout(dynamics, center, xface, yface) = true

function columns_share_layout(substepper, model, stage, factors)
    center = substepper.density_perturbation
    xface = substepper.momentum_perturbation.u
    yface = substepper.momentum_perturbation.v
    avg = substepper.time_averaged_velocities
    solver = substepper.vertical_solver
    advection_factors = isnothing(factors) ? () : values(factors)

    return have_same_layout(center, substepper.momentum_perturbation.w,
                            substepper.density_potential_temperature_perturbation,
                            substepper.density_predictor,
                            substepper.density_potential_temperature_predictor,
                            substepper.previous_density_potential_temperature_perturbation,
                            avg.w, substepper.vertical_solver_source_term,
                            substepper.linearization_pressure_coefficient,
                            substepper.linearization_potential_temperature,
                            model.timestepper.Gⁿ.ρᵈ, stage.Gˢρᵡ,
                            substepper.slow_vertical_momentum_tendency) &&
           have_same_layout(xface, avg.u) && have_same_layout(yface, avg.v) &&
           have_same_layout(solver.factors.β, solver.factors.a, solver.t, advection_factors...) &&
           column_terrain_shares_layout(model.dynamics, center, xface, yface)
end
