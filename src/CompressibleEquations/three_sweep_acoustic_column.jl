#####
##### Three-sweep acoustic column (`ThreeSweepColumn`)
#####
##### Steps B, C and D of a substep as one launch with one thread per column: the predictors with the
##### terrain flux and their implicit vertical advection, the implicit (ρw)′ solve, and the recovery.
##### Where the loop's vertical momentum is Cartesian (`CartesianVerticalMomentum`, or no terrain),
##### the horizontal momentum is the only thing a column reads from its neighbours after Step A, besides
##### the frozen θᴸ, and none of the steps writes either. So a thread can run a column from start to end:
#####
#####   - Upward: the predictors ρ′★, (ρθ)′★ of cell k from the fluxes through its faces, the lower of
#####     which is carried, with the elimination of the implicit advection. The old state is in hand, so
#####     its half of the right-hand side of the (ρw)′ system is formed here and stored, as is the
#####     sum of the horizontal momentum for the transport average.
#####   - Downward: the back substitution of the implicit advection gives (ρθ)′★ of cell k; with that of
#####     the cell above it completes the right-hand side of the face between them, which is eliminated
#####     at once. The (ρw)′ system is therefore factored from the lid down, A = U L
#####     (`factor_vertical_solver!`), where the other column solves factor it from the ground up.
#####   - Upward: the substitution of (ρw)′ and the recovery of ρ′ and (ρθ)′.
#####
##### The equations are those of `SeparateColumnLaunches`; the results agree to rounding.
#####

# What the terrain flux through the z-faces takes from the horizontal momentum of level k, and the
# flux B(ρu′, ρv′) through the interior face k from that of the levels below and above. `B` is
# `terrain_momentum_flux`; here each level is evaluated once for the two faces that share it.
@inline terrain_level_momentum(i, j, k, grid, dynamics, ρu′, ρv′) = nothing
@inline terrain_face_flux(i, j, k, grid, dynamics, ρu′, ρv′, ::Nothing, ::Nothing) = zero(grid)

validate_three_sweep_column(dynamics) = nothing

# The stored factorization of the implicit vertical advection, `nothing` where there is none
implicit_advection_factors(substepper, advection) = nothing

function implicit_advection_factors(substepper, ::AdaptiveImplicitVerticalAdvection)
    solver = substepper.implicit_advection_solver
    return (β = solver.factors.β, a = solver.factors.a, t = solver.t)
end

# The implicit advection acts on (ρθ)′★ − θᴸ ρ′★ (see `implicit_advection_substep!`)
@inline eliminate_implicit_advection(i, j, k, ::Nothing, ρθ′★, θᴸρ′★, χ⁻) = ρθ′★

@inline function eliminate_implicit_advection(i, j, k, factors, ρθ′★, θᴸρ′★, χ⁻)
    @inbounds β = factors.β[i, j, k]
    χ = ρθ′★ - θᴸρ′★
    if k > 1
        @inbounds χ -= factors.a[i, j, k-1] * χ⁻
    end
    return χ / β
end

@inline substitute_implicit_advection(i, j, k, grid, ::Nothing, χ, χ⁺) = χ

@inline function substitute_implicit_advection(i, j, k, grid, factors, χ, χ⁺)
    if k < size(grid, 3)
        @inbounds χ -= factors.t[i, j, k+1] * χ⁺
    end
    return χ
end

@inline recover_advected_density(i, j, k, ::Nothing, χ, θᴸ, ρ′★) = χ
@inline recover_advected_density(i, j, k, factors, χ, θᴸ, ρ′★) = @inbounds χ + θᴸ[i, j, k] * ρ′★

@kernel function _three_sweep_acoustic_column!(ρw′, ρ′, ρθ′, ρu′, ρv′, ρ′★, ρθ′★, ρθ′ˢ⁻, avg, f,
                                               β⁻¹, β⁻¹c, γ, advection_factors,
                                               grid, dynamics, Δτ, δτᵐ⁺, δτˢ⁻, Cᴸ, θᴸ, g, dˢ⁻,
                                               Gˢρ, Gˢρᵡ, fθ, fw, Gˢρw, sponge)
    i, j = @index(Global, NTuple)
    Nz = size(grid, 3)

    @inbounds begin
        #####
        ##### Upward: predictors, elimination of the implicit advection, old half of f
        #####

        ρ′ᵏ⁻ = zero(grid)
        p′ᵏ⁻ = zero(grid)
        ∂z_w⁻ = zero(grid)
        F⁻ = zero(grid)
        θF⁻ = zero(grid)
        χ = zero(grid)
        wᵏ = ρw′[i, j, 1]
        L = terrain_level_momentum(i, j, 1, grid, dynamics, ρu′, ρv′)

        for k = 1:Nz
            Δz⁻¹ᶜ = Δz⁻¹ᶜᶜᶜ(i, j, k, grid)
            wᵏ⁺ = ρw′[i, j, k+1]

            # What crosses the face above in the predictor: the old vertical momentum over δτˢ⁻, less
            # the terrain flux of the advanced horizontal momentum over the whole substep.
            F⁺ = δτˢ⁻ * wᵏ⁺
            if k < Nz
                L⁺ = terrain_level_momentum(i, j, k+1, grid, dynamics, ρu′, ρv′)
                F⁺ -= Δτ * terrain_face_flux(i, j, k+1, grid, dynamics, ρu′, ρv′, L, L⁺)
                L = L⁺
            end
            θF⁺ = ℑbzᵃᵃᶠ(i, j, k+1, grid, θᴸ) * F⁺

            V⁻¹ = V⁻¹ᶜᶜᶜ(i, j, k, grid)
            ∇ʰ_M  = V⁻¹ * (δxTᶜᵃᵃ(i, j, k, grid, Ax_qᶠᶜᶜ, ρu′) + δyTᵃᶜᵃ(i, j, k, grid, Ay_qᶜᶠᶜ, ρv′))
            ∇ʰ_θM = div_xy_ρUθ(i, j, k, grid, θᴸ, ρu′, ρv′)

            ρ′ᵏ = ρ′[i, j, k]
            ρθ′ᵏ = ρθ′[i, j, k]
            ρ★ = ρ′ᵏ + Δτ * (Gˢρ[i, j, k] - ∇ʰ_M) - (F⁺ - F⁻) * Δz⁻¹ᶜ
            ρθ★ = ρθ′ᵏ + Δτ * (fθ * Gˢρᵡ[i, j, k] - ∇ʰ_θM) - (θF⁺ - θF⁻) * Δz⁻¹ᶜ
            χ = eliminate_implicit_advection(i, j, k, advection_factors, ρθ★, θᴸ[i, j, k] * ρ★, χ)

            p′ᵏ = Cᴸ[i, j, k] * ρθ′ᵏ
            ∂z_w⁺ = (wᵏ⁺ - wᵏ) * Δz⁻¹ᶜ
            if k > 1
                Δz⁻¹ᶠ = Δz⁻¹ᶜᶜᶠ(i, j, k, grid)
                qᵈ = AtmosphereModels.dynamics_mass_fractionᶜᶜᶠ(i, j, k, grid, dynamics)
                f[i, j, k] = wᵏ + Δτ * fw * Gˢρw[i, j, k] -
                    δτˢ⁻ * qᵈ * ((p′ᵏ - p′ᵏ⁻) * Δz⁻¹ᶠ + g * (ρ′ᵏ + ρ′ᵏ⁻) / 2) +
                    dˢ⁻ * (∂z_w⁺ - ∂z_w⁻) * Δz⁻¹ᶠ -
                    abs(δτˢ⁻) * sponge_damping(i, j, k, grid, sponge) * wᵏ
            end

            ρ′★[i, j, k] = ρ★
            ρθ′★[i, j, k] = χ
            ρθ′ˢ⁻[i, j, k] = ρθ′ᵏ # stash old (ρθ)′ for the divergence damping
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

        for k = Nz:-1:1
            χ = substitute_implicit_advection(i, j, k, grid, advection_factors, ρθ′★[i, j, k], χ)
            ρ★ = ρ′★[i, j, k]
            ρθ★ = recover_advected_density(i, j, k, advection_factors, χ, θᴸ, ρ★)
            ρθ′★[i, j, k] = ρθ★
            p★ = Cᴸ[i, j, k] * ρθ★

            if k < Nz
                qᵈ = AtmosphereModels.dynamics_mass_fractionᶜᶜᶠ(i, j, k+1, grid, dynamics)
                fᵏ = f[i, j, k+1] - δτᵐ⁺ * qᵈ * ((p★⁺ - p★) * Δz⁻¹ᶜᶜᶠ(i, j, k+1, grid) + g * (ρ★⁺ + ρ★) / 2)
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

        for k = 1:Nz
            wᵏ⁺ = zero(grid)
            if k < Nz
                wᵏ⁺ = ρw′[i, j, k+1] - γ[i, j, k+1] * wᵏ
                ρw′[i, j, k+1] = wᵏ⁺
                avg.w[i, j, k+1] += wᵏ⁺
            end
            θw⁺ = ℑbzᵃᵃᶠ(i, j, k+1, grid, θᴸ) * wᵏ⁺
            δτ_Δz = δτᵐ⁺ * Δz⁻¹ᶜᶜᶜ(i, j, k, grid)
            ρ′[i, j, k]  = ρ′★[i, j, k]  - δτ_Δz * (wᵏ⁺ - wᵏ)
            ρθ′[i, j, k] = ρθ′★[i, j, k] - δτ_Δz * (θw⁺ - θw⁻)
            wᵏ = wᵏ⁺
            θw⁻ = θw⁺
        end
    end
end

# A = U L of the (ρw)′ system, from the lid down: with row k reading aᵏ⁻¹ wᵏ⁻¹ + bᵏ wᵏ + cᵏ wᵏ⁺¹ = fᵏ,
#
#   βᵏ = bᵏ − cᵏ γᵏ⁺¹,   γᵏ = aᵏ⁻¹ / βᵏ,   φᵏ = (fᵏ − cᵏ φᵏ⁺¹) / βᵏ,   wᵏ = φᵏ − γᵏ wᵏ⁻¹.
#
# 1/β and c/β take the place of the pivots and the lower diagonal of the solver's own factorization,
# and γ that of its elimination ratios.
@kernel function _factor_vertical_solver_from_lid!(β⁻¹, β⁻¹c, γ, a, b, c, grid, args)
    i, j = @index(Global, NTuple)
    Nz = size(grid, 3)
    γ⁺ = zero(grid)
    @inbounds for k = Nz:-1:1
        cᵏ = k < Nz ? get_coefficient(i, j, k, grid, c, nothing, ZDirection(), args...) : zero(grid)
        aᵏ⁻ = k > 1 ? get_coefficient(i, j, k-1, grid, a, nothing, ZDirection(), args...) : zero(grid)
        bᵏ = get_coefficient(i, j, k, grid, b, nothing, ZDirection(), args...)
        r = 1 / (bᵏ - cᵏ * γ⁺)
        γ⁺ = aᵏ⁻ * r
        β⁻¹[i, j, k] = r
        β⁻¹c[i, j, k] = cᵏ * r
        γ[i, j, k] = γ⁺
    end
end

function factor_vertical_system!(::ThreeSweepColumn, solver, args...)
    grid = solver.grid
    launch!(architecture(grid), grid, :xy, _factor_vertical_solver_from_lid!,
            solver.factors.β, solver.factors.a, solver.t, solver.a, solver.b, solver.c, grid, args)
    return nothing
end

function advance_acoustic_columns!(column_solve::ThreeSweepColumn, substepper, model, stage, advection)
    validate_three_sweep_column(model.dynamics)
    @apply_regionally launch_three_sweep_column!(column_solve, substepper, model, stage, advection)
    return nothing
end

function launch_three_sweep_column!(column_solve, substepper, model, stage, advection)
    grid = model.grid
    FT = eltype(grid)
    g = convert(FT, model.thermodynamic_constants.gravitational_acceleration)
    _, dˢ⁻ = implicit_damping_factors(substepper.damping, FT(substepper.forward_weight), grid, FT)
    solver = substepper.vertical_solver

    launch_column_sweeps!(column_solve, architecture(grid), grid, _three_sweep_acoustic_column!,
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
                          implicit_advection_factors(substepper, advection),
                          grid, model.dynamics, stage.Δτ, stage.δτᵐ⁺, stage.δτˢ⁻,
                          substepper.linearization_pressure_coefficient,
                          substepper.linearization_potential_temperature,
                          g, dˢ⁻,
                          model.timestepper.Gⁿ.ρᵈ, stage.Gˢρᵡ,
                          substepper.thermodynamic_tendency_factor,
                          substepper.vertical_momentum_tendency_factor,
                          substepper.slow_vertical_momentum_tendency,
                          substepper.sponge)
    return nothing
end
