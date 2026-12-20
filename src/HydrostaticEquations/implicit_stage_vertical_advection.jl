#####
##### Adaptive implicit vertical advection of the potential temperature and of the velocities in a convex stage
#####
#
# The scalars of a convex stage are transported once, by the mass flux of the stage, and their vertical
# transport is split into an explicit and an implicit part where the donor Courant number of the forward
# Euler step of the stage exceeds the cfl of their scheme (`moist_stage_scalar_transport.jl`). The
# potential temperature density and the velocities are advanced by the gravity-wave substeps instead, with
# a slow tendency that holds their vertical advection by the mass flux ρw of the state the stage starts
# from, explicitly. Their stage has the same convex form, for a tableau with `convex_scalar_stages`:
#
#   ψⁱ = (1 - w) ψ⁰ + w [ψⁱ⁻¹ + Δtᵉ (slow tendency + substeps / Δtˢ)] ,     Δtᵉ = Δtˢ / w ,
#
# so the same split applies once the substeps of the stage are over, to the forward Euler result
# R = ψ⁰ + (ψˣ - ψ⁰) / w of the explicit stage ψˣ, in the way of the implicit-explicit vertical advection of
# Wicker and Skamarock (2020). With s ∈ (0, 1] the explicit fraction of the mass flux through a z-face,
#
#   s = min(1, cfl / max(Ĉ, C)) ,   Ĉ = |ρŵ| Δtᵉ / μ_donor ,   C = |ρw| Δtᵉ / μ_donor ,
#
# for the mass flux ρŵ of the stage (`compute_stage_transport_velocities!`), the mass flux ρw of the state
# the stage starts from and the layer mass μ = Δp / g at the start of the stage:
#
#   1. the fraction 1 - s of the explicit vertical flux that the stage applied is taken out of R. It is
#      evaluated with the operators that applied it, on the state the stage starts from, which the model
#      still holds: for the potential temperature
#
#        Fᵉ = (1 - s) [ρw θ̂ + (ρŵ - ρw) θᶠᴸ] ,
#
#      with θ̂ the reconstruction of the scheme of ρθ (the slow tendency) and θᶠᴸ the interface value of the
#      frozen potential temperature that the substeps carry with the perturbation mass flux ρŵ - ρw; for a
#      velocity, the vertical advection of its slow tendency with the mass flux (1 - s) ρw;
#   2. the same fraction of the mass flux is applied implicitly, first-order upwind and backward Euler over
#      Δtᵉ, with one tridiagonal solve per column:
#
#        μᴱₖ θₖ + Δtᵉ (Φₖ₊₁ - Φₖ) = Rₖ + Δtᵉ (Fᵉₖ₊₁ - Fᵉₖ) ,     Φₖ = (1 - sₖ) ρŵₖ θ_donor(k) ,
#
#      for the potential temperature, in the mass per unit area M = μ θ, with μᴱ the layer mass at the end of
#      the forward Euler step, and
#
#        mₖ uₖ + Δtᵉ [a⁺ₖ (uₖ - uₖ₋₁) + a⁻ₖ₊₁ (uₖ - uₖ₊₁)] = mₖ (Rₖ + Δtᵉ Vₖ) ,     a = (1 - s) ρw at the u point ,
#
#      for a velocity, in advective form on the mass m of its cell: a⁺ and a⁻ are the upward and the
#      downward parts of a, and V the vertical advection taken out.
#
# Both fluxes of the potential temperature are differences of face fluxes that vanish at the ground and at
# the model top, so the content of ρθ of a column is that of the explicit stage to rounding. The matrices
# are M-matrices at any Courant number of the implicit part (the first by columns, with sums μᴱ > 0; the
# second by rows, with sums m > 0): the solves need no pivoting, a uniform potential temperature or
# velocity stays uniform, and the velocity of the implicit step lies within the range of its right-hand
# side. Where s = 1 on every face of a column nothing is solved, and the column is left bitwise as the
# explicit stage left it. The implicit part is first order in space and in time: it is diffusive where it
# acts, and it acts only where the explicit transport would exceed the cfl.
#
# What stays explicit: the horizontal advection, the expansion work of moist air (a source that reads ρw,
# not a transport), and the fraction s of the vertical advection, whose donor Courant number is at most cfl.

# The scheme of the vertical advection of the velocities
@inline stage_vertical_momentum_scheme(advection) = advection
@inline stage_vertical_momentum_scheme(advection::VectorInvariant) = advection.vertical_advection_scheme
@inline stage_vertical_momentum_scheme(advection::FluxFormAdvection) = advection.z

# Scratch of the split, one set per grid, as `stage_aiva_fields`: the explicit fraction s on the z-faces, the
# implicit part (1 - s) ρw of the mass flux of the state (its halos are filled for the velocity points), and
# the coefficients of the tridiagonal solves.
# TODO: hold these in the GravityWaveSubstepper rather than in a cache keyed by grid.
const stage_dynamics_aiva_scratch = IdDict{Any, Any}()
stage_dynamics_aiva_fields(grid) = get!(() -> (s = ZFaceField(grid), ρw = ZFaceField(grid), γ = CenterField(grid)),
                                        stage_dynamics_aiva_scratch, grid)

@inline donor_courant_number(i, j, k, grid, F, Δtᵉ, Nz) =
    abs(F) * Δtᵉ / previous_layer_mass(i, j, clamp(ifelse(F > 0, k - 1, k), 1, Nz), grid)

# s and (1 - s) ρw on the z-faces of a column. The mass fluxes vanish on the ground and at the model top,
# where s = 1.
@kernel function _split_stage_dynamics_mass_flux!(s, ρwⁱ, grid, ρŵ, ρw, Δtᵉ, cfl)
    i, j = @index(Global, NTuple)
    Nz = size(grid, 3)
    @inbounds for k in 1:Nz+1
        F̂ = ρŵ[i, j, k]
        F = ρw[i, j, k]
        C = max(donor_courant_number(i, j, k, grid, F̂, Δtᵉ, Nz), donor_courant_number(i, j, k, grid, F, Δtᵉ, Nz))
        sₖ = ifelse(C > cfl, cfl / C, one(C))
        s[i, j, k] = sₖ
        ρwⁱ[i, j, k] = (1 - sₖ) * F
    end
end

#####
##### Potential temperature
#####

# The fraction 1 - s of the vertical flux of potential temperature that the explicit stage applied through
# the z-face `k`, per unit area and unit time: that of the slow tendency, with the mass flux of the state, and
# that of the substeps, with the perturbation mass flux and the frozen potential temperature
@inline function implicit_fraction_of_explicit_potential_temperature_flux(i, j, k, grid, advection, s, ρŵ, ρw,
                                                                         θ, Π, Πᶠ, θᴸ, Πᴸ, Πᶠᴸ)
    slow = vertical_potential_temperature_flux(i, j, k, grid, advection, ρw, θ, Π, Πᶠ) / Azᶜᶜᶠ(i, j, k, grid)
    fast = @inbounds (ρŵ[i, j, k] - ρw[i, j, k]) * interface_potential_temperature(i, j, k, grid, θᴸ, Πᴸ, Πᶠᴸ)
    return @inbounds (1 - s[i, j, k]) * (slow + fast)
end

# `ρθ′` holds the increment of the explicit stage per unit volume, which `set_substepped_scalar_sum!` reads
# with the depth of the cell at the start of the stage, and is left holding that of the implicit one.
# `M⁰` is the mass of ρθ per unit area at the start of the time step.
@kernel function _implicit_stage_potential_temperature_advection!(ρθ′, γ, grid, advection, M⁰, ρ, û, v̂, ρŵ, ρw, s,
                                                                  θ, Π, Πᶠ, θᴸ, Πᴸ, Πᶠᴸ, weight, Δtᵉ)
    i, j = @index(Global, NTuple)
    Nz = size(grid, 3)

    @inbounds begin
        active = false
        for k in 2:Nz
            active |= s[i, j, k] < 1
        end

        if active
            # Forward sweep of the tridiagonal system, with ρθ′ holding the solution θ of the layers below
            β = one(Δtᵉ)
            Fᵉ⁻ = zero(Δtᵉ)   # through the lower face of the layer: nothing through the ground
            for k in 1:Nz
                μᴱ = previous_layer_mass(i, j, k, grid) -
                     Δtᵉ * (horizontal_mass_flux_divergence(i, j, k, grid, ρ, û, v̂) + ρŵ[i, j, k+1] - ρŵ[i, j, k])
                Fᵉ⁺ = ifelse(k == Nz, zero(Δtᵉ),
                             implicit_fraction_of_explicit_potential_temperature_flux(i, j, min(k + 1, Nz), grid, advection,
                                                                                      s, ρŵ, ρw, θ, Π, Πᶠ, θᴸ, Πᴸ, Πᶠᴸ))
                R = M⁰[i, j, k] + layer_mass_tendency(i, j, k, grid, ρθ′[i, j, k]) / weight + Δtᵉ * (Fᵉ⁺ - Fᵉ⁻)
                Fᵉ⁻ = Fᵉ⁺

                a⁻ = (1 - s[i, j, k]) * ρŵ[i, j, k]       # through the lower face
                a⁺ = (1 - s[i, j, k+1]) * ρŵ[i, j, k+1]   # through the upper face
                lower = - Δtᵉ * max(a⁻, 0)                # θ of the layer below enters with upward flow
                diagonal = μᴱ + Δtᵉ * max(a⁺, 0) + Δtᵉ * max(-a⁻, 0)
                if k == 1
                    β = diagonal
                    ρθ′[i, j, k] = R / β
                else
                    upper_previous = - Δtᵉ * max(-a⁻, 0)  # the upper coefficient of row k - 1
                    γ[i, j, k] = upper_previous / β
                    β = diagonal - lower * γ[i, j, k]
                    ρθ′[i, j, k] = (R - lower * ρθ′[i, j, k-1]) / β
                end
            end

            for k in Nz-1:-1:1
                ρθ′[i, j, k] -= γ[i, j, k+1] * ρθ′[i, j, k+1]
            end

            # Back to the increment of the stage: Mⁱ = (1 - w) M⁰ + w μᴱ θ = M⁰ + Δz⁻ ρθ′
            for k in 1:Nz
                μᴱ = previous_layer_mass(i, j, k, grid) -
                     Δtᵉ * (horizontal_mass_flux_divergence(i, j, k, grid, ρ, û, v̂) + ρŵ[i, j, k+1] - ρŵ[i, j, k])
                Δz⁻ = layer_mass_tendency(i, j, k, grid, one(Δtᵉ))
                ρθ′[i, j, k] = weight * (μᴱ * ρθ′[i, j, k] - M⁰[i, j, k]) / Δz⁻
            end
        end
    end
end

#####
##### Velocities
#####

# `u′` holds the increment of the explicit stage and is left holding that of the implicit one; `u` is the
# velocity of the state the stage starts from and `u⁰` that of the start of the time step. `scheme` is the
# explicit scheme of the vertical advection of the slow tendency, which is taken out with the implicit part
# `ρwⁱ` of the mass flux by the operator that applied it.
@kernel function _implicit_stage_vertical_advection_u!(u′, γ, grid, scheme, ρ, ρwⁱ, u, u⁰, weight, Δtᵉ)
    i, j = @index(Global, NTuple)
    Nz = size(grid, 3)

    @inbounds begin
        active = false
        for k in 2:Nz
            active |= x_vertical_mass_flux(i, j, k, grid, ρwⁱ) != 0
        end

        if active
            β = one(Δtᵉ)
            upper = zero(Δtᵉ)   # the upper coefficient of the row below
            for k in 1:Nz
                m = x_velocity_cell_mass(i, j, k, grid, ρ)
                a⁻ = x_vertical_mass_flux(i, j, k, grid, ρwⁱ)     # through the lower face, kg s⁻¹
                a⁺ = x_vertical_mass_flux(i, j, k+1, grid, ρwⁱ)   # through the upper face
                R = u⁰[i, j, k] + u′[i, j, k] / weight + Δtᵉ * vertical_advection_u(i, j, k, grid, scheme, ρ, ρwⁱ, u)

                lower = - Δtᵉ * max(a⁻, 0) / m          # the velocity below enters with upward flow
                next_upper = - Δtᵉ * max(-a⁺, 0) / m    # the velocity above enters with downward flow
                diagonal = 1 - lower - next_upper
                if k == 1
                    β = diagonal
                    u′[i, j, k] = R / β
                else
                    γ[i, j, k] = upper / β
                    β = diagonal - lower * γ[i, j, k]
                    u′[i, j, k] = (R - lower * u′[i, j, k-1]) / β
                end
                upper = next_upper
            end

            for k in Nz-1:-1:1
                u′[i, j, k] -= γ[i, j, k+1] * u′[i, j, k+1]
            end

            for k in 1:Nz
                u′[i, j, k] = weight * (u′[i, j, k] - u⁰[i, j, k])
            end
        end
    end
end

@kernel function _implicit_stage_vertical_advection_v!(v′, γ, grid, scheme, ρ, ρwⁱ, v, v⁰, weight, Δtᵉ)
    i, j = @index(Global, NTuple)
    Nz = size(grid, 3)

    @inbounds begin
        active = false
        for k in 2:Nz
            active |= y_vertical_mass_flux(i, j, k, grid, ρwⁱ) != 0
        end

        if active
            β = one(Δtᵉ)
            upper = zero(Δtᵉ)
            for k in 1:Nz
                m = y_velocity_cell_mass(i, j, k, grid, ρ)
                a⁻ = y_vertical_mass_flux(i, j, k, grid, ρwⁱ)
                a⁺ = y_vertical_mass_flux(i, j, k+1, grid, ρwⁱ)
                R = v⁰[i, j, k] + v′[i, j, k] / weight + Δtᵉ * vertical_advection_v(i, j, k, grid, scheme, ρ, ρwⁱ, v)

                lower = - Δtᵉ * max(a⁻, 0) / m
                next_upper = - Δtᵉ * max(-a⁺, 0) / m
                diagonal = 1 - lower - next_upper
                if k == 1
                    β = diagonal
                    v′[i, j, k] = R / β
                else
                    γ[i, j, k] = upper / β
                    β = diagonal - lower * γ[i, j, k]
                    v′[i, j, k] = (R - lower * v′[i, j, k-1]) / β
                end
                upper = next_upper
            end

            for k in Nz-1:-1:1
                v′[i, j, k] -= γ[i, j, k+1] * v′[i, j, k+1]
            end

            for k in 1:Nz
                v′[i, j, k] = weight * (v′[i, j, k] - v⁰[i, j, k])
            end
        end
    end
end

#####
##### The implicit part of a stage
#####

function launch_stage_dynamics_split!(scratch, model, substepper, Δtᵉ, cfl)
    grid = model.grid
    FT = eltype(grid)
    launch!(grid.architecture, grid, :xy, _split_stage_dynamics_mass_flux!, scratch.s, scratch.ρw, grid,
            substepper.integrated_velocities.ρw, model.dynamics.vertical_mass_flux, convert(FT, Δtᵉ), convert(FT, cfl))
    return nothing
end

function launch_implicit_potential_temperature_stage!(scratch, model, substepper, M⁰, θ, weight, Δtᵉ)
    grid = model.grid
    FT = eltype(grid)
    dynamics = model.dynamics
    linearization = substepper.linearization
    ∫𝐮′ = substepper.integrated_velocities

    launch!(grid.architecture, grid, :xy, _implicit_stage_potential_temperature_advection!,
            substepper.perturbations.ρθ, scratch.γ, grid, model.advection.ρθ, M⁰, dynamics.density,
            ∫𝐮′.u, ∫𝐮′.v, ∫𝐮′.ρw, dynamics.vertical_mass_flux, scratch.s,
            θ, dynamics.exner_function, dynamics.interface_exner_function,
            linearization.θ, linearization.Π, linearization.Πᶠ, convert(FT, weight), convert(FT, Δtᵉ))

    return nothing
end

function launch_implicit_velocity_stage!(scratch, model, substepper, u, v, u⁰, v⁰, weight, Δtᵉ)
    grid = model.grid
    arch = grid.architecture
    FT = eltype(grid)
    scheme = stage_explicit_advection(stage_vertical_momentum_scheme(model.advection.momentum))
    ρ = model.dynamics.density
    u′ = substepper.perturbations.u
    v′ = substepper.perturbations.v

    launch!(arch, grid, :xy, _implicit_stage_vertical_advection_u!,
            u′, scratch.γ, grid, scheme, ρ, scratch.ρw, u, u⁰, convert(FT, weight), convert(FT, Δtᵉ))

    launch!(arch, grid, :xy, _implicit_stage_vertical_advection_v!,
            v′, scratch.γ, grid, scheme, ρ, scratch.ρw, v, v⁰, convert(FT, weight), convert(FT, Δtᵉ))

    return nothing
end

# The smaller of two cfl, either of which may be nothing
smaller_cfl(::Nothing, ::Nothing) = nothing
smaller_cfl(a, ::Nothing) = a
smaller_cfl(::Nothing, b) = b
smaller_cfl(a, b) = min(a, b)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Apply the implicit part of the adaptive implicit vertical advection of the potential temperature density
and of the velocities of `model` to the convex stage that the substeps of `substepper` have just integrated:
a stage of weight `weight` that holds a forward Euler step of length `Δtᵉ`, with `U⁰` the state at the start
of the time step in the units of the stages. `model` must hold the state the stage started from, and
`substepper` the increments of the stage in its perturbations and the velocities of
[`compute_stage_transport_velocities!`](@ref) in its integrated velocities. The increments of the potential
temperature density and of the velocities are corrected in place; the halos of the latter are filled.

The potential temperature is treated when the scheme of `ρθ` has an adaptive implicit vertical
discretization, and the velocities when the vertical scheme of the momentum advection has one; the explicit
fraction of both follows from the smaller of the two cfl. Without either nothing is done.
"""
function advance_dynamics_with_implicit_vertical_advection!(substepper::GravityWaveSubstepper, model, U⁰, weight, Δtᵉ)
    grid = model.grid
    scalar_cfl = haskey(model.advection, :ρθ) ? stage_vertical_implicit_cfl(model.advection.ρθ) : nothing
    velocity_cfl = stage_vertical_implicit_cfl(stage_vertical_momentum_scheme(model.advection.momentum))
    cfl = smaller_cfl(scalar_cfl, velocity_cfl)
    isnothing(cfl) && return nothing

    has_pressure_levels(grid) ||
        throw(ArgumentError("The adaptive implicit vertical advection of the convex stages requires a PressureLevelGrid."))

    scratch = stage_dynamics_aiva_fields(grid)
    @apply_regionally launch_stage_dynamics_split!(scratch, model, substepper, Δtᵉ, cfl)

    if !isnothing(scalar_cfl)
        θ = model.formulation.potential_temperature
        @apply_regionally launch_implicit_potential_temperature_stage!(scratch, model, substepper, U⁰.ρθ, θ, weight, Δtᵉ)
    end

    if !isnothing(velocity_cfl)
        # The velocity points read the implicit part of the mass flux in the columns on either side
        fill_scalar_halos!(grid, (scratch.ρw,))
        u, v, _ = model.velocities
        @apply_regionally launch_implicit_velocity_stage!(scratch, model, substepper, u, v, U⁰.u, U⁰.v, weight, Δtᵉ)

        # The increments are read across columns by the fast part of the next slow tendencies
        fill_halo_regions!((substepper.perturbations.u, substepper.perturbations.v))
    end

    return nothing
end
