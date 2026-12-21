#####
##### A stage of MIS3C-exponential with the batched transform
#####
##### The arithmetic of `modal_tendencies!`, `modal_stage!`, the recombination of the stage and its
##### corrections (`add_flux_form_corrections!`, or `add_spectral_corrections!` of the reference), with all
##### the fields of a pass in one analysis and one synthesis, and the modal solve, the vertical-mode
##### products and the recombination each in one kernel. The thermodynamic density and the densities of
##### water take their flux-form corrections in the same passes and in the same kernel.
#####

# c x, or zero where the coefficient is: the registers of the later stages are not yet written
@inline scaled(c, x) = ifelse(c == 0, zero(x), c * x)

# The recombination of stage tendencies and stage increments: Σⱼ bⱼ Gⱼ + Σⱼ aⱼ ΔYⱼ
@inline stage_sum(i, j, k, G, ΔY, b, a) =
    @inbounds scaled(b[1], G[1][i, j, k]) + scaled(b[2], G[2][i, j, k]) + scaled(b[3], G[3][i, j, k]) +
              scaled(a[1], ΔY[1][i, j, k]) + scaled(a[2], ΔY[2][i, j, k])

# The fields of the fast operator that the transforms of the stage take, with the thermodynamic density
# of the formulation as ρχ
gravity_wave_fields(fields, ρχ_name) = (; u = fields.u, v = fields.v, ρχ = fields[ρχ_name], pˢ = fields.pˢ)

# The tendency of the buoyancy m θᵨ that the fast operator acts on: that of the thermodynamic density in
# dry air (no tangent); in moist air its tangent applied to the tendencies of the thermodynamic density,
# of the water and of the surface pressure (`buoyancy_increment`)
@inline stage_buoyancy_tendency(i, j, k, ::Nothing, Gρχ, Gρq, Gpˢ) = Gρχ
@inline stage_buoyancy_tendency(i, j, k, tangent, Gρχ, Gρq, Gpˢ) =
    @inbounds tangent.a[i, j, k] * Gρχ + water_increment(i, j, k, tangent.e, Gρq) + tangent.sᵖ[i, j, k] * Gpˢ

# The gravity-wave tendencies of the stage: stored (those of ρχ as tendencies of its mass per unit
# area on a pressure-level grid), and packed for the analysis as Gu/c, Gv/c, Πⁿ G(ρθᵨ)/ρⁿ and Gpˢ/pˢⁿ.
# Gρq are the tendencies of the stage of the densities of water, already stored in its units.
# The placeholder of the implicit vertical advection in the tendency of the thermodynamic density
# (`add_implicit_flux_placeholders!`), or nothing where the stages leave no flux to the implicit step
@inline implicit_flux_placeholder(i, j, k, grid, ::Nothing) = zero(grid)
@inline implicit_flux_placeholder(i, j, k, grid, placeholder) =
    @inbounds placeholder.ρχ⁰[i, j, k] / placeholder.ρ⁰[i, k] * (placeholder.Wⁱ[i, k+1] - placeholder.Wⁱ[i, k]) / stage_layer_depth(i, j, k, grid)

@kernel function _pack_stage_tendencies!(F, Gᵢ, Gⁿ, grid, coslat, Πⁿ, ρⁿ, pˢⁿ, tangent, Gρq, placeholder)
    i, j, k = @index(Global, NTuple)
    Nz = size(grid, 3)
    @inbounds begin
        c = coslat[i, 1]
        Gu = Gⁿ.u[i, j, k]
        Gv = Gⁿ.v[i, j, k]
        Gρχ = layer_mass_tendency(i, j, k, grid, Gⁿ.ρχ[i, j, k]) - implicit_flux_placeholder(i, j, k, grid, placeholder)
        Gᵢ.u[i, j, k] = Gu
        Gᵢ.v[i, j, k] = Gv
        Gᵢ.ρχ[i, j, k] = Gρχ
        F[i, k] = Gu / c
        F[i, Nz + k] = Gv / c
        Gpˢ = Gⁿ.pˢ[i, j, 1]
        F[i, 2Nz + k] = Πⁿ[i, k] * stage_buoyancy_tendency(i, j, k, tangent, Gρχ, Gρq, Gpˢ) / ρⁿ[i, k]
        if k == 1
            Gᵢ.pˢ[i, j, 1] = Gpˢ
            F[i, 3Nz + 1] = Gpˢ / pˢⁿ[i, 1]
        end
    end
end

# One thread per harmonic and vertical mode: the modal tendencies ĝδ and ĝP of the stage from the
# coefficients S of the packed tendencies, and the exact solve of the stage (`modal_stage!`). Writes
# the modal state (x, y) of the stage and the modal corrections xᶜ and X̃.
@kernel inbounds = true function _modal_stage!(xᵢ, yᵢ, gδᵢ, gPᵢ, xᶜ, X̃, S, previous, tables, c_l, λ, E⁻ᵀ, E⁻¹H̃ᵀ, E⁻¹b̃,
                                               G, coefficients, nharmonics, Nz, radius⁻¹)
    lm, n = @index(Global, NTuple)

    gδ = zero(eltype(S))
    gP = zero(eltype(S))
    for k in 1:Nz
        δ = spectral_divergence(S, S, lm, k, Nz + k, G, nharmonics) * radius⁻¹
        gδ = muladd_complex(E⁻ᵀ[k, n], δ, gδ)
        gP = muladd_complex(E⁻¹H̃ᵀ[k, n], S[lm, 2Nz + k], gP)
    end
    gP = muladd_complex(E⁻¹b̃[1, n], S[lm, 3Nz + 1], gP)
    gδᵢ[lm, n] = gδ
    gPᵢ[lm, n] = gP

    (; α, γ, β, βᵢ, σ, d, τ, Δt) = coefficients
    x₁ = previous[1].x[lm, n]
    y₁ = previous[1].y[lm, n]
    x₂ = previous[2].x[lm, n]
    y₂ = previous[2].y[lm, n]

    x₀ = scaled(α[1], x₁) + scaled(α[2], x₂)
    y₀ = scaled(α[1], y₁) + scaled(α[2], y₂)
    fG = (scaled(γ[1], x₁) + scaled(γ[2], x₂) + scaled(β[1], previous[1].gδ[lm, n]) + scaled(β[2], previous[2].gδ[lm, n]) + βᵢ * gδ) / d
    hG = (scaled(γ[1], y₁) + scaled(γ[2], y₂) + scaled(β[1], previous[1].gP[lm, n]) + scaled(β[2], previous[2].gP[lm, n]) + βᵢ * gP) / d
    Σβx = scaled(σ[1], x₁) + scaled(σ[2], x₂)
    Σβy = scaled(σ[1], y₁) + scaled(σ[2], y₂)

    cₗ = c_l[lm, 1]
    λₙ = λ[1, n]
    f = fG - cₗ * Σβy / d
    h = hG + λₙ * Σβx / d

    C = tables.C[lm, n]
    τφ₁ = tables.τφ₁[lm, n]
    τ²φ₂ = tables.τ²φ₂[lm, n]
    τ³φ₃ = tables.τ³φ₃[lm, n]
    x = C * x₀ + cₗ * τφ₁ * y₀ + τφ₁ * f + cₗ * τ²φ₂ * h
    X = τφ₁ * x₀ + cₗ * τ²φ₂ * y₀ + τ²φ₂ * f + cₗ * τ³φ₃ * h
    y = y₀ + τ * h - λₙ * X

    xᵢ[lm, n] = x
    yᵢ[lm, n] = y
    xᶜ[lm, n] = x - x₀ - τ * fG
    X̃[lm, n] = X - Δt * Σβx
end

# One thread per harmonic and layer: the corrections back in layers, δ̂ᶜ = xᶜ Eᵀ and Î = X̃ Eᵀ, the
# coefficients of the divergent wind of δ̂ᶜ and of the displacement 𝐔ᶜ = ∇ ∇⁻² Î (times cos φ), and Î
@kernel inbounds = true function _layer_corrections!(W, xᶜ, X̃, Eᵀ, G, degrees, lmax, nharmonics, Nz, radius)
    lm, k = @index(Global, NTuple)
    lm⁻ = previous_harmonic(lm, nharmonics)
    lm⁺ = next_harmonic(lm, nharmonics)

    δ⁻ = zero(eltype(W))
    δ = zero(eltype(W))
    δ⁺ = zero(eltype(W))
    I⁻ = zero(eltype(W))
    I = zero(eltype(W))
    I⁺ = zero(eltype(W))
    for n in 1:Nz
        e = Eᵀ[n, k]
        δ⁻ = muladd_complex(e, xᶜ[lm⁻, n], δ⁻)
        δ = muladd_complex(e, xᶜ[lm, n], δ)
        δ⁺ = muladd_complex(e, xᶜ[lm⁺, n], δ⁺)
        I⁻ = muladd_complex(e, X̃[lm⁻, n], I⁻)
        I = muladd_complex(e, X̃[lm, n], I)
        I⁺ = muladd_complex(e, X̃[lm⁺, n], I⁺)
    end

    ζ = zero(eltype(W))
    U, V = velocity_from_vorticity_divergence(ζ, ζ, ζ, δ⁻, δ, δ⁺, lm, G, degrees, lmax)
    Uᶜ, Vᶜ = velocity_from_vorticity_divergence(ζ, ζ, ζ, I⁻, I, I⁺, lm, G, degrees, lmax)
    W[lm, k] = U * radius
    W[lm, Nz + k] = V * radius
    W[lm, 2Nz + k] = Uᶜ * radius
    W[lm, 3Nz + k] = Vᶜ * radius
    W[lm, 4Nz + k] = I
end

#####
##### The corrections in flux form (`add_flux_form_corrections!`)
#####

@inline frozen_layer_mass(i, k, grid, ρ⁰, Δz) = @inbounds ρ⁰[i, k] * Δz[1, k]
@inline frozen_layer_mass(i, k, grid::PressureLevelGrid, ρ⁰, Δz) = @inbounds ρ⁰[i, k]

# From the synthesis X of the layer corrections: the mass flux mⁿ 𝐔ᶜ / cos φ of the correction
# transport, and the flux of every scalar
@kernel function _pack_correction_fluxes!(F, grid, X, coslat⁻¹, ρ⁰, Δz, ρc⁰)
    i, j, k = @index(Global, NTuple)
    Nz = size(grid, 3)
    @inbounds begin
        c⁻¹ = coslat⁻¹[i, 1]
        m = frozen_layer_mass(i, k, grid, ρ⁰, Δz)
        mU = X[i, 2Nz + k] * c⁻¹ * (m * c⁻¹)
        mV = X[i, 3Nz + k] * c⁻¹ * (m * c⁻¹)
        F[i, k] = mU
        F[i, Nz + k] = mV
        pack_transported_fluxes!(F, i, j, k, 2Nz + k, Nz, ρc⁰, (), ρ⁰[i, k], mU, mV)
    end
end

# The fluxes of a further group of scalars, in the columns after `first_column`
@kernel function _pack_scalar_correction_fluxes!(F, grid, X, coslat⁻¹, ρ⁰, Δz, ρc⁰, first_column)
    i, j, k = @index(Global, NTuple)
    Nz = size(grid, 3)
    @inbounds begin
        c⁻¹ = coslat⁻¹[i, 1]
        m = frozen_layer_mass(i, k, grid, ρ⁰, Δz)
        mU = X[i, 2Nz + k] * c⁻¹ * (m * c⁻¹)
        mV = X[i, 3Nz + k] * c⁻¹ * (m * c⁻¹)
        pack_transported_fluxes!(F, i, j, k, first_column + k, Nz, ρc⁰, (), ρ⁰[i, k], mU, mV)
    end
end

# The divergences of the mass flux of the correction and of the flux of every scalar
@kernel inbounds = true function _correction_flux_divergences!(W, S, G, degrees, lmax, nharmonics, Nz, nscalars, radius⁻¹)
    lm, k = @index(Global, NTuple)
    for s in 0:nscalars
        cu = 2s * Nz + k
        W[lm, s * Nz + k] = truncated_divergence(S, lm, cu, cu + Nz, G, degrees, lmax, nharmonics) * radius⁻¹
    end
end

# One thread per column: the mass flux Wᶜ of the correction through the z-faces from its divergence Dᶜ,
# as `_compute_correction_mass_flux!`; the increment and the stage state of the surface pressure, whose
# correction is - g Σₖ Dᶜ; and the increment over the frozen pˢ, for the modal pressure of the stage
@kernel function _apply_correction_mass_flux!(Wᶜ, ΔYᵢ, pˢ, pˢ⁰, G, ΔY, R, grid, B, Dᶜ, pˢⁿ, g, b, a)
    i, j = @index(Global, NTuple)
    Nz = size(grid, 3)
    ΣD = correction_mass_flux!(Wᶜ, i, j, grid, B, Dᶜ)

    @inbounds begin
        δ = stage_sum(i, j, 1, G, ΔY, b, a) - g * ΣD
        ΔYᵢ[i, j, 1] = δ
        pˢ[i, j, 1] = pˢ⁰[i, j, 1] + δ
        R[i, Nz + 1] = δ / pˢⁿ[i, 1]
    end
end

# The increment of a scalar: the recombination of the stage and the flux form of the correction
# transport of its frozen specific value, whose horizontal flux divergence is Fᶜ
@inline function flux_form_increment(i, j, k, grid, Nz, interface, G, ΔY, ρc⁰, Fᶜ, Wᶜ, ρ⁰, Π⁰, Πᶠ⁰, b, a)
    c⁻ = frozen_interface_value(i, j, k, Nz, interface, ρc⁰, ρ⁰, Π⁰, Πᶠ⁰)
    c⁺ = frozen_interface_value(i, j, k + 1, Nz, interface, ρc⁰, ρ⁰, Π⁰, Πᶠ⁰)
    correction = @inbounds (Fᶜ + Wᶜ[i, k+1] * c⁺ - Wᶜ[i, k] * c⁻) / stage_layer_depth(i, j, k, grid)
    return stage_sum(i, j, k, G, ΔY, b, a) - correction
end

# The densities of water, each a bundle (ΔYᵢ, state, U⁰, G, ΔY) of its fields, with the flux divergences
# in the columns from `column` on
@inline apply_water_corrections!(::Tuple{}, i, j, k, grid, Nz, F, column, Wᶜ, ρ⁰, Π⁰, Πᶠ⁰, b, a, set_scalar) = nothing

@inline function apply_water_corrections!(water::Tuple, i, j, k, grid, Nz, F, column, Wᶜ, ρ⁰, Π⁰, Πᶠ⁰, b, a, set_scalar)
    w = first(water)
    @inbounds begin
        δ = flux_form_increment(i, j, k, grid, Nz, CenteredInterface(), w.G, w.ΔY, w.U⁰, F[i, column], Wᶜ, ρ⁰, Π⁰, Πᶠ⁰, b, a)
        w.ΔYᵢ[i, j, k] = δ
        if set_scalar
            w.state[i, j, k] = w.U⁰[i, j, k] + δ
        end
    end
    return apply_water_corrections!(Base.tail(water), i, j, k, grid, Nz, F, column + Nz, Wᶜ, ρ⁰, Π⁰, Πᶠ⁰, b, a, set_scalar)
end

# The increments of the stage of u, v, the thermodynamic density and the densities of water: the
# multirate recombination on the grid plus the corrections, the divergent wind from the synthesis X and
# the flux form with the divergences F; the stage state of u and v (and of the scalars where their
# increments are those of their densities, see `set_stage_state!`); and Πⁿ δ(ρχ) / ρⁿ, for the modal
# pressure of the stage
@kernel function _apply_flux_form_corrections!(ΔYᵢ, state, U⁰, G, ΔY, water, R, grid, X, F, Wᶜ, coslat⁻¹, ρ⁰, Π⁰, Πᶠ⁰,
                                               b, a, ::Val{set_scalar}) where set_scalar
    i, j, k = @index(Global, NTuple)
    Nz = size(grid, 3)
    @inbounds begin
        c⁻¹ = coslat⁻¹[i, 1]

        δu = stage_sum(i, j, k, G.u, ΔY.u, b, a) + X[i, k] * c⁻¹
        δv = stage_sum(i, j, k, G.v, ΔY.v, b, a) + X[i, Nz + k] * c⁻¹
        δρχ = flux_form_increment(i, j, k, grid, Nz, ExnerWeightedInterface(), G.ρχ, ΔY.ρχ, U⁰.ρχ, F[i, Nz + k],
                                  Wᶜ, ρ⁰, Π⁰, Πᶠ⁰, b, a)

        ΔYᵢ.u[i, j, k] = δu
        ΔYᵢ.v[i, j, k] = δv
        ΔYᵢ.ρχ[i, j, k] = δρχ
        state.u[i, j, k] = U⁰.u[i, j, k] + δu
        state.v[i, j, k] = U⁰.v[i, j, k] + δv
        if set_scalar
            state.ρχ[i, j, k] = U⁰.ρχ[i, j, k] + δρχ
        end
        R[i, k] = Π⁰[i, k] * δρχ / ρ⁰[i, k]

        apply_water_corrections!(water, i, j, k, grid, Nz, F, 2Nz + k, Wᶜ, ρ⁰, Π⁰, Πᶠ⁰, b, a, set_scalar)
    end
end

# The transported densities beyond the first group (`TRANSPORT_GROUP`): a bundle is eight fields among the
# arguments of a kernel
@kernel function _apply_scalar_flux_form_corrections!(water, grid, F, first_column, Wᶜ, ρ⁰, Π⁰, Πᶠ⁰, b, a,
                                                      ::Val{set_scalar}) where set_scalar
    i, j, k = @index(Global, NTuple)
    Nz = size(grid, 3)
    apply_water_corrections!(water, i, j, k, grid, Nz, F, first_column + k, Wᶜ, ρ⁰, Π⁰, Πᶠ⁰, b, a, set_scalar)
end

# The modal pressure of `modal_pressure!` from the coefficients S of Πⁿ δ(ρχ) / ρⁿ and of δpˢ / pˢⁿ
@kernel inbounds = true function _modal_pressure!(P̂, S, E⁻¹H̃ᵀ, E⁻¹b̃, Nz)
    lm, n = @index(Global, NTuple)
    P = zero(eltype(S))
    for k in 1:Nz
        P = muladd_complex(E⁻¹H̃ᵀ[k, n], S[lm, k], P)
    end
    P̂[lm, n] = muladd_complex(E⁻¹b̃[1, n], S[lm, Nz + 1], P)
end

#####
##### The corrections with the column operators of the reference (`add_spectral_corrections!`)
#####

# The increments of the stage of u, v and ρχ: the multirate recombination on the grid plus the
# corrections from the synthesis F of the layer corrections; the stage state of u and v (and of ρχ where
# its increment is that of ρχ itself); and -pˢⁿ Δσᵀ Ĩ for the correction of pˢ
@kernel function _apply_reference_corrections!(ΔYᵢ, state, U⁰, G, ΔY, F, Nz, coslat⁻¹, 𝒜ᵀ, Δσ, ρⁿ, Πⁿ, pˢⁿ, b, a,
                                               ::Val{set_scalar}) where set_scalar
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        c⁻¹ = coslat⁻¹[i, 1]

        𝒜Ĩ = zero(eltype(F))
        for k′ in 1:Nz
            𝒜Ĩ = muladd(F[i, 4Nz + k′], 𝒜ᵀ[k′, k], 𝒜Ĩ)
        end

        δu = stage_sum(i, j, k, G.u, ΔY.u, b, a) + F[i, k] * c⁻¹
        δv = stage_sum(i, j, k, G.v, ΔY.v, b, a) + F[i, Nz + k] * c⁻¹
        δρχ = stage_sum(i, j, k, G.ρχ, ΔY.ρχ, b, a) - ρⁿ[i, k] / Πⁿ[i, k] * 𝒜Ĩ

        ΔYᵢ.u[i, j, k] = δu
        ΔYᵢ.v[i, j, k] = δv
        ΔYᵢ.ρχ[i, j, k] = δρχ
        state.u[i, j, k] = U⁰.u[i, j, k] + δu
        state.v[i, j, k] = U⁰.v[i, j, k] + δv
        if set_scalar
            state.ρχ[i, j, k] = U⁰.ρχ[i, j, k] + δρχ
        end

        if k == 1
            ΣĨ = zero(eltype(F))
            for k′ in 1:Nz
                ΣĨ = muladd(F[i, 4Nz + k′], Δσ[k′, 1], ΣĨ)
            end
            F[i, 5Nz + 1] = - pˢⁿ[i, 1] * ΣĨ
        end
    end
end

# The increment and the stage state of pˢ, with its correction δpˢ, which is also left for the water
@kernel function _apply_surface_pressure_correction!(ΔYᵢ, pˢ, pˢ⁰, G, ΔY, correction, δpˢ, b, a)
    i, j = @index(Global, NTuple)
    @inbounds begin
        correction[i, 1] = δpˢ[i, 1]
        δ = stage_sum(i, j, 1, G, ΔY, b, a) + δpˢ[i, 1]
        ΔYᵢ[i, j, 1] = δ
        pˢ[i, j, 1] = pˢ⁰[i, j, 1] + δ
    end
end

#####
##### The stage
#####

previous_stages(m, i) = i == 1 ? (m[1], m[1]) : (m[1], m[2])

function stage_coefficients(tableau, i, Δt, FT)
    (; α, β, γ, d) = tableau
    upto(j, value) = convert(FT, j < i ? value : 0)
    return (; α = (upto(1, α[i, 1]), upto(2, α[i, 2])),
              γ = (upto(1, γ[i, 1] / Δt), upto(2, γ[i, 2] / Δt)),
              β = (upto(1, β[i, 1]), upto(2, β[i, 2])),
              βᵢ = convert(FT, β[i, i]),
              σ = (convert(FT, i ≥ 2 ? β[i, 2] : 0), convert(FT, i ≥ 3 ? β[i, 3] : 0)),
              d = convert(FT, d[i]), τ = convert(FT, d[i] * Δt), Δt = convert(FT, Δt))
end

# The batched stage keeps two modal arrays of the scratch of a stage, and has the modal matrices real
modal_scratch_names(::BatchedSpectralTransform) = (:fG, :X)
batched_modal_matrices(::BatchedSpectralTransform, matrices) = matrices

function exponential_stage!(model, ts, fast, op, T::BatchedSpectralTransform, i, Δt, prognostic, names, scalar_names)
    grid = model.grid
    arch = grid.architecture
    FT = eltype(grid)
    Nz = size(grid, 3)
    tableau = ts.tableau
    (; α, β, γ) = tableau
    frozen = fast.frozen
    modal = fast.modal
    Gᵢ = ts.stage_tendencies[i]
    ΔYᵢ = ts.stage_increments[i]
    U⁰ = ts.U⁰
    g = model.thermodynamic_constants.gravitational_acceleration

    ρχ_name = thermodynamic_density_name(model.formulation)
    flux_form = FAST_CORRECTION[] === :flux
    FAST_CORRECTION[] ∈ (:flux, :reference) ||
        throw(ArgumentError("FAST_CORRECTION must be :flux or :reference, got :$(FAST_CORRECTION[])"))
    carried_names = WATER_CORRECTION[] ? transported_scalar_names(model) : ()
    # The transported densities (the water, the other moments of the microphysics, the tracers), which take
    # the correction in flux form with the thermodynamic density
    flux_names = flux_form ? carried_names : ()
    wave_names = (:u, :v, :pˢ, ρχ_name)
    other_names = filter(name -> name ∉ wave_names && name ∉ flux_names, names)

    # The tendencies of the fields that the transforms of the stage do not take, as in the field-by-field stage
    plain_names = filter(name -> name ∉ wave_names, names)
    for name in plain_names
        copy_parent!(Gᵢ[name], ts.Gⁿ[name])
    end
    store_previous_surface_pressure!(grid)
    convert_tendencies_to_layer_mass!(model.tendency_kernels, grid, Gᵢ, filter(name -> name ∈ plain_names, scalar_names))

    # The part of the vertical mass flux that the stages leave to the implicit step (implicit_vertical_advection.jl):
    # the placeholders of the transported densities here, that of the thermodynamic density in the packing
    advected_names = (ρχ_name, transported_scalar_names(model)...)
    bᵢ = HydrostaticEquations.stage_tendency_weights(ts)[i]
    add_implicit_flux_placeholders!(Gᵢ, U⁰, fast, op, model, filter(name -> name !== ρχ_name, advected_names), i, bᵢ)
    ia = op.implicit_advection
    placeholder = ia.tendency_active[] ? (; Wⁱ = ia.tendency_mass_flux, ρχ⁰ = U⁰[ρχ_name], ρ⁰ = frozen.ρ) : nothing

    # Moist air: the fast operator acts on the buoyancy, through its tangent frozen at the start of the step
    tangent = model isa MoistSpectralHydrostaticModel && use_buoyancy_tangent() ? fast.tangent : nothing
    Gρq = isnothing(tangent) ? () : map(name -> Gᵢ[name], water_mass_names(model))
    launch!(arch, grid, :xyz, _pack_stage_tendencies!, T.scratch.grid, gravity_wave_fields(Gᵢ, ρχ_name),
            gravity_wave_fields(ts.Gⁿ, ρχ_name), grid, op.coslat, frozen.Π, frozen.ρ, frozen.pˢ, tangent, Gρq, placeholder)

    analysis!(T.scratch.spectral, T.scratch.grid, T, arch, 3Nz + 1)

    R = fast.batched
    xᶜ = fast.scratch.fG
    X̃ = fast.scratch.X
    launch_transform_kernel!(arch, _modal_stage!, (T.nharmonics, Nz),
                             modal[i].x, modal[i].y, modal[i].gδ, modal[i].gP, xᶜ, X̃, T.scratch.spectral, previous_stages(modal, i),
                             fast.tables[i], fast.c_l, fast.λ, R.E⁻ᵀ, R.E⁻¹H̃ᵀ, R.E⁻¹b̃, T.gradients,
                             stage_coefficients(tableau, i, Δt, FT), T.nharmonics, Nz, inv(T.radius))

    launch_transform_kernel!(arch, _layer_corrections!, (T.nharmonics, Nz), T.scratch.spectral_work, xᶜ, X̃, R.Eᵀ,
                             T.gradients, T.degrees, T.lmax, T.nharmonics, Nz, T.radius)

    # Recombination coefficients: Δt βᵢⱼ of the stage tendencies and αᵢⱼ + γᵢⱼ of the stage increments
    b = ntuple(j -> convert(FT, j ≤ i ? Δt * β[i, j] : 0), 3)
    a = ntuple(j -> convert(FT, j < i ? α[i, j] + γ[i, j] : 0), 2)
    stage_tendencies(name) = map(G -> G[name], ts.stage_tendencies)
    previous_increments(name) = (ts.stage_increments[1][name], ts.stage_increments[2][name])
    column_fields(fields) = (; u = fields.u, v = fields.v, ρχ = fields[ρχ_name])
    G = (; u = stage_tendencies(:u), v = stage_tendencies(:v), ρχ = stage_tendencies(ρχ_name))
    ΔY = (; u = previous_increments(:u), v = previous_increments(:v), ρχ = previous_increments(ρχ_name))
    scalar_is_density = !(grid isa PressureLevelGrid)

    if flux_form
        nwater = length(flux_names)
        X = T.scratch.derivatives   # free until the derivatives of the next state
        synthesis!(X, T.scratch.spectral_work, T, arch, 4Nz)

        ρc⁰ = map(name -> U⁰[name], flux_names)
        launch!(arch, grid, :xyz, _pack_correction_fluxes!, T.scratch.grid, grid, X, T.coslat⁻¹, frozen.ρ, op.layer_thickness,
                (U⁰[ρχ_name], ρc⁰[first_transport_group(nwater)]...))
        for group in next_transport_groups(nwater)
            launch!(arch, grid, :xyz, _pack_scalar_correction_fluxes!, T.scratch.grid, grid, X, T.coslat⁻¹, frozen.ρ,
                    op.layer_thickness, ρc⁰[group], (2 + 2first(group)) * Nz)
        end
        analysis!(T.scratch.spectral, T.scratch.grid, T, arch, (4 + 2nwater) * Nz)
        launch_transform_kernel!(arch, _correction_flux_divergences!, (T.nharmonics, Nz), T.scratch.spectral_work, T.scratch.spectral,
                                 T.gradients, T.degrees, T.lmax, T.nharmonics, Nz, 1 + nwater, inv(T.radius))
        synthesis!(T.scratch.grid, T.scratch.spectral_work, T, arch, (2 + nwater) * Nz)

        # Πⁿ δ(ρχ) / ρⁿ and δpˢ / pˢⁿ of the increments of the stage, for its modal pressure
        resync = view(X, :, 2Nz+1:3Nz+1)
        Wᶜ = fast.correction_mass_flux
        launch!(arch, grid, :xy, _apply_correction_mass_flux!, Wᶜ, ΔYᵢ.pˢ, prognostic.pˢ, U⁰.pˢ,
                stage_tendencies(:pˢ), previous_increments(:pˢ), resync, grid,
                model.dynamics.surface_pressure_coefficient, T.scratch.grid, frozen.pˢ, g, b, a)

        water = map(flux_names) do name
            (; ΔYᵢ = ΔYᵢ[name], state = prognostic[name], U⁰ = U⁰[name], G = stage_tendencies(name), ΔY = previous_increments(name))
        end
        launch!(arch, grid, :xyz, _apply_flux_form_corrections!, column_fields(ΔYᵢ), column_fields(prognostic),
                column_fields(U⁰), G, ΔY, water[first_transport_group(nwater)], resync, grid, X, T.scratch.grid, Wᶜ, T.coslat⁻¹,
                frozen.ρ, frozen.Π, frozen.Πᶠ, b, a, Val(scalar_is_density))
        for group in next_transport_groups(nwater)
            launch!(arch, grid, :xyz, _apply_scalar_flux_form_corrections!, water[group], grid,
                    T.scratch.grid, (1 + first(group)) * Nz, Wᶜ, frozen.ρ, frozen.Π, frozen.Πᶠ, b, a, Val(scalar_is_density))
        end

    else
        synthesis!(T.scratch.grid, T.scratch.spectral_work, T, arch, 5Nz)

        launch!(arch, grid, :xyz, _apply_reference_corrections!, column_fields(ΔYᵢ), column_fields(prognostic),
                column_fields(U⁰), G, ΔY, T.scratch.grid, Nz, T.coslat⁻¹, fast.𝒜ᵀ, fast.Δσ, frozen.ρ, frozen.Π, frozen.pˢ,
                b, a, Val(scalar_is_density))

        # The correction of pˢ without its global mean (l = 0) and below the last degree
        δpˢ = view(T.scratch.grid, :, 5Nz+1:5Nz+1)
        ŝ = view(T.scratch.spectral, :, 1:1)
        analysis!(T.scratch.spectral, δpˢ, T, arch, 1)
        ŝ .*= (T.degrees .< T.lmax)
        fill!(view(T.scratch.spectral, 1:1, 1:1), 0)
        synthesis!(δpˢ, T.scratch.spectral, T, arch, 1)

        launch!(arch, grid, :xy, _apply_surface_pressure_correction!, ΔYᵢ.pˢ, prognostic.pˢ, U⁰.pˢ,
                stage_tendencies(:pˢ), previous_increments(:pˢ), grid_data(op.grid_surface), δpˢ, b, a)
    end

    # The scalars of a pressure-level grid take their density from their mass per unit area at the
    # new surface pressure
    if !scalar_is_density
        for name in (ρχ_name, flux_names...)
            set_scalar_sum!(prognostic[name], U⁰[name], ΔYᵢ[name])
        end
    end

    # The other prognostic fields: the plain recombination, and for the water under the corrections of
    # the reference that of `add_water_corrections!`
    for name in other_names
        Gₙ = stage_tendencies(name)
        ΔYₙ = previous_increments(name)
        parent(ΔYᵢ[name]) .= scaled.(b[1], parent(Gₙ[1])) .+ scaled.(b[2], parent(Gₙ[2])) .+ scaled.(b[3], parent(Gₙ[3])) .+
                             scaled.(a[1], parent(ΔYₙ[1])) .+ scaled.(a[2], parent(ΔYₙ[2]))
    end
    flux_form || add_water_corrections!(ΔYᵢ, U⁰, fast, op, model, carried_names)

    # The modal pressure of the stage, from the increments it has made (see the field-by-field stage):
    # in moist air that of the buoyancy, from the increments of every density of water
    if flux_form && FAST_RESYNC[] && i < 3
        resync = view(T.scratch.derivatives, :, 2Nz+1:3Nz+1)
        isnothing(tangent) || buoyancy_temperature!(view(resync, :, 1:Nz), fast, model, ΔYᵢ, ρχ_name)
        analysis!(T.scratch.spectral, resync, T, arch, Nz + 1)
        launch_transform_kernel!(arch, _modal_pressure!, (T.nharmonics, Nz), modal[i].y, T.scratch.spectral, R.E⁻¹H̃ᵀ, R.E⁻¹b̃, Nz)
    end
    for name in other_names
        set_stage_state!(grid, prognostic[name], U⁰[name], ΔYᵢ[name], Val(name ∈ scalar_names))
    end

    # The implicit part of the vertical advection of the step, with the layer masses of the last stage:
    # the velocities in place, the increments of the scalars, which then set their state again
    if i == 3 && ia.step_active.launched[]
        step_implicit_vertical_advection!(ΔYᵢ, U⁰, fast, op, model, advected_names, Δt)
        for name in advected_names
            set_stage_state!(grid, prognostic[name], U⁰[name], ΔYᵢ[name], Val(name ∈ scalar_names))
        end
    end

    return nothing
end
