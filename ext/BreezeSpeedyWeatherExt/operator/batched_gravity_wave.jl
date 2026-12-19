#####
##### Generic passes of the batched operator for the gravity-wave operator of any stepper
#####
##### The BatchedSpectralTransform methods of the modal passes shared by the steppers (D89; the field-by-field methods
##### are in operator/modal_passes.jl):
##### (a) `modal_pass!(x, δ, fast, op, model, ρχ_name; solve = nothing, scale = nothing)`: x += the grid corrections of a
#####     modal formula applied to the state (or increment) δ, in one packed pass: the analysis of (u/c, v/c, Π 𝒯/ρ,
#####     pˢ/p̄) in 3Nz + 1 columns, one kernel for the modal tendencies ĝδ, ĝP and the formula, one for the layer
#####     corrections, the synthesis of (U, V, Ĩ) in 3Nz columns, one kernel that adds them, and one column for the
#####     correction of pˢ. Same arithmetic as `modal_tendencies!` followed by `add_spectral_corrections!`.
##### (b) `layer_derivatives!(op, model, Φ, Π)`: D of the mass flux per layer, ∇Φ and ∇Π, in one pass of 4Nz columns in and
#####     5Nz out, into the derivatives of the transform where `mass_flux_divergence`, `geopotential_gradient_fields` and
#####     `exner_gradient_fields` read them.
##### (c) `surface_gradient(op, s)`: the horizontal gradient of a 2-D field, one column in and two out.
##### (d) `layer_velocity_divergence!(out, op, u, v)`: the divergence of (u, v) per layer, 2Nz columns in and Nz out.
#####
##### `fast` is a `SpectralGravityWaveOperator`; it needs the real modal matrices `fast.batched`
##### (`batched_modal_matrices`), its `modal[1]` scratch, `frozen`, `tangent`, `c_l`, `λ`, `𝒜ᵀ` and `Δσ`.
#####

# Passes taken, for tests that must prove the batched path runs
const BATCHED_PASS_COUNT = Ref(0)

#####
##### The modal formulas: (xᶜ, X̃) per harmonic and vertical mode from ĝδ and ĝP. xᶜ goes back to layers as the
##### divergence correction (its divergent wind is added to u, v), X̃ as the integrated divergence Ĩ (ρχ and pˢ).
#####

"""
    GravityWaveTendency(scale = nothing)

The linear gravity-wave tendency L δ: xᶜ = s c_l ĝP, X̃ = s ĝδ, with the per-degree weight s (nlm × 1, or nothing for 1).
"""
struct GravityWaveTendency{S}
    scale :: S
end
GravityWaveTendency() = GravityWaveTendency(nothing)

"""
    GravityWaveImplicitSolve(b)

The modal solve of (I − b L) with implicit weight b (a number, or nlm × 1 per degree):
xᶜ = b c (ĝP − b λ ĝδ) / (1 + b² c λ), X̃ = b (ĝδ + xᶜ).
"""
struct GravityWaveImplicitSolve{B}
    b :: B
end

Adapt.adapt_structure(to, f::GravityWaveTendency) = GravityWaveTendency(Adapt.adapt(to, f.scale))
Adapt.adapt_structure(to, f::GravityWaveImplicitSolve) = GravityWaveImplicitSolve(Adapt.adapt(to, f.b))

@inline per_degree(::Nothing, lm) = 1
@inline per_degree(x::Number, lm) = x
@inline per_degree(x::AbstractArray, lm) = @inbounds x[lm, 1]

@inline function modal_correction(f::GravityWaveTendency, lm, gδ, gP, c, λ)
    s = per_degree(f.scale, lm)
    return s * c * gP, s * gδ
end

@inline function modal_correction(f::GravityWaveImplicitSolve, lm, gδ, gP, c, λ)
    b = per_degree(f.b, lm)
    δδ = b * c * (gP - b * λ * gδ) / (1 + b^2 * c * λ)
    return δδ, b * (gδ + δδ)
end

#####
##### (a) The pass
#####

@inline packed_buoyancy(i, j, k, ::Nothing, δρχ, δρq, δpˢ) = @inbounds δρχ[i, j, k]
@inline packed_buoyancy(i, j, k, tangent, δρχ, δρq, δpˢ) = buoyancy_increment(i, j, k, tangent, δρχ, δρq, δpˢ)

# u/c, v/c, Π 𝒯/ρ (𝒯 of `buoyancy_temperature!`) and pˢ/p̄ of the state δ (`modal_tendencies!`, `modal_pressure!`)
@kernel function _pack_gravity_wave_state!(F, u, v, δρχ, δρq, δpˢ, coslat, Π, ρ, pˢ, tangent, Nz)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        c = coslat[i, 1]
        F[i, k] = u[i, j, k] / c
        F[i, Nz + k] = v[i, j, k] / c
        F[i, 2Nz + k] = Π[i, k] * packed_buoyancy(i, j, k, tangent, δρχ, δρq, δpˢ) / ρ[i, k]
        k == 1 && (F[i, 3Nz + 1] = δpˢ[i, j, 1] / pˢ[i, 1])
    end
end

# One thread per harmonic and vertical mode: ĝδ, ĝP from the coefficients S, then the modal formula
@kernel inbounds = true function _modal_gravity_wave_correction!(xᶜ, X̃, gδₒ, gPₒ, S, c_l, λ, E⁻ᵀ, E⁻¹H̃ᵀ, E⁻¹b̃, G, formula,
                                                                 nharmonics, Nz, radius⁻¹)
    lm, n = @index(Global, NTuple)
    gδ = zero(eltype(S))
    gP = zero(eltype(S))
    for k in 1:Nz
        δ = spectral_divergence(S, S, lm, k, Nz + k, G, nharmonics) * radius⁻¹
        gδ = muladd_complex(E⁻ᵀ[k, n], δ, gδ)
        gP = muladd_complex(E⁻¹H̃ᵀ[k, n], S[lm, 2Nz + k], gP)
    end
    gP = muladd_complex(E⁻¹b̃[1, n], S[lm, 3Nz + 1], gP)
    gδₒ[lm, n] = gδ
    gPₒ[lm, n] = gP
    x, X = modal_correction(formula, lm, gδ, gP, c_l[lm, 1], λ[1, n])
    xᶜ[lm, n] = x
    X̃[lm, n] = X
end

# One thread per harmonic and layer: the divergent wind (times cos φ) of δ̂ᶜ = xᶜ Eᵀ, and Î = X̃ Eᵀ
@kernel inbounds = true function _divergent_wind_and_integral!(W, xᶜ, X̃, Eᵀ, G, degrees, lmax, nharmonics, Nz, radius)
    lm, k = @index(Global, NTuple)
    lm⁻ = previous_harmonic(lm, nharmonics)
    lm⁺ = next_harmonic(lm, nharmonics)
    δ⁻ = zero(eltype(W)); δ = zero(eltype(W)); δ⁺ = zero(eltype(W)); I = zero(eltype(W))
    for n in 1:Nz
        e = Eᵀ[n, k]
        δ⁻ = muladd_complex(e, xᶜ[lm⁻, n], δ⁻)
        δ = muladd_complex(e, xᶜ[lm, n], δ)
        δ⁺ = muladd_complex(e, xᶜ[lm⁺, n], δ⁺)
        I = muladd_complex(e, X̃[lm, n], I)
    end
    ζ = zero(eltype(W))
    U, V = velocity_from_vorticity_divergence(ζ, ζ, ζ, δ⁻, δ, δ⁺, lm, G, degrees, lmax)
    W[lm, k] = U * radius
    W[lm, Nz + k] = V * radius
    W[lm, 2Nz + k] = I
end

# x.u += U/c, x.v += V/c, x.ρχ −= (ρ/Π) 𝒜 Ĩ; −p̄ Δσᵀ Ĩ into column 3Nz + 1 for the correction of pˢ
@kernel function _add_gravity_wave_corrections!(u, v, ρχ, F, Nz, coslat⁻¹, 𝒜ᵀ, Δσ, ρ, Π, pˢ)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        c⁻¹ = coslat⁻¹[i, 1]
        𝒜Ĩ = zero(eltype(F))
        for k′ in 1:Nz
            𝒜Ĩ = muladd(F[i, 2Nz + k′], 𝒜ᵀ[k′, k], 𝒜Ĩ)
        end
        u[i, j, k] += F[i, k] * c⁻¹
        v[i, j, k] += F[i, Nz + k] * c⁻¹
        ρχ[i, j, k] -= ρ[i, k] / Π[i, k] * 𝒜Ĩ
        if k == 1
            ΣĨ = zero(eltype(F))
            for k′ in 1:Nz
                ΣĨ = muladd(F[i, 2Nz + k′], Δσ[k′, 1], ΣĨ)
            end
            F[i, 3Nz + 1] = - pˢ[i, 1] * ΣĨ
        end
    end
end

@kernel function _add_surface_column!(pˢ, F, column)
    i, j = @index(Global, NTuple)
    @inbounds pˢ[i, j, 1] += F[i, column]
end

modal_formula(solve::Nothing, scale) = GravityWaveTendency(scale)
modal_formula(solve, scale) = GravityWaveImplicitSolve(solve)

"""
    modal_pass!(x, δ, fast, op, model, ρχ_name; solve = nothing, scale = nothing)

Add to the fields `x` (u, v, ρχ, pˢ) the grid corrections of a modal formula applied to the state or increment `δ`
(u, v, ρχ, pˢ, and the water of moist air): with `solve = nothing` the linear tendency L δ (`scale`: per-degree
factor, nlm × 1, or nothing), with `solve = b` (a number or nlm × 1) the modal solve of (I − b L). Writes ĝδ, ĝP into
`fast.modal[1].gδ`, `.gP`, and (xᶜ, X̃) into `.x`, `.y`. This method: one packed pass of the batched transform.
"""
function modal_pass!(x, δ, fast, op::BatchedOperator, model, ρχ_name; solve = nothing, scale = nothing)
    formula = modal_formula(solve, scale)
    BATCHED_PASS_COUNT[] += 1
    T = op.transform
    grid = model.grid
    arch = grid.architecture
    Nz = size(grid, 3)
    R = fast.batched
    frozen = fast.frozen
    m = fast.modal[1]
    ensure_columns!(T, 3Nz + 1)
    F = T.scratch.grid
    tangent = model isa MoistSpectralHydrostaticModel && use_buoyancy_tangent() ? fast.tangent : nothing
    δρq = isnothing(tangent) ? () : map(name -> δ[name], water_mass_names(model))
    launch!(arch, grid, :xyz, _pack_gravity_wave_state!, F, δ.u, δ.v, δ[ρχ_name], δρq, δ.pˢ, op.coslat,
            frozen.Π, frozen.ρ, frozen.pˢ, tangent, Nz)
    analysis!(T.scratch.spectral, F, T, arch, 3Nz + 1)
    launch_transform_kernel!(arch, _modal_gravity_wave_correction!, (T.nharmonics, Nz), m.x, m.y, m.gδ, m.gP,
                             T.scratch.spectral, fast.c_l, fast.λ, R.E⁻ᵀ, R.E⁻¹H̃ᵀ, R.E⁻¹b̃, T.gradients, formula,
                             T.nharmonics, Nz, inv(T.radius))
    launch_transform_kernel!(arch, _divergent_wind_and_integral!, (T.nharmonics, Nz), T.scratch.spectral_work, m.x, m.y,
                             R.Eᵀ, T.gradients, T.degrees, T.lmax, T.nharmonics, Nz, T.radius)
    synthesis!(F, T.scratch.spectral_work, T, arch, 3Nz)
    launch!(arch, grid, :xyz, _add_gravity_wave_corrections!, x.u, x.v, x[ρχ_name], F, Nz, T.coslat⁻¹, fast.𝒜ᵀ, fast.Δσ,
            frozen.ρ, frozen.Π, frozen.pˢ)
    # the correction of pˢ without its global mean (l = 0) and below the last degree
    δpˢ = view(F, :, 3Nz+1:3Nz+1)
    analysis!(T.scratch.spectral, δpˢ, T, arch, 1)
    view(T.scratch.spectral, :, 1:1) .*= (T.degrees .< T.lmax)
    fill!(view(T.scratch.spectral, 1:1, 1:1), 0)
    synthesis!(δpˢ, T.scratch.spectral, T, arch, 1)
    launch!(arch, grid, :xy, _add_surface_column!, x.pˢ, F, 3Nz + 1)
    return x
end

#####
##### (c) The gradient of a 2-D field
#####

@kernel inbounds = true function _surface_gradient!(W, S, G, degrees, orders, lmax, nharmonics, radius⁻¹)
    lm, _ = @index(Global, NTuple)
    gx, gy = spectral_gradient(S, lm, 1, G, degrees, orders, lmax, nharmonics)
    W[lm, 1] = gx * radius⁻¹
    W[lm, 2] = gy * radius⁻¹
end

"""
    surface_gradient(op, s)

(∂ₓs, ∂ᵧs) on the grid of the 2-D field `s` (a vector over the points), kept below the last degree as
`grid_gradient!` does. The results are views of the scratch of the transform, valid until its next pass.
"""
function surface_gradient(op::BatchedOperator, s)
    BATCHED_PASS_COUNT[] += 1
    T = op.transform
    arch = architecture(op.coslat)
    ensure_columns!(T, 2)
    F = T.scratch.grid
    view(F, :, 1) .= vec(s)
    analysis!(T.scratch.spectral, F, T, arch, 1)
    launch_transform_kernel!(arch, _surface_gradient!, (T.nharmonics, 1), T.scratch.spectral_work, T.scratch.spectral,
                             T.gradients, T.degrees, T.orders, T.lmax, T.nharmonics, inv(T.radius))
    synthesis!(F, T.scratch.spectral_work, T, arch, 2)
    c⁻¹ = vec(T.coslat⁻¹)
    view(F, :, 1) .*= c⁻¹
    view(F, :, 2) .*= c⁻¹
    return view(F, :, 1), view(F, :, 2)
end

#####
##### (d) The divergence of (u, v) per layer
#####

@kernel function _pack_velocity_over_coslat!(F, u, v, coslat, Nz)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        c = coslat[i, 1]
        F[i, k] = u[i, j, k] / c
        F[i, Nz + k] = v[i, j, k] / c
    end
end

@kernel inbounds = true function _layer_divergence!(W, S, G, nharmonics, Nz, radius⁻¹)
    lm, k = @index(Global, NTuple)
    W[lm, k] = spectral_divergence(S, S, lm, k, Nz + k, G, nharmonics) * radius⁻¹
end

"""
    layer_velocity_divergence!(out, op, u, v)

The horizontal divergence of the velocity (u, v) of every layer into `out` (points × Nz), as `divergence!` of
(u/c, v/c) followed by its synthesis (no truncation of the last degree).
"""
function layer_velocity_divergence!(out, op::BatchedOperator, u, v)
    BATCHED_PASS_COUNT[] += 1
    T = op.transform
    grid = u.grid
    arch = grid.architecture
    Nz = size(grid, 3)
    ensure_columns!(T, 2Nz)
    F = T.scratch.grid
    launch!(arch, grid, :xyz, _pack_velocity_over_coslat!, F, u, v, op.coslat, Nz)
    analysis!(T.scratch.spectral, F, T, arch, 2Nz)
    launch_transform_kernel!(arch, _layer_divergence!, (T.nharmonics, Nz), T.scratch.spectral_work, T.scratch.spectral,
                             T.gradients, T.nharmonics, Nz, inv(T.radius))
    synthesis!(F, T.scratch.spectral_work, T, arch, Nz)
    out .= view(F, :, 1:Nz)
    return out
end
