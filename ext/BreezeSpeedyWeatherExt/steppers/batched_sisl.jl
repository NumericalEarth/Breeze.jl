#####
##### The gravity-wave operator of the SISL step with the batched transform
#####
##### `linear_tendency!` (L e) and `sisl_semi_implicit_correction!` (the modal solve) are each one packed
##### pass: the analysis of (u/c, v/c, Π 𝒯/ρ, pˢ/p̄) in 3Nz + 1 columns, one kernel for the modal tendencies
##### and the modal formula, one for the layer corrections, the synthesis of (U, V, Ĩ) in 3Nz columns, one
##### kernel that adds them to the output, and the pass of one column for the correction of pˢ. Same arithmetic
##### as `modal_tendencies!` + `add_spectral_corrections!` of the field-by-field operator.
#####

# The dynamics' batched transform, or nothing (field-by-field dynamics, or SISL_BATCHED[] = false)
const SISL_BATCHED = Ref(true)
const SISL_BATCHED_CALLS = Ref(0)   # passes taken (diagnostics)
sisl_batched_transform(model::AtmosphereModel) = batched_or_nothing(model.dynamics.discretization.transform)
batched_or_nothing(T::BatchedSpectralTransform) = SISL_BATCHED[] ? T : nothing
batched_or_nothing(T) = nothing

# The real modal matrices of the batched kernels
sisl_batched_matrices(model, E, E⁻¹, V, FT, device) =
    isnothing(sisl_batched_transform(model)) ? nothing :
    (; Eᵀ = device(FT.(transpose(E))), E⁻ᵀ = device(FT.(transpose(E⁻¹))),
       E⁻¹H̃ᵀ = device(FT.(transpose(E⁻¹ * V.H̃))), E⁻¹b̃ = device(FT.(reshape(E⁻¹ * V.b̃, 1, size(E, 1)))))

@inline sisl_buoyancy(i, j, k, ::Nothing, δρχ, δρq, δpˢ) = @inbounds δρχ[i, j, k]
@inline sisl_buoyancy(i, j, k, tangent, δρχ, δρq, δpˢ) = buoyancy_increment(i, j, k, tangent, δρχ, δρq, δpˢ)

# The packed fields of a state δ for `modal_tendencies!`: u/c, v/c, Π 𝒯/ρ (𝒯 of `buoyancy_temperature!`) and pˢ/p̄
@kernel function _pack_sisl_state!(F, u, v, δρχ, δρq, δpˢ, coslat, Π, ρ, pˢ, tangent, Nz)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        c = coslat[i, 1]
        F[i, k] = u[i, j, k] / c
        F[i, Nz + k] = v[i, j, k] / c
        F[i, 2Nz + k] = Π[i, k] * sisl_buoyancy(i, j, k, tangent, δρχ, δρq, δpˢ) / ρ[i, k]
        k == 1 && (F[i, 3Nz + 1] = δpˢ[i, j, 1] / pˢ[i, 1])
    end
end

@inline beta_at(b::Number, lm) = b
@inline beta_at(b::AbstractArray, lm) = @inbounds b[lm, 1]
@inline scale_at(::Nothing, lm) = 1
@inline scale_at(s::AbstractArray, lm) = @inbounds s[lm, 1]

# One thread per harmonic and vertical mode: ĝδ, ĝP from the coefficients S, then
#   linear (b = nothing):  xᶜ = s c_l ĝP,   X̃ = s ĝδ                          (`linear_tendency!`)
#   solve:                 xᶜ = b c (ĝP − b λ ĝδ)/(1 + b² c λ),   X̃ = b (ĝδ + xᶜ)   (`sisl_semi_implicit_correction!`)
@kernel inbounds = true function _sisl_modal!(xᶜ, X̃, gδₒ, gPₒ, S, c_l, λ, E⁻ᵀ, E⁻¹H̃ᵀ, E⁻¹b̃, G, b, s, nharmonics, Nz, radius⁻¹)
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
    c = c_l[lm, 1]
    if b === nothing
        σ = scale_at(s, lm)
        xᶜ[lm, n] = σ * c * gP
        X̃[lm, n] = σ * gδ
    else
        β = beta_at(b, lm)
        λₙ = λ[1, n]
        δδ = β * c * (gP - β * λₙ * gδ) / (1 + β^2 * c * λₙ)
        xᶜ[lm, n] = δδ
        X̃[lm, n] = β * (gδ + δδ)
    end
end

# One thread per harmonic and layer: the divergent wind (times cos φ) of δ̂ᶜ = xᶜ Eᵀ and Î = X̃ Eᵀ
@kernel inbounds = true function _sisl_layer_corrections!(W, xᶜ, X̃, Eᵀ, G, degrees, lmax, nharmonics, Nz, radius)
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

# x.u += U/c, x.v += V/c, x.ρχ −= (ρ/Π) 𝒜 Ĩ; and −p̄ Δσᵀ Ĩ in column 3Nz + 1 for the correction of pˢ
@kernel function _apply_sisl_corrections!(u, v, ρχ, F, Nz, coslat⁻¹, 𝒜ᵀ, Δσ, ρ, Π, pˢ)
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

# The batched pass: x (u, v, ρχ, pˢ) += the corrections of (xᶜ, X̃) of the modal formula applied to the state δ.
# b = nothing gives L δ (with the per-degree scale s or nothing), b (scalar or per degree) the solve.
function sisl_batched_pass!(x, δ, fast, op, model, T::BatchedSpectralTransform, ρχ_name, b, s)
    grid = model.grid
    arch = grid.architecture
    Nz = size(grid, 3)
    SISL_BATCHED_CALLS[] += 1
    R = fast.batched
    frozen = fast.frozen
    m = fast.modal[1]
    ensure_columns!(T, 3Nz + 1)
    F = T.scratch.grid
    tangent = model isa MoistSpectralHydrostaticModel && use_buoyancy_tangent() ? fast.tangent : nothing
    δρq = isnothing(tangent) ? () : map(name -> δ[name], water_mass_names(model))
    launch!(arch, grid, :xyz, _pack_sisl_state!, F, δ.u, δ.v, δ[ρχ_name], δρq, δ.pˢ, op.coslat, frozen.Π, frozen.ρ, frozen.pˢ, tangent, Nz)
    analysis!(T.scratch.spectral, F, T, arch, 3Nz + 1)
    launch_transform_kernel!(arch, _sisl_modal!, (T.nharmonics, Nz), m.x, m.y, m.gδ, m.gP, T.scratch.spectral, fast.c_l, fast.λ,
                             R.E⁻ᵀ, R.E⁻¹H̃ᵀ, R.E⁻¹b̃, T.gradients, b, s, T.nharmonics, Nz, inv(T.radius))
    launch_transform_kernel!(arch, _sisl_layer_corrections!, (T.nharmonics, Nz), T.scratch.spectral_work, m.x, m.y, R.Eᵀ,
                             T.gradients, T.degrees, T.lmax, T.nharmonics, Nz, T.radius)
    synthesis!(F, T.scratch.spectral_work, T, arch, 3Nz)
    launch!(arch, grid, :xyz, _apply_sisl_corrections!, x.u, x.v, x[ρχ_name], F, Nz, T.coslat⁻¹, fast.𝒜ᵀ, fast.Δσ,
            frozen.ρ, frozen.Π, frozen.pˢ)
    # the correction of pˢ without its global mean (l = 0) and below the last degree
    δpˢ = view(F, :, 3Nz+1:3Nz+1)
    ŝ = view(T.scratch.spectral, :, 1:1)
    analysis!(T.scratch.spectral, δpˢ, T, arch, 1)
    ŝ .*= (T.degrees .< T.lmax)
    fill!(view(T.scratch.spectral, 1:1, 1:1), 0)
    synthesis!(δpˢ, T.scratch.spectral, T, arch, 1)
    launch!(arch, grid, :xy, _add_surface_column!, x.pˢ, F, 3Nz + 1)
    return x
end

#####
##### The gradient of the 2-D s′ of the SL ln pS step (`_sllnps_residual`): one column in, two out
#####

@kernel inbounds = true function _sisl_surface_gradient!(W, S, G, degrees, orders, lmax, nharmonics, radius⁻¹)
    lm, _ = @index(Global, NTuple)
    gx, gy = spectral_gradient(S, lm, 1, G, degrees, orders, lmax, nharmonics)
    W[lm, 1] = gx * radius⁻¹
    W[lm, 2] = gy * radius⁻¹
end

# (∂ₓs, ∂ᵧs) on the grid of the 2-D field s (a vector of the points), below the last degree, as `grid_gradient!`
function sisl_batched_surface_gradient(s, T::BatchedSpectralTransform, arch)
    ensure_columns!(T, 2)
    F = T.scratch.grid
    view(F, :, 1) .= s
    analysis!(T.scratch.spectral, F, T, arch, 1)
    launch_transform_kernel!(arch, _sisl_surface_gradient!, (T.nharmonics, 1), T.scratch.spectral_work, T.scratch.spectral,
                             T.gradients, T.degrees, T.orders, T.lmax, T.nharmonics, inv(T.radius))
    synthesis!(F, T.scratch.spectral_work, T, arch, 2)
    c⁻¹ = vec(T.coslat⁻¹)
    return view(F, :, 1) .* c⁻¹, view(F, :, 2) .* c⁻¹
end

#####
##### The derivatives of the transportless tendencies (`compute_spectral_derivatives!(::SemiLagrangianTransport, …)`):
##### D = ∇·(m𝐕) per layer, ∇Φ and ∇Π in one pass of 4Nz columns in and 5Nz out, into SISL's grid scratch.
##### (The field-by-field method also forms Fθ, which the SL tendencies do not read: not formed here.)
#####

@kernel function _pack_sl_derivative_fields!(F, grid, u, v, ρ, Φ, Π, coslat, Δz, A, B, pˢ, g)
    i, j, k = @index(Global, NTuple)
    Nz = size(grid, 3)
    @inbounds begin
        c = coslat[i, 1]
        m = flux_layer_mass(i, j, k, grid, ρ, Δz, A, B, pˢ, g)
        F[i, k] = m * u[i, j, k] / c
        F[i, Nz + k] = m * v[i, j, k] / c
        F[i, 2Nz + k] = Φ[i, j, k]
        F[i, 3Nz + k] = Π[i, j, k]
    end
end

@kernel inbounds = true function _sl_spectral_derivatives!(W, S, G, degrees, orders, lmax, nharmonics, Nz, radius⁻¹)
    lm, k = @index(Global, NTuple)
    W[lm, k] = truncated_divergence(S, lm, k, Nz + k, G, degrees, lmax, nharmonics) * radius⁻¹
    Eˣ, Eʸ = spectral_gradient(S, lm, 2Nz + k, G, degrees, orders, lmax, nharmonics)
    W[lm, Nz + k] = Eˣ * radius⁻¹
    W[lm, 2Nz + k] = Eʸ * radius⁻¹
    Πˣ, Πʸ = spectral_gradient(S, lm, 3Nz + k, G, degrees, orders, lmax, nharmonics)
    W[lm, 3Nz + k] = Πˣ * radius⁻¹
    W[lm, 4Nz + k] = Πʸ * radius⁻¹
end

function sisl_batched_derivatives!(model, op, T::BatchedSpectralTransform)
    SISL_BATCHED_CALLS[] += 1000
    grid = model.grid
    arch = grid.architecture
    dynamics = model.dynamics
    Nz = size(grid, 3)
    g = model.thermodynamic_constants.gravitational_acceleration
    ensure_columns!(T, 5Nz)
    F = T.scratch.grid
    launch!(arch, grid, :xyz, _pack_sl_derivative_fields!, F, grid, model.velocities.u, model.velocities.v, dynamics.density,
            dynamics.geopotential, dynamics.exner_function, op.coslat, op.layer_thickness, dynamics.pressure_coefficient,
            dynamics.surface_pressure_coefficient, dynamics.surface_pressure, g)
    analysis!(T.scratch.spectral, F, T, arch, 4Nz)
    launch_transform_kernel!(arch, _sl_spectral_derivatives!, (T.nharmonics, Nz), T.scratch.spectral_work, T.scratch.spectral,
                             T.gradients, T.degrees, T.orders, T.lmax, T.nharmonics, Nz, inv(T.radius))
    synthesis!(F, T.scratch.spectral_work, T, arch, 5Nz)
    G = op.grid_scratch
    c⁻¹ = T.coslat⁻¹
    grid_data(G.D) .= view(F, :, 1:Nz)
    grid_data(G.Eˣ) .= view(F, :, Nz+1:2Nz) .* c⁻¹
    grid_data(G.Eʸ) .= view(F, :, 2Nz+1:3Nz) .* c⁻¹
    grid_data(G.Πˣ) .= view(F, :, 3Nz+1:4Nz) .* c⁻¹
    grid_data(G.Πʸ) .= view(F, :, 4Nz+1:5Nz) .* c⁻¹
    return nothing
end
