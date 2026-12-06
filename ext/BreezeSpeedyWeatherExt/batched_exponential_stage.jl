#####
##### A stage of MIS3C-exponential with the batched transform
#####
##### The arithmetic of `modal_tendencies!`, `modal_stage!`, the recombination of the stage and
##### `add_spectral_corrections!`, in one analysis and one synthesis of all the fields, with the modal
##### solve, the vertical-mode products and the recombination each in one kernel.
#####

using Breeze.PressureLevelDiscretization: scalar_density_from_layer_mass

# c x, or zero where the coefficient is: the registers of the later stages are not yet written
@inline scaled(c, x) = ifelse(c == 0, zero(x), c * x)

# The recombination of stage tendencies and stage increments: Σⱼ bⱼ Gⱼ + Σⱼ aⱼ ΔYⱼ
@inline stage_sum(i, j, k, G, ΔY, b, a) =
    @inbounds scaled(b[1], G[1][i, j, k]) + scaled(b[2], G[2][i, j, k]) + scaled(b[3], G[3][i, j, k]) +
              scaled(a[1], ΔY[1][i, j, k]) + scaled(a[2], ΔY[2][i, j, k])

# The gravity-wave tendencies of the stage: stored (those of ρθ as tendencies of its mass per unit
# area on a pressure-level grid), and packed for the analysis as Gu/c, Gv/c, Πⁿ Gρθ/ρⁿ and Gpˢ/pˢⁿ
@kernel function _pack_stage_tendencies!(F, Gᵢ, Gⁿ, grid, coslat, Πⁿ, ρⁿ, pˢⁿ)
    i, j, k = @index(Global, NTuple)
    Nz = size(grid, 3)
    @inbounds begin
        c = coslat[i, 1]
        Gu = Gⁿ.u[i, j, k]
        Gv = Gⁿ.v[i, j, k]
        Gρθ = layer_mass_tendency(i, j, k, grid, Gⁿ.ρθ[i, j, k])
        Gᵢ.u[i, j, k] = Gu
        Gᵢ.v[i, j, k] = Gv
        Gᵢ.ρθ[i, j, k] = Gρθ
        F[i, k] = Gu / c
        F[i, Nz + k] = Gv / c
        F[i, 2Nz + k] = Πⁿ[i, k] * Gρθ / ρⁿ[i, k]
        if k == 1
            Gpˢ = Gⁿ.pˢ[i, j, 1]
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

# One thread per harmonic and layer: the corrections back in layers, δ̂ᶜ = xᶜ Eᵀ and Î = X̃ Eᵀ, and the
# coefficients of the divergent wind of δ̂ᶜ (times cos φ)
@kernel inbounds = true function _layer_corrections!(W, xᶜ, X̃, Eᵀ, G, degrees, lmax, nharmonics, Nz, radius)
    lm, k = @index(Global, NTuple)
    lm⁻ = previous_harmonic(lm, nharmonics)
    lm⁺ = next_harmonic(lm, nharmonics)

    δ⁻ = zero(eltype(W))
    δ = zero(eltype(W))
    δ⁺ = zero(eltype(W))
    I = zero(eltype(W))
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

# The increments of the stage of u, v and ρθ: the multirate recombination on the grid plus the
# corrections from the synthesis F of (U, V, Ĩ); the stage state of u and v (and of ρθ where its
# increment is that of ρθ itself, see `set_stage_state!`); and -pˢⁿ Δσᵀ Ĩ for the correction of pˢ
@kernel function _apply_stage_corrections!(ΔYᵢ, state, U⁰, G, ΔY, F, Nz, coslat⁻¹, 𝒜ᵀ, Δσ, ρⁿ, Πⁿ, pˢⁿ, b, a, ::Val{set_scalar}) where set_scalar
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        c⁻¹ = coslat⁻¹[i, 1]

        𝒜Ĩ = zero(eltype(F))
        for k′ in 1:Nz
            𝒜Ĩ = muladd(F[i, 2Nz + k′], 𝒜ᵀ[k′, k], 𝒜Ĩ)
        end

        δu = stage_sum(i, j, k, G.u, ΔY.u, b, a) + F[i, k] * c⁻¹
        δv = stage_sum(i, j, k, G.v, ΔY.v, b, a) + F[i, Nz + k] * c⁻¹
        δρθ = stage_sum(i, j, k, G.ρθ, ΔY.ρθ, b, a) - ρⁿ[i, k] / Πⁿ[i, k] * 𝒜Ĩ

        ΔYᵢ.u[i, j, k] = δu
        ΔYᵢ.v[i, j, k] = δv
        ΔYᵢ.ρθ[i, j, k] = δρθ
        state.u[i, j, k] = U⁰.u[i, j, k] + δu
        state.v[i, j, k] = U⁰.v[i, j, k] + δv
        if set_scalar
            state.ρθ[i, j, k] = U⁰.ρθ[i, j, k] + δρθ
        end

        if k == 1
            ΣĨ = zero(eltype(F))
            for k′ in 1:Nz
                ΣĨ = muladd(F[i, 2Nz + k′], Δσ[k′, 1], ΣĨ)
            end
            F[i, 3Nz + 1] = - pˢⁿ[i, 1] * ΣĨ
        end
    end
end

# The increment and the stage state of pˢ. Its correction is the synthesis F of the projection of
# -pˢⁿ Δσᵀ Ĩ without its global mean, the harmonic l = 0 of coefficient ŝ₀: the fast waves move mass
# without creating it.
@kernel function _apply_surface_pressure_correction!(ΔYᵢ, pˢ, pˢ⁰, G, ΔY, F, S, mean_polynomial, Nz, b, a)
    i, j = @index(Global, NTuple)
    @inbounds begin
        δ = stage_sum(i, j, 1, G, ΔY, b, a) + (F[i, 3Nz + 1] - real(S[1, 1]) * mean_polynomial)
        ΔYᵢ[i, j, 1] = δ
        pˢ[i, j, 1] = pˢ⁰[i, j, 1] + δ
    end
end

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

field_data(fields, names) = NamedTuple{names}(map(name -> fields[name], names))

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

    # The tendencies of the other prognostic fields, as in the field-by-field stage
    other_names = filter(name -> name ∉ gravity_wave_names, names)
    for name in other_names
        copy_parent!(Gᵢ[name], ts.Gⁿ[name])
    end
    store_previous_surface_pressure!(grid)
    convert_tendencies_to_layer_mass!(grid, Gᵢ, filter(name -> name ∈ other_names, scalar_names))

    launch!(arch, grid, :xyz, _pack_stage_tendencies!, T.grid, field_data(Gᵢ, gravity_wave_names),
            field_data(ts.Gⁿ, gravity_wave_names), grid, op.coslat, frozen.Π, frozen.ρ, frozen.pˢ)

    analysis!(T.spectral, T.grid, T, arch, 3Nz + 1)

    R = fast.batched
    xᶜ = fast.scratch.fG
    X̃ = fast.scratch.X
    launch_transform_kernel!(arch, _modal_stage!, (T.nharmonics, Nz),
                             modal[i].x, modal[i].y, modal[i].gδ, modal[i].gP, xᶜ, X̃, T.spectral, previous_stages(modal, i),
                             fast.tables[i], fast.c_l, fast.λ, R.E⁻ᵀ, R.E⁻¹H̃ᵀ, R.E⁻¹b̃, T.gradients,
                             stage_coefficients(tableau, i, Δt, FT), T.nharmonics, Nz, inv(T.radius))

    launch_transform_kernel!(arch, _layer_corrections!, (T.nharmonics, Nz), T.spectral_work, xᶜ, X̃, R.Eᵀ,
                             T.gradients, T.degrees, T.lmax, T.nharmonics, Nz, T.radius)

    synthesis!(T.grid, T.spectral_work, T, arch, 3Nz)

    # Recombination coefficients: Δt βᵢⱼ of the stage tendencies and αᵢⱼ + γᵢⱼ of the stage increments
    b = ntuple(j -> convert(FT, j ≤ i ? Δt * β[i, j] : 0), 3)
    a = ntuple(j -> convert(FT, j < i ? α[i, j] + γ[i, j] : 0), 2)
    stage_fields(name) = (map(G -> G[name], ts.stage_tendencies), (ts.stage_increments[1][name], ts.stage_increments[2][name]))
    column_names = (:u, :v, :ρθ)
    G = NamedTuple{column_names}(map(name -> stage_fields(name)[1], column_names))
    ΔY = NamedTuple{column_names}(map(name -> stage_fields(name)[2], column_names))
    scalar_is_density = !(grid isa PressureLevelGrid)

    launch!(arch, grid, :xyz, _apply_stage_corrections!, field_data(ΔYᵢ, column_names), field_data(prognostic, column_names),
            field_data(U⁰, column_names), G, ΔY, T.grid, Nz, T.coslat⁻¹, fast.𝒜ᵀ, fast.Δσ, frozen.ρ, frozen.Π, frozen.pˢ,
            b, a, Val(scalar_is_density))

    surface = view(T.grid, :, 3Nz+1:3Nz+1)
    analysis!(T.spectral, surface, T, arch, 1)
    synthesis!(surface, T.spectral, T, arch, 1)

    Gpˢ, ΔYpˢ = stage_fields(:pˢ)
    launch!(arch, grid, :xy, _apply_surface_pressure_correction!, ΔYᵢ.pˢ, prognostic.pˢ, U⁰.pˢ, Gpˢ, ΔYpˢ,
            T.grid, T.spectral, T.mean_polynomial, Nz, b, a)

    # The scalars of a pressure-level grid take their density from their mass per unit area at the
    # new surface pressure
    scalar_is_density || set_scalar_sum!(prognostic.ρθ, U⁰.ρθ, ΔYᵢ.ρθ)

    # The other prognostic fields: the plain recombination
    for name in other_names
        Gₙ, ΔYₙ = stage_fields(name)
        parent(ΔYᵢ[name]) .= scaled.(b[1], parent(Gₙ[1])) .+ scaled.(b[2], parent(Gₙ[2])) .+ scaled.(b[3], parent(Gₙ[3])) .+
                             scaled.(a[1], parent(ΔYₙ[1])) .+ scaled.(a[2], parent(ΔYₙ[2]))
        set_stage_state!(grid, prognostic[name], U⁰[name], ΔYᵢ[name], Val(name ∈ scalar_names))
    end

    return nothing
end
