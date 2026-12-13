#####
##### Operations of the dynamics' spectral operator that the semi-Lagrangian semi-implicit stepper uses (D89: ONE transform
##### object, owned by the dynamics, for every stepper). The methods here are the field-by-field ones (an operator with
##### N × Nz scratch); the batched operator (`BatchedOperator`) adds its own.
#####
#####   modal_pass!(x, δ, fast, op, model, ρχ_name; solve, scale)   x += the modal formula of `fast` applied to the state δ
#####   layer_derivatives!(op, model, Φ, Π)                        D of the mass flux per layer, ∇Φ, ∇Π, read back through
#####                                                              mass_flux_divergence(op), geopotential_gradient_fields(op),
#####                                                              exner_gradient_fields(op)
#####   surface_gradient(op, s)                                    (∂ₓs, ∂ᵧs) of a 2-D field of the points, below the last degree
#####   layer_velocity_divergence!(out, op, u, v)                  δ of the layer winds (N × Nz)
#####

"""
    modal_pass!(x, δ, fast, op, model, ρχ_name; solve = nothing, scale = nothing)

Add to the state `x` (u, v, ρχ, pˢ) the corrections of the gravity-wave operator `fast` (`SpectralGravityWaveOperator`, stage 1)
applied in vertical modes to the state `δ`. Per harmonic and mode, with ĝδ, ĝP the modal coefficients of δ:
- `solve = nothing`: the linear tendency L δ, xᶜ = c_ℓ ĝP, X̃ = ĝδ (each times the per-degree `scale` when given);
- `solve = b` (scalar or per degree): the semi-implicit solve of (I − b L) δx = b L δ,
  xᶜ = b c_ℓ (ĝP − b λ ĝδ)/(1 + b² c_ℓ λ), X̃ = b (ĝδ + xᶜ).
The layer values xᶜ Eᵀ and X̃ Eᵀ map back to the fields as MIS's `add_spectral_corrections!`.
"""
function modal_pass!(x, δ, fast, op, model, ρχ_name; solve = nothing, scale = nothing)
    S = op.spectral_scratch
    m = fast.modal[1]
    modal_tendencies!(fast, op, model, δ, 1, ρχ_name)        # m.gδ, m.gP
    if isnothing(solve)
        m.x .= fast.c_l .* m.gP
        isnothing(scale) || (m.x .*= scale; m.gδ .*= scale)
        mul!(S.c.data, m.x, fast.Eᵀ)
        mul!(S.d.data, m.gδ, fast.Eᵀ)
    else
        b = solve; c = fast.c_l; λ = fast.λ
        @. m.x = b * c * (m.gP - b * λ * m.gδ) / (1 + b^2 * c * λ)
        @. m.y = b * (m.gδ + m.x)
        mul!(S.c.data, m.x, fast.Eᵀ)
        mul!(S.d.data, m.y, fast.Eᵀ)
    end
    add_spectral_corrections!(x, fast, op, ρχ_name)
    return x
end

"""
    layer_derivatives!(op, model, Φ, Π)

The derivatives of the semi-Lagrangian tendencies: the divergence of the mass flux per layer (continuity), ∇Φ and ∇Π of the
layer fields `Φ`, `Π` (N × Nz). Read them with `mass_flux_divergence(op)`, `geopotential_gradient_fields(op)` /
`geopotential_gradient(i, k, ∇Φ)` and `exner_gradient_fields(op)` / `exner_gradient(i, k, ∇Π)`.
"""
function layer_derivatives!(op, model, Φ, Π)
    G = op.grid_scratch
    u = columns(model.velocities.u)
    v = columns(model.velocities.v)
    ρ = columns(model.dynamics.density)
    χ = columns(flux_carried_value(model.formulation))
    compute_flux_divergences!(model.grid, model, op, u, v, ρ, χ)   # D (and Fθ, unread by the SL tendencies)
    grid_data(G.work) .= Φ
    grid_gradient!(G.Eˣ, G.Eʸ, G.work, op)
    grid_data(G.work) .= Π
    grid_gradient!(G.Πˣ, G.Πʸ, G.work, op)
    return nothing
end

geopotential_gradient_fields(op) = (grid_data(op.grid_scratch.Eˣ), grid_data(op.grid_scratch.Eʸ))
@inline geopotential_gradient(i, k, ∇Φ::Tuple) = @inbounds (∇Φ[1][i, k], ∇Φ[2][i, k])   # as `exner_gradient`

"""
    surface_gradient(op, s)

(∂ₓs, ∂ᵧs) of the 2-D field `s` (a vector of the points), below the last degree, as `grid_gradient!`.
"""
function surface_gradient(op, s)
    G = op.grid_scratch
    grid_data(G.work) .= reshape(s, :, 1)                    # replicated over the levels; the gradient of level 1
    gx = similar(G.work); gy = similar(G.work)
    grid_gradient!(gx, gy, G.work, op)
    return view(grid_data(gx), :, 1), view(grid_data(gy), :, 1)
end

"""
    layer_velocity_divergence!(out, op, u, v)

The divergence of the layer winds `u`, `v` (N × Nz) into `out` (N × Nz).
"""
function layer_velocity_divergence!(out, op, u, v)
    G = op.grid_scratch
    S = op.spectral_scratch
    c = op.coslat
    grid_data(G.U) .= u ./ c
    grid_data(G.V) .= v ./ c
    to_spectral!(S.a, G.U, op)
    to_spectral!(S.b, G.V, op)
    divergence!(S.c, S.a, S.b, op.transform; radius = op.radius)
    to_grid!(G.work, S.c, op)
    out .= grid_data(G.work)
    return out
end
