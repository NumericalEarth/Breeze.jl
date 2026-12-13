#####
##### The linear gravity-wave operator of a resting reference state, on the σ grid and on a pressure-level grid.
##### It belongs to no time stepper: the steppers build their fast or implicit operators from these matrices.
#####

#####
##### The vertical operator (§1 of the design), built on the CPU in Float64
#####

# Layer and face Exner functions of `layer_exner_function` at the surface pressure pˢ in pure σ
function reference_exner_functions(σ, pˢ, pˢᵗ, κ)
    Nz = length(σ) - 1
    Πᶠ = [(σ[k] * pˢ / pˢᵗ)^κ for k in 1:Nz+1]
    Π = [(σ[k] * Πᶠ[k] - σ[k+1] * Πᶠ[k+1]) / ((1 + κ) * (σ[k] - σ[k+1])) for k in 1:Nz]
    return Π, Πᶠ
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return `(; M, H̃, 𝒜, b̃, Δσ, σ, Π, Πᶠ)` of the linear gravity-wave operator about a resting state with layer
temperatures `Tr` (a vector, or a number for isothermal) on the σ faces `σ` (ground first). `σ` is
returned as the Float64 faces the operator was built on, and `Π`, `Πᶠ` are the layer and face Exner
functions of `reference_exner_functions(σ, pˢ, pˢᵗ, κ)` that define it, so that a reference potential
temperature `Tr ./ Π` is that of the operator exactly.
"""
# SISL-only options (defaults reproduce the shared operator exactly; MIS passes none of them):
#   exner_top_floor: the top face's σ is floored at this value for the reference Exner functions only (a σ0 top face at 0
#     makes the top layer's Π = Πᶠ/(1 + κ) and θ_ref = T_r/Π very large);
#   strat_scale_top, ntop: scale the stratification entries (A) of the top `ntop` rows (0 = their reference θ advection explicit);
#   tr_top: the reference temperature of the top `ntop` layers (nothing = the isothermal T_r).
function vertical_gravity_wave_matrices(σ, Tr; κ, cᵖᵈ, pˢᵗ = 1e5, pˢ = 1e5, exner_top_floor = 0.0, strat_scale_top = 1.0, ntop = 0, tr_top = nothing)
    σ = collect(Float64, σ)
    Nz = length(σ) - 1
    Tr = Tr isa Number ? fill(Float64(Tr), Nz) : collect(Float64, Tr)
    isnothing(tr_top) || (Tr[Nz-ntop+1:Nz] .= Float64(tr_top))   # SISL-only: a lower reference temperature in the top ntop layers
    Δσ = [σ[k] - σ[k+1] for k in 1:Nz]
    σΠ = copy(σ); σΠ[end] = max(σΠ[end], Float64(exner_top_floor))
    Π, Πᶠ = reference_exner_functions(σΠ, pˢ, pˢᵗ, κ)
    θ = Tr ./ Π

    H = zeros(Nz, Nz)
    for k in 1:Nz
        for j in 1:k-1
            H[k, j] = cᵖᵈ * (Πᶠ[j] - Πᶠ[j+1])
        end
        H[k, k] = cᵖᵈ * (Πᶠ[k] - Π[k])
    end

    # Running sums of continuity, W = S δ on faces 1..Nz+1
    S = zeros(Nz + 1, Nz)
    for k in 2:Nz, j in 1:Nz
        S[k, j] = Δσ[j] * ((1 - σ[k]) - (j < k ? 1 : 0))
    end

    # Interface θ of `interface_potential_temperature`
    θᶠ = zeros(Nz + 1)
    for k in 2:Nz
        ΔΠ⁻ = Π[k-1] - Πᶠ[k]
        ΔΠ⁺ = Πᶠ[k] - Π[k]
        θᶠ[k] = (ΔΠ⁻ * θ[k-1] + ΔΠ⁺ * θ[k]) / (ΔΠ⁻ + ΔΠ⁺)
    end

    A = zeros(Nz, Nz + 1)
    for k in 1:Nz
        k > 1 && (A[k, k] = (θ[k] - θᶠ[k]) / Δσ[k])
        k < Nz && (A[k, k+1] = (θᶠ[k+1] - θ[k]) / Δσ[k])
    end
    for k in Nz-ntop+1:Nz
        A[k, :] .*= strat_scale_top
    end

    H̃ = H * LinearAlgebra.Diagonal(1 ./ Π)
    𝒜 = LinearAlgebra.Diagonal(Π) * A * S + Tr * transpose(Δσ)
    b̃ = κ * cᵖᵈ .* Tr .- (1 - κ) .* (H * θ)
    M = H̃ * 𝒜 + b̃ * transpose(Δσ)

    return (; M, H̃, 𝒜, b̃, Δσ, σ, Π, Πᶠ)
end

# The matrices of the grid, from its σ faces z = 1 - σ
function grid_gravity_wave_matrices(grid, model, Tr; κ, cᵖᵈ, pˢᵗ, kw...)
    σ = 1 .- collect(Float64, Array(Oceananigans.Grids.znodes(on_architecture(CPU(), grid), Face())))
    return vertical_gravity_wave_matrices(σ, Tr; κ, cᵖᵈ, pˢᵗ, kw...)
end

# On a pressure-level grid, whose model top is at pᵗ ≥ 0, the reference is the σ operator of the mass
# above the model top taken out: σ = (p - pᵗ) / (pˢ - pᵗ) on the
# faces, with μ = pˢ′ / (pˢ - pᵗ) and the layer mass Δp / g in the place of ρ. For p = pᵗ + σ (pˢ - pᵗ),
# that is A = pᵗ (1 - σ) and B = σ, the continuity and the potential temperature parts of the operator are
# those of the model at any surface pressure. Its Exner functions are those of the pressure σ pˢ with
# pˢ = 1e5 Pa (the default of `vertical_gravity_wave_matrices`), that is (σ 1e5 / pˢᵗ)^κ, which differ
# from the model's by O(pᵗ / p): a reference choice, consistent in correction form. With pᵗ = 0 the
# faces are σ = p / pˢᵗ and the operator is that of the σ grid. For other hybrid coefficients σ is taken at the standard
# pressure, and the operator is a reference only: the stages are consistent with any reference
# (correction form), and their stability is to be checked.
function grid_gravity_wave_matrices(grid::PressureLevelGrid, model, Tr; κ, cᵖᵈ, pˢᵗ, kw...)
    Nz = size(grid, 3)
    z = on_architecture(CPU(), grid.z)
    p = [Float64(z.pressure_coefficient[k]) + Float64(z.surface_pressure_coefficient[k]) * Float64(pˢᵗ) for k in 1:Nz+1]
    σ = (p .- p[end]) ./ (p[1] - p[end])
    σ[1] = 1
    σ[end] = 0
    return vertical_gravity_wave_matrices(σ, Tr; κ, cᵖᵈ, pˢᵗ, kw...)
end
