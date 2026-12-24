#####
##### Terrain-aware horizontal derivatives on TerrainFollowingGrid grids
#####
##### Oceananigans applies the chain-rule horizontal-derivative correction
#####
#####   (∂ϕ/∂x)_z = (∂ϕ/∂x)_r − (∂z/∂x)_r · (∂ϕ/∂z)
#####
##### only on `AbstractMutableGrid` (alias `AMG`), which is keyed on the concrete
##### `MutableVerticalDiscretization`. Our `TerrainFollowingVerticalDiscretization`
##### is *not* a subtype of `MutableVerticalDiscretization`, so the AMG methods do
##### not catch and the substepper / advection silently fall back to a flat-grid
##### derivative — which is the source of the slow-blowup TFVD instability.
#####
##### Until `AbstractMutableGrid` is widened upstream to admit other mutable
##### coordinates (the "option 2" PR to Oceananigans), this file mirrors the AMG
##### `∂x_z*` / `∂y_z*` / chain-rule `∂x*` / `∂y*` / number-disambiguation methods
##### onto `TerrainFollowingGrid`. The implementations copy the AMG bodies in
##### `Oceananigans/.../mutable_immersed_grid.jl`, except for `interior_ℑzᵃᵃᶜ`: they use δx(znode)·Δx⁻¹ for
##### the metric slope so that the chain rule cancels discretely for z-only
##### fields (using the analytic ∂z∂x from the formulation here instead would
##### leave a non-cancelling roundoff).
#####

using Oceananigans.Operators: δxᶠᶜᶜ, δxᶜᶜᶜ, δxᶠᶜᶠ, δxᶜᶠᶜ, δxᶠᶠᶜ, δxᶜᶜᶠ,
                              δyᶜᶠᶜ, δyᶜᶜᶜ, δyᶜᶠᶠ, δyᶠᶜᶜ, δyᶠᶠᶜ, δyᶜᶜᶠ,
                              Δx⁻¹ᶠᶜᶜ, Δx⁻¹ᶜᶜᶜ, Δx⁻¹ᶠᶜᶠ, Δx⁻¹ᶜᶠᶜ, Δx⁻¹ᶠᶠᶜ, Δx⁻¹ᶜᶜᶠ,
                              Δy⁻¹ᶜᶠᶜ, Δy⁻¹ᶜᶜᶜ, Δy⁻¹ᶜᶠᶠ, Δy⁻¹ᶠᶜᶜ, Δy⁻¹ᶠᶠᶜ, Δy⁻¹ᶜᶜᶠ,
                              Δrᵃᵃᶠ, ∂zᶜᶜᶠ, ∂zᶠᶜᶠ, ∂zᶜᶠᶠ, ∂zᶠᶠᶠ, ∂zᶜᶜᶜ,
                              ℑxᶜᵃᵃ, ℑyᵃᶜᵃ, ℑxzᶠᵃᶠ, ℑyzᵃᶠᶠ

const _C = Center
const _F = Face

#####
##### The vertical derivative in the chain rule of the constant-height horizontal derivative
#####
##### The chain rule needs ∂ϕ/∂z at the cell center beside a horizontal face, the average of the
##### face derivatives above and below. In the lowest cell the face below is the bottom boundary,
##### where the difference reads the halo, and the zero-gradient image of a cell-centered field makes
##### ∂ϕ/∂z vanish there (likewise on the top face). A perturbation pressure in hydrostatic balance
##### has ∂p′/∂z ≈ −g ρ′ at the ground, so the lowest cell kept only half of its slope correction:
##### a horizontal force of about slope · g ρ′ / 2, which feeds a growing near-surface mode over steep
##### terrain. The boundary faces take the derivative of the adjacent interior face instead.
#####

@inline chain_rule_face_index(k, grid) = clamp_level(k, 2, size(grid, 3), grid)

@inline chain_rule_∂zᶜᶜᶠ(i, j, k, grid, args...) =
    ∂zᶜᶜᶠ(i, j, chain_rule_face_index(k, grid), grid, args...)

#####
##### Coordinate slopes ∂z/∂x|_r and ∂z/∂y|_r at every stagger
#####
##### Use the discrete δx(znode)·Δx⁻¹ rather than the analytic ∂z∂x from the
##### formulation: that is what the chain-rule bodies below assume, and it
##### makes (∂z/∂x)_z = 0 hold to machine precision.
#####

@inline Oceananigans.Operators.∂x_zᶠᶜᶜ(i, j, k, grid::TerrainFollowingGrid) = δxᶠᶜᶜ(i, j, k, grid, znode, _C(), _C(), _C()) * Δx⁻¹ᶠᶜᶜ(i, j, k, grid)
@inline Oceananigans.Operators.∂x_zᶜᶜᶜ(i, j, k, grid::TerrainFollowingGrid) = δxᶜᶜᶜ(i, j, k, grid, znode, _F(), _C(), _C()) * Δx⁻¹ᶜᶜᶜ(i, j, k, grid)
@inline Oceananigans.Operators.∂x_zᶠᶜᶠ(i, j, k, grid::TerrainFollowingGrid) = δxᶠᶜᶠ(i, j, k, grid, znode, _C(), _C(), _F()) * Δx⁻¹ᶠᶜᶠ(i, j, k, grid)
@inline Oceananigans.Operators.∂x_zᶜᶠᶜ(i, j, k, grid::TerrainFollowingGrid) = δxᶜᶠᶜ(i, j, k, grid, znode, _F(), _F(), _C()) * Δx⁻¹ᶜᶠᶜ(i, j, k, grid)
@inline Oceananigans.Operators.∂x_zᶠᶠᶜ(i, j, k, grid::TerrainFollowingGrid) = δxᶠᶠᶜ(i, j, k, grid, znode, _C(), _F(), _C()) * Δx⁻¹ᶠᶠᶜ(i, j, k, grid)
@inline Oceananigans.Operators.∂x_zᶜᶜᶠ(i, j, k, grid::TerrainFollowingGrid) = δxᶜᶜᶠ(i, j, k, grid, znode, _F(), _C(), _F()) * Δx⁻¹ᶜᶜᶠ(i, j, k, grid)

@inline Oceananigans.Operators.∂y_zᶜᶠᶜ(i, j, k, grid::TerrainFollowingGrid) = δyᶜᶠᶜ(i, j, k, grid, znode, _C(), _C(), _C()) * Δy⁻¹ᶜᶠᶜ(i, j, k, grid)
@inline Oceananigans.Operators.∂y_zᶜᶜᶜ(i, j, k, grid::TerrainFollowingGrid) = δyᶜᶜᶜ(i, j, k, grid, znode, _C(), _F(), _C()) * Δy⁻¹ᶜᶜᶜ(i, j, k, grid)
@inline Oceananigans.Operators.∂y_zᶜᶠᶠ(i, j, k, grid::TerrainFollowingGrid) = δyᶜᶠᶠ(i, j, k, grid, znode, _C(), _C(), _F()) * Δy⁻¹ᶜᶠᶠ(i, j, k, grid)
@inline Oceananigans.Operators.∂y_zᶠᶜᶜ(i, j, k, grid::TerrainFollowingGrid) = δyᶠᶜᶜ(i, j, k, grid, znode, _F(), _F(), _C()) * Δy⁻¹ᶠᶜᶜ(i, j, k, grid)
@inline Oceananigans.Operators.∂y_zᶠᶠᶜ(i, j, k, grid::TerrainFollowingGrid) = δyᶠᶠᶜ(i, j, k, grid, znode, _F(), _C(), _C()) * Δy⁻¹ᶠᶠᶜ(i, j, k, grid)
@inline Oceananigans.Operators.∂y_zᶜᶜᶠ(i, j, k, grid::TerrainFollowingGrid) = δyᶜᶜᶠ(i, j, k, grid, znode, _C(), _F(), _F()) * Δy⁻¹ᶜᶜᶠ(i, j, k, grid)

#####
##### Number-argument disambiguation (derivative of a constant is zero)
#####

@inline Oceananigans.Operators.∂xᶠᶜᶜ(i, j, k, grid::TerrainFollowingGrid, c::Number) = zero(grid)
@inline Oceananigans.Operators.∂xᶜᶜᶜ(i, j, k, grid::TerrainFollowingGrid, c::Number) = zero(grid)
@inline Oceananigans.Operators.∂xᶠᶜᶠ(i, j, k, grid::TerrainFollowingGrid, c::Number) = zero(grid)
@inline Oceananigans.Operators.∂xᶜᶠᶜ(i, j, k, grid::TerrainFollowingGrid, c::Number) = zero(grid)
@inline Oceananigans.Operators.∂xᶠᶠᶜ(i, j, k, grid::TerrainFollowingGrid, c::Number) = zero(grid)

@inline Oceananigans.Operators.∂yᶜᶠᶜ(i, j, k, grid::TerrainFollowingGrid, c::Number) = zero(grid)
@inline Oceananigans.Operators.∂yᶜᶜᶜ(i, j, k, grid::TerrainFollowingGrid, c::Number) = zero(grid)
@inline Oceananigans.Operators.∂yᶜᶠᶠ(i, j, k, grid::TerrainFollowingGrid, c::Number) = zero(grid)
@inline Oceananigans.Operators.∂yᶠᶜᶜ(i, j, k, grid::TerrainFollowingGrid, c::Number) = zero(grid)
@inline Oceananigans.Operators.∂yᶠᶠᶜ(i, j, k, grid::TerrainFollowingGrid, c::Number) = zero(grid)

# `ℑzᵃᵃᶜ` without the bottom and top faces, where ∂ϕ/∂z would read the halos of ϕ: the lowest and
# highest cells extrapolate from the two interior faces nearest to them.
# TODO: propose upstream, since the AMG bodies of Oceananigans read the same halos.
@inline function interior_ℑzᵃᵃᶜ(i, j, k, grid, f, args...)
    Nz = size(grid, 3)
    Nz == 1 && return zero(grid) # No resolved vertical difference.
    Nz == 2 && return f(i, j, 2, grid, args...) # Only one interior face.

    k⁻ = clamp_level(k, 2, Nz - 1, grid)
    f⁻ = f(i, j, k⁻, grid, args...)
    f⁺ = f(i, j, k⁻ + 1, grid, args...)

    # Each difference samples the derivative midway between its two cell centers.
    # In r the midpoints are (Δr⁻ + Δr⁺) / 2 apart. Extrapolate by Δr⁻ / 2
    # at the bottom or Δr⁺ / 2 at the top, retaining the interior average.
    Δr⁻ = Δrᵃᵃᶠ(i, j, k⁻, grid)
    Δr⁺ = Δrᵃᵃᶠ(i, j, k⁻ + 1, grid)
    distance = ifelse(k == 1, Δr⁻, Δr⁺)
    nearest = ifelse(k == 1, f⁻, f⁺)
    extrapolated = nearest + (k⁻ - k) * (f⁻ - f⁺) * (distance / (Δr⁻ + Δr⁺))
    return ifelse(k == k⁻, (f⁻ + f⁺) / 2, extrapolated)
end

#####
##### Chain-rule-correct x-derivatives: (∂ϕ/∂x)_z = (∂ϕ/∂x)_r − (∂z/∂x)_r·(∂ϕ/∂z)
#####

@inline function Oceananigans.Operators.∂xᶠᶜᶜ(i, j, k, grid::TerrainFollowingGrid, ϕ)
    ∂x_at_r = δxᶠᶜᶜ(i, j, k, grid, ϕ) * Δx⁻¹ᶠᶜᶜ(i, j, k, grid)
    ∂z_ϕ = interior_ℑzᵃᵃᶜ(i, j, k, grid, ℑxᶠᵃᵃ, ∂zᶜᶜᶠ, ϕ)
    ∂x_z = Oceananigans.Operators.∂x_zᶠᶜᶜ(i, j, k, grid)
    return ∂x_at_r - ∂x_z * ∂z_ϕ
end

@inline function Oceananigans.Operators.∂xᶠᶜᶜ(i, j, k, grid::TerrainFollowingGrid, f::Function, args...)
    ∂x_at_r = δxᶠᶜᶜ(i, j, k, grid, f, args...) * Δx⁻¹ᶠᶜᶜ(i, j, k, grid)
    ∂z_ϕ = interior_ℑzᵃᵃᶜ(i, j, k, grid, ℑxᶠᵃᵃ, ∂zᶜᶜᶠ, f, args...)
    ∂x_z = Oceananigans.Operators.∂x_zᶠᶜᶜ(i, j, k, grid)
    return ∂x_at_r - ∂x_z * ∂z_ϕ
end

@inline function Oceananigans.Operators.∂xᶜᶜᶜ(i, j, k, grid::TerrainFollowingGrid, ϕ)
    ∂x_at_r = δxᶜᶜᶜ(i, j, k, grid, ϕ) * Δx⁻¹ᶜᶜᶜ(i, j, k, grid)
    ∂z_ϕ = interior_ℑzᵃᵃᶜ(i, j, k, grid, ℑxᶜᵃᵃ, ∂zᶠᶜᶠ, ϕ)
    ∂x_z = Oceananigans.Operators.∂x_zᶜᶜᶜ(i, j, k, grid)
    return ∂x_at_r - ∂x_z * ∂z_ϕ
end

@inline function Oceananigans.Operators.∂xᶜᶜᶜ(i, j, k, grid::TerrainFollowingGrid, f::Function, args...)
    ∂x_at_r = δxᶜᶜᶜ(i, j, k, grid, f, args...) * Δx⁻¹ᶜᶜᶜ(i, j, k, grid)
    ∂z_ϕ = interior_ℑzᵃᵃᶜ(i, j, k, grid, ℑxᶜᵃᵃ, ∂zᶠᶜᶠ, f, args...)
    ∂x_z = Oceananigans.Operators.∂x_zᶜᶜᶜ(i, j, k, grid)
    return ∂x_at_r - ∂x_z * ∂z_ϕ
end

@inline function Oceananigans.Operators.∂xᶠᶜᶠ(i, j, k, grid::TerrainFollowingGrid, ϕ)
    ∂x_at_r = δxᶠᶜᶠ(i, j, k, grid, ϕ) * Δx⁻¹ᶠᶜᶠ(i, j, k, grid)
    ∂z_ϕ = ℑxzᶠᵃᶠ(i, j, k, grid, ∂zᶜᶜᶜ, ϕ)
    ∂x_z = Oceananigans.Operators.∂x_zᶠᶜᶠ(i, j, k, grid)
    return ∂x_at_r - ∂x_z * ∂z_ϕ
end

@inline function Oceananigans.Operators.∂xᶠᶜᶠ(i, j, k, grid::TerrainFollowingGrid, f::Function, args...)
    ∂x_at_r = δxᶠᶜᶠ(i, j, k, grid, f, args...) * Δx⁻¹ᶠᶜᶠ(i, j, k, grid)
    ∂z_ϕ = ℑxzᶠᵃᶠ(i, j, k, grid, ∂zᶜᶜᶜ, f, args...)
    ∂x_z = Oceananigans.Operators.∂x_zᶠᶜᶠ(i, j, k, grid)
    return ∂x_at_r - ∂x_z * ∂z_ϕ
end

@inline function Oceananigans.Operators.∂xᶜᶠᶜ(i, j, k, grid::TerrainFollowingGrid, ϕ)
    ∂x_at_r = δxᶜᶠᶜ(i, j, k, grid, ϕ) * Δx⁻¹ᶜᶠᶜ(i, j, k, grid)
    ∂z_ϕ = interior_ℑzᵃᵃᶜ(i, j, k, grid, ℑxᶜᵃᵃ, ∂zᶠᶠᶠ, ϕ)
    ∂x_z = Oceananigans.Operators.∂x_zᶜᶠᶜ(i, j, k, grid)
    return ∂x_at_r - ∂x_z * ∂z_ϕ
end

@inline function Oceananigans.Operators.∂xᶜᶠᶜ(i, j, k, grid::TerrainFollowingGrid, f::Function, args...)
    ∂x_at_r = δxᶜᶠᶜ(i, j, k, grid, f, args...) * Δx⁻¹ᶜᶠᶜ(i, j, k, grid)
    ∂z_ϕ = interior_ℑzᵃᵃᶜ(i, j, k, grid, ℑxᶜᵃᵃ, ∂zᶠᶠᶠ, f, args...)
    ∂x_z = Oceananigans.Operators.∂x_zᶜᶠᶜ(i, j, k, grid)
    return ∂x_at_r - ∂x_z * ∂z_ϕ
end

@inline function Oceananigans.Operators.∂xᶠᶠᶜ(i, j, k, grid::TerrainFollowingGrid, ϕ)
    ∂x_at_r = δxᶠᶠᶜ(i, j, k, grid, ϕ) * Δx⁻¹ᶠᶠᶜ(i, j, k, grid)
    ∂z_ϕ = interior_ℑzᵃᵃᶜ(i, j, k, grid, ℑxᶠᵃᵃ, ∂zᶜᶠᶠ, ϕ)
    ∂x_z = Oceananigans.Operators.∂x_zᶠᶠᶜ(i, j, k, grid)
    return ∂x_at_r - ∂x_z * ∂z_ϕ
end

@inline function Oceananigans.Operators.∂xᶠᶠᶜ(i, j, k, grid::TerrainFollowingGrid, f::Function, args...)
    ∂x_at_r = δxᶠᶠᶜ(i, j, k, grid, f, args...) * Δx⁻¹ᶠᶠᶜ(i, j, k, grid)
    ∂z_ϕ = interior_ℑzᵃᵃᶜ(i, j, k, grid, ℑxᶠᵃᵃ, ∂zᶜᶠᶠ, f, args...)
    ∂x_z = Oceananigans.Operators.∂x_zᶠᶠᶜ(i, j, k, grid)
    return ∂x_at_r - ∂x_z * ∂z_ϕ
end

#####
##### Chain-rule-correct y-derivatives: (∂ϕ/∂y)_z = (∂ϕ/∂y)_r − (∂z/∂y)_r·(∂ϕ/∂z)
#####

@inline function Oceananigans.Operators.∂yᶜᶠᶜ(i, j, k, grid::TerrainFollowingGrid, ϕ)
    ∂y_at_r = δyᶜᶠᶜ(i, j, k, grid, ϕ) * Δy⁻¹ᶜᶠᶜ(i, j, k, grid)
    ∂z_ϕ = interior_ℑzᵃᵃᶜ(i, j, k, grid, ℑyᵃᶠᵃ, ∂zᶜᶜᶠ, ϕ)
    ∂y_z = Oceananigans.Operators.∂y_zᶜᶠᶜ(i, j, k, grid)
    return ∂y_at_r - ∂y_z * ∂z_ϕ
end

@inline function Oceananigans.Operators.∂yᶜᶠᶜ(i, j, k, grid::TerrainFollowingGrid, f::Function, args...)
    ∂y_at_r = δyᶜᶠᶜ(i, j, k, grid, f, args...) * Δy⁻¹ᶜᶠᶜ(i, j, k, grid)
    ∂z_ϕ = interior_ℑzᵃᵃᶜ(i, j, k, grid, ℑyᵃᶠᵃ, ∂zᶜᶜᶠ, f, args...)
    ∂y_z = Oceananigans.Operators.∂y_zᶜᶠᶜ(i, j, k, grid)
    return ∂y_at_r - ∂y_z * ∂z_ϕ
end

@inline function Oceananigans.Operators.∂yᶜᶜᶜ(i, j, k, grid::TerrainFollowingGrid, ϕ)
    ∂y_at_r = δyᶜᶜᶜ(i, j, k, grid, ϕ) * Δy⁻¹ᶜᶜᶜ(i, j, k, grid)
    ∂z_ϕ = interior_ℑzᵃᵃᶜ(i, j, k, grid, ℑyᵃᶜᵃ, ∂zᶜᶠᶠ, ϕ)
    ∂y_z = Oceananigans.Operators.∂y_zᶜᶜᶜ(i, j, k, grid)
    return ∂y_at_r - ∂y_z * ∂z_ϕ
end

@inline function Oceananigans.Operators.∂yᶜᶜᶜ(i, j, k, grid::TerrainFollowingGrid, f::Function, args...)
    ∂y_at_r = δyᶜᶜᶜ(i, j, k, grid, f, args...) * Δy⁻¹ᶜᶜᶜ(i, j, k, grid)
    ∂z_ϕ = interior_ℑzᵃᵃᶜ(i, j, k, grid, ℑyᵃᶜᵃ, ∂zᶜᶠᶠ, f, args...)
    ∂y_z = Oceananigans.Operators.∂y_zᶜᶜᶜ(i, j, k, grid)
    return ∂y_at_r - ∂y_z * ∂z_ϕ
end

@inline function Oceananigans.Operators.∂yᶜᶠᶠ(i, j, k, grid::TerrainFollowingGrid, ϕ)
    ∂y_at_r = δyᶜᶠᶠ(i, j, k, grid, ϕ) * Δy⁻¹ᶜᶠᶠ(i, j, k, grid)
    ∂z_ϕ = ℑyzᵃᶠᶠ(i, j, k, grid, ∂zᶜᶜᶜ, ϕ)
    ∂y_z = Oceananigans.Operators.∂y_zᶜᶠᶠ(i, j, k, grid)
    return ∂y_at_r - ∂y_z * ∂z_ϕ
end

@inline function Oceananigans.Operators.∂yᶜᶠᶠ(i, j, k, grid::TerrainFollowingGrid, f::Function, args...)
    ∂y_at_r = δyᶜᶠᶠ(i, j, k, grid, f, args...) * Δy⁻¹ᶜᶠᶠ(i, j, k, grid)
    ∂z_ϕ = ℑyzᵃᶠᶠ(i, j, k, grid, ∂zᶜᶜᶜ, f, args...)
    ∂y_z = Oceananigans.Operators.∂y_zᶜᶠᶠ(i, j, k, grid)
    return ∂y_at_r - ∂y_z * ∂z_ϕ
end

@inline function Oceananigans.Operators.∂yᶠᶜᶜ(i, j, k, grid::TerrainFollowingGrid, ϕ)
    ∂y_at_r = δyᶠᶜᶜ(i, j, k, grid, ϕ) * Δy⁻¹ᶠᶜᶜ(i, j, k, grid)
    ∂z_ϕ = interior_ℑzᵃᵃᶜ(i, j, k, grid, ℑyᵃᶜᵃ, ∂zᶠᶠᶠ, ϕ)
    ∂y_z = Oceananigans.Operators.∂y_zᶠᶜᶜ(i, j, k, grid)
    return ∂y_at_r - ∂y_z * ∂z_ϕ
end

@inline function Oceananigans.Operators.∂yᶠᶜᶜ(i, j, k, grid::TerrainFollowingGrid, f::Function, args...)
    ∂y_at_r = δyᶠᶜᶜ(i, j, k, grid, f, args...) * Δy⁻¹ᶠᶜᶜ(i, j, k, grid)
    ∂z_ϕ = interior_ℑzᵃᵃᶜ(i, j, k, grid, ℑyᵃᶜᵃ, ∂zᶠᶠᶠ, f, args...)
    ∂y_z = Oceananigans.Operators.∂y_zᶠᶜᶜ(i, j, k, grid)
    return ∂y_at_r - ∂y_z * ∂z_ϕ
end

@inline function Oceananigans.Operators.∂yᶠᶠᶜ(i, j, k, grid::TerrainFollowingGrid, ϕ)
    ∂y_at_r = δyᶠᶠᶜ(i, j, k, grid, ϕ) * Δy⁻¹ᶠᶠᶜ(i, j, k, grid)
    ∂z_ϕ = interior_ℑzᵃᵃᶜ(i, j, k, grid, ℑyᵃᶠᵃ, ∂zᶠᶜᶠ, ϕ)
    ∂y_z = Oceananigans.Operators.∂y_zᶠᶠᶜ(i, j, k, grid)
    return ∂y_at_r - ∂y_z * ∂z_ϕ
end

@inline function Oceananigans.Operators.∂yᶠᶠᶜ(i, j, k, grid::TerrainFollowingGrid, f::Function, args...)
    ∂y_at_r = δyᶠᶠᶜ(i, j, k, grid, f, args...) * Δy⁻¹ᶠᶠᶜ(i, j, k, grid)
    ∂z_ϕ = interior_ℑzᵃᵃᶜ(i, j, k, grid, ℑyᵃᶠᵃ, ∂zᶠᶜᶠ, f, args...)
    ∂y_z = Oceananigans.Operators.∂y_zᶠᶠᶜ(i, j, k, grid)
    return ∂y_at_r - ∂y_z * ∂z_ϕ
end
