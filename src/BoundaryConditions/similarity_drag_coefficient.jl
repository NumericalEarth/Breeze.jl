#####
##### SimilarityDragCoefficient: Monin–Obukhov drag for a prescribed surface buoyancy flux
#####
##### `PolynomialCoefficient` diagnoses the stability of the surface layer from a surface
##### temperature. Where the surface flux is prescribed instead, the stability parameter
##### ζ = h / L follows from that flux and from the friction velocity, and the similarity
##### relations are solved for the friction velocity.
#####

#####
##### Dimensionless shear φᴰ, the stability function that Ψᴰ integrates
#####

# Hogström (1996) unstable φᴰ = (1 - γᴰ ζ)^{-1/4}
@inline unstable_φᴰ(ζ, params) = 1 / sqrt(sqrt(max(1 - params.γᴰ * ζ, 0)))

# Beljaars & Holtslag (1991) stable φᴰ = 1 - ζ dΨᴰ/dζ of their Ψᴰ
@inline function stable_φᴰ(ζ, params)
    (; a, b, c, d) = params
    return 1 + ζ * (a + b * exp(-d * ζ) * (1 + c - d * ζ))
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Dimensionless shear ``φᴰ(ζ) = (κ z / u★) ∂u/∂z`` of Monin–Obukhov similarity theory at the
stability parameter ``ζ = z / L``: the function that [`integrated_stability_momentum`](@ref)
integrates, ``Ψᴰ(ζ) = ∫₀^ζ (1 - φᴰ(ζ′)) / ζ′ \\, dζ′``.

Note: ``φᴰ`` corresponds to ``φ_m`` in the literature.
"""
@inline function dimensionless_shear(ζ, params)
    φ⁻ = unstable_φᴰ(ζ, params)
    φ⁺ = stable_φᴰ(ζ, params)
    return ifelse(ζ < 0, φ⁻, φ⁺)
end

#####
##### SimilarityDragCoefficient struct
#####

struct SimilarityDragCoefficient{FT, SF}
    roughness_length :: FT
    buoyancy_flux :: FT
    von_karman_constant :: FT
    minimum_wind_speed :: FT
    stability_function :: SF
    iterations :: Int
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

A drag coefficient from Monin–Obukhov similarity theory for a surface with a prescribed
buoyancy flux, for use as the `coefficient` of [`BulkDrag`](@ref).

Over a surface with roughness length ``ℓʳ``, the wind speed ``Ũ`` at the height ``h`` obeys

```math
κ Ũ / u★ = \\ln(h / ℓʳ) - Ψᴰ(h / L) + Ψᴰ(ℓʳ / L), \\qquad L = - u★³ / (κ B),
```

where ``κ`` is the von Kármán constant, ``u★`` the friction velocity, ``L`` the Obukhov length,
``B`` the surface buoyancy flux and ``Ψᴰ`` the integrated stability function for momentum. The
right-hand side is the integral of the dimensionless shear ``φᴰ(z / L)`` over ``\\ln z`` from
``ℓʳ`` to ``h``. Because ``L`` depends on ``u★``, the two relations are solved together, and the
drag coefficient is ``Cᴰ = (u★ / Ũ)²``, so that the stress of [`BulkDrag`](@ref) is ``ρˢ u★²``.

[`PolynomialCoefficient`](@ref) describes the stability of the surface layer through a surface
temperature. This coefficient is for a surface whose flux is known instead, as in large-eddy
simulations that prescribe the surface heat flux. With `buoyancy_flux = 0` it is the logarithmic
law of a neutral surface layer, ``Cᴰ = [κ / \\ln(h / ℓʳ)]²``.

`coefficient(Ũ, h)` returns ``Cᴰ`` for the wind speed `Ũ` at the height `h` above the surface:

```jldoctest
using Breeze

# A wind of 1 m/s at 5 m over a heated rough surface, against the logarithmic law
heated = SimilarityDragCoefficient(roughness_length=0.1, buoyancy_flux=4e-3)
neutral = SimilarityDragCoefficient(roughness_length=0.1)
round(heated(1, 5) / neutral(1, 5), digits=2)

# output
2.48
```

The friction velocity is found by Newton's method on ``\\ln u★``, starting from the neutral value
``κ Ũ / \\ln(h / ℓʳ)``. In this variable the relation is nearly linear, and four iterations reach
round-off for winds from 0.01 to 30 m/s, heights of 1.4 to 10⁵ roughness lengths and buoyancy
fluxes up to 0.1 m² s⁻³.

With a prescribed flux, the similarity relations only have a solution in every wind when the flux
is upward: under a downward buoyancy flux and a weak wind they have none
([Basu et al. (2008)](@cite Basu2008)). `buoyancy_flux` therefore cannot be negative. Describe a
stable surface layer through its surface temperature, with a [`PolynomialCoefficient`](@ref).

On the vertical walls of a domain, along which buoyancy acts tangentially, the coefficient is the
logarithmic law. Under the top wall an upward buoyancy flux is destabilizing as it is over the
bottom.

# Keyword Arguments
- `roughness_length`: Surface roughness `ℓʳ` in meters (default: 1.5e-4, typical for ocean). The
  height `h` has to be larger: with [`BulkDrag`](@ref) it is half the thickness of the first cell.
- `buoyancy_flux`: Surface buoyancy flux `B` in m² s⁻³, positive upward (default: 0). For dry air
  with a kinematic heat flux `w′θ′` it is `g w′θ′ / θ`.
- `von_karman_constant`: The von Kármán constant `κ` (default: 0.4, with which the default
  stability functions were fitted).
- `minimum_wind_speed`: A weaker wind gets the coefficient of this one, which keeps the coefficient
  finite in calm air, where the stress vanishes (default: 0.1 m/s).
- `stability_function`: The [`StabilityFunction`](@ref) that gives ``Ψᴰ`` and ``φᴰ``. The default
  is that of [Hogström (1996)](@cite hogstrom1996review) for unstable conditions. Use `nothing`
  for the logarithmic law whatever the buoyancy flux.
- `iterations`: Number of Newton iterations (default: 4).

# Example

```jldoctest
using Breeze

coefficient = SimilarityDragCoefficient(roughness_length=0.1, buoyancy_flux=4e-3)
drag = BulkDrag(; coefficient)

# output
FluxBoundaryCondition: BulkDragFunction(direction=Nothing, coefficient=SimilarityDragCoefficient{Float64}(roughness_length=0.1, buoyancy_flux=0.004), gustiness=DefaultGustiness())
```
"""
function SimilarityDragCoefficient(FT = Oceananigans.defaults.FloatType;
                                   roughness_length = 1.5e-4,
                                   buoyancy_flux = 0,
                                   von_karman_constant = 0.4,
                                   minimum_wind_speed = 0.1,
                                   stability_function = StabilityFunction(FT),
                                   iterations = 4)

    roughness_length > 0 || throw(ArgumentError("roughness_length must be positive, got $roughness_length"))
    minimum_wind_speed > 0 || throw(ArgumentError("minimum_wind_speed must be positive, got $minimum_wind_speed"))

    buoyancy_flux ≥ 0 ||
        throw(ArgumentError("buoyancy_flux must not be negative, got $buoyancy_flux: with a prescribed downward " *
                            "flux the similarity relations have no solution in weak wind. Describe a stable " *
                            "surface layer through its surface temperature, with a PolynomialCoefficient."))

    return SimilarityDragCoefficient(convert(FT, roughness_length),
                                     convert(FT, buoyancy_flux),
                                     convert(FT, von_karman_constant),
                                     convert(FT, minimum_wind_speed),
                                     stability_function,
                                     Int(iterations))
end

Base.summary(coef::SimilarityDragCoefficient{FT}) where FT =
    string("SimilarityDragCoefficient{", FT, "}(roughness_length=", prettysummary(coef.roughness_length),
           ", buoyancy_flux=", prettysummary(coef.buoyancy_flux), ")")

Base.show(io::IO, coef::SimilarityDragCoefficient) = print(io, summary(coef))

#####
##### Evaluation
#####

@inline function (coef::SimilarityDragCoefficient)(Ũ, h)
    U = max(Ũ, coef.minimum_wind_speed)
    u★ = similarity_friction_velocity(U, h, coef)
    return (u★ / U)^2
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The friction velocity ``u★`` of Monin–Obukhov similarity theory for the wind speed `U` at the
height `h` above a surface with the roughness length and the buoyancy flux of `coef`. See
[`SimilarityDragCoefficient`](@ref).
"""
@inline function similarity_friction_velocity(U, h, coef::SimilarityDragCoefficient)
    κ = coef.von_karman_constant
    ℓʳ = coef.roughness_length
    B = coef.buoyancy_flux
    params = coef.stability_function

    α = log(h / ℓʳ)
    u★ = κ * U / α

    for _ in 1:coef.iterations
        ζ = - κ * h * B / u★^3
        ζʳ = ζ * ℓʳ / h

        # The integral of φᴰ over ln z from ℓʳ to h, which is κ U / u★
        Φ = α - integrated_stability_momentum(ζ, params) + integrated_stability_momentum(ζʳ, params)

        # Newton step on f(ln u★) = ln u★ - ln(κ U / Φ), whose derivative is 1 + σ: ζ varies as u★⁻³
        σ = 3 * (dimensionless_shear(ζʳ, params) - dimensionless_shear(ζ, params)) / Φ
        u★ *= (κ * U / (Φ * u★))^(1 / (1 + σ))
    end

    return u★
end

# Without a stability function: the logarithmic law
@inline similarity_friction_velocity(U, h, coef::SimilarityDragCoefficient{<:Any, Nothing}) =
    coef.von_karman_constant * U / log(h / coef.roughness_length)

# The logarithmic law of a neutral surface layer, whatever the buoyancy flux
@inline neutral_drag_coefficient(h, coef::SimilarityDragCoefficient) =
    (coef.von_karman_constant / log(h / coef.roughness_length))^2

#####
##### Bulk coefficient evaluation
#####
##### As for `PolynomialCoefficient`: with the tangential wind at the centre of the near-wall
##### cell, gustiness included, and at the wall distance of that centre.
#####

@inline function bulk_coefficient(i, j, k, grid, side::HorizontalWall, C::SimilarityDragCoefficient,
                                  fields, Tˢ, ::Nothing, pˢ, Uᵍ²)
    U² = tangential_speed²(i, j, k, grid, side, nothing, fields)
    h = wall_distance(i, j, k, grid, side)
    return C(sqrt(U² + Uᵍ²), h)
end

# Vertical walls: buoyancy acts along the wall, so the surface layer is neutral
@inline bulk_coefficient(i, j, k, grid, side::VerticalWall, C::SimilarityDragCoefficient,
                         fields, Tˢ, ::Nothing, pˢ, Uᵍ²) =
    neutral_drag_coefficient(wall_distance(i, j, k, grid, side), C)

# With the temporally filtered surface state (bottom wall only)
@inline function bulk_coefficient(i, j, k, grid, side::Bottom, C::SimilarityDragCoefficient,
                                  fields, Tˢ, fv::FilteredSurfaceVelocities, pˢ, Uᵍ²)
    U² = wind_speed²ᶜᶜᶜ(i, j, grid, fields, fv)
    h = evaluation_height(i, j, grid, fv.height)
    return C(sqrt(U² + Uᵍ²), h)
end
