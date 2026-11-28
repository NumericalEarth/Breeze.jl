#####
##### A reference atmosphere subtracted from the pressure-gradient force
#####
#
# The pressure-gradient force along coordinate surfaces, cᵖᵈ θ ∇Π + ∇Φ, is a small difference of
# two large terms where the coordinate surfaces slope over terrain. Its discrete error for a
# resting atmosphere vanishes only if θ is uniform. Given a reference atmosphere whose potential
# temperature θʳ(Π) and geopotential Φʳ(Π) are functions of the Exner function alone, with
# dΦʳ/dΠ = - cᵖᵈ θʳ, the force of the reference, cᵖᵈ θʳ ∇Π + ∇Φʳ, vanishes identically in the
# continuous equations, on any coordinate surface. Subtracting its discrete value,
#
#     cᵖᵈ θ ∇Π + ∇Φ - (cᵖᵈ θʳ ∇Π + ∇Φʳ) = cᵖᵈ (θ - θʳ) ∇Π + ∇(Φ - Φʳ),
#
# changes the discrete force by the truncation error of the reference alone, so the error over
# terrain scales with the departure of the state from the reference rather than with the state.
# Both sides are linear in (θ, Φ), so the subtraction is exact: the reference adds no force of
# its own. The geopotential of the reference is the model's own hydrostatic integral of θʳ(Π)
# over the layers of each column, from Φʳ(Πˢ) at the ground: the departure Φ - Φʳ is then the
# same discrete integral of θ - θʳ, and the error of the vertical integral of the reference,
# which differs between columns over terrain, cancels too. Only the momentum equations change: mass, water and θ are transported as before, and
# the hydrostatic integral, the geopotential and the moist density potential temperature θᵨ are
# untouched (with water the force reads θᵨ, and θʳ is subtracted from θᵨ). The conversion between
# kinetic and internal plus potential energy matches the advection of θ only to the size of the
# discrete residual of the reference force, which is the same order as the truncation error of
# the force itself.

struct StandardAtmosphereReference{FT, A, P, C, G}
    surface_temperature :: FT       # T₀ at the standard pressure, in K
    lapse_rate :: FT                # Γ of the troposphere, in K m⁻¹
    stratosphere_temperature :: FT  # Tˢ of the isothermal stratosphere, in K
    exponent :: A                   # a = cᵖᵈ Γ / g: T = T₀ Πᵃ in the troposphere (nothing until materialized)
    tropopause_exner_function :: P  # Πᵗ = (Tˢ / T₀)^(1 / a) (nothing until materialized)
    heat_capacity :: C              # cᵖᵈ (nothing until materialized)
    geopotential :: G               # Φʳ at cell centers: the hydrostatic integral of θʳ (nothing until materialized)
end

@regional StandardAtmosphereReference

Adapt.adapt_structure(to, reference::StandardAtmosphereReference) =
    StandardAtmosphereReference(reference.surface_temperature, reference.lapse_rate, reference.stratosphere_temperature,
                                reference.exponent, reference.tropopause_exner_function, reference.heat_capacity,
                                adapt(to, reference.geopotential))

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return a standard atmosphere for the `pressure_gradient_reference` of [`HydrostaticDynamics`](@ref):
a troposphere of uniform `lapse_rate` from `surface_temperature` at the standard pressure, above
an isothermal stratosphere at `stratosphere_temperature`. Its potential temperature and
geopotential are functions of the Exner function, in hydrostatic balance.

```jldoctest
julia> using Breeze

julia> Breeze.HydrostaticEquations.StandardAtmosphereReference()
StandardAtmosphereReference(surface_temperature=288.0, lapse_rate=0.0065, stratosphere_temperature=216.65)
```
"""
function StandardAtmosphereReference(; surface_temperature = 288.0,
                                       lapse_rate = 0.0065,
                                       stratosphere_temperature = 216.65)
    T₀, Γ, Tˢ = promote(surface_temperature, lapse_rate, stratosphere_temperature)
    return StandardAtmosphereReference(T₀, Γ, Tˢ, nothing, nothing, nothing, nothing)
end

Base.show(io::IO, reference::StandardAtmosphereReference) =
    print(io, "StandardAtmosphereReference(surface_temperature=", prettysummary(reference.surface_temperature),
              ", lapse_rate=", prettysummary(reference.lapse_rate),
              ", stratosphere_temperature=", prettysummary(reference.stratosphere_temperature), ")")

materialize_pressure_gradient_reference(::Nothing, grid, constants) = nothing

function materialize_pressure_gradient_reference(reference::StandardAtmosphereReference, grid, constants)
    FT = eltype(grid)
    cᵖᵈ = constants.dry_air.heat_capacity
    g = constants.gravitational_acceleration
    T₀ = convert(FT, reference.surface_temperature)
    Γ = convert(FT, reference.lapse_rate)
    Tˢ = convert(FT, reference.stratosphere_temperature)
    a = convert(FT, cᵖᵈ * Γ / g)
    Πᵗ = (Tˢ / T₀)^(1 / a)
    return StandardAtmosphereReference(T₀, Γ, Tˢ, a, Πᵗ, convert(FT, cᵖᵈ), CenterField(grid))
end

# θʳ(Π): T₀ Πᵃ / Π in the troposphere, Tˢ / Π above the tropopause
@inline function reference_potential_temperature(reference::StandardAtmosphereReference, Π)
    (; surface_temperature, stratosphere_temperature, exponent, tropopause_exner_function) = reference
    troposphere = Π > tropopause_exner_function
    T = ifelse(troposphere, surface_temperature * Π^exponent, stratosphere_temperature)
    return T / Π
end

# dθʳ/dΠ
@inline function reference_potential_temperature_derivative(reference::StandardAtmosphereReference, Π)
    (; surface_temperature, stratosphere_temperature, exponent, tropopause_exner_function) = reference
    troposphere = Π > tropopause_exner_function
    return ifelse(troposphere, surface_temperature * (exponent - 1) * Π^(exponent - 2),
                               - stratosphere_temperature / Π^2)
end

# Φʳ(Π) = - ∫ cᵖᵈ θʳ dΠ from Π = 1
@inline function reference_geopotential(reference::StandardAtmosphereReference, Π)
    (; surface_temperature, stratosphere_temperature, exponent, tropopause_exner_function, heat_capacity) = reference
    troposphere = Π > tropopause_exner_function
    Πʳ = ifelse(troposphere, Π, tropopause_exner_function)
    Φᵗ = heat_capacity * surface_temperature * (1 - Πʳ^exponent) / exponent
    return Φᵗ - ifelse(troposphere, zero(Π), heat_capacity * stratosphere_temperature * log(Π / tropopause_exner_function))
end

#####
##### The geopotential of the reference: the model's hydrostatic integral of θʳ
#####

struct ReferencePotentialTemperature{E, R}
    Π :: E
    reference :: R
end

struct ReferenceSurfaceGeopotential{E, R}
    Πᶠ :: E
    reference :: R
end

Base.@propagate_inbounds Base.getindex(θʳ::ReferencePotentialTemperature, i, j, k) =
    reference_potential_temperature(θʳ.reference, θʳ.Π[i, j, k])

Base.@propagate_inbounds Base.getindex(Φˢʳ::ReferenceSurfaceGeopotential, i, j, k) =
    reference_geopotential(Φˢʳ.reference, Φˢʳ.Πᶠ[i, j, 1])

Adapt.adapt_structure(to, θʳ::ReferencePotentialTemperature) =
    ReferencePotentialTemperature(adapt(to, θʳ.Π), adapt(to, θʳ.reference))

Adapt.adapt_structure(to, Φˢʳ::ReferenceSurfaceGeopotential) =
    ReferenceSurfaceGeopotential(adapt(to, Φˢʳ.Πᶠ), adapt(to, Φˢʳ.reference))

compute_reference_geopotential!(::Nothing, grid, dynamics, cᵖᵈ) = nothing

function compute_reference_geopotential!(reference, grid, dynamics, cᵖᵈ)
    Π = dynamics.exner_function
    Πᶠ = dynamics.interface_exner_function
    @apply_regionally launch_reference_geopotential!(reference, grid, Π, Πᶠ, cᵖᵈ)
    fill_halo_regions!(reference.geopotential)
    return nothing
end

launch_reference_geopotential!(reference, grid, Π, Πᶠ, cᵖᵈ) =
    launch!(architecture(grid), grid, :xy, _compute_geopotential!, reference.geopotential, grid,
            ReferenceSurfaceGeopotential(Πᶠ, reference), ReferencePotentialTemperature(Π, reference), Π, Πᶠ, cᵖᵈ)

#####
##### Departures from the reference, as indexable objects for the operators
#####

struct PotentialTemperatureDeparture{T, E, R}
    θ :: T
    Π :: E
    reference :: R
end

struct GeopotentialDeparture{G, R}
    Φ :: G
    reference :: R
end

Base.@propagate_inbounds Base.getindex(θ̃::PotentialTemperatureDeparture, i, j, k) =
    θ̃.θ[i, j, k] - reference_potential_temperature(θ̃.reference, θ̃.Π[i, j, k])

Base.@propagate_inbounds Base.getindex(Φ̃::GeopotentialDeparture, i, j, k) =
    Φ̃.Φ[i, j, k] - Φ̃.reference.geopotential[i, j, k]

Adapt.adapt_structure(to, θ̃::PotentialTemperatureDeparture) =
    PotentialTemperatureDeparture(adapt(to, θ̃.θ), adapt(to, θ̃.Π), adapt(to, θ̃.reference))

Adapt.adapt_structure(to, Φ̃::GeopotentialDeparture) =
    GeopotentialDeparture(adapt(to, Φ̃.Φ), adapt(to, Φ̃.reference))

# The θ and Φ of the pressure-gradient force: the state itself without a reference
pressure_gradient_potential_temperature(::Nothing, θ, Π) = θ
pressure_gradient_potential_temperature(reference, θ, Π) = PotentialTemperatureDeparture(θ, Π, reference)
pressure_gradient_geopotential(::Nothing, Φ, Π) = Φ
pressure_gradient_geopotential(reference, Φ, Π) = GeopotentialDeparture(Φ, reference)

#####
##### The linearized departures of the gravity-wave substeps
#####
#
# The linearization of cᵖᵈ (θ - θʳ(Π)) ∇Π + ∇(Φ - Φʳ(Π)) about the frozen state (θᴸ, Πᴸ, Φᴸ) is
#
#     cᵖᵈ (θ′ - θʳ′ Π′) ∇Πᴸ + ∇(Φ′ + cᵖᵈ θʳ Π′) + cᵖᵈ (θᴸ - θʳ) ∇Π′,
#
# with θʳ = θʳ(Πᴸ), θʳ′ = dθʳ/dΠ at Πᴸ and dΦʳ/dΠ = - cᵖᵈ θʳ: the same two bilinear terms as without
# a reference, with the departures of θ′, Φ′ and θᴸ.

struct LinearizedPotentialTemperatureDeparture{T, P, E, R}
    θ′ :: T
    Π′ :: P
    Πᴸ :: E
    reference :: R
end

struct LinearizedGeopotentialDeparture{G, P, E, R}
    Φ′ :: G
    Π′ :: P
    Πᴸ :: E
    reference :: R
end

Base.@propagate_inbounds function Base.getindex(θ̃′::LinearizedPotentialTemperatureDeparture, i, j, k)
    dθʳdΠ = reference_potential_temperature_derivative(θ̃′.reference, θ̃′.Πᴸ[i, j, k])
    return θ̃′.θ′[i, j, k] - dθʳdΠ * θ̃′.Π′[i, j, k]
end

Base.@propagate_inbounds function Base.getindex(Φ̃′::LinearizedGeopotentialDeparture, i, j, k)
    reference = Φ̃′.reference
    θʳ = reference_potential_temperature(reference, Φ̃′.Πᴸ[i, j, k])
    return Φ̃′.Φ′[i, j, k] + reference.heat_capacity * θʳ * Φ̃′.Π′[i, j, k]
end

@inline linearized_pressure_gradient_departures(::Nothing, θ′, Φ′, θᴸ, Π′, Πᴸ) = (θ′, Φ′, θᴸ)

@inline linearized_pressure_gradient_departures(reference, θ′, Φ′, θᴸ, Π′, Πᴸ) =
    (LinearizedPotentialTemperatureDeparture(θ′, Π′, Πᴸ, reference),
     LinearizedGeopotentialDeparture(Φ′, Π′, Πᴸ, reference),
     PotentialTemperatureDeparture(θᴸ, Πᴸ, reference))
