#####
##### A Rayleigh sponge under the model lid, with its frictional heating returned
#####
#
# The damping rate rises from zero at `depth` below the lid to `1 / time_scale` at the lid,
#
#     γ(z) = sin²(π/2 ξ) / time_scale,   ξ = clamp((z - (zᵗ - depth)) / depth, 0, 1),
#
# and the velocities relax to rest at that rate: ∂ₜu = - γ u. With `heating = true` the kinetic
# energy the sponge removes returns as heat, through the total-energy forcing that the model
# converts for its thermodynamic variable: γ ρ |u|² at cell centres, with the squares of the
# velocities on the two faces of the cell averaged, so the sponge exchanges kinetic for internal
# energy without a net source.
#
# Heights: on a height coordinate the heights of the grid and its lid. Under `HydrostaticDynamics`
# the coordinate labels pressure, so the height of a cell is that of the hydrostatic column,
# Φ / g at the cell centre, and the lid is extrapolated half a layer above the highest centre,
# zᵗ = z(Nz) + (z(Nz) - z(Nz - 1)) / 2; there the sponge damps u and v only, which are the
# prognostic velocities.

struct RayleighSpongeParameters{FT}
    time_scale :: FT  # 1 / γ at the lid, in s
    depth :: FT       # of the sponge below the lid, in m
end

struct RayleighSpongeForcing{V, P, H, R, G}
    variable :: V       # Val(:ρu), Val(:ρv), Val(:ρw) or Val(:ρE); Val(:u) or Val(:v) on a prognostic velocity
    parameters :: P
    heating :: H        # Val(true) to return the removed kinetic energy as heat (ρE only)
    density :: R        # the density that multiplies the specific heating (the model's mass density), or nothing
    geopotential :: G   # Φ at cell centres under HydrostaticDynamics, otherwise nothing (heights from the grid)
end

RayleighSpongeForcing(variable, parameters, heating) = RayleighSpongeForcing(variable, parameters, heating, nothing, nothing)

Adapt.adapt_structure(to, forcing::RayleighSpongeForcing) =
    RayleighSpongeForcing(forcing.variable, forcing.parameters, forcing.heating,
                          Adapt.adapt(to, forcing.density), Adapt.adapt(to, forcing.geopotential))

@regional RayleighSpongeForcing

const VelocityRayleighSpongeForcing = Union{RayleighSpongeForcing{Val{:u}}, RayleighSpongeForcing{Val{:v}}}

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the forcings of a Rayleigh sponge under the model lid, to pass as `forcing` to
[`AtmosphereModel`](@ref Breeze.AtmosphereModels.AtmosphereModel): `(; ρu, ρv)`, with `ρw` if
`vertical_velocity` and `ρE` if `heating`. The damping rate is `sin²(π/2 ξ) / time_scale`, with
`ξ` rising from 0 at `depth` below the lid to 1 at the lid, and with `heating` the kinetic energy
removed returns as heat through the total energy. Under dynamics whose prognostic variables are
the velocities, such as [`HydrostaticDynamics`](@ref Breeze.HydrostaticEquations.HydrostaticDynamics),
the friction on `ρu` and `ρv` becomes the acceleration `- γ u`, the heights are those of the
hydrostatic column, and `vertical_velocity` must be `false`.

```jldoctest
using Breeze

Breeze.Forcings.rayleigh_sponge_forcings(; vertical_velocity = false)

# output
(ρu = RayleighSpongeForcing on ρu, ρv = RayleighSpongeForcing on ρv, ρE = RayleighSpongeForcing on ρE)
```
"""
function rayleigh_sponge_forcings(FT = Oceananigans.defaults.FloatType; time_scale = 86400, depth = 10000,
                                  heating = true, vertical_velocity = true)
    parameters = RayleighSpongeParameters{FT}(time_scale, depth)
    momentum = (; ρu = RayleighSpongeForcing(Val(:ρu), parameters, Val(false)),
                  ρv = RayleighSpongeForcing(Val(:ρv), parameters, Val(false)))
    vertical = vertical_velocity ? (; ρw = RayleighSpongeForcing(Val(:ρw), parameters, Val(false))) : (;)
    energy = heating ? (; ρE = RayleighSpongeForcing(Val(:ρE), parameters, Val(true))) : (;)
    return merge(momentum, vertical, energy)
end

# The momentum kernels return density-weighted tendencies; on a prognostic velocity the
# acceleration - γ u needs no density
AtmosphereModels.is_density_tendency_forcing(::RayleighSpongeForcing) = true
AtmosphereModels.is_density_tendency_forcing(::VelocityRayleighSpongeForcing) = false
AtmosphereModels.supports_prognostic_velocity(::VelocityRayleighSpongeForcing) = true

AtmosphereModels.wrap_density_tendency_forcing(forcing::RayleighSpongeForcing{Val{:ρu}}, velocity_name) =
    RayleighSpongeForcing(Val(:u), forcing.parameters, forcing.heating, forcing.density, forcing.geopotential)

AtmosphereModels.wrap_density_tendency_forcing(forcing::RayleighSpongeForcing{Val{:ρv}}, velocity_name) =
    RayleighSpongeForcing(Val(:v), forcing.parameters, forcing.heating, forcing.density, forcing.geopotential)

#####
##### Damping rate
#####

@inline function rayleigh_sponge_rate(parameters, z, zᵗ)
    ξ = clamp((z - (zᵗ - parameters.depth)) / parameters.depth, zero(z), one(z))
    return sin(oftype(z, π) / 2 * ξ)^2 / parameters.time_scale
end

# Heights of a cell centre and of the lid above the column: from the grid ...
@inline sponge_height(i, j, k, grid, ::Nothing, g) = znode(i, j, k, grid, Center(), Center(), Center())
@inline sponge_lid(i, j, grid, ::Nothing, g) = znode(i, j, size(grid, 3) + 1, grid, Center(), Center(), Face())

# ... or from the hydrostatic column
@inline sponge_height(i, j, k, grid, Φ, g) = @inbounds Φ[i, j, k] / g

@inline function sponge_lid(i, j, grid, Φ, g)
    Nz = size(grid, 3)
    zᴺ = sponge_height(i, j, Nz, grid, Φ, g)
    return zᴺ + (zᴺ - sponge_height(i, j, Nz - 1, grid, Φ, g)) / 2
end

@inline sponge_rate_ccc(i, j, k, grid, forcing) =
    rayleigh_sponge_rate(forcing.parameters, sponge_height(i, j, k, grid, forcing.geopotential, forcing.parameters.gravity),
                         sponge_lid(i, j, grid, forcing.geopotential, forcing.parameters.gravity))

# On a height coordinate the rate at the w-face is that of the face's own height
@inline sponge_rate_ccf(i, j, k, grid, forcing) =
    rayleigh_sponge_rate(forcing.parameters, znode(i, j, k, grid, Center(), Center(), Face()), sponge_lid(i, j, grid, nothing, nothing))

#####
##### Kernels
#####

@inline (forcing::RayleighSpongeForcing{Val{:ρu}})(i, j, k, grid, clock, fields) =
    @inbounds - ℑxᶠᵃᵃ(i, j, k, grid, sponge_rate_ccc, forcing) * fields.ρu[i, j, k]

@inline (forcing::RayleighSpongeForcing{Val{:ρv}})(i, j, k, grid, clock, fields) =
    @inbounds - ℑyᵃᶠᵃ(i, j, k, grid, sponge_rate_ccc, forcing) * fields.ρv[i, j, k]

@inline (forcing::RayleighSpongeForcing{Val{:ρw}})(i, j, k, grid, clock, fields) =
    @inbounds - sponge_rate_ccf(i, j, k, grid, forcing) * fields.ρw[i, j, k]

@inline (forcing::RayleighSpongeForcing{Val{:u}})(i, j, k, grid, clock, fields) =
    @inbounds - ℑxᶠᵃᵃ(i, j, k, grid, sponge_rate_ccc, forcing) * fields.u[i, j, k]

@inline (forcing::RayleighSpongeForcing{Val{:v}})(i, j, k, grid, clock, fields) =
    @inbounds - ℑyᵃᶠᵃ(i, j, k, grid, sponge_rate_ccc, forcing) * fields.v[i, j, k]

# The heating γ ρ |u|² at the cell centre, from the momentum densities and velocities on the faces
@inline function (forcing::RayleighSpongeForcing{Val{:ρE}})(i, j, k, grid, clock, fields)
    γᶜ = sponge_rate_ccc(i, j, k, grid, forcing)
    return γᶜ * horizontal_kinetic_energy_flux(i, j, k, grid, forcing, fields) +
           vertical_sponge_heating(i, j, k, grid, forcing, fields)
end

# ρu u + ρv v at the cell centre, the face products averaged: from the momentum densities ...
@inline function horizontal_kinetic_energy_flux(i, j, k, grid, forcing::RayleighSpongeForcing{<:Any, <:Any, <:Any, <:Any, Nothing}, fields)
    @inbounds begin
        ku = (fields.ρu[i, j, k] * fields.u[i, j, k] + fields.ρu[i + 1, j, k] * fields.u[i + 1, j, k]) / 2
        kv = (fields.ρv[i, j, k] * fields.v[i, j, k] + fields.ρv[i, j + 1, k] * fields.v[i, j + 1, k]) / 2
    end
    return ku + kv
end

# ... or from the prognostic velocities and the mass density of the cell
@inline function horizontal_kinetic_energy_flux(i, j, k, grid, forcing, fields)
    @inbounds begin
        ρ = forcing.density[i, j, k]
        u² = (fields.u[i, j, k]^2 + fields.u[i + 1, j, k]^2) / 2
        v² = (fields.v[i, j, k]^2 + fields.v[i, j + 1, k]^2) / 2
    end
    return ρ * (u² + v²)
end

# The heating of the damped vertical momentum on a height coordinate, with the rate of each w-face
@inline function vertical_sponge_heating(i, j, k, grid, forcing::RayleighSpongeForcing{<:Any, <:Any, <:Any, <:Any, Nothing}, fields)
    γ⁻ = sponge_rate_ccf(i, j, k, grid, forcing)
    γ⁺ = sponge_rate_ccf(i, j, k + 1, grid, forcing)
    return @inbounds (γ⁻ * fields.ρw[i, j, k] * fields.w[i, j, k] + γ⁺ * fields.ρw[i, j, k + 1] * fields.w[i, j, k + 1]) / 2
end

# Under HydrostaticDynamics w is diagnosed and not damped
@inline vertical_sponge_heating(i, j, k, grid, forcing, fields) = zero(eltype(grid))

#####
##### Materialization
#####

struct MaterializedRayleighSpongeParameters{FT}
    time_scale :: FT
    depth :: FT
    gravity :: FT
end

function AtmosphereModels.materialize_atmosphere_model_forcing(forcing::RayleighSpongeForcing, field, name,
                                                               model_field_names, context::NamedTuple)
    FT = eltype(field.grid)
    g = context.thermodynamic_constants.gravitational_acceleration
    parameters = MaterializedRayleighSpongeParameters{FT}(forcing.parameters.time_scale, forcing.parameters.depth, g)
    geopotential = sponge_geopotential(context.dynamics)
    validate_sponge(forcing.variable, geopotential)
    density = forcing.variable isa Val{:ρE} && !isnothing(geopotential) ? context.total_density : nothing
    return RayleighSpongeForcing(forcing.variable, parameters, forcing.heating, density, geopotential)
end

sponge_geopotential(dynamics) = nothing
sponge_geopotential(dynamics::HydrostaticDynamics) = dynamics.geopotential

validate_sponge(variable, geopotential) = nothing
validate_sponge(::Val{:ρw}, geopotential) =
    throw(ArgumentError("The Rayleigh sponge cannot damp the vertical velocity of HydrostaticDynamics, which is diagnosed: " *
                        "use rayleigh_sponge_forcings(; vertical_velocity = false)."))
validate_sponge(::Val{:ρw}, ::Nothing) = nothing

Base.summary(::RayleighSpongeForcing{Val{variable}}) where variable = string("RayleighSpongeForcing on ", variable)
Base.show(io::IO, forcing::RayleighSpongeForcing) = print(io, summary(forcing))
