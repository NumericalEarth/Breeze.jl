#####
##### The velocity-form tendency of `VelocityVectorInvariant`, with the momentum kept as the stepped variable
#####
##### The advective tendency of the velocity is converted with the continuity equation,
#####
#####     ∂t (ρu) = ρ ∂t u − u ∇·(ρ𝐮),
#####
##### so that the pressure gradient, the Coriolis force and the acoustic substepper are those of the momentum form.

using Oceananigans.Operators: divᶜᶜᶜ

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

**Experimental.** Velocity-form vector-invariant momentum advection coupled to the momentum prognostics. The
advective tendencies are those of `velocity_form`, a [`VelocityVectorInvariant`](@ref), plus the conversion
`-u ∇·(ρ𝐮)`. Unlike `VelocityVectorInvariant` it does not change the variable the time stepper advances.
On the conformal cubed sphere the steady baroclinic jet with the WENO version did not match the Yin-Yang
reference, and the corner error grew with resolution.
"""
struct MomentumCoupledVelocityVectorInvariant{N, FT, S} <: AbstractAdvectionScheme{N, FT, ExplicitTimeDiscretization}
    velocity_form :: S

    MomentumCoupledVelocityVectorInvariant{N, FT}(velocity_form::S) where {N, FT, S} = new{N, FT, S}(velocity_form)
end

const MCVVI = MomentumCoupledVelocityVectorInvariant

momentum_coupled(s::VelocityVectorInvariant{N, FT}) where {N, FT} = MomentumCoupledVelocityVectorInvariant{N, FT}(s)

"""
    MomentumCoupledVelocityVectorInvariant(FT; vorticity_scheme = EnstrophyConserving(FT))

Second-order momentum-coupled velocity-form advection. See [`VelocityVectorInvariant`](@ref) for the arguments.
"""
MomentumCoupledVelocityVectorInvariant(FT::DataType = Oceananigans.defaults.FloatType; kw...) =
    momentum_coupled(VelocityVectorInvariant(FT; kw...))

"""
    MomentumCoupledVelocityWENOVectorInvariant(FT; order = 5)

WENO momentum-coupled velocity-form advection. See [`VelocityWENOVectorInvariant`](@ref).
"""
MomentumCoupledVelocityWENOVectorInvariant(FT::DataType = Oceananigans.defaults.FloatType; order = 5) =
    momentum_coupled(VelocityWENOVectorInvariant(FT; order))

TimeSteppers.time_discretization(::MCVVI) = ExplicitTimeDiscretization()
@inline Grids.required_halo_size_x(::MCVVI{N}) where N = N
@inline Grids.required_halo_size_y(::MCVVI{N}) where N = N
@inline Grids.required_halo_size_z(s::MCVVI) = Grids.required_halo_size_z(s.velocity_form)

Adapt.adapt_structure(to, s::MCVVI) = momentum_coupled(Adapt.adapt(to, s.velocity_form))
Architectures.on_architecture(to, s::MCVVI) = momentum_coupled(on_architecture(to, s.velocity_form))
Oceananigans.Advection.materialize_advection(s::MCVVI, grid) = momentum_coupled(materialize_advection(s.velocity_form, grid))
Oceananigans.Advection.adapt_advection_order(s::MCVVI, grid::AbstractGrid) = s

Base.summary(s::MCVVI) = string("MomentumCoupled", summary(s.velocity_form))
Base.show(io::IO, s::MCVVI) = print(io, summary(s))

@inline function AtmosphereModels.x_momentum_flux_divergence(i, j, k, grid, s::MCVVI, momentum, velocities, dynamics)
    ρu, ρv, ρw = momentum
    D = ℑxᶠᵃᵃ(i, j, k, grid, divᶜᶜᶜ, ρu, ρv, ρw)
    G = AtmosphereModels.x_momentum_flux_divergence(i, j, k, grid, s.velocity_form, momentum, velocities, dynamics)
    return G + @inbounds velocities.u[i, j, k] * D
end

@inline function AtmosphereModels.y_momentum_flux_divergence(i, j, k, grid, s::MCVVI, momentum, velocities, dynamics)
    ρu, ρv, ρw = momentum
    D = ℑyᵃᶠᵃ(i, j, k, grid, divᶜᶜᶜ, ρu, ρv, ρw)
    G = AtmosphereModels.y_momentum_flux_divergence(i, j, k, grid, s.velocity_form, momentum, velocities, dynamics)
    return G + @inbounds velocities.v[i, j, k] * D
end

@inline function AtmosphereModels.z_momentum_flux_divergence(i, j, k, grid, s::MCVVI, momentum, velocities, dynamics)
    ρu, ρv, ρw = momentum
    D = ℑzᵃᵃᶠ(i, j, k, grid, divᶜᶜᶜ, ρu, ρv, ρw)
    G = AtmosphereModels.z_momentum_flux_divergence(i, j, k, grid, s.velocity_form, momentum, velocities, dynamics)
    return G + @inbounds velocities.w[i, j, k] * D
end
