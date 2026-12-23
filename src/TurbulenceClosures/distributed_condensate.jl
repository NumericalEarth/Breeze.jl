#####
##### The condensate the subgrid distribution carries
#####

"""
$(TYPEDEF)

The condensate of the water the subgrid distribution distributes (`distributed_condensate` of
[`DoubleGaussian`](@ref)) follows how the microphysics carries its cloud: the prognostic cloud liquid where there is
one (P3, non-equilibrium cloud formation), otherwise all the condensate, cloud and precipitation, liquid and ice.
"""
struct SchemeCondensate end

"""
$(TYPEDEF)

The condensate of the water the subgrid distribution distributes is the cloud liquid of every microphysics scheme,
prognostic or diagnosed by saturation adjustment, so that a scheme's choice of prognostic variables does not change
the closure. The distributed water is vapor and cloud liquid; rain, cloud ice and snow are held. The water condenses
over the saturation surface of the scheme, on which saturation adjustment puts the state: between the freezing and the
homogeneous nucleation temperature that of mixed-phase adjustment is not the surface over liquid. It is the same as [`SchemeCondensate`](@ref) for a scheme with a prognostic cloud liquid.
"""
struct CloudLiquidCondensate end

Base.summary(::SchemeCondensate) = "SchemeCondensate()"
Base.summary(::CloudLiquidCondensate) = "CloudLiquidCondensate()"
convert_eltype(::Type, condensate::Union{SchemeCondensate, CloudLiquidCondensate}) = condensate

# The cloud liquid and cloud ice that saturation adjustment diagnoses from the equilibrium moisture, as mass fractions.
# The moisture density of such a scheme contains both.
struct DiagnosedCloud{L, I}
    liquid :: L
    ice :: I
end

Adapt.adapt_structure(to, c::DiagnosedCloud) = DiagnosedCloud(adapt(to, c.liquid), adapt(to, c.ice))

# The prognostic cloud liquid density, or `nothing`
@inline cloud_liquid_density(microphysical_fields) =
    hasproperty(microphysical_fields, :ρqᶜˡ) ? microphysical_fields.ρqᶜˡ : nothing

# The cloud liquid of a scheme: its prognostic density, the diagnosed cloud, or `nothing` without condensate. A
# scheme that names no cloud liquid apart from its liquid has no rain.
function scheme_cloud_liquid(microphysical_fields)
    ρqᶜˡ = cloud_liquid_density(microphysical_fields)
    isnothing(ρqᶜˡ) || return ρqᶜˡ
    property(name) = hasproperty(microphysical_fields, name) ? getproperty(microphysical_fields, name) : nothing
    hasproperty(microphysical_fields, :qᶜˡ) && return DiagnosedCloud(property(:qᶜˡ), property(:qᶜⁱ))
    hasproperty(microphysical_fields, :qˡ) && return DiagnosedCloud(property(:qˡ), property(:qⁱ))
    return nothing
end

distributed_cloud_liquid(::SchemeCondensate, microphysical_fields) = cloud_liquid_density(microphysical_fields)
distributed_cloud_liquid(::CloudLiquidCondensate, microphysical_fields) = scheme_cloud_liquid(microphysical_fields)

# The liquid fraction of the distributed condensate, which weighs its buoyancy derivative: the diagnosed cloud liquid is
# liquid also where the scheme adjusts to a mixed-phase surface
@inline distributed_liquid_fraction(cloud_liquid, equilibrium, T) = first(condensate_liquid_fraction(equilibrium, T))
@inline distributed_liquid_fraction(::DiagnosedCloud, equilibrium, T) = one(T)

# The choice of the closure with a subgrid distribution, among the closures of a model
distributed_condensate_choice(closure) = SchemeCondensate()
distributed_condensate_choice(closures::Tuple) = distributed_condensate_choice(closures...)
distributed_condensate_choice() = SchemeCondensate()
function distributed_condensate_choice(closure, others...)
    choice = distributed_condensate_choice(closure)
    return choice isa SchemeCondensate ? distributed_condensate_choice(others...) : choice
end

@inline specific_cloud_liquid(ρqᶜˡ, i, j, k, ρ) = @inbounds ρqᶜˡ[i, j, k] / ρ
@inline specific_cloud_liquid(cloud::DiagnosedCloud, i, j, k, ρ) = @inbounds cloud.liquid[i, j, k]
@inline specific_cloud_liquid(::Nothing, i, j, k, ρ) = zero(ρ)

@inline specific_cloud_ice(::Nothing, i, j, k) = 0
@inline specific_cloud_ice(qᶜⁱ, i, j, k) = @inbounds qᶜⁱ[i, j, k]

# The increase of the cloud liquid mass fraction across face k, whatever the distribution distributes
@inline function cloud_liquid_incrementᶜᶜᶠ(i, j, k, grid, s)
    ρ⁺ = @inbounds s.ρ[i, j, k]
    ρ⁻ = @inbounds s.ρ[i, j, k-1]
    return specific_cloud_liquid(s.cloud_liquid, i, j, k, ρ⁺) - specific_cloud_liquid(s.cloud_liquid, i, j, k-1, ρ⁻)
end
