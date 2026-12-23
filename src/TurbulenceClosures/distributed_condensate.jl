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

The condensate of the water the subgrid distribution distributes is the cloud that condenses and evaporates with the
vapor: the prognostic cloud liquid where there is one, as with [`SchemeCondensate`](@ref), and otherwise the cloud liquid
and cloud ice that saturation adjustment keeps in equilibrium with the vapor. The distributed water is then the
equilibrium moisture. Rain and snow, which do not take part in the adjustment, are held.
"""
struct CloudCondensate end

Base.summary(::SchemeCondensate) = "SchemeCondensate()"
Base.summary(::CloudCondensate) = "CloudCondensate()"
convert_eltype(::Type, condensate::Union{SchemeCondensate, CloudCondensate}) = condensate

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

# The cloud of a scheme: its prognostic cloud liquid density, the diagnosed cloud, or `nothing` without condensate. A
# scheme that names no cloud liquid apart from its liquid has no precipitation.
function scheme_cloud_condensate(microphysical_fields)
    ρqᶜˡ = cloud_liquid_density(microphysical_fields)
    isnothing(ρqᶜˡ) || return ρqᶜˡ
    property(name) = hasproperty(microphysical_fields, name) ? getproperty(microphysical_fields, name) : nothing
    hasproperty(microphysical_fields, :qᶜˡ) && return DiagnosedCloud(property(:qᶜˡ), property(:qᶜⁱ))
    hasproperty(microphysical_fields, :qˡ) && return DiagnosedCloud(property(:qˡ), property(:qⁱ))
    return nothing
end

distributed_condensate_density(::SchemeCondensate, microphysical_fields) = cloud_liquid_density(microphysical_fields)
distributed_condensate_density(::CloudCondensate, microphysical_fields) = scheme_cloud_condensate(microphysical_fields)

# The choice of the closure with a subgrid distribution, among the closures of a model
distributed_condensate_choice(closure) = SchemeCondensate()
distributed_condensate_choice(closures::Tuple) = distributed_condensate_choice(closures...)
distributed_condensate_choice() = SchemeCondensate()
function distributed_condensate_choice(closure, others...)
    choice = distributed_condensate_choice(closure)
    return choice isa SchemeCondensate ? distributed_condensate_choice(others...) : choice
end

# The liquid and the ice of a cloud condensate, as mass fractions. A prognostic density is that of cloud liquid.
@inline specific_cloud_liquid(ρqᶜˡ, i, j, k, ρ) = @inbounds ρqᶜˡ[i, j, k] / ρ
@inline specific_cloud_liquid(cloud::DiagnosedCloud, i, j, k, ρ) = @inbounds cloud.liquid[i, j, k]
@inline specific_cloud_liquid(::Nothing, i, j, k, ρ) = zero(ρ)

@inline specific_cloud_ice(ρqᶜˡ, i, j, k, ρ) = zero(ρ)
@inline specific_cloud_ice(cloud::DiagnosedCloud, i, j, k, ρ) = @inbounds cloud.ice[i, j, k]
@inline specific_cloud_ice(cloud::DiagnosedCloud{<:Any, Nothing}, i, j, k, ρ) = zero(ρ)

@inline specific_cloud_condensate(cloud, i, j, k, ρ) = specific_cloud_liquid(cloud, i, j, k, ρ) + specific_cloud_ice(cloud, i, j, k, ρ)

# The increase of the cloud condensate mass fraction across face k, whatever the distribution distributes
@inline function cloud_condensate_incrementᶜᶜᶠ(i, j, k, grid, s)
    ρ⁺ = @inbounds s.ρ[i, j, k]
    ρ⁻ = @inbounds s.ρ[i, j, k-1]
    return specific_cloud_condensate(s.cloud_condensate, i, j, k, ρ⁺) - specific_cloud_condensate(s.cloud_condensate, i, j, k-1, ρ⁻)
end
