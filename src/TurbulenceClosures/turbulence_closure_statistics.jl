#####
##### The statistics of the vapor excess from the turbulence closure
#####
"""
$(TYPEDEF)

The statistics of the vapor excess over liquid from the model's turbulence closure (see
[`AtmosphereModels.supersaturation_statistics`](@ref)): the components of the double-Gaussian
subgrid distribution of a `TKEBasedTurbulenceClosure` with a `subgrid_distribution` (such as a
`SimplifiedHigherOrderClosure`), as Gaussian components `(; a, μ, σ)` of the vapor excess. A
closure without a subgrid distribution supplies no spread (`σ = 0`): the grid-mean rate.
"""
struct TurbulenceClosureStatistics <: AtmosphereModels.AbstractSupersaturationStatistics end

@inline function AtmosphereModels.supersaturation_statistics(::TurbulenceClosureStatistics, i, j, k, grid,
                                                             closure, closure_fields, model_fields)
    FT = grid_float_type(grid)
    return (; μ = zero(FT), σ = zero(FT), skewness = zero(FT), f⁺ = zero(FT))
end

#####
##### Statistics from a closure that is not the model's
#####

"""
    LinkedClosureStatistics()

The statistics of [`TurbulenceClosureStatistics`](@ref), taken from a closure that is not the
model's: the closure and closure fields linked with [`link_closure!`](@ref), such as those of a
`MoistTurbulentMixing` that a hydrostatic model applies as column physics. Until linked, it
supplies no spread (the grid-mean rate). On the device it is a `TurbulenceClosureStatistics`.
"""
struct LinkedClosureStatistics{R} <: AtmosphereModels.AbstractSupersaturationStatistics
    link :: R
end

LinkedClosureStatistics() = LinkedClosureStatistics(Ref{Any}((nothing, nothing)))

"""
    link_closure!(statistics::LinkedClosureStatistics, closure, closure_fields)

Link `closure` and its `closure_fields` to `statistics`.
"""
link_closure!(statistics::LinkedClosureStatistics, closure, closure_fields) =
    (statistics.link[] = (closure, closure_fields); statistics)

# A model on one region of a multi-region grid (`getregion(model, r)`) reads the closure fields of that region
function AtmosphereModels.supersaturation_closure(statistics::LinkedClosureStatistics, model)
    closure, closure_fields = statistics.link[]
    isnothing(closure_fields) && return (closure, closure_fields) # not linked: no spread
    return (closure, regional_closure_fields(closure_fields, model.grid))
end

function regional_closure_fields(closure_fields, grid)
    linked_grid = closure_fields.Kᶜ.grid
    linked_grid isa MultiRegionGrids || return closure_fields
    for r in regions(linked_grid)
        getregion(linked_grid, r) === grid && return getregion(closure_fields, r)
    end
    throw(ArgumentError("the closure fields linked to LinkedClosureStatistics are not on the grid of the model or of one of its regions"))
end

Adapt.adapt_structure(to, ::LinkedClosureStatistics) = TurbulenceClosureStatistics()

@inline AtmosphereModels.supersaturation_statistics(::LinkedClosureStatistics, i, j, k, grid, closure, closure_fields, model_fields) =
    AtmosphereModels.supersaturation_statistics(TurbulenceClosureStatistics(), i, j, k, grid, closure, closure_fields, model_fields)

Base.summary(::LinkedClosureStatistics) = "LinkedClosureStatistics"
