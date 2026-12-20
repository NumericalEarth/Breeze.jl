#####
##### The halos of the horizontal velocity on a Yin-Yang grid, with fewer launches
#####
#
# `fill_halo_regions!((u, v))` of Oceananigans fills the bottom and top halos of each component
# of each panel with a launch of its own, four in all, then the seam halos of each component of each
# panel by interpolation from the other panel. The two components
# are at different locations, so Oceananigans does not group them. One launch fills the four here,
# with the functions that the launch of one field calls (`_fill_bottom_halo!`, `_fill_top_halo!`),
# for the boundary conditions that read no argument of the fill, as Oceananigans decides for the
# fields that it groups itself (`needs_halo_fill_args`). Any other boundary conditions are filled
# by Oceananigans. The seam halos are filled as Oceananigans fills them.
#
# TODO (Oceananigans): `fill_halo_regions!((u, v))` of a Yin-Yang vector could group the bottom and
# top fills of its two components, which differ in their size only.

using Oceananigans: instantiated_location
using Oceananigans.BoundaryConditions: BoundaryCondition, Flux, Value, Gradient, needs_halo_fill_args,
                                       _fill_bottom_halo!, _fill_top_halo!
using Oceananigans.MultiRegion: YinYangXComponent, YinYangYComponent, seam_halos, horizontal_location,
                                yin_yang_interpolation, interpolation_table, launch_yin_yang_interpolation!,
                                _interpolate_yin_yang_vector_component!, without_boundary_conditions
using Oceananigans.Utils: KernelParameters, getregion

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Fill the halos of the horizontal vector `(u, v)` as `fill_halo_regions!((u, v), args...; kwargs...)` does,
with fewer kernel launches when `u` and `v` are the components of a Yin-Yang vector whose bottom and top
boundary conditions are of the kinds that read no `args`.
"""
fill_horizontal_velocity_pair_halos!(u, v, args::Vararg{Any, N}; kwargs...) where N =
    fill_halo_regions!((u, v), args...; kwargs...)

function fill_horizontal_velocity_pair_halos!(u::YinYangXComponent, v::YinYangYComponent, args::Vararg{Any, N};
                                              kwargs...) where N
    if isempty(kwargs) && fusable_vertical_boundary_conditions(u, v)
        without_boundary_conditions(u.boundary_conditions) && return nothing
        fill_velocity_bottom_and_top_halos!(u, v)
        seam_halos(u) && interpolate_velocity_seam_halos!(u, v)
    else
        fill_halo_regions!((u, v), args...; kwargs...)
    end

    return nothing
end

# Bottom and top conditions that one launch fills, in the four fields. Others (and none at all) are Oceananigans'.
fusable_side(side) = false
fusable_side(side::BoundaryCondition{<:Union{Flux, Value, Gradient}}) = !needs_halo_fill_args(side)

fusable_bottom_and_top(bcs) = false
fusable_bottom_and_top(bcs::FieldBoundaryConditions) = fusable_side(bcs.bottom) & fusable_side(bcs.top)

full_indices(indices) = indices isa Tuple{Colon, Colon, Colon}
full_indices(f, r) = full_indices(getregion(f.indices, r))

# One launch, on the architecture of panel 1, writes the four fields of both panels: only when all
# of them sit on one architecture. (`YinYangGrid` of Oceananigans puts both panels on its one
# architecture; this guards grids whose panels were built otherwise.)
region_architecture(f, r) = getregion(f.grid, r).architecture

function shared_architecture(u, v)
    arch = region_architecture(u, 1)
    return (region_architecture(u, 2) == arch) & (region_architecture(v, 1) == arch) &
           (region_architecture(v, 2) == arch)
end

function fusable_vertical_boundary_conditions(u, v)
    u¹, u² = getregion(u.boundary_conditions, 1), getregion(u.boundary_conditions, 2)
    v¹, v² = getregion(v.boundary_conditions, 1), getregion(v.boundary_conditions, 2)

    return fusable_bottom_and_top(u¹) & fusable_bottom_and_top(u²) &
           fusable_bottom_and_top(v¹) & fusable_bottom_and_top(v²) &
           full_indices(u, 1) & full_indices(u, 2) & full_indices(v, 1) & full_indices(v, 2) &
           shared_architecture(u, v)
end

@kernel function _fill_velocity_bottom_and_top_halos!(u¹, v¹, u², v², bcs¹, bcs², uloc, vloc, grid¹, grid², Nᵘ, Nᵛ)
    i, j = @index(Global, NTuple)
    ubcs¹, vbcs¹ = bcs¹
    ubcs², vbcs² = bcs²

    if (i ≤ Nᵘ[1]) & (j ≤ Nᵘ[2])
        _fill_bottom_halo!(i, j, grid¹, u¹, first(ubcs¹), uloc)
        _fill_top_halo!(i, j, grid¹, u¹, last(ubcs¹), uloc)
        _fill_bottom_halo!(i, j, grid², u², first(ubcs²), uloc)
        _fill_top_halo!(i, j, grid², u², last(ubcs²), uloc)
    end

    if (i ≤ Nᵛ[1]) & (j ≤ Nᵛ[2])
        _fill_bottom_halo!(i, j, grid¹, v¹, first(vbcs¹), vloc)
        _fill_top_halo!(i, j, grid¹, v¹, last(vbcs¹), vloc)
        _fill_bottom_halo!(i, j, grid², v², first(vbcs²), vloc)
        _fill_top_halo!(i, j, grid², v², last(vbcs²), vloc)
    end
end

# The extent of a launch that fills the bottom and top halos of a field: the interior of its location,
# as `fill_halo_size` of Oceananigans for a field without windows
horizontal_extent(grid, loc) = size(grid, loc)[1:2]

function fill_velocity_bottom_and_top_halos!(u, v)
    grid¹, grid² = getregion(u.grid, 1), getregion(u.grid, 2)
    uloc, vloc = instantiated_location(u), instantiated_location(v)
    Nᵘ, Nᵛ = horizontal_extent(grid¹, uloc), horizontal_extent(grid¹, vloc)
    sides(f, r) = (getregion(f.boundary_conditions, r).bottom, getregion(f.boundary_conditions, r).top)

    launch!(grid¹.architecture, grid¹, KernelParameters(1:max(Nᵘ[1], Nᵛ[1]), 1:max(Nᵘ[2], Nᵛ[2])),
            _fill_velocity_bottom_and_top_halos!,
            getregion(u.data, 1), getregion(v.data, 1), getregion(u.data, 2), getregion(v.data, 2),
            (sides(u, 1), sides(v, 1)), (sides(u, 2), sides(v, 2)), uloc, vloc, grid¹, grid², Nᵘ, Nᵛ)

    return nothing
end

# The halos across the seam, as `fill_halo_regions!((u, v))` of Oceananigans fills them: each component is
# interpolated from both components of the other panel, at its own location and at the other's, and
# rotated into the basis of its panel, one launch per component and panel.
# TODO (Oceananigans): this repeats the seam part of `fill_halo_regions!((u, v))` of a Yin-Yang vector,
# which has no entry point of its own that skips the bottom and top fills.
function interpolate_velocity_seam_halos!(u, v)
    grid = u.grid
    ℓu, ℓv = horizontal_location(u), horizontal_location(v)
    table(ℓ, ℓ′) = interpolation_table(yin_yang_interpolation(grid), ℓ..., ℓ′...)
    uu, uv, vu, vv = table(ℓu, ℓu), table(ℓu, ℓv), table(ℓv, ℓu), table(ℓv, ℓv)

    for r in 1:2
        uʳ, vʳ = getregion(u.data, r), getregion(v.data, r)
        uᵈ, vᵈ = getregion(u.data, 3 - r), getregion(v.data, 3 - r)
        panel = getregion(grid, r)
        launch_yin_yang_interpolation!(panel, axes(uʳ, 3), uu, _interpolate_yin_yang_vector_component!,
                                       uʳ, uᵈ, vᵈ, panel, instantiated_location(u), (uu, uv), Val(1))
        launch_yin_yang_interpolation!(panel, axes(vʳ, 3), vv, _interpolate_yin_yang_vector_component!,
                                       vʳ, uᵈ, vᵈ, panel, instantiated_location(v), (vu, vv), Val(2))
    end

    return nothing
end
