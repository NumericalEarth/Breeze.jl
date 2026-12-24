#####
##### Terrain on a Yin-Yang grid
#####

using Oceananigans.MultiRegion: YinYangGrid, YinYangField, MultiRegion
using Oceananigans.Utils: getregion
using Oceananigans.Fields: interior

const TerrainYinYangGrid = YinYangGrid{<:Any, <:Any, <:Any, <:Any, <:TerrainFollowingVerticalDiscretization}

# TODO (Oceananigans): rebuilding from the vertical coordinate of the first
# panel loses the other panel's terrain. A new mesh needs its own heights
# and slopes, and geographic output must preserve the vertical sampling.
function Oceananigans.Grids.with_halo(halo, grid::TerrainYinYangGrid)
    halo == halo_size(grid) && return grid
    throw(ArgumentError("Construct the YinYangGrid with halo=$halo before materializing terrain."))
end

MultiRegion.latitude_longitude_grid(::TerrainYinYangGrid; kwargs...) =
    throw(ArgumentError("Cannot infer geographic terrain from one Yin-Yang panel. " *
                        "Pass a destination grid with matching vertical nodes to remapped_field."))

# The same horizontal interpolation must be used for heights and fields.
# Values outside the interior of a supplied panel can be missing or stale.
function terrain_height_field(grid::TerrainYinYangGrid, heights::Union{Tuple, NamedTuple, AbstractArray})
    length(heights) == 2 || throw(ArgumentError("Provide one topography per panel (Yin, Yang)."))
    h = Field{Center, Center, Nothing}(grid)
    for r in 1:2
        panel = getregion(h, r)
        values = heights[r]
        if values isa Function
            set!(panel, values)
            continue
        end
        values isa AbstractArray || throw(ArgumentError("Panel $r needs a height array or a function of longitude and latitude."))
        Nx, Ny = size(panel)[1:2]
        Hx, Hy = halo_size(panel.grid)[1:2]
        full = (Nx + 2Hx, Ny + 2Hy)
        if size(values) in (full, (full..., 1))
            values = view(values, Hx+1:Hx+Nx, Hy+1:Hy+Ny, 1)
        end
        size(values) in ((Nx, Ny), (Nx, Ny, 1)) ||
            throw(ArgumentError("Panel $r needs heights of interior size $((Nx, Ny)) or parent size $full, got $(size(values))"))
        interior(panel) .= on_architecture(architecture(panel), values)
    end
    fill_halo_regions!(h)
    return h
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Set both panels from `topography(λ, φ)` or a pair `(yin, yang)`. Each entry
can be a function or an array covering the panel interior or full parent. Input halos
are ignored. The same interpolation that fills a field's seam halos supplies
the terrain there. Each panel then computes slopes in its own coordinates.
"""
function materialize_terrain!(grid::TerrainYinYangGrid, topography)
    isnothing(topography) && throw(ArgumentError("Supply a topography function or one topography per panel."))
    h = terrain_height_field(grid, topography)
    # Check both panels, including interpolated heights, before changing either.
    for r in 1:2
        validate_terrain_heights(getregion(grid, r), parent(getregion(h, r)))
    end
    @apply_regionally install_panel_terrain!(grid, h)
    return grid
end

materialize_terrain_with_halos!(grid::TerrainYinYangGrid, topography) = materialize_terrain!(grid, topography)
