#####
##### Terrain on a Yin-Yang grid
#####

using Oceananigans.MultiRegion: YinYangGrid, YinYangField, MultiRegion
using Oceananigans.Utils: getregion
using Oceananigans.Fields: interior
using Oceananigans.BoundaryConditions: FBC

const TerrainYinYangGrid = YinYangGrid{<:Any, <:Any, <:Any, <:Any, <:TerrainFollowingVerticalDiscretization}
const TerrainYinYangCenterField = Field{Center, Center, Center, <:Any, <:TerrainYinYangGrid}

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

#####
##### Optional vertical interpolation of centered scalars
#####

# With a shared terrain field the interpolated donor height already matches
# the receiver. Separately initialized panels can differ at the seam.
# TODO (Oceananigans): remap staggered components at their own heights before
# rotating them. Here we leave the paired vector exchange intact.
const seam_correction_enabled = Ref(false)

function Oceananigans.BoundaryConditions.fill_halo_regions!(field::TerrainYinYangCenterField, args::Vararg{Any, N}; kwargs...) where N
    invoke(fill_halo_regions!, Tuple{YinYangField, Vararg{Any, N}}, field, args...; kwargs...)
    seam_correction_enabled[] && correct_seam_halos!(field)
    return nothing
end

# Panel materialization puts all the terrain in h₁ for TwoLevelDecay.
@inline seam_terrain(f::Union{LinearDecay, SLEVEDecay}) = f.h
@inline seam_terrain(f::TwoLevelDecay) = f.h₁

@inline seam_decay(r, k, f::LinearDecay) = b_linear(r, f.z_top)
@inline seam_decay(r, k, f::SLEVEDecay) = sleve_b(f.basis, k, Center())
@inline seam_decay(r, k, f::TwoLevelDecay) = sleve_b₁(f.basis, k, Center())

@inline function seam_height(k, grid, h)
    r = rnode(k, grid, Center())
    return r + h * seam_decay(r, k, grid.z.formulation)
end

# The stencil and vertical coordinate are shared by both panels. Each donor owns
# its interpolated heights so replacing either panel invalidates just its own data.
empty_seam_heights(f) = Ref{Union{Nothing, typeof(parent(seam_terrain(f)))}}(nothing)
invalidate_seam_heights!(grid) = isnothing(grid.z.seam_heights) || (grid.z.seam_heights[] = nothing)

function interpolated_seam_heights(panel, table)
    cache = panel.z.seam_heights
    heights = cache[]
    if isnothing(heights)
        h = seam_terrain(panel.z.formulation)
        heights = similar(parent(h), length(table), 1, 1)
        MultiRegion.launch_yin_yang_interpolation!(panel, 1:1, table, _interpolate_seam_heights!,
                                                   heights, panel, h, table)
        cache[] = heights
    end
    return heights
end

@kernel function _interpolate_seam_heights!(heights, panel, h, table)
    n, _ = @index(Global, NTuple)
    h̃ = MultiRegion.interpolate_donor(h, table, n, 1)
    @inbounds heights[n, 1, 1] = ifelse(ordered_donor_column(panel, h̃), h̃, oftype(h̃, NaN))
end

function correct_seam_halos!(field)
    grid = field.grid
    MultiRegion.without_boundary_conditions(field.boundary_conditions) && return nothing
    getregion(field.indices, 1) isa Tuple{Colon, Colon, Colon} || return nothing
    size(grid, 3) ≥ 2 && halo_size(grid)[3] ≥ 1 || return nothing

    # Only a flux condition can be restored without re-evaluating a user
    # boundary function on the other panel's horizontal halos.
    enabled = ntuple(2) do r
        bc = getregion(field.boundary_conditions, r)
        bc.bottom isa FBC && bc.top isa FBC
    end
    any(enabled) || return nothing

    table = MultiRegion.interpolation_table(MultiRegion.yin_yang_interpolation(grid), Center(), Center())
    panels = ntuple(r -> getregion(grid, r), 2)
    data = ntuple(r -> getregion(field.data, r), 2)
    terrain = map(panel -> seam_terrain(panel.z.formulation), panels)
    heights = map(panel -> interpolated_seam_heights(panel, table), panels)
    # The second launch dimension selects the receiving panel. Only the
    # shared vertical coordinate is needed to reconstruct physical heights.
    MultiRegion.launch_yin_yang_interpolation!(panels[1], 1:2, table, _seam_halo_physical_height!,
                                               data, panels[1], terrain, heights, enabled, table)
    return nothing
end

# With separate panels, signed interpolation weights can put the donor
# terrain above the lid even if all its source columns are valid. Keep the
# original halo unless the entire column can be interpolated in order.
@inline function ordered_donor_column(grid, h)
    previous = h
    ordered = isfinite(h)
    for k in 1:size(grid, 3)
        z = seam_height(k, grid, h)
        ordered &= previous < z
        previous = z
    end
    return ordered & (previous < grid.z.formulation.z_top)
end

@kernel function _seam_halo_physical_height!(data, grid, terrain, heights, enabled, table)
    n, r = @index(Global, NTuple)
    @inbounds begin
        i, j = table.receivers.i[n], table.receivers.j[n]
        c = data[r]
        h = terrain[r][i, j, 1]
        h̃ = heights[3 - r][n, 1, 1]

        if enabled[r] && isfinite(h̃) && h != h̃
            # The sign of (h - h̃) b(r) is constant through the column. Walk
            # toward the shifted targets so that unread samples stay intact.
            # Keep the last pair for extrapolation past either end.
            Nz = size(grid, 3)
            start = ifelse(h > h̃, 1, Nz)
            stop = ifelse(h > h̃, Nz, 1)
            step = ifelse(h > h̃, 1, -1)
            m = start + step
            z₁, z₂ = seam_height(start, grid, h̃), seam_height(m, grid, h̃)
            c₁, c₂ = c[i, j, start], c[i, j, m]
            for l in 0:Nz-1
                k = start + l * step
                z = seam_height(k, grid, h)
                while (m != stop) & (step * (z - z₂) > 0)
                    m += step
                    z₁, z₂ = z₂, seam_height(m, grid, h̃)
                    c₁, c₂ = c₂, c[i, j, m]
                end
                c[i, j, k] = c₁ + (c₂ - c₁) * (z - z₁) / (z₂ - z₁)
            end
            # Oceananigans mirrored the first and last samples before the
            # horizontal exchange. Reflect the corrected values as well.
            c[i, j, 0] = c[i, j, 1]
            c[i, j, Nz+1] = c[i, j, Nz]
        end
    end
end
