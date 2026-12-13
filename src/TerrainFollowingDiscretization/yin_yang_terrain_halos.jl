#####
##### Seam halos at constant physical height on a terrain-following Yin-Yang grid.
#####
##### Oceananigans fills each halo cell of a Yin-Yang panel by horizontal interpolation from the other panel at the same
##### vertical index, that is at constant r. With terrain the donor columns sit at heights r + h_d b(r), so the halo column
##### holds the donor field at z̃(k) = r_k + h̃ b(r_k), with h̃ the donor terrain interpolated to the halo node by the same
##### weights, while the receiver needs it at z(k) = r_k + h b(r_k), with h its own terrain there. Over steep terrain at
##### the seam (h ≠ h̃) the halo then carries a pressure inconsistent with the receiver's levels, and the pressure gradient
##### across the seam is wrong by about ∂p/∂z (h - h̃) b; this drives a seam-localized instability at rest.
#####
##### After the constant-r fill, each halo column is interpolated vertically from z̃ to z. Because b > 0, the shift
##### z - z̃ = (h - h̃) b has one sign in a column, so the column is updated in place, upward when the targets are higher and
##### downward when they are lower, each value read before it is overwritten.
#####
##### Why after the fill and not donor column by donor column: interpolating each donor column vertically to the
##### receiver height before the horizontal weights replaces the mixing error ½ p″ Var_w(z_d) by a vertical interpolation
##### error p″ δ_d (Δz - δ_d) / 2 in every donor column, with δ_d the full terrain difference across the stencil; on the
##### seam-mountain test grid that is 483 Pa against 3.5 Pa for this correction and 16.6 Pa for the constant-r fill.
#####
##### TODO(Oceananigans): this belongs in the Yin-Yang interpolation itself (MultiRegion/yin_yang_halo_reconstruction.jl):
##### interpolate each donor column to the receiver's physical height before the horizontal weights are applied.
#####

using Oceananigans.MultiRegion: YinYangGrid, YinYangField, MultiRegion
using Oceananigans.Utils: getregion, KernelParameters

const TerrainYinYangGrid = YinYangGrid{<:Any, <:Any, <:Any, <:Any, <:TerrainFollowingVerticalDiscretization}
const TerrainYinYangField = Field{<:Any, <:Any, <:Any, <:Any, <:TerrainYinYangGrid}
const TerrainYinYangXComponent = Field{<:Face, <:Center, <:Any, <:Any, <:TerrainYinYangGrid}
const TerrainYinYangYComponent = Field{<:Center, <:Face, <:Any, <:Any, <:TerrainYinYangGrid}

# The terrain height h̃ of the donor columns, interpolated to the halo nodes at the horizontal location (ℓx, ℓy):
# the receiver terrain at that stagger, halo-filled by the same Yin-Yang interpolation as any field.
# Keyed by grid and stagger; host-side bookkeeping only (the kernels receive the fields)
const seam_terrain_caches = IdDict{Any, Dict{Tuple{DataType, DataType}, Field}}()

# The single terrain component of each formulation, and its decay b(r)
seam_terrain(f::LinearDecay) = f.h
seam_terrain(f::SLEVEDecay) = f.h
seam_terrain(f::TwoLevelDecay) = f.h₁   # materialize_terrain_with_halos! sets h₂ = 0

@inline seam_decay(r, k, ℓz, f::LinearDecay) = b_linear(r, f.z_top)
@inline seam_decay(r, k, ℓz, f::SLEVEDecay) = sleve_b(f.basis, k, ℓz)
@inline seam_decay(r, k, ℓz, f::TwoLevelDecay) = sleve_b₁(f.basis, k, ℓz)

@kernel function _receiver_terrain!(h̃, h, grid, ℓx, ℓy)
    i, j = @index(Global, NTuple)
    @inbounds h̃[i, j, 1] = terrain_at_stagger(i, j, grid, h, ℓx, ℓy)
end

function donor_terrain(grid, ℓx, ℓy)
    cache = get!(() -> Dict{Tuple{DataType, DataType}, Field}(), seam_terrain_caches, grid)
    key = (typeof(ℓx), typeof(ℓy))
    haskey(cache, key) && return cache[key]
    h̃ = Field{typeof(ℓx), typeof(ℓy), Nothing}(grid)
    for r in 1:2
        panel = getregion(grid, r)
        launch!(architecture(panel), panel, :xy, _receiver_terrain!, getregion(h̃, r), seam_terrain(panel.z.formulation), panel, ℓx, ℓy)
    end
    invoke(fill_halo_regions!, Tuple{YinYangField}, h̃)
    cache[key] = h̃
    return h̃
end

@inline seam_source_height(i, j, m, grid, h̃, f, ℓz) = (r = rnode(m, grid, ℓz); @inbounds r + h̃[i, j, 1] * seam_decay(r, m, ℓz, f))

# The outermost halo ring is skipped: the terrain at a face stagger there would read beyond the halo
@kernel function _seam_halo_physical_height!(c, h̃, grid, f, ℓx, ℓy, ℓz, Nx, Ny, Hx, Hy, kmax)
    p, q = @index(Global, NTuple)
    i, j = p - Hx + 1, q - Hy + 1
    halo = (i < 1) | (i > Nx) | (j < 1) | (j > Ny)
    @inbounds if halo
        h = terrain_at_stagger(i, j, grid, seam_terrain(f), ℓx, ℓy)
        Δh = h - h̃[i, j, 1]
        if Δh != 0
            upward = Δh > 0
            # the end pairs before any overwrite, for the extrapolation beyond the source column
            c₁, c₂ = c[i, j, 1], c[i, j, 2]
            cₙ₋₁, cₙ = c[i, j, kmax - 1], c[i, j, kmax]
            for n in 1:kmax
                k = ifelse(upward, n, kmax + 1 - n)
                r = rnode(k, grid, ℓz)
                z = r + h * seam_decay(r, k, ℓz, f)
                # the source level m with z̃(m) ≤ z < z̃(m + 1), clamped to 1:kmax-1 (z̃ increases with m)
                m = 0
                for m′ in 1:kmax
                    m += ifelse(seam_source_height(i, j, m′, grid, h̃, f, ℓz) <= z, 1, 0)
                end
                m = clamp(m, 1, kmax - 1)
                z₁ = seam_source_height(i, j, m, grid, h̃, f, ℓz)
                z₂ = seam_source_height(i, j, m + 1, grid, h̃, f, ℓz)
                # upward, levels ≥ k are untouched; downward, levels ≤ k; the end pairs come from the saved values
                lower = ifelse(m == 1, c₁, ifelse(m == kmax - 1, cₙ₋₁, c[i, j, m]))
                upper = ifelse(m == 1, c₂, ifelse(m == kmax - 1, cₙ, c[i, j, m + 1]))
                c[i, j, k] = lower + (upper - lower) * (z - z₁) / (z₂ - z₁)
            end
        end
    end
end

vertical_extent(::Center, grid) = size(grid, 3)
vertical_extent(::Face, grid) = size(grid, 3) + 1

function correct_seam_halos!(field)
    MultiRegion.seam_halos(field) || return nothing
    grid = field.grid
    ℓx, ℓy, ℓz = instantiated_location(field)
    ℓz isa Nothing && return nothing
    h̃ = donor_terrain(grid, ℓx, ℓy)
    for r in 1:2
        panel = getregion(grid, r)
        Nx, Ny, Nz = size(panel)
        Hx, Hy = halo_size(panel)[1:2]
        kmax = vertical_extent(ℓz, panel)
        parameters = KernelParameters((Nx + 2Hx - 2, Ny + 2Hy - 2), (0, 0))
        launch!(architecture(panel), panel, parameters, _seam_halo_physical_height!, getregion(field.data, r), getregion(h̃.data, r),
                panel, panel.z.formulation, ℓx, ℓy, ℓz, Nx, Ny, Hx, Hy, kmax)
    end
    return nothing
end

#####
##### Halo terrain from the neighbour panel's owned terrain
#####
##### The halo cells of a panel image the other panel's interior, and their fields are filled by interpolating the other
##### panel's owned cells. Their terrain must be the same interpolation of the other panel's owned terrain, or the halo
##### fields sit on a terrain the other panel does not have. Heights prepared independently at the halo nodes (from a DEM,
##### say) differ from that interpolation wherever the terrain is rough, the land mask is resolved differently, or the
##### source holds no data in the outer halo; on a realistic Earth topography at Nφ = 45 that is 13 % of the Yin halo
##### cells and 24 % of the Yang halo cells by more than 10 m, up to 670 m.
#####

# The owned (interior) heights of one panel, from heights on the panel's parent layout, on its interior, or a function of (λ, φ)
function owned_heights(panel, heights::AbstractArray)
    Nx, Ny = size(panel, 1), size(panel, 2)
    Hx, Hy = halo_size(panel)[1:2]
    size(heights)[1:2] == (Nx, Ny) && return Array{Float64}(heights[:, :, 1])
    size(heights)[1:2] == (Nx + 2Hx, Ny + 2Hy) ||
        throw(ArgumentError("heights must have the panel's interior size $((Nx, Ny)) or parent size $((Nx + 2Hx, Ny + 2Hy)), got $(size(heights))"))
    return Array{Float64}(heights[(Hx + 1):(Hx + Nx), (Hy + 1):(Hy + Ny), 1])
end

function owned_heights(panel, topography::Function)
    cpu_panel = on_architecture(CPU(), panel)
    return [Float64(topography(λnode(i, j, 1, cpu_panel, Center(), Center(), Center()),
                               φnode(i, j, 1, cpu_panel, Center(), Center(), Center()))) for i in 1:size(panel, 1), j in 1:size(panel, 2)]
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Fill the terrain of both panels of the terrain-following Yin-Yang `grid` from `heights`, a pair (one entry per panel) of
heights on the panel's parent layout or interior, or a function of longitude and latitude. Only each panel's owned heights
are used: the halo heights are the other panel's owned terrain interpolated to the halo nodes by the Yin-Yang
interpolation that fills the halos of every field, so a halo column carries exactly the terrain its fields are
interpolated from. Halo values in `heights` are ignored.
"""
function materialize_terrain_with_halos!(grid::TerrainYinYangGrid, heights)
    h = Field{Center, Center, Nothing}(grid)
    for r in 1:2
        panel = getregion(grid, r)
        Nx, Ny = size(panel, 1), size(panel, 2)
        Hx, Hy = halo_size(panel)[1:2]
        owned = owned_heights(panel, panel_heights(heights, r))
        data = parent(getregion(h, r))
        copyto!(view(data, (Hx + 1):(Hx + Nx), (Hy + 1):(Hy + Ny), 1:1), on_architecture(architecture(data), reshape(owned, Nx, Ny, 1)))
    end
    invoke(fill_halo_regions!, Tuple{YinYangField}, h)
    for r in 1:2
        materialize_terrain_with_halos!(getregion(grid, r), Array(parent(getregion(h, r)))[:, :, 1])
    end
    return grid
end

materialize_terrain_with_halos!(grid::TerrainYinYangGrid, heights::AbstractArray) =
    invoke(materialize_terrain_with_halos!, Tuple{TerrainYinYangGrid, Any}, grid, heights)

materialize_terrain_with_halos!(grid::TerrainYinYangGrid, topography::Function) =
    invoke(materialize_terrain_with_halos!, Tuple{TerrainYinYangGrid, Any}, grid, topography)

panel_heights(heights, r) = heights[r]
panel_heights(topography::Function, r) = topography

function Oceananigans.BoundaryConditions.fill_halo_regions!(field::TerrainYinYangField, args::Vararg{Any, N}; kwargs...) where N
    invoke(fill_halo_regions!, Tuple{YinYangField, Vararg{Any, N}}, field, args...; kwargs...)
    seam_correction_enabled[] && correct_seam_halos!(field)
    return nothing
end

function Oceananigans.BoundaryConditions.fill_halo_regions!(uv::Tuple{TerrainYinYangXComponent, TerrainYinYangYComponent}, args::Vararg{Any, N};
                                                            kwargs...) where N
    invoke(fill_halo_regions!, Tuple{Tuple{MultiRegion.YinYangXComponent, MultiRegion.YinYangYComponent}, Vararg{Any, N}}, uv, args...; kwargs...)
    if seam_correction_enabled[]
        correct_seam_halos!(uv[1])
        correct_seam_halos!(uv[2])
    end
    return nothing
end

# Off by default: the correction is not yet proven in long runs, and SLEVE grids with a thin lowest layer run without it.
# A switch for comparisons; set it before the model is built.
const seam_correction_enabled = Ref(false)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Host-side census of the seam halo stencils of a terrain-following Yin-Yang `grid` at location `(ℓx, ℓy, ℓz)`: over every
receiver and interior level, the number of receiver levels that drop donor columns (donor ground above the receiver height),
the largest dropped fraction of the positive stencil weight, and the number of receiver levels whose donors are all dropped,
which fall back to extrapolation.
"""
function seam_stencil_census(grid, ℓx = Center(), ℓy = Center(), ℓz = Center())
    cpu_grid = on_architecture(CPU(), grid)
    table = MultiRegion.interpolation_table(MultiRegion.yin_yang_interpolation(cpu_grid), ℓx, ℓy)
    S = size(table.weights.x, 2)
    with_drops = 0; extrapolated = 0; largest_fraction = 0.0; levels = 0
    for r in 1:2
        panel = getregion(cpu_grid, r); donor_grid = getregion(cpu_grid, 3 - r)
        kmax = vertical_extent(ℓz, panel)
        for n in 1:length(table), k in 1:kmax
            i, j = table.receivers.i[n], table.receivers.j[n]
            z = znode(i, j, k, panel, ℓx, ℓy, ℓz)
            i₀, j₀ = table.donors.i[n], table.donors.j[n]
            dropped = 0.0; total = 0.0; kept = 0
            for b in 1:S, a in 1:S
                w⁺ = max(0, table.weights.x[n, a] * table.weights.y[n, b])
                total += w⁺
                if znode(i₀ + a - 1, j₀ + b - 1, 1, donor_grid, ℓx, ℓy, ℓz) > z
                    dropped += w⁺
                else
                    kept += 1
                end
            end
            levels += 1
            dropped > 0 && (with_drops += 1; largest_fraction = max(largest_fraction, dropped / total))
            kept == 0 && (extrapolated += 1)
        end
    end
    return (; receiver_levels = levels, receiver_levels_with_drops = with_drops, largest_dropped_weight_fraction = largest_fraction,
              extrapolated_receiver_levels = extrapolated)
end
