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
@inline seam_decay(r, k, ℓz, f::SLEVEDecay) = b_sleve(r, f)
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

# On by default; a switch for A/B tests of the seam correction (a driver or test sets it before the model is built)
const seam_correction_enabled = Ref(true)
