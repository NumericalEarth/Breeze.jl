#####
##### Seam halos at constant physical height on a terrain-following Yin-Yang grid.
#####
##### Oceananigans fills each halo cell of a Yin-Yang panel by horizontal interpolation from the other panel at the same
##### vertical index, that is at constant r. With terrain the donor columns sit at heights r + h_d b(r), so a constant-r halo
##### value mixes donor values from different heights, and the receiver, whose own level is at r + h b(r), sees a pressure
##### inconsistent with its levels: the pressure gradient across the seam is wrong by about ∂p/∂z (h - h̃) b, which drives a
##### seam-localized instability at rest over steep terrain.
#####
##### Here each halo receiver takes its own physical height z; every donor column of its stencil is interpolated linearly in
##### z to that height first, and only then are the horizontal weights applied (and, for a horizontal vector, the rotation).
##### For a field linear in z this is exact; otherwise the error is that of linear vertical interpolation in the donor
##### columns. (Correcting the constant-r halo column afterwards cannot remove the horizontal mixing of donor heights,
##### ½ p″ Var(z_d), which is why the interpolation is done column by column.) The vertical halos keep the constant-r values.
#####
##### TODO(Oceananigans): this belongs in the Yin-Yang interpolation itself (MultiRegion/yin_yang_halo_reconstruction.jl).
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

# Donor field `c` of panel `grid` in column (i, j), interpolated linearly in z to the height `z`, starting the search at `m₀`
@inline function column_value_at_height(c, i, j, z, m₀, grid, ℓx, ℓy, ℓz, kmax)
    m = clamp(m₀, 1, kmax - 1)
    for _ in 1:kmax
        up = (m < kmax - 1) & (znode(i, j, m + 1, grid, ℓx, ℓy, ℓz) < z)
        m = ifelse(up, m + 1, m)
    end
    for _ in 1:kmax
        down = (m > 1) & (znode(i, j, m, grid, ℓx, ℓy, ℓz) > z)
        m = ifelse(down, m - 1, m)
    end
    z₁ = znode(i, j, m, grid, ℓx, ℓy, ℓz)
    z₂ = znode(i, j, m + 1, grid, ℓx, ℓy, ℓz)
    @inbounds return c[i, j, m] + (c[i, j, m + 1] - c[i, j, m]) * (z - z₁) / (z₂ - z₁)   # extrapolated from the end pair outside
end

# The horizontal interpolation of the donor columns of stencil `n` of `table`, each at height `z` (level k when k is a vertical
# halo). A donor column whose lowest level is above `z` holds no value there (the height is below its ground), and extrapolating
# it down by up to the terrain difference across the stencil would dominate the error. Such columns are dropped, and the
# positive parts of the remaining weights are renormalized, as Oceananigans does for immersed donors; only when every donor
# column is above `z` are they extrapolated, with the full weights.
@inline function donor_columns_at_height(donor, donor_grid, loc, table::MultiRegion.YinYangInterpolationTable{S}, n, k, z, kmax) where S
    ℓx, ℓy, ℓz = loc
    interior_level = (k >= 1) & (k <= kmax)
    FT = eltype(donor)
    full = zero(FT)
    covered = zero(FT)
    covered_weight = zero(FT)
    all_covered = true
    @inbounds begin
        i₀, j₀ = table.donors.i[n], table.donors.j[n]
        for b in 1:S
            for a in 1:S
                i, j = i₀ + a - 1, j₀ + b - 1
                w = table.weights.x[n, a] * table.weights.y[n, b]
                v = ifelse(interior_level, column_value_at_height(donor, i, j, z, k, donor_grid, ℓx, ℓy, ℓz, kmax), donor[i, j, k])
                above_ground = !interior_level | (znode(i, j, 1, donor_grid, ℓx, ℓy, ℓz) <= z)
                full += w * v
                w⁺ = ifelse(above_ground, max(0, w), zero(FT))
                covered += w⁺ * v
                covered_weight += w⁺
                all_covered &= above_ground
            end
        end
    end
    return ifelse(all_covered | (covered_weight <= 0), full, covered / ifelse(covered_weight > 0, covered_weight, one(FT)))
end

@kernel function _terrain_yin_yang_scalar!(c, grid, donor, donor_grid, loc, table, kmax)
    n, k = @index(Global, NTuple)
    @inbounds begin
        i = table.receivers.i[n]
        j = table.receivers.j[n]
        z = znode(i, j, clamp(k, 1, kmax), grid, loc...)
        c[i, j, k] = donor_columns_at_height(donor, donor_grid, loc, table, n, k, z, kmax)
    end
end

@kernel function _terrain_yin_yang_vector_component!(c, grid, uᵈ, vᵈ, donor_grid, loc, locᵘ, locᵛ, tables, component, kmax)
    n, k = @index(Global, NTuple)
    @inbounds begin
        u_table, v_table = tables
        i = u_table.receivers.i[n]
        j = u_table.receivers.j[n]
        z = znode(i, j, clamp(k, 1, kmax), grid, loc...)
        ũ = donor_columns_at_height(uᵈ, donor_grid, locᵘ, u_table, n, k, z, kmax)
        ṽ = donor_columns_at_height(vᵈ, donor_grid, locᵛ, v_table, n, k, z, kmax)
        c[i, j, k] = MultiRegion.rotated_component(component, ũ, ṽ, u_table.rotation.cosψ[n], u_table.rotation.sinψ[n])
    end
end

vertical_extent(::Center, grid) = size(grid, 3)
vertical_extent(::Face, grid) = size(grid, 3) + 1

function Oceananigans.BoundaryConditions.fill_halo_regions!(field::TerrainYinYangField, args::Vararg{Any, N}; kwargs...) where N
    seam_correction_enabled[] || return invoke(fill_halo_regions!, Tuple{YinYangField, Vararg{Any, N}}, field, args...; kwargs...)
    MultiRegion.without_boundary_conditions(field.boundary_conditions) && return nothing
    MultiRegion.fill_yin_yang_vertical_halos!(field, args...)
    MultiRegion.seam_halos(field) || return nothing
    grid = field.grid
    loc = instantiated_location(field)
    loc[3] isa Nothing && return invoke(fill_halo_regions!, Tuple{YinYangField, Vararg{Any, N}}, field, args...; kwargs...)
    table = MultiRegion.interpolation_table(MultiRegion.yin_yang_interpolation(grid), loc[1], loc[2])
    for r in 1:2
        panel = getregion(grid, r); donor = 3 - r
        data = getregion(field.data, r)
        MultiRegion.launch_yin_yang_interpolation!(panel, axes(data, 3), table, _terrain_yin_yang_scalar!,
                                                   data, panel, getregion(field.data, donor), getregion(grid, donor), loc, table,
                                                   vertical_extent(loc[3], panel))
    end
    return nothing
end

function Oceananigans.BoundaryConditions.fill_halo_regions!((u, v)::Tuple{TerrainYinYangXComponent, TerrainYinYangYComponent}, args::Vararg{Any, N};
                                                            kwargs...) where N
    seam_correction_enabled[] ||
        return invoke(fill_halo_regions!, Tuple{Tuple{MultiRegion.YinYangXComponent, MultiRegion.YinYangYComponent}, Vararg{Any, N}}, (u, v), args...; kwargs...)
    MultiRegion.without_boundary_conditions(u.boundary_conditions) && return nothing
    MultiRegion.fill_yin_yang_vertical_halos!(u, args...)
    MultiRegion.fill_yin_yang_vertical_halos!(v, args...)
    MultiRegion.seam_halos(u) || return nothing
    grid = u.grid
    ℓu, ℓv = MultiRegion.horizontal_location(u), MultiRegion.horizontal_location(v)
    table(ℓ, ℓ′) = MultiRegion.interpolation_table(MultiRegion.yin_yang_interpolation(grid), ℓ..., ℓ′...)
    uu, uv, vu, vv = table(ℓu, ℓu), table(ℓu, ℓv), table(ℓv, ℓu), table(ℓv, ℓv)
    locᵘ, locᵛ = instantiated_location(u), instantiated_location(v)
    for r in 1:2
        panel = getregion(grid, r); donor_grid = getregion(grid, 3 - r)
        uʳ, vʳ = getregion(u.data, r), getregion(v.data, r)
        uᵈ, vᵈ = getregion(u.data, 3 - r), getregion(v.data, 3 - r)
        kmax = vertical_extent(locᵘ[3], panel)
        # u at u-receivers from both donor components (u-table at u, v-table at v), then rotated; likewise v
        MultiRegion.launch_yin_yang_interpolation!(panel, axes(uʳ, 3), uu, _terrain_yin_yang_vector_component!,
                                                   uʳ, panel, uᵈ, vᵈ, donor_grid, locᵘ, locᵘ, locᵛ, (uu, uv), Val(1), kmax)
        MultiRegion.launch_yin_yang_interpolation!(panel, axes(vʳ, 3), vv, _terrain_yin_yang_vector_component!,
                                                   vʳ, panel, uᵈ, vᵈ, donor_grid, locᵛ, locᵘ, locᵛ, (vu, vv), Val(2), kmax)
    end
    return nothing
end

# On by default; a switch for A/B tests of the seam correction (a driver or test sets it before the model is built)
const seam_correction_enabled = Ref(true)

"""
    seam_stencil_census(grid, ℓx = Center(), ℓy = Center(), ℓz = Center())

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
