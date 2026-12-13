#####
##### Allocation + materialization of the terrain-following coordinate.
#####
##### `allocate_formulation` is called from `generate_coordinate` (before the
##### grid exists) and allocates zero-filled raw data arrays for the terrain
##### components, exactly as `MutableVerticalDiscretization` allocates σ via
##### `new_data`. `materialize_terrain!` is called once the grid exists and
##### fills those arrays in place from the topography — the skeleton →
##### materialize pattern. All geometry stays in `grid.z`.
#####

using Oceananigans.Grids: new_data
using Oceananigans.Utils: StaticStridesOffsetArray
using Oceananigans.Operators: δxᶠᶜᶜ, δyᶜᶠᶜ, Δx⁻¹ᶠᶜᶜ, Δy⁻¹ᶜᶠᶜ

@inline centered_data(FT, arch, topo, sz, halo) = new_data(FT, arch, (Center, Center, Nothing), topo, sz, halo)
@inline xface_data(FT, arch, topo, sz, halo) = new_data(FT, arch, (Face,   Center, Nothing), topo, sz, halo)
@inline yface_data(FT, arch, topo, sz, halo) = new_data(FT, arch, (Center, Face,   Nothing), topo, sz, halo)

# A rebuild on another architecture must retain the materialized terrain.
function terrain_arrays(f, FT, arch, sz, halo, topo)
    if f.h !== nothing
        return on_architecture(arch, (f.h, f.∂x_h, f.∂y_h))
    end
    return (centered_data(FT, arch, topo, sz, halo),
               xface_data(FT, arch, topo, sz, halo),
               yface_data(FT, arch, topo, sz, halo))
end

function allocate_formulation(f::LinearDecay, FT, arch, sz, halo, topo, z_top, rᶜ, rᶠ)
    return LinearDecay(FT(z_top), terrain_arrays(f, FT, arch, sz, halo, topo)...)
end

function allocate_formulation(f::SLEVEDecay, FT, arch, sz, halo, topo, z_top, rᶜ, rᶠ)
    ηₕ, s = FT(f.flat_fraction), FT(f.decay_scale)
    validate_sleve_parameters(ηₕ, s)
    basis = sleve_basis(FT, arch, rᶜ, rᶠ, sz[3], halo[3], z_top, ηₕ, s)
    h, ∂x_h, ∂y_h = terrain_arrays(f, FT, arch, sz, halo, topo)
    return SLEVEDecay(FT(z_top), ηₕ, s, h, ∂x_h, ∂y_h, basis)
end

# The derivative jumps where the coordinate becomes flat. Use the difference
# between bounding faces for a cell and between bounding centers for a face.
# Compute these small differences once in double precision, then store in FT.
function sleve_basis(FT, arch, rᶜ, rᶠ, Nz, Hz, z_top, ηₕ, s)
    centers = Float64.(parent(on_architecture(CPU(), rᶜ)))
    faces = Float64.(parent(on_architecture(CPU(), rᶠ)))
    faces[Hz+1] == 0 || throw(ArgumentError("SLEVEDecay requires the first reference face at zero"))
    all(faces[k] < centers[k] < faces[k+1] for k in eachindex(centers)) ||
        throw(ArgumentError("SLEVEDecay needs strictly increasing reference levels in $FT"))
    H = ηₕ * z_top
    isfinite(H) && H > 0 || throw(ArgumentError("SLEVEDecay requires a finite positive cutoff height, got $H"))
    decay(r) = b_sleve(r, Float64(H), Float64(s))

    # Continue each boundary half-cell linearly into the halos. This mirrors
    # the first ghost center about the wall and avoids folding below ground.
    bottom = centers[Hz+1]
    top = centers[Hz+Nz]
    lower = (decay(bottom) - 1) / bottom
    upper = -decay(top) / (z_top - top)
    function basis(r)
        r < 0 && return 1 + lower * r
        r > z_top && return upper * (r - z_top)
        return decay(r)
    end

    bᶜ, bᶠ = basis.(centers), basis.(faces)
    ∂bᶜ = diff(bᶠ) ./ diff(faces)
    ∂bᶠ = [lower; diff(bᶜ) ./ diff(centers); upper]
    profile(values) = StaticStridesOffsetArray(on_architecture(arch, FT.(values)), -Hz)
    return (bᶜ=profile(bᶜ), bᶠ=profile(bᶠ), ∂bᶜ=profile(∂bᶜ), ∂bᶠ=profile(∂bᶠ))
end

# 1D-in-z basis component (Center or Face in z, singleton x, y), zero-filled.
@inline zcenter_data(FT, arch, topo, sz, halo) = new_data(FT, arch, (Nothing, Nothing, Center), topo, sz, halo)
@inline zface_data(FT, arch, topo, sz, halo)   = new_data(FT, arch, (Nothing, Nothing, Face),   topo, sz, halo)

function allocate_two_level_basis(FT, arch, sz, halo, topo)
    zc() = (a = zcenter_data(FT, arch, topo, sz, halo); fill!(a, 0); a)
    zf() = (a = zface_data(FT, arch, topo, sz, halo);   fill!(a, 0); a)
    return TwoLevelBasis(zc(), zf(), zc(), zf(), zc(), zf(), zc(), zf())
end

function allocate_formulation(f::TwoLevelDecay, FT, arch, sz, halo, topo, z_top, rᶜ, rᶠ)
    # Preserve already-materialised data on rebuild (see LinearDecay variant).
    if f.h₁ !== nothing
        return Oceananigans.Architectures.on_architecture(arch,
            TwoLevelDecay(convert(FT, z_top),
                          convert(FT, f.large_scale_height), convert(FT, f.small_scale_height),
                          f.h₁, f.h₂, f.∂x_h₁, f.∂x_h₂, f.∂y_h₁, f.∂y_h₂, f.basis))
    end
    h₁ = centered_data(FT, arch, topo, sz, halo); h₂ = centered_data(FT, arch, topo, sz, halo)
    ∂x_h₁ = xface_data(FT, arch, topo, sz, halo); ∂x_h₂ = xface_data(FT, arch, topo, sz, halo)
    ∂y_h₁ = yface_data(FT, arch, topo, sz, halo); ∂y_h₂ = yface_data(FT, arch, topo, sz, halo)
    for a in (h₁, h₂, ∂x_h₁, ∂x_h₂, ∂y_h₁, ∂y_h₂); fill!(a, 0); end
    basis = allocate_two_level_basis(FT, arch, sz, halo, topo)
    return TwoLevelDecay(convert(FT, z_top),
                 convert(FT, f.large_scale_height), convert(FT, f.small_scale_height),
                 h₁, h₂, ∂x_h₁, ∂x_h₂, ∂y_h₁, ∂y_h₂, basis)
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Fill the terrain components of a `TerrainFollowingVerticalDiscretization` grid
in place from `topography(x, y)`. Must be called after the grid is built (the
horizontal nodes are needed to evaluate the topography). For `TwoLevelDecay`, the
terrain is split into large- and small-scale parts by horizontal smoothing.

The topography is evaluated at the horizontal cell-centre nodes. Its arguments
follow the grid's horizontal coordinates with Flat dimensions dropped, matching
every other `set!` initialiser: `topography(x, y)` on a RectilinearGrid,
`topography(λ, φ)` on a LatitudeLongitudeGrid, and e.g. `topography(x)` when y is
Flat.
"""
function materialize_terrain!(grid, topography)
    materialize_formulation!(grid.z.formulation, grid, topography)
    return grid
end

# Evaluate the topography into a fresh 2D (… , Nothing) field. The field's
# vertical location is `Nothing`, so `set!` evaluates `topography` at the
# horizontal nodes only (with Flat dimensions dropped), without a spurious
# vertical coordinate.
function terrain_height_field(grid, topography)
    h_field = Field((Center(), Center(), nothing), grid)
    set!(h_field, topography)
    fill_halo_regions!(h_field)
    return h_field
end

# Surface slope at face stagger via basic finite difference. We use `δx · Δx⁻¹`
# directly rather than the generalised `∂x` operator: on a TFVD grid `∂x` adds
# a chain-rule vertical correction that accesses neighbouring k-levels — the
# terrain slope is a purely horizontal quantity, so the simple difference is
# what we want.
@kernel function _compute_terrain_slopes!(∂x_h, ∂y_h, grid, h_field)
    i, j = @index(Global, NTuple)
    @inbounds ∂x_h[i, j, 1] = δxᶠᶜᶜ(i, j, 1, grid, h_field) * Δx⁻¹ᶠᶜᶜ(i, j, 1, grid)
    @inbounds ∂y_h[i, j, 1] = δyᶜᶠᶜ(i, j, 1, grid, h_field) * Δy⁻¹ᶜᶠᶜ(i, j, 1, grid)
end

# Compute the surface slopes on the interior, then fill_halo_regions! to wrap
# the (periodic) halos correctly, then copy into the raw slope arrays. The
# grid slope operator ∂z∂x interpolates to i+1 at i=Nx, so the slope halos
# must be valid — an unfilled (zero) halo seeds a boundary instability.
function fill_terrain_slopes!(∂x_raw, ∂y_raw, h_field, grid)
    arch = architecture(grid)
    ∂x = Field((Face(), Center(), nothing), grid)
    ∂y = Field((Center(), Face(), nothing), grid)
    launch!(arch, grid, (size(grid, 1), size(grid, 2)),
            _compute_terrain_slopes!, ∂x, ∂y, grid, h_field)
    fill_halo_regions!(∂x)
    fill_halo_regions!(∂y)
    parent(∂x_raw) .= parent(∂x)
    parent(∂y_raw) .= parent(∂y)
    return nothing
end

# At the ground b′ is most negative, so 1 + h b′(0) > 0 bounds every physical level.
terrain_height_limit(f::LinearDecay) = f.z_top
terrain_height_limit(f::SLEVEDecay) = f.flat_fraction * f.z_top * (f.decay_scale * tanh(inv(f.decay_scale)))

function validate_terrain_heights(grid, heights)
    f = grid.z.formulation
    limit = terrain_height_limit(f)
    lowest, highest = extrema(heights)
    isfinite(lowest) && highest < limit ||
        throw(ArgumentError("terrain heights must be finite and below $limit m to keep layers ordered, got $lowest to $highest m"))

    if f isa SLEVEDecay
        # Each exact half-cell gap is affine in h. Allow for rounding of
        # both the product and the sum in z = r + h b at *both* nodes.
        # Otherwise a column between two ordered extremes can still collapse.
        rᶜ, rᶠ, basis = on_architecture(CPU(), (grid.z.cᵃᵃᶜ, grid.z.cᵃᵃᶠ, f.basis))
        FT = eltype(grid)
        for h in (lowest, highest)
            for k in axes(rᶜ, 1)
                zᶜ = rᶜ[k] + h * basis.bᶜ[k]
                for kᶠ in (k, k+1)
                    zᶠ = rᶠ[kᶠ] + h * basis.bᶠ[kᶠ]
                    gap = kᶠ == k ? zᶜ - zᶠ : zᶠ - zᶜ
                    scale = abs(rᶜ[k]) + abs(h * basis.bᶜ[k]) + abs(rᶠ[kᶠ]) + abs(h * basis.bᶠ[kᶠ])
                    gap > 2eps(FT) * scale ||
                        throw(ArgumentError("Cannot resolve SLEVE cell $k at $h m in $FT. Increase spacing or precision."))
                end
            end
            for slopes in (basis.∂bᶜ, basis.∂bᶠ)
                all(β -> 0 < 1 + h * β < Inf, slopes) ||
                    throw(ArgumentError("Invalid SLEVE spacing at $h m in $FT. Increase spacing or precision."))
            end
        end
    end
    return nothing
end

function materialize_formulation!(f::Union{LinearDecay, SLEVEDecay}, grid, topography)
    h_field = terrain_height_field(grid, topography)
    validate_terrain_heights(grid, parent(h_field))
    parent(f.h) .= parent(h_field)
    fill_terrain_slopes!(f.∂x_h, f.∂y_h, h_field, grid)
    return nothing
end

function materialize_formulation!(f::TwoLevelDecay, grid, topography)
    # Full terrain into a temp field, then split: h₁ = smooth(h) (large scale),
    # h₂ = h − h₁ (small scale). Store the parts in the formulation's arrays.
    h_field = terrain_height_field(grid, topography)

    h₁_field = Field((Center(), Center(), nothing), grid)
    smooth_horizontally!(h₁_field, h_field, grid; passes = 8)   # large-scale part
    fill_halo_regions!(h₁_field)

    h₂_field = Field((Center(), Center(), nothing), grid)
    parent(h₂_field) .= parent(h_field) .- parent(h₁_field)     # small-scale residual
    fill_halo_regions!(h₂_field)

    parent(f.h₁) .= parent(h₁_field)
    parent(f.h₂) .= parent(h₂_field)
    fill_terrain_slopes!(f.∂x_h₁, f.∂y_h₁, h₁_field, grid)
    fill_terrain_slopes!(f.∂x_h₂, f.∂y_h₂, h₂_field, grid)
    fill_two_level_basis!(f.basis, grid, f.z_top, f.large_scale_height, f.small_scale_height)
    return nothing
end

# Evaluate bₙ(r), bₙ′(r) at the reference centre/face nodes (grid.z.cᵃᵃᶜ/cᵃᵃᶠ) and
# store them. Broadcasting over the raw coordinate arrays covers the full halo'd
# k-range and works on CPU and GPU (sinh/cosh broadcast on either architecture).
set_basis_component!(dest, rcoord, fn, z_top, s) =
    (vec(parent(dest)) .= fn.(parent(rcoord), z_top, s); nothing)

function fill_two_level_basis!(basis, grid, z_top, s₁, s₂)
    rᶜ = grid.z.cᵃᵃᶜ   # reference centre coordinate (1D in z, with halos)
    rᶠ = grid.z.cᵃᵃᶠ   # reference face coordinate
    set_basis_component!(basis.b₁ᶜ, rᶜ, b_two_level, z_top, s₁)
    set_basis_component!(basis.b₁ᶠ, rᶠ, b_two_level, z_top, s₁)
    set_basis_component!(basis.b₂ᶜ, rᶜ, b_two_level, z_top, s₂)
    set_basis_component!(basis.b₂ᶠ, rᶠ, b_two_level, z_top, s₂)
    set_basis_component!(basis.∂b₁ᶜ, rᶜ, b′_two_level, z_top, s₁)
    set_basis_component!(basis.∂b₁ᶠ, rᶠ, b′_two_level, z_top, s₁)
    set_basis_component!(basis.∂b₂ᶜ, rᶜ, b′_two_level, z_top, s₂)
    set_basis_component!(basis.∂b₂ᶠ, rᶠ, b′_two_level, z_top, s₂)
    return nothing
end

# Iterated 1-2-1 horizontal smoothing to isolate the large-scale terrain.
# `passes` controls the cutoff: more passes removes finer scales into h₂.
function smooth_horizontally!(out, in_field, grid; passes = 8)
    arch = architecture(grid)
    parent(out) .= parent(in_field)
    tmp = Field((Center(), Center(), nothing), grid)
    for _ in 1:passes
        fill_halo_regions!(out)
        launch!(arch, grid, (size(grid, 1), size(grid, 2)), _smooth_x_121!, tmp, out, grid)

        if size(grid, 2) == 1
            parent(out) .= parent(tmp)
        else
            fill_halo_regions!(tmp)
            launch!(arch, grid, (size(grid, 1), size(grid, 2)), _smooth_y_121!, out, tmp, grid)
        end
    end
    return out
end

@kernel function _smooth_x_121!(out, in_field, grid)
    i, j = @index(Global, NTuple)
    @inbounds begin
        out[i, j, 1] = (in_field[i - 1, j, 1] + 2 * in_field[i, j, 1] + in_field[i + 1, j, 1]) / 4
    end
end

@kernel function _smooth_y_121!(out, in_field, grid)
    i, j = @index(Global, NTuple)
    @inbounds begin
        out[i, j, 1] = (in_field[i, j - 1, 1] + 2 * in_field[i, j, 1] + in_field[i, j + 1, 1]) / 4
    end
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Fill the terrain of `grid` from `heights`, the terrain height at every cell centre of the grid's horizontal parent
layout, halos included (size `(Nx + 2Hx, Ny + 2Hy)`). This is for grids whose halos cannot be filled on their own, such
as one panel of a `YinYangGrid`: the heights of the halo cells come from the same terrain as the other panel's interior,
so the terrain and its slopes agree across the seam without a halo exchange. The slopes are computed on the interior
and the halos (except the outermost face of each direction), from the grid's own metrics. For a whole `YinYangGrid`, the
method for the grid derives the halo heights from the other panel's owned terrain instead.

A `TwoLevelDecay` formulation takes all of the terrain as its large-scale part (`h₂ = 0`), so the large-scale height
alone sets how fast the terrain decays with height.
"""
function materialize_terrain_with_halos!(grid, heights::AbstractArray)
    f = grid.z.formulation
    Nx, Ny = size(grid, 1), size(grid, 2)
    Hx, Hy = halo_size(grid)[1:2]
    size(heights)[1:2] == (Nx + 2Hx, Ny + 2Hy) ||
        throw(ArgumentError("heights must have the horizontal parent size $((Nx + 2Hx, Ny + 2Hy)), got $(size(heights))"))
    materialize_formulation_with_halos!(f, grid, Array{Float64}(heights[:, :, 1]))
    return grid
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Fill the terrain of `grid` from `topography(λ, φ)`, evaluated at the cell centres of the grid's horizontal layout, halos
included (offset indices `1-Hx:Nx+Hx`, `1-Hy:Ny+Hy`). Use this rather than indexing the parent of the grid's coordinate
arrays: those may carry more halo cells than the grid's fields, so their parent is not aligned with the terrain arrays.
"""
function materialize_terrain_with_halos!(grid, topography::Function)
    Nx, Ny = size(grid, 1), size(grid, 2)
    Hx, Hy = halo_size(grid)[1:2]
    cpu_grid = on_architecture(CPU(), grid)
    heights = [topography(λnode(i, j, 1, cpu_grid, Center(), Center(), Center()),
                          φnode(i, j, 1, cpu_grid, Center(), Center(), Center())) for i in 1-Hx:Nx+Hx, j in 1-Hy:Ny+Hy]
    return materialize_terrain_with_halos!(grid, heights)
end

# Slopes at faces from cell-centre heights given on the whole parent layout (offset indices 1-H … N+H)
function terrain_slopes_with_halos(grid, heights)
    Nx, Ny = size(grid, 1), size(grid, 2)
    Hx, Hy = halo_size(grid)[1:2]
    cpu_grid = on_architecture(CPU(), grid)
    h(i, j) = heights[i + Hx, j + Hy]
    ∂x = zeros(Nx + 2Hx, Ny + 2Hy); ∂y = zeros(Nx + 2Hx, Ny + 2Hy)
    for j in 1-Hy:Ny+Hy, i in 2-Hx:Nx+Hx
        ∂x[i + Hx, j + Hy] = (h(i, j) - h(i - 1, j)) * Δx⁻¹ᶠᶜᶜ(i, j, 1, cpu_grid)
    end
    for j in 2-Hy:Ny+Hy, i in 1-Hx:Nx+Hx
        ∂y[i + Hx, j + Hy] = (h(i, j) - h(i, j - 1)) * Δy⁻¹ᶜᶠᶜ(i, j, 1, cpu_grid)
    end
    return ∂x, ∂y
end

# Copy a horizontal (Nx + 2Hx, Ny + 2Hy) host array into the parent of a 2D terrain array of the formulation
function copy_horizontal_parent!(dest, values, grid)
    host = Array(parent(dest))
    host[1:size(values, 1), 1:size(values, 2), 1] .= values
    copyto!(parent(dest), on_architecture(architecture(grid), host))
    return nothing
end

function materialize_formulation_with_halos!(f::Union{LinearDecay, SLEVEDecay}, grid, heights)
    validate_terrain_heights(grid, eltype(grid).(heights))
    ∂x, ∂y = terrain_slopes_with_halos(grid, heights)
    copy_horizontal_parent!(f.h, heights, grid)
    copy_horizontal_parent!(f.∂x_h, ∂x, grid)
    copy_horizontal_parent!(f.∂y_h, ∂y, grid)
    return nothing
end

function materialize_formulation_with_halos!(f::TwoLevelDecay, grid, heights)
    ∂x, ∂y = terrain_slopes_with_halos(grid, heights)
    zero_heights = zero(heights)
    copy_horizontal_parent!(f.h₁, heights, grid); copy_horizontal_parent!(f.∂x_h₁, ∂x, grid); copy_horizontal_parent!(f.∂y_h₁, ∂y, grid)
    copy_horizontal_parent!(f.h₂, zero_heights, grid); copy_horizontal_parent!(f.∂x_h₂, zero_heights, grid); copy_horizontal_parent!(f.∂y_h₂, zero_heights, grid)
    fill_two_level_basis!(f.basis, grid, f.z_top, f.large_scale_height, f.small_scale_height)
    return nothing
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Build a `TerrainMetrics` for a materialized `TerrainFollowingVerticalDiscretization`
grid. On such grids the terrain *slope* used by the dynamics comes from the grid
`∂z∂x` operator (formulation decay), so this object only carries the
`pressure_gradient_stencil`, `z_top`, and a representative terrain field.
"""
build_terrain_metrics(grid, stencil) = terrain_metrics_for_formulation(grid.z.formulation, stencil)

terrain_metrics_for_formulation(f::Union{LinearDecay, SLEVEDecay}, stencil) =
    TerrainMetrics(f.h, f.∂x_h, f.∂y_h, f.z_top, stencil)

terrain_metrics_for_formulation(f::TwoLevelDecay, stencil) =
    TerrainMetrics(f.h₁, f.∂x_h₁, f.∂y_h₁, f.z_top, stencil)
