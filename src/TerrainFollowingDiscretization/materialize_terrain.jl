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

using Oceananigans.DistributedComputations: Distributed, construct_global_array
using Oceananigans.Grids: new_data
using Oceananigans.Utils: StaticStridesOffsetArray, KernelParameters, @apply_regionally
using Oceananigans.Operators: δxᶠᶜᶜ, δyᶜᶠᶜ, Δx⁻¹ᶠᶜᶜ, Δy⁻¹ᶜᶠᶜ

@inline centered_data(FT, arch, topo, sz, halo) = new_data(FT, arch, (Center, Center, Nothing), topo, sz, halo)
@inline xface_data(FT, arch, topo, sz, halo) = new_data(FT, arch, (Face,   Center, Nothing), topo, sz, halo)
@inline yface_data(FT, arch, topo, sz, halo) = new_data(FT, arch, (Center, Face,   Nothing), topo, sz, halo)

# Reconstructing a distributed field rebuilds its grid from the local coordinate
# constructors. Defer the collective until we know that the requested size is
# global. A local architecture change must never require the other ranks.
struct DistributedTerrain{A, F}
    architecture :: A
    local_size :: NTuple{3, Int}
    formulation :: F
end

terrain_constructor(arch, grid) = on_architecture(CPU(), grid.z.formulation)
terrain_constructor(arch::Distributed, grid) = DistributedTerrain(arch, size(grid), on_architecture(CPU(), grid.z.formulation))

# Keep global exterior halos and any bounded end face. At an internal seam
# discard both halo strips, taking each shared face from the rank that owns it.
function assemble_terrain_array(a, arch, n)
    function owned(d)
        first = arch.local_index[d] == 1 ? firstindex(a, d) : 1
        last = arch.local_index[d] == arch.ranks[d] ? lastindex(a, d) : n[d]
        return first:last
    end
    piece = a[owned(1), owned(2), :]
    data = construct_global_array(piece, arch, size(piece))
    return StaticStridesOffsetArray(data, firstindex(a, 1)-1, firstindex(a, 2)-1, 0)
end

assemble_terrain(f::LinearDecay, gather) = LinearDecay(f.z_top, gather(f.h), gather(f.∂x_h), gather(f.∂y_h))
assemble_terrain(f::SLEVEDecay, gather) = SLEVEDecay(f.z_top, f.transition_fraction, f.decay_scale,
                                                   gather(f.h), gather(f.∂x_h), gather(f.∂y_h), f.basis)
assemble_terrain(f::TwoLevelDecay, gather) = TwoLevelDecay(f.z_top, f.large_scale_height, f.small_scale_height,
                                                        gather(f.h₁), gather(f.h₂), gather(f.∂x_h₁), gather(f.∂x_h₂),
                                                        gather(f.∂y_h₁), gather(f.∂y_h₂), f.basis)

function allocate_formulation(t::DistributedTerrain, FT, arch, sz, halo, topo, z_top, rᶜ, rᶠ)
    f = t.formulation
    if sz != t.local_size
        gather(a) = assemble_terrain_array(a, t.architecture, t.local_size)
        f = assemble_terrain(f, gather)
    end
    return allocate_formulation(f, FT, arch, sz, halo, topo, z_top, rᶜ, rᶠ)
end

# Rebuilding for a different architecture can reuse the terrain. A different
# halo width would leave the kernels indexing the old, shorter arrays.
function check_terrain_layout(h, sz, halo)
    for d in 1:2
        axes(h, d) == (1-halo[d]:sz[d]+halo[d]) ||
            throw(ArgumentError("Construct the grid with halo=$halo before materializing terrain."))
    end
    return nothing
end

function terrain_arrays(f, FT, arch, sz, halo, topo)
    if f.h !== nothing
        check_terrain_layout(f.h, sz, halo)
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
    ηₕ, s = FT(f.transition_fraction), FT(f.decay_scale)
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
    zc() = zcenter_data(FT, arch, topo, sz, halo)
    zf() = zface_data(FT, arch, topo, sz, halo)
    return TwoLevelBasis(zc(), zf(), zc(), zf(), zc(), zf(), zc(), zf())
end

function allocate_formulation(f::TwoLevelDecay, FT, arch, sz, halo, topo, z_top, rᶜ, rᶠ)
    s₁, s₂ = FT(f.large_scale_height), FT(f.small_scale_height)
    if f.h₁ !== nothing
        check_terrain_layout(f.h₁, sz, halo)
        axes(f.basis.b₁ᶜ, 3) == axes(rᶜ, 1) ||
            throw(ArgumentError("Construct the grid with halo=$halo before materializing TwoLevelDecay."))
        return on_architecture(arch, TwoLevelDecay(FT(z_top), s₁, s₂,
                                                 f.h₁, f.h₂, f.∂x_h₁, f.∂x_h₂, f.∂y_h₁, f.∂y_h₂, f.basis))
    end
    h() = centered_data(FT, arch, topo, sz, halo)
    ∂x_h() = xface_data(FT, arch, topo, sz, halo)
    ∂y_h() = yface_data(FT, arch, topo, sz, halo)
    basis = allocate_two_level_basis(FT, arch, sz, halo, topo)
    return TwoLevelDecay(FT(z_top), s₁, s₂, h(), h(), ∂x_h(), ∂x_h(), ∂y_h(), ∂y_h(), basis)
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Fill the terrain components of a `TerrainFollowingVerticalDiscretization` grid
in place from `topography(x, y)`. Must be called after the grid is built (the
horizontal nodes are needed to evaluate the topography). For `TwoLevelDecay`,
the terrain is split into large- and small-scale parts by horizontal smoothing
on a single grid. On a `YinYangGrid` the supplied heights form the large-scale
part alone and the two panels exchange heights before computing slopes.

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
@kernel function _compute_terrain_slope!(slope, grid, h, δ, Δ⁻¹)
    i, j = @index(Global, NTuple)
    @inbounds slope[i, j, 1] = δ(i, j, 1, grid, h) * Δ⁻¹(i, j, 1, grid)
end

# Compute the surface slopes on the interior, then fill_halo_regions! to wrap
# the (periodic) halos correctly, then copy into the raw slope arrays. The
# grid slope operator ∂z∂x interpolates to i+1 at i=Nx, so the slope halos
# must be valid — an unfilled (zero) halo seeds a boundary instability.
function fill_terrain_slopes!(∂x_raw, ∂y_raw, h_field, grid)
    arch = architecture(grid)
    ∂x = Field((Face(), Center(), nothing), grid)
    ∂y = Field((Center(), Face(), nothing), grid)
    launch!(arch, grid, :xy, _compute_terrain_slope!, ∂x, grid, h_field, δxᶠᶜᶜ, Δx⁻¹ᶠᶜᶜ)
    launch!(arch, grid, :xy, _compute_terrain_slope!, ∂y, grid, h_field, δyᶜᶠᶜ, Δy⁻¹ᶜᶠᶜ)
    fill_halo_regions!(∂x)
    fill_halo_regions!(∂y)
    parent(∂x_raw) .= parent(∂x)
    parent(∂y_raw) .= parent(∂y)
    return nothing
end

# At the ground b′ is most negative, so 1 + h b′(0) > 0 bounds every physical level.
terrain_height_limit(f::LinearDecay) = f.z_top
# With halo heights the entire terrain goes into the large-scale component.
terrain_height_limit(f::TwoLevelDecay) = f.large_scale_height * tanh(f.z_top / f.large_scale_height)
terrain_height_limit(f::SLEVEDecay) = f.transition_fraction * f.z_top * (f.decay_scale * tanh(inv(f.decay_scale)))

function validate_terrain_heights(grid, heights)
    f = grid.z.formulation
    limit = terrain_height_limit(f)
    lowest, highest = extrema(heights)
    isfinite(lowest) && highest < limit ||
        throw(ArgumentError("terrain heights must be finite and below $limit m to keep layers ordered, got $lowest to $highest m"))

    if f isa TwoLevelDecay
        # On a panel only the large scale is active. The largest hyperbolic
        # arguments occur at the lowest reference face, including the halos.
        s = f.large_scale_height
        r = minimum(parent(grid.z.cᵃᵃᶠ))
        isfinite(b_two_level(r, f.z_top, s)) && isfinite(b′_two_level(r, f.z_top, s)) ||
            throw(ArgumentError("TwoLevelDecay overflows at large_scale_height=$s m. Increase this length or the grid precision."))
    elseif f isa SLEVEDecay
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

function fill_large_scale_basis!(basis, grid, z_top, s)
    rᶜ, rᶠ = grid.z.cᵃᵃᶜ, grid.z.cᵃᵃᶠ
    set_basis_component!(basis.b₁ᶜ, rᶜ, b_two_level, z_top, s)
    set_basis_component!(basis.b₁ᶠ, rᶠ, b_two_level, z_top, s)
    set_basis_component!(basis.∂b₁ᶜ, rᶜ, b′_two_level, z_top, s)
    set_basis_component!(basis.∂b₁ᶠ, rᶠ, b′_two_level, z_top, s)
    return nothing
end

function fill_two_level_basis!(basis, grid, z_top, s₁, s₂)
    fill_large_scale_basis!(basis, grid, z_top, s₁)
    rᶜ, rᶠ = grid.z.cᵃᵃᶜ, grid.z.cᵃᵃᶠ
    set_basis_component!(basis.b₂ᶜ, rᶜ, b_two_level, z_top, s₂)
    set_basis_component!(basis.b₂ᶠ, rᶠ, b_two_level, z_top, s₂)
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
        if topology(grid, 1) === Flat
            parent(tmp) .= parent(out)
        else
            fill_halo_regions!(out)
            launch!(arch, grid, (size(grid, 1), size(grid, 2)), _smooth_x_121!, tmp, out, grid)
        end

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

Initialize a single panel from a matrix of heights including its halos
or a function `topography(λ, φ)` evaluated at those same nodes. For a
whole Yin-Yang grid use [`materialize_terrain!`](@ref) to exchange heights.
With `TwoLevelDecay` all the terrain goes into the large-scale component.
"""
function materialize_terrain_with_halos!(grid, topography)
    Nx, Ny = size(grid)[1:2]
    Hx, Hy = halo_size(grid)[1:2]
    heights = topography
    if topography isa Function
        # The coordinate arrays can have wider halos than the fields.
        cpu_grid = on_architecture(CPU(), grid)
        heights = [topography(λnode(i, j, 1, cpu_grid, Center(), Center(), Center()),
                              φnode(i, j, 1, cpu_grid, Center(), Center(), Center())) for i in 1-Hx:Nx+Hx, j in 1-Hy:Ny+Hy]
    end

    dims = (Nx + 2Hx, Ny + 2Hy)
    size(heights) in (dims, (dims..., 1)) ||
        throw(ArgumentError("heights must have the horizontal parent size $dims, got $(size(heights))"))
    h = Field{Center, Center, Nothing}(grid)
    parent(h) .= on_architecture(architecture(grid), heights)
    validate_terrain_heights(grid, parent(h))
    install_panel_terrain!(grid, h)
    return grid
end

# Both sides of a seam need slopes in their own coordinate system. A face
# needs the two adjacent heights, so omit just the first face in its direction.
function install_panel_terrain!(grid, heights)
    f = grid.z.formulation
    if f isa TwoLevelDecay
        h, ∂x_h, ∂y_h = f.h₁, f.∂x_h₁, f.∂y_h₁
        fill!(f.h₂, 0)
        fill!(f.∂x_h₂, 0)
        fill!(f.∂y_h₂, 0)
        # No short-scale terrain on a panel. Its unused basis can overflow
        # in Float32, and multiplying a NaN by zero would still corrupt z.
        fill_large_scale_basis!(f.basis, grid, f.z_top, f.large_scale_height)
        for b in (f.basis.b₂ᶜ, f.basis.b₂ᶠ, f.basis.∂b₂ᶜ, f.basis.∂b₂ᶠ)
            fill!(b, 0)
        end
    else
        h, ∂x_h, ∂y_h = f.h, f.∂x_h, f.∂y_h
    end

    copyto!(parent(h), parent(heights))
    Nx, Ny = size(grid)[1:2]
    Hx, Hy = halo_size(grid)[1:2]
    xfaces = KernelParameters(2-Hx:Nx+Hx, 1-Hy:Ny+Hy)
    yfaces = KernelParameters(1-Hx:Nx+Hx, 2-Hy:Ny+Hy)
    arch = architecture(grid)
    launch!(arch, grid, xfaces, _compute_terrain_slope!, ∂x_h, grid, h, δxᶠᶜᶜ, Δx⁻¹ᶠᶜᶜ)
    launch!(arch, grid, yfaces, _compute_terrain_slope!, ∂y_h, grid, h, δyᶜᶠᶜ, Δy⁻¹ᶜᶠᶜ)
    return nothing
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Build a `TerrainMetrics` for a materialized `TerrainFollowingVerticalDiscretization`
grid. On such grids the terrain *slope* used by the dynamics comes from the grid
`∂z∂x` operator (formulation decay), so this object only carries the
`terrain_discretization`, `z_top`, and a representative terrain field.
"""
build_terrain_metrics(grid, stencil) = terrain_metrics_for_formulation(grid.z.formulation, stencil)

terrain_metrics_for_formulation(f::Union{LinearDecay, SLEVEDecay}, stencil) =
    TerrainMetrics(f.h, f.∂x_h, f.∂y_h, f.z_top, stencil)

terrain_metrics_for_formulation(f::TwoLevelDecay, stencil) =
    TerrainMetrics(f.h₁, f.∂x_h₁, f.∂y_h₁, f.z_top, stencil)
