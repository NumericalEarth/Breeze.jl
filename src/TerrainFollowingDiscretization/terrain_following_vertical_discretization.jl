#####
##### TerrainFollowingVerticalDiscretization — a grid-owned terrain-following
##### vertical coordinate.
#####
##### The coordinate map is
#####
#####   z(x, y, r) = r + Σₙ hₙ(x, y) · bₙ(r)
#####
##### with the formulation supplying the terrain components hₙ and the decay
##### profiles bₙ(r). Unlike `MutableVerticalDiscretization` (which *stores* the
##### scaling σ and has no horizontal slope), this type stores the *generator*
##### — the terrain components + decay law — and DERIVES the Jacobian
##### σ = ∂z/∂r and the slopes ∂z/∂x, ∂z/∂y in the operators, so σ and the
##### slope cannot drift out of consistency. `LinearDecay` (Gal-Chen) and
##### `TwoLevelDecay` (Schär et al. 2002) are two formulations of the one type.
#####

using Oceananigans.Grids: AbstractVerticalCoordinate, AbstractUnderlyingGrid, Closed, TwoSided
using Breeze.Thermodynamics: Thermodynamics

"""
The levels a kernel over the grid covers, for vertical indices that the boundary levels clamp (see [`clamp_level`](@ref Breeze.Utils.clamp_level)).
`ClampedLevels`, the default: any level, so such an index is clamped. `InteriorLevels`: only levels where every such index
is in range, so it is used as it is; [`interior_levels`](@ref) marks a grid so for one launch.
"""
struct ClampedLevels end
struct InteriorLevels end

struct TerrainFollowingVerticalDiscretization{C, D, E, F, FM, L, W} <: AbstractVerticalCoordinate
    "Face-centered reference coordinate r"
    cᵃᵃᶠ :: C
    "Cell-centered reference coordinate r"
    cᵃᵃᶜ :: D
    "Face-centered reference spacing Δr"
    Δᵃᵃᶠ :: E
    "Cell-centered reference spacing Δr"
    Δᵃᵃᶜ :: F
    "Reciprocal of the face-centered reference spacing, 1 / Δr"
    Δ⁻¹ᵃᵃᶠ :: E
    "Reciprocal of the cell-centered reference spacing, 1 / Δr"
    Δ⁻¹ᵃᵃᶜ :: F
    "Terrain-decay formulation (LinearDecay | TwoLevelDecay) — the generator of σ and the slopes"
    formulation :: FM
    "Whether kernels clamp vertical indices at the boundary levels (ClampedLevels | InteriorLevels)"
    levels :: L
    "Where the closed lateral walls are (see `wall_masks`): `(; x, y)`, each `nothing` without such a wall"
    walls :: W
end

TerrainFollowingVerticalDiscretization(cᵃᵃᶠ, cᵃᵃᶜ, Δᵃᵃᶠ, Δᵃᵃᶜ, Δ⁻¹ᵃᵃᶠ, Δ⁻¹ᵃᵃᶜ, formulation) =
    TerrainFollowingVerticalDiscretization(cᵃᵃᶠ, cᵃᵃᶜ, Δᵃᵃᶠ, Δᵃᵃᶜ, Δ⁻¹ᵃᵃᶠ, Δ⁻¹ᵃᵃᶜ, formulation, ClampedLevels(), (x = nothing, y = nothing))

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Skeleton constructor. `r_faces` is the reference (computational) r face
specification — a range, vector, or function — exactly as for a static z grid.
The terrain components inside `formulation` are filled later by
[`materialize_terrain!`](@ref) once the horizontal grid exists.
"""
TerrainFollowingVerticalDiscretization(r_faces; formulation = LinearDecay()) =
    TerrainFollowingVerticalDiscretization(r_faces, nothing, nothing, nothing, nothing, nothing, formulation)

const TFVD = TerrainFollowingVerticalDiscretization
const RegularTerrainFollowingVerticalDiscretization = TerrainFollowingVerticalDiscretization{<:Any, <:Any, <:Any, <:Number}

Oceananigans.Grids.coordinate_summary(::Oceananigans.Grids.Bounded,
                                      z::RegularTerrainFollowingVerticalDiscretization,
                                      name) =
    string("regularly spaced with terrain-following Δr=",
           Oceananigans.Utils.prettysummary(z.Δᵃᵃᶜ))

Oceananigans.Grids.coordinate_summary(::Oceananigans.Grids.Bounded, z::TFVD, name) =
    string("variably spaced with terrain-following min(Δr)=",
           Oceananigans.Utils.prettysummary(minimum(parent(z.Δᵃᵃᶜ))),
           ", max(Δr)=",
           Oceananigans.Utils.prettysummary(maximum(parent(z.Δᵃᵃᶜ))))

# Validate the reference (r) face specification, keeping the formulation; the
# reference coordinate arrays are built later by `generate_coordinate`.
function Oceananigans.Grids.validate_dimension_specification(T, ξ::TFVD, dir, N, FT)
    cᶠ = Oceananigans.Grids.validate_dimension_specification(T, ξ.cᵃᵃᶠ, dir, N, FT)
    return TerrainFollowingVerticalDiscretization(cᶠ, ξ.cᵃᵃᶜ, ξ.Δᵃᵃᶠ, ξ.Δᵃᵃᶜ, ξ.Δ⁻¹ᵃᵃᶠ, ξ.Δ⁻¹ᵃᵃᶜ, ξ.formulation, ξ.levels, ξ.walls)
end

Adapt.adapt_structure(to, z::TFVD) =
    TerrainFollowingVerticalDiscretization(Adapt.adapt(to, z.cᵃᵃᶠ),
                                           Adapt.adapt(to, z.cᵃᵃᶜ),
                                           Adapt.adapt(to, z.Δᵃᵃᶠ),
                                           Adapt.adapt(to, z.Δᵃᵃᶜ),
                                           Adapt.adapt(to, z.Δ⁻¹ᵃᵃᶠ),
                                           Adapt.adapt(to, z.Δ⁻¹ᵃᵃᶜ),
                                           Adapt.adapt(to, z.formulation),
                                           z.levels,
                                           Adapt.adapt(to, z.walls))

Oceananigans.Architectures.on_architecture(arch, z::TFVD) =
    TerrainFollowingVerticalDiscretization(Oceananigans.Architectures.on_architecture(arch, z.cᵃᵃᶠ),
                                           Oceananigans.Architectures.on_architecture(arch, z.cᵃᵃᶜ),
                                           Oceananigans.Architectures.on_architecture(arch, z.Δᵃᵃᶠ),
                                           Oceananigans.Architectures.on_architecture(arch, z.Δᵃᵃᶜ),
                                           Oceananigans.Architectures.on_architecture(arch, z.Δ⁻¹ᵃᵃᶠ),
                                           Oceananigans.Architectures.on_architecture(arch, z.Δ⁻¹ᵃᵃᶜ),
                                           Oceananigans.Architectures.on_architecture(arch, z.formulation),
                                           z.levels,
                                           map(w -> Oceananigans.Architectures.on_architecture(arch, w), z.walls))

# Build the reference (r) coordinate arrays exactly like a static z grid; the
# formulation's terrain components start as `nothing` (skeleton) and are filled
# by `materialize_terrain!` once the grid's horizontal nodes exist.
function Oceananigans.Grids.generate_coordinate(FT, topo, size, halo, coordinate::TFVD, coordinate_name, dim::Int, arch)
    dim == 3 || throw(ArgumentError("TerrainFollowingVerticalDiscretization is only supported in the z (third) dimension"))
    coordinate_name == :z || throw(ArgumentError("TerrainFollowingVerticalDiscretization is only supported for the z-coordinate"))

    Nz = size[3]; Hz = halo[3]
    r_faces = coordinate.cᵃᵃᶠ
    Lz, rᵃᵃᶠ, rᵃᵃᶜ, Δrᵃᵃᶠ, Δrᵃᵃᶜ = Oceananigans.Grids.generate_coordinate(FT, topo[3](), Nz, Hz, r_faces, :r, arch)

    # Allocate the formulation's terrain-component arrays (zero-filled; the
    # bottom of the domain is taken as z = 0, so z_top = Lz). Filled later by
    # `materialize_terrain!`.
    formulation = allocate_formulation(coordinate.formulation, FT, arch, size, halo, topo, Lz, rᵃᵃᶜ, rᵃᵃᶠ)
    # Oceananigans reads the one-dimensional reciprocal reference spacings
    # `Δr⁻¹ᵃᵃᶜ`, `Δr⁻¹ᵃᵃᶠ` from `grid.z.Δ⁻¹ᵃᵃᶜ`, `grid.z.Δ⁻¹ᵃᵃᶠ`; compute them as
    # Oceananigans does for its own vertical discretizations.
    Δr⁻¹ᵃᵃᶠ, Δr⁻¹ᵃᵃᶜ = map((Δrᵃᵃᶠ, Δrᵃᵃᶜ)) do Δ
        Δ_cpu = Oceananigans.Architectures.on_architecture(Oceananigans.Architectures.CPU(), Δ)
        Oceananigans.Architectures.on_architecture(arch, Oceananigans.Grids.reciprocal_metric(Δ_cpu))
    end
    z = TerrainFollowingVerticalDiscretization(rᵃᵃᶠ, rᵃᵃᶜ, Δrᵃᵃᶠ, Δrᵃᵃᶜ, Δr⁻¹ᵃᵃᶠ, Δr⁻¹ᵃᵃᶜ, formulation, ClampedLevels(),
                                               wall_masks(FT, arch, topo, size, halo))
    return Lz, z
end

#####
##### Closed lateral walls, stored
#####
##### The terrain correction averages a vertical derivative onto the faces, and on a closed wall the cell beyond it takes the
##### value of the wall cell. Whether a face lies on a wall is read from an array instead of compared with the loop index: an
##### array compiler (Reactant) splits a comparison with the index into pieces of the domain, and joining them again on a
##### sharded grid takes all-gathers and all-reduces.
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return `(; x, y)`: for each horizontal direction with a `Closed` side, a 2D array over its faces that is 1 on the closed
left wall, -1 on the closed right wall and 0 elsewhere; `nothing` for a direction without one.
"""
wall_masks(FT, arch, topo, sz, halo) =
    (x = wall_mask(xface_data, 1, topo[1], FT, arch, topo, sz, halo),
     y = wall_mask(yface_data, 2, topo[2], FT, arch, topo, sz, halo))

wall_mask(allocate, dim, topology, args...) = nothing

function wall_mask(allocate, dim, ::Type{<:TwoSided{L, R}}, FT, arch, topo, sz, halo) where {L, R}
    L === Closed || R === Closed || return nothing
    host = allocate(FT, CPU(), topo, sz, halo)
    L === Closed && fill!(selectdim(parent(host), dim, halo[dim] + 1), 1)
    R === Closed && fill!(selectdim(parent(host), dim, halo[dim] + sz[dim] + 1), -1)
    mask = allocate(FT, arch, topo, sz, halo)
    copyto!(parent(mask), parent(host))
    return mask
end

#####
##### Metric operators — derived from the formulation
#####
##### σⁿ = ∂z/∂r (Jacobian) and znode = z(x,y,r) are computed from the
##### formulation's terrain components + decay profiles. Δz spacings follow as
##### Δr · σⁿ. Defining σⁿ over (i,j,k) is what makes the Jacobian k-dependent
##### for TwoLevelDecay without any 3-D σ storage.
#####

# A terrain-following coordinate lives in the vertical-coordinate slot (`CZ`, the
# 5th type parameter) of any `AbstractUnderlyingGrid`, so this single alias covers
# both `RectilinearGrid` and `LatitudeLongitudeGrid`. `z` must be `Bounded`. This
# mirrors Oceananigans' own `AbstractMutableGrid` alias for `MutableVerticalDiscretization`.
const TerrainFollowingGrid = AbstractUnderlyingGrid{<:Any, <:Any, <:Any, <:Oceananigans.Grids.Bounded, <:TFVD}

#####
##### Vertical indices clamped at the boundary levels
#####
##### Several operators read level `clamp(k, lo, hi)`: the lowest and highest cells take a neighbour's value instead of
##### reading a halo. A clamped index is not the loop index plus a constant, and an array compiler (Reactant) then reads
##### through an index array as large as the field instead of a slice. A compiled launch of a kernel declared with
##### `clamps_levels` is therefore split (`BreezeReactantExt`): each level near the boundaries is launched alone, where the
##### index is a constant and the clamp folds, and the levels between are launched over a grid marked with
##### `InteriorLevels`, on which `clamp_level` is the identity. Eager launches are not split and always clamp.
#####

const ClampedLevelsGrid = AbstractUnderlyingGrid{<:Any, <:Any, <:Any, <:Oceananigans.Grids.Bounded,
                                                 <:TFVD{<:Any, <:Any, <:Any, <:Any, <:Any, ClampedLevels}}
const InteriorLevelsGrid = AbstractUnderlyingGrid{<:Any, <:Any, <:Any, <:Oceananigans.Grids.Bounded,
                                                  <:TFVD{<:Any, <:Any, <:Any, <:Any, <:Any, InteriorLevels}}

# Holds where `lo ≤ k ≤ hi`, which `interior_levels` promises of every call
@inline BreezeUtils.clamp_level(k, lo, hi, ::InteriorLevelsGrid) = k

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return `grid` marked with `InteriorLevels`, sharing all its arrays, for a launch over levels that are at least
`interior_level_margin` levels away from the first and last interior level.
"""
function interior_levels(grid::TerrainFollowingGrid)
    z = grid.z
    marked = TerrainFollowingVerticalDiscretization(z.cᵃᵃᶠ, z.cᵃᵃᶜ, z.Δᵃᵃᶠ, z.Δᵃᵃᶜ, z.Δ⁻¹ᵃᵃᶠ, z.Δ⁻¹ᵃᵃᶜ, z.formulation, InteriorLevels(), z.walls)
    return with_vertical_coordinate(grid, marked)
end

"Levels 1 + margin … Nz - margin may be launched over a grid marked by `interior_levels`: no clamped index is more than one level from its kernel's level, and none is clamped to a level beyond 2 … Nz - 1."
const interior_level_margin = 2

# `grid` with the vertical coordinate `z` and every other field as it is, whatever the grid type and its constructors
@generated function with_vertical_coordinate(grid::G, z::Z) where {G, Z}
    old = fieldtype(G, :z)
    parameters = map(p -> p === old ? Z : p, G.parameters)
    fields = map(name -> name === :z ? :z : :(getfield(grid, $(QuoteNode(name)))), fieldnames(G))
    return Expr(:new, G.name.wrapper{parameters...}, fields...)
end

# Preserve the materialised terrain components when Oceananigans reconstructs
# the grid (e.g. `on_architecture(CPU(), gpu_grid)` inside `set_to_function!`).
# The default `cpu_face_constructor_z` returns only r-face coordinates, which
# would make the downstream `generate_coordinate` allocate a fresh skeleton
# formulation with zero h / ∂x_h / ∂y_h — and the `node()` override would then
# return r instead of physical altitude. By wrapping the full TFVD here, the
# formulation arrays survive the rebuild.
@inline Oceananigans.Grids.cpu_face_constructor_z(grid::TerrainFollowingGrid) =
    TerrainFollowingVerticalDiscretization(Oceananigans.Grids.cpu_face_constructor_r(grid);
                                            formulation = terrain_constructor(architecture(grid), grid))

@inline Oceananigans.Operators.σⁿ(i, j, k, grid::TerrainFollowingGrid, ℓx, ℓy, ℓz) =
    terrain_following_σ(i, j, k, grid, grid.z.formulation, ℓx, ℓy, ℓz)

# The terrain is static, so the previous-step scaling equals the current one.
# (The generic fallback returns `one(grid)` ≡ a flat grid, which makes any
# consumer of σ⁻ see spurious grid motion and blow up.)
@inline Oceananigans.Operators.σ⁻(i, j, k, grid::TerrainFollowingGrid, ℓx, ℓy, ℓz) = Oceananigans.Operators.σⁿ(i, j, k, grid, ℓx, ℓy, ℓz)

@inline Oceananigans.Grids.znode(i, j, k, grid::TerrainFollowingGrid, ℓx, ℓy, ℓz) =
    rnode(i, j, k, grid, ℓx, ℓy, ℓz) +
    terrain_following_Δz_surface(i, j, k, grid, grid.z.formulation, ℓx, ℓy, ℓz)

@inline function Thermodynamics.vertical_distance_to_face(i, j, k, kᶠ, grid::TerrainFollowingGrid)
    zᶜ = znode(i, j, k, grid, Center(), Center(), Center())
    zᶠ = znode(i, j, kᶠ, grid, Center(), Center(), Face())
    return abs(zᶜ - zᶠ)
end

# `set!(field, f)` evaluates the initialiser at `node(i, j, k, grid, ℓx, ℓy, ℓz)`,
# which nullifies Flat dimensions and then delegates to `Oceananigans.Grids._node`
# to drop `Nothing`-located dimensions. Stock `_node` returns `rnode` (the reference
# coordinate r) as the vertical entry — on a terrain-following grid that is *not*
# the physical altitude. We extend `_node` (not `node`) on grids whose vertical
# discretisation is a TFVD so the vertical entry is `znode` (z = r + h(x,y)·b(r),
# the actual cell-centre altitude), making `set!(field, (x, y, z) -> f(z))`
# evaluate `f` at the true altitude. Extending `_node` reuses Oceananigans' Flat
# handling unchanged — we only mirror its `Nothing`-dropping layer.
#
# These are a copy of Oceananigans' eight `_node` methods with `rnode` → `znode`.
# The four that carry no vertical entry (ℓz === nothing) are identical to stock and
# exist only to resolve dispatch ambiguity between our grid-typed methods and
# Oceananigans' `Nothing`-location-typed ones.
#
# TODO (upstream Oceananigans): if stock `_node` used `znode` instead of `rnode`
# (a no-op for every existing grid, since `znode` defaults to `rnode` in
# vertical_discretization.jl), our `znode` override above would flow through `set!`
# automatically and this entire block could be deleted.
@inline Oceananigans.Grids._node(i, j, k, grid::TerrainFollowingGrid, ℓx, ℓy, ℓz) =
    (ξnode(i, j, k, grid, ℓx, ℓy, ℓz),
     ηnode(i, j, k, grid, ℓx, ℓy, ℓz),
     Oceananigans.Grids.znode(i, j, k, grid, ℓx, ℓy, ℓz))

@inline Oceananigans.Grids._node(i, j, k, grid::TerrainFollowingGrid, ℓx::Nothing, ℓy, ℓz) =
    (ηnode(i, j, k, grid, ℓx, ℓy, ℓz), Oceananigans.Grids.znode(i, j, k, grid, ℓx, ℓy, ℓz))

@inline Oceananigans.Grids._node(i, j, k, grid::TerrainFollowingGrid, ℓx, ℓy::Nothing, ℓz) =
    (ξnode(i, j, k, grid, ℓx, ℓy, ℓz), Oceananigans.Grids.znode(i, j, k, grid, ℓx, ℓy, ℓz))

@inline Oceananigans.Grids._node(i, j, k, grid::TerrainFollowingGrid, ℓx::Nothing, ℓy::Nothing, ℓz) =
    tuple(Oceananigans.Grids.znode(i, j, k, grid, ℓx, ℓy, ℓz))

# ℓz === nothing: no vertical entry, identical to stock `_node` (disambiguators only).
@inline Oceananigans.Grids._node(i, j, k, grid::TerrainFollowingGrid, ℓx, ℓy, ℓz::Nothing) =
    (ξnode(i, j, k, grid, ℓx, ℓy, ℓz), ηnode(i, j, k, grid, ℓx, ℓy, ℓz))

@inline Oceananigans.Grids._node(i, j, k, grid::TerrainFollowingGrid, ℓx, ℓy::Nothing, ℓz::Nothing) =
    tuple(ξnode(i, j, k, grid, ℓx, ℓy, ℓz))

@inline Oceananigans.Grids._node(i, j, k, grid::TerrainFollowingGrid, ℓx::Nothing, ℓy, ℓz::Nothing) =
    tuple(ηnode(i, j, k, grid, ℓx, ℓy, ℓz))

@inline Oceananigans.Grids._node(i, j, k, grid::TerrainFollowingGrid, ℓx::Nothing, ℓy::Nothing, ℓz::Nothing) =
    tuple()

# Vertical spacing = reference spacing × Jacobian, mirroring the mutable-grid
# operators but dispatching on the terrain-following grid type. The reciprocal
# spacing must be overridden too: Oceananigans otherwise reads the
# reciprocal *reference* spacing, which ignores the Jacobian.
for LX in (:ᶠ, :ᶜ), LY in (:ᶠ, :ᶜ), LZ in (:ᶠ, :ᶜ)
    zspacing = Symbol(:Δz, LX, LY, LZ)
    rspacing = Symbol(:Δr, LX, LY, LZ)
    rcp_zspacing = Symbol(:Δz⁻¹, LX, LY, LZ)
    ℓx = LX == :ᶜ ? :Center : :Face
    ℓy = LY == :ᶜ ? :Center : :Face
    ℓz = LZ == :ᶜ ? :Center : :Face
    @eval begin
        @inline Oceananigans.Operators.$zspacing(i, j, k, grid::TerrainFollowingGrid) =
            Oceananigans.Operators.$rspacing(i, j, k, grid) * Oceananigans.Operators.σⁿ(i, j, k, grid, $ℓx(), $ℓy(), $ℓz())

        @inline Oceananigans.Operators.$rcp_zspacing(i, j, k, grid::TerrainFollowingGrid) =
            1 / Oceananigans.Operators.$zspacing(i, j, k, grid)
    end
end

# Horizontal slope of the coordinate surfaces, (∂z/∂x)_r and (∂z/∂y)_r, at the
# requested vertical location. Used by the terrain pressure-gradient force.
@inline ∂z∂x(i, j, k, grid::TerrainFollowingGrid, ℓz) = terrain_following_∂z∂x(i, j, k, grid, grid.z.formulation, ℓz)
@inline ∂z∂y(i, j, k, grid::TerrainFollowingGrid, ℓz) = terrain_following_∂z∂y(i, j, k, grid, grid.z.formulation, ℓz)
