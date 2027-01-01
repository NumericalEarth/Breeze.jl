# [Terrain-following coordinates](@id Terrain-following-section)

Terrain-following coordinates map the irregular physical domain above topography
onto a regular computational domain. The horizontal grid stays uniform — a design
decision that simplifies the coordinate Jacobian (with ∂ξ/∂x = ∂η/∂y = const) to the
vertical stretching factor σ = ∂z/∂r. Only the
vertical coordinate is deformed so that the lowest face follows ``h(x, y)``. This
avoids immersed boundaries and cut cells at the surface and makes the kinematic
boundary condition trivial to express.

The price is that derivatives in the computational frame are no longer Cartesian
derivatives, and the discrete equations have to carry metric correction terms.
Most of this page is about getting those corrections right, and about how the
reference state and the contravariant velocity keep a stratified atmosphere over
terrain well-balanced.

The user-facing implementation is [`TerrainFollowingVerticalDiscretization`](@ref)
(TFVD). TFVD stores the reference vertical coordinate and a formulation
(`LinearDecay`, `TwoLevelDecay`, or `SLEVEDecay`) that evaluates the physical height, vertical
Jacobian, and terrain slopes used by the dynamics.

## Continuous formulation

### The coordinate mapping

Let ``r \in [0, z_\text{top}]`` be the computational vertical coordinate and
``z(x, y, r)`` the physical height. We need a smooth invertible mapping
that satisfies

```math
z(x, y, 0) = h(x, y) , \qquad z(x, y, z_\text{top}) = z_\text{top} ,
```

so coordinate surfaces conform to the terrain at the ground and to a flat lid
at the top. All formulations in Breeze take the additive form

```math
\boxed{\, z(x, y, r) = r + h(x, y) \, b(r) \,}
```

with a *basis function* ``b(r)`` satisfying ``b(0) = 1`` and
``b(z_\text{top}) = 0``. Different choices of ``b`` give different formulations
(see [Coordinate formulations](#coordinate-formulations) below).

### Vertical Jacobian and spacings

The vertical Jacobian of the coordinate map is

```math
\sigma(x, y, r) \;:=\; \frac{\partial z}{\partial r}
                = 1 + h(x, y) \, b'(r) .
```

Physical vertical spacings inherit this Jacobian:

```math
\Delta z = \sigma \, \Delta r .
```

For a stable, monotone coordinate we need ``\sigma > 0`` everywhere, which
constrains how steep ``h`` can be relative to the vertical decay scale of ``b``.
A negative ``\sigma`` means coordinate surfaces fold back on themselves —
the dynamics will blow up.

### Generalised horizontal derivatives

A horizontal derivative at constant physical altitude differs from one at
constant ``r``. Apply the chain rule on ``\phi(x, y, z(x, y, r))``:

```math
\left.\frac{\partial \phi}{\partial x}\right|_z
\;=\;
\left.\frac{\partial \phi}{\partial x}\right|_r
\;-\;
\left(\frac{\partial z}{\partial x}\right)_r \frac{\partial \phi}{\partial z} .
```

The terrain slope ``(\partial z / \partial x)_r`` is

```math
\left(\frac{\partial z}{\partial x}\right)_r
= \frac{\partial h}{\partial x} \, b(r) ,
```

which is the surface slope of ``h`` times the basis function. The slope inherits
the vertical decay of ``b`` — at the lid, ``b(z_\text{top}) = 0``, the coordinate
surface is flat and the chain-rule correction vanishes.

Oceananigans' finite-difference operators on a `RectilinearGrid` naturally
compute ``\partial / \partial x|_r``, so to get the physical horizontal
derivative we have to *subtract* the slope term. This subtraction is the source
of most discretisation pain in terrain-following dynamics.

### Contravariant vertical velocity

The velocity normal to a coordinate surface ``r = \text{const}`` is

```math
\boxed{\,
\tilde{w} \;:=\; w
\;-\; \left(\frac{\partial z}{\partial x}\right)_r u
\;-\; \left(\frac{\partial z}{\partial y}\right)_r v
\,}
```

— the **contravariant vertical velocity**. ``\tilde{w}`` is what governs
transport *through* ``r``-surfaces (advection, mass conservation, scalar
transport), while ``w`` is the Cartesian-frame vertical velocity (used for
buoyancy and physical interpretation).

The kinematic boundary condition at the ground

```math
w \big|_{z = h} = u \, \frac{\partial h}{\partial x} + v \, \frac{\partial h}{\partial y}
```

becomes, in contravariant form,

```math
\boxed{\, \tilde{w} \big|_{r = 0} = 0 \,} .
```

This is the killer feature of terrain-following coordinates: the no-flow-through
condition is just ``\tilde{w} = 0`` at the bottom face. Breeze enforces it
through a boundary condition on ``\rho w`` (see [Boundary conditions](#boundary-conditions)).

### Conservation form on the computational grid

Mass is conserved per *computational* cell, and a computational cell holds the
physical volume ``\sigma \, \Delta r \, \Delta x \, \Delta y``. The continuity
equation in the computational frame therefore carries the Jacobian ``\sigma =
\partial z / \partial r`` as a density weight:

```math
\partial_t (\sigma \rho)
+ \partial_x|_r(\sigma \rho u)
+ \partial_y|_r(\sigma \rho v)
+ \partial_r(\rho \tilde{w})
\;=\; 0 ,
```

or, since the terrain (hence ``\sigma``) is static, equivalently

```math
\partial_t \rho
\;=\; -\frac{1}{\sigma}\Big[
  \partial_x|_r(\sigma \rho u)
+ \partial_y|_r(\sigma \rho v)
+ \partial_r(\rho \tilde{w}) \Big] .
```

Note *where* ``\sigma`` appears. The **horizontal** fluxes carry it — the side
face of a computational cell has area ``\Delta y \, \Delta z = \Delta y \,
\sigma \Delta r`` — but the **vertical** contravariant flux ``\rho \tilde{w}``
does *not*, because the top/bottom face area is the ``\sigma``-independent
horizontal area ``\Delta x \, \Delta y``. Physically, ``\rho \tilde{w} = \sigma
\rho \dot r`` is the mass flux through an ``r``-surface: a parcel's vertical
coordinate velocity is ``\dot r = \tilde{w} / \sigma``, so the ``\sigma`` in
``\sigma \rho \dot r`` cancels and the vertical flux reduces to ``\rho
\tilde{w}``.

This is exactly the metric scaling that Oceananigans' finite-volume divergence
``\mathrm{div}_{ccc} = V^{-1}[\delta_x(A_x \, \rho u) + \delta_y(A_y \, \rho v)
+ \delta_z(A_z \, \rho \tilde{w})]`` already supplies: the side areas
``A_x, A_y`` and the volume ``V`` all carry ``\Delta z = \sigma \Delta r``,
while the horizontal area ``A_z`` does not. So the discrete density tendency
``G_\rho = -\mathrm{div}_{ccc}(\rho u, \rho v, \rho \tilde{w})`` reproduces the
advective form above with no explicit ``\sigma`` bookkeeping in the dynamics
code.

Scalar transport for any density-weighted quantity ``\rho c`` takes the same
``\sigma``-weighted form (with ``S_c`` the physical-space source per unit
volume),

```math
\partial_t (\sigma \rho c)
+ \partial_x|_r(\sigma \rho c \, u)
+ \partial_y|_r(\sigma \rho c \, v)
+ \partial_r(\rho c \, \tilde{w})
\;=\; \sigma \, S_c .
```

Vertical advection inside the dycore therefore uses ``\tilde{w}``, not ``w``.

## Coordinate formulations

The choice of basis function ``b(r)`` controls how rapidly the influence of
terrain decays with altitude.

### LinearDecay (Gal-Chen & Somerville, 1975)

The simplest choice is

```math
b(r) = 1 - \frac{r}{z_\text{top}} , \qquad
b'(r) = -\frac{1}{z_\text{top}} ,
```

so

```math
z = r + h \left(1 - \frac{r}{z_\text{top}}\right) ,
\qquad
\sigma = 1 - \frac{h}{z_\text{top}} ,
```

and the slope decays linearly to zero at the lid:

```math
\left(\frac{\partial z}{\partial x}\right)_r = \frac{\partial h}{\partial x}
\left(1 - \frac{r}{z_\text{top}}\right) .
```

LinearDecay is exact, simple, and bombproof. Its drawback is that small-scale
topographic features stay imprinted on coordinate surfaces all the way to the
model top — at high altitude, fast atmospheric flow over even mild terrain has
to traverse rapidly varying coordinate surfaces, generating spurious numerical
mixing.

### TwoLevelDecay (Schär et al., 2002)

The [`TwoLevelDecay`](@ref) coordinate — the "Smooth LEvel VErtical" (SLEVE)
coordinate of Schär et al. (2002) — splits the topography into a large-scale
part ``h_1`` and a small-scale residual ``h_2 = h - h_1``, and uses *different*
decay basis functions for each:

```math
z(x, y, r)
= r
+ h_1(x, y) \, b_1(r)
+ h_2(x, y) \, b_2(r) .
```

The bases are hyperbolic:

```math
b_n(r) = \frac{\sinh\!\big((z_\text{top} - r)/s_n\big)}{\sinh(z_\text{top}/s_n)} ,
\qquad
b_n'(r) = -\frac{\cosh\!\big((z_\text{top} - r)/s_n\big)}{s_n \, \sinh(z_\text{top}/s_n)} ,
```

with *decay scales* ``s_1 \gg s_2``. Large-scale features (mountains) decay
slowly via ``s_1``; small-scale features (sub-mountain undulations) decay fast
via ``s_2``. By the time you reach the upper atmosphere the small-scale terrain
has effectively disappeared from the coordinate surfaces, eliminating its
spurious imprint on the wave field aloft.

On a single grid `materialize_terrain!` computes both components.
It evaluates the total ``h``, then smooths it with a low-pass filter to get
``h_1``, taking ``h_2 = h - h_1``. The split, slopes ``\partial_x h_1, \partial_x
h_2``, and basis functions are stored on the discretisation.

Choice of decay scales is problem-dependent. For Schär mountain waves a typical
choice is ``s_1 = z_\text{top}/2`` (large-scale slow decay) and ``s_2 = 2.5 \text{ km}``
(small-scale fast decay) — the small scale is the cos² modulation, the large
scale is the Gaussian envelope.

### SLEVEDecay (single-scale SLEVE)

[`SLEVEDecay`](@ref Breeze.TerrainFollowingDiscretization.SLEVEDecay) is the single-scale
Smooth LEvel VErtical (SLEVE) coordinate. With ``\eta = r / z_\text{top}``,
a relative transition height ``\eta_h`` and a dimensionless decay scale ``s``,

```math
b(r) = \frac{\sinh\!\big((\eta_h - \eta) / (s \, \eta_h)\big)}{\sinh(1/s)} \quad (\eta < \eta_h) ,
\qquad b(r) = 0 \quad (\eta \ge \eta_h) ,
```

so the coordinate surfaces are exactly flat above ``\eta_h z_\text{top}``. For large ``s``
the decay is nearly linear in ``r`` below ``\eta_h z_\text{top}``, which spreads the
terrain compression over the column instead of piling it into the lowest layer.

```julia
using Breeze.TerrainFollowingDiscretization: SLEVEDecay

formulation = SLEVEDecay(flat_fraction=0.7, decay_scale=10)
```

Choose ``0 < η_h ≤ 1`` and ``s > 0``. Write ``H = η_h z_\text{top}``.
The steepest decay is at the ground, where ``b'(0) = -\coth(1/s)/(s H)``.
For levels to stay ordered, ``1 + h b'(0)`` must be positive, so

```math
h < s H \tanh(1/s).
```

With a 10 km lid and ``η_h = s = 0.5``, terrain must stay below 2410.07 m.
Raise the cutoff or increase the decay scale if a mountain exceeds this limit.
[`materialize_terrain!`](@ref) checks the interpolated halo heights too.
Even below that limit a thin layer can collapse when heights are rounded
to the grid precision. If the distance from a center to either face is
comparable to roundoff, increase the spacing or use a `Float64` grid.

At ``H`` the derivative jumps from ``-1/(s H \sinh(1/s))`` to zero.
A layer spanning the cutoff samples both sides. Breeze uses the actual
spacing ``Δz = Δr + h Δb``, with ``Δb`` taken between the two faces bounding
a cell or the two centers bounding an interior face. At a wall, the nearest
ghost center mirrors the interior center in physical height.

For Lagrangian particles use `LinearDecay` or `TwoLevelDecay`. `SLEVEDecay`
does not yet provide the inverse coordinate map needed to locate a particle.

### Hybrid / Klemp (2011)

Not yet implemented but easy to add as a new `AbstractTerrainFormulation` (see
[Adding a new formulation](#adding-a-new-formulation)). The hybrid coordinate
forces ``b(r) \to 0`` at a finite altitude ``r_\text{flat}`` below the
lid, so coordinate surfaces are *exactly* flat above ``r_\text{flat}``. It
removes all terrain influence in the upper atmosphere.

## The discrete grid

[`TerrainFollowingVerticalDiscretization`](@ref) stores both the reference
``r``-coordinate spacings *and* the formulation-specific terrain fields
(``h``, ``\partial_x h``, etc.) needed to materialise the physical grid.

### Two vertical coordinates: `rnode` vs `znode`

This is the foundational distinction that trips users up:

| function | symbol | meaning |
|----------|--------|---------|
| `rnode(i, j, k, grid, ℓz)` | ``r_k`` | **reference** vertical coordinate — uniform, terrain-independent |
| `znode(i, j, k, grid, ℓx, ℓy, ℓz)` | ``z_{i,j,k}`` | **physical** altitude at cell ``(i, j, k)`` — varies with ``h(x, y)`` |

The relationship is

```math
z_{i, j, k} = r_k + \Delta z^\text{surface}_{i, j, k} , \qquad
\Delta z^\text{surface}_{i, j, k} = h(x_i, y_j) \, b(r_k) .
```

`rnode` is what you store in your spec when you write
`TerrainFollowingVerticalDiscretization(range(0, 30e3, length=Nz+1))`. `znode`
is what the cell physically *is* in the atmosphere. Any field that depends on
altitude — potential temperature ``\theta(z)``, reference pressure ``p_r(z)``,
moisture profile ``q_v(z)`` — must be evaluated at `znode`, not `rnode`.

```julia
using Oceananigans.Grids: rnode, znode

# At cell (i, j, k) on a TFVD grid with mountain peak at (0, 0):
rnode(k, grid, Center())                                    # → r_k, independent of x,y
znode(i, j, k, grid, Center(), Center(), Center())          # → z at this cell
```

Implementation in `src/TerrainFollowingDiscretization/terrain_following_vertical_discretization.jl`:

```julia
@inline znode(i, j, k, grid::TerrainFollowingGrid, ℓx, ℓy, ℓz) =
    rnode(i, j, k, grid, ℓx, ℓy, ℓz) +
    terrain_following_Δz_surface(i, j, k, grid, grid.z.formulation, ℓx, ℓy, ℓz)
```

The `terrain_following_Δz_surface` term is `h * b(r)`, dispatched on the
formulation.

### Vertical Jacobian σ and spacings

The grid Jacobian appears as `σⁿ(i, j, k, grid, ℓx, ℓy, ℓz)`. For LinearDecay
the formula is

```julia
@inline function terrain_following_σ(i, j, k, grid, f::LinearDecay, ℓx, ℓy, ℓz)
    h = terrain_at_stagger(i, j, grid, f.h, ℓx, ℓy)
    return 1 + h * b′_linear(f.z_top)
end
```

Here `b′_linear(z_top) = -1/z_top`. `TwoLevelDecay` uses the two pointwise
derivatives ``h_1 b_1'(r) + h_2 b_2'(r)``. `SLEVEDecay` uses the divided
difference ``Δb/Δr`` at each stagger to account for the jump at the cutoff.

All vertical spacings follow from this Jacobian. For example,

```julia
@inline Oceananigans.Operators.Δzᶜᶜᶜ(i, j, k, grid::TerrainFollowingGrid) =
    Oceananigans.Operators.Δrᶜᶜᶜ(i, j, k, grid) *
    σⁿ(i, j, k, grid, Center(), Center(), Center())
```

The same identity holds at the other staggers.

### Slope arrays

The formulation stores the precomputed horizontal slopes of ``h`` (or of
``h_1, h_2`` for TwoLevelDecay) at the appropriate horizontal stagger:

```julia
# In LinearDecay:
∂x_h :: SX   # (Face,   Center) — slope at u-faces
∂y_h :: SY   # (Center, Face)   — slope at v-faces

# In TwoLevelDecay:
∂x_h₁ :: SX  ; ∂x_h₂ :: SX
∂y_h₁ :: SY  ; ∂y_h₂ :: SY
```

The slope kernel differences the neighboring center heights directly.
For example, the x-face slope uses `δxᶠᶜᶜ` times `Δx⁻¹ᶠᶜᶜ`. The terrain is a
surface quantity, so the vertical chain rule in the atmospheric `∂x`
operator would be inappropriate here.

The runtime slope used by the dynamics, ``\partial z / \partial x|_r``, is
the precomputed surface slope times the basis function:

```julia
@inline function terrain_following_∂z∂x(i, j, k, grid, f::LinearDecay, ℓz)
    r = rnode(k, grid, ℓz)
    @inbounds return f.∂x_h[i, j, 1] * b_linear(r, f.z_top)
end
```

For TwoLevelDecay both ``\partial_x h_1`` and ``\partial_x h_2`` are blended with their
respective bases:

```julia
@inline function terrain_following_∂z∂x(i, j, k, grid, f::TwoLevelDecay, ℓz)
    @inbounds return f.∂x_h₁[i, j, 1] * sleve_b₁(f.basis, k, ℓz) +
                     f.∂x_h₂[i, j, 1] * sleve_b₂(f.basis, k, ℓz)
end
```

### Building a terrain-following grid

```julia
using Oceananigans
using Breeze.TerrainFollowingDiscretization

# 1. Specify reference r faces and the formulation
z_faces = TerrainFollowingVerticalDiscretization(
    collect(range(0, 30e3, length = Nz + 1));
    formulation = TwoLevelDecay(large_scale_height = 15e3,
                        small_scale_height = 2.5e3),
)

# 2. Build the grid as usual
grid = RectilinearGrid(
    size = (Nx, Ny, Nz),
    halo = (5, 5, 5),
    x = (-Lx/2, Lx/2),
    y = (-Ly/2, Ly/2),
    z = z_faces,
    topology = (Periodic, Periodic, Bounded),
)

# 3. Materialise the terrain. This:
#    - evaluates h(x, y) at each column,
#    - smooths into h₁ and computes h₂ = h - h₁ (TwoLevelDecay only),
#    - fills the precomputed slope arrays,
#    - sets z_top on the formulation.
hill(x, y) = 250 * exp(-(x / 5e3)^2) * cos(π * x / 4e3)^2
materialize_terrain!(grid, hill)
```

### Terrain on a Yin-Yang grid

Pass the whole grid to [`materialize_terrain!`](@ref). The two panels exchange
heights before computing slopes in their own coordinates. This example places
a 2 km mountain across the seam.

```julia
using Oceananigans
using Oceananigans.MultiRegion: YinYangGrid
using Breeze
using Breeze.TerrainFollowingDiscretization: SLEVEDecay

Nφ, Nz = 24, 12
formulation = SLEVEDecay(flat_fraction=0.5, decay_scale=10)
z = TerrainFollowingVerticalDiscretization(range(0, 30000, length=Nz+1); formulation)
grid = YinYangGrid(CPU(), Float64; size=(3Nφ, Nφ, Nz), z, halo=(4, 4, 3))

hill(λ, φ) = 2000 * exp(-(rem(λ - 135, 360, RoundNearest)^2 + (φ - 30)^2) / 15^2)
materialize_terrain!(grid, hill)
```

For gridded elevations in metres, use `materialize_terrain!(grid, (yin, yang))`.
Each entry can be a function or a matrix. Supply either the panel
interior including the overlap or the full parent array. The grid ignores
supplied halos and fills them by the same interpolation as a centered
scalar. Both panels are checked before either is updated. On a Yin-Yang
grid `TwoLevelDecay` puts all the terrain in the large-scale component.

Set the halo widths when constructing the grid. Reusing one panel's terrain
on the other panel or on a geographic output grid would give incorrect
heights. Geographic remapping needs an explicit destination with matching
vertical nodes.

Use [`materialize_terrain_with_halos!`](@ref Breeze.TerrainFollowingDiscretization.materialize_terrain_with_halos!)
on an individual panel only when you already know its halo heights. The same
call on the whole grid still works and delegates to `materialize_terrain!`.

[`CompressibleDynamics`](@ref) builds [`TerrainMetrics`](@ref) from the grid.
The grid's decay function determines the physical heights of the coordinate
surfaces. The `terrain_discretization` keyword selects how the dynamics use
those surfaces for pressure forces and mass transport. The default is
[`SlopeOutsideInterpolation`](@ref). To change where the pressure gradient
applies the slope, use `CompressibleDynamics(; terrain_discretization=SlopeInsideInterpolation())`.

## Discrete operators

### Generalised ∂x with slope interpolation

The chain-rule generalisation

```math
\left.\frac{\partial \phi}{\partial x}\right|_z
= \left.\frac{\partial \phi}{\partial x}\right|_r
- \left(\frac{\partial z}{\partial x}\right)_r \frac{\partial \phi}{\partial z}
```

admits two natural discretisations on a staggered grid. Both compute the
result at the same destination stagger — `(Face, Center, Center)` for a `u`-PGF
— but they choose different stencil positions for the slope and ``\partial_z
\phi`` factors.

**[`SlopeOutsideInterpolation`](@ref)** uses the grid's generalised ``\partial_x``
operator:

```julia
@inline function Oceananigans.Operators.∂xᶠᶜᶜ(i, j, k, grid::TerrainFollowingGrid, ϕ)
    ∂x_at_r = δxᶠᶜᶜ(i, j, k, grid, ϕ) * Δx⁻¹ᶠᶜᶜ(i, j, k, grid)
    ∂z_ϕ    = ℑzEᵃᵃᶜ(i, j, k, grid, ℑxᶠᵃᵃ, ∂zᶜᶜᶠ, ϕ)
    ∂x_z    = Oceananigans.Operators.∂x_zᶠᶜᶜ(i, j, k, grid)
    return ∂x_at_r - ∂x_z * ∂z_ϕ
end
```

Read: take ``\delta_x \phi`` at the face, interpolate ``\partial_z \phi`` to
that same face position (the 4-point ``\mathcal{I}_{xz}^{F,C}`` average from
``(C, C, F)`` to ``(F, C, C)``), multiply by the grid metric ``\partial_x z`` *at*
the face, subtract. In the lowest and highest cells `ℑzEᵃᵃᶜ` extrapolates
from the two nearest interior faces, because ``\partial_z \phi`` on the bottom and
top faces would read the halos of ``\phi``.

**[`SlopeInsideInterpolation`](@ref)** computes the slope-weighted vertical
derivative *first*, on the cell-centered/face-centered grid where the slope
lives, then interpolates the product:

```julia
@inline function terrain_x_gradient(i, j, k, grid, ::SlopeInsideInterpolation, args...)
    ∂x_at_r = δxᶠᶜᶜ(i, j, k, grid, args...) * Δx⁻¹ᶠᶜᶜ(i, j, k, grid)
    correction = ℑzEᵃᵃᶜ(i, j, k, grid, ℑxᶠᵃᵃ, slope_x_times_∂z, args...)
    return ∂x_at_r - correction
end
```

where `args...` is the field or kernel function differentiated (the perturbation pressure
``p - p_r``) and `slope_x_times_∂z(i, j, k, grid, args...) = terrain_slope_x_ccf * ∂zᶜᶜᶠ(args...)`.

The two are mathematically equivalent in the continuum limit but differ at
``O(\Delta x^2, \Delta z^2)`` for a non-uniform topographic slope. SlopeOutside
is the default and is fine for production.

### Contravariant momentum

The transformation between ``\rho w`` (Cartesian, stored on prognostic-momentum
fields) and ``\rho \tilde{w}`` (contravariant, used by transport) is computed
each `update_state!`:

```julia
@kernel function _compute_contravariant_velocity!(w̃, ρw̃, grid, momentum, density, metrics)
    i, j, k = @index(Global, NTuple)
    slope_x = terrain_slope_x_ccf(i, j, k, grid, metrics)
    slope_y = terrain_slope_y_ccf(i, j, k, grid, metrics)

    ρu_ccf = ℑzᵃᵃᶠ(i, j, k, grid, ℑxᶜᵃᵃ, momentum.ρu)
    ρv_ccf = ℑzᵃᵃᶠ(i, j, k, grid, ℑyᵃᶜᵃ, momentum.ρv)
    ρw_ccf = @inbounds momentum.ρw[i, j, k]

    ρw̃_ijk = ρw_ccf - slope_x * ρu_ccf - slope_y * ρv_ccf
    ρ_ccf  = ℑzᵃᵃᶠ(i, j, k, grid, density)
    w̃_ijk  = ρw̃_ijk / ρ_ccf

    @inbounds w̃[i, j, k]  = w̃_ijk
    @inbounds ρw̃[i, j, k] = ρw̃_ijk
end
```

The surface value needs no special treatment here: ``\rho w``'s bottom boundary
condition fixes ``\rho w|_1 = \text{slope}\cdot\rho u`` (filled before this
kernel runs), so the expression above yields ``\rho \tilde{w}|_1 = 0``
automatically — the kinematic terrain condition (see
[Boundary conditions](#boundary-conditions)).

The horizontal stagger of `slope_x_ccf` is `(Center, Center, Face)`, matching
`ρw̃`'s stagger. It is obtained by interpolating the face-staggered ``\partial_z /
\partial_x``:

```julia
@inline terrain_slope_x_ccf(i, j, k, grid::TerrainFollowingGrid, metrics) =
    ℑxᶜᵃᵃ(i, j, k, grid, ∂z∂x, Face())
```

The `Face()` argument selects the ``r``-face position for `b(r)`, so the
slope is sampled at the same vertical position as ``\rho \tilde{w}``.

### Transport dispatch

The terrain corrections are injected into the existing tendency machinery via
two overloadable functions:

  - `transport_velocities(model)` returns `(u, v, w)` for flat-terrain models
    and `(u, v, w̃)` for terrain-following models.
  - `advecting_momentum(model)` returns `(ρu, ρv, ρw)` flat or `(ρu, ρv, ρw̃)`
    terrain.

Momentum and scalar tendency kernels use these tuples for advective fluxes, so
vertical transport automatically uses the contravariant velocity when terrain
metrics are attached.

### Adjoint pressure gradient and mass flux

`AdjointPressureFlux` uses the volume-weighted adjoint of the horizontal
pressure-gradient correction to compute the terrain contribution to the
vertical mass flux. The ground condition accounts for pressure work in
the bottom half-cell. This option applies to compressible dynamics on
stationary terrain. The following example uses MIS with four nominal
acoustic substeps and a two-level decay function.

```julia
using Breeze, Oceananigans
using Breeze.CompressibleEquations: AdjointPressureFlux

formulation = TwoLevelDecay(large_scale_height=2800, small_scale_height=1200)
z = TerrainFollowingVerticalDiscretization(collect(0.0:500:16000); formulation)
grid = RectilinearGrid(CPU(); size=(64, 32), halo=(5, 5), x=(-16000, 16000), z,
                       topology=(Periodic, Flat, Bounded))
materialize_terrain!(grid, x -> 500 + 250cospi(x/2000))

td = SplitExplicitTimeDiscretization(; substeps=4)
dynamics = CompressibleDynamics(td; terrain_discretization=AdjointPressureFlux())
model = AtmosphereModel(grid; dynamics, timestepper=:MultirateInfinitesimalStep)
set!(model; ρ=HydrostaticallyBalancedDensity(), θ=300, u=10, w=0)
time_step!(model, 0.25)
```

Two cells on the same terrain-following level generally have different physical
heights. Even when pressure depends only on height, subtracting the two values
gives a pressure difference. The correction estimates how much of that difference
comes from the change in height.

Consider the pressure operator without a reference state. Let ``L`` and ``R``
denote the two cells at a horizontal face ``e``, with face area ``A_e`` and
momentum control volume ``V_e``. Before enforcing the ground condition, the
horizontal gradient is

```math
G_e p = \frac{A_e}{V_e} \left[ p_R - p_L - (z_R - z_L) \frac{D_L p + D_R p}{2} \right].
```

In each column, ``D p`` differentiates the quadratic through three neighboring
pressure values at their physical center heights ``a < b < c``. At height ``z``,

```math
D p = α \frac{p_b-p_a}{b-a} + (1-α) \frac{p_c-p_b}{c-b},
\qquad α = \frac{b+c-2z}{c-a}.
```

The first and last levels use the nearest three centers, so the reconstruction
needs no pressure ghost values. With two levels it uses the single secant.
With one level it omits the correction. For three or more levels and a quadratic
``p(z)``, the derivative is linear. Its average at the two heights integrates
exactly across the height jump. This cancels the terrain contribution while
retaining the face difference of any added height-independent horizontal signal.

The terrain contribution to vertical mass transport uses the transpose of these
same weights with the finite-volume area and distance factors. Each vertical
face gathers contributions from every horizontal pressure stencil that uses its
secant. This includes the inward shifts at the top and bottom. Changing just
the pressure stencil would leave unmatched terms in the pressure work.

#### Ground condition and pressure work

At the ground let ``R`` map the lowest horizontal momentum to the diagnostic
Cartesian vertical momentum. Its adjoint ``R^\dagger`` uses horizontal momentum
volumes and the bottom half-cell volumes. The code solves
``(I + R R^\dagger) \delta = R G_h - G_b`` on the surface, then subtracts
``R^\dagger \delta`` from the bottom horizontal force. The iteration count is
set by the terrain at model construction. A steeper surface can require more
iterations. When using MIS the projection precedes stage mixing. The substepper
stores the horizontal force of the acoustic pressure of a substep.

For a closed or periodic domain the semidiscrete pressure work cancels the
compressional energy tendency of small dry sound waves about uniform rest,
including the ground half-cell contribution. Finite time steps, damping,
advection, moisture and background stratification affect the energy budget.
This property alone gives no guarantee of smaller error in a mountain wave.

## The reference state and well-balancing

### Why a reference state at all

The vertical momentum equation,

```math
\partial_t (\rho w) = - \partial_z p - g \rho - \boldsymbol{\nabla}\cdot(\rho w \boldsymbol{u}) ,
```

contains a near-cancellation: in hydrostatic balance ``\partial_z p \approx -g\rho``
and the two terms are each ``\mathcal{O}(\rho g) \approx 12\text{ Pa/m}`` while
the physical signal we care about (a mountain wave, a thermal) is much smaller.
The ``\mathcal{O}(\Delta z^2)`` truncation error from this cancellation can
dominate the answer.

The standard fix is to introduce a hydrostatically balanced reference state
``(p_r, \rho_r)`` and split:

```math
p = p_r(x, y, z) + p' , \qquad \rho = \rho_r(x, y, z) + \rho' ,
```

with ``\partial_z p_r + g \rho_r = 0`` *discretely*. The vertical PGF
and buoyancy then operate on the perturbations:

```math
\partial_t (\rho w) \;\supset\; -\partial_z p' - g \rho' ,
```

which is small both in physical magnitude and in cancellation pressure — no
near-cancellation problem.

### Construction over terrain

On a flat grid the reference state is a function of ``z`` only and Breeze
stores it as the 1D `ExnerReferenceState`. Over terrain, each column has its
own ``z(x, y, r)`` profile, so a single 1D reference profile would not be
hydrostatically balanced *per column*. Breeze therefore builds a fully 3D
reference field via per-column discrete Exner integration:

```julia
# One workitem per column; serial in k. `θ`/`qᵛ` are the reference profiles sampled at this
# grid's physical heights, `θˢ`/`qᵛˢ`/`pˢ` their values at the terrain surface (the bottom face).
@kernel function _compute_terrain_reference_state!(πᵣ, pᵣ, ρᵣ, θ, qᵛ, θˢ, qᵛˢ, pˢ,
                                                   grid, Nz, pˢᵗ, Rᵈ, Rᵛ, cᵖᵈ, cᵖᵛ, g)
    i, j = @index(Global, NTuple)

    # Anchor: the continuous hydrostatic state at this column's terrain height.
    Rᵐˢ, cᵖᵐˢ, κˢ = moist_reference_constants(qᵛˢ[i, j, 1], Rᵈ, Rᵛ, cᵖᵈ, cᵖᵛ)
    Πˢ = (pˢ[i, j, 1] / pˢᵗ)^κˢ
    ρˢ = pˢ[i, j, 1] / (Rᵐˢ * θˢ[i, j, 1] * Πˢ)

    # The mapped center need not be midway between the faces.
    Rᵐ¹, cᵖᵐ¹, κ¹ = moist_reference_constants(qᵛ[i, j, 1], Rᵈ, Rᵛ, cᵖᵈ, cᵖᵛ)
    Δz = vertical_distance_to_face(i, j, 1, 1, grid)
    Π¹ = Πˢ - g * Δz / (cᵖᵐ¹ * (θ[i, j, 1] + θˢ[i, j, 1]) / 2)     # continuous initial guess
    p¹ = newton_hydrostatic_pressure(pˢ[i, j, 1], ρˢ, θ[i, j, 1], Rᵐ¹, κ¹, Δz, pˢᵗ, g,
                                     pˢᵗ * Π¹^(1 / κ¹), FixedIterations(5))
    πᵣ[i, j, 1] = (p¹ / pˢᵗ)^κ¹
    pᵣ[i, j, 1] = p¹
    ρᵣ[i, j, 1] = p¹ / (Rᵐ¹ * θ[i, j, 1] * πᵣ[i, j, 1])

    # Interior faces k = 2…Nz: the same Newton recurrence the height-coordinate reference uses.
    integrate_exner_column!(πᵣ, pᵣ, ρᵣ, θ, qᵛ, i, j, grid, 2, Nz, pˢᵗ, Rᵈ, Rᵛ, cᵖᵈ, cᵖᵛ, g, VaporEquivalentExponent())
end
```

Three things to note:

1. Each column is anchored at its own *physical* terrain height — over the terrain, not at sea
   level. The continuous hydrostatic pressure is evaluated there, and every face above it,
   starting with the distance from the surface to the first center, is closed by a Newton solve of the
   *discrete* balance ``\delta_z p_r = -g \, \mathcal{I}_z \rho_r``, which therefore holds to
   machine precision per column (the continuous Exner relation
   ``\pi_k = \pi_{k-1} - g \Delta z / (c_p \theta_\text{face})`` supplies only the initial guess).
2. The reference profiles ``\theta_r(z)`` and ``q^v_r(z)`` may be arbitrary host callables, so
   they are sampled onto `Field`s (at each column's own `znode`s) before the kernel launches; the
   column integration itself runs on the device.
3. The level-local moist constants ``R^m``, ``c_p^m``, ``\kappa^m`` reduce exactly to their dry
   values when ``q^v \equiv 0``, so dry and moist references share one code path.

Critically, **all ``z``'s in this construction are `znode`**: the *physical*
altitude of each cell, accounting for terrain deformation.

### Perturbation pressure gradient

With the reference state available, the slow horizontal PGF subtracts
``p_r`` before taking the generalised derivative:

```julia
@inline terrain_x_pressure_gradient(i, j, k, grid, d, stencil, pᵣ) =
    terrain_x_gradient(i, j, k, grid, stencil, perturbation_pressure, d.pressure, pᵣ)

@inline terrain_x_gradient(i, j, k, grid, ::SlopeOutsideInterpolation, args...) = ∂xᶠᶜᶜ(i, j, k, grid, args...)

@inline perturbation_pressure(i, j, k, grid, p, pᵣ) = @inbounds p[i, j, k] - pᵣ[i, j, k]
```

i.e. compute ``\partial_x|_z (p - p_r)``. If the *actual* discrete
``p`` equals ``p_r`` cell-by-cell (atmosphere at rest), then ``p - p_r
= 0`` and the chain-rule derivative is exactly zero — the discrete state is
**well-balanced**.

The vertical PGF in the slow tendency uses the same trick:

```julia
@kernel function _assemble_slow_vertical_momentum_tendency!(Gˢρw, Gⁿρw, pᴸ, ρᴸ, pᵣ, ρᵣ, grid, g)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        ∂z_p′  = ∂zᶜᶜᶠ(i, j, k, grid, p_perturbation, pᴸ, pᵣ)
        ρ′ᶜᶜᶠ = ℑzᵃᵃᶠ(i, j, k, grid, ρ_perturbation, ρᴸ, ρᵣ)
        Gˢρw[i, j, k] = (Gⁿρw[i, j, k] - ∂z_p′ - g * ρ′ᶜᶜᶠ) * (k > 1)
    end
end
```

For ``p = p_r, \rho = \rho_r`` the right-hand side is identically
zero (modulo any horizontal-momentum-driven ``G^n_{\rho w}``), so an exactly
balanced state remains at rest at machine precision — *provided* the IC actually
satisfies ``p_\text{IC} = p_r``. [Initial conditions over
terrain](#initial-conditions-over-terrain) explains how `set!` produces such an
IC automatically.

## Boundary conditions

### Bottom: kinematic via ``\tilde{w} = 0``

The continuous boundary condition ``w = u\,\partial_x h + v\,\partial_y h``
becomes ``\tilde{w} = 0`` at ``r = 0`` — no flow *through* the terrain surface.
Breeze imposes this as a boundary condition on the prognostic vertical momentum
``\rho w``: on a terrain-following grid its bottom face carries a
`NormalFlowBoundaryCondition` whose value is the kinematic Cartesian momentum

```math
\rho w \big|_\text{surface}
= \left(\frac{\partial z}{\partial x}\right)_r \rho u
+ \left(\frac{\partial z}{\partial y}\right)_r \rho v ,
```

computed from the live momentum at fill time.
`fill_halo_regions!(model.momentum, …)` applies it on every `update_state!` and
acoustic substep, so the contravariant ``\rho \tilde{w} = \rho w -
\text{slope}\cdot\rho u`` vanishes at the ground to machine precision — at the
initial condition and throughout the run.

The BC is selected automatically by dispatch on the grid type
(`TerrainFollowingGrid` → terrain kinematic BC; any other grid keeps the
standard impenetrable ``w = 0``). This matters because a plain impenetrable
``w = 0`` bottom is *wrong* over terrain: it would leave
``\tilde{w} = -\text{slope}\cdot u \neq 0``, a spurious mass flux through the
surface.

Because the prognostic momentum carries the wall condition, initialisation is
simply `set!(model; …, w = 0)`: `update_state!` overwrites the surface
``\rho w`` with the kinematic value, and the contravariant velocity is anchored
at zero on the ground from the very first substep. No manual bottom-face kernel
is needed.

### Top: sponge

The lid at ``r = z_\text{top}`` is a closed boundary, but for gravity-wave
problems we want to absorb rather than reflect upgoing energy. Breeze provides
[`UpperSponge`](@ref) (`damp_opt = 3` in WRF-speak) — an implicit Rayleigh
sponge on the *total* vertical momentum, split like the damping in WRF: the
stage-entry part rides in the slow tendency, while the acoustic perturbation
part ``-\gamma (\rho w)'`` is folded into the column tridiag of the
substep.

Both halves damp the **Cartesian** ``\rho w``. Damping ``\rho \tilde{w}`` instead would be wrong by
the mean flow: a horizontally uniform wind over sloping coordinate surfaces has ``\rho w = 0``
but ``\rho \tilde{w} = -\text{slope}\cdot\rho u \neq 0`` (0.4 m/s of
``\tilde{w}`` at 10 km in the Schär case), so the sponge would drive the mean
flow to follow the coordinate surfaces and radiate a spurious terrain-locked
stationary wave out of the layer.

See [`SplitExplicitTimeDiscretization`](@ref) for the keyword interface.

### Particle trajectories over terrain

Lagrangian particles store *physical* positions ``(x, y, z)``, so Breeze inverts
the coordinate map ``z(x, y, r)`` for ``r`` before interpolating velocities to a
particle, and bounces particles off the local terrain surface
``z(x, y, r_\text{bottom})`` rather than the flat reference level
``r_\text{bottom}``. Trajectories are advanced with the Cartesian ``w``, not the
contravariant ``\tilde{w}``. See [Lagrangian particles](@ref) for the full
description and its limitations.

## Time integration

Terrain dynamics inherit Breeze's
[`SplitExplicitTimeDiscretization`](@ref): a Wicker–Skamarock RK3 outer step
with acoustic substepping. The relevant terrain-specific bits are:

  - The substep loop advances the Cartesian ``\rho w``. The transport through the
    coordinate surfaces inside the loop takes the terrain flux of the horizontal momentum
    that the substep has already advanced, so it is that of ``\tilde{w}``, not ``w``.
  - The slow tendency for ``\rho w`` is the perturbation form
    ``-\partial_z p' - g \rho'``, so a well-balanced reference state suppresses
    the dominant ``\mathcal{O}(\rho g)`` truncation error.
  - The horizontal PGF in the substep is also perturbation-form
    (``\partial_x (p - p_r)``), so a well-balanced state generates
    zero horizontal acceleration from PGF.
  - The Crank–Nicolson forward weight ``\omega \in [0.5, 1]`` off-centres the
    implicit vertical solve; the default ``\omega = 0.65`` adds modest
    damping over centred CN.

The split-explicit machinery is the same as in flat-terrain models; what
changes is the terrain flux of the horizontal momentum in the transport and *which* references are subtracted (3D ``p_r, \rho_r``
vs 1D background).

## Initial conditions over terrain

On a TFVD grid the reference coordinate `rnode` and the physical altitude
`znode` differ. Any field whose value depends on altitude — ``\theta(z)``,
``q_v(z)``, a height-dependent background wind — must be sampled at the *physical*
altitude `znode`, not at the reference coordinate ``r``.

**`set!` does this for you.** Breeze extends Oceananigans' `node` on TFVD grids
(see [Two vertical coordinates: `rnode` vs `znode`](#two-vertical-coordinates-rnode-vs-znode))
so that the third coordinate passed to an initialiser is `znode`, the physical
altitude. Therefore `set!(model, θ = (x, z) -> f(z))` evaluates `f` at the true
cell-centre height ``z = r + h(x, y)\,b(r)``, and a stratified resting atmosphere
comes out hydrostatically balanced — no special handling required:

```julia
θ_profile(x, z) = θ₀ * exp(N² * z / g)   # z here is the physical altitude

set!(model,
     ρ = model.dynamics.reference_state.density,
     θ = θ_profile,
     u = U,
     v = 0,
     w = 0,
     enforce_mass_conservation = false)
```

This keeps ``\rho``, ``\rho\theta``, and the terrain reference pressure
consistent with the same physical-height profile.

### Checking the balance

After `update_state!`, a rest state satisfies ``p = p_r`` to machine
precision:

```julia
using Oceananigans.Fields: interior

p  = interior(model.dynamics.pressure)
pᵣ = interior(model.dynamics.reference_state.pressure)

isapprox(p, pᵣ; atol = 1e-9)   # → true for a well-balanced IC
```

For the Schär validation config below (SLEVE, 400×200, ``U = 10 \text{ m/s}``,
``N = 0.01 \text{ s}^{-1}``), the balanced resting IC measures
``\max|p - p_r| = 4.4\times10^{-11}`` Pa, so the spurious horizontal
pressure-gradient force at rest is ``\max|\partial_x(p - p_r)| = 1.5\times10^{-13}``
Pa/m — machine zero. The discrete state is hydrostatically well-balanced and
generates no spurious flow before the mountain wave develops.

`isapprox` (with a small absolute tolerance, since the perturbation should be
machine zero) is the idiomatic way to test the balance — equality `==` is too
strict for floating-point round-off, and a hand-rolled
`maximum(abs, p .- pᵣ) < tol` requires you to pick `tol` and read out a
scalar.

If this check returns `false` for a nominally resting hydrostatic IC, the cause
is almost always an altitude-dependent quantity that *bypassed* `set!` — for
example a hand-written kernel that sampled `rnode` directly. The fix is to
sample `znode` instead: `set!` is correct precisely because it does this for you.
A mismatch of ``\rho\theta`` against the reference state translates, after the
equation of state is applied, into ``\partial_x(p - p_r) \neq 0`` and a
spurious surface-bound flow — so the `isapprox` check is a cheap guard worth
keeping in validation scripts.

On a flat-terrain grid `rnode == znode` at every cell, so the distinction is
invisible; it matters only on terrain-following grids.

### Validation: Schär mountain wave

The terrain dynamics are validated against a [CM1](@cite BryanFritsch2002) reference run
of the classic Schär test case. Both models use the same configuration: SLEVE
(`TwoLevelDecay`) coordinate, ``400\times200`` grid over a
``200\,\text{km}\times30\,\text{km}`` domain, ``U = 10 \text{ m/s}``,
``N = 0.01 \text{ s}^{-1}``, ``h_0 = 250 \text{ m}`` (``a = 5\,\text{km}``,
``\lambda = 4\,\text{km}``), a 10 km Rayleigh sponge on top, and ``t = 600
\text{ s}``. Metrics are taken over the interior below the sponge
(``z < 20\,\text{km}``); the Breeze run uses `Centered(2)` advection with
`SlopeInsideInterpolation`.

| metric | Breeze | CM1 |
|--------|--------|-----|
| ``\max \vert w \vert`` (m/s) | 1.66 | 2.17 |
| 99th-percentile ``\vert w \vert`` (m/s) | 0.10 | 0.11 |
| RMS ``w`` (m/s) | 0.043 | 0.049 |
| pattern correlation of ``w`` (Breeze vs CM1) | 0.82 | — |
| normalized RMS difference ``\Vert w_B - w_C \Vert / \Vert w_C \Vert`` | 0.58 | — |

The vertical-velocity field correlates with CM1 at 0.82 and the 99th-percentile
amplitude agrees to within ~6%. The peak amplitude is ~75% of CM1's at this
early time — expected, given `Centered(2)` advection versus CM1's higher-order
scheme; the gap narrows with `WENO` and at later times once the wave is fully
established. (A summit-zone energy-concentration metric was deliberately
dropped: at ``t = 600\,\text{s}`` the wave has not propagated far, so essentially
all the energy sits over the mountain for *both* models — ``\gtrsim 95\%`` within
``|x| \le 20\,\text{km}`` — and the metric does not discriminate them.)

Reproduce with
`validation_output/substepper/terrain_schar_mountain_wave_validation.jl`
(`SCHAR_NX=400 SCHAR_NZ=200`); the script and CM1 reference are kept locally and
are not part of the repository.

## Adding a new formulation

To add e.g. the Klemp (2011) hybrid coordinate, define a new struct
`<: AbstractTerrainFormulation` and dispatch the four key methods:

```julia
struct Hybrid{ZT, FT, H, SX, SY} <: AbstractTerrainFormulation
    z_top   :: ZT
    z_flat  :: FT       # height above which b(r) = 0
    h       :: H
    ∂x_h    :: SX
    ∂y_h    :: SY
end

@inline _b_hybrid(r, z_top, z_flat) =
    ifelse(r >= z_flat, zero(r), (1 - r/z_flat)^6)
@inline _b′_hybrid(r, z_top, z_flat) =
    ifelse(r >= z_flat, zero(r), -6 * (1 - r/z_flat)^5 / z_flat)

# σⁿ, Δz_surface, ∂z∂x, ∂z∂y — copy the LinearDecay implementations and
# substitute the new b, b′.
```

Then `materialize_terrain!` followed by `CompressibleDynamics` will dispatch the
standard pipeline (evaluate ``h``, fill ``\partial_x h, \partial_y h``, build the
PGF stencil, attach to dynamics) automatically.

## Worked example: Schär mountain wave

The full validation script is
`validation_output/substepper/terrain_schar_mountain_wave_validation.jl` (kept locally; not part of the repo).
Here's the minimal stand-alone version:

```julia
using Oceananigans, Breeze
using Breeze.TerrainFollowingDiscretization:
    TerrainFollowingVerticalDiscretization, TwoLevelDecay, materialize_terrain!,
    SlopeOutsideInterpolation, ∂z∂x
using Breeze.AtmosphereModels: AtmosphereModel
using Breeze.CompressibleEquations: CompressibleDynamics, SplitExplicitTimeDiscretization
using Oceananigans: Center, Face
using Oceananigans.Operators: ℑxᶜᵃᵃ, ℑzᵃᵃᶠ
using Oceananigans.TimeSteppers: update_state!
using Oceananigans.Utils: launch!
using KernelAbstractions: @kernel, @index

# ---- problem parameters ----
const Lx, Lz = 200e3, 30e3
const Nx, Nz = 400, 200
const U      = 10.0           # background wind, m/s
const N²     = 1e-4           # stratification, s⁻²
const g      = 9.81
const θ₀     = 280.0
const p₀     = 1e5
const h₀     = 250.0
const a      = 5e3
const λ      = 4e3
θ_profile(x, z) = θ₀ * exp(N² * z / g)
hill(x)      = h₀ * exp(-(x / a)^2) * cos(π * x / λ)^2

# ---- grid ----
z_faces = TerrainFollowingVerticalDiscretization(
    collect(range(0, Lz, length = Nz + 1));
    formulation = TwoLevelDecay(large_scale_height = Lz / 2,
                        small_scale_height = 2.5e3),
)
grid = RectilinearGrid(
    size = (Nx, Nz),
    halo = (5, 5),
    x = (-Lx/2, Lx/2),
    z = z_faces,
    topology = (Periodic, Flat, Bounded),
)
materialize_terrain!(grid, hill)

# ---- dynamics ----
# `CompressibleDynamics` auto-builds the PGF stencil from the TFVD grid; default
# is `SlopeOutsideInterpolation()`, override with `terrain_discretization = ...`.
td = SplitExplicitTimeDiscretization(acoustic_cfl = 0.5)
dyn = CompressibleDynamics(td;
    reference_potential_temperature  = θ_profile,
    base_pressure                    = p₀,
)
model = AtmosphereModel(grid; dynamics = dyn, advection = WENO(order = 9),
                        timestepper = :AcousticRungeKutta3)

# ---- IC: at-rest plus uniform U ----
set!(model,
     ρ = model.dynamics.reference_state.density,
     θ = θ_profile,
     u = U,
     v = 0,
     w = 0,
     enforce_mass_conservation = false)

update_state!(model)

# ---- run ----
simulation = Simulation(model; Δt = 2.0, stop_time = 600.0)
run!(simulation)
```

The IC is just the hydrostatic thermal path —
`set!(model, ρ = model.dynamics.reference_state.density, θ = θ_profile, …)`
with `w = 0`. The terrain kinematic surface condition (``\rho \tilde{w} = 0``)
is carried by ``\rho w``'s bottom boundary condition and applied automatically by
`update_state!`, so no manual bottom-face initialisation is needed (see
[Boundary conditions](#boundary-conditions)).

## API reference

  - [`TerrainFollowingVerticalDiscretization`](@ref) — terrain-following vertical coordinate
  - [`LinearDecay`](@ref), [`TwoLevelDecay`](@ref),
    [`SLEVEDecay`](@ref Breeze.TerrainFollowingDiscretization.SLEVEDecay) — basis formulations
  - [`materialize_terrain!`](@ref) — evaluate ``h``, fill slopes
  - [`materialize_terrain_with_halos!`](@ref Breeze.TerrainFollowingDiscretization.materialize_terrain_with_halos!) —
    supply the heights of a single panel including its halos
  - [`TerrainMetrics`](@ref) — PGF stencil object (built automatically by
    `CompressibleDynamics` on TFVD grids; `build_terrain_metrics` is also
    exported as an advanced/manual entry point)
  - [`SlopeOutsideInterpolation`](@ref), [`SlopeInsideInterpolation`](@ref) —
    slope interpolation options for `terrain_discretization`
  - `Breeze.CompressibleEquations.AdjointPressureFlux` — coupled pressure gradient,
    relative mass flux and ground condition
  - `compute_terrain_reference_state!` — discrete hydrostatic reference (internal)

## References

  - [Gal-Chen and Somerville (1975)](@cite GalChen1975) — original
    terrain-following coordinate.
  - [Schär et al. (2002)](@cite Schar2002) — TwoLevelDecay coordinate; the standard
    Schär mountain-wave test case.
  - [Klemp (2011)](@cite Klemp2011) — hybrid terrain-following / height
    coordinate.
  - [Durran (2010)](@cite Durran2010), Chapter 8 — clear textbook treatment of
    terrain-following metric corrections.
