#####
##### Compressible vector-invariant momentum advection
#####
##### Advects the momentum density ρ𝐮 of the compressible `AtmosphereModel` in the vector-invariant form
#####
#####   ∂t(ρ𝐮) = 𝐔 × 𝛇 − ρ ∇K − 𝐮 ∇·𝐔,    𝐔 = ρ𝐮,  K = ½|𝐮|²,  𝛇 = ∇ × 𝐮,
#####
##### which is the flux form −∇·(𝐔 ⊗ 𝐮) rewritten with the mass flux 𝐔 that the continuity
##### equation evolves ρ with. The planetary vorticity stays in the model's Coriolis term.
#####
##### By default the vertical direction is split off as in hydrostatic ocean models: horizontal
##### momentum takes the horizontal vector-invariant form with the horizontal mass-flux
##### divergence, plus flux-form vertical advection; vertical momentum is advected in flux form
##### horizontally and in gradient/divergence form vertically. The unsplit three-dimensional form
##### is available through `vertical_formulation = UnsplitVerticalAdvection()`.
#####
##### Every discrete term is built so that the kinetic energy weighted by the face densities of
##### the model's velocity diagnosis, Σ V ℑρ u²/2, is exactly conserved by the centered scheme
##### on any orthogonal grid (stretched spacings included), and so that an upwind-biased
##### reconstruction of the relative vorticity still does no work (its pairing is symmetric).
#####

using Oceananigans.Advection:
    AbstractAdvectionScheme,
    AbstractCenteredAdvectionScheme,
    AbstractUpwindBiasedAdvectionScheme,
    Centered,
    EnergyConserving,
    FunctionStencil,
    DefaultStencil,
    VelocityStencil,
    bias,
    divergence_smoothness,
    materialize_advection,
    u_smoothness,
    v_smoothness,
    weno_order,
    biased_interpolate_xᶠᶜᶜ,
    biased_interpolate_xᶜᶠᶜ,
    biased_interpolate_xᶜᶜᶜ,
    biased_interpolate_xᶠᶜᶠ,
    biased_interpolate_yᶜᶠᶜ,
    biased_interpolate_yᶠᶜᶜ,
    biased_interpolate_yᶜᶜᶜ,
    biased_interpolate_yᶜᶠᶠ,
    biased_interpolate_zᶜᶜᶠ,
    biased_interpolate_zᶜᶜᶜ,
    symmetric_interpolate_zᶜᶜᶜ,
    biased_interpolate_zᶠᶜᶠ,
    biased_interpolate_zᶜᶠᶠ,
    symmetric_interpolate_xᶠᶠᶜ,
    symmetric_interpolate_xᶜᶠᶜ,
    symmetric_interpolate_xᶠᶜᶠ,
    symmetric_interpolate_yᶠᶠᶜ,
    symmetric_interpolate_yᶠᶜᶜ,
    symmetric_interpolate_yᶜᶠᶠ,
    symmetric_interpolate_zᶠᶜᶠ,
    symmetric_interpolate_zᶜᶠᶠ

using KernelAbstractions: @kernel, @index

using Oceananigans.Architectures: Architectures, on_architecture
using Oceananigans.Fields: Field
using Oceananigans.Grids: Center, Face, Bounded, Flat, topology, halo_size
using Oceananigans.OrthogonalSphericalShellGrids: ConformalCubedSpherePanelGridOfSomeKind
using Oceananigans.Utils: Utils, KernelParameters, launch!, @apply_regionally
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.MultiRegion: ConformalCubedSphereGridOfSomeKind
using Oceananigans.Grids: Grids, AbstractGrid, AbstractHorizontallyCurvilinearGrid, required_halo_size_x
using Oceananigans.TimeSteppers: TimeSteppers, ExplicitTimeDiscretization

using Oceananigans.Operators:
    Axᶠᶜᶜ, Axᶠᶜᶠ, Ayᶜᶠᶜ, Ayᶜᶠᶠ, Azᶜᶜᶠ, Azᶠᶜᶠ, Azᶜᶠᶠ,
    Vᶠᶜᶜ, Vᶜᶠᶜ, Vᶜᶜᶠ, Vᶜᶜᶜ,
    V⁻¹ᶠᶜᶜ, V⁻¹ᶜᶠᶜ, V⁻¹ᶜᶜᶠ, Az⁻¹ᶠᶠᶜ,
    Δxᶜᶜᶠ, Δyᶜᶜᶠ, Δxᶠᶜᶜ, Δyᶜᶠᶜ,
    Δx_qᶠᶜᶜ, Δx_qᶜᶠᶜ, Δx_qᶜᶜᶠ, Δy_qᶠᶜᶜ, Δy_qᶜᶠᶜ, Δy_qᶜᶜᶠ, Ax_qᶠᶜᶜ, Ay_qᶜᶠᶜ, Az_qᶜᶜᶠ,
    δxᶜᶜᶜ, δyᶜᶜᶜ, δzᶜᶜᶜ, δxᶠᶠᶜ, δyᶠᶠᶜ, δxᶠᵃᵃ, δyᵃᶠᵃ, δxᶜᵃᵃ, δyᵃᶜᵃ, δzᵃᵃᶜ, δzᵃᵃᶠ,
    ℑxᶜᵃᵃ, ℑxᶠᵃᵃ, ℑyᵃᶜᵃ, ℑyᵃᶠᵃ, ℑzᵃᵃᶜ, ℑzᵃᵃᶠ, ℑxyᶠᶠᵃ, ℑxzᶠᵃᶠ, ℑyzᵃᶠᶠ,
    ∂xᶠᶜᶠ, ∂yᶜᶠᶠ, ∂zᶠᶜᶠ, ∂zᶜᶠᶠ,
    ζ₃ᶠᶠᶜ, div_xyᶜᶜᶜ, divᶜᶜᶜ

using Oceananigans: Oceananigans
using DocStringExtensions: TYPEDEF, TYPEDSIGNATURES

using ..AtmosphereModels: continuity_density
using ..TerrainFollowingDiscretization: TerrainFollowingGrid

include("corner_vorticity.jl")

#####
##### Vertical formulations
#####

"""
$(TYPEDEF)

Hydrostatic-style split of [`CompressibleVectorInvariant`](@ref): horizontal momentum is advected
by the horizontal vector-invariant form with the horizontal mass-flux divergence, plus flux-form
vertical advection, and vertical momentum is advected in flux form.
"""
struct SplitVerticalAdvection end

"""
$(TYPEDEF)

Unsplit three-dimensional vector-invariant form of [`CompressibleVectorInvariant`](@ref): all
three momentum components take the Lamb, kinetic energy gradient, and full three-dimensional
mass-flux divergence terms. Supported with centered (`EnergyConserving`) sub-schemes only.
"""
struct UnsplitVerticalAdvection end

#####
##### Vorticity pairings
#####

"""
$(TYPEDEF)

Pairing of a reconstructed vorticity in which each (u, v) pair takes the vorticity at the corner it
shares, corrected by the deviations of the reconstructions from their centered counterparts,
`ζ_q + wʸ ℑʸ(Rʸζ − Cʸζ) + wˣ ℑˣ(Rˣζ − Cˣζ)`, each weighted by the share `wˣ = u²/(u² + v²)` of the
corner's transport along the reconstruction. Its linearization about a sheared flow is that of the
corner vorticity, so the pairing is free of the Hollingsworth instability of the averaged vorticity,
and an upwind-biased reconstruction enters only through its odd (dissipative) and nonlinear parts,
multiplied by the transport that biases it.
"""
struct CornerVorticityPairing end

"""
$(TYPEDEF)

Pairing of a reconstructed vorticity in which each (u, v) pair takes the vorticity at the corner it
shares plus the deviations of the reconstructions from their centered counterparts at its own two
points, each weighted by the share of the corner's transport along the reconstruction,
`ζ_q + wʸ_q (Rʸζᵘ − Cʸζᵘ)_u + wˣ_q (Rˣζᵛ − Cˣζᵛ)_v`, `wˣ = u²/(u² + v²)`, with ζᵛ = ∂x v and ζᵘ = −∂y u
the parts of the vorticity each equation advects itself (`self_part = true`, the default) or the
full vorticity (`self_part = false`). Symmetric, hence energy-neutral for any reconstruction; its
linearization about a sheared flow is that of the corner vorticity with, for the self parts, no
residual at any wavenumber, so it is free of the Hollingsworth instability; and, unlike
`CornerVorticityPairing`, the deviations are not averaged back to the corner, so the upwind
dissipation acts on grid-scale (2Δ) vorticity, where a two-point average would annihilate it. The default.
"""
struct UpwindVorticityPairing{S} end

"""
$(TYPEDSIGNATURES)

With `self_part = true` (the default) the deviation at each velocity point is that of the self part of the
vorticity only — `∂x v` reconstructed along `x` at the `v` point, `−∂y u` along `y` at the `u` point — so
that, linearized about a sheared flow, the pairing couples `u` and `v` exactly as the corner vorticity
does (no residual of the Hollingsworth kind at any wavenumber: §7 of the derivation note). With
`self_part = false` the deviation is that of the full vorticity, which leaves the odd part of the
reconstruction as a wavenumber-dependent modification of the Coriolis coupling in the `v` equation.
"""
UpwindVorticityPairing(; self_part = true) = UpwindVorticityPairing{self_part}()

Base.summary(::UpwindVorticityPairing{S}) where S = string("UpwindVorticityPairing(self_part=", S, ")")

"""
$(TYPEDEF)

Pairing of a reconstructed vorticity in which each (u, v) pair takes the mean of the vorticity
reconstructed at the u point along y and at the v point along x, as `EnergyConservingUpwinding`
does for `VectorInvariant`. Energy-neutral, but the averaging of the vorticity across the pair
leaves a non-cancellation with the kinetic energy gradient in the linearization about a sheared
flow (Hollingsworth et al. 1983); kept for reference and analysis.
"""
struct AveragedVorticityPairing end

"""
$(TYPEDEF)

**Experimental prototype, never run in a time step.** Unpaired upwinding of the reconstructed vorticity: each velocity point takes the centered corner form
plus the deviation of its own reconstruction from the centered counterpart, times its own transverse
transport. Unlike the symmetric pairings the deviation does work, so it removes kinetic energy of
grid-scale shear as flux-form upwinding does (energy is no longer conserved). `self_part` as in
[`UpwindVorticityPairing`](@ref).
"""
struct UnpairedVorticityUpwinding{S} end

UnpairedVorticityUpwinding(; self_part = true) = UnpairedVorticityUpwinding{self_part}()

Base.summary(::UnpairedVorticityUpwinding{S}) where S = string("UnpairedVorticityUpwinding(self_part=", S, ")")

#####
##### Gradient-form upwinding of the kinetic energy gradient
#####

"""
$(TYPEDEF)

Upwinding of the kinetic energy gradient that keeps it a discrete gradient: the kinetic energy of
each cell is reconstructed from the face kinetic energies with the upwind-biased `scheme`, biased
by the cell's own velocity, and the momentum equations carry `ρ ∇K` of that cell value. Unlike the
upwinded differences of `OnlySelfUpwinding`, the result has no discrete curl, so it cannot inject
vorticity at interfaces where the velocities are interpolated (the Yin-Yang overlap).
"""
struct GradientFormUpwinding{S}
    scheme :: S
end

Base.summary(g::GradientFormUpwinding) = string("GradientFormUpwinding(", summary(g.scheme), ")")
Adapt.adapt_structure(to, g::GradientFormUpwinding) = GradientFormUpwinding(Adapt.adapt(to, g.scheme))
Architectures.on_architecture(to, g::GradientFormUpwinding) = GradientFormUpwinding(on_architecture(to, g.scheme))
Oceananigans.Advection.materialize_advection(g::GradientFormUpwinding, grid) = GradientFormUpwinding(materialize_advection(g.scheme, grid))

#####
##### The scheme
#####

struct CompressibleVectorInvariant{N, FT, Z, ZS, V, K, D, VF, P, C, CS, VD, ZF} <: AbstractAdvectionScheme{N, FT, ExplicitTimeDiscretization}
    vorticity_scheme               :: Z
    vorticity_stencil              :: ZS
    vertical_advection_scheme      :: V
    kinetic_energy_gradient_scheme :: K
    divergence_scheme              :: D
    vertical_formulation           :: VF
    vorticity_pairing              :: P
    centered_vorticity_scheme      :: C  # the centered counterpart of `vorticity_scheme` the pairings subtract
    core_scheme                    :: CS # the centered interpolation P of the non-dissipative core (and its transpose)
    vorticity_deviations           :: VD # stored upwind-pairing deviations, or `nothing` to recompute them at every read
    vorticity_fields               :: ZF # stored corner vorticity, `nothing` (a model allocates it) or `InlineVorticity()`

    function CompressibleVectorInvariant{N, FT}(vorticity_scheme::Z,
                                                vorticity_stencil::ZS,
                                                vertical_advection_scheme::V,
                                                kinetic_energy_gradient_scheme::K,
                                                divergence_scheme::D,
                                                vertical_formulation::VF,
                                                vorticity_pairing::P,
                                                centered_vorticity_scheme::C,
                                                core_scheme::CS,
                                                vorticity_deviations::VD = nothing,
                                                vorticity_fields::ZF = nothing) where {N, FT, Z, ZS, V, K, D, VF, P, C, CS, VD, ZF}

        return new{N, FT, Z, ZS, V, K, D, VF, P, C, CS, VD, ZF}(vorticity_scheme,
                                                        vorticity_stencil,
                                                        vertical_advection_scheme,
                                                        kinetic_energy_gradient_scheme,
                                                        divergence_scheme,
                                                        vertical_formulation,
                                                        vorticity_pairing,
                                                        centered_vorticity_scheme,
                                                        core_scheme,
                                                        vorticity_deviations,
                                                        vorticity_fields)
    end
end

const CVI = CompressibleVectorInvariant

# Sub-scheme selection: `EnergyConserving` is the centered, exactly energy-conserving form of each term;
# any other advection scheme reconstructs the term with that scheme (upwind-biased or centered of higher order).
const CenteredVorticity = CVI{<:Any, <:Any, <:EnergyConserving}
const CenteredKineticEnergy = CVI{<:Any, <:Any, <:Any, <:Any, <:Any, <:EnergyConserving}
const ReconstructedKineticEnergy = CVI{<:Any, <:Any, <:Any, <:Any, <:Any, <:AbstractAdvectionScheme}
const GradientUpwindedKineticEnergy = CVI{<:Any, <:Any, <:Any, <:Any, <:Any, <:GradientFormUpwinding}
const CenteredDivergence = CVI{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:EnergyConserving}
const ReconstructedDivergence = CVI{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:AbstractAdvectionScheme}
const SplitCVI = CVI{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:SplitVerticalAdvection}
const UnsplitCVI = CVI{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:UnsplitVerticalAdvection}
const CornerPairedVorticity = CVI{<:Any, <:Any, <:AbstractAdvectionScheme, <:Any, <:Any, <:Any, <:Any, <:Any, <:CornerVorticityPairing}
const UpwindPairedVorticity = CVI{<:Any, <:Any, <:AbstractAdvectionScheme, <:Any, <:Any, <:Any, <:Any, <:Any, <:UpwindVorticityPairing}
const UnpairedVorticity = CVI{<:Any, <:Any, <:AbstractAdvectionScheme, <:Any, <:Any, <:Any, <:Any, <:Any, <:UnpairedVorticityUpwinding}
const StoredDeviationVorticity = Union{UpwindPairedVorticity, UnpairedVorticity}
const AveragedPairedVorticity = CVI{<:Any, <:Any, <:AbstractAdvectionScheme, <:Any, <:Any, <:Any, <:Any, <:Any, <:AveragedVorticityPairing}

# Schemes whose corner vorticity is held in fields: a `NamedTuple` (ζᵛ, ζᵘ), and ζ for the full-vorticity reconstruction
const StoredVorticityCVI = CVI{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:NamedTuple}

"""
$(TYPEDEF)

Marks a [`CompressibleVectorInvariant`](@ref) built with `store_vorticity = false`: a model allocates no
vorticity fields and every kernel recomputes the corner vorticity from the velocities.
"""
struct InlineVorticity end

# How far beyond its own stencil a reconstructed vorticity is read by the pairing: the upwind pairing
# averages the partners' deviations with two-point interpolations (one point), the corner and averaged
# pairings interpolate them with the core scheme (its buffer).
pairing_reach(::UpwindVorticityPairing, core_scheme) = 1  # (both self_part choices)
pairing_reach(::UnpairedVorticityUpwinding, core_scheme) = 1
pairing_reach(pairing, core_scheme) = reconstruction_buffer(core_scheme)
pairing_reach(::Nothing, core_scheme) = 1

# The centered scheme whose stencil is the symmetric part of the linearized reconstruction
centered_counterpart(::EnergyConserving, FT) = nothing
centered_counterpart(::AbstractAdvectionScheme{B}, FT) where B = Centered(FT; order = 2B)

reconstruction_buffer(::EnergyConserving) = 0
reconstruction_buffer(::AbstractAdvectionScheme{B}) where B = B
reconstruction_buffer(g::GradientFormUpwinding) = reconstruction_buffer(g.scheme)

"""
$(TYPEDSIGNATURES)

**Experimental.** On the conformal cubed sphere the error at the cube corners grows with resolution.

Return a vector-invariant momentum advection scheme for the compressible `AtmosphereModel`, which
advects the momentum density `ρ𝐮` with the mass flux `𝐔 = ρ𝐮` of the continuity equation,

```
∂t(ρ𝐮) = 𝐔 × 𝛇 − ρ ∇K − 𝐮 ∇·𝐔,    K = ½|𝐮|²,  𝛇 = ∇ × 𝐮.
```

The planetary vorticity is not part of the scheme: it stays in the model's Coriolis term.
Velocities are the model's own diagnosis `u = ρu / ℑˣρ`, and the discrete kinetic energy
`Σ V ℑρ u² / 2` weighted by the same face densities is exactly conserved by the centered scheme
on any orthogonal grid. The relative vorticity may be reconstructed with an upwind-biased scheme
without doing work on the flow: the reconstructed vorticity enters the `u` and `v` equations
through a symmetric pairing, so upwinding dissipates enstrophy but not energy.

Keyword arguments
=================

- `vorticity_scheme`: Reconstruction of the relative vorticity at the velocity points. Default:
  `EnergyConserving()`, which uses the vorticity at its own (corner) points. Any other advection
  scheme (e.g. `WENO(order=9)`) reconstructs it along the direction of transport, paired symmetrically.

- `vorticity_stencil`: Smoothness stencil of a `WENO` vorticity reconstruction. Default: `VelocityStencil()`.
  `ScaledSelfStencil()` measures the reconstructed vorticity times √Az, and `MomentumStencil()` the
  horizontal momentum.

- `vertical_advection_scheme`: Reconstruction of the vertical flux of horizontal momentum and of the
  horizontal fluxes of vertical momentum. Default: `EnergyConserving()` (centered).

- `kinetic_energy_gradient_scheme`: `EnergyConserving()` (default, the exact discrete gradient of the
  cell kinetic energy), an upwind scheme (reconstruction of the self-transported differences
  `δx(u²/2)`, as `WENOVectorInvariant`), or `GradientFormUpwinding(scheme)` (the gradient of a cell
  kinetic energy reconstructed with `scheme`, which stays curl-free).

- `divergence_scheme`: Reconstruction of the self-transported part of the mass-flux divergence
  (`δx(ρu)` in the `u` equation, and so on). Default: `EnergyConserving()`.

- `vertical_formulation`: `SplitVerticalAdvection()` (default) or `UnsplitVerticalAdvection()`.

- `core_order`: Order (2, 4, …) of the centered interpolation `P` that carries the self-transported
  part of the Lamb term: in the `v` equation the `∂x v` part of the vorticity is interpolated along
  `x` with `P` (and the `Δy u` transport along `y` with `ℑ`), in the `u` equation the `∂y u` part
  along `y` with `P`; the parts that cancel the kinetic energy gradient keep the two-point
  interpolation that the gradient has, so the pairing stays symmetric (energy-exact) and the
  linearization about a sheared flow unchanged (no Hollingsworth instability). Default: 4.

- `store_vorticity`: Whether a model computes the corner vorticity once per tendency evaluation and stores it
  (default `true`) or the kernels recompute it from the velocities at every read. The tendencies are the same.
  `CornerVorticityPairing` and `AveragedVorticityPairing` recompute it in either case.

- `vorticity_pairing`: How a reconstructed vorticity is shared between the `u` and `v` equations:
  `UpwindVorticityPairing()` (default), which is free of the Hollingsworth instability and dissipates
  grid-scale vorticity; `CornerVorticityPairing()`, also Hollingsworth-free but with no dissipation of
  2Δ vorticity; or `AveragedVorticityPairing()`, the pairing of Oceananigans' `EnergyConservingUpwinding`,
  which is Hollingsworth-unstable. All three conserve energy exactly.

Example
=======

```jldoctest
julia> using Breeze

julia> CompressibleVectorInvariant()
CompressibleVectorInvariant (SplitVerticalAdvection)
├── vorticity_scheme: EnergyConserving
├── vertical_advection_scheme: EnergyConserving
├── kinetic_energy_gradient_scheme: EnergyConserving
├── divergence_scheme: EnergyConserving
└── core_scheme: Centered(order=4)
```
"""
function CompressibleVectorInvariant(FT::DataType = Oceananigans.defaults.FloatType;
                                     vorticity_scheme = EnergyConserving(FT),
                                     vorticity_stencil = VelocityStencil(),
                                     vertical_advection_scheme = EnergyConserving(FT),
                                     kinetic_energy_gradient_scheme = EnergyConserving(FT),
                                     divergence_scheme = EnergyConserving(FT),
                                     vertical_formulation = SplitVerticalAdvection(),
                                     vorticity_pairing = UpwindVorticityPairing(),
                                     core_order = 4,
                                     store_vorticity = true)

    core_scheme = Centered(FT; order = core_order)

    if vertical_formulation isa UnsplitVerticalAdvection
        all(s -> s isa EnergyConserving, (vorticity_scheme, vertical_advection_scheme,
                                          kinetic_energy_gradient_scheme, divergence_scheme)) ||
            throw(ArgumentError("UnsplitVerticalAdvection supports only EnergyConserving sub-schemes."))
    end

    # The centered vorticity has nothing to pair but its corner value
    vorticity_pairing = vorticity_scheme isa EnergyConserving ? nothing : vorticity_pairing

    N = max(1,
            reconstruction_buffer(vorticity_scheme) + pairing_reach(vorticity_pairing, core_scheme),
            reconstruction_buffer(kinetic_energy_gradient_scheme) + 1,
            reconstruction_buffer(divergence_scheme) + 1,
            reconstruction_buffer(core_scheme) + 1,
            reconstruction_buffer(vertical_advection_scheme))

    return CompressibleVectorInvariant{N, FT}(vorticity_scheme,
                                              vorticity_stencil,
                                              vertical_advection_scheme,
                                              kinetic_energy_gradient_scheme,
                                              divergence_scheme,
                                              vertical_formulation,
                                              vorticity_pairing,
                                              centered_counterpart(vorticity_scheme, FT),
                                              core_scheme,
                                              nothing,
                                              store_vorticity ? nothing : InlineVorticity())
end

nothing_to_default(user_value; default) = isnothing(user_value) ? default : user_value

"""
$(TYPEDSIGNATURES)

Return a [`CompressibleVectorInvariant`](@ref) scheme whose relative vorticity, vertical fluxes
and mass-flux divergence are reconstructed with weighted essentially non-oscillatory (`WENO`)
schemes of the given orders, while the kinetic energy gradient stays the exact discrete gradient
(`EnergyConserving()`): an upwinded kinetic energy gradient is not curl-free and injects vorticity
wherever the velocities are interpolated rather than integrated, as in the overlap of a Yin-Yang
grid, and the self-upwinded vorticity, vertical fluxes and divergence already damp the grid scale.
`order` sets every order at once; the specific orders override it. Pass `order = nothing` (the
default) to use the defaults 9 for the vorticity and 5 for the other terms, and
`kinetic_energy_gradient_order` to upwind the kinetic energy gradient too. Remaining keyword
arguments are passed to `WENO`.

The grid halo must hold the stencils: `(vorticity_order + 1) ÷ 2 + 1` points horizontally and
`(kinetic_energy_gradient_order + 1) ÷ 2 + 1` points vertically with the defaults, that is a halo
of `(6, 6, 4)`.

Example
=======

```jldoctest
julia> using Breeze

julia> CompressibleWENOVectorInvariant()
CompressibleWENOVectorInvariant{6, Float64}(vorticity_order=9, vertical_order=5)
├── vorticity_scheme: WENO{5, Float64, Nothing}(order=9)
├── vorticity_stencil: Oceananigans.Advection.VelocityStencil
├── vorticity_pairing: UpwindVorticityPairing(self_part=true)
├── vertical_advection_scheme: WENO{3, Float64, Nothing}(order=5)
├── kinetic_energy_gradient_scheme: EnergyConserving
├── divergence_scheme: WENO{3, Float64, Nothing}(order=5)
└── core_scheme: Centered(order=4)
```
"""
function CompressibleWENOVectorInvariant(FT::DataType = Oceananigans.defaults.FloatType;
                                         order = nothing,
                                         vorticity_order = nothing,
                                         vertical_order = nothing,
                                         divergence_order = nothing,
                                         kinetic_energy_gradient_order = nothing,
                                         vorticity_stencil = VelocityStencil(),
                                         vorticity_pairing = UpwindVorticityPairing(),
                                         core_order = 4,
                                         store_vorticity = true,
                                         weno_kw...)

    default_vorticity_order = isnothing(order) ? 9 : order
    default_order = isnothing(order) ? 5 : order

    vorticity_order  = nothing_to_default(vorticity_order; default=default_vorticity_order)
    vertical_order   = nothing_to_default(vertical_order; default=default_order)
    divergence_order = nothing_to_default(divergence_order; default=default_order)

    vorticity_scheme               = WENO(FT; order=vorticity_order, weno_kw...)
    vertical_advection_scheme      = WENO(FT; order=vertical_order, weno_kw...)
    divergence_scheme              = WENO(FT; order=divergence_order, weno_kw...)
    kinetic_energy_gradient_scheme = isnothing(kinetic_energy_gradient_order) ? EnergyConserving(FT) :
                                     WENO(FT; order=kinetic_energy_gradient_order, weno_kw...)

    return CompressibleVectorInvariant(FT; vorticity_scheme, vorticity_stencil, vertical_advection_scheme,
                                       kinetic_energy_gradient_scheme, divergence_scheme, vorticity_pairing, core_order,
                                       store_vorticity)
end

const CompressibleWENOVectorInvariantScheme{N} = CVI{<:Any, <:Any, <:WENO{N}} where N

TimeSteppers.time_discretization(::CVI) = ExplicitTimeDiscretization()

# The vorticity needs one halo point beyond the stencil that reconstructs it; the kinetic energy
# gradient and divergence reconstruct differences of the prognostic fields, which also reach one
# point further than the stencil.
@inline Grids.required_halo_size_x(scheme::CVI{N}) where N = N
@inline Grids.required_halo_size_y(scheme::CVI{N}) where N = N
@inline Grids.required_halo_size_z(scheme::CVI) = max(1,
                                                      reconstruction_buffer(scheme.vertical_advection_scheme),
                                                      reconstruction_buffer(scheme.kinetic_energy_gradient_scheme) + 1,
                                                      reconstruction_buffer(scheme.divergence_scheme) + 1)

Adapt.adapt_structure(to, scheme::CVI{N, FT}) where {N, FT} =
    CompressibleVectorInvariant{N, FT}(Adapt.adapt(to, scheme.vorticity_scheme),
                                       Adapt.adapt(to, scheme.vorticity_stencil),
                                       Adapt.adapt(to, scheme.vertical_advection_scheme),
                                       Adapt.adapt(to, scheme.kinetic_energy_gradient_scheme),
                                       Adapt.adapt(to, scheme.divergence_scheme),
                                       scheme.vertical_formulation,
                                       scheme.vorticity_pairing,
                                       scheme.centered_vorticity_scheme,
                                       scheme.core_scheme,
                                       Adapt.adapt(to, scheme.vorticity_deviations),
                                       Adapt.adapt(to, scheme.vorticity_fields))

Architectures.on_architecture(to, scheme::CVI{N, FT}) where {N, FT} =
    CompressibleVectorInvariant{N, FT}(on_architecture(to, scheme.vorticity_scheme),
                                       on_architecture(to, scheme.vorticity_stencil),
                                       on_architecture(to, scheme.vertical_advection_scheme),
                                       on_architecture(to, scheme.kinetic_energy_gradient_scheme),
                                       on_architecture(to, scheme.divergence_scheme),
                                       scheme.vertical_formulation,
                                       scheme.vorticity_pairing,
                                       scheme.centered_vorticity_scheme,
                                       scheme.core_scheme,
                                       on_architecture(to, scheme.vorticity_deviations),
                                       on_architecture(to, scheme.vorticity_fields))

# The sub-schemes may defer settings (such as WENO weight computation) until the grid is known.
Oceananigans.Advection.materialize_advection(scheme::CVI{N, FT}, grid) where {N, FT} =
    CompressibleVectorInvariant{N, FT}(materialize_advection(scheme.vorticity_scheme, grid),
                                       scheme.vorticity_stencil,
                                       materialize_advection(scheme.vertical_advection_scheme, grid),
                                       materialize_advection(scheme.kinetic_energy_gradient_scheme, grid),
                                       materialize_advection(scheme.divergence_scheme, grid),
                                       scheme.vertical_formulation,
                                       scheme.vorticity_pairing,
                                       scheme.centered_vorticity_scheme,
                                       scheme.core_scheme,
                                       scheme.vorticity_deviations,
                                       scheme.vorticity_fields)

# The scheme has no per-direction order to adapt to a small grid.
Oceananigans.Advection.adapt_advection_order(scheme::CVI, grid::AbstractGrid) = scheme

Base.summary(::CVI{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, VF}) where VF =
    string("CompressibleVectorInvariant (", nameof(VF), ")")

function Base.summary(scheme::CompressibleWENOVectorInvariantScheme{N}) where N
    FT = eltype(scheme.vorticity_scheme)
    H = required_halo_size_x(scheme)
    return string("CompressibleWENOVectorInvariant{$H, $FT}(vorticity_order=", weno_order(scheme.vorticity_scheme),
                  ", vertical_order=", weno_order(scheme.vertical_advection_scheme), ")")
end

function Base.show(io::IO, scheme::CVI)
    print(io, summary(scheme), '\n')
    print(io, "├── vorticity_scheme: ", summary(scheme.vorticity_scheme), '\n')
    if scheme.vorticity_scheme isa WENO
        print(io, "├── vorticity_stencil: ", summary(scheme.vorticity_stencil), '\n')
    end
    if !(scheme.vorticity_scheme isa EnergyConserving)
        print(io, "├── vorticity_pairing: ", summary(scheme.vorticity_pairing), '\n')
    end
    print(io, "├── vertical_advection_scheme: ", summary(scheme.vertical_advection_scheme), '\n')
    print(io, "├── kinetic_energy_gradient_scheme: ", summary(scheme.kinetic_energy_gradient_scheme), '\n')
    print(io, "├── divergence_scheme: ", summary(scheme.divergence_scheme), '\n')
    print(io, "└── core_scheme: ", summary(scheme.core_scheme))
end

#####
##### Building blocks
#####
##### Locations follow the C-grid: ρ at ccc; ρu, u at fcc; ρv, v at cfc; ρw, w at ccf.
##### Face densities are those of the model's velocity diagnosis, ρᵘ = ℑˣρ, so ρᵘ u = ρu exactly.
##### Mass fluxes through the cell faces are U = Ax ρu, V = Ay ρv, W = Az ρw, as in continuity.
#####

# Volume-weighted kinetic energies of the faces, 2 V_face K_face
@inline Vu²ᶠᶜᶜ(i, j, k, grid, u) = @inbounds Vᶠᶜᶜ(i, j, k, grid) * u[i, j, k]^2
@inline Vv²ᶜᶠᶜ(i, j, k, grid, v) = @inbounds Vᶜᶠᶜ(i, j, k, grid) * v[i, j, k]^2
@inline Vw²ᶜᶜᶠ(i, j, k, grid, w) = @inbounds Vᶜᶜᶠ(i, j, k, grid) * w[i, j, k]^2

# The centered interpolation P of the core (`Centered(order=core_order)`) and its transpose: ᶠᵃᵃ from
# ᶜᵃᵃ and back with the same symmetric coefficients, so that Σ a P(b) = Σ b Pᵀ(a) exactly away from walls.
@inline Pxᶠᵃᵃ(i, j, k, grid, scheme, f, args...) = symmetric_interpolate_xᶠᶠᶜ(i, j, k, grid, scheme.core_scheme, f, args...)
@inline Pxᶜᵃᵃ(i, j, k, grid, scheme, f, args...) = symmetric_interpolate_xᶜᶠᶜ(i, j, k, grid, scheme.core_scheme, f, args...)
@inline Pyᵃᶠᵃ(i, j, k, grid, scheme, f, args...) = symmetric_interpolate_yᶠᶠᶜ(i, j, k, grid, scheme.core_scheme, f, args...)
@inline Pyᵃᶜᵃ(i, j, k, grid, scheme, f, args...) = symmetric_interpolate_yᶠᶜᶜ(i, j, k, grid, scheme.core_scheme, f, args...)

# On the cubed sphere the wide centered interpolation reads across panel corners next to a vertex, where the
# pairing then does work. `P` is written as the two-point mean `M` plus antisymmetric differences of first
# differences, (P b)ₚ = M bₚ + Σₖ eₖ (αₚ₊ₖ dₚ₊ₖ - αₚ₋ₖ dₚ₋ₖ), whose weight α is defined at the velocity
# points. `Pᵀ` is its exact transpose for any α, so the pairing stays symmetric, and both preserve constants.
# With α = 1 they are the centered interpolation of order 2n. α is 0 within n-1 cells of a vertex (where the
# stencils would read a corner) and 1 elsewhere. At that switch the error eₖ Δα d is first order, in a few cells
# around each vertex; everywhere else the interpolation has order 2n. (Ramps of α were tried: over four cells the
# vertex error is still larger than that of the two-point mean, and over a fixed fraction of the panel the high
# order is lost in all of it.)
const WideCore = Union{Centered{2}, Centered{3}, Centered{4}}
const CubeGrid = ConformalCubedSpherePanelGridOfSomeKind

@inline core_weights(::Centered{2}, FT) = (FT(-1/16),)
@inline core_weights(::Centered{3}, FT) = (FT(-22/256), FT(3/256))
@inline core_weights(::Centered{4}, FT) = (FT(-201/2048), FT(44/2048), FT(-5/2048))

# Twice the position of a velocity point in cell units from the southwest corner of its panel
@inline α_vpoint(i, j, grid, n) = vertex_taper(2i - 1, 2j - 2, grid, n)
@inline α_upoint(i, j, grid, n) = vertex_taper(2i - 2, 2j - 1, grid, n)

# `X`, `Y`: twice the position; `d`: twice the Chebyshev distance to the nearest vertex
@inline vertex_taper(X, Y, grid, n) = max(min(X, 2 * grid.Nx - X), min(Y, 2 * grid.Ny - Y)) > 2n

# corners (Face) → velocity points (Center) along the direction, α at the targets
for (name, weight, di, dj) in ((:Pxᶜᵃᵃ, :α_vpoint, 1, 0), (:Pyᵃᶜᵃ, :α_upoint, 0, 1))
    @eval @inline function $name(i, j, k, grid::CubeGrid, scheme::CVI{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:WideCore}, f, args...)
        e = core_weights(scheme.core_scheme, eltype(grid))
        P = (f(i, j, k, grid, args...) + f(i+$di, j+$dj, k, grid, args...)) / 2
        for m in 1:length(e)
            ip, jp, im, jm = i + m * $di, j + m * $dj, i - m * $di, j - m * $dj
            d⁺ = f(ip+$di, jp+$dj, k, grid, args...) - f(ip, jp, k, grid, args...)
            d⁻ = f(im+$di, jm+$dj, k, grid, args...) - f(im, jm, k, grid, args...)
            P += e[m] * ($weight(ip, jp, grid, length(e)) * d⁺ - $weight(im, jm, grid, length(e)) * d⁻)
        end
        return P
    end
end

# velocity points (Center) → corners (Face) along the direction, α at the sources
for (name, weight, di, dj) in ((:Pxᶠᵃᵃ, :α_vpoint, 1, 0), (:Pyᵃᶠᵃ, :α_upoint, 0, 1))
    @eval @inline function $name(i, j, k, grid::CubeGrid, scheme::CVI{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:WideCore}, f, args...)
        e = core_weights(scheme.core_scheme, eltype(grid))
        i⁻, j⁻ = i - $di, j - $dj
        P = (f(i⁻, j⁻, k, grid, args...) + f(i, j, k, grid, args...)) / 2
        for m in 1:length(e)
            δ⁻ = f(i⁻ - m * $di, j⁻ - m * $dj, k, grid, args...) - f(i⁻ + m * $di, j⁻ + m * $dj, k, grid, args...)
            δ⁺ = f(i - m * $di, j - m * $dj, k, grid, args...) - f(i + m * $di, j + m * $dj, k, grid, args...)
            P += e[m] * ($weight(i⁻, j⁻, grid, length(e)) * δ⁻ - $weight(i, j, grid, length(e)) * δ⁺)
        end
        return P
    end
end

# Kinetic energy of the cell: the volume-weighted average of the kinetic energies of its faces, the
# weighting under which the face-density-weighted kinetic energy Σ V ℑρ u²/2 responds to the
# continuity equation as Σ V ρₜ K. On a uniform grid this is ½(ℑˣu² + ℑʸv² + ℑᶻw²).
# (The kinetic energy must keep the two-point interpolation of the velocity diagnosis: the divergence
# term u ℑˣ(∇·ρ𝐮) cancels u ℑˣ(∂tρ) in the velocity equation only with ℑˣ, and the energy identity then
# pins K to ℑˣ(V u²)/2V. A higher-order K would need a higher-order divergence weighting, whose mismatch
# with continuity couples through the Coriolis force into a grid-scale instability.)
@inline u_kinetic_energyᶜᶜᶜ(i, j, k, grid, scheme, u, v) = ℑxᶜᵃᵃ(i, j, k, grid, Vu²ᶠᶜᶜ, u) / (2 * Vᶜᶜᶜ(i, j, k, grid))
@inline v_kinetic_energyᶜᶜᶜ(i, j, k, grid, scheme, u, v) = ℑyᵃᶜᵃ(i, j, k, grid, Vv²ᶜᶠᶜ, v) / (2 * Vᶜᶜᶜ(i, j, k, grid))
@inline w_kinetic_energyᶜᶜᶜ(i, j, k, grid, w) = ℑzᵃᵃᶜ(i, j, k, grid, Vw²ᶜᶜᶠ, w) / (2 * Vᶜᶜᶜ(i, j, k, grid))

@inline horizontal_kinetic_energyᶜᶜᶜ(i, j, k, grid, scheme, u, v) =
    u_kinetic_energyᶜᶜᶜ(i, j, k, grid, scheme, u, v) + v_kinetic_energyᶜᶜᶜ(i, j, k, grid, scheme, u, v)

# The kinetic energy whose gradient the horizontal momentum equations carry
@inline kinetic_energyᶜᶜᶜ(i, j, k, grid, ::SplitVerticalAdvection, scheme, u, v, w) =
    horizontal_kinetic_energyᶜᶜᶜ(i, j, k, grid, scheme, u, v)

@inline kinetic_energyᶜᶜᶜ(i, j, k, grid, ::UnsplitVerticalAdvection, scheme, u, v, w) =
    horizontal_kinetic_energyᶜᶜᶜ(i, j, k, grid, scheme, u, v) + w_kinetic_energyᶜᶜᶜ(i, j, k, grid, w)

# Mass-flux divergences per unit volume, formed from the same face fluxes as continuity, and the
# smoothness of the horizontal divergence that biases their reconstruction
@inline mass_flux_divergence_smoothness(i, j, k, grid, ρu, ρv, ρw) = divergence_smoothness(i, j, k, grid, ρu, ρv)

@inline x_mass_flux_divergenceᶜᶜᶜ(i, j, k, grid, ρu, ρv, ρw) = δxᶜᶜᶜ(i, j, k, grid, Ax_qᶠᶜᶜ, ρu) / Vᶜᶜᶜ(i, j, k, grid)
@inline y_mass_flux_divergenceᶜᶜᶜ(i, j, k, grid, ρu, ρv, ρw) = δyᶜᶜᶜ(i, j, k, grid, Ay_qᶜᶠᶜ, ρv) / Vᶜᶜᶜ(i, j, k, grid)
@inline z_mass_flux_divergenceᶜᶜᶜ(i, j, k, grid, ρu, ρv, ρw) = δzᶜᶜᶜ(i, j, k, grid, Az_qᶜᶜᶠ, ρw) / Vᶜᶜᶜ(i, j, k, grid)

@inline mass_flux_divergenceᶜᶜᶜ(i, j, k, grid, ::SplitVerticalAdvection, ρu, ρv, ρw) = div_xyᶜᶜᶜ(i, j, k, grid, ρu, ρv)
@inline mass_flux_divergenceᶜᶜᶜ(i, j, k, grid, ::UnsplitVerticalAdvection, ρu, ρv, ρw) = divᶜᶜᶜ(i, j, k, grid, ρu, ρv, ρw)

# The parts of the divergence that are not self-transported in each equation
@inline x_cross_divergenceᶜᶜᶜ(i, j, k, grid, ::SplitVerticalAdvection, ρu, ρv, ρw) = y_mass_flux_divergenceᶜᶜᶜ(i, j, k, grid, ρu, ρv, ρw)
@inline y_cross_divergenceᶜᶜᶜ(i, j, k, grid, ::SplitVerticalAdvection, ρu, ρv, ρw) = x_mass_flux_divergenceᶜᶜᶜ(i, j, k, grid, ρu, ρv, ρw)
@inline z_cross_divergenceᶜᶜᶜ(i, j, k, grid, ::SplitVerticalAdvection, ρu, ρv, ρw) = zero(grid)

# Velocity-sign proxies for the transport direction of the vorticity at the velocity points
@inline ℑxy_Δx_vᶠᶜᶜ(i, j, k, grid, v) = ℑxᶠᵃᵃ(i, j, k, grid, ℑyᵃᶜᵃ, Δx_qᶜᶠᶜ, v)
@inline ℑxy_Δy_uᶜᶠᶜ(i, j, k, grid, u) = ℑyᵃᶠᵃ(i, j, k, grid, ℑxᶜᵃᵃ, Δy_qᶠᶜᶜ, u)

# The density of a vorticity pairing: the density at the corner the paired u and v points share
@inline ρζᶠᶠᶜ(i, j, k, grid, ρ, u, v) = vertex_densityᶠᶠᶜ(i, j, k, grid, ρ) * ζ₃ᶠᶠᶜ(i, j, k, grid, u, v)

#####
##### Horizontal Lamb term, V ζ in the u equation and −U ζ in the v equation
#####
##### Each u point is paired with the four v points around it (and vice versa) through the corner
##### they share, with the pair coefficient ¼ Ax Δx ρ_corner (ζ) — symmetric in the pair since
##### Axᶠᶜᶜ Δxᶜᶠᶜ = Ayᶜᶠᶜ Δyᶠᶜᶜ — so that Σ V u Lᵘ + Σ V v Lᵛ = 0 exactly. The centered form uses the
##### corner vorticity itself; the reconstructed form gives the pair the mean of the vorticity
##### reconstructed at the u point along y (biased by v) and at the v point along x (biased by u).
#####

# The corner vorticity split into its two parts, ζ = ζᵛ − ζᵘ with ζᵛ = δx(Δy v)/Az and ζᵘ = δy(Δx u)/Az.
# In the v equation ζᵛ carries the self-advection −U ∂x v and is interpolated along x with the core
# scheme P, while ζᵘ, which cancels the kinetic energy gradient −∂y K, keeps the two-point ℑˣ that K
# has; in the u equation the roles swap. The transposes on the other side of each pair keep the
# pairing symmetric: the pair (u, v) through corner q weighs ζᵛ_q by [P_x]_{q,v}[ℑʸ]_{q,u} and ζᵘ_q by
# [ℑˣ]_{q,v}[P_y]_{q,u} on both sides.
@inline ζᵘᶠᶠᶜ(i, j, k, grid, u, v) = δyᶠᶠᶜ(i, j, k, grid, Δx_qᶠᶜᶜ, u) * Az⁻¹ᶠᶠᶜ(i, j, k, grid)

# The corner correction a pairing adds to the corner vorticity (none for the upwind pairing, whose
# corrections sit at the velocity points)
@inline corner_correctionᶠᶠᶜ(i, j, k, grid, scheme, u, v) = zero(grid)

#####
##### Cube vertices of the conformal cubed sphere
#####
##### Three cells meet at a cube vertex. Both Lamb partners of all three edges must take the same density,
##### vorticity and absence of deviation there, or their work does not cancel. The nested two-point
##### interpolation of the density gives each panel a different value, so the mean of the three cells is
##### used; the vorticity is the full three-edge circulation, which does not split into ∂x v and ∂y u; and
##### the transverse transport is the two-point centered one. Ordinary vertices are unchanged.
##### The outer interpolation must be two-point too, so only `core_order = 2` conserves energy on the cube.
#####

@inline at_cube_vertex(i, j, grid) = false
@inline at_cube_vertex(i, j, grid::ConformalCubedSpherePanelGridOfSomeKind) =
    ((i == 1) | (i == grid.Nx+1)) & ((j == 1) | (j == grid.Ny+1))

@inline vertex_densityᶠᶠᶜ(i, j, k, grid, ρ) = ℑxyᶠᶠᵃ(i, j, k, grid, ρ)

@inline function vertex_densityᶠᶠᶜ(i, j, k, grid::ConformalCubedSpherePanelGridOfSomeKind, ρ)
    # the owned cell next to the vertex and its neighbors across the two panel edges
    i₀ = ifelse(i == 1, 1, grid.Nx)
    j₀ = ifelse(j == 1, 1, grid.Ny)
    iˣ = ifelse(i == 1, 0, grid.Nx+1)
    jʸ = ifelse(j == 1, 0, grid.Ny+1)
    ρᵛ = @inbounds (ρ[i₀, j₀, k] + ρ[iˣ, j₀, k] + ρ[i₀, jʸ, k]) / 3
    return ifelse(at_cube_vertex(i, j, grid), ρᵛ, ℑxyᶠᶠᵃ(i, j, k, grid, ρ))
end

# The two parts ∂x v and ∂y u of the centered corner vorticity, ζ = ζᵛ - ζᵘ. At a cube vertex the
# first holds the whole circulation and the second is zero.
# With the corner vorticity stored the two parts are read from their fields. The cube-vertex values are written
# into them once per tendency evaluation (see `set_vertex_vorticity!`), so the reads need no branch.
@inline core_ζᵛᶠᶠᶜ(i, j, k, grid, scheme::StoredVorticityCVI, u, v) = @inbounds scheme.vorticity_fields.ζᵛ[i, j, k]
@inline core_ζᵘᶠᶠᶜ(i, j, k, grid, scheme::StoredVorticityCVI, u, v) = @inbounds scheme.vorticity_fields.ζᵘ[i, j, k]

@inline core_ζᵛᶠᶠᶜ(i, j, k, grid, scheme, u, v) =
    ifelse(at_cube_vertex(i, j, grid), ζ₃ᶠᶠᶜ(i, j, k, grid, u, v), ζᵛᶠᶠᶜ(i, j, k, grid, u, v))

@inline core_ζᵘᶠᶠᶜ(i, j, k, grid, scheme, u, v) =
    ifelse(at_cube_vertex(i, j, grid), zero(grid),
           ζᵘᶠᶠᶜ(i, j, k, grid, u, v) - corner_correctionᶠᶠᶜ(i, j, k, grid, scheme, u, v))

# Two-point means to a corner of the pairing. On a cube panel they take the panel's own values and its filled
# halo, everywhere: the panel interpolation operators apply a halo-corner rule that reads rows and columns with
# swapped indices, which is the wrong value at the eastern vertices (i = Nx+1, j = 1 or Ny+1), where the pairs
# would do work, and which makes every point of a distributed array read across the panel, since both sides of
# the rule's `ifelse` are evaluated. At all other corners the two are the same expression.
@inline corner_ℑxᶠᵃᵃ(i, j, k, grid, f, args...) = ℑxᶠᵃᵃ(i, j, k, grid, f, args...)
@inline corner_ℑyᵃᶠᵃ(i, j, k, grid, f, args...) = ℑyᵃᶠᵃ(i, j, k, grid, f, args...)

@inline corner_ℑxᶠᵃᵃ(i, j, k, grid::ConformalCubedSpherePanelGridOfSomeKind, f::F, args...) where {F<:Function} =
    (f(i-1, j, k, grid, args...) + f(i, j, k, grid, args...)) / 2

@inline corner_ℑyᵃᶠᵃ(i, j, k, grid::ConformalCubedSpherePanelGridOfSomeKind, f::F, args...) where {F<:Function} =
    (f(i, j-1, k, grid, args...) + f(i, j, k, grid, args...)) / 2

@inline value_at(i, j, k, grid, c) = @inbounds c[i, j, k]
@inline value_at(i, j, k, grid, c::Number) = c

@inline core_Px_Δx_vᶠᶠᶜ(i, j, k, grid, scheme, v) =
    ifelse(at_cube_vertex(i, j, grid), corner_ℑxᶠᵃᵃ(i, j, k, grid, Δx_qᶜᶠᶜ, v), Pxᶠᵃᵃ(i, j, k, grid, scheme, Δx_qᶜᶠᶜ, v))

@inline core_Py_Δy_uᶠᶠᶜ(i, j, k, grid, scheme, u) =
    ifelse(at_cube_vertex(i, j, grid), corner_ℑyᵃᶠᵃ(i, j, k, grid, Δy_qᶠᶜᶜ, u), Pyᵃᶠᵃ(i, j, k, grid, scheme, Δy_qᶠᶜᶜ, u))

@inline ρζᵛ_Px_Δx_vᶠᶠᶜ(i, j, k, grid, scheme, ρ, u, v) =
    vertex_densityᶠᶠᶜ(i, j, k, grid, ρ) * core_ζᵛᶠᶠᶜ(i, j, k, grid, scheme, u, v) * core_Px_Δx_vᶠᶠᶜ(i, j, k, grid, scheme, v)

@inline ρζᵘ_ℑx_Δx_vᶠᶠᶜ(i, j, k, grid, scheme, ρ, u, v) =
    vertex_densityᶠᶠᶜ(i, j, k, grid, ρ) * core_ζᵘᶠᶠᶜ(i, j, k, grid, scheme, u, v) * corner_ℑxᶠᵃᵃ(i, j, k, grid, Δx_qᶜᶠᶜ, v)

@inline ρζᵘ_Py_Δy_uᶠᶠᶜ(i, j, k, grid, scheme, ρ, u, v) =
    vertex_densityᶠᶠᶜ(i, j, k, grid, ρ) * core_ζᵘᶠᶠᶜ(i, j, k, grid, scheme, u, v) * core_Py_Δy_uᶠᶠᶜ(i, j, k, grid, scheme, u)

@inline ρζᵛ_ℑy_Δy_uᶠᶠᶜ(i, j, k, grid, scheme, ρ, u, v) =
    vertex_densityᶠᶠᶜ(i, j, k, grid, ρ) * core_ζᵛᶠᶠᶜ(i, j, k, grid, scheme, u, v) * corner_ℑyᵃᶠᵃ(i, j, k, grid, Δy_qᶠᶜᶜ, u)

@inline x_lamb_term(i, j, k, grid, scheme::CVI, ρ, u, v) =
    + Axᶠᶜᶜ(i, j, k, grid) * V⁻¹ᶠᶜᶜ(i, j, k, grid) * (ℑyᵃᶜᵃ(i, j, k, grid, ρζᵛ_Px_Δx_vᶠᶠᶜ, scheme, ρ, u, v) -
                                                    Pyᵃᶜᵃ(i, j, k, grid, scheme, ρζᵘ_ℑx_Δx_vᶠᶠᶜ, scheme, ρ, u, v))

@inline y_lamb_term(i, j, k, grid, scheme::CVI, ρ, u, v) =
    - Ayᶜᶠᶜ(i, j, k, grid) * V⁻¹ᶜᶠᶜ(i, j, k, grid) * (Pxᶜᵃᵃ(i, j, k, grid, scheme, ρζᵛ_ℑy_Δy_uᶠᶠᶜ, scheme, ρ, u, v) -
                                                    ℑxᶜᵃᵃ(i, j, k, grid, ρζᵘ_Py_Δy_uᶠᶠᶜ, scheme, ρ, u, v))

# The vorticity a reconstruction acts on: the full vorticity, or (self-part upwind pairing) the part of it
# that the equation advects itself, ∂x v along x for the v equation and −∂y u along y for the u equation
@inline negative_ζᵘᶠᶠᶜ(i, j, k, grid, u, v) = - δyᶠᶠᶜ(i, j, k, grid, Δx_qᶠᶜᶜ, u) * Az⁻¹ᶠᶠᶜ(i, j, k, grid)
@inline ζᵛᶠᶠᶜ(i, j, k, grid, u, v) = δxᶠᶠᶜ(i, j, k, grid, Δy_qᶜᶠᶜ, v) * Az⁻¹ᶠᶠᶜ(i, j, k, grid)

x_reconstructed_vorticity(scheme) = ζ₃ᶠᶠᶜ
y_reconstructed_vorticity(scheme) = ζ₃ᶠᶠᶜ
const SelfPartVorticity = CVI{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Union{UpwindVorticityPairing{true}, UnpairedVorticityUpwinding{true}}}
x_reconstructed_vorticity(::SelfPartVorticity) = ζᵛᶠᶠᶜ
y_reconstructed_vorticity(::SelfPartVorticity) = negative_ζᵘᶠᶠᶜ

# The same quantities read from the stored fields
const StoredSelfPartVorticity = CVI{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Union{UpwindVorticityPairing{true}, UnpairedVorticityUpwinding{true}}, <:Any, <:Any, <:Any, <:NamedTuple}
x_reconstructed_vorticity(s::StoredVorticityCVI) = StoredCornerVorticity{:ζ, 1}(s.vorticity_fields.ζ)
y_reconstructed_vorticity(s::StoredVorticityCVI) = StoredCornerVorticity{:ζ, 1}(s.vorticity_fields.ζ)
x_reconstructed_vorticity(s::StoredSelfPartVorticity) = StoredCornerVorticity{:ζᵛ, 1}(s.vorticity_fields.ζᵛ)
y_reconstructed_vorticity(s::StoredSelfPartVorticity) = StoredCornerVorticity{:ζᵘ, -1}(s.vorticity_fields.ζᵘ)

"""
$(TYPEDEF)

Smoothness stencil of a `WENO` vorticity reconstruction that measures the smoothness of the reconstructed
vorticity itself times the grid length √Az, a velocity jump. Scaling by the grid length leaves the weights of
`DefaultStencil` unchanged where the regularization ϵ of the smoothness indicators is negligible, but brings
the indicators of vorticities of order 10⁻⁴ s⁻¹, whose squared differences fall below ϵ, back above it.
"""
struct ScaledSelfStencil end

Base.summary(::ScaledSelfStencil) = "ScaledSelfStencil"

@inline scaled_ζ₃ᶠᶠᶜ(i, j, k, grid, u, v) = ζ₃ᶠᶠᶜ(i, j, k, grid, u, v) * sqrt(1 / Az⁻¹ᶠᶠᶜ(i, j, k, grid))
@inline scaled_ζᵛᶠᶠᶜ(i, j, k, grid, u, v) = ζᵛᶠᶠᶜ(i, j, k, grid, u, v) * sqrt(1 / Az⁻¹ᶠᶠᶜ(i, j, k, grid))
@inline scaled_negative_ζᵘᶠᶠᶜ(i, j, k, grid, u, v) = negative_ζᵘᶠᶠᶜ(i, j, k, grid, u, v) * sqrt(1 / Az⁻¹ᶠᶠᶜ(i, j, k, grid))

@inline smoothness_stencil(stencil, ψ) = stencil
@inline smoothness_stencil(::ScaledSelfStencil, ::typeof(ζ₃ᶠᶠᶜ)) = FunctionStencil(scaled_ζ₃ᶠᶠᶜ)
@inline smoothness_stencil(::ScaledSelfStencil, ::typeof(ζᵛᶠᶠᶜ)) = FunctionStencil(scaled_ζᵛᶠᶠᶜ)
@inline smoothness_stencil(::ScaledSelfStencil, ::typeof(negative_ζᵘᶠᶠᶜ)) = FunctionStencil(scaled_negative_ζᵘᶠᶠᶜ)

struct ScaledCornerVorticity{F} <: Function
    ψ :: F
end
@inline (s::ScaledCornerVorticity)(i, j, k, grid, args...) = s.ψ(i, j, k, grid, args...) * sqrt(1 / Az⁻¹ᶠᶠᶜ(i, j, k, grid))
Adapt.adapt_structure(to, s::ScaledCornerVorticity) = ScaledCornerVorticity(Adapt.adapt(to, s.ψ))
@inline smoothness_stencil(::ScaledSelfStencil, ψ::StoredCornerVorticity) = FunctionStencil(ScaledCornerVorticity(ψ))

"""
$(TYPEDEF)

Smoothness stencil of a `WENO` vorticity reconstruction that measures the smoothness of the horizontal
momentum (ρu, ρv), as `VelocityStencil` measures that of the velocities. It needs the stored deviations of
`UpwindVorticityPairing` (the model supplies the momentum when it stores them); without them, as in a scheme
materialized outside a model, it falls back to `VelocityStencil()`.
"""
struct MomentumStencil end

Base.summary(::MomentumStencil) = "MomentumStencil"

# Without the stored deviations the momentum is not at hand, and the velocity smoothness is used instead
@inline smoothness_stencil(::MomentumStencil, ψ) = VelocityStencil()

# The reconstructed vorticity as a function of (ρu, ρv, u, v), for the momentum smoothness stencil
@inline ζ₃_momentum_argsᶠᶠᶜ(i, j, k, grid, ρu, ρv, u, v) = ζ₃ᶠᶠᶜ(i, j, k, grid, u, v)
@inline ζᵛ_momentum_argsᶠᶠᶜ(i, j, k, grid, ρu, ρv, u, v) = ζᵛᶠᶠᶜ(i, j, k, grid, u, v)
@inline negative_ζᵘ_momentum_argsᶠᶠᶜ(i, j, k, grid, ρu, ρv, u, v) = negative_ζᵘᶠᶠᶜ(i, j, k, grid, u, v)

@inline with_momentum_args(::typeof(ζ₃ᶠᶠᶜ)) = ζ₃_momentum_argsᶠᶠᶜ
@inline with_momentum_args(::typeof(ζᵛᶠᶠᶜ)) = ζᵛ_momentum_argsᶠᶠᶜ
@inline with_momentum_args(::typeof(negative_ζᵘᶠᶠᶜ)) = negative_ζᵘ_momentum_argsᶠᶠᶜ

#####
##### The transport that biases a reconstruction, and the upwind pairing where it changes sign
#####
##### In the upwind pairing the deviation at a u point multiplies the transports `ℑx(Δx v)` of the two corners
##### it pairs through, weighted by `wʸ`, and none at a cube vertex. The bias takes the sign of the same weighted
##### mean, not of the four-point mean: the two differ where the weights differ, and next to a cube vertex,
##### where only one corner counts.
#####
##### A consistent sign is not enough for a continuous tendency: the pairing hands the deviation of a point to
##### the equations of its partners with the point's *own* velocity, which need not vanish with the transport.
##### The deviation itself is therefore multiplied by `m² / (m² + (u₀ Δ)²)`, which vanishes (with its slope)
##### where the transport `m` does, so that the side taken there does not matter. Any factor that both partners
##### share leaves the work of the pairing unchanged.
#####

# u₀ (m s⁻¹): transports slower than this are barely upwinded
const deviation_velocity_scale = 0.1

@inline y_bias_transportᶠᶜᶜ(i, j, k, grid, scheme, u, v) = ℑxy_Δx_vᶠᶜᶜ(i, j, k, grid, v)
@inline x_bias_transportᶜᶠᶜ(i, j, k, grid, scheme, u, v) = ℑxy_Δy_uᶜᶠᶜ(i, j, k, grid, u)

@inline function y_bias_transportᶠᶜᶜ(i, j, k, grid, scheme::StoredDeviationVorticity, u, v)
    w⁻ = !at_cube_vertex(i, j,   grid) * y_deviation_weightᶠᶠᶜ(i, j,   k, grid, u, v)
    w⁺ = !at_cube_vertex(i, j+1, grid) * y_deviation_weightᶠᶠᶜ(i, j+1, k, grid, u, v)
    m⁻ = corner_ℑxᶠᵃᵃ(i, j,   k, grid, Δx_qᶜᶠᶜ, v)
    m⁺ = corner_ℑxᶠᵃᵃ(i, j+1, k, grid, Δx_qᶜᶠᶜ, v)
    return (w⁻ * m⁻ + w⁺ * m⁺) / (w⁻ + w⁺)
end

@inline function x_bias_transportᶜᶠᶜ(i, j, k, grid, scheme::StoredDeviationVorticity, u, v)
    w⁻ = !at_cube_vertex(i,   j, grid) * x_deviation_weightᶠᶠᶜ(i,   j, k, grid, u, v)
    w⁺ = !at_cube_vertex(i+1, j, grid) * x_deviation_weightᶠᶠᶜ(i+1, j, k, grid, u, v)
    m⁻ = corner_ℑyᵃᶠᵃ(i,   j, k, grid, Δy_qᶠᶜᶜ, u)
    m⁺ = corner_ℑyᵃᶠᵃ(i+1, j, k, grid, Δy_qᶠᶜᶜ, u)
    return (w⁻ * m⁻ + w⁺ * m⁺) / (w⁻ + w⁺)
end

@inline function transport_taper(m, m₀)
    m² = m^2
    return m² / (m² + m₀^2)
end

@inline y_deviation_taperᶠᶜᶜ(i, j, k, grid, scheme, u, v) = one(grid)
@inline x_deviation_taperᶜᶠᶜ(i, j, k, grid, scheme, u, v) = one(grid)

@inline function y_deviation_taperᶠᶜᶜ(i, j, k, grid, scheme::StoredDeviationVorticity, u, v)
    m = y_bias_transportᶠᶜᶜ(i, j, k, grid, scheme, u, v)
    return transport_taper(m, convert(eltype(grid), deviation_velocity_scale) * Δxᶠᶜᶜ(i, j, k, grid))
end

@inline function x_deviation_taperᶜᶠᶜ(i, j, k, grid, scheme::StoredDeviationVorticity, u, v)
    m = x_bias_transportᶜᶠᶜ(i, j, k, grid, scheme, u, v)
    return transport_taper(m, convert(eltype(grid), deviation_velocity_scale) * Δyᶜᶠᶜ(i, j, k, grid))
end

struct MomentumArgsVorticity{F} <: Function
    ψ :: F
end
@inline (s::MomentumArgsVorticity)(i, j, k, grid, ρu, ρv, u, v) = s.ψ(i, j, k, grid, u, v)
Adapt.adapt_structure(to, s::MomentumArgsVorticity) = MomentumArgsVorticity(Adapt.adapt(to, s.ψ))
@inline with_momentum_args(ψ::StoredCornerVorticity) = MomentumArgsVorticity(ψ)

@inline reconstructed_vorticityᶠᶜᶜ(i, j, k, grid, scheme, u, v, momentum) =
    stencil_reconstructed_vorticityᶠᶜᶜ(i, j, k, grid, scheme, scheme.vorticity_stencil, u, v, momentum)

@inline reconstructed_vorticityᶜᶠᶜ(i, j, k, grid, scheme, u, v, momentum) =
    stencil_reconstructed_vorticityᶜᶠᶜ(i, j, k, grid, scheme, scheme.vorticity_stencil, u, v, momentum)

@inline stencil_reconstructed_vorticityᶠᶜᶜ(i, j, k, grid, scheme, stencil, u, v, momentum) = reconstructed_vorticityᶠᶜᶜ(i, j, k, grid, scheme, u, v)
@inline stencil_reconstructed_vorticityᶜᶠᶜ(i, j, k, grid, scheme, stencil, u, v, momentum) = reconstructed_vorticityᶜᶠᶜ(i, j, k, grid, scheme, u, v)

@inline function stencil_reconstructed_vorticityᶠᶜᶜ(i, j, k, grid, scheme, ::MomentumStencil, u, v, momentum)
    v̂ = y_bias_transportᶠᶜᶜ(i, j, k, grid, scheme, u, v)
    ψ = with_momentum_args(y_reconstructed_vorticity(scheme))
    return biased_interpolate_yᶠᶜᶜ(i, j, k, grid, scheme.vorticity_scheme, bias(v̂), ψ, VelocityStencil(), momentum.ρu, momentum.ρv, u, v)
end

@inline function stencil_reconstructed_vorticityᶜᶠᶜ(i, j, k, grid, scheme, ::MomentumStencil, u, v, momentum)
    û = x_bias_transportᶜᶠᶜ(i, j, k, grid, scheme, u, v)
    ψ = with_momentum_args(x_reconstructed_vorticity(scheme))
    return biased_interpolate_xᶜᶠᶜ(i, j, k, grid, scheme.vorticity_scheme, bias(û), ψ, VelocityStencil(), momentum.ρu, momentum.ρv, u, v)
end

@inline function reconstructed_vorticityᶠᶜᶜ(i, j, k, grid, scheme, u, v)
    v̂ = y_bias_transportᶠᶜᶜ(i, j, k, grid, scheme, u, v)
    ψ = y_reconstructed_vorticity(scheme)
    return biased_interpolate_yᶠᶜᶜ(i, j, k, grid, scheme.vorticity_scheme, bias(v̂), ψ, smoothness_stencil(scheme.vorticity_stencil, ψ), u, v)
end

@inline function reconstructed_vorticityᶜᶠᶜ(i, j, k, grid, scheme, u, v)
    û = x_bias_transportᶜᶠᶜ(i, j, k, grid, scheme, u, v)
    ψ = x_reconstructed_vorticity(scheme)
    return biased_interpolate_xᶜᶠᶜ(i, j, k, grid, scheme.vorticity_scheme, bias(û), ψ, smoothness_stencil(scheme.vorticity_stencil, ψ), u, v)
end

@inline ρ_ℑx_Δx_vᶠᶠᶜ(i, j, k, grid, scheme, ρ, v) = vertex_densityᶠᶠᶜ(i, j, k, grid, ρ) * Pxᶠᵃᵃ(i, j, k, grid, scheme, Δx_qᶜᶠᶜ, v)
@inline ρ_ℑy_Δy_uᶠᶠᶜ(i, j, k, grid, scheme, ρ, u) = vertex_densityᶠᶠᶜ(i, j, k, grid, ρ) * Pyᵃᶠᵃ(i, j, k, grid, scheme, Δy_qᶠᶜᶜ, u)

# The reconstructed vorticity is read at the nearest interior point beyond a wall (see `interior_cell`)
@inline function Δx_v_ζᶜᶠᶜ(i, j, k, grid, scheme, u, v)
    i′ = interior_cell(i, size(grid, 1), topology(grid, 1))
    j′ = interior_face(j, size(grid, 2), topology(grid, 2))
    return Δx_qᶜᶠᶜ(i, j, k, grid, v) * reconstructed_vorticityᶜᶠᶜ(i′, j′, k, grid, scheme, u, v)
end

@inline function Δy_u_ζᶠᶜᶜ(i, j, k, grid, scheme, u, v)
    i′ = interior_face(i, size(grid, 1), topology(grid, 1))
    j′ = interior_cell(j, size(grid, 2), topology(grid, 2))
    return Δy_qᶠᶜᶜ(i, j, k, grid, u) * reconstructed_vorticityᶠᶜᶜ(i′, j′, k, grid, scheme, u, v)
end

@inline ρ_ℑx_Δx_v_ζᶠᶠᶜ(i, j, k, grid, scheme, ρ, u, v) = vertex_densityᶠᶠᶜ(i, j, k, grid, ρ) * Pxᶠᵃᵃ(i, j, k, grid, scheme, Δx_v_ζᶜᶠᶜ, scheme, u, v)
@inline ρ_ℑy_Δy_u_ζᶠᶠᶜ(i, j, k, grid, scheme, ρ, u, v) = vertex_densityᶠᶠᶜ(i, j, k, grid, ρ) * Pyᵃᶠᵃ(i, j, k, grid, scheme, Δy_u_ζᶠᶜᶜ, scheme, u, v)

# Corner pairing: the corner vorticity plus the deviations of the reconstructions at the velocity points
# from their centered counterparts, averaged back to the corner. The deviations carry the odd
# (dissipative) and nonlinear parts of an upwind-biased reconstruction, and vanish for a centered one.
# Each deviation is weighted by the share of the corner's transport in its direction, u²/(u² + v²) for
# the reconstruction along x biased by u, so that a pair multiplies each deviation by (the magnitude of)
# the velocity that biased it, as the unpaired upwinding does, while the pairing stays symmetric.
#
# The divisor is floored rather than guarded by `ifelse`: both sides of an `ifelse` are evaluated, so a
# guarded `u²/(u² + v²)` still divides by zero at rest and poisons the reverse pass. `(u² + δ/2)/(u² + v² + δ)`
# is smooth, keeps wˣ + wʸ = 1 to round-off, and tends to ½ at rest, where the deviations it weights vanish.
# δ is the square of a velocity, in (m s⁻¹)², far below resolved flow and far above underflow in Float32.
const deviation_weight_floor = 1e-6

@inline function transport_share(û², v̂²)
    δ = oftype(û², deviation_weight_floor)
    return (û² + δ / 2) / (û² + v̂² + δ)
end

@inline function x_deviation_weightᶠᶠᶜ(i, j, k, grid, u, v)
    û² = corner_ℑyᵃᶠᵃ(i, j, k, grid, value_at, u)^2
    v̂² = corner_ℑxᶠᵃᵃ(i, j, k, grid, value_at, v)^2
    return transport_share(û², v̂²)
end

# The share of `v` is computed from the same formula, not as `1 - wˣ`: that difference rounds to zero in
# Float32 when `v ≪ u`, and the y bias transport is normalized by the sum of two of these shares.
@inline function y_deviation_weightᶠᶠᶜ(i, j, k, grid, u, v)
    û² = corner_ℑyᵃᶠᵃ(i, j, k, grid, value_at, u)^2
    v̂² = corner_ℑxᶠᵃᵃ(i, j, k, grid, value_at, v)^2
    return transport_share(v̂², û²)
end

# The pairings also read deviations one point beyond a wall, at velocity points outside the domain, where
# the reconstruction has no data and returns NaN. Those reads only reach the tendency of the wall-normal
# velocity on the wall itself, so the deviation of the nearest interior point is used: every value stays
# finite, without a branch that the reverse pass would still differentiate.
@inline interior_cell(i, N, ::Type{Bounded}) = clamp(i, 1, N)
@inline interior_cell(i, N, topology) = i
@inline interior_face(i, N, ::Type{Bounded}) = clamp(i, 1, N + 1)
@inline interior_face(i, N, topology) = i

@inline function y_vorticity_deviationᶠᶜᶜ(i, j, k, grid, scheme, u, v)
    i′ = interior_face(i, size(grid, 1), topology(grid, 1))
    j′ = interior_cell(j, size(grid, 2), topology(grid, 2))
    δζ = reconstructed_vorticityᶠᶜᶜ(i′, j′, k, grid, scheme, u, v) -
         symmetric_interpolate_yᶠᶜᶜ(i′, j′, k, grid, scheme.centered_vorticity_scheme, y_reconstructed_vorticity(scheme), u, v)
    return y_deviation_taperᶠᶜᶜ(i′, j′, k, grid, scheme, u, v) * δζ
end

@inline function x_vorticity_deviationᶜᶠᶜ(i, j, k, grid, scheme, u, v)
    i′ = interior_cell(i, size(grid, 1), topology(grid, 1))
    j′ = interior_face(j, size(grid, 2), topology(grid, 2))
    δζ = reconstructed_vorticityᶜᶠᶜ(i′, j′, k, grid, scheme, u, v) -
         symmetric_interpolate_xᶜᶠᶜ(i′, j′, k, grid, scheme.centered_vorticity_scheme, x_reconstructed_vorticity(scheme), u, v)
    return x_deviation_taperᶜᶠᶜ(i′, j′, k, grid, scheme, u, v) * δζ
end

@inline function y_vorticity_deviationᶠᶜᶜ(i, j, k, grid, scheme, u, v, momentum)
    i′ = interior_face(i, size(grid, 1), topology(grid, 1))
    j′ = interior_cell(j, size(grid, 2), topology(grid, 2))
    δζ = reconstructed_vorticityᶠᶜᶜ(i′, j′, k, grid, scheme, u, v, momentum) -
         symmetric_interpolate_yᶠᶜᶜ(i′, j′, k, grid, scheme.centered_vorticity_scheme, y_reconstructed_vorticity(scheme), u, v)
    return y_deviation_taperᶠᶜᶜ(i′, j′, k, grid, scheme, u, v) * δζ
end

@inline function x_vorticity_deviationᶜᶠᶜ(i, j, k, grid, scheme, u, v, momentum)
    i′ = interior_cell(i, size(grid, 1), topology(grid, 1))
    j′ = interior_face(j, size(grid, 2), topology(grid, 2))
    δζ = reconstructed_vorticityᶜᶠᶜ(i′, j′, k, grid, scheme, u, v, momentum) -
         symmetric_interpolate_xᶜᶠᶜ(i′, j′, k, grid, scheme.centered_vorticity_scheme, x_reconstructed_vorticity(scheme), u, v)
    return x_deviation_taperᶜᶠᶜ(i′, j′, k, grid, scheme, u, v) * δζ
end

@inline corner_correctionᶠᶠᶜ(i, j, k, grid, scheme::CornerPairedVorticity, u, v) =
    - y_deviation_weightᶠᶠᶜ(i, j, k, grid, u, v) * ℑyᵃᶠᵃ(i, j, k, grid, y_vorticity_deviationᶠᶜᶜ, scheme, u, v) -
      x_deviation_weightᶠᶠᶜ(i, j, k, grid, u, v) * ℑxᶠᵃᵃ(i, j, k, grid, x_vorticity_deviationᶜᶠᶜ, scheme, u, v)

# Upwind pairing: each pair takes the corner vorticity plus the transport-weighted deviations at its own two
# points. Through the corner q the u point sees + Ax/V ℑʸ(ρ_q ζ_q ℑˣ(Δx v)) [corner part, as the centered scheme]
# + Ax/V devʸ(u) ℑʸ(ρ_q wʸ_q ℑˣ(Δx v)) [its own deviation, times the transport it pairs with]
# + Ax/V ℑʸ(ρ_q wˣ_q ℑˣ(Δx v devˣ(v))) [the deviations of its v partners], and the v point the mirror image.
# (The deviation terms are dissipative corrections: they keep the two-point interpolations, which cost a
# quarter of the reconstructions of the core interpolation and are their own transposes.)
@inline ρwʸ_ℑx_Δx_vᶠᶠᶜ(i, j, k, grid, scheme, ρ, u, v) =
    !at_cube_vertex(i, j, grid) * vertex_densityᶠᶠᶜ(i, j, k, grid, ρ) * y_deviation_weightᶠᶠᶜ(i, j, k, grid, u, v) * corner_ℑxᶠᵃᵃ(i, j, k, grid, Δx_qᶜᶠᶜ, v)

@inline ρwˣ_ℑy_Δy_uᶠᶠᶜ(i, j, k, grid, scheme, ρ, u, v) =
    !at_cube_vertex(i, j, grid) * vertex_densityᶠᶠᶜ(i, j, k, grid, ρ) * x_deviation_weightᶠᶠᶜ(i, j, k, grid, u, v) * corner_ℑyᵃᶠᵃ(i, j, k, grid, Δy_qᶠᶜᶜ, u)

# Each deviation is read five times per tendency point, and each read is a WENO reconstruction, unless the
# model stored them first (see `update_vorticity_deviations!`).
@inline stored_x_deviationᶜᶠᶜ(i, j, k, grid, ::Nothing, scheme, u, v) = x_vorticity_deviationᶜᶠᶜ(i, j, k, grid, scheme, u, v)
@inline stored_y_deviationᶠᶜᶜ(i, j, k, grid, ::Nothing, scheme, u, v) = y_vorticity_deviationᶠᶜᶜ(i, j, k, grid, scheme, u, v)
@inline stored_x_deviationᶜᶠᶜ(i, j, k, grid, d, scheme, u, v) = @inbounds d.x[i, j, k]
@inline stored_y_deviationᶠᶜᶜ(i, j, k, grid, d, scheme, u, v) = @inbounds d.y[i, j, k]

@inline Δx_v_devᶜᶠᶜ(i, j, k, grid, scheme, u, v) =
    Δx_qᶜᶠᶜ(i, j, k, grid, v) * stored_x_deviationᶜᶠᶜ(i, j, k, grid, scheme.vorticity_deviations, scheme, u, v)
@inline Δy_u_devᶠᶜᶜ(i, j, k, grid, scheme, u, v) =
    Δy_qᶠᶜᶜ(i, j, k, grid, u) * stored_y_deviationᶠᶜᶜ(i, j, k, grid, scheme.vorticity_deviations, scheme, u, v)

@inline ρwˣ_ℑx_Δx_v_devᶠᶠᶜ(i, j, k, grid, scheme, ρ, u, v) =
    !at_cube_vertex(i, j, grid) * vertex_densityᶠᶠᶜ(i, j, k, grid, ρ) * x_deviation_weightᶠᶠᶜ(i, j, k, grid, u, v) * corner_ℑxᶠᵃᵃ(i, j, k, grid, Δx_v_devᶜᶠᶜ, scheme, u, v)

@inline ρwʸ_ℑy_Δy_u_devᶠᶠᶜ(i, j, k, grid, scheme, ρ, u, v) =
    !at_cube_vertex(i, j, grid) * vertex_densityᶠᶠᶜ(i, j, k, grid, ρ) * y_deviation_weightᶠᶠᶜ(i, j, k, grid, u, v) * corner_ℑyᵃᶠᵃ(i, j, k, grid, Δy_u_devᶠᶜᶜ, scheme, u, v)

@inline function x_lamb_term(i, j, k, grid, scheme::UpwindPairedVorticity, ρ, u, v)
    corner = ℑyᵃᶜᵃ(i, j, k, grid, ρζᵛ_Px_Δx_vᶠᶠᶜ, scheme, ρ, u, v) - Pyᵃᶜᵃ(i, j, k, grid, scheme, ρζᵘ_ℑx_Δx_vᶠᶠᶜ, scheme, ρ, u, v)
    own = stored_y_deviationᶠᶜᶜ(i, j, k, grid, scheme.vorticity_deviations, scheme, u, v) * ℑyᵃᶜᵃ(i, j, k, grid, ρwʸ_ℑx_Δx_vᶠᶠᶜ, scheme, ρ, u, v)
    partners = ℑyᵃᶜᵃ(i, j, k, grid, ρwˣ_ℑx_Δx_v_devᶠᶠᶜ, scheme, ρ, u, v)
    return + Axᶠᶜᶜ(i, j, k, grid) * V⁻¹ᶠᶜᶜ(i, j, k, grid) * (corner + own + partners)
end

@inline function y_lamb_term(i, j, k, grid, scheme::UpwindPairedVorticity, ρ, u, v)
    corner = Pxᶜᵃᵃ(i, j, k, grid, scheme, ρζᵛ_ℑy_Δy_uᶠᶠᶜ, scheme, ρ, u, v) - ℑxᶜᵃᵃ(i, j, k, grid, ρζᵘ_Py_Δy_uᶠᶠᶜ, scheme, ρ, u, v)
    own = stored_x_deviationᶜᶠᶜ(i, j, k, grid, scheme.vorticity_deviations, scheme, u, v) * ℑxᶜᵃᵃ(i, j, k, grid, ρwˣ_ℑy_Δy_uᶠᶠᶜ, scheme, ρ, u, v)
    partners = ℑxᶜᵃᵃ(i, j, k, grid, ρwʸ_ℑy_Δy_u_devᶠᶠᶜ, scheme, ρ, u, v)
    return - Ayᶜᶠᶜ(i, j, k, grid) * V⁻¹ᶜᶠᶜ(i, j, k, grid) * (corner + own + partners)
end

# Unpaired upwinding: the centered core plus each point's own deviation times its own transverse mass flux
@inline function x_lamb_term(i, j, k, grid, scheme::UnpairedVorticity, ρ, u, v)
    corner = ℑyᵃᶜᵃ(i, j, k, grid, ρζᵛ_Px_Δx_vᶠᶠᶜ, scheme, ρ, u, v) - Pyᵃᶜᵃ(i, j, k, grid, scheme, ρζᵘ_ℑx_Δx_vᶠᶠᶜ, scheme, ρ, u, v)
    own = stored_y_deviationᶠᶜᶜ(i, j, k, grid, scheme.vorticity_deviations, scheme, u, v) *
          ℑxᶠᵃᵃ(i, j, k, grid, ρ) * ℑxᶠᵃᵃ(i, j, k, grid, ℑyᵃᶜᵃ, Δx_qᶜᶠᶜ, v)
    return Axᶠᶜᶜ(i, j, k, grid) * V⁻¹ᶠᶜᶜ(i, j, k, grid) * (corner + own)
end

@inline function y_lamb_term(i, j, k, grid, scheme::UnpairedVorticity, ρ, u, v)
    corner = Pxᶜᵃᵃ(i, j, k, grid, scheme, ρζᵛ_ℑy_Δy_uᶠᶠᶜ, scheme, ρ, u, v) - ℑxᶜᵃᵃ(i, j, k, grid, ρζᵘ_Py_Δy_uᶠᶠᶜ, scheme, ρ, u, v)
    own = stored_x_deviationᶜᶠᶜ(i, j, k, grid, scheme.vorticity_deviations, scheme, u, v) *
          ℑyᵃᶠᵃ(i, j, k, grid, ρ) * ℑyᵃᶠᵃ(i, j, k, grid, ℑxᶜᵃᵃ, Δy_qᶠᶜᶜ, u)
    return - Ayᶜᶠᶜ(i, j, k, grid) * V⁻¹ᶜᶠᶜ(i, j, k, grid) * (corner + own)
end

# Averaged pairing: each pair takes ½(ζᵘ + ζᵛ) of the reconstructions at its two points
@inline function x_lamb_term(i, j, k, grid, scheme::AveragedPairedVorticity, ρ, u, v)
    ζᵘ = reconstructed_vorticityᶠᶜᶜ(i, j, k, grid, scheme, u, v)
    ρv_ζᵘ = ζᵘ * Pyᵃᶜᵃ(i, j, k, grid, scheme, ρ_ℑx_Δx_vᶠᶠᶜ, scheme, ρ, v)
    ρv_ζᵛ = Pyᵃᶜᵃ(i, j, k, grid, scheme, ρ_ℑx_Δx_v_ζᶠᶠᶜ, scheme, ρ, u, v)
    return + Axᶠᶜᶜ(i, j, k, grid) * V⁻¹ᶠᶜᶜ(i, j, k, grid) * (ρv_ζᵘ + ρv_ζᵛ) / 2
end

@inline function y_lamb_term(i, j, k, grid, scheme::AveragedPairedVorticity, ρ, u, v)
    ζᵛ = reconstructed_vorticityᶜᶠᶜ(i, j, k, grid, scheme, u, v)
    ρu_ζᵛ = ζᵛ * Pxᶜᵃᵃ(i, j, k, grid, scheme, ρ_ℑy_Δy_uᶠᶠᶜ, scheme, ρ, u)
    ρu_ζᵘ = Pxᶜᵃᵃ(i, j, k, grid, scheme, ρ_ℑy_Δy_u_ζᶠᶠᶜ, scheme, ρ, u, v)
    return - Ayᶜᶠᶜ(i, j, k, grid) * V⁻¹ᶜᶠᶜ(i, j, k, grid) * (ρu_ζᵛ + ρu_ζᵘ) / 2
end

#####
##### Kinetic energy gradient, ρ ∇K, with the face density of the momentum
#####
##### The gradient is Ax/V δx K rather than δx K / Δx so that Σ V u ρᵘ (Ax/V) δxK = Σ U δxK with the
##### face mass flux U, on grids whose areas are not products of spacings (LatitudeLongitudeGrid).
#####

@inline x_kinetic_energy_gradient(i, j, k, grid, scheme::CenteredKineticEnergy, vf, ρ, u, v, w) =
    ℑxᶠᵃᵃ(i, j, k, grid, ρ) * Axᶠᶜᶜ(i, j, k, grid) * V⁻¹ᶠᶜᶜ(i, j, k, grid) * δxᶠᵃᵃ(i, j, k, grid, kinetic_energyᶜᶜᶜ, vf, scheme, u, v, w)

@inline y_kinetic_energy_gradient(i, j, k, grid, scheme::CenteredKineticEnergy, vf, ρ, u, v, w) =
    ℑyᵃᶠᵃ(i, j, k, grid, ρ) * Ayᶜᶠᶜ(i, j, k, grid) * V⁻¹ᶜᶠᶜ(i, j, k, grid) * δyᵃᶠᵃ(i, j, k, grid, kinetic_energyᶜᶜᶜ, vf, scheme, u, v, w)

# Self-transported parts, reconstructed along the direction of transport with the bias of the
# transporting velocity, as the differences δx(V u²/2)/V of the face kinetic energies, and the
# cross parts, differenced exactly.
@inline δx_u_kinetic_energyᶜᶜᶜ(i, j, k, grid, u, v) = δxᶜᶜᶜ(i, j, k, grid, Vu²ᶠᶜᶜ, u) / (2 * Vᶜᶜᶜ(i, j, k, grid))
@inline δy_v_kinetic_energyᶜᶜᶜ(i, j, k, grid, u, v) = δyᶜᶜᶜ(i, j, k, grid, Vv²ᶜᶠᶜ, v) / (2 * Vᶜᶜᶜ(i, j, k, grid))

@inline function x_kinetic_energy_gradient(i, j, k, grid, scheme::ReconstructedKineticEnergy, vf, ρ, u, v, w)
    @inbounds û = u[i, j, k]
    δKᵘ = biased_interpolate_xᶠᶜᶜ(i, j, k, grid, scheme.kinetic_energy_gradient_scheme, bias(û),
                                   δx_u_kinetic_energyᶜᶜᶜ, FunctionStencil(u_smoothness), u, v)
    δKᵛ = δxᶠᵃᵃ(i, j, k, grid, v_kinetic_energyᶜᶜᶜ, scheme, u, v)
    return ℑxᶠᵃᵃ(i, j, k, grid, ρ) * Axᶠᶜᶜ(i, j, k, grid) * V⁻¹ᶠᶜᶜ(i, j, k, grid) * (δKᵘ + δKᵛ)
end

@inline function y_kinetic_energy_gradient(i, j, k, grid, scheme::ReconstructedKineticEnergy, vf, ρ, u, v, w)
    @inbounds v̂ = v[i, j, k]
    δKᵛ = biased_interpolate_yᶜᶠᶜ(i, j, k, grid, scheme.kinetic_energy_gradient_scheme, bias(v̂),
                                   δy_v_kinetic_energyᶜᶜᶜ, FunctionStencil(v_smoothness), u, v)
    δKᵘ = δyᵃᶠᵃ(i, j, k, grid, u_kinetic_energyᶜᶜᶜ, scheme, u, v)
    return ℑyᵃᶠᵃ(i, j, k, grid, ρ) * Ayᶜᶠᶜ(i, j, k, grid) * V⁻¹ᶜᶠᶜ(i, j, k, grid) * (δKᵛ + δKᵘ)
end

# Gradient form: the cell kinetic energy reconstructed from the face kinetic energies with the
# upwind-biased scheme, biased by the cell velocity, then differenced exactly
@inline function upwinded_kinetic_energyᶜᶜᶜ(i, j, k, grid, scheme, vf, u, v, w)
    g = scheme.kinetic_energy_gradient_scheme.scheme
    û = ℑxᶜᵃᵃ(i, j, k, grid, u)
    v̂ = ℑyᵃᶜᵃ(i, j, k, grid, v)
    Kᵘ = biased_interpolate_xᶜᶜᶜ(i, j, k, grid, g, bias(û), Vu²ᶠᶜᶜ, DefaultStencil(), u)
    Kᵛ = biased_interpolate_yᶜᶜᶜ(i, j, k, grid, g, bias(v̂), Vv²ᶜᶠᶜ, DefaultStencil(), v)
    return (Kᵘ + Kᵛ) / (2 * Vᶜᶜᶜ(i, j, k, grid)) + vertical_kinetic_energyᶜᶜᶜ(i, j, k, grid, vf, w)
end

@inline vertical_kinetic_energyᶜᶜᶜ(i, j, k, grid, ::SplitVerticalAdvection, w) = zero(grid)
@inline vertical_kinetic_energyᶜᶜᶜ(i, j, k, grid, ::UnsplitVerticalAdvection, w) = w_kinetic_energyᶜᶜᶜ(i, j, k, grid, w)

@inline x_kinetic_energy_gradient(i, j, k, grid, scheme::GradientUpwindedKineticEnergy, vf, ρ, u, v, w) =
    ℑxᶠᵃᵃ(i, j, k, grid, ρ) * Axᶠᶜᶜ(i, j, k, grid) * V⁻¹ᶠᶜᶜ(i, j, k, grid) * δxᶠᵃᵃ(i, j, k, grid, upwinded_kinetic_energyᶜᶜᶜ, scheme, vf, u, v, w)

@inline y_kinetic_energy_gradient(i, j, k, grid, scheme::GradientUpwindedKineticEnergy, vf, ρ, u, v, w) =
    ℑyᵃᶠᵃ(i, j, k, grid, ρ) * Ayᶜᶠᶜ(i, j, k, grid) * V⁻¹ᶜᶠᶜ(i, j, k, grid) * δyᵃᶠᵃ(i, j, k, grid, upwinded_kinetic_energyᶜᶜᶜ, scheme, vf, u, v, w)

@inline z_kinetic_energy_gradient(i, j, k, grid, scheme::GradientUpwindedKineticEnergy, vf, ρ, u, v, w) =
    z_kinetic_energy_gradient(i, j, k, grid, scheme, vf, scheme.vertical_formulation, ρ, u, v, w)

# the w equation keeps its centered vertical kinetic energy gradient under the gradient form
@inline z_kinetic_energy_gradient(i, j, k, grid, scheme::GradientUpwindedKineticEnergy, vf, ::SplitVerticalAdvection, ρ, u, v, w) =
    ℑzᵃᵃᶠ(i, j, k, grid, ρ) * Azᶜᶜᶠ(i, j, k, grid) * V⁻¹ᶜᶜᶠ(i, j, k, grid) * δzᵃᵃᶠ(i, j, k, grid, z_kinetic_energyᶜᶜᶜ, vf, scheme, u, v, w)

#####
##### Mass-flux divergence term, u ∇·𝐔
#####

@inline x_divergence_term(i, j, k, grid, scheme::CenteredDivergence, vf, u, ρu, ρv, ρw) =
    @inbounds u[i, j, k] * ℑxᶠᵃᵃ(i, j, k, grid, mass_flux_divergenceᶜᶜᶜ, vf, ρu, ρv, ρw)

@inline y_divergence_term(i, j, k, grid, scheme::CenteredDivergence, vf, v, ρu, ρv, ρw) =
    @inbounds v[i, j, k] * ℑyᵃᶠᵃ(i, j, k, grid, mass_flux_divergenceᶜᶜᶜ, vf, ρu, ρv, ρw)

# Self-transported part reconstructed along the direction of transport, cross part interpolated exactly
# (reconstruction is only supported with the split form, whose cross part is the other horizontal divergence)
@inline function x_divergence_term(i, j, k, grid, scheme::ReconstructedDivergence, vf, u, ρu, ρv, ρw)
    @inbounds û = u[i, j, k]
    δU = biased_interpolate_xᶠᶜᶜ(i, j, k, grid, scheme.divergence_scheme, bias(û),
                                  x_mass_flux_divergenceᶜᶜᶜ, FunctionStencil(mass_flux_divergence_smoothness), ρu, ρv, ρw)
    δV = ℑxᶠᵃᵃ(i, j, k, grid, x_cross_divergenceᶜᶜᶜ, vf, ρu, ρv, ρw)
    return û * (δU + δV)
end

@inline function y_divergence_term(i, j, k, grid, scheme::ReconstructedDivergence, vf, v, ρu, ρv, ρw)
    @inbounds v̂ = v[i, j, k]
    δV = biased_interpolate_yᶜᶠᶜ(i, j, k, grid, scheme.divergence_scheme, bias(v̂),
                                  y_mass_flux_divergenceᶜᶜᶜ, FunctionStencil(mass_flux_divergence_smoothness), ρu, ρv, ρw)
    δU = ℑyᵃᶠᵃ(i, j, k, grid, y_cross_divergenceᶜᶜᶜ, vf, ρu, ρv, ρw)
    return v̂ * (δV + δU)
end

# In the split form the vertical momentum carries only the vertical divergence, δz W / V
@inline function z_divergence_term(i, j, k, grid, scheme::ReconstructedDivergence, vf, w, ρu, ρv, ρw)
    @inbounds ŵ = w[i, j, k]
    δW = biased_interpolate_zᶜᶜᶠ(i, j, k, grid, scheme.divergence_scheme, bias(ŵ),
                                  z_mass_flux_divergenceᶜᶜᶜ, DefaultStencil(), ρu, ρv, ρw)
    return ŵ * δW
end

#####
##### Vertical advection of horizontal momentum (split form): flux form with the mass flux
##### Wᵘ = Azᶠᶜᶠ ℑˣ(ρw), the vertical mass flux of the u column. Interpolating ρw and multiplying
##### by the column's own area (rather than interpolating the flux Az ρw) is what pairs this flux
##### exactly with the volume-weighted kinetic energy under the continuity equation.
#####

@inline Az_ℑx_ρwᶠᶜᶠ(i, j, k, grid, scheme, ρw) = Azᶠᶜᶠ(i, j, k, grid) * ℑxᶠᵃᵃ(i, j, k, grid, ρw)
@inline Az_ℑy_ρwᶜᶠᶠ(i, j, k, grid, scheme, ρw) = Azᶜᶠᶠ(i, j, k, grid) * ℑyᵃᶠᵃ(i, j, k, grid, ρw)

# Reconstruction of the advected velocity at the flux face: centered for `EnergyConserving`, with
# the given scheme otherwise (upwind-biased by the sign of the transporting mass flux). Each function
# is named by the location it reconstructs at.
@inline reconstruct_zᶠᶜᶠ(i, j, k, grid, ::EnergyConserving, W, c) = ℑzᵃᵃᶠ(i, j, k, grid, c)
@inline reconstruct_zᶠᶜᶠ(i, j, k, grid, scheme::AbstractCenteredAdvectionScheme, W, c) = symmetric_interpolate_zᶠᶜᶠ(i, j, k, grid, scheme, c)
@inline reconstruct_zᶠᶜᶠ(i, j, k, grid, scheme::AbstractUpwindBiasedAdvectionScheme, W, c) = biased_interpolate_zᶠᶜᶠ(i, j, k, grid, scheme, bias(W), c)

@inline reconstruct_zᶜᶠᶠ(i, j, k, grid, ::EnergyConserving, W, c) = ℑzᵃᵃᶠ(i, j, k, grid, c)
@inline reconstruct_zᶜᶠᶠ(i, j, k, grid, scheme::AbstractCenteredAdvectionScheme, W, c) = symmetric_interpolate_zᶜᶠᶠ(i, j, k, grid, scheme, c)
@inline reconstruct_zᶜᶠᶠ(i, j, k, grid, scheme::AbstractUpwindBiasedAdvectionScheme, W, c) = biased_interpolate_zᶜᶠᶠ(i, j, k, grid, scheme, bias(W), c)

@inline reconstruct_xᶠᶜᶠ(i, j, k, grid, ::EnergyConserving, U, c) = ℑxᶠᵃᵃ(i, j, k, grid, c)
@inline reconstruct_xᶠᶜᶠ(i, j, k, grid, scheme::AbstractCenteredAdvectionScheme, U, c) = symmetric_interpolate_xᶠᶜᶠ(i, j, k, grid, scheme, c)
@inline reconstruct_xᶠᶜᶠ(i, j, k, grid, scheme::AbstractUpwindBiasedAdvectionScheme, U, c) = biased_interpolate_xᶠᶜᶠ(i, j, k, grid, scheme, bias(U), c)

@inline reconstruct_yᶜᶠᶠ(i, j, k, grid, ::EnergyConserving, V, c) = ℑyᵃᶠᵃ(i, j, k, grid, c)
@inline reconstruct_yᶜᶠᶠ(i, j, k, grid, scheme::AbstractCenteredAdvectionScheme, V, c) = symmetric_interpolate_yᶜᶠᶠ(i, j, k, grid, scheme, c)
@inline reconstruct_yᶜᶠᶠ(i, j, k, grid, scheme::AbstractUpwindBiasedAdvectionScheme, V, c) = biased_interpolate_yᶜᶠᶠ(i, j, k, grid, scheme, bias(V), c)

@inline function vertical_momentum_flux_Wu(i, j, k, grid, scheme, ρw, u)
    Wᵘ = Az_ℑx_ρwᶠᶜᶠ(i, j, k, grid, scheme, ρw)
    return Wᵘ * reconstruct_zᶠᶜᶠ(i, j, k, grid, scheme.vertical_advection_scheme, Wᵘ, u)
end

@inline function vertical_momentum_flux_Wv(i, j, k, grid, scheme, ρw, v)
    Wᵛ = Az_ℑy_ρwᶜᶠᶠ(i, j, k, grid, scheme, ρw)
    return Wᵛ * reconstruct_zᶜᶠᶠ(i, j, k, grid, scheme.vertical_advection_scheme, Wᵛ, v)
end

@inline x_vertical_advection(i, j, k, grid, scheme::SplitCVI, ρw, u) =
    V⁻¹ᶠᶜᶜ(i, j, k, grid) * δzᵃᵃᶜ(i, j, k, grid, vertical_momentum_flux_Wu, scheme, ρw, u)

@inline y_vertical_advection(i, j, k, grid, scheme::SplitCVI, ρw, v) =
    V⁻¹ᶜᶠᶜ(i, j, k, grid) * δzᵃᵃᶜ(i, j, k, grid, vertical_momentum_flux_Wv, scheme, ρw, v)

@inline x_vertical_advection(i, j, k, grid, ::UnsplitCVI, ρw, u) = zero(grid)
@inline y_vertical_advection(i, j, k, grid, ::UnsplitCVI, ρw, v) = zero(grid)

#####
##### Vertical momentum (split form): flux form horizontally with the mass fluxes Axᶠᶜᶠ ℑᶻ(ρu) and
##### Ayᶜᶠᶠ ℑᶻ(ρv) of the w level, and the gradient / divergence form vertically, with the vertical
##### kinetic energy K_w = ℑᶻ(V w²)/(2V) and the vertical mass-flux divergence δz W / V, which is
##### the vertical flux form on a uniform grid and stays exactly energy-consistent when Δz varies.
#####

@inline Ax_ℑz_ρuᶠᶜᶠ(i, j, k, grid, ρu) = Axᶠᶜᶠ(i, j, k, grid) * ℑzᵃᵃᶠ(i, j, k, grid, ρu)
@inline Ay_ℑz_ρvᶜᶠᶠ(i, j, k, grid, ρv) = Ayᶜᶠᶠ(i, j, k, grid) * ℑzᵃᵃᶠ(i, j, k, grid, ρv)

@inline function horizontal_momentum_flux_Uw(i, j, k, grid, scheme, ρu, w)
    Uʷ = Ax_ℑz_ρuᶠᶜᶠ(i, j, k, grid, ρu)
    return Uʷ * reconstruct_xᶠᶜᶠ(i, j, k, grid, scheme, Uʷ, w)
end

@inline function horizontal_momentum_flux_Vw(i, j, k, grid, scheme, ρv, w)
    Vʷ = Ay_ℑz_ρvᶜᶠᶠ(i, j, k, grid, ρv)
    return Vʷ * reconstruct_yᶜᶠᶠ(i, j, k, grid, scheme, Vʷ, w)
end

@inline z_horizontal_advection(i, j, k, grid, scheme::SplitCVI, ρu, ρv, w) =
    V⁻¹ᶜᶜᶠ(i, j, k, grid) * (δxᶜᵃᵃ(i, j, k, grid, horizontal_momentum_flux_Uw, scheme.vertical_advection_scheme, ρu, w) +
                              δyᵃᶜᵃ(i, j, k, grid, horizontal_momentum_flux_Vw, scheme.vertical_advection_scheme, ρv, w))

@inline z_horizontal_advection(i, j, k, grid, ::UnsplitCVI, ρu, ρv, w) = zero(grid)

# The kinetic energy whose vertical gradient the vertical momentum equation carries
@inline z_kinetic_energyᶜᶜᶜ(i, j, k, grid, ::SplitVerticalAdvection, scheme, u, v, w) = w_kinetic_energyᶜᶜᶜ(i, j, k, grid, w)
@inline z_kinetic_energyᶜᶜᶜ(i, j, k, grid, vf::UnsplitVerticalAdvection, scheme, u, v, w) = kinetic_energyᶜᶜᶜ(i, j, k, grid, vf, scheme, u, v, w)

@inline z_kinetic_energy_gradient(i, j, k, grid, scheme::CenteredKineticEnergy, vf, ρ, u, v, w) =
    ℑzᵃᵃᶠ(i, j, k, grid, ρ) * Azᶜᶜᶠ(i, j, k, grid) * V⁻¹ᶜᶜᶠ(i, j, k, grid) *
    δzᵃᵃᶠ(i, j, k, grid, z_kinetic_energyᶜᶜᶜ, vf, scheme, u, v, w)

@inline δz_w_kinetic_energyᶜᶜᶜ(i, j, k, grid, w) = δzᶜᶜᶜ(i, j, k, grid, Vw²ᶜᶜᶠ, w) / (2 * Vᶜᶜᶜ(i, j, k, grid))
@inline w_smoothness(i, j, k, grid, w) = ℑzᵃᵃᶜ(i, j, k, grid, w)

@inline function z_kinetic_energy_gradient(i, j, k, grid, scheme::ReconstructedKineticEnergy, vf, ρ, u, v, w)
    @inbounds ŵ = w[i, j, k]
    δKʷ = biased_interpolate_zᶜᶜᶠ(i, j, k, grid, scheme.kinetic_energy_gradient_scheme, bias(ŵ),
                                   δz_w_kinetic_energyᶜᶜᶜ, FunctionStencil(w_smoothness), w)
    return ℑzᵃᵃᶠ(i, j, k, grid, ρ) * Azᶜᶜᶠ(i, j, k, grid) * V⁻¹ᶜᶜᶠ(i, j, k, grid) * δKʷ
end

# The vertical mass-flux divergence the split vertical momentum equation carries
@inline z_mass_flux_divergenceᶜᶜᶜ(i, j, k, grid, ::SplitVerticalAdvection, ρu, ρv, ρw) = z_mass_flux_divergenceᶜᶜᶜ(i, j, k, grid, ρu, ρv, ρw)
@inline z_mass_flux_divergenceᶜᶜᶜ(i, j, k, grid, ::UnsplitVerticalAdvection, ρu, ρv, ρw) = divᶜᶜᶜ(i, j, k, grid, ρu, ρv, ρw)

@inline z_divergence_term(i, j, k, grid, ::CenteredDivergence, vf, w, ρu, ρv, ρw) =
    @inbounds w[i, j, k] * ℑzᵃᵃᶠ(i, j, k, grid, z_mass_flux_divergenceᶜᶜᶜ, vf, ρu, ρv, ρw)

#####
##### Vertical self-advection of vertical momentum. In the split form on a flat grid it is the gradient /
##### divergence pair above. On a terrain-following grid the advecting vertical momentum is the
##### contravariant ρw̃, which differs from ρw, so `w ∂z w` cannot be written as the gradient of w²/2
##### there: the split form takes the flux form ∂z(ρw̃ w) instead, which completes the horizontal flux
##### divergence of `z_horizontal_advection`.
#####

@inline reconstruct_zᶜᶜᶜ(i, j, k, grid, ::EnergyConserving, W, c) = ℑzᵃᵃᶜ(i, j, k, grid, c)
@inline reconstruct_zᶜᶜᶜ(i, j, k, grid, scheme::AbstractCenteredAdvectionScheme, W, c) = symmetric_interpolate_zᶜᶜᶜ(i, j, k, grid, scheme, c)
@inline reconstruct_zᶜᶜᶜ(i, j, k, grid, scheme::AbstractUpwindBiasedAdvectionScheme, W, c) = biased_interpolate_zᶜᶜᶜ(i, j, k, grid, scheme, bias(W), c)

@inline function vertical_momentum_flux_Ww(i, j, k, grid, scheme, ρw, w)
    Wʷ = ℑzᵃᵃᶜ(i, j, k, grid, Az_qᶜᶜᶠ, ρw)
    return Wʷ * reconstruct_zᶜᶜᶜ(i, j, k, grid, scheme, Wʷ, w)
end

@inline z_vertical_self_advection(i, j, k, grid, scheme, vf, ρ, u, v, w, ρu, ρv, ρw) =
    z_kinetic_energy_gradient(i, j, k, grid, scheme, vf, ρ, u, v, w) +
    z_divergence_term(i, j, k, grid, scheme, vf, w, ρu, ρv, ρw)

@inline z_vertical_self_advection(i, j, k, grid::TerrainFollowingGrid, scheme, ::SplitVerticalAdvection, ρ, u, v, w, ρu, ρv, ρw) =
    V⁻¹ᶜᶜᶠ(i, j, k, grid) * δzᵃᵃᶠ(i, j, k, grid, vertical_momentum_flux_Ww, scheme.vertical_advection_scheme, ρw, w)

#####
##### Unsplit form: vertical Lamb pairings, 𝐔 × 𝛇 with ζˣ = ∂y w − ∂z v and ζʸ = ∂z u − ∂x w,
##### with the pair coefficients ¼ Ax Δx ρ ζʸ for (u, w) and ¼ Ay Δy ρ ζˣ for (v, w), the same on both sides.
#####

@inline ζ₂ᶠᶜᶠ(i, j, k, grid, u, w) = ∂zᶠᶜᶠ(i, j, k, grid, u) - ∂xᶠᶜᶠ(i, j, k, grid, w)
@inline ζ₁ᶜᶠᶠ(i, j, k, grid, v, w) = ∂yᶜᶠᶠ(i, j, k, grid, w) - ∂zᶜᶠᶠ(i, j, k, grid, v)

@inline ρζ₂ᶠᶜᶠ(i, j, k, grid, ρ, u, w) = ℑxzᶠᵃᶠ(i, j, k, grid, ρ) * ζ₂ᶠᶜᶠ(i, j, k, grid, u, w)
@inline ρζ₁ᶜᶠᶠ(i, j, k, grid, ρ, v, w) = ℑyzᵃᶠᶠ(i, j, k, grid, ρ) * ζ₁ᶜᶠᶠ(i, j, k, grid, v, w)

@inline ρζ₂_ℑx_Δx_wᶠᶜᶠ(i, j, k, grid, ρ, u, w) = ρζ₂ᶠᶜᶠ(i, j, k, grid, ρ, u, w) * ℑxᶠᵃᵃ(i, j, k, grid, Δx_qᶜᶜᶠ, w)
@inline ρζ₂_ℑz_Ax_uᶠᶜᶠ(i, j, k, grid, ρ, u, w) = ρζ₂ᶠᶜᶠ(i, j, k, grid, ρ, u, w) * ℑzᵃᵃᶠ(i, j, k, grid, Ax_qᶠᶜᶜ, u)
@inline ρζ₁_ℑy_Δy_wᶜᶠᶠ(i, j, k, grid, ρ, v, w) = ρζ₁ᶜᶠᶠ(i, j, k, grid, ρ, v, w) * ℑyᵃᶠᵃ(i, j, k, grid, Δy_qᶜᶜᶠ, w)
@inline ρζ₁_ℑz_Ay_vᶜᶠᶠ(i, j, k, grid, ρ, v, w) = ρζ₁ᶜᶠᶠ(i, j, k, grid, ρ, v, w) * ℑzᵃᵃᶠ(i, j, k, grid, Ay_qᶜᶠᶜ, v)

# − W ζʸ in the u equation
@inline x_vertical_lamb_term(i, j, k, grid, ::UnsplitCVI, ρ, u, w) =
    - Axᶠᶜᶜ(i, j, k, grid) * V⁻¹ᶠᶜᶜ(i, j, k, grid) * ℑzᵃᵃᶜ(i, j, k, grid, ρζ₂_ℑx_Δx_wᶠᶜᶠ, ρ, u, w)

# + W ζˣ in the v equation
@inline y_vertical_lamb_term(i, j, k, grid, ::UnsplitCVI, ρ, v, w) =
    + Ayᶜᶠᶜ(i, j, k, grid) * V⁻¹ᶜᶠᶜ(i, j, k, grid) * ℑzᵃᵃᶜ(i, j, k, grid, ρζ₁_ℑy_Δy_wᶜᶠᶠ, ρ, v, w)

# + U ζʸ − V ζˣ in the w equation
@inline z_lamb_term(i, j, k, grid, ::UnsplitCVI, ρ, u, v, w) =
    V⁻¹ᶜᶜᶠ(i, j, k, grid) * (Δxᶜᶜᶠ(i, j, k, grid) * ℑxᶜᵃᵃ(i, j, k, grid, ρζ₂_ℑz_Ax_uᶠᶜᶠ, ρ, u, w) -
                              Δyᶜᶜᶠ(i, j, k, grid) * ℑyᵃᶜᵃ(i, j, k, grid, ρζ₁_ℑz_Ay_vᶜᶠᶠ, ρ, v, w))

@inline x_vertical_lamb_term(i, j, k, grid, ::SplitCVI, ρ, u, w) = zero(grid)
@inline y_vertical_lamb_term(i, j, k, grid, ::SplitCVI, ρ, v, w) = zero(grid)
@inline z_lamb_term(i, j, k, grid, ::SplitCVI, ρ, u, v, w) = zero(grid)

#####
##### Curvature of the vertical direction on the sphere (deep-atmosphere w coupling, cf. MITgcm 2.105–2.107):
##### −uw/r in the u equation, −vw/r in the v equation, +(u² + v²)/r in the w equation, weighted by the cell
##### density and paired through the cell so that Σ V u Mᵘ + Σ V v Mᵛ + Σ V w Mʷ = 0 exactly. The horizontal
##### (tan φ) curvature is carried by the vector-invariant form itself.
#####

const HCG = AbstractHorizontallyCurvilinearGrid

@inline ρuwVᶜᶜᶜ(i, j, k, grid, ρ, u, w)   = @inbounds ρ[i, j, k] * ℑxᶜᵃᵃ(i, j, k, grid, u) * ℑzᵃᵃᶜ(i, j, k, grid, w) * Vᶜᶜᶜ(i, j, k, grid)
@inline ρvwVᶜᶜᶜ(i, j, k, grid, ρ, v, w)   = @inbounds ρ[i, j, k] * ℑyᵃᶜᵃ(i, j, k, grid, v) * ℑzᵃᵃᶜ(i, j, k, grid, w) * Vᶜᶜᶜ(i, j, k, grid)
@inline ρu²v²Vᶜᶜᶜ(i, j, k, grid, ρ, u, v) = @inbounds ρ[i, j, k] * (ℑxᶜᵃᵃ(i, j, k, grid, u)^2 + ℑyᵃᶜᵃ(i, j, k, grid, v)^2) * Vᶜᶜᶜ(i, j, k, grid)

@inline x_curvature_term(i, j, k, grid, ρ, u, v, w) = zero(grid)
@inline y_curvature_term(i, j, k, grid, ρ, u, v, w) = zero(grid)
@inline z_curvature_term(i, j, k, grid, ρ, u, v, w) = zero(grid)

@inline x_curvature_term(i, j, k, grid::HCG, ρ, u, v, w) = + V⁻¹ᶠᶜᶜ(i, j, k, grid) / grid.radius * ℑxᶠᵃᵃ(i, j, k, grid, ρuwVᶜᶜᶜ, ρ, u, w)
@inline y_curvature_term(i, j, k, grid::HCG, ρ, u, v, w) = + V⁻¹ᶜᶠᶜ(i, j, k, grid) / grid.radius * ℑyᵃᶠᵃ(i, j, k, grid, ρvwVᶜᶜᶜ, ρ, v, w)
@inline z_curvature_term(i, j, k, grid::HCG, ρ, u, v, w) = - V⁻¹ᶜᶜᶠ(i, j, k, grid) / grid.radius * ℑzᵃᵃᶠ(i, j, k, grid, ρu²v²Vᶜᶜᶜ, ρ, u, v)

#####
##### Momentum flux divergences: the negative of the advective tendencies, as the model subtracts them
#####

#####
##### Stored vorticity deviations
#####

AtmosphereModels.validate_momentum_advection(scheme::CVI, grid) = scheme

# The scheme's stored corner vorticity (see corner_vorticity.jl): the two parts the core reads, and the full
# vorticity where that is what is reconstructed
function new_vorticity_fields(scheme, grid)
    scheme.vorticity_fields isa InlineVorticity && return scheme.vorticity_fields
    full = scheme isa StoredDeviationVorticity && !(scheme isa SelfPartVorticity)
    return corner_vorticity_fields(grid; parts = true, full)
end

AtmosphereModels.validate_momentum_advection(scheme::CenteredVorticity, grid) =
    with_stored_fields(scheme, nothing, new_vorticity_fields(scheme, grid))

AtmosphereModels.validate_momentum_advection(scheme::StoredDeviationVorticity, grid) =
    with_stored_fields(scheme, (x = Field{Center, Face, Center}(grid), y = Field{Face, Center, Center}(grid)),
                       new_vorticity_fields(scheme, grid))

with_stored_fields(s::CVI{N, FT}, deviations, vorticity) where {N, FT} =
    CompressibleVectorInvariant{N, FT}(s.vorticity_scheme, s.vorticity_stencil, s.vertical_advection_scheme,
                                       s.kinetic_energy_gradient_scheme, s.divergence_scheme, s.vertical_formulation,
                                       s.vorticity_pairing, s.centered_vorticity_scheme, s.core_scheme,
                                       deviations, vorticity)

regional_fields(fields::NamedTuple, i) = Utils.getregion(fields, i)
regional_fields(fields, i) = fields

Utils.getregion(s::CVI, i) = with_stored_fields(s, regional_fields(s.vorticity_deviations, i), regional_fields(s.vorticity_fields, i))
Utils._getregion(s::CVI, i) = Utils.getregion(s, i)

function AtmosphereModels.update_advection_auxiliaries!(scheme::CenteredVorticity, grid, velocities, momentum)
    update_corner_vorticity!(scheme.vorticity_fields, grid, velocities.u, velocities.v)
    return nothing
end

@kernel function _store_vorticity_deviations!(d, grid, scheme, u, v, momentum)
    i, j, k = @index(Global, NTuple)
    @inbounds d.x[i, j, k] = x_vorticity_deviationᶜᶠᶜ(i, j, k, grid, scheme, u, v, momentum)
    @inbounds d.y[i, j, k] = y_vorticity_deviationᶠᶜᶜ(i, j, k, grid, scheme, u, v, momentum)
end

function AtmosphereModels.update_advection_auxiliaries!(scheme::StoredDeviationVorticity, grid, velocities, momentum)
    deviations = scheme.vorticity_deviations
    isnothing(deviations) && return nothing
    @apply_regionally launch_vorticity_deviations!(deviations, grid, scheme, velocities.u, velocities.v,
                                                   momentum.ρu, momentum.ρv)
    fill_vorticity_deviation_halos!(deviations, grid)
    return nothing
end

function launch_vorticity_deviations!(deviations, grid, scheme, u, v, ρu, ρv)
    compute_corner_vorticity!(scheme.vorticity_fields, grid, u, v)
    Nx, Ny, Nz = size(grid)
    # One point past the interior each way: the deviations of the neighboring velocity points of a pair
    parameters = KernelParameters(0:Nx+1, 0:Ny+1, 1:Nz)
    launch!(grid.architecture, grid, parameters, _store_vorticity_deviations!,
            deviations, grid, scheme, u, v, (; ρu, ρv))
    set_vertex_vorticity!(scheme.vorticity_fields, grid, u, v)
    return nothing
end

# On the cubed sphere every panel takes the deviations past its edges from the panel that owns the point.
# A reconstruction next to a cube vertex reads the corner halos, so two panels computing the deviation of one
# point would get different values, and the pairing would then do work across the seam. The y deviation lives
# at u points and the x deviation at v points; vorticities do not change sign across panels.
fill_vorticity_deviation_halos!(deviations, grid) = nothing

fill_vorticity_deviation_halos!(deviations, grid::ConformalCubedSphereGridOfSomeKind) =
    fill_halo_regions!((deviations.y, deviations.x); signed = false)

@inline function AtmosphereModels.x_momentum_flux_divergence(i, j, k, grid, scheme::CVI, momentum, velocities, dynamics)
    ρ = continuity_density(dynamics)
    u, v, w = velocities
    ρu, ρv, ρw = momentum
    vf = scheme.vertical_formulation
    return ( - x_lamb_term(i, j, k, grid, scheme, ρ, u, v)
             - x_vertical_lamb_term(i, j, k, grid, scheme, ρ, u, w)
             + x_kinetic_energy_gradient(i, j, k, grid, scheme, vf, ρ, u, v, w)
             + x_divergence_term(i, j, k, grid, scheme, vf, u, ρu, ρv, ρw)
             + x_vertical_advection(i, j, k, grid, scheme, ρw, u)
             + x_curvature_term(i, j, k, grid, ρ, u, v, w))
end

@inline function AtmosphereModels.y_momentum_flux_divergence(i, j, k, grid, scheme::CVI, momentum, velocities, dynamics)
    ρ = continuity_density(dynamics)
    u, v, w = velocities
    ρu, ρv, ρw = momentum
    vf = scheme.vertical_formulation
    return ( - y_lamb_term(i, j, k, grid, scheme, ρ, u, v)
             - y_vertical_lamb_term(i, j, k, grid, scheme, ρ, v, w)
             + y_kinetic_energy_gradient(i, j, k, grid, scheme, vf, ρ, u, v, w)
             + y_divergence_term(i, j, k, grid, scheme, vf, v, ρu, ρv, ρw)
             + y_vertical_advection(i, j, k, grid, scheme, ρw, v)
             + y_curvature_term(i, j, k, grid, ρ, u, v, w))
end

@inline function AtmosphereModels.z_momentum_flux_divergence(i, j, k, grid, scheme::CVI, momentum, velocities, dynamics)
    ρ = continuity_density(dynamics)
    u, v, w = velocities
    ρu, ρv, ρw = momentum
    vf = scheme.vertical_formulation
    return ( - z_lamb_term(i, j, k, grid, scheme, ρ, u, v, w)
             + z_vertical_self_advection(i, j, k, grid, scheme, vf, ρ, u, v, w, ρu, ρv, ρw)
             + z_horizontal_advection(i, j, k, grid, scheme, ρu, ρv, w)
             + z_curvature_term(i, j, k, grid, ρ, u, v, w))
end
