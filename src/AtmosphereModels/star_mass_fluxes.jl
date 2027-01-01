#####
##### Mass fluxes on a conformal cubed sphere with a `volume_flux_operator`
#####
##### There the prognostic momentum is density times the line mean of the velocity, and the mass flux through a face
##### is `S` of it, with `S` the volume flux operator of the grid. The momentum advection scheme holds the storage.
##### Without an operator `mass_fluxes(model)` is `nothing`, and every function below returns what it is given.

using Oceananigans: XFaceField, YFaceField
using Oceananigans.Architectures: architecture
using Oceananigans.MultiRegion: MultiRegion, MultiRegionGrids
using Oceananigans.MultiRegion.StarVolumeFluxes: apply_star!
using Oceananigans.Operators: ℑxᶠᵃᵃ, ℑyᵃᶠᵃ, Δzᶠᶜᶜ, Δzᶜᶠᶜ
using Oceananigans.Utils: Utils, getregion, KernelParameters

struct StarMassFluxes{M, T, N, P, Z}
    momentum :: M       # `(; u, v)`: S of the momentum of the last `compute_mass_fluxes!`
    transport :: T      # `(; u, v)`: `momentum` over the density at the face
    normal :: N         # `(; u, v)`: S of the velocity, read by the vertex frames
    perturbation :: P   # `(; u, v)`: S of the momentum perturbation of the last substep
    terrain :: Z        # `nothing`, or the storage of [`terrain_star_storage`](@ref) over terrain
end

StarMassFluxes(momentum, transport, normal, perturbation) =
    StarMassFluxes(momentum, transport, normal, perturbation, nothing)

flux_pairs(f::StarMassFluxes) = (f.momentum, f.transport, f.normal, f.perturbation)

Adapt.adapt_structure(to, f::StarMassFluxes) =
    StarMassFluxes(map(p -> adapt(to, p), flux_pairs(f))..., adapt(to, f.terrain))

regional_pairs(::Nothing, r) = nothing
regional_pairs(pairs, r) = map(p -> getregion(p, r), pairs)

Utils.getregion(f::StarMassFluxes, r) = StarMassFluxes(regional_pairs(flux_pairs(f), r)..., regional_pairs(f.terrain, r))
Utils._getregion(f::StarMassFluxes, r) = getregion(f, r)

# A face pair that the slope terms of a terrain-following grid read as fluxes through the faces (see
# `star_slope_projection`), rather than as momentum along the grid lines
struct StarFlux{D}
    data :: D
end

@inline Base.getindex(f::StarFlux, i, j, k) = @inbounds f.data[i, j, k]
Adapt.adapt_structure(to, f::StarFlux) = StarFlux(adapt(to, f.data))
Utils.getregion(f::StarFlux, r) = StarFlux(getregion(f.data, r))
Utils._getregion(f::StarFlux, r) = getregion(f, r)

face_pair(grid) = (u = XFaceField(grid), v = YFaceField(grid))

materialize_mass_fluxes(grid; terrain = false) = nothing

function materialize_mass_fluxes(grid::MultiRegionGrids; terrain = false)
    isnothing(MultiRegion.volume_flux_operator(grid)) && return nothing
    storage = terrain ? terrain_star_storage(grid) : nothing
    return StarMassFluxes(face_pair(grid), face_pair(grid), face_pair(grid), face_pair(grid), storage)
end

# `scratch` takes the weighted input of `S`; `stage` and `outer` hold `S` of the stage-entry and outer-step-start
# momentum, `surface` that of the momentum whose kinematic bottom value is set; `forces` and `slow` of the horizontal forces on the momentum; `gradient` the perturbation pressure
# gradients of a substep, with `new` and `old` their `S`; `stress` and `source` of the predicted stresses
terrain_star_storage(grid) =
    NamedTuple(name => face_pair(grid) for name in (:scratch, :stage, :outer, :surface, :forces, :slow,
                                                             :gradient, :new, :old, :stress, :source))

# `S` of a momentum, velocity or force pair `(u, v)`. Over terrain the cell faces of neighboring columns differ in
# height, and `S` is applied as `J⁻¹ᐟ² S J¹ᐟ²`, with `J` the height of the face: the mass matrix stays symmetric.
# The halos of `u` and `v` must be filled for the flat form. `out` is returned with filled halos
function star_flux!(f::StarMassFluxes, out, u, v)
    grid = out.u.grid
    if isnothing(f.terrain)
        apply_star!(out.u, out.v, u, v)
    else
        scratch = f.terrain.scratch
        @apply_regionally weigh_faces!(scratch.u, scratch.v, grid, u, v)
        fill_halo_regions!((scratch.u, scratch.v))
        apply_star!(out.u, out.v, scratch.u, scratch.v)
        @apply_regionally unweigh_faces!(out.u, out.v, grid)
    end
    fill_halo_regions!((out.u, out.v))
    return nothing
end

function weigh_faces!(uʷ, vʷ, grid, u, v)
    launch!(architecture(grid), grid, :xyz, _weigh_faces!, uʷ, vʷ, grid, u, v)
    return nothing
end

@kernel function _weigh_faces!(uʷ, vʷ, grid, u, v)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        uʷ[i, j, k] = sqrt(Δzᶠᶜᶜ(i, j, k, grid)) * u[i, j, k]
        vʷ[i, j, k] = sqrt(Δzᶜᶠᶜ(i, j, k, grid)) * v[i, j, k]
    end
end

# On the faces `apply_star!` writes, which include those at `N + 1`
function unweigh_faces!(u, v, grid)
    Nx, Ny, Nz = size(grid)
    launch!(architecture(grid), grid, KernelParameters(1:Nx+1, 1:Ny+1, 1:Nz), _unweigh_faces!, u, v, grid)
    return nothing
end

@kernel function _unweigh_faces!(u, v, grid)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        u[i, j, k] = u[i, j, k] / sqrt(Δzᶠᶜᶜ(i, j, k, grid))
        v[i, j, k] = v[i, j, k] / sqrt(Δzᶜᶠᶜ(i, j, k, grid))
    end
end

# The momentum advection schemes that hold mass fluxes add methods
scheme_mass_fluxes(scheme) = nothing
mass_fluxes(model) = scheme_mass_fluxes(get(model.advection, :momentum, nothing))
mass_fluxes(view::NamedTuple) = view.mass_fluxes   # the acoustic substeps read a view of the model

# Only the split-explicit compressible core carries `S` through continuity, pressure and the acoustic substeps
supports_star_mass_fluxes(dynamics) = false

validate_star_mass_fluxes(grid, momentum_advection, dynamics) = nothing

# Refuse the configurations that would step on such a grid without `S`
function validate_star_mass_fluxes(grid::MultiRegionGrids, momentum_advection, dynamics)
    isnothing(MultiRegion.volume_flux_operator(grid)) && return nothing

    isnothing(scheme_mass_fluxes(momentum_advection)) &&
        throw(ArgumentError("On a grid with a volume_flux_operator, momentum advection must be a momentum-coupled " *
                            "velocity form with reconstruction_geometry VertexFrames, not $(summary(momentum_advection))"))

    supports_star_mass_fluxes(dynamics) ||
        throw(ArgumentError("A volume_flux_operator is supported by CompressibleDynamics only, not $(summary(dynamics))"))

    return nothing
end

flux_momentum(::Nothing, momentum) = momentum
flux_momentum(f::StarMassFluxes, momentum) = (ρu = f.momentum.u, ρv = f.momentum.v, ρw = momentum.ρw)

flux_perturbation(::Nothing, perturbation) = (perturbation.u, perturbation.v)
flux_perturbation(f::StarMassFluxes, perturbation) = (f.perturbation.u, f.perturbation.v)

mass_transport_velocities(model) = mass_transport_velocities(mass_fluxes(model), model.velocities)
mass_transport_velocities(::Nothing, velocities) = velocities
mass_transport_velocities(f::StarMassFluxes, velocities) = (u = f.transport.u, v = f.transport.v, w = velocities.w)

# The halos of the momentum, the velocities and the density must be filled
compute_mass_fluxes!(model) = compute_mass_fluxes!(mass_fluxes(model), model)
compute_mass_fluxes!(::Nothing, model) = nothing

function compute_mass_fluxes!(f::StarMassFluxes, model)
    grid = model.grid
    star_flux!(f, f.momentum, model.momentum.ρu, model.momentum.ρv)
    star_flux!(f, f.normal, model.velocities.u, model.velocities.v)
    density = continuity_density(model.dynamics)
    @apply_regionally launch!(architecture(grid), grid, :xyz, _compute_transport_velocities!,
                              f.transport.u, f.transport.v, grid, f.momentum.u, f.momentum.v, density)
    fill_halo_regions!((f.transport.u, f.transport.v))
    isnothing(f.terrain) || update_terrain_bottom_momentum!(model)
    return nothing
end

# Terrain grids add the method
function update_terrain_bottom_momentum! end

@kernel function _compute_transport_velocities!(u, v, grid, ρu, ρv, ρ)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        u[i, j, k] = ρu[i, j, k] / ℑxᶠᵃᵃ(i, j, k, grid, ρ)
        v[i, j, k] = ρv[i, j, k] / ℑyᵃᶠᵃ(i, j, k, grid, ρ)
    end
end

# S of the momentum perturbation, on all faces of every panel. The halos of the perturbation must be filled
update_perturbation_fluxes!(::Nothing, perturbation) = nothing
update_perturbation_fluxes!(f::StarMassFluxes, perturbation) =
    isnothing(f.terrain) ? apply_star!(f.perturbation.u, f.perturbation.v, perturbation.u, perturbation.v) :
                           star_flux!(f, f.perturbation, perturbation.u, perturbation.v) # the slope terms read its halos

# Replace the accumulated momentum perturbation by S of it: S is linear, so this is the accumulated mass flux
accumulated_mass_flux!(::Nothing, accumulated) = nothing

function accumulated_mass_flux!(f::StarMassFluxes, accumulated)
    fill_halo_regions!((accumulated.u, accumulated.v))
    update_perturbation_fluxes!(f, accumulated)
    @apply_regionally copy_face_pair!(accumulated.u, accumulated.v, f.perturbation.u, f.perturbation.v)
    return nothing
end

function copy_face_pair!(u, v, uˢ, vˢ)
    parent(u) .= parent(uˢ)
    parent(v) .= parent(vˢ)
    return nothing
end
