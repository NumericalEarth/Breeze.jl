#####
##### Terrain on a conformal cubed sphere with a `volume_flux_operator`
#####
##### The horizontal momentum is density times the line mean of the velocity, and the flux through a coordinate
##### surface is built from the fluxes through the cell faces, `M = S ρu`: the same as in continuity. Every place
##### where the terrain slope multiplies a horizontal momentum, or a force on it, applies `S` first. The slope
##### kernels are given the result as a `StarFlux`, which selects `star_slope_projection`; without a
##### `volume_flux_operator` they are given the momentum itself.
#####

# The slope projection of the face fluxes on the z face: half the sum, over the four side faces, of the flux times
# the terrain height difference across the face, per unit cell area. It is the transpose of the chain-rule term of
# the horizontal pressure gradient.
@inline x_slope_flux(i, j, k, grid, F) =
    Δxᶠᶜᶠ(i, j, k, grid) * Δyᶠᶜᶠ(i, j, k, grid) * ∂z∂x(i, j, k, grid, Face()) * ℑzᵃᵃᶠ(i, j, k, grid, F)

@inline y_slope_flux(i, j, k, grid, F) =
    Δxᶜᶠᶠ(i, j, k, grid) * Δyᶜᶠᶠ(i, j, k, grid) * ∂z∂y(i, j, k, grid, Face()) * ℑzᵃᵃᶠ(i, j, k, grid, F)

@inline star_slope_projection(i, j, k, grid, Fᵘ, Fᵛ) =
    (x_slope_flux(i, j, k, grid, Fᵘ) + x_slope_flux(i+1, j, k, grid, Fᵘ) +
     y_slope_flux(i, j, k, grid, Fᵛ) + y_slope_flux(i, j+1, k, grid, Fᵛ)) / (2 * Azᶜᶜᶠ(i, j, k, grid))

# The storage over terrain, or `nothing`
terrain_star(model) = terrain_star_storage_of(AtmosphereModels.mass_fluxes(model))
terrain_star_storage_of(::Nothing) = nothing
terrain_star_storage_of(f::StarMassFluxes) = f.terrain

# The pair `(u, v)` as the slope kernels read it: itself, or the stored `S` of it
@inline slope_pair(::Nothing, ::Val, u, v) = (u, v)
@inline slope_pair(terrain, ::Val{name}, u, v) where name =
    (StarFlux(getproperty(terrain, name).u), StarFlux(getproperty(terrain, name).v))

# The same for the momentum of the last `compute_mass_fluxes!`, whose `S` the momentum advection scheme holds
advected_slope_pair(model) = advected_slope_pair(terrain_star(model), model)
advected_slope_pair(::Nothing, model) = (model.momentum.ρu, model.momentum.ρv)

function advected_slope_pair(terrain, model)
    f = AtmosphereModels.mass_fluxes(model)
    return (StarFlux(f.momentum.u), StarFlux(f.momentum.v))
end

# Store `S` of the pair `(u, v)` under `name`; nothing to do without an operator
store_star_fluxes!(model, name, u, v) = store_star_fluxes!(terrain_star(model), model, name, u, v)
store_star_fluxes!(::Nothing, model, ::Val, u, v) = nothing

function store_star_fluxes!(terrain, model, ::Val{name}, u, v) where name
    AtmosphereModels.star_flux!(AtmosphereModels.mass_fluxes(model), getproperty(terrain, name), u, v)
    return nothing
end

#####
##### The kinematic bottom
#####

# ρw at the surface is the slope projection of `M`, which needs more than the point values a boundary condition
# reads: it is computed beforehand into a two-dimensional array per panel, the parameters of the condition
@inline stored_bottom_ρw(i, j, grid, clock, model_fields, bottom) = @inbounds bottom[i, j, 1]

star_bottom_momentum(grid) = nothing
star_bottom_momentum(grid::MultiRegionGrids) =
    isnothing(MultiRegion.volume_flux_operator(grid)) ? nothing : Field{Center, Center, Nothing}(grid)

stored_bottom_boundary_conditions(ρw_bcs, bottom) =
    FieldBoundaryConditions(; west = ρw_bcs.west, east = ρw_bcs.east,
                              south = ρw_bcs.south, north = ρw_bcs.north,
                              bottom = NormalFlowBoundaryCondition(stored_bottom_ρw; discrete_form = true,
                                                                   parameters = bottom),
                              top = ρw_bcs.top, immersed = ρw_bcs.immersed)

# Set the surface value from the current horizontal momentum, whose halos are filled, and refill ρw
function AtmosphereModels.update_terrain_bottom_momentum!(model)
    ρu, ρv, ρw = model.momentum
    store_star_fluxes!(model, Val(:surface), ρu, ρv)
    surface = terrain_star(model).surface
    @apply_regionally launch_stored_bottom!(ρw, model.grid, surface.u, surface.v)
    fill_halo_regions!(ρw, boundary_condition_args(model)...)
    return nothing
end

function launch_stored_bottom!(ρw, grid, Mᵘ, Mᵛ)
    bottom = ρw.boundary_conditions.bottom.condition.parameters
    launch!(architecture(grid), grid, :xy, _store_bottom_ρw!, bottom, grid, StarFlux(Mᵘ), StarFlux(Mᵛ))
    return nothing
end

@kernel function _store_bottom_ρw!(bottom, grid, Mᵘ, Mᵛ)
    i, j = @index(Global, NTuple)
    @inbounds bottom[i, j, 1] = star_slope_projection(i, j, 1, grid, Mᵘ, Mᵛ)
end

refresh_terrain_bottom!(model) = refresh_terrain_bottom!(terrain_star(model), model)
refresh_terrain_bottom!(::Nothing, model) = nothing
refresh_terrain_bottom!(terrain, model) = AtmosphereModels.update_terrain_bottom_momentum!(model)

#####
##### Slow tendencies: `S` of the horizontal momentum tendency less the stage-entry pressure force
#####

prepare_slope_forces!(substepper, model) = prepare_slope_forces!(terrain_star(model), substepper, model)
prepare_slope_forces!(::Nothing, substepper, model) = nothing

function prepare_slope_forces!(terrain, substepper, model)
    @apply_regionally launch_slope_forces!(terrain.forces, substepper, model)
    fill_halo_regions!((terrain.forces.u, terrain.forces.v))
    store_star_fluxes!(model, Val(:slow), terrain.forces.u, terrain.forces.v)
    return nothing
end

function launch_slope_forces!(forces, substepper, model)
    grid = model.grid
    arch = architecture(grid)
    Gⁿ = model.timestepper.Gⁿ
    dynamics = model.dynamics
    ∇pᴸ = substepper.stage_pressure_gradient
    x_parameters, y_parameters = AtmosphereModels.horizontal_momentum_tendency_kernel_parameters(model)
    launch!(arch, grid, x_parameters, _compute_stage_x_pressure_gradient!, ∇pᴸ.x, grid, dynamics)
    launch!(arch, grid, y_parameters, _compute_stage_y_pressure_gradient!, ∇pᴸ.y, grid, dynamics)
    launch!(arch, grid, :xyz, _compute_x_slope_force!, forces.u, grid, dynamics, Gⁿ.ρu, ∇pᴸ)
    launch!(arch, grid, :xyz, _compute_y_slope_force!, forces.v, grid, dynamics, Gⁿ.ρv, ∇pᴸ)
    return nothing
end

@kernel function _compute_x_slope_force!(F, grid, dynamics, G, ∇pᴸ)
    i, j, k = @index(Global, NTuple)
    @inbounds F[i, j, k] = G[i, j, k] - dry_mass_weightedᶠᶜᶜ(i, j, k, grid, dynamics, stage_x_pressure_gradient, ∇pᴸ)
end

@kernel function _compute_y_slope_force!(F, grid, dynamics, G, ∇pᴸ)
    i, j, k = @index(Global, NTuple)
    @inbounds F[i, j, k] = G[i, j, k] - dry_mass_weightedᶜᶠᶜ(i, j, k, grid, dynamics, stage_y_pressure_gradient, ∇pᴸ)
end

#####
##### Substeps: `S` of the perturbation pressure gradients
#####

# The perturbation (ρθ)′ with `S` of its dry-mass-weighted horizontal pressure gradient, for `_build_vertical_rhs!`
struct SlopedPerturbation{D, U, V}
    data :: D
    u :: U
    v :: V
end

Adapt.adapt_structure(to, ϕ::SlopedPerturbation) =
    SlopedPerturbation(adapt(to, ϕ.data), adapt(to, ϕ.u), adapt(to, ϕ.v))

@inline Base.getindex(ϕ::SlopedPerturbation, i, j, k) = @inbounds ϕ.data[i, j, k]

sloped_perturbation(::Nothing, ::Val, ρθ′) = ρθ′
sloped_perturbation(terrain, ::Val{name}, ρθ′) where name =
    SlopedPerturbation(ρθ′, getproperty(terrain, name).u, getproperty(terrain, name).v)

@inline terrain_horizontal_linearized_pressure_gradient_correction(i, j, k, grid,
                                                                  dynamics::TerrainCompressibleDynamics,
                                                                  ρθ′::SlopedPerturbation, Cᴸ) =
    star_slope_projection(i, j, k, grid, ρθ′.u, ρθ′.v)

# The halos of (ρθ)′ and of its predictor must be filled
prepare_slope_pressure_forces!(substepper, model) =
    prepare_slope_pressure_forces!(terrain_star(model), substepper, model)
prepare_slope_pressure_forces!(::Nothing, substepper, model) = nothing

function prepare_slope_pressure_forces!(terrain, substepper, model)
    for (name, ρθ′) in ((Val(:new), substepper.density_potential_temperature_predictor),
                        (Val(:old), substepper.density_potential_temperature_perturbation))
        gradient = terrain.gradient
        @apply_regionally launch_perturbation_gradient!(gradient, model, ρθ′,
                                                        substepper.linearization_pressure_coefficient)
        fill_halo_regions!((gradient.u, gradient.v))
        store_star_fluxes!(model, name, gradient.u, gradient.v)
    end
    return nothing
end

function launch_perturbation_gradient!(gradient, model, ρθ′, Cᴸ)
    grid = model.grid
    arch = architecture(grid)
    launch!(arch, grid, :xyz, _compute_x_perturbation_gradient!, gradient.u, grid, model.dynamics, ρθ′, Cᴸ)
    launch!(arch, grid, :xyz, _compute_y_perturbation_gradient!, gradient.v, grid, model.dynamics, ρθ′, Cᴸ)
    return nothing
end

@kernel function _compute_x_perturbation_gradient!(F, grid, dynamics, ρθ′, Cᴸ)
    i, j, k = @index(Global, NTuple)
    @inbounds F[i, j, k] = dry_mass_weightedᶠᶜᶜ(i, j, k, grid, dynamics, ∇ˣp′, ρθ′, Cᴸ)
end

@kernel function _compute_y_perturbation_gradient!(F, grid, dynamics, ρθ′, Cᴸ)
    i, j, k = @index(Global, NTuple)
    @inbounds F[i, j, k] = dry_mass_weightedᶜᶠᶜ(i, j, k, grid, dynamics, ∇ʸp′, ρθ′, Cᴸ)
end

#####
##### Stage end: the recovered ρw takes the slope projection of `S` of the momentum perturbation
#####

perturbation_slope_pair(substepper, model) = perturbation_slope_pair(terrain_star(model), substepper, model)

perturbation_slope_pair(::Nothing, substepper, model) =
    (substepper.momentum_perturbation.u, substepper.momentum_perturbation.v)

function perturbation_slope_pair(terrain, substepper, model)
    u = substepper.momentum_perturbation.u
    v = substepper.momentum_perturbation.v
    fill_halo_regions!((u, v))
    fluxes = AtmosphereModels.mass_fluxes(model)
    AtmosphereModels.update_perturbation_fluxes!(fluxes, substepper.momentum_perturbation)
    return (StarFlux(fluxes.perturbation.u), StarFlux(fluxes.perturbation.v))
end
