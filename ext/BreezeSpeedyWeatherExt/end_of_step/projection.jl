#####
##### End of step: projection on the spherical harmonics with an implicit hyperdiffusion
#####

function update_damping!(op, Δt)
    op.damping_time_step[] == Δt && return nothing
    FT = eltype(op.damping)
    l = Array(op.spectral_surface.spectrum.l_indices) .- 1   # degree of each coefficient
    L = op.lmax - 1
    τ = op.hyperdiffusion_time_scale
    p = op.hyperdiffusion_order
    d = @. 1 / (1 + Δt / τ * (l * (l + 1) / (L * (L + 1)))^p)
    copyto!(op.damping, reshape(convert(Vector{FT}, d), :, 1))
    op.damping_time_step[] = Δt
    return nothing
end

# θ = ρθ / ρ, and ρθ = θ ρ, with the layer density ρ = (ΔA + ΔB pˢ) / (g Δz) of the surface pressure pˢ
@inline layer_pressure_thickness(i, j, k, A, B, pˢ) =
    @inbounds (A[i, j, k] - A[i, j, k+1]) + (B[i, j, k] - B[i, j, k+1]) * pˢ[i, j, 1]

@kernel function _divide_by_layer_density!(θ, grid, ρθ, A, B, pˢ, g)
    i, j, k = @index(Global, NTuple)
    @inbounds θ[i, k] = ρθ[i, j, k] * g * Δzᶜᶜᶜ(i, j, k, grid) / layer_pressure_thickness(i, j, k, A, B, pˢ)
end

@kernel function _multiply_by_layer_density!(ρθ, grid, θ, A, B, pˢ, g)
    i, j, k = @index(Global, NTuple)
    @inbounds ρθ[i, j, k] = θ[i, k] * layer_pressure_thickness(i, j, k, A, B, pˢ) / (g * Δzᶜᶜᶜ(i, j, k, grid))
end

@kernel function _keep_layer_mass!(ρc, A, B, pˢ, pˢ⁻)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        Δp⁻ = (A[i, j, k] - A[i, j, k+1]) + (B[i, j, k] - B[i, j, k+1]) * pˢ⁻[i, 1]
        ρc[i, j, k] *= Δp⁻ / layer_pressure_thickness(i, j, k, A, B, pˢ)
    end
end

# The densities whose mass per unit area the projection of the surface pressure keeps: every transported
# density (the water, the other moments of the microphysics and the tracers), which is neither
# transformed nor damped
function projected_mass_densities(model)
    PROJECTION_KEEPS_WATER_MASS[] || return ()
    prognostic = Oceananigans.prognostic_fields(model)
    return map(name -> prognostic[name], transported_scalar_names(model))
end

# Of those, the masses of water, and the densities that are carried per unit of dry air (the other
# moments of the microphysics and the tracers). The projection changes the mass of a layer without a
# flux, at fixed masses of water: what it adds or takes is dry air, and what the dry air holds per
# unit mass stays. A density carried by the dry air therefore follows the mass of the dry air of its
# layer, and one that is uniform per unit of dry air stays so where precipitation has left the last
# degree in the surface pressure. Without water the dry air is the mass of the layer, and its
# densities are kept as the water is.
projected_water_densities(model) = ()
projected_dry_air_densities(model) = ()

function projected_water_densities(model::MoistSpectralHydrostaticModel)
    PROJECTION_KEEPS_WATER_MASS[] || return ()
    prognostic = Oceananigans.prognostic_fields(model)
    return map(name -> prognostic[name], water_mass_names(model))
end

function projected_dry_air_densities(model::MoistSpectralHydrostaticModel)
    PROJECTION_KEEPS_WATER_MASS[] || return ()
    prognostic = Oceananigans.prognostic_fields(model)
    names = filter(name -> name ∉ water_mass_names(model), transported_scalar_names(model))
    return map(name -> prognostic[name], names)
end

@inline water_sum(i, j, k, ::Tuple{}) = false
@inline water_sum(i, j, k, ρqˣ::Tuple) = @inbounds first(ρqˣ)[i, j, k] + water_sum(i, j, k, Base.tail(ρqˣ))

# ρc follows the dry air of its layer: its mass per unit area is multiplied by that of the dry air after
# the projection over that before it, (Δp - g W) / (Δp⁻ - g W), with W the mass of the water of the
# layer, which the projection keeps (`ρqˣ` is the water before the projection).
#
# The masses are those of the surface pressure before the projection. On the σ grid a density is a mass
# per unit of the coordinate, W = ρqᵗ Δz. On a pressure-level grid (`rediagnosed`) a density is read
# with the depth Δp / (g ρ) of the current surface pressure, and the kernel runs after the projection:
# the water before it is W = ρqᵗ Δz Δp⁻ / Δp. With the depth of the projected surface pressure
# instead, W was off by Δp / Δp⁻ and the ratio by q (δp / p)² in every layer whose mass the
# projection changes, always of one sign: 5e-14 per step in the lowest layer of the columns where
# rain leaves the last degree in the surface pressure. `update_state!` will then carry ρc at a fixed
# specific value to the density of the new surface pressure: the factor Δp⁻ / Δp is taken here.
@kernel function _follow_dry_air!(ρc, grid, ρqˣ, A, B, pˢ, pˢ⁻, g, rediagnosed)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        Δp⁻ = (A[i, j, k] - A[i, j, k+1]) + (B[i, j, k] - B[i, j, k+1]) * pˢ⁻[i, 1]
        Δp = layer_pressure_thickness(i, j, k, A, B, pˢ)
        kept = ifelse(rediagnosed, Δp⁻ / Δp, one(Δp))
        gW = water_sum(i, j, k, ρqˣ) * g * Δzᶜᶜᶜ(i, j, k, grid) * kept
        ρc[i, j, k] *= kept * (Δp - gW) / (Δp⁻ - gW)
    end
end

function follow_dry_air!(grid, densities, water, dynamics, pˢ⁻, g)
    rediagnosed = grid isa PressureLevelGrid
    for ρc in densities
        launch!(grid.architecture, grid, :xyz, _follow_dry_air!, ρc, grid, water,
                dynamics.pressure_coefficient, dynamics.surface_pressure_coefficient, dynamics.surface_pressure, pˢ⁻, g, rediagnosed)
    end
    return nothing
end

# Internal prototyping switch (not public API): `false` keeps the mass fractions through the projection
# of the surface pressure instead (on a pressure-level grid)
const PROJECTION_KEEPS_WATER_MASS = Ref(true)

# On the σ grid a density per unit of the coordinate is its mass per unit area, whatever the surface
# pressure. On a pressure-level grid `update_state!` carries the densities at fixed specific values
# with the density of the new surface pressure: scaled here by Δp⁻ / Δp, they keep their mass.
keep_layer_masses!(grid, densities, dynamics, pˢ⁻) = nothing

function keep_layer_masses!(grid::PressureLevelGrid, densities, dynamics, pˢ⁻)
    for ρc in densities
        launch!(grid.architecture, grid, :xyz, _keep_layer_mass!, ρc,
                dynamics.pressure_coefficient, dynamics.surface_pressure_coefficient, dynamics.surface_pressure, pˢ⁻)
    end
    return nothing
end

# The surface pressure on the spherical harmonics below the last degree: at the end of a step, and when
# the surface pressure is set, so that the first step starts from a state that the projection keeps.
# The part of the last degree is taken out of the grid values, which are otherwise left as they are:
# the analysis of a field of the truncation on the octahedral grid is exact to about 1e-11 only, so a
# synthesis of the truncated coefficients would change the mass of every column by that much at every
# step, without a flux, where the dynamics has left nothing to remove.

function HydrostaticEquations.project_surface_pressure!(op::SpectralHorizontalOperator, dynamics)
    pˢ = dynamics.surface_pressure
    grid_data(op.grid_surface) .= surface(pˢ)
    to_spectral!(op.spectral_surface, op.grid_surface, op)
    keep_last_degree!(op.spectral_surface)
    to_grid!(op.grid_surface, op.spectral_surface, op)
    surface(pˢ) .-= grid_data(op.grid_surface)
    return nothing
end

# Internal prototyping switch (not public API). What the projection filters in moist air: `:buoyancy`, the
# density potential temperature at fixed water; `:thermodynamic`, the specific thermodynamic variable of
# the formulation, as in dry air (a control: where a jump of the water is compensated in the density by a
# jump of that variable, the filter smooths one and not the other, and makes a buoyancy anomaly).
const FILTERED_VARIABLE = Ref(:buoyancy)

filters_buoyancy(model) = false
filters_buoyancy(model::MoistSpectralHydrostaticModel) = FILTERED_VARIABLE[] === :buoyancy

# The filter of moist air (design/moist_dynamics.md §4, rule 4): the water is neither transformed nor
# damped, so the filter must not act on what the water compensates. It smooths the density potential
# temperature θᵨ, which the pressure-gradient force reads, and the thermodynamic variable takes the
# increment through the tangent at fixed water, δχ = δθᵨ / a. The state that the last stage has left is
# diagnosed for it: the temperature and the partition of the water (nothing else reads them before the
# `update_state!` that follows the projection), then θᵨ, a = ∂θᵨ/∂χ, and the content Λq of the water.
#
# The tangent is that of the level, the mean of a = ∂θᵨ/∂χ over its columns. The filter is a diffusion along
# the level: it keeps the integral of what it smooths, and the thermodynamic variable must keep its own,
# which is the enthalpy of the level. With the tangent of each cell it does not: along the adjusted
# partition a cloudy cell has about half the tangent of a clear one, so the cloudy cells, which the filter
# cools, gave twice what the clear cells around them received (2 to 12 W m⁻² lost in the global mean once
# the boundary layer was cloudy, at T63 and a time step of 1200 s). With one tangent per level the
# increments of χ sum as those of θᵨ do; the smoothing of θᵨ in a cell is then a / ā of the filter's.
function diagnose_filtered_buoyancy!(θᵨ, a, Λq, model)
    AtmosphereModels.compute_column_thermodynamic_state!(model)
    field = model.dynamics.moisture.density_potential_temperature
    compute_density_potential_temperature!(field, model)
    grid_data(θᵨ) .= columns(field)
    compute_filter_tangent!(grid_columns(a), grid_columns(Λq), model.formulation, model.microphysics, model)
    replace_by_level_mean!(grid_data(a), model.grid)
    return nothing
end

# The mean of `a` (N × Nz) over the columns of every level, weighted by their areas, in every column
function replace_by_level_mean!(a, grid)
    area = parent(grid.Azᶜᶜᵃ)
    a .= sum(a .* area, dims = 1) ./ sum(area)
    return nothing
end

# ρχ of the filtered state with the layer density of the projected surface pressure pˢ. θᵨ⁺ is the
# filtered θᵨ. Where the projection has changed the mass of a layer, from Δp⁻ to Δp, at fixed masses of
# water, the mass fractions have changed by qˣ (Δp⁻ / Δp - 1), and χ takes the content of that change,
# as for any change of the water alone (§4, rule 3): `content` is 1 then, 0 when the mass fractions are kept.
@kernel function _multiply_filtered_by_layer_density!(ρχ, grid, χ, θᵨ, θᵨ⁺, a, Λq, content, A, B, pˢ, pˢ⁻, g)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        Δp = layer_pressure_thickness(i, j, k, A, B, pˢ)
        Δp⁻ = (A[i, j, k] - A[i, j, k+1]) + (B[i, j, k] - B[i, j, k+1]) * pˢ⁻[i, 1]
        δχ = (θᵨ⁺[i, k] - θᵨ[i, k]) / a[i, k] - content * Λq[i, k] * (Δp⁻ / Δp - 1)
        ρχ[i, j, k] = (χ[i, k] + δχ) * Δp / (g * Δzᶜᶜᶜ(i, j, k, grid))
    end
end

function spectral_projection!(model, Δt)
    op = model.dynamics.horizontal_operator
    grid = model.grid
    arch = grid.architecture
    dynamics = model.dynamics
    G = op.grid_scratch
    S = op.spectral_scratch
    c = op.coslat
    g = model.thermodynamic_constants.gravitational_acceleration
    A = dynamics.pressure_coefficient
    B = dynamics.surface_pressure_coefficient
    pˢ = dynamics.surface_pressure
    ρθ = thermodynamic_density(model.formulation)
    buoyancy = filters_buoyancy(model)

    update_damping!(op, Δt)
    d = op.damping

    # Moist air: θᵨ of the new state in Πˣ, its tangent in Πʸ and the content of the water in Eʸ (free
    # scratch until the next tendencies)
    buoyancy && diagnose_filtered_buoyancy!(G.Πˣ, G.Πʸ, G.Eʸ, model)

    # θ of the new state, with the layer density of the surface pressure before its projection
    launch!(arch, grid, :xyz, _divide_by_layer_density!, grid_data(G.work), grid, ρθ, A, B, pˢ, g)

    # Surface pressure. The dynamics leaves it below the last degree (`grid_divergence!`): the projection
    # changes it only where the column physics has changed the mass of a column on the grid, and then
    # the water and the tracers keep their masses per unit area.
    mass_densities = projected_mass_densities(model)
    dry_air_densities = projected_dry_air_densities(model)
    water = projected_water_densities(model)
    pˢ⁻ = view(grid_data(G.Fq), :, 1:1)
    (isempty(mass_densities) && !buoyancy) || (pˢ⁻ .= surface(pˢ))
    HydrostaticEquations.project_surface_pressure!(op, dynamics)
    if isempty(dry_air_densities)
        isempty(mass_densities) || keep_layer_masses!(grid, mass_densities, dynamics, pˢ⁻)
    else
        # What the dry air carries first: it reads the water before the water is scaled
        follow_dry_air!(grid, dry_air_densities, water, dynamics, pˢ⁻, g)
        keep_layer_masses!(grid, water, dynamics, pˢ⁻)
    end

    if buoyancy
        # The density potential temperature, damped; the thermodynamic variable follows at fixed water,
        # then its density with the projected surface pressure
        to_spectral!(S.a, G.Πˣ, op)
        S.a.data .*= d
        truncate_last_degree!(S.a)
        to_grid!(G.Eˣ, S.a, op)
        content = convert(eltype(grid), !isempty(mass_densities))
        launch!(arch, grid, :xyz, _multiply_filtered_by_layer_density!, ρθ, grid, grid_data(G.work),
                grid_data(G.Πˣ), grid_data(G.Eˣ), grid_data(G.Πʸ), grid_data(G.Eʸ), content, A, B, pˢ, pˢ⁻, g)
    else
        # Potential temperature, damped, then its density with the projected surface pressure
        to_spectral!(S.a, G.work, op)
        S.a.data .*= d
        truncate_last_degree!(S.a)
        to_grid!(G.work, S.a, op)
        launch!(arch, grid, :xyz, _multiply_by_layer_density!, ρθ, grid, grid_data(G.work), A, B, pˢ, g)
    end

    # Velocities, through the damped vorticity and divergence
    u = columns(model.velocities.u)
    v = columns(model.velocities.v)
    grid_data(G.U) .= u ./ c
    grid_data(G.V) .= v ./ c
    to_spectral!(S.a, G.U, op)
    to_spectral!(S.b, G.V, op)
    curl!(S.c, S.a, S.b, op.transform; radius = op.radius)
    divergence!(S.d, S.a, S.b, op.transform; radius = op.radius)
    S.c.data .*= d
    S.d.data .*= d
    UV_from_vordiv!(S.a, S.b, S.c, S.d, op.transform; radius = op.radius)
    to_grid!(G.U, S.a, op; unscale_coslat = true)
    to_grid!(G.V, S.b, op; unscale_coslat = true)
    u .= grid_data(G.U)
    v .= grid_data(G.V)

    return nothing
end

# The end of the step: the water that the stages have left negative is filled, then the projection
function AtmosphereModels.implicit_dynamics_step!(dynamics::SpectralHydrostaticDynamics, model, Δt)
    fill_negative_water!(model)
    spectral_projection!(model, Δt)
    step_vertical_diffusion!(dynamics.vertical_diffusion, model, Δt)
    return nothing
end
