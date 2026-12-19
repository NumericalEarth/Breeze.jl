#####
##### End of step: projection on the spherical harmonics with an implicit hyperdiffusion
#####

function update_damping!(op, Δt)
    FT = eltype(op.damping)
    # Compared and stored in FT, the type of the key, so that a Δt that is not an FT number keeps the damping
    op.damping_time_step[] == convert(FT, Δt) && return nothing
    l = Array(op.spectral_surface.spectrum.l_indices) .- 1   # degree of each coefficient
    L = op.lmax - 1
    τ = op.hyperdiffusion_time_scale
    p = op.hyperdiffusion_order
    d = @. 1 / (1 + Δt / τ * (l * (l + 1) / (L * (L + 1)))^p)
    copyto!(op.damping, reshape(convert(Vector{FT}, d), :, 1))
    op.damping_time_step[] = convert(FT, Δt)
    return nothing
end

# θ = ρθ / ρ, and ρθ = θ ρ, with the layer density ρ = (ΔA + ΔB pˢ) / (g Δz) of the surface pressure pˢ
@inline layer_pressure_thickness(i, j, k, A, B, pˢ) = layer_pressure_thickness(i, j, k, A, B, @inbounds pˢ[i, j, 1])
@inline layer_pressure_thickness(i, j, k, A, B, pˢ::Number) =
    @inbounds (A[i, j, k] - A[i, j, k+1]) + (B[i, j, k] - B[i, j, k+1]) * pˢ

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

#####
##### The transported scalars on the spherical harmonics (MIS)
#####
##### With the multirate stepper every transported density (`transported_scalar_names`: the water, the other
##### moments of the microphysics, the tracers) is a spectral prognostic as θ is: at the end of every step its
##### specific value c = ρc / ρ is analysed, damped by the implicit hyperdiffusion of the dynamics, truncated
##### below the last degree and synthesised, so that the whole increment of the step (transport and physics)
##### is truncated and diffused, as SpeedyWeather does. No coefficients are stored: the grid field is the
##### synthesis, and its analysis returns them to rounding, so checkpoints are those of the grid fields.
#####
##### The water is projected as its mass fraction c = ρq / ρ, and every other density (the other moments of the
##### microphysics, the tracers) as its value per unit of dry air c = ρc / ρᵈ, which the column physics and the
##### projection of the surface pressure keep (`follow_dry_air!`): a tracer uniform per unit of dry air stays so.
##### c is read with the state before the projection and multiplied by the density of the state after it (the
##### projected surface pressure and the projected water), as θ is: the projection keeps the mass fractions
##### of the layer, not its masses of water. The area mean of c over each level is taken out before the
##### analysis and added to the synthesis, as that of the surface pressure is: the transform's rounding is
##### then relative to the deviations, and a uniform c is kept bit for bit. The global mass of every projected
##### density is then restored to rounding by the fixer of the projection (`restore_global_masses!`), measured
##### before it.
#####
##### The semi-Lagrangian stepper keeps its scalars on the grid (it never projects them): see
##### `projects_transported_scalars`.
#####

# Internal prototyping switch (not public API): which transported scalars the multirate stepper projects:
# `:all`, `:vapour` (the moisture density alone), `:vapour_tracers` (the moisture density and the passive
# tracers of `model.tracers`, with the condensate and its moments on the grid) or `:none` (the grid scalars
# of before, bit for bit)
const MIS_SPECTRAL_SCALARS = Ref(:all)

# Whether the time stepper of the model projects its transported scalars; the multirate stepper has its
# own method (`exponential_multirate_infinitesimal_step.jl`)
projects_transported_scalars(model) = false

moisture_density_names(model) = ()
moisture_density_names(model::MoistSpectralHydrostaticModel) = (AtmosphereModels.moisture_prognostic_name(model.microphysics),)

# The tracers of `model.tracers` that are passive: not the ones that the turbulence closure carries with its own
# equation (for a TKE closure the density of turbulent kinetic energy, a positive variable with sources and
# sinks, which the closure steps: smoothing it would be a change of the physics, not of the transport)
closure_tracer_names(closure) = Tuple(Oceananigans.TurbulenceClosures.closure_required_tracers(closure))
passive_tracer_names(model) = Tuple(name for name in keys(model.tracers) if name ∉ closure_tracer_names(model.closure) && name !== TKE_NAME)

# The names of the densities that the end of the step projects: the water first, since the others are read
# per unit of dry air, with the projected water
function spectral_scalar_names(model)
    projects_transported_scalars(model) || return ()
    mode = MIS_SPECTRAL_SCALARS[]
    mode === :none && return ()
    names = Tuple(transported_scalar_names(model))
    if mode === :all
        water = model isa MoistSpectralHydrostaticModel ? Tuple(water_mass_names(model)) : ()
        return (filter(name -> name ∈ water, names)..., filter(name -> name ∉ water, names)...)
    end
    vapour = filter(name -> name ∈ moisture_density_names(model), names)
    mode === :vapour && return vapour
    mode === :vapour_tracers && return (vapour..., filter(name -> name ∈ passive_tracer_names(model), names)...)
    throw(ArgumentError("MIS_SPECTRAL_SCALARS must be :all, :vapour, :vapour_tracers or :none, got :$mode"))
end

# The water that the dry air of a cell is its layer density less of, for each projected density: none for the
# water itself (c = ρq / ρ), all of it for the others (c = ρc / ρᵈ)
function projected_scalar_water(model, names)
    water = all_water_densities(model)
    water_names = model isa MoistSpectralHydrostaticModel ? Tuple(water_mass_names(model)) : ()
    return map(name -> name ∈ water_names ? () : water, names)
end

# The indices of the projected water and of the other projected densities, which are read per unit of dry
# air: the masses of the water are restored before the others are multiplied by the dry air, so that a
# global factor on the water does not change the dry air under them after their projection
function projected_parts(model, names)
    water = model isa MoistSpectralHydrostaticModel ? Tuple(water_mass_names(model)) : ()
    nw = count(name -> name ∈ water, names)
    return 1:nw, nw+1:length(names)
end

# The fixer's measure before the projection, kept apart from the workspaces that a second measure reuses
detached(before::AbstractArray) = copy(before)
detached(before) = before

# Every density of water (whether or not projected): the dry air of a cell is its layer density less these
all_water_densities(model) = ()
all_water_densities(model::MoistSpectralHydrostaticModel) =
    map(name -> Oceananigans.prognostic_fields(model)[name], Tuple(water_mass_names(model)))

# The densities that the projection keeps on the grid when it projects those named `projected`: their layer
# masses (water) or what the dry air of their layer carries (the others) follow the surface pressure as before
function kept_scalar_densities(model, projected)
    PROJECTION_KEEPS_WATER_MASS[] || return (; mass = (), water = (), dry_air = ())
    prognostic = Oceananigans.prognostic_fields(model)
    names = filter(name -> name ∉ projected, Tuple(transported_scalar_names(model)))
    field(name) = prognostic[name]
    mass = map(field, names)
    model isa MoistSpectralHydrostaticModel || return (; mass, water = (), dry_air = ())
    water_names = Tuple(water_mass_names(model))
    water = map(field, filter(name -> name ∈ water_names, names))
    dry_air = map(field, filter(name -> name ∉ water_names, names))
    return (; mass, water, dry_air)
end

# What the projection of the surface pressure does to the densities kept on the grid (as `spectral_projection!`
# without projected scalars does to all of them), from the water before it is scaled or projected
function keep_unprojected_densities!(grid, kept, water, dynamics, pˢ⁻, g)
    if isempty(kept.dry_air)
        isempty(kept.mass) || keep_layer_masses!(grid, kept.mass, dynamics, pˢ⁻)
    else
        follow_dry_air!(grid, kept.dry_air, water, dynamics, pˢ⁻, g)
        keep_layer_masses!(grid, kept.water, dynamics, pˢ⁻)
    end
    return nothing
end

# The content of the change of the mass fractions that the buoyancy filter gives the thermodynamic variable
# (`_multiply_filtered_by_layer_density!`): none when the moisture density is projected, since its mass
# fraction is then what the projection keeps. Where the vapour alone is projected the condensate keeps its
# layer masses, and its (small) content is neglected with that of the vapour, since Λq is that of all the water.
filtered_water_content(model, projected, kept) =
    !isempty(kept.mass) && isempty(filter(name -> name ∈ moisture_density_names(model), projected))

# c = ρc / (ρ - W), with the layer density ρ of the surface pressure and W the water `ρqˣ` (none for the water
# itself), into c[i, k]
@kernel function _specific_scalar!(c, grid, ρc, ρqˣ, A, B, pˢ, g)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        ρ = layer_pressure_thickness(i, j, k, A, B, pˢ) / (g * Δzᶜᶜᶜ(i, j, k, grid))
        c[i, k] = ρc[i, j, k] / (ρ - water_sum(i, j, k, ρqˣ))
    end
end

# ρc = (c + c̄) (ρ - W), with the density of the projected surface pressure and the projected water, and the
# level means c̄ (1 × Nz) that the analysis did not take
@kernel function _scalar_density!(ρc, grid, c, c̄, ρqˣ, A, B, pˢ, g)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        ρ = layer_pressure_thickness(i, j, k, A, B, pˢ) / (g * Δzᶜᶜᶜ(i, j, k, grid))
        ρc[i, j, k] = (c[i, k] + c̄[1, k]) * (ρ - water_sum(i, j, k, ρqˣ))
    end
end

# The area-weighted mean of every column of `c` (N × n): on the levels of a field, its level means
level_means(c, grid) = sum(c .* parent(grid.Azᶜᶜᵃ), dims=1) ./ sum(parent(grid.Azᶜᶜᵃ))

# The specific values of the densities `projected` (see `projected_scalar_water`) with the state before the
# projection, less their level means, field by field: new arrays, with their means
function specific_scalars(projected, water, model, g)
    grid = model.grid
    dynamics = model.dynamics
    A, B, pˢ = dynamics.pressure_coefficient, dynamics.surface_pressure_coefficient, dynamics.surface_pressure
    N, _, Nz = size(grid)
    return map(projected, water) do ρc, ρqˣ
        c = similar(parent(ρc), eltype(grid), N, Nz)
        launch!(grid.architecture, grid, :xyz, _specific_scalar!, c, grid, ρc, ρqˣ, A, B, pˢ, g)
        c̄ = level_means(c, grid)
        c .-= c̄
        (c, c̄)
    end
end

# The projection of the densities `projected` field by field, through the grid variable `C` and the spectral
# variable `Ŝ`, from their specific values `specific` (`specific_scalars`): the water first
function project_scalars!(projected, specific, water, model, C, Ŝ, op, g)
    grid = model.grid
    dynamics = model.dynamics
    A, B, pˢ = dynamics.pressure_coefficient, dynamics.surface_pressure_coefficient, dynamics.surface_pressure
    for (ρc, (c, c̄), ρqˣ) in zip(projected, specific, water)
        grid_data(C) .= c
        to_spectral!(Ŝ, C, op)
        Ŝ.data .*= op.damping
        truncate_last_degree!(Ŝ)
        to_grid!(C, Ŝ, op)
        launch!(grid.architecture, grid, :xyz, _scalar_density!, ρc, grid, grid_data(C), c̄, ρqˣ, A, B, pˢ, g)
    end
    return nothing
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
#
# The grid holds more values than the truncation has coefficients (10944 columns against 2016 complex
# harmonics below the last degree at T63 on the octahedral grid), and every spectral operator of the
# dynamics (the divergence of the mass flux, the gradients of the pressure-gradient force, the fast
# operator of the time stepper) reads and writes the part of a field on the harmonics only. The dynamics
# therefore leaves the rest of the surface pressure as it finds it, and cannot remove it: the column
# physics puts mass there (precipitation takes it out of a column and evaporation adds it, column by
# column), and what it puts there stays. With `:last_degree`, which took only the last degree out of the
# grid values, that part grew without bound where the difference of evaporation and precipitation between
# neighbouring columns is steady: 17 hPa in the root mean square and -408 to +252 hPa in single columns
# in the mean of days 1350 to 1380 of a T63 L49 run with prescribed sea surface temperatures, which
# failed at day 1402, while the part of its surface pressure on the harmonics stayed between 565 and
# 1021 hPa.
# `:truncation` (the default) replaces the grid values by the synthesis of the coefficients below the last
# degree. The analysis of a field of the truncation is exact to rounding only (about 1e-11 relative in
# Float64, 1e-7 in Float32), so the projection changes the mass of every column by that much at every
# step without a flux; `spectral_projection!` keeps the masses of the water and of what the dry air
# carries through it (`keep_layer_masses!`, `follow_dry_air!`).
#
# The mass of the atmosphere, the harmonic l = 0, must not take that error: an analysis followed by a
# synthesis returns a uniform field times a factor that differs from 1 by the rounding of the transform,
# always on the same side, and 1e-7 of 1000 hPa at every step is a source of mass (0.4 Pa per day in
# Float32 at T63 and a time step of 1200 s). The deviation from the area mean is therefore what is
# transformed, and the mean is added to its synthesis: the error of the transform is then relative to the
# deviations, whose mean is zero, and a uniform surface pressure is kept bit for bit.
#
# Internal prototyping switch (not public API): `:last_degree` is the previous projection.
const SURFACE_PRESSURE_PROJECTION = Ref(:truncation)

# The area mean of the surface pressure, as a 1 × 1 array on the architecture of the grid
# (in the workspaces `key` of the transform `T` when it keeps them: the same sums, without allocations)
function area_mean(pˢ, T = nothing, key = :area_mean, weighted_key = :area_mean_weighted)
    area = parent(pˢ.grid.Azᶜᶜᵃ)
    T isa BatchedSpectralTransform || return sum(surface(pˢ) .* area, dims = 1) ./ sum(area, dims = 1)
    s = surface(pˢ)
    FT = eltype(s)
    weighted = workspace(T, weighted_key, s, FT, size(s)...)
    weighted .= s .* area
    mean = sum!(workspace(T, key, s, FT, 1, 1), weighted)
    ws = T.scratch.workspaces
    total = ws.area_total
    if size(total) != (1, 1)
        total = sum(area, dims = 1)
        total isa typeof(ws.area_total) && (ws.area_total = total)
    end
    mean ./= total
    return mean
end

function HydrostaticEquations.project_surface_pressure!(op::SpectralHorizontalOperator, dynamics)
    pˢ = dynamics.surface_pressure
    if SURFACE_PRESSURE_PROJECTION[] === :truncation
        p̄ = area_mean(pˢ)
        grid_data(op.grid_surface) .= surface(pˢ) .- p̄
        to_spectral!(op.spectral_surface, op.grid_surface, op)
        truncate_last_degree!(op.spectral_surface)
        to_grid!(op.grid_surface, op.spectral_surface, op)
        surface(pˢ) .= p̄ .+ grid_data(op.grid_surface)
    else
        grid_data(op.grid_surface) .= surface(pˢ)
        to_spectral!(op.spectral_surface, op.grid_surface, op)
        keep_last_degree!(op.spectral_surface)
        to_grid!(op.grid_surface, op.spectral_surface, op)
        surface(pˢ) .-= grid_data(op.grid_surface)
    end
    return nothing
end

# Internal prototyping switch (not public API). What the projection filters in moist air: `:buoyancy`, the
# density potential temperature at fixed water; `:thermodynamic`, the specific thermodynamic variable of
# the formulation, as in dry air (a control: where a jump of the water is compensated in the density by a
# jump of that variable, the filter smooths one and not the other, and makes a buoyancy anomaly).
const FILTERED_VARIABLE = Ref(:buoyancy)

filters_buoyancy(model) = false
filters_buoyancy(model::MoistSpectralHydrostaticModel) = FILTERED_VARIABLE[] === :buoyancy

# The filter of moist air: the water is neither transformed nor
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
function replace_by_level_mean!(a, grid, T = nothing)
    area = parent(grid.Azᶜᶜᵃ)
    if T isa BatchedSpectralTransform   # the same sums, without allocations or a copy to the host per call
        FT = eltype(a)
        weighted = workspace(T, :level_mean_weighted, a, FT, size(a)...)
        weighted .= a .* area
        sums = sum!(workspace(T, :level_mean_sums, a, FT, 1, size(a, 2)), weighted)
        ws = T.scratch.workspaces
        total = ws.area_sum isa eltype(area) && !iszero(ws.area_sum) ? ws.area_sum : sum(area)
        total isa typeof(ws.area_sum) && (ws.area_sum = total)
        a .= sums ./ total
    else
        a .= sum(a .* area, dims=1) ./ sum(area)
    end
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

# The mass of a density carried by the dry air in every cell, and its ratio to the dry air of the cell
# (both with the depths and the surface pressure of the state before the projection)
@kernel function _cell_masses!(m, r, grid, ρc, ρqˣ, A, B, pˢ, g)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        Δz = Δzᶜᶜᶜ(i, j, k, grid)
        ρᵈ = layer_pressure_thickness(i, j, k, A, B, pˢ) / (g * Δz) - water_sum(i, j, k, ρqˣ)
        m[i, k] = Azᶜᶜᵃ(i, j, k, grid) * Δz * ρc[i, j, k]
        r[i, k] = ρc[i, j, k] / ρᵈ
    end
end

# Adds the share δ ρᵈ of a global mass correction to every cell: δ = (M⁰ - M) / Mᵈ, with the dry air of the cell
# from the surface pressure after the projection
@kernel function _add_dry_air_share!(ρc, grid, δ, ρqˣ, A, B, pˢ, g)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        Δz = Δzᶜᶜᶜ(i, j, k, grid)
        ρᵈ = layer_pressure_thickness(i, j, k, A, B, pˢ) / (g * Δz) - water_sum(i, j, k, ρqˣ)
        ρc[i, j, k] += δ * ρᵈ
    end
end

# The sum of the cell masses in the float type of the grid, compensated (Neumaier), on the host
function compensated_sum(m)
    x = Array(m)
    total = zero(eltype(x))
    carry = zero(eltype(x))
    for a in x
        t = total + a
        carry += ifelse(abs(total) ≥ abs(a), (total - t) + a, (a - t) + total)
        total = t
    end
    return total + carry
end

function global_mass!(m, r, grid, ρc, water, dynamics, g)
    launch!(grid.architecture, grid, :xyz, _cell_masses!, m, r, grid, ρc, water, dynamics.pressure_coefficient,
            dynamics.surface_pressure_coefficient, dynamics.surface_pressure, g)
    return compensated_sum(m)
end

# Whether a density is uniform per unit of dry air to rounding (its ratios `r` to the dry air of the cells)
function uniform_ratio(r)
    lo, hi = extrema(r)
    return hi - lo ≤ 16 * eps(eltype(r)) * max(abs(lo), abs(hi))
end

# Following the dry air of each layer keeps the ratio ρc / ρᵈ of every cell, and the projection moves dry
# air between the columns: the global mass of a density that is not uniform per unit of dry air changes by
# Σ (ρc / ρᵈ - its mean) δmᵈ (2e-9 relative per projection in the unit tests). It is restored by a
# global factor M₀ / M when the density has a global mass of one clear sign (`dominant`: |M₀| ≥ Σ|m| / 2,
# so at most a quarter of its absolute mass has the other sign; a positive tracer with small undershoots
# is one). For any other density (sign-indefinite, or a global mass near zero) that factor is arbitrary,
# so the difference M₀ - M is added instead in proportion to the dry air of each cell: its ratio to the
# dry air changes by the same (M₀ - M) / Mᵈ everywhere. A density that is uniform per unit of dry air to
# rounding keeps its mass, as the dry air does, and is left untouched, so its constancy is kept bit for
# bit. The water keeps its own masses layer by layer (`keep_layer_masses!`). Both masses are read with
# the cell volumes of the grid as it stands when the projection runs.
function restore_global_masses!(m, r, grid, densities, M₀, skip, dominant, water, dynamics, g)
    for (ρc, M⁰, uniform, multiplicative) in zip(densities, M₀, skip, dominant)
        uniform && continue
        M = global_mass!(m, r, grid, ρc, water, dynamics, g)
        M == M⁰ && continue
        if multiplicative && !iszero(M) && sign(M) == sign(M⁰)
            parent(ρc) .*= M⁰ / M
        else
            Mᵈ = global_dry_mass!(m, grid, water, dynamics, g)
            δ = (M⁰ - M) / Mᵈ
            launch!(grid.architecture, grid, :xyz, _add_dry_air_share!, ρc, grid, δ, water,
                    dynamics.pressure_coefficient, dynamics.surface_pressure_coefficient,
                    dynamics.surface_pressure, g)
        end
    end
    return nothing
end

@kernel function _cell_dry_masses!(m, grid, ρqˣ, A, B, pˢ, g)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        Δz = Δzᶜᶜᶜ(i, j, k, grid)
        ρᵈ = layer_pressure_thickness(i, j, k, A, B, pˢ) / (g * Δz) - water_sum(i, j, k, ρqˣ)
        m[i, k] = Azᶜᶜᵃ(i, j, k, grid) * Δz * ρᵈ
    end
end

function global_dry_mass!(m, grid, water, dynamics, g)
    launch!(grid.architecture, grid, :xyz, _cell_dry_masses!, m, grid, water, dynamics.pressure_coefficient,
            dynamics.surface_pressure_coefficient, dynamics.surface_pressure, g)
    return compensated_sum(m)
end

# Whether the global mass M of a density (its cell masses in `m`) has one clear sign
dominant_sign(M, m) = abs(M) ≥ compensated_sum(abs.(m)) / 2

spectral_projection!(model, Δt) = spectral_projection!(model, Δt, model.dynamics.discretization.transform)

# Field by field; the batched transform has its own method
function spectral_projection!(model, Δt, transform)
    op = model.dynamics.discretization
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

    # Surface pressure. The dynamics leaves its part on the harmonics below the last degree
    # (`grid_divergence!`) and does not touch the rest: the projection takes out what the column physics
    # has put outside the truncation (`project_surface_pressure!`), and then the water and the tracers
    # keep their masses per unit area.
    mass_densities = projected_mass_densities(model)
    dry_air_densities = projected_dry_air_densities(model)
    water = projected_water_densities(model)
    pˢ⁻ = view(grid_data(G.Fq), :, 1:1)
    # G.U and G.V are free until the velocities: the cell masses of the global sums
    m, r = grid_data(G.U), grid_data(G.V)
    scalar_names = spectral_scalar_names(model)
    content = !isempty(mass_densities)
    if isempty(scalar_names)
        (isempty(mass_densities) && !buoyancy) || (pˢ⁻ .= surface(pˢ))
        before = isempty(dry_air_densities) ? nothing : global_mass_fixer_before(grid, dry_air_densities, m, r, water, dynamics, g)
        HydrostaticEquations.project_surface_pressure!(op, dynamics)
        if isempty(dry_air_densities)
            isempty(mass_densities) || keep_layer_masses!(grid, mass_densities, dynamics, pˢ⁻)
        else
            # What the dry air carries first: it reads the water before the water is scaled
            follow_dry_air!(grid, dry_air_densities, water, dynamics, pˢ⁻, g)
            keep_layer_masses!(grid, water, dynamics, pˢ⁻)
            restore_global_masses!(m, r, grid, dry_air_densities, before, water, dynamics, g)
        end
    else
        # The transported scalars on the harmonics: the densities kept on the grid follow the surface pressure
        # as above, and every projected density and what the dry air carries keep their global masses
        prognostic = Oceananigans.prognostic_fields(model)
        projected = map(name -> prognostic[name], scalar_names)
        kept = kept_scalar_densities(model, scalar_names)
        content = filtered_water_content(model, scalar_names, kept)
        all_water = all_water_densities(model)
        scalar_water = projected_scalar_water(model, scalar_names)
        water_part, dry_air_part = projected_parts(model, scalar_names)
        pˢ⁻ .= surface(pˢ)
        fixed = (projected[dry_air_part]..., kept.dry_air...)
        before_water = isempty(water_part) ? nothing : detached(global_mass_fixer_before(grid, projected[water_part], m, r, all_water, dynamics, g))
        before = isempty(fixed) ? nothing : global_mass_fixer_before(grid, fixed, m, r, all_water, dynamics, g)
        specific = specific_scalars(projected, scalar_water, model, g)
        HydrostaticEquations.project_surface_pressure!(op, dynamics)
        keep_unprojected_densities!(grid, kept, all_water, dynamics, pˢ⁻, g)
        project_scalars!(projected[water_part], specific[water_part], scalar_water[water_part], model, G.ζ, S.b, op, g)
        isempty(water_part) || restore_global_masses!(m, r, grid, projected[water_part], before_water, all_water, dynamics, g)
        project_scalars!(projected[dry_air_part], specific[dry_air_part], scalar_water[dry_air_part], model, G.ζ, S.b, op, g)
        isempty(fixed) || restore_global_masses!(m, r, grid, fixed, before, all_water, dynamics, g)
    end

    if buoyancy
        # The density potential temperature, damped; the thermodynamic variable follows at fixed water,
        # then its density with the projected surface pressure
        to_spectral!(S.a, G.Πˣ, op)
        S.a.data .*= d
        truncate_last_degree!(S.a)
        to_grid!(G.Eˣ, S.a, op)
        content = convert(eltype(grid), content)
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
    curl!(S.c, S.a, S.b, op.transform; radius=op.radius)
    divergence!(S.d, S.a, S.b, op.transform; radius=op.radius)
    S.c.data .*= d
    S.d.data .*= d
    UV_from_vordiv!(S.a, S.b, S.c, S.d, op.transform; radius=op.radius)
    to_grid!(G.U, S.a, op; unscale_coslat=true)
    to_grid!(G.V, S.b, op; unscale_coslat=true)
    u .= grid_data(G.U)
    v .= grid_data(G.V)

    return nothing
end

# The end of the step: the water that the stages have left negative is filled, then the projection. When
# the projection takes the transported scalars too (MIS, `spectral_scalar_names`), the fill comes after it,
# since the truncation of the water makes its own undershoots: the fill moves water within the columns and
# between neighbouring cells and scales what is left globally, so the global masses that the projection has
# restored are kept to rounding.
function AtmosphereModels.implicit_dynamics_step!(dynamics::SpectralDynamics, model, Δt)
    if isempty(spectral_scalar_names(model))
        fill_negative_water!(model)
        spectral_projection!(model, Δt)
    else
        spectral_projection!(model, Δt)
        fill_negative_water!(model)
    end
    step_vertical_diffusion!(dynamics.vertical_diffusion, model, Δt)
    return nothing
end
