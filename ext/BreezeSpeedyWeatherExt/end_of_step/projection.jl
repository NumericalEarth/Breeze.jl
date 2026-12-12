#####
##### End of step: projection on the spherical harmonics with an implicit hyperdiffusion
#####

function update_damping!(op, Δt)
    FT = eltype(op.damping)
    # Compared and stored in FT, the type of the key, so that a Δt that is not an FT number keeps the damping
    op.damping_time_step[] == convert(FT, Δt) && return nothing
    l = Int.(Array(op.transform.degrees)) .- 1   # degree of each coefficient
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
function area_mean(pˢ)
    area = parent(pˢ.grid.Azᶜᶜᵃ)
    return sum(surface(pˢ) .* area, dims = 1) ./ sum(area, dims = 1)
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
# `update_state!` that follows the projection), then θᵨ, a = ∂θᵨ/∂χ, and the content Λq of the water
# (`spectral_projection!`).
#
# The tangent is that of the level, the mean of a = ∂θᵨ/∂χ over its columns. The filter is a diffusion along
# the level: it keeps the integral of what it smooths, and the thermodynamic variable must keep its own,
# which is the enthalpy of the level. With the tangent of each cell it does not: along the adjusted
# partition a cloudy cell has about half the tangent of a clear one, so the cloudy cells, which the filter
# cools, gave twice what the clear cells around them received (2 to 12 W m⁻² lost in the global mean once
# the boundary layer was cloudy, at T63 and a time step of 1200 s). With one tangent per level the
# increments of χ sum as those of θᵨ do; the smoothing of θᵨ in a cell is then a / ā of the filter's.
# The mean of `a` (N × Nz) over the columns of every level, weighted by their areas, in every column
function replace_by_level_mean!(a, grid)
    area = parent(grid.Azᶜᶜᵃ)
    a .= sum(a .* area, dims=1) ./ sum(area)
    return nothing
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

# The end of the step: the water that the stages have left negative is filled, then the projection
function AtmosphereModels.implicit_dynamics_step!(dynamics::SpectralDynamics, model, Δt)
    fill_negative_water!(model)
    spectral_projection!(model, Δt)
    step_vertical_diffusion!(dynamics.vertical_diffusion, model, Δt)
    return nothing
end
