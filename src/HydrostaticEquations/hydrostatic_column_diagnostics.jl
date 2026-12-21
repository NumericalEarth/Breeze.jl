#####
##### Diagnostics of the hydrostatic column
#####
#
# Everything here is diagnosed from the prognostic state (pˢ, u, v, ρθ), in the order
#
#   1. layer mass ρ and Exner functions Π, Πᶠ   from pˢ
#   2. geopotential Φ                           from θ = ρθ / ρ, Π and Πᶠ
#   3. vertical mass flux ρw                    from pˢ, u and v, by continuity
#
# The z-face `k` is the lower interface of layer `k`, and the z-face `k + 1` its upper one, so
# the pressure decreases with `k`.
#
# Halos. Every diagnostic is computed in the columns of the interior, region by region on a
# multi-region grid, and the halos of those that the horizontal stencils read (ρ, p, Π, Φ, ρw
# and w) are then filled like those of any field. On a `YinYangGrid` the halo columns are
# therefore interpolated, as scalars, from the diagnostics of the other panel: they are not
# diagnosed again from the interpolated surface pressure and potential temperature. The two
# differ, by the interpolation error, wherever a diagnostic is not linear in the prognostic
# variables. Interpolating the diagnostics is what keeps the resting isentropic atmosphere at
# rest over terrain that lies across the seam: the pressure-gradient force is the gradient of
# Φ + cᵖᵈ θ₀ Π, which is uniform, and an interpolation whose weights sum to one returns it
# unchanged, whereas Π of an interpolated surface pressure is not the interpolated Π. The layer
# mass is linear in pˢ, so its interpolated halos are those of the interpolated pˢ. The Exner
# function on the z-faces is read in the interior columns only, and its halos are not filled.

#####
##### Layer mass and Exner functions
#####

# Pressure on the z-face `k`: p = A + B pˢ
@inline interface_pressure(i, j, k, A, B, pˢ) = @inbounds A[i, j, k] + B[i, j, k] * pˢ[i, j, 1]

# Pressure thickness of layer `k`: Δp = ΔA + ΔB pˢ, linear in pˢ
@inline function layer_pressure_thickness(i, j, k, A, B, pˢ)
    ΔA = @inbounds A[i, j, k] - A[i, j, k+1]
    ΔB = @inbounds B[i, j, k] - B[i, j, k+1]
    return @inbounds ΔA + ΔB * pˢ[i, j, 1]
end

#####
##### Pressure on the coordinate surfaces, for radiative transfer
#####

# The pressures A + B pˢ of the z-faces of every column: the level pressures of a radiative
# transfer model. Level 1 is the ground, at pˢ, and level Nz + 1 the model top, at the top
# pressure, so the pressure thicknesses of the layers sum to pˢ - pᵗ: the whole column, where
# averages of the layer pressures would leave out half of the lowest and of the highest layer.
struct HybridLevelPressure{A, B, P}
    pressure_coefficient :: A          # A at z-faces
    surface_pressure_coefficient :: B  # B at z-faces
    surface_pressure :: P              # pˢ
end

Adapt.adapt_structure(to, pressure::HybridLevelPressure) =
    HybridLevelPressure(adapt(to, pressure.pressure_coefficient),
                        adapt(to, pressure.surface_pressure_coefficient),
                        adapt(to, pressure.surface_pressure))

AtmosphereModels.level_pressure_source(dynamics::HydrostaticDynamics) =
    HybridLevelPressure(dynamics.pressure_coefficient, dynamics.surface_pressure_coefficient, dynamics.surface_pressure)

@inline AtmosphereModels.level_pressure(i, j, k, grid, p, pressure::HybridLevelPressure) =
    interface_pressure(i, j, k, pressure.pressure_coefficient, pressure.surface_pressure_coefficient,
                       pressure.surface_pressure)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Diagnose the layer mass `ρ = Δp / (g Δz)` of `HydrostaticDynamics` from the surface pressure,
with the Exner function on the z-faces, the layer Exner function, and the layer pressure.

The layer mass is the density that converts the prognostic densities to specific quantities, so
it is computed here, at the start of `update_state!`.
"""
function AtmosphereModels.compute_total_density!(model::HydrostaticModel)
    grid = model.grid
    arch = grid.architecture
    dynamics = model.dynamics
    constants = model.thermodynamic_constants
    κ = dry_air_gas_constant(constants) / constants.dry_air.heat_capacity
    g = constants.gravitational_acceleration

    @apply_regionally launch!(arch, grid, :xy, _compute_layer_mass_and_exner_functions!,
                              dynamics.density,
                              dynamics.pressure,
                              dynamics.exner_function,
                              dynamics.interface_exner_function,
                              grid,
                              dynamics.pressure_coefficient,
                              dynamics.surface_pressure_coefficient,
                              dynamics.surface_pressure,
                              dynamics.standard_pressure, κ, g)

    fill_scalar_halos!(grid, (dynamics.density, dynamics.pressure, dynamics.exner_function))

    validates_state(model.timestepper) && validate_layer_mass(dynamics)

    return nothing
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Whether `update_state!` checks the state of a model with `timestepper` (`validate_layer_mass` and
`validate_dry_state`). Each check needs a minimum or a maximum of a field on the host, for which the
host waits for the device: a time stepper may return `false` for the stages of a step and `true` for
the update of the state that ends the step, because a state that is not a number stays so until then.
"""
validates_state(timestepper) = true

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Throw an error unless every layer of `HydrostaticDynamics` has a positive mass, that is a
positive pressure thickness `Δp = ΔA + ΔB pˢ`.

The hybrid coefficients are validated at the standard pressure when the model is built, but
`Δp` depends on the surface pressure of each column: coefficients that are valid at 10⁵ Pa can
give a layer of negative mass under a lower surface pressure. The layer mass is therefore
checked every time it is diagnosed, which is at the start of every `update_state!`: when the
state is set, and after every stage of a time step. A layer whose mass is not positive, or not
a number, stops the integration, because every later result would be meaningless.
"""
function validate_layer_mass(dynamics::HydrostaticDynamics)
    ρ = minimum(dynamics.density)

    ρ > 0 ||
        throw(DomainError(ρ, "HydrostaticDynamics has a layer whose mass is not positive: its pressure " *
                             "thickness Δp = ΔA + ΔB pˢ ≤ 0 (or is not a number) for the surface pressure of " *
                             "some column. Either the hybrid coefficients do not suit the surface pressure, " *
                             "or the integration has failed."))

    return nothing
end

# The layer Exner function is the mass-weighted mean of (p / pˢᵗ)^κ over the layer
# (Phillips 1974),
#
#   Π = [p⁻ Πᶠ⁻ - p⁺ Πᶠ⁺] / [(1 + κ) Δp] ,
#
# with ⁻ and ⁺ the lower and upper interfaces, so that Σ Δp Π telescopes to a function of pˢ
# alone. The layer pressure is the pressure whose Exner function is Π.
#
# The numerator is a difference of nearly equal numbers in a thin layer: with δ = Δp / p⁻ its
# rounding error is that of the face terms divided by δ, which in single precision is several Pa
# of layer pressure and differs between architectures whose power functions differ in the last
# bit. Since p Πᶠ = pˢᵗ (p / pˢᵗ)^(1 + κ) and p⁺ = p⁻ (1 - δ), the same mean is
#
#   Π = Πᶠ⁻ [1 - (1 - δ)^(1 + κ)] / [(1 + κ) δ]
#     = Πᶠ⁻ Σₙ (-δ)ⁿ κ (κ - 1) ⋯ (κ - n + 1) / (n + 1)! ,
#
# the binomial series, which has no cancellation. It is summed for thin layers, δ ≤ 1/4, with the
# number of terms that single or double precision needs there; thicker layers, where the
# difference loses at most two bits, keep the difference of the face terms.
@inline exner_series_terms(::Type{Float32}) = 12
@inline exner_series_terms(::Type{Float64}) = 28
@inline exner_series_terms(::Type{FT}) where FT = 28

@inline function layer_exner_function(p⁻, Πᶠ⁻, p⁺, Πᶠ⁺, Δp, κ)
    FT = typeof(Πᶠ⁻)
    δ = Δp / p⁻
    thin = δ ≤ convert(FT, 1) / 4

    term = one(FT)
    series = one(FT)
    for n in 1:exner_series_terms(FT)
        term *= - δ * (κ + 1 - n) / (n + 1)
        series += term
    end

    difference = (p⁻ * Πᶠ⁻ - p⁺ * Πᶠ⁺) / ((1 + κ) * Δp)

    return ifelse(thin, Πᶠ⁻ * series, difference)
end

@kernel function _compute_layer_mass_and_exner_functions!(ρ, p, Π, Πᶠ, grid, A, B, pˢ, pˢᵗ, κ, g)
    i, j = @index(Global, NTuple)
    Nz = size(grid, 3)

    @inbounds begin
        p⁻ = interface_pressure(i, j, 1, A, B, pˢ)
        Πᶠ⁻ = (p⁻ / pˢᵗ)^κ
        Πᶠ[i, j, 1] = Πᶠ⁻

        for k in 1:Nz
            p⁺ = interface_pressure(i, j, k+1, A, B, pˢ)
            Πᶠ⁺ = (p⁺ / pˢᵗ)^κ
            Δp = layer_pressure_thickness(i, j, k, A, B, pˢ)
            Πᵏ = layer_exner_function(p⁻, Πᶠ⁻, p⁺, Πᶠ⁺, Δp, κ)

            ρ[i, j, k] = coordinate_layer_density(i, j, k, grid, ρ, Δp, g)
            Π[i, j, k] = Πᵏ
            p[i, j, k] = pˢᵗ * Πᵏ^(1 / κ)
            Πᶠ[i, j, k+1] = Πᶠ⁺

            p⁻ = p⁺
            Πᶠ⁻ = Πᶠ⁺
        end
    end
end

#####
##### Geopotential
#####

# Hydrostatic balance ∂Φ/∂Π = -cᵖᵈ θ, integrated exactly for a layer of uniform θ: from the
# ground up, Φ rises by cᵖᵈ θ (Πᶠ⁻ - Π) to the layer and by cᵖᵈ θ (Πᶠ⁻ - Πᶠ⁺) across it.
@kernel function _compute_geopotential!(Φ, grid, Φˢ, θ, Π, Πᶠ, cᵖᵈ)
    i, j = @index(Global, NTuple)
    compute_column_geopotential!(i, j, grid, Φ, Φˢ, θ, Π, Πᶠ, cᵖᵈ)
end

@inline function compute_column_geopotential!(i, j, grid, Φ, Φˢ, θ, Π, Πᶠ, cᵖᵈ)
    Nz = size(grid, 3)

    @inbounds begin
        Φᶠ = Φˢ[i, j, 1]

        for k in 1:Nz
            Φ[i, j, k] = Φᶠ + cᵖᵈ * θ[i, j, k] * (Πᶠ[i, j, k] - Π[i, j, k])
            Φᶠ += cᵖᵈ * θ[i, j, k] * (Πᶠ[i, j, k] - Πᶠ[i, j, k+1])
        end
    end

    return nothing
end

#####
##### Mass fluxes and continuity
#####

# Mass fluxes through the x- and y-faces of a cell, in kg s⁻¹. These are the fluxes that
# `div_ρUc` transports scalars with, so that a uniform scalar stays uniform.
@inline mass_flux_x(i, j, k, grid, ρ, u) = @inbounds ℑxᶠᵃᵃ(i, j, k, grid, ρ) * Axᶠᶜᶜ(i, j, k, grid) * u[i, j, k]
@inline mass_flux_y(i, j, k, grid, ρ, v) = @inbounds ℑyᵃᶠᵃ(i, j, k, grid, ρ) * Ayᶜᶠᶜ(i, j, k, grid) * v[i, j, k]

# On a pressure-level grid the mass flux is written in the layer mass Δp / g, so that the
# telescoping and positivity identities hold exactly in Δp rather than up to the rounding of ρ Δz
@inline mass_flux_x(i, j, k, grid::PressureLevelGrid, ρ, u) =
    @inbounds ℑxᶠᵃᵃ(i, j, k, grid, layer_mass) * Δyᶠᶜᶜ(i, j, k, grid) * u[i, j, k]
@inline mass_flux_y(i, j, k, grid::PressureLevelGrid, ρ, v) =
    @inbounds ℑyᵃᶠᵃ(i, j, k, grid, layer_mass) * Δxᶜᶠᶜ(i, j, k, grid) * v[i, j, k]

# Horizontal divergence of the mass flux out of layer `k`, per unit area, in kg m⁻² s⁻¹
@inline horizontal_mass_flux_divergence(i, j, k, grid, ρ, u, v) =
    Az⁻¹ᶜᶜᶜ(i, j, k, grid) * (δxᶜᵃᵃ(i, j, k, grid, mass_flux_x, ρ, u) +
                               δyᵃᶜᵃ(i, j, k, grid, mass_flux_y, ρ, v))

# Column sum of the horizontal mass flux divergence: the rate at which the column loses mass
@inline function column_mass_flux_divergence(i, j, grid, ρ, u, v)
    ΣD = zero(grid)
    for k in 1:size(grid, 3)
        ΣD += horizontal_mass_flux_divergence(i, j, k, grid, ρ, u, v)
    end
    return ΣD
end

# Continuity of layer `k`, whose mass per unit area is (ΔA + ΔB pˢ) / g, reads
#
#   ΔB ∂ₜpˢ / g + D + ρw⁺ - ρw⁻ = 0 ,       ∂ₜpˢ / g = - ΣD ,
#
# with D the horizontal divergence of the layer and ΣD its column sum. No mass crosses the
# ground, so ρw is accumulated upward from zero. It also vanishes at the model top, because ΔB
# sums to one, and is set to zero there exactly so that no rounding error leaks through.
#
# `w` is the velocity through the coordinate surfaces that gives the mass flux ρw with the
# interpolated density of `div_ρUc`.
@kernel function _compute_vertical_mass_flux!(ρw, w, grid, B, ρ, u, v)
    i, j = @index(Global, NTuple)
    compute_column_vertical_mass_flux!(i, j, grid, ρw, w, B, ρ, u, v)
end

# The horizontal divergence of every layer is evaluated once, in a loop whose iterations are independent
# of each other (its loads can all be in flight at once, four layers at a time), and parked in `ρw`, where
# the scan up the column finds it: the scan itself then only reads one number per layer. The sum ΣD runs
# in the order of the layers, as before, so the result is bitwise that of the unfused loop.
@inline function compute_column_vertical_mass_flux!(i, j, grid, ρw, w, B, ρ, u, v)
    Nz = size(grid, 3)

    ΣD = zero(grid)
    k = 1
    @inbounds begin
        while k + 3 ≤ Nz
            D₁ = horizontal_mass_flux_divergence(i, j, k,     grid, ρ, u, v)
            D₂ = horizontal_mass_flux_divergence(i, j, k + 1, grid, ρ, u, v)
            D₃ = horizontal_mass_flux_divergence(i, j, k + 2, grid, ρ, u, v)
            D₄ = horizontal_mass_flux_divergence(i, j, k + 3, grid, ρ, u, v)
            ρw[i, j, k + 1] = D₁
            ρw[i, j, k + 2] = D₂
            ρw[i, j, k + 3] = D₃
            ρw[i, j, k + 4] = D₄
            ΣD += D₁
            ΣD += D₂
            ΣD += D₃
            ΣD += D₄
            k += 4
        end
        while k ≤ Nz
            D = horizontal_mass_flux_divergence(i, j, k, grid, ρ, u, v)
            ρw[i, j, k + 1] = D
            ΣD += D
            k += 1
        end

        ρw[i, j, 1] = zero(grid)
        w[i, j, 1] = zero(grid)

        ρwᵏ = zero(grid)
        Bᵏ = B[i, j, 1]
        for k in 1:Nz-1
            Bᵏ⁺¹ = B[i, j, k+1]
            D = ρw[i, j, k+1]
            ρwᵏ = ρwᵏ - D + (Bᵏ - Bᵏ⁺¹) * ΣD
            ρw[i, j, k+1] = ρwᵏ
            w[i, j, k+1] = ρwᵏ / ℑzᵃᵃᶠ(i, j, k+1, grid, ρ)
            Bᵏ = Bᵏ⁺¹
        end

        ρw[i, j, Nz+1] = zero(grid)
        w[i, j, Nz+1] = zero(grid)
    end

    return nothing
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Diagnose the geopotential of `HydrostaticDynamics` from hydrostatic balance, and the mass flux
and velocity through the coordinate surfaces from continuity.

These diagnostics are those of dry air, so the state is first checked to be dry: this runs in
every `update_state!`, that is when the state is set and after every stage of a time step.
"""
function AtmosphereModels.compute_auxiliary_dynamics_variables!(model::HydrostaticModel)
    grid = model.grid
    arch = grid.architecture
    dynamics = model.dynamics
    u, v, w = model.velocities
    θ = model.formulation.potential_temperature
    cᵖᵈ = model.thermodynamic_constants.dry_air.heat_capacity

    validate_dry_state(model)

    rediagnose_layer_density!(grid, model, θ)

    @apply_regionally launch!(arch, grid, :xy, _compute_geopotential!,
                              dynamics.geopotential, grid, dynamics.surface_geopotential,
                              θ, dynamics.exner_function, dynamics.interface_exner_function, cᵖᵈ)
    compute_reference_geopotential!(dynamics.pressure_gradient_reference, grid, dynamics, cᵖᵈ)

    @apply_regionally launch!(arch, grid, :xy, _compute_vertical_mass_flux!,
                              dynamics.vertical_mass_flux, w, grid,
                              dynamics.surface_pressure_coefficient, dynamics.density, u, v)

    fill_scalar_halos!(grid, (dynamics.geopotential, dynamics.vertical_mass_flux, w))

    compute_hydrostatic_heights!(dynamics.height_coordinate, grid, dynamics, θ, model.thermodynamic_constants)

    return nothing
end

#####
##### The density of a pressure-level grid
#####

# The layer mass ρ that the coordinate kernels write. On the label grid it is diagnosed from the
# pressure thickness and the fixed spacing; on a pressure-level grid ρ is the physical density of
# the grid, which sets its depths and is diagnosed from the geopotential instead
# (`rediagnose_layer_density!`): it is kept here.
@inline coordinate_layer_density(i, j, k, grid, ρ, Δp, g) = Δp / (g * Δzᶜᶜᶜ(i, j, k, grid))
@inline coordinate_layer_density(i, j, k, grid::PressureLevelGrid, ρ, Δp, g) = @inbounds ρ[i, j, k]

# The scalars that are densities: every prognostic field but the surface pressure, the velocities
# and the tracers, which `update_state!` holds as specific values while the density is diagnosed
# (`tracer_density_to_specific!`) and converts back with the new density
# (selected by name at compile time, so the tuple is inferred and not built on the host every call)
hydrostatic_scalar_densities(model) =
    fields_except(prognostic_fields(model), Val((:pˢ, :u, :v, keys(model.tracers)...)))

@generated function fields_except(fields::NamedTuple{names}, ::Val{excluded}) where {names, excluded}
    kept = [name for name in names if name ∉ excluded]
    return :(tuple($((:(getfield(fields, $(QuoteNode(name)))) for name in kept)...)))
end

@inline scale_densities!(i, j, k, ::Tuple{}, factor) = nothing

@inline function scale_densities!(i, j, k, fields::Tuple, factor)
    @inbounds first(fields)[i, j, k] *= factor
    scale_densities!(i, j, k, Base.tail(fields), factor)
    return nothing
end

# ρ = Δp / (g Δz) with Δz = cᵖᵈ θᵨ ΔΠᶠ / g the depth of the layer from the hydrostatic integral, the
# depth of the geopotential. The densities are carried with ρ at a fixed specific value.
# Only when the state changed in the check of this `update_state!` (`changed == generation`, see
# `DensityStamp`): a state that is the result of the last diagnosis is not diagnosed again. Cell by
# cell, as the kernels of `update_state!` would do it one after the other, as nothing here reads
# another cell: the density and the densities, the stamp of the new cell (of `stamped`, each with `Nk`
# levels), the tracers, the auxiliary thermodynamic variables (`compute_cell_thermodynamic_variables!`,
# with `thermodynamics`) and the density potential temperature (`θᵨ_cell`).
@kernel function _rediagnose_layer_density!(ρ, grid, densities, θᵨ, Πᶠ, cᵖᵈ, g, changed, generation, cells, stamped, Nk,
                                            tracers, thermodynamics, θᵨ_cell)
    i, j, k = @index(Global, NTuple)
    @inbounds changed[1, 1, 1] == generation &&
        rediagnose_changed_cell!(i, j, k, ρ, grid, densities, θᵨ, Πᶠ, cᵖᵈ, g, cells, stamped, Nk,
                                 tracers, thermodynamics, θᵨ_cell)
end

# Everything that the diagnosis of the density of a changed state does in cell (i, j, k), in order (also
# in the column kernel of fused moist diagnostics, `_diagnose_moist_pressure_level_columns!`)
@inline function rediagnose_changed_cell!(i, j, k, ρ, grid, densities, θᵨ, Πᶠ, cᵖᵈ, g, cells, stamped, Nk,
                                          tracers, thermodynamics, θᵨ_cell)
    rediagnose_cell_layer_density!(i, j, k, ρ, grid, densities, θᵨ, Πᶠ, cᵖᵈ, g)
    @inbounds cells[i, j, k] = cell_stamp(i, j, k, stamped, Nk, one(UInt64))
    @inbounds round_trip_tracers!(i, j, k, tracers, ρ[i, j, k])
    AtmosphereModels.compute_cell_thermodynamic_variables!(i, j, k, grid, thermodynamics...)
    compute_cell_density_potential_temperature!(i, j, k, θᵨ_cell)
    return nothing
end

# The density of cell (i, j, k) of a pressure-level grid from its hydrostatic depth, with the densities
# carried at a fixed specific value
@inline function rediagnose_cell_layer_density!(i, j, k, ρ, grid, densities, θᵨ, Πᶠ, cᵖᵈ, g)
    @inbounds begin
        Δz = physical_layer_depth(i, j, k, θᵨ, Πᶠ, cᵖᵈ, g)
        ρ⁺ = grid_layer_pressure_thickness(i, j, k, grid) / (g * Δz)
        scale_densities!(i, j, k, densities, ρ⁺ / ρ[i, j, k])
        ρ[i, j, k] = ρ⁺
    end
    return nothing
end

# The arguments of `compute_cell_thermodynamic_variables!` for `model`, held as the model: their tuple
# holds the model's large immutable parts by value (the dynamics alone is ~36 KiB), which building it
# on the host copied to the heap at every launch. Adapted for the kernel it becomes that tuple of
# adapted parts, adapted part by part (as `AtmosphereModels.ScalarTendencyArguments`).
struct CellThermodynamicsArguments{M}
    model :: M
end

cell_thermodynamics_arguments(model, f::F = identity) where F =
    (f(model.temperature), f(AtmosphereModels.specific_prognostic_moisture(model)), f(model.formulation),
     f(model.dynamics), f(model.thermodynamic_constants), f(model.microphysics), f(model.microphysical_fields),
     f(model.moisture_density))

Adapt.adapt_structure(to, a::CellThermodynamicsArguments) =
    cell_thermodynamics_arguments(a.model, AtmosphereModels.ArgumentAdaptor(to))

# On a multi-region grid, the tuple of the parts of the region (`@apply_regionally` does not see into the model)
@inline Oceananigans.Utils.getregion(a::CellThermodynamicsArguments, r) =
    cell_thermodynamics_arguments(a.model, x -> _getregion(x, r))
@inline Oceananigans.Utils._getregion(a::CellThermodynamicsArguments, r) =
    cell_thermodynamics_arguments(a.model, x -> getregion(x, r))

# The tracers are specific while the density is diagnosed (`tracer_density_to_specific!`): when the
# state changed they are made so with the new density, as `tracer_specific_to_density!` and
# `tracer_density_to_specific!` would
@inline round_trip_tracers!(i, j, k, ::Tuple{}, ρ) = nothing

@inline function round_trip_tracers!(i, j, k, tracers::Tuple, ρ)
    c = first(tracers)
    @inbounds begin
        ρc = c[i, j, k] * ρ
        c[i, j, k] = ifelse(ρ == 0, zero(ρ), ρc / ρ)
    end
    round_trip_tracers!(i, j, k, Base.tail(tracers), ρ)
    return nothing
end

# The density potential temperature of a cell, as `compute_density_potential_temperature!` computes it:
# none (dry air, whose θ is that of the thermodynamic variables), from θ, or from the temperature
struct CellDensityPotentialTemperature{K, A}
    args :: A
    CellDensityPotentialTemperature{K}(args::A) where {K, A} = new{K, A}(args)
end

Adapt.adapt_structure(to, c::CellDensityPotentialTemperature{K}) where K = CellDensityPotentialTemperature{K}(adapt(to, c.args))
@inline Oceananigans.Utils.getregion(c::CellDensityPotentialTemperature{K}, r) where K =
    CellDensityPotentialTemperature{K}(_getregion(c.args, r))
@inline Oceananigans.Utils._getregion(c::CellDensityPotentialTemperature{K}, r) where K =
    CellDensityPotentialTemperature{K}(getregion(c.args, r))

from_potential_temperature(θᵨ, θ, Π, qᵛ, qˡ, qⁱ, constants) =
    CellDensityPotentialTemperature{:θ}((θᵨ, θ, Π, qᵛ, qˡ, qⁱ, constants))

from_temperature(θᵨ, T, Π, qᵛ, qˡ, qⁱ, constants) =
    CellDensityPotentialTemperature{:T}((θᵨ, T, Π, qᵛ, qˡ, qⁱ, constants))

@inline compute_cell_density_potential_temperature!(i, j, k, ::Nothing) = nothing
@inline compute_cell_density_potential_temperature!(i, j, k, c::CellDensityPotentialTemperature{:θ}) =
    compute_cell_density_potential_temperature!(i, j, k, c.args...)
@inline compute_cell_density_potential_temperature!(i, j, k, c::CellDensityPotentialTemperature{:T}) =
    compute_cell_density_potential_temperature_from_temperature!(i, j, k, c.args...)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

On a [`PressureLevelGrid`](@ref Breeze.PressureLevelDiscretization.PressureLevelGrid), diagnose the
density of the grid, which sets its physical depths, from the hydrostatic integral with the
density potential temperature `θᵨ`: `ρ = Δp / (g Δz)` with `Δz = cᵖᵈ θᵨ ΔΠᶠ / g`. Every scalar
density of `model` (and `extra_densities`) is carried with it at a fixed specific value. Nothing on
any other grid, whose layer mass is diagnosed with the surface pressure.

The density is diagnosed once for each state, so that `update_state!` is idempotent: the specific
values change by a rounding (`(ρ⁺ / ρ) ρc / ρ⁺` differs from `ρc / ρ` in the last place), so a
diagnosis repeated on its own result would move the state in a cycle of roundings. A stamp of the
state (of the densities, the surface pressure and the density) is kept on the device: a state
that is the result of the last diagnosis is not diagnosed again, and nothing is read from the
device (see `DensityStamp`). The diagnosis reads only the densities, `θᵨ` and the Exner function on
the z-faces, so it runs before the rest of the column diagnostics, which are computed once, from
the new state.

The auxiliary thermodynamic variables of the new state, and `θᵨ` from them (`θᵨ_cell`, see
`CellDensityPotentialTemperature`), are computed by the same kernel, as `update_state!` computes them
for a state that is not diagnosed again; for a state that was not diagnosed again they are those it
had. Return `true` on a pressure-level grid, and `false` otherwise.
"""
rediagnose_layer_density!(grid, model, θᵨ, extra_densities=(), θᵨ_cell=nothing; generation=nothing) = false

function rediagnose_layer_density!(grid::PressureLevelGrid, model, θᵨ, extra_densities=(), θᵨ_cell=nothing;
                                   generation = check_diagnosed_state!(grid, model, extra_densities))
    dynamics = model.dynamics
    constants = model.thermodynamic_constants
    cᵖᵈ = constants.dry_air.heat_capacity
    g = constants.gravitational_acceleration
    densities, stamped, Nk = stamped_state(model, extra_densities)
    stamp = dynamics.density_stamp
    changed = stamp.changed

    thermodynamics = CellThermodynamicsArguments(model)

    # Region by region on a multi-region grid, each with the pressure thickness of its own grid
    arch = grid.architecture
    @apply_regionally launch!(arch, grid, :xyz, _rediagnose_layer_density!,
                              dynamics.density, grid, densities, θᵨ, dynamics.interface_exner_function, cᵖᵈ, g,
                              changed, generation, stamp.cells, stamped, Nk,
                              Tuple(values(model.tracers)), thermodynamics, θᵨ_cell)

    fill_rediagnosed_halos!(grid, model, densities)

    return true
end

# The halos of what the diagnosis of the density changed: the density, the densities and the tracers,
# then the velocities and the auxiliary thermodynamic variables, as `update_state!` fills them
function fill_rediagnosed_halos!(grid, model, densities)
    fill_scalar_halos!(grid, (model.dynamics.density, densities..., values(model.tracers)...),
                       boundary_condition_args(model)...)
    AtmosphereModels.compute_velocities!(model)
    AtmosphereModels.fill_auxiliary_thermodynamic_halos!(model)
    return nothing
end

# The densities that the diagnosis of the density carries, and the state that the stamp covers:
# those densities, the surface pressure and the density
function stamped_state(model, extra_densities=())
    dynamics = model.dynamics
    densities = rediagnosed_densities(model, extra_densities)
    stamped = (densities..., dynamics.surface_pressure, dynamics.density)
    Nk = map(field -> size(field, 3), stamped)
    return densities, stamped, Nk
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Check, on the device, whether the state of `model` on a pressure-level `grid` (its scalar densities
with `extra_densities`, its surface pressure and its density) differs from the state last diagnosed,
and return the number of the check, `generation`: the state changed if and only if
`density_stamp.changed[1, 1, 1] == generation` (see `DensityStamp`). Nothing is read from the
device but after a restart. Return `nothing` on other grids, where nothing is checked.

An `update_state!` checks the state once, before anything is diagnosed: the diagnostics of a state
that did not change are left as they are (`state_changed`).
"""
check_diagnosed_state!(grid, model, extra_densities=()) = nothing

function check_diagnosed_state!(grid::PressureLevelGrid, model, extra_densities=())
    _, stamped, Nk = stamped_state(model, extra_densities)
    return mark_changed_state!(model.dynamics.density_stamp, grid, stamped, Nk)
end

# Whether the state changed in the check `generation` (`check_diagnosed_state!`), in a kernel. A
# state that was not checked (`nothing`) is diagnosed.
@inline state_changed(changed, generation) = @inbounds changed[1, 1, 1] == generation
@inline state_changed(changed, ::Nothing) = true

# The density of a pressure-level grid is diagnosed with its own stamp; there is none on other grids.
#
# The stamp of a state is the wrapping sum, over the interior values of its fields, of a mix of the
# bits of each value with the number of its field: a state that changes in any value has (but for a
# chance of 2⁻⁶⁴, or a permutation of the values of a field) another stamp. Its terms are kept on the
# device cell by cell (`cells`, the terms of the values of a cell, those of a two-dimensional field in
# the cells of the first level). One kernel computes the terms of the state that is checked, marks
# whether any differs from those of the state last diagnosed (`changed`, set to the number of the check,
# `generation`, so that it needs no reset; the kernel that follows reads it) and stores them; the kernel
# that diagnoses the density stores those of the cells it changes.
# Nothing is read from the device. A restart carries the stamp of the state, the sum of `cells`, which
# the first check after it compares (`restored`), reading one number.
struct DensityStamp{F, C}
    cells :: F                             # the terms of the stamp of the state last diagnosed, by cell
    changed :: C                           # the last check in which the state differed from it
    generation :: Base.RefValue{UInt64}    # the number of the last check
    restored :: Base.RefValue{UInt64}      # the stamp of a restored state until the next check, or zero
    diagnosed :: Base.RefValue{Bool}       # whether the diagnostics in the model are those of the stamped state
end

coordinate_density_stamp(grid) = nothing
coordinate_density_stamp(grid::PressureLevelGrid) = DensityStamp(CenterField(grid, UInt64),
                                                                 Field{Nothing, Nothing, Nothing}(grid, UInt64),
                                                                 Ref(zero(UInt64)), Ref(zero(UInt64)), Ref(true))

@inline function mix_bits(x, n)
    h = (reinterpret(Unsigned, x) % UInt64) ⊻ (n * 0x9e3779b97f4a7c15)
    h = (h ⊻ (h >> 30)) * 0xbf58476d1ce4e5b9
    h = (h ⊻ (h >> 27)) * 0x94d049bb133111eb
    return h ⊻ (h >> 31)
end

# The terms of the stamp in cell (i, j, k) of `fields`, each with `Nk` levels in the interior (one for
# a two-dimensional field), counted from field `n`
@inline cell_stamp(i, j, k, ::Tuple{}, ::Tuple{}, n) = zero(UInt64)

@inline function cell_stamp(i, j, k, fields::Tuple, Nk::Tuple, n)
    field = first(fields)
    h = k ≤ first(Nk) ? (@inbounds mix_bits(field[i, j, k], n)) : zero(UInt64)
    return h + cell_stamp(i, j, k, Base.tail(fields), Base.tail(Nk), n + one(UInt64))
end

@kernel function _mark_changed_cells!(changed, generation, cells, fields, Nk)
    i, j, k = @index(Global, NTuple)
    h = cell_stamp(i, j, k, fields, Nk, one(UInt64))
    @inbounds begin
        # Every cell that differs writes the same value
        h != cells[i, j, k] && (changed[1, 1, 1] = generation)
        cells[i, j, k] = h
    end
end

field_sum(field) = mapreduce(identity, +, interior(field); init = zero(UInt64))
nonzero_stamp(stamp) = ifelse(stamp == 0, one(UInt64), stamp)

# Whether the state of `fields` differs from the state last diagnosed, on the device: `changed` is the
# number of this check (returned) if it does. The state is diagnosed again everywhere or nowhere.
function mark_changed_state!(stamp::DensityStamp, grid, fields, Nk)
    generation = stamp.generation[] += one(UInt64)
    @apply_regionally launch!(grid.architecture, grid, :xyz, _mark_changed_cells!,
                              stamp.changed, generation, stamp.cells, fields, Nk)

    if !iszero(stamp.restored[])
        # The first check after a restart, which carries the stamp of the state alone
        changed = nonzero_stamp(field_sum(stamp.cells)) != stamp.restored[]
        fill!(parent(stamp.changed), changed ? generation : zero(UInt64))
        stamp.restored[] = zero(UInt64)
    end

    return generation
end

# The stamp that a restart carries: never zero, the stamp of a model whose density was never diagnosed
saved_stamp(stamp::DensityStamp) = iszero(stamp.restored[]) ? nonzero_stamp(field_sum(stamp.cells)) : stamp.restored[]

# A stamp restored without the diagnostics of its state (`confirm_restored_diagnostics!`) does not
# vouch for the diagnostics in the model: the next `update_state!` diagnoses them again, whatever the stamp.
function restore_stamp!(stamp::DensityStamp, saved)
    stamp.restored[] = saved
    stamp.diagnosed[] = false
    # A model whose density was never diagnosed: no state has its cells
    iszero(saved) && fill!(parent(stamp.cells), zero(UInt64))
    return nothing
end

# The densities that `rediagnose_layer_density!` carries with the density of the grid
rediagnosed_densities(model, extra_densities=()) = (hydrostatic_scalar_densities(model)..., extra_densities...)

# The vertical fluxes of a pressure-level grid read the mass flux ρw, also in the halos (the fractions
# of a flux limiter, the reconstructions): its halos are filled together with those of the velocity
# `w` through the coordinate surfaces. On other grids the fluxes read `w` alone.
fill_vertical_transport_halos!(grid, w, ρw) = fill_halo_regions!(w)
fill_vertical_transport_halos!(grid::PressureLevelGrid, w, ρw) = fill_scalar_halos!(grid, (w, ρw))

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The velocities that transport the scalars of `HydrostaticDynamics` on `grid`: `(u, v, w)`, or on a
[`PressureLevelGrid`](@ref Breeze.PressureLevelDiscretization.PressureLevelGrid) `(u, v, W)` with
`W` a [`CoordinateMassFlux`](@ref): the velocity `w` through the coordinate surfaces with the mass
flux `ρw` per unit area that the vertical fluxes of the pressure-level grid carry in place of `ℑz(ρ) w`.
"""
coordinate_transport_velocities(grid, u, v, w, ρw) = (; u, v, w)
coordinate_transport_velocities(grid::PressureLevelGrid, u, v, w, ρw) = (; u, v, w = CoordinateMassFlux(w, ρw))

"""
$(TYPEDEF)

The vertical transport through the coordinate surfaces of a pressure-level grid: indexed, the
velocity `w` through them, which Courant numbers and the explicit scale of adaptive implicit
vertical advection read; its `mass_flux`, ρw per unit area from continuity, is what the vertical
fluxes of the scalars carry (methods in Breeze.Advection), so that they are the mass flux exactly.
"""
struct CoordinateMassFlux{FT, W, M} <: AbstractArray{FT, 3}
    velocity :: W   # w through the coordinate surfaces, m s⁻¹
    mass_flux :: M  # ρw through them, per unit area, kg m⁻² s⁻¹

    CoordinateMassFlux(w::W, ρw::M) where {W, M} = new{eltype(w), W, M}(w, ρw)
end

@regional CoordinateMassFlux

Base.size(W::CoordinateMassFlux) = size(W.velocity)
Base.@propagate_inbounds Base.getindex(W::CoordinateMassFlux, i, j, k) = W.velocity[i, j, k]
Adapt.adapt_structure(to, W::CoordinateMassFlux) = CoordinateMassFlux(Adapt.adapt(to, W.velocity), Adapt.adapt(to, W.mass_flux))

AtmosphereModels.transport_velocities(model::HydrostaticModel) =
    coordinate_transport_velocities(model.grid, model.velocities.u, model.velocities.v, model.velocities.w,
                                    model.dynamics.vertical_mass_flux)

# The horizontal velocities are prognostic: only their halos need filling
function AtmosphereModels.compute_velocities!(model::HydrostaticModel; fill_momentum = true)
    fill_momentum && fill_horizontal_velocity_halos!(model.momentum, boundary_condition_args(model)...)
    return nothing
end

# The diagnostics of the stamped state were restored with it
confirm_restored_diagnostics!(::Nothing) = nothing
confirm_restored_diagnostics!(stamp::DensityStamp) = (stamp.diagnosed[] = true; nothing)

# The check of this `update_state!` for the kernels that keep the diagnostics of an unchanged state, or
# `nothing` (diagnose everywhere) when the diagnostics in the model are not vouched for by the stamp
diagnostics_check(grid, stamp) = nothing
diagnostics_check(::PressureLevelGrid, stamp::DensityStamp) = stamp.diagnosed[] ? stamp.generation[] : nothing

# Once diagnosed, the diagnostics in the model are those of the stamped state
diagnostics_done!(::Nothing) = nothing
diagnostics_done!(stamp::DensityStamp) = (stamp.diagnosed[] = true; nothing)
