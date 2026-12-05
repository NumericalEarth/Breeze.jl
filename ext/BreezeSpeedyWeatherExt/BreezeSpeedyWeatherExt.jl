module BreezeSpeedyWeatherExt

#####
##### HydrostaticSpectralDynamics through SpeedyWeather.jl
#####
##### SpeedyWeather provides the spectral core: spherical harmonic transforms on a full Gaussian grid,
##### the leapfrog with the Robert–Asselin–Williams filter, the semi-implicit treatment of gravity waves,
##### and hyperdiffusion. Breeze provides the grid-point side: an Oceananigans `LatitudeLongitudeGrid`
##### whose cells are the Gaussian grid's columns, fields on that grid that mirror the spectral core's
##### grid-point state, and physics computed there with ordinary Oceananigans kernels. The physics
##### enters the spectral core as a SpeedyWeather parameterization (`GridPointPhysics`), which
##### SpeedyWeather calls once per step on the grid-point state of the previous time level and whose
##### tendencies it transforms to spectral space with its own.
#####

using Breeze.HydrostaticEquations: HydrostaticEquations, HydrostaticSpectralDynamics, GlobalDryMassFixer
using Breeze.AtmosphereModels: AtmosphereModels
using Breeze.Forcings: HeldSuarezParameters, equilibrium_temperature, thermal_relaxation_rate,
                       momentum_damping_rate
using Breeze.Utils: TYPEDSIGNATURES_WITH_DEFAULTS

using Oceananigans: Oceananigans, CenterField, Field
using Oceananigans.Architectures: CPU, GPU, architecture
using Oceananigans.Fields: interior, set!
using Oceananigans.Grids: Grids, LatitudeLongitudeGrid, Periodic, Bounded, Center, φnode, znode, znodes
using Oceananigans.TimeSteppers: TimeSteppers
using Oceananigans.Utils: launch!

using SpeedyWeather: SpeedyWeather, SpectralGrid, FullGaussianGrid, PrimitiveDryModel, Geometry,
                     SigmaCoordinates, Leapfrog, ImplicitPrimitiveEquation, HyperDiffusion,
                     NoOrography, ZonalRidge, AquaPlanetMask, Feedback, ZonalWind,
                     PressureOnOrography, JablonowskiTemperature

using Adapt: Adapt
using Dates: Millisecond, Second
using KernelAbstractions: @kernel, @index

#####
##### The grid
#####

speedy_architecture(::CPU) = SpeedyWeather.CPU()
speedy_architecture(::GPU) = SpeedyWeather.GPU()

speedy_spectral_grid(arch, FT, truncation, Nz) =
    SpectralGrid(; NF = FT, truncation, nlayers = Nz, Grid = FullGaussianGrid,
                   architecture = speedy_architecture(arch))

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the `LatitudeLongitudeGrid` of the columns of the full Gaussian grid of `truncation`, see
[`gaussian_latitude_longitude_grid`](@ref Breeze.HydrostaticEquations.gaussian_latitude_longitude_grid).
"""
function HydrostaticEquations.gaussian_latitude_longitude_grid(architecture = CPU(),
                                                               FT = Oceananigans.defaults.FloatType;
                                                               truncation,
                                                               σ_faces,
                                                               halo = (3, 3, 3))

    σ_faces = collect(Float64, σ_faces)
    validate_σ_faces(σ_faces)

    Nz = length(σ_faces) - 1
    nlat_half = speedy_spectral_grid(CPU(), Float64, truncation, Nz).nlat_half
    Nλ = 4nlat_half
    Nφ = 2nlat_half

    # Gaussian weights from south to north: the latitude faces enclose the weight of each ring,
    # sin φ⁺ - sin φ⁻ = w, which sum to 2 from pole to pole.
    w = reverse(SpeedyWeather.RingGrids.get_quadrature_weights(FullGaussianGrid, nlat_half))
    sin_φᶠ = clamp.(cumsum(vcat(-1, 2 .* w ./ sum(w))), -1, 1)
    φᶠ = asind.(sin_φᶠ)
    φᶠ[1] = -90
    φᶠ[end] = 90

    # The Gaussian grid's first longitude is 0°, the center of the first cell
    Δλ = 360 / Nλ
    λᶠ = (-Δλ / 2, 360 - Δλ / 2)

    # z = 1 - σ from the ground (σ = 1) to the model top (σ = 0)
    zᶠ = 1 .- σ_faces

    return LatitudeLongitudeGrid(architecture, FT;
                                 size = (Nλ, Nφ, Nz),
                                 longitude = λᶠ,
                                 latitude = φᶠ,
                                 z = zᶠ,
                                 halo,
                                 topology = (Periodic, Bounded, Bounded))
end

function validate_σ_faces(σ_faces)
    length(σ_faces) ≥ 2 || throw(ArgumentError("σ_faces needs at least two faces"))
    (σ_faces[1] == 1 && σ_faces[end] == 0) ||
        throw(ArgumentError("σ_faces must run from the ground, σ = 1, to the model top, σ = 0"))
    all(diff(σ_faces) .< 0) || throw(ArgumentError("σ_faces must decrease monotonically"))
    return nothing
end

# The σ half levels of SpeedyWeather, from the model top (σ = 0) to the ground (σ = 1), from z = 1 - σ
function grid_σ_half_levels(grid)
    zᶠ = Array(znodes(grid, Grids.Face()))
    return reverse(1 .- zᶠ)
end

function grid_truncation(grid)
    Nλ, Nφ, Nz = size(grid)
    (iseven(Nφ) && Nλ == 2Nφ) ||
        throw(ArgumentError("HydrostaticSpectralDynamics needs a full Gaussian grid with Nλ = 2Nφ; " *
                            "build it with gaussian_latitude_longitude_grid"))
    nlat_half = Nφ ÷ 2
    return SpeedyWeather.SpeedyTransforms.get_truncation(nlat_half, 2)
end

#####
##### Grid-point physics as a SpeedyWeather parameterization
#####

struct GridPointPhysics{S, T, F} <: SpeedyWeather.AbstractParameterization
    state :: S       # (; u, v, T, pˢ) on the Oceananigans grid, previous time level of the leapfrog
    tendencies :: T  # (; u, v, T) on the Oceananigans grid
    forcing :: F
end

# The physics is a "global" parameterization: it launches its own kernels on the Oceananigans grid,
# so it has nothing to do inside SpeedyWeather's fused column kernel and is never adapted into it.
Adapt.adapt_structure(to, ::GridPointPhysics) = nothing
SpeedyWeather.parameterization!(ij, vars::SpeedyWeather.AbstractVariables, ::GridPointPhysics, model) = nothing

function SpeedyWeather.parameterization!(vars::SpeedyWeather.AbstractVariables, physics::GridPointPhysics, model)
    copy_spectral_grid_state!(physics.state, vars)
    compute_grid_point_tendencies!(physics.tendencies, physics.state, physics.forcing)
    add_grid_point_tendencies!(vars, physics.tendencies)
    return nothing
end

# Grid-point arrays of SpeedyWeather at the previous time level (the one parameterizations read) and
# of its grid-point tendencies, as (point, layer) matrices: points run along each latitude ring, from
# 0°E, rings from north to south, and layers from the model top to the ground.
previous_level(variable) = SpeedyWeather.get_step(variable, 1).data
tendency_data(variable) = SpeedyWeather.get_step(variable, 1).data

function copy_spectral_grid_state!(state, vars)
    grid = state.T.grid
    Nλ, Nφ, Nz = size(grid)
    launch!(architecture(grid), grid, :xyz, _copy_spectral_grid_state!,
            state.u, state.v, state.T, state.pˢ,
            previous_level(vars.grid.u), previous_level(vars.grid.v),
            previous_level(vars.grid.temperature), vars.parameterizations.surface_pressure.data,
            Nλ, Nφ, Nz)
    return nothing
end

# Column (i, j) of the Oceananigans grid is point i of ring Nφ + 1 - j, and level k is layer Nz + 1 - k
@inline ring_point(i, j, Nλ, Nφ) = i + (Nφ - j) * Nλ
@inline speedy_layer(k, Nz) = Nz + 1 - k

@kernel function _copy_spectral_grid_state!(u, v, T, pˢ, uˢ, vˢ, Tˢ, pˢˢ, Nλ, Nφ, Nz)
    i, j, k = @index(Global, NTuple)
    ij = ring_point(i, j, Nλ, Nφ)
    kˢ = speedy_layer(k, Nz)
    @inbounds begin
        u[i, j, k] = uˢ[ij, kˢ]
        v[i, j, k] = vˢ[ij, kˢ]
        T[i, j, k] = Tˢ[ij, kˢ]
        k == 1 && (pˢ[i, j, 1] = pˢˢ[ij])
    end
end

function add_grid_point_tendencies!(vars, tendencies)
    grid = tendencies.T.grid
    Nλ, Nφ, Nz = size(grid)
    launch!(architecture(grid), grid, :xyz, _add_grid_point_tendencies!,
            tendency_data(vars.tendencies.grid.u), tendency_data(vars.tendencies.grid.v),
            tendency_data(vars.tendencies.grid.temperature),
            tendencies.u, tendencies.v, tendencies.T, Nλ, Nφ, Nz)
    return nothing
end

@kernel function _add_grid_point_tendencies!(Gᵘˢ, Gᵛˢ, Gᵀˢ, Gᵘ, Gᵛ, Gᵀ, Nλ, Nφ, Nz)
    i, j, k = @index(Global, NTuple)
    ij = ring_point(i, j, Nλ, Nφ)
    kˢ = speedy_layer(k, Nz)
    @inbounds begin
        Gᵘˢ[ij, kˢ] += Gᵘ[i, j, k]
        Gᵛˢ[ij, kˢ] += Gᵛ[i, j, k]
        Gᵀˢ[ij, kˢ] += Gᵀ[i, j, k]
    end
end

#####
##### Grid-point forcing
#####

function compute_grid_point_tendencies!(tendencies, state, ::Nothing)
    for G in tendencies
        fill!(interior(G), 0)
    end
    return nothing
end

function compute_grid_point_tendencies!(tendencies, state, parameters::HeldSuarezParameters)
    grid = state.T.grid
    launch!(architecture(grid), grid, :xyz, _held_suarez_tendencies!,
            tendencies.u, tendencies.v, tendencies.T, grid, state.u, state.v, state.T, state.pˢ, parameters)
    return nothing
end

# Held and Suarez (1994) on σ levels: z = 1 - σ on the grid of the spectral core
@kernel function _held_suarez_tendencies!(Gᵘ, Gᵛ, Gᵀ, grid, u, v, T, pˢ, parameters)
    i, j, k = @index(Global, NTuple)
    φ = φnode(i, j, k, grid, Center(), Center(), Center())
    σ = 1 - znode(i, j, k, grid, Center(), Center(), Center())
    @inbounds begin
        p = σ * pˢ[i, j, 1]
        kᵘ = momentum_damping_rate(parameters, σ)
        kᵀ = thermal_relaxation_rate(parameters, φ, σ)
        Tᵉ = equilibrium_temperature(parameters, φ, p)
        Gᵘ[i, j, k] = - kᵘ * u[i, j, k]
        Gᵛ[i, j, k] = - kᵘ * v[i, j, k]
        Gᵀ[i, j, k] = - kᵀ * (T[i, j, k] - Tᵉ)
    end
end

materialize_forcing(::Nothing, FT) = nothing
materialize_forcing(parameters::HeldSuarezParameters, FT) = HeldSuarezParameters{FT}(parameters)

#####
##### Materialization
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Materialize `dynamics` on `grid`, a full Gaussian `LatitudeLongitudeGrid` from
[`gaussian_latitude_longitude_grid`](@ref Breeze.HydrostaticEquations.gaussian_latitude_longitude_grid):
build the SpeedyWeather spectral core with the truncation and σ levels of `grid`, initialize it with
its balanced zonal jet (Jablonowski and Williamson, 2006), and allocate the grid-point state and
tendencies on `grid`.
"""
function AtmosphereModels.materialize_dynamics(dynamics::HydrostaticSpectralDynamics, grid,
                                               boundary_conditions = nothing, constants = nothing)
    return materialize_spectral_dynamics(dynamics, grid)
end

# For validation: `jablonowski_williamson = true` sets up the baroclinic-wave test of Jablonowski and
# Williamson (2006), whose balanced initial state needs their surface geopotential (eq. 7,
# SpeedyWeather's `ZonalRidge`) and the stratospheric temperature term (eq. 5)
# `transform` chooses SpeedyWeather's spectral transform: `:fft` (`SpectralTransform`, the default: 21% faster
# than the dense matrix transform at T63 L47 on an H100), `:automatic` (SpeedyWeather's choice: the dense
# `MatrixSpectralTransform` on GPUs below T100), or `:matrix`
function materialize_spectral_dynamics(dynamics, grid; jablonowski_williamson = false, perturbation = 1,
                                       transform = :fft)
    FT = eltype(grid)
    arch = architecture(grid)
    truncation = grid_truncation(grid)
    Nz = size(grid, 3)

    spectral_grid = speedy_spectral_grid(arch, FT, truncation, Nz)
    spectral_grid.nlat_half == size(grid, 2) ÷ 2 ||
        throw(ArgumentError("the grid does not match the Gaussian grid of truncation $truncation"))

    vertical_coordinates = SigmaCoordinates(spectral_grid, grid_σ_half_levels(grid))
    geometry = Geometry(spectral_grid; vertical_coordinates)

    state = (u = CenterField(grid), v = CenterField(grid), T = CenterField(grid),
             pˢ = Field{Center, Center, Nothing}(grid))
    tendencies = (u = CenterField(grid), v = CenterField(grid), T = CenterField(grid))
    forcing = materialize_forcing(dynamics.forcing, FT)
    physics = GridPointPhysics(state, tendencies, forcing)

    time_stepping = Leapfrog(spectral_grid; robert_filter = dynamics.robert_filter,
                             williams_filter = dynamics.williams_filter, adjust_with_output = false)
    implicit = ImplicitPrimitiveEquation(spectral_grid; centering = dynamics.implicit_centering)
    time_scale = Second(round(Int, dynamics.hyperdiffusion_time_scale))
    horizontal_diffusion = HyperDiffusion(spectral_grid; time_scale)

    model = PrimitiveDryModel(spectral_grid;
                              geometry, time_stepping, implicit, horizontal_diffusion,
                              drag = nothing,
                              orography = speedy_orography(spectral_grid, jablonowski_williamson),
                              land_sea_mask = AquaPlanetMask(spectral_grid),
                              ocean = nothing,
                              sea_ice = nothing,
                              land = nothing,
                              albedo = nothing,
                              boundary_layer = nothing,
                              vertical_diffusion = nothing,
                              surface_momentum_flux = nothing,
                              surface_heat_flux = nothing,
                              convection = nothing,
                              radiation = nothing,
                              custom_parameterization = physics,
                              parameterizations = (:custom_parameterization,),
                              feedback = Feedback(verbose = false),
                              speedy_initial_conditions(spectral_grid, jablonowski_williamson, perturbation)...,
                              speedy_spectral_transform(spectral_grid, Val(transform))...)

    simulation = SpeedyWeather.initialize!(model)

    # Scale the prognostic variables and transform them to the grid, ready to step
    SpeedyWeather.initialize!(simulation; steps = 1)
    copy_spectral_grid_state!(state, simulation.variables)
    mass_fixer = materialize_mass_fixer(dynamics.mass_fixer, state.pˢ)

    return HydrostaticSpectralDynamics(dynamics.robert_filter,
                                       dynamics.williams_filter,
                                       dynamics.implicit_centering,
                                       dynamics.hyperdiffusion_time_scale,
                                       forcing, mass_fixer, simulation, state)
end

speedy_orography(spectral_grid, jablonowski_williamson) =
    jablonowski_williamson ? ZonalRidge(spectral_grid) : NoOrography(spectral_grid)

# SpeedyWeather's `ZonalRidge` initializes only with a `SpectralTransform`, not with the
# `MatrixSpectralTransform` it chooses on GPUs below T100
speedy_spectral_transform(spectral_grid, ::Val{:automatic}) = (;)
speedy_spectral_transform(spectral_grid, ::Val{:fft}) = (; spectral_transform = SpeedyWeather.SpectralTransform(spectral_grid))
speedy_spectral_transform(spectral_grid, ::Val{:matrix}) = (; spectral_transform = SpeedyWeather.MatrixSpectralTransform(spectral_grid))

function speedy_initial_conditions(spectral_grid, jablonowski_williamson, perturbation)
    jablonowski_williamson || return (;)
    FT = spectral_grid.NF
    initial_conditions = (; vordiv = ZonalWind{FT}(; perturb_uₚ = perturbation),
                            pres = PressureOnOrography(),
                            temp = JablonowskiTemperature{FT}(; ΔT = 4.8e5, Tmin = 0))
    return (; initial_conditions)
end

const MaterializedSpectralDynamics = HydrostaticSpectralDynamics{<:Any, <:Any, <:Any, <:SpeedyWeather.Simulation}

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Advance materialized `dynamics` by one leapfrog step `Δt` (seconds), then copy the new
grid-point state to `dynamics.grid_state`. The first two steps start the leapfrog with a forward
step of `Δt/2` and a leapfrog step of `Δt`.
"""
function TimeSteppers.time_step!(dynamics::MaterializedSpectralDynamics, Δt)
    simulation = dynamics.spectral_model
    time_stepping = simulation.model.time_stepping
    Δt_millisecond = Millisecond(round(Int, 1000Δt))
    time_stepping.Δt_millisec == Δt_millisecond || SpeedyWeather.set!(time_stepping, Δt_millisecond)
    SpeedyWeather.time_step!(simulation)
    copy_current_grid_state!(dynamics)
    fix_dry_mass!(dynamics.mass_fixer, dynamics)
    return nothing
end

#####
##### Global dry-mass fixer
#####

materialize_mass_fixer(::Nothing, pˢ) = nothing

# The fixer keeps the area weights normalized to sum to one, so the area-weighted mean of pˢ is a
# single fused reduction
function materialize_mass_fixer(::GlobalDryMassFixer, pˢ)
    grid = pˢ.grid
    Nλ, Nφ, _ = size(grid)
    area_weight = Field{Center, Center, Nothing}(grid)
    set!(area_weight, normalized_cell_areas(grid))
    target = area_mean(pˢ, area_weight)
    return GlobalDryMassFixer(target, area_weight)
end

# On the host from the latitude faces, so it works for grids on any architecture: the area of a
# cell is proportional to sin φ⁺ - sin φ⁻, the same in every longitude
function normalized_cell_areas(grid)
    Nλ, Nφ, _ = size(grid)
    φᶠ = Array(Grids.φnodes(grid, Grids.Face()))[1:Nφ+1]
    Δsin = diff(sind.(Float64.(φᶠ)))
    w = repeat(reshape(Δsin ./ (Nλ * sum(Δsin)), 1, Nφ, 1), Nλ, 1, 1)
    return w
end

area_mean(c, weight) = sum(interior(c) .* interior(weight))

fix_dry_mass!(::Nothing, dynamics) = nothing

# The l = 0 coefficient of a field is its global mean times √(4π) in SpeedyWeather's normalization
function fix_dry_mass!(fixer::GlobalDryMassFixer, dynamics)
    pˢ = dynamics.grid_state.pˢ
    M = area_mean(pˢ, fixer.cell_area)
    ratio = fixer.target_mean_surface_pressure / M
    δ = log(ratio) * sqrt(4π)

    log_pˢ = dynamics.spectral_model.variables.prognostic.pressure
    for step in 1:2
        coefficients = SpeedyWeather.get_step(log_pˢ, step).data
        view(coefficients, 1:1) .+= δ
    end

    interior(pˢ) .*= ratio
    return nothing
end

# After a step, the grid-point state of the current time level, for output and diagnostics
function copy_current_grid_state!(dynamics)
    vars = dynamics.spectral_model.variables
    state = dynamics.grid_state
    grid = state.T.grid
    Nλ, Nφ, Nz = size(grid)
    current_level(variable) = SpeedyWeather.get_step(variable, 2).data
    log_pˢ = SpeedyWeather.get_step(vars.grid.pressure, 2).data
    launch!(architecture(grid), grid, :xyz, _copy_current_grid_state!,
            state.u, state.v, state.T, state.pˢ,
            current_level(vars.grid.u), current_level(vars.grid.v), current_level(vars.grid.temperature),
            log_pˢ, Nλ, Nφ, Nz)
    return nothing
end

@kernel function _copy_current_grid_state!(u, v, T, pˢ, uˢ, vˢ, Tˢ, log_pˢ, Nλ, Nφ, Nz)
    i, j, k = @index(Global, NTuple)
    ij = ring_point(i, j, Nλ, Nφ)
    kˢ = speedy_layer(k, Nz)
    @inbounds begin
        u[i, j, k] = uˢ[ij, kˢ]
        v[i, j, k] = vˢ[ij, kˢ]
        T[i, j, k] = Tˢ[ij, kˢ]
        k == 1 && (pˢ[i, j, 1] = exp(log_pˢ[ij]))
    end
end

end # module
