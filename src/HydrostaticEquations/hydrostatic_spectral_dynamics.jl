#####
##### HydrostaticSpectralDynamics: HydrostaticDynamics with spectral horizontal derivatives
#####
##### The prognostic variables, the vertical discretization, the column diagnostics, the physics
##### interfaces and the time steppers are those of `HydrostaticDynamics`. What changes is the
##### horizontal: the grid is a list of the columns of a Gaussian grid (a Flat × Flat
##### `OrthogonalSphericalShellGrid`, built by `spectral_column_grid`), and every horizontal
##### derivative (the divergence of the mass and potential temperature fluxes, the vorticity, and the
##### gradients of the kinetic energy, the geopotential and the Exner function) is computed with
##### spherical harmonic transforms. The transforms are those of SpeedyWeather.jl, loaded with
##### `using SpeedyWeather`, which provides the extension `BreezeSpeedyWeatherExt`.
#####

"""
$(TYPEDEF)

The spectral horizontal discretization of [`HydrostaticSpectralDynamics`](@ref): every horizontal
derivative is computed with spherical harmonic transforms, and at the end of every time step the
prognostic variables are projected on the spherical harmonics of the truncation and `u`, `v` and
`θ` are damped by an implicit hyperdiffusion `(∇²)ᵖ` whose damping time at the truncation
wavenumber is `hyperdiffusion_time_scale`. Materialized by the extension `BreezeSpeedyWeatherExt`.
"""
struct SpectralHorizontalDiscretization{FT}
    hyperdiffusion_time_scale :: FT   # damping time of the truncation wavenumber, s
    hyperdiffusion_order :: Int       # p in (∇²)ᵖ
end

Base.summary(::SpectralHorizontalDiscretization) = "SpectralHorizontalDiscretization"

"""
    default_hyperdiffusion_time_scale(truncation)

Damping time, in seconds, of the truncation wavenumber `truncation` by the hyperdiffusion of
[`HydrostaticSpectralDynamics`](@ref) when none is given: 4 hours at T32, inversely proportional to
the truncation, `4 h × 32 / truncation`. This is the resolution scaling of the default horizontal
diffusion of SpeedyWeather.jl (`HyperDiffusion`: `time_scale = 4 h`, `resolution_scaling = 1`,
reference truncation 32), so that the damping keeps pace with the faster growth of grid-scale
features at higher resolution. A fixed 4 hours lets energy pile up at the truncation (spectral
blocking) at T255.
"""
function default_hyperdiffusion_time_scale end   # the method is in `BreezeSpeedyWeatherExt`

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return [`HydrostaticDynamics`](@ref) whose horizontal derivatives are computed with the spectral
transform method, in the style of ECHAM, on the columns of a Gaussian grid.

The prognostic variables are those of `HydrostaticDynamics`: the surface pressure `pˢ`, the
horizontal velocities `u` and `v`, and the potential temperature density `ρθ`, on a pure-σ
coordinate whose grid label is `z = 1 - σ` and whose model top is `p = 0`, or on the hybrid
coordinate of a pressure-level grid, whose model top is at the pressure of its highest face
(see [`spectral_column_grid`](@ref)). Breeze's time stepper
advances them; at the end of every step `u`, `v`, `ρθ` and `pˢ` are projected on the spherical
harmonics of the truncation, and `u`, `v` and `θ` are damped by an implicit hyperdiffusion. Breeze's
column physics, forcings and diagnostics act on the columns as they do for any `HydrostaticDynamics`.
The Coriolis force is part of the spectral dynamics: build the model with `coriolis = nothing`.

With a microphysics scheme the model is that of moist `HydrostaticDynamics`: the pressure-gradient
force is that of the density potential temperature, and the prognostic densities of water are
carried along the coordinate surfaces by the spectral divergence of their fluxes, `∇·(m q 𝐕)` with
the mass flux of continuity. That transport is not bounded. The water is neither projected on the
spherical harmonics nor damped: at the end of every step the water that is negative is filled by
conservative fluxes from the cells next to it, which carry what keeps the buoyancy of both cells,
and the hyperdiffusion that damps `θ` in dry air damps the density potential temperature at fixed water.

Build the grid with [`spectral_column_grid`](@ref). Requires `using SpeedyWeather`.

Keyword arguments
=================

- `surface_pressure`: initial surface pressure in Pa. Default: 1e5.
- `standard_pressure`: reference pressure of the potential temperature, in Pa. Default: 1e5.
- `surface_geopotential`: geopotential of the ground, in m² s⁻². Default: 0.
- `hyperdiffusion_time_scale`: damping time, in seconds, of the truncation wavenumber by the
  implicit hyperdiffusion of the vorticity, the divergence and the potential temperature.
  Default: `nothing`, which takes [`default_hyperdiffusion_time_scale`](@ref) of the grid's
  truncation (T31 4.1 h, T63 2.03 h, T127 1.01 h, T255 0.50 h).
- `hyperdiffusion_order`: the power `p` of the hyperdiffusion `(∇²)ᵖ`. Default: 2.
"""
function HydrostaticSpectralDynamics(FT = Oceananigans.defaults.FloatType;
                                     surface_pressure = 1e5,
                                     standard_pressure = 1e5,
                                     surface_geopotential = 0,
                                     hyperdiffusion_time_scale = nothing,
                                     hyperdiffusion_order = 2)

    hyperdiffusion_order ≥ 1 ||
        throw(ArgumentError("hyperdiffusion_order must be at least 1, got $hyperdiffusion_order"))

    τ = isnothing(hyperdiffusion_time_scale) ? nothing : convert(FT, hyperdiffusion_time_scale)
    horizontal = SpectralHorizontalDiscretization(τ, hyperdiffusion_order)
    standard_pressure = convert(FT, standard_pressure)
    # The model top of the σ grid. On a pressure-level grid the hybrid coefficients, and with them the
    # pressure of the model top, are those of the grid (`grid_hybrid_coefficients`).
    top_pressure = zero(FT)

    return HydrostaticDynamics(nothing, nothing, surface_pressure, surface_geopotential,
                               nothing, nothing, nothing, nothing, nothing, nothing,
                               nothing, nothing, top_pressure, standard_pressure,
                               nothing, false, nothing, horizontal)
end

# The surface pressure that a user has set, on the harmonics that the spectral dynamics keeps
# (`BreezeSpeedyWeatherExt`). Nothing for the finite-volume discretization.
project_surface_pressure!(horizontal_operator, dynamics) = nothing

# The finite-volume discretization needs no materialization
materialize_horizontal_operator(::Nothing, grid, dynamics) = nothing

# Without the extension; `BreezeSpeedyWeatherExt` adds the method for `SpectralHorizontalDiscretization`
materialize_horizontal_operator(horizontal, grid, dynamics) =
    throw(ArgumentError("HydrostaticSpectralDynamics requires `using SpeedyWeather`, which provides its " *
                        "spherical harmonic transforms."))

"""
    spectral_column_grid(architecture = CPU(), FT = Oceananigans.defaults.FloatType;
                         truncation, σ_faces = nothing, z = nothing,
                         ring_grid = :octahedral, radius = 6.371e6, halo = 3)

Return a grid whose cells are the columns of the Gaussian grid of the triangular `truncation`
(quadratic: alias-free for quadratic terms): an `OrthogonalSphericalShellGrid` with topology
`(Flat, Flat, Bounded)` and size `(N, 1, Nz)`, `N` the number of columns, carrying the longitude,
latitude and area of each column. `ring_grid` is `:octahedral` (octahedral Gaussian) or `:full`
(full Gaussian). The vertical coordinate is `z = 1 - σ` at the `σ_faces`, from the ground
(`σ = 1`) to the model top (`σ = 0`). Alternatively `z` is a
[`PressureLevelVerticalDiscretization`](@ref Breeze.PressureLevelDiscretization.PressureLevelVerticalDiscretization)
with hybrid coefficients `A` and `B`: the grid is then a pressure-level grid whose face pressures are
`A + B pˢ` and whose model top is at the pressure `A[end] > 0`.

Requires `using SpeedyWeather`.
"""
function spectral_column_grid end
