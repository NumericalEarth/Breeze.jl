#####
##### HydrostaticSpectralDynamics: a spectral transform, semi-implicit hydrostatic dynamical core.
#####
##### The user-facing constructor builds a skeleton that holds only numerical parameters. The
##### spectral core itself (spherical harmonic transforms, the semi-implicit leapfrog and its
##### vertical solver) comes from SpeedyWeather.jl, so `materialize_dynamics` and the grid
##### constructor below have methods only in the extension `BreezeSpeedyWeatherExt`, loaded with
##### `using SpeedyWeather`.
#####

"""
$(TYPEDEF)

Hydrostatic primitive equations solved with the spectral transform method on a full Gaussian
grid, in the style of ECHAM: vorticity, divergence, temperature and the logarithm of the surface
pressure are spherical harmonic coefficients, the nonlinear terms are evaluated on the grid, and
gravity waves are treated semi-implicitly within a leapfrog step filtered by the
Robert–Asselin–Williams filter. The vertical coordinate is ``σ = p / pˢ``.

The spectral transforms and the semi-implicit leapfrog are those of
[SpeedyWeather.jl](https://github.com/SpeedyWeather/SpeedyWeather.jl), so this dynamics requires
`using SpeedyWeather`.

Grid-point physics runs on an Oceananigans `LatitudeLongitudeGrid` whose columns are the columns
of the Gaussian grid (see [`gaussian_latitude_longitude_grid`](@ref)): each step the spectral state
is transformed to grid-point fields on that grid, the physics tendencies are computed there with
ordinary Oceananigans kernels, and they are transformed back to spectral space.
"""
struct HydrostaticSpectralDynamics{FT, F, M, S, U}
    robert_filter :: FT              # ν, Robert–Asselin filter coefficient
    williams_filter :: FT            # α, Williams filter coefficient (α = 1 is pure Robert–Asselin)
    implicit_centering :: FT         # 1/2 ≤ centering ≤ 1 of the semi-implicit gravity-wave terms
    hyperdiffusion_time_scale :: FT  # damping time scale of the smallest resolved scale (s)
    forcing :: F                     # grid-point forcing, e.g. `HeldSuarezParameters`, or nothing
    mass_fixer :: M                  # `GlobalDryMassFixer` or nothing
    spectral_model :: S              # the spectral core, `Nothing` until materialized
    grid_state :: U                  # grid-point fields on the Oceananigans grid, `Nothing` until materialized
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return a skeleton of [`HydrostaticSpectralDynamics`](@ref), materialized on a full Gaussian
`LatitudeLongitudeGrid` built with [`gaussian_latitude_longitude_grid`](@ref).

Keyword arguments
=================

- `robert_filter`: Robert–Asselin filter coefficient of the leapfrog. Default: 0.1.
- `williams_filter`: Williams filter coefficient; 1 is the Robert–Asselin filter alone. Default: 0.53.
- `implicit_centering`: off-centering of the semi-implicit terms, from 1/2 (centered) to 1
  (backward). Default: 1.
- `hyperdiffusion_time_scale`: damping time of the smallest resolved scale, in seconds. Default: 4 hours.
- `forcing`: grid-point forcing; `nothing` or `HeldSuarezParameters()` for the forcing of
  [Held and Suarez (1994)](@cite HeldSuarez1994). Default: `nothing`.
- `mass_fixer`: `GlobalDryMassFixer()` restores the global integral of the surface pressure after
  every step, as in ECHAM, or `nothing`. Default: `GlobalDryMassFixer()`.
"""
function HydrostaticSpectralDynamics(FT = Oceananigans.defaults.FloatType;
                                     robert_filter = 0.1,
                                     williams_filter = 0.53,
                                     implicit_centering = 1,
                                     hyperdiffusion_time_scale = 4 * 3600,
                                     forcing = nothing,
                                     mass_fixer = GlobalDryMassFixer())

    1/2 ≤ implicit_centering ≤ 1 ||
        throw(ArgumentError("implicit_centering must be between 1/2 and 1, got $implicit_centering"))

    return HydrostaticSpectralDynamics(convert(FT, robert_filter),
                                       convert(FT, williams_filter),
                                       convert(FT, implicit_centering),
                                       convert(FT, hyperdiffusion_time_scale),
                                       forcing, mass_fixer, nothing, nothing)
end

"""
$(TYPEDEF)

Global dry-mass fixer of [`HydrostaticSpectralDynamics`](@ref). The spectral core conserves the
global mean of ``\\log pˢ`` (its ``l = 0`` coefficient), not the global mean of ``pˢ``, which is the
dry mass; the two differ by the variance of ``\\log pˢ``. After each step the fixer adds the constant
``\\log(M₀ / M)`` to ``\\log pˢ``, where ``M`` is the area-weighted mean of ``pˢ`` and ``M₀`` its
initial value, as in ECHAM.
"""
struct GlobalDryMassFixer{T, A}
    target_mean_surface_pressure :: T  # M₀, `Nothing` until materialized
    cell_area :: A                     # horizontal cell areas, `Nothing` until materialized
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return a skeleton of the [`GlobalDryMassFixer`](@ref), materialized with the dynamics.
"""
GlobalDryMassFixer() = GlobalDryMassFixer(nothing, nothing)

function Base.show(io::IO, dynamics::HydrostaticSpectralDynamics)
    print(io, "HydrostaticSpectralDynamics(robert_filter=", dynamics.robert_filter,
              ", williams_filter=", dynamics.williams_filter,
              ", implicit_centering=", dynamics.implicit_centering, ")")
end

"""
    gaussian_latitude_longitude_grid(architecture = CPU(), FT = Oceananigans.defaults.FloatType;
                                     truncation, σ_faces, halo = (3, 3, 3))

Return a `LatitudeLongitudeGrid` whose cells are the columns of the full Gaussian grid of the
triangular `truncation` (quadratic, alias-free for quadratic terms), for grid-point physics under
[`HydrostaticSpectralDynamics`](@ref). The cells are `Nλ = 4 Nφ / 2` longitudes, starting at 0°,
by `Nφ` latitudes. The latitude faces are placed so that each cell has the area of its Gaussian
quadrature weight, `sin φ⁺ - sin φ⁻ = w`, so area integrals over the grid are the Gaussian
quadrature; the cell centers are the face midpoints, within 3% of a cell of the Gaussian latitudes away from the
poles and within 20% in the two polar rings (whose faces include the poles).

The vertical coordinate is `z = 1 - σ` at the `σ_faces`, which run from the ground (`σ = 1`) to
the model top (`σ = 0`).

Requires `using SpeedyWeather`.
"""
function gaussian_latitude_longitude_grid end
