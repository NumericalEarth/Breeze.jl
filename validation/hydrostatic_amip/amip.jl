# Hydrostatic AMIP validation driver: Breeze `HydrostaticDynamics` on a Yin-Yang pressure-level grid,
# coupled through NumericalEarth (NumericalEarthBreezeExt) to prescribed PCMDI-AMIP sea surface temperature and
# sea ice, a slab land with a bucket and prescribed snow cover.
#
# Configuration (one, fixed):
#
#   dynamics      HydrostaticDynamics on a YinYangGrid with PressureLevelVerticalDiscretization, L49 levels read
#                 from a table of A, B coefficients; pressure-gradient reference StandardAtmosphereReference
#   resolution    Nφ = 45 (2°) or 90 (1°); Float32 on the GPU
#   time stepping GravityWaveMultirateInfinitesimalStep (ConvexLinearMIS6, Verlet substeps, moist gravity-wave operator),
#                 Δt = 1800 s; WENO5 advection, bounded WENO5 for water, vertical advection adaptively implicit
#                 (AdaptiveVerticallyImplicitDiscretization, cfl = 0.5)
#   turbulence    TKE closure as column physics after the dynamics of each coupling step (MoistTurbulentMixing)
#   microphysics  one-moment mixed phase: saturation adjustment with MixedPhaseEquilibrium, prognostic rain and snow
#   radiation     ecCKD (climate_32x32) with cloud optics, one model per panel, every 2 coupling steps (3600 s), plus
#                 a clear-sky solve for diagnostics
#   sponge        Rayleigh damping of u, v over the top 10 km with τ = 1 day, the removed kinetic energy returned as heat
#   conservation  HydrostaticConservationFixer of the convex scalar stages (mass and water across the Yin-Yang seam)
#   surface       PCMDI-AMIP SST and sea ice concentration (prescribed sea ice), slab land with a bucket on a 360 × 180
#                 exchange grid, prescribed snow cover and land ice, exchange at the height of each column's lowest level
#   orography     the surface height of a terrain file evaluated at the panel nodes (cesm_gtopo30 v2e)
#
# The initial state is a COLD START for spin-up: a resting atmosphere over the terrain whose virtual temperature
# is a function of pressure (288 K at 1000 hPa, 6.5 K/km to 216.65 K above) and whose humidity is
# 0.006 (p / 1000 hPa)⁴. It is not an analysis of the start date. A run can instead resume from a checkpoint
# written by this driver (AMIP_RESUME).
#
# How to run (GPU node; a few days take tens of minutes after compilation):
#
#   julia --project=validation/hydrostatic_amip -e 'using Pkg; Pkg.instantiate()'
#   AMIP_LEVELS_FILE=... AMIP_OROGRAPHY_FILE=... LAND_TERRAIN_FILE=... LAND_SNOW_CLIMATOLOGY=... \
#   NUMERICALEARTH_DATA_DIRECTORY=... AMIP_OUTPUT_DIR=run1 AMIP_RUN_DAYS=3 \
#       julia -t 4 --project=validation/hydrostatic_amip validation/hydrostatic_amip/amip.jl
#
# or, from Julia, `include("amip.jl")` with AMIP_NO_RUN=1 and then `amip(; run_days = 3, ...)`.
#
# Inputs (environment variables; required ones have no default):
#
#   AMIP_LEVELS_FILE        required. Table of the L49 interface coefficients: one header line, then one line per
#                           interface from the ground up, with A (Pa) in column 3 and B in column 4 (50 rows)
#   AMIP_OROGRAPHY_FILE     required. Serialized Dict of the terrain at the panel nodes, halos included, for this Nφ:
#                           "Nphi", "height_m" (one array per panel, the size of the parent of a 2D field)
#   LAND_TERRAIN_FILE       required. Serialized Dict of the land mask on the 360 × 180 exchange grid:
#                           "exchange_land_fraction" (fractional, used by default), or "land_mask" / "exchange_wet" /
#                           "exchange_landfrac" (binary), and "exchange_height_m" (used with LAND_TERRAIN_HEIGHT=on)
#   LAND_SNOW_CLIMATOLOGY   required. Serialized Dict with the monthly "snow_cover_fraction_of_land" and the
#                           "land_ice_fraction_of_land" on the exchange grid (CESM2 amip climatology)
#   NUMERICALEARTH_DATA_DIRECTORY  where NumericalEarth keeps (and downloads to) the PCMDI-AMIP boundary conditions
#                           (sea surface temperature, sea ice concentration); default: NumericalEarth's own
#   LAND_MASK_FRACTIONAL    on (default) | off: the fractional or the binary land mask of LAND_TERRAIN_FILE
#   LAND_TERRAIN_HEIGHT     off (default) | on: start the slab temperature lapse-rate adjusted to the terrain height
#   LAND_SNOW_ALBEDO        broadband albedo of snow-covered land (default 0.80)
#   The ecCKD gas and cloud optics are artifacts of NumericalRadiation.
#
# Options (keyword of `amip`, default from the environment variable):
#
#   Nφ                AMIP_NPHI (45)              arch       AMIP_ARCH (GPU | CPU)
#   Δt                AMIP_DT (1800 s)            radiation_interval  AMIP_RADIATION_INTERVAL (2 steps)
#   run_days          AMIP_RUN_DAYS (3)           start_date AMIP_START_DATE (1979-01-01)
#   checkpoint_days   AMIP_CHECKPOINT_DAYS (30)   resume     AMIP_RESUME (path of a checkpoint, or empty)
#   snapshot_days     AMIP_SNAPSHOT_DAYS (0): 6-hourly snapshots over the last snapshot_days of the run
#   output_dir        AMIP_OUTPUT_DIR (amip_output)
#   clear_sky         AMIP_CLEAR_SKY (true): also solve clear-sky ecCKD after each all-sky call (diagnostic only)
#   regional_model_cache  AMIP_REGIONAL_MODEL_CACHE (true): see `cache_regional_models!`
#
# Log lines, once per simulated day:
#
#   AMIP_DAY           wall time of the day, SYPD of the stepping alone (synchronized, daily diagnostics excluded) and
#                      of the whole day, largest |u|, largest donor Courant number of the vertical mass flux
#   AMIP_CONSERVATION  dry mass and column water (layer-mass budget over owned cells), evaporation and precipitation
#                      through the ground since the start, the water residual, the last correction of the fixer
#   AMIP_LAND          slab temperature and bucket water over land
# and at the end AMIP_SUMMARY with the mean stepping SYPD of days 3 to the end (days 1 and 2 include compilation).

using Oceananigans
using Oceananigans.Units
using Oceananigans.Architectures: on_architecture, architecture, device
using Oceananigans.MultiRegion: YinYangGrid, owned_weights
using Oceananigans.OutputReaders: Clamp
using Oceananigans.TimeSteppers: time_step!, update_state!, Clock
using Oceananigans.Units: Time
using Oceananigans.Utils: getregion, launch!

using Breeze
using Breeze.HydrostaticEquations: HydrostaticConservationFixer, StandardAtmosphereReference, VerletSubsteps
using Breeze.PressureLevelDiscretization: PressureLevelVerticalDiscretization

using NumericalEarth
using NumericalEarth.Radiations: SurfaceRadiationProperties

using CUDA
using CloudMicrophysics, SpecialFunctions   # BreezeCloudMicrophysicsExt
import NumericalRadiation, NCDatasets       # BreezeNumericalRadiationExt (imported: `using` makes names ambiguous in Main)
import ClimaSeaIce, ConservativeRegridding
import KernelAbstractions

using Dates
using Printf
using Serialization

const Adapter = Base.get_extension(NumericalEarth, :NumericalEarthBreezeExt)
const Microphysics1M = Base.get_extension(Breeze, :BreezeCloudMicrophysicsExt)
const RadiationExt = Base.get_extension(Breeze, :BreezeNumericalRadiationExt)

isdefined(Adapter, :YinYangPressureLevelAtmosphere) ||
    error("NumericalEarthBreezeExt has no Yin-Yang pressure-level adapter: use NumericalEarth branch glw/coupler-launches")

# Physical constants of the configuration
const constants = (g = 9.80616, Rᵈ = 287.0, cᵖ = 1004.5, a = 6.371229e6, Ω = 7.29212e-5, p₀ = 1e5)

# Albedo and emissivity of the open ocean and of the sea ice
const surface_optics = (ocean_albedo = 0.05, ocean_emissivity = 0.97, sea_ice_albedo = 0.7, sea_ice_emissivity = 1.0)

# Slab land: 0.5 m of soil, a 150 kg m⁻² bucket, evaporation efficiency min(𝒮 / 0.75, 1), half full at the start
const land_parameters = (dry_heat_capacity = 1480 * 1500 * 0.5, maximum_water_storage = 150.0, critical_saturation = 0.75,
                         initial_water_storage = 75.0, emissivity = 0.97)

required_env(name) = (v = get(ENV, name, ""); isempty(v) ? error("set $name (see the header of amip.jl)") : v)
env_bool(name, default) = lowercase(get(ENV, name, string(default))) in ("1", "true", "on", "yes")

# The clocks count from the first day of the month before the start date, so that the mid-month record of
# the boundary conditions before the start is in the series
time_origin(start_date) = Dates.firstdayofmonth(start_date) - Dates.Month(1)
seconds_since(origin, date) = Dates.value(date - origin) / 1000
model_date(origin, model) = origin + Dates.Millisecond(round(Int, 1000 * model.clock.time))

synchronize(grid) = KernelAbstractions.synchronize(device(architecture(getregion(grid, 1))))

#####
##### Grid, levels and orography
#####

function read_levels(file, Nz)
    rows = [split(line) for line in readlines(file)[2:end] if !isempty(strip(line))]
    A = [parse(Float64, row[3]) for row in rows]
    B = [parse(Float64, row[4]) for row in rows]
    length(A) == Nz + 1 || error("$file has $(length(A)) interfaces, expected $(Nz + 1)")
    return A, B
end

# The surface geopotential g h, written into the parent arrays: the file holds the terrain at every node, halos included
function apply_orography!(model, file, Nφ, FT)
    data = deserialize(file)
    data["Nphi"] == Nφ || error("$file is the terrain of Nphi = $(data["Nphi"]), not $Nφ")
    Φˢ = model.dynamics.surface_geopotential
    arch = architecture(model.grid)
    for r in 1:2
        target = parent(getregion(Φˢ, r))
        h = data["height_m"][r]
        length(target) == length(h) || error("orography: parent size $(size(target)) against $(size(h)) in the file")
        copyto!(target, on_architecture(arch, reshape(FT.(constants.g .* h), size(target))))
    end
    @printf("OROGRAPHY file=%s max_height_m=%.1f\n", file, get(data, "max_height_m", NaN))
    return nothing
end

#####
##### Initial state: a resting, moist atmosphere over the terrain (cold start for spin-up)
#####

const rest = (T₀ = 288.0, Γ = 0.0065, Tˢ = 216.65, q₀ = 0.006)
rest_virtual_temperature(p) = max(rest.T₀ * (p / constants.p₀)^(constants.Rᵈ * rest.Γ / constants.g), rest.Tˢ)
rest_humidity(p) = max(rest.q₀ * (p / constants.p₀)^4, 1e-12)
rest_surface_pressure(z) = constants.p₀ * (1 - rest.Γ * z / rest.T₀)^(constants.g / (constants.Rᵈ * rest.Γ))

# Set column by column at the model's own layer pressures: the surface pressure of the standard column at the
# terrain height, then ρθ = ρ θ and the moisture density ρ q, with θ = Tᵛ / ((1 + ε q) Π)
function set_resting_state!(model)
    dynamics = model.dynamics
    arch = architecture(model.grid)
    FT = eltype(model.grid)
    thermo = model.thermodynamic_constants
    ε = Breeze.vapor_gas_constant(thermo) / Breeze.dry_air_gas_constant(thermo) - 1
    host(f, r) = Float64.(Array(interior(getregion(f, r))))
    to_device(a) = on_architecture(arch, FT.(a))

    for r in 1:2
        zˢ = host(dynamics.surface_geopotential, r) ./ constants.g
        interior(getregion(dynamics.surface_pressure, r)) .= to_device(rest_surface_pressure.(zˢ))
    end
    Oceananigans.BoundaryConditions.fill_halo_regions!(dynamics.surface_pressure)
    Breeze.HydrostaticEquations.diagnose_layer_mass_of_new_state!(model)
    Breeze.PressureLevelDiscretization.store_previous_surface_pressure!(model.grid)

    for r in 1:2
        p = host(dynamics.pressure, r)
        Π = host(dynamics.exner_function, r)
        ρ = host(dynamics.density, r)
        q = rest_humidity.(p)
        θ = rest_virtual_temperature.(p) ./ (1 .+ ε .* q) ./ Π
        interior(getregion(model.formulation.potential_temperature_density, r)) .= to_device(ρ .* θ)
        interior(getregion(model.moisture_density, r)) .= to_device(ρ .* q)
    end
    update_state!(model)
    println("INITIAL_STATE cold start: resting atmosphere over the terrain, standard-atmosphere virtual temperature, q = 0.006 (p/p₀)⁴")
    return nothing
end

#####
##### ecCKD radiation, one model per panel, in the radiation container of the Yin-Yang adapter
#####

const clear_sky_models = Ref{Any}(nothing)

# The panel models read the whole panel model (`getregion(model, r)`): its level pressures and its condensate
function Adapter.solve_radiation!(radiation::Adapter.YinYangGrayRadiation{<:Tuple{<:RadiationExt.EcCKDRadiativeTransferModel, <:Any}}, model)
    model.clock.iteration % radiation.interval == 0 || return nothing
    for r in 1:2
        region = getregion(model.grid, r)
        rtm = radiation.panel_models[r]
        panel = getregion(model, r)
        Breeze.AtmosphereModels._update_radiation!(rtm, panel)
        isnothing(clear_sky_models[]) || Breeze.AtmosphereModels._update_radiation!(clear_sky_models[][r], panel)
        launch!(architecture(region), region, :xy, Adapter._copy_surface_downwelling!,
                getregion(radiation.downwelling.shortwave, r), getregion(radiation.downwelling.longwave, r),
                rtm.downwelling_shortwave_flux, rtm.downwelling_longwave_flux)
    end
    return nothing
end

function yin_yang_ecckd_radiation!(atmosphere; interval, origin, clear_sky)
    model = atmosphere.model
    grid = model.grid
    column() = Field{Center, Center, Nothing}(grid)
    surface = (temperature = column(), emissivity = column(), albedo = column())
    downwelling = (shortwave = column(), longwave = column())
    fill!(surface.temperature, 288)
    fill!(surface.emissivity, surface_optics.ocean_emissivity)
    fill!(surface.albedo, surface_optics.ocean_albedo)

    panel_models(optics) = map((1, 2)) do r
        Breeze.RadiativeTransferModel(getregion(grid, r), optics, model.thermodynamic_constants;
                                      surface_temperature = getregion(surface.temperature, r),
                                      surface_emissivity = getregion(surface.emissivity, r),
                                      surface_albedo = getregion(surface.albedo, r),
                                      solar_position = ApparentSolarPosition(; epoch = origin))
    end

    models = panel_models(Breeze.EcCKDOptics(:climate_32x32; clouds = Breeze.CloudScatteringTables()))
    clear_sky && (clear_sky_models[] = panel_models(Breeze.EcCKDOptics(:climate_32x32)))

    optics = map(Float64, surface_optics)
    radiation = Adapter.YinYangGrayRadiation(models, surface, downwelling, optics, interval)
    Adapter.exchange_of(model).radiation = radiation
    return radiation
end

#####
##### Surfaces: PCMDI-AMIP ocean and sea ice, slab land with prescribed snow
#####

function pcmdi_series(name, exchange_grid, origin, end_date)
    dates = origin : Dates.Month(1) : (Dates.firstdayofmonth(end_date) + Dates.Month(1))
    metadata = Metadata(name; dataset = PCMDIAMIPBoundaryConditions(), dates = (first(dates), last(dates)))
    return FieldTimeSeries(metadata, exchange_grid; time_indexing = Clamp())
end

update_land_surface!(setup, land, date) =
    Adapter.update_snow_surface_properties!(setup.snow, date, land.grid;
                                            albedo = setup.albedo,
                                            momentum_roughness_length = setup.momentum_roughness_length,
                                            scalar_roughness_length = setup.scalar_roughness_length,
                                            snow_cover = setup.snow_cover)

function slab_land_setup(exchange_grid, FT, TT, t₀, initial_temperature, date)
    p = land_parameters
    IC = NumericalEarth.EarthSystemModels.InterfaceComputations
    arch = architecture(exchange_grid)

    # The land mask of the terrain: land fraction of each exchange cell (fractional by default)
    terrain = deserialize(required_env("LAND_TERRAIN_FILE"))
    land_fraction = if haskey(terrain, "exchange_land_fraction") && env_bool("LAND_MASK_FRACTIONAL", true)
        clamp.(Float64.(terrain["exchange_land_fraction"]), 0, 1)
    elseif haskey(terrain, "land_mask")
        Float64.(terrain["land_mask"])
    elseif haskey(terrain, "exchange_wet")
        Float64.(.!Bool.(terrain["exchange_wet"]))
    else
        Float64.(terrain["exchange_landfrac"] .> 0.5)
    end
    ocean_fraction = Field{Center, Center, Nothing}(exchange_grid)
    ℵ = interior(ocean_fraction)
    size(land_fraction) == size(ℵ)[1:2] || error("the land mask is $(size(land_fraction)), the exchange grid $(size(ℵ)[1:2])")
    ℵ .= on_architecture(arch, reshape(FT.(1 .- land_fraction), size(ℵ)))

    land = SlabLand(exchange_grid; energy = SlabEnergy(FT; dry_heat_capacity = p.dry_heat_capacity),
                    hydrology = BucketHydrology(FT; maximum_water_storage = p.maximum_water_storage), clock = Clock{TT}(time = t₀))
    set!(land; T = initial_temperature, M = p.initial_water_storage)
    if env_bool("LAND_TERRAIN_HEIGHT", false)
        land_height = terrain["exchange_height_m"] ./ max.(land_fraction, 0.05)
        interior(land.temperature) .-= FT(0.0065) .* on_architecture(arch, reshape(FT.(land_height), size(ℵ)))
        set!(land; M = p.initial_water_storage)
    end

    # Prescribed snow: albedo and roughness lengths of the land follow a monthly snow cover and a permanent land-ice
    # fraction; there is no snow mass
    data = deserialize(required_env("LAND_SNOW_CLIMATOLOGY"))
    snow_albedo = parse(Float64, get(ENV, "LAND_SNOW_ALBEDO", "0.80"))
    snow = Adapter.PrescribedSnowSurface(exchange_grid, data["snow_cover_fraction_of_land"], data["land_ice_fraction_of_land"]; snow_albedo)
    column() = Field{Center, Center, Nothing}(exchange_grid)
    momentum_roughness_length = column()
    scalar_roughness_length = column()
    fluxes = IC.SimilarityTheoryFluxes(FT; stability_functions = IC.atmosphere_land_stability_functions(FT), momentum_roughness_length,
                                       temperature_roughness_length = scalar_roughness_length,
                                       water_vapor_roughness_length = scalar_roughness_length)
    albedo = column()
    interface_state = (temperature = BulkTemperature(),
                       specific_humidity = FractionalHumidity(efficiency = CriticalSaturation(FT(p.critical_saturation))))

    setup = (; land, ocean_fraction, land_fraction, albedo, interface_state, snow, momentum_roughness_length,
               scalar_roughness_length, snow_cover = column(), fluxes,
               land_surface = SurfaceRadiationProperties(albedo, FT(p.emissivity)))
    update_land_surface!(setup, land, date)
    return setup
end

function couple_to_prescribed_surfaces(atmosphere; arch, FT, origin, t₀, end_date)
    TT = typeof(atmosphere.model.clock.time)   # every component clock has the time type of the atmosphere's
    exchange_grid = LatitudeLongitudeGrid(arch, FT; size = (360, 180), halo = (5, 5), longitude = (0, 360),
                                          latitude = (-90, 90), radius = constants.a, topology = (Periodic, Bounded, Flat))

    sst = pcmdi_series(:sea_surface_temperature, exchange_grid, origin, end_date)
    ocean = PrescribedOcean(exchange_grid, sst.times; sea_surface_temperature = sst, clock = Clock{TT}(time = t₀))
    ice = pcmdi_series(:sea_ice_concentration, exchange_grid, origin, end_date)
    sea_ice = PrescribedSeaIce(exchange_grid, ice.times; concentration = ice, clock = Clock{TT}(time = t₀))

    land_setup = slab_land_setup(exchange_grid, FT, TT, t₀, sst[Time(t₀)], origin + Dates.Millisecond(round(Int, 1000 * t₀)))

    radiation = PrescribedRadiation(exchange_grid;
                                    ocean_surface = SurfaceRadiationProperties(surface_optics.ocean_albedo, surface_optics.ocean_emissivity),
                                    sea_ice_surface = SurfaceRadiationProperties(surface_optics.sea_ice_albedo, surface_optics.sea_ice_emissivity),
                                    land_surface = land_setup.land_surface,
                                    clock = Clock{TT}(time = t₀))

    coupled = EarthSystemModel(; radiation, atmosphere, sea_ice, ocean, clock = Clock{TT}(time = t₀),
                                 land = land_setup.land, ocean_fraction = land_setup.ocean_fraction,
                                 atmosphere_land_interface_state = land_setup.interface_state,
                                 atmosphere_land_fluxes = land_setup.fluxes)
    return coupled, land_setup
end

# Fresh starts: the slab, the land skin and the sea-ice skin start at the temperature of the air the exchange sees
# (the lowest level on the exchange grid), the ice capped at 273.15 K, so that the first sensible heat flux is small
function land_start_from_air!(coupled)
    update_state!(coupled)
    Tᵃ = Array(interior(coupled.interfaces.exchanger.atmosphere.state.T))[:, :, 1]
    set_skin!(field, T) = (t = interior(field); a = Array(t); a[:, :, 1] .= eltype(a).(maximum(a) < 100 ? T .- 273.15 : T); copyto!(t, a))
    set_skin!(coupled.land.temperature, Tᵃ)
    land_interface = coupled.interfaces.atmosphere_land_interface
    isnothing(land_interface) || set_skin!(land_interface.temperature, Tᵃ)
    sea_ice = coupled.sea_ice
    for name in (:top_surface_temperature, :initial_surface_temperature)
        hasproperty(sea_ice, name) && set_skin!(getproperty(sea_ice, name), min.(Tᵃ, 273.15))
    end
    ice_interface = coupled.interfaces.atmosphere_sea_ice_interface
    isnothing(ice_interface) || set_skin!(ice_interface.temperature, min.(Tᵃ, 273.15))
    update_state!(coupled)
    @printf("LAND_START_FROM_AIR exchange air temperature %.2f..%.2f K\n", extrema(Tᵃ)...)
    return nothing
end

#####
##### Model
#####

function build_atmosphere(grid, FT)
    solver = SecantSolver(FT; abstol = 1e-4, maxiter = 20)
    microphysics = Microphysics1M.OneMomentCloudMicrophysics(FT; cloud_formation = SaturationAdjustment(FT; equilibrium = MixedPhaseEquilibrium(FT), solver))

    implicit_vertical = (; time_discretization = Oceananigans.Advection.AdaptiveVerticallyImplicitDiscretization(FT; cfl = 0.5))
    weno = WENO(FT; order = 5, implicit_vertical...)
    water = WENO(FT; order = 5, bounds = (0, 1), implicit_vertical...)
    scalar_advection = (ρθ = weno, ρqᵉ = water, ρqʳ = water, ρqˢⁿ = water, ρe = weno)

    dynamics = HydrostaticDynamics(; surface_pressure = constants.p₀, standard_pressure = constants.p₀,
                                     pressure_gradient_reference = StandardAtmosphereReference())
    thermodynamic_constants = Breeze.ThermodynamicConstants(FT; gravitational_acceleration = constants.g,
                                                            dry_air_molar_mass = 8.314462618 / constants.Rᵈ,
                                                            dry_air_heat_capacity = constants.cᵖ)
    sponge = Breeze.Forcings.rayleigh_sponge_forcings(FT; time_scale = 86400, depth = 10000, heating = true, vertical_velocity = false)

    return atmosphere_simulation(grid; dynamics, microphysics, thermodynamic_constants, scalar_advection,
                                 momentum_advection = weno,
                                 closure = nothing, tracers = (:ρe,),   # TKE of the column physics
                                 formulation = LiquidIcePotentialTemperatureFormulation(exner_exponent = DryExponent()),
                                 coriolis = HydrostaticSphericalCoriolis(FT; rotation_rate = constants.Ω),
                                 forcing = sponge,
                                 timestepper = :GravityWaveMultirateInfinitesimalStep,
                                 timestepper_kwargs = (; tableau = :ConvexLinearMIS6, inner_solver = VerletSubsteps(),
                                                         moist_gravity_wave_operator = true),
                                 initialize = false)
end

# `@apply_regionally f(model)` builds the model of each panel at every call (about 7 ms per coupling step at 2°).
# The panel models are views of the same arrays and mutable components, so they are built once and returned from
# then on; valid while no field of `model` is reassigned, which nothing in the step does.
# TODO: Breeze should hold the panel models of a Yin-Yang AtmosphereModel itself; remove this then.
function cache_regional_models!(model)
    regional = (getregion(model, 1), getregion(model, 2))
    M = typeof(model)
    @eval Oceananigans.Utils begin
        @inline getregion(::$M, r) = @inbounds $regional[r]
        @inline _getregion(::$M, r) = @inbounds $regional[r]
    end
    return nothing
end

#####
##### Diagnostics (host, once a day)
#####

panel(f, r, Nx, Ny) = Float64.(Array(interior(getregion(f, r)))[1:Nx, 1:Ny, :])

function owned_areas(grid)
    cpu_grid = on_architecture(CPU(), grid)
    weights = owned_weights(grid)
    Nx, Ny, _ = size(grid)
    return map(1:2) do r
        g = getregion(cpu_grid, r)
        w = Array(interior(getregion(weights, r)))[1:Nx, 1:Ny, 1]
        Float64.(w) .* [g.Azᶜᶜᵃ[i, j] for i in 1:Nx, j in 1:Ny]
    end
end

# Dry mass and water on the layer masses Δp / g of the coordinate surfaces, owned cells only (kg), and the water
# through the ground since the start of the integration (kg): evaporation (exchange ledger) and precipitation
# (the compensated surface-rain ledger of the dynamics, total minus carry)
function conservation_state(model, exchange, geometry)
    (; A, B, area, Nx, Ny, Nz) = geometry
    g = constants.g
    μ = model.microphysical_fields
    ledger = model.dynamics.moisture.ledger
    M = W = E = R = 0.0
    for r in 1:2
        pˢ = panel(model.dynamics.surface_pressure, r, Nx, Ny)[:, :, 1]
        ρ = panel(model.dynamics.density, r, Nx, Ny)
        ρq = panel(model.moisture_density, r, Nx, Ny) .+ panel(μ.ρqʳ, r, Nx, Ny) .+ panel(μ.ρqˢⁿ, r, Nx, Ny)
        a = area[r]
        for j in 1:Ny, i in 1:Nx
            a[i, j] > 0 || continue
            M += a[i, j] * (pˢ[i, j] - A[Nz+1]) / g
            for k in 1:Nz
                Δp = (A[k] - A[k+1]) + (B[k] - B[k+1]) * pˢ[i, j]
                W += a[i, j] * ρq[i, j, k] / ρ[i, j, k] * Δp / g
            end
        end
        rain = panel(ledger.surface_rain, r, Nx, Ny)[:, :, 1] .- panel(ledger.surface_rain_carry, r, Nx, Ny)[:, :, 1]
        E += sum(a .* panel(exchange.ledger.evaporation, r, Nx, Ny)[:, :, 1])
        R += sum(a .* rain)
    end
    return (; dry_mass = M - W, water = W, evaporation = E, precipitation = R)
end

# The largest donor Courant number of the vertical mass flux, |ρw| g Δt / Δp of the donor layer, over owned faces
function donor_courant(model, geometry, Δt)
    (; A, B, area, Nx, Ny, Nz) = geometry
    C = 0.0
    for r in 1:2
        ρw = Float64.(Array(interior(getregion(model.dynamics.vertical_mass_flux, r))))
        pˢ = panel(model.dynamics.surface_pressure, r, Nx, Ny)[:, :, 1]
        for k in 1:Nz+1, j in 1:Ny, i in 1:Nx
            area[r][i, j] > 0 || continue
            donor = clamp(ρw[i, j, k] > 0 ? k - 1 : k, 1, Nz)
            Δp = (A[donor] - A[donor+1]) + (B[donor] - B[donor+1]) * pˢ[i, j]
            C = max(C, abs(ρw[i, j, k]) * constants.g * Δt / Δp)
        end
    end
    return C
end

maximum_speed(f) = maximum(r -> Float64(maximum(abs, interior(getregion(f, r)))), 1:2)
all_finite(model) = all(f -> all(r -> all(isfinite, interior(getregion(f, r))), 1:2), values(Oceananigans.prognostic_fields(model)))

function land_line(day, land, setup)
    xgrid = land.grid
    φ = Array(Oceananigans.Grids.φnodes(xgrid, Center()))
    weight = [cosd(φ[j]) for i in 1:size(xgrid, 1), j in eachindex(φ)] .* setup.land_fraction
    T = Float64.(Array(interior(land.temperature)))[:, :, 1]
    water = Float64.(Array(interior(land.water_storage)))[:, :, 1]
    mostly_land = setup.land_fraction .> 0.5
    @printf("AMIP_LAND day=%d T_land_min_K=%.2f T_land_mean_K=%.2f T_land_max_K=%.2f water_mean_kgm2=%.3f finite=%s\n",
            day, minimum(T[mostly_land]), sum(T .* weight) / sum(weight), maximum(T[mostly_land]), sum(water .* weight) / sum(weight),
            all(isfinite, T) && all(isfinite, water))
end

#####
##### Snapshots and checkpoints
#####

function write_snapshot(output_dir, model, geometry, origin, east_angle)
    (; Nx, Ny) = geometry
    Hx, Hy, Hz = Oceananigans.Grids.halo_size(getregion(model.grid, 1))
    date = model_date(origin, model)
    snapshot = Dict{String, Any}("datetime" => date, "time" => model.clock.time)
    snapshot["ps"] = [Float32.(panel(model.dynamics.surface_pressure, r, Nx, Ny)[:, :, 1]) for r in 1:2]
    snapshot["T"] = [Float32.(panel(model.temperature, r, Nx, Ny)) for r in 1:2]
    for r in 1:2
        U = Float64.(Array(parent(getregion(model.velocities.u, r))))
        V = Float64.(Array(parent(getregion(model.velocities.v, r))))
        Nz = size(model.grid, 3)
        u = [(U[i+Hx, j+Hy, k+Hz] + U[i+1+Hx, j+Hy, k+Hz]) / 2 for i in 1:Nx, j in 1:Ny, k in 1:Nz]
        v = [(V[i+Hx, j+Hy, k+Hz] + V[i+Hx, j+1+Hy, k+Hz]) / 2 for i in 1:Nx, j in 1:Ny, k in 1:Nz]
        α = east_angle[r]
        push!(get!(snapshot, "u_east", Any[]), Float32.(u .* cos.(α) .- v .* sin.(α)))
        push!(get!(snapshot, "v_north", Any[]), Float32.(u .* sin.(α) .+ v .* cos.(α)))
    end
    snapshot["lon"] = geometry.λ
    snapshot["lat"] = geometry.φ
    snapshot["owned_area"] = geometry.area
    path = joinpath(output_dir, @sprintf("snapshot_%s.jls", Dates.format(date, "yyyymmddTHHMM")))
    serialize(path * ".tmp", snapshot); mv(path * ".tmp", path; force = true)
    return nothing
end

host_state(component) = deepcopy(on_architecture(CPU(), Oceananigans.prognostic_state(component)))
restore!(component, state, arch) = Oceananigans.restore_prognostic_state!(component, on_architecture(arch, deepcopy(state)))

function save_checkpoint(path, coupled, Nφ)
    model = coupled.atmosphere.model
    precipitation = Adapter.yin_yang_surface_precipitation(coupled)
    data = (; Nφ, time = model.clock.time, atmosphere = host_state(model), land = host_state(coupled.land),
              sea_ice = host_state(coupled.sea_ice),
              precipitation = [Array(interior(getregion(precipitation, r))) for r in 1:2])
    serialize(path * ".tmp", data)
    mv(path * ".tmp", path; force = true)
    return nothing
end

# The atmosphere, the land and the sea ice from a checkpoint of this driver; the prescribed components are brought
# to the restored time. The coupled clock restarts at iteration 0, so the initializers of the first coupled step
# run again from the restored state.
function load_checkpoint!(coupled, path, Nφ, land_setup, origin)
    data = deserialize(path)
    data.Nφ == Nφ || error("$path is a checkpoint of Nphi = $(data.Nφ)")
    model = coupled.atmosphere.model
    arch = architecture(model.grid)
    restore!(model, data.atmosphere, arch)
    restore!(coupled.land, data.land, arch)
    coupled.clock.time = data.time
    coupled.clock.iteration = 0
    for component in (coupled.ocean, coupled.sea_ice, coupled.radiation, coupled.land)
        component.clock.time = data.time
        for fts in Oceananigans.OutputReaders.extract_field_time_series(component)
            Oceananigans.OutputReaders.update_field_time_series!(fts, Time(data.time))
        end
        update_state!(component)
    end
    restore!(coupled.sea_ice, data.sea_ice, arch)
    precipitation = Adapter.yin_yang_surface_precipitation(coupled)
    for r in 1:2
        interior(getregion(precipitation, r)) .= on_architecture(arch, data.precipitation[r])
    end
    update_state!(model)
    update_land_surface!(land_setup, coupled.land, model_date(origin, model))
    println("AMIP_RESUME ", path, " time ", data.time)
    return nothing
end

#####
##### The integration
#####

function amip(; Nφ = parse(Int, get(ENV, "AMIP_NPHI", "45")),
                arch = get(ENV, "AMIP_ARCH", "GPU") == "CPU" ? CPU() : GPU(),
                FT = Float32,
                Δt = parse(Float64, get(ENV, "AMIP_DT", "1800")),
                radiation_interval = parse(Int, get(ENV, "AMIP_RADIATION_INTERVAL", "2")),
                run_days = parse(Float64, get(ENV, "AMIP_RUN_DAYS", "3")),
                start_date = DateTime(get(ENV, "AMIP_START_DATE", "1979-01-01")),
                checkpoint_days = parse(Int, get(ENV, "AMIP_CHECKPOINT_DAYS", "30")),
                snapshot_days = parse(Float64, get(ENV, "AMIP_SNAPSHOT_DAYS", "0")),
                resume = get(ENV, "AMIP_RESUME", ""),
                output_dir = get(ENV, "AMIP_OUTPUT_DIR", "amip_output"),
                clear_sky = env_bool("AMIP_CLEAR_SKY", true),
                regional_model_cache = env_bool("AMIP_REGIONAL_MODEL_CACHE", true),
                levels_file = required_env("AMIP_LEVELS_FILE"),
                orography_file = required_env("AMIP_OROGRAPHY_FILE"))

    mkpath(output_dir)
    arch isa GPU && CUDA.allowscalar(false)
    Nz = 49
    A, B = read_levels(levels_file, Nz)
    println("AMIP_CONFIG Nphi=$Nφ FT=$FT arch=$(summary(arch)) dt=$Δt radiation_interval=$radiation_interval run_days=$run_days ",
            "start_date=$start_date levels=$levels_file orography=$orography_file")

    vertical = PressureLevelVerticalDiscretization(A, B; gravitational_acceleration = constants.g)
    grid = YinYangGrid(arch, FT; size = (3Nφ, Nφ, Nz), z = vertical, halo = (4, 4, 3), radius = constants.a)

    build_seconds = @elapsed begin
        atmosphere = build_atmosphere(grid, FT)
        model = atmosphere.model
        apply_orography!(model, orography_file, Nφ, FT)
        set_resting_state!(model)

        origin = time_origin(start_date)
        t₀ = seconds_since(origin, start_date)
        model.clock.time = t₀
        # The forcing window covers the run and 45 days more (records outside it are clamped)
        end_date = start_date + Dates.Day(ceil(Int, run_days) + 45)
        coupled, land_setup = couple_to_prescribed_surfaces(atmosphere; arch, FT, origin, t₀, end_date)
        model = coupled.atmosphere.model
        exchange = Adapter.exchange_of(model)

        # TKE closure as column physics after the dynamics of each coupling step
        mixing = Breeze.HydrostaticMoistTurbulence.MoistTurbulentMixing(model; closure = TKEBasedTurbulenceClosure(FT))
        exchange.column_physics = (m, δt) -> Breeze.HydrostaticMoistTurbulence.moist_turbulent_mixing_step!(mixing, m, δt; compute_tendencies = false)

        # ecCKD radiation; two passes of radiation and exchange start the surfaces from the radiation of the initial state
        radiation = yin_yang_ecckd_radiation!(coupled.atmosphere; interval = radiation_interval, origin, clear_sky)
        for pass in 1:2
            Adapter.solve_radiation!(radiation, model)
            update_state!(coupled)
        end

        # The surface exchange at the height of each column's lowest level above the terrain
        exchange.per_column_exchange_height = true
        update_state!(coupled)

        # The land takes the precipitation of each coupling step, the surface flux of the dynamics
        precipitation = Adapter.yin_yang_surface_precipitation(coupled)
        surface_flux = Breeze.HydrostaticEquations.surface_precipitation_flux(model.dynamics)
        turbulent_mixing = exchange.column_physics
        exchange.column_physics = (m, δt) -> begin
            turbulent_mixing(m, δt)
            for r in 1:2
                interior(getregion(precipitation, r)) .= interior(getregion(surface_flux.total, r))
            end
            return nothing
        end

        # The conservation fixer of the convex scalar stages, a model callback of the atmosphere simulation
        add_callback!(coupled.atmosphere, Callback(HydrostaticConservationFixer(model); callsite = Oceananigans.TracerTendencyCallsite());
                      name = :conservation_fixer)
    end
    println("AMIP_BUILT in ", round(build_seconds, digits = 1), " s: ", summary(grid), " | ", summary(model.timestepper), " | ", summary(radiation.panel_models[1]))

    isempty(resume) ? land_start_from_air!(coupled) : load_checkpoint!(coupled, resume, Nφ, land_setup, origin)

    steps_per_day = round(Int, 86400 / Δt)
    N = round(Int, run_days * steps_per_day)
    finite_check_steps = 6

    # The regridder validates its sums once a day; Breeze validates the state every `finite_check_steps` steps
    regridder = coupled.interfaces.exchanger.atmosphere.regridder.regridder
    NumericalEarth.YinYangRegridding.defer_validation!(regridder, steps_per_day)
    Breeze.HydrostaticEquations.state_validation_interval!(model, finite_check_steps)
    regional_model_cache && cache_regional_models!(model)

    # Host geometry of the diagnostics
    Nx, Ny, _ = size(grid)
    cpu_grid = on_architecture(CPU(), grid)
    λ = [[getregion(cpu_grid, r).λᶜᶜᵃ[i, j] for i in 1:Nx, j in 1:Ny] for r in 1:2]
    φ = [[getregion(cpu_grid, r).φᶜᶜᵃ[i, j] for i in 1:Nx, j in 1:Ny] for r in 1:2]
    geometry = (; A, B, Nx, Ny, Nz, area = owned_areas(grid), λ, φ)
    east_angle = map(1:2) do r   # the angle of each panel's i direction from east
        [begin
             i⁻, i⁺ = max(i - 1, 1), min(i + 1, Nx)
             δλ = mod(λ[r][i⁺, j] - λ[r][i⁻, j] + 180, 360) - 180
             atan(φ[r][i⁺, j] - φ[r][i⁻, j], δλ * cosd(φ[r][i, j]))
         end for i in 1:Nx, j in 1:Ny]
    end
    snapshot_start = N - round(Int, snapshot_days * steps_per_day)
    snapshot_steps = round(Int, 6hours / Δt)

    initial = conservation_state(model, exchange, geometry)
    fixer = coupled.atmosphere.callbacks[:conservation_fixer].func
    stepping_wall = Float64[]
    println("AMIP_START steps=$N steps_per_day=$steps_per_day date=$(model_date(origin, model))")

    synchronize(grid)
    day_start = stepping_start = time()
    for n in 1:N
        time_step!(coupled, Δt)
        update_land_surface!(land_setup, coupled.land, model_date(origin, model))

        if (n % finite_check_steps == 0 || n == N) && !all_finite(model)
            println("AMIP_BLOWUP step ", n, " time ", model.clock.time)
            exit(2)
        end

        n > snapshot_start && n % snapshot_steps == 0 && write_snapshot(output_dir, model, geometry, origin, east_angle)

        if n % steps_per_day == 0
            synchronize(grid)
            stepping = time() - stepping_start
            day = n ÷ steps_per_day
            day >= 3 && push!(stepping_wall, stepping)

            state = conservation_state(model, exchange, geometry)
            C = donor_courant(model, geometry, Δt)
            correction = Breeze.HydrostaticEquations.last_stage_correction(fixer.stage_budgets)
            ΔE = state.evaporation - initial.evaporation
            ΔR = state.precipitation - initial.precipitation
            residual = state.water - initial.water - ΔE + ΔR

            day_wall = time() - day_start
            @printf("AMIP_DAY day=%d date=%s step_wall_s=%.3f ms_per_step=%.2f sypd_stepping=%.3f sypd_day=%.3f max_abs_u=%.2f donor_C_max=%.4f\n",
                    day, model_date(origin, model), stepping, 1000 * stepping / steps_per_day,
                    (86400 / stepping) / 365, (86400 / day_wall) / 365, maximum_speed(model.velocities.u), C)
            @printf("AMIP_CONSERVATION day=%d dry_mass_kg=%.10e dry_mass_relative_change=%.3e water_kg=%.10e evaporation_kg=%.10e precipitation_kg=%.10e water_residual_kg=%.3e residual_over_water=%.3e fixer_last_mass=%.4e fixer_last_scalars=%s\n",
                    day, state.dry_mass, state.dry_mass / initial.dry_mass - 1, state.water, ΔE, ΔR, residual, residual / state.water,
                    correction.mass, join((@sprintf("%s:%.4e", k, v) for (k, v) in pairs(correction.scalars)), ","))
            land_line(day, coupled.land, land_setup)

            if day % checkpoint_days == 0
                NumericalEarth.YinYangRegridding.check_validation!(regridder)
                path = joinpath(output_dir, @sprintf("amip_checkpoint_day%05d.jls", day))
                save_checkpoint(path, coupled, Nφ)
                println("AMIP_CHECKPOINT day ", day, " ", path)
            end
            flush(stdout)

            synchronize(grid)
            day_start = stepping_start = time()
        end
    end

    days = length(stepping_wall)
    sypd = days > 0 ? (86400 * days / sum(stepping_wall)) / 365 : NaN
    @printf("AMIP_SUMMARY steps=%d days_counted=%d (days 3 to the end, stepping only) sypd_stepping=%.3f\n", N, days, sypd)
    return coupled
end

env_bool("AMIP_NO_RUN", false) || amip()
