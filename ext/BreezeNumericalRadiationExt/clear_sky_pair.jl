#####
##### An all-sky model and its clear-sky twin, solved in one pass
#####
##### The clear sky of a cloudy model has the same gas optics and Planck sources; only the clouds
##### differ. A `ClearSkyPair` of two ecCKD models is solved with one layer pass (into the all-sky
##### workspace) and one longwave and one shortwave kernel, each with one work item per g point
##### and column that runs two of NumericalRadiation's streaming solves, all-sky then clear-sky:
#####
##### - the all-sky solve reads its layer optics through `RecordingGasOptics`, which forms the gas
#####   terms of each layer once (`layer_gas_terms`), stores them in rows of the clear-sky
#####   workspace's scratch, and returns them with the all-sky clouds added;
##### - the clear-sky solve reads them back through `RecordedGasOptics` and adds its own clouds
#####   (`nothing`), the same expressions as `LayerOptics`, so each sky's fluxes are bitwise those
#####   of its separate solve.
#####
##### No recurrence of NumericalRadiation is copied: both solves are its `streaming_longwave_fluxes!`
##### and `streaming_shortwave_fluxes!`. The gas terms go into scratch rows that the clear-sky solve
##### does not write before it has read them: the longwave solve uses only `transmittance` and
##### `reflectance`, so the terms take `direct_flux` (τ) and `stack_albedo` (the `N + 1` Planck
##### sources); the shortwave solve writes `stack_albedo` and `source` only in its adding passes,
##### after its optics pass has read every layer, so the terms take those two rows (τₐ and τₛ).
#####

using Breeze.AtmosphereModels: ClearSkyPair, solve_each_sky!, update_solve_cos_zenith!, solver_cos_zenith,
                               complete_radiation_solve!, assert_bound_surface_temperature

#####
##### The layer optics as gas terms plus clouds
#####
##### `add_layer_clouds(optics, g, k, layer_gas_terms(optics, g, k))` is `optics(g, k)`: the expressions of
##### the `LayerOptics` functors (`layer_optics.jl`), in their order, split where the clouds enter. The
##### functors are kept whole for the separate solves, whose kernels ran 2 % slower on an A100 with the
##### split. A change to one must be made in the other; `test/ecckd_clear_sky_pair.jl` checks that
##### they are identical (`===`) for every g point and layer.
#####

# Longwave: the gas absorption optical depth and the Planck sources at the layer's two interfaces
@inline function layer_gas_terms(optics::LayerOptics{Longwave}, g, k)
    gas_model = optics.gas_model
    workspace, c = optics.workspace, optics.column

    gases = layer_gas_amounts(stored_layer_gases(c, k, workspace), optics.mole_fractions)
    stencil = stored_layer_stencil(c, k, workspace.stencil)

    τ = longwave_optical_depth(gas_model, g, gases, stencil)
    Bₖ = planck_source(gas_model, g, c, k, workspace)
    Bₖ₊₁ = planck_source(gas_model, g, c, k + 1, workspace)

    return τ, Bₖ, Bₖ₊₁
end

@inline function add_layer_clouds(optics::LayerOptics{Longwave}, g, k, (τ, Bₖ, Bₖ₊₁))
    workspace, c = optics.workspace, optics.column
    liquid_water_path = stored_water_path(c, k, workspace.liquid_water_path)
    ice_water_path = stored_water_path(c, k, workspace.ice_water_path)

    τ = τ +
        cloud_absorption_optical_depth(optics.liquid_cloud, g, optics.liquid_bracket, liquid_water_path) +
        cloud_absorption_optical_depth(optics.ice_cloud, g, optics.ice_bracket, ice_water_path)

    return τ, Bₖ, Bₖ₊₁
end

# Shortwave: the gas absorption optical depth and the Rayleigh scattering optical depth
@inline function layer_gas_terms(optics::LayerOptics{Shortwave}, g, k)
    gas_model = optics.gas_model
    workspace, c = optics.workspace, optics.column

    gases = layer_gas_amounts(stored_layer_gases(c, k, workspace), optics.mole_fractions)
    stencil = stored_layer_stencil(c, k, workspace.stencil)

    τₐ = shortwave_optical_depth(gas_model, g, gases, stencil)
    τₛ = rayleigh_optical_depth(gas_model, g, gases.dry_air)

    return τₐ, τₛ
end

@inline function add_layer_clouds(optics::LayerOptics{Shortwave}, g, k, (τₐ, τₛ))
    workspace, c = optics.workspace, optics.column
    liquid_water_path = stored_water_path(c, k, workspace.liquid_water_path)
    ice_water_path = stored_water_path(c, k, workspace.ice_water_path)

    𝒢 = zero(τₛ)
    τₐ, τₛ, 𝒢 = add_cloud_scattering_layer(τₐ, τₛ, 𝒢, optics.liquid_cloud, g, optics.liquid_bracket, liquid_water_path)
    τₐ, τₛ, 𝒢 = add_cloud_scattering_layer(τₐ, τₛ, 𝒢, optics.ice_cloud, g, optics.ice_bracket, ice_water_path)

    return τₐ, τₛ, 𝒢
end

"""
$(TYPEDEF)

The all-sky layer optics `optics` of g point `g`, which also store the gas terms of every layer
they evaluate in the scratch of `clear_workspace`, for [`RecordedGasOptics`](@ref).
"""
struct RecordingGasOptics{O, W}
    optics :: O
    clear_workspace :: W
    g :: Int
end

@inline function (recording::RecordingGasOptics)(_, k)
    optics, g = recording.optics, recording.g
    terms = layer_gas_terms(optics, g, k)
    record_gas_terms!(optics, recording.clear_workspace, g, k, terms)
    return add_layer_clouds(optics, g, k, terms)
end

"""
$(TYPEDEF)

The clear-sky layer optics `optics` of g point `g`, with the gas terms that
[`RecordingGasOptics`](@ref) stored in `optics.workspace` in place of their evaluation.
"""
struct RecordedGasOptics{O}
    optics :: O
    g :: Int
end

@inline (recorded::RecordedGasOptics)(_, k) =
    add_layer_clouds(recorded.optics, recorded.g, k, recorded_gas_terms(recorded.optics, recorded.g, k))

# Longwave (τ, Bₖ, Bₖ₊₁): Bₖ₊₁ of layer k is Bₖ of layer k + 1, so `stack_albedo` holds the N + 1 sources
@inline function record_gas_terms!(optics::LayerOptics{Longwave}, workspace, g, k, (τ, Bₖ, Bₖ₊₁))
    c = optics.column
    @inbounds begin
        workspace.direct_flux[g, c, k] = τ
        k == 1 && (workspace.stack_albedo[g, c, k] = Bₖ) # the same for all work items: no divergence
        workspace.stack_albedo[g, c, k + 1] = Bₖ₊₁
    end
    return nothing
end

@inline recorded_gas_terms(optics::LayerOptics{Longwave}, g, k) =
    @inbounds (optics.workspace.direct_flux[g, optics.column, k],
               optics.workspace.stack_albedo[g, optics.column, k],
               optics.workspace.stack_albedo[g, optics.column, k + 1])

# Shortwave (τₐ, τₛ)
@inline function record_gas_terms!(optics::LayerOptics{Shortwave}, workspace, g, k, (τₐ, τₛ))
    c = optics.column
    @inbounds begin
        workspace.stack_albedo[g, c, k] = τₐ
        workspace.source[g, c, k] = τₛ
    end
    return nothing
end

@inline recorded_gas_terms(optics::LayerOptics{Shortwave}, g, k) =
    @inbounds (optics.workspace.stack_albedo[g, optics.column, k],
               optics.workspace.source[g, optics.column, k])

# The terms are stored in the workspace's float type, which is the type the gas optics compute in
# (the tables are adapted to it), so storing them rounds nothing; the pair checks it at construction.

@kernel function _clear_sky_pair_longwave_g_point_fluxes!(workspace, clear_workspace, Nx, column_offset, gas_model,
                                                          cloud, clear_cloud, mole_fractions,
                                                          surface_temperature, surface_emissivity,
                                                          liquid_radius, ice_radius, clear_liquid_radius, clear_ice_radius)
    g, c = @index(Global, NTuple)

    FT = eltype(workspace)
    ℓ = c + column_offset
    i = column_i(ℓ, Nx)
    j = column_j(ℓ, Nx)
    N = number_of_layers(workspace)

    @inbounds begin
        T₀ = surface_temperature[i, j, 1]
        ε = surface_emissivity[i, j, 1]
    end

    surface_emission = GPointEntry(TabulatedSurfaceEmission(gas_model, T₀; emissivity = ε), g)
    optics = LayerOptics(Longwave(), gas_model, workspace, mole_fractions, cloud, liquid_radius, ice_radius, c)
    clear_optics = LayerOptics(Longwave(), gas_model, clear_workspace, mole_fractions, clear_cloud,
                               clear_liquid_radius, clear_ice_radius, c)

    transmittance, source_up = longwave_scratch(g, c, workspace)
    streaming_longwave_fluxes!(GPointFluxColumn(workspace.upwelling, g, c, N), GPointFluxColumn(workspace.downwelling, g, c, N),
                               RecordingGasOptics(optics, clear_workspace, g), surface_emission, 1 - ε, zero(FT),
                               (one(FT),), 1, N, transmittance, source_up)

    transmittance, source_up = longwave_scratch(g, c, clear_workspace)
    streaming_longwave_fluxes!(GPointFluxColumn(clear_workspace.upwelling, g, c, N), GPointFluxColumn(clear_workspace.downwelling, g, c, N),
                               RecordedGasOptics(clear_optics, g), surface_emission, 1 - ε, zero(FT),
                               (one(FT),), 1, N, transmittance, source_up)
end

@kernel function _clear_sky_pair_shortwave_g_point_fluxes!(workspace, clear_workspace, Nx, column_offset, gas_model,
                                                           cloud, clear_cloud, mole_fractions, solar_constant, irradiance_factor,
                                                           direct_surface_albedo, diffuse_surface_albedo,
                                                           liquid_radius, ice_radius, clear_liquid_radius, clear_ice_radius)
    g, c = @index(Global, NTuple)

    FT = eltype(workspace)
    ℓ = c + column_offset
    i = column_i(ℓ, Nx)
    j = column_j(ℓ, Nx)
    N = number_of_layers(workspace)

    @inbounds begin
        α_direct = direct_surface_albedo[i, j, 1]
        α_diffuse = diffuse_surface_albedo[i, j, 1]
        μ₀ = workspace.cos_zenith[ℓ]
    end

    # The branch of `_shortwave_g_point_fluxes!`, taken by both skies of a column alike
    if μ₀ > 0
        optics = LayerOptics(Shortwave(), gas_model, workspace, mole_fractions, cloud, liquid_radius, ice_radius, c)
        clear_optics = LayerOptics(Shortwave(), gas_model, clear_workspace, mole_fractions, clear_cloud,
                                   clear_liquid_radius, clear_ice_radius, c)
        irradiance = irradiance_factor * solar_constant_at(solar_constant, i, j) * μ₀

        streaming_shortwave_fluxes!(GPointFluxColumn(workspace.upwelling, g, c, N), GPointFluxColumn(workspace.downwelling, g, c, N),
                                    RecordingGasOptics(optics, clear_workspace, g), μ₀, irradiance, α_direct, α_diffuse,
                                    (one(FT),), 1, N, shortwave_scratch(g, c, workspace))

        streaming_shortwave_fluxes!(GPointFluxColumn(clear_workspace.upwelling, g, c, N), GPointFluxColumn(clear_workspace.downwelling, g, c, N),
                                    RecordedGasOptics(clear_optics, g), μ₀, irradiance, α_direct, α_diffuse,
                                    (one(FT),), 1, N, shortwave_scratch(g, c, clear_workspace))
    else
        @inbounds for k in 1:number_of_grid_faces(workspace)
            workspace.upwelling[g, c, k] = zero(FT)
            workspace.downwelling[g, c, k] = zero(FT)
            clear_workspace.upwelling[g, c, k] = zero(FT)
            clear_workspace.downwelling[g, c, k] = zero(FT)
        end
    end
end

#####
##### Which pairs are fused
#####

const CloudyEcCKDModel = RadiativeTransferModel{<:Any, <:Any, <:Any, <:BackgroundAtmosphere, <:ColumnWorkspace,
                                                <:EcCKDLongwave{<:Any, <:NamedTuple}, <:EcCKDShortwave{<:Any, <:NamedTuple},
                                                <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, Nothing}

const ClearEcCKDModel = RadiativeTransferModel{<:Any, <:Any, <:Any, <:BackgroundAtmosphere, <:ColumnWorkspace,
                                               <:EcCKDLongwave{<:Any, Nothing}, <:EcCKDShortwave{<:Any, Nothing},
                                               <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, Nothing}

const FusableClearSkyPair = ClearSkyPair{<:CloudyEcCKDModel, <:ClearEcCKDModel}

# Equal contents, compared once, at the construction of a pair (arrays are copied to the host).
# Anything mutable or unknown compares unequal, which keeps the separate solves.
same_values(a, b) = a === b || equal_values(a, b)
equal_values(a, b) = typeof(a) === typeof(b) && equal_fields(a, b)
equal_values(a::Number, b::Number) = isequal(a, b)
equal_values(a::AbstractString, b::AbstractString) = a == b
equal_values(a::AbstractArray, b::AbstractArray) =
    typeof(a) == typeof(b) && size(a) == size(b) && isequal(Array(a), Array(b))
equal_values(a::Field, b::Field) =
    typeof(a) == typeof(b) && a.grid === b.grid && isequal(Array(interior(a)), Array(interior(b)))

function equal_fields(a::T, b) where T
    isstructtype(T) && !ismutabletype(T) && fieldcount(T) > 0 || return false
    return all(n -> same_values(getfield(a, n), getfield(b, n)), 1:fieldcount(T))
end

gas_float_type(::EcCKDTabulatedGasOpticsModel{FT}) where FT = FT
gas_float_type(::EcCKDGasOpticsModel{FT}) where FT = FT

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Why the ecCKD models `all_sky` and `clear_sky` cannot be solved in one pass, or `nothing`. They
must be a cloudy and a cloud-free model without approximate updates (so without a longwave
response), with the same batch layout, and with the same inputs: the fused solve reads every input
of both skies from `all_sky` alone, so each must be that of `clear_sky` too.

- The surface fields are rewritten during a run (the coupled surface temperature, emissivity and
  albedos), so they must be the same arrays (`===`): an update of one is an update of the other.
- The rest is configuration that a run does not change (gas optics tables, mole fractions, ozone,
  overlying atmosphere, solar constant and solar position): equal contents are enough, compared
  here, once, on the host.

A pair that does not qualify keeps the separate solves.
"""
function AtmosphereModels.clear_sky_fusion_mismatch(all_sky::EcCKDRadiativeTransferModel, clear_sky::EcCKDRadiativeTransferModel)
    all_sky isa CloudyEcCKDModel || return "the all-sky model must be cloudy and have no approximate updates"
    clear_sky isa ClearEcCKDModel || return "the clear-sky model must be cloud-free and have no approximate updates"

    workspace, clear_workspace = all_sky.atmospheric_state, clear_sky.atmospheric_state
    eltype(workspace) === eltype(clear_workspace) || return "the float types differ"
    size(workspace.dry_air) == size(clear_workspace.dry_air) &&
        size(workspace.upwelling) == size(clear_workspace.upwelling) &&
        size(workspace.reflectance) == size(clear_workspace.reflectance) &&
        size(workspace.cos_zenith) == size(clear_workspace.cos_zenith) || return "the batch layouts differ"
    flux_grid(all_sky) === flux_grid(clear_sky) || return "the grids differ"

    surface, clear_surface = all_sky.surface_radiation, clear_sky.surface_radiation
    for name in (:surface_temperature, :surface_emissivity, :direct_surface_albedo, :diffuse_surface_albedo)
        getfield(surface, name) === getfield(clear_surface, name) || return "the $name fields are not the same arrays"
    end

    gas_model = all_sky.longwave_solver.gas_model
    gas_float_type(gas_model) === eltype(workspace) || return "the gas optics are not in the workspace's float type"

    same_values(gas_model, clear_sky.longwave_solver.gas_model) &&
        same_values(gas_model, all_sky.shortwave_solver.gas_model) &&
        same_values(clear_sky.longwave_solver.gas_model, clear_sky.shortwave_solver.gas_model) || return "the gas optics differ"
    same_values(all_sky.longwave_solver.mole_fractions, clear_sky.longwave_solver.mole_fractions) || return "the mole fractions differ"
    same_values(all_sky.background_atmosphere.O₃, clear_sky.background_atmosphere.O₃) || return "the ozone differs"
    same_values(workspace.extension, clear_workspace.extension) || return "the overlying atmospheres differ"
    same_values(all_sky.shortwave_solver.solar_constant, clear_sky.shortwave_solver.solar_constant) || return "the solar constants differ"
    same_values(all_sky.solar_position, clear_sky.solar_position) || return "the solar positions differ"

    return nothing
end

flux_grid(rtm) = rtm.flux_divergence.grid

function AtmosphereModels._update_radiation!(pair::FusableClearSkyPair, model)
    pair.fused ? solve_clear_sky_pair!(pair.all_sky, pair.clear_sky, model) : solve_each_sky!(pair, model)
    return nothing
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Solve the all-sky model `rtm` and its clear-sky twin `clear` of a fused `ClearSkyPair` for
the current state of `model`: per batch, one extension pressure and layer pass into `rtm`'s
workspace, one longwave and one shortwave kernel for both skies, and each sky's g-point sums; then
each sky's flux divergence. Every input is read from `rtm` (see `clear_sky_fusion_mismatch`), so
nothing of `clear` can diverge from it later; `clear` contributes its clouds (`nothing`), its
scratch and g-point rows, and its own cosine of the solar zenith angle, kept current for its readers.

The layer-state arrays of `clear`'s workspace (gas amounts, stencils, interface temperatures and
brackets, extension pressures) are neither written nor read on this path: their contents are stale.
They are kept because the separate solve needs them, and so that a driver checkpoint of every
reachable array keeps its keys. That matters only to a checkpoint that includes `atmospheric_state`
and a restart that rejects a changed key set; `prognostic_state` does not save the workspace.
"""
function solve_clear_sky_pair!(rtm, clear, model)
    assert_bound_surface_temperature(rtm)
    assert_bound_surface_temperature(clear)
    update_solve_cos_zenith!(solver_cos_zenith(rtm), rtm, model)
    update_solve_cos_zenith!(solver_cos_zenith(clear), clear, model)

    grid = model.grid
    arch = architecture(grid)
    workspace = rtm.atmospheric_state
    clear_workspace = clear.atmospheric_state
    longwave = rtm.longwave_solver
    shortwave = rtm.shortwave_solver
    surface = rtm.surface_radiation
    gas_model = longwave.gas_model
    radii = (rtm.liquid_effective_radius.radius, rtm.ice_effective_radius.radius,
             clear.liquid_effective_radius.radius, clear.ice_effective_radius.radius)
    irradiance_factor = convert(eltype(grid), solar_irradiance_factor(rtm.solar_position, model.clock))
    batch_size = batch_columns(workspace)
    Nx = size(grid, 1)
    faces = number_of_grid_faces(workspace)
    Ng_lw = length(gas_model.longwave_weights)
    Ng_sw = length(gas_model.shortwave_weights)

    for column_offset in column_batches(workspace, grid)
        state = ColumnState(rtm, model, column_offset)
        compute_extension_pressure!(state, batch_size)
        compute_layer_state!(workspace, state, gas_model, batch_size)

        launch_g_point_kernel!(arch, grid, (Ng_lw, batch_size), _clear_sky_pair_longwave_g_point_fluxes!,
                               workspace, clear_workspace, Nx, column_offset, gas_model,
                               longwave.cloud, clear.longwave_solver.cloud, longwave.mole_fractions,
                               surface.surface_temperature, surface.surface_emissivity, radii...)

        for sky in (rtm, clear)
            launch!(arch, grid, (batch_size, faces), _sum_g_point_fluxes!,
                    sky.upwelling_longwave_flux, sky.downwelling_longwave_flux,
                    sky.atmospheric_state, Nx, column_offset, gas_model.longwave_weights)
        end

        launch_g_point_kernel!(arch, grid, (Ng_sw, batch_size), _clear_sky_pair_shortwave_g_point_fluxes!,
                               workspace, clear_workspace, Nx, column_offset, gas_model,
                               shortwave.cloud, clear.shortwave_solver.cloud, longwave.mole_fractions,
                               shortwave.solar_constant, irradiance_factor,
                               surface.direct_surface_albedo, surface.diffuse_surface_albedo, radii...)

        for sky in (rtm, clear)
            launch!(arch, grid, (batch_size, faces), _sum_g_point_fluxes!,
                    sky.upwelling_shortwave_flux, sky.downwelling_shortwave_flux,
                    sky.atmospheric_state, Nx, column_offset, gas_model.shortwave_weights)
        end
    end

    complete_radiation_solve!(rtm, model)
    complete_radiation_solve!(clear, model)

    return nothing
end
