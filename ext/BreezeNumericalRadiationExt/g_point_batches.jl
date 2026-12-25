#####
##### Column radiative transfer with the g points as a kernel dimension
#####
##### The g points are independent, and the broadband fluxes are the weighted sums over them. With `g_point_batch = G`
##### one work item solves one column at one g point, `G` g points at a time, into fluxes stored per g point, and a
##### second kernel sums them. NumericalRadiation's column solvers are called with a single g point.
#####

"""
$(TYPEDEF)

The layer optics of `optics` at g point `g`, presented to the column solvers as a model with one g point.
"""
struct SingleGPointOptics{O}
    optics :: O
    g :: Int
end

@inline (single::SingleGPointOptics)(_, k) = single.optics(single.g, k)

# The surface temperature of the second longwave solve, from which the longwave response follows
struct PerturbedSurfaceTemperature{T, B}
    temperature :: T
    bounds :: B
end

Adapt.adapt_structure(to, perturbed::PerturbedSurfaceTemperature) =
    PerturbedSurfaceTemperature(adapt(to, perturbed.temperature), perturbed.bounds)

@inline Base.getindex(perturbed::PerturbedSurfaceTemperature, i, j, k) =
    @inbounds perturbed_surface_temperature(perturbed.temperature[i, j, k], perturbed.bounds)

# The faces of batch column `c` in the fluxes of the `m`-th g point of a group
@inline g_point_flux_column(fluxes, c, m, Nₑ, N, sign) = FaceFluxColumn(fluxes, CartesianIndex(c, m), Nₑ, N, sign)

@kernel function _g_point_longwave_fluxes!(fluxes, g₀, workspace, state, gas_model, cloud, mole_fractions,
                                           surface_temperature, surface_emissivity, liquid_radius, ice_radius)
    i, jᵇ, m = @index(Global, NTuple)

    FT = eltype(workspace)
    g = g₀ + m
    j = jᵇ + state.row_offset
    c = batch_column(i, jᵇ)
    s = CartesianIndex(c, m) # the scratch of the column at this g point
    N = number_of_layers(state)
    Nₑ = number_of_extension_layers(state.extension)

    @inbounds begin
        T₀ = surface_temperature[i, j, 1]
        ε = surface_emissivity[i, j, 1]
        weight = gas_model.longwave_weights[g]
    end

    up = g_point_flux_column(fluxes.up, c, m, Nₑ, N, one(FT))
    down = g_point_flux_column(fluxes.down, c, m, Nₑ, N, -one(FT))
    optics = LayerOptics(Longwave(), gas_model, workspace, mole_fractions, cloud, liquid_radius, ice_radius, c)
    emission = TabulatedSurfaceEmission(gas_model, T₀; emissivity = ε)
    transmittance, source_up = longwave_scratch(s, workspace)

    streaming_longwave_fluxes!(up, down, SingleGPointOptics(optics, g), (emission[g],), 1 - ε, zero(FT),
                               (weight,), 1, N, transmittance, source_up)
end

@kernel function _g_point_shortwave_fluxes!(fluxes, g₀, workspace, state, gas_model, cloud, mole_fractions, solar_constant,
                                            direct_surface_albedo, diffuse_surface_albedo, liquid_radius, ice_radius)
    i, jᵇ, m = @index(Global, NTuple)

    FT = eltype(workspace)
    g = g₀ + m
    j = jᵇ + state.row_offset
    c = batch_column(i, jᵇ)
    s = CartesianIndex(c, m)
    N = number_of_layers(state)
    Nₑ = number_of_extension_layers(state.extension)

    @inbounds begin
        α_direct = direct_surface_albedo[i, j, 1]
        α_diffuse = diffuse_surface_albedo[i, j, 1]
        μ₀ = workspace.cos_zenith[i, j]
        weight = gas_model.shortwave_weights[g]
    end

    up = g_point_flux_column(fluxes.up, c, m, Nₑ, N, one(FT))
    down = g_point_flux_column(fluxes.down, c, m, Nₑ, N, -one(FT))
    optics = LayerOptics(Shortwave(), gas_model, workspace, mole_fractions, cloud, liquid_radius, ice_radius, c)

    streaming_shortwave_fluxes!(up, down, SingleGPointOptics(optics, g), μ₀,
                                solar_constant_at(solar_constant, i, j) * max(μ₀, 0), α_direct, α_diffuse,
                                (weight,), 1, N, shortwave_scratch(s, workspace))
end

@inline store_downwelling!(downwelling, i, j, k, value) = @inbounds downwelling[i, j, k] = value
@inline store_downwelling!(::ZeroField, i, j, k, value) = nothing

# Add the fluxes of a group of `G` g points to the broadband fluxes, which the first group sets
@kernel function _sum_g_points!(upwelling, downwelling, fluxes, first_group, row_offset, G)
    i, jᵇ, k = @index(Global, NTuple)
    j = jᵇ + row_offset
    c = batch_column(i, jᵇ)
    @inbounds begin
        up = ifelse(first_group, zero(eltype(upwelling)), upwelling[i, j, k])
        down = ifelse(first_group, zero(eltype(downwelling)), downwelling[i, j, k])
        for m in 1:G
            up += fluxes.up[c, m, k]
            down += fluxes.down[c, m, k]
        end
        upwelling[i, j, k] = up
        store_downwelling!(downwelling, i, j, k, down)
    end
end

# Add the group of `group` g points after `g₀` to the broadband fluxes of the batch
sum_group!(up, down, fluxes, g₀, group, state, batch_size) =
    launch!(architecture(state.grid), state.grid, (batch_size..., size(state.grid, 3) + 1), _sum_g_points!, up, down,
            fluxes, g₀ == 0, state.row_offset, group)

function solve_longwave_groups!(upwelling, downwelling, surface_temperature, rtm::EcCKDRadiativeTransferModel, state,
                                batch_size)
    grid = state.grid
    workspace = rtm.atmospheric_state
    fluxes = workspace.g_point_fluxes
    G = workspace.g_point_batch
    longwave = rtm.longwave_solver

    Ng = length(longwave.weights)
    for g₀ in 0:G:Ng-1
        group = min(G, Ng - g₀)
        launch!(architecture(grid), grid, (batch_size..., group), _g_point_longwave_fluxes!, fluxes, g₀, workspace, state,
                longwave.gas_model, longwave.cloud, longwave.mole_fractions,
                surface_temperature, rtm.surface_radiation.surface_emissivity,
                rtm.liquid_effective_radius.radius, rtm.ice_effective_radius.radius)
        sum_group!(upwelling, downwelling, fluxes, g₀, group, state, batch_size)
    end

    return nothing
end

function solve_shortwave_groups!(upwelling, downwelling, rtm::EcCKDRadiativeTransferModel, state, batch_size)
    grid = state.grid
    workspace = rtm.atmospheric_state
    fluxes = workspace.g_point_fluxes
    G = workspace.g_point_batch
    shortwave = rtm.shortwave_solver
    longwave = rtm.longwave_solver # the gas optics of both bands
    surface = rtm.surface_radiation

    Ng = length(shortwave.weights)
    for g₀ in 0:G:Ng-1
        group = min(G, Ng - g₀)
        launch!(architecture(grid), grid, (batch_size..., group), _g_point_shortwave_fluxes!, fluxes, g₀, workspace, state,
                longwave.gas_model, shortwave.cloud, longwave.mole_fractions, shortwave.solar_constant,
                surface.direct_surface_albedo, surface.diffuse_surface_albedo,
                rtm.liquid_effective_radius.radius, rtm.ice_effective_radius.radius)
        sum_group!(upwelling, downwelling, fluxes, g₀, group, state, batch_size)
    end

    return nothing
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Solve the fluxes of the batch of columns of `state`, and the longwave response if `rtm` needs it, in groups of
`g_point_batch` g points. The last group is smaller if the group size does not divide the number of g points.
"""
function solve_g_point_batches!(rtm::EcCKDRadiativeTransferModel, state, batch_size)
    rtm.atmospheric_state.g_point_batch isa StoredLayerCoefficients && return solve_stored_coefficients!(rtm, state, batch_size)
    T₀ = rtm.surface_radiation.surface_temperature
    solve_longwave_groups!(rtm.upwelling_longwave_flux, rtm.downwelling_longwave_flux, T₀, rtm, state, batch_size)
    solve_shortwave_groups!(rtm.upwelling_shortwave_flux, rtm.downwelling_shortwave_flux, rtm, state, batch_size)

    if solves_longwave_response(rtm)
        updates = rtm.approximate_updates
        solve_longwave_groups!(updates.upwelling_longwave_response, updates.downwelling_longwave_response,
                               PerturbedSurfaceTemperature(T₀, surface_temperature_bounds(rtm)), rtm, state, batch_size)
    end

    return nothing
end
