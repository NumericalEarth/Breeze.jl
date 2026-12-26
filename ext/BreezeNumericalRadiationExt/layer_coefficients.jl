#####
##### Column radiative transfer from stored layer coefficients
#####
##### A layer's optics and its two-stream coefficients depend on no other layer: only the sweeps that combine the layers
##### of a column are sequential. With `store_layer_coefficients` the coefficients of a group of `G` g points are
##### computed for all columns, g points and layers of a batch by one launch with one work item each, and stored in
##### the solver scratch, `(Nx, rows, G, N)`. The sweeps, one work item per column and g point, then read the coefficients
##### and carry only the recurrences over the layers, and a third kernel sums the g points (`g_point_batches.jl`).
##### The longwave coefficients do not depend on the surface, so the longwave response needs only the sweeps again.
#####

# The solver scratch of batch column `c` at the `m`-th g point of a group
@inline stored_coefficients(array, c, m) = view(array, c, m, :)

@inline stored_shortwave_scratch(c, m, workspace) =
    ShortwaveColumnScratch(stored_coefficients(workspace.reflectance, c, m),
                           stored_coefficients(workspace.transmittance, c, m),
                           stored_coefficients(workspace.direct_reflectance, c, m),
                           stored_coefficients(workspace.direct_diffuse_transmittance, c, m),
                           stored_coefficients(workspace.direct_flux, c, m),
                           stored_coefficients(workspace.stack_albedo, c, m),
                           stored_coefficients(workspace.source, c, m))

# Zero the fluxes of one column at one g point: the sweeps add to them
@inline function zero_fluxes!(up, down, N)
    FT = eltype(up)
    for k in unstored_interfaces(up)+1:N+1
        set_flux!(up, k, zero(FT))
        set_flux!(down, k, zero(FT))
    end
    return nothing
end

#####
##### Longwave: the transmittance and the upward and downward sources of every layer, in the scratch that the
##### shortwave uses for its transmittance, reflectance and direct reflectance. The sweeps keep the flux that enters
##### each layer from above in that of the direct diffuse transmittance
#####

@kernel function _longwave_layer_coefficients!(workspace, g₀, gas_model, cloud, mole_fractions, liquid_radius, ice_radius)
    i, jᵇ, m, k = @index(Global, NTuple)

    FT = eltype(workspace)
    c = batch_column(i, jᵇ)
    optics = LayerOptics(Longwave(), gas_model, workspace, mole_fractions, cloud, liquid_radius, ice_radius, c)
    τ, Bₖ, Bₖ₊₁ = optics(g₀ + m, k)
    transmittance, source_up, source_down = no_scattering_longwave_sources(FT, τ, Bₖ, Bₖ₊₁)

    @inbounds begin
        workspace.transmittance[c, m, k] = transmittance
        workspace.reflectance[c, m, k] = source_up
        workspace.direct_reflectance[c, m, k] = source_down
    end
end

@kernel function _longwave_sweeps!(fluxes, g₀, workspace, state, gas_model, surface_temperature, surface_emissivity)
    i, jᵇ, m = @index(Global, NTuple)

    FT = eltype(workspace)
    g = g₀ + m
    j = jᵇ + state.row_offset
    c = batch_column(i, jᵇ)
    N = number_of_layers(state)
    Nₑ = number_of_extension_layers(state.extension)

    @inbounds begin
        T₀ = surface_temperature[i, j, 1]
        ε = surface_emissivity[i, j, 1]
        weight = gas_model.longwave_weights[g]
    end

    up = g_point_flux_column(fluxes.up, c, m, Nₑ, N, one(FT))
    down = g_point_flux_column(fluxes.down, c, m, Nₑ, N, -one(FT))
    emission = TabulatedSurfaceEmission(gas_model, T₀; emissivity = ε)

    zero_fluxes!(up, down, N)
    no_scattering_longwave_sweeps!(up, down, weight, zero(FT), emission[g], 1 - ε, N,
                                   stored_coefficients(workspace.transmittance, c, m),
                                   stored_coefficients(workspace.reflectance, c, m),
                                   stored_coefficients(workspace.direct_reflectance, c, m),
                                   stored_coefficients(workspace.direct_diffuse_transmittance, c, m))
end

#####
##### Shortwave: the five two-stream coefficients of every layer
#####

@kernel function _shortwave_layer_coefficients!(workspace, g₀, row_offset, gas_model, cloud, mole_fractions,
                                                liquid_radius, ice_radius)
    i, jᵇ, m, k = @index(Global, NTuple)

    FT = eltype(workspace)
    c = batch_column(i, jᵇ)
    optics = LayerOptics(Shortwave(), gas_model, workspace, mole_fractions, cloud, liquid_radius, ice_radius, c)
    @inbounds μ₀ = shortwave_zenith_cosine(FT, workspace.cos_zenith[i, jᵇ + row_offset])
    reflectance, transmittance, direct_reflectance, direct_diffuse_transmittance, direct_transmittance =
        shortwave_layer_coefficients(FT, μ₀, optics(g₀ + m, k)...)

    @inbounds begin
        workspace.reflectance[c, m, k] = reflectance
        workspace.transmittance[c, m, k] = transmittance
        workspace.direct_reflectance[c, m, k] = direct_reflectance
        workspace.direct_diffuse_transmittance[c, m, k] = direct_diffuse_transmittance
        workspace.direct_flux[c, m, k] = direct_transmittance
    end
end

@kernel function _shortwave_sweeps!(fluxes, g₀, workspace, state, gas_model, solar_constant,
                                    direct_surface_albedo, diffuse_surface_albedo)
    i, jᵇ, m = @index(Global, NTuple)

    FT = eltype(workspace)
    g = g₀ + m
    j = jᵇ + state.row_offset
    c = batch_column(i, jᵇ)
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

    zero_fluxes!(up, down, N)
    shortwave_adding_sweeps!(up, down, weight, shortwave_zenith_cosine(FT, μ₀),
                             solar_constant_at(solar_constant, i, j) * max(μ₀, 0), α_direct, α_diffuse,
                             N, stored_shortwave_scratch(c, m, workspace))
end

#####
##### The groups
#####

function solve_group!(::Longwave, rtm, state, batch_size, g₀, group)
    grid = state.grid
    arch = architecture(grid)
    workspace = rtm.atmospheric_state
    fluxes = workspace.g_point_fluxes
    longwave = rtm.longwave_solver
    gas_model = longwave.gas_model
    surface = rtm.surface_radiation
    T₀ = surface.surface_temperature
    N = number_of_layers(workspace)

    launch!(arch, grid, (batch_size..., group, N), _longwave_layer_coefficients!, workspace, g₀, gas_model, longwave.cloud,
            longwave.mole_fractions, rtm.liquid_effective_radius.radius, rtm.ice_effective_radius.radius)

    launch!(arch, grid, (batch_size..., group), _longwave_sweeps!, fluxes, g₀, workspace, state, gas_model,
            T₀, surface.surface_emissivity)
    sum_group!(rtm.upwelling_longwave_flux, rtm.downwelling_longwave_flux, fluxes, g₀, group, state, batch_size)

    # The same layers over the perturbed surface, into the longwave responses
    if solves_longwave_response(rtm)
        updates = rtm.approximate_updates
        launch!(arch, grid, (batch_size..., group), _longwave_sweeps!, fluxes, g₀, workspace, state, gas_model,
                PerturbedSurfaceTemperature(T₀, surface_temperature_bounds(rtm)), surface.surface_emissivity)
        sum_group!(updates.upwelling_longwave_response, updates.downwelling_longwave_response, fluxes, g₀, group,
                   state, batch_size)
    end

    return nothing
end

function solve_group!(::Shortwave, rtm, state, batch_size, g₀, group)
    grid = state.grid
    arch = architecture(grid)
    workspace = rtm.atmospheric_state
    fluxes = workspace.g_point_fluxes
    longwave = rtm.longwave_solver
    shortwave = rtm.shortwave_solver
    gas_model = longwave.gas_model # the gas optics of both bands
    surface = rtm.surface_radiation
    N = number_of_layers(workspace)

    launch!(arch, grid, (batch_size..., group, N), _shortwave_layer_coefficients!, workspace, g₀, state.row_offset,
            gas_model, shortwave.cloud, longwave.mole_fractions,
            rtm.liquid_effective_radius.radius, rtm.ice_effective_radius.radius)

    launch!(arch, grid, (batch_size..., group), _shortwave_sweeps!, fluxes, g₀, workspace, state, gas_model,
            shortwave.solar_constant, surface.direct_surface_albedo, surface.diffuse_surface_albedo)
    sum_group!(rtm.upwelling_shortwave_flux, rtm.downwelling_shortwave_flux, fluxes, g₀, group, state, batch_size)

    return nothing
end

# Solve the `Ng` g points of a band in groups of `G`. The whole groups run under `ReactantCore.@trace`: a plain loop on ordinary
# arrays, a single traced loop under Reactant, so that the compiled program holds the solve of a group once however
# many groups there are. A last, smaller group is launched over another size and follows the loop.
function solve_groups!(band, rtm, state, batch_size, Ng, G)
    whole = Ng ÷ G

    if whole == 1
        solve_group!(band, rtm, state, batch_size, 0, G)
    else
        @trace mincut=true track_numbers=false for n in 1:whole
            solve_group!(band, rtm, state, batch_size, (n - 1) * G, G)
        end
    end

    rest = Ng - whole * G
    rest > 0 && solve_group!(band, rtm, state, batch_size, whole * G, rest)

    return nothing
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Solve the fluxes of the batch of columns of `state`, and the longwave response if `rtm` needs it, in groups of g
points whose layer coefficients are stored before the sweeps. The last group is smaller if the group size does not
divide the number of g points.
"""
function solve_stored_coefficients!(rtm::EcCKDRadiativeTransferModel, state, batch_size)
    G = rtm.atmospheric_state.g_point_batch.size
    solve_groups!(Longwave(), rtm, state, batch_size, length(rtm.longwave_solver.weights), G)
    solve_groups!(Shortwave(), rtm, state, batch_size, length(rtm.shortwave_solver.weights), G)
    return nothing
end
