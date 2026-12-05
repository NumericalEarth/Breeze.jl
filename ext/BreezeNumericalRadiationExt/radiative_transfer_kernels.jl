#####
##### Column radiative transfer
#####
##### The columns are solved in batches of whole rows (`column_workspace.jl`). Per batch, a layer pass
##### stores the per-layer state with one work item per layer (`layer_optics.jl`). The longwave and
##### then the shortwave fluxes are solved with NumericalRadiation's streaming solvers, one g point
##### of one column per work item, reading the layer optics through the functors of
##### `layer_optics.jl` and storing the g point's fluxes on the grid's faces in the workspace. The g
##### points of a column do not depend on each other, so this is where the parallelism of the
##### radiation is: a kernel with one work item per column leaves most of a GPU idle. After each
##### solve one work item per face sums the g points, in their order, into the flux fields of the
##### radiation model.
#####

"""
$(TYPEDEF)

The fluxes of g point `g` on batch column `c` of the workspace's `(Ng, Nb, Nz + 1)` array `data`,
presented to NumericalRadiation's solvers as a top-down vector of the `N + 1` column interfaces.
The solvers add each g point's weighted fluxes to what the vector holds; this one reads as zero,
so that with a unit weight the solver stores the g point's own fluxes, and the `Nₑ` interfaces
above the grid top (whose fluxes only the solvers' sweeps need, and which they never read back)
are not stored: column interface `k > Nₑ` is entry `k - Nₑ`.
"""
struct GPointFluxColumn{FT, D} <: AbstractVector{FT}
    data :: D
    g :: Int
    column :: Int
    extension_layers :: Int
    layers :: Int
end

@inline GPointFluxColumn(data, g, c, N) =
    GPointFluxColumn{eltype(data), typeof(data)}(data, g, c, N + 1 - size(data, 3), N)

Base.size(flux::GPointFluxColumn) = (flux.layers + 1,)

@inline Base.getindex(flux::GPointFluxColumn{FT}, k::Int) where FT = zero(FT)

# The interface does not vary across the work items, so the branch is the same for all of them
@inline function Base.setindex!(flux::GPointFluxColumn, value, k::Int)
    Nₑ = flux.extension_layers
    if k > Nₑ
        @inbounds flux.data[flux.g, flux.column, k - Nₑ] = value
    end
    return value
end

"""
$(TYPEDEF)

Entry `g` of a per-g-point vector as a vector of one g point, for a solver that is handed
one g point at a time. The entry is read when the solver asks for it.
"""
struct GPointEntry{FT, V} <: AbstractVector{FT}
    values :: V
    g :: Int
end

@inline GPointEntry(values, g) = GPointEntry{eltype(values), typeof(values)}(values, g)

Base.size(::GPointEntry) = (1,)

@inline Base.getindex(entry::GPointEntry, ::Int) = @inbounds entry.values[entry.g]

"""
$(TYPEDEF)

The layer optics `optics` of g point `g` as the layer optics of a spectrum of one g point.
"""
struct GPointLayerOptics{O}
    optics :: O
    g :: Int
end

@inline (gpoint::GPointLayerOptics)(_, k) = gpoint.optics(gpoint.g, k)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Solve the longwave and shortwave fluxes of the `batch_size = (Nx, rows)` columns of the batch of
`state`, whose layer state the layer pass has stored in `rtm`'s workspace: per g point of every
column, stream the no-scattering longwave solver and then the two-stream shortwave solver through
the column's layer optics, and after each sum the g points' fluxes with their weights into the
flux fields of `rtm`. The shortwave irradiance is `f S₀ max(μ₀, 0)`, with `f` the Earth–Sun
distance factor of the date (`solar_irradiance_factor`); at night it is zero, the shortwave
fluxes vanish and the columns are not solved.

When `rtm` solves the longwave response of its approximate updates, the longwave solver runs a
second time at the perturbed surface temperature, into the longwave responses.

With subgrid clouds, every work item first draws its g point's subcolumn of its column, keyed by
the model `iteration` and the `region` of the domain (`sample_subcolumn!`, `subcolumn_region`); the
longwave response sees the same subcolumns as the longwave fluxes.
"""
function solve_columns!(rtm::EcCKDRadiativeTransferModel, state, batch_size, irradiance_factor, iteration = 0, region = 0)
    grid = state.grid
    arch = architecture(grid)
    workspace = rtm.atmospheric_state
    longwave = rtm.longwave_solver
    shortwave = rtm.shortwave_solver
    surface = rtm.surface_radiation
    gas_model = longwave.gas_model
    liquid_radius = rtm.liquid_effective_radius.radius
    ice_radius = rtm.ice_effective_radius.radius
    Nx, rows = batch_size
    faces = number_of_grid_faces(workspace)
    row_offset = state.row_offset
    longwave_key = subcolumn_key(workspace.subcolumns, iteration, LONGWAVE_SUBCOLUMNS, region)
    shortwave_key = subcolumn_key(workspace.subcolumns, iteration, SHORTWAVE_SUBCOLUMNS, region)

    launch!(arch, grid, (length(gas_model.longwave_weights), Nx, rows), _longwave_g_point_fluxes!,
            workspace, Nx, row_offset, gas_model, longwave.cloud, longwave.mole_fractions,
            surface.surface_temperature, UnperturbedSurface(), surface.surface_emissivity, liquid_radius, ice_radius,
            longwave_key)

    launch!(arch, grid, (Nx, rows, faces), _sum_g_point_fluxes!,
            rtm.upwelling_longwave_flux, rtm.downwelling_longwave_flux,
            workspace, Nx, row_offset, gas_model.longwave_weights)

    # The longwave fluxes at the perturbed surface temperature, into the longwave responses
    if solves_longwave_response(rtm)
        updates = rtm.approximate_updates
        perturbation = PerturbedSurface(surface_temperature_bounds(rtm))

        launch!(arch, grid, (length(gas_model.longwave_weights), Nx, rows), _longwave_g_point_fluxes!,
                workspace, Nx, row_offset, gas_model, longwave.cloud, longwave.mole_fractions,
                surface.surface_temperature, perturbation, surface.surface_emissivity, liquid_radius, ice_radius,
                longwave_key)

        launch!(arch, grid, (Nx, rows, faces), _sum_g_point_fluxes!,
                updates.upwelling_longwave_response, updates.downwelling_longwave_response,
                workspace, Nx, row_offset, gas_model.longwave_weights)
    end

    launch!(arch, grid, (length(gas_model.shortwave_weights), Nx, rows), _shortwave_g_point_fluxes!,
            workspace, Nx, row_offset, gas_model, shortwave.cloud, longwave.mole_fractions,
            shortwave.solar_constant, irradiance_factor,
            surface.direct_surface_albedo, surface.diffuse_surface_albedo, liquid_radius, ice_radius,
            shortwave_key)

    launch!(arch, grid, (Nx, rows, faces), _sum_g_point_fluxes!,
            rtm.upwelling_shortwave_flux, rtm.downwelling_shortwave_flux,
            workspace, Nx, row_offset, gas_model.shortwave_weights)

    return nothing
end

# The longwave and shortwave g points draw independent subcolumns
const LONGWAVE_SUBCOLUMNS = 1
const SHORTWAVE_SUBCOLUMNS = 2

# The subcolumn of g point `g` of column `(i, j)` (batch column `c`), drawn into the workspace for
# the layer optics to read; nothing to draw for homogeneous clouds
@inline draw_subcolumn!(workspace, g, c, i, j, N, ::Nothing) = nothing
@inline draw_subcolumn!(workspace, g, c, i, j, N, key) =
    sample_subcolumn!(workspace.subcolumn_scaling, workspace.cloud_fraction, workspace.overlap_parameter,
                      workspace.subcolumns, g, c, i, j, N, key, workspace.condensate_spread)

@inline solar_constant_at(solar_constant::Number, i, j) = solar_constant
@inline solar_constant_at(solar_constant::AbstractArray, i, j) = @inbounds solar_constant[i, j]

# The surface temperature of a longwave solve: the surface's own, or the perturbed one of the
# solve for the longwave response, limited to `bounds` (`perturbed_surface_temperature`)
struct UnperturbedSurface end

struct PerturbedSurface{B}
    bounds :: B
end

@inline solve_surface_temperature(T₀, ::UnperturbedSurface) = T₀
@inline solve_surface_temperature(T₀, perturbation::PerturbedSurface) = perturbed_surface_temperature(T₀, perturbation.bounds)

# Longwave: no downwelling flux enters the top of the atmosphere; the surface emits `ε B(T₀)` per
# g point and reflects `1 - ε` of the downwelling flux
@kernel function _longwave_g_point_fluxes!(workspace, Nx, row_offset, gas_model, cloud, mole_fractions,
                                           surface_temperature, perturbation, surface_emissivity, liquid_radius, ice_radius,
                                           key)
    g, i, jᵇ = @index(Global, NTuple)

    FT = eltype(workspace)
    j = jᵇ + row_offset
    c = batch_column(i, jᵇ, Nx)
    N = number_of_layers(workspace)

    @inbounds begin
        T₀ = solve_surface_temperature(surface_temperature[i, j, 1], perturbation)
        ε = surface_emissivity[i, j, 1]
    end

    draw_subcolumn!(workspace, g, c, i, j, N, key)

    ℐ_up = GPointFluxColumn(workspace.upwelling, g, c, N)
    ℐ_dn = GPointFluxColumn(workspace.downwelling, g, c, N)
    optics = LayerOptics(Longwave(), gas_model, workspace, mole_fractions, cloud, liquid_radius, ice_radius, c)
    surface_emission = TabulatedSurfaceEmission(gas_model, T₀; emissivity = ε)
    transmittance, source_up = longwave_scratch(g, c, workspace)

    streaming_longwave_fluxes!(ℐ_up, ℐ_dn,
                               GPointLayerOptics(optics, g), GPointEntry(surface_emission, g), 1 - ε, zero(FT),
                               (one(FT),), 1, N, transmittance, source_up)
end

# Shortwave: the horizontal irradiance at the top of the atmosphere is `S₀ μ₀`, zero at night
@kernel function _shortwave_g_point_fluxes!(workspace, Nx, row_offset, gas_model, cloud, mole_fractions,
                                            solar_constant, irradiance_factor,
                                            direct_surface_albedo, diffuse_surface_albedo, liquid_radius, ice_radius,
                                            key)
    g, i, jᵇ = @index(Global, NTuple)

    FT = eltype(workspace)
    j = jᵇ + row_offset
    c = batch_column(i, jᵇ, Nx)
    N = number_of_layers(workspace)

    @inbounds begin
        α_direct = direct_surface_albedo[i, j, 1]
        α_diffuse = diffuse_surface_albedo[i, j, 1]
        μ₀ = workspace.cos_zenith[column_index(i, j, Nx)]
    end

    draw_subcolumn!(workspace, g, c, i, j, N, key)

    ℐ_up = GPointFluxColumn(workspace.upwelling, g, c, N)
    ℐ_dn = GPointFluxColumn(workspace.downwelling, g, c, N)
    optics = LayerOptics(Shortwave(), gas_model, workspace, mole_fractions, cloud, liquid_radius, ice_radius, c)

    # In the dark the solver returns zeros, which are stored without the solve. This is a branch
    # on a value that varies across the grid, taken by all the g points of a column alike, and
    # what it skips is the whole cost of the work item.
    if μ₀ > 0
        streaming_shortwave_fluxes!(ℐ_up, ℐ_dn,
                                    GPointLayerOptics(optics, g), μ₀,
                                    irradiance_factor * solar_constant_at(solar_constant, i, j) * μ₀, α_direct, α_diffuse,
                                    (one(FT),), 1, N, shortwave_scratch(g, c, workspace))
    else
        @inbounds for k in 1:number_of_grid_faces(workspace)
            workspace.upwelling[g, c, k] = zero(FT)
            workspace.downwelling[g, c, k] = zero(FT)
        end
    end
end

# The fluxes on face `kᶠ` of column `(i, j)`: the g points' fluxes times their weights, added in
# the order of the g points. The flux fields are positive upward, so the downwelling flux is
# stored negative.
@kernel function _sum_g_point_fluxes!(upwelling, downwelling, workspace, Nx, row_offset, weights)
    i, jᵇ, kᶠ = @index(Global, NTuple)

    FT = eltype(workspace)
    j = jᵇ + row_offset
    c = batch_column(i, jᵇ, Nx)
    k = number_of_grid_faces(workspace) + 1 - kᶠ
    ℐ_up = zero(FT)
    ℐ_dn = zero(FT)

    @inbounds for g in 1:length(weights)
        w = convert(FT, weights[g])
        ℐ_up += w * workspace.upwelling[g, c, k]
        ℐ_dn += w * workspace.downwelling[g, c, k]
    end

    @inbounds begin
        upwelling[i, j, kᶠ] = ℐ_up
        downwelling[i, j, kᶠ] = -ℐ_dn
    end
end


AtmosphereModels.solver_cos_zenith(rtm::EcCKDRadiativeTransferModel) = rtm.atmospheric_state.cos_zenith

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Solve the ecCKD fluxes of `rtm` for the current state of `model`, batch by batch: integrate the
extension pressures, store the per-layer state, and solve the columns into the flux fields.
"""
function AtmosphereModels.solve_radiative_transfer!(rtm::EcCKDRadiativeTransferModel, model)
    grid = model.grid
    workspace = rtm.atmospheric_state
    gas_model = rtm.longwave_solver.gas_model

    update_cos_zenith!(workspace.cos_zenith, rtm.solar_position, grid, model.clock)
    irradiance_factor = convert(eltype(grid), solar_irradiance_factor(rtm.solar_position, model.clock))

    for (row_offset, batch_size) in column_batches(workspace, grid)
        state = ColumnState(rtm, model, row_offset)
        compute_extension_pressure!(state, batch_size)
        compute_layer_state!(workspace, state, gas_model, batch_size)
        solve_columns!(rtm, state, batch_size, irradiance_factor, model.clock.iteration, subcolumn_region(grid))
    end

    return nothing
end
