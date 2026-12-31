#####
##### Column radiative transfer
#####
##### The layer pass prepares a batch of whole rows. Each work item then solves a single
##### g point of one column. The final pass weights and sums the fluxes in spectral order.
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

Solve the longwave and shortwave fluxes for a batch of `(Nx, rows)` columns. Each solve
writes per-g-point fluxes to the same workspace, so sum them before the next solve.
"""
function solve_columns!(rtm::EcCKDRadiativeTransferModel, state, batch_size)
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
    columns = Nx * rows
    faces = number_of_grid_faces(workspace)
    column_offset = Nx * state.row_offset

    launch!(arch, grid, (length(gas_model.longwave_weights), columns), _longwave_g_point_fluxes!,
            workspace, Nx, column_offset, gas_model, longwave.cloud, longwave.mole_fractions,
            surface.surface_temperature, surface.surface_emissivity, liquid_radius, ice_radius,
            nothing, false)

    launch_sum_g_point_fluxes!(arch, grid, (columns, faces),
                               rtm.upwelling_longwave_flux, rtm.downwelling_longwave_flux,
                               workspace, Nx, column_offset, gas_model.longwave_weights)

    # The longwave fluxes at the perturbed surface temperature, into the longwave responses
    if solves_longwave_response(rtm)
        updates = rtm.approximate_updates
        launch!(arch, grid, (length(gas_model.longwave_weights), columns), _longwave_g_point_fluxes!,
                workspace, Nx, column_offset, gas_model, longwave.cloud, longwave.mole_fractions,
                surface.surface_temperature, surface.surface_emissivity, liquid_radius, ice_radius,
                surface_temperature_bounds(rtm), true)

        launch_sum_g_point_fluxes!(arch, grid, (columns, faces),
                                   updates.upwelling_longwave_response, updates.downwelling_longwave_response,
                                   workspace, Nx, column_offset, gas_model.longwave_weights)
    end

    launch!(arch, grid, (length(gas_model.shortwave_weights), columns), _shortwave_g_point_fluxes!,
            workspace, Nx, column_offset, gas_model, shortwave.cloud, longwave.mole_fractions,
            shortwave.solar_constant,
            surface.direct_surface_albedo, surface.diffuse_surface_albedo, liquid_radius, ice_radius)

    launch_sum_g_point_fluxes!(arch, grid, (columns, faces),
                               rtm.upwelling_shortwave_flux, rtm.downwelling_shortwave_flux,
                               workspace, Nx, column_offset, gas_model.shortwave_weights)

    return nothing
end

@inline solar_constant_at(solar_constant::Number, i, j) = solar_constant
@inline solar_constant_at(solar_constant::AbstractArray, i, j) = @inbounds solar_constant[i, j]

# Longwave: no downwelling flux enters the top of the atmosphere; the surface emits `ε B(T₀)` per
# g point and reflects `1 - ε` of the downwelling flux. With `perturbed`, the surface temperature is
# `perturbed_surface_temperature(T₀, T₀_bounds)`, for the longwave response of the approximate updates.
@kernel function _longwave_g_point_fluxes!(workspace, Nx, column_offset, gas_model, cloud, mole_fractions,
                                           surface_temperature, surface_emissivity, liquid_radius, ice_radius,
                                           T₀_bounds, perturbed)
    g, c = @index(Global, NTuple)

    FT = eltype(workspace)
    ℓ = c + column_offset
    i = column_i(ℓ, Nx)
    j = column_j(ℓ, Nx)
    N = number_of_layers(workspace)

    @inbounds begin
        T = surface_temperature[i, j, 1]
        ε = surface_emissivity[i, j, 1]
    end

    T₀ = perturbed ? perturbed_surface_temperature(T, T₀_bounds) : T

    ℐ_up = GPointFluxColumn(workspace.upwelling, g, c, N)
    ℐ_dn = GPointFluxColumn(workspace.downwelling, g, c, N)
    optics = LayerOptics(Longwave(), gas_model, workspace, mole_fractions, cloud, liquid_radius, ice_radius, c)
    surface_emission = TabulatedSurfaceEmission(gas_model, T₀; emissivity = ε)
    transmittance, source_up = longwave_scratch(g, c, workspace)

    streaming_longwave_fluxes!(ℐ_up, ℐ_dn,
                               GPointLayerOptics(optics, g), GPointEntry(surface_emission, g), 1 - ε, zero(FT),
                               (one(FT),), 1, N, transmittance, source_up)
end

# Shortwave: the horizontal irradiance at the top of the atmosphere is `S₀ μ₀` where the sun is up
@kernel function _shortwave_g_point_fluxes!(workspace, Nx, column_offset, gas_model, cloud, mole_fractions,
                                            solar_constant,
                                            direct_surface_albedo, diffuse_surface_albedo, liquid_radius, ice_radius)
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

    ℐ_up = GPointFluxColumn(workspace.upwelling, g, c, N)
    ℐ_dn = GPointFluxColumn(workspace.downwelling, g, c, N)
    optics = LayerOptics(Shortwave(), gas_model, workspace, mole_fractions, cloud, liquid_radius, ice_radius, c)

    streaming_shortwave_fluxes!(ℐ_up, ℐ_dn,
                                GPointLayerOptics(optics, g), μ₀,
                                solar_constant_at(solar_constant, i, j) * max(μ₀, 0), α_direct, α_diffuse,
                                (one(FT),), 1, N, shortwave_scratch(g, c, workspace))
end

# The fluxes on face `kᶠ` of column `(i, j)`: the g points' fluxes times their weights, added in
# the order of the g points. The flux fields are positive upward, so the downwelling flux is
# stored negative.
@kernel function _sum_g_point_fluxes!(upwelling, downwelling, workspace, Nx, column_offset, weights)
    c, kᶠ = @index(Global, NTuple)

    FT = eltype(workspace)
    ℓ = c + column_offset
    i = column_i(ℓ, Nx)
    j = column_j(ℓ, Nx)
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

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Sum the g-point fluxes for each column and grid face. On a GPU, stage eight g points at
a time in shared memory so neighboring work items can read consecutive fluxes. Each
work item accumulates one face in the same g-point order as the plain kernel.
"""
launch_sum_g_point_fluxes!(arch, grid, worksize, args...) = launch!(arch, grid, worksize, _sum_g_point_fluxes!, args...)

# Columns per block and g points per staged chunk: two (8 + 1) × 128 local tiles, 9 KiB for Float32,
# small enough for full occupancy on an A100
const SUM_G_POINT_COLUMNS = 128
const SUM_G_POINT_CHUNK = 8

function launch_sum_g_point_fluxes!(arch::GPU, grid, worksize::NTuple{2, Int}, upwelling, downwelling,
                                    workspace, Nx, column_offset, weights)
    prod(worksize) == 0 && return nothing
    Ng = length(weights)
    # Whole blocks only, so that every work item reaches the barriers; the kernel skips the columns past the batch
    Nb, faces = worksize
    padded = (cld(Nb, SUM_G_POINT_COLUMNS) * SUM_G_POINT_COLUMNS, faces)
    loop! = _staged_sum_g_point_fluxes!(device(arch), StaticSize((SUM_G_POINT_COLUMNS, 1)), StaticSize(padded))
    loop!(convert_to_device(arch, (upwelling, downwelling, workspace, Nx, column_offset, weights))..., Val(Ng))
    return nothing
end

# The tile rows are padded to SUM_G_POINT_CHUNK + 1 (odd) so that the work items' reads `tile[g, t]` fall in
# different banks. On the CPU, KernelAbstractions splits the kernel at each barrier: the accumulators are
# private memory and the indices are taken again after each barrier.
@kernel function _staged_sum_g_point_fluxes!(upwelling, downwelling, workspace, Nx, column_offset, weights,
                                             ::Val{Ng}) where Ng
    tile_up = @localmem eltype(workspace) (SUM_G_POINT_CHUNK + 1, SUM_G_POINT_COLUMNS)
    tile_dn = @localmem eltype(workspace) (SUM_G_POINT_CHUNK + 1, SUM_G_POINT_COLUMNS)
    ℐ = @private eltype(workspace) (2,)
    @inbounds begin
        ℐ[1] = zero(eltype(workspace))
        ℐ[2] = zero(eltype(workspace))
    end

    for g₀ in 0:SUM_G_POINT_CHUNK:Ng - 1
        # Copy workspace[g₀ + 1:g₀ + G, c₀ + 1:c₀ + Nc, k], element m by work item m mod Nc
        t, _ = @index(Local, NTuple)
        c, kᶠ = @index(Global, NTuple)
        Nc = SUM_G_POINT_COLUMNS
        G = min(SUM_G_POINT_CHUNK, Ng - g₀)
        Nb = batch_columns(workspace)
        k = number_of_grid_faces(workspace) + 1 - kᶠ
        c₀ = c - t
        @inbounds for m in t-1:Nc:G * Nc - 1
            g = m % G + 1
            s = m ÷ G + 1
            if c₀ + s <= Nb
                tile_up[g, s] = workspace.upwelling[g₀ + g, c₀ + s, k]
                tile_dn[g, s] = workspace.downwelling[g₀ + g, c₀ + s, k]
            end
        end

        @synchronize

        t, _ = @index(Local, NTuple)
        FT = eltype(workspace)
        c, _ = @index(Global, NTuple)
        if c <= batch_columns(workspace)
            @inbounds for g in 1:min(SUM_G_POINT_CHUNK, Ng - g₀)
                w = convert(FT, weights[g₀ + g])
                ℐ[1] += w * tile_up[g, t]
                ℐ[2] += w * tile_dn[g, t]
            end
        end

        @synchronize
    end

    c, kᶠ = @index(Global, NTuple)
    if c <= batch_columns(workspace)
        ℓ = c + column_offset
        i = column_i(ℓ, Nx)
        j = column_j(ℓ, Nx)
        @inbounds begin
            upwelling[i, j, kᶠ] = ℐ[1]
            downwelling[i, j, kᶠ] = -ℐ[2]
        end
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

    for (row_offset, batch_size) in column_batches(workspace, grid)
        state = ColumnState(rtm, model, row_offset)
        compute_extension_pressure!(state, batch_size)
        compute_layer_state!(workspace, state, gas_model, batch_size)
        solve_columns!(rtm, state, batch_size)
    end

    return nothing
end
