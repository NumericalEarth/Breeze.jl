#####
##### Column workspace: the per-column storage of the ecCKD radiation, for one batch of columns
#####
##### The columns are solved in batches of whole rows of the grid, `rows` rows of `Nx` columns at a
##### time (`column_batches` of the radiation model), and the workspace holds one batch. Within a batch, column `c = i + (jᵇ - 1) Nx` is the `jᵇ`-th row of the
##### batch, and with `N = Nz + Nₑ` layers (`Nₑ` extension layers) the arrays are laid out top-down
##### in NumericalRadiation's convention.
#####
##### The workspace holds what is expensive to recompute for every g point: the per-layer gas
##### optics stencil, gas amounts and water paths, and the interface temperatures with their
##### brackets on the Planck source table, which a layer pass fills with one work item per layer,
##### and what the column solvers need for every g point of every column, which they solve with
##### one work item each (`radiative_transfer_kernels.jl`): the scratch they sweep through and the
##### g point's fluxes on the grid's faces, which a last pass sums over the g points into the flux
##### fields of the radiation model. These arrays lead with the g point, so that the g points of a
##### column, which read the same layers, lie next to each other in memory. With `Ng` the larger of
##### the numbers of longwave and shortwave g points they hold `Ng Nb (7 N + 2 Nz + 4)` numbers,
##### which is what `column_batches` caps. Subgrid clouds (McICA) add the cloud fraction of every
##### layer and the condensate scaling of every g point's subcolumn, `Ng Nb N` numbers more.
#####

"""
$(TYPEDEF)

Per-layer state, solver scratch and g-point fluxes of the ecCKD radiation of one batch of
`Nb = Nx × rows` columns of `N` layers, `Nz` of them on the grid, with `Ng` the larger of the
numbers of longwave and shortwave g points.

Fields:
- `stencil`: The gas optics stencil of every layer, a [`LayerStencils`](@ref), or `nothing` for a
  gas optics model without interpolation tables
- `dry_air`, `water_vapor`, `ozone`: Layer gas amounts [mol m⁻²], `(Nb, N)`
- `liquid_water_path`, `ice_water_path`: Layer cloud water paths [kg m⁻²], `(Nb, N)`, or `nothing`
  for a clear sky
- `interface_temperatures`: Interface temperatures [K], `(Nb, N + 1)`
- `source_bracket`: The bracket of every interface temperature on the Planck source table, a
  [`SourceBrackets`](@ref), or `nothing` for a gas optics model without a source table
- `reflectance`, `transmittance`, `direct_reflectance`, `direct_diffuse_transmittance`,
  `direct_flux`: Shortwave adding-method layer scratch of every g point, `(Ng, Nb, N)`. The
  longwave solution reuses `transmittance` and `reflectance` for its layer transmittance and
  upward source.
- `stack_albedo`, `source`: Shortwave adding-method interface scratch of every g point, `(Ng, Nb, N + 1)`
- `upwelling`, `downwelling`: The fluxes of every g point on the grid's faces, top-down and each
  positive in its own direction, `(Ng, Nb, Nz + 1)`; the longwave and the shortwave solution use
  them in turn
- `extension_pressure`: Hydrostatic pressure on the extension faces, bottom-up from the grid
  top, `(Nb, Nₑ + 1)`, or `nothing` without an overlying atmosphere
- `cos_zenith`: Cosine of the solar zenith angle of every column of the grid, `(Nx Ny,)`
- `extension`: The materialized [`OverlyingAtmosphereColumn`](@ref) above the grid top, or `nothing`
- `cloud_fraction`: Layer cloud fractions, `(Nb, N)`, or `nothing` without subgrid clouds
- `overlap_parameter`: The overlap parameter between every layer and the one above it, `(Nb, N)`,
  or `nothing` without subgrid clouds or for maximum-random overlap
- `condensate_spread`: The relative standard deviation of the in-cloud condensate of every layer,
  `(Nb, N)`, negative where the subcolumns' own applies, or `nothing` unless the cloud fraction
  source gives one (`SubgridDistributionCloudFraction`)
- `subcolumn_scaling`: The factor that turns each layer's grid-mean condensate into that of the
  subcolumn of every g point, `(Ng, Nb, N)`, or `nothing` without subgrid clouds
- `subcolumns`: The materialized [`SubcolumnClouds`](@ref), or `nothing` for homogeneous clouds
- `rows`: The number of grid rows in a batch

Arrays of different sizes carry separate types: Reactant's kernel arrays encode their
dimensions in the type.
"""
struct ColumnWorkspace{FT, AF, FF, GL, GI, GF, S, W, B, P, V, X, CF, OP, CS, SS, SC}
    stencil :: S
    dry_air :: AF
    water_vapor :: AF
    ozone :: AF
    liquid_water_path :: W
    ice_water_path :: W
    interface_temperatures :: FF
    source_bracket :: B
    reflectance :: GL
    transmittance :: GL
    direct_reflectance :: GL
    direct_diffuse_transmittance :: GL
    direct_flux :: GL
    stack_albedo :: GI
    source :: GI
    upwelling :: GF
    downwelling :: GF
    extension_pressure :: P
    cos_zenith :: V
    extension :: X
    cloud_fraction :: CF
    overlap_parameter :: OP
    condensate_spread :: CS
    subcolumn_scaling :: SS
    subcolumns :: SC
    rows :: Int
end

"""
$(TYPEDEF)

The gas optics stencil of every layer of a batch: the lower index and weight of the pressure,
temperature and water vapor brackets, `(Nb, N)` each. The upper index of every bracket is the
lower index plus one.
"""
struct LayerStencils{AI, AF}
    pressure_index :: AI
    pressure_weight :: AF
    temperature_index :: AI
    temperature_weight :: AF
    water_vapor_index :: AI
    water_vapor_weight :: AF
end

Adapt.adapt_structure(to, s::LayerStencils) =
    LayerStencils(adapt(to, s.pressure_index), adapt(to, s.pressure_weight),
                  adapt(to, s.temperature_index), adapt(to, s.temperature_weight),
                  adapt(to, s.water_vapor_index), adapt(to, s.water_vapor_weight))

"""
$(TYPEDEF)

The bracket of every interface temperature of a batch on the Planck source table: its lower index
and its weight, `(Nb, N + 1)` each. The upper index is the lower index plus one. The bracket does
not depend on the g point, so the layer pass takes it once per interface.
"""
struct SourceBrackets{AI, AF}
    index :: AI
    weight :: AF
end

Adapt.adapt_structure(to, b::SourceBrackets) = SourceBrackets(adapt(to, b.index), adapt(to, b.weight))

# The float type is that of the layer arrays; every other parameter follows from the fields.
function ColumnWorkspace{FT}(args...) where FT
    fields = NamedTuple{fieldnames(ColumnWorkspace)}(args)
    AF = typeof(fields.dry_air)
    FF = typeof(fields.interface_temperatures)
    GL = typeof(fields.reflectance)
    GI = typeof(fields.stack_albedo)
    GF = typeof(fields.upwelling)
    S = typeof(fields.stencil)
    W = typeof(fields.liquid_water_path)
    B = typeof(fields.source_bracket)
    P = typeof(fields.extension_pressure)
    V = typeof(fields.cos_zenith)
    X = typeof(fields.extension)
    CF = typeof(fields.cloud_fraction)
    OP = typeof(fields.overlap_parameter)
    CS = typeof(fields.condensate_spread)
    SS = typeof(fields.subcolumn_scaling)
    SC = typeof(fields.subcolumns)
    return ColumnWorkspace{FT, AF, FF, GL, GI, GF, S, W, B, P, V, X, CF, OP, CS, SS, SC}(args...)
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Allocate a zeroed [`ColumnWorkspace`](@ref) of float type `FT` on architecture `arch` for batches
of `rows` rows of `Nx` columns of `N` layers, and the cosine of the solar zenith angle of all `Nc`
columns of the grid. `gas_model` gives the number of g points and decides whether there are
stencils to store, `cloud` whether there are water paths, and `extension` (a materialized
[`OverlyingAtmosphereColumn`](@ref) or `nothing`) whether there are extension pressures and how
many of the `N` layers lie on the grid. `subcolumns` (a materialized [`SubcolumnClouds`](@ref)
or `nothing`) decides whether there are cloud fractions and subcolumns to store.
"""
function ColumnWorkspace(arch, FT, Nx, rows, Nc, N, gas_model, cloud, extension, subcolumns = nothing)
    Nb = Nx * rows
    Ng = max(length(gas_model.longwave_weights), length(gas_model.shortwave_weights))
    Nz = N - number_of_extension_layers(extension)
    layers() = on_architecture(arch, zeros(FT, Nb, N))
    interfaces() = on_architecture(arch, zeros(FT, Nb, N + 1))
    g_point_layers() = on_architecture(arch, zeros(FT, Ng, Nb, N))
    g_point_interfaces() = on_architecture(arch, zeros(FT, Ng, Nb, N + 1))
    g_point_faces() = on_architecture(arch, zeros(FT, Ng, Nb, Nz + 1))
    stencil = layer_stencils(arch, FT, Nb, N, gas_model)
    liquid_water_path = water_path_array(arch, FT, Nb, N, cloud)
    ice_water_path = water_path_array(arch, FT, Nb, N, cloud)
    source_bracket = source_brackets(arch, FT, Nb, N, gas_model)
    extension_pressure = extension_pressure_array(arch, FT, Nb, extension)
    cos_zenith = on_architecture(arch, zeros(FT, Nc))
    cloud_fraction = subcolumn_array(subcolumns, layers)
    overlap_parameter = overlap_parameter_array(subcolumns, layers)
    condensate_spread = condensate_spread_array(subcolumns, layers)
    subcolumn_scaling = subcolumn_array(subcolumns, g_point_layers)
    return ColumnWorkspace{FT}(stencil, layers(), layers(), layers(),
                               liquid_water_path, ice_water_path, interfaces(), source_bracket,
                               g_point_layers(), g_point_layers(), g_point_layers(), g_point_layers(), g_point_layers(),
                               g_point_interfaces(), g_point_interfaces(),
                               g_point_faces(), g_point_faces(),
                               extension_pressure, cos_zenith, extension,
                               cloud_fraction, overlap_parameter, condensate_spread, subcolumn_scaling, subcolumns, rows)
end

# Arrays that only subgrid clouds need, and of those the overlap parameters only an overlap that has them
subcolumn_array(::Nothing, allocate) = nothing
subcolumn_array(subcolumns, allocate) = allocate()

overlap_parameter_array(::Nothing, allocate) = nothing
overlap_parameter_array(subcolumns::SubcolumnClouds, allocate) = overlap_parameter_array(subcolumns.overlap, allocate)
overlap_parameter_array(::MaximumRandomOverlap, allocate) = nothing
overlap_parameter_array(::ExponentialOverlap, allocate) = allocate()

# The spreads of the in-cloud condensate, for a cloud fraction source that gives them per cell
condensate_spread_array(::Nothing, allocate) = nothing
condensate_spread_array(subcolumns::SubcolumnClouds, allocate) = condensate_spread_array(subcolumns.cloud_fraction, allocate)
condensate_spread_array(source, allocate) = nothing
condensate_spread_array(::SubgridDistributionCloudFraction, allocate) = allocate()

function layer_stencils(arch, FT, Nb, N, ::EcCKDTabulatedGasOpticsModel)
    indices() = on_architecture(arch, zeros(Int32, Nb, N))
    weights() = on_architecture(arch, zeros(FT, Nb, N))
    return LayerStencils(indices(), weights(), indices(), weights(), indices(), weights())
end

layer_stencils(arch, FT, Nb, N, ::EcCKDGasOpticsModel) = nothing

# Only a tabulated model with a Planck source table has brackets to store
source_brackets(arch, FT, Nb, N, gas_model::EcCKDGasOpticsModel) = nothing

function source_brackets(arch, FT, Nb, N, gas_model::EcCKDTabulatedGasOpticsModel)
    isnothing(gas_model.longwave_source_table) && return nothing
    return SourceBrackets(on_architecture(arch, zeros(Int32, Nb, N + 1)), on_architecture(arch, zeros(FT, Nb, N + 1)))
end

water_path_array(arch, FT, Nb, N, ::Nothing) = nothing
water_path_array(arch, FT, Nb, N, cloud) = on_architecture(arch, zeros(FT, Nb, N))

extension_pressure_array(arch, FT, Nb, ::Nothing) = nothing
extension_pressure_array(arch, FT, Nb, extension) =
    on_architecture(arch, zeros(FT, Nb, number_of_extension_layers(extension) + 1))

Adapt.adapt_structure(to, workspace::ColumnWorkspace{FT}) where FT =
    ColumnWorkspace{FT}(adapt(to, workspace.stencil),
                        adapt(to, workspace.dry_air),
                        adapt(to, workspace.water_vapor),
                        adapt(to, workspace.ozone),
                        adapt(to, workspace.liquid_water_path),
                        adapt(to, workspace.ice_water_path),
                        adapt(to, workspace.interface_temperatures),
                        adapt(to, workspace.source_bracket),
                        adapt(to, workspace.reflectance),
                        adapt(to, workspace.transmittance),
                        adapt(to, workspace.direct_reflectance),
                        adapt(to, workspace.direct_diffuse_transmittance),
                        adapt(to, workspace.direct_flux),
                        adapt(to, workspace.stack_albedo),
                        adapt(to, workspace.source),
                        adapt(to, workspace.upwelling),
                        adapt(to, workspace.downwelling),
                        adapt(to, workspace.extension_pressure),
                        adapt(to, workspace.cos_zenith),
                        adapt(to, workspace.extension),
                        adapt(to, workspace.cloud_fraction),
                        adapt(to, workspace.overlap_parameter),
                        adapt(to, workspace.condensate_spread),
                        adapt(to, workspace.subcolumn_scaling),
                        adapt(to, workspace.subcolumns),
                        workspace.rows)

Base.eltype(::ColumnWorkspace{FT}) where FT = FT
Base.eltype(::Type{<:ColumnWorkspace{FT}}) where FT = FT

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The number of layers of the extended columns, `N = Nz + Nₑ`.
"""
@inline number_of_layers(workspace::ColumnWorkspace) = size(workspace.dry_air, 2)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The number of columns of a batch, `Nb = Nx × rows`.
"""
@inline batch_columns(workspace::ColumnWorkspace) = size(workspace.dry_air, 1)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The number of faces of the grid's layers, `Nz + 1`.
"""
@inline number_of_grid_faces(workspace::ColumnWorkspace) = size(workspace.upwelling, 3)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The batches of the rows of `grid` that `workspace` holds one at a time: the `(row_offset, size)` of
each, with `row_offset` the number of grid rows before the batch and `size = (Nx, rows)` the columns
it solves. Every batch is full, so the column kernels compile for one size: when the rows do not
divide `Ny`, the final batch overlaps the one before it (as for the RRTMGP optics), and the
overlapping columns are solved twice.
"""
function column_batches(workspace::ColumnWorkspace, grid)
    Nx, Ny = size(grid, 1), size(grid, 2)
    rows = workspace.rows
    return ((min(j₀, Ny - rows), (Nx, rows)) for j₀ in 0:rows:Ny-1)
end

# Column `c` of the batch, row `jᵇ` of it
@inline batch_column(i, jᵇ, Nx) = i + (jᵇ - 1) * Nx

# The scratch of g point `g` of batch column `c`: the shortwave adding method's, and the longwave
# solution's transmittance and upward source in two of the same rows
@inline shortwave_scratch(g, c, workspace) = ShortwaveColumnScratch(view(workspace.reflectance, g, c, :),
                                                                    view(workspace.transmittance, g, c, :),
                                                                    view(workspace.direct_reflectance, g, c, :),
                                                                    view(workspace.direct_diffuse_transmittance, g, c, :),
                                                                    view(workspace.direct_flux, g, c, :),
                                                                    view(workspace.stack_albedo, g, c, :),
                                                                    view(workspace.source, g, c, :))

@inline longwave_scratch(g, c, workspace) = (view(workspace.transmittance, g, c, :), view(workspace.reflectance, g, c, :))
