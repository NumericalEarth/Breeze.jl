#####
##### Column workspace: the per-column storage of the ecCKD radiation, for one batch of columns
#####
##### The columns of the grid are numbered linearly, `ℓ = i + (j - 1) Nx` (`column_index`), and solved
##### in batches of `Nb` consecutive columns, whatever the `(Nx, Ny)` shape of the grid: whole rows of
##### the grid (`column_batches` of the radiation model, `Nb = Nx × rows`), or any number of columns
##### (`column_batch_size`), which is what batches a list of columns, `(Nx, Ny) = (N, 1)`. The
##### workspace holds one batch. Column `c` of the batch that follows `column_offset` columns of the
##### grid is column `ℓ = c + column_offset`, and with `N = Nz + Nₑ` layers (`Nₑ` extension layers)
##### the arrays are laid out top-down in NumericalRadiation's convention.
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
##### which is what `column_batches` caps.
#####

"""
$(TYPEDEF)

Per-layer state, solver scratch and g-point fluxes of the ecCKD radiation of one batch of
`Nb` columns of `N` layers, `Nz` of them on the grid, with `Ng` the larger of the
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

The number of columns of a batch is the first dimension of the layer arrays (`batch_columns`).

Arrays of different sizes carry separate types: Reactant's kernel arrays encode their
dimensions in the type.
"""
struct ColumnWorkspace{FT, AF, FF, GL, GI, GF, S, W, B, P, V, X}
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
    return ColumnWorkspace{FT, AF, FF, GL, GI, GF, S, W, B, P, V, X}(args...)
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Allocate a zeroed [`ColumnWorkspace`](@ref) of float type `FT` on architecture `arch` for batches
of `Nb` columns of `N` layers, and the cosine of the solar zenith angle of all `Nc`
columns of the grid. `gas_model` gives the number of g points and decides whether there are
stencils to store, `cloud` whether there are water paths, and `extension` (a materialized
[`OverlyingAtmosphereColumn`](@ref) or `nothing`) whether there are extension pressures and how
many of the `N` layers lie on the grid.
"""
function ColumnWorkspace(arch, FT, Nb, Nc, N, gas_model, cloud, extension)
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
    return ColumnWorkspace{FT}(stencil, layers(), layers(), layers(),
                               liquid_water_path, ice_water_path, interfaces(), source_bracket,
                               g_point_layers(), g_point_layers(), g_point_layers(), g_point_layers(), g_point_layers(),
                               g_point_interfaces(), g_point_interfaces(),
                               g_point_faces(), g_point_faces(),
                               extension_pressure, cos_zenith, extension)
end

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
                        adapt(to, workspace.extension))

Base.eltype(::ColumnWorkspace{FT}) where FT = FT
Base.eltype(::Type{<:ColumnWorkspace{FT}}) where FT = FT

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The number of layers of the extended columns, `N = Nz + Nₑ`.
"""
@inline number_of_layers(workspace::ColumnWorkspace) = size(workspace.dry_air, 2)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The number of columns of a batch, `Nb`.
"""
@inline batch_columns(workspace::ColumnWorkspace) = size(workspace.dry_air, 1)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The number of faces of the grid's layers, `Nz + 1`.
"""
@inline number_of_grid_faces(workspace::ColumnWorkspace) = size(workspace.upwelling, 3)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The batches of the columns of `grid` that `workspace` holds one at a time: the `column_offset` of
each, the number of columns of the grid (in the linear order `ℓ = i + (j - 1) Nx`) before the batch,
which solves columns `column_offset .+ (1:Nb)`. Every batch is full, so the column kernels compile
for one size: when `Nb` does not divide the number of columns, the final batch overlaps the one
before it (as for the RRTMGP optics), and the overlapping columns are solved twice, to the same
values.
"""
function column_batches(workspace::ColumnWorkspace, grid)
    Nc = size(grid, 1) * size(grid, 2)
    Nb = batch_columns(workspace)
    return (min(c₀, Nc - Nb) for c₀ in 0:Nb:Nc-1)
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The number of columns of a batch of the ecCKD radiation on a grid of `(Nx, Ny)` columns:
`column_batch_size` consecutive columns in the linear order `ℓ = i + (j - 1) Nx` (at most all of
them), or the whole rows of `column_batches` batches, or with neither all the columns.
"""
resolve_column_batch_size(::Nothing, column_batches, Nx, Ny) = Nx * resolve_column_batch_rows(column_batches, Ny)

function resolve_column_batch_size(column_batch_size::Integer, column_batches, Nx, Ny)
    isnothing(column_batches) ||
        throw(ArgumentError("give either column_batch_size (columns per batch) or column_batches " *
                            "(number of batches of whole rows), not both"))
    column_batch_size ≥ 1 || throw(ArgumentError("column_batch_size must be at least 1; got $column_batch_size"))
    return min(Int(column_batch_size), Nx * Ny)
end

# The grid indices of column `ℓ = i + (j - 1) Nx` (the inverse of `column_index`)
@inline column_i(ℓ, Nx) = rem(ℓ - 1, Nx) + 1
@inline column_j(ℓ, Nx) = div(ℓ - 1, Nx) + 1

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
