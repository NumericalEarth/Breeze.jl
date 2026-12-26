#####
##### Column workspace: the per-column storage of the ecCKD radiation, for one batch of columns
#####
##### The columns are solved in batches of whole rows of the grid, `rows` rows of `Nx` columns at a
##### time (`column_batches` of the radiation model), and the workspace holds one batch. Within a batch,
##### column `c = (i, jᵇ)` is column `i` of the `jᵇ`-th row, and with `N = Nz + Nₑ` layers (`Nₑ` extension
##### layers) the arrays are laid out top-down in NumericalRadiation's convention. The first two dimensions
##### are the grid's horizontal ones, so a sharded architecture splits the workspace like the grid.
##### The fluxes are not stored here: the column kernel accumulates them directly into the flux fields
##### of the radiation model.
#####
##### The workspace holds what is expensive to recompute for every g point: the per-layer gas
##### optics stencil, gas amounts and water paths and the interface temperatures, which a layer
##### pass fills with one work item per layer, and the scratch the column solvers sweep through.
#####

"""
$(TYPEDEF)

Per-layer state and solver scratch of the ecCKD radiation of one batch of `Nx × rows`
columns of `N` layers.

Fields:
- `stencil`: The gas optics stencil of every layer, a [`LayerStencils`](@ref), or `nothing` for a
  gas optics model without interpolation tables
- `dry_air`, `water_vapor`, `ozone`: Layer gas amounts [mol m⁻²], `(Nx, rows, N)`
- `liquid_water_path`, `ice_water_path`: Layer cloud water paths [kg m⁻²], `(Nx, rows, N)`, or `nothing`
  for a clear sky
- `interface_temperatures`: Interface temperatures [K], `(Nx, rows, N + 1)`
- `reflectance`, `transmittance`, `direct_reflectance`, `direct_diffuse_transmittance`,
  `direct_flux`: Shortwave adding-method layer scratch, `(Nx, rows, N)`. The longwave solution
  reuses `transmittance`, `reflectance` and `direct_reflectance` for its layer transmittance, upward source and
  the downward flux that enters the layer.
- `stack_albedo`, `source`: Shortwave adding-method interface scratch, `(Nx, rows, N + 1)`
- `extension_pressure`: Hydrostatic pressure on the extension faces, bottom-up from the grid
  top, `(Nx, rows, Nₑ + 1)`, or `nothing` without an overlying atmosphere
- `cos_zenith`: Cosine of the solar zenith angle of every column of the grid, `(Nx, Ny)`
- `extension`: The materialized [`OverlyingAtmosphereColumn`](@ref) above the grid top, or `nothing`
- `rows`: The number of grid rows in a batch
- `g_point_fluxes`: Upward and downward fluxes of every g point of a group on the grid's faces, `(Nx, rows, G, Nz + 1)`
  each, or `nothing` if every column streams its g points one after another
- `g_point_batch`: The number `G` of g points solved together, or `nothing`. The solver scratch then has a dimension of `G` g points before its layers

Layer and interface arrays carry separate types: Reactant's kernel arrays encode their
dimensions in the type, and interfaces have one more vertical entry.
"""
struct ColumnWorkspace{FT, AF, FF, AS, FS, S, W, P, V, X, G, B}
    stencil :: S
    dry_air :: AF
    water_vapor :: AF
    ozone :: AF
    liquid_water_path :: W
    ice_water_path :: W
    interface_temperatures :: FF
    reflectance :: AS
    transmittance :: AS
    direct_reflectance :: AS
    direct_diffuse_transmittance :: AS
    direct_flux :: AS
    stack_albedo :: FS
    source :: FS
    extension_pressure :: P
    cos_zenith :: V
    extension :: X
    rows :: Int
    g_point_fluxes :: G
    g_point_batch :: B
end

"""
$(TYPEDEF)

The gas optics stencil of every layer of a batch: the lower index and weight of the pressure,
temperature and water vapor brackets, `(Nx, rows, N)` each. The upper index of every bracket is the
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

# The float type is that of the layer arrays; every other parameter follows from the fields.
function ColumnWorkspace{FT}(args...) where FT
    fields = NamedTuple{fieldnames(ColumnWorkspace)}(args)
    AF = typeof(fields.dry_air)
    FF = typeof(fields.interface_temperatures)
    AS = typeof(fields.reflectance)
    FS = typeof(fields.stack_albedo)
    S = typeof(fields.stencil)
    W = typeof(fields.liquid_water_path)
    P = typeof(fields.extension_pressure)
    V = typeof(fields.cos_zenith)
    X = typeof(fields.extension)
    G = typeof(fields.g_point_fluxes)
    B = typeof(fields.g_point_batch)
    return ColumnWorkspace{FT, AF, FF, AS, FS, S, W, P, V, X, G, B}(args...)
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Allocate a zeroed [`ColumnWorkspace`](@ref) of float type `FT` on architecture `arch` for batches
of `rows` rows of `Nx` columns of `N` layers, and the cosine of the solar zenith angle of all `Nx × Ny`
columns of the grid. `gas_model` decides whether there are stencils to store, `cloud` whether
there are water paths, and `extension` (a materialized [`OverlyingAtmosphereColumn`](@ref) or `nothing`)
whether there are extension pressures. `g_point_batch` is the number of g points solved together, or `nothing`.
"""
function ColumnWorkspace(arch, FT, Nx, rows, Ny, N, gas_model, cloud, extension, g_point_batch = nothing;
                         cos_zenith = zeros(arch, FT, Nx, Ny))
    Nb = (Nx, rows)
    Nz = N - number_of_extension_layers(extension)
    Ns = scratch_size(Nb, group_size(g_point_batch))
    scratch_layers() = zeros(arch, FT, Ns..., N)
    scratch_interfaces() = zeros(arch, FT, Ns..., N + 1)
    layers() = zeros(arch, FT, Nb..., N)
    interfaces() = zeros(arch, FT, Nb..., N + 1)
    stencil = layer_stencils(arch, FT, Nb, N, gas_model)
    liquid_water_path = water_path_array(arch, FT, Nb, N, cloud)
    ice_water_path = water_path_array(arch, FT, Nb, N, cloud)
    extension_pressure = extension_pressure_array(arch, FT, Nb, extension)
    return ColumnWorkspace{FT}(stencil, layers(), layers(), layers(),
                               liquid_water_path, ice_water_path, interfaces(),
                               scratch_layers(), scratch_layers(), scratch_layers(), scratch_layers(), scratch_layers(),
                               scratch_interfaces(), scratch_interfaces(),
                               extension_pressure, cos_zenith, extension, rows,
                               g_point_flux_arrays(arch, FT, Nb, Nz, group_size(g_point_batch)), g_point_batch)
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

A [`ColumnWorkspace`](@ref) that shares the per-layer arrays and the solver scratch of `shared`, the workspace of
another radiation model, and holds its own `cos_zenith` and `extension`. Nothing else in a workspace outlives a
solve, so radiation models that are solved one after another, such as those of the regions of a grid, need the
storage of one batch of columns only once. The other arguments are those of the allocating method, and must
describe the storage that `shared` holds.
"""
function ColumnWorkspace(shared::ColumnWorkspace, arch, FT, Nx, rows, Ny, N, gas_model, cloud, extension, g_point_batch = nothing)
    same = eltype(shared) == FT &&
           size(shared.dry_air) == (Nx, rows, N) &&
           shared.g_point_batch == g_point_batch &&
           isnothing(shared.stencil) == isnothing(layer_stencil_storage(gas_model)) &&
           isnothing(shared.liquid_water_path) == isnothing(cloud) &&
           number_of_extension_layers(shared.extension) == number_of_extension_layers(extension)
    same || throw(ArgumentError("A shared workspace must come from a radiation model with the same float type, " *
                                "horizontal size, column batches, levels, optics, overlying atmosphere and g-point groups."))
    return ColumnWorkspace{FT}(shared.stencil, shared.dry_air, shared.water_vapor, shared.ozone,
                               shared.liquid_water_path, shared.ice_water_path, shared.interface_temperatures,
                               shared.reflectance, shared.transmittance, shared.direct_reflectance,
                               shared.direct_diffuse_transmittance, shared.direct_flux,
                               shared.stack_albedo, shared.source,
                               shared.extension_pressure, zeros(arch, FT, Nx, Ny), extension, rows,
                               shared.g_point_fluxes, g_point_batch)
end

"""
$(TYPEDEF)

What outlives a solve of a [`ColumnWorkspace`](@ref) that is made anew for every solve: the cosine of the solar zenith
angle, the extension, and the `rows` and `layers` of a batch.
"""
struct TemporaryColumnWorkspace{V, X, B}
    cos_zenith :: V
    extension :: X
    rows :: Int
    layers :: Int
    g_point_batch :: B
end

ColumnWorkspace(::TemporaryWorkspace, arch, FT, Nx, rows, Ny, N, gas_model, cloud, extension, g_point_batch = nothing) =
    TemporaryColumnWorkspace(zeros(arch, FT, Nx, Ny), extension, rows, N, g_point_batch)

# The architecture `arch`, on which `zeros` makes arrays for one solve
struct TemporaryArrays{A}
    architecture :: A
end

Base.zeros(arrays::TemporaryArrays, FT, dims...) = temporary_zeros(arrays.architecture, FT, dims...)

# The workspace of a solve
solve_workspace(workspace::ColumnWorkspace, rtm, grid) = workspace

solve_workspace(workspace::TemporaryColumnWorkspace, rtm, grid) =
    ColumnWorkspace(TemporaryArrays(architecture(grid)), eltype(grid), size(grid, 1), workspace.rows, size(grid, 2),
                    workspace.layers, rtm.longwave_solver.gas_model, rtm.longwave_solver.cloud, workspace.extension,
                    workspace.g_point_batch; workspace.cos_zenith)

# Whether a gas optics model stores stencils: `nothing` for a model without interpolation tables
layer_stencil_storage(::EcCKDTabulatedGasOpticsModel) = LayerStencils
layer_stencil_storage(::EcCKDGasOpticsModel) = nothing

"""
$(TYPEDEF)

Groups of `size` g points whose layer coefficients are stored for all layers before the column sweeps
(`layer_coefficients.jl`).
"""
struct StoredLayerCoefficients
    size :: Int
end

group_size(::Nothing) = nothing
group_size(G::Int) = G
group_size(stored::StoredLayerCoefficients) = stored.size

# The leading dimensions of the solver scratch: the columns of a batch, and the g points of a group if there are groups
scratch_size(Nb, ::Nothing) = Nb
scratch_size(Nb, G::Int) = (Nb..., G)

function layer_stencils(arch, FT, Nb, N, ::EcCKDTabulatedGasOpticsModel)
    indices() = zeros(arch, Int32, Nb..., N)
    weights() = zeros(arch, FT, Nb..., N)
    return LayerStencils(indices(), weights(), indices(), weights(), indices(), weights())
end

layer_stencils(arch, FT, Nb, N, ::EcCKDGasOpticsModel) = nothing

water_path_array(arch, FT, Nb, N, ::Nothing) = nothing
water_path_array(arch, FT, Nb, N, cloud) = zeros(arch, FT, Nb..., N)

g_point_flux_arrays(arch, FT, Nb, Nz, ::Nothing) = nothing
g_point_flux_arrays(arch, FT, Nb, Nz, G) = (up = zeros(arch, FT, Nb..., G, Nz + 1),
                                            down = zeros(arch, FT, Nb..., G, Nz + 1))

extension_pressure_array(arch, FT, Nb, ::Nothing) = nothing
extension_pressure_array(arch, FT, Nb, extension) =
    zeros(arch, FT, Nb..., number_of_extension_layers(extension) + 1)

Adapt.adapt_structure(to, workspace::ColumnWorkspace{FT}) where FT =
    ColumnWorkspace{FT}(adapt(to, workspace.stencil),
                        adapt(to, workspace.dry_air),
                        adapt(to, workspace.water_vapor),
                        adapt(to, workspace.ozone),
                        adapt(to, workspace.liquid_water_path),
                        adapt(to, workspace.ice_water_path),
                        adapt(to, workspace.interface_temperatures),
                        adapt(to, workspace.reflectance),
                        adapt(to, workspace.transmittance),
                        adapt(to, workspace.direct_reflectance),
                        adapt(to, workspace.direct_diffuse_transmittance),
                        adapt(to, workspace.direct_flux),
                        adapt(to, workspace.stack_albedo),
                        adapt(to, workspace.source),
                        adapt(to, workspace.extension_pressure),
                        adapt(to, workspace.cos_zenith),
                        adapt(to, workspace.extension),
                        workspace.rows,
                        adapt(to, workspace.g_point_fluxes),
                        workspace.g_point_batch)

Base.eltype(::ColumnWorkspace{FT}) where FT = FT
Base.eltype(::Type{<:ColumnWorkspace{FT}}) where FT = FT

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The number of layers of the extended columns, `N = Nz + Nₑ`.
"""
@inline number_of_layers(workspace::ColumnWorkspace) = size(workspace.dry_air, 3)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The number of columns of a batch, `Nx × rows`.
"""
@inline batch_columns(workspace::ColumnWorkspace) = size(workspace.dry_air, 1) * size(workspace.dry_air, 2)
@inline batch_columns(workspace::TemporaryColumnWorkspace) = size(workspace.cos_zenith, 1) * workspace.rows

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

# Column `i` of row `jᵇ` of the batch: an index into the horizontal dimensions of the workspace
@inline batch_column(i, jᵇ) = CartesianIndex(i, jᵇ)

# The scratch of batch column `c`: the shortwave adding method's, and the longwave solution's transmittance, upward
# source and entering downward flux in three of the same rows
@inline shortwave_scratch(c, workspace) = ShortwaveColumnScratch(view(workspace.reflectance, c, :),
                                                                 view(workspace.transmittance, c, :),
                                                                 view(workspace.direct_reflectance, c, :),
                                                                 view(workspace.direct_diffuse_transmittance, c, :),
                                                                 view(workspace.direct_flux, c, :),
                                                                 view(workspace.stack_albedo, c, :),
                                                                 view(workspace.source, c, :))

@inline longwave_scratch(c, workspace) = (view(workspace.transmittance, c, :),
                                          view(workspace.reflectance, c, :),
                                          view(workspace.direct_reflectance, c, :))
