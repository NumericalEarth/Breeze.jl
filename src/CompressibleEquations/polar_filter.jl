#####
##### Zonal filter for the converging meridians of a global LatitudeLongitudeGrid
#####
##### Poleward of `latitude` = φ₀ the zonal spacing a cos(φ) Δλ is smaller than at φ₀, and would limit both the
##### acoustic substep and the outer time step. The filter multiplies zonal Fourier mode m by
#####
#####   sₘ(φ) = min(1, [cos(φ) / cos(φ₀)] / sin(π m / Nx)),
#####
##### the factor that brings the finite-difference wavenumber 2 sin(π m / Nx) / (a cos(φ) Δλ) down to the
##### largest one at φ₀, 2 / (a cos(φ₀) Δλ). The zonal mean (m = 0) and every mode the grid at φ₀ resolves
##### equally well are untouched. It acts in two places, and a third step treats the scalars:
#####
#####   1. In every acoustic substep the horizontal pressure force F = -qᵈ ∇ₕ p is replaced by 𝒮 F, 𝒮 = s²:
#####
#####          (ρ𝐮)′ += Δτ (Gˢ + 𝒮 F).
#####
#####      ∇ₕ·𝒮∇ₕ is symmetric and negative, and its zonal part is bounded by its value at φ₀. The continuity
#####      equation is untouched. It is applied as the correction Δτ (𝒮 - 1) F on the filtered rows alone.
#####
#####   2. Once per stage the slow tendencies of the momentum are multiplied by 𝒮, as the pressure force is, so that a
#####      balance between them survives. The thermodynamic density is not filtered (see `filter_slow_tendencies!`).
#####
#####      So is what the column solves of a stage change in the momentum (see `filter_polar_momentum_increments!`).
#####
#####   3. After every stage, clusters of cells next to the poles keep only the mean and the zonal slope of each mixing
#####      ratio and of potential temperature (see `average_polar_scalars!`).
#####

using FFTW: FFTW
using Oceananigans.Architectures: CPU, ReactantState, on_architecture
using Oceananigans.DistributedComputations: Distributed
using Oceananigans.Utils: KernelParameters
using Oceananigans.Solvers.LinearAlgebra: mul!

"""
$(TYPEDEF)

Zonal Fourier filter for a global `LatitudeLongitudeGrid`, applied poleward of `latitude` (degrees), that
lets the time step be set by the zonal grid spacing at `latitude` rather than at the poles.
Pass it to [`SplitExplicitTimeDiscretization`](@ref) as `polar_filter`.
"""
struct PolarFilter{FT}
    latitude :: FT
end

PolarFilter(; latitude = 60) = PolarFilter(latitude)

# A `PolarFilter` on a grid. The `rows` rows of cells next to each pole are packed, south then north, into
# `buffer`, of size (Nx, 2rows, Nz). `y` faces take the faces on the equatorward side of the same cells.
# On a grid split between devices the work arrays have the rows of the fields instead, see `StoredRows`.
struct MaterializedPolarFilter{L, FT, R, C, S, W, G, B, K, P, F, I}
    latitude :: L
    minimum_zonal_spacing :: FT
    rows :: R
    force_correction_factors :: C    # (sₘ² - 1) / Nx at cell centers and at y faces
    slow_tendency_factors :: S       # sₘ² / Nx at cell centers and at y faces
    cluster_widths :: W              # cells per cluster of the scalar averages
    largest_cluster :: Int
    gradient_reach :: G              # levels on either side that the mean vertical gradient of a cluster spans
    largest_reach :: Int
    buffer :: B
    clusters :: K                    # means over the cluster that starts at each cell
    spectrum :: P
    forward_transform :: F
    backward_transform :: I
end

Base.summary(f::MaterializedPolarFilter) = string("PolarFilter(latitude=", f.latitude, ") on ", count_rows(f.rows), " rows")
Base.show(io::IO, f::MaterializedPolarFilter) = print(io, summary(f))

# Host-side object: the kernels take its arrays
Adapt.adapt_structure(to, ::MaterializedPolarFilter) = nothing

materialize_polar_filter(grid, ::Nothing) = nothing

materialize_polar_filter(grid, ::PolarFilter) =
    throw(ArgumentError("PolarFilter requires a LatitudeLongitudeGrid that is periodic in longitude, got $(summary(grid))"))

# The layout of work arrays with one row for each stored row of a field, its `halo` rows on either side included, of which
# `polar` next to each pole are filtered. Each row then lies on the device that holds the same row of the fields.
struct StoredRows
    polar :: Int
    halo :: Int
end

count_rows(rows::Int) = 2rows
count_rows(rows::StoredRows) = 2rows.polar

work_array_rows(arch, rows, grid) = rows

function work_array_rows(arch::Distributed{<:ReactantState}, rows, grid)
    arch.ranks[1] == 1 || throw(ArgumentError("PolarFilter requires each circle of latitude on one device, got the partition $(arch.ranks)"))
    return StoredRows(rows, grid.Hy)
end

# `a` holds the packed rows, and rows that are not filtered take the value `neutral`
arrange_rows(a, rows::Int, Ny, ℓy, neutral) = a

function arrange_rows(a, rows::StoredRows, Ny, ℓy, neutral)
    arranged = fill(convert(eltype(a), neutral), size(a, 1), Ny + 2rows.halo, size(a, 3))
    arranged[:, packed_row.(axes(a, 2), rows.polar, Ny, Ref(ℓy)) .+ rows.halo, :] = a
    return arranged
end

const ZonallyPeriodicLatitudeLongitudeGrid = LatitudeLongitudeGrid{<:Any, Periodic, <:Any, <:Any}

# Reactant translates the plans of host arrays when it traces a transform
planning_array(arch, a) = a
planning_array(::Union{ReactantState, Distributed{<:ReactantState}}, a) = Array(a)

function materialize_polar_filter(grid::ZonallyPeriodicLatitudeLongitudeGrid, filter::PolarFilter)
    arch = architecture(grid)
    FT = eltype(grid)
    Nx, Ny, Nz = size(grid)
    φᶜ = Array(φnodes(grid, Center()))
    φᶠ = Array(φnodes(grid, Face()))
    φ₀ = filter.latitude

    rows = count(>(φ₀), φᶜ)
    rows == count(<(-φ₀), φᶜ) || throw(ArgumentError("PolarFilter requires latitudes symmetric about the equator"))
    rows > 0 || throw(ArgumentError("PolarFilter: no cells lie poleward of $φ₀ degrees"))

    center_latitudes = vcat(φᶜ[1:rows], φᶜ[Ny-rows+1:Ny])
    face_latitudes = vcat(φᶠ[2:rows+1], φᶠ[Ny-rows+1:Ny])

    # Built in Float64 on the host, whatever the precision of the grid
    function transfer(m, φ)
        m == 0 && return 1.0
        return min(1.0, cosd(Float64(φ)) / cosd(Float64(φ₀)) / sinpi(m / Nx))
    end

    modes = 0:Nx÷2
    layout = work_array_rows(arch, rows, grid)

    # Allocated by `zeros`, which splits an array between devices as it does the fields
    function device(a, ℓy, neutral)
        host_array = arrange_rows(a, layout, Ny, ℓy, neutral)
        return copyto!(zeros(arch, eltype(host_array), size(host_array)...), host_array)
    end

    factors(f, latitudes) = convert(Array{FT, 3}, reshape([f(transfer(m, φ)) for m in modes, φ in latitudes], length(modes), 2rows, 1))
    correction(s) = (s^2 - 1) / Nx
    multiplier(s) = s^2 / Nx
    force_correction_factors = (center = device(factors(correction, center_latitudes), Center(), 0),
                                face   = device(factors(correction, face_latitudes), Face(), 0))
    slow_tendency_factors = (center = device(factors(multiplier, center_latitudes), Center(), 1 / Nx),
                             face   = device(factors(multiplier, face_latitudes), Face(), 1 / Nx))

    widths = reshape(zonal_cluster_widths(Nx, center_latitudes, φ₀), 1, 2rows, 1)
    gradient_reach = zeros(Int32, Nx, 2rows, Nz)
    host_grid = on_architecture(CPU(), grid)
    launch!(CPU(), host_grid, KernelParameters(size(gradient_reach), (0, 0, 0)), _compute_gradient_reach!,
            gradient_reach, host_grid, widths, rows)

    buffer = device(zeros(FT, Nx, 2rows, Nz), Center(), 0)
    clusters = (mean = zero(buffer), height = zero(buffer), center = zero(buffer), gradient = zero(buffer))
    spectrum = device(zeros(Complex{FT}, length(modes), 2rows, Nz), Center(), 0)
    forward_transform = FFTW.plan_rfft(planning_array(arch, buffer), 1)
    backward_transform = FFTW.plan_brfft(planning_array(arch, spectrum), Nx, 1)

    minimum_zonal_spacing = convert(FT, grid.radius * cosd(φ₀) * 2π / Nx)

    return MaterializedPolarFilter(φ₀, minimum_zonal_spacing, layout, force_correction_factors, slow_tendency_factors,
                                   device(widths, Center(), 1), maximum(widths), device(gradient_reach, Center(), 1),
                                   Int(maximum(gradient_reach)), buffer, clusters, spectrum, forward_transform, backward_transform)
end

# The horizontal spacing that limits the acoustic substep
minimum_horizontal_spacing(grid, ::Nothing) = minimum_horizontal_spacing(grid)
minimum_horizontal_spacing(grid, filter::MaterializedPolarFilter) =
    min(filter.minimum_zonal_spacing, convert(eltype(grid), minimum_yspacing(grid)))

# Multiply the zonal modes of `filter.buffer` by `factors`, which include the 1/Nx of the transform pair
function apply_zonal_factors!(filter::MaterializedPolarFilter, factors)
    mul!(filter.spectrum, filter.forward_transform, filter.buffer)
    filter.spectrum .*= factors
    mul!(filter.buffer, filter.backward_transform, filter.spectrum)
    return nothing
end

# Grid row of the packed row n: cells 1:rows and Ny-rows+1:Ny, or the y faces 2:rows+1 and Ny-rows+1:Ny
@inline packed_row(n, rows::Int, Ny, ::Center) = ifelse(n ≤ rows, n, n + Ny - 2rows)
@inline packed_row(n, rows::Int, Ny, ::Face)   = ifelse(n ≤ rows, n + 1, n + Ny - 2rows)

@inline packed_row(n, rows::StoredRows, Ny, ℓy) = n - rows.halo

# The packed rows next to one pole. Compiled launches go over each band apart: the grid row is then the loop index plus a
# constant, which compiles to slices, where the row of all packed rows compiles to gathers and scatters.
struct SouthRows
    rows :: Int
end

struct NorthRows
    rows :: Int
end

row_bands(arch, rows) = (rows,)
row_bands(::ReactantState, rows::Int) = (SouthRows(rows), NorthRows(rows))

@inline packed_row(n, band::SouthRows, Ny, ::Center) = n
@inline packed_row(n, band::SouthRows, Ny, ::Face) = n + 1
@inline packed_row(n, band::NorthRows, Ny, ℓy) = n + Ny - 2band.rows

# The rows of the work arrays that kernels go over
packed_rows(rows::Int, Ny) = 1:2rows
packed_rows(rows::StoredRows, Ny) = rows.halo+1:rows.halo+Ny
packed_rows(band::SouthRows, Ny) = 1:band.rows
packed_rows(band::NorthRows, Ny) = band.rows+1:2band.rows

packed_parameters(rows, grid) = KernelParameters(1:size(grid, 1), packed_rows(rows, size(grid, 2)), 1:size(grid, 3))

# The packed rows of a field at `y_location` seen on the whole grid, periodic in x and zero on every other row.
struct PolarRows{L, FT, R, A} <: AbstractArray{FT, 3}
    data :: A
    rows :: R
    Ny :: Int
    y_location :: L
end

PolarRows(data, rows, Ny, ℓy) = PolarRows{typeof(ℓy), eltype(data), typeof(rows), typeof(data)}(data, rows, Ny, ℓy)
Adapt.adapt_structure(to, p::PolarRows) = PolarRows(adapt(to, p.data), p.rows, p.Ny, p.y_location)
Base.size(p::PolarRows) = (size(p.data, 1), p.Ny, size(p.data, 3))

# The rows that `PolarRows` reads. Stored rows and bands repeat the first longitude after the last, and bands have rows of
# zeros around them, two beyond the last for the faces of the neighboring row: a wrapped or clamped index would compile to a gather.
readable_rows(a, rows::Int) = a
readable_rows(a, rows::StoredRows) = vcat(a, a[1:1, :, :])

function readable_rows(a, band::Union{SouthRows, NorthRows})
    none = zero(a[:, 1:1, :])
    padded = hcat(none, a[:, packed_rows(band, nothing), :], none, none)
    return vcat(padded, padded[1:1, :, :])
end

@inline first_packed_row(::Center) = 1
@inline first_packed_row(::Face) = 2

Base.@propagate_inbounds Base.getindex(p::PolarRows{<:Any, <:Any, StoredRows}, i, j, k) = p.data[i, j + p.rows.halo, k]
Base.@propagate_inbounds Base.getindex(p::PolarRows{<:Any, <:Any, SouthRows}, i, j, k) = p.data[i, j - first_packed_row(p.y_location) + 2, k]
Base.@propagate_inbounds Base.getindex(p::PolarRows{<:Any, <:Any, NorthRows}, i, j, k) = p.data[i, j - p.Ny + p.rows.rows + 1, k]

Base.@propagate_inbounds function Base.getindex(p::PolarRows{L, FT, Int}, i, j, k) where {L, FT}
    Nx = size(p.data, 1)
    i′ = ifelse(i > Nx, i - Nx, ifelse(i < 1, i + Nx, i))
    j₁ = first_packed_row(p.y_location)
    south = (j ≥ j₁) & (j < j₁ + p.rows)
    north = (j > p.Ny - p.rows) & (j ≤ p.Ny)
    n = ifelse(south, j - j₁ + 1, ifelse(north, j - p.Ny + 2p.rows, 1))
    return ifelse(south | north, p.data[i′, n, k], zero(FT))
end

#####
##### Pressure force of the acoustic substeps
#####

correct_polar_pressure_force!(::Nothing, substepper, model, Δτᵐ, Δτʷ) = nothing

# Replace the horizontal pressure force F by 𝒮 F on the filtered rows, after `explicit_horizontal_step!` has
# applied F over Δτᵐ with the same (ρθ)′. The force at constant height is filtered, not the pressure on the
# coordinate surfaces: over terrain the pressure of an atmosphere at rest varies along them, and a filter
# would turn that into a force. Over terrain the change of the force also acts, over Δτʷ, on the contravariant
# vertical momentum that the column solve advances. `Δτʷ` is `nothing` where no column solve follows.
function correct_polar_pressure_force!(filter::MaterializedPolarFilter, substepper, model, Δτᵐ, Δτʷ)
    ρu′, ρv′, ρw′ = substepper.momentum_perturbation
    correct_polar_pressure_force!(ρu′, ρw′, XDirection(), Center(), filter, substepper, model, Δτᵐ, Δτʷ)
    correct_polar_pressure_force!(ρv′, ρw′, YDirection(), Face(), filter, substepper, model, Δτᵐ, Δτʷ)
    return nothing
end

function correct_polar_pressure_force!(ρuₕ′, ρw′, direction, ℓy, filter, substepper, model, Δτᵐ, Δτʷ)
    grid = model.grid
    arch = architecture(grid)
    bands = row_bands(arch, filter.rows)

    for rows in bands
        launch!(arch, grid, packed_parameters(rows, grid), _pack_pressure_force!, filter.buffer, rows, direction, ℓy, grid,
                model.dynamics, substepper.stage_pressure_gradient, substepper.density_potential_temperature_perturbation,
                substepper.linearization_pressure_coefficient)
    end

    apply_zonal_factors!(filter, ℓy isa Face ? filter.force_correction_factors.face : filter.force_correction_factors.center)

    for rows in bands
        launch!(arch, grid, packed_parameters(rows, grid), _add_polar_force!, ρuₕ′, rows, grid.Ny, ℓy, Δτᵐ, filter.buffer)
        δF = PolarRows(readable_rows(filter.buffer, rows), rows, grid.Ny, ℓy)
        project_polar_force_onto_slopes!(ρw′, grid, model.dynamics, direction, rows, δF, Δτʷ)
    end

    return nothing
end

# Terrain-following dynamics extend this
project_polar_force_onto_slopes!(ρw′, grid, dynamics, direction, rows, δF, Δτʷ) = nothing

@inline horizontal_pressure_force(i, j, k, grid, ::XDirection, dynamics, ∇pᴸ, ρθ′, Cᴸ) =
    - AtmosphereModels.dynamics_mass_fractionᶠᶜᶜ(i, j, k, grid, dynamics) *
        (stage_x_pressure_gradient(i, j, k, grid, dynamics, ∇pᴸ) + ∇ˣp′(i, j, k, grid, dynamics, ρθ′, Cᴸ))

@inline horizontal_pressure_force(i, j, k, grid, ::YDirection, dynamics, ∇pᴸ, ρθ′, Cᴸ) =
    - AtmosphereModels.dynamics_mass_fractionᶜᶠᶜ(i, j, k, grid, dynamics) *
        (stage_y_pressure_gradient(i, j, k, grid, dynamics, ∇pᴸ) + ∇ʸp′(i, j, k, grid, dynamics, ρθ′, Cᴸ))


@kernel function _pack_pressure_force!(buffer, rows, direction, ℓy, grid, dynamics, ∇pᴸ, ρθ′, Cᴸ)
    i, n, k = @index(Global, NTuple)
    j = packed_row(n, rows, grid.Ny, ℓy)
    @inbounds buffer[i, n, k] = horizontal_pressure_force(i, j, k, grid, direction, dynamics, ∇pᴸ, ρθ′, Cᴸ)
end

BreezeUtils.clamps_levels(::typeof(_pack_pressure_force!)) = true

@kernel function _add_polar_force!(ρuₕ′, rows, Ny, ℓy, Δτ, δF)
    i, n, k = @index(Global, NTuple)
    j = packed_row(n, rows, Ny, ℓy)
    @inbounds ρuₕ′[i, j, k] += Δτ * δF[i, n, k]
end

#####
##### Slow tendencies
#####
"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Multiply the zonal modes of the tendency `G` poleward of the latitude of `filter` by sₘ². `y_location` is `Face()`
for the meridional momentum.
"""
filter_slow_tendency!(::Nothing, grid, G, y_location = Center()) = nothing

function filter_slow_tendency!(filter::MaterializedPolarFilter, grid, G, y_location = Center())
    arch = architecture(grid)
    Ny = size(grid, 2)
    bands = row_bands(arch, filter.rows)
    factors = y_location isa Face ? filter.slow_tendency_factors.face : filter.slow_tendency_factors.center
    for rows in bands
        launch!(arch, grid, packed_parameters(rows, grid), _pack_polar_rows!, filter.buffer, rows, Ny, y_location, G)
    end
    apply_zonal_factors!(filter, factors)
    for rows in bands
        launch!(arch, grid, packed_parameters(rows, grid), _unpack_polar_rows!, G, rows, Ny, y_location, filter.buffer)
    end
    return nothing
end

@kernel function _pack_polar_rows!(buffer, rows, Ny, y_location, G)
    i, n, k = @index(Global, NTuple)
    j = packed_row(n, rows, Ny, y_location)
    @inbounds buffer[i, n, k] = G[i, j, k]
end

@kernel function _unpack_polar_rows!(G, rows, Ny, y_location, buffer)
    i, n, k = @index(Global, NTuple)
    j = packed_row(n, rows, Ny, y_location)
    @inbounds G[i, j, k] = buffer[i, n, k]
end

filter_predicted_stress!(::Nothing, grid, D) = nothing

# The predicted stress forces the acoustic loop as the slow tendencies do, so it is filtered as they are
function filter_predicted_stress!(filter::MaterializedPolarFilter, grid, D)
    filter_slow_tendency!(filter, grid, D.ρu)
    filter_slow_tendency!(filter, grid, D.ρv, Face())
    return nothing
end

filter_slow_tendencies!(::Nothing, model) = nothing

# Filter the slow tendencies of the momentum, before a stage's forcing is assembled. The thermodynamic density is
# left alone: filtering its slow tendency along terrain-following surfaces drives a growing motion in an atmosphere
# at rest over steep terrain, and separates its sources from those of the water species, which are not filtered.
function filter_slow_tendencies!(filter::MaterializedPolarFilter, model)
    grid = model.grid
    Gⁿ = model.timestepper.Gⁿ
    filter_slow_tendency!(filter, grid, Gⁿ.ρu)
    filter_slow_tendency!(filter, grid, Gⁿ.ρv, Face())
    filter_slow_tendency!(filter, grid, Gⁿ.ρw)
    return nothing
end

#####
##### Column solves of the momentum
#####

store_polar_momentum!(::Nothing, model) = nothing
filter_polar_momentum_increments!(::Nothing, model) = nothing

# Keep ρu and ρv as the acoustic loop leaves them, in arrays that are free until `average_polar_scalars!`
function store_polar_momentum!(filter::MaterializedPolarFilter, model)
    grid = model.grid
    arch = architecture(grid)
    Ny = size(grid, 2)
    for rows in row_bands(arch, filter.rows)
        parameters = packed_parameters(rows, grid)
        launch!(arch, grid, parameters, _pack_polar_rows!, filter.clusters.mean, rows, Ny, Center(), model.momentum.ρu)
        launch!(arch, grid, parameters, _pack_polar_rows!, filter.clusters.height, rows, Ny, Face(), model.momentum.ρv)
    end
    return nothing
end

# The columns are solved one by one, so neighbors 60 m apart get different stresses: filter what the solves changed
function filter_polar_momentum_increments!(filter::MaterializedPolarFilter, model)
    filter_polar_momentum_increment!(model.momentum.ρu, filter.clusters.mean, filter.force_correction_factors.center, Center(), filter, model.grid)
    filter_polar_momentum_increment!(model.momentum.ρv, filter.clusters.height, filter.force_correction_factors.face, Face(), filter, model.grid)
    return nothing
end

function filter_polar_momentum_increment!(ρuₕ, ρuₕ⁻, factors, ℓy, filter, grid)
    arch = architecture(grid)
    bands = row_bands(arch, filter.rows)
    for rows in bands
        launch!(arch, grid, packed_parameters(rows, grid), _pack_polar_increment!, filter.buffer, rows, size(grid, 2), ℓy, ρuₕ, ρuₕ⁻)
    end
    apply_zonal_factors!(filter, factors)
    for rows in bands
        launch!(arch, grid, packed_parameters(rows, grid), _add_polar_force!, ρuₕ, rows, size(grid, 2), ℓy, one(grid), filter.buffer)
    end
    return nothing
end

@kernel function _pack_polar_increment!(buffer, rows, Ny, ℓy, ρuₕ, ρuₕ⁻)
    i, n, k = @index(Global, NTuple)
    j = packed_row(n, rows, Ny, ℓy)
    @inbounds buffer[i, n, k] = ρuₕ[i, j, k] - ρuₕ⁻[i, n, k]
end

#####
##### Scalars
#####

# The advection of a scalar by a wind u over the pole is stable only for u Δt below about one zonal spacing.
# After every stage the mixing ratio (or potential temperature) c = ρc / ρ of clusters of cells next to the poles becomes
#
#   cᵢ ← c̄ + s (i - ī),   c̄ = Σⱼ Vⱼ ρcⱼ / Σⱼ Vⱼ ρⱼ,
#
# with ī the center of mass and s a limited slope between clusters, which keeps the content of the cluster and a uniform c.
# This is averaged over the clusters that start at every cell, which has no fixed cluster edges.
# A cluster spans at least half the zonal spacing at the filter's latitude: the time step of the sound waves
# there, 2.4 a cos(φ₀) Δλ / c, leaves that a Courant number of one for a wind of about 70 m/s.
const cluster_spacing_fraction = 1/2

# The smallest divisor of Nx cells that span the distance, for each packed row
function zonal_cluster_widths(Nx, latitudes, φ₀)
    divisors = filter(w -> Nx % w == 0, 1:Nx)
    needed(φ) = min(Nx, cluster_spacing_fraction * cosd(φ₀) / cosd(φ))
    return [divisors[findfirst(≥(needed(Float64(φ))), divisors)] for φ in latitudes]
end

average_polar_scalars!(::Nothing, model) = nothing

function average_polar_scalars!(filter::MaterializedPolarFilter, model)
    grid = model.grid
    arch = architecture(grid)
    fields = Oceananigans.prognostic_fields(model)
    unfiltered = (AtmosphereModels.prognostic_dynamics_field_names(model.dynamics)..., :ρu, :ρv, :ρw)
    θ_name = thermodynamic_density_name(model.formulation)
    ρ = model.dynamics.dry_density
    parameters = packed_parameters(filter.rows, grid)

    for name in keys(fields)
        name in unfiltered && continue
        launch!(arch, grid, parameters, _pack_specific_value!, filter.buffer, filter.rows, grid.Ny, fields[name], ρ)
        launch!(arch, grid, parameters, _compute_cluster_means!, filter.clusters, grid,
                filter.cluster_widths, filter.gradient_reach, filter.rows, ρ, filter.buffer, name === θ_name)
        launch!(arch, grid, parameters, _average_zonal_clusters!, fields[name], grid,
                filter.cluster_widths, filter.rows, ρ, filter.clusters)
    end

    return nothing
end

@kernel function _pack_specific_value!(buffer, rows, Ny, ρc, ρ)
    i, n, k = @index(Global, NTuple)
    j = packed_row(n, rows, Ny, Center())
    @inbounds buffer[i, n, k] = ρc[i, j, k] / ρ[i, j, k]
end

@inline center_height(i, j, k, grid) = znode(i, j, k, grid, Center(), Center(), Center())

# The mass-weighted means of c, of height and of the cell number over the w cells that start at i, and for a
# `stratified` c its mean vertical gradient
@kernel function _compute_cluster_means!(clusters, grid, widths, reach, rows, ρ, c, stratified)
    i, n, k = @index(Global, NTuple)
    j = packed_row(n, rows, grid.Ny, Center())
    w = @inbounds widths[1, n, 1]
    if w > 1
        content = zero(grid)
        height = zero(grid)
        center = zero(grid)
        mass = zero(grid)
        z₁ = center_height(i, j, k, grid)
        @inbounds for l in 0:w-1
            i′ = mod1(i + l, grid.Nx)
            m = Vᶜᶜᶜ(i′, j, k, grid) * ρ[i′, j, k]
            content += m * c[i′, n, k]
            height += m * (center_height(i′, j, k, grid) - z₁)
            center += m * l
            mass += m
        end
        @inbounds begin
            clusters.mean[i, n, k] = content / mass
            clusters.height[i, n, k] = z₁ + height / mass
            clusters.center[i, n, k] = center / mass
            clusters.gradient[i, n, k] = stratified ? vertical_cluster_gradient(i, j, k, n, grid, w, reach[i, n, k], c) : zero(grid)
        end
    end
end

@inline limited_slope(δ⁻, δ⁺) = ifelse(δ⁻ * δ⁺ > 0, sign(δ⁺) * min(2abs(δ⁻), 2abs(δ⁺), abs(δ⁻ + δ⁺) / 2), zero(δ⁺))

# Within a cluster c is linear in longitude, with the monotonized central slope of the means of the clusters on
# either side. A cell takes the mean of this over the w clusters that contain it: one fixed set of clusters
# would leave a jump of c, and so of the pressure, at the same meridians after every stage.
#
# Over terrain the cells of a cluster lie at different heights z. For a `stratified` c what is averaged is
# c - S (z - z̄), with S the mean vertical gradient of the cluster and z̄ its mean height, and the clusters on either side are
# compared at z̄, so that the average leaves a stratified atmosphere at rest. S spans at least the heights of the
# cluster: the gradient of thin layers next to the ground does not extend that far.
@kernel function _average_zonal_clusters!(ρc, grid, widths, rows, ρ, clusters)
    i, n, k = @index(Global, NTuple)
    j = packed_row(n, rows, grid.Ny, Center())
    w = @inbounds widths[1, n, 1]
    if w > 1
        z = center_height(i, j, k, grid)
        c = zero(grid)
        @inbounds for l in 0:w-1
            i⁰ = mod1(i - l, grid.Nx)
            i⁻ = mod1(i - l - w, grid.Nx)
            i⁺ = mod1(i - l + w, grid.Nx)
            c̄ = clusters.mean[i⁰, n, k]
            z̄ = clusters.height[i⁰, n, k]
            S = clusters.gradient[i⁰, n, k]
            δ⁻ = c̄ - clusters.mean[i⁻, n, k] - S * (z̄ - clusters.height[i⁻, n, k])
            δ⁺ = clusters.mean[i⁺, n, k] - c̄ - S * (clusters.height[i⁺, n, k] - z̄)
            c += c̄ + limited_slope(δ⁻, δ⁺) / w * (l - clusters.center[i⁰, n, k]) + S * (z - z̄)
        end
        @inbounds ρc[i, j, k] = ρ[i, j, k] * c / w
    end
end

# The number of levels above and below k that span the heights of the cluster
@inline function cluster_gradient_reach(i, j, k, grid, w)
    lowest = center_height(i, j, k, grid)
    highest = lowest
    for l in 0:w-1
        z = center_height(mod1(i + l, grid.Nx), j, k, grid)
        lowest = min(lowest, z)
        highest = max(highest, z)
    end

    reach = 1
    while w * (highest - lowest) > summed_thickness(i, j, max(k - reach, 1), min(k + reach, grid.Nz), w, grid) && (k - reach > 1 || k + reach < grid.Nz)
        reach += 1
    end
    return reach
end

@kernel function _compute_gradient_reach!(reach, grid, widths, rows)
    i, n, k = @index(Global, NTuple)
    j = packed_row(n, rows, grid.Ny, Center())
    @inbounds reach[i, n, k] = cluster_gradient_reach(i, j, k, grid, widths[1, n, 1])
end

@inline function vertical_cluster_gradient(i, j, k, n, grid, w, reach, c)
    k⁻ = max(k - reach, 1)
    k⁺ = min(k + reach, grid.Nz)

    δc = zero(grid)
    @inbounds for l in 0:w-1
        i′ = mod1(i + l, grid.Nx)
        δc += c[i′, n, k⁺] - c[i′, n, k⁻]
    end
    return δc / summed_thickness(i, j, k⁻, k⁺, w, grid)
end

# The height between levels k⁻ and k⁺, summed over the w cells of a cluster
@inline function summed_thickness(i, j, k⁻, k⁺, w, grid)
    δz = zero(grid)
    for l in 0:w-1
        i′ = mod1(i + l, grid.Nx)
        δz += center_height(i′, j, k⁺, grid) - center_height(i′, j, k⁻, grid)
    end
    return δz
end
