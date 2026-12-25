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
using Oceananigans.Architectures: on_architecture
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
struct MaterializedPolarFilter{L, FT, C, S, W, B, M, P, F, I}
    latitude :: L
    minimum_zonal_spacing :: FT
    rows :: Int
    force_correction_factors :: C    # (sₘ² - 1) / Nx at cell centers and at y faces
    slow_tendency_factors :: S       # sₘ² / Nx at cell centers and at y faces
    cluster_widths :: W              # cells per cluster of the scalar averages
    buffer :: B
    momentum :: M                    # ρu and ρv of the packed rows before the column solves
    spectrum :: P
    forward_transform :: F
    backward_transform :: I
end

Base.summary(f::MaterializedPolarFilter) = string("PolarFilter(latitude=", f.latitude, ") on ", 2f.rows, " rows")
Base.show(io::IO, f::MaterializedPolarFilter) = print(io, summary(f))

# Host-side object: the kernels take its arrays
Adapt.adapt_structure(to, ::MaterializedPolarFilter) = nothing

materialize_polar_filter(grid, ::Nothing) = nothing

materialize_polar_filter(grid, ::PolarFilter) =
    throw(ArgumentError("PolarFilter requires a LatitudeLongitudeGrid that is periodic in longitude, got $(summary(grid))"))

const ZonallyPeriodicLatitudeLongitudeGrid = LatitudeLongitudeGrid{<:Any, Periodic, <:Any, <:Any}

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
    device(a) = on_architecture(arch, convert(Array{FT, 3}, reshape(a, length(modes), 2rows, 1)))
    force_correction_factors = (center = device([(transfer(m, φ)^2 - 1) / Nx for m in modes, φ in center_latitudes]),
                                face   = device([(transfer(m, φ)^2 - 1) / Nx for m in modes, φ in face_latitudes]))
    slow_tendency_factors = (center = device([transfer(m, φ)^2 / Nx for m in modes, φ in center_latitudes]),
                             face   = device([transfer(m, φ)^2 / Nx for m in modes, φ in face_latitudes]))

    cluster_widths = on_architecture(arch, zonal_cluster_widths(Nx, center_latitudes, φ₀))

    buffer = on_architecture(arch, zeros(FT, Nx, 2rows, Nz))
    momentum = (ρu = similar(buffer), ρv = similar(buffer))
    spectrum = on_architecture(arch, zeros(Complex{FT}, length(modes), 2rows, Nz))
    forward_transform = FFTW.plan_rfft(buffer, 1)
    backward_transform = FFTW.plan_brfft(spectrum, Nx, 1)

    minimum_zonal_spacing = convert(FT, grid.radius * cosd(φ₀) * 2π / Nx)

    return MaterializedPolarFilter(φ₀, minimum_zonal_spacing, rows, force_correction_factors, slow_tendency_factors, cluster_widths,
                                   buffer, momentum, spectrum, forward_transform, backward_transform)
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
@inline packed_row(n, rows, Ny, ::Center) = ifelse(n ≤ rows, n, n + Ny - 2rows)
@inline packed_row(n, rows, Ny, ::Face)   = ifelse(n ≤ rows, n + 1, n + Ny - 2rows)

packed_parameters(filter) = KernelParameters(size(filter.buffer), (0, 0, 0))

# The packed rows of a field at `y_location` seen on the whole grid, periodic in x and zero on every other row.
struct PolarRows{L, FT, A} <: AbstractArray{FT, 3}
    data :: A
    rows :: Int
    Ny :: Int
    y_location :: L
end

PolarRows(data, rows, Ny, ℓy) = PolarRows{typeof(ℓy), eltype(data), typeof(data)}(data, rows, Ny, ℓy)
Adapt.adapt_structure(to, p::PolarRows) = PolarRows(adapt(to, p.data), p.rows, p.Ny, p.y_location)
Base.size(p::PolarRows) = (size(p.data, 1), p.Ny, size(p.data, 3))

@inline first_packed_row(::Center) = 1
@inline first_packed_row(::Face) = 2

Base.@propagate_inbounds function Base.getindex(p::PolarRows{L, FT}, i, j, k) where {L, FT}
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
# vertical momentum that the column solve advances.
function correct_polar_pressure_force!(filter::MaterializedPolarFilter, substepper, model, Δτᵐ, Δτʷ)
    ρu′, ρv′, ρw′ = substepper.momentum_perturbation
    correct_polar_pressure_force!(ρu′, ρw′, XDirection(), Center(), filter, substepper, model, Δτᵐ, Δτʷ)
    correct_polar_pressure_force!(ρv′, ρw′, YDirection(), Face(), filter, substepper, model, Δτᵐ, Δτʷ)
    return nothing
end

function correct_polar_pressure_force!(ρuₕ′, ρw′, direction, ℓy, filter, substepper, model, Δτᵐ, Δτʷ)
    grid = model.grid
    arch = architecture(grid)
    parameters = packed_parameters(filter)

    launch!(arch, grid, parameters, _pack_pressure_force!, filter.buffer, filter.rows, direction, ℓy, grid,
            model.dynamics, substepper.density_potential_temperature_perturbation,
            substepper.linearization_pressure_coefficient)

    apply_zonal_factors!(filter, ℓy isa Face ? filter.force_correction_factors.face : filter.force_correction_factors.center)

    launch!(arch, grid, parameters, _add_polar_force!, ρuₕ′, filter.rows, grid.Ny, ℓy, Δτᵐ, filter.buffer)
    δF = PolarRows(filter.buffer, filter.rows, grid.Ny, ℓy)
    project_polar_force_onto_slopes!(ρw′, grid, model.dynamics, direction, filter, δF, Δτʷ)

    return nothing
end

# Terrain-following dynamics extend this
project_polar_force_onto_slopes!(ρw′, grid, dynamics, direction, filter, δF, Δτʷ) = nothing

@inline horizontal_pressure_force(i, j, k, grid, ::XDirection, dynamics, ρθ′, Cᴸ) =
    - AtmosphereModels.dynamics_mass_fractionᶠᶜᶜ(i, j, k, grid, dynamics) *
        (AtmosphereModels.x_pressure_gradient(i, j, k, grid, dynamics) + ∇ˣp′(i, j, k, grid, dynamics, ρθ′, Cᴸ))

@inline horizontal_pressure_force(i, j, k, grid, ::YDirection, dynamics, ρθ′, Cᴸ) =
    - AtmosphereModels.dynamics_mass_fractionᶜᶠᶜ(i, j, k, grid, dynamics) *
        (AtmosphereModels.y_pressure_gradient(i, j, k, grid, dynamics) + ∇ʸp′(i, j, k, grid, dynamics, ρθ′, Cᴸ))


@kernel function _pack_pressure_force!(buffer, rows, direction, ℓy, grid, dynamics, ρθ′, Cᴸ)
    i, n, k = @index(Global, NTuple)
    j = packed_row(n, rows, grid.Ny, ℓy)
    @inbounds buffer[i, n, k] = horizontal_pressure_force(i, j, k, grid, direction, dynamics, ρθ′, Cᴸ)
end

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
    parameters = packed_parameters(filter)
    factors = y_location isa Face ? filter.slow_tendency_factors.face : filter.slow_tendency_factors.center
    launch!(arch, grid, parameters, _pack_polar_rows!, filter.buffer, filter.rows, Ny, y_location, G)
    apply_zonal_factors!(filter, factors)
    launch!(arch, grid, parameters, _unpack_polar_rows!, G, filter.rows, Ny, y_location, filter.buffer)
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

# Keep ρu and ρv as the acoustic loop leaves them
function store_polar_momentum!(filter::MaterializedPolarFilter, model)
    grid = model.grid
    arch = architecture(grid)
    Ny = size(grid, 2)
    parameters = packed_parameters(filter)
    launch!(arch, grid, parameters, _pack_polar_rows!, filter.momentum.ρu, filter.rows, Ny, Center(), model.momentum.ρu)
    launch!(arch, grid, parameters, _pack_polar_rows!, filter.momentum.ρv, filter.rows, Ny, Face(), model.momentum.ρv)
    return nothing
end

# The columns are solved one by one, so neighbors 60 m apart get different stresses: filter what the solves changed
function filter_polar_momentum_increments!(filter::MaterializedPolarFilter, model)
    filter_polar_momentum_increment!(model.momentum.ρu, filter.momentum.ρu, filter.force_correction_factors.center, Center(), filter, model.grid)
    filter_polar_momentum_increment!(model.momentum.ρv, filter.momentum.ρv, filter.force_correction_factors.face, Face(), filter, model.grid)
    return nothing
end

function filter_polar_momentum_increment!(ρuₕ, ρuₕ⁻, factors, ℓy, filter, grid)
    arch = architecture(grid)
    parameters = packed_parameters(filter)
    launch!(arch, grid, parameters, _pack_polar_increment!, filter.buffer, filter.rows, size(grid, 2), ℓy, ρuₕ, ρuₕ⁻)
    apply_zonal_factors!(filter, factors)
    launch!(arch, grid, parameters, _add_polar_force!, ρuₕ, filter.rows, size(grid, 2), ℓy, one(grid), filter.buffer)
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
    parameters = packed_parameters(filter)

    for name in keys(fields)
        name in unfiltered && continue
        launch!(arch, grid, parameters, _pack_specific_value!, filter.buffer, filter.rows, grid.Ny, fields[name], ρ)
        launch!(arch, grid, parameters, _average_zonal_clusters!, fields[name], grid,
                filter.cluster_widths, filter.rows, ρ, filter.buffer, name === θ_name)
    end

    return nothing
end

@kernel function _pack_specific_value!(buffer, rows, Ny, ρc, ρ)
    i, n, k = @index(Global, NTuple)
    j = packed_row(n, rows, Ny, Center())
    @inbounds buffer[i, n, k] = ρc[i, j, k] / ρ[i, j, k]
end

# The mass-weighted means of c, of height and of the cell number over the w cells that start at i
@inline function cluster_means(i, j, k, n, grid, w, ρ, c)
    content = zero(grid)
    height = zero(grid)
    center = zero(grid)
    mass = zero(grid)
    z₁ = znode(i, j, k, grid, Center(), Center(), Center())
    @inbounds for l in 0:w-1
        m = Vᶜᶜᶜ(i + l, j, k, grid) * ρ[i+l, j, k]
        content += m * c[i+l, n, k]
        height += m * (znode(i + l, j, k, grid, Center(), Center(), Center()) - z₁)
        center += m * l
        mass += m
    end
    return content / mass, z₁ + height / mass, center / mass
end

@inline limited_slope(δ⁻, δ⁺) = ifelse(δ⁻ * δ⁺ > 0, sign(δ⁺) * min(2abs(δ⁻), 2abs(δ⁺), abs(δ⁻ + δ⁺) / 2), zero(δ⁺))

# The first cell of a cluster does the work for all of it. Within a cluster c is linear in longitude, with the monotonized
# central slope of the means of the clusters on either side, so that the advection scheme does not see a staircase.
#
# Over terrain the cells of a cluster lie at different heights z. For a `stratified` c what is averaged is
# c - S (z - z̄), with S the mean vertical gradient of the cluster and z̄ its mean height, and the clusters on either side are
# compared at z̄, so that the average leaves a stratified atmosphere at rest. S spans at least the heights of the
# cluster: the gradient of thin layers next to the ground does not extend that far.
@kernel function _average_zonal_clusters!(ρc, grid, widths, rows, ρ, c, stratified)
    i, n, k = @index(Global, NTuple)
    j = packed_row(n, rows, grid.Ny, Center())
    w = @inbounds widths[n]
    if w > 1 && (i - 1) % w == 0
        c̄, z̄, l̄ = cluster_means(i, j, k, n, grid, w, ρ, c)
        c⁻, z⁻, _ = cluster_means(mod1(i - w, grid.Nx), j, k, n, grid, w, ρ, c)
        c⁺, z⁺, _ = cluster_means(mod1(i + w, grid.Nx), j, k, n, grid, w, ρ, c)
        S = stratified ? vertical_cluster_gradient(i, j, k, n, grid, w, c) : zero(grid)
        ∂l_c = limited_slope(c̄ - c⁻ - S * (z̄ - z⁻), c⁺ - c̄ - S * (z⁺ - z̄)) / w

        @inbounds for l in 0:w-1
            z = znode(i + l, j, k, grid, Center(), Center(), Center())
            ρc[i+l, j, k] = ρ[i+l, j, k] * (c̄ + ∂l_c * (l - l̄) + S * (z - z̄))
        end
    end
end

@inline function vertical_cluster_gradient(i, j, k, n, grid, w, c)
    lowest = znode(i, j, k, grid, Center(), Center(), Center())
    highest = lowest
    for i′ in i:i+w-1
        z = znode(i′, j, k, grid, Center(), Center(), Center())
        lowest = min(lowest, z)
        highest = max(highest, z)
    end

    k⁻ = max(k - 1, 1)
    k⁺ = min(k + 1, grid.Nz)
    while w * (highest - lowest) > summed_thickness(i, j, k⁻, k⁺, w, grid) && (k⁻ > 1 || k⁺ < grid.Nz)
        k⁻ = max(k⁻ - 1, 1)
        k⁺ = min(k⁺ + 1, grid.Nz)
    end

    δc = zero(grid)
    @inbounds for i′ in i:i+w-1
        δc += c[i′, n, k⁺] - c[i′, n, k⁻]
    end
    return δc / summed_thickness(i, j, k⁻, k⁺, w, grid)
end

# The height between levels k⁻ and k⁺, summed over the w cells of a cluster
@inline function summed_thickness(i, j, k⁻, k⁺, w, grid)
    δz = zero(grid)
    for i′ in i:i+w-1
        δz += znode(i′, j, k⁺, grid, Center(), Center(), Center()) - znode(i′, j, k⁻, grid, Center(), Center(), Center())
    end
    return δz
end
