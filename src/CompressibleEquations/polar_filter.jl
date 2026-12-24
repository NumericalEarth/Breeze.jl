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
##### equally well are untouched. It acts in two places:
#####
#####   1. In every acoustic substep the horizontal pressure force is that of 𝒮 p, 𝒮 = s², instead of p:
#####
#####          (ρ𝐮)′ += Δτ (Gˢ - qᵈ ∇ₕ 𝒮 [pᴸ - pᵣ + Cᴸ (ρθ)′]).
#####
#####      The force stays a gradient, the continuity equation is untouched, and the zonal part of
#####      ∇ₕ·∇ₕ 𝒮 is bounded by its value at φ₀. It is applied as the correction -Δτ qᵈ ∇ₕ (𝒮 - 1) p
#####      on the filtered rows alone.
#####
#####   2. Once per stage the slow tendencies are multiplied by 𝒮. For the thermodynamic density this leaves out
#####      the part that the acoustic loop carries.
#####

using Oceananigans.Solvers: FFTW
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
struct MaterializedPolarFilter{L, FT, C, S, B, P, F, I}
    latitude :: L
    minimum_zonal_spacing :: FT
    rows :: Int
    pressure_correction_factors :: C # (sₘ² - 1) / Nx at cell centers
    slow_tendency_factors :: S       # sₘ² / Nx at cell centers and at y faces
    buffer :: B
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
    pressure_correction_factors = device([(transfer(m, φ)^2 - 1) / Nx for m in modes, φ in center_latitudes])
    slow_tendency_factors = (center = device([transfer(m, φ)^2 / Nx for m in modes, φ in center_latitudes]),
                             face   = device([transfer(m, φ)^2 / Nx for m in modes, φ in face_latitudes]))

    buffer = on_architecture(arch, zeros(FT, Nx, 2rows, Nz))
    spectrum = on_architecture(arch, zeros(Complex{FT}, length(modes), 2rows, Nz))
    forward_transform = FFTW.plan_rfft(buffer, 1)
    backward_transform = FFTW.plan_brfft(spectrum, Nx, 1)

    minimum_zonal_spacing = convert(FT, grid.radius * cosd(φ₀) * 2π / Nx)

    return MaterializedPolarFilter(φ₀, minimum_zonal_spacing, rows, pressure_correction_factors, slow_tendency_factors,
                                   buffer, spectrum, forward_transform, backward_transform)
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

# The packed rows seen as a field on the whole grid that vanishes on the rows between them
struct PolarRows{FT, A} <: AbstractArray{FT, 3}
    data :: A
    rows :: Int
    Ny :: Int
end

PolarRows(data, rows, Ny) = PolarRows{eltype(data), typeof(data)}(data, rows, Ny)
Adapt.adapt_structure(to, p::PolarRows) = PolarRows(adapt(to, p.data), p.rows, p.Ny)
Base.size(p::PolarRows) = (size(p.data, 1), p.Ny, size(p.data, 3))

Base.@propagate_inbounds function Base.getindex(p::PolarRows{FT}, i, j, k) where FT
    south = j ≤ p.rows
    north = j > p.Ny - p.rows
    n = ifelse(south, max(j, 1), min(max(j - p.Ny + 2p.rows, 1), 2p.rows))
    return ifelse(south | north, p.data[i, n, k], zero(FT))
end

struct UnitCoefficient{FT} <: AbstractArray{FT, 3} end
Base.size(::UnitCoefficient) = (1, 1, 1)
Base.@propagate_inbounds Base.getindex(::UnitCoefficient{FT}, i, j, k) where FT = one(FT)

#####
##### Pressure force of the acoustic substeps
#####

correct_polar_pressure_force!(::Nothing, substepper, model, Δτ) = nothing

# Replace the horizontal force of p by that of 𝒮 p on the filtered rows, after `explicit_horizontal_step!` has
# applied that of p over Δτ with the same (ρθ)′.
function correct_polar_pressure_force!(filter::MaterializedPolarFilter, substepper, model, Δτ)
    grid = model.grid
    arch = architecture(grid)
    Ny = size(grid, 2)
    parameters = packed_parameters(filter)

    launch!(arch, grid, parameters, _pack_pressure_deviation!, filter.buffer, filter.rows, Ny,
            model.dynamics.pressure, reference_pressure_field(model.dynamics.reference_state),
            substepper.density_potential_temperature_perturbation,
            substepper.linearization_pressure_coefficient)

    apply_zonal_factors!(filter, filter.pressure_correction_factors)

    correction = PolarRows(filter.buffer, filter.rows, Ny)
    launch!(arch, grid, parameters, _correct_polar_momentum!,
            substepper.momentum_perturbation.u, substepper.momentum_perturbation.v,
            grid, model.dynamics, filter.rows, Δτ, correction)

    return nothing
end

@inline reference_value(::Nothing, i, j, k) = false
Base.@propagate_inbounds reference_value(pᵣ, i, j, k) = pᵣ[i, j, k]

@kernel function _pack_pressure_deviation!(buffer, rows, Ny, pᴸ, pᵣ, ρθ′, Cᴸ)
    i, n, k = @index(Global, NTuple)
    j = packed_row(n, rows, Ny, Center())
    @inbounds buffer[i, n, k] = pᴸ[i, j, k] - reference_value(pᵣ, i, j, k) + Cᴸ[i, j, k] * ρθ′[i, j, k]
end

@kernel function _correct_polar_momentum!(ρu′, ρv′, grid, dynamics, rows, Δτ, δp)
    i, n, k = @index(Global, NTuple)
    unit = UnitCoefficient{eltype(grid)}()
    jᶜ = packed_row(n, rows, grid.Ny, Center())
    jᶠ = packed_row(n, rows, grid.Ny, Face())
    qᵈˣ = AtmosphereModels.dynamics_mass_fractionᶠᶜᶜ(i, jᶜ, k, grid, dynamics)
    qᵈʸ = AtmosphereModels.dynamics_mass_fractionᶜᶠᶜ(i, jᶠ, k, grid, dynamics)
    @inbounds begin
        ρu′[i, jᶜ, k] -= Δτ * qᵈˣ * ∇ˣp′(i, jᶜ, k, grid, dynamics, δp, unit)
        ρv′[i, jᶠ, k] -= Δτ * qᵈʸ * ∇ʸp′(i, jᶠ, k, grid, dynamics, δp, unit)
    end
end

#####
##### Slow tendencies
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Multiply the zonal modes of the tendency `G` poleward of the latitude of `filter` by sₘ². With `fast`, the part of `G`
that the acoustic loop carries, only `G - fast` is filtered. `y_location` is `Face()` for the meridional momentum.
"""
filter_slow_tendency!(::Nothing, grid, G, fast = nothing, y_location = Center()) = nothing

function filter_slow_tendency!(filter::MaterializedPolarFilter, grid, G, fast = nothing, y_location = Center())
    arch = architecture(grid)
    Ny = size(grid, 2)
    parameters = packed_parameters(filter)
    factors = y_location isa Face ? filter.slow_tendency_factors.face : filter.slow_tendency_factors.center
    launch!(arch, grid, parameters, _pack_slow_tendency!, filter.buffer, filter.rows, Ny, y_location, G, fast)
    apply_zonal_factors!(filter, factors)
    launch!(arch, grid, parameters, _unpack_slow_tendency!, G, filter.rows, Ny, y_location, filter.buffer, fast)
    return nothing
end

@kernel function _pack_slow_tendency!(buffer, rows, Ny, y_location, G, fast)
    i, n, k = @index(Global, NTuple)
    j = packed_row(n, rows, Ny, y_location)
    @inbounds buffer[i, n, k] = G[i, j, k] - reference_value(fast, i, j, k)
end

@kernel function _unpack_slow_tendency!(G, rows, Ny, y_location, buffer, fast)
    i, n, k = @index(Global, NTuple)
    j = packed_row(n, rows, Ny, y_location)
    @inbounds G[i, j, k] = buffer[i, n, k] + reference_value(fast, i, j, k)
end

filter_slow_tendencies!(::Nothing, model, fast) = nothing

# Filter the slow tendencies of the momentum and of the thermodynamic density, before a stage's forcing is
# assembled. The acoustic loop carries -∇·(θᴸ ρ𝐮), evaluated here into `fast` or, where the time stepper does
# not hold it, into scratch that is free between two loops.
function filter_slow_tendencies!(filter::MaterializedPolarFilter, model, fast)
    grid = model.grid
    Gⁿ = model.timestepper.Gⁿ
    substepper = model.timestepper.substepper
    Gρᵡ = Gⁿ[thermodynamic_density_name(model.formulation)]
    fast = thermodynamic_fast_part(fast, substepper, model)
    filter_slow_tendency!(filter, grid, Gρᵡ, fast)
    filter_slow_tendency!(filter, grid, Gⁿ.ρu)
    filter_slow_tendency!(filter, grid, Gⁿ.ρv, nothing, Face())
    filter_slow_tendency!(filter, grid, Gⁿ.ρw)
    return nothing
end

thermodynamic_fast_part(fast, substepper, model) = fast

function thermodynamic_fast_part(::Nothing, substepper, model)
    fast = substepper.stage_end_moisture_content
    compute_linearized_thermodynamic_flux_divergence!(fast, substepper, model)
    return fast
end
