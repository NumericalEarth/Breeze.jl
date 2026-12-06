module BreezeSpeedyWeatherExt

#####
##### The spectral horizontal operator of HydrostaticSpectralDynamics
#####
##### The model is Breeze's: an `AtmosphereModel` with `HydrostaticDynamics`, its prognostic fields,
##### column diagnostics, physics and time stepper. The grid is the list of the columns of a
##### Gaussian grid of SpeedyWeather's RingGrids (a Flat × Flat `OrthogonalSphericalShellGrid`), on
##### which every finite-volume horizontal operator of Breeze vanishes. This extension adds the
##### horizontal terms with SpeedyWeather's spherical harmonic transforms (SpeedyTransforms):
#####
#####   D  = Δz ∇·(ρ𝐕)      per layer: the surface pressure tendency and the vertical mass flux
#####   ∂ₜ(ρθ) -= ∇·(ρθ𝐕)
#####   ∂ₜ𝐕   += -(ζ + f) 𝐤×𝐕 - ∇(K + Φ) - cᵖᵈ θ ∇Π
#####
##### and, at the end of each time step, projects u, v (through ζ and δ), θ and pˢ on the spherical
##### harmonics of the truncation with an implicit hyperdiffusion. SpeedyWeather is used for the
##### transforms and the grid only: it owns no state and no time step.
#####

using Breeze: Breeze
using Breeze.HydrostaticEquations: HydrostaticEquations, HydrostaticDynamics, SpectralHorizontalDiscretization,
                                   validate_dry_state, without_state_validation, _compute_geopotential!, compute_reference_geopotential!,
                                   rediagnose_layer_density!, fill_scalar_halos!, compute_hydrostatic_heights!,
                                   step_vertical_diffusion!, momentum_advection_u, momentum_advection_v,
                                   vertical_advection_u, vertical_advection_v
using Oceananigans.Advection: VectorInvariant
using Breeze.AtmosphereModels: AtmosphereModels, AtmosphereModel

using Oceananigans: Oceananigans
using Oceananigans.Architectures: CPU, GPU, architecture, on_architecture
using Oceananigans.Fields: interior
using Oceananigans.Grids: Grids, OrthogonalSphericalShellGrid, RectilinearGrid, Flat, Bounded, Face, znodes
using Oceananigans.Operators: Δzᶜᶜᶜ
using Oceananigans.Utils: launch!

using SpeedyWeather: SpeedyWeather, SpectralGrid, FullGaussianGrid, OctahedralGaussianGrid
using SpeedyWeather.SpeedyTransforms: SpectralTransform, transform!, curl!, divergence!, ∇!, UV_from_vordiv!
using SpeedyWeather.RingGrids: RingGrids

using Adapt: Adapt
using KernelAbstractions: @kernel, @index
using OffsetArrays: OffsetArray
using Breeze.PressureLevelDiscretization: PressureLevelVerticalDiscretization, PressureLevelGrid

#####
##### The grid
#####

# Carried in the `conformal_mapping` slot of the column grid, so that the operator can rebuild the
# transform of the grid. Plain data: it goes to the GPU with the grid.
struct SpectralColumns
    truncation :: Int
    octahedral :: Bool
end

speedy_architecture(::CPU) = SpeedyWeather.CPU()
speedy_architecture(::GPU) = SpeedyWeather.GPU()

function spectral_columns(truncation, ring_grid::Symbol)
    ring_grid ∈ (:octahedral, :full) || throw(ArgumentError("ring_grid must be :octahedral or :full, got :$ring_grid"))
    return SpectralColumns(truncation, ring_grid === :octahedral)
end

speedy_ring_grid(columns::SpectralColumns) = columns.octahedral ? OctahedralGaussianGrid : FullGaussianGrid

speedy_spectral_grid(arch, FT, columns::SpectralColumns, Nz) =
    SpectralGrid(; NF = FT, truncation = columns.truncation, nlayers = Nz,
                   Grid = speedy_ring_grid(columns), architecture = speedy_architecture(arch))

function validate_σ_faces(σ)
    length(σ) ≥ 2 || throw(ArgumentError("σ_faces needs at least two faces"))
    σ[1] == 1 || throw(ArgumentError("σ_faces must start at the ground, σ = 1, got $(σ[1])"))
    σ[end] == 0 || throw(ArgumentError("σ_faces must end at the model top, σ = 0, got $(σ[end])"))
    all(diff(σ) .< 0) || throw(ArgumentError("σ_faces must decrease from the ground to the top"))
    return nothing
end

function HydrostaticEquations.spectral_column_grid(arch = CPU(), FT = Oceananigans.defaults.FloatType;
                                                   truncation, σ_faces = nothing, z = nothing,
                                                   ring_grid = :octahedral, radius = 6.371e6, halo = 3)
    # Either σ faces (a σ grid with p_top = 0) or a PressureLevelVerticalDiscretization (p_top = A[end] > 0)
    if z isa PressureLevelVerticalDiscretization
        isnothing(σ_faces) || throw(ArgumentError("give either σ_faces or z, not both"))
        Nz = length(z.pressure_coefficient) - 1
        vertical = z
    else
        isnothing(z) || throw(ArgumentError("z must be a PressureLevelVerticalDiscretization"))
        isnothing(σ_faces) && throw(ArgumentError("give σ_faces or z"))
        σ_faces = collect(Float64, σ_faces)
        validate_σ_faces(σ_faces)
        Nz = length(σ_faces) - 1
        vertical = 1 .- σ_faces
    end
    columns = spectral_columns(truncation, ring_grid)

    spectral_grid = speedy_spectral_grid(CPU(), Float64, columns, Nz)
    ring = spectral_grid.grid
    lond, latd = RingGrids.get_londlatds(ring)
    N = length(latd)

    # The area of a column: its ring's Gaussian weight shared equally by the points of the ring
    w = RingGrids.get_quadrature_weights(ring)
    area = zeros(N)
    for (j, ring_points) in enumerate(RingGrids.eachring(ring))
        for ij in ring_points
            area[ij] = w[j] * 2π * radius^2 / length(ring_points)
        end
    end

    z_grid = RectilinearGrid(arch, FT; size = Oceananigans.Grids.ColumnEnsembleSize(Nz = Nz, ensemble = (N, 1), Hz = halo),
                             z = vertical, topology = (Flat, Flat, Bounded))

    column_array(values) = on_architecture(arch, OffsetArray(reshape(collect(FT, values), N, 1), 0, 0))
    λ = column_array(lond)
    φ = column_array(latd)
    A = column_array(area)
    Δ = column_array(sqrt.(area))

    return OrthogonalSphericalShellGrid{Flat, Flat, Bounded}(arch, N, 1, Nz, 0, 0, halo, convert(FT, 1),
                                                             λ, λ, λ, λ, φ, φ, φ, φ, z_grid.z,
                                                             Δ, Δ, Δ, Δ, Δ, Δ, Δ, Δ, A, A, A, A,
                                                             convert(FT, radius), columns)
end

#####
##### The operator
#####

struct SpectralHorizontalOperator{T, SG, SV, S2, G2, C, Z, DF, FT}
    transform :: T
    grid_scratch :: SG          # NamedTuple of N × Nz grid variables
    spectral_scratch :: SV      # NamedTuple of Nz-layer spectral variables
    spectral_surface :: S2      # one-layer spectral variable, for pˢ
    grid_surface :: G2          # one-layer grid variable
    coslat :: C                 # cos φ of each column, N × 1
    coriolis_parameter :: C     # f = 2Ω sin φ of each column, N × 1
    layer_thickness :: Z        # Δz of each layer in the grid's coordinate, 1 × Nz
    damping :: DF               # implicit hyperdiffusion factor of each spectral coefficient, for `damping_time_step`
    radius :: FT
    hyperdiffusion_time_scale :: FT
    hyperdiffusion_order :: Int
    damping_time_step :: Base.RefValue{FT}
    lmax :: Int
end

Adapt.adapt_structure(to, ::SpectralHorizontalOperator) = nothing

Base.summary(::SpectralHorizontalOperator) = "SpectralHorizontalOperator"

const ΩEarth = 7.292e-5

# Internal benchmarking switch (not public API): :batched (default; `batched_spectral_transform.jl`), or
# SpeedyTransforms' own transforms, field by field: :fft or :matrix
const SPECTRAL_TRANSFORM = Ref(:batched)

function spectral_transform(spectral_grid, kind::Symbol, arch, grid)
    kind === :batched && return BatchedSpectralTransform(arch, eltype(grid), grid.conformal_mapping,
                                                         batched_transform_columns(size(grid, 3)); radius = grid.radius)
    kind === :matrix && return SpeedyWeather.MatrixSpectralTransform(spectral_grid)
    kind === :fft && return SpectralTransform(spectral_grid)
    throw(ArgumentError("SPECTRAL_TRANSFORM must be :batched, :fft or :matrix, got :$kind"))
end

function HydrostaticEquations.materialize_horizontal_operator(discretization::SpectralHorizontalDiscretization, grid, dynamics)
    grid isa OrthogonalSphericalShellGrid && grid.conformal_mapping isa SpectralColumns ||
        throw(ArgumentError("HydrostaticSpectralDynamics needs the grid of `spectral_column_grid`."))

    arch = architecture(grid)
    FT = eltype(grid)
    Nz = size(grid, 3)
    N = size(grid, 1)
    spectral_grid = speedy_spectral_grid(arch, FT, grid.conformal_mapping, Nz)
    transform = spectral_transform(spectral_grid, SPECTRAL_TRANSFORM[], arch, grid)

    grid_variable(n = Nz) = zeros(spectral_grid.GridVariable3D, spectral_grid.grid, n)
    spectral_variable(n = Nz) = zeros(spectral_grid.SpectralVariable3D, spectral_grid.spectrum, n)

    grid_names = (:U, :V, :ζ, :D, :Fθ, :Eˣ, :Eʸ, :Πˣ, :Πʸ, :work)
    spectral_names = (:a, :b, :c, :d)
    grid_scratch = NamedTuple{grid_names}(Tuple(grid_variable() for _ in grid_names))
    spectral_scratch = NamedTuple{spectral_names}(Tuple(spectral_variable() for _ in spectral_names))

    cpu_grid = on_architecture(CPU(), grid)
    φ = [cpu_grid.φᶜᶜᵃ[i, 1] for i in 1:N, _ in 1:1]
    coslat = on_architecture(arch, FT.(cosd.(φ)))
    f = on_architecture(arch, FT.(2ΩEarth .* sind.(φ)))
    Δz = on_architecture(arch, FT[Δzᶜᶜᶜ(1, 1, k, cpu_grid) for _ in 1:1, k in 1:Nz])

    spectral_surface = spectral_variable(1)
    nlm = size(spectral_surface.data, 1)
    damping = on_architecture(arch, ones(FT, nlm, 1))

    return SpectralHorizontalOperator(transform, grid_scratch, spectral_scratch, spectral_surface, grid_variable(1),
                                      coslat, f, Δz, damping, convert(FT, grid.radius),
                                      convert(FT, discretization.hyperdiffusion_time_scale), discretization.hyperdiffusion_order,
                                      Ref(zero(FT)), spectral_grid.spectrum.lmax)
end

const SpectralHydrostaticDynamics = HydrostaticDynamics{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any,
                                                        <:Any, <:Any, <:Any, <:Any, <:Any, Nothing, <:Any, <:Any,
                                                        <:SpectralHorizontalOperator}

const SpectralHydrostaticModel = AtmosphereModel{<:SpectralHydrostaticDynamics}

#####
##### Fields of the column grid as N × Nz arrays, and the transforms of the grid variables
#####

columns(f) = view(interior(f), :, 1, :)
surface(f) = view(interior(f), :, 1, 1:1)
grid_data(g) = g.data

to_spectral!(s, g, op) = transform!(s, g, op.transform)
to_grid!(g, s, op; unscale_coslat = false) = transform!(g, s, op.transform; unscale_coslat)

# Horizontal divergence, in grid space, of the vector field whose components divided by cos φ are
# in the grid variables U and V
function grid_divergence!(out, U, V, op)
    S = op.spectral_scratch
    to_spectral!(S.a, U, op)
    to_spectral!(S.b, V, op)
    divergence!(S.c, S.a, S.b, op.transform; radius = op.radius)
    to_grid!(out, S.c, op)
    return nothing
end

# The last degree of the spectrum (lmax) exists only for the recursions of vector quantities: ζ and δ
# vanish there and the gradient of a scalar's coefficients there is not a gradient. Scalars are kept
# below it, or the pressure gradient force of their last degree feeds a growing mode (l = 61–63 at T63).
truncate_last_degree!(s) = (s.data .*= (s.spectrum.l_indices .< s.spectrum.lmax); nothing)

# Horizontal gradient, in grid space, of the field in the grid variable `work`
function grid_gradient!(outˣ, outʸ, work, op)
    S = op.spectral_scratch
    to_spectral!(S.a, work, op)
    truncate_last_degree!(S.a)
    ∇!(S.b, S.c, S.a, op.transform; radius = op.radius)
    to_grid!(outˣ, S.b, op; unscale_coslat = true)
    to_grid!(outʸ, S.c, op; unscale_coslat = true)
    return nothing
end

#####
##### The spectral horizontal derivatives of the current state
#####

# On the σ grid, whose layers have the same thickness Δz in the grid's coordinate in every column
function compute_flux_divergences!(grid, model, op, u, v, ρ, θ)
    G = op.grid_scratch
    c = op.coslat
    Δz = op.layer_thickness

    # Mass flux divergence of each layer, D = Δz ∇·(ρ𝐕)
    grid_data(G.U) .= ρ .* Δz .* u ./ c
    grid_data(G.V) .= ρ .* Δz .* v ./ c
    grid_divergence!(G.D, G.U, G.V, op)

    # Divergence of the flux of potential temperature, ∇·(ρθ𝐕)
    grid_data(G.U) .= ρ .* θ .* u ./ c
    grid_data(G.V) .= ρ .* θ .* v ./ c
    grid_divergence!(G.Fθ, G.U, G.V, op)

    return nothing
end

@kernel function _compute_layer_mass!(m, A, B, pˢ, g)
    i, j, k = @index(Global, NTuple)
    @inbounds m[i, k] = layer_pressure_thickness(i, j, k, A, B, pˢ) / g
end

@kernel function _divide_by_layer_depth!(F, grid)
    i, j, k = @index(Global, NTuple)
    @inbounds F[i, k] /= Δzᶜᶜᶜ(i, j, k, grid)
end

# On a pressure-level grid ρ is the density of the air and the depth Δz of a layer varies from column
# to column: the fluxes along the coordinate surfaces are those of the layer mass m = (ΔA + ΔB pˢ) / g,
# and the divergence of the flux of potential temperature is per unit volume of the cell it leaves.
function compute_flux_divergences!(grid::PressureLevelGrid, model, op, u, v, ρ, θ)
    G = op.grid_scratch
    c = op.coslat
    arch = grid.architecture
    dynamics = model.dynamics
    g = model.thermodynamic_constants.gravitational_acceleration

    m = grid_data(G.work)
    launch!(arch, grid, :xyz, _compute_layer_mass!, m,
            dynamics.pressure_coefficient, dynamics.surface_pressure_coefficient, dynamics.surface_pressure, g)

    # Mass flux divergence of each layer, D = ∇·(m𝐕)
    grid_data(G.U) .= m .* u ./ c
    grid_data(G.V) .= m .* v ./ c
    grid_divergence!(G.D, G.U, G.V, op)

    # Divergence of the flux of potential temperature, ∇·(mθ𝐕) / Δz
    grid_data(G.U) .= m .* θ .* u ./ c
    grid_data(G.V) .= m .* θ .* v ./ c
    grid_divergence!(G.Fθ, G.U, G.V, op)
    launch!(arch, grid, :xyz, _divide_by_layer_depth!, grid_data(G.Fθ), grid)

    return nothing
end

compute_spectral_derivatives!(model) = compute_spectral_derivatives!(model, model.dynamics.horizontal_operator.transform)

function compute_spectral_derivatives!(model, transform)
    op = model.dynamics.horizontal_operator
    G = op.grid_scratch
    S = op.spectral_scratch
    c = op.coslat

    u = columns(model.velocities.u)
    v = columns(model.velocities.v)
    ρ = columns(model.dynamics.density)
    θ = columns(model.formulation.potential_temperature)
    Φ = columns(model.dynamics.geopotential)
    Π = columns(model.dynamics.exner_function)

    # Relative vorticity ζ = 𝐤·∇×𝐕
    grid_data(G.U) .= u ./ c
    grid_data(G.V) .= v ./ c
    to_spectral!(S.a, G.U, op)
    to_spectral!(S.b, G.V, op)
    curl!(S.c, S.a, S.b, op.transform; radius = op.radius)
    to_grid!(G.ζ, S.c, op)

    # Divergences of the fluxes of mass and of potential temperature
    compute_flux_divergences!(model.grid, model, op, u, v, ρ, θ)

    # ∇(K + Φ) and ∇Π
    grid_data(G.work) .= (u .^ 2 .+ v .^ 2) ./ 2 .+ Φ
    grid_gradient!(G.Eˣ, G.Eʸ, G.work, op)
    grid_data(G.work) .= Π
    grid_gradient!(G.Πˣ, G.Πʸ, G.work, op)

    return nothing
end

# The vertical mass flux of continuity from the spectral mass flux divergence D, as
# `_compute_vertical_mass_flux!` of HydrostaticDynamics does from the finite-volume one
@kernel function _compute_spectral_vertical_mass_flux!(ρw, w, grid, B, ρ, D)
    i, j = @index(Global, NTuple)
    Nz = size(grid, 3)

    ΣD = zero(grid)
    for k in 1:Nz
        @inbounds ΣD += D[i, k]
    end

    @inbounds begin
        ρw[i, j, 1] = zero(grid)
        w[i, j, 1] = zero(grid)

        for k in 1:Nz-1
            ΔB = B[i, j, k] - B[i, j, k+1]
            ρw[i, j, k+1] = ρw[i, j, k] - D[i, k] + ΔB * ΣD
            w[i, j, k+1] = 2 * ρw[i, j, k+1] / (ρ[i, j, k] + ρ[i, j, k+1])
        end

        ρw[i, j, Nz+1] = zero(grid)
        w[i, j, Nz+1] = zero(grid)
    end
end

function AtmosphereModels.compute_auxiliary_dynamics_variables!(model::SpectralHydrostaticModel)
    grid = model.grid
    arch = grid.architecture
    dynamics = model.dynamics
    u, v, w = model.velocities
    θ = model.formulation.potential_temperature
    cᵖᵈ = model.thermodynamic_constants.dry_air.heat_capacity

    validate_dry_state(model)

    launch!(arch, grid, :xy, _compute_geopotential!,
            dynamics.geopotential, grid, dynamics.surface_geopotential,
            θ, dynamics.exner_function, dynamics.interface_exner_function, cᵖᵈ)
    compute_reference_geopotential!(dynamics.pressure_gradient_reference, grid, dynamics, cᵖᵈ)

    rediagnose_layer_density!(grid, model, θ)

    compute_spectral_derivatives!(model)

    D = mass_flux_divergence(dynamics.horizontal_operator)
    launch!(arch, grid, :xy, _compute_spectral_vertical_mass_flux!,
            dynamics.vertical_mass_flux, w, grid, dynamics.surface_pressure_coefficient, dynamics.density, D)

    fill_scalar_halos!(grid, (dynamics.geopotential, dynamics.vertical_mass_flux, w))

    compute_hydrostatic_heights!(dynamics.height_coordinate, grid, dynamics, θ, model.thermodynamic_constants)

    return nothing
end

#####
##### Tendencies: Breeze has computed the column terms (vertical advection, forcings, physics); the
##### finite-volume horizontal terms vanish on the column grid, and the spectral ones are added here.
#####

@kernel function _add_spectral_tendencies!(Gpˢ, Gρθ, Gu, Gv, grid, u, v, θ, ζ, f, D, Fθ, Eˣ, Eʸ, Πˣ, Πʸ, cᵖᵈ, g)
    i, j = @index(Global, NTuple)
    Nz = size(grid, 3)

    ΣD = zero(grid)
    @inbounds for k in 1:Nz
        ΣD += D[i, k]
        ζᵃ = ζ[i, k] + f[i, 1]
        Gρθ[i, j, k] -= Fθ[i, k]
        Gu[i, j, k] += ζᵃ * v[i, j, k] - Eˣ[i, k] - cᵖᵈ * θ[i, j, k] * Πˣ[i, k]
        Gv[i, j, k] += - ζᵃ * u[i, j, k] - Eʸ[i, k] - cᵖᵈ * θ[i, j, k] * Πʸ[i, k]
    end

    @inbounds Gpˢ[i, j, 1] = - g * ΣD
end

AtmosphereModels.compute_dynamics_tendency!(model::SpectralHydrostaticModel) =
    add_spectral_tendencies!(model, model.dynamics.horizontal_operator.transform)

function add_spectral_tendencies!(model, transform)
    grid = model.grid
    op = model.dynamics.horizontal_operator
    G = op.grid_scratch
    Gⁿ = model.timestepper.Gⁿ
    u, v, _ = model.velocities
    θ = model.formulation.potential_temperature
    cᵖᵈ = model.thermodynamic_constants.dry_air.heat_capacity
    g = model.thermodynamic_constants.gravitational_acceleration

    launch!(grid.architecture, grid, :xy, _add_spectral_tendencies!,
            Gⁿ.pˢ, Gⁿ.ρθ, Gⁿ.u, Gⁿ.v, grid, u, v, θ,
            grid_data(G.ζ), op.coriolis_parameter, grid_data(G.D), grid_data(G.Fθ),
            grid_data(G.Eˣ), grid_data(G.Eʸ), grid_data(G.Πˣ), grid_data(G.Πʸ), cᵖᵈ, g)

    return nothing
end

#####
##### Momentum advection on the column grid: the horizontal advection and its metric terms are in the
##### spectral vector-invariant tendency; Breeze keeps the vertical advection by the mass flux of continuity.
#####

const ColumnGrid = OrthogonalSphericalShellGrid{<:Any, Flat, Flat, Bounded}

@inline HydrostaticEquations.momentum_advection_u(i, j, k, grid::ColumnGrid, advection, ρ, ρw, u, v) =
    vertical_advection_u(i, j, k, grid, advection, ρ, ρw, u)

@inline HydrostaticEquations.momentum_advection_v(i, j, k, grid::ColumnGrid, advection, ρ, ρw, u, v) =
    vertical_advection_v(i, j, k, grid, advection, ρ, ρw, v)

@inline HydrostaticEquations.momentum_advection_u(i, j, k, grid::ColumnGrid, advection::VectorInvariant, ρ, ρw, u, v) =
    vertical_advection_u(i, j, k, grid, advection.vertical_advection_scheme, ρ, ρw, u)

@inline HydrostaticEquations.momentum_advection_v(i, j, k, grid::ColumnGrid, advection::VectorInvariant, ρ, ρw, u, v) =
    vertical_advection_v(i, j, k, grid, advection.vertical_advection_scheme, ρ, ρw, v)

#####
##### End of step: projection on the spherical harmonics with an implicit hyperdiffusion
#####

function update_damping!(op, Δt)
    op.damping_time_step[] == Δt && return nothing
    FT = eltype(op.damping)
    l = Array(op.spectral_surface.spectrum.l_indices) .- 1   # degree of each coefficient
    L = op.lmax - 1
    τ = op.hyperdiffusion_time_scale
    p = op.hyperdiffusion_order
    d = @. 1 / (1 + Δt / τ * (l * (l + 1) / (L * (L + 1)))^p)
    copyto!(op.damping, reshape(convert(Vector{FT}, d), :, 1))
    op.damping_time_step[] = Δt
    return nothing
end

# θ = ρθ / ρ, and ρθ = θ ρ, with the layer density ρ = (ΔA + ΔB pˢ) / (g Δz) of the surface pressure pˢ
@inline layer_pressure_thickness(i, j, k, A, B, pˢ) =
    @inbounds (A[i, j, k] - A[i, j, k+1]) + (B[i, j, k] - B[i, j, k+1]) * pˢ[i, j, 1]

@kernel function _divide_by_layer_density!(θ, grid, ρθ, A, B, pˢ, g)
    i, j, k = @index(Global, NTuple)
    @inbounds θ[i, k] = ρθ[i, j, k] * g * Δzᶜᶜᶜ(i, j, k, grid) / layer_pressure_thickness(i, j, k, A, B, pˢ)
end

@kernel function _multiply_by_layer_density!(ρθ, grid, θ, A, B, pˢ, g)
    i, j, k = @index(Global, NTuple)
    @inbounds ρθ[i, j, k] = θ[i, k] * layer_pressure_thickness(i, j, k, A, B, pˢ) / (g * Δzᶜᶜᶜ(i, j, k, grid))
end

spectral_projection!(model, Δt) = spectral_projection!(model, Δt, model.dynamics.horizontal_operator.transform)

function spectral_projection!(model, Δt, transform)
    op = model.dynamics.horizontal_operator
    grid = model.grid
    arch = grid.architecture
    dynamics = model.dynamics
    G = op.grid_scratch
    S = op.spectral_scratch
    c = op.coslat
    g = model.thermodynamic_constants.gravitational_acceleration
    A = dynamics.pressure_coefficient
    B = dynamics.surface_pressure_coefficient
    pˢ = dynamics.surface_pressure
    ρθ = model.formulation.potential_temperature_density

    update_damping!(op, Δt)
    d = op.damping

    # θ of the new state, with the layer density of the surface pressure before its projection
    launch!(arch, grid, :xyz, _divide_by_layer_density!, grid_data(G.work), grid, ρθ, A, B, pˢ, g)

    # Surface pressure
    grid_data(op.grid_surface) .= surface(pˢ)
    to_spectral!(op.spectral_surface, op.grid_surface, op)
    truncate_last_degree!(op.spectral_surface)
    to_grid!(op.grid_surface, op.spectral_surface, op)
    surface(pˢ) .= grid_data(op.grid_surface)

    # Potential temperature, damped, then its density with the projected surface pressure
    to_spectral!(S.a, G.work, op)
    S.a.data .*= d
    truncate_last_degree!(S.a)
    to_grid!(G.work, S.a, op)
    launch!(arch, grid, :xyz, _multiply_by_layer_density!, ρθ, grid, grid_data(G.work), A, B, pˢ, g)

    # Velocities, through the damped vorticity and divergence
    u = columns(model.velocities.u)
    v = columns(model.velocities.v)
    grid_data(G.U) .= u ./ c
    grid_data(G.V) .= v ./ c
    to_spectral!(S.a, G.U, op)
    to_spectral!(S.b, G.V, op)
    curl!(S.c, S.a, S.b, op.transform; radius = op.radius)
    divergence!(S.d, S.a, S.b, op.transform; radius = op.radius)
    S.c.data .*= d
    S.d.data .*= d
    UV_from_vordiv!(S.a, S.b, S.c, S.d, op.transform; radius = op.radius)
    to_grid!(G.U, S.a, op; unscale_coslat = true)
    to_grid!(G.V, S.b, op; unscale_coslat = true)
    u .= grid_data(G.U)
    v .= grid_data(G.V)

    return nothing
end

function AtmosphereModels.implicit_dynamics_step!(dynamics::SpectralHydrostaticDynamics, model, Δt)
    spectral_projection!(model, Δt)
    step_vertical_diffusion!(dynamics.vertical_diffusion, model, Δt)
    return nothing
end

include("batched_spectral_transform.jl")
include("batched_spectral_dynamics.jl")
include("exponential_multirate_infinitesimal_step.jl")
include("batched_exponential_stage.jl")

end # module
