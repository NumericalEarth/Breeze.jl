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
##### harmonics of the truncation with an implicit hyperdiffusion. Every other prognostic density that
##### `AtmosphereModel` has built (the water of the microphysics scheme, its other moments, the tracers) is
##### carried by the same mass flux, at its value per unit mass, and is neither projected nor damped. In
##### moist air the water is filled where it is negative, and what the projection filters is the density
##### potential temperature, at fixed water. SpeedyWeather is used for the transforms and the grid only: it
##### owns no state and no time step.
#####

using Breeze: Breeze
using Breeze.HydrostaticEquations: HydrostaticEquations, HydrostaticDynamics, SpectralHorizontalDiscretization,
                                   validate_dry_state, _compute_geopotential!, compute_reference_geopotential!,
                                   rediagnose_layer_density!, fill_scalar_halos!, compute_hydrostatic_heights!,
                                   step_vertical_diffusion!, momentum_advection_u, momentum_advection_v,
                                   vertical_advection_u, vertical_advection_v,
                                   HydrostaticMoisture, hydrostatic_water_fields, water_mass_fractions,
                                   carried_microphysical_densities,
                                   _compute_rain_sedimentation_velocity!,
                                   expansion_work_coefficient, leave_scalar_transport_to_stages!,
                                   add_sedimentation_tendencies!,
                                   add_passive_sedimentation_tendencies!, sedimentation_in_stages,
                                   sediment_over_time_step!,
                                   requires_pressure_level_grid, flux_carried_value,
                                   compute_density_potential_temperature!,
                                   buoyancy_tangent_fields, compute_buoyancy_tangent!, buoyancy_increment, water_increment,
                                   compute_filter_tangent!,
                                   buoyancy_tangent_state, buoyancy_sensitivities, water_density_contents,
                                   water_content_arguments, finite_or_zero, water_densities
using Breeze.HydrostaticMoistTurbulence: MoistTurbulentMixing
using Breeze.Thermodynamics: MoistureMassFractions, dry_air_gas_constant
using Breeze.TurbulenceClosures: TKEBasedTurbulenceClosure
using Oceananigans.Advection: VectorInvariant
using Breeze.AtmosphereModels: AtmosphereModels, AtmosphereModel, thermodynamic_density, thermodynamic_density_name

using Oceananigans: Oceananigans
using Oceananigans.Architectures: CPU, GPU, architecture, on_architecture, device
using Oceananigans.Fields: Field, AbstractField, interior, set!
using Oceananigans.Grids: Grids, OrthogonalSphericalShellGrid, RectilinearGrid, Flat, Bounded, Face, znodes
using Oceananigans.Operators: Δzᶜᶜᶜ
using Oceananigans.Utils: launch!

using SpeedyWeather: SpeedyWeather, SpectralGrid, FullGaussianGrid, OctahedralGaussianGrid
using SpeedyWeather.SpeedyTransforms: SpectralTransform, transform!, curl!, divergence!, ∇!, UV_from_vordiv!
using SpeedyWeather.RingGrids: RingGrids

using Adapt: Adapt
using KernelAbstractions: @kernel, @index

#####
##### Reductions of the fields of the column grid
#####

# The columns are the first dimension of a `Flat` × `Flat` grid. Oceananigans reduces a field over all its
# dimensions into a field that is reduced in each, and a reduced `Flat` dimension keeps its length there
# (`length(::Nothing, ::Flat, N) = N`, since a `Flat` dimension elsewhere has one cell): the reduction
# is then taken column by column and the value of the first column returned. Over all dimensions and
# without a condition, the reduction of a field of the column grid is that of its interior.
const ColumnGrid = OrthogonalSphericalShellGrid{<:Any, <:Flat, <:Flat, <:Bounded}
const ColumnGridField = Field{<:Any, <:Any, <:Any, <:Any, <:ColumnGrid}

for reduction in (:sum, :maximum, :minimum, :all, :any, :prod)
    @eval function Base.$(reduction)(f::Function, c::ColumnGridField; dims = :, condition = nothing, kwargs...)
        dims isa Colon && isnothing(condition) && return Base.$(reduction)(f, interior(c))
        return invoke(Base.$(reduction), Tuple{Function, AbstractField}, f, c; dims, condition, kwargs...)
    end
end
using OffsetArrays: OffsetArray
using Breeze.PressureLevelDiscretization: PressureLevelVerticalDiscretization, PressureLevelGrid, layer_mass_tendency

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

struct SpectralHorizontalOperator{T, SG, SV, S2, G2, C, Z, DF, FT, WF}
    transform :: T
    grid_scratch :: SG          # NamedTuple of N × Nz grid variables, or nothing (`field_by_field_scratch`)
    spectral_scratch :: SV      # NamedTuple of Nz-layer spectral variables, or nothing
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
    water_fill :: WF            # the neighbours of the columns and the diagnostics of the fill of negative water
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

    grid_scratch, spectral_scratch = field_by_field_scratch(transform, grid_variable, spectral_variable)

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
                                      convert(FT, something(discretization.hyperdiffusion_time_scale,
                                                            HydrostaticEquations.default_hyperdiffusion_time_scale(grid.conformal_mapping.truncation))),
                                      discretization.hyperdiffusion_order,
                                      Ref(zero(FT)), spectral_grid.spectrum.lmax,
                                      WaterFill(arch, speedy_spectral_grid(CPU(), Float64, grid.conformal_mapping, Nz).grid))
end

# The scratch of the dynamics that transforms field by field: N × Nz grid variables and spectral variables of
# Nz layers. A transform with its own scratch has a method that builds none.
function field_by_field_scratch(transform, grid_variable, spectral_variable)
    grid_names = (:U, :V, :ζ, :D, :Fθ, :Fq, :Eˣ, :Eʸ, :Πˣ, :Πʸ, :work)
    spectral_names = (:a, :b, :c, :d)
    grid_scratch = NamedTuple{grid_names}(Tuple(grid_variable() for _ in grid_names))
    spectral_scratch = NamedTuple{spectral_names}(Tuple(spectral_variable() for _ in spectral_names))
    return grid_scratch, spectral_scratch
end

# `M` is the moisture of the dynamics: `Nothing` for dry air, `HydrostaticMoisture` with a microphysics scheme
const SpectralDynamics{M} = HydrostaticDynamics{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any,
                                                <:Any, <:Any, <:Any, <:Any, <:Any, M, <:Any, <:Any,
                                                <:SpectralHorizontalOperator}

# Dry or moist: the end-of-step projection and the time stepper
const SpectralHydrostaticDynamics = SpectralDynamics

# The methods of the moist model are more specific than those of `MoistHydrostaticModel` of
# `HydrostaticEquations` and than the dry ones here
const DrySpectralHydrostaticModel = AtmosphereModel{<:SpectralDynamics{Nothing}}
const MoistSpectralHydrostaticModel = AtmosphereModel{<:SpectralDynamics{<:HydrostaticMoisture}}

# A turbulence closure with prognostic turbulent kinetic energy, `closure = TKEBasedTurbulenceClosure(...)`, is
# applied by the moist dynamics in its column physics: the model carries `MoistTurbulentMixing` (the
# closure in the heights and the budgets of the hydrostatic column) as its closure fields and no closure
# of its own, so its tendencies hold no turbulent flux. The mixing is one implicit step at the end of
# every time step (`HydrostaticEquations.step_turbulent_mixing!`; design/tke_1m.md). The tracer `ρe` that
# `AtmosphereModel` gives the closure is carried by the spectral transport as every tracer is, per unit
# mass. The surface fluxes are the fields `model.closure_fields.surface_fluxes`, zero unless a driver or
# a coupler fills them.
AtmosphereModels.column_physics_closure(::SpectralDynamics{<:HydrostaticMoisture}, closure::TKEBasedTurbulenceClosure, grid, clock) =
    (nothing, MoistTurbulentMixing(grid, clock, closure))

# The model reaches the thermodynamic formulation through the interface of the hydrostatic cores
# (`hydrostatic_formulation_interface.jl`): χ = `flux_carried_value(formulation)` is the specific
# variable that the mass flux carries, and ρχ = `thermodynamic_density(formulation)` its density.

# The prognostic densities that the mass flux carries besides the thermodynamic density: whatever
# `AtmosphereModel` has built. Of these the model has two classes, which the spectral flux form
# transports alike, each at its value per unit of total mass:
#
#   - the densities of water, which carry mass: the moisture density and the condensate masses that
#     the microphysics scheme declares (`AtmosphereModels.moisture_forcing_names`). They are part of
#     the surface pressure, of the mass of the layers and of the buoyancy.
#   - every other density, which is passive: the other moments of the scheme (number, rime, volume),
#     aerosol, the tracers of the user and of the closures.
#
# Dry air carries its tracers only: its moisture density is zero and stays so (`validate_dry_state`).
transported_scalar_names(model::DrySpectralHydrostaticModel) = keys(model.tracers)

function transported_scalar_names(model::MoistSpectralHydrostaticModel)
    ρχ_name = thermodynamic_density_name(model.formulation)
    return filter(name -> name !== ρχ_name, Breeze.TimeSteppers.layer_mass_scalar_names(model))
end

water_mass_names(model::MoistSpectralHydrostaticModel) = AtmosphereModels.moisture_forcing_names(model.microphysics)

# The velocities of the columns are the eastward and northward components: `set!` takes them as they
# are. The rotation into the basis of an `OrthogonalSphericalShellGrid` reads the latitudes of the
# neighbours of a cell, which a list of columns does not have.
function AtmosphereModels.set_geographic_vectors!(model::AtmosphereModel{<:SpectralDynamics}, kw)
    haskey(kw, :u) && set!(model.velocities.u, kw[:u])
    haskey(kw, :v) && set!(model.velocities.v, kw[:v])
    return nothing
end

#####
##### Fields of the column grid as N × Nz arrays, and the transforms of the grid variables
#####

columns(f) = view(interior(f), :, 1, :)
surface(f) = view(interior(f), :, 1, 1:1)
grid_data(g) = g.data

to_spectral!(s, g, op) = transform!(s, g, op.transform)
to_grid!(g, s, op; unscale_coslat = false) = transform!(g, s, op.transform; unscale_coslat)

# The last degree of the spectrum (lmax) exists only for the recursions of vector quantities: ζ and δ
# vanish there and the gradient of a scalar's coefficients there is not a gradient. Scalars are kept
# below it, or the pressure gradient force of their last degree feeds a growing mode (l = 61–63 at T63).
truncate_last_degree!(s) = (s.data .*= (s.spectrum.l_indices .< s.spectrum.lmax); nothing)

# Horizontal divergence, in grid space, of the vector field whose components divided by cos φ are
# in the grid variables U and V. The divergence of a flux is a tendency of a scalar and is kept below
# the last degree as the scalars are: the mass flux divergence, hence the tendency of the surface
# pressure and the vertical mass flux, and the flux divergence of every scalar take the same linear
# truncation, so that the flux of a uniform mass fraction q stays q times the mass flux, and the
# dynamics leaves the surface pressure on the harmonics that the end-of-step projection keeps.
function grid_divergence!(out, U, V, op)
    S = op.spectral_scratch
    to_spectral!(S.a, U, op)
    to_spectral!(S.b, V, op)
    divergence!(S.c, S.a, S.b, op.transform; radius = op.radius)
    truncate_last_degree!(S.c)
    to_grid!(out, S.c, op)
    return nothing
end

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
    χ = columns(flux_carried_value(model.formulation))
    Φ = columns(model.dynamics.geopotential)
    Π = columns(model.dynamics.exner_function)

    # Relative vorticity ζ = 𝐤·∇×𝐕
    grid_data(G.U) .= u ./ c
    grid_data(G.V) .= v ./ c
    to_spectral!(S.a, G.U, op)
    to_spectral!(S.b, G.V, op)
    curl!(S.c, S.a, S.b, op.transform; radius = op.radius)
    to_grid!(G.ζ, S.c, op)

    # Divergences of the fluxes of mass and of the thermodynamic variable
    compute_flux_divergences!(model.grid, model, op, u, v, ρ, χ)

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

function AtmosphereModels.compute_auxiliary_dynamics_variables!(model::DrySpectralHydrostaticModel)
    grid = model.grid
    arch = grid.architecture
    dynamics = model.dynamics
    u, v, w = model.velocities
    θ = flux_carried_value(model.formulation)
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

# Moist air: the column diagnostics of `MoistHydrostaticModel` (the density potential temperature θᵨ, the
# geopotential and the depths integrated with it, the fall speed of rain), with the vertical mass flux
# of the spectral mass flux divergence. The potential temperature that the spectral flux carries is the
# liquid-ice one; the geopotential whose gradient is taken is that of θᵨ.
function AtmosphereModels.compute_auxiliary_dynamics_variables!(model::MoistSpectralHydrostaticModel)
    grid = model.grid
    arch = grid.architecture
    dynamics = model.dynamics
    constants = model.thermodynamic_constants
    u, v, w = model.velocities
    χ = flux_carried_value(model.formulation)
    θᵨ = dynamics.moisture.density_potential_temperature
    cᵖᵈ = constants.dry_air.heat_capacity
    g = constants.gravitational_acceleration
    water = hydrostatic_water_fields(model.microphysics, model.microphysical_fields)

    compute_density_potential_temperature!(θᵨ, model)

    launch!(arch, grid, :xy, _compute_geopotential!,
            dynamics.geopotential, grid, dynamics.surface_geopotential,
            θᵨ, dynamics.exner_function, dynamics.interface_exner_function, cᵖᵈ)
    compute_reference_geopotential!(dynamics.pressure_gradient_reference, grid, dynamics, cᵖᵈ)

    rediagnose_layer_density!(grid, model, θᵨ, carried_microphysical_densities(model.microphysics, model.microphysical_fields))

    compute_spectral_derivatives!(model)

    D = mass_flux_divergence(dynamics.horizontal_operator)
    launch!(arch, grid, :xy, _compute_spectral_vertical_mass_flux!,
            dynamics.vertical_mass_flux, w, grid, dynamics.surface_pressure_coefficient, dynamics.density, D)

    isnothing(water.wʳ) ||
        launch!(arch, grid, :xyz, _compute_rain_sedimentation_velocity!,
                water.wʳ, grid, model.microphysics, dynamics.density, water.ρqʳ,
                θᵨ, dynamics.interface_exner_function, dynamics.pressure, model.temperature,
                water.qᵛ, water.qˡ, water.qⁱ, constants, cᵖᵈ, g)

    fill_scalar_halos!(grid, (χ, θᵨ, dynamics.geopotential, water_mass_fractions(model)...))
    fill_scalar_halos!(grid, (dynamics.vertical_mass_flux, w))

    compute_hydrostatic_heights!(dynamics.height_coordinate, grid, dynamics, θᵨ, constants)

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

AtmosphereModels.compute_dynamics_tendency!(model::DrySpectralHydrostaticModel) =
    add_spectral_tendencies!(model, model.dynamics.horizontal_operator.transform)

function add_spectral_tendencies!(model, transform)
    grid = model.grid
    op = model.dynamics.horizontal_operator
    G = op.grid_scratch
    Gⁿ = model.timestepper.Gⁿ
    u, v, _ = model.velocities
    θ = flux_carried_value(model.formulation)
    Gρχ = Gⁿ[thermodynamic_density_name(model.formulation)]
    cᵖᵈ = model.thermodynamic_constants.dry_air.heat_capacity
    g = model.thermodynamic_constants.gravitational_acceleration

    launch!(grid.architecture, grid, :xy, _add_spectral_tendencies!,
            Gⁿ.pˢ, Gρχ, Gⁿ.u, Gⁿ.v, grid, u, v, θ,
            grid_data(G.ζ), op.coriolis_parameter, grid_data(G.D), grid_data(G.Fθ),
            grid_data(G.Eˣ), grid_data(G.Eʸ), grid_data(G.Πˣ), grid_data(G.Πʸ), cᵖᵈ, g)

    add_spectral_scalar_transport!(model)

    return nothing
end

#####
##### Moist air: the pressure-gradient force with the density potential temperature, the spectral
##### flux form of the water, and the expansion work with the spectral gradient of the Exner function
#####

# The mass of the layers per unit area, m = ρ Δz, which the fluxes along the coordinate surfaces
# carry: with the same operations as `compute_flux_divergences!`, so that the flux of a uniform
# mass fraction q is q times the mass flux to rounding
layer_mass_weights!(m, grid, model, op) =
    (m .= columns(model.dynamics.density) .* op.layer_thickness; nothing)

function layer_mass_weights!(m, grid::PressureLevelGrid, model, op)
    dynamics = model.dynamics
    g = model.thermodynamic_constants.gravitational_acceleration
    launch!(grid.architecture, grid, :xyz, _compute_layer_mass!, m,
            dynamics.pressure_coefficient, dynamics.surface_pressure_coefficient, dynamics.surface_pressure, g)
    return nothing
end

@kernel function _subtract_layer_flux_divergence!(Gρq, grid, F)
    i, j, k = @index(Global, NTuple)
    @inbounds Gρq[i, j, k] -= F[i, k] / Δzᶜᶜᶜ(i, j, k, grid)
end

# ∂ₜ(ρc) -= ∇·(m c 𝐕) / Δz for every transported density (`transported_scalar_names`), with its value per
# unit total mass c = ρc / ρ and the mass flux m𝐕 whose divergence D is that of continuity: the vertical
# flux form of `scalar_tendency`, carried by the mass flux of the same D, completes it. One density at a
# time, through the same scratch: the kernels take one field whatever the number of tracers. Unbounded.
function add_spectral_scalar_transport!(model, names = transported_scalar_names(model))
    isempty(names) && return nothing
    grid = model.grid
    op = model.dynamics.horizontal_operator
    G = op.grid_scratch
    c = op.coslat
    Gⁿ = model.timestepper.Gⁿ
    prognostic = Oceananigans.prognostic_fields(model)

    u = columns(model.velocities.u)
    v = columns(model.velocities.v)
    ρ = columns(model.dynamics.density)
    m = grid_data(G.work)
    layer_mass_weights!(m, grid, model, op)

    for name in names
        if name ∈ keys(model.tracers)
            # `update_state!` holds the tracers as their values per unit mass while it builds the tendencies
            q = columns(model.tracers[name])
            grid_data(G.U) .= m .* u ./ c .* q
            grid_data(G.V) .= m .* v ./ c .* q
        else
            ρq = columns(prognostic[name])
            grid_data(G.U) .= m .* u ./ c .* (ρq ./ ρ)
            grid_data(G.V) .= m .* v ./ c .* (ρq ./ ρ)
        end
        grid_divergence!(G.Fq, G.U, G.V, op)
        launch!(grid.architecture, grid, :xyz, _subtract_layer_flux_divergence!, Gⁿ[name], grid, grid_data(G.Fq))
    end

    return nothing
end

# `_add_expansion_work!` of `HydrostaticEquations` with the horizontal advection of the Exner
# function from its spectral gradient: ρ DΠ/Dt = ρ (∂ₜΠ + 𝐕·∇Π) + [ρw⁺ (Πᶠ⁺ - Π) + ρw⁻ (Π - Πᶠ⁻)] / Δz
# The gradient of the Exner function at a cell: from the pair of its components on the grid
@inline exner_gradient(i, k, ∇Π::Tuple) = @inbounds (∇Π[1][i, k], ∇Π[2][i, k])

@kernel function _add_spectral_expansion_work!(Gρθ, grid, ρ, u, v, ρw, Π, Πᶠ, pᶠ, B, Gpˢ, θ, T, qᵛ, qˡ, qⁱ,
                                               ∇Π, constants, κ)
    i, j, k = @index(Global, NTuple)
    Πˣ, Πʸ = exner_gradient(i, k, ∇Π)

    @inbounds begin
        Δz = Δzᶜᶜᶜ(i, j, k, grid)
        ∂ₜp⁻ = B[i, j, k] * Gpˢ[i, j, 1]
        ∂ₜp⁺ = B[i, j, k+1] * Gpˢ[i, j, 1]

        Πᵏ = Π[i, j, k]
        Δp = pᶠ[i, j, k] - pᶠ[i, j, k+1]
        ∂ₜΠ = ((Πᶠ[i, j, k] - Πᵏ) * ∂ₜp⁻ + (Πᵏ - Πᶠ[i, j, k+1]) * ∂ₜp⁺) / Δp

        horizontal = u[i, j, k] * Πˣ + v[i, j, k] * Πʸ
        vertical = ρw[i, j, k+1] * (Πᶠ[i, j, k+1] - Πᵏ) + ρw[i, j, k] * (Πᵏ - Πᶠ[i, j, k])
        ρ_DΠDt = ρ[i, j, k] * (∂ₜΠ + horizontal) + vertical / Δz

        q = MoistureMassFractions(qᵛ[i, j, k], qˡ[i, j, k], qⁱ[i, j, k])
        𝒲 = expansion_work_coefficient(θ[i, j, k], T[i, j, k], q, κ, constants)
        Gρθ[i, j, k] += 𝒲 * ρ_DΠDt / (κ * Πᵏ)
    end
end

AtmosphereModels.compute_dynamics_tendency!(model::MoistSpectralHydrostaticModel) =
    add_moist_spectral_tendencies!(model, model.dynamics.horizontal_operator.transform)

function add_moist_spectral_tendencies!(model, transform)
    grid = model.grid
    arch = grid.architecture
    dynamics = model.dynamics
    op = dynamics.horizontal_operator
    G = op.grid_scratch
    Gⁿ = model.timestepper.Gⁿ
    u, v, _ = model.velocities
    θ = flux_carried_value(model.formulation)
    Gρχ = Gⁿ[thermodynamic_density_name(model.formulation)]
    θᵨ = dynamics.moisture.density_potential_temperature
    constants = model.thermodynamic_constants
    cᵖᵈ = constants.dry_air.heat_capacity
    g = constants.gravitational_acceleration
    κ = dry_air_gas_constant(constants) / cᵖᵈ
    water = hydrostatic_water_fields(model.microphysics, model.microphysical_fields)

    # The kernel of dry air: the flux divergence is that of the liquid-ice potential temperature,
    # and the potential temperature of its pressure-gradient force is θᵨ
    launch!(arch, grid, :xy, _add_spectral_tendencies!,
            Gⁿ.pˢ, Gρχ, Gⁿ.u, Gⁿ.v, grid, u, v, θᵨ,
            grid_data(G.ζ), op.coriolis_parameter, grid_data(G.D), grid_data(G.Fθ),
            grid_data(G.Eˣ), grid_data(G.Eʸ), grid_data(G.Πˣ), grid_data(G.Πʸ), cᵖᵈ, g)

    add_spectral_scalar_transport!(model)

    launch!(arch, grid, :xyz, _add_spectral_expansion_work!,
            Gρχ, grid, dynamics.density, u, v, dynamics.vertical_mass_flux,
            dynamics.exner_function, dynamics.interface_exner_function, dynamics.moisture.interface_pressure,
            dynamics.surface_pressure_coefficient, Gⁿ.pˢ, θ, model.temperature, water.qᵛ, water.qˡ, water.qⁱ,
            (grid_data(G.Πˣ), grid_data(G.Πʸ)), constants, κ)

    # As `MoistHydrostaticModel`: a time stepper that transports the scalars itself takes the
    # transport out of their tendencies, then the microphysics of the stages
    leave_scalar_transport_to_stages!(model.timestepper, model)
    add_stage_microphysics!(model.microphysics, model)

    return nothing
end

# Internal prototyping switch (not public API), to be set before the first time step. What the microphysics
# scheme does in the stages, through the interface of `AtmosphereModel`: `:all`, the sedimentation of its
# condensate and its sources; `:sedimentation`, the fall alone (no conversion, evaporation or melting);
# `:none`, nothing, so that the dynamics carries a state of water that no process changes. The diagnosis
# of the state, and with it the adjustment to saturation of a scheme that adjusts, is not part of this.
const STAGE_MICROPHYSICS = Ref(:all)

function add_stage_microphysics!(microphysics, model)
    mode = STAGE_MICROPHYSICS[]
    requires_pressure_level_grid(microphysics) || return nothing
    mode === :none && return nothing

    # The fall is in the stages that are convex combinations of forward steps (design/mis_sedimentation.md)
    if sedimentation_in_stages(model.timestepper)
        add_sedimentation_tendencies!(model)
        add_passive_sedimentation_tendencies!(model)
    end

    mode === :all && AtmosphereModels.compute_microphysical_tendencies!(microphysics, model)

    return nothing
end

# The fall of the condensate over a whole time step, for a time stepper that does not have it in its
# stages: after the dynamics of the step, from its diagnosed state, and before the end of the
# microphysics update takes the fallout out of the column
function sediment_stage_fallout!(model, Δt)
    requires_pressure_level_grid(model.microphysics) || return nothing
    STAGE_MICROPHYSICS[] === :none && return nothing
    sedimentation_in_stages(model.timestepper) || sediment_over_time_step!(model, Δt)
    return nothing
end

#####
##### Momentum advection on the column grid: the horizontal advection and its metric terms are in the
##### spectral vector-invariant tendency; Breeze keeps the vertical advection by the mass flux of continuity.
#####

const ColumnGrid = OrthogonalSphericalShellGrid{<:Any, Flat, Flat, Bounded}

# The velocities of the column grid are geographic (eastward and northward): `set!` must not rotate
# them, which would read the latitude of neighbouring columns of an N × 1 array out of bounds
Oceananigans.Models.HydrostaticFreeSurfaceModels.intrinsic_coordinate_grid(::ColumnGrid) = false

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
@inline layer_pressure_thickness(i, j, k, A, B, pˢ) = layer_pressure_thickness(i, j, k, A, B, @inbounds pˢ[i, j, 1])
@inline layer_pressure_thickness(i, j, k, A, B, pˢ::Number) =
    @inbounds (A[i, j, k] - A[i, j, k+1]) + (B[i, j, k] - B[i, j, k+1]) * pˢ

@kernel function _divide_by_layer_density!(θ, grid, ρθ, A, B, pˢ, g)
    i, j, k = @index(Global, NTuple)
    @inbounds θ[i, k] = ρθ[i, j, k] * g * Δzᶜᶜᶜ(i, j, k, grid) / layer_pressure_thickness(i, j, k, A, B, pˢ)
end

@kernel function _multiply_by_layer_density!(ρθ, grid, θ, A, B, pˢ, g)
    i, j, k = @index(Global, NTuple)
    @inbounds ρθ[i, j, k] = θ[i, k] * layer_pressure_thickness(i, j, k, A, B, pˢ) / (g * Δzᶜᶜᶜ(i, j, k, grid))
end

@kernel function _keep_layer_mass!(ρc, A, B, pˢ, pˢ⁻)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        Δp⁻ = (A[i, j, k] - A[i, j, k+1]) + (B[i, j, k] - B[i, j, k+1]) * pˢ⁻[i, 1]
        ρc[i, j, k] *= Δp⁻ / layer_pressure_thickness(i, j, k, A, B, pˢ)
    end
end

# The densities whose mass per unit area the projection of the surface pressure keeps: every transported
# density (the water, the other moments of the microphysics and the tracers), which is neither
# transformed nor damped
function projected_mass_densities(model)
    PROJECTION_KEEPS_WATER_MASS[] || return ()
    prognostic = Oceananigans.prognostic_fields(model)
    return map(name -> prognostic[name], transported_scalar_names(model))
end

# Of those, the masses of water, and the densities that are carried per unit of dry air (the other
# moments of the microphysics and the tracers). The projection changes the mass of a layer without a
# flux, at fixed masses of water: what it adds or takes is dry air, and what the dry air holds per
# unit mass stays. A density carried by the dry air therefore follows the mass of the dry air of its
# layer, and one that is uniform per unit of dry air stays so where precipitation has left the last
# degree in the surface pressure. Without water the dry air is the mass of the layer, and its
# densities are kept as the water is.
projected_water_densities(model) = ()
projected_dry_air_densities(model) = ()

function projected_water_densities(model::MoistSpectralHydrostaticModel)
    PROJECTION_KEEPS_WATER_MASS[] || return ()
    prognostic = Oceananigans.prognostic_fields(model)
    return map(name -> prognostic[name], water_mass_names(model))
end

function projected_dry_air_densities(model::MoistSpectralHydrostaticModel)
    PROJECTION_KEEPS_WATER_MASS[] || return ()
    prognostic = Oceananigans.prognostic_fields(model)
    names = filter(name -> name ∉ water_mass_names(model), transported_scalar_names(model))
    return map(name -> prognostic[name], names)
end

@inline water_sum(i, j, k, ::Tuple{}) = false
@inline water_sum(i, j, k, ρqˣ::Tuple) = @inbounds first(ρqˣ)[i, j, k] + water_sum(i, j, k, Base.tail(ρqˣ))

# ρc follows the dry air of its layer: its mass per unit area is multiplied by that of the dry air after
# the projection over that before it, (Δp - g W) / (Δp⁻ - g W), with W the mass of the water of the
# layer, which the projection keeps (`ρqˣ` is the water before the projection).
#
# The masses are those of the surface pressure before the projection. On the σ grid a density is a mass
# per unit of the coordinate, W = ρqᵗ Δz. On a pressure-level grid (`rediagnosed`) a density is read
# with the depth Δp / (g ρ) of the current surface pressure, and the kernel runs after the projection:
# the water before it is W = ρqᵗ Δz Δp⁻ / Δp. With the depth of the projected surface pressure
# instead, W was off by Δp / Δp⁻ and the ratio by q (δp / p)² in every layer whose mass the
# projection changes, always of one sign: 5e-14 per step in the lowest layer of the columns where
# rain leaves the last degree in the surface pressure. `update_state!` will then carry ρc at a fixed
# specific value to the density of the new surface pressure: the factor Δp⁻ / Δp is taken here.
@kernel function _follow_dry_air!(ρc, grid, ρqˣ, A, B, pˢ, pˢ⁻, g, rediagnosed)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        Δp⁻ = (A[i, j, k] - A[i, j, k+1]) + (B[i, j, k] - B[i, j, k+1]) * pˢ⁻[i, 1]
        Δp = layer_pressure_thickness(i, j, k, A, B, pˢ)
        kept = ifelse(rediagnosed, Δp⁻ / Δp, one(Δp))
        gW = water_sum(i, j, k, ρqˣ) * g * Δzᶜᶜᶜ(i, j, k, grid) * kept
        ρc[i, j, k] *= kept * (Δp - gW) / (Δp⁻ - gW)
    end
end

function follow_dry_air!(grid, densities, water, dynamics, pˢ⁻, g)
    rediagnosed = grid isa PressureLevelGrid
    for ρc in densities
        launch!(grid.architecture, grid, :xyz, _follow_dry_air!, ρc, grid, water,
                dynamics.pressure_coefficient, dynamics.surface_pressure_coefficient, dynamics.surface_pressure, pˢ⁻, g, rediagnosed)
    end
    return nothing
end

# Internal prototyping switch (not public API): `false` keeps the mass fractions through the projection
# of the surface pressure instead (on a pressure-level grid)
const PROJECTION_KEEPS_WATER_MASS = Ref(true)

# On the σ grid a density per unit of the coordinate is its mass per unit area, whatever the surface
# pressure. On a pressure-level grid `update_state!` carries the densities at fixed specific values
# with the density of the new surface pressure: scaled here by Δp⁻ / Δp, they keep their mass.
keep_layer_masses!(grid, densities, dynamics, pˢ⁻) = nothing

function keep_layer_masses!(grid::PressureLevelGrid, densities, dynamics, pˢ⁻)
    for ρc in densities
        launch!(grid.architecture, grid, :xyz, _keep_layer_mass!, ρc,
                dynamics.pressure_coefficient, dynamics.surface_pressure_coefficient, dynamics.surface_pressure, pˢ⁻)
    end
    return nothing
end

# The surface pressure on the spherical harmonics below the last degree: at the end of a step, and when
# the surface pressure is set, so that the first step starts from a state that the projection keeps.
# The part of the last degree is taken out of the grid values, which are otherwise left as they are:
# the analysis of a field of the truncation on the octahedral grid is exact to about 1e-11 only, so a
# synthesis of the truncated coefficients would change the mass of every column by that much at every
# step, without a flux, where the dynamics has left nothing to remove.
keep_last_degree!(s) = (s.data .*= (s.spectrum.l_indices .== s.spectrum.lmax); nothing)

function HydrostaticEquations.project_surface_pressure!(op::SpectralHorizontalOperator, dynamics)
    pˢ = dynamics.surface_pressure
    grid_data(op.grid_surface) .= surface(pˢ)
    to_spectral!(op.spectral_surface, op.grid_surface, op)
    keep_last_degree!(op.spectral_surface)
    to_grid!(op.grid_surface, op.spectral_surface, op)
    surface(pˢ) .-= grid_data(op.grid_surface)
    return nothing
end

# Internal prototyping switch (not public API). What the projection filters in moist air: `:buoyancy`, the
# density potential temperature at fixed water; `:thermodynamic`, the specific thermodynamic variable of
# the formulation, as in dry air (a control: where a jump of the water is compensated in the density by a
# jump of that variable, the filter smooths one and not the other, and makes a buoyancy anomaly).
const FILTERED_VARIABLE = Ref(:buoyancy)

filters_buoyancy(model) = false
filters_buoyancy(model::MoistSpectralHydrostaticModel) = FILTERED_VARIABLE[] === :buoyancy

# The filter of moist air (design/moist_dynamics.md §4, rule 4): the water is neither transformed nor
# damped, so the filter must not act on what the water compensates. It smooths the density potential
# temperature θᵨ, which the pressure-gradient force reads, and the thermodynamic variable takes the
# increment through the tangent at fixed water, δχ = δθᵨ / a. The state that the last stage has left is
# diagnosed for it: the temperature and the partition of the water (nothing else reads them before the
# `update_state!` that follows the projection), then θᵨ, a = ∂θᵨ/∂χ, and the content Λq of the water.
#
# The tangent is that of the level, the mean of a = ∂θᵨ/∂χ over its columns. The filter is a diffusion along
# the level: it keeps the integral of what it smooths, and the thermodynamic variable must keep its own,
# which is the enthalpy of the level. With the tangent of each cell it does not: along the adjusted
# partition a cloudy cell has about half the tangent of a clear one, so the cloudy cells, which the filter
# cools, gave twice what the clear cells around them received (2 to 12 W m⁻² lost in the global mean once
# the boundary layer was cloudy, at T63 and a time step of 1200 s). With one tangent per level the
# increments of χ sum as those of θᵨ do; the smoothing of θᵨ in a cell is then a / ā of the filter's.
function diagnose_filtered_buoyancy!(θᵨ, a, Λq, model)
    AtmosphereModels.compute_column_thermodynamic_state!(model)
    field = model.dynamics.moisture.density_potential_temperature
    compute_density_potential_temperature!(field, model)
    grid_data(θᵨ) .= columns(field)
    compute_filter_tangent!(grid_columns(a), grid_columns(Λq), model.formulation, model.microphysics, model)
    replace_by_level_mean!(grid_data(a), model.grid)
    return nothing
end

# The mean of `a` (N × Nz) over the columns of every level, weighted by their areas, in every column
function replace_by_level_mean!(a, grid)
    area = parent(grid.Azᶜᶜᵃ)
    a .= sum(a .* area, dims = 1) ./ sum(area)
    return nothing
end

# ρχ of the filtered state with the layer density of the projected surface pressure pˢ. θᵨ⁺ is the
# filtered θᵨ. Where the projection has changed the mass of a layer, from Δp⁻ to Δp, at fixed masses of
# water, the mass fractions have changed by qˣ (Δp⁻ / Δp - 1), and χ takes the content of that change,
# as for any change of the water alone (§4, rule 3): `content` is 1 then, 0 when the mass fractions are kept.
@kernel function _multiply_filtered_by_layer_density!(ρχ, grid, χ, θᵨ, θᵨ⁺, a, Λq, content, A, B, pˢ, pˢ⁻, g)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        Δp = layer_pressure_thickness(i, j, k, A, B, pˢ)
        Δp⁻ = (A[i, j, k] - A[i, j, k+1]) + (B[i, j, k] - B[i, j, k+1]) * pˢ⁻[i, 1]
        δχ = (θᵨ⁺[i, k] - θᵨ[i, k]) / a[i, k] - content * Λq[i, k] * (Δp⁻ / Δp - 1)
        ρχ[i, j, k] = (χ[i, k] + δχ) * Δp / (g * Δzᶜᶜᶜ(i, j, k, grid))
    end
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
    ρθ = thermodynamic_density(model.formulation)
    buoyancy = filters_buoyancy(model)

    update_damping!(op, Δt)
    d = op.damping

    # Moist air: θᵨ of the new state in Πˣ, its tangent in Πʸ and the content of the water in Eʸ (free
    # scratch until the next tendencies)
    buoyancy && diagnose_filtered_buoyancy!(G.Πˣ, G.Πʸ, G.Eʸ, model)

    # θ of the new state, with the layer density of the surface pressure before its projection
    launch!(arch, grid, :xyz, _divide_by_layer_density!, grid_data(G.work), grid, ρθ, A, B, pˢ, g)

    # Surface pressure. The dynamics leaves it below the last degree (`grid_divergence!`): the projection
    # changes it only where the column physics has changed the mass of a column on the grid, and then
    # the water and the tracers keep their masses per unit area.
    mass_densities = projected_mass_densities(model)
    dry_air_densities = projected_dry_air_densities(model)
    water = projected_water_densities(model)
    pˢ⁻ = view(grid_data(G.Fq), :, 1:1)
    (isempty(mass_densities) && !buoyancy) || (pˢ⁻ .= surface(pˢ))
    HydrostaticEquations.project_surface_pressure!(op, dynamics)
    if isempty(dry_air_densities)
        isempty(mass_densities) || keep_layer_masses!(grid, mass_densities, dynamics, pˢ⁻)
    else
        # What the dry air carries first: it reads the water before the water is scaled
        follow_dry_air!(grid, dry_air_densities, water, dynamics, pˢ⁻, g)
        keep_layer_masses!(grid, water, dynamics, pˢ⁻)
    end

    if buoyancy
        # The density potential temperature, damped; the thermodynamic variable follows at fixed water,
        # then its density with the projected surface pressure
        to_spectral!(S.a, G.Πˣ, op)
        S.a.data .*= d
        truncate_last_degree!(S.a)
        to_grid!(G.Eˣ, S.a, op)
        content = convert(eltype(grid), !isempty(mass_densities))
        launch!(arch, grid, :xyz, _multiply_filtered_by_layer_density!, ρθ, grid, grid_data(G.work),
                grid_data(G.Πˣ), grid_data(G.Eˣ), grid_data(G.Πʸ), grid_data(G.Eʸ), content, A, B, pˢ, pˢ⁻, g)
    else
        # Potential temperature, damped, then its density with the projected surface pressure
        to_spectral!(S.a, G.work, op)
        S.a.data .*= d
        truncate_last_degree!(S.a)
        to_grid!(G.work, S.a, op)
        launch!(arch, grid, :xyz, _multiply_by_layer_density!, ρθ, grid, grid_data(G.work), A, B, pˢ, g)
    end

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

# The end of the step: the water that the stages have left negative is filled, then the projection
function AtmosphereModels.implicit_dynamics_step!(dynamics::SpectralHydrostaticDynamics, model, Δt)
    fill_negative_water!(model)
    spectral_projection!(model, Δt)
    step_vertical_diffusion!(dynamics.vertical_diffusion, model, Δt)
    return nothing
end

include("water_fill.jl")
include("batched_spectral_transform.jl")
include("batched_spectral_dynamics.jl")
include("batched_water_fill.jl")
include("exponential_multirate_infinitesimal_step.jl")
include("batched_exponential_stage.jl")

end # module
