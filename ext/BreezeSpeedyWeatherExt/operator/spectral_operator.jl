#####
##### The operator
#####

struct SpectralHorizontalOperator{T, SG, SV, S2, G2, C, Z, DF, FT, WF, IA, TA}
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
    implicit_advection :: IA    # the implicit part of the vertical mass flux (implicit_vertical_advection.jl)
    total_area :: TA            # the sum of the areas of the columns, for the level means of the projection
end

Adapt.adapt_structure(to, ::SpectralHorizontalOperator) = nothing

Base.summary(::SpectralHorizontalOperator) = "SpectralHorizontalOperator"

const ΩEarth = 7.292e-5

# Internal benchmarking switch (not public API): :batched (default; `operator/batched_transform.jl`), or
# SpeedyTransforms' own transforms, field by field: :fft or :matrix
const SPECTRAL_TRANSFORM = Ref(:batched)

function spectral_transform(spectral_grid, kind::Symbol, arch, grid)
    kind === :batched && return BatchedSpectralTransform(arch, eltype(grid), grid.conformal_mapping,
                                                         batched_transform_columns(size(grid, 3)); radius = grid.radius,
                                                         for_spectral_grid = spectral_grid)
    kind === :matrix && return SpeedyWeather.MatrixSpectralTransform(spectral_grid)
    kind === :fft && return SpeedyTransforms.SpectralTransform(spectral_grid)
    throw(ArgumentError("SPECTRAL_TRANSFORM must be :batched, :fft or :matrix, got :$kind"))
end

# The default of `hyperdiffusion_time_scale` (the docstring is with the function, in `HydrostaticEquations`)
HydrostaticEquations.default_hyperdiffusion_time_scale(truncation) = 4 * 3600 * (63 / truncation)^1.5

# The grid of `spectral_column_grid`
is_spectral_column_grid(grid) = grid isa OrthogonalSphericalShellGrid && grid.conformal_mapping isa SpectralColumns

# `HydrostaticDynamics` without a discretization is spectral on the grid of `spectral_column_grid`
HydrostaticEquations.default_discretization(grid::OrthogonalSphericalShellGrid) =
    is_spectral_column_grid(grid) ? SpectralTransform() : FiniteVolume()

function HydrostaticEquations.materialize_discretization(discretization::SpectralTransform, grid, dynamics)
    is_spectral_column_grid(grid) ||
        throw(ArgumentError("HydrostaticDynamics(discretization = SpectralTransform()) needs the grid of `spectral_column_grid`."))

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
                                      WaterFill(arch, speedy_spectral_grid(CPU(), Float64, grid.conformal_mapping, Nz).grid),
                                      ImplicitVerticalAdvection(arch, FT, N, Nz), sum(parent(grid.Azᶜᶜᵃ)))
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

# The methods of the moist model are more specific than those of `MoistHydrostaticModel` of
# `HydrostaticEquations` and than the dry ones here
const DrySpectralHydrostaticModel = AtmosphereModel{<:SpectralDynamics{Nothing}}
const MoistSpectralHydrostaticModel = AtmosphereModel{<:SpectralDynamics{<:HydrostaticMoisture}}

# The velocities of the columns are the eastward and northward components: `set!` takes them as they
# are. The rotation into the basis of an `OrthogonalSphericalShellGrid` reads the latitudes of the
# neighbours of a cell, which a list of columns does not have.
function AtmosphereModels.set_geographic_vectors!(model::AtmosphereModel{<:SpectralDynamics}, kw)
    haskey(kw, :u) && set!(model.velocities.u, kw[:u])
    haskey(kw, :v) && set!(model.velocities.v, kw[:v])
    return nothing
end
