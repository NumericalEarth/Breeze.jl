#####
##### The operator
#####

struct SpectralHorizontalOperator{T, G2, C, Z, DF, FT, WF, IA}
    transform :: T              # `BatchedSpectralTransform`
    grid_surface :: G2          # N × 1 scratch: the correction of the surface pressure of a stage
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
end

Adapt.adapt_structure(to, ::SpectralHorizontalOperator) = nothing

Base.summary(::SpectralHorizontalOperator) = "SpectralHorizontalOperator"

const ΩEarth = 7.292e-5

# The widest pass of the dynamics: the eight fields of the horizontal derivatives and the two components of
# the flux of every transported density, and a surface field
batched_transform_columns(Nz, nscalars = 0) = (8 + 2nscalars) * Nz + 1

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
    transform = BatchedSpectralTransform(arch, FT, grid.conformal_mapping, batched_transform_columns(Nz); radius = grid.radius)

    cpu_grid = on_architecture(CPU(), grid)
    φ = [cpu_grid.φᶜᶜᵃ[i, 1] for i in 1:N, _ in 1:1]
    coslat = on_architecture(arch, FT.(cosd.(φ)))
    f = on_architecture(arch, FT.(2ΩEarth .* sind.(φ)))
    Δz = on_architecture(arch, FT[Δzᶜᶜᶜ(1, 1, k, cpu_grid) for _ in 1:1, k in 1:Nz])

    damping = on_architecture(arch, ones(FT, transform.nharmonics, 1))

    return SpectralHorizontalOperator(transform, on_architecture(arch, zeros(FT, N, 1)),
                                      coslat, f, Δz, damping, convert(FT, grid.radius),
                                      convert(FT, something(discretization.hyperdiffusion_time_scale,
                                                            HydrostaticEquations.default_hyperdiffusion_time_scale(grid.conformal_mapping.truncation))),
                                      discretization.hyperdiffusion_order,
                                      Ref(zero(FT)), transform.lmax,
                                      WaterFill(arch, speedy_spectral_grid(CPU(), Float64, grid.conformal_mapping, Nz).grid),
                                      ImplicitVerticalAdvection(arch, FT, N, Nz))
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
