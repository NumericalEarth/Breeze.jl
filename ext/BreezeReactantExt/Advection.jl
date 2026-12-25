module Advection

using Adapt: Adapt
using KernelAbstractions: @index, @kernel

using Breeze.Advection: explicit_vertical_velocity, tracer_mass_flux_x, tracer_mass_flux_y, tracer_mass_flux_z
using Breeze.AtmosphereModels: AtmosphereModels, AtmosphereModel, add_scalar_tendency!, compute_scalar_tendency!, scalar_tendency, sedimentation_velocity, total_density,
                               scaled_momentum_flux_Wu, scaled_momentum_flux_Wv, scaled_momentum_flux_Ww,
                               advecting_vertical_velocity, tendency_range, with_prepared_advection
using Breeze.CompressibleEquations: CompressibleEquations, TerrainCompressibleDynamics
using Oceananigans.Advection: BoundsPreservingWENO, LeftBias, RightBias, WENO,
                              U_dot_∇u_metric, U_dot_∇v_metric, U_dot_∇w_metric,
                              _advective_momentum_flux_Uu, _advective_momentum_flux_Uv, _advective_momentum_flux_Uw,
                              _advective_momentum_flux_Vu, _advective_momentum_flux_Vv, _advective_momentum_flux_Vw,
                              biased_interpolate_xᶠᶜᶜ, biased_interpolate_yᶜᶠᶜ, biased_interpolate_zᶜᶜᶠ,
                              explicit_velocity_scaleᶜᶜᶠ, rescaled_reconstruction, upwind_biased_product
using Oceananigans.Architectures: ReactantState, architecture
using Oceananigans.Fields: OneField
using Oceananigans.Grids: AbstractGrid, Face, Flat, topology
using Oceananigans.Operators: Axᶠᶜᶜ, Ayᶜᶠᶜ, Azᶜᶜᶠ, V⁻¹ᶜᶜᶜ, V⁻¹ᶠᶜᶜ, V⁻¹ᶜᶠᶜ, V⁻¹ᶜᶜᶠ, ℑxᶠᵃᵃ, ℑyᵃᶠᵃ, ℑzᵃᵃᶠ,
                              δxᶜᵃᵃ, δxᶠᵃᵃ, δyᵃᶜᵃ, δyᵃᶠᵃ, δzᵃᵃᶜ, δzᵃᵃᶠ
using Oceananigans.Utils: AdaptiveVerticallyImplicitDiscretization, KernelParameters, StaticStridesOffsetArray, SumOfArrays, launch!

#####
##### Advection from stored fluxes
#####
##### A tendency kernel evaluates the flux through every face twice, once for each cell beside it. A compiler does not find
##### the repetition once the kernel is written as operations on shifted arrays. We therefore store the fluxes first.
#####

const ReactantGrid = AbstractGrid{<:Any, <:Any, <:Any, <:Any, <:ReactantState}

struct StoredFluxes{X, Y, Z, S}
    x :: X
    y :: Y
    z :: Z
    scheme :: S
end

Adapt.@adapt_structure StoredFluxes

@kernel function _store_flux!(F, grid, flux, args)
    i, j, k = @index(Global, NTuple)
    @inbounds F[i, j, k] = flux(i, j, k, grid, args...)
end

# The values of `flux(i, j, k, grid, args...)` in `ranges`, in an array like that of `field`. Nothing is stored
# in a `Flat` dimension, whose differences are zero.
stored(::Type{Flat}, args...) = nothing

function stored(dimension, flux, ranges, field, grid, args...)
    F = zero(field.data)
    launch!(architecture(grid), grid, KernelParameters(ranges...), _store_flux!, F, grid, flux, args)
    return F
end

#####
##### Scalars
#####

@inline AtmosphereModels.div_ρUc(i, j, k, grid, F::StoredFluxes, ρ, U, c) =
    V⁻¹ᶜᶜᶜ(i, j, k, grid) * (δxᶜᵃᵃ(i, j, k, grid, F.x) + δyᵃᶜᵃ(i, j, k, grid, F.y) + δzᵃᵃᶜ(i, j, k, grid, F.z))

# The fluxes whose differences are `bounded_tracer_flux_divergence_x`, `_y` and `_z`
@inline function bounded_tracer_mass_flux_x(i, j, k, grid, ρ, advection, u, c, θ=advection.bounds.limiter)
    cᴸ = rescaled_reconstruction(biased_interpolate_xᶠᶜᶜ(i, j, k, grid, advection, LeftBias,  c), i-1, j, k, grid, θ, c)
    cᴿ = rescaled_reconstruction(biased_interpolate_xᶠᶜᶜ(i, j, k, grid, advection, RightBias, c), i,   j, k, grid, θ, c)
    return @inbounds ℑxᶠᵃᵃ(i, j, k, grid, ρ) * Axᶠᶜᶜ(i, j, k, grid) * upwind_biased_product(u[i, j, k], cᴸ, cᴿ)
end

@inline function bounded_tracer_mass_flux_y(i, j, k, grid, ρ, advection, v, c, θ=advection.bounds.limiter)
    cᴸ = rescaled_reconstruction(biased_interpolate_yᶜᶠᶜ(i, j, k, grid, advection, LeftBias,  c), i, j-1, k, grid, θ, c)
    cᴿ = rescaled_reconstruction(biased_interpolate_yᶜᶠᶜ(i, j, k, grid, advection, RightBias, c), i, j,   k, grid, θ, c)
    return @inbounds ℑyᵃᶠᵃ(i, j, k, grid, ρ) * Ayᶜᶠᶜ(i, j, k, grid) * upwind_biased_product(v[i, j, k], cᴸ, cᴿ)
end

@inline function bounded_tracer_mass_flux_z(i, j, k, grid, ρ, advection, w, c, θ=advection.bounds.limiter)
    cᴸ = rescaled_reconstruction(biased_interpolate_zᶜᶜᶠ(i, j, k, grid, advection, LeftBias,  c), i, j, k-1, grid, θ, c)
    cᴿ = rescaled_reconstruction(biased_interpolate_zᶜᶜᶠ(i, j, k, grid, advection, RightBias, c), i, j, k,   grid, θ, c)
    wᵉ = @inbounds explicit_velocity_scaleᶜᶜᶠ(i, j, k, grid, advection, advection.time_discretization, w) * w[i, j, k]
    return ℑzᵃᵃᶠ(i, j, k, grid, ρ) * Azᶜᶜᶠ(i, j, k, grid) * upwind_biased_product(wᵉ, cᴸ, cᴿ)
end

function stored_scalar_fluxes((flux_x, flux_y, flux_z), scheme, grid, ρ, U, c, storage)
    Nx, Ny, Nz = size(grid)
    TX, TY, TZ = topology(grid)
    return StoredFluxes(stored(TX, flux_x, (1:Nx+1, 1:Ny, 1:Nz), storage, grid, ρ, scheme, U.u, c),
                        stored(TY, flux_y, (1:Nx, 1:Ny+1, 1:Nz), storage, grid, ρ, scheme, U.v, c),
                        stored(TZ, flux_z, (1:Nx, 1:Ny, 1:Nz+1), storage, grid, ρ, scheme, U.w, c), scheme)
end

AtmosphereModels.prepare_scalar_advection(scheme::WENO, grid::ReactantGrid, ρ, U, c) =
    stored_scalar_fluxes((tracer_mass_flux_x, tracer_mass_flux_y, tracer_mass_flux_z), scheme, grid, ρ, U, c, c)

function AtmosphereModels.prepare_scalar_advection(scheme::BoundsPreservingWENO, grid::ReactantGrid, ρ, U, c)
    Uᵉ = merge(U, (; w = explicit_vertical_velocity(scheme, grid, U.w)))
    return stored_scalar_fluxes((bounded_tracer_mass_flux_x, bounded_tracer_mass_flux_y, bounded_tracer_mass_flux_z), scheme, grid, ρ, Uᵉ, c, c)
end

#####
##### Bounded scalars that share a scheme, stacked along a fourth dimension: one kernel per direction for all of them
#####

"""The scalar `n` of an array with the scalars along its fourth dimension, indexed like a field."""
struct StackedScalar{T, A} <: AbstractArray{T, 3}
    data :: A
    n :: Int
end

StackedScalar(data, n) = StackedScalar{eltype(data), typeof(data)}(data, n)
Adapt.adapt_structure(to, s::StackedScalar) = StackedScalar(Adapt.adapt(to, s.data), s.n)
Base.size(s::StackedScalar) = size(s.data)[1:3]
Base.axes(s::StackedScalar) = axes(s.data)[1:3]
Base.@propagate_inbounds Base.getindex(s::StackedScalar, i::Int, j::Int, k::Int) = s.data[i, j, k, s.n]

function stack(arrays)
    offsets = map(indices -> first(indices) - 1, axes(first(arrays)))
    return StaticStridesOffsetArray(cat(map(parent, arrays)...; dims=4), offsets..., 0)
end

@kernel function _store_stacked_flux!(F, grid, flux, ρ, scheme, u, c, θ)
    i, j, k, n = @index(Global, NTuple)
    @inbounds F[i, j, k, n] = flux(i, j, k, grid, ρ, scheme, u, StackedScalar(c, n), StackedScalar(θ, n))
end

# The explicit part of the vertical velocity `w` plus the fall velocity of the scalar `n`
@inline transporting_velocity(w, ::Nothing, scheme, grid, n) = explicit_vertical_velocity(scheme, grid, w)
@inline transporting_velocity(w, fall, scheme, grid, n) = explicit_vertical_velocity(scheme, grid, SumOfArrays{2}(w, StackedScalar(fall, n)))

@kernel function _store_stacked_vertical_flux!(F, grid, ρ, scheme, w, c, θ, fall)
    i, j, k, n = @index(Global, NTuple)
    wₙ = transporting_velocity(w, fall, scheme, grid, n)
    @inbounds F[i, j, k, n] = bounded_tracer_mass_flux_z(i, j, k, grid, ρ, scheme, wₙ, StackedScalar(c, n), StackedScalar(θ, n))
end

stored_stack(::Type{Flat}, args...) = nothing

function stored_stack(dimension, kernel, worksize, grid, args, c)
    F = zero(c)
    launch!(architecture(grid), grid, KernelParameters((worksize..., size(c, 4)), (0, 0, 0, 0)), kernel, F, grid, args...)
    return F
end

stacked_fall_velocities(::Tuple{Vararg{Nothing}}) = nothing

function stacked_fall_velocities(fields)
    still = zero(first(filter(!isnothing, fields)).data)
    return stack(map(w -> isnothing(w) ? still : w.data, fields))
end

flux_of_scalar(::Nothing, n) = nothing
flux_of_scalar(F, n) = StackedScalar(F, n)

const CompiledAtmosphere = AtmosphereModel{<:Any, <:Any, <:ReactantState}
const WholeScalarTendency = Union{typeof(compute_scalar_tendency!), typeof(add_scalar_tendency!)}

function AtmosphereModels.prepare_scalar_advections(::WholeScalarTendency, model::CompiledAtmosphere, velocities, scalars)
    advection, grid = model.advection, model.grid
    names = filter(name -> advection[name] isa BoundsPreservingWENO, keys(scalars))
    schemes = map(name -> advection[name], names)
    length(names) > 1 && allequal(typeof, schemes) && allequal(s -> s.bounds.maximum_courant_number, schemes) || return advection

    scheme = first(schemes)
    c = stack(map(name -> scalars[name].data, names))
    θ = stack(map(s -> s.bounds.limiter.data, schemes))
    fall = stacked_fall_velocities(map(name -> sedimentation_velocity(model.microphysics, model.microphysical_fields, Val(name)), names))
    ρ = total_density(model.dynamics)
    (; u, v, w) = velocities
    Nx, Ny, Nz = size(grid)
    TX, TY, TZ = topology(grid)
    x = stored_stack(TX, _store_stacked_flux!, (Nx+1, Ny, Nz), grid, (bounded_tracer_mass_flux_x, ρ, scheme, u, c, θ), c)
    y = stored_stack(TY, _store_stacked_flux!, (Nx, Ny+1, Nz), grid, (bounded_tracer_mass_flux_y, ρ, scheme, v, c, θ), c)
    z = stored_stack(TZ, _store_stacked_vertical_flux!, (Nx, Ny, Nz+1), grid, (ρ, scheme, w, c, θ, fall), c)
    fluxes = ntuple(n -> StoredFluxes(flux_of_scalar(x, n), flux_of_scalar(y, n), flux_of_scalar(z, n), schemes[n]), length(names))
    return merge(advection, NamedTuple{names}(fluxes))
end

# One kernel for the tendencies of all scalars
@inline accumulated(::typeof(compute_scalar_tendency!), G, tendency) = tendency
@inline accumulated(::typeof(add_scalar_tendency!), G, tendency) = G + tendency

@inline store_scalar_tendencies!(i, j, k, grid, ::Tuple{}, ::Tuple{}, common_args, kernel) = nothing

@inline function store_scalar_tendencies!(i, j, k, grid, G, scalar_args, common_args, kernel)
    Gc = first(G)
    @inbounds Gc[i, j, k] = accumulated(kernel, Gc[i, j, k], scalar_tendency(i, j, k, grid, first(scalar_args)..., common_args...))
    return store_scalar_tendencies!(i, j, k, grid, Base.tail(G), Base.tail(scalar_args), common_args, kernel)
end

@kernel function _store_scalar_tendencies!(G, grid, scalar_args, common_args, kernel)
    i, j, k = @index(Global, NTuple)
    store_scalar_tendencies!(i, j, k, grid, G, scalar_args, common_args, kernel)
end

function AtmosphereModels.launch_scalar_tendencies!(kernel::WholeScalarTendency, arch::ReactantState, grid, G, scalar_args, common_args)
    prepared = map(args -> with_prepared_advection(grid, (args..., common_args...))[1:5], scalar_args)
    launch!(arch, grid, :xyz, _store_scalar_tendencies!, G, grid, prepared, common_args, kernel)
    return nothing
end

#####
##### The thermodynamic density over terrain, where the transport of a reference profile is corrected
#####

struct StoredThermodynamicFluxes{F, P, M}
    fluxes :: F
    profile :: P
    mass :: M
end

Adapt.@adapt_structure StoredThermodynamicFluxes

@inline AtmosphereModels.div_ρUc(i, j, k, grid, F::StoredThermodynamicFluxes, ρ, U, c) = AtmosphereModels.div_ρUc(i, j, k, grid, F.fluxes, ρ, U, c)
@inline CompressibleEquations.profile_advection(F::StoredThermodynamicFluxes) = F.profile
@inline CompressibleEquations.mass_advection(F::StoredThermodynamicFluxes) = F.mass

function AtmosphereModels.prepare_thermodynamic_advection(scheme::WENO, grid::ReactantGrid, dynamics::TerrainCompressibleDynamics, ρ, U, c)
    fluxes = AtmosphereModels.prepare_scalar_advection(scheme, grid, ρ, U, c)
    profile = dynamics.reference_potential_temperature
    isnothing(profile) && return fluxes
    mass_flux = (tracer_mass_flux_x, tracer_mass_flux_y, tracer_mass_flux_z)
    return StoredThermodynamicFluxes(fluxes, AtmosphereModels.prepare_scalar_advection(scheme, grid, ρ, U, profile.values),
                                     stored_scalar_fluxes(mass_flux, scheme, grid, ρ, U, OneField(eltype(grid)), c))
end

#####
##### Momentum
#####

const AdaptiveImplicitWENO = WENO{<:Any, <:Any, <:Any, <:AdaptiveVerticallyImplicitDiscretization}

@inline AtmosphereModels.x_momentum_flux_divergence(i, j, k, grid, F::StoredFluxes, momentum, velocities, dynamics) =
    V⁻¹ᶠᶜᶜ(i, j, k, grid) * (δxᶠᵃᵃ(i, j, k, grid, F.x) + δyᵃᶜᵃ(i, j, k, grid, F.y) + δzᵃᵃᶜ(i, j, k, grid, F.z)) +
    U_dot_∇u_metric(i, j, k, grid, F.scheme, momentum, velocities)

@inline AtmosphereModels.y_momentum_flux_divergence(i, j, k, grid, F::StoredFluxes, momentum, velocities, dynamics) =
    V⁻¹ᶜᶠᶜ(i, j, k, grid) * (δxᶜᵃᵃ(i, j, k, grid, F.x) + δyᵃᶠᵃ(i, j, k, grid, F.y) + δzᵃᵃᶜ(i, j, k, grid, F.z)) +
    U_dot_∇v_metric(i, j, k, grid, F.scheme, momentum, velocities)

@inline AtmosphereModels.z_momentum_flux_divergence(i, j, k, grid, F::StoredFluxes, momentum, velocities, dynamics) =
    V⁻¹ᶜᶜᶠ(i, j, k, grid) * (δxᶜᵃᵃ(i, j, k, grid, F.x) + δyᵃᶜᵃ(i, j, k, grid, F.y) + δzᵃᵃᶠ(i, j, k, grid, F.z)) +
    U_dot_∇w_metric(i, j, k, grid, F.scheme, momentum, velocities)

function AtmosphereModels.prepare_momentum_advection(scheme::AdaptiveImplicitWENO, grid::ReactantGrid, model, momentum, dynamics)
    Nx, Ny, Nz = size(grid)
    TX, TY, TZ = topology(grid)
    Iᵘ = tendency_range(Face(), TX(), Nx)
    Jᵛ = tendency_range(Face(), TY(), Ny)

    ρu, ρv, ρw = momentum[1], momentum[2], momentum[3]
    velocities = model.velocities
    (; u, v, w) = velocities
    wᵃ = advecting_vertical_velocity(dynamics, velocities)

    return (u = StoredFluxes(stored(TX, _advective_momentum_flux_Uu, (0:last(Iᵘ), 1:Ny, 1:Nz), u, grid, scheme, ρu, u),
                             stored(TY, _advective_momentum_flux_Vu, (Iᵘ, 1:Ny+1, 1:Nz), u, grid, scheme, ρv, u),
                             stored(TZ, scaled_momentum_flux_Wu, (Iᵘ, 1:Ny, 1:Nz+1), u, grid, scheme, ρw, u, wᵃ), scheme),
            v = StoredFluxes(stored(TX, _advective_momentum_flux_Uv, (1:Nx+1, Jᵛ, 1:Nz), v, grid, scheme, ρu, v),
                             stored(TY, _advective_momentum_flux_Vv, (1:Nx, 0:last(Jᵛ), 1:Nz), v, grid, scheme, ρv, v),
                             stored(TZ, scaled_momentum_flux_Wv, (1:Nx, Jᵛ, 1:Nz+1), v, grid, scheme, ρw, v, wᵃ), scheme),
            w = StoredFluxes(stored(TX, _advective_momentum_flux_Uw, (1:Nx+1, 1:Ny, 1:Nz), w, grid, scheme, ρu, w),
                             stored(TY, _advective_momentum_flux_Vw, (1:Nx, 1:Ny+1, 1:Nz), w, grid, scheme, ρv, w),
                             stored(TZ, scaled_momentum_flux_Ww, (1:Nx, 1:Ny, 0:Nz), w, grid, scheme, ρw, w), scheme))
end

end # module
