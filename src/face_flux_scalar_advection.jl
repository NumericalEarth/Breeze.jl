#####
##### Scalar mass fluxes computed once per face
#####
#
# `div_ρUc` with bounds-preserving WENO reconstructs both sides of both faces of every cell in each direction,
# twelve reconstructions per cell. `_compute_scalar_mass_fluxes!` forms each face's flux once, from the
# reconstruction on its upwind side, three per cell, and the tendency kernel takes the divergence.
# TODO: use `div_Uc` of precomputed fluxes from Oceananigans once CliMA/Oceananigans.jl#6668 is released.

@inline function scalar_mass_flux_x(i, j, k, grid, advection, M, c)
    m = @inbounds M[i, j, k]
    ĉ = biased_interpolate_xᶠᶜᶜ(i, j, k, grid, advection, bias(m), c)
    return m * rescaled_reconstruction(ĉ, ifelse(m > 0, i - 1, i), j, k, grid, advection.bounds.reconstruction_limiter, c)
end

@inline function scalar_mass_flux_y(i, j, k, grid, advection, M, c)
    m = @inbounds M[i, j, k]
    ĉ = biased_interpolate_yᶜᶠᶜ(i, j, k, grid, advection, bias(m), c)
    return m * rescaled_reconstruction(ĉ, i, ifelse(m > 0, j - 1, j), k, grid, advection.bounds.reconstruction_limiter, c)
end

# The vertical velocity includes the scalar's own, and is the explicitly transported fraction
@inline function scalar_mass_flux_z(i, j, k, grid, advection, ρ, w, c)
    m = ℑzᵃᵃᶠ(i, j, k, grid, ρ) * Azᶜᶜᶠ(i, j, k, grid) * @inbounds explicit_vertical_velocity(advection, grid, w)[i, j, k]
    ĉ = biased_interpolate_zᶜᶜᶠ(i, j, k, grid, advection, bias(m), c)
    return m * rescaled_reconstruction(ĉ, i, j, ifelse(m > 0, k - 1, k), grid, advection.bounds.reconstruction_limiter, c)
end

@inline scalar_mass_flux_x(i, j, k, grid::XFlatGrid, advection, M, c) = zero(grid)
@inline scalar_mass_flux_y(i, j, k, grid::YFlatGrid, advection, M, c) = zero(grid)

@kernel function _compute_scalar_mass_fluxes!(F, grid, advection, M, ρ, w, c)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        F.x[i, j, k] = scalar_mass_flux_x(i, j, k, grid, advection, M.x, c)
        F.y[i, j, k] = scalar_mass_flux_y(i, j, k, grid, advection, M.y, c)
        F.z[i, j, k] = scalar_mass_flux_z(i, j, k, grid, advection, ρ, w, c)
    end
end

@inline AtmosphereModels.div_ρUc(i, j, k, grid, F::NamedTuple{(:x, :y, :z)}, ρ, U, c) =
    V⁻¹ᶜᶜᶜ(i, j, k, grid) * (δxᶜᵃᵃ(i, j, k, grid, F.x) + δyᵃᶜᵃ(i, j, k, grid, F.y) + δzᵃᵃᶜ(i, j, k, grid, F.z))

# The horizontal mass fluxes of the air, which the scalars share
@inline air_mass_flux_x(i, j, k, grid, ρ, u) = @inbounds ℑxᶠᵃᵃ(i, j, k, grid, ρ) * Axᶠᶜᶜ(i, j, k, grid) * u[i, j, k]
@inline air_mass_flux_y(i, j, k, grid, ρ, v) = @inbounds ℑyᵃᶠᵃ(i, j, k, grid, ρ) * Ayᶜᶠᶜ(i, j, k, grid) * v[i, j, k]

@kernel function _store_air_mass_fluxes!(stored, M)
    i, j, k = @index(Global, NTuple)
    @inbounds stored.x[i, j, k] = M.x[i, j, k]
    @inbounds stored.y[i, j, k] = M.y[i, j, k]
end

# One more face than cells in every direction that is not Flat
face_parameters(grid) = KernelParameters(size(grid) .+ (topology(grid) .!= Flat), (0, 0, 0))

function TimeSteppers.face_flux_scalar_tendencies(model, fluxes, storage)
    grid = model.grid
    ρ = total_density(model.dynamics)
    U = transport_velocities(model)
    M = (x = KernelFunctionOperation{Face, Center, Center}(air_mass_flux_x, grid, ρ, U.u),
         y = KernelFunctionOperation{Center, Face, Center}(air_mass_flux_y, grid, ρ, U.v))
    isnothing(storage) && return FaceFluxScalarTendencies(fluxes, M)
    launch!(architecture(grid), grid, face_parameters(grid), _store_air_mass_fluxes!, storage, M)
    return FaceFluxScalarTendencies(fluxes, storage)
end

# `args` are those of `scalar_tendency`. Other schemes reconstruct only the upwind side in the tendency kernel,
# and gain too little from stored fluxes to pay for the memory traffic.
function AtmosphereModels.launch_scalar_tendency!(build::FaceFluxScalarTendencies, arch, grid, name, Gc, args)
    c, _, _, _, advection, dynamics, _, _, _, velocities, microphysics, microphysical_fields = args

    if advection isa BoundsPreservingWENO && !(c isa ZeroField)
        U = sum_of_velocities(velocities, microphysical_velocities(microphysics, microphysical_fields, name))
        launch!(arch, grid, face_parameters(grid), _compute_scalar_mass_fluxes!,
                build.fluxes, grid, advection, build.air_mass_fluxes, total_density(dynamics), U.w, c)
        args = Base.setindex(args, build.fluxes, 5)
    end

    launch!(arch, grid, :xyz, add_scalar_tendency!, Gc, grid, args)
    return nothing
end
