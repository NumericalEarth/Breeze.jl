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

# Whether the scalar is zero in a cell, with a limiter of zero. Nothing crosses a face between two such cells,
# θ (ĉ - c) + c = 0 on either side, whatever the mass flux is.
@inline absent(i, j, k, θ, c) = @inbounds (c[i, j, k] == 0) & (θ[i, j, k] == 0)

# Condensate is absent from most cells; a cell that has none, like the cells before it in x, y and z, reads no mass flux.
@kernel function _compute_scalar_mass_fluxes!(F, grid, advection, M, ρ, w, c)
    i, j, k = @index(Global, NTuple)
    θ = advection.bounds.reconstruction_limiter
    i⁻ = i - (grid isa XFlatGrid ? 0 : 1)
    j⁻ = j - (grid isa YFlatGrid ? 0 : 1)

    if absent(i, j, k, θ, c) & absent(i⁻, j, k, θ, c) & absent(i, j⁻, k, θ, c) & absent(i, j, k - 1, θ, c)
        @inbounds F.x[i, j, k] = F.y[i, j, k] = F.z[i, j, k] = 0
    else
        @inbounds begin
            F.x[i, j, k] = scalar_mass_flux_x(i, j, k, grid, advection, M.x, c)
            F.y[i, j, k] = scalar_mass_flux_y(i, j, k, grid, advection, M.y, c)
            F.z[i, j, k] = scalar_mass_flux_z(i, j, k, grid, advection, ρ, w, c)
        end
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

store_air_mass_fluxes!(stored, grid, M) =
    launch!(architecture(grid), grid, face_parameters(grid), _store_air_mass_fluxes!, stored, M)

function TimeSteppers.face_flux_scalar_tendencies(model, fluxes, storage)
    grid = model.grid
    ρ = total_density(model.dynamics)
    U = transport_velocities(model)
    M = (x = KernelFunctionOperation{Face, Center, Center}(air_mass_flux_x, grid, ρ, U.u),
         y = KernelFunctionOperation{Center, Face, Center}(air_mass_flux_y, grid, ρ, U.v))
    isnothing(storage) && return FaceFluxScalarTendencies(fluxes, M)
    @apply_regionally store_air_mass_fluxes!(storage, grid, M)
    return FaceFluxScalarTendencies(fluxes, storage)
end

# `args` are those of `scalar_tendency`. Other schemes reconstruct only the upwind side in the tendency kernel,
# and gain too little from stored fluxes to pay for the memory traffic.
function AtmosphereModels.launch_scalar_tendency!(build::FaceFluxScalarTendencies, arch, grid, name, Gc, args)
    c, _, _, _, advection, dynamics, _, _, _, velocities, microphysics, microphysical_fields = args

    if advection isa BoundsPreservingWENO && !(c isa ZeroField)
        U = sum_of_velocities(velocities, microphysical_velocities(microphysics, microphysical_fields, name))
        launch_advection_kernel!(arch, grid, face_parameters(grid), (Face(), Face(), Face()), advection,
                                 _compute_scalar_mass_fluxes!, build.fluxes, advection, build.air_mass_fluxes,
                                 total_density(dynamics), U.w, c)
        args = Base.setindex(args, build.fluxes, 5)
    end

    launch_with_workgroup!(advection_workgroup(grid), arch, grid, :xyz, add_scalar_tendency!, Gc, grid, args)
    return nothing
end

#####
##### The limiter, from one evaluation of the smoothness indicators for the two edge values of a cell
#####
# TODO: this belongs in Oceananigans: `edge_deviations` with the WENO interpolants, and the body of the kernel in
# `bounds_preserving_limiter`, which divides exactly, twice per edge value and for θ, and takes the absolute
# distance to a bound, so that a cell that rounding has put outside its bounds is given room to move further out.

# The deviations from c₃ of the WENO5-Z values at the lower and the upper edge of the middle cell of five. The stencil
# of the lower edge is the mirror image of that of the upper edge, and the two share the smoothness indicators.
@inline function edge_deviations(scheme::WENO{3, FT, WCT}, c₁, c₂, c₃, c₄, c₅) where {FT, WCT}
    δ = (c₂ - c₁, c₃ - c₂, c₄ - c₃, c₅ - c₄)
    β = beta_loop(scheme, δ)
    τ = global_smoothness_indicator(Val(3), β)
    ϵ = zweno_regularization(scheme, τ)
    t = map(βₛ -> zweno_ratio_term(newton_div(WCT, τ, βₛ + ϵ)), β)
    C = (C★(scheme, Val(0)), C★(scheme, Val(1)), C★(scheme, Val(2)))
    α⁺, α⁻ = C .* t, C .* reverse(t)
    e⁺ = weno_reconstruction(scheme, zero(c₃), δ, α⁺) * weight_normalization(scheme, α⁺)
    e⁻ = weno_reconstruction(scheme, zero(c₃), .-reverse(δ), α⁻) * weight_normalization(scheme, α⁻)
    return e⁻, e⁺
end

# The extrema of the deviations from cᵢ of the edge values and of the remainder p̃ = cᵢ - κ (e⁻ + e⁺), with one more
# direction, of unit offsets (a, b, d), taken in. They stay as they are where the scalar varies too little for the
# direction to matter: with r the largest |c - cᵢ| over the two cells on either side, the third-order candidates of
# WENO5 lie within 3r/2 of cᵢ, hence the edge values, which are convex combinations of them, and p̃ lies within 2κ
# times as far. The margin covers the rounding of the reconstructions and the ε₂ of the limiter.
@inline function deviation_extrema(i, j, k, (a, b, d), scheme, c, cᵢ, lo, hi, κ)
    @inbounds c₁, c₂, c₄, c₅ = c[i - 2a, j - 2b, k - 2d], c[i - a, j - b, k - d], c[i + a, j + b, k + d], c[i + 2a, j + 2b, k + 2d]
    r = max(abs(c₁ - cᵢ), abs(c₂ - cᵢ), abs(c₄ - cᵢ), abs(c₅ - cᵢ))
    margin = 8 * max(1, 2κ) * r / 5 + 32 * eps(cᵢ) + 2 * convert(typeof(cᵢ), _ε₂)
    (cᵢ - scheme.bounds.minimum_value > margin) & (scheme.bounds.maximum_value - cᵢ > margin) && return lo, hi
    e⁻, e⁺ = edge_deviations(scheme, c₁, c₂, cᵢ, c₄, c₅)
    p̃ = -κ * (e⁻ + e⁺)
    return min(lo, e⁻, e⁺, p̃), max(hi, e⁻, e⁺, p̃)
end

# Next to the end of a bounded direction the stencils are extrapolated: Oceananigans' reconstructions
@inline function deviation_extrema(reconstruction_extrema, i, j, k, grid, scheme, c, cᵢ, lo, hi, ω̂₁)
    m, M = reconstruction_extrema(i, j, k, grid, scheme, c, cᵢ, cᵢ, ω̂₁)
    return min(lo, m - cᵢ), max(hi, M - cᵢ)
end

# In a launch over the interior this is known to the compiler, which then leaves the code for walls out
@inline whole_stencils(scheme, i, N, periodic) =
    scheme.boundary_extrapolation isa WholeStencils || periodic | ((4 ≤ i) & (i ≤ N - 3))

@kernel function _compute_limiter_where_needed!(θ, grid, scheme, c, periodic, offsets)
    i, j, k = @index(Global, NTuple)
    cᵢ = @inbounds c[i, j, k]
    cᵐⁱⁿ, cᵐᵃˣ, ω̂₁ = scheme.bounds.minimum_value, scheme.bounds.maximum_value, scheme.bounds.maximum_cfl

    if (cᵢ ≤ cᵐⁱⁿ) | (cᵢ ≥ cᵐᵃˣ) # no room on one side, as with max(distance, 0), whatever the reconstructions are
        @inbounds θ[i, j, k] = 0
    else
        κ = ω̂₁ / (1 - 2ω̂₁)
        lo = hi = zero(cᵢ)
        if whole_stencils(scheme, i, grid.Nx, periodic[1])
            lo, hi = deviation_extrema(i, j, k, (offsets[1], 0, 0), scheme, c, cᵢ, lo, hi, κ)
        else
            lo, hi = deviation_extrema(reconstruction_extrema_x, i, j, k, grid, scheme, c, cᵢ, lo, hi, ω̂₁)
        end
        if whole_stencils(scheme, j, grid.Ny, periodic[2])
            lo, hi = deviation_extrema(i, j, k, (0, offsets[2], 0), scheme, c, cᵢ, lo, hi, κ)
        else
            lo, hi = deviation_extrema(reconstruction_extrema_y, i, j, k, grid, scheme, c, cᵢ, lo, hi, ω̂₁)
        end
        if whole_stencils(scheme, k, grid.Nz, periodic[3])
            lo, hi = deviation_extrema(i, j, k, (0, 0, offsets[3]), scheme, c, cᵢ, lo, hi, κ)
        else
            lo, hi = deviation_extrema(reconstruction_extrema_z, i, j, k, grid, scheme, c, cᵢ, lo, hi, ω̂₁)
        end
        @inbounds θ[i, j, k] = limiter(scheme, cᵐᵃˣ - cᵢ, cᵢ - cᵐⁱⁿ, lo, hi)
    end
end

# The largest θ ≤ 1 that keeps θ times the deviations `lo` ≤ 0 ≤ `hi` within the distances to the bounds. The
# approximate reciprocal is within two units in the last place, and the factor keeps θ below the exact quotient.
@inline function limiter(::WENO{3, FT, WCT}, above, below, lo, hi) where {FT, WCT}
    ε₂ = convert(typeof(lo), _ε₂)
    down = 1 - 4 * eps(typeof(lo))
    return min(above * newton_div(WCT, down, hi + ε₂), below * newton_div(WCT, down, ε₂ - lo), 1)
end

# As Oceananigans' method for a grid, which immersed boundaries and a traced kernel, which takes no data-dependent
# branch, keep. A Flat direction counts as periodic with no offset: its edge values are those of the cell.
function OceananigansAdvection.update_bounds_preserving_limiter!(scheme::WENO{3, <:Any, <:Any, <:Any, <:BoundsPreservation{<:Any, Nothing}},
                                                                 model::AtmosphereModel, c)
    isnothing(c) && return nothing
    grid = model.grid
    arch = architecture(grid)
    grid isa AbstractUnderlyingGrid && !(child_architecture(arch) isa ReactantState) ||
        return update_bounds_preserving_limiter!(scheme, grid, c, nothing, nothing)

    θ = scheme.bounds.reconstruction_limiter
    periodic = map(T -> T <: Union{Periodic, Flat}, topology(grid))
    offsets = map(T -> Int(T !== Flat), topology(grid))
    launch_advection_kernel!(arch, grid, horizontally_extended_interior_kernel_parameters(grid), (Center(), Center(), Center()),
                             scheme, _compute_limiter_where_needed!, θ, scheme, c, periodic, offsets; workgroup=nothing)
    fill_bottom_and_top_halo!(θ.data, θ.boundary_conditions, θ.indices, (Center(), Center(), Center()), grid)
    return nothing
end
