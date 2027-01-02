#####
##### The transport of TKE by a velocity of the closure
#####
##### A subgrid distribution may carry its TKE with a vertical velocity wᵉ of its own at the z-faces,
#####
#####     ∂t(ρ e) = ⋯ - ∂z(ρ wᵉ e),
#####
##### which its `tke_transport` component sets: `tke_transport_fields(grid, tke_transport)` holds `wᵉ` among the
##### fields of the subgrid cloud, and `compute_tke_transport_velocity!` sets it once per evaluation of the closure,
##### as the diffusivities are. The velocity must vanish on the bottom, top and immersed faces. A vertically implicit
##### closure takes the whole transport, first-order upwind in backward Euler, in the tridiagonal solve of ρe through
##### the closure-supplied coefficients of the solve (`closure_implicit_upper_diagonal`,
##### `closure_implicit_lower_diagonal` and `closure_implicit_linear_coefficient`); with the flux
#####
#####     Φₖ = Azₖ ρᶠₖ [max(wᵉₖ, 0) eₖ₋₁ + min(wᵉₖ, 0) eₖ],
#####
##### the fluxes telescope, so the column integral of ρe is conserved, and the matrix stays an M-matrix, so a
##### non-negative e stays non-negative for every time step. An explicit closure takes the same upwind flux divergence
##### in the tendency of ρe. Without a `tke_transport` there is no velocity, and the solve and the tendency are unchanged.
#####

tke_transport(::Nothing) = nothing
tke_transport(distribution) = distribution.tke_transport
tke_transport_fields(grid, ::Nothing) = NamedTuple()

compute_tke_transport_velocity!(fields, transport, closure, model) = nothing

# The velocity wᵉ of the subgrid cloud, or `nothing`
@inline tke_transport_velocity(::Nothing) = nothing
@inline tke_transport_velocity(fields::SubgridCloudFields) = cloud_tke_transport_velocity(fields.cloud)
@inline cloud_tke_transport_velocity(cloud::NamedTuple{names}) where names =
    cloud_tke_transport_velocity(Val(:wᵉ ∈ names), cloud)
@inline cloud_tke_transport_velocity(::Val{true}, cloud) = cloud.wᵉ
@inline cloud_tke_transport_velocity(::Val{false}, cloud) = nothing

# The velocity that transports the closure scalar `id`: wᵉ for the TKE, none for the other scalars and for momentum
@inline transport_velocity(closure_fields::TKEClosureFields, ::Nothing) = nothing
@inline transport_velocity(closure_fields::TKEClosureFields, ::Val{id}) where id =
    transport_velocity(Val(keys(closure_fields.tupled_tracer_diffusivities)[id] === TKE_NAME), closure_fields)
@inline transport_velocity(::Val{true}, closure_fields) = tke_transport_velocity(closure_fields.subgrid_cloud)
@inline transport_velocity(::Val{false}, closure_fields) = nothing

#####
##### The coefficients of the implicit solve
#####

const VerticallyImplicitTKEClosure = FlavorOfTKEClosure{<:VerticallyImplicitTimeDiscretization}

@inline AtmosphereModels.closure_implicit_upper_diagonal(i, j, k, grid, ::VerticallyImplicitTKEClosure,
                                                         closure_fields::TKEClosureFields, id, ℓx, ℓy, ℓz, Δt, clock, fields, ρ) =
    upwind_transport_upper_diagonal(i, j, k, grid, transport_velocity(closure_fields, id), Δt, ℓx, ℓy, ℓz, ρ)

@inline AtmosphereModels.closure_implicit_lower_diagonal(i, j, k′, grid, ::VerticallyImplicitTKEClosure,
                                                         closure_fields::TKEClosureFields, id, ℓx, ℓy, ℓz, Δt, clock, fields, ρ) =
    upwind_transport_lower_diagonal(i, j, k′, grid, transport_velocity(closure_fields, id), Δt, ℓx, ℓy, ℓz, ρ)

@inline AtmosphereModels.closure_implicit_linear_coefficient(i, j, k, grid, ::VerticallyImplicitTKEClosure,
                                                             closure_fields::TKEClosureFields, id, ℓx, ℓy, ℓz, Δt, clock, fields, ρ) =
    upwind_transport_linear_coefficient(i, j, k, grid, transport_velocity(closure_fields, id), ℓx, ℓy, ℓz, ρ)

@inline upwind_transport_upper_diagonal(i, j, k, grid, ::Nothing, Δt, ℓx, ℓy, ℓz, ρ) = zero(grid)
@inline upwind_transport_lower_diagonal(i, j, k′, grid, ::Nothing, Δt, ℓx, ℓy, ℓz, ρ) = zero(grid)
@inline upwind_transport_linear_coefficient(i, j, k, grid, ::Nothing, ℓx, ℓy, ℓz, ρ) = zero(grid)

# The coefficient of qₖ₊₁ in row k
@inline function upwind_transport_upper_diagonal(i, j, k, grid, w::AbstractArray, Δt, ℓx, ℓy, ℓz::Center, ρ)
    @inbounds w⁺ = w[i, j, k+1]
    Az⁺ = Az(i, j, k+1, grid, ℓx, ℓy, Face())
    ρᶠ = densityᶜᶜᶠ(i, j, k+1, grid, ρ)
    ρᶜ = densityᶜᶜᶜ(i, j, k+1, grid, ρ)
    V⁻¹ = 1 / volume(i, j, k, grid, ℓx, ℓy, Center())
    return Δt * V⁻¹ * Az⁺ * ρᶠ / ρᶜ * min(w⁺, zero(w⁺))
end

# The coefficient of qₖ′ in row k′ + 1
@inline function upwind_transport_lower_diagonal(i, j, k′, grid, w::AbstractArray, Δt, ℓx, ℓy, ℓz::Center, ρ)
    k = k′ + 1
    @inbounds w⁻ = w[i, j, k]
    Az⁻ = Az(i, j, k, grid, ℓx, ℓy, Face())
    ρᶠ = densityᶜᶜᶠ(i, j, k, grid, ρ)
    ρᶜ = densityᶜᶜᶜ(i, j, k′, grid, ρ)
    V⁻¹ = 1 / volume(i, j, k, grid, ℓx, ℓy, Center())
    return - Δt * V⁻¹ * Az⁻ * ρᶠ / ρᶜ * max(w⁻, zero(w⁻))
end

# λ = -(Φ̂ₖ₊₁ - Φ̂ₖ) / Vₖ with Φ̂ the flux per unit q of the upwind cells, so that the derived diagonal of the solve,
# -Δt λ - du(k) - dl(k - 1), is the outflow of cell k and the fluxes telescope
@inline function upwind_transport_linear_coefficient(i, j, k, grid, w::AbstractArray, ℓx, ℓy, ℓz::Center, ρ)
    @inbounds begin
        w⁺ = w[i, j, k+1]
        w⁻ = w[i, j, k]
    end
    Az⁺ = Az(i, j, k+1, grid, ℓx, ℓy, Face())
    Az⁻ = Az(i, j, k,   grid, ℓx, ℓy, Face())
    ρᶠ⁺ = densityᶜᶜᶠ(i, j, k+1, grid, ρ)
    ρᶠ⁻ = densityᶜᶜᶠ(i, j, k,   grid, ρ)
    ρᶜ = densityᶜᶜᶜ(i, j, k, grid, ρ)
    Φ̂⁺ = Az⁺ * ρᶠ⁺ * (max(w⁺, zero(w⁺)) / ρᶜ + min(w⁺, zero(w⁺)) / densityᶜᶜᶜ(i, j, k+1, grid, ρ))
    Φ̂⁻ = Az⁻ * ρᶠ⁻ * (max(w⁻, zero(w⁻)) / densityᶜᶜᶜ(i, j, k-1, grid, ρ) + min(w⁻, zero(w⁻)) / ρᶜ)

    return - (Φ̂⁺ - Φ̂⁻) / volume(i, j, k, grid, ℓx, ℓy, Center())
end

#####
##### The same transport in the tendency of ρe, for a closure with an explicit time discretization
#####

# The upwind flux of TKE through face k, per unit area. The clamped indices keep the boundary faces, where the
# velocity is zero, from reading halos.
@inline function upwind_tke_fluxᶜᶜᶠ(i, j, k, grid, wᵉ, ρe, ρ)
    k⁻ = max(k - 1, 1)
    k⁺ = min(k, size(grid, 3))
    @inbounds begin
        w = wᵉ[i, j, k]
        e⁻ = ρe[i, j, k⁻] / ρ[i, j, k⁻]
        e⁺ = ρe[i, j, k⁺] / ρ[i, j, k⁺]
        ρᶠ = (ρ[i, j, k⁻] + ρ[i, j, k⁺]) / 2
    end
    return ρᶠ * (max(w, zero(w)) * e⁻ + min(w, zero(w)) * e⁺)
end

@inline explicit_tke_transport(i, j, k, grid, closure, fields, ρe, ρ) = zero(grid)

@inline explicit_tke_transport(i, j, k, grid, ::TKEBasedTurbulenceClosure{<:ExplicitTimeDiscretization},
                               fields::SubgridCloudFields, ρe, ρ) =
    upwind_tke_flux_divergence(i, j, k, grid, tke_transport_velocity(fields), ρe, ρ)

@inline upwind_tke_flux_divergence(i, j, k, grid, ::Nothing, ρe, ρ) = zero(grid)
@inline upwind_tke_flux_divergence(i, j, k, grid, wᵉ, ρe, ρ) =
    - (upwind_tke_fluxᶜᶜᶠ(i, j, k+1, grid, wᵉ, ρe, ρ) - upwind_tke_fluxᶜᶜᶠ(i, j, k, grid, wᵉ, ρe, ρ)) / Δzᶜᶜᶜ(i, j, k, grid)
