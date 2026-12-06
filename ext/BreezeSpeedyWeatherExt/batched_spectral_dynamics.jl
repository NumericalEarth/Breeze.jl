#####
##### The spectral horizontal operator with the batched transform: every field and layer of a pass in
##### one analysis and one synthesis, and the grid-point and spectral work of a pass in one kernel each.
#####
##### Columns of a pass: field f of layer k is column (f - 1) Nz + k, and a surface field follows the
##### layered ones.
#####

using Breeze.PressureLevelDiscretization: layer_mass_tendency

const BatchedOperator = SpectralHorizontalOperator{<:BatchedSpectralTransform}

# The widest pass: the eight fields of the horizontal derivatives
batched_transform_columns(Nz) = 8Nz + 1

mass_flux_divergence(op) = grid_data(op.grid_scratch.D)
mass_flux_divergence(op::BatchedOperator) = (Nz = length(op.layer_thickness); view(op.transform.derivatives, :, Nz+1:2Nz))

#####
##### The spectral horizontal derivatives of the current state
#####

# The mass of a layer per unit area that the mass flux carries, the weight of the flux of potential
# temperature, and the depth that its divergence is per unit of: on the σ grid ρ Δz, ρ and 1, on a
# pressure-level grid the layer mass Δp / g, twice, and the depth of the cell (see `compute_flux_divergences!`)
@inline flux_layer_mass(i, j, k, grid, ρ, Δz, A, B, pˢ, g) = @inbounds ρ[i, j, k] * Δz[1, k]
@inline flux_layer_mass(i, j, k, grid::PressureLevelGrid, ρ, Δz, A, B, pˢ, g) = layer_pressure_thickness(i, j, k, A, B, pˢ) / g
@inline scalar_flux_weight(i, j, k, grid, ρ, A, B, pˢ, g) = @inbounds ρ[i, j, k]
@inline scalar_flux_weight(i, j, k, grid::PressureLevelGrid, ρ, A, B, pˢ, g) = layer_pressure_thickness(i, j, k, A, B, pˢ) / g
@inline flux_divergence_depth(i, j, k, grid) = one(eltype(grid))
@inline flux_divergence_depth(i, j, k, grid::PressureLevelGrid) = Δzᶜᶜᶜ(i, j, k, grid)

@kernel function _pack_derivative_fields!(F, grid, u, v, ρ, θ, Φ, Π, coslat, Δz, A, B, pˢ, g)
    i, j, k = @index(Global, NTuple)
    Nz = size(grid, 3)
    @inbounds begin
        c = coslat[i, 1]
        uᵢ = u[i, j, k]
        vᵢ = v[i, j, k]
        m = flux_layer_mass(i, j, k, grid, ρ, Δz, A, B, pˢ, g)
        mθ = scalar_flux_weight(i, j, k, grid, ρ, A, B, pˢ, g) * θ[i, j, k]
        F[i, k] = uᵢ / c
        F[i, Nz + k] = vᵢ / c
        F[i, 2Nz + k] = m * uᵢ / c
        F[i, 3Nz + k] = m * vᵢ / c
        F[i, 4Nz + k] = mθ * uᵢ / c
        F[i, 5Nz + k] = mθ * vᵢ / c
        F[i, 6Nz + k] = (uᵢ^2 + vᵢ^2) / 2 + Φ[i, j, k]
        F[i, 7Nz + k] = Π[i, j, k]
    end
end

# From the coefficients of u/c, v/c, the two fluxes over c, K + Φ and Π: those of ζ, D, ∇·(ρθ𝐕),
# ∇(K + Φ) and ∇Π (the gradients times cos φ)
@kernel inbounds = true function _spectral_derivatives!(W, S, G, degrees, orders, lmax, nharmonics, Nz, radius⁻¹)
    lm, k = @index(Global, NTuple)
    W[lm, k] = spectral_curl(S, S, lm, k, Nz + k, G, nharmonics) * radius⁻¹
    W[lm, Nz + k] = spectral_divergence(S, S, lm, 2Nz + k, 3Nz + k, G, nharmonics) * radius⁻¹
    W[lm, 2Nz + k] = spectral_divergence(S, S, lm, 4Nz + k, 5Nz + k, G, nharmonics) * radius⁻¹
    Eˣ, Eʸ = spectral_gradient(S, lm, 6Nz + k, G, degrees, orders, lmax, nharmonics)
    W[lm, 3Nz + k] = Eˣ * radius⁻¹
    W[lm, 4Nz + k] = Eʸ * radius⁻¹
    Πˣ, Πʸ = spectral_gradient(S, lm, 7Nz + k, G, degrees, orders, lmax, nharmonics)
    W[lm, 5Nz + k] = Πˣ * radius⁻¹
    W[lm, 6Nz + k] = Πʸ * radius⁻¹
end

function compute_spectral_derivatives!(model, T::BatchedSpectralTransform)
    grid = model.grid
    arch = grid.architecture
    dynamics = model.dynamics
    op = dynamics.horizontal_operator
    Nz = size(grid, 3)
    u, v, _ = model.velocities
    g = model.thermodynamic_constants.gravitational_acceleration

    launch!(arch, grid, :xyz, _pack_derivative_fields!, T.grid, grid, u, v, dynamics.density,
            model.formulation.potential_temperature, dynamics.geopotential, dynamics.exner_function,
            op.coslat, op.layer_thickness, dynamics.pressure_coefficient, dynamics.surface_pressure_coefficient,
            dynamics.surface_pressure, g)

    analysis!(T.spectral, T.grid, T, arch, 8Nz)

    launch_transform_kernel!(arch, _spectral_derivatives!, (T.nharmonics, Nz), T.spectral_work, T.spectral,
                             T.gradients, T.degrees, T.orders, T.lmax, T.nharmonics, Nz, inv(T.radius))

    synthesis!(T.derivatives, T.spectral_work, T, arch, 7Nz)

    return nothing
end

@kernel function _add_batched_spectral_tendencies!(Gpˢ, Gρθ, Gu, Gv, grid, u, v, θ, D, f, coslat⁻¹, cᵖᵈ, g)
    i, j = @index(Global, NTuple)
    Nz = size(grid, 3)

    ΣD = zero(grid)
    @inbounds begin
        c⁻¹ = coslat⁻¹[i, 1]
        for k in 1:Nz
            ΣD += D[i, Nz + k]
            ζᵃ = D[i, k] + f[i, 1]
            cᵖθ = cᵖᵈ * θ[i, j, k]
            Gρθ[i, j, k] -= D[i, 2Nz + k] / flux_divergence_depth(i, j, k, grid)
            Gu[i, j, k] += ζᵃ * v[i, j, k] - D[i, 3Nz + k] * c⁻¹ - cᵖθ * (D[i, 5Nz + k] * c⁻¹)
            Gv[i, j, k] += - ζᵃ * u[i, j, k] - D[i, 4Nz + k] * c⁻¹ - cᵖθ * (D[i, 6Nz + k] * c⁻¹)
        end

        Gpˢ[i, j, 1] = - g * ΣD
    end
end

function add_spectral_tendencies!(model, T::BatchedSpectralTransform)
    grid = model.grid
    op = model.dynamics.horizontal_operator
    Gⁿ = model.timestepper.Gⁿ
    u, v, _ = model.velocities
    θ = model.formulation.potential_temperature
    cᵖᵈ = model.thermodynamic_constants.dry_air.heat_capacity
    g = model.thermodynamic_constants.gravitational_acceleration

    launch!(grid.architecture, grid, :xy, _add_batched_spectral_tendencies!,
            Gⁿ.pˢ, Gⁿ.ρθ, Gⁿ.u, Gⁿ.v, grid, u, v, θ, T.derivatives, op.coriolis_parameter, T.coslat⁻¹, cᵖᵈ, g)

    return nothing
end

#####
##### End of step: projection on the spherical harmonics with an implicit hyperdiffusion
#####

@inline hybrid_pressure_thickness(i, j, k, A, B, pˢ::Number) =
    @inbounds (A[i, j, k] - A[i, j, k+1]) + (B[i, j, k] - B[i, j, k+1]) * pˢ

# θ of the new state, with the layer density of the surface pressure before its projection, u/c, v/c and pˢ
@kernel function _pack_projection_fields!(F, grid, ρθ, u, v, pˢ, coslat, A, B, g)
    i, j, k = @index(Global, NTuple)
    Nz = size(grid, 3)
    @inbounds begin
        c = coslat[i, 1]
        F[i, k] = ρθ[i, j, k] * g * Δzᶜᶜᶜ(i, j, k, grid) / layer_pressure_thickness(i, j, k, A, B, pˢ)
        F[i, Nz + k] = u[i, j, k] / c
        F[i, 2Nz + k] = v[i, j, k] / c
        if k == 1
            F[i, 3Nz + 1] = pˢ[i, j, 1]
        end
    end
end

# In place: θ damped and kept below the last degree, and pˢ kept below the last degree; in W the
# damped vorticity and divergence
@kernel inbounds = true function _damp_spectral_state!(W, S, damping, G, degrees, lmax, nharmonics, Nz, radius⁻¹)
    lm, k = @index(Global, NTuple)
    d = damping[lm, 1]
    below_last_degree = degrees[lm] < lmax
    S[lm, k] = ifelse(below_last_degree, S[lm, k] * d, zero(eltype(S)))
    W[lm, Nz + k] = spectral_curl(S, S, lm, Nz + k, 2Nz + k, G, nharmonics) * radius⁻¹ * d
    W[lm, 2Nz + k] = spectral_divergence(S, S, lm, Nz + k, 2Nz + k, G, nharmonics) * radius⁻¹ * d
    if k == 1
        S[lm, 3Nz + 1] = ifelse(below_last_degree, S[lm, 3Nz + 1], zero(eltype(S)))
    end
end

@kernel inbounds = true function _velocity_from_damped_vorticity_divergence!(S, W, G, degrees, lmax, nharmonics, Nz, radius)
    lm, k = @index(Global, NTuple)
    lm⁻ = previous_harmonic(lm, nharmonics)
    lm⁺ = next_harmonic(lm, nharmonics)
    cζ = Nz + k
    cδ = 2Nz + k
    U, V = velocity_from_vorticity_divergence(W[lm⁻, cζ], W[lm, cζ], W[lm⁺, cζ], W[lm⁻, cδ], W[lm, cδ], W[lm⁺, cδ],
                                              lm, G, degrees, lmax)
    S[lm, Nz + k] = U * radius
    S[lm, 2Nz + k] = V * radius
end

@kernel function _unpack_projected_fields!(ρθ, u, v, pˢ, grid, F, coslat⁻¹, A, B, g)
    i, j, k = @index(Global, NTuple)
    Nz = size(grid, 3)
    @inbounds begin
        c⁻¹ = coslat⁻¹[i, 1]
        pˢ⁺ = F[i, 3Nz + 1]
        ρθ[i, j, k] = F[i, k] * hybrid_pressure_thickness(i, j, k, A, B, pˢ⁺) / (g * Δzᶜᶜᶜ(i, j, k, grid))
        u[i, j, k] = F[i, Nz + k] * c⁻¹
        v[i, j, k] = F[i, 2Nz + k] * c⁻¹
        if k == 1
            pˢ[i, j, 1] = pˢ⁺
        end
    end
end

function spectral_projection!(model, Δt, T::BatchedSpectralTransform)
    op = model.dynamics.horizontal_operator
    grid = model.grid
    arch = grid.architecture
    dynamics = model.dynamics
    Nz = size(grid, 3)
    g = model.thermodynamic_constants.gravitational_acceleration
    A = dynamics.pressure_coefficient
    B = dynamics.surface_pressure_coefficient
    pˢ = dynamics.surface_pressure
    ρθ = model.formulation.potential_temperature_density
    u, v, _ = model.velocities

    update_damping!(op, Δt)

    launch!(arch, grid, :xyz, _pack_projection_fields!, T.grid, grid, ρθ, u, v, pˢ, op.coslat, A, B, g)
    analysis!(T.spectral, T.grid, T, arch, 3Nz + 1)
    launch_transform_kernel!(arch, _damp_spectral_state!, (T.nharmonics, Nz), T.spectral_work, T.spectral, op.damping,
                             T.gradients, T.degrees, T.lmax, T.nharmonics, Nz, inv(T.radius))
    launch_transform_kernel!(arch, _velocity_from_damped_vorticity_divergence!, (T.nharmonics, Nz), T.spectral, T.spectral_work,
                             T.gradients, T.degrees, T.lmax, T.nharmonics, Nz, T.radius)
    synthesis!(T.grid, T.spectral, T, arch, 3Nz + 1)
    launch!(arch, grid, :xyz, _unpack_projected_fields!, ρθ, u, v, pˢ, grid, T.grid, T.coslat⁻¹, A, B, g)

    return nothing
end
