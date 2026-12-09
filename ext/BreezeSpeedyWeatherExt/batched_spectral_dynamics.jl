#####
##### The spectral horizontal operator with the batched transform: every field and layer of a pass in
##### one analysis and one synthesis, and the grid-point and spectral work of a pass in one kernel each.
#####
##### Columns of a pass: field f of layer k is column (f - 1) Nz + k, and a surface field follows the
##### layered ones.
#####

using Breeze.PressureLevelDiscretization: layer_mass_tendency

const BatchedOperator = SpectralHorizontalOperator{<:BatchedSpectralTransform}

# The widest pass: the eight fields of the horizontal derivatives and the two components of the flux
# of every transported density, and a surface field
batched_transform_columns(Nz, nscalars = 0) = (8 + 2nscalars) * Nz + 1

# The densities that the mass flux carries (`transported_scalar_names`: the water, the other moments of
# the microphysics, the tracers), in the order of the columns of a pass: the tracers last, since
# `update_state!` holds them as their values per unit mass while the derivatives and the tendencies are built
transported_tracer_names(model) = filter(name -> name ∈ keys(model.tracers), transported_scalar_names(model))
transported_density_names(model) = filter(name -> name ∉ keys(model.tracers), transported_scalar_names(model))
batched_scalar_names(model) = (transported_density_names(model)..., transported_tracer_names(model)...)

# The kernels take the transported densities by groups of `TRANSPORT_GROUP`: the first group with the
# fields of the dynamics, the others in a kernel of their own. The parameters of a GPU kernel are bounded
# (32 KiB with CUDA), and the recursion on the tuple of the fields is compiled statically for short tuples
# only, so the number of densities of the model must not set the size of one kernel
const TRANSPORT_GROUP = 8
first_transport_group(n) = 1:min(TRANSPORT_GROUP, n)
next_transport_groups(n) = [m:min(m + TRANSPORT_GROUP - 1, n) for m in TRANSPORT_GROUP+1:TRANSPORT_GROUP:n]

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

# The components over cos φ of the flux of every transported density, m q 𝐕 with q = ρq / ρ, in the columns
# from `column` on: q times the mass flux, so that the flux of a uniform q is q times the mass flux.
# The densities first, then the tracers, which hold q
@inline pack_transported_fluxes!(F, i, j, k, column, Nz, ::Tuple{}, ::Tuple{}, ρ, mu, mv) = nothing

@inline function pack_transported_fluxes!(F, i, j, k, column, Nz, ::Tuple{}, c::Tuple, ρ, mu, mv)
    @inbounds begin
        q = first(c)[i, j, k]
        F[i, column] = mu * q
        F[i, column + Nz] = mv * q
    end
    return pack_transported_fluxes!(F, i, j, k, column + 2Nz, Nz, (), Base.tail(c), ρ, mu, mv)
end

@inline function pack_transported_fluxes!(F, i, j, k, column, Nz, ρq::Tuple, c::Tuple, ρ, mu, mv)
    @inbounds begin
        q = first(ρq)[i, j, k] / ρ[i, j, k]
        F[i, column] = mu * q
        F[i, column + Nz] = mv * q
    end
    return pack_transported_fluxes!(F, i, j, k, column + 2Nz, Nz, Base.tail(ρq), c, ρ, mu, mv)
end

@kernel function _pack_derivative_fields!(F, grid, u, v, ρ, θ, ρq, tracers, Φ, Π, coslat, Δz, A, B, pˢ, g)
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
        mu = m * uᵢ / c
        mv = m * vᵢ / c
        F[i, 2Nz + k] = mu
        F[i, 3Nz + k] = mv
        F[i, 4Nz + k] = mθ * uᵢ / c
        F[i, 5Nz + k] = mθ * vᵢ / c
        F[i, 6Nz + k] = (uᵢ^2 + vᵢ^2) / 2 + Φ[i, j, k]
        F[i, 7Nz + k] = Π[i, j, k]
        pack_transported_fluxes!(F, i, j, k, 8Nz + k, Nz, ρq, tracers, ρ, mu, mv)
    end
end

# The fluxes of a further group of transported densities, in the columns after `first_column`
@kernel function _pack_transported_fluxes!(F, grid, u, v, ρ, ρq, tracers, coslat, Δz, A, B, pˢ, g, first_column)
    i, j, k = @index(Global, NTuple)
    Nz = size(grid, 3)
    @inbounds begin
        c = coslat[i, 1]
        m = flux_layer_mass(i, j, k, grid, ρ, Δz, A, B, pˢ, g)
        pack_transported_fluxes!(F, i, j, k, first_column + k, Nz, ρq, tracers, ρ, m * u[i, j, k] / c, m * v[i, j, k] / c)
    end
end

# The divergence of a flux, kept below the last degree as the scalars are (see `grid_divergence!`)
@inline function truncated_divergence(S, lm, cu, cv, G, degrees, lmax, nharmonics)
    δ = spectral_divergence(S, S, lm, cu, cv, G, nharmonics)
    return @inbounds ifelse(degrees[lm] < lmax, δ, zero(δ))
end

# From the coefficients of u/c, v/c, the fluxes over c, K + Φ and Π: those of ζ, D, ∇·(ρχ𝐕),
# ∇(K + Φ) and ∇Π (the gradients times cos φ), and of the flux divergence of every transported density
@kernel inbounds = true function _spectral_derivatives!(W, S, G, degrees, orders, lmax, nharmonics, Nz, nwater, radius⁻¹)
    lm, k = @index(Global, NTuple)
    W[lm, k] = spectral_curl(S, S, lm, k, Nz + k, G, nharmonics) * radius⁻¹
    W[lm, Nz + k] = truncated_divergence(S, lm, 2Nz + k, 3Nz + k, G, degrees, lmax, nharmonics) * radius⁻¹
    W[lm, 2Nz + k] = truncated_divergence(S, lm, 4Nz + k, 5Nz + k, G, degrees, lmax, nharmonics) * radius⁻¹
    for n in 1:nwater
        cu = (6 + 2n) * Nz + k
        W[lm, (6 + n) * Nz + k] = truncated_divergence(S, lm, cu, cu + Nz, G, degrees, lmax, nharmonics) * radius⁻¹
    end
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
    prognostic = Oceananigans.prognostic_fields(model)
    names = batched_scalar_names(model)
    tracer_names = keys(model.tracers)
    densities(group) = map(name -> prognostic[name], filter(name -> name ∉ tracer_names, names[group]))
    tracers(group) = map(name -> model.tracers[name], filter(name -> name ∈ tracer_names, names[group]))
    nwater = length(names)

    ensure_columns!(T, batched_transform_columns(Nz, nwater))

    group = first_transport_group(nwater)
    launch!(arch, grid, :xyz, _pack_derivative_fields!, T.grid, grid, u, v, dynamics.density,
            flux_carried_value(model.formulation), densities(group), tracers(group), dynamics.geopotential,
            dynamics.exner_function, op.coslat, op.layer_thickness, dynamics.pressure_coefficient,
            dynamics.surface_pressure_coefficient, dynamics.surface_pressure, g)
    for group in next_transport_groups(nwater)
        launch!(arch, grid, :xyz, _pack_transported_fluxes!, T.grid, grid, u, v, dynamics.density,
                densities(group), tracers(group), op.coslat, op.layer_thickness, dynamics.pressure_coefficient,
                dynamics.surface_pressure_coefficient, dynamics.surface_pressure, g, (6 + 2first(group)) * Nz)
    end

    analysis!(T.spectral, T.grid, T, arch, (8 + 2nwater) * Nz)

    launch_transform_kernel!(arch, _spectral_derivatives!, (T.nharmonics, Nz), T.spectral_work, T.spectral,
                             T.gradients, T.degrees, T.orders, T.lmax, T.nharmonics, Nz, nwater, inv(T.radius))

    synthesis!(T.derivatives, T.spectral_work, T, arch, (7 + nwater) * Nz)

    return nothing
end

# ∂ₜ(ρq) -= ∇·(m q 𝐕) / Δz for every transported density, from the columns from `column` on
@inline subtract_water_flux_divergences!(::Tuple{}, i, j, k, D, column, Nz, Δz) = nothing

@inline function subtract_water_flux_divergences!(Gρq::Tuple, i, j, k, D, column, Nz, Δz)
    @inbounds first(Gρq)[i, j, k] -= D[i, column] / Δz
    return subtract_water_flux_divergences!(Base.tail(Gρq), i, j, k, D, column + Nz, Nz, Δz)
end

# `_add_spectral_tendencies!` with the derivatives of the batched transform, and the flux divergences
# of the transported densities: θ is the potential temperature of the pressure-gradient force
@kernel function _add_batched_spectral_tendencies!(Gpˢ, Gρχ, Gu, Gv, Gρq, grid, u, v, θ, D, f, coslat⁻¹, cᵖᵈ, g)
    i, j = @index(Global, NTuple)
    Nz = size(grid, 3)

    ΣD = zero(grid)
    @inbounds begin
        c⁻¹ = coslat⁻¹[i, 1]
        for k in 1:Nz
            ΣD += D[i, Nz + k]
            ζᵃ = D[i, k] + f[i, 1]
            cᵖθ = cᵖᵈ * θ[i, j, k]
            Gρχ[i, j, k] -= D[i, 2Nz + k] / flux_divergence_depth(i, j, k, grid)
            Gu[i, j, k] += ζᵃ * v[i, j, k] - D[i, 3Nz + k] * c⁻¹ - cᵖθ * (D[i, 5Nz + k] * c⁻¹)
            Gv[i, j, k] += - ζᵃ * u[i, j, k] - D[i, 4Nz + k] * c⁻¹ - cᵖθ * (D[i, 6Nz + k] * c⁻¹)
            subtract_water_flux_divergences!(Gρq, i, j, k, D, 7Nz + k, Nz, Δzᶜᶜᶜ(i, j, k, grid))
        end

        Gpˢ[i, j, 1] = - g * ΣD
    end
end

@kernel function _subtract_transported_flux_divergences!(Gρq, grid, D, first_column)
    i, j, k = @index(Global, NTuple)
    Nz = size(grid, 3)
    subtract_water_flux_divergences!(Gρq, i, j, k, D, first_column + k, Nz, Δzᶜᶜᶜ(i, j, k, grid))
end

function add_batched_spectral_tendencies!(model, T, θ)
    grid = model.grid
    op = model.dynamics.horizontal_operator
    Gⁿ = model.timestepper.Gⁿ
    u, v, _ = model.velocities
    Gρχ = Gⁿ[thermodynamic_density_name(model.formulation)]
    cᵖᵈ = model.thermodynamic_constants.dry_air.heat_capacity
    g = model.thermodynamic_constants.gravitational_acceleration
    Gρq = map(name -> Gⁿ[name], batched_scalar_names(model))

    nscalars = length(Gρq)
    Nz = size(grid, 3)

    launch!(grid.architecture, grid, :xy, _add_batched_spectral_tendencies!,
            Gⁿ.pˢ, Gρχ, Gⁿ.u, Gⁿ.v, Gρq[first_transport_group(nscalars)], grid, u, v, θ, T.derivatives,
            op.coriolis_parameter, T.coslat⁻¹, cᵖᵈ, g)
    for group in next_transport_groups(nscalars)
        launch!(grid.architecture, grid, :xyz, _subtract_transported_flux_divergences!, Gρq[group], grid,
                T.derivatives, (6 + first(group)) * Nz)
    end

    return nothing
end

add_spectral_tendencies!(model, T::BatchedSpectralTransform) =
    add_batched_spectral_tendencies!(model, T, flux_carried_value(model.formulation))

# `_add_spectral_expansion_work!` with the gradient of the Exner function of the batched transform
@kernel function _add_batched_spectral_expansion_work!(Gρθ, grid, ρ, u, v, ρw, Π, Πᶠ, pᶠ, B, Gpˢ, θ, T, qᵛ, qˡ, qⁱ,
                                                       D, coslat⁻¹, constants, κ)
    i, j, k = @index(Global, NTuple)
    Nz = size(grid, 3)

    @inbounds begin
        Δz = Δzᶜᶜᶜ(i, j, k, grid)
        c⁻¹ = coslat⁻¹[i, 1]
        ∂ₜp⁻ = B[i, j, k] * Gpˢ[i, j, 1]
        ∂ₜp⁺ = B[i, j, k+1] * Gpˢ[i, j, 1]

        Πᵏ = Π[i, j, k]
        Δp = pᶠ[i, j, k] - pᶠ[i, j, k+1]
        ∂ₜΠ = ((Πᶠ[i, j, k] - Πᵏ) * ∂ₜp⁻ + (Πᵏ - Πᶠ[i, j, k+1]) * ∂ₜp⁺) / Δp

        horizontal = u[i, j, k] * (D[i, 5Nz + k] * c⁻¹) + v[i, j, k] * (D[i, 6Nz + k] * c⁻¹)
        vertical = ρw[i, j, k+1] * (Πᶠ[i, j, k+1] - Πᵏ) + ρw[i, j, k] * (Πᵏ - Πᶠ[i, j, k])
        ρ_DΠDt = ρ[i, j, k] * (∂ₜΠ + horizontal) + vertical / Δz

        q = MoistureMassFractions(qᵛ[i, j, k], qˡ[i, j, k], qⁱ[i, j, k])
        𝒲 = expansion_work_coefficient(θ[i, j, k], T[i, j, k], q, κ, constants)
        Gρθ[i, j, k] += 𝒲 * ρ_DΠDt / (κ * Πᵏ)
    end
end

# Moist air, as `add_moist_spectral_tendencies!` field by field: the flux divergences of the densities of
# water are with those of the mass and of the thermodynamic density, in the same kernel
function add_moist_spectral_tendencies!(model, T::BatchedSpectralTransform)
    grid = model.grid
    dynamics = model.dynamics
    Gⁿ = model.timestepper.Gⁿ
    u, v, _ = model.velocities
    θ = flux_carried_value(model.formulation)
    Gρχ = Gⁿ[thermodynamic_density_name(model.formulation)]
    constants = model.thermodynamic_constants
    κ = dry_air_gas_constant(constants) / constants.dry_air.heat_capacity
    water = hydrostatic_water_fields(model.microphysics, model.microphysical_fields)

    add_batched_spectral_tendencies!(model, T, dynamics.moisture.density_potential_temperature)

    launch!(grid.architecture, grid, :xyz, _add_batched_spectral_expansion_work!,
            Gρχ, grid, dynamics.density, u, v, dynamics.vertical_mass_flux,
            dynamics.exner_function, dynamics.interface_exner_function, dynamics.moisture.interface_pressure,
            dynamics.surface_pressure_coefficient, Gⁿ.pˢ, θ, model.temperature, water.qᵛ, water.qˡ, water.qⁱ,
            T.derivatives, T.coslat⁻¹, constants, κ)

    leave_scalar_transport_to_stages!(model.timestepper, model)
    add_stage_microphysics!(model.microphysics, model)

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

# Moist air, with the filter of the buoyancy (`filters_buoyancy`): the density potential temperature takes the
# place of θ in the transform
@kernel function _pack_buoyancy_projection_fields!(F, grid, θᵨ, u, v, pˢ, coslat)
    i, j, k = @index(Global, NTuple)
    Nz = size(grid, 3)
    @inbounds begin
        c = coslat[i, 1]
        F[i, k] = θᵨ[i, j, k]
        F[i, Nz + k] = u[i, j, k] / c
        F[i, 2Nz + k] = v[i, j, k] / c
        if k == 1
            F[i, 3Nz + 1] = pˢ[i, j, 1]
        end
    end
end

# In place: θ damped and kept below the last degree, and the part of pˢ of the last degree, which the
# projection takes out of the grid values (see `project_surface_pressure!`); in W the damped vorticity
# and divergence
@kernel inbounds = true function _damp_spectral_state!(W, S, damping, G, degrees, lmax, nharmonics, Nz, radius⁻¹, full)
    lm, k = @index(Global, NTuple)
    d = damping[lm, 1]
    below_last_degree = degrees[lm] < lmax
    S[lm, k] = ifelse(below_last_degree, S[lm, k] * d, zero(eltype(S)))
    W[lm, Nz + k] = spectral_curl(S, S, lm, Nz + k, 2Nz + k, G, nharmonics) * radius⁻¹ * d
    W[lm, 2Nz + k] = spectral_divergence(S, S, lm, Nz + k, 2Nz + k, G, nharmonics) * radius⁻¹ * d
    if k == 1
        S[lm, 3Nz + 1] = ifelse(below_last_degree == full, S[lm, 3Nz + 1], zero(eltype(S)))   # DIAG: full = the truncated pˢ; else its last degree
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

# One thread per column: the surface pressure without its part of the last degree, the density of the
# damped θ with it, and the velocities. The surface pressure before the projection is left in pˢ⁻.
@kernel function _unpack_projected_fields!(ρθ, u, v, pˢ, pˢ⁻, grid, F, coslat⁻¹, A, B, g, γ, m)
    i, j = @index(Global, NTuple)
    Nz = size(grid, 3)
    @inbounds begin
        c⁻¹ = coslat⁻¹[i, 1]
        pˢ⁰ = pˢ[i, j, 1]
        pˢ⁺ = pˢ⁰ - ifelse(γ > 0, γ * (pˢ⁰ - F[i, 3Nz + 1] - m), F[i, 3Nz + 1])   # DIAG: γ > 0, F holds the truncated pˢ; m is the mean of what is removed
        pˢ⁻[i, 1] = pˢ⁰
        pˢ[i, j, 1] = pˢ⁺
        for k in 1:Nz
            ρθ[i, j, k] = F[i, k] * hybrid_pressure_thickness(i, j, k, A, B, pˢ⁺) / (g * Δzᶜᶜᶜ(i, j, k, grid))
            u[i, j, k] = F[i, Nz + k] * c⁻¹
            v[i, j, k] = F[i, 2Nz + k] * c⁻¹
        end
    end
end

# The same with the filter of the buoyancy: F holds the damped density potential temperature, and the
# thermodynamic variable χ takes its increment at fixed water, δχ = δθᵨ / a, and the content of the change
# of the mass fractions where the projection has changed the mass of a layer at fixed masses of water
# (see `_multiply_filtered_by_layer_density!`)
@kernel function _unpack_filtered_fields!(ρχ, u, v, pˢ, pˢ⁻, grid, F, θᵨ, a, Λq, content, coslat⁻¹, A, B, g, γ, m)
    i, j = @index(Global, NTuple)
    Nz = size(grid, 3)
    @inbounds begin
        c⁻¹ = coslat⁻¹[i, 1]
        pˢ⁰ = pˢ[i, j, 1]
        pˢ⁺ = pˢ⁰ - ifelse(γ > 0, γ * (pˢ⁰ - F[i, 3Nz + 1] - m), F[i, 3Nz + 1])   # DIAG: γ > 0, F holds the truncated pˢ; m is the mean of what is removed
        pˢ⁻[i, 1] = pˢ⁰
        # χ of the state before the projection, with the thickness of the layers of that state (that of a
        # pressure-level grid follows the surface pressure), and its increment
        for k in 1:Nz
            Δp⁻ = hybrid_pressure_thickness(i, j, k, A, B, pˢ⁰)
            Δp = hybrid_pressure_thickness(i, j, k, A, B, pˢ⁺)
            χ = ρχ[i, j, k] * g * Δzᶜᶜᶜ(i, j, k, grid) / Δp⁻
            δχ = (F[i, k] - θᵨ[i, j, k]) / a[i, 1, k] - content * Λq[i, 1, k] * (Δp⁻ / Δp - 1)
            ρχ[i, j, k] = χ + δχ
        end
        pˢ[i, j, 1] = pˢ⁺
        for k in 1:Nz
            ρχ[i, j, k] *= hybrid_pressure_thickness(i, j, k, A, B, pˢ⁺) / (g * Δzᶜᶜᶜ(i, j, k, grid))
            u[i, j, k] = F[i, Nz + k] * c⁻¹
            v[i, j, k] = F[i, 2Nz + k] * c⁻¹
        end
    end
end

# DIAG: the area mean of what the projection on the truncation removes from pˢ. The synthesis of a field of
# the truncation is exact to rounding only, and in Float32 that leaves a mean of the order of one unit in
# the last place of pˢ at every step (a spurious source of mass of 0.4 Pa a day at T63 and 1200 s);
# with the mean taken out, the projection changes the mass of the atmosphere by rounding without a sign.
function removed_surface_pressure_mean(grid, pˢ, F)
    SURFACE_PRESSURE_PROJECTION_KEEPS_MEAN[] || return zero(eltype(pˢ))
    area = parent(grid.Azᶜᶜᵃ)
    size(area, 1) == size(pˢ, 1) || return zero(eltype(pˢ))
    area = reshape(area, :, 1)
    return convert(eltype(pˢ), sum(Float64.(area) .* Float64.(pˢ .- F)) / sum(Float64.(area)))
end

# The surface pressure without its part of the last degree (see the method of the operator of
# SpeedyTransforms)
function HydrostaticEquations.project_surface_pressure!(op::BatchedOperator, dynamics)
    T = op.transform
    arch = architecture(dynamics.surface_pressure)
    pˢ = surface(dynamics.surface_pressure)
    F = view(T.grid, :, 1:1)
    ŝ = view(T.spectral, :, 1:1)
    F .= pˢ
    analysis!(T.spectral, F, T, arch, 1)
    γ = SURFACE_PRESSURE_PROJECTION[]
    if γ > 0   # DIAG: the part of pˢ outside the truncation (and of the last degree), a fraction γ of it
        ŝ .*= (T.degrees .< T.lmax)
        synthesis!(F, T.spectral, T, arch, 1)
        m = removed_surface_pressure_mean(dynamics.surface_pressure.grid, pˢ, F)
        pˢ .-= convert(eltype(pˢ), γ) .* (pˢ .- F .- m)
    else
        ŝ .*= (T.degrees .== T.lmax)
        synthesis!(F, T.spectral, T, arch, 1)
        pˢ .-= F
    end
    return nothing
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
    ρθ = thermodynamic_density(model.formulation)
    u, v, _ = model.velocities

    update_damping!(op, Δt)

    # Moist air: the filter acts on the density potential temperature of the new state at fixed water
    # (`diagnose_filtered_buoyancy!`). Its tangent a and the content Λq of the water are free scratch
    # until the next derivatives, next to pˢ⁻.
    buoyancy = filters_buoyancy(model)
    N = size(grid, 1)
    a = reshape(view(T.derivatives, :, 2:Nz+1), N, 1, Nz)
    Λq = reshape(view(T.derivatives, :, Nz+2:2Nz+1), N, 1, Nz)

    if buoyancy
        AtmosphereModels.compute_column_thermodynamic_state!(model)
        θᵨ = model.dynamics.moisture.density_potential_temperature
        compute_density_potential_temperature!(θᵨ, model)
        compute_filter_tangent!(a, Λq, model.formulation, model.microphysics, model)
        launch!(arch, grid, :xyz, _pack_buoyancy_projection_fields!, T.grid, grid, θᵨ, u, v, pˢ, op.coslat)
    else
        launch!(arch, grid, :xyz, _pack_projection_fields!, T.grid, grid, ρθ, u, v, pˢ, op.coslat, A, B, g)
    end
    analysis!(T.spectral, T.grid, T, arch, 3Nz + 1)
    launch_transform_kernel!(arch, _damp_spectral_state!, (T.nharmonics, Nz), T.spectral_work, T.spectral, op.damping,
                             T.gradients, T.degrees, T.lmax, T.nharmonics, Nz, inv(T.radius), SURFACE_PRESSURE_PROJECTION[] > 0)
    launch_transform_kernel!(arch, _velocity_from_damped_vorticity_divergence!, (T.nharmonics, Nz), T.spectral, T.spectral_work,
                             T.gradients, T.degrees, T.lmax, T.nharmonics, Nz, T.radius)
    synthesis!(T.grid, T.spectral, T, arch, 3Nz + 1)

    # The water of moist air keeps its masses per unit area where the projection has changed the surface
    # pressure (`keep_layer_masses!`), and what the dry air carries follows the dry air of its layer
    # (`follow_dry_air!`), as field by field: pˢ⁻ is free until the next derivatives
    pˢ⁻ = view(T.derivatives, :, 1:1)
    mass_densities = projected_mass_densities(model)
    dry_air_densities = projected_dry_air_densities(model)
    water = projected_water_densities(model)
    γᵖ = convert(eltype(grid), SURFACE_PRESSURE_PROJECTION[])
    mᵖ = γᵖ > 0 ? removed_surface_pressure_mean(grid, surface(pˢ), view(T.grid, :, 3Nz+1:3Nz+1)) : zero(eltype(grid))
    if buoyancy
        content = convert(eltype(grid), !isempty(mass_densities))
        launch!(arch, grid, :xy, _unpack_filtered_fields!, ρθ, u, v, pˢ, pˢ⁻, grid, T.grid,
                model.dynamics.moisture.density_potential_temperature, a, Λq, content, T.coslat⁻¹, A, B, g, γᵖ, mᵖ)
    else
        launch!(arch, grid, :xy, _unpack_projected_fields!, ρθ, u, v, pˢ, pˢ⁻, grid, T.grid, T.coslat⁻¹, A, B, g, γᵖ, mᵖ)
    end
    if isempty(dry_air_densities)
        isempty(mass_densities) || keep_layer_masses!(grid, mass_densities, dynamics, pˢ⁻)
    else
        # What the dry air carries first: it reads the water before the water is scaled
        follow_dry_air!(grid, dry_air_densities, water, dynamics, pˢ⁻, g)
        keep_layer_masses!(grid, water, dynamics, pˢ⁻)
    end

    return nothing
end
