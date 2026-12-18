#####
##### The spectral horizontal operator with the batched transform: every field and layer of a pass in
##### one analysis and one synthesis, and the grid-point and spectral work of a pass in one kernel each.
#####
##### Columns of a pass: field f of layer k is column (f - 1) Nz + k, and a surface field follows the
##### layered ones.
#####

const BatchedOperator = SpectralHorizontalOperator{<:BatchedSpectralTransform}

# The batched transform has its own scratch: the operator builds none of that of the field-by-field path
field_by_field_scratch(::BatchedSpectralTransform, grid_variable, spectral_variable) = (nothing, nothing)

# The widest pass: the eight fields of the horizontal derivatives and the two components of the flux
# of every transported density, and a surface field
batched_transform_columns(Nz, nscalars = 0) = (8 + 2nscalars) * Nz + 1

# The densities that the mass flux carries (`transported_scalar_names`: the water, the other moments of
# the microphysics, the tracers), in the order of the columns of a pass: the tracers last, since
# `update_state!` holds them as their values per unit mass while the derivatives and the tendencies are built
transported_tracer_names(model) = filter(name -> name ∈ keys(model.tracers), transported_scalar_names(model))
transported_density_names(model) = filter(name -> name ∉ keys(model.tracers), transported_scalar_names(model))
batched_scalar_names(model) = (transported_density_names(model)..., transported_tracer_names(model)...)

# The densities whose fluxes are columns of the passes of the derivatives: those the transport scheme
# carries with the spectral flux form. The Eulerian scheme carries all of them; a semi-Lagrangian one, none.
transported_column_names(::EulerianSpectralTransport, model) = batched_scalar_names(model)
transported_column_names(transport, model) = ()

# The kernels take the transported densities by groups of `TRANSPORT_GROUP`: the first group with the
# fields of the dynamics, the others in a kernel of their own. The parameters of a GPU kernel are bounded
# (32 KiB with CUDA), and the recursion on the tuple of the fields is compiled statically for short tuples
# only, so the number of densities of the model must not set the size of one kernel
const TRANSPORT_GROUP = 8
first_transport_group(n) = 1:min(TRANSPORT_GROUP, n)
next_transport_groups(n) = [m:min(m + TRANSPORT_GROUP - 1, n) for m in TRANSPORT_GROUP+1:TRANSPORT_GROUP:n]

mass_flux_divergence(op::BatchedOperator) = (Nz = length(op.layer_thickness); view(op.transform.scratch.derivatives, :, Nz+1:2Nz))

#####
##### The spectral horizontal derivatives of the current state
#####

# The mass of a layer per unit area that the mass flux carries, the weight of the flux of potential
# temperature, and the depth that its divergence is per unit of: on the σ grid ρ Δz, ρ and 1, on a
# pressure-level grid the layer mass Δp / g, twice, and the depth of the cell (see `compute_flux_divergences!`)
@inline flux_layer_mass(i, j, k, grid, ρ, Δz, A, B, pˢ, g) = @inbounds ρ[i, j, k] * Δz[1, k]
@inline flux_layer_mass(i, j, k, grid::PressureLevelGrid, ρ, Δz, A, B, pˢ, g) = layer_pressure_thickness(i, j, k, A, B, pˢ) / g
@inline scalar_flux_weight(i, j, k, grid, ρ, A, B, pˢ, g) = @inbounds ρ[i, j, k]
@inline scalar_flux_weight(i, j, k, grid::PressureLevelGrid, ρ, A, B, pˢ, g) = flux_layer_mass(i, j, k, grid, ρ, nothing, A, B, pˢ, g)
@inline flux_divergence_depth(i, j, k, grid) = one(eltype(grid))
@inline flux_divergence_depth(i, j, k, grid::PressureLevelGrid) = Δzᶜᶜᶜ(i, j, k, grid)

# The components over cos φ of the flux of every transported density, m q 𝐕 with q = ρq / ρ, in the columns
# from `column` on: q times the mass flux, so that the flux of a uniform q is q times the mass flux.
# The densities first, of a cell whose density is ρ, then the tracers, which hold q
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
        q = first(ρq)[i, j, k] / ρ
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
        pack_transported_fluxes!(F, i, j, k, 8Nz + k, Nz, ρq, tracers, ρ[i, j, k], mu, mv)
    end
end

# The fluxes of a further group of transported densities, in the columns after `first_column`
@kernel function _pack_transported_fluxes!(F, grid, u, v, ρ, ρq, tracers, coslat, Δz, A, B, pˢ, g, first_column)
    i, j, k = @index(Global, NTuple)
    Nz = size(grid, 3)
    @inbounds begin
        c = coslat[i, 1]
        m = flux_layer_mass(i, j, k, grid, ρ, Δz, A, B, pˢ, g)
        pack_transported_fluxes!(F, i, j, k, first_column + k, Nz, ρq, tracers, ρ[i, j, k], m * u[i, j, k] / c, m * v[i, j, k] / c)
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

function compute_spectral_derivatives!(transport::EulerianSpectralTransport, model, T::BatchedSpectralTransform)
    grid = model.grid
    arch = grid.architecture
    dynamics = model.dynamics
    op = dynamics.discretization
    Nz = size(grid, 3)
    u, v, _ = model.velocities
    g = model.thermodynamic_constants.gravitational_acceleration
    prognostic = Oceananigans.prognostic_fields(model)
    names = transported_column_names(transport, model)
    tracer_names = keys(model.tracers)
    densities(group) = map(name -> prognostic[name], filter(name -> name ∉ tracer_names, names[group]))
    tracers(group) = map(name -> model.tracers[name], filter(name -> name ∈ tracer_names, names[group]))
    nwater = length(names)

    ensure_columns!(T, batched_transform_columns(Nz, nwater))

    group = first_transport_group(nwater)
    launch!(arch, grid, :xyz, _pack_derivative_fields!, T.scratch.grid, grid, u, v, dynamics.density,
            flux_carried_value(model.formulation), densities(group), tracers(group), dynamics.geopotential,
            dynamics.exner_function, op.coslat, op.layer_thickness, dynamics.pressure_coefficient,
            dynamics.surface_pressure_coefficient, dynamics.surface_pressure, g)
    for group in next_transport_groups(nwater)
        launch!(arch, grid, :xyz, _pack_transported_fluxes!, T.scratch.grid, grid, u, v, dynamics.density,
                densities(group), tracers(group), op.coslat, op.layer_thickness, dynamics.pressure_coefficient,
                dynamics.surface_pressure_coefficient, dynamics.surface_pressure, g, (6 + 2first(group)) * Nz)
    end

    analysis!(T.scratch.spectral, T.scratch.grid, T, arch, (8 + 2nwater) * Nz)

    launch_transform_kernel!(arch, _spectral_derivatives!, (T.nharmonics, Nz), T.scratch.spectral_work, T.scratch.spectral,
                             T.gradients, T.degrees, T.orders, T.lmax, T.nharmonics, Nz, nwater, inv(T.radius))

    synthesis!(T.scratch.derivatives, T.scratch.spectral_work, T, arch, (7 + nwater) * Nz)

    return nothing
end

# ∂ₜ(ρq) -= ∇·(m q 𝐕) / Δz for every transported density, from the columns from `column` on
@inline subtract_water_flux_divergences!(::Tuple{}, i, j, k, D, column, Nz, Δz) = nothing

@inline function subtract_water_flux_divergences!(Gρq::Tuple, i, j, k, D, column, Nz, Δz)
    @inbounds first(Gρq)[i, j, k] -= D[i, column] / Δz
    return subtract_water_flux_divergences!(Base.tail(Gρq), i, j, k, D, column + Nz, Nz, Δz)
end

# `_add_spectral_tendencies!` with the derivatives of the batched transform, and the flux divergences
# of the transported densities: θ is the potential temperature of the pressure-gradient force. Pointwise,
# over (column, level), so that the launch fills the device; the surface pressure, a sum over the levels
# of a column, is `_add_batched_surface_pressure_tendency!`
@kernel function _add_batched_spectral_tendencies!(Gρχ, Gu, Gv, Gρq, grid, u, v, θ, D, f, coslat⁻¹, cᵖᵈ)
    i, j, k = @index(Global, NTuple)
    Nz = size(grid, 3)

    @inbounds begin
        c⁻¹ = coslat⁻¹[i, 1]
        ζᵃ = D[i, k] + f[i, 1]
        cᵖθ = cᵖᵈ * θ[i, j, k]
        Gρχ[i, j, k] -= D[i, 2Nz + k] / flux_divergence_depth(i, j, k, grid)
        Gu[i, j, k] += ζᵃ * v[i, j, k] - D[i, 3Nz + k] * c⁻¹ - cᵖθ * (D[i, 5Nz + k] * c⁻¹)
        Gv[i, j, k] += - ζᵃ * u[i, j, k] - D[i, 4Nz + k] * c⁻¹ - cᵖθ * (D[i, 6Nz + k] * c⁻¹)
        subtract_water_flux_divergences!(Gρq, i, j, k, D, 7Nz + k, Nz, Δzᶜᶜᶜ(i, j, k, grid))
    end
end

@kernel function _add_batched_surface_pressure_tendency!(Gpˢ, grid, D, g)
    i, j = @index(Global, NTuple)
    Nz = size(grid, 3)

    ΣD = zero(grid)
    @inbounds begin
        for k in 1:Nz
            ΣD += D[i, Nz + k]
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
    op = model.dynamics.discretization
    Gⁿ = model.timestepper.Gⁿ
    u, v, _ = model.velocities
    Gρχ = Gⁿ[thermodynamic_density_name(model.formulation)]
    cᵖᵈ = model.thermodynamic_constants.dry_air.heat_capacity
    g = model.thermodynamic_constants.gravitational_acceleration
    Gρq = map(name -> Gⁿ[name], transported_column_names(spectral_transport(model), model))

    nscalars = length(Gρq)
    Nz = size(grid, 3)

    launch!(grid.architecture, grid, :xy, _add_batched_surface_pressure_tendency!, Gⁿ.pˢ, grid, T.scratch.derivatives, g)
    launch!(grid.architecture, grid, :xyz, _add_batched_spectral_tendencies!,
            Gρχ, Gⁿ.u, Gⁿ.v, Gρq[first_transport_group(nscalars)], grid, u, v, θ, T.scratch.derivatives,
            op.coriolis_parameter, T.coslat⁻¹, cᵖᵈ)
    for group in next_transport_groups(nscalars)
        launch!(grid.architecture, grid, :xyz, _subtract_transported_flux_divergences!, Gρq[group], grid,
                T.scratch.derivatives, (6 + first(group)) * Nz)
    end

    return nothing
end

add_spectral_dynamics_tendencies!(::EulerianSpectralTransport, model, θᵖ, T::BatchedSpectralTransform) =
    add_batched_spectral_tendencies!(model, T, θᵖ)

# The flux divergences of the transported densities are taken out of their tendencies with the dynamics
# tendencies (`_add_batched_spectral_tendencies!`)
add_spectral_scalar_transport!(::EulerianSpectralTransport, model, names, ::BatchedSpectralTransform) = nothing

# The gradient of the Exner function for `_add_spectral_expansion_work!`, from the derivatives of the batched
# transform, which are over cos φ
@inline function exner_gradient(i, k, ∇Π::NamedTuple)
    (; derivatives, coslat⁻¹, Nz) = ∇Π
    @inbounds c⁻¹ = coslat⁻¹[i, 1]
    return @inbounds (derivatives[i, 5Nz + k] * c⁻¹, derivatives[i, 6Nz + k] * c⁻¹)
end

exner_gradient_fields(op::BatchedOperator) =
    (; derivatives = op.transform.scratch.derivatives, op.transform.coslat⁻¹, Nz = length(op.layer_thickness))

# ∇Φ, from the columns of ∇(K + Φ): `layer_derivatives!` writes ∇Φ alone there (no kinetic energy under SL transport)
@inline function geopotential_gradient(i, k, ∇Φ::NamedTuple)
    (; derivatives, coslat⁻¹, Nz) = ∇Φ
    @inbounds c⁻¹ = coslat⁻¹[i, 1]
    return @inbounds (derivatives[i, 3Nz + k] * c⁻¹, derivatives[i, 4Nz + k] * c⁻¹)
end

geopotential_gradient_fields(op::BatchedOperator) = exner_gradient_fields(op)

#####
##### The derivatives of the transportless tendencies (semi-Lagrangian transport): D = ∇·(m𝐕) per layer, ∇Φ and ∇Π,
##### in one pass of 4Nz columns in and 5Nz out, into the columns of the derivatives that `mass_flux_divergence`,
##### `geopotential_gradient_fields` and `exner_gradient_fields` read (D: Nz+1:2Nz, ∇Φ: 3Nz+1:5Nz, ∇Π: 5Nz+1:7Nz)
#####

@kernel function _pack_layer_derivative_fields!(F, grid, u, v, ρ, Φ, Π, coslat, Δz, A, B, pˢ, g)
    i, j, k = @index(Global, NTuple)
    Nz = size(grid, 3)
    @inbounds begin
        c = coslat[i, 1]
        m = flux_layer_mass(i, j, k, grid, ρ, Δz, A, B, pˢ, g)
        F[i, k] = m * u[i, j, k] / c
        F[i, Nz + k] = m * v[i, j, k] / c
        F[i, 2Nz + k] = Φ[i, k]
        F[i, 3Nz + k] = Π[i, k]
    end
end

# W in the layout of the derivatives from its column Nz + 1 on (D, an unused Nz, ∇Φ, ∇Π): synthesised from there
@kernel inbounds = true function _layer_derivatives!(W, S, G, degrees, orders, lmax, nharmonics, Nz, radius⁻¹)
    lm, k = @index(Global, NTuple)
    W[lm, k] = truncated_divergence(S, lm, k, Nz + k, G, degrees, lmax, nharmonics) * radius⁻¹
    W[lm, Nz + k] = zero(eltype(W))
    Φˣ, Φʸ = spectral_gradient(S, lm, 2Nz + k, G, degrees, orders, lmax, nharmonics)
    W[lm, 2Nz + k] = Φˣ * radius⁻¹
    W[lm, 3Nz + k] = Φʸ * radius⁻¹
    Πˣ, Πʸ = spectral_gradient(S, lm, 3Nz + k, G, degrees, orders, lmax, nharmonics)
    W[lm, 4Nz + k] = Πˣ * radius⁻¹
    W[lm, 5Nz + k] = Πʸ * radius⁻¹
end

"""
    layer_derivatives!(op, model, Φ, Π)

(Φ, Π: points × Nz layer arrays, e.g. `columns(geopotential)`.) The derivatives of the tendencies without transport: the divergence D of the mass flux of every layer (below the last
degree), ∇Φ and ∇Π, read through `mass_flux_divergence(op)`, `geopotential_gradient_fields(op)` and
`exner_gradient_fields(op)`. This method: one packed pass of the batched transform.
"""
function layer_derivatives!(op::BatchedOperator, model, Φ, Π)
    BATCHED_PASS_COUNT[] += 1
    T = op.transform
    grid = model.grid
    arch = grid.architecture
    dynamics = model.dynamics
    Nz = size(grid, 3)
    g = model.thermodynamic_constants.gravitational_acceleration
    ensure_columns!(T, 7Nz)
    F = T.scratch.grid
    launch!(arch, grid, :xyz, _pack_layer_derivative_fields!, F, grid, model.velocities.u, model.velocities.v,
            dynamics.density, Φ, Π, op.coslat, op.layer_thickness, dynamics.pressure_coefficient,
            dynamics.surface_pressure_coefficient, dynamics.surface_pressure, g)
    analysis!(T.scratch.spectral, F, T, arch, 4Nz)
    launch_transform_kernel!(arch, _layer_derivatives!, (T.nharmonics, Nz), T.scratch.spectral_work, T.scratch.spectral,
                             T.gradients, T.degrees, T.orders, T.lmax, T.nharmonics, Nz, inv(T.radius))
    # the 6Nz columns from Nz + 1 on: views of whole columns of the column-major scratch are contiguous
    synthesis!(view(T.scratch.derivatives, :, Nz+1:7Nz), view(T.scratch.spectral_work, :, 1:6Nz), T, arch, 6Nz)
    return nothing
end

#####
##### End of step: projection on the spherical harmonics with an implicit hyperdiffusion
#####

# θ of the new state, with the layer density of the surface pressure before its projection, u/c, v/c and pˢ
# The surface pressure as the transform of the projection takes it: its deviation from the area mean p̄ with
# `SURFACE_PRESSURE_PROJECTION = :truncation` (see `project_surface_pressure!`), the field itself with
# `:last_degree` (p̄ = nothing); and the projected value from the synthesis F of that
@inline packed_surface_pressure(pˢ, ::Nothing) = pˢ
@inline packed_surface_pressure(pˢ, p̄) = @inbounds pˢ - p̄[1, 1]
@inline projected_surface_pressure(pˢ⁰, F, ::Nothing) = pˢ⁰ - F
@inline projected_surface_pressure(pˢ⁰, F, p̄) = @inbounds p̄[1, 1] + F

# The mean of the surface pressure that the projection keeps, or nothing for `:last_degree`
projection_surface_mean(pˢ, T = nothing) = SURFACE_PRESSURE_PROJECTION[] === :truncation ? area_mean(pˢ, T, :projection_mean, :projection_mean_weighted) : nothing
keeps_truncation() = SURFACE_PRESSURE_PROJECTION[] === :truncation

@kernel function _pack_projection_fields!(F, grid, ρθ, u, v, pˢ, p̄, coslat, A, B, g)
    i, j, k = @index(Global, NTuple)
    Nz = size(grid, 3)
    @inbounds begin
        c = coslat[i, 1]
        F[i, k] = ρθ[i, j, k] * g * Δzᶜᶜᶜ(i, j, k, grid) / layer_pressure_thickness(i, j, k, A, B, pˢ)
        F[i, Nz + k] = u[i, j, k] / c
        F[i, 2Nz + k] = v[i, j, k] / c
        if k == 1
            F[i, 3Nz + 1] = packed_surface_pressure(pˢ[i, j, 1], p̄)
        end
    end
end

# Moist air, with the filter of the buoyancy (`filters_buoyancy`): the density potential temperature takes the
# place of θ in the transform
@kernel function _pack_buoyancy_projection_fields!(F, grid, θᵨ, u, v, pˢ, p̄, coslat)
    i, j, k = @index(Global, NTuple)
    Nz = size(grid, 3)
    @inbounds begin
        c = coslat[i, 1]
        F[i, k] = θᵨ[i, j, k]
        F[i, Nz + k] = u[i, j, k] / c
        F[i, 2Nz + k] = v[i, j, k] / c
        if k == 1
            F[i, 3Nz + 1] = packed_surface_pressure(pˢ[i, j, 1], p̄)
        end
    end
end

# In place: θ damped and kept below the last degree; pˢ kept below the last degree, whose synthesis replaces
# its deviation from the mean (`keep_below = true`, `:truncation`), or its part of the last degree, which is
# taken out of the grid values (`:last_degree`; see `project_surface_pressure!`); in W the damped vorticity
# and divergence
@kernel inbounds = true function _damp_spectral_state!(W, S, damping, G, degrees, lmax, nharmonics, Nz, radius⁻¹, keep_below)
    lm, k = @index(Global, NTuple)
    d = damping[lm, 1]
    below_last_degree = degrees[lm] < lmax
    S[lm, k] = ifelse(below_last_degree, S[lm, k] * d, zero(eltype(S)))
    W[lm, Nz + k] = spectral_curl(S, S, lm, Nz + k, 2Nz + k, G, nharmonics) * radius⁻¹ * d
    W[lm, 2Nz + k] = spectral_divergence(S, S, lm, Nz + k, 2Nz + k, G, nharmonics) * radius⁻¹ * d
    if k == 1
        S[lm, 3Nz + 1] = ifelse(below_last_degree == keep_below, S[lm, 3Nz + 1], zero(eltype(S)))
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

# One thread per column: the projected surface pressure (`projected_surface_pressure`), the density of the
# damped θ with it, and the velocities. The surface pressure before the projection is left in pˢ⁻.
@kernel function _unpack_projected_fields!(ρθ, u, v, pˢ, pˢ⁻, p̄, grid, F, coslat⁻¹, A, B, g)
    i, j = @index(Global, NTuple)
    Nz = size(grid, 3)
    @inbounds begin
        c⁻¹ = coslat⁻¹[i, 1]
        pˢ⁰ = pˢ[i, j, 1]
        pˢ⁺ = projected_surface_pressure(pˢ⁰, F[i, 3Nz + 1], p̄)
        pˢ⁻[i, 1] = pˢ⁰
        pˢ[i, j, 1] = pˢ⁺
        for k in 1:Nz
            ρθ[i, j, k] = F[i, k] * layer_pressure_thickness(i, j, k, A, B, pˢ⁺) / (g * Δzᶜᶜᶜ(i, j, k, grid))
            u[i, j, k] = F[i, Nz + k] * c⁻¹
            v[i, j, k] = F[i, 2Nz + k] * c⁻¹
        end
    end
end

# The same with the filter of the buoyancy: F holds the damped density potential temperature, and the
# thermodynamic variable χ takes its increment at fixed water, δχ = δθᵨ / a, and the content of the change
# of the mass fractions where the projection has changed the mass of a layer at fixed masses of water
# (see `_multiply_filtered_by_layer_density!`)
@kernel function _unpack_filtered_fields!(ρχ, u, v, pˢ, pˢ⁻, p̄, grid, F, θᵨ, a, Λq, content, coslat⁻¹, A, B, g)
    i, j = @index(Global, NTuple)
    Nz = size(grid, 3)
    @inbounds begin
        c⁻¹ = coslat⁻¹[i, 1]
        pˢ⁰ = pˢ[i, j, 1]
        pˢ⁺ = projected_surface_pressure(pˢ⁰, F[i, 3Nz + 1], p̄)
        pˢ⁻[i, 1] = pˢ⁰
        # χ of the state before the projection, with the thickness of the layers of that state (that of a
        # pressure-level grid follows the surface pressure), and its increment
        for k in 1:Nz
            Δp⁻ = layer_pressure_thickness(i, j, k, A, B, pˢ⁰)
            Δp = layer_pressure_thickness(i, j, k, A, B, pˢ⁺)
            χ = ρχ[i, j, k] * g * Δzᶜᶜᶜ(i, j, k, grid) / Δp⁻
            δχ = (F[i, k] - θᵨ[i, j, k]) / a[i, 1, k] - content * Λq[i, 1, k] * (Δp⁻ / Δp - 1)
            ρχ[i, j, k] = χ + δχ
        end
        pˢ[i, j, 1] = pˢ⁺
        for k in 1:Nz
            ρχ[i, j, k] *= layer_pressure_thickness(i, j, k, A, B, pˢ⁺) / (g * Δzᶜᶜᶜ(i, j, k, grid))
            u[i, j, k] = F[i, Nz + k] * c⁻¹
            v[i, j, k] = F[i, 2Nz + k] * c⁻¹
        end
    end
end

# The surface pressure on the harmonics below the last degree, as the method of the operator of SpeedyTransforms:
# with `:truncation` its deviation from the area mean replaced by the synthesis of its coefficients below the
# last degree, with `:last_degree` its part of the last degree taken out of the grid values
function HydrostaticEquations.project_surface_pressure!(op::BatchedOperator, dynamics)
    T = op.transform
    arch = architecture(dynamics.surface_pressure)
    pˢ = surface(dynamics.surface_pressure)
    F = view(T.scratch.grid, :, 1:1)
    ŝ = view(T.scratch.spectral, :, 1:1)
    if keeps_truncation()
        p̄ = area_mean(dynamics.surface_pressure, T, :surface_mean, :surface_mean_weighted)
        F .= pˢ .- p̄
        analysis!(T.scratch.spectral, F, T, arch, 1)
        ŝ .*= (T.degrees .< T.lmax)
        synthesis!(F, T.scratch.spectral, T, arch, 1)
        pˢ .= p̄ .+ F
    else
        F .= pˢ
        analysis!(T.scratch.spectral, F, T, arch, 1)
        ŝ .*= (T.degrees .== T.lmax)
        synthesis!(F, T.scratch.spectral, T, arch, 1)
        pˢ .-= F
    end
    return nothing
end

function spectral_projection!(model, Δt, T::BatchedSpectralTransform)
    op = model.dynamics.discretization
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
    a = reshape(view(T.scratch.derivatives, :, 2:Nz+1), N, 1, Nz)
    Λq = reshape(view(T.scratch.derivatives, :, Nz+2:2Nz+1), N, 1, Nz)

    # The masses of what the dry air carries, with the state before the projection, and whether each is uniform
    # per unit of dry air (`restore_global_masses!`): m and r are free scratch until the next derivatives
    dry_air_densities = projected_dry_air_densities(model)
    water = projected_water_densities(model)
    m = view(T.scratch.derivatives, :, 2Nz+2:3Nz+1)
    r = view(T.scratch.derivatives, :, 3Nz+2:4Nz+1)

    # The transported scalars on the harmonics (MIS, `spectral_scalar_names`): their specific values are
    # columns of the same pass, after the surface pressure; the densities kept on the grid follow the
    # surface pressure, and the global masses of the projected densities and of what the dry air carries are
    # restored (`project_scalars!` field by field)
    scalar_names = spectral_scalar_names(model)
    nscalars = length(scalar_names)
    prognostic = Oceananigans.prognostic_fields(model)
    projected = map(name -> prognostic[name], scalar_names)
    kept = kept_scalar_densities(model, scalar_names)
    all_water = all_water_densities(model)
    water_part, dry_air_part = projected_parts(model, scalar_names)
    fixed = nscalars == 0 ? dry_air_densities : (projected[dry_air_part]..., kept.dry_air...)
    fixer_water = nscalars == 0 ? water : all_water
    ncolumns = (3 + nscalars) * Nz + 1
    nscalars == 0 || ensure_columns!(T, ncolumns)

    before_water = isempty(water_part) ? nothing :
                   detached(global_mass_fixer_before(grid, projected[water_part], m, r, all_water, dynamics, g))
    before = isempty(fixed) ? nothing : global_mass_fixer_before(grid, fixed, m, r, fixer_water, dynamics, g)

    # The mean of the surface pressure, which the projection keeps
    p̄ = projection_surface_mean(pˢ, T)

    if buoyancy
        AtmosphereModels.compute_column_thermodynamic_state!(model)
        θᵨ = model.dynamics.moisture.density_potential_temperature
        compute_density_potential_temperature!(θᵨ, model)
        compute_filter_tangent!(a, Λq, model.formulation, model.microphysics, model)
        # One tangent per level, so that the filter keeps the enthalpy of the level (`diagnose_filtered_buoyancy!`)
        replace_by_level_mean!(reshape(a, N, Nz), grid, T)
        launch!(arch, grid, :xyz, _pack_buoyancy_projection_fields!, T.scratch.grid, grid, θᵨ, u, v, pˢ, p̄, op.coslat)
    else
        launch!(arch, grid, :xyz, _pack_projection_fields!, T.scratch.grid, grid, ρθ, u, v, pˢ, p̄, op.coslat, A, B, g)
    end
    scalar_water = projected_scalar_water(model, scalar_names)
    c̄ = nscalars == 0 ? nothing : pack_projected_scalars!(T, projected, scalar_water, model, 3Nz + 2)
    analysis!(T.scratch.spectral, T.scratch.grid, T, arch, ncolumns)
    launch_transform_kernel!(arch, _damp_spectral_state!, (T.nharmonics, Nz), T.scratch.spectral_work, T.scratch.spectral, op.damping,
                             T.gradients, T.degrees, T.lmax, T.nharmonics, Nz, inv(T.radius), keeps_truncation())
    launch_transform_kernel!(arch, _velocity_from_damped_vorticity_divergence!, (T.nharmonics, Nz), T.scratch.spectral, T.scratch.spectral_work,
                             T.gradients, T.degrees, T.lmax, T.nharmonics, Nz, T.radius)
    nscalars == 0 || damp_projected_scalars!(T, op.damping, 3Nz + 2, nscalars * Nz)
    synthesis!(T.scratch.grid, T.scratch.spectral, T, arch, ncolumns)

    # The water and the tracers of moist air keep their masses per unit area where the projection has
    # changed the surface pressure (`keep_layer_masses!`): pˢ⁻ is free until the next derivatives
    pˢ⁻ = view(T.scratch.derivatives, :, 1:1)
    mass_densities = projected_mass_densities(model)
    if buoyancy
        content = convert(eltype(grid), nscalars == 0 ? !isempty(mass_densities) : filtered_water_content(model, scalar_names, kept))
        launch!(arch, grid, :xy, _unpack_filtered_fields!, ρθ, u, v, pˢ, pˢ⁻, p̄, grid, T.scratch.grid,
                model.dynamics.moisture.density_potential_temperature, a, Λq, content, T.coslat⁻¹, A, B, g)
    else
        launch!(arch, grid, :xy, _unpack_projected_fields!, ρθ, u, v, pˢ, pˢ⁻, p̄, grid, T.scratch.grid, T.coslat⁻¹, A, B, g)
    end

    # What the dry air carries follows the dry air of its layer, from the water before it is scaled
    # (`follow_dry_air!`, as the projection field by field)
    if nscalars > 0
        keep_unprojected_densities!(grid, kept, all_water, dynamics, pˢ⁻, g)
        # The water and its masses first: the others are multiplied by the dry air under them
        unpack_projected_scalars!(projected, scalar_water, model, T, c̄, 3Nz + 2, water_part)
        isempty(water_part) || restore_global_masses!(m, r, grid, projected[water_part], before_water, all_water, dynamics, g)
        unpack_projected_scalars!(projected, scalar_water, model, T, c̄, 3Nz + 2, dry_air_part)
        isempty(fixed) || restore_global_masses!(m, r, grid, fixed, before, all_water, dynamics, g)
    elseif isempty(dry_air_densities)
        isempty(mass_densities) || keep_layer_masses!(grid, mass_densities, dynamics, pˢ⁻)
    else
        follow_dry_air!(grid, dry_air_densities, water, dynamics, pˢ⁻, g)
        keep_layer_masses!(grid, water, dynamics, pˢ⁻)
        restore_global_masses!(m, r, grid, dry_air_densities, before, water, dynamics, g)
    end

    return nothing
end

# The specific value of every projected density with the state before the projection (`_specific_scalar!`), less
# its area mean over each level, in the columns of the pass from `column` on (Nz per density). The means are
# returned, 1 × (number of densities × Nz), for `unpack_projected_scalars!`.
function pack_projected_scalars!(T, projected, water, model, column)
    grid = model.grid
    arch = grid.architecture
    dynamics = model.dynamics
    g = model.thermodynamic_constants.gravitational_acceleration
    Nz = size(grid, 3)
    for (n, (ρc, ρqˣ)) in enumerate(zip(projected, water))
        first = column + (n - 1) * Nz
        launch!(arch, grid, :xyz, _specific_scalar!, view(T.scratch.grid, :, first:first + Nz - 1), grid, ρc, ρqˣ,
                dynamics.pressure_coefficient, dynamics.surface_pressure_coefficient, dynamics.surface_pressure, g)
    end
    c = view(T.scratch.grid, :, column:column + length(projected) * Nz - 1)
    FT = eltype(c)
    area = parent(grid.Azᶜᶜᵃ)
    weighted = workspace(T, :scalar_mean_weighted, c, FT, size(c)...)
    weighted .= c .* area
    c̄ = sum!(workspace(T, :scalar_means, c, FT, 1, size(c, 2)), weighted)
    ws = T.scratch.workspaces
    total = ws.area_sum isa eltype(area) && !iszero(ws.area_sum) ? ws.area_sum : sum(area)
    total isa typeof(ws.area_sum) && (ws.area_sum = total)
    c̄ ./= total
    c .-= c̄
    return c̄
end

# The coefficients of the projected densities damped and truncated below the last degree, as θ in `_damp_spectral_state!`
function damp_projected_scalars!(T, damping, column, n)
    Ŝ = view(T.scratch.spectral, :, column:column + n - 1)
    Ŝ .= ifelse.(T.degrees .< T.lmax, Ŝ .* damping, zero(eltype(Ŝ)))
    return nothing
end

# The densities `indices` from the synthesis of the pass (`_scalar_density!`), with the projected surface pressure
# and the projected water
function unpack_projected_scalars!(projected, water, model, T, c̄, column, indices)
    grid = model.grid
    dynamics = model.dynamics
    g = model.thermodynamic_constants.gravitational_acceleration
    Nz = size(grid, 3)
    for n in indices
        ρc, ρqˣ = projected[n], water[n]
        offset = (n - 1) * Nz
        c = view(T.scratch.grid, :, column + offset:column + offset + Nz - 1)
        launch!(grid.architecture, grid, :xyz, _scalar_density!, ρc, grid, c, view(c̄, :, offset+1:offset+Nz), ρqˣ,
                dynamics.pressure_coefficient, dynamics.surface_pressure_coefficient, dynamics.surface_pressure, g)
    end
    return nothing
end

# The scratch of the implicit vertical advection (`step_implicit_vertical_advection!`): columns of the grid
# scratch of the transform, free between the corrections of the last stage and the fill
function implicit_advection_scratch(op::BatchedOperator)
    Nz = length(op.layer_thickness)
    G = op.transform.scratch.grid
    return view(G, :, 1:Nz), view(G, :, Nz+1:2Nz)
end
