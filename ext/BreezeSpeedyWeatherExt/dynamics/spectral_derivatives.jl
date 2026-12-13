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

compute_spectral_derivatives!(transport::EulerianSpectralTransport, model) =
    compute_spectral_derivatives!(transport, model, model.dynamics.discretization.transform)

# Field by field, with the transforms of SpeedyTransforms; the batched transform has its own method
function compute_spectral_derivatives!(::EulerianSpectralTransport, model, transform)
    op = model.dynamics.discretization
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
    curl!(S.c, S.a, S.b, op.transform; radius=op.radius)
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

# The mass flux divergence of each layer, which continuity reads (the batched transform has its own method)
mass_flux_divergence(op) = grid_data(op.grid_scratch.D)
# The divergence where `compute_spectral_derivatives!(transport, model)` left it: the dynamics' operator, unless the
# transport keeps its own (SemiLagrangianTransport: the SISL stepper's operator, transport/semilagrangian_transport.jl)
mass_flux_divergence(transport, model) = mass_flux_divergence(model.dynamics.discretization)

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
