#####
##### Eulerian transport: the spectral flux form of the scalars, and the vertical advection of momentum
#####

@kernel function _subtract_layer_flux_divergence!(Gρq, grid, F)
    i, j, k = @index(Global, NTuple)
    @inbounds Gρq[i, j, k] -= F[i, k] / Δzᶜᶜᶜ(i, j, k, grid)
end

# ∂ₜ(ρc) -= ∇·(m c 𝐕) / Δz for every transported density (`transported_scalar_names`), with its value per
# unit total mass c = ρc / ρ and the mass flux m𝐕 whose divergence D is that of continuity: the vertical
# flux form of `scalar_tendency`, carried by the mass flux of the same D, completes it. One density at a
# time, through the same scratch: the kernels take one field whatever the number of tracers. Unbounded.
add_spectral_scalar_transport!(transport::EulerianSpectralTransport, model, names = transported_scalar_names(model)) =
    add_spectral_scalar_transport!(transport, model, names, model.dynamics.horizontal_operator.transform)

# Field by field; the batched transform takes the fluxes with the derivatives and their divergences with
# the dynamics tendencies (its methods of `compute_spectral_derivatives!` and `add_spectral_dynamics_tendencies!`)
function add_spectral_scalar_transport!(::EulerianSpectralTransport, model, names, transform)
    isempty(names) && return nothing
    grid = model.grid
    op = model.dynamics.horizontal_operator
    G = op.grid_scratch
    c = op.coslat
    Gⁿ = model.timestepper.Gⁿ
    prognostic = Oceananigans.prognostic_fields(model)

    u = columns(model.velocities.u)
    v = columns(model.velocities.v)
    ρ = columns(model.dynamics.density)
    m = grid_data(G.work)
    layer_mass_weights!(m, grid, model, op)

    for name in names
        if name ∈ keys(model.tracers)
            # `update_state!` holds the tracers as their values per unit mass while it builds the tendencies
            q = columns(model.tracers[name])
            grid_data(G.U) .= m .* u ./ c .* q
            grid_data(G.V) .= m .* v ./ c .* q
        else
            ρq = columns(prognostic[name])
            grid_data(G.U) .= m .* u ./ c .* (ρq ./ ρ)
            grid_data(G.V) .= m .* v ./ c .* (ρq ./ ρ)
        end
        grid_divergence!(G.Fq, G.U, G.V, op)
        launch!(grid.architecture, grid, :xyz, _subtract_layer_flux_divergence!, Gⁿ[name], grid, grid_data(G.Fq))
    end

    return nothing
end

#####
##### Momentum advection on the column grid: the horizontal advection and its metric terms are in the
##### spectral vector-invariant tendency; Breeze keeps the vertical advection by the mass flux of continuity.
#####

@inline HydrostaticEquations.momentum_advection_u(i, j, k, grid::ColumnGrid, advection, ρ, ρw, u, v) =
    vertical_advection_u(i, j, k, grid, advection, ρ, ρw, u)

@inline HydrostaticEquations.momentum_advection_v(i, j, k, grid::ColumnGrid, advection, ρ, ρw, u, v) =
    vertical_advection_v(i, j, k, grid, advection, ρ, ρw, v)

@inline HydrostaticEquations.momentum_advection_u(i, j, k, grid::ColumnGrid, advection::VectorInvariant, ρ, ρw, u, v) =
    vertical_advection_u(i, j, k, grid, advection.vertical_advection_scheme, ρ, ρw, u)

@inline HydrostaticEquations.momentum_advection_v(i, j, k, grid::ColumnGrid, advection::VectorInvariant, ρ, ρw, u, v) =
    vertical_advection_v(i, j, k, grid, advection.vertical_advection_scheme, ρ, ρw, v)
