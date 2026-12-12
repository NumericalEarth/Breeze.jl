#####
##### Eulerian transport: the spectral flux form of the scalars, and the vertical advection of momentum
#####

# The flux divergences of the transported densities are taken out of their tendencies with the dynamics
# tendencies (`_add_batched_spectral_tendencies!`), from the fluxes that the derivatives of the state transform
add_spectral_scalar_transport!(::EulerianSpectralTransport, model, names = transported_scalar_names(model)) = nothing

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
