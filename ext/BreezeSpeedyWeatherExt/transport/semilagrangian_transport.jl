#####
##### Semi-Lagrangian transport: the methods of the transport functions (transport/transport.jl) for the
##### tendencies without transport, for the semi-Lagrangian semi-implicit time stepper (steppers/sisl_time_stepping.jl;
##### design/spectral_ext_layout.md §3 and §7, slbench answers Q1–Q11):
#####
#####   compute_spectral_derivatives!       D per layer, ∇Φ and ∇Π only
#####   set_transport_mass_flux!            `dynamics.vertical_mass_flux = 0`, all of the mass flux of
#####                                       continuity in `op.implicit_advection.mass_flux`
#####   add_spectral_dynamics_tendencies!   Gpˢ = -g ΣD, Gu -= ∂ₓΦ + cᵖᵈ θᵖ Πˣ, Gv -= ∂ᵧΦ + cᵖᵈ θᵖ Πʸ
#####   add_spectral_scalar_transport!      nothing
#####   hold_tendency_mass_flux!            nothing
#####

# D per layer (continuity), ∇Φ and ∇Π. No vorticity, no kinetic energy, no flux of χ: the trajectories carry the
# transport (Q1, Q5, Q6). `compute_flux_divergences!` also forms Fθ, which the SL tendencies do not read.
function compute_spectral_derivatives!(::SemiLagrangianTransport, model)
    op = sisl_operator(model)
    T = sisl_batched_transform(model)
    isnothing(T) || return sisl_batched_derivatives!(model, op, T)   # steppers/batched_sisl.jl
    G = op.grid_scratch
    u = columns(model.velocities.u)
    v = columns(model.velocities.v)
    ρ = columns(model.dynamics.density)
    χ = columns(flux_carried_value(model.formulation))
    Φ = columns(model.dynamics.geopotential)
    Π = columns(model.dynamics.exner_function)

    compute_flux_divergences!(model.grid, model, op, u, v, ρ, χ)

    grid_data(G.work) .= Φ
    grid_gradient!(G.Eˣ, G.Eʸ, G.work, op)
    grid_data(G.work) .= Π
    grid_gradient!(G.Πˣ, G.Πʸ, G.work, op)
    return nothing
end

# The divergence that `compute_spectral_derivatives!` above wrote is in SISL's own scratch, not in the dynamics' (a batched
# dynamics keeps its D in the transform's packed scratch, which the SL step never fills)
mass_flux_divergence(::SemiLagrangianTransport, model) = grid_data(sisl_operator(model).grid_scratch.D)
exner_gradient_fields(::SemiLagrangianTransport, model) = exner_gradient_fields(sisl_operator(model))   # ∇Π, likewise

# All of the vertical mass flux of continuity goes to `op.implicit_advection.mass_flux`, where the trajectories read
# it, and `dynamics.vertical_mass_flux = 0`, so that the column kernels of Breeze add no vertical transport (Q3).
@kernel function _defer_vertical_mass_flux!(ρw, Wⁱ, grid)
    i, j = @index(Global, NTuple)
    Nz = size(grid, 3)
    @inbounds for k in 1:Nz+1
        Wⁱ[i, k] = ρw[i, j, k]
        ρw[i, j, k] = zero(grid)
    end
end

function set_transport_mass_flux!(::SemiLagrangianTransport, model)
    dynamics = model.dynamics
    grid = model.grid
    ia = dynamics.discretization.implicit_advection
    launch!(grid.architecture, grid, :xy, _defer_vertical_mass_flux!, dynamics.vertical_mass_flux, ia.mass_flux, grid)
    ia.active[] = false   # no implicit vertical advection step under SL: the trajectories take the deferred flux
    return nothing
end

# Gpˢ = −g ΣD, Gu −= ∂ₓΦ + cᵖᵈ θᵖ Πˣ, Gv −= ∂ᵧΦ + cᵖᵈ θᵖ Πʸ. No Coriolis (exact rotation in the trajectory, Q5);
# Gρχ gets no transport term (Q1 (a): SISL carries χ and rebuilds ρχ from the new layer mass).
@kernel function _add_transportless_spectral_tendencies!(Gpˢ, Gu, Gv, grid, θ, D, Φˣ, Φʸ, Πˣ, Πʸ, cᵖᵈ, g)
    i, j = @index(Global, NTuple)
    Nz = size(grid, 3)
    ΣD = zero(grid)
    @inbounds for k in 1:Nz
        ΣD += D[i, k]
        Gu[i, j, k] -= Φˣ[i, k] + cᵖᵈ * θ[i, j, k] * Πˣ[i, k]
        Gv[i, j, k] -= Φʸ[i, k] + cᵖᵈ * θ[i, j, k] * Πʸ[i, k]
    end
    @inbounds Gpˢ[i, j, 1] = - g * ΣD
end

function add_spectral_dynamics_tendencies!(::SemiLagrangianTransport, model, θᵖ)
    grid = model.grid
    G = sisl_operator(model).grid_scratch
    Gⁿ = model.timestepper.Gⁿ
    cᵖᵈ = model.thermodynamic_constants.dry_air.heat_capacity
    g = model.thermodynamic_constants.gravitational_acceleration
    launch!(grid.architecture, grid, :xy, _add_transportless_spectral_tendencies!,
            Gⁿ.pˢ, Gⁿ.u, Gⁿ.v, grid, θᵖ, grid_data(G.D),
            grid_data(G.Eˣ), grid_data(G.Eʸ), grid_data(G.Πˣ), grid_data(G.Πʸ), cᵖᵈ, g)
    return nothing
end

# The scalars (water, tracers) are carried by the trajectories (Q2 (a))
add_spectral_scalar_transport!(::SemiLagrangianTransport, model, names = nothing) = nothing

# No implicit vertical advection step to hold a flux for
hold_tendency_mass_flux!(::SemiLagrangianTransport, model) = nothing

# The time steppers that advance the tendencies need the transport in them
check_transport(::SemiLagrangianTransport, timestepper) = nothing
transportless_tendencies_error(timestepper) =
    throw(ArgumentError("$(summary(timestepper)) advances the tendencies of the model, which hold no transport " *
                        "with SemiLagrangianTransport."))

check_transport(::SemiLagrangianTransport, timestepper::SSPRungeKutta3) = transportless_tendencies_error(timestepper)

#####
##### The user's choice (decision 39): `AtmosphereModel(grid; advection = SemiLagrangian(), …)`
#####

"""
    SemiLagrangian()

Semi-Lagrangian transport of momentum, the thermodynamic variable, water and tracers for `HydrostaticSpectralDynamics`,
chosen through the `advection` keyword of `AtmosphereModel`. With the default time stepper it gives the two-time-level
semi-implicit semi-Lagrangian step (`:SemiLagrangianSemiImplicitStep`). Not exported (decision 39: the public name
needs sign-off).
"""
struct SemiLagrangian end

Base.summary(::SemiLagrangian) = "SemiLagrangian()"

# The transport of the spectral tendencies follows the momentum advection (hsd commit 3)
spectral_transport(::SemiLagrangian) = SemiLagrangianTransport()

# SL momentum has no Eulerian momentum scheme to validate
HydrostaticEquations.validate_hydrostatic_momentum_advection(::SemiLagrangian) = nothing

# The stepper follows from the advection through the materialization hook of the AtmosphereModel constructor
# (decision 39 amendment; hsd's src hook, the SISL method in steppers/sisl_time_stepping.jl)

# Plumbing of AtmosphereModel's advection keyword for a scheme that is not an Oceananigans advection scheme:
# - momentum: kept as it is (no order adaptation, nothing to materialize);
# - scalars: `advection = SemiLagrangian()` also sets the scalar advection. The SISL stepper transports water and tracers itself,
#   and under SemiLagrangianTransport the column kernels see a zero vertical mass flux, so the scalar scheme of the columns is only
#   used where Breeze builds Eulerian column fluxes that are not transport by the flow (sedimentation). It is the constructor's
#   default, Centered(order = 2).
Oceananigans.Advection.adapt_advection_order(advection::SemiLagrangian, grid::Oceananigans.Grids.AbstractGrid) = advection
Oceananigans.Advection.materialize_advection(advection::SemiLagrangian, grid) = advection
Oceananigans.Models.validate_tracer_advection(::SemiLagrangian, grid) = Oceananigans.Advection.Centered(eltype(grid); order = 2), NamedTuple()
