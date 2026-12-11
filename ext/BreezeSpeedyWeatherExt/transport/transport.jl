#####
##### The transport schemes of the spectral dynamics
#####
##### The dynamics core (the pressure-gradient force, the Coriolis force, continuity, the expansion work and
##### the physics of the stages) is the same for every time stepper. What carries the momentum and the
##### scalars is the transport scheme of the time stepper:
#####
#####   - `EulerianSpectralTransport`: the vector-invariant momentum advection and the spectral flux form of
#####     the scalars are part of the tendencies, with the vertical advection of the column kernels;
#####   - `SemiLagrangianTransport`: the tendencies hold no transport, which the time stepper does along
#####     its trajectories.
#####
##### The scheme is a trait of the type of the momentum advection of the model, `spectral_transport(advection)`:
##### the `advection` (or `momentum_advection`) keyword of `AtmosphereModel` selects it, and the time stepper
##### follows from it (`AtmosphereModels.materialize_timestepper`). Six functions
##### take the scheme as their first argument, and nothing else depends on it:
#####
#####   compute_spectral_derivatives!(transport, model)             (dynamics/spectral_derivatives.jl)
#####   set_transport_mass_flux!(transport, model)                  (here)
#####   add_spectral_dynamics_tendencies!(transport, model, θᵖ)     (dynamics/tendencies.jl)
#####   add_spectral_scalar_transport!(transport, model, names)     (transport/eulerian_spectral_transport.jl)
#####   hold_tendency_mass_flux!(transport, model)                  (transport/implicit_vertical_advection.jl)
#####   check_transport(transport, timestepper)                     (here)
#####
##### The column kernels of the vertical advection (of the momentum, of the thermodynamic variable and of
##### the scalars) are those of `HydrostaticEquations` and read one field, `dynamics.vertical_mass_flux`:
##### a transport scheme controls them by what `set_transport_mass_flux!` leaves there, the rest of the
##### mass flux of continuity being in `op.implicit_advection.mass_flux`.
#####

abstract type AbstractSpectralTransport end

struct EulerianSpectralTransport <: AbstractSpectralTransport end
struct SemiLagrangianTransport <: AbstractSpectralTransport end

Base.summary(::EulerianSpectralTransport) = "EulerianSpectralTransport"
Base.summary(::SemiLagrangianTransport) = "SemiLagrangianTransport"

# The trait. Every advection scheme of Breeze and of Oceananigans is Eulerian: on the column grid the
# spectral dynamics takes its vertical scheme and does the horizontal transport itself. A semi-Lagrangian
# advection type gives `SemiLagrangianTransport()` with its own method.
spectral_transport(advection) = EulerianSpectralTransport()
spectral_transport(model::AtmosphereModel) = spectral_transport(model.advection.momentum)

# The vertical mass flux that the column kernels of the tendencies read, once continuity has diagnosed
# all of it in `dynamics.vertical_mass_flux`. Eulerian: the part below the Courant limit of the
# implicit-explicit vertical advection stays, the rest goes to the operator.
set_transport_mass_flux!(::EulerianSpectralTransport, model) = split_vertical_mass_flux!(model)

# Whether the time stepper can advance the model with this transport: a time stepper that advances
# the tendencies needs the transport in them
check_transport(::EulerianSpectralTransport, timestepper) = nothing
