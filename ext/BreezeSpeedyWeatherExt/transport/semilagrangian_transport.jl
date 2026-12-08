#####
##### Semi-Lagrangian transport: the methods of the transport functions (transport/transport.jl) for the
##### tendencies without transport. Not yet implemented: they come with the semi-Lagrangian semi-implicit
##### time stepper (design/spectral_ext_layout.md §3 and §7):
#####
#####   compute_spectral_derivatives!       D per layer, ∇Φ and ∇Π only
#####   set_transport_mass_flux!            `dynamics.vertical_mass_flux = 0`, all of the mass flux of
#####                                       continuity in `op.implicit_advection.mass_flux`
#####   add_spectral_dynamics_tendencies!   Gpˢ = -g ΣD, Gu -= ∂ₓΦ + cᵖᵈ θᵖ Πˣ, Gv -= ∂ᵧΦ + cᵖᵈ θᵖ Πʸ
#####   add_spectral_scalar_transport!      nothing
#####   hold_tendency_mass_flux!            nothing
#####

semilagrangian_not_implemented(name) =
    throw(ErrorException("$name is not yet implemented for SemiLagrangianTransport: " *
                         "it comes with the semi-Lagrangian semi-implicit time stepper."))

compute_spectral_derivatives!(::SemiLagrangianTransport, model) = semilagrangian_not_implemented("compute_spectral_derivatives!")
set_transport_mass_flux!(::SemiLagrangianTransport, model) = semilagrangian_not_implemented("set_transport_mass_flux!")
add_spectral_dynamics_tendencies!(::SemiLagrangianTransport, model, θᵖ) = semilagrangian_not_implemented("add_spectral_dynamics_tendencies!")
add_spectral_scalar_transport!(::SemiLagrangianTransport, model, names = nothing) = semilagrangian_not_implemented("add_spectral_scalar_transport!")
hold_tendency_mass_flux!(::SemiLagrangianTransport, model) = semilagrangian_not_implemented("hold_tendency_mass_flux!")

# The time steppers that advance the tendencies need the transport in them
check_transport(::SemiLagrangianTransport, timestepper) = nothing
transportless_tendencies_error(timestepper) =
    throw(ArgumentError("$(summary(timestepper)) advances the tendencies of the model, which hold no transport " *
                        "with SemiLagrangianTransport."))

check_transport(::SemiLagrangianTransport, timestepper::SSPRungeKutta3) = transportless_tendencies_error(timestepper)
