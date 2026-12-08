#####
##### The prognostic densities that the spectral dynamics carries
#####

# The model reaches the thermodynamic formulation through the interface of the hydrostatic cores
# (`hydrostatic_formulation_interface.jl`): χ = `flux_carried_value(formulation)` is the specific
# variable that the mass flux carries, and ρχ = `thermodynamic_density(formulation)` its density.

# The prognostic densities that the mass flux carries besides the thermodynamic density: whatever
# `AtmosphereModel` has built. Of these the model has two classes, which the spectral flux form
# transports alike, each at its value per unit of total mass:
#
#   - the densities of water, which carry mass: the moisture density and the condensate masses that
#     the microphysics scheme declares (`AtmosphereModels.moisture_forcing_names`). They are part of
#     the surface pressure, of the mass of the layers and of the buoyancy.
#   - every other density, which is passive: the other moments of the scheme (number, rime, volume),
#     aerosol, the tracers of the user and of the closures.
#
# Dry air carries its tracers only: its moisture density is zero and stays so (`validate_dry_state`).
transported_scalar_names(model::DrySpectralHydrostaticModel) = keys(model.tracers)

function transported_scalar_names(model::MoistSpectralHydrostaticModel)
    ρχ_name = thermodynamic_density_name(model.formulation)
    return filter(name -> name !== ρχ_name, Breeze.TimeSteppers.layer_mass_scalar_names(model))
end

water_mass_names(model::MoistSpectralHydrostaticModel) = AtmosphereModels.moisture_forcing_names(model.microphysics)
