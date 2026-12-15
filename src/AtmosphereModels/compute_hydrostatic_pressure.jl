#####
##### Compute hydrostatic pressure
#####

using ..Thermodynamics: mixture_gas_constant, surface_pressure_from_cell_center
using Oceananigans.Operators: Δzᶜᶜᶜ
using Oceananigans.BoundaryConditions: fill_halo_regions!

@kernel function _compute_hydrostatic_pressure!(ph, grid, p, ρ, temperature, specific_prognostic_moisture,
                                                microphysics, microphysical_fields, constants)
    i, j = @index(Global, NTuple)

    Nz = grid.Nz
    g = constants.gravitational_acceleration

    @inbounds begin
        # The integration starts at the bottom face of this column, so it must start from the
        # pressure *there*, not from the z = 0 datum: on a terrain-following grid the bottom face
        # is the terrain surface and the two differ by O(ρgh) per column. Diagnose it from the live
        # state by extrapolating the first cell center down half a cell, which is independent of
        # where the reference-pressure datum sits.
        p_interface_bottom = surface_pressure_from_cell_center(i, j, 1, grid, p, ρ, g)

        # Compute cell-mean pressure and interface pressures in a single pass
        for k in 1:Nz
            T_k = temperature[i, j, k]
            Δz = Δzᶜᶜᶜ(i, j, k, grid)

            # The scale height uses the mixture gas constant, with moisture partitioned the same
            # way as in the equation of state, so that p = ρ Rᵐ T holds along the integration.
            qᵛᵉ = specific_prognostic_moisture[i, j, k]
            q = grid_moisture_fractions(i, j, k, grid, microphysics, ρ[i, j, k], qᵛᵉ, microphysical_fields)
            Rᵐ = mixture_gas_constant(q, constants)
            H = Rᵐ * T_k / g

            # Compute cell-mean pressure analytically for an isothermal grid
            ph[i, j, k] = p_interface_bottom * (H / Δz) * (1 - exp(-Δz / H))

            # Compute pressure at top interface of this cell (becomes bottom for next cell)
            p_interface_bottom = exp(-Δz / H) * p_interface_bottom
        end
    end
end

function compute_hydrostatic_pressure!(ph, model)
    grid = model.grid
    arch = grid.architecture

    launch!(arch, grid, :xy, _compute_hydrostatic_pressure!,
            ph, grid, dynamics_pressure(model.dynamics), total_density(model.dynamics),
            model.temperature, specific_prognostic_moisture(model),
            model.microphysics, model.microphysical_fields, model.thermodynamic_constants)

    fill_halo_regions!(ph)

    return ph
end
