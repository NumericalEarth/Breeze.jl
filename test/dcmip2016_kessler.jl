include(joinpath(@__DIR__, "setup.jl"))

using Breeze
using Test
using Oceananigans
using Oceananigans.TimeSteppers: update_state!
using Breeze.AtmosphereModels: microphysics_model_update!, bottom_precipitation_flux
using Breeze.Microphysics: DCMIP2016KesslerMicrophysics, kessler_terminal_velocity, saturation_adjustment_coefficient,
    step_kessler_microphysics, sedimentation_substeps
using Breeze.Thermodynamics:
    MoistureMassFractions,
    mixture_heat_capacity,
    vapor_equivalent_heat_capacity,
    vapor_equivalent_gas_constant,
    absolute_zero_latent_heat,
    saturation_specific_humidity,
    PlanarLiquidSurface,
    TetensFormula

#####
##### Helper functions
#####

# θˡⁱ = (cᵖᵐ T - ℒˡ₀ qˡ) / (ĉᵖ Π̂) with Π̂ = (p / p₀)^(R̂ / ĉᵖ), and its inverse
function liquid_ice_ĉᵖΠ(p, p₀, q, constants)
    ĉᵖ = vapor_equivalent_heat_capacity(q, constants)
    return ĉᵖ * (p / p₀)^(vapor_equivalent_gas_constant(q, constants) / ĉᵖ)
end

liquid_ice_potential_temperature(T, p, p₀, q, constants) =
    (mixture_heat_capacity(q, constants) * T - absolute_zero_latent_heat(constants, constants.liquid) * q.liquid) /
    liquid_ice_ĉᵖΠ(p, p₀, q, constants)

liquid_ice_temperature(θ, p, p₀, q, constants) =
    (liquid_ice_ĉᵖΠ(p, p₀, q, constants) * θ + absolute_zero_latent_heat(constants, constants.liquid) * q.liquid) /
    mixture_heat_capacity(q, constants)

mass_fraction_to_mixing_ratio(q, qᵗ) = q / (1 - qᵗ)
mixing_ratio_to_mass_fraction(r, rᵗ) = r / (1 + rᵗ)

#####
##### Reference implementation
#####

"""
    kessler_column_reference!(θ, ρᵛ, ρᶜˡ, ρʳ, ρ, ϱ, p, Δz, Δt, pˢᵗ, constants, microphysics, dry_air_coupled)

Plain-array column implementation of the DCMIP2016 Kessler step as Breeze applies it, written
with explicit formulas (no Breeze thermodynamic-state machinery) so the kernel can be checked
against it. Per sedimentation substep and cell: temperature from the prognostic `θˡⁱ`;
flux-form upwind sedimentation of the rain partial density on the finite-volume cell of
thickness `Δz`, at fixed temperature; then the local Kessler processes on dry-air mixing ratios
at fixed `θˡⁱ`, with the saturation adjustment linearized about `θˡⁱ`.

`ρ` is the density the thermodynamics sees (the reference density on the anelastic core, the
total density on the compressible core), `ϱ` the coupling density (equal to `ρ` on the anelastic
core; the dry-air density on the compressible core, `dry_air_coupled = true`). The dry-air density
carrying the mixing ratios is `ϱ` when `dry_air_coupled`, and `ϱ - ρᵗ` otherwise. Mutates the
arrays in place and returns the substep-mean surface rain mass flux.

Departures from the DCMIP2016 Fortran (`kessler.f90` in [DOI: 10.5281/zenodo.1298671](https://doi.org/10.5281/zenodo.1298671)):
cell thickness instead of level spacing in the sedimentation divergence and CFL bound (the top cell
is a full cell, not a half cell); sedimentation moves the partial density `ρqʳ` (`= ρᵈ rʳ`) rather
than `ρ rʳ` with a fixed total density; the accretion rate sees the post-sedimentation rain; and
`θˡⁱ` is carried through phase change instead of incrementing `T` by `ℒˡᵣ Δrˡ / cᵖᵈ`; negative water
is not clipped; autoconversion cannot carry cloud below its threshold within a step; and the
saturation mixing ratio is formed with the dry fraction of the condensate-laden air.
"""
function kessler_column_reference!(θ, ρᵛ, ρᶜˡ, ρʳ, ρ, ϱ, p, Δz, Δt, pˢᵗ, constants, microphysics, dry_air_coupled)
    Nz = length(θ)
    FT = eltype(θ)

    # Thermodynamic constants
    cᵖᵈ = constants.dry_air.heat_capacity
    cᵖᵛ = constants.vapor.heat_capacity
    cˡ  = constants.liquid.heat_capacity
    Rᵈ  = constants.molar_gas_constant / constants.dry_air.molar_mass
    Rᵛ  = constants.molar_gas_constant / constants.vapor.molar_mass
    # Latent heat of vaporization extrapolated to absolute zero, ℒ(T) = ℒ₀ + (cᵖᵛ - cˡ) T
    ℒ₀  = constants.liquid.reference_latent_heat - (cᵖᵛ - cˡ) * constants.energy_reference_temperature
    a   = constants.saturation_vapor_pressure.liquid_coefficient
    δT  = constants.saturation_vapor_pressure.liquid_temperature_offset
    T_DCMIP2016 = microphysics.dcmip_temperature_scale

    # Microphysics parameters
    k₁   = microphysics.autoconversion_rate
    rᶜˡ★ = microphysics.autoconversion_threshold
    k₂   = microphysics.accretion_rate
    βᵃᶜᶜ = microphysics.accretion_exponent
    Cᵨ   = microphysics.density_scale
    Cᵉᵛ₁   = microphysics.evaporation_ventilation_coefficient_1
    Cᵉᵛ₂   = microphysics.evaporation_ventilation_coefficient_2
    βᵉᵛ₁   = microphysics.evaporation_ventilation_exponent_1
    βᵉᵛ₂   = microphysics.evaporation_ventilation_exponent_2
    Cᵈⁱᶠᶠ  = microphysics.diffusivity_coefficient
    Cᵗʰᵉʳᵐ = microphysics.thermal_conductivity_coefficient
    cfl = microphysics.substep_cfl

    dry_density(k, ρᵗ) = dry_air_coupled ? ϱ[k] : ϱ[k] - ρᵗ

    # Mixture properties from dry-air mixing ratios (rᵗ = rᵛ + rˡ): the moist heat capacity cᵖᵐ,
    # and the vapor-equivalent ĉᵖ = qᵈ cᵖᵈ + qᵗ cᵖᵛ and R̂ = qᵈ Rᵈ + qᵗ Rᵛ (all water as vapor),
    # which depend on the total water only
    function mixture(rᵛ, rˡ)
        rᵗ = rᵛ + rˡ
        qᵛ = rᵛ / (1 + rᵗ)
        qˡ = rˡ / (1 + rᵗ)
        qᵗ = qᵛ + qˡ
        qᵈ = 1 - qᵗ
        cᵖᵐ = qᵈ * cᵖᵈ + qᵛ * cᵖᵛ + qˡ * cˡ
        ĉᵖ = qᵈ * cᵖᵈ + qᵗ * cᵖᵛ
        R̂ = qᵈ * Rᵈ + qᵗ * Rᵛ
        return qᵗ, qˡ, cᵖᵐ, ĉᵖ, R̂
    end

    # ĉᵖ Π̂ θˡⁱ = cᵖᵐ T - ℒ₀ qˡ with Π̂ = (p / pˢᵗ)^(R̂ / ĉᵖ) (the vapor-equivalent Exner exponent,
    # the default of the models checked against this reference), and its inverse
    function temperature_of(θᵏ, rᵛ, rˡ, pᵏ)
        _, qˡ, cᵖᵐ, ĉᵖ, R̂ = mixture(rᵛ, rˡ)
        Π̂ = (pᵏ / pˢᵗ)^(R̂ / ĉᵖ)
        return (ĉᵖ * Π̂ * θᵏ + ℒ₀ * qˡ) / cᵖᵐ
    end

    function potential_temperature_of(T, rᵛ, rˡ, pᵏ)
        _, qˡ, cᵖᵐ, ĉᵖ, R̂ = mixture(rᵛ, rˡ)
        Π̂ = (pᵏ / pˢᵗ)^(R̂ / ĉᵖ)
        return (cᵖᵐ * T - ℒ₀ * qˡ) / (ĉᵖ * Π̂)
    end

    # ∂T/∂rˡ at fixed θˡⁱ, p and rᵗ (vapor → liquid): ĉᵖ Π̂ is fixed, so cᵖᵐ T - ℒ₀ qˡ is, and
    # ∂T/∂qˡ = (ℒ₀ - (cˡ - cᵖᵛ) T) / cᵖᵐ = ℒ(T) / cᵖᵐ
    function temperature_slope(θᵏ, rᵛ, rˡ, pᵏ)
        qᵗ, _, cᵖᵐ, _, _ = mixture(rᵛ, rˡ)
        T = temperature_of(θᵏ, rᵛ, rˡ, pᵏ)
        ∂T∂qˡ = (ℒ₀ - (cˡ - cᵖᵛ) * T) / cᵖᵐ
        return ∂T∂qˡ * (1 - qᵗ)
    end

    # Negative inputs pass through unclipped (as in the kernel); rates use non-negative parts.
    # The rain flux out of a cell is limited to its content, and a cell keeps the complement.
    outflow(ρʳᵏ, 𝕎ʳᵏ, Δzᵏ, Δtᵏ) = max(0, ρʳᵏ) * min(𝕎ʳᵏ, Δzᵏ / Δtᵏ)
    retained(ρʳᵏ, 𝕎ʳᵏ, Δzᵏ, Δtᵏ) = ρʳᵏ > 0 ? ρʳᵏ * (1 - min(𝕎ʳᵏ * Δtᵏ / Δzᵏ, 1)) : ρʳᵏ

    𝕎ʳ = zeros(FT, Nz)
    ρ₁ = ρ[1]
    function update_terminal_velocities!()
        for k in 1:Nz
            rʳ = ρʳ[k] / dry_density(k, ρᵛ[k] + ρᶜˡ[k] + ρʳ[k])
            𝕎ʳ[k] = kessler_terminal_velocity(rʳ, ρ[k], ρ₁, microphysics)
        end
    end
    update_terminal_velocities!()

    # Sedimentation CFL on every cell's thickness
    max_Δt = Δt
    for k in 1:Nz
        max_Δt = min(max_Δt, cfl * Δz[k] / 𝕎ʳ[k])
    end
    Ns = max(1, ceil(Int, Δt / max_Δt))
    Δtₛ = Δt / Ns
    surface_mass_flux = zero(FT)

    for s in 1:Ns
        surface_mass_flux += outflow(ρʳ[1], 𝕎ʳ[1], Δz[1], Δtₛ)

        for k in 1:Nz
            # Temperature of the incoming state
            ρᵈ₀ = dry_density(k, ρᵛ[k] + ρᶜˡ[k] + ρʳ[k])
            T = temperature_of(θ[k], ρᵛ[k] / ρᵈ₀, (ρᶜˡ[k] + ρʳ[k]) / ρᵈ₀, p[k])

            # Upwind flux-form sedimentation of the rain partial density (cell k+1 is still
            # at its start-of-substep value)
            Fᵗᵒᵖ = k < Nz ? outflow(ρʳ[k+1], 𝕎ʳ[k+1], Δz[k+1], Δtₛ) : zero(FT)
            ρʳ[k] = retained(ρʳ[k], 𝕎ʳ[k], Δz[k], Δtₛ) + Δtₛ * Fᵗᵒᵖ / Δz[k]

            # Post-sedimentation mixing ratios; θˡⁱ after sedimentation at fixed T
            ρᵈ = dry_density(k, ρᵛ[k] + ρᶜˡ[k] + ρʳ[k])
            rᵛ = ρᵛ[k] / ρᵈ
            rᶜˡ = ρᶜˡ[k] / ρᵈ
            rʳ = ρʳ[k] / ρᵈ
            θ₁ = potential_temperature_of(T, rᵛ, rᶜˡ + rʳ, p[k])
            ∂T∂rˡ = temperature_slope(θ₁, rᵛ, rᶜˡ + rʳ, p[k])
            f₅ = a * T_DCMIP2016 * ∂T∂rˡ

            # Autoconversion (capped at the excess over the threshold) and accretion (KW eq. 2.13)
            rᶜˡ⁺ = max(0, rᶜˡ)
            excess = max(0, rᶜˡ⁺ - rᶜˡ★)
            ΔrᴬΔt = min(Δtₛ * k₁ * excess, excess)
            denom = 1 + Δtₛ * k₂ * max(0, rʳ)^βᵃᶜᶜ
            Δrᴾ = rᶜˡ⁺ - (rᶜˡ⁺ - ΔrᴬΔt) / denom
            rᶜˡ = rᶜˡ - Δrᴾ
            rʳ = rʳ + Δrᴾ

            # Saturation adjustment: one Newton step linearized about θˡⁱ. The saturation specific
            # humidity is at the thermodynamic state density of the post-sedimentation state —
            # ρᵈ (1 + rᵗ) on the dry-air-coupled core, p / (Rᵐ T) at fixed pressure — and becomes a
            # mixing ratio through the dry fraction of that (condensate-laden) air.
            rᵗ = rᵛ + rᶜˡ + rʳ
            qᵛᵏ = rᵛ / (1 + rᵗ)
            qᵗᵏ = rᵗ / (1 + rᵗ)
            ρᵗʰ = dry_air_coupled ? ρᵈ * (1 + rᵗ) : p[k] / (((1 - qᵗᵏ) * Rᵈ + qᵛᵏ * Rᵛ) * T)
            qᵛ⁺ = saturation_specific_humidity(T, ρᵗʰ, constants, PlanarLiquidSurface())
            rᵛ⁺ = qᵛ⁺ * (1 + rᵗ)
            Δrˢᵃᵗ = (rᵛ - rᵛ⁺) / (1 + rᵛ⁺ * f₅ / (T - δT)^2)

            # Rain evaporation (KW eq. 2.14)
            ρᵏ = ρ[k] * Cᵨ
            ρrʳ = ρᵏ * max(0, rʳ)
            Vᵉᵛ = (Cᵉᵛ₁ + Cᵉᵛ₂ * ρrʳ^βᵉᵛ₁) * ρrʳ^βᵉᵛ₂
            Dᵗʰ = Cᵈⁱᶠᶠ / (p[k] * rᵛ⁺) + Cᵗʰᵉʳᵐ
            Δrᵛ⁺ = max(0, rᵛ⁺ - rᵛ)
            Ėʳ = Vᵉᵛ / Dᵗʰ * Δrᵛ⁺ / (ρᵏ * rᵛ⁺ + FT(1e-20))
            Δrᴱmax = max(0, -Δrˢᵃᵗ - max(0, rᶜˡ))
            Δrᴱ = min(min(Δtₛ * Ėʳ, Δrᴱmax), max(0, rʳ))

            Δrᶜ = max(Δrˢᵃᵗ, -max(0, rᶜˡ))
            rᵛ = rᵛ - Δrᶜ + Δrᴱ
            rᶜˡ = rᶜˡ + Δrᶜ
            rʳ = rʳ - Δrᴱ

            # Write back: partial densities on the (unchanged) dry-air density, θˡⁱ conserved
            # through the phase change
            ρᵛ[k] = ρᵈ * rᵛ
            ρᶜˡ[k] = ρᵈ * rᶜˡ
            ρʳ[k] = ρᵈ * rʳ
            θ[k] = θ₁
        end

        s < Ns && update_terminal_velocities!()
    end

    return surface_mass_flux / Ns
end

"""
    dcmip2016_fortran_kessler!(T, qᵛ, qᶜˡ, qʳ, ρ, p, Δt, z, constants, microphysics)

The **legacy** reference: a direct translation of the DCMIP2016 Fortran Kessler algorithm
(`kessler.f90` in [DOI: 10.5281/zenodo.1298671](https://doi.org/10.5281/zenodo.1298671)) with
the modifications the original Breeze port made to carry `θˡⁱ`: level spacing `z[k+1] - z[k]`
and a half cell at the top in the sedimentation divergence and CFL bound, dry-air mixing
ratios on `sedimentation_density`, the accretion rate on the pre-sedimentation rain, and
`T += ℒˡᵣ Δrˡ / cᵖᵈ` after the partition update. Kept verbatim (only renamed) so that the parts
of the scheme this branch did not change — the process formulas, and the sedimentation of a
dry-air-carried rain on a uniform grid away from the top cell — remain checked against an
independent implementation. It is *not* the current algorithm (see
`kessler_column_reference!`), and exact whole-column agreement with it is no longer expected
where the physics was deliberately corrected.

Applies one microphysics time step to column arrays, including subcycling
for rain sedimentation CFL constraints. Returns the substep-mean surface rain mass flux.
"""
function dcmip2016_fortran_kessler!(T, qᵛ, qᶜˡ, qʳ, ρ, p, Δt, z, constants, microphysics;
                                             sedimentation_density = ρ,
                                             dry_air_coupled = false,
                                             isochoric = false)
    Nz = length(T)
    FT = eltype(T)

    # Thermodynamic constants
    ℒˡᵣ = constants.liquid.reference_latent_heat
    cᵖᵈ = constants.dry_air.heat_capacity

    # Saturation adjustment parameters
    f₅ = saturation_adjustment_coefficient(microphysics.dcmip_temperature_scale, constants)
    T_offset = constants.saturation_vapor_pressure.liquid_temperature_offset

    # Autoconversion and accretion parameters
    k₁   = microphysics.autoconversion_rate
    rᶜˡ★ = microphysics.autoconversion_threshold
    k₂   = microphysics.accretion_rate
    βᵃᶜᶜ = microphysics.accretion_exponent
    Cᵨ   = microphysics.density_scale

    # Evaporation parameters
    Cᵉᵛ₁   = microphysics.evaporation_ventilation_coefficient_1
    Cᵉᵛ₂   = microphysics.evaporation_ventilation_coefficient_2
    βᵉᵛ₁   = microphysics.evaporation_ventilation_exponent_1
    βᵉᵛ₂   = microphysics.evaporation_ventilation_exponent_2
    Cᵈⁱᶠᶠ  = microphysics.diffusivity_coefficient
    Cᵗʰᵉʳᵐ = microphysics.thermal_conductivity_coefficient

    cfl = microphysics.substep_cfl
    p₀ = 100000.0

    # Initialize θˡⁱ from T
    θˡⁱ = zeros(FT, Nz)
    for k = 1:Nz
        qˡ = qᶜˡ[k] + qʳ[k]
        q = MoistureMassFractions(qᵛ[k], qˡ)
        θˡⁱ[k] = liquid_ice_potential_temperature(T[k], p[k], p₀, q, constants)
    end

    # Convert mass fractions to mixing ratios and compute terminal velocities
    rᵛ = zeros(FT, Nz)
    rᶜˡ = zeros(FT, Nz)
    rʳ = zeros(FT, Nz)
    𝕎ʳ = zeros(FT, Nz)

    ρ₁ = ρ[1]
    max_Δt = Δt

    for k = 1:Nz
        qᵗ = qᵛ[k] + qᶜˡ[k] + qʳ[k]
        rᵛ[k] = qᵛ[k] / (1 - qᵗ)
        rᶜˡ[k] = qᶜˡ[k] / (1 - qᵗ)
        rʳ[k] = qʳ[k] / (1 - qᵗ)
        𝕎ʳ[k] = kessler_terminal_velocity(rʳ[k], ρ[k], ρ₁, microphysics)

        if k < Nz && 𝕎ʳ[k] > 0
            Δz = z[k+1] - z[k]
            max_Δt = min(max_Δt, cfl * Δz / 𝕎ʳ[k])
        end
    end

    # Subcycling
    Ns = max(1, ceil(Int, Δt / max_Δt))
    Δtₛ = Δt / Ns
    surface_mass_flux = zero(FT)

    for s = 1:Ns
        rᵗ₁ = rᵛ[1] + rᶜˡ[1] + rʳ[1]
        qʳ₁ = rʳ[1] / (1 + rᵗ₁)
        ρqʳ₁ = ifelse(dry_air_coupled,
                      sedimentation_density[1] * rʳ[1],
                      ρ[1] * qʳ₁)
        surface_mass_flux += ρqʳ₁ * 𝕎ʳ[1]

        zᵏ = z[1]

        for k = 1:Nz
            # Recover T from θˡⁱ
            rᵗ = rᵛ[k] + rᶜˡ[k] + rʳ[k]
            qᵛ_local = rᵛ[k] / (1 + rᵗ)
            qˡ_local = (rᶜˡ[k] + rʳ[k]) / (1 + rᵗ)

            q = MoistureMassFractions(qᵛ_local, qˡ_local)
            T[k] = liquid_ice_temperature(θˡⁱ[k], p[k], p₀, q, constants)

            # Rain sedimentation (upstream differencing)
            if k < Nz
                zᵏ⁺¹ = z[k+1]
                Δz = zᵏ⁺¹ - zᵏ
                flux_out = sedimentation_density[k+1] * rʳ[k+1] * 𝕎ʳ[k+1]
                flux_in = sedimentation_density[k] * rʳ[k] * 𝕎ʳ[k]
                Δr𝕎 = Δtₛ * (flux_out - flux_in) / (sedimentation_density[k] * Δz)
                zᵏ = zᵏ⁺¹
            else
                Δz_half = 0.5 * (z[k] - z[k-1])
                Δr𝕎 = -Δtₛ * rʳ[k] * 𝕎ʳ[k] / Δz_half
            end

            # Autoconversion and accretion (KW eq. 2.13)
            Aʳ = max(0.0, k₁ * (rᶜˡ[k] - rᶜˡ★))
            denom = 1.0 + Δtₛ * k₂ * rʳ[k]^βᵃᶜᶜ
            Δrᴾ = rᶜˡ[k] - (rᶜˡ[k] - Δtₛ * Aʳ) / denom

            rᶜˡ_new = max(0.0, rᶜˡ[k] - Δrᴾ)
            rʳ_new = max(0.0, rʳ[k] + Δrᴾ + Δr𝕎)

            # Saturation adjustment. The Fortran saturation mixing ratio depends on pressure and
            # temperature alone (rvs = 3.8 / p exp(...)), so on a fixed-pressure (anelastic) column
            # it is evaluated at the thermodynamic state density at (p, T), not at the density that
            # weights the rain. On the compressible core the update is isochoric: saturation is at ρ.
            ρᵗʰ = isochoric ? ρ[k] : p[k] / (mixture_gas_constant(q, constants) * T[k])
            qᵛ⁺ = saturation_specific_humidity(T[k], ρᵗʰ, constants, PlanarLiquidSurface())
            rᵛ⁺ = qᵛ⁺ / (1 - qᵛ⁺)
            Δrˢᵃᵗ = (rᵛ[k] - rᵛ⁺) / (1 + rᵛ⁺ * f₅ / (T[k] - T_offset)^2)

            # Rain evaporation (KW eq. 2.14)
            ρᵏ = ρ[k] * Cᵨ
            ρrʳ = ρᵏ * rʳ_new
            Vᵉᵛ = (Cᵉᵛ₁ + Cᵉᵛ₂ * ρrʳ^βᵉᵛ₁) * ρrʳ^βᵉᵛ₂
            Dᵗʰ = Cᵈⁱᶠᶠ / (p[k] * rᵛ⁺) + Cᵗʰᵉʳᵐ

            Δrᵛ⁺ = max(0.0, rᵛ⁺ - rᵛ[k])
            Ėʳ = Vᵉᵛ / Dᵗʰ * Δrᵛ⁺ / (ρᵏ * rᵛ⁺ + 1e-20)
            Δrᴱmax = max(0.0, -Δrˢᵃᵗ - rᶜˡ_new)
            Δrᴱ = min(min(Δtₛ * Ėʳ, Δrᴱmax), rʳ_new)

            Δrᶜ = max(Δrˢᵃᵗ, -rᶜˡ_new)

            # Update mixing ratios
            rᵛ_new = max(0.0, rᵛ[k] - Δrᶜ + Δrᴱ)
            rᶜˡ_final = rᶜˡ_new + Δrᶜ
            rʳ_final = rʳ_new - Δrᴱ

            # Update θˡⁱ via latent heating
            ΔT = (ℒˡᵣ / cᵖᵈ) * (Δrᶜ - Δrᴱ)
            T_new = T[k] + ΔT

            rᵗ_new = rᵛ_new + rᶜˡ_final + rʳ_final
            qᵛ_new = rᵛ_new / (1 + rᵗ_new)
            qˡ_new = (rᶜˡ_final + rʳ_final) / (1 + rᵗ_new)

            q_new = MoistureMassFractions(qᵛ_new, qˡ_new)
            θˡⁱ[k] = liquid_ice_potential_temperature(T_new, p[k], p₀, q_new, constants)

            rᵛ[k] = rᵛ_new
            rᶜˡ[k] = rᶜˡ_final
            rʳ[k] = rʳ_final
        end

        # Recalculate terminal velocities for next subcycle
        if s < Ns
            for k = 1:Nz
                𝕎ʳ[k] = kessler_terminal_velocity(rʳ[k], ρ[k], ρ₁, microphysics)
            end
        end
    end

    # Convert back to mass fractions and recover final T
    for k = 1:Nz
        rᵗ = rᵛ[k] + rᶜˡ[k] + rʳ[k]
        qᵛ[k] = rᵛ[k] / (1 + rᵗ)
        qᶜˡ[k] = rᶜˡ[k] / (1 + rᵗ)
        qʳ[k] = rʳ[k] / (1 + rᵗ)

        q = MoistureMassFractions(qᵛ[k], qᶜˡ[k] + qʳ[k])
        T[k] = liquid_ice_temperature(θˡⁱ[k], p[k], p₀, q, constants)
    end

    return surface_mass_flux / Ns
end

"""
    legacy_kessler_adjustment(rᵛ, rᶜˡ, rʳ, T, ρ, p, Δt, constants, microphysics)

The per-cell adjustment block of the DCMIP2016 Fortran (autoconversion and accretion,
saturation adjustment, rain evaporation) with its own `f₅ = a T_DCMIP2016 ℒˡᵣ / cᵖᵈ`,
extracted verbatim from `dcmip2016_fortran_kessler!` for a scalar comparison. The conversion of
the saturation specific humidity to a mixing ratio can be swapped (`saturation_mixing_ratio`) to
compare the rest of the block with the corrected conversion.
Returns `(rᵛ, rᶜˡ, rʳ, Δrˡ)`.
"""
function legacy_kessler_adjustment(rᵛ, rᶜˡ, rʳ, T, ρ, p, Δt, constants, microphysics;
                                   saturation_mixing_ratio = (qᵛ⁺, rᵗ) -> qᵛ⁺ / (1 - qᵛ⁺))
    f₅ = saturation_adjustment_coefficient(microphysics.dcmip_temperature_scale, constants)
    T_offset = constants.saturation_vapor_pressure.liquid_temperature_offset
    k₁   = microphysics.autoconversion_rate
    rᶜˡ★ = microphysics.autoconversion_threshold
    k₂   = microphysics.accretion_rate
    βᵃᶜᶜ = microphysics.accretion_exponent
    Cᵨ   = microphysics.density_scale
    Cᵉᵛ₁   = microphysics.evaporation_ventilation_coefficient_1
    Cᵉᵛ₂   = microphysics.evaporation_ventilation_coefficient_2
    βᵉᵛ₁   = microphysics.evaporation_ventilation_exponent_1
    βᵉᵛ₂   = microphysics.evaporation_ventilation_exponent_2
    Cᵈⁱᶠᶠ  = microphysics.diffusivity_coefficient
    Cᵗʰᵉʳᵐ = microphysics.thermal_conductivity_coefficient

    Aʳ = max(0.0, k₁ * (rᶜˡ - rᶜˡ★))
    denom = 1.0 + Δt * k₂ * rʳ^βᵃᶜᶜ
    Δrᴾ = rᶜˡ - (rᶜˡ - Δt * Aʳ) / denom
    rᶜˡ_new = max(0.0, rᶜˡ - Δrᴾ)
    rʳ_new = max(0.0, rʳ + Δrᴾ)

    qᵛ⁺ = saturation_specific_humidity(T, ρ, constants, PlanarLiquidSurface())
    rᵛ⁺ = saturation_mixing_ratio(qᵛ⁺, rᵛ + rᶜˡ_new + rʳ_new)
    Δrˢᵃᵗ = (rᵛ - rᵛ⁺) / (1 + rᵛ⁺ * f₅ / (T - T_offset)^2)

    ρᵏ = ρ * Cᵨ
    ρrʳ = ρᵏ * rʳ_new
    Vᵉᵛ = (Cᵉᵛ₁ + Cᵉᵛ₂ * ρrʳ^βᵉᵛ₁) * ρrʳ^βᵉᵛ₂
    Dᵗʰ = Cᵈⁱᶠᶠ / (p * rᵛ⁺) + Cᵗʰᵉʳᵐ
    Δrᵛ⁺ = max(0.0, rᵛ⁺ - rᵛ)
    Ėʳ = Vᵉᵛ / Dᵗʰ * Δrᵛ⁺ / (ρᵏ * rᵛ⁺ + 1e-20)
    Δrᴱmax = max(0.0, -Δrˢᵃᵗ - rᶜˡ_new)
    Δrᴱ = min(min(Δt * Ėʳ, Δrᴱmax), rʳ_new)

    Δrᶜ = max(Δrˢᵃᵗ, -rᶜˡ_new)
    rᵛ_new = max(0.0, rᵛ - Δrᶜ + Δrᴱ)
    rᶜˡ_final = rᶜˡ_new + Δrᶜ
    rʳ_final = rʳ_new - Δrᴱ
    return rᵛ_new, rᶜˡ_final, rʳ_final, Δrᶜ - Δrᴱ
end

#####
##### Tests for Kessler helper functions
#####

@testset "Kessler helper functions" begin
    @testset "Terminal velocity" begin
        ρ = 1.0
        ρ₁ = 1.2
        rʳ = 0.001
        microphysics = DCMIP2016KesslerMicrophysics()

        𝕎ʳ = kessler_terminal_velocity(rʳ, ρ, ρ₁, microphysics)
        @test 𝕎ʳ > 0
        @test 𝕎ʳ < 20

        𝕎ʳ_zero = kessler_terminal_velocity(0.0, ρ, ρ₁, microphysics)
        @test 𝕎ʳ_zero == 0.0

        𝕎ʳ_high = kessler_terminal_velocity(0.005, ρ, ρ₁, microphysics)
        @test 𝕎ʳ_high > 𝕎ʳ
    end

    @testset "Mass fraction ↔ mixing ratio conversion" begin
        qᵗ = 0.02
        q = 0.01

        r = mass_fraction_to_mixing_ratio(q, qᵗ)
        @test r ≈ q / (1 - qᵗ)

        r_test = 0.01
        q_back = mixing_ratio_to_mass_fraction(r_test, r_test)
        @test q_back ≈ r_test / (1 + r_test)

        # Round-trip conversion
        qᵛ = 0.015
        qˡ = 0.003
        qᵗ_total = qᵛ + qˡ

        rᵛ = mass_fraction_to_mixing_ratio(qᵛ, qᵗ_total)
        rˡ = mass_fraction_to_mixing_ratio(qˡ, qᵗ_total)
        rᵗ = rᵛ + rˡ

        qᵛ_back = mixing_ratio_to_mass_fraction(rᵛ, rᵗ)
        qˡ_back = mixing_ratio_to_mass_fraction(rˡ, rᵗ)

        @test qᵛ_back ≈ qᵛ rtol=1e-10
        @test qˡ_back ≈ qˡ rtol=1e-10
    end

    # `sedimentation_substeps(Δt, max_Δt, substep_limit)` validates the substep count as a float
    # before the kernel truncates it to an integer: a count that is not finite, not positive or
    # above the bound is rejected (`valid = false`, `Nₛ = 1`), never clipped.
    @testset "Sedimentation substep guard [$FT]" for FT in (Float64, Float32)
        bound = Breeze.Microphysics.maximum_representable_substeps
        @test bound == 2^24

        # The eager count `max(1, ceil(Int, Δt / max_Δt))` it replaces, for valid ratios
        eager_count(Δt, max_Δt) = max(1, ceil(Int, Δt / max_Δt))

        function check_valid(Δt, max_Δt, limit, expected)
            Nₛ, valid, needed = sedimentation_substeps(FT(Δt), FT(max_Δt), limit)
            @test valid
            @test Nₛ isa FT
            @test Nₛ == needed == expected
            @test unsafe_trunc(Int, Nₛ) == expected
        end

        function check_rejected(Δt, max_Δt, limit, expected_needed)
            Nₛ, valid, needed = sedimentation_substeps(FT(Δt), FT(max_Δt), limit)
            @test !valid
            @test Nₛ == 1 # always a safe loop operand
            @test needed == expected_needed
        end

        # Eager equivalence below the bound, without and with a static bound
        for (Δt, max_Δt) in ((30, 40), (30, 30), (30, 29), (30, 7.5), (30, 7.4), (1, 1e-3), (1e-3, 1e3), (10, 3))
            expected = eager_count(FT(Δt), FT(max_Δt))
            check_valid(Δt, max_Δt, nothing, expected)
            check_valid(Δt, max_Δt, Val(expected), expected)
            check_valid(Δt, max_Δt, Val(expected + 1), expected)
        end

        # Ratios that are not finite or not positive need `Inf` substeps and are rejected
        for (Δt, max_Δt) in ((NaN, 1), (1, NaN), (0, 0), (Inf, Inf), (1, 0), (Inf, 1), (-1, 0), (0, 1), (-30, 10), (30, -10))
            check_rejected(Δt, max_Δt, nothing, FT(Inf))
            check_rejected(Δt, max_Δt, Val(4), FT(Inf))
        end

        # Without a static bound: exactly at the representable bound, one below and one above
        check_valid(bound, 1, nothing, bound)
        check_valid(bound - 1, 1, nothing, bound - 1)
        above = nextfloat(FT(bound)) # bound + 1 for Float64; Float32 cannot represent it
        check_rejected(above, 1, nothing, ceil(above))
        check_rejected(1e30, 1, nothing, FT(1e30))
        check_rejected(floatmax(FT), 1, nothing, floatmax(FT))
        @test sedimentation_substeps(FT(bound) + 1, FT(1), nothing)[2] == (FT == Float32) # bound + 1 rounds to bound in Float32

        # With a static bound N: N and N - 1 run, N + 1 and a fraction above N are rejected
        N = 8
        check_valid(N, 1, Val(N), N)
        check_valid(N - 1, 1, Val(N), N - 1)
        check_valid(N - 0.5, 1, Val(N), N)
        check_rejected(N + 1, 1, Val(N), FT(N + 1))
        check_rejected(N + 0.5, 1, Val(N), FT(N + 1))
        check_rejected(bound + 4, 1, Val(N), FT(bound + 4))
    end
end

#####
##### Physical fidelity test
#####

@testset "Kernel matches the column reference on a stretched grid" begin
    FT = Float64

    # Uniform 100 m cells to 2 km, then 10 % stretching to 4 km: the sedimentation geometry
    # (cell thicknesses, junction, top cell) is exercised, not only the physics.
    faces = collect(0.0:100.0:2000.0)
    Δ = 100.0
    while faces[end] < 4000 - 1e-6
        Δ *= 1.1
        push!(faces, min(faces[end] + Δ, 4000.0))
    end
    Nz = length(faces) - 1

    grid = RectilinearGrid(CPU(), FT;
                           size = (1, 1, Nz),
                           x = (0, 100),
                           y = (0, 100),
                           z = faces,
                           topology = (Periodic, Periodic, Bounded))

    z_centers = collect(znodes(grid, Center()))
    Δz = diff(faces)

    # Atmospheric profile with linear lapse rate
    T_surface = FT(288.0)
    p_surface = FT(101325.0)
    g = FT(9.81)
    Rᵈ = FT(287.0)
    lapse_rate = FT(0.0065)

    T_prof = T_surface .- lapse_rate .* z_centers
    p_prof = p_surface .* (T_prof ./ T_surface) .^ (g / (Rᵈ * lapse_rate))
    ρ_prof = p_prof ./ (Rᵈ .* T_prof)

    p₀ = FT(100000.0)

    # Initial moisture profiles (mixing ratios): a moist layer, a cloud layer above the
    # autoconversion threshold, and rain that falls through the junction, out of the top cell
    # and out of the bottom cell
    rᵛ_init = zeros(FT, Nz)
    rᶜˡ_init = zeros(FT, Nz)
    rʳ_init = zeros(FT, Nz)

    for k in 1:Nz
        z = z_centers[k]
        rᵛ_init[k] = 0.015 * exp(-((z - 1000) / 1000)^2)
        if 1500 < z < 2500
            rᶜˡ_init[k] = 0.002
        end
        if 1000 < z < 2000 || k == Nz || k == 1
            rʳ_init[k] = 0.0005
        end
    end

    Δt = FT(10.0)

    # Simplified thermodynamic constants matching Fortran
    ℛ = 8.314462618
    Mᵈ = ℛ / 287.0
    cᵖ = 1003.0

    DCMIP2016_tetens_formula = TetensFormula(liquid_temperature_offset=36)

    constants = ThermodynamicConstants(FT;
        dry_air_heat_capacity = cᵖ,
        vapor_heat_capacity = cᵖ,
        dry_air_molar_mass = Mᵈ,
        vapor_molar_mass = Mᵈ,
        saturation_vapor_pressure = DCMIP2016_tetens_formula,
        liquid = Breeze.Thermodynamics.CondensedPhase(FT;
            reference_latent_heat = 2500000.0,
            heat_capacity = cᵖ,
            density = 1000),
        ice = Breeze.Thermodynamics.CondensedPhase(FT;
            reference_latent_heat = 2834000.0,
            heat_capacity = cᵖ,
            density = 917))

    microphysics = DCMIP2016KesslerMicrophysics(FT)

    # Convert to mass fractions
    rᵗ_init = rᵛ_init .+ rᶜˡ_init .+ rʳ_init
    qᵛ_init = rᵛ_init ./ (1 .+ rᵗ_init)
    qᶜˡ_init = rᶜˡ_init ./ (1 .+ rᵗ_init)
    qʳ_init = rʳ_init ./ (1 .+ rᵗ_init)

    # Initial θˡⁱ from T
    θˡⁱ_init = zeros(FT, Nz)
    for k in 1:Nz
        q = MoistureMassFractions(qᵛ_init[k], qᶜˡ_init[k] + qʳ_init[k])
        θˡⁱ_init[k] = liquid_ice_potential_temperature(T_prof[k], p_prof[k], p₀, q, constants)
    end

    # Run the column reference on the partial densities (anelastic: ϱ = ρ, fixed total density)
    θ_ref = copy(θˡⁱ_init)
    ρᵛ_ref = ρ_prof .* qᵛ_init
    ρᶜˡ_ref = ρ_prof .* qᶜˡ_init
    ρʳ_ref = ρ_prof .* qʳ_init
    surface_mass_flux_ref =
        kessler_column_reference!(θ_ref, ρᵛ_ref, ρᶜˡ_ref, ρʳ_ref, ρ_prof, ρ_prof, p_prof, Δz, Δt, p₀,
                                  constants, microphysics, false)

    # Run Breeze implementation
    ref_state = ReferenceState(grid, constants; base_pressure=p₀)
    dynamics = AnelasticDynamics(ref_state)
    model = AtmosphereModel(grid; dynamics, microphysics, thermodynamic_constants=constants)

    set!(model.dynamics.reference_state.density, reshape(ρ_prof, 1, 1, Nz))
    set!(model.dynamics.reference_state.pressure, reshape(p_prof, 1, 1, Nz))
    set!(model.moisture_density, reshape(ρ_prof .* qᵛ_init, 1, 1, Nz))
    set!(model.microphysical_fields.ρqᶜˡ, reshape(ρ_prof .* qᶜˡ_init, 1, 1, Nz))
    set!(model.microphysical_fields.ρqʳ, reshape(ρ_prof .* qʳ_init, 1, 1, Nz))
    set!(model.formulation.potential_temperature_density, reshape(ρ_prof .* θˡⁱ_init, 1, 1, Nz))
    model.clock.last_Δt = Δt
    # Refresh the diagnostic state from the prognostics, then apply the operator-split
    # Kessler update once, which refreshes the diagnostics it reads itself.
    update_state!(model)
    microphysics_model_update!(model.microphysics, model)

    rtol = 1e-12
    @test vec(Array(interior(model.moisture_density))) ≈ ρᵛ_ref rtol=rtol
    @test vec(Array(interior(model.microphysical_fields.ρqᶜˡ))) ≈ ρᶜˡ_ref rtol=rtol
    @test vec(Array(interior(model.microphysical_fields.ρqʳ))) ≈ ρʳ_ref rtol=rtol
    @test vec(Array(interior(model.formulation.potential_temperature_density))) ≈ ρ_prof .* θ_ref rtol=rtol
    @test vec(Array(interior(model.microphysical_fields.precipitation_rate))) ≈ [surface_mass_flux_ref / ρ_prof[1]] rtol=rtol

    # The reference is not trivial: rain crossed the junction and left the top cell, cloud
    # converted to rain, and the invariant changed only through sedimentation
    @test ρʳ_ref[Nz] < ρ_prof[Nz] * qʳ_init[Nz]
    @test any(ρʳ_ref .> ρ_prof .* qʳ_init)
    @test surface_mass_flux_ref > 0
end

@testset "Compressible Kessler density roles" begin
    FT = Float64
    Nx = 5
    Nz = 8
    grid = RectilinearGrid(default_arch, FT;
                           size = (Nx, Nx, Nz),
                           halo = (5, 5, 5),
                           x = (0, 500),
                           y = (0, 500),
                           z = (0, 800),
                           topology = (Periodic, Periodic, Bounded))

    constants = ThermodynamicConstants(FT; saturation_vapor_pressure = TetensFormula(FT))
    microphysics = DCMIP2016KesslerMicrophysics(FT)
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization();
                                    base_pressure = FT(1e5),
                                    standard_pressure = FT(1e5),
                                    reference_potential_temperature = z -> FT(285))
    model = AtmosphereModel(grid; dynamics, microphysics,
                            thermodynamic_constants = constants,
                            timestepper = :AcousticRungeKutta3)

    # A deliberately moist state keeps total and dry density measurably distinct. Cloud and rain
    # activate phase conversion and sedimentation, so using the wrong density changes the result.
    qʳ_profile(x, y, z) = FT(0.003) * exp(-z / FT(250))
    set!(model; ρ = FT(1.1), T = FT(285), qᵛ = FT(0.016),
         qᶜˡ = FT(0.004), qʳ = qʳ_profile, enforce_mass_conservation = false)
    update_state!(model)

    column(field) = vec(Array(interior(field, 1, 1, :)))
    ρ = column(model.dynamics.total_density)
    ρᵈ = column(model.dynamics.dry_density)
    p = column(model.dynamics.pressure)
    T = column(model.temperature)
    qᵛ = column(model.moisture_density) ./ ρ
    qᶜˡ = column(model.microphysical_fields.ρqᶜˡ) ./ ρ
    qʳ = column(model.microphysical_fields.ρqʳ) ./ ρ
    z = collect(znodes(grid, Center()))

    @test all(ρ .> ρᵈ)

    # Advance an independent column reference from the exact diagnosed pre-update state. The
    # Kessler thermodynamics consumes the total air density and the diagnosed pressure; the
    # mixing ratios are carried by the prognostic dry density, which is also the coupling
    # density of the thermodynamic prognostic ρᵈθˡⁱ.
    Δt = FT(20)
    Δz = fill(FT(100), Nz)
    pˢᵗ = FT(1e5)
    θ_ref = column(model.formulation.potential_temperature)
    ρᵛ_ref = column(model.moisture_density)
    ρᶜˡ_ref = column(model.microphysical_fields.ρqᶜˡ)
    ρʳ_ref = column(model.microphysical_fields.ρqʳ)
    surface_mass_flux_ref =
        kessler_column_reference!(θ_ref, ρᵛ_ref, ρᶜˡ_ref, ρʳ_ref, ρ, ρᵈ, p, Δz, Δt, pˢᵗ,
                                  constants, microphysics, true)

    ρᵗ_ref = ρᵛ_ref .+ ρᶜˡ_ref .+ ρʳ_ref
    qᵛ_ref = ρᵛ_ref ./ (ρᵈ .+ ρᵗ_ref)
    qᶜˡ_ref = ρᶜˡ_ref ./ (ρᵈ .+ ρᵗ_ref)
    qʳ_ref = ρʳ_ref ./ (ρᵈ .+ ρᵗ_ref)

    model.clock.last_Δt = Δt
    # As in a time step: the operator-split update, then the `update_state!` that ends the step
    microphysics_model_update!(model.microphysics, model)
    update_state!(model)

    rtol = 1e-10
    for i in 1:Nx, j in 1:Nx
        @test vec(Array(interior(model.moisture_density, i, j, :))) ≈ ρᵛ_ref rtol=rtol
        @test vec(Array(interior(model.microphysical_fields.ρqᶜˡ, i, j, :))) ≈ ρᶜˡ_ref rtol=rtol
        @test vec(Array(interior(model.microphysical_fields.ρqʳ, i, j, :))) ≈ ρʳ_ref rtol=rtol
        @test vec(Array(interior(model.formulation.potential_temperature_density, i, j, :))) ≈
              ρᵈ .* θ_ref rtol=rtol
    end

    # Re-diagnosing total density after writeback must recover the same q/r state, rather than
    # silently changing it because old total density was used after sedimentation.
    ρ_new = column(model.dynamics.total_density)
    @test ρ_new[1] < ρ[1] # net rain outflow makes old and final surface density distinct
    @test ρ_new ≈ ρᵈ .+ ρᵗ_ref rtol=rtol
    @test column(model.moisture_density) ./ ρ_new ≈ qᵛ_ref rtol=rtol
    @test column(model.microphysical_fields.ρqᶜˡ) ./ ρ_new ≈ qᶜˡ_ref rtol=rtol
    @test column(model.microphysical_fields.ρqʳ) ./ ρ_new ≈ qʳ_ref rtol=rtol

    # The prognostic water budget of every column closes to the surface flux
    for i in 1:Nx, j in 1:Nx
        W₀ = sum((ρ .* (qᵛ .+ qᶜˡ .+ qʳ)) .* Δz)
        W₁ = sum((vec(Array(interior(model.moisture_density, i, j, :))) .+
                  vec(Array(interior(model.microphysical_fields.ρqᶜˡ, i, j, :))) .+
                  vec(Array(interior(model.microphysical_fields.ρqʳ, i, j, :)))) .* Δz)
        @test W₁ + surface_mass_flux_ref * Δt ≈ W₀ rtol=1e-12
    end

    # The public surface flux must use the compressible model's total surface density, not its
    # dry density (nor a reference-state density).
    precipitation_rate = Array(interior(model.microphysical_fields.precipitation_rate))
    precipitation_flux = Array(interior(compute!(bottom_precipitation_flux(model))))
    surface_ρ = Array(interior(model.dynamics.total_density, :, :, 1))
    surface_ρᵈ = Array(interior(model.dynamics.dry_density, :, :, 1))

    @test all(precipitation_rate .> 0)
    @test precipitation_flux ≈ surface_ρ .* precipitation_rate rtol=rtol
    @test all(≈(surface_mass_flux_ref; rtol), precipitation_flux)
    @test maximum(abs.(precipitation_flux .- surface_ρᵈ .* precipitation_rate)) > 1e-8
end

#####
##### Legacy DCMIP2016 algorithm: independent coverage of what did not change
#####

@testset "Legacy Fortran translation agrees where the physics is unchanged" begin
    FT = Float64
    constants = ThermodynamicConstants(FT; saturation_vapor_pressure = TetensFormula(FT))
    microphysics = DCMIP2016KesslerMicrophysics(FT)

    @testset "Process formulas with the legacy latent-heating slope" begin
        # With ∂T/∂rˡ = ℒˡᵣ/cᵖᵈ and the corrected saturation mixing ratio rᵛ⁺ = qᵛ⁺ (1 + rᵗ), the
        # current step reproduces the Fortran adjustment block exactly: autoconversion, accretion,
        # the single-step saturation adjustment and rain evaporation are untouched. Only the slope
        # input, the saturation conversion and the temperature update policy changed.
        corrected(qᵛ⁺, rᵗ) = qᵛ⁺ * (1 + rᵗ)
        ℒ_over_cᵖᵈ = constants.liquid.reference_latent_heat / constants.dry_air.heat_capacity
        δT = constants.saturation_vapor_pressure.liquid_temperature_offset
        for (T, ρ, p) in ((FT(295), FT(1.15), FT(98000)), (FT(280), FT(0.95), FT(80000)), (FT(262), FT(0.7), FT(55000)))
            qᵛ⁺ = saturation_specific_humidity(T, ρ, constants, PlanarLiquidSurface())
            rᵛ⁺ = qᵛ⁺ / (1 - qᵛ⁺)
            states = ((1.03rᵛ⁺, 0.0,    0.0),    # supersaturated, clear
                      (0.9rᵛ⁺,  8e-4,   0.0),    # subsaturated cloud
                      (0.6rᵛ⁺,  0.0,    1.5e-3), # subsaturated rain
                      (1.0rᵛ⁺,  2.5e-3, 5e-4))   # saturated, cloud above the autoconversion threshold, rain
            for (rᵛ, rᶜˡ, rʳ) in states, Δt in (FT(2), FT(20))
                legacy = legacy_kessler_adjustment(rᵛ, rᶜˡ, rʳ, T, ρ, p, Δt, constants, microphysics;
                                                   saturation_mixing_ratio = corrected)
                current = step_kessler_microphysics(rᵛ, rᶜˡ, rʳ, T, ℒ_over_cᵖᵈ, ρ, ρ, p, Δt, microphysics, constants, δT, FT)
                @test all(isapprox.(current, legacy; rtol = 1e-14, atol = 1e-20))
            end
        end
    end

    @testset "Sedimentation of dry-air-carried rain on a uniform grid" begin
        # The Fortran carries mixing ratios on the dry-air density, so the compressible core
        # (prognostic ρᵈ) is where its sedimentation is comparable. On a uniform grid, away from
        # the top cell, and with no phase change (dry column, evaporation off, no cloud), the two
        # algorithms are the same algorithm: identical rain, invariant and surface flux.
        Nz = 12
        grid = RectilinearGrid(CPU(), FT; size = (5, 5, Nz), halo = (5, 5, 5), x = (0, 500), y = (0, 500),
                               z = (0, 1200), topology = (Periodic, Periodic, Bounded))
        no_evaporation = DCMIP2016KesslerMicrophysics(FT; evaporation_ventilation_coefficient_1 = 0,
                                                          evaporation_ventilation_coefficient_2 = 0)
        dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); base_pressure = FT(1e5),
                                        standard_pressure = FT(1e5), reference_potential_temperature = z -> FT(290))
        model = AtmosphereModel(grid; dynamics, microphysics = no_evaporation, thermodynamic_constants = constants,
                                timestepper = :AcousticRungeKutta3)
        # Rain everywhere except the top cell (the Fortran's half-cell treatment is inactive there)
        qʳ_profile(x, y, z) = FT(z < 1100 ? 0.002 * exp(-((z - 500) / 300)^2) : 0)
        set!(model; ρ = FT(1.1), T = FT(290), qᵛ = FT(0), qᶜˡ = FT(0), qʳ = qʳ_profile, enforce_mass_conservation = false)
        update_state!(model); update_state!(model)

        column(field) = vec(Array(interior(field, 1, 1, :)))
        ρ = column(model.dynamics.total_density)
        ρᵈ = column(model.dynamics.dry_density)
        p = column(model.dynamics.pressure)
        T = column(model.temperature)
        qᵛ = column(model.moisture_density) ./ ρ
        qᶜˡ = column(model.microphysical_fields.ρqᶜˡ) ./ ρ
        qʳ = column(model.microphysical_fields.ρqʳ) ./ ρ
        z = collect(znodes(grid, Center()))
        @test qʳ[Nz] == 0
        @test qʳ[Nz-1] > 0

        Δt = FT(20)
        T_ref = copy(T); qᵛ_ref = copy(qᵛ); qᶜˡ_ref = copy(qᶜˡ); qʳ_ref = copy(qʳ)
        surface_mass_flux_legacy =
            dcmip2016_fortran_kessler!(T_ref, qᵛ_ref, qᶜˡ_ref, qʳ_ref, ρ, p, Δt, z, constants, no_evaporation;
                                       sedimentation_density = ρᵈ, dry_air_coupled = true)
        qᵗ_ref = qᵛ_ref .+ qᶜˡ_ref .+ qʳ_ref
        rʳ_ref = qʳ_ref ./ (1 .- qᵗ_ref)

        θˡⁱ_ref = similar(T_ref)
        for k in eachindex(T_ref)
            q = MoistureMassFractions(qᵛ_ref[k], qᶜˡ_ref[k] + qʳ_ref[k])
            θˡⁱ_ref[k] = liquid_ice_potential_temperature(T_ref[k], p[k], FT(1e5), q, constants)
        end

        model.clock.last_Δt = Δt
        microphysics_model_update!(model.microphysics, model)

        rtol = 1e-10
        @test column(model.microphysical_fields.ρqʳ) ≈ ρᵈ .* rʳ_ref rtol=rtol
        @test column(model.formulation.potential_temperature_density) ≈ ρᵈ .* θˡⁱ_ref rtol=rtol
        @test column(model.moisture_density) == zeros(FT, Nz)
        # The flux is the precipitation rate times the diagnosed total density, which `update_state!`
        # refreshes from the updated prognostics (as the time steppers do after the update)
        update_state!(model)
        precipitation_flux = Array(interior(compute!(bottom_precipitation_flux(model))))
        @test all(≈(surface_mass_flux_legacy; rtol), precipitation_flux)
        @test surface_mass_flux_legacy > 0
        @test sum(rʳ_ref .* ρᵈ) < sum(qʳ .* ρ) # rain actually left through the surface
    end
end

@testset "Bounded departure from the legacy algorithm where the physics was corrected" begin
    # Where the physics was deliberately corrected — the anelastic density basis, the top cell and
    # the θˡⁱ-conserving phase change — equality with the legacy translation is not expected. This
    # pins the size of the departure on the former "Physical fidelity" column (uniform 100 m, all
    # processes, one 10 s step) so that a future change cannot silently move the scheme further
    # from the legacy behaviour, nor silently restore it. Measured values (KESSLER receipts,
    # `legacy_departure.log`): Δqᵛ 5.1e-4, Δqᶜˡ 1.2e-2, Δqʳ 4.9e-2 of the species maxima;
    # Δθˡⁱ 2.8e-2 K = 9.5e-5 relative = 0.56 % of the step's latent heating; the legacy water
    # residual is −3.6e-4 kg m⁻², the current one is at round-off.
    FT = Float64
    Nz = 40
    grid = RectilinearGrid(CPU(), FT; size = (1, 1, Nz), x = (0, 100), y = (0, 100), z = (0, 4000),
                           topology = (Periodic, Periodic, Bounded))
    z_centers = collect(znodes(grid, Center()))
    Δz = FT(4000 / Nz)

    T_prof = FT(288) .- FT(0.0065) .* z_centers
    p_prof = FT(101325) .* (T_prof ./ FT(288)) .^ (FT(9.81) / (FT(287) * FT(0.0065)))
    ρ_prof = p_prof ./ (FT(287) .* T_prof)
    p₀ = FT(1e5)

    rᵛ_init = [FT(0.015 * exp(-((z - 1000) / 1000)^2)) for z in z_centers]
    rᶜˡ_init = [FT(1500 < z < 2500 ? 0.002 : 0) for z in z_centers]
    rʳ_init = [FT(1000 < z < 2000 ? 0.0005 : 0) for z in z_centers]
    rᵗ_init = rᵛ_init .+ rᶜˡ_init .+ rʳ_init
    qᵛ_init = rᵛ_init ./ (1 .+ rᵗ_init)
    qᶜˡ_init = rᶜˡ_init ./ (1 .+ rᵗ_init)
    qʳ_init = rʳ_init ./ (1 .+ rᵗ_init)
    Δt = FT(10)

    cᵖ = 1003.0
    constants = ThermodynamicConstants(FT;
        dry_air_heat_capacity = cᵖ, vapor_heat_capacity = cᵖ,
        dry_air_molar_mass = 8.314462618 / 287.0, vapor_molar_mass = 8.314462618 / 287.0,
        saturation_vapor_pressure = TetensFormula(liquid_temperature_offset=36),
        liquid = Breeze.Thermodynamics.CondensedPhase(FT; reference_latent_heat = 2500000.0, heat_capacity = cᵖ, density = 1000),
        ice = Breeze.Thermodynamics.CondensedPhase(FT; reference_latent_heat = 2834000.0, heat_capacity = cᵖ, density = 917))
    microphysics = DCMIP2016KesslerMicrophysics(FT)
    ℒˡᵣ = constants.liquid.reference_latent_heat

    θ_of(T, qᵛ, qˡ, p) = liquid_ice_potential_temperature(T, p, p₀, MoistureMassFractions(qᵛ, qˡ), constants)
    θ_init = [θ_of(T_prof[k], qᵛ_init[k], qᶜˡ_init[k] + qʳ_init[k], p_prof[k]) for k in 1:Nz]

    # Legacy algorithm, in the old port's anelastic convention (sedimentation on the total density)
    T_l = copy(T_prof); qᵛ_l = copy(qᵛ_init); qᶜˡ_l = copy(qᶜˡ_init); qʳ_l = copy(qʳ_init)
    F_l = dcmip2016_fortran_kessler!(T_l, qᵛ_l, qᶜˡ_l, qʳ_l, ρ_prof, p_prof, Δt, z_centers, constants, microphysics)
    θ_l = [θ_of(T_l[k], qᵛ_l[k], qᶜˡ_l[k] + qʳ_l[k], p_prof[k]) for k in 1:Nz]

    # Current kernel
    ref_state = ReferenceState(grid, constants; base_pressure=p₀)
    model = AtmosphereModel(grid; dynamics = AnelasticDynamics(ref_state), microphysics, thermodynamic_constants=constants)
    set!(model.dynamics.reference_state.density, reshape(ρ_prof, 1, 1, Nz))
    set!(model.dynamics.reference_state.pressure, reshape(p_prof, 1, 1, Nz))
    set!(model.moisture_density, reshape(ρ_prof .* qᵛ_init, 1, 1, Nz))
    set!(model.microphysical_fields.ρqᶜˡ, reshape(ρ_prof .* qᶜˡ_init, 1, 1, Nz))
    set!(model.microphysical_fields.ρqʳ, reshape(ρ_prof .* qʳ_init, 1, 1, Nz))
    set!(model.formulation.potential_temperature_density, reshape(ρ_prof .* θ_init, 1, 1, Nz))
    model.clock.last_Δt = Δt
    update_state!(model)
    microphysics_model_update!(model.microphysics, model)

    column(f) = vec(Array(interior(f)))
    qᵛ_n = column(model.moisture_density) ./ ρ_prof
    qᶜˡ_n = column(model.microphysical_fields.ρqᶜˡ) ./ ρ_prof
    qʳ_n = column(model.microphysical_fields.ρqʳ) ./ ρ_prof
    θ_n = column(model.formulation.potential_temperature)
    F_n = column(model.microphysical_fields.precipitation_rate)[1] * ρ_prof[1]

    departure(a, b) = maximum(abs.(a .- b)) / maximum(b)
    @test departure(qᵛ_n, qᵛ_l) < 2e-3
    @test departure(qᶜˡ_n, qᶜˡ_l) < 3e-2
    @test departure(qʳ_n, qʳ_l) < 1e-1

    # The invariant departs by a bounded fraction of the step's latent heating, and it does depart:
    # the legacy T-increment is the inconsistency this branch removes
    Δqˡ_step = maximum(abs.((qᶜˡ_n .+ qʳ_n) .- (qᶜˡ_init .+ qʳ_init)))
    latent_heating = ℒˡᵣ * Δqˡ_step / cᵖ
    @test latent_heating > 1
    @test maximum(abs.(θ_n .- θ_l)) < 0.02 * latent_heating
    @test maximum(abs.(θ_n .- θ_l)) > 1e-3
    @test maximum(abs.(θ_n .- θ_l) ./ θ_l) < 2e-4

    # Neither column rains out within one step; the legacy convention does not conserve the
    # prognostic water, the current one does
    @test F_l == 0 && F_n == 0
    W₀ = sum(ρ_prof .* (qᵛ_init .+ qᶜˡ_init .+ qʳ_init)) * Δz
    W_l = sum(ρ_prof .* (qᵛ_l .+ qᶜˡ_l .+ qʳ_l)) * Δz
    W_n = sum(ρ_prof .* (qᵛ_n .+ qᶜˡ_n .+ qʳ_n)) * Δz
    @test abs(W_l - W₀) > 1e-5
    @test abs(W_n - W₀) < 1e-11 * W₀
end

@testset "Thermodynamic constants validation" begin
    FT = Float64
    grid = RectilinearGrid(CPU(), size=(1, 1, 4), extent=(1, 1, 1))
    microphysics = DCMIP2016KesslerMicrophysics(FT)

    # DCMIP2016 Kessler requires Tetens saturation vapor pressure. The default constants use
    # ClausiusClapeyron, which lacks the Tetens coefficients the scheme reads — this should be
    # rejected at construction with a clear error, not fail later inside the kernel (issue #858).
    @test_throws ArgumentError AtmosphereModel(grid; microphysics)

    # Constructing with Tetens constants succeeds.
    tetens_constants = ThermodynamicConstants(FT; saturation_vapor_pressure = TetensFormula(FT))
    model = AtmosphereModel(grid; microphysics, thermodynamic_constants=tetens_constants)
    @test model.microphysics isa DCMIP2016KesslerMicrophysics
end

@testset "Kessler leaves negative water unclipped and conserves water" begin
    using Breeze.Microphysics: step_kessler_microphysics, mass_fractions_to_mixing_ratios
    using Breeze.Thermodynamics: TetensFormulaThermodynamicConstants
    FT = Float64
    microphysics = DCMIP2016KesslerMicrophysics()
    constants = ThermodynamicConstants(FT; saturation_vapor_pressure = TetensFormula())
    ∂T∂rˡ = constants.liquid.reference_latent_heat / constants.dry_air.heat_capacity
    δT = constants.saturation_vapor_pressure.liquid_temperature_offset
    T, ρ, p, Δt = FT(285), FT(1.1), FT(9e4), FT(10)

    # Advection undershoots: negative cloud and rain in subsaturated air
    rᵛ, rᶜˡ, rʳ = FT(5e-3), FT(-1e-5), FT(-2e-6)
    rᵛ⁺, rᶜˡ⁺, rʳ⁺, _ = step_kessler_microphysics(rᵛ, rᶜˡ, rʳ, T, ∂T∂rˡ, ρ, ρ, p, Δt,
                                                   microphysics, constants, δT, FT)
    @test rᶜˡ⁺ == rᶜˡ
    @test rʳ⁺ == rʳ
    @test rᵛ⁺ + rᶜˡ⁺ + rʳ⁺ ≈ rᵛ + rᶜˡ + rʳ

    # Negative mass fractions convert without clipping
    rᵛ₂, rᶜˡ₂, rʳ₂ = mass_fractions_to_mixing_ratios(FT(5e-3), FT(-1e-5), FT(-2e-6), FT(1))
    @test rᶜˡ₂ < 0
    @test rʳ₂ < 0
    @test isfinite(kessler_terminal_velocity(FT(-1e-6), ρ, ρ, microphysics))
end

@testset "Kessler saturation mixing ratio counts condensate as water, not dry air" begin
    # An exactly saturated cloudy parcel: the vapor density equals the saturation vapor density,
    # qᵛ = ρᵛ / ρ = qᵛ⁺(T, ρ). Its dry-air mixing ratio is rᵛ = qᵛ⁺ (1 + rᵗ), with rᵗ counting the
    # cloud water. The step must neither condense nor evaporate.
    FT = Float64
    microphysics = DCMIP2016KesslerMicrophysics(FT)
    constants = ThermodynamicConstants(FT; saturation_vapor_pressure = TetensFormula(FT))
    ∂T∂rˡ = constants.liquid.reference_latent_heat / constants.dry_air.heat_capacity
    δT = constants.saturation_vapor_pressure.liquid_temperature_offset

    for (T, ρ, p) in ((FT(290), FT(1.15), FT(97000)), (FT(275), FT(0.9), FT(75000)))
        qᵛ⁺ = saturation_specific_humidity(T, ρ, constants, PlanarLiquidSurface())
        rᶜˡ, rʳ = FT(5e-3), FT(1e-3)
        rᵛ = qᵛ⁺ * (1 + rᶜˡ + rʳ) / (1 - qᵛ⁺) # solves rᵛ = qᵛ⁺ (1 + rᵛ + rᶜˡ + rʳ)
        @test rᵛ / (1 + rᵛ + rᶜˡ + rʳ) ≈ qᵛ⁺ rtol=1e-14

        # Not vacuous: the condensate-blind conversion would see this parcel as supersaturated
        @test rᵛ > qᵛ⁺ / (1 - qᵛ⁺) * (1 + 1e-3)

        _, _, _, Δrˡ = step_kessler_microphysics(rᵛ, rᶜˡ, rʳ, T, ∂T∂rˡ, ρ, ρ, p, FT(1), microphysics, constants, δT, FT)
        @test abs(Δrˡ) < 1e-12 * rᵛ
    end
end

@testset "Kessler autoconversion cannot carry cloud below its threshold" begin
    using Breeze.Microphysics: cloud_to_rain_production
    FT = Float64
    microphysics = DCMIP2016KesslerMicrophysics(FT)
    k₁ = microphysics.autoconversion_rate
    rᶜˡ★ = microphysics.autoconversion_threshold
    rᶜˡ = FT(3e-3)

    # Δt k₁ > 1 without rain: the uncapped explicit step k₁ Δt (rᶜˡ - rᶜˡ★) would exceed the cloud
    for Δt in (FT(1.5) / k₁, FT(5) / k₁, FT(100) / k₁)
        Δrᴾ = cloud_to_rain_production(rᶜˡ, zero(FT), Δt, microphysics)
        @test Δt * k₁ * (rᶜˡ - rᶜˡ★) > rᶜˡ - rᶜˡ★
        @test rᶜˡ - Δrᴾ ≈ rᶜˡ★ rtol=1e-14
        # With rain, accretion may take the cloud below the threshold, never below zero
        @test 0 ≤ rᶜˡ - cloud_to_rain_production(rᶜˡ, FT(2e-3), Δt, microphysics) ≤ rᶜˡ★
    end

    # Δt k₁ ≤ 1: the explicit autoconversion step is unchanged
    Δt = FT(0.5) / k₁
    @test cloud_to_rain_production(rᶜˡ, zero(FT), Δt, microphysics) ≈ Δt * k₁ * (rᶜˡ - rᶜˡ★) rtol=1e-14
end

# The time steppers call the operator-split update right after the last RK stage, whose prognostic
# fields the diagnostics do not yet reflect: the update must diagnose them itself.
@testset "Kessler update reads the prognostic state, not stale diagnostics [$FT]" for FT in test_float_types()
    function stale_kessler_column(refresh)
        grid = RectilinearGrid(default_arch, FT; size=16, z=(0, 2400), topology=(Flat, Flat, Bounded))
        constants = ThermodynamicConstants(FT; saturation_vapor_pressure=TetensFormula(FT))
        reference_state = ReferenceState(grid, constants; base_pressure=101500, potential_temperature=299)
        model = AtmosphereModel(grid; dynamics=AnelasticDynamics(reference_state), thermodynamic_constants=constants,
                                microphysics=DCMIP2016KesslerMicrophysics(FT), advection=nothing)
        set!(model; θ = z -> 299 + 3e-3 * z, qᵛ = z -> 0.016 * exp(-z / 2000),
                    qᶜˡ = z -> 6e-4 * exp(-((z - 1200) / 200)^2), qʳ = z -> 2e-3 * exp(-((z - 900) / 300)^2))

        # Change the prognostic state as an RK stage does, without refreshing the diagnostics
        ρθ = model.formulation.potential_temperature_density
        interior(ρθ) .*= FT(1.01)
        refresh && update_state!(model)

        model.clock.last_Δt = 1
        microphysics_model_update!(model.microphysics, model)
        return map(f -> Array(interior(f)), (ρθ, model.moisture_density, model.microphysical_fields.ρqʳ))
    end

    for (stale, refreshed) in zip(stale_kessler_column(false), stale_kessler_column(true))
        @test stale ≈ refreshed rtol = 10eps(FT)
    end
end
