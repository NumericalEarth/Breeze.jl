# # Single-column boundary layers with a prognostic-TKE closure
#
# A single column resolves no turbulence, so every turbulent flux in it is carried by the
# closure — here [`TKEBasedTurbulenceClosure`](@ref), a vertical eddy-diffusivity closure with a
# prognostic equation for turbulent kinetic energy, described in [Turbulence closures](@ref).
# This example puts it through three acts of increasing realism:
#
# 1. Three canonical dry boundary layers — stable, neutral and convective — each configured as a
#    published intercomparison case, run with both of the closure's coefficient sets: the
#    Mellor–Yamada constants of Nakanishi and Niino and the Richardson-number-dependent
#    rational stability functions.
# 2. Two cloud-topped boundary layers from the library of GCM-forced large-eddy simulations of
#    [Shen et al. (2022)](@cite Shen2022), a stratocumulus deck off California and a trade-cumulus
#    column over the open Pacific, driven in single-column mode by the forcing the LES saw and
#    compared with the LES in detail.
# 3. The whole CNRM-CM6-1 slice of that library — 21 sites along the Pacific transect, four months —
#    as an ensemble of single columns, summarized by the error of each member against its LES.
#
# The example demonstrates
#
#   * How to set up a single-column `AtmosphereModel` on a `(Flat, Flat, Bounded)` grid.
#   * How to drive a boundary layer with a geostrophic wind, a bulk surface layer, and a surface
#     heat flux or a cooling rate; and how to drive one with the large-scale forcing, radiative
#     heating and surface fluxes of a large-eddy simulation.
#   * How to diagnose the closure's mixing length, diffusivities, fluxes and TKE budget from the
#     model state, and how to choose between its coefficient sets and static stabilities.

using Breeze
using Oceananigans.Units
using CairoMakie
using Statistics

# ## Two coefficient sets
#
# The closure's diffusivities are ``K = S ℓ \sqrt{e}`` with one primary mixing length ``ℓ`` and a
# stability function ``S`` for each of momentum, scalars and TKE, plus one for the dissipation. The
# mixing length combines a surface length ``ℂˢ z`` with a gradient-limited envelope of the buoyancy
# penetration depths ``ℓᵇ = \sqrt{e} / N``. Its interior slope ``ℂⁱ`` bounds mixing lengths in
# elevated mixed layers by the stratified air above and below them.
# We compare the Nakanishi–Niino constant stability functions with the calibrated rational
# defaults. The constant configuration uses its original wall coefficient.

constant_closure(; kw...) = TKEBasedTurbulenceClosure(;
    mixing_length = GradientLimitedMixingLength(ℂˢ = 1.316),
    stability_functions = ConstantStabilityFunctions(), kw...)

closures = (NN09 = constant_closure(), Rational = TKEBasedTurbulenceClosure())

# ## Three published cases
#
# Each column follows the specification of an intercomparison or reference study, so that its
# profiles can be judged against published large-eddy simulations.
#
# The stable case is GABLS1 ([Beare et al. 2006](@cite Beare2006)): a 400 m column at
# ``f = 1.39 × 10⁻⁴`` s⁻¹ under an 8 m s⁻¹ geostrophic wind, with ``θ = 265`` K below 100 m and a
# 0.01 K m⁻¹ gradient above, over a dry surface with a 0.1 m roughness length that cools from 265 K
# at 0.25 K h⁻¹ for 9 hours. The turbulent kinetic energy starts from the profile the case
# prescribes, ``0.4 (1 - z / 250)³`` m² s⁻² below 250 m. The large-eddy simulations of the
# intercomparison produce a 150–200 m deep layer beneath a 9–9.5 m s⁻¹ low-level jet.
#
# The neutral case is the conventionally neutral boundary layer of
# [Shin, Yang and Howland (2025)](@cite ShinYangHowland2025), after
# [Liu, Gadde and Stevens (2021)](@cite LiuGaddeStevens2021): a 2 km column at
# ``f = 1.37 × 10⁻⁴`` s⁻¹ under a 12 m s⁻¹ geostrophic wind, stratified at 3 K km⁻¹ from the ground,
# with zero surface heat flux and neutral log-law drag over a 0.1 m roughness length. The
# specification spins up for 20 hours and then averages over one inertial period ``2π / f``; we run
# to the end of that period and plot the instantaneous state.
#
# The convective case is the dry convective boundary layer of
# [Han and Bretherton (2019)](@cite HanBretherton2019): ``θ = 288`` K + 3 K km⁻¹ ``z`` with no
# mean wind, heated for 8 hours by a surface buoyancy flux of ``8 × 10⁻³`` m² s⁻³, which is the
# kinematic heat flux ``B₀ θ₀ / g = 0.235`` K m s⁻¹, at 50 m resolution.

cases = (
    stable = (; Lz = 400, Δz₁ = 6.25, θ₀ = 265, Γ = 0.01, zᵢ = 100, f = 1.39e-4, uᵍ = 8,
                surface_temperature = 265, cooling_rate = 0.25 / hour,
                initial_tke = z -> 0.4 * max(0, 1 - z / 250)^3, stop_time = 9hours),

    neutral = (; Lz = 2000, Δz₁ = 25, stretching = 4, θ₀ = 300, Γ = 0.003, f = 1.37e-4, uᵍ = 12,
                 stop_time = 20hours + 2π / 1.37e-4),

    convective = (; Lz = 4000, Δz₁ = 50, θ₀ = 288, Γ = 0.003, surface_heat_flux = 8e-3 * 288 / 9.81,
                    stop_time = 8hours),
)

# ## Surface layer
#
# The surface exchanges momentum and heat with the first cell through bulk formulae whose transfer
# coefficients are built from a roughness length ``ℓʳ`` and the von Kármán constant ``κ``. The
# closure itself carries no von Kármán constant: its neutral logarithmic layer has the value
# ``ℂˢ (ℂᵘ³ / ℂᴰ)^{1/4}`` implied by its mixing length and stability functions, 0.40 by default.
#
# The neutral case prescribes the neutral log-law drag coefficient referenced to the first cell
# center, ``Cᵈ = [κ / \ln(z₁ / ℓʳ)]²``, which the column builder below computes from its grid. The
# stable case prescribes Monin–Obukhov similarity instead, which Breeze supplies through a
# `PolynomialCoefficient`: its polynomial ``a₀ + a₁ U + a₂ / U`` is the neutral 10 m transfer
# coefficient, so ``a₀ = Cᵈ = [κ / \ln(10 / ℓʳ)]²`` with the other two zero is the neutral
# log law, and a `FittedStabilityFunction` corrects it away from neutral. A `moisture_availability`
# of zero declares a dry surface, whose humidity is that of the air above it rather than the
# saturation humidity at the surface temperature. Over a saturated surface at 265 K that humidity
# would add 0.3 K of spurious virtual warming, comparable to the whole surface-layer temperature
# deficit.

κ = 0.4  # von Kármán constant
ℓʳ = 0.1 # m, roughness length
Cᵈ = (κ / log(10 / ℓʳ))^2 # the neutral log-law drag coefficient, referenced to 10 m

monin_obukhov_coefficient = PolynomialCoefficient(polynomial = Cᵈ .* (1, 0, 0),
                                                  roughness_length = ℓʳ,
                                                  stability_function = FittedStabilityFunction(ℓʳ),
                                                  moisture_availability = 0)

# ## Building a column
#
# Everything that differs between the cases is a keyword argument of one function. The vertical
# grid ramps linearly from a spacing `Δz₁` at the surface to `stretching * Δz₁` at the top. The
# initial potential temperature is `θ₀` up to the inversion height `zᵢ` and increases at the lapse
# rate `Γ` above it. A `surface_temperature` selects the Monin–Obukhov surface layer; otherwise the
# drag is the neutral log law and the heat flux is the prescribed kinematic `surface_heat_flux`.
# The stable case cools its surface at a fixed rate, which a callback applies to the surface
# temperature field every iteration.
#
# The closure adds the tracer `ρe`, the density-weighted turbulent kinetic energy, to the model,
# so a specific initial profile is weighted by the reference density after it is set. Vertical
# diffusion and the sinks of turbulent kinetic energy are treated implicitly, so every column
# takes one-minute time steps.

function boundary_layer_simulation(; closure, Lz, Δz₁, θ₀, Γ, stop_time, stretching = 1, zᵢ = 0, f = 0, uᵍ = 0,
                                     surface_temperature = nothing, cooling_rate = 0,
                                     surface_heat_flux = 0, initial_tke = 0)

    z = PiecewiseStretchedDiscretization(z = [0, Lz], Δz = [Δz₁, stretching * Δz₁])
    grid = RectilinearGrid(size = length(z) - 1; z, topology = (Flat, Flat, Bounded))

    reference_state = ReferenceState(grid, base_pressure = 1e5, potential_temperature = θ₀)
    dynamics = AnelasticDynamics(reference_state)

    if isnothing(surface_temperature)
        T₀ = nothing
        z₁ = first(znodes(grid, Center()))
        coefficient = (κ / log(z₁ / ℓʳ))^2
        ρθ_bc = FluxBoundaryCondition(surface_density(reference_state) * surface_heat_flux)
    else
        T₀ = Field{Center, Center, Nothing}(grid)
        set!(T₀, surface_temperature)
        coefficient = monin_obukhov_coefficient
        ρθ_bc = BulkSensibleHeatFlux(; coefficient, surface_temperature = T₀)
    end

    ρu_bc = BulkDrag(; coefficient, surface_temperature = T₀)
    boundary_conditions = (ρu = FieldBoundaryConditions(bottom = ρu_bc),
                           ρv = FieldBoundaryConditions(bottom = ρu_bc),
                           ρθ = FieldBoundaryConditions(bottom = ρθ_bc))

    model = AtmosphereModel(grid; dynamics, boundary_conditions, closure,
                            coriolis = FPlane(; f),
                            forcing = geostrophic_forcings(uᵍ, 0))

    θᵢ(z) = θ₀ + Γ * max(0, z - zᵢ)
    set!(model, θ = θᵢ, u = uᵍ, ρe = initial_tke)
    set!(model.tracers.ρe, reference_state.density * model.tracers.ρe)

    simulation = Simulation(model, Δt = 1minute; stop_time)
    cool!(sim) = set!(T₀, surface_temperature - cooling_rate * time(sim))
    iszero(cooling_rate) || add_callback!(simulation, cool!)

    return simulation
end

simulations = map(closures) do closure
    map(case -> boundary_layer_simulation(; closure, case...), cases)
end

for closure_simulations in simulations, simulation in closure_simulations
    run!(simulation)
end

# ## Boundary-layer depth
#
# The three layers span very different depths, a few hundred meters to a few kilometers, so the
# profiles are compared against ``z / hᵇˡ``, with the depth ``hᵇˡ`` diagnosed the way each case's
# literature defines it. GABLS1 and the neutral intercomparison take the height at which the stress
# falls to 5% of its maximum, divided by 0.95. The stress is a vector, ``|τ| = Kᵘ |∂_z 𝐮|``, so it
# does not vanish at the low-level jet, where the wind speed peaks but the wind is still turning
# with height. The convective case has no wind, so its depth is the height of the inversion, where
# ``∂_z θ`` is largest.

function stress_depth(model)
    u, v, w = model.velocities
    τ = Field(model.closure_fields.Kᵘ * sqrt(∂z(u)^2 + ∂z(v)^2))
    τₖ = interior(τ, 1, 1, :)
    kᵖ = argmax(τₖ)
    k = findnext(τ -> τ < 0.05 * τₖ[kᵖ], τₖ, kᵖ)
    return znodes(τ)[k] / 0.95
end

function inversion_depth(model)
    ∂zθ = Field(∂z(model.formulation.potential_temperature))
    return znodes(∂zθ)[argmax(interior(∂zθ, 1, 1, :))]
end

depths = (stable = stress_depth, neutral = stress_depth, convective = inversion_depth)

# ## The dry cases
#
# The figure shows what the model carries forward in time: potential temperature, wind speed, and
# turbulent kinetic energy. Solid lines are the Nakanishi–Niino constants, dashed lines the rational
# functions, both against ``z / hᵇˡ`` with the depth of the constant closure's layer. The legend
# records each case's depth and the maximum of its diffusivity.
#
set_theme!(fontsize = 14, linewidth = 2.5)
colors = (stable = :dodgerblue, neutral = :black, convective = :orangered)
linestyles = (NN09 = :solid, Rational = :dash)

function specific_tke(model)
    return Field(model.tracers.ρe / model.dynamics.reference_state.density)
end

fig = Figure(size = (1100, 400))
ax_θ = Axis(fig[1, 1]; xlabel = "θ - θ(z=0) (K)", ylabel = "z / hᵇˡ")
ax_U = Axis(fig[1, 2]; xlabel = "Wind speed (m s⁻¹)")
ax_e = Axis(fig[1, 3]; xlabel = "TKE (m² s⁻²)")

for ax in (ax_θ, ax_U, ax_e)
    ylims!(ax, 0, 1.5)
end
for ax in (ax_U, ax_e)
    hideydecorations!(ax, grid = false)
end

for name in keys(cases)
    reference_model = simulations.NN09[name].model
    hᵇˡ = depths[name](reference_model)
    Kᶜ_max = maximum(reference_model.closure_fields.Kᶜ)
    color = colors[name]

    for (set, closure_simulations) in pairs(simulations)
        model = closure_simulations[name].model
        u, v, w = model.velocities
        θ = model.formulation.potential_temperature
        linestyle = linestyles[set]

        U = Field(sqrt(u^2 + v^2))
        e = specific_tke(model)

        label = "$name: hᵇˡ = $(round(Int, hᵇˡ)) m, max Kᶜ = $(round(Int, Kᶜ_max)) m² s⁻¹"
        lines!(ax_θ, Field(θ - θ[1, 1, 1]), znodes(θ) ./ hᵇˡ; color, linestyle)
        lines!(ax_U, U, znodes(U) ./ hᵇˡ; color, linestyle)
        if set == :NN09
            lines!(ax_e, e, znodes(e) ./ hᵇˡ; color, linestyle, label)
        else
            lines!(ax_e, e, znodes(e) ./ hᵇˡ; color, linestyle)
        end
    end
end

axislegend(ax_e, position = :rt, framevisible = false)
axislegend(ax_θ, [LineElement(linestyle = :solid), LineElement(linestyle = :dash)], ["Nakanishi–Niino constants", "Rational functions"],
           position = :rb, framevisible = false)

save("single_column_tke_boundary_layer.png", fig) #src
fig

# ## A library of cloud-topped boundary layers
#
# Dry boundary layers exercise the closure's mechanics; clouds are where the choices in it bite.
# [Shen et al. (2022)](@cite Shen2022) ran large-eddy simulations of the boundary layer at 22
# points along the GPCI transect across the Pacific — off Peru, through the deep tropics, and from
# the California stratocumulus deck out into the trade cumulus — each forced by a global climate
# model's large-scale state for four months of the year and two climates, and published the
# library (CC0, [doi:10.22002/D1.20052](https://doi.org/10.22002/D1.20052)). The CNRM-CM6-1 slice of
# it, reduced to what a single column needs (see `validation/cloud_les_library`), is the
# `shen_et_al_2022_les_profiles` artifact: for each member the large-scale forcing the LES saw, its radiative
# heating, its surface fluxes, its initial and time-mean profiles, and the fluxes and TKE budget it
# produced.

using NCDatasets
using Oceananigans.Grids: ColumnEnsembleSize
using Pkg.Artifacts: ensure_artifact_installed, artifact_hash, artifact_path

artifacts_toml = joinpath(pkgdir(Breeze), "Artifacts.toml")
ensure_artifact_installed("shen_et_al_2022_les_profiles", artifacts_toml)
library = artifact_path(artifact_hash("shen_et_al_2022_les_profiles", artifacts_toml))

member(site, month) = joinpath(library, "cfsite$(lpad(site, 2, '0'))_CNRM-CM6-1_amip_$(month).nc")

# ## Driving a column the way the LES was driven
#
# The LES protocol is reproduced term by term, with the LES's own output standing in for
# everything the LES computed for itself, so that the closure is the only unknown in the column:
#
# * large-scale subsidence, horizontal advection and the GCM's vertical eddy advection ("fluctuation")
#   tendencies of temperature and moisture, which are time-invariant, as forcings;
# * the LES's radiative heating, with its diurnal cycle, as an hourly time series;
# * the LES's surface sensible and latent heat fluxes and momentum fluxes, prescribed;
# * relaxation of the winds toward the GCM winds on 6 hours everywhere, and of temperature and
#   moisture on 24 hours above the boundary layer, ramping in between 3.0 and 3.5 km, as in the LES.
#
# Temperature tendencies are supplied as energy forcings (`E`, a static-energy tendency), which the model
# converts to its potential temperature. Microphysics is warm-phase saturation adjustment; the LES also had
# drizzle, which is one reason its stratocumulus is thinner than a non-precipitating column's.
#
# The members are run together, as a column ensemble (see the single-column ensemble example): one
# model holds a column for each member, with the reference state, forcing and surface fluxes of
# that member's LES. The columns don't interact, and every kernel launch advances all of them.

function interpolated(zs, vs)
    return function (z)
        z ≤ zs[1] && return vs[1]
        z ≥ zs[end] && return vs[end]
        k = searchsortedlast(zs, z)
        w = (z - zs[k]) / (zs[k+1] - zs[k])
        return (1 - w) * vs[k] + w * vs[k+1]
    end
end

# The diagnostics of each column are averaged over the analysis window of its LES, the final two
# days, by a callback that accumulates them every ten minutes.

mutable struct TimeAverages{D, S}
    diagnostics :: D
    sums :: S
    counts :: Vector{Int}
    starts :: Vector{Float64}
    ends :: Vector{Float64}
end

TimeAverages(diagnostics, starts, ends) =
    TimeAverages(diagnostics, map(f -> zeros(size(interior(f, :, 1, :))), diagnostics),
                 zeros(Int, length(starts)), starts, ends)

function (averages::TimeAverages)(simulation)
    averaging = averages.starts .≤ time(simulation) .≤ averages.ends
    any(averaging) || return nothing
    for (sum, field) in zip(averages.sums, averages.diagnostics)
        compute!(field)
        sum[averaging, :] .+= interior(field, :, 1, :)[averaging, :]
    end
    averages.counts .+= averaging
    return nothing
end

time_means(averages, column) = map(sum -> sum[column, :] ./ averages.counts[column], averages.sums)

# Each column relaxes toward its own target profile and takes its own surface fluxes, through
# discrete-form forcings and boundary conditions that read the column's row of a field or of a time
# series. The time series are interpolated linearly in time, and held at their ends.

ramp(z) = z < 3000 ? 0.0 : z > 3500 ? 1.0 : (1 - cos(π * (z - 3000) / 500)) / 2
everywhere(z) = 1.0

@inline function relaxation(ϕ, i, j, k, grid, p)
    z = znode(i, j, k, grid, Center(), Center(), Center())
    return @inbounds p.rate * p.mask(z) * (p.target[i, j, k] - ϕ[i, j, k])
end

relax_u(i, j, k, grid, clock, fields, p) = relaxation(fields.u, i, j, k, grid, p)
relax_v(i, j, k, grid, clock, fields, p) = relaxation(fields.v, i, j, k, grid, p)
relax_θ(i, j, k, grid, clock, fields, p) = relaxation(fields.θ, i, j, k, grid, p)
relax_q(i, j, k, grid, clock, fields, p) = relaxation(fields.qᵉ, i, j, k, grid, p)

@inline function prescribed_flux(i, j, grid, clock, fields, p)
    times = p.times
    n = clamp(searchsortedlast(times, clock.time), 1, length(times) - 1)
    w = clamp((clock.time - times[n]) / (times[n+1] - times[n]), 0, 1)
    return @inbounds (1 - w) * p.values[i, n] + w * p.values[i, n+1]
end

# A profile of every member at the heights `z` of the model, as an `(N, 1, Nz)` array, and a time
# series of every member at `times`, as an `(N, Nt)` matrix

member_profiles(f, datasets, z) =
    reshape(stack([interpolated(ds["z"][:], f(ds)).(z) for ds in datasets]; dims = 1), length(datasets), 1, length(z))

member_series(f, datasets, times) = stack([interpolated(ds["time"][:], f(ds)).(times) for ds in datasets]; dims = 1)

using Breeze.TurbulenceClosures: shear_productionᶜᶜᶠ, buoyancy_productionᶜᶜᶠ, dissipationᶜᶜᶜ

function les_driven_columns(paths; closure, Δt = 1minute)
    datasets = NCDataset.(paths)
    N = length(datasets)
    ## the members share the vertical grid of the LES
    z = datasets[1]["z"][:]
    Nz = length(z)
    Lz = z[end] + (z[2] - z[1]) / 2
    grid = RectilinearGrid(size = ColumnEnsembleSize(Nz = Nz, ensemble = (N, 1)), z = (0, Lz),
                           topology = (Flat, Flat, Bounded))
    zᶜ = znodes(grid, Center())
    zᶠ = znodes(grid, Face())

    constants = ThermodynamicConstants()
    g = constants.gravitational_acceleration
    cᵖᵈ = constants.dry_air.heat_capacity

    ## Each column's reference state: its LES's reference pressure extrapolated to the surface, and
    ## its initial mixed-layer θ
    p₀ = [ds["p0"][1] + ds["rho0"][1] * g * z[1] for ds in datasets, j in 1:1]
    θ₀ = [ds["thetali_mean_initial"][1] for ds in datasets, j in 1:1]
    reference_state = ReferenceState(grid; base_pressure = p₀, potential_temperature = θ₀)
    dynamics = AnelasticDynamics(reference_state)
    ρ₀ = Array(interior(reference_state.surface_density, :, 1, 1))
    microphysics = SaturationAdjustment(equilibrium = WarmPhaseEquilibrium())

    profiles(name; z = zᶜ) = member_profiles(ds -> ds[name][:], datasets, z)

    ## Large-scale forcing
    wˢ = set!(ZFaceField(grid), profiles("ls_subsidence", z = zᶠ))
    subsidence = SubsidenceForcing(wˢ)

    dTdt = set!(CenterField(grid), member_profiles(ds -> cᵖᵈ .* (ds["dtdt_hadv"][:] .+ ds["dtdt_fluc"][:]), datasets, zᶜ))
    dqdt = set!(CenterField(grid), member_profiles(ds -> ds["dqtdt_hadv"][:] .+ ds["dqtdt_fluc"][:], datasets, zᶜ))

    ## The LES's radiative heating, hourly, on the times of the longest LES. A shorter LES keeps its
    ## last heating rate after it ends.
    times = Float64.(argmax(length, [ds["time"][:] for ds in datasets]))
    dTdt_rad = FieldTimeSeries{Center, Center, Center}(grid, times)
    heating = [cᵖᵈ .* ds["dtdt_rad_hourly"][:, :] for ds in datasets]
    for n in eachindex(times)
        rates = stack([h[:, min(n, size(h, 2))] for h in heating]; dims = 1)
        set!(dTdt_rad[n], reshape(rates, N, 1, Nz))
    end

    ## Relaxation, as in the LES, toward the GCM profiles the LES was initialized from: winds on 6 h everywhere,
    ## thermodynamics on 24 h above 3 km. (The file's `*_mean_nudge` profiles are the LES's own run means, not the targets.)
    relax(f, name, rate; mask = everywhere) =
        Forcing(f, discrete_form = true, parameters = (; rate, mask, target = set!(CenterField(grid), profiles(name))))

    forcing = (u = (subsidence, relax(relax_u, "u_mean_initial", 1 / 6hours)),
               v = (subsidence, relax(relax_v, "v_mean_initial", 1 / 6hours)),
               θ = (subsidence, relax(relax_θ, "thetali_mean_initial", 1 / 24hours; mask = ramp)),
               qᵉ = (subsidence, Forcing(dqdt), relax(relax_q, "qt_mean_initial", 1 / 24hours; mask = ramp)),
               E = (Forcing(dTdt), Forcing(dTdt_rad)))

    ## Surface fluxes prescribed from the LES time series
    series(name) = member_series(ds -> ds[name][:], datasets, times)
    ℒᵛ = [Breeze.Thermodynamics.liquid_latent_heat(ds["surface_temperature"][1], constants) for ds in datasets]
    prescribed(values) = FluxBoundaryCondition(prescribed_flux, discrete_form = true, parameters = (; times, values))
    boundary_conditions = (ρE = FieldBoundaryConditions(bottom = prescribed(series("shf_surface_mean"))),
                           ρqᵉ = FieldBoundaryConditions(bottom = prescribed(series("lhf_surface_mean") ./ ℒᵛ)),
                           ρu = FieldBoundaryConditions(bottom = prescribed(ρ₀ .* series("uw_surface_mean"))),
                           ρv = FieldBoundaryConditions(bottom = prescribed(ρ₀ .* series("vw_surface_mean"))))

    model = AtmosphereModel(grid; dynamics, microphysics, closure, forcing, boundary_conditions, advection = nothing)

    set!(model; θ = profiles("thetali_mean_initial"), qᵗ = profiles("qt_mean_initial"),
                u = profiles("u_mean_initial"), v = profiles("v_mean_initial"), ρe = 1e-3)
    set!(model.tracers.ρe, reference_state.density * model.tracers.ρe)

    window_starts = [ds.attrib["target_window_start"] for ds in datasets]
    window_ends = [ds.attrib["target_window_end"] for ds in datasets]
    simulation = Simulation(model; Δt, stop_time = maximum(window_ends), verbose = false)

    ## Diagnostics: the state, the closure's fluxes, and the terms of its TKE budget
    Kᵘ, Kᶜ, N² = model.closure_fields.Kᵘ, model.closure_fields.Kᶜ, model.closure_fields.N²
    u, v, w = model.velocities
    qᵗ = model.microphysical_fields.qᵉ
    e = Field(model.tracers.ρe / reference_state.density)
    diagnostics = (θˡ = model.formulation.potential_temperature,
                   qᵗ = qᵗ,
                   qˡ = model.microphysical_fields.qˡ,
                   u = u,
                   e = e,
                   Kᶜ = Kᶜ,
                   w′qᵗ′ = Field(- Kᶜ * ∂z(qᵗ)),
                   P = Field(KernelFunctionOperation{Center, Center, Face}(shear_productionᶜᶜᶠ, grid, Kᵘ, u, v)),
                   B = Field(KernelFunctionOperation{Center, Center, Face}(buoyancy_productionᶜᶜᶠ, grid, Kᶜ, N²)),
                   ε = Field(KernelFunctionOperation{Center, Center, Center}(dissipationᶜᶜᶜ, grid, closure, e, model.velocities, model.closure_fields)))

    averages = TimeAverages(diagnostics, window_starts, window_ends)
    add_callback!(simulation, averages, IterationInterval(10))

    close.(datasets)
    return simulation, averages
end

# The LES targets are the time means over the same window; the error of a column is the root mean
# square of its difference from the LES below 3 km, above which both are relaxed to the same state.

function specific_les_tke(ds)
    haskey(ds, "tke_nd_mean") && return ds["tke_nd_mean"][:]
    ## Older reduced artifacts kept energy density but omitted specific TKE. The exact
    ## conversion uses rho0_full; rho0 is a nearby, staggered reference density, so the
    ## specific TKE is approximate for those artifacts. Regenerated profiles retain exact tke_nd_mean.
    density_name = haskey(ds, "rho0_full") ? "rho0_full" : "rho0"
    return ds["tke_mean"][:] ./ ds[density_name][:]
end

function les_means(path)
    ds = NCDataset(path)
    means = (z = ds["z"][:],
             θˡ = ds["thetali_mean"][:],
             qᵗ = ds["qt_mean"][:],
             qˡ = ds["ql_mean"][:],
             u = ds["u_mean"][:],
             e = specific_les_tke(ds),
             ## PyCLES archives centered mass fluxes. Normalize by the reference density
             ## before comparing them to the SCM's kinematic -Kᶜ ∂z(qᵗ).
             w′qᵗ′ = (ds["qt_flux_z_mean"][:] .+ ds["qt_sgs_flux_z_mean"][:]) ./ ds["rho0"][:],
             P = ds["tke_prod_S_mean"][:],
             B = ds["tke_prod_B_mean"][:],
             cloud_fraction = mean(ds["cloud_fraction"][ds["time"][:] .≥ ds.attrib["target_window_start"]]),
             surface_temperature = mean(ds["surface_temperature"][:]))
    close(ds)
    return means
end

function rmse(column, les, z; below = 3000)
    k = z .≤ below
    return sqrt(mean((column[k] .- les[k]).^2))
end

# ## Four configurations
#
# Two coefficient sets, and two static stabilities: the dry buoyancy gradient
# ([`DryStaticStability`](@ref)), which treats a saturated parcel like a dry one, and the saturated
# buoyancy frequency ([`MoistStaticStability`](@ref), the default), in which a rising parcel
# condenses and its latent heating offsets part of the stratification.

configurations = (
    NN09 = constant_closure(static_stability = DryStaticStability()),
    Rational = TKEBasedTurbulenceClosure(static_stability = DryStaticStability()),
    NN09_moist = constant_closure(),
    Rational_moist = TKEBasedTurbulenceClosure(),
)

configuration_colors = (NN09 = :dodgerblue, Rational = :orangered, NN09_moist = :dodgerblue, Rational_moist = :orangered)
configuration_linestyles = (NN09 = :solid, Rational = :solid, NN09_moist = :dash, Rational_moist = :dash)
configuration_labels = (NN09 = "Nakanishi–Niino, dry N²", Rational = "Rational, dry N²",
                        NN09_moist = "Nakanishi–Niino, moist N²", Rational_moist = "Rational, moist N²")

# ## Running the library
#
# Every member of the `amip` climate — 21 sites and four months, 83 columns — runs with each of the
# four configurations. Site 16 is not in the library and site 15 has no January member. The
# members are six days long, except site 17 in July, whose LES is shorter: its column keeps the
# last forcing of its LES after its analysis window ends, which doesn't change its averages.

sites = [2:15; 17:23]
months = ["01", "04", "07", "10"]

members = [(; i, j, path = member(site, month))
           for (j, month) in enumerate(months) for (i, site) in enumerate(sites) if isfile(member(site, month))]
paths = [m.path for m in members]

runs = map(configurations) do closure
    simulation, averages = les_driven_columns(paths; closure)
    run!(simulation)
    (; simulation, averages)
end

# ## Two members in detail
#
# Site 17 in July is the stratocumulus deck off California: cloud fraction 0.96, a 460–1190 m cloud,
# 4 W m⁻² of sensible and 63 W m⁻² of latent heat flux over 291 K water. Site 22 in July, six
# hundred kilometers further out over 297.5 K water, is trade cumulus: cloud fraction 0.2, bases near
# 500 m and tops at 2.3 km. Between them lies the transition the library was built to span.

details = (stratocumulus = member(17, "07"), cumulus = member(22, "07"))

detail_columns = map(details) do path
    column = findfirst(==(path), paths)
    map(run -> (; run.simulation, means = time_means(run.averages, column)), runs)
end

detail_les = map(les_means, details)

# Each figure shows the state — liquid-water potential temperature, total water, cloud liquid.
# Solid lines are the dry static stability, dashed the moist; blue is Nakanishi–Niino, red
# Rational; black is the LES.

function detail_figure(name, columns, les)
    fig = Figure(size = (1200, 400))
    grid = columns.NN09.simulation.model.grid
    zc = znodes(grid, Center())
    ax_θ = Axis(fig[1, 1]; xlabel = "θˡ (K)", ylabel = "z (m)", title = string(name))
    ax_q = Axis(fig[1, 2]; xlabel = "qᵗ (g kg⁻¹)")
    ax_l = Axis(fig[1, 3]; xlabel = "qˡ (g kg⁻¹)")

    ztop = 1.6 * max(les.z[argmax(diff(les.θˡ))], 800)
    for ax in (ax_θ, ax_q, ax_l)
        ylims!(ax, 0, ztop)
    end
    for ax in (ax_q, ax_l)
        hideydecorations!(ax, grid = false)
    end

    ## Axes scaled to the LES below the top of the plot
    below = les.z .≤ ztop
    xlims!(ax_θ, minimum(les.θˡ[below]) - 1, maximum(les.θˡ[below]) + 1)

    les_kw = (color = :black, linewidth = 3.5)
    lines!(ax_θ, les.θˡ, les.z; les_kw..., label = "LES")
    lines!(ax_q, 1e3 .* les.qᵗ, les.z; les_kw...)
    lines!(ax_l, 1e3 .* les.qˡ, les.z; les_kw...)

    for (set, column) in pairs(columns)
        m = column.means
        color = configuration_colors[set]
        linestyle = configuration_linestyles[set]
        lines!(ax_θ, m.θˡ, zc; color, linestyle, label = configuration_labels[set])
        lines!(ax_q, 1e3 .* m.qᵗ, zc; color, linestyle)
        lines!(ax_l, 1e3 .* m.qˡ, zc; color, linestyle)
    end

    axislegend(ax_θ, position = :lt, framevisible = false)
    return fig
end

fig = detail_figure(:stratocumulus, detail_columns.stratocumulus, detail_les.stratocumulus)
save("single_column_tke_stratocumulus.png", fig) #src
fig

# With the dry static stability, both coefficient sets stop the boundary layer four hundred meters
# short of the LES inversion. The cloud layer of a stratocumulus deck is stably stratified in ``θᵨ`` —
# condensation warms it toward the moist adiabat — so the penetration depth shuts the mixing off just
# where the LES's turbulence is strongest, at cloud top, where radiative cooling drives it. The
# closure carries no turbulent kinetic energy there, the layer never reaches the inversion, and the
# moisture it cannot lift condenses into a fog through the lower layer that the LES does not have.
# The total-water flux shows the mechanism: through that fog it alternates between adjacent levels,
# a grid-scale staircase that a closure builds wherever it diffuses ``θˡ`` and ``qᵗ`` down their
# gradients but reads a dry ``N²`` that the diffusion itself makes stable. With the moist static
# stability the saturated layer is nearly neutral to the displacements the closure represents, and
# the fluxes are smooth. With the Nakanishi–Niino constants the layer deepens to the LES inversion
# and keeps a cloud at its top — twice the LES's liquid water, with the turbulent kinetic energy
# peaking in the middle of the layer rather than at cloud top, where the LES's radiative cooling
# puts it. Compare the rational configuration against these profiles in the figure below.

fig = detail_figure(:cumulus, detail_columns.cumulus, detail_les.cumulus)
save("single_column_tke_cumulus.png", fig) #src
fig

# The trade-cumulus column shows what a local closure with all-or-nothing condensation does to a
# cumulus layer. With the dry static stability the layer is capped at 1.2–1.3 km, a kilometer below
# the LES's cloud tops; moisture piles up beneath the cap until the whole layer saturates into a
# stratocumulus with three grams per kilogram of liquid that the LES does not have, and the fluxes
# in it carry the grid-scale staircase. With the moist static stability the saturated layer is
# near-neutral and the closure mixes it to the trade inversion, where the LES's cloud tops are — but
# it mixes it as a stratocumulus should be mixed: ``θˡ`` and ``qᵗ`` are uniform where the LES keeps a
# stratified, conditionally unstable cumulus layer, a cloud deck with a gram per kilogram of liquid
# sits under the inversion where the LES has a few hundredths from scattered cumulus, and the
# turbulent kinetic energy is two to three times the LES's. The mean state is smooth and the fluxes
# are steady; the error is that once the grid mean saturates, a layer that is 7 % cloudy in the LES
# is 100 % cloudy in the column, and every subsequent step follows from that. A subgrid condensation
# scheme — a cloud fraction from the variance of the saturation deficit — is what the closures that
# do well in cumulus pair with a TKE equation, and it is not part of this closure. The coefficient
# sets are a second-order distinction in both columns.

# ## The ensemble
#
# Each column of the ensemble is scored by the root-mean-square error of its time-mean ``θˡ`` and
# ``qᵗ`` below 3 km against its LES. The sites are laid out as in Shen et al. (2022): 2–4 lie off
# Peru, 11–15 in the deep tropics near the ITCZ, 17–18 under the California stratocumulus, and
# 19–23 across the northeast Pacific trades.

errors = Dict(name => (θˡ = fill(NaN, length(sites), length(months)),
                       qᵗ = fill(NaN, length(sites), length(months))) for name in keys(configurations))

for (column, m) in enumerate(members)
    les = les_means(m.path)
    for (name, run) in pairs(runs)
        means = time_means(run.averages, column)
        z = znodes(run.simulation.model.grid, Center())
        errors[name].θˡ[m.i, m.j] = rmse(means.θˡ, les.θˡ, z)
        errors[name].qᵗ[m.i, m.j] = 1e3 * rmse(means.qᵗ, les.qᵗ, z)
    end
end

# The heatmaps put the sites along the transect on the horizontal axis and the months on the
# vertical, one panel per configuration, with a common color scale for each variable so that the
# panels can be read against each other.

function error_heatmaps(variable, label)
    fig = Figure(size = (1300, 620))
    layout = (NN09 = (1, 1), Rational = (1, 2), NN09_moist = (2, 1), Rational_moist = (2, 2))
    colorrange = (0, maximum(filter(isfinite, vcat((vec(errors[name][variable]) for name in keys(configurations))...))))
    month_names = ["January", "April", "July", "October"]
    for (name, (row, col)) in pairs(layout)
        ax = Axis(fig[row, col]; title = configuration_labels[name],
                  xticks = (1:length(sites), string.(sites)), yticks = (1:length(months), month_names),
                  xlabel = row == 2 ? "cfSite" : "")
        heatmap!(ax, 1:length(sites), 1:length(months), errors[name][variable]; colormap = :viridis, colorrange)
        row == 2 || hidexdecorations!(ax, grid = false)
        col == 1 || hideydecorations!(ax, grid = false)
    end
    Colorbar(fig[:, 3]; colormap = :viridis, colorrange, label)
    return fig
end

fig = error_heatmaps(:θˡ, "RMSE of θˡ below 3 km (K)")
save("single_column_tke_ensemble_theta.png", fig) #src
fig

# And the same for total water:

fig = error_heatmaps(:qᵗ, "RMSE of qᵗ below 3 km (g kg⁻¹)")
save("single_column_tke_ensemble_moisture.png", fig) #src
fig

# The ensemble plots compare how static stability and stability functions affect each regime.
# The median errors summarize the four configurations:

for (name, closure) in pairs(configurations)
    θ_error = median(filter(isfinite, errors[name].θˡ))
    q_error = median(filter(isfinite, errors[name].qᵗ))
    println(rpad(configuration_labels[name], 28), " median RMSE: θˡ ", round(θ_error, digits = 2), " K,  qᵗ ", round(q_error, digits = 2), " g kg⁻¹")
end
