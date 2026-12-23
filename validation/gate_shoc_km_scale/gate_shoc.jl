# # GATE Phase III deep convection at km scale with SHOC
#
# A 200 km × 200 km doubly periodic box over the tropical Atlantic, run at 4, 2 or 1 km horizontal spacing with Breeze's
# default `SimplifiedHigherOrderClosure` (SHOC) and P3 microphysics, forced like the GATE Phase III
# case of the GCSS cloud-resolving-model intercomparison. The sounding, wind, large-scale advective tendencies and
# radiative cooling are the profiles of [Khairoutdinov2009](@citet) as shipped in
# [AtmosphericProfilesLibrary.jl](https://github.com/CliMA/AtmosphericProfilesLibrary.jl) (`GATE_III_*`).
#
# What is taken from the library: temperature, total water and zonal wind soundings, and the combined advective plus
# radiative temperature tendency and the advective moistening. What is NOT in the library, and is my choice here
# (check against the case description before quoting results):
#
#   - the sea surface temperature `T₀` and the bulk transfer coefficients (the surface fluxes are bulk aerodynamic),
#   - the zonal wind is relaxed to the observed profile with a 2 h time scale (the library has no wind forcing),
#   - no Coriolis force, no large-scale subsidence beyond what the tendencies contain,
#   - the run length, the 2 km → 4 km → 1 km resolutions and the stretched vertical grid (50 levels to 23 km).
#
# Run (one GPU):
#
#     RESOLUTION=4000 STOP_HOURS=72 julia --project=<env with Breeze, AtmosphericProfilesLibrary, CUDA> gate_shoc.jl
#
# `RESOLUTION` (m, default 4000), `STOP_HOURS` (default 72) and `OUTPUT_DIR` (default `.`) are read from the environment.

using Breeze
using Oceananigans: Oceananigans
using Oceananigans.Units
using AtmosphericProfilesLibrary
using CUDA
using Printf
using Random

Random.seed!(1974)
CUDA.functional() && CUDA.seed!(1974)

Oceananigans.defaults.FloatType = Float32
FT = Oceananigans.defaults.FloatType

resolution = parse(Float64, get(ENV, "RESOLUTION", "4000"))
stop_hours = parse(Float64, get(ENV, "STOP_HOURS", "72"))
output_dir = get(ENV, "OUTPUT_DIR", ".")
mkpath(output_dir)

# ## Grid: 200 km box, 50 levels stretched from 50 m (×1.1 per level, at most 750 m) to a 23 km top

L = 200kilometers
N = round(Int, L / resolution)

Δz = [50.0]
while length(Δz) < 50
    push!(Δz, min(750.0, 1.1 * Δz[end]))
end
Δz .*= 23_000 / sum(Δz)
zᶠ = [0.0; cumsum(Δz)]

grid = RectilinearGrid(GPU(); size = (N, N, length(Δz)), halo = (5, 5, 5), x = (0, L), y = (0, L), z = zᶠ,
                       topology = (Periodic, Periodic, Bounded))

# ## The GATE III profiles

T_profile = AtmosphericProfilesLibrary.GATE_III_T(FT)               # K
qᵗ_profile = AtmosphericProfilesLibrary.GATE_III_q_tot(FT)          # kg/kg
u_profile = AtmosphericProfilesLibrary.GATE_III_u(FT)               # m/s
dTdt_profile = AtmosphericProfilesLibrary.GATE_III_dTdt(FT)         # K/s, advective + radiative
dqtdt_profile = AtmosphericProfilesLibrary.GATE_III_dqtdt(FT)       # kg/kg/s, advective

# The sounding gives temperature, not potential temperature: integrate hydrostatic balance (vapor neglected, to a
# percent) for the pressure that converts T to θ and the temperature tendency to a potential temperature tendency.

p₀ = 101_000.0
g, Rᵈ, cᵖ = 9.81, 287.0, 1004.0
κ = Rᵈ / cᵖ
zs = range(0, 23_000, length = 2301)
ps = zeros(length(zs)); ps[1] = p₀
for k in 2:length(zs)
    T̄ = (T_profile(zs[k]) + T_profile(zs[k-1])) / 2
    ps[k] = ps[k-1] * exp(-g * (zs[k] - zs[k-1]) / (Rᵈ * T̄))
end
pressure(z) = ps[clamp(round(Int, z / 10) + 1, 1, length(zs))]
exner(z) = (pressure(z) / p₀)^κ
θ_profile(z) = T_profile(z) / exner(z)

# ## Reference state and dynamics

constants = ThermodynamicConstants()
reference_state = ReferenceState(grid, constants; base_pressure = p₀, potential_temperature = θ_profile(0))
dynamics = AnelasticDynamics(reference_state)

# ## Microphysics: P3 (predicted particle properties)

microphysics = P3Microphysics()
moisture = Breeze.AtmosphereModels.moisture_prognostic_name(microphysics)          # :ρqᵛ
specific_moisture = Symbol(chop(string(moisture), head = 1, tail = 0))              # :qᵛ

# ## Surface: bulk fluxes over a fixed sea surface temperature (my choice, not from the library)

T₀ = 299.88
Cᴰ, Cᵀ, Cᵛ = 1.2e-3, 1.1e-3, 1.1e-3

boundary_conditions = NamedTuple{(:ρu, :ρv, :ρE, moisture)}((
    FieldBoundaryConditions(bottom = BulkDrag(coefficient = Cᴰ)),
    FieldBoundaryConditions(bottom = BulkDrag(coefficient = Cᴰ)),
    FieldBoundaryConditions(bottom = BulkSensibleHeatFlux(coefficient = Cᵀ, surface_temperature = T₀)),
    FieldBoundaryConditions(bottom = BulkVaporFlux(coefficient = Cᵛ, surface_temperature = T₀))))

# ## Forcing: the library's temperature and moisture tendencies, wind relaxation, a sponge on w

∂t_θ = Field{Nothing, Nothing, Center}(grid)
set!(∂t_θ, z -> dTdt_profile(z) / exner(z))
∂t_q = Field{Nothing, Nothing, Center}(grid)
set!(∂t_q, z -> dqtdt_profile(z))

u_target = Field{Nothing, Nothing, Center}(grid)
set!(u_target, z -> u_profile(z))
u_relaxation = Relaxation(rate = 1 / 2hours, target = u_target)
sponge = Relaxation(rate = 1 / 300, mask = (x, y, z) -> clamp((z - 20_000) / 3000, 0, 1))

forcing = NamedTuple{(:θ, specific_moisture, :u, :w)}((Forcing(∂t_θ), Forcing(∂t_q), u_relaxation, sponge))

# P3 does not repair negative densities, so every non-negative scalar uses bounded WENO.

weno = WENO(order = 5)
bounded_weno = WENO(order = 5, bounds = (0.0, 1e30))
scalar_advection = NamedTuple(name => (name == :ρe ? weno : bounded_weno) for name in (:ρe, :ρqᵛ, Breeze.AtmosphereModels.prognostic_field_names(microphysics)...))

# ## Model: default SHOC, WENO advection

model = AtmosphereModel(grid; dynamics, microphysics, boundary_conditions, forcing,
                        thermodynamic_constants = constants,
                        closure = SimplifiedHigherOrderClosure(FT),
                        momentum_advection = WENO(order = 9),
                        scalar_advection = scalar_advection)

# A random potential temperature perturbation (±0.5 K) in the lowest 1.5 km triggers convection. With ±0.05 K nothing
# ignited in 12 h at 4 km (not run longer); with ±0.5 K, deep convection starts after about 12–15 h.

θᵢ(x, y, z) = θ_profile(z) + 1.0 * (rand() - 0.5) * (z < 1500)
set!(model, θ = θᵢ, qᵗ = (x, y, z) -> qᵗ_profile(z), u = (x, y, z) -> u_profile(z))

# ## Simulation: adaptive time step at advective CFL 0.7

simulation = Simulation(model; Δt = 1, stop_time = stop_hours * hour)
conjure_time_step_wizard!(simulation, cfl = 0.7, max_Δt = 10)
Oceananigans.Diagnostics.erroring_NaNChecker!(simulation)

wall_clock = Ref(time_ns())
function progress(sim)
    elapsed = 1e-9 * (time_ns() - wall_clock[])
    @info @sprintf("iter %d, t = %s, Δt = %s, max|w| = %.1f m/s, wall %s", iteration(sim), prettytime(sim), prettytime(sim.Δt),
                   maximum(abs, model.velocities.w), prettytime(elapsed))
    return nothing
end
add_callback!(simulation, progress, IterationInterval(500))

# ## Output: surface precipitation rate and w at 5 km every 5 minutes, hourly mean profiles

P = bottom_precipitation_flux(model)   # kg/m²/s of precipitating condensate leaving the domain; × 3600 for mm/h
w = model.velocities.w
k₅ = searchsortedfirst((zᶠ[1:end-1] .+ zᶠ[2:end]) ./ 2, 5000)
θ = liquid_ice_potential_temperature(model)
qᵛ = model.microphysical_fields.qᵛ

simulation.output_writers[:surface] = JLD2Writer(model, (; precipitation = P, w5km = view(w, :, :, k₅));
                                                 filename = joinpath(output_dir, "gate_shoc_$(Int(resolution))m_surface.jld2"),
                                                 schedule = TimeInterval(5minutes), overwrite_files = true)

profiles = (; θ = Average(θ, dims = (1, 2)), qᵛ = Average(qᵛ, dims = (1, 2)), w² = Average(w^2, dims = (1, 2)))
simulation.output_writers[:profiles] = JLD2Writer(model, profiles;
                                                  filename = joinpath(output_dir, "gate_shoc_$(Int(resolution))m_profiles.jld2"),
                                                  schedule = AveragedTimeInterval(1hour), overwrite_files = true)

run!(simulation)
