# Substeps per MIS6 stage and the real horizontal acoustic Courant number per substep, c Δτ / Δmin
using Breeze, Oceananigans, Printf
const CE = Breeze.CompressibleEquations
constants = ThermodynamicConstants(Float64)
Rᵈ = Breeze.Thermodynamics.dry_air_gas_constant(constants); cᵖ = constants.dry_air.heat_capacity
c = sqrt(cᵖ / (cᵖ - Rᵈ) * Rᵈ * 300)
d = Breeze.TimeSteppers.multirate_infinitesimal_step_tableau(:ConvexLinearMIS6, Float64).d
println("MIS6 stage intervals β = ", round.(collect(d), digits = 3))
OSSG = Oceananigans.OrthogonalSphericalShellGrids
grids = ("elliptic" => (; non_uniform_conformal_mapping = true, spacing = OSSG.EllipticSpacing()),
         "geometric" => (; non_uniform_conformal_mapping = true, spacing = OSSG.GeometricSpacing()),
         "conformal" => (; non_uniform_conformal_mapping = false))
for (name, mapping) in grids
spacing = Dict{Int, Float64}()
for (N, Δt) in ((45, 300), (48, 300), (48, 450), (48, 600), (48, 900), (90, 150), (270, 120), (450, 24))
    Δmin = get!(() -> CE.minimum_horizontal_spacing(ConformalCubedSphereGrid(CPU(); panel_size = (N, N, 1), z = (0, 1), horizontal_direction_halo = 4, mapping...)), spacing, N)
    for cfl in (2.0, 0.5)
        stages = map(β -> CE.stage_substep_count_and_size(CE.ProportionalSubsteps(), β, Float64(Δt), Δmin, constants, cfl, nothing), collect(d))
        worst = maximum(c * s[2] / Δmin for s in stages)
        @printf("SUBSTEPS %s C%d Δt %d Δmin %.2f km acoustic_cfl %.1f: counts %s, largest c Δτ/Δmin %.2f\n", name, N, Δt, Δmin / 1000, cfl, string([s[1] for s in stages]), worst)
    end
end
end
