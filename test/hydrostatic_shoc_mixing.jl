using Breeze
using Oceananigans
using Test

include("hydrostatic_moist_utils.jl")

using Oceananigans.TimeSteppers: update_state!
using Breeze.HydrostaticMoistTurbulence: MoistTurbulentMixing, moist_turbulent_mixing_step!
using Breeze.TurbulenceClosures: SimplifiedHigherOrderClosure, MoistStaticStability

#####
##### SimplifiedHigherOrderClosure as the vertical mixing of moist `HydrostaticDynamics`
##### (`MoistTurbulentMixing`), in the heights of the column. Single columns, Float64, CPU.
#####

const columns_directory = joinpath(@__DIR__, "hydrostatic_moist_columns")

function shoc_column(name; microphysics = mixed_phase_microphysics(), e = 0.1)
    column, header = read_column(joinpath(columns_directory, name * ".csv"))
    Nz = length(column.k)
    grid = RectilinearGrid(CPU(), Float64; size=Nz, x=0, y=0, z=(0, 1), topology=(Flat, Flat, Bounded))
    A = vcat(column.A_lower, column.A_upper[end])
    B = vcat(column.B_lower, column.B_upper[end])
    dynamics = HydrostaticDynamics(pressure_coefficient=A, surface_pressure_coefficient=B)
    model = AtmosphereModel(grid; dynamics, microphysics, tracers = :ρe, formulation = moist_formulation(),
                            momentum_advection = VectorInvariant())
    set_column_state!(model, header["dry_surface_pressure_Pa"], column.theta, column.r_e, column.r_r)
    ρᵗ = Array(interior(model.dynamics.moisture.total_density))
    interior(model.velocities.u) .= reshape([10 * (k / Nz)^0.3 for k in 1:Nz], 1, 1, Nz)
    interior(model.tracers.ρe) .= ρᵗ .* e
    update_state!(model; compute_tendencies=false)
    return model
end

@testset "SimplifiedHigherOrderClosure on moist HydrostaticDynamics" begin
    for name in ("moist_tropical", "midlatitude_frontal")
        @testset "Mixing and subgrid cloud [$name]" begin
            model = shoc_column(name)
            mixing = MoistTurbulentMixing(model; closure = SimplifiedHigherOrderClosure(Float64))
            @test mixing.closure.static_stability isa MoistStaticStability
            @test !isnothing(mixing.closure_fields.subgrid_cloud)
            W⁰ = sum(column_water(model))
            for _ in 1:20
                moist_turbulent_mixing_step!(mixing, model, 600.0)
            end
            K = Array(interior(mixing.closure_fields.Kᶜ))
            cl = mixing.closure_fields.subgrid_cloud.cloud
            aᶜ = Array(interior(cl.aᶜ)); qˡ = Array(interior(cl.qˡ)); qˡ′² = Array(interior(cl.qˡ′²))
            @info name maximum(K) extrema(aᶜ) maximum(qˡ) maximum(qˡ′²)
            @test all(isfinite, K) && all(≥(0), K) && maximum(K) > 0
            @test all(isfinite, aᶜ) && all(a -> 0 ≤ a ≤ 1, aᶜ)
            @test all(isfinite, qˡ) && all(≥(0), qˡ)
            @test all(isfinite, qˡ′²) && all(≥(0), qˡ′²)
            @test all(isfinite, Array(interior(model.tracers.ρe)))
            @test isapprox(sum(column_water(model)), W⁰; rtol=1e-10)
        end
    end
end
