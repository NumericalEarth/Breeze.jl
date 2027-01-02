# Helpers of the per-column coefficient tests (`per_column_coefficients.jl`, `per_column_p3_coefficients.jl`):
# one model integrating an ensemble of closures must reproduce, column by column, separate single-column
# models of each closure. Two files, not one: a worker is recycled only between files, and on a GPU with
# Julia 1.11 the compilations of all the closures in one worker reached 25-29 GiB (earlyoom, CI on glw/shoc).

using Breeze
using Breeze.TurbulenceClosures
using Breeze.TurbulenceClosures: column_closure
using Breeze.Microphysics.PredictedParticleProperties: SubgridCondensation, AllProcesses
using Oceananigans
using Oceananigans.Architectures: on_architecture
using Oceananigans.Grids: ColumnEnsembleSize
using Adapt: adapt
using Test

const Nz = 12

function column_grid(FT, N₁)
    size = N₁ == 1 ? Nz : ColumnEnsembleSize(Nz=Nz, ensemble=(N₁, 1), Hz=3)
    return RectilinearGrid(default_arch, FT; size, z=(0, 2000), topology=(Flat, Flat, Bounded))
end

# `closure` is a closure, or a function of the grid that returns one
default_microphysics(FT) = SaturationAdjustment(equilibrium=WarmPhaseEquilibrium())

function integrate_columns(FT, closure, N₁; steps = 10, Δt = 10, microphysics = default_microphysics(FT))
    grid = column_grid(FT, N₁)
    reference_state = ReferenceState(grid, ThermodynamicConstants(FT); base_pressure=101325, potential_temperature=290)
    closure = closure isa Function ? closure(grid) : closure
    boundary_conditions = (; ρθ = FieldBoundaryConditions(bottom=FluxBoundaryCondition(FT(0.1))),
                             ρqᵗ = FieldBoundaryConditions(bottom=FluxBoundaryCondition(FT(5e-5))))
    model = AtmosphereModel(grid; dynamics = AnelasticDynamics(reference_state), closure, boundary_conditions, microphysics)
    set!(model; θ = z -> 290 + 3e-3 * max(z - 800, 0), qᵗ = z -> 0.014 - 2e-6 * z, u = 5)
    set!(model.tracers.ρe, reference_state.density * FT(0.1))
    for _ in 1:steps
        time_step!(model, Δt)
    end
    fields = Oceananigans.prognostic_fields(model)
    names = (:ρe, :ρu, :ρθ, filter(name -> name ∉ (:ρe, :ρu, :ρv, :ρw, :ρθ), keys(fields))...)
    return map(name -> Array(interior(fields[name])), names)
end

function test_per_column_equals_single_columns(FT, closures; kw...)
    N₁ = length(closures)
    matrix = reshape(collect(closures), N₁, 1)
    ensemble = integrate_columns(FT, grid -> per_column_closure(grid, matrix), N₁; kw...)
    # On the CPU the columns of the ensemble equal the single columns to the bit. On a GPU the
    # ensemble and the single column are different kernels (a `PerColumnCoefficient` against a
    # number), which the compiler can fuse into different multiply-adds: differences of a few tens
    # of eps, seen with the smooth clipping of SHOC's assumed PDF.
    tolerance = (default_arch isa CPU ? 10 : 1000) * eps(FT)
    for (n, closure) in enumerate(closures)
        single = integrate_columns(FT, closure, 1; kw...)
        for (e, s) in zip(ensemble, single)
            @test isapprox(e[n, 1, :], s[1, 1, :]; rtol = tolerance)
        end
    end
    # The members differ: the test is not one of identical columns
    @test ensemble[1][1, 1, :] != ensemble[1][N₁, 1, :]
end

tke_closure(FT, ℂⁱ, ℂᴰ⁰; kw...) =
    TKEBasedTurbulenceClosure(FT; mixing_length = GradientLimitedMixingLength(ℂˢ=1.3, ℂⁱ=ℂⁱ),
                              stability_functions = RationalStabilityFunction(ℂᴰ⁰=ℂᴰ⁰), kw...)
