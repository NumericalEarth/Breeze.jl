include(joinpath(@__DIR__, "setup.jl"))


using Breeze
using Oceananigans
using Oceananigans.Operators: divᶜᶜᶜ
using Test

# Uniform flow past a flat-faced cylinder (issue #1233)
function near_body_divergence(pressure_solver)
    underlying = RectilinearGrid(default_arch; size = (32, 16, 16), x = (-8, 8), y = (-4, 4), z = (-4, 4),
                                 topology = (Periodic, Periodic, Bounded))
    body(x, y, z) = (y^2 + z^2 < 0.49) & (-3 < x < 3)
    grid = ImmersedBoundaryGrid(underlying, GridFittedBoundary(body))

    reference_state = ReferenceState(grid, ThermodynamicConstants(), base_pressure=101325, potential_temperature=300)
    dynamics = AnelasticDynamics(reference_state; pressure_solver)
    model = AtmosphereModel(grid; dynamics)
    set!(model; θ=300, u=10)

    for _ in 1:3
        time_step!(model, 0.01)
    end

    div = Field(KernelFunctionOperation{Center, Center, Center}(divᶜᶜᶜ, grid, model.momentum...))
    compute!(div)
    x, y, z = xnodes(underlying, Center()), ynodes(underlying, Center()), znodes(underlying, Center())
    shifts = (-0.6, 0, 0.6)
    near = [any(body(x + a, y + b, z + c) for a in shifts, b in shifts, c in shifts) for x in x, y in y, z in z]
    inside = [body(x, y, z) for x in x, y in y, z in z]

    return maximum(abs, Array(interior(div))[near .& .!inside])
end

# ρU / Δx ≈ 23 kg m⁻³ s⁻¹; the Fourier–tridiagonal solve alone leaves about 0.4 next to the body
@testset "AnelasticConjugateGradientSolver on an ImmersedBoundaryGrid" begin
    @test near_body_divergence(nothing) < 1e-5
    @test near_body_divergence(AnelasticConjugateGradientSolver(reltol=1e-10, abstol=1e-12)) < 1e-6
end

@testset "AnelasticConjugateGradientSolver without an immersed boundary" begin
    grid = RectilinearGrid(default_arch; size = (16, 8, 8), x = (-8, 8), y = (-4, 4), z = (-4, 4),
                           topology = (Periodic, Periodic, Bounded))
    reference_state = ReferenceState(grid, ThermodynamicConstants(), base_pressure=101325, potential_temperature=300)
    dynamics = AnelasticDynamics(reference_state; pressure_solver=AnelasticConjugateGradientSolver(reltol=1e-10))
    model = AtmosphereModel(grid; dynamics)
    # The settings are replaced by Oceananigans' conjugate-gradient Poisson solver, held by the dynamics
    @test model.pressure_solver isa Oceananigans.Solvers.ConjugateGradientPoissonSolver
    @test model.dynamics.pressure_solver === model.pressure_solver
    set!(model; θ=300, u=(x, y, z) -> 10 + sin(π * x / 8))
    time_step!(model, 0.01)
    div = Field(KernelFunctionOperation{Center, Center, Center}(divᶜᶜᶜ, grid, model.momentum...))
    compute!(div)
    @test maximum(abs, interior(div)) < 1e-6
end

@testset "AnelasticConjugateGradientSolver summaries and reference-state updates" begin
    grid = RectilinearGrid(default_arch; size = (16, 8, 8), x = (-8, 8), y = (-4, 4), z = (0, 2000),
                           topology = (Periodic, Periodic, Bounded))
    reference_state = ReferenceState(grid, ThermodynamicConstants(), base_pressure=101325, potential_temperature=300)

    settings = AnelasticConjugateGradientSolver(reltol=1e-10, maxiter=50)
    dynamics = AnelasticDynamics(reference_state; pressure_solver=settings)
    @test summary(dynamics.pressure_solver) == "AnelasticConjugateGradientSolver(reltol=1.0e-10, maxiter=50)"
    @test occursin("pressure_solver: AnelasticConjugateGradientSolver(reltol=1.0e-10, maxiter=50)", sprint(show, dynamics))

    default_dynamics = AnelasticDynamics(reference_state)
    @test summary(default_dynamics.pressure_solver) == "DefaultPressureSolver(Float64)"
    @test occursin("pressure_solver: DefaultPressureSolver(Float64)", sprint(show, default_dynamics))

    model = AtmosphereModel(grid; dynamics)
    cg = model.pressure_solver.conjugate_gradient_solver
    @test summary(cg.linear_operation!) == "AnelasticOperator"
    @test summary(cg.preconditioner) == "AnelasticFourierPreconditioner"

    # A built solver is passed through unchanged when the dynamics is re-specified
    rebuilt = AnelasticDynamics(reference_state; pressure_solver=model.pressure_solver)
    @test rebuilt.pressure_solver === model.pressure_solver

    # Changing the reference state updates the preconditioner's tridiagonal coefficients
    fourier_solver = cg.preconditioner.fourier_solver
    diagonal_before = Array(fourier_solver.batched_tridiagonal_solver.b)
    compute_reference_state!(model, 260, 0)
    diagonal_after = Array(fourier_solver.batched_tridiagonal_solver.b)
    @test !(diagonal_after ≈ diagonal_before)

    set!(model; θ=300, u=(x, y, z) -> 10 + sin(π * x / 8))
    time_step!(model, 0.01)
    div = Field(KernelFunctionOperation{Center, Center, Center}(divᶜᶜᶜ, grid, model.momentum...))
    compute!(div)
    @test maximum(abs, interior(div)) < 1e-6
end
