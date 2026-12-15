include(joinpath(dirname(@__DIR__), "setup.jl"))

using Breeze
using Breeze.Microphysics: DCMIP2016KesslerMicrophysics
using Breeze.AtmosphereModels: specific_prognostic_moisture
using Breeze.Thermodynamics: TetensFormula
using Oceananigans
using Oceananigans.Architectures: ReactantState
using Reactant
using Enzyme
using Test

Reactant.set_default_backend(default_arch isa GPU ? "gpu" : "cpu")

function initialize_total_water!(model, total_water)
    FT = eltype(model.grid)
    set!(model; ρ=FT(1), θ=FT(300), qᵗ=total_water, qᶜˡ=FT(0.001), qʳ=FT(0.002))
    return nothing
end

function initialized_water_mass(model, total_water)
    initialize_total_water!(model, total_water)
    return sum(interior(model.moisture_density))
end

function initialization_gradient!(model, total_water, dtotal_water)
    dmodel = Enzyme.make_zero(model)
    Enzyme.autodiff(Enzyme.ReverseWithPrimal, initialized_water_mass, Enzyme.Active,
                    Enzyme.Duplicated(model, dmodel), Enzyme.Duplicated(total_water, dtotal_water))
    return dtotal_water
end

# The directional derivative of the initialized water mass along `δtotal_water`, and the mass,
# by forward mode. Like the gradient above, it has no time loop and so no checkpointing.
function initialization_tangent(model, total_water, δtotal_water)
    dmodel = Enzyme.make_zero(model)
    jvp, water_mass = Enzyme.autodiff(Enzyme.ForwardWithPrimal, initialized_water_mass, Enzyme.Duplicated,
                                      Enzyme.Duplicated(model, dmodel), Enzyme.Duplicated(total_water, δtotal_water))
    return jvp, water_mass
end

@testset "Reactant total-water initialization [$FT]" for FT in test_float_types()
    grid = RectilinearGrid(ReactantState(), FT; size=4, z=(0, 100), topology=(Flat, Flat, Bounded))
    # Reactant requires a static sedimentation substep bound; this test never steps
    microphysics = DCMIP2016KesslerMicrophysics(FT; maximum_sedimentation_substeps=1)
    thermodynamic_constants = ThermodynamicConstants(FT; saturation_vapor_pressure=TetensFormula(FT))
    # The gradient differentiates through the θˡⁱ → T inversion. With the default early-exit
    # NewtonSolver, XLA fuses the differentiated iterations with the moisture check into a GPU kernel
    # that never finishes (Julia 1.13), so use the fixed-trip solver recommended for Reactant runs.
    formulation = LiquidIcePotentialTemperatureFormulation(temperature_solver=FixedIterations(2))
    model = AtmosphereModel(grid; microphysics, thermodynamic_constants, formulation,
                            dynamics=CompressibleDynamics())
    total_water = CenterField(grid)
    set!(total_water, FT(0.01))

    initialize_total_water!(model, total_water)
    @test all(isapprox.(Array(interior(model.moisture_density)), FT(0.007); rtol=20eps(FT)))

    # The same compiled initializer must read the current input values at each call.
    compiled = @with_stack_size Reactant.@compile sync=true initialize_total_water!(model, total_water)
    for water in FT.((0.01, 0.02))
        set!(total_water, water)
        compiled(model, total_water)
        vapor = Array(interior(model.moisture_density))
        @test all(isapprox.(vapor, water - FT(0.003); rtol=20eps(FT)))
        @test all(isapprox.(Array(interior(model.dynamics.total_density)), FT(1); rtol=20eps(FT)))
    end

    # The moisture check must not prevent differentiation through initialization.
    dtotal_water = CenterField(grid)
    compiled_gradient = @with_stack_size Reactant.@compile raise=true raise_first=true sync=true initialization_gradient!(
        model, total_water, dtotal_water)
    gradient = @with_stack_size compiled_gradient(model, total_water, dtotal_water)
    @test all(isapprox.(Array(interior(gradient)), FT(1); rtol=50eps(FT)))

    # Forward mode along a deterministic, nonzero and non-uniform direction, whose halos `set!`
    # leaves at zero. Both modes differentiate the same program, so they agree up to roundoff,
    # far below sqrt(eps(FT)) (1.5e-8 in Float64, 3.5e-4 in Float32); a wrong tangent is off by O(1).
    @testset "Raise forward" begin
        δtotal_water = CenterField(grid)
        set!(δtotal_water, (args...) -> 1 + sin(sum(args) / 100))
        compiled_tangent = @with_stack_size Reactant.@compile raise=true raise_first=true sync=true initialization_tangent(
            model, total_water, δtotal_water)
        jvp, water_mass = @with_stack_size compiled_tangent(model, total_water, δtotal_water)

        rtol = sqrt(eps(FT))
        gδ = Array(interior(gradient)) .* Array(interior(δtotal_water))
        @test jvp ≈ sum(gδ) rtol=rtol atol=rtol * sum(abs, gδ)
        # The reverse program does not return its primal: compare with the eager initialization
        initialize_total_water!(model, total_water)
        @test water_mass ≈ sum(Array(interior(model.moisture_density))) rtol=rtol
    end

    # This value changes after compilation. The eager call raises; the compiled call
    # cannot, so it marks the invalid state's moisture as NaN instead.
    set!(total_water, FT(0))
    @test_throws ArgumentError initialize_total_water!(model, total_water)
    compiled(model, total_water)
    @test all(isnan, Array(interior(model.moisture_density)))
    @test all(isnan, Array(interior(specific_prognostic_moisture(model))))
end
