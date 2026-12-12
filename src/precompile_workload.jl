using Oceananigans.Architectures: CPU
using Oceananigans.Fields: set!
using Oceananigans.Grids: RectilinearGrid
using Oceananigans.TimeSteppers: time_step!

using PrecompileTools: @compile_workload, @setup_workload

# A few small models, built, set, and stepped once, cache the code that most uses of Breeze share:
# the grid-independent parts of model construction, `set!`, and time stepping, which are largely
# methods of Oceananigans, KernelAbstractions, and Base specialized on Breeze's types. Kernels are
# compiled for the size and topology of a grid, so a single small grid is used: caching more grids
# would lengthen precompilation for little gain. Users can disable this workload with
# PrecompileTools' `precompile_workload` preference.
@setup_workload begin
    grid = RectilinearGrid(CPU(); size=(2, 2, 8), extent=(100, 100, 1000))

    @compile_workload begin
        model = AtmosphereModel(grid)
        set!(model; θ=300, qᵗ=0)
        time_step!(model, 1)

        model = AtmosphereModel(grid; microphysics=SaturationAdjustment())
        set!(model; θ=300, qᵗ=1e-3)
        time_step!(model, 1)

        model = AtmosphereModel(grid; dynamics=CompressibleDynamics(SplitExplicitTimeDiscretization()))
        set!(model; θ=300, qᵗ=0)
        time_step!(model, 1)
    end
end
