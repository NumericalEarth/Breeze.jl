include(joinpath(@__DIR__, "microphysics_compilation_setup.jl"))

microphysics = P3Microphysics()

initial_state = (; qᵛ=0.01, qᶜˡ=1e-4, qʳ=1e-5, nʳ=1e6, qⁱ=1e-5, nⁱ=1e5)

# P3 is column physics: the rectilinear grid compiles all of it.  Reactant on a latitude-longitude
# grid is compiled with the one-moment scheme in `1m_microphysics.jl`, and without microphysics in
# `lat_lon_compilation.jl`.
rectilinear_grid = filter(((label, _),) -> startswith(label, "RectilinearGrid"), grid_configs)

run_microphysics_tests("P3Microphysics", microphysics, initial_state; grids=rectilinear_grid)
