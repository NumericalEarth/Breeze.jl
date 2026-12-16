include("advection_compilation_setup.jl")

# Each topology compiles its own gradient.  Fully bounded comes first, being the one representative
# run by default: it has the near-boundary WENO stencils in all three directions, and it runs the
# limiter of bounded WENO near the walls.  The periodic halo fill is independent of the advection
# scheme and is compiled in `centered_compilation.jl`, `advection_diffusion_ad.jl`, the
# microphysics tests and `lat_lon_compilation.jl`.
topologies = test_sweep([
    ("Bounded, Bounded, Bounded",   (Bounded, Bounded, Bounded), 3),
    ("Periodic, Bounded, Bounded",  (Periodic, Bounded, Bounded), 3),
    ("Periodic, Periodic, Bounded", (Periodic, Periodic, Bounded), 3),
])

# This rewrite of Enzyme-JAX is slow on the WENO gradients, and takes most of the compilation of the
# bounded one.
# TODO: use the default passes once the rewrite is fast on these gradients.
excluded_passes = push!(copy(OceananigansReactantExt.disabled_passes), "transpose_broadcast_in_dim_to_broadcast_in_dim")

run_advection_tests("WENO(order=5)", (; advection=WENO(order=5)), topologies; excluded_passes)
run_advection_tests("WENO(order=5, bounds=(0,1))", (; advection=WENO(order=5, bounds=(0, 1))), topologies; excluded_passes)
