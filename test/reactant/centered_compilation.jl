include("advection_compilation_setup.jl")

# The default advection, `Centered`.  Each topology compiles its own gradient, so by default only
# the three that no other Reactant test compiles run: bounded with a flat direction, fully
# bounded, and fully periodic, the only one periodic in z.  Two dimensions with periodic
# directions are compiled in `advection_diffusion_ad.jl`, periodic-periodic-bounded with the
# default advection in the microphysics tests, and periodic-bounded-bounded on a
# latitude-longitude grid in `lat_lon_compilation.jl`.
topologies = test_sweep([
    ("Bounded, Bounded, Flat",       (Bounded,  Bounded,  Flat),     2),
    ("Bounded, Bounded, Bounded",    (Bounded,  Bounded,  Bounded),  3),
    ("Periodic, Periodic, Periodic", (Periodic, Periodic, Periodic), 3),
    ("Periodic, Periodic, Flat",     (Periodic, Periodic, Flat),     2),
    ("Periodic, Bounded, Bounded",   (Periodic, Bounded,  Bounded),  3),
    ("Periodic, Periodic, Bounded",  (Periodic, Periodic, Bounded),  3),
]; representatives=3)

run_advection_tests("Centered", (;), topologies)
