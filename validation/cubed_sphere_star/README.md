# Star volume fluxes in the compressible core on the conformal cubed sphere

Dry checks of `MomentumCoupledVelocityWENOVectorInvariant` with `reconstruction_geometry = VertexFrames(...)` on a
`ConformalCubedSphereGrid` with `volume_flux_operator = StarVolumeFlux()`. They need an Oceananigans that has these two
(the cubed-sphere vertex-frame branch), CubedSphere, and this Breeze. Each script states its usage at the top.

| script | checks |
|---|---|
| `dispatch_check.jl N` | every new operator is active; configurations that would step without `S` are refused |
| `dry_prototype.jl` | rest, rotation and jet cases, new against present scheme |
| `terrain_tests.jl` | zero terrain against the flat grid; rest, tracer and jet over a mountain |
| `old_scheme_dump.jl`, `compare_dumps.jl`, `bitwise.jl` | the present scheme, bit for bit, between two Breeze trees |
| `substeps.jl` | acoustic substeps and Courant numbers for the three horizontal mappings |
| `acoustic_stability.jl`, `false_divergence.jl` | linear analyses of the operator |

Environment variables of the stepping scripts: `PROTO_GRID` (`elliptic`, the default, `geometric` or `conformal`),
`PROTO_DT`, `PROTO_NZ`, `PROTO_ACOUSTIC_CFL`, `PROTO_SPONGE`, `PROTO_STRETCHED`, `PROTO_MOUNTAIN`, `PROTO_OUTPUT`.
