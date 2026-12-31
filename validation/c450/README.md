# C450 horizontal momentum validation

This is a CPU initial-tendency test of Breeze, with no evolution or filter. Run from this directory with Julia 1.13.2. Use a new directory outside the checkout for the environment.

```sh
bash prepare.sh /tmp/c450-validation
julia --startup-file=no -O0 -t2 --project=/tmp/c450-validation validate.jl small-local.csv 24 48 96
julia --startup-file=no -O0 -t2 --project=/tmp/c450-validation validate.jl c450-local.csv 450
# Optional, with a campaign atmosphere grid
julia --startup-file=no -O0 -t2 --project=/tmp/c450-validation verify_grid.jl /path/to/atm_grid.jld2
```

The script reconstructs source trees in fresh directories. It only needs network access for the public Git bases and package installation. The production hashes below identify local integration commits. The three source patches in inputs/ capture the differences from public bases, including the campaign's time-stepper edits, which are inactive in this test. No forecast or checkpoint is needed. The tests write only aggregate CSVs. The CSV units are m/s². Multiply columns rms and peak by 3600 to obtain m/s per hour.

## Geometry and pins

* Breeze cd66be427a914dc0e7566869e1f3eb8cf2089e87 with the campaign hybrid pressure edits
* Oceananigans 6ce8c06dcc0465f4b0d009d1bf029a42d8c9cf1e
* CubedSphere bb1ef6fd7c58f7b37bd44699a99384b7392b9d7f with the N=450 table override
* Coupled application 19ce87ab022d6cce954eddd34c496853f34096f2 for the scheme selection and rotation normalization

C450 uses the supplied 451 × 451 Float64 quadrant X.bin directly. Its generator is unknown. At C450 the maximum absolute difference from the pinned elliptic solver is 0.0785752824312777 in reference coordinates. Float32 center longitude, latitude and horizontal area match all 1,215,000 cells in each of forecasts 52652 and 52795 exactly. The panel orthogonalization setting is nothing, radius 6,371,000 m, and halos (5,5,4). The C24/48/96 sequence uses the pinned native elliptic solver (strength 0.56, core 1.75). Do not fit a convergence slope through C450.

## Manufactured fields

Ten uniform 100 m layers with zero SLEVE terrain, unit dry density, zero vertical flow, hydrostatic reference pressure and horizontally varying pressure perturbation. Evaluate level 5. The terrain pressure-gradient method, AIVA (0.5, 240 s), native velocity halos, spherical Coriolis and momentum operators are active. No physics, moist loading, terrain slopes, time integration or acoustic update enters these horizontal residuals. The time step only initializes AIVA, whose vertical flux vanishes here.

The tilted rotation has unit axis (−sin 45°, 0, cos 45°), speed 2π × 6371220 / (12 days) and velocity U = speed × (axis × r) for unit position r. Its potential is −(aΩ + speed/2) speed (axis · r)². The geographic rotation axis is retained in the production Coriolis method. Therefore this is a truncation error relative to the local analytic tendency, not a claim of steady balance with tilted planetary rotation.

The second field is the Williamson test 6 Rossby–Haurwitz initial condition with R=4 and ω=K=7.848×10⁻⁶ s⁻¹, using the model radius and spin. Its pressure perturbation is the standard geopotential up to an irrelevant additive constant. The Cartesian streamfunction is a²ω z (Re((x+iy)⁴) − 1). This test does not assume that the wave is a steady or exact evolving solution.

At each face the analytic velocity is projected onto the oriented great-circle tangent between the two neighboring cell centers. Continuum acceleration and gradients use centered directional differences on great circles in Float64 at ±10⁻⁵ rad. For solid rotation the dual-arc projection gives the arc-mean speed. The discrete advective sum is checked face by face against Breeze's x/y_momentum_flux_divergence. Signs in the code correspond to terms on the left of the momentum equation. Reversing all signs to give the RHS leaves the reported norms unchanged.

## Read the columns

* current reproduces the application default, WENO5 with Centered(2) cross interpolation and VelocityDifference(SelfUpwindedCornerDivergence()).
* old is the actual GESM_MOMENTUM=old branch. It retains VelocityDifference at this pin, with Centered(4) cross interpolation.
* momentum holds Centered(2) fixed and changes to MomentumDifference. Unit density limits what this comparison can establish about compressible flows.
* ke includes the metric contribution. vorticity is compared with analytic advection minus the kinetic energy gradient. divergence is Breeze's upwinded mass divergence contribution. advection contains all three. total adds Coriolis and pressure.
* continuity is face speed times the two-point interpolation of the cell mass divergence. split is divergence minus continuity. velocity_advection and velocity_total remove continuity for comparison with velocity tendencies. Both test flows have zero analytic divergence.
* Native face rows count the two owned components per cell once. component 1 denotes u and 2 denotes v. center_ rows (component 0) average opposite signed component residuals onto cell centers using panel connectivity, then take the vector norm. RMS uses face or cell area as appropriate. Peak is the largest absolute component on faces or vector magnitude at centers. Panel and indices are one-based.
* corner is within four grid intervals of both adjacent panel boundaries. edge is the rest of the four-interval boundary strip. interior excludes both. These fixed-width zones shrink in physical area with refinement. The CSV reports separate extrema, which can occur at different locations and cannot be added.

The application normalization excerpt is adapted under Apache 2.0. Dependency licenses are in inputs/. See RESULTS.md for measured values.
