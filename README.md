# AdjointPressureFlux in Breeze

These are the supporting simulations and figures for [the quadratic terrain discretization](https://github.com/NumericalEarth/Breeze.jl/commit/d2b21b767ad94496e3ed9f645ca662e646df885f). The files on this branch are independent of the package source tree.

[Profile comparison](comparison.txt) · [Pressure work](work.txt) · [Grid checks](grids.txt) · [MIS ridge](mis/wave.txt) · [Reflected pressure](recheck/analysis.txt) · [Run summaries](tests.txt)

![Nonlinear profile comparisons](recheck/nonlinear.png)

![Explicit and MIS time histories](recheck/time_steps.png)

![Reflected pressure and its difference from a fivefold refined run](recheck/reflection.gif)

## How to select the scheme

```julia
using Breeze
using Breeze.CompressibleEquations: AdjointPressureFlux

dynamics = CompressibleDynamics(; terrain_discretization=AdjointPressureFlux())
```

The [complete MIS example](example.jl) builds the grid and takes one step. The archive retains the original `matched` data key for the new scheme, and for its predecessor within `prototype/`. The original measurements predate the API rename. The numerical operators are unchanged. The 3D profile sweep reproduced the original CSV byte for byte after the rename.

## What the data describe

- `profiles.csv` and `prototype/profiles.csv` compare the new operator and an earlier experimental matched stencil with both Breeze controls. Each profile has twelve resolution, stretching and map combinations. The ratios in `comparison.txt` use baseline RMS divided by revised RMS. We report the quadratic residual separately because numerical roundoff dominates it. `recheck/gradient.csv` holds the separate two-dimensional wavelength sweep.
- `pulse.csv` and `mis/pulse.csv` give signed changes from initial acoustic energy and mass as fractions. The plots express these as percentages. `recheck/sensitivity.csv` adds a flat control, other ridge heights, a two-second step, and different substep counts. `recheck/flat.csv` reports differences between curves in percentage points.
- `recheck/errors.csv` uses pressure perturbations sampled at coincident physical centers. The aggregate metric is the square root of volume-weighted squared differences summed over 10–30 s at 5 s intervals, divided inside the square root by the corresponding sum of squared reference perturbations. The movie uses that metric at each displayed time. `recheck/standard.txt` records the effects of default damping and substep selection.
- `mountain.csv` gives RMS and maximum errors in Cartesian vertical velocity (m/s). `timing.csv` and `mis/timing.csv` are wall-clock samples for one outer step in milliseconds, averaged over 80 steps per trial. Other jobs were running concurrently.
- `work.txt` uses independent random fields and includes the half-volume at the lower wall. `grids.txt` gives the result after 20 MIS perturbation steps and includes a separate rest check. `yinyang.txt` records the existing terrain-construction limitation.
- The Julia scripts generate all plots and simulation data. The intermediate field arrays are generated locally by the commands below and are omitted from this branch.

## Reproduce

Use Julia 1.13.2. The supplied manifest pins Oceananigans 0.120.1 and belongs in the package checkout. The commands below assume a fresh copy of this data branch as the working directory. Cairo is needed for the plots and FFmpeg for the GIF. No plotting dependencies are needed for the simulations.

```sh
git clone https://github.com/NumericalEarth/Breeze.jl.git breeze-src
git -C breeze-src checkout d2b21b767ad94496e3ed9f645ca662e646df885f
cp Manifest.toml breeze-src/
julia --project=breeze-src -e 'using Pkg; Pkg.instantiate()'
julia --project=breeze-src -O1 example.jl
julia --project=breeze-src -O1 grids.jl
julia --project=breeze-src -O1 work.jl
julia --project=breeze-src -O1 shallow.jl
julia --project=breeze-src -O1 profiles.jl
julia --project=breeze-src -O1 recheck/gradient.jl
julia --project=breeze-src -O1 compare.jl pulse mountain timing
TERRAIN_MIS=true julia --project=breeze-src -O1 compare.jl pulse timing
julia --project=breeze-src -O1 mis_wave.jl
julia --project=breeze-src -O1 recheck/sensitivity.jl
julia --project=breeze-src -O1 recheck/reflection.jl explicit undamped standard adaptive
julia --project=breeze-src -O1 recheck/movie_samples.jl
julia --project=breeze-src -O1 recheck/analyze.jl
julia --project=breeze-src -O1 analyze_profiles.jl
julia recheck/plot_profiles.jl
julia recheck/plot_steps.jl
julia recheck/plot_flat.jl
julia recheck/plot_sensitivity.jl
julia recheck/plot_field.jl
julia recheck/plot_movie.jl
```

For the earlier matched control, the archived patch applies to the parent of the implementation commit. A separate worktree keeps the two runs independent. The old operator is expected to produce a nonzero quadratic residual. Both runs use identical profile functions, grids and norms.

```sh
git -C breeze-src worktree add --detach ../earlier-src 047cc43e4d7f751f97d1bebc162987acb032e9ae
git -C earlier-src apply ../prototype/matched_terrain.patch
cp Manifest.toml earlier-src/
CHECK_QUADRATIC=false julia --project=earlier-src -O1 profiles.jl prototype/profiles.csv
julia --project=breeze-src -O1 analyze_profiles.jl
```

The package regressions can be run separately from `breeze-src`.

```sh
CUDA_VISIBLE_DEVICES=-1 julia --project=. -e 'using Pkg; Pkg.test("Breeze"; test_args=`quality_assurance terrain_following_metrics terrain_following_split_explicit terrain_following_latlon`)'
```

![Peak changes at larger steps, across substep counts and over varying heights](recheck/sensitivity.png)

![Flat controls](recheck/flat.png)

![Pressure perturbations at 20 seconds](recheck/field.png)
