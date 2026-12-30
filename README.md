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

## What does the ground constraint cost?

These follow-up measurements use the same dry, periodic x–z ridge, centered advection and four nominal MIS substeps as the timing experiment above. Forward weighting is 0.5 and divergence damping is off. Julia runs on CPU with Float64 and `-O1`. The time step is 0.2 s on the 64 × 32 grid and 0.1 s on the 128 × 64 grid.

The [ground projection timing](projection_timing.csv) measures elapsed time inside the 38 ground projections per outer step. It uses nine rotating blocks of 18 steps per method after six warm-up steps. This first measurement ran concurrently with other tests. Its `bypass` case omits the entire ground projection solely to measure cost. That case violates the pressure-work identity and is unsuitable for simulations.

The [second timing study](cost_study.csv) measures four ways to apply the same adjoint pair and the default control. It starts the timed blocks after the package tests exit. Each configuration receives six warm-up steps followed by ten 12-step blocks with rotating execution order. Each measurement is the block time divided by the number of outer steps, including any ground projections. Construction, setting the initial conditions, computing the coefficient cache, factorization and compilation are outside the timed blocks.

| Method | Interior relative mass flux | Ground equation |
|---|---|---|
| `default` | Breeze slope-outside control | Breeze default condition |
| `original` | Evaluate the coefficients from the grid | PR surface iteration |
| `direct` | Evaluate the coefficients from the grid | Reuse a cyclic tridiagonal factorization |
| `cached` | Reuse the four interior coefficients | PR surface iteration |
| `both` | Reuse the four interior coefficients | Reuse the factorization |

On this stationary x–z grid an interior vertical face gathers four horizontal momenta from the two neighboring horizontal faces on two levels. The cache evaluates each coefficient once by applying the original operator to a unit row. It uses four Float64 values per cell and leaves the one-sided end stencils unchanged. The direct variant evaluates the same bottom equation, using the fact that each bottom column couples only to its immediate neighbors. It factors the leading tridiagonal block once and solves the last row with a scalar Schur complement. On a 3D grid the ground equation couples neighbors along both horizontal axes.

[Field checks](cost_study.txt) compare the infinity norm of each difference with the infinity norm of the PR field after 126 steps. The four values describe horizontal momentum, vertical momentum, pressure and dry density in that order. [Independent random-field tests](cost_work.txt) evaluate pressure-work cancellation including the ground half-cell. The iteration counts printed there describe the iterative solver configuration. The direct variants bypass those iterations by solving the same system.

These two optimizations are diagnostic prototypes in the experiment scripts only. Each script specializes Breeze methods inside its Julia process and assumes one active, serial, periodic x–z grid. Run each command in a fresh process. The results do not establish performance on GPUs, 3D grids or distributed domains.

```sh
julia --project=breeze-src -O1 projection_timing.jl
julia --project=breeze-src -O1 cost_study.jl
julia --project=breeze-src -O1 cost_work.jl
julia paired_cost.jl
julia --project=breeze-src -O1 compact_weights.jl
```

### Timing results

The CPU runtimes shifted together during trial five on the larger grid. To keep each comparison close in time, [the summary](paired_cost.txt) takes the median of ten **within-trial ratios**. The standalone simulation log in `cost_study.txt` prints ratios of separate time medians. Those are unreliable across the speed shift, especially for the larger grid. Use the paired summary for timing comparisons.

| Grid | PR vs default | Direct vs default | Cache vs default | Both vs default | Cache vs PR | Ground share of PR step |
|---|---:|---:|---:|---:|---:|---:|
| 64 × 32 | +39.79% | +39.75% | +10.66% | +9.88% | −21.01% | 2.60% |
| 128 × 64 | +26.83% | +26.45% | −1.15% | −3.70% | −21.88% | 1.07% |

On 128 × 64 the cached version was within 1.2% of the default in both the first four and final five trials by paired medians. Treat that as approximate parity on this case. The more robust result is that reusing the weights saved time in all 20 paired comparisons with the original adjoint implementation.

### A smaller cache for the linear decay map

On the benchmark grid $z_i(r)=h_i+J_i r$ with $J_i=1-h_i/H$, so the vertical stretch in a column is constant. For uniform reference levels the derivative weights are both one half in the interior. Each of the four coefficients for a given interface factors into a horizontal term for either incident edge and a vertical term for either neighboring level.

$$
C_{i,e,k}=\underbrace{\frac{h_R-h_L}{2\Delta x}\frac{J_L+J_R}{2J_i}}_{\text{horizontal}}\,
\underbrace{\frac{1-r_k/H}{2}}_{\text{vertical}}.
$$

The two horizontal vectors and one vertical vector store $2N_x+N_z$ numbers in place of $4N_xN_z$. [Coefficient checks](compact_weights.txt) compare this expression with the full coefficients obtained from the operator. The largest absolute discrepancy was 1.84 × 10⁻¹⁵. This check covers interior rows with a uniform reference mesh and linear decay. The measured cache timings use the full table. No speed is inferred for this more compact representation or for two-level decay.

![Peak changes at larger steps, across substep counts and over varying heights](recheck/sensitivity.png)

![Flat controls](recheck/flat.png)

![Pressure perturbations at 20 seconds](recheck/field.png)
