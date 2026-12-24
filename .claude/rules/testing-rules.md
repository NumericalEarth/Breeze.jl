---
paths:
  - test/**/*.jl
---

# Testing Rules

## Running Tests

```julia
# All tests
Pkg.test("Breeze")

# Specific test file (ParallelTestRunner autodiscovery)
Pkg.test("Breeze"; test_args=`atmosphere_model_construction`)

# CPU-only (disable GPU)
ENV["CUDA_VISIBLE_DEVICES"] = "-1"
Pkg.test("Breeze")
```

## Writing Tests

- Use `default_arch` for architecture, `Oceananigans.defaults.FloatType` for precision
- Include both unit tests and integration tests
- Test numerical accuracy where analytical solutions exist
- Use minimal grid sizes to reduce CI time
- Most CI time is compilation. Kernels are compiled for a grid's size and topology, so a second
  size or topology in a file compiles every kernel again: reuse one grid across testsets where the
  size is not what is being tested
- `MultirateInfinitesimalStep` takes two to four times longer to compile than
  `AcousticRungeKutta3`, so test it only where the time stepper is what is being tested
- Sweeps over configurations that each compile their own model (coefficient sets, terrain
  formulations, topologies) run one representative, and all members where
  `BREEZE_TEST_EXHAUSTIVE=true`: use `test_sweep` and `exhaustive_tests` from `test/setup.jl`.
  Put the most demanding member first, since it is the one that runs by default

## Keeping the suite from growing

Compilation is 75–99 % of almost every test file's time, so a test costs roughly the number of
distinct model types it builds: grid size and topology, dynamics, formulation, microphysics,
advection, closure, float type, time stepper, and boundary-condition and forcing types.

- Compiled code is shared only within one file. A heavy file exceeds `JULIA_TEST_MAXRSS_MB` and its
  worker is replaced, so the next file compiles everything again
- Before adding a test, look for a file that already builds the model type it needs, and add the
  test there, on a new model of that type. Once a type is compiled, another model of it costs
  little; sharing one model between tests makes each depend on the state the others leave (the
  clock, the fields, whether a step has been taken)
- Within a test, assert several things about one model rather than building one model per
  assertion, and put a boundary condition or forcing on several fields of one model rather than
  one model per field, as long as each assertion can still fail on its own
- Use `test_float_types()` (Float64, both under `BREEZE_TEST_FLOAT32=true`). Use
  `all_float_types()` only for a test that catches a bug Float32 has and Float64 does not (an
  overflow, an increment lost to rounding), and name the bug in a comment. Tolerances in units of
  `eps(FT)` or of their own for Float32, and checks that a result is of type `FT`, only make a test
  generic. Before switching an existing test that runs both, look for such a comment, and for such
  a bug in the commit or issue that added the test
- No smoke tests: a `time_step!` followed by `@test true`, or only by a finiteness check, adds a
  compile and tests nothing that a test with real assertions on the same model would not
- Before deleting or merging a test, find the test that covers its code path and its assertion,
  and leave a comment naming it. A regression test keeps its assertion: move it, do not drop it
- An MPI launch starts fresh processes that compile everything again, and the MPI tests run
  serially, with the other test workers idle: add a distributed case to `test/mpi/all_cases.jl`
  rather than a new driver

## Debugging

- GPU "dynamic invocation error": run on CPU first to isolate GPU-specific issues
- Julia version issues: delete `Manifest.toml`, then `Pkg.instantiate()`
- Ensure doctests pass; run `quality_assurance.jl` for explicit imports and Aqua.jl checks

## Quality

- Ensure all explicit imports are correct (tests check this automatically)
- Always add tests for new functionality
- Every `test/*.jl` file is discovered automatically as a test. Helper files must be removed from
  the test suite in `test/runtests.jl`, as `setup` is
- `reactant/` tests run only with `--check-bounds=auto` on Julia older than 1.14

## Distributed (MPI) Tests

Multi-rank tests use a driver/worker split, following Oceananigans.jl's `test/distributed`:

- `test/distributed/mpi_cases.jl` is a normal ParallelTestRunner test (the *driver*), run serially. It
  launches `mpiexec -n N julia ... test/mpi/all_cases.jl <layouts>` once, for every partition of the
  ranks (*layout*) the machine can run, and checks the exit status and the sentinel line of every case
  on every layout. On CI it runs in two jobs: that of the `distributed` group of
  `test/test_groups.jl`, on ubuntu, and one on a machine with 4 GPUs. A new driver goes in that group.
- `test/mpi/<name>.jl` is a *case*, a module with the configurations it runs, their solutions on a
  serial grid, and the comparison of a layout with them. `test/mpi/common.jl` sets up the
  architecture and the layouts. `test/mpi/all_cases.jl` runs every case on every layout in one
  launch, so that what they share compiles once: the ranks compute the serial solutions at the same
  time, once for all layouts, and a layout on fewer ranks than were launched runs on several teams
  of ranks, each with its own communicator and some of the cases. Use the communicator of the layout,
  never `MPI.COMM_WORLD`, in a case. A new case goes in the list of `all_cases.jl`, and in
  `distributed_cases` of `test/mpi/run_mpi_worker.jl`. `test/mpi/` is excluded from autodiscovery in
  `test/runtests.jl`.
  Cases can be run stand-alone: `mpiexec -n 4 julia --project=test test/mpi/all_cases.jl xy acoustic_wave`.
