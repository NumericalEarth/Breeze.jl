include(joinpath(@__DIR__, "setup.jl"))

# Loading `Breeze` into `Main` is necessary to work around
# <https://github.com/JuliaTesting/ParallelTestRunner.jl/issues/68>.
# The extensions are loaded too, so that their docstrings are checked as in the docs build.
@eval Main begin
    using Breeze
    using RRTMGP, CloudMicrophysics
    using NumericalRadiation: NumericalRadiation
    using NCDatasets
end

using Documenter: DocMeta, doctest
using Logging: global_logger, ConsoleLogger

# Force extended logging messages
global_logger(ConsoleLogger(; show_limited=false))

DocMeta.setdocmeta!(Main.Breeze, :DocTestSetup, :(using Breeze); recursive = true)

extensions = (:BreezeRRTMGPExt, :BreezeCloudMicrophysicsExt, :BreezeNumericalRadiationExt)
modules = [Main.Breeze; [Base.get_extension(Main.Breeze, name) for name in extensions]]

# docs/make.jl builds with `doctest = false`: the doctests of the docstrings and of the
# manual pages in docs/src run here instead.
manual = joinpath(@__DIR__, "..", "docs", "src")

doctest(manual, modules; testset = "Doctests")
