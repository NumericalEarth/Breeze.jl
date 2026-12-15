module BreezeReactantExt

using Breeze
using Reactant: Reactant

include("Timesteppers.jl")
include("initialization.jl")

# Enzyme-JAX unrolls loops of up to `WHILE_UNROLL_THRESHOLD` iterations, 4 by default, which would
# unroll the three stages of the RK3 time steppers. Reactant reads this process-wide setting at
# each compilation, so it can be set to another value after loading the extension.
function __init__()
    Reactant.Compiler.WHILE_UNROLL_THRESHOLD[] = 2
    return nothing
end

end # module
