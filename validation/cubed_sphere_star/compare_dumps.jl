using Serialization, Printf
a, b = deserialize(ARGS[1]), deserialize(ARGS[2])
for name in sort!(collect(keys(a))), key in keys(a[name])
    x, y = a[name][key], b[name][key]
    x isa AbstractVector || (x = [x]; y = [y])
    d = maximum(maximum(abs, p .- q) for (p, q) in zip(x, y)); s = maximum(maximum(abs, p) for p in x)
    @printf("COMPARE %s %s max difference %.3e relative %.3e bitwise %s\n", name, key, d, d / max(s, eps()), all(x .== y))
end
