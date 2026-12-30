using Statistics, Printf, Test
read_data(file) = Dict((m,parse(Int,n),parse(Float64,stretch),p,s) => (parse(Float64,rms),parse(Float64,mx)) for (m,n,stretch,p,s,rms,mx) in (split(line,',') for line in readlines(joinpath(@__DIR__,file))[2:end]))
old = read_data("prototype/profiles.csv")
current = read_data("profiles.csv")
@assert length(current) == length(old) == 216
maps = ("LinearDecay","TwoLevelDecay")
profiles = ("quadratic","exp4","exp8","exp16","sine","tanh")
function ratios(p,baseline)
    [(baseline == "prototype" ? old[(m,n,r,p,"matched")] : current[(m,n,r,p,baseline)])[1] /
         current[(m,n,r,p,"matched")][1] for m in maps for n in (32,64,128) for r in (0.,0.5)]
end
function summary_table(io)
    for reference in ("prototype","outside","inside")
        println(io,"RMS ratio $reference / revised. A value above one favors the revision.")
        for profile in (profiles[2:end]...,"all except quadratic")
            vals=profile=="all except quadratic" ? vcat([ratios(p,reference) for p in profiles[2:end]]...) : ratios(profile,reference)
            @printf(io,"%-21s %2d better, %2d tied, %2d worse  min %.4g median %.4g max %.4g\n",profile,
                count(>(1+1e-9),vals),count(x->abs(x-1)≤1e-9,vals),count(<(1-1e-9),vals),minimum(vals),median(vals),maximum(vals))
        end
    end
    for (name,d) in (("prototype",old),("revised",current))
        @printf(io,"%s peak quadratic residual %.5g\n",name,maximum(v[2] for (k,v) in d if k[4]=="quadratic" && k[5]=="matched"))
    end
    for m in maps, r in (0.,0.5)
        vals = [current[(m,n,r,"exp8","matched")][1] for n in (32,64,128)]
        @printf(io,"%s stretch=%.1f exponential 8 km   %.5g %.5g %.5g    rates %.3f %.3f\n",m,r,vals...,log2(vals[1]/vals[2]),log2(vals[2]/vals[3]))
    end
end
if abspath(PROGRAM_FILE) == @__FILE__
    @testset "Identical controls" begin
        for (k,v) in current
            k[5]=="matched" && continue
            @test old[k]==v
        end
    end
    summary_table(stdout)
end
