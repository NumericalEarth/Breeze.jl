# Run with julia analyze.jl after reflection.jl. No package dependencies.
include("pressure_io.jl")
function analyze()
    cases = (("explicit",0.0625),("undamped",0.25),("standard",0.25),("standard",1.0),
             ("adaptive",0.25),("adaptive",1.0))
    open(joinpath(@__DIR__,"errors.csv"),"w") do io
        println(io,"reference,ratio,mode,dt,stencil,relative_L2_10_to_30s,relative_L2_5s,relative_L2_10s,relative_L2_15s,relative_L2_20s,relative_L2_25s,relative_L2_30s")
        for r in (3,5), name in (:outside,:matched)
            ref = pressure("explicit",name,r,0.25/r)
            @printf("\nReference %s %dx\n",name,r)
            @printf("%9s  %6s    %10s    %10s    %10s   %13s\n","method","dt","outside","inside","matched","reduction (%)")
            for (mode,dt) in cases
                errors = Float64[]
                for st in (:outside,:inside,:matched)
                    p = pressure(mode,st,1,dt)
                    @test maximum(abs,p[:,:,1] - ref[:,:,1]) < 1e-8
                    @test all(isfinite,p)
                    e = relative_rms(p,ref)
                    push!(errors,e)
                    println(io,join((name,r,mode,dt,st,e,[relative_rms(p,ref,i:i) for i in 2:7]...),","))
                end
                @printf("%9s  %6.4f    %10.6f    %10.6f    %10.6f    %+12.4f\n",mode,dt,errors...,100(1-errors[3]/errors[1]))
            end
        end
    end
    for r in (3,5)
        a = pressure("explicit",:outside,r,0.25/r)
        b = pressure("explicit",:matched,r,0.25/r)
        @printf("Relative difference between the two %dx references %.6f\n",r,relative_rms(a,b))
    end
    for name in (:outside,:matched)
        a = pressure("explicit",name,3,0.25/3)
        b = pressure("explicit",name,5,0.25/5)
        @printf("Relative difference between 3x and 5x %s references %.6f\n",name,relative_rms(a,b))
    end
end
@testset "Pressure field samples" analyze()
