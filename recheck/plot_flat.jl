const W,H = 1030,700
include("cairo.jl")
include("read_sensitivity.jl")
label(31,38,"How much does terrain change the energy curve?",24,ink,true)
label(32,64,"Energy change over corrugated ground minus the change over flat ground, in percentage points",15,muted)
legend(94)
label(W-34,99,"Undamped MIS   ·   Four nominal substeps",13,muted,false,1.)
function renderflat(io,x,y,dt,h)
    label(x,y,"Δt = $dt s   ·   $h m amplitude",16,ink,true)
    w = 407
    tx(t)=x+w*t/120
    curves = [data[(s,h,dt,4)] .- data[(s,0,dt,4)] for s in sets]
    maxdiff = maximum(maximum(abs,v) for v in curves)
    span = first(v for v in (0.7,1.,1.5,2.,2.5,3.,4.,5.) if v>maxdiff)
    ty(e) = y+93-(e/span)*66
    for e in (-span,-span/2,0.,span/2,span)
        seg(x,ty(e),x+w,ty(e),iszero(e) ? 0x93a3b1 : grid,iszero(e) ? 1.1 : .8)
        label(x-8,ty(e)+4,@sprintf("%g",e),12,muted,false,1.)
    end
    for t in 0:30:120
        label(tx(t),y+179,string(t),12,muted,false,.5)
    end
    label(x,y+206,"Peak absolute difference",12,muted,true)
    for (i,s) in enumerate(sets)
        v=curves[i]
        peak=maximum(abs,v)
        label(x+155+83i,y+206,@sprintf("%.4f",peak),13,colors[i],true,1.)
        drawline(tx,ty,v,colors[i],i==3 ? 2.15 : 1.65)
        println(io,join((dt,h,s,peak,sqrt(sum(abs2,v)/length(v)),v[end]),","))
    end
end
open(joinpath(@__DIR__,"flat.csv"),"w") do io
    println(io,"dt,height,stencil,peak_difference_pp,rms_difference_pp,end_difference_pp")
    for (x,dt) in zip((66,565),(.25,1.)),(y,h) in zip((140,388),(250,500))
        renderflat(io,x,y,dt,h)
    end
end
label(W/2,635,"Time (s)",14,ink,true,.5)
label(32,665,"The flat run has the same 500 m mean ground height. The comparison measures terrain sensitivity.",13,muted)
label(32,684,"The wave reflects differently on the two surfaces, which limits how precisely the control isolates spatial errors.",13,muted)
savefig("flat.png")
