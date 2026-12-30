const W,H = 1040,782
include("cairo.jl")
label(32,39,"Acoustic energy at larger time steps",26,ink,true)
label(33,65,"Change from initial energy (%)   ·   250 m terrain amplitude   ·   4 km wavelength   ·   64 × 32 cells",15,muted)
legend(95)
label(W-31,100,"Each row shares a vertical scale",13,muted,false,1.)
function row(y, mis)
    steps=mis ? (0.25,0.5,1.0) : (0.0625,0.125,0.25)
    d=pulses(mis)
    label(33,y,mis ? "MIS" : "Explicit RK3",19,ink,true)
    label(mis ? 84 : 158,y,mis ? "Four nominal substeps, centered acoustic step, divergence damping off" : "Same pulse, grid and spatial operators",14,muted)
    for (j,dt) in enumerate(steps)
        x=66+328(j-1)
        w=278
        label(x,y+30,"Δt = $dt s",16,ink,true)
        tx(t)=x+w*t/120
        hi,lo=mis ? (1.,-4.5) : (0.75,-1.35)
        ty(e)=y+46+162*(hi-e)/(hi-lo)
        for e in (mis ? (-4.:1.:1.) : (-1.:0.5:0.5))
            seg(x,ty(e),x+w,ty(e),iszero(e) ? 0x96a5b1 : grid,iszero(e) ? 1.1 : 0.8)
            label(x-9,ty(e)+4,mis ? string(Int(e)) : @sprintf("%.1f",e),12,muted,false,1.)
        end
        for t in (0,30,60,90,120)
            label(tx(t),y+223,string(t),12,muted,false,0.5)
        end
        for (s,col) in zip(sets,colors)
            v=d[(s,dt)]
            @assert lo<minimum(v)<=maximum(v)<hi
            drawline(tx,ty,v,col,s=="matched" ? 2.25 : 1.7)
        end
        label(x,y+251,"Peak |ΔE|",12,muted,true)
        for (i,s) in enumerate(sets)
            v=maximum(abs,d[(s,dt)])
            label(x+59+73i,y+251,@sprintf("%.3f%%",v),13,colors[i],true,1.)
        end
    end
end
row(139,true)
seg(32,414,W-32,414,grid)
row(448,false)
label(W/2,736,"Time (s)",14,muted,true,0.5)
label(W/2,764,"Peak values use samples taken once per second over the full 120 s.",13,muted,false,0.5)
savefig("time_steps.png")
