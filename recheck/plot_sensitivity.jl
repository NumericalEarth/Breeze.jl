const W,H=1040,740
include("cairo.jl")
include("read_sensitivity.jl")
label(32,38,"Does the terrain or the time step set the error?",25,ink,true)
label(33,65,"Undamped MIS   ·   Centered acoustic step   ·   4 km terrain wavelength   ·   120 s dry pulse",15,muted)
legend(95)
function panel(x,y,head,sub,values,names,ticks,ylims; series=false)
    label(x,y,head,17,ink,true)
    label(x,y+22,sub,13,muted)
    w=410
    tx(t)=x+w*t/120
    ty(e)=y+39+154*(ylims[2]-e)/(ylims[2]-ylims[1])
    for e in ticks
        seg(x,ty(e),x+w,ty(e),iszero(e) ? 0x96a5b1 : grid,0.9)
        label(x-9,ty(e)+4,@sprintf("%g",e),12,muted,false,1.)
    end
    pts = [120 * (t-first(names))/(last(names)-first(names)) for t in names]
    for (pos,t) in zip(pts,names)
        label(tx(pos),y+215,string(t),13,muted,false,0.5)
    end
    for (i,v) in enumerate(values)
        @assert ylims[1] <= minimum(v) <= maximum(v) <= ylims[2]
        if series
            drawline(tx,ty,v,colors[i],i==3 ? 2.25 : 1.6)
        else
            color(colors[i]); width(i==3 ? 2.25 : 1.6)
            move(tx(first(pts)),ty(first(v)))
            for j in 2:length(pts)
                line(tx(pts[j]),ty(v[j]))
            end
            stroke()
            for (t,e) in zip(pts,v)
                dot(tx(t),ty(e),4,colors[i])
            end
        end
    end
end
timehistory(h,dt,n) = [data[(s,h,dt,n)] for s in sets]
peaks(h,dt,n) = maximum.(abs,timehistory(h,dt,n))
columns(cases) = [[v[i] for v in cases] for i=1:3]
function axis(vals)
    mx=maximum(maximum,vals)
    step = first(a for a in (0.1,0.2,0.25,0.4,0.5,1.,1.5,2.,2.5,3.,4.,5.,10.) if mx<=5a)
    return 0:step:ceil(mx/step)*step,(-.15step,1.10*ceil(mx/step)*step)
end
p=timehistory(250,2.,4)
panel(69,145,"Δt = 2 s, 250 m amplitude","Energy change (%) over time (s), four nominal substeps",p,0:30:120,-20:5:0,(-22,1); series=true)
nvals=columns([peaks(250,1.,n) for n in (4,8,16)])
panel(573,145,"Δt = 1 s, 250 m amplitude","Peak |ΔE| (%) by nominal number of substeps",nvals,(4,8,16),axis(nvals)...)
for (x,dt) in zip((69,573),(.25,1.))
    amps=(0,125,250,500)
    vals=columns([peaks(h,dt,4) for h in amps])
    panel(x,421,"Δt = $dt s, four nominal substeps","Peak |ΔE| (%) by terrain amplitude (m)",vals,amps,axis(vals)...)
end
seg(33,389,W-32,389,grid)
label(33,682,"All three methods use the same mean ground height (500 m) and grid (64 × 32).",14,ink)
label(33,706,"Lines connect the tested cases. The lower panels use different vertical scales. Peak values are relative to initial energy.",13,muted)
savefig("sensitivity.png")
