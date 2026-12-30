const W, H = 1040, 650
include("cairo.jl")
include("../analyze_profiles.jl")
label(32, 42, "Spurious horizontal pressure gradient over diagonal terrain", 25, ink, true)
label(32, 74, "Each dot compares one grid and terrain map. Values above 1 favor the quadratic matched scheme.", 17, muted)
labels = ("Exponential, 4 km", "Exponential, 8 km", "Exponential, 16 km", "Sine", "Tanh")
for (i, name) in enumerate(labels)
    label(32, 171 + 78(i-1) + 5, name, 16, ink, true)
end
for (which, left, right, minimum_ratio, maximum_ratio, ticks, title) in
    (("prototype", 218, 524, 0.80, 7.0, (1, 1.5, 2, 3, 4, 6), "Earlier matched / quadratic matched"),
     ("outside", 634, 938, 0.20, 2.8, (0.25, 0.5, 1, 1.5, 2), "Breeze default / quadratic matched"))
    label(left, 116, title, 17, ink, true)
    label(right+46, 116, "Median", 13, muted, true, .5)
    pos(x) = left + (right-left)*log(x/minimum_ratio)/log(maximum_ratio/minimum_ratio)
    for t in ticks
        seg(pos(t),132,pos(t),522,t==1 ? muted : grid,t==1 ? 1.8 : 1)
        label(pos(t),548,string(t),14,muted,t==1,.5)
    end
    for (i,p) in enumerate(profiles[2:end])
        y = 171+78(i-1)
        vals = ratios(p,which)
        seg(left,y+39,right,y+39,grid)
        lanes = [Float64[] for j in 1:13]
        for v in sort(vals)
            j = findfirst(q->all(abs.(q .- pos(v)) .> 5.65),lanes)
            @assert !isnothing(j)
            push!(lanes[j],pos(v))
            dot(pos(v),y+(-1)^j * (j÷2) * 5.82,2.8,v>1+1e-9 ? teal : v<1-1e-9 ? red : muted)
        end
        label(right+46,y+5,@sprintf("%.2f",median(vals)),16,ink,true,.5)
    end
end
label(32,589,"RMS error ratio (log scale)",16,ink,true)
for (x,t,col) in ((323,"Lower error with quadratic matched",teal),(670,"Higher error",red),(844,"Tie",muted))
    dot(x,584,4.5,col)
    label(x+12,589,t,15,col,true)
end
label(32,625,"Each profile uses 3 resolutions × 2 vertical spacings × 2 decay maps. The quadratic exactness test is reported separately.",15,muted)
savefig("nonlinear.png")
