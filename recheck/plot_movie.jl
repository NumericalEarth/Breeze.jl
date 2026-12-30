# Use a common, fixed color range so that the pressure differences are comparable.
const W,H = 1052,620
include("cairo.jl")
include("pressure_io.jl")
include("field_helpers.jl")
samples(s,r) = read!(joinpath(@__DIR__, "movie_$(s)_$(r).bin"), Array{Float64}(undef,64,32,121))
ref = samples("outside",5)
runs = [samples(s,1) for s in sets]
function frame(n)
    rect(0,0,W,H,0xffffff)
    label(30,38,"Acoustic reflection over corrugated terrain",25,ink,true)
    label(31,66,"Explicit RK3   ·   Δt = 0.0625 s   ·   64 × 32 cells   ·   Distance and height in km",15,muted)
    label(W-33,40,@sprintf("t = %05.2f s", (n-1)/4),24,ink,true,1.)
    seg(784,62,W-34,62,grid,4)
    seg(784,62,784+(W-818)*(n-1)/120,62,teal,4)
    label(32,103,"Pressure perturbation",17,ink,true)
    scale(768,93,36)
    label(32,350,"Difference from the 5× finer reference",17,ink,true)
    scale(768,340,11)
    for (i,p) in enumerate(runs)
        x = 42+340(i-1)
        label(x,135,legends[i],16,colors[i],true)
        heatmap(x,146,p[:,:,n],36)
        heatmap(x,368,p[:,:,n]-ref[:,:,n],11)
        label(x,567,@sprintf("Relative pressure error     %.2f%%",100relative_rms(p,ref,n:n)),15,colors[i],true)
    end
    label(31,600,"Errors use the volume-weighted norm at the time shown. The reference uses slope outside. Both color scales saturate at their limits.",14,muted)
    ccall((:cairo_surface_flush,lib),Cvoid,(P,),S)
    raw = ccall((:cairo_image_surface_get_data,lib),Ptr{UInt8},(P,),S)
    return unsafe_wrap(Vector{UInt8},raw,4*2W*2H)
end
function encode()
    path = joinpath(@__DIR__,"reflection.gif")
    video = "scale=$W:$H:flags=lanczos,split[a][b];[a]palettegen=max_colors=192:stats_mode=diff[p];[b][p]paletteuse=dither=none:diff_mode=rectangle"
    open(`ffmpeg -y -v error -f rawvideo -pixel_format bgr0 -video_size $(2W)x$(2H) -framerate 12 -i - -filter_complex $video -loop 0 -final_delay 110 $path`, "w") do io
        for n in 1:121
            write(io,frame(n))
        end
    end
end
encode()
