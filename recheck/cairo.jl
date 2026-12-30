# Julia rendering via the Cairo library
using Libdl
const lib = Libdl.find_library(["libcairo", "libcairo.so.2", "/opt/homebrew/lib/libcairo.dylib", "libcairo-2.dll"])
isempty(lib) && error("Install the Cairo graphics library to render the plot.")
const P=Ptr{Cvoid}
const D=Cdouble
const S=ccall((:cairo_image_surface_create,lib),P,(Cint,Cint,Cint),0,2W,2H)
const C=ccall((:cairo_create,lib),P,(P,),S)
ccall((:cairo_scale,lib),Cvoid,(P,D,D),C,2,2)
color(h)=ccall((:cairo_set_source_rgb,lib),Cvoid,(P,D,D,D),C,(h>>16)/255,((h>>8)&255)/255,(h&255)/255)
move(x,y)=ccall((:cairo_move_to,lib),Cvoid,(P,D,D),C,x,y)
line(x,y)=ccall((:cairo_line_to,lib),Cvoid,(P,D,D),C,x,y)
width(w)=ccall((:cairo_set_line_width,lib),Cvoid,(P,D),C,w)
stroke()=ccall((:cairo_stroke,lib),Cvoid,(P,),C)
fillpath()=ccall((:cairo_fill,lib),Cvoid,(P,),C)
function label(x,y,s,sz=15,col=0x172c41,bold=false,align=0.)
    color(col)
    ccall((:cairo_select_font_face,lib),Cvoid,(P,Cstring,Cint,Cint),C,"Helvetica Neue",0,bold)
    ccall((:cairo_set_font_size,lib),Cvoid,(P,D),C,sz)
    ext=zeros(6)
    ccall((:cairo_text_extents,lib),Cvoid,(P,Cstring,Ptr{D}),C,s,ext)
    move(x-ext[5]*align,y)
    ccall((:cairo_show_text,lib),Cvoid,(P,Cstring),C,s)
    ccall((:cairo_new_path,lib),Cvoid,(P,),C)
end
function seg(x,y,X,Y,col,w=1.)
    color(col);width(w);move(x,y);line(X,Y);stroke()
end
dot(x,y,r,col)=(color(col);ccall((:cairo_arc,lib),Cvoid,(P,D,D,D,D,D),C,x,y,r,0,2π);fillpath())
color(0xffffff);ccall((:cairo_paint,lib),Cvoid,(P,),C)
ink,muted,grid,teal,red,blue,plum=0x172c41,0x53687a,0xdee5eb,0x007b77,0xc75019,0x284b88,0x904989
using Printf
sets=("outside","inside","matched")
colors=(blue,red,teal)
legends=("Slope outside (default)", "Slope inside", "AdjointPressureFlux")
function legend(y)
    for (x,i) in zip((34,263,427),1:3)
        seg(x,y,x+24,y,colors[i],3)
        label(x+32,y+5,legends[i],14,colors[i],true)
    end
end
function drawline(x,y,data,col,lw=1.7)
    color(col); width(lw)
    move(x(0), y(first(data)))
    for i in 2:length(data)
        line(x(120(i-1)/(length(data)-1)), y(data[i]))
    end
    stroke()
    dot(x(120),y(last(data)),2.3,col)
end
function savefig(filename)
    @assert ccall((:cairo_surface_write_to_png,lib),Cint,(P,Cstring),S,joinpath(@__DIR__,filename)) == 0
end
function pulses(mis)
    file = mis ? "../mis/pulse.csv" : "../pulse.csv"
    rows = [split(l, ',') for l in readlines(joinpath(@__DIR__, file))[2:end]]
    d = Dict{Tuple{String,Float64},Vector{Float64}}()
    for r in rows
        parse(Float64,r[2])==4000 && parse(Float64,r[3])==1e-6 || continue
        push!(get!(d,(r[1],parse(Float64,r[4])),Float64[]), 100parse(Float64,r[6]))
    end
    @assert all(length(v)==121 for v in values(d))
    d
end
