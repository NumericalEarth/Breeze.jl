function rect(x,y,w,h,c)
    color(c)
    ccall((:cairo_rectangle,lib),Cvoid,(P,D,D,D,D),C,x,y,w,h);fillpath()
end
function tint(v)
    t=clamp(abs(v),0,1)^0.77
    a=(246,248,250)
    b=v>=0 ? (178,46,19) : (22,63,137)
    c=round.(Int,(1-t).*a.+t.*b)
    return (c[1]<<16)+(c[2]<<8)+c[3]
end
function scale(x,y,lim)
    for j in 0:159
        rect(x+j,y,1.1,10,tint((j-80)/80))
    end
    label(x-8,y+10,"−$lim",12,muted,false,1.)
    label(x+168,y+10,"+$lim mPa",12,muted)
    label(x+80,y-3,"0",11,muted,false,.5)
end
function heatmap(x,y,arr,lim)
    # Piecewise constant cells on the terrain-following grid. Only stored
    # coincident centers are plotted, including for the sampled fine run.
    w=304
    h=w/2
    rect(x,y,w,h,0x586772)
    for i=1:64
        h₀=.5+.25cospi(2*(-16+(i-.5)*.5)/4)
        cell=h*(16-h₀)/(16*32)
        for k=1:32
            left = round(2(x+w/64*(i-1)))/2
            right = round(2(x+w/64*i))/2
            top = round(2(y+cell*(32-k)))/2
            bottom = round(2(y+cell*(33-k)))/2
            rect(left,top,right-left,bottom-top,tint(1000arr[i,k]/lim))
        end
    end
    for j in (0,8,16)
        label(x-6,y+h*(1-j/16)+3,string(j),11,muted,false,1.)
    end
    for j in (-16,-8,0,8,16)
        label(x+w*(j+16)/32,y+h+17,string(j),11,muted,false,.5)
    end
end
