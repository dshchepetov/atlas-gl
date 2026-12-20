// Palette IDs are stored in the fourth component of the scene colour buffer.
vec3 fabric(vec3 color, float id){
    vec3 p=rest/.00225;
    if(id==16. || id==19.){
        vec2 d=abs(fract(st)-.5);
        vec2 aa=clamp(.65*fwidth(st),.001,.055);
        vec2 band=1.-smoothstep(vec2(.054)-aa,vec2(.054)+aa,d);
        float dye=.56*(band.x+band.y)-.42*band.x*band.y;
        color=mix(color,vec3(.445,.234,.174),dye);
    }
    if(id==14. || id==15. || id==16. || id==19. || id==20.){
        float weave=sin(2.85*(p.x+p.z))*sin(3.47*p.y);
        color*=1.+.022*weave*(1.-smoothstep(.42,1.34,fwidth(p.y)));
    }
    if(id==26.){
        float v=p.y/5.6+atan(p.x,p.z)/6.2831853;
        color*=.935+.075*sin(v*6.2831853)-.19*pow(abs(cos((v-.12)*3.14159)),10.);
    }
    return color;
}

vec3 character(vec3 normal){
    float id=paint.a;
    vec3 base=fabric(paint.rgb,id);
    if(id==18.) return base;
    vec3 n=gl_FrontFacing?normal:-normal;
    vec3 key=normalize(.55*eye+.77*vec3(0,1,0)-right*.64);
    float power=dot(n,key);
    float edgeLight=1.-smoothstep(.05,.4,dot(eye,n));
    float glow=edgeLight*smoothstep(.22,.75,dot(n,normalize(vec3(0,1,0)-.86*right-eye*.37)));
    float skin=float(id==10. || id==11. || id==25. || id==17.);
    float shade=.875+.066*smoothstep(-.19,.13,power)+.090*power;
    vec3 color=base*shade+vec3(.034,.009,.002);
    if(id==14. || id==16. || id==20.){
        float fold = smoothstep(-.35,.67,power);
        color*=.871+.17*fold;
        color+=vec3(.025,.018,.009)*smoothstep(.72,.98,power);
        if(id==20.){
            float rib=rest.x*1510.+rest.z*695.;
            color*=1.+.037*cos(rib)*(1.-smoothstep(.72,2.4,fwidth(rib)));
        }
    }
    if(id==25.){
        vec3 q=rest/.00225;
        float u=clamp((181.-q.y)/19.,0.,1.);
        float d=min(abs(q.z),abs(abs(q.z)-(13.6+1.9*u)));
        float line=(1.-smoothstep(.72,1.55,d))*smoothstep(164.,175.,q.y)*(1.-smoothstep(173.,183.,q.y));
        color=mix(color,vec3(.32,.147,.10),line*.85);
    }
    color+=skin*vec3(.018,-.015,-.018)*(1.-smoothstep(-.65,.43,power));
    color+=vec3(.021,.017,.007)*smoothstep(.68,.98,power);
    color=mix(color,vec3(1.,.844,.535),.56*glow);
    return color*(.83+.17*smoothstep(.0,.105,P.y));
}
