// Two short curved grooves divide the round end into three soft toes.
// All detail is fixed to the rest mesh and follows the animated digits.
float coat_material(){
    float leg=(1.-smoothstep(.102,.156,rest.y))*smoothstep(.018,.049,abs(rest.z));
    return paint.a==1.?1.+.375*leg:paint.a;
}
float creases(vec3 q){
    float x=abs(q.x), y=q.y;
    bool front=q.z>0.;
    float z=q.z-(front?141.:-123.);
    float u=x-(front?66.:127.);
    float t=clamp((y-.4)/(u<0.?21.:22.5),0.,1.);
    float bend=2.1*sin(3.14159*t)-1.2*t;
    float seam=abs(u)-9.8-bend;
    float toes=stroke(seam,1.52*(1.-.56*t*t))*smoothstep(24.,36.,z)*
               (1.-smoothstep(.83,1.,t))*smoothstep(-2.,3.,y);
    float v=clamp((y-56.)/81.,0.,1.);
    float outer=stroke(abs(u-1.-2.*v)-(26.+3.*v+7.*v*v),1.44*sin(3.14159*v))*
                smoothstep(-1.-16.*v,10.-16.*v,z);
    float hock=stroke(z-(16.-52.*v+77.*v*v),1.13*sin(3.14159*v))*smoothstep(13.,23.,u);
    float taper=smoothstep(.02,.18,v)*(1.-smoothstep(.82,.99,v));
    return max(toes,taper*(front?.65*outer:.47*hock));
}

// Tapered marks where a few locks split, in the same coordinates as the
// silhouette. Short and asymmetric so they read as fur even in a held pose.
float wisp(vec2 p,float drop,float lean){
    float t=clamp(p.y/drop,0.,1.);
    return stroke(p.x-(lean*t+1.6*t*(1.-t)),.96*sin(3.14159*t))*
           smoothstep(0.,.16,t)*(1.-smoothstep(.86,1.,t));
}
// A soft undercoat beneath the individually groomed hairs. Evaluate all
// variations in the unmoving rest frame. The palette stays cool in shade.
float fleck(vec3 v){
    vec3 q=fract(v*vec3(.1031,.11369,.13787));
    q+=dot(q,q.yzx+19.19);
    return fract((q.x+q.y)*q.z);
}
float downy(vec3 p){
    vec3 i=floor(p),f=fract(p);
    f=f*f*(3.-2.*f);
    vec3 k=vec3(1.,0.,0.);
    return mix(mix(mix(fleck(i),fleck(i+k),f.x),
                   mix(fleck(i+k.yxz),fleck(i+k+k.yxz),f.x),f.y),
               mix(mix(fleck(i+k.yzx),fleck(i+k+k.yzx),f.x),
                   mix(fleck(i+k.yzx+k.yxz),fleck(i+1.),f.x),f.y),f.z)-.5;
}
vec3 undercoat(vec3 c,vec3 n){
    vec3 p=rest;
    bool face=paint.a>2.5;
    float leg=1.-smoothstep(.078,.152,p.y);
    float cheek=smoothstep(.058,.118,abs(p.x))*(1.-smoothstep(.211,.279,p.y));
    float bib=smoothstep(.068,.176,p.z)*(1.-smoothstep(.045,.126,abs(p.x)));
    vec3 grain=p*vec3(1.,1.,1.4);
    if(face) grain=vec3(p.x*.65,p.y+.28*abs(p.x),p.z-.2*abs(p.x));
    else {
        grain=mix(vec3(p.x,p.y-.36*p.z,p.z*.54),vec3(p.x,p.y*.46,p.z),leg);
        grain=mix(grain,vec3(p.xy,p.z*.36),smoothstep(.213,.286,-p.z));
    }
    float mist=.022*downy(grain*66.)+.028*downy(grain*142.)+.043*downy(grain*284.);
    float lift=face?cheek:.93*bib;
    float fade=smoothstep(.18,.34,c.g)*smoothstep(.024,.081,p.y);
    vec3 light=vec3(.054,.048,.045)*lift;
    vec3 glaze=vec3(-.008,.004,.018)*smoothstep(.0,.63,dot(n,eye));
    return c+fade*(light+glaze+vec3(mist));
}

vec3 coat_light(vec3 c,vec3 n){
    if(paint.a>4.5) return c;
    float value=dot(n,normalize(vec3(.12,.86,.27)-right*.66));
    float fluff=smoothstep(.15,.55,value)*(1.-smoothstep(.0,.54,dot(eye,n)));
    float lower=1.-smoothstep(.055,.122,rest.y);
    float tummy=(1.-smoothstep(.052,.13,abs(rest.x)))*smoothstep(.081,.158,rest.z)*
                smoothstep(.080,.183,rest.y);
    float gradient=.5+.5*dot(n,eye);
    c+=vec3(.063,.047,.045)*tummy+vec3(.092,.066,.037)*fluff;
    c+=vec3(.044,.045,.072)*(1.-gradient);
    if(paint.a<1.5){
        float tail=smoothstep(.302,.45,-rest.z);
        c*=1.-.139*tail*smoothstep(.49,.615,-rest.z);
        c*=1.-.028*tail*sin(84.*rest.z+15.*rest.y);
        // A broad, soft fill unifies the heel with the leg. Reserve dark
        // values for the underside and the two tapered toe lines.
        float strokeInk=creases(rest*1000.);
        float shade=smoothstep(-.48,.61,n.y);
        vec3 fur=vec3(.490,.423,.498)+vec3(.064,.061,.059)*(shade-.45);
        fur*=.82+.18*smoothstep(.0,.017,rest.y);
        fur+=vec3(.11,.087,.042)*fluff;
        c=mix(c,fur,lower*.73);
        vec3 p=rest*1000.;
        bool front=p.z>0.;
        // Keep the warm rim on the outside of the coat. It would otherwise
        // catch the concave fold inside a bent hind leg and flicker in motion.
        float fold=(1.-smoothstep(190.,241.,p.y))*(1.-smoothstep(-15.,34.,p.z))*
                   (1.-smoothstep(169.,205.,-p.z));
        c=mix(c,min(c,vec3(.536,.474,.546)),fold);
        float u=abs(p.x)-(front?66.:127.);
        float z=p.z-(front?141.:-123.);
        float level=p.y+sign(p.x)*4.;
        vec2 st=vec2(u,level);
        float a=wisp(st-vec2(16.,66.),13.,-5.);
        float b=wisp(st-vec2(16.,66.),8.,1.7);
        float brush=max(a,b)*smoothstep(-2.,11.,z);
        float lit=wisp(st-vec2(19.,69.),14.,-4.8)*smoothstep(-3.,12.,z);
        c=mix(c,vec3(.895,.774,.703),lit*.30);
        c=mix(c,vec3(.205,.118,.165),brush*.74);
        c=mix(c,vec3(.170,.080,.104),lower*strokeInk*.95);
    }
    return undercoat(c,n);
}
