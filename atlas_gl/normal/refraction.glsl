#ifdef VERTEX
uniform vec3 camera;
out vec2 pixel;
void main(){
    vec2 uv=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
    gl_Position=vec4(uv*2.-1.,0.,1.);
    pixel=camera.xy+(uv-.5)*vec2(1080.,1920.)/camera.z;
}
#else
in vec2 pixel;
out vec4 frag;
uniform float seconds;

float hash(vec2 p){
    vec3 q=fract(vec3(p.xyx)*vec3(.1031,.1030,.0973));
    q+=dot(q,q.yzx+33.33);
    return fract((q.x+q.y)*q.z);
}
float sq(float x){return x*x;}
float glow(float x,float w){return exp(-sq(x/w));}
float cover(float d,float w){return 1.-smoothstep(-w,w,d);}
float box(vec2 p,vec2 span,float r){
    vec2 d=abs(p)-span+r;
    return min(max(d.x,d.y),0.)+length(max(d,0.))-r;
}

// Side view through a flat interface. Direction and power fractions come from science.py.
uniform vec2 origin,incoming,outgoing;
uniform float arm,powerR;

float noise(vec2 p){
    vec2 v=floor(p),f=fract(p);
    f=f*f*(3.-2.*f);
    return mix(mix(hash(v),hash(v+vec2(1,0)),f.x),
               mix(hash(v+vec2(0,1)),hash(v+1.),f.x),f.y);
}
vec3 glass(vec2 p){
    float light=glow(p.x+476.,560.)*glow(p.y+720.,620.);
    float sill=glow(p.y+84.,58.);
    float pane=cover(box(p+vec2(482,716),vec2(329,398),76.),66.);
    pane*=1.-.88*glow(p.x+352.,49.);
    pane*=1.-.75*glow(p.y+625.,46.);
    vec3 c=mix(vec3(.048,.09,.16),vec3(.08,.26,.33),glow(p.y+340.,524.));
    c+=vec3(.64,.36,.19)*light*(.5+.54*pane);
    c+=vec3(.47,.35,.19)*pane*light*light;
    c+=vec3(.21,.56,.58)*glow(p.x-509.,145.)*glow(p.y+288.,424.)*.52;
    c+=vec3(.70,.40,.25)*sill*(.12+.55*light);
    // Out-of-focus flasks on a second bench.
    for(int i=0;i<5;i++){
        float id=float(i);
        float radius=74.+hash(vec2(id,3))*70.;
        vec2 q=p-vec2(id*270.-525.,-78.-radius*.65);
        float d=min(box(q,vec2(radius*.76,radius*.92),radius*.39),
                    box(q+vec2(0,radius),vec2(radius*.39,radius*.60),14.));
        c=mix(c,c*vec3(.28,.50,.65)+vec3(.005,.03,.044),cover(d,35.)*.84);
        c+=vec3(.85,.76,.62)*glow(d,24.)*(.06+.20*glow(q.x+radius*.69,35.));
    }
    for(int i=0;i<3;i++){
        vec2 q=(p+vec2(76.,19.)*i)/vec2(142.,174.);
        vec2 id=floor(q);
        float rand=hash(id);
        float d=length(fract(q)-.5);
        float r=.08+.2*hash(id+8.);
        c+=vec3(1.,.63,.32)*smoothstep(.72,1.,rand)*(.25*glow(d,r)+.064*glow(d-r,.05));
    }
    return c;
}
vec3 water(vec2 p){
    float f=exp(-max(0.,p.y)/470.);
    float x=p.x+.32*p.y;
    float l=.58*noise(vec2(x*.009+seconds*.12,seconds*.1))+
            .26*noise(vec2(x*.041-seconds*.27,p.y*.0003))+.16*noise(vec2(x*.12,seconds*.52));
    vec3 c=vec3(.013,.079,.153)+vec3(.015,.39,.39)*f*(.37+l*.66);
    c+=vec3(.22,.62,.56)*(.22+.85*l)*f*glow(x+260.,320.);
    c+=vec3(.27,.65,.7)*f*pow(l,4.)*.88;
    // Small air bubbles at several depths behind the plane of the ray.
    for(int i=0;i<3;i++){
        float j=float(i);
        vec2 q=(p+vec2(135.+j*65.+8.*sin(seconds*1.6+p.y*.013),seconds*(36.+j*23.)))/(118.+40.*j);
        vec2 cell=floor(q);
        float k=hash(cell+42.);
        vec2 a=(fract(q)-.27-.46*vec2(hash(cell),hash(cell+5.)))*(118.+40.*j);
        float r=mix(1.4,8.+j*4.,pow(k,4.));
        float d=length(a);
        float b=glow(d-r,.74+j*.71)*(.2+.57*glow(a.y+.65*r,r*.45));
        b+=glow(length(a+r*vec2(.34,.51)),r*.265+1.)*.95;
        c+=vec3(.61,.96,1.)*b*(.28+.47*k)*(1.-.2*j)*smoothstep(8.,40.,p.y);
    }
    return c;
}

// The lamp is a group of coaxial cylinders. Cross-section shading is evaluated in lamp space.
vec3 barrel(vec3 c,vec2 q,vec2 center,vec2 span,float edge,vec3 albedo,float ribs){
    vec2 p=q-center;
    float d=box(p,span,edge);
    float v=clamp(p.y/span.y,-1.,1.);
    float n=sqrt(max(0.,1.-v*v));
    float spec=glow(v+.48,.095)+.24*glow(v+.52,.35)+.55*glow(v-.88,.07);
    float bands=.72+.27*cos(p.x*1.05);
    float lip=clamp((abs(p.x)-span.x+3.)*.25,0.,1.);
    vec3 metal=albedo*(.28+.67*n-.32*v+.34*glow(v+.92,.07)-.31*glow(v-.47,.17));
    metal+=spec*(.24*albedo+vec3(.21,.26,.25));
    metal=mix(metal,metal*bands,ribs);
    metal+=lip*(p.x>0.?vec3(.22,.24,.21):vec3(-.14));
    c=mix(c,vec3(.005,.047,.07),cover(d-3.,.85));
    return mix(c,metal,cover(d,.75));
}
vec3 lamp(vec3 c,vec2 p){
    vec2 q=vec2(dot(p,incoming)+arm,dot(p,vec2(-incoming.y,incoming.x)));
    vec3 brass=vec3(.91,.53,.18),steel=vec3(.13,.25,.30);
    c*=1.-.34*glow(box(q+vec2(86,-13),vec2(116,47),14.),27.);
    c=barrel(c,q,vec2(-2400,0),vec2(2239,13),5.,steel*.62,0.);
    c=barrel(c,q,vec2(-195,0),vec2(34,24),6.,steel,1.);
    c=barrel(c,q,vec2(-167,0),vec2(10,34),4.,brass,0.);
    c=barrel(c,q,vec2(-108,0),vec2(53,45),12.,steel,0.);
    c=barrel(c,q,vec2(-101,0),vec2(36,47),6.,steel*1.42,.88);
    c=barrel(c,q,vec2(-144,0),vec2(6,47),3.,brass,0.);
    c=barrel(c,q,vec2(-58,0),vec2(11,51),5.,brass,0.);
    c=barrel(c,q,vec2(-29,0),vec2(17,41),4.,steel*1.36,0.);
    c=barrel(c,q,vec2(-10,0),vec2(6,36),3.,brass,0.);
    float d=length(q/vec2(7.,27.));
    c=mix(c,vec3(1.,.68,.22),cover(d-1.,.06));
    return c;
}
vec3 shaft(vec2 p,vec2 dir,float power){
    float d=abs(dot(p,vec2(-dir.y,dir.x)));
    float u=dot(p,dir);
    float w=4.4+.0016*max(u,0.);
    // Compress the dynamic range for screen readability. Never show a zero-power ray.
    float intensity=pow(max(0.,power),.48);
    vec3 c=vec3(1.,.85,.54)*cover(d-w,1.1)*1.6;
    c+=vec3(1.,.48,.065)*(glow(d,13.)*.94+glow(d,42.)*.52+glow(d,92.)*.13);
    return c*intensity*smoothstep(-2.,1.,u);
}
void main(){
    vec2 p=pixel-origin;
    vec3 c;
    if(p.y<0.) c=glass(p);
    else c=water(p);
    // Level meniscus and glass glints remain tied to the optical plane.
    float glint=noise(vec2(p.x*.022,seconds*.27));
    c+=vec3(.53,.86,.91)*glow(p.y,28.)*(.22+.23*glint);
    c+=vec3(.68,1.,.98)*glow(p.y,2.4)*(.57+.6*glint);
    c+=vec3(.3,.57,.65)*glow(p.y+10.,1.4)*glint;
    // Perpendicular construction line with feathered ends.
    float dash=cover(abs(mod(p.y+10.,24.)-12.)-6.,1.);
    c=mix(c,vec3(.80,.98,1.),.49*cover(abs(p.x)-1.9,1.)*glow(p.y,371.)*dash);
    c=lamp(c,p);
    if(p.y>=0.){
        c+=shaft(p+incoming*arm,incoming,1.)*cover(dot(p,incoming),1.);
        c+=shaft(p,incoming*vec2(1,-1),powerR);
    }else if(powerR<1.) c+=shaft(p,outgoing,1.-powerR);
    c+=vec3(1.,.54,.12)*(glow(length(p+incoming*arm),46.)+.88*glow(length(p),42.));
    c+=vec3(1.,.93,.67)*(glow(length(p+incoming*arm),15.)+glow(length(p),13.))*1.65;
    c*=1.-.21*dot(p/vec2(790.,1480.),p/vec2(790.,1480.));
    c+=(hash(floor(pixel*1.23))-.5)*.021;
    frag=vec4(c,1.);
}
#endif
