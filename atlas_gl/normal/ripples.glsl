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

// A projected height field behind an open section through the tank.
// Phases are retarded separately so a polarity change travels with its own wave.
uniform vec3 driver0,driver1,control0,control1;
uniform vec2 section,floatAt;
uniform float frequency,wavelength,count;
const float tau=6.28318530718;

float displacement(vec2 p,vec3 driver,vec3 ctrl){
    float r=distance(p,driver.xy)/wavelength;
    float cycles=(seconds-ctrl.x)*frequency-r;
    float start=smoothstep(0.,.65,cycles);
    float flip=smoothstep(ctrl.z,ctrl.z+.5,cycles);
    return start*(1.-2.*flip)*sin(tau*cycles+ctrl.y)*inversesqrt(1.+r);
}
float surface(vec2 p){
    float h=displacement(p,driver0,control0);
    if(count>1.5)h+=displacement(p,driver1,control1);
    return h;
}
vec3 head(vec3 col,vec3 driver,vec2 p){
    vec2 foot=p-driver.xy;
    vec2 q=foot+vec2(0.,driver.z*17.);
    float d=length(q);
    float r=length(foot);
    float light=dot(q/max(.1,d),vec2(-.66,-.75));
    // Dark support and enamel cap. The rod and cast shadow stay aligned on the upstroke.
    col*=1.-.56*glow(length(q-vec2(19.,33.)-driver.z*vec2(3,8)),49.);
    col+=vec3(.53,.93,.87)*glow(r-57.,2.8)*(.66+.26*light)*(.62+.52*driver.z);
    col=mix(col,vec3(.018,.096,.136),cover(r-42.,1.));
    col=mix(col,vec3(.62,.85,.85)*(.62+.42*light),glow(r-37.,2.2));
    col=mix(col,vec3(.05,.21,.23),cover(d-40.,1.));
    vec3 gold=mix(vec3(.39,.15,.046),vec3(1.,.75,.28),light*.5+.5);
    gold+=vec3(.29,.29,.26)*glow(light-.66,.23);
    col=mix(col,gold,cover(d-36.,.78));
    col+=vec3(.6,.64,.42)*glow(d-34.,1.1)*max(.0,light);
    col=mix(col,vec3(.21,.10,.045),cover(d-24.,.85));
    vec3 cap=vec3(.91,.42,.061)*(.78+.36*light*min(1.,d/20.));
    cap+=vec3(.78,.89,.69)*glow(length(q+vec2(5,9)),6.);
    return mix(col,cap,cover(d-21.,1.));
}

vec3 top(vec2 p){
    // Project the same displacement into the spotlight and the tile refraction.
    float h=surface(p);
    vec2 grad=vec2(dFdx(h),dFdy(h))*wavelength*.26;
    vec3 n=normalize(vec3(grad,1.));
    vec2 pos=p+n.xy*26.;
    vec2 uv=pos/208.;
    vec2 tile=abs(fract(uv+vec2(.4,.13))-.5);
    float joints=smoothstep(.489,.496,max(tile.x,tile.y));
    float stone=hash(floor(uv+vec2(.4,.13)));
    float light=glow(pos.x+.36*pos.y-655.,650.);
    vec3 c=mix(vec3(.017,.117,.208),vec3(.043,.525,.55),.46*light+.20*stone+.1);
    c+=vec3(.04,.19,.15)*glow(pos.x+.52*pos.y-610.,275.);
    c*=1.-.26*joints;
    c+=vec3(.28,.61,.51)*glow(max(tile.x,tile.y)-.478,.006)*.12;
    // Reflected strip lights, coloured troughs and narrow highlights on crests.
    vec3 v=reflect(vec3(0,0,-1),n);
    c+=vec3(.09,.22,.21)*h;
    c+=vec3(.14,.37,.31)*smoothstep(.10,.88,h);
    c+=vec3(.87,.86,.64)*pow(max(0.,dot(v,normalize(vec3(-.44,-.56,.68)))),27.);
    c+=vec3(.18,.42,.49)*pow(max(0.,dot(v,normalize(vec3(.68,.52,.57)))),25.);
    c+=vec3(.65,.94,1.)*glow(v.x*.77+v.y*.61+.80,.095)*smoothstep(.0,.48,h)*.60;
    c+=vec3(.38,.72,.74)*glow(h-.39,.067)*smoothstep(.12,.48,length(grad))*.52;
    c*=.77+.23*glow((p.y-815.),436.);
    c+=vec3(.32,.54,.56)*glow(p.x+p.y*.47-433.,122.)*glow(p.y-253.,350.);
    c=head(c,driver0,p);
    if(count>1.5)c=head(c,driver1,p);
    return c;
}
vec3 depth(vec2 p,float y){
    float f=exp(-max(0.,y)*.006);
    float x=p.x+(p.y-section.y)*.32;
    float rays=.4+.2*cos(.026*x)+.12*sin(.071*x+seconds*.4)+.065*sin(.144*x);
    vec3 c=vec3(.014,.071,.156)+vec3(.014,.32,.39)*f*(.67+rays);
    c+=vec3(.25,.55,.44)*glow(x-330.,230.)*f*rays;
    vec2 cell=p/121.;
    vec2 id=floor(cell);
    vec2 a=(fract(cell)-.29-.42*vec2(hash(id),hash(id+17.)))*121.;
    float r=mix(1.,6.,sq(hash(id-11.)));
    c+=vec3(.54,.91,1.)*(glow(length(a)-r,.95)*.27+glow(length(a+r*vec2(.4,.62)),r*.3)*.65);
    c+=vec3(.08,.47,.46)*glow(y-23.,12.);
    c+=vec3(.44,.81,.76)*glow(y-4.,7.);
    return c;
}
vec3 floatMarker(vec3 c,vec2 p,float edge){
    // The marker is fixed in x, like a vertical gauge. No mass or inertia is implied.
    vec2 q=p-floatAt;
    float d=length(q);
    c*=1.-.26*glow(length(q-vec2(12.,16.)),51.);
    vec3 n=vec3(q/41.,sqrt(max(0.,1.-sq(d/41.))));
    float shade=.48+.60*dot(n,normalize(vec3(-.34,-.67,.66)));
    float band=cover(abs(q.y+6.)-7.,.85);
    vec3 enamel=mix(vec3(1.,.32,.061),vec3(1.,.973,.79),band);
    vec3 ball=enamel*(max(.43,shade)+.24*glow(d-39.,3.));
    ball+=vec3(.73,.7,.56)*glow(length(q+vec2(15.,23.)),8.);
    ball=mix(ball,ball*vec3(.65,.78,.85)+vec3(.02,.13,.21),smoothstep(-2.,2.,edge));
    c=mix(c,vec3(.04,.16,.17),cover(d-43.,1.));
    c=mix(c,ball,cover(d-41.,.75));
    return c;
}
void main(){
    vec2 p=pixel;
    float edge=p.y-section.y+62.*surface(vec2(p.x,section.y));
    vec3 c=top(p);
    if(edge>0.)c=depth(p,edge);
    // Level reference at zero displacement, fixed in tank space.
    float dash=cover(abs(mod(p.x-floatAt.x+19.,38.)-19.)-11.,1.);
    float base=dash*glow(p.x-floatAt.x,300.);
    c=mix(c,vec3(.015,.10,.14),.6*base*cover(abs(p.y-section.y)-4.,1.));
    c=mix(c,vec3(.98,.91,.67),.9*base*cover(abs(p.y-section.y)-2.1,1.));
    c=floatMarker(c,p,edge);
    c+=vec3(.57,.98,.89)*glow(edge,3.8)*(.44+.48*smoothstep(4.,38.,abs(p.x-floatAt.x)));
    c*=1.-.26*min(1.,dot((p-vec2(540,950))/vec2(786,1140),(p-vec2(540,950))/vec2(786,1140)));
    c+=(hash(floor(pixel*1.23))-.5)*.021;
    frag=vec4(c,1.);
}
#endif
