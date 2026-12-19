#ifdef VERTEX
out vec2 uv;
void main(){
    uv=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
    gl_Position=vec4(uv*2.-1.,0.,1.);
}
#else
in vec2 uv;
out vec4 frag;
layout(binding=4) uniform sampler2D capture;
layout(binding=5) uniform sampler2D depths;
layout(binding=8) uniform sampler3D turb;
uniform vec3 forward,up,right,eye,sun;
uniform vec2 canvas;
uniform float t,cover,focus;
float rnd(vec3 x){return textureLod(turb,(x+.5)/128.,0.).r;}

float satur(float v){return clamp(v,0.,1.);}
float lin(vec2 p){
    float z=texture(depths,p).r;
    return 18000./(18000.-17999.*z);
}
float occlusion(vec2 p,float z){
    float f=0.;
    vec2 R=vec2(1.,canvas.x/canvas.y)*.013*clamp(510./z,.45,1.45);
    float phase=fract(52.982*.01*dot(gl_FragCoord.xy,vec2(.7561,.9916)))*6.2831853;
    for(int i=1;i<=18;i++){
        float k=float(i);
        float angle=k*2.39996323+phase;
        vec2 st=p+R*vec2(cos(angle),sin(angle))*(k/18.);
        float dz=z-lin(st);
        f+=smoothstep(.42,2.1,dz)*(1.-smoothstep(3.,16.,dz));
    }
    return max(.54,1.04-.046*f);
}
float mist(vec3 pos){
    vec3 loc=pos-vec3(t*1.72,-t*.86,t*.094);
    vec3 p=loc*vec3(.0046,.0051,.021)+vec3(19.2,71.,43.);
    float n=rnd(p)*.54+rnd(p*2.18)*.255+rnd(p*4.56)*.132+rnd(p*9.92)*.073;
    float height=pos.z-112.-78.*(rnd(p*vec3(.65,.48,.0))-.5);
    float shelf=1.-smoothstep(6.,83.,abs(height));
    float high=1.-smoothstep(10.,113.,abs(pos.z-319.));
    float sky=smoothstep(208.,602.,length(pos.xy));
    return sky*smoothstep(.511,.758,n)*max(.63*shelf,high);
}
vec3 film(vec3 x){
    x*=.90;
    return pow(clamp((x*(2.51*x+.03))/(x*(2.43*x+.59)+.14),0.,1.),vec3(.4545));
}
void main(){
    vec2 q=uv*2.-1.;
    vec3 ray=forward+q.x*right+q.y*up;
    float z=lin(uv);
    vec3 col=texture(capture,uv).rgb;
    float coc=clamp(4.15*abs(1.-focus/z)-.39,0.,4.5)*(1.-.75*smoothstep(2.,7.,t));
    if(coc>.36){
        float w=1.;
        for(int j=1;j<=16;j++){
            float s=float(j);
            vec2 off=vec2(cos(2.39996323*s),sin(2.39996323*s))*sqrt(s/16.)*coc/canvas;

            float a=1.-smoothstep(.06,.31,abs(lin(uv+off)-z)/z);
            col+=a*texture(capture,uv+off).rgb;w+=a;
        }
        col/=w;
    }
    col=film(col*occlusion(uv,z)*.82);
    vec3 pos=eye+ray*z;


    vec3 V=normalize(ray);
    float D=z*length(ray);
    float r=dot(V,sun);
    float edgeLight=pow(satur(.62+.52*r),3.);
    vec3 haze=mix(vec3(.423,.535,.63),vec3(1.,.809,.574),edgeLight);
    vec3 warmed=mix(vec3(.811,.845,.86),vec3(1.,.902,.713),satur(.19+edgeLight));
    float optical=0.,silver=0.;
    float farT=min(z,2700.);
    float nearT=0.;
    if(abs(ray.z)>.0001){
        float a=(12.-eye.z)/ray.z,b=(447.-eye.z)/ray.z;
        nearT=max(nearT,min(a,b));farT=min(farT,max(a,b));
    }
    if(farT>nearT){
        float dt=(farT-nearT)/42.;
        for(int i=0;i<42;i++){
            vec3 p=eye+ray*(nearT+(float(i)+.5)*dt);
            float rho=mist(p);
            float stepDepth=rho*dt*.015*cover*smoothstep(271.,724.,length(p.xy));
            float ext=mist(p+sun*38.);
            silver+=exp(-optical)*(1.-exp(-stepDepth))*(.9-.33*ext+.13*edgeLight);
            optical+=stepDepth;
        }
    }
    float a=1.-exp(-max(0.,D-133.)*.000319);
    float city=smoothstep(358.,945.,length(pos.xy));
    float mountains=.25*smoothstep(275.,670.,pos.z);
    float b=clamp(a+city*.155+mountains,0.,.86);
    if(z>16950.)col=mix(vec3(.52,.708,.87),vec3(1.,.91,.743),satur(.71-1.6*V.z));
    float l=dot(col,vec3(.2126,.7152,.0722));
    col=mix(vec3(l),col,.91);
    col=col*vec3(1.015,1.,.955)+vec3(.009,.028,.064)*(1.-l);
    // Broad soft-edged apertures in the cloud deck, in world coordinates.
    float broad=rnd(vec3(pos.xy*.0024-t*.001,16.3))*.75+rnd(vec3(pos.xy*.00583,16.7))*.25;
    col*=1.-.26*smoothstep(.46,.79,broad)*smoothstep(113.,278.,length(pos.xy));
    col=mix(col,haze,b);
    col=col*exp(-optical)+warmed*silver;
    col+=.048*vec3(1.,.718,.401)*pow(satur(.51+.25*q.y+.29*q.x),3.);
    frag=vec4(col,1.);
}
#endif
