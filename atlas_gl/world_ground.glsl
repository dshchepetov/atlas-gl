// Atlas world pass, adapted from the local Sterzing lighting study.
uniform mat4 vp,light,farLight,model;
uniform vec3 eye,sun;
uniform float object,mirror;
uniform vec2 size;
#ifdef VERTEX
layout(location=0) in vec3 position;
layout(location=1) in vec2 st;
layout(location=2) in vec3 n;
layout(location=3) in mat4 instance;
uniform float batch;
out vec3 world,N;
out vec2 uv;
void main(){
    mat4 pose=batch>.5?instance:model;
    world=(pose*vec4(position,1.)).xyz;
    gl_Position=vp*vec4(world,1.);
    gl_ClipDistance[0]=mirror>.5?world.z+.03:1.;
    N=mat3(pose)*n;uv=st;
}
#else
layout(binding=0) uniform sampler2D albedo;
layout(binding=1) uniform sampler2DShadow sm;
layout(binding=2) uniform sampler2DShadow farSm;
layout(binding=3) uniform sampler2D refl;
layout(binding=9) uniform sampler2D radiance;
in vec3 world,N;
in vec2 uv;
out vec4 color;
float shadowAt(sampler2DShadow map,mat4 transf,float stepW,float offset,vec3 n){
    vec3 loc=(transf*vec4(world+offset*(.72*n+.39*sun),1.)).xyz*.5+.5;
    float slope=1.-clamp(dot(n,sun),0.,1.);
    loc.z-=offset*(.18+.36*slope)/18000.;
    float v=0.;
    for(int i=0;i<9;i++){
        float theta=2.399963*float(i);
        vec2 delta=vec2(cos(theta),sin(theta))*sqrt(float(i))*stepW*.59;
        v+=texture(map,loc+vec3(delta,0));
    }
    return v/9.;
}
void main(){
    vec3 n=dot(N,N)>.03?normalize(N):normalize(cross(dFdx(world),dFdy(world)));
    vec3 V=normalize(eye-world);
    if(dot(n,V)<0.)n=-n;
    vec3 a=texture(albedo,uv).rgb;
    float xz=max(abs(world.x),abs(world.y));
    float vis=0.,blend=smoothstep(329.,418.,xz);
    if(blend<1.)vis=(1.-blend)*shadowAt(sm,light,1./8192.,.18,n);
    if(blend>0.)vis+=blend*shadowAt(farSm,farLight,1./6144.,1.02,n);
    float Nl=max(dot(sun,n),0.);
    vec3 key=vis*vec3(1.,.695,.425)*6.45/3.141593;
    vec3 fill=mix(vec3(.18,.141,.129),vec3(.317,.416,.547),smoothstep(-.86,1.,n.z));
    vec3 bounce=texture(radiance,clamp(.5+world.xy/3072.,0.,1.)).rgb;
    fill=(fill*.72+bounce*.38)*(.76+.24*vis);
    float foliage=1.-step(.3,abs(object-2.));
    vec3 col=a*(key*(Nl+foliage*.48*max(-dot(n,sun),0.))+fill);
    vec3 h=normalize(V+sun);
    if(object>2.5){
        vec2 sc=gl_FragCoord.xy/size;
        vec2 st=clamp(sc+n.xy*.032,0.,1.);
        vec3 surface=texture(refl,st).rgb;
        float fr=.047+.79*pow(1.-clamp(dot(V,n),0.,1.),4.);
        col=mix(col*.83,surface,fr)+.015+key*pow(max(dot(h,n),0.),224.)*2.7;
    }else{
        col+=key*.011*pow(max(dot(n,h),0.),18.)*Nl;
    }
    color=vec4(col,1.);
}
#endif
