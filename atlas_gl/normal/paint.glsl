#ifdef VERTEX
layout(location=0) in vec3 pos;
layout(location=1) in vec3 normal;
layout(location=2) in vec3 base;
layout(location=3) in float group;
uniform vec3 camera;
out vec3 N, albedo;
flat out float id;
void main(){
    gl_Position=vec4((pos.xy-camera.xy)*camera.z/vec2(540.,960.),-pos.z/2048.,1.);
    N=normal; albedo=base; id=group;
}
#else
in vec3 N, albedo;
flat in float id;
uniform float softness;
out vec4 frag;
void main(){
    vec3 col=albedo;
    if(dot(N,N)>.01){
        vec3 n=normalize(N);
        if(n.z<0.) n=-n;
        float lambert=dot(n,normalize(vec3(.64,-.79,.65)));
        float shade=1.-smoothstep(-.26,-.13,lambert);
        float fill=1.-smoothstep(.035,.145,lambert);
        float sun=smoothstep(.79,.94,lambert);
        col*=vec3(1.,.992,.988)*(.975+lambert*.046);
        col*=mix(vec3(1.),vec3(.90,.77,.74),fill);
        col*=mix(vec3(1.),vec3(.86,.84,.83),shade);
        col+=vec3(.044,.032,.016)*sun;
        col+=vec3(.15,.115,.065)*smoothstep(.74,.87,dot(n,normalize(vec3(.88,-.4,-.14))));
        if(id>=3. && id<=5.){
            col+=vec3(.135,.076,.036)*smoothstep(.85,.99,dot(n,normalize(vec3(.42,-.75,.52))));
        }
        if(softness>0. && id>0.){
            float bounce=smoothstep(-.48,.67,lambert);
            vec3 soft=albedo*mix(vec3(.755,.572,.544),vec3(1.,.992,.988),bounce);
            soft+=vec3(.052,.031,.016)*smoothstep(.55,1.,lambert);
            float rim=pow(1.-clamp(n.z,0.,1.),2.)*smoothstep(.03,.93,n.x-.46*n.y);
            soft+=rim*vec3(.23,.135,.063);
            float skin=id==1. || id==2. || id==9. || id==12. || (id>=14. && id<=18.) ? .86 : .43;
            col=mix(col,soft,softness*skin);
        }
    }
    frag=vec4(col,id);
}
#endif
