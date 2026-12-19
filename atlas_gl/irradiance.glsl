// Static terrain radiance cache. Visibility and a diffuse bounce in world space.
// Uniform-area disk samples project to a cosine-weighted hemisphere.
layout(local_size_x=8,local_size_y=8) in;
layout(binding=0) uniform sampler2D topo;
layout(binding=1) uniform sampler2D detail;
layout(binding=0,rgba16f) writeonly uniform image2D bounce;
uniform vec3 sun;
vec2 coord(vec2 p){return (p+.5)/3072.;}
float alt(vec2 xy){return max(0.,textureLod(topo,coord(xy),0.).x);}
vec3 normalAt(vec2 xy){
    vec2 d=vec2(1.,0.);
    return normalize(vec3(alt(xy-d)-alt(xy+d),alt(xy-d.yx)-alt(xy+d.yx),2.));
}
float trace(vec3 p,vec3 d){
    float t=.75;
    for(int j=0;j<34;j++){
        vec3 q=p+d*t;
        if(q.z<alt(q.xy))return t;
        t=t*1.12+.39;
    }
    return -1.;
}
void main(){
    ivec2 id=ivec2(gl_GlobalInvocationID.xy);
    vec2 pos=vec2(id);
    vec3 n=normalAt(pos),p=vec3(pos,alt(pos))+n*.37;
    vec3 x=normalize(cross(n,vec3(0,1,0))),y=cross(n,x);
    float lit=0.,sky=0.;
    vec3 energy=vec3(0.);
    for(int i=0;i<32;i++){
        float f=(float(i)+.5)/32.,a=float(i)*2.399963;
        vec3 tangent=(cos(a)*x+sin(a)*y)*sqrt(f);
        vec3 dir=tangent+n*sqrt(1.-f);
        float hit=trace(p,dir);
        if(hit<0.) sky+=1.;
        else{
            vec2 q=(p+dir*hit).xy;
            vec4 m=textureLod(topo,coord(q),0.);
            float v=textureLod(detail,coord(q),0.).y;
            vec3 c=mix(vec3(.29,.335,.16),vec3(.078,.17,.086),m.w);
            if(m.y<0.) c=vec3(.029,.132,.18);
            vec3 nh=normalAt(q);
            float l=max(dot(nh,sun),0.);
            float occ=(l>0.&&trace(vec3(q,alt(q))+nh*.48,sun)<0.)?l:0.;
            energy+=c*clamp(1.+v*.25,.6,1.35)*(.18+1.6*occ)*exp(-hit*.009);
        }
        if(i%4==0&&trace(p,normalize(sun+tangent*.063))<0.) lit+=.125;
    }
    imageStore(bounce,id,vec4(energy/32.+sky/32.*vec3(.198,.284,.345),lit));
}
