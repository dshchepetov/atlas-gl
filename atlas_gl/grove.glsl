uniform mat4 vp;
uniform vec2 capital;
layout(binding=9) uniform sampler2D radiance;
uniform vec3 sun,eye;
uniform float time,focus,fight,region,advance,after;
#ifdef VERTEX
layout(location=0) in vec3 shape;
layout(location=1) in vec3 pos;
layout(location=2) in vec2 data;
out vec3 w;
out vec2 q;
void main(){
    q=vec2(shape.z,data.y);
    float angle=data.y*6.28;
    vec2 branch=mat2(cos(angle),sin(angle),-sin(angle),cos(angle))*shape.xy;
    float crown=step(60.,float(gl_VertexID))*step(float(gl_VertexID),107.);
    branch.x+=.014*shape.z*sin(time*1.54+pos.x*.17)*crown;
    float unit=min(data.x, max(.035,focus*.0048));
    w=pos+vec3(0.,0.,.21*(data.x-unit))+vec3(branch,shape.z)*unit;
    gl_Position=vp*vec4(w,1.);
}
#else
in vec3 w;
in vec2 q;
out vec4 color;
void main(){
    vec3 n=normalize(cross(dFdx(w),dFdy(w)));
    float a=clamp(dot(n,sun),0.,1.);
    vec3 c=mix(vec3(.064,.175,.157),vec3(.46,.456,.143),pow(q.y,2.2));
    c*=vec3(.69,.75,.865)+vec3(1.,.87,.59)*a;
    c*=.81+q.x*.26;
    vec4 sky=textureLod(radiance,w.xy/3072.+.5,.5);
    c*=.47+sky.rgb*.97+sky.a*.34;
    c+=vec3(.135,.102,.018)*smoothstep(1.2,2.4,q.x);
    float r=length(w.xy-capital);
    c+=vec3(.60,.16,.031)*fight*exp(-r*r/6202.);
    c=mix(c,vec3(.654,.684,.699),smoothstep(.88,1.68,distance(eye,w)/focus)*.24);
    color=vec4(c,1.);
}
#endif
