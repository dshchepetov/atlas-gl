#ifdef VERTEX
out vec2 uv;
void main(){
 uv=vec2((gl_VertexID<<1)&2,gl_VertexID&2);gl_Position=vec4(uv*2.-1.,0.,1.);
}
#else
in vec2 uv;
out vec4 color;
layout(binding=4) uniform sampler2D capture;
layout(binding=5) uniform sampler2D depth;
layout(binding=1) uniform sampler2D detail;
uniform vec3 eye,forward,right,up;
uniform vec2 castle;
uniform float time,focus,dark,cover;
uniform vec3 sun;
uniform vec2 canvas;
layout(binding=8) uniform sampler3D field;
float skyDensity(vec3 p){
    vec3 q=p*vec3(.00184,.00184,.0055)-vec3(.0028*time,0.,0.);
    float noise=textureLod(field,q,0.).x+.21*textureLod(field,2.4*q,0.).x;
    float layer=1.-smoothstep(.0,56.,abs(p.z-117.));
    return layer*smoothstep(.595,.936,noise)*cover;
}
float rnd(vec2 p){return textureLod(detail,fract(p*.006+.26),0.).b;}
float haze(vec3 p){
 float a=rnd(p.xy*.029+time*.028+p.z*.013);
 return smoothstep(-.23,1.05,.48*a+.68*rnd(p.xy*.006+time*.01))*exp(-abs(p.z-57.)*.037);
}
void main(){
 vec2 q=uv*2.-1.;
 vec3 dir=forward+q.x*right+q.y*up;
 float z=18000./(18000.-17999.*texture(depth,uv).r);
 vec3 c=texture(capture,uv).rgb;
 float blur=clamp(7.7*abs(1.-focus/z)-.89,0.,5.6);
 if(blur>.26){
  for(int j=1;j<=16;j++){
   float k=float(j);
   c+=texture(capture,uv+vec2(cos(k*2.39996),sin(k*2.39996))*sqrt(k/16.)*blur/canvas).rgb;
  }
  c/=17.;
 }
 float f=0.;
 for(int i=0;i<15;i++){
  vec3 p=eye+dir*(z*(1.-(.5+float(i))*.016));
  f+=haze(p)*.024;
 }
 c=mix(c,vec3(.923,.843,.711),f*(.36+.65*smoothstep(.22,.945,length(q))));
 float nearT=max(0.,(eye.z-175.)/max(-dir.z,.035));
 float farT=min(z,(eye.z-60.)/max(-dir.z,.035));
 float depthStep=max(0.,(farT-nearT)/38.);
 float tr=1.;
 vec3 lit=vec3(0.);
 float densityScale=.004+.030*smoothstep(.50,1.25,length(q*.97+vec2(.0,.11)));
 for(int i=0;i<38;i++){
    vec3 p=eye+dir*(nearT+(float(i)+.5)*depthStep);
    float rho=skyDensity(p);
    if(rho<.002)continue;
    float extinction=exp(-depthStep*densityScale*rho);
    float beam=exp(-.85*skyDensity(p+sun*18.)-.48*skyDensity(p+sun*39.));
    vec3 silver=mix(vec3(.43,.537,.596),vec3(1.,.945,.862),beam);
    lit+=tr*(1.-extinction)*silver;
    tr*=extinction;
 }
 c=c*tr+lit;
 c=pow(max(c,vec3(.0)),vec3(1.09,1.089,1.05));
 c*=1.04-.37*smoothstep(.17,2.,dot(q,q));
 c+=vec3(.158,.109,.045)*pow(clamp(.41-.41*q.x+.31*q.y,0.,1.),4.);

 c=mix(c,vec3(.032,.054,.074),dark*.79*smoothstep(.25,.68,uv.x));
 c*=1.-.41*smoothstep(.78,.993,uv.y);
 color=vec4(c,1.);
}
#endif
