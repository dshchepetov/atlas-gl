uniform vec2 canvas;
uniform vec4 box;
uniform float time,opacity,mode,value,tilt,phase;
uniform vec3 tint;
#ifdef VERTEX
out vec2 st;
flat out int shard;
out float face;
void main(){
    vec2 a=vec2[6](vec2(0),vec2(1,0),vec2(0,1),vec2(0,1),vec2(1,0),vec2(1))[gl_VertexID%6];
    st=a;shard=gl_InstanceID;face=1.;
    vec2 local=(a-.5)*box.zw;
    vec2 p=box.xy;
    if(mode==4.&&value>0.){
        float j=float(shard);
        float k=fract(j*.61803+.37);
        float d=value;
        float angle=(j+.5)*.39269908;
        vec2 axis=vec2(cos(angle),sin(angle));
        vec2 off=box.zw*axis*.31;
        vec2 dp=local-off;
        float turn=d*(k-.5)*7.4;
        dp.x*=cos((k-.4)*d*4.8);
        local=off+mat2(cos(turn),sin(turn),-sin(turn),cos(turn))*dp;
        p+=axis*box.zw*(.128+.72*k)*d;
        p+=box.zw*vec2(.11*d, (.18+.25*k)*d-1.42*d*d);
        face=.88+.16*cos(d*(13.+k*8.));
    }
    vec2 r=mat2(cos(tilt),sin(tilt),-sin(tilt),cos(tilt))*local;
    gl_Position=vec4((p+r)/(canvas*.5)-1.,0.,1.);
}
#else
layout(binding=6) uniform sampler2D art;
layout(binding=1) uniform sampler2D detail;
in vec2 st;
flat in int shard;
in float face;
out vec4 frag;
const vec3 warm=vec3(1.,.817,.458);
const vec3 white=vec3(1.,.949,.764);
const vec3 blue=vec3(.033,.092,.111);
float sat(float v){return clamp(v,0.,1.);}
float ramp(float a,float b,float x){float k=sat((x-a)/(b-a));return k*k*(3.-2.*k);}
float alpha(vec2 u,float k){return textureLod(art,u,k).a;}
float rand(vec2 u){return textureLod(detail,fract(u*.024+vec2(.128,.32)),0.).b;}
float halo(float d,float w){return exp(-d*d/(w*w));}
// One unit between link centres. Interleaved forged oval links over banded
// timber floats. The orthographic inset follows the two projected anchorages.
vec2 boom(vec3 p){
    float stop=floor(10.*value+.5);
    float distance=10.;
    for(int j=0;j<2;j++){
        float i=clamp(floor(p.x)+float(j),0.,stop);
        vec3 a=p-vec3(i,0.,0.);
        float turn=.4+mod(i,2.)*1.57079633;
        vec2 v=mat2(cos(turn),sin(turn),-sin(turn),cos(turn))*a.yz;
        float oval=length(vec2(max(abs(a.x)-.27,0.),v.x))-.389;
        distance=min(distance,length(vec2(oval,v.y))-.103);
    }
    float x=clamp(4.*round((p.x-1.)*.25)+1.,1.,9.);
    if(x<=stop){
        float band=1.-smoothstep(.016,.055,abs(abs(p.y)-.99));
        float logRadius=length(vec2(abs(p.x-x)-.286,p.z+.776))-.271-.033*band;
        float wood=max(logRadius,abs(p.y)-1.34);
        if(wood<distance)return vec2(wood,1.+band);
    }
    return vec2(distance,0.);
}
vec4 harbour(){
    vec2 uv=vec2(5.+12.*(st.x-.5),12.*(st.y-.5)*box.w/box.z);
    uv.y-=.036*sin(2.6*time+1.6*uv.x);
    vec3 p=vec3(uv,1.1);
    vec2 hit;
    for(int j=0;j<42;j++){
        hit=boom(p);
        if(hit.x<.006||p.z< -1.12)break;
        p.z-=hit.x;
    }
    if(hit.x>.009||p.z< -1.12){
        float v=boom(vec3(uv+vec2(.11,.06),-.11)).x;
        return vec4(.008,.025,.033,opacity*.62*exp(-3.2*max(v,0.)));
    }
    vec2 e=vec2(.008,0.);
    vec3 n=normalize(vec3(boom(p+e.xyy).x-boom(p-e.xyy).x,
                          boom(p+e.yxy).x-boom(p-e.yxy).x,
                          boom(p+e.yyx).x-boom(p-e.yyx).x));
    vec3 l=normalize(vec3(.48,.81,.74));
    float spec=pow(max(0.,dot(n,normalize(vec3(0.,0.,1.)+l))),18.);
    float d=max(.0,dot(n,l));
    vec3 iron=vec3(.11,.121,.133)+d*vec3(.65,.631,.517)+1.15*spec*white;
    iron+=.28*vec3(.59,.72,.92)*pow(1.-sat(n.z),2.);
    float grain=.92+.088*sin(81.*p.x+sin(7.*p.y)+sin(18.*p.x));
    vec3 wood=vec3(.83,.465,.186)*grain*(.43+.75*d);
    if(hit.y>0.)iron=mix(wood,iron*.78,hit.y-1.)*(.52+.48*smoothstep(.26,.65,abs(p.y)));
    return vec4(iron,opacity);
}
void main(){
 vec2 q=st*2.-1.;
 float r=length(q);
 float angle=atan(q.y,q.x);
 float edge=2./box.z;
 if(mode==0.){
   vec4 m=texture(art,st);
   vec3 col=m.rgb*tint;
   float hot=phase*(.8+.15*sin(time*17.+st.x*15.));
   col+=vec3(.48,.113,.004)*hot*(.7+q.y*.5);
   frag=vec4(col,m.a*opacity);
 }else if(mode==1.){
   float fade=1.-st.y;
   float t0=st.y*90.+time*4.77+rand(st*.08+time*.009)*1.6;
   vec2 p=vec2(st.x+(.002+.037*fade)*sin(t0),1.-st.y+.034*sin(t0*1.25)*fade);
   vec4 m=textureLod(art,p,1.8);
   frag=vec4(m.rgb*vec3(.57,.74,.88),m.a*opacity*pow(st.y,2.4));
 }else if(mode==2.){
   vec4 m=texture(art,st);
   float shadow=m.g;
   float a=m.r+(1.-m.r)*shadow*.91;
   frag=vec4(mix(vec3(.026,.017,.012),tint,m.r/max(.0001,a)),a*opacity);
 }else if(mode==3.){
   // Fluted edge and fine inlay on a dark elliptical plinth.
   float radius=length(vec2(q.x,q.y-.128));
   float r2=length(vec2(q.x,q.y+.12));
   float base=max(ramp(.946,.926,r2),ramp(.94,.92,radius));
   if(q.y>=-.12&&q.y<=.128)base=ramp(.948,.93,abs(q.x));
   vec3 bronze=mix(vec3(.135,.063,.029),vec3(.82,.579,.236),.37+.36*sin(q.x*9.)+.078*cos(230.*q.x));
   vec3 col=bronze*.58;
   col+=bronze*1.35*halo(r2-.905,.037);
   col=mix(col,blue*.72,ramp(.94,.917,radius));
   col+=bronze*1.5*halo(radius-.910,.028);
   col+=tint*halo(radius-.811,.022)*.78;
   col+=tint*.34*halo(radius-.755,.026)*step(.4,cos(angle*61.));
   frag=vec4(col,base*opacity);
 }else if(mode==4.){
   if(r>1.01)discard;
   float part=mod(angle+.037*sin(17.*r)+.064*cos(7.*r),6.2831853)/.39269908;
   if(value>0.&&int(floor(part))!=shard)discard;
   vec2 uv=vec2(.5)+(st-.5)*vec2(.84,.84)+vec2(0.,.044);
   vec4 m=texture(art,uv);
   vec3 portrait=mix(blue,m.rgb,m.a);
   float ring=cos(angle+2.28)*.24+.56+.19*cos(5.*angle+.4);
   vec3 metal=mix(vec3(.27,.128,.057),vec3(1.,.84,.49),ring);
   vec3 col=mix(portrait*(1.16-.37*r*r),blue,smoothstep(.834,.847,r));
   col=mix(col,metal,smoothstep(.963,.974,r));
   col+=halo(r-.993,.006)*white*.95;
   col+=halo(r-.942,.008)*metal*1.12;
   col+=halo(r-.856,.013)*metal*1.2;
   col+=halo(r-.885,.006)*tint;
   col+=halo(r-.917,.011)*metal*ramp(.69,.94,sin(angle*72.));
   col+=.13*tint*halo(r-.865,.071);
   col+=.19*vec3(1.,.905,.701)*halo(q.x+.52*q.y+.64*sin(time*2.7),.125)*step(.846,r);
   if(value>0.){
       float edgeD=min(fract(part),1.-fract(part))*r;
       col=mix(col,vec3(.113,.06,.021),1.-smoothstep(.0,.032,edgeD));
       col+=halo(edgeD,.012)*warm;
       col+=warm*.62*exp(-value*9.);
   }
   frag=vec4(col*face,opacity*ramp(1.002,.996,r));
 }else if(mode==5.){
   frag=vec4(tint,opacity*exp(-4.86*r*r)*ramp(1.,.75,r));
 }else if(mode==6.){
   float grad=ramp(.5,0.,abs(st.y-.5));
   frag=vec4(tint,opacity*grad*ramp(1.,.72,abs(q.x)));
 }else if(mode==7.){
   // Flame tongues and a sheared smoke field in moving noise coordinates.
   vec2 p=vec2(q.x,st.y);
   float loft=p.y;
   float n=rand(p*.72-vec2(.0,.175*time));
   float a=rand(p*1.9-vec2(.02,.49*time)+n*.06);
   float sx=p.x+.33*loft*loft+.106*n*loft;
   float smoke=halo(sx,.18+.22*loft)*ramp(.04,.31,loft)*ramp(1.,.56,loft)*sat(.58+.65*n+.41*a);
   float h=loft+.044*n+.027*a;
   float hot=halo(sx+.045*a,.31)*ramp(.43,.11,h)*ramp(-.03,.12,loft);
   vec3 col=mix(vec3(.122,.108,.096),vec3(.53,.505,.465),sat(.29+.27*a+.26*n+loft*.19));
   col=mix(col,vec3(1.25,.25,.015)+vec3(.26,.65,.26)*hot,hot);
   frag=vec4(col,opacity*max(.85*smoke,hot));
 }else if(mode==8.){
   float border=max(abs(q.x),abs(q.y));
   frag=vec4(tint,opacity*ramp(1.,.91,border));
 }else if(mode==9.){
   vec2 p=st-vec2(.5);
   float needles=exp(-480.*abs(p.x*p.y)-length(p)*6.);
   frag=vec4(tint,opacity*max(needles,exp(-dot(p,p)*37.)));
 }else if(mode==10.){
   frag=vec4(tint,opacity*alpha(st,value));
 }else if(mode==12.){
   frag=harbour();
 }else if(mode==14.){
   // A screen-space falloff under the labels, following the event on the map.
   float d=length((st-.5)*box.zw/value*vec2(.80,1.));
   frag=vec4(tint,opacity*smoothstep(.15,.55,d));
 }else if(mode==13.){
   // Lower the old control colour, furl, and raise the new colour on one staff.
   float staff=1.-smoothstep(.028,.049,abs(st.x-.123));
   vec3 metal=mix(vec3(.141,.071,.032),vec3(.994,.802,.455),1.-smoothstep(.004,.033,abs(st.x-.113)));
   float hoist=abs(phase*2.-1.);
   float x=(st.x-.13)/(.25+.53*hoist);
   float fold=9.6*x-3.1*time+.26*sin(11.*x-4.1*time);
   float y=(st.y-.28-.44*hoist-x*(.043*sin(fold)+.036*sin(fold*.57)-.061*x))/(.125+.19*hoist);
   float hem=max(abs(y)-.5,max(-x,x-.98+.14*(1.-2.*abs(y))));
   float cloth=1.-smoothstep(-.012,.025,hem);
   vec3 dye=mix(vec3(.085,.406,.68),vec3(.86,.115,.132),smoothstep(.43,.57,phase));
   dye=mix(dye,vec3(.989,.795,.385),smoothstep(-.094,-.046,hem));
   dye*=.86+.25*cos(fold)+.09*sin(2.*fold);
   dye=mix(dye,vec3(.094,.042,.029),smoothstep(-.041,-.015,hem));
   frag=vec4(mix(metal,dye,cloth),opacity*max(staff,cloth));
 }else{
   frag=vec4(tint,opacity);
 }
}
#endif
