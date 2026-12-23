uniform vec2 canvas;
uniform float style,time,span,alpha,head,defence;
#ifdef VERTEX
layout(location=0) in vec4 data;
out vec2 uv;
void main(){
 uv=data.zw;
 gl_Position=vec4(data.xy/(canvas*.5)-1.,0.,1.);
}
#else
in vec2 uv;
out vec4 frag;
float cut(float d,float w){return 1.-smoothstep(w-.74,w+.74,d);}
void main(){
 float a=abs(uv.x),x=uv.y,l=head-x;
 if(style==7.||style==8.){
    float d=length(vec2(a,max(0.,max(-x,-l))));
    if(style==8.)d*=2.6;
    float joint=abs(mod(x+mod(floor(uv.x/5.),2.)*5.,10.)-5.);
    vec3 stone=mix(vec3(.32,.23,.16),vec3(.69,.565,.407),.75+.18*sin(floor(x/10.)*5.+floor(uv.x/5.)));
    stone*=.77+.23*smoothstep(0.,1.1,min(joint,abs(mod(uv.x,5.)-2.5)));
    vec3 edge=mix(vec3(.126,.08,.048),vec3(.88,.77,.57),cut(d,13.8));
    frag=vec4(mix(edge,stone,cut(d,11.8)),alpha*cut(d,16.)*(style==8.?.64:1.));
    return;
 }
 if(style==5.||style==6.){
    // Dated overview symbol along the actual alignment. World shots use real architecture.
    float v=uv.x;
    float buttress=1.-smoothstep(5.,6.,abs(mod(x+21.,42.)-21.));
    float merlon=1.-smoothstep(2.,2.8,abs(mod(x+3.75,7.5)-3.75));
    float top=5.+merlon*2.7+buttress*3.;
    float bottom=-6.-buttress*3.;
    float edge=max(max(v-top,bottom-v),max(-x,-l));
    float joint=abs(mod(x+floor((v+10.)/3.)*4.,8.)-4.);
    vec3 stone=mix(vec3(.48,.263,.173),vec3(.78,.549,.33),.5+.45*sin(floor(x/8.)*3.1+floor(v/3.)));
    stone*=.77+.23*smoothstep(.15,.83,min(joint,abs(mod(v+1.,3.)-1.5)));
    stone=mix(stone,vec3(.98,.81,.52),smoothstep(1.7,2.4,v));
    stone=mix(stone,vec3(.99,.88,.69),cut(top-v,1.1));
    stone*=1.+.22*buttress;
    float wall=cut(edge,1.5);
    vec3 ink=vec3(.126,.066,.054);
    frag=vec4(mix(ink,stone,cut(edge,0.)),alpha*max(wall,.45*cut(edge,3.8)));
    return;
 }
 if(style==0.||style==1.||style==3.){
    a=length(vec2(a,max(0.,max(-x,-l))));
    x=clamp(x,0.,head);
 }else if(l<0.)discard;
 vec3 gold=vec3(1.,.693,.211);
 vec3 light=vec3(1.,.974,.771);
 if(style==0.){
    float px=mod(x-time*43.,24.)-12.;
    float d=length(vec2(a,px));
    float glow=exp(-a*a*.0078);
    vec3 col=mix(vec3(.813,.40,.048),gold,cut(a,3.8));
    col=mix(col,light,cut(a,1.8));
    col=mix(col,light,cut(d,4.52));
    float al=max(max(cut(a,4.31),cut(d,5.87)),glow*.84);
    frag=vec4(col,alpha*al);
 }else if(style==1.){
    float d=length(vec2(a,max(.0,abs(mod(x,20.)-10.)-4.1)));
    frag=vec4(mix(vec3(.335,.161,.056),light,cut(d,3.53)),cut(d,5.1)*alpha);
 }else if(style==2.){
    float taper=smoothstep(.0,73.,x);
    float w=(10.5+3.4*taper);
    float chevron=step(0.,l)*step(l,59.);
    w=mix(w,.58*l,chevron);
    vec3 low=mix(vec3(.40,.017,.024),vec3(.02,.09,.29),defence);
    vec3 high=mix(vec3(.975,.195,.093),vec3(.10,.645,.94),defence);
    vec3 body=mix(low,high,clamp(.65-.42*uv.x/max(1.,w),0.,1.));
    body+=.086*vec3(1.,.82,.33)*cos(.147*l-3.1*time);
    vec3 col=mix(vec3(.196,.038,.024),vec3(1.,.806,.45),cut(a,w+2.2));
    col=mix(col,body,cut(a,w));
    float pulse=mod(l+.44*a+time*54.,64.);
    col+=.52*vec3(1.,.58,.211)*cut(abs(pulse-32.),1.8)*cut(a,w-2.)*step(64.,l);
    float opacity=max(cut(a,w+3.56),.48*exp(-abs(a-w)*.125));
    frag=vec4(col,alpha*opacity*smoothstep(-1.,8.,l));
 }else{
    float dx=mod(x-time*30.,17.)-8.5;
    float dist=length(vec2(a,dx));
    frag=vec4(mix(vec3(.079,.063,.029),light,cut(dist,3.4)),cut(dist,5.15)*alpha);
 }
}
#endif
