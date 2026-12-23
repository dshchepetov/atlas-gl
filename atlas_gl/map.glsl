uniform mat4 vp;
uniform vec2 capital;
uniform float snowLine;
layout(binding=7) uniform sampler2DArray pbr;
layout(binding=8) uniform sampler3D field;
layout(binding=9) uniform sampler2D radiance;
layout(binding=11) uniform sampler2D current;
layout(binding=12) uniform sampler2D localTopo;
uniform vec2 patchCenter,extraRealms;
uniform vec4 supplyMasks;
uniform vec4 hatchMasks, wipeAt, wipeSign;
uniform float patchScale;
uniform vec3 sun,eye;
uniform float time,region,advance,after,focus,control,highlight,fight;
uniform vec2 boat,heading;
layout(binding=0) uniform sampler2D topo;
layout(binding=1) uniform sampler2D detail;
layout(binding=2) uniform sampler2D areas;
layout(binding=3) uniform sampler2DShadow shadows;
uniform mat4 light;
vec2 coord(vec2 p){return (p/3072.+.5)*(3071./3072.)+.5/3072.;}
#ifdef VERTEX
out vec3 w;
void main(){
    int n=1792;
    int x=gl_VertexID%n,y=gl_VertexID/n;
    vec2 p=vec2(x,y)*(3072./float(n-1))-1536.;
    float z=textureLod(topo,coord(p),0.).x;
    float water=1.-smoothstep(-6.,1.,textureLod(topo,coord(p),0.).y);
    float wave=.16*sin(dot(p,vec2(.21,.6))-time*2.7)+.09*sin(dot(p,vec2(.67,-.37))-time*2.15);
    w=vec3(p,max(.01,z)+wave*water);
    gl_Position=vp*vec4(w,1.);
}
#else
in vec3 w;
out vec4 color;
float sat(float v){return clamp(v,0.,1.);}
float ramp(float a,float b,float x){float k=sat((x-a)/(b-a));return k*k*(3.-2.*k);}
float h(vec2 p){return texture(topo,coord(p)).x;}
float r(vec2 p){return textureLod(detail,fract(p*.0031+.14),0.).w;}
float shimmer(vec2 p){
    vec2 z=mat2(.84,-.54,.54,.84)*p;
    vec3 adv=vec3(z*vec2(.010,.022)+vec2(.003,.019)*time,.0067*time);
    return 2.4*(textureLod(field,adv*.42,.23).x-.5)+1.4*(textureLod(field,adv,1.).x-.5);

}
float shadow(vec3 p){
    vec3 loc=(light*vec4(p,1.)).xyz*.5+.5;
    loc.z-=.000049;
    return texture(shadows,loc);
}
float noise3(vec3 p){return textureLod(field,p,0.).x;}
float clouds(vec2 p) {
    return noise3(vec3(p*.00093-vec2(time*.0028,0.),.49))+.28*noise3(vec3(.0023*p,time*.002));
}
float D(float nh,float a) {
    float q=nh*nh*(a*a-1.)+1.;
    return a*a/max(.001,3.14159*q*q);
}
vec3 substrate(float layer,vec2 p,vec3 v,out vec3 perturb,out float rough) {
    vec2 uv=mat2(.866,.5,-.5,.866)*p/57.;
    vec4 nd=texture(pbr,vec3(uv,layer+1.));
    uv-=(nd.a-.48)*.018*v.xy/max(v.z,.29);
    vec4 m=texture(pbr,vec3(uv,layer));
    perturb=normalize(nd.rgb*2.-1.);
    rough=clamp(m.a,.37,.98);
    return m.rgb*(.85+.28*nd.a);
}
vec3 reflected(vec3 origin,vec3 ray){
    vec3 sky=mix(vec3(.42,.66,.82),vec3(.99,.88,.68),smoothstep(.64,.99,clouds(origin.xy+ray.xy*160.)));
    float t=.8;
    for(int k=0;k<32;k++){
        vec3 q=origin+t*ray;
        vec4 topoHit=textureLod(topo,coord(q.xy),0.);
        if(q.z<topoHit.x+topoHit.w*1.6 && topoHit.y>.7){
            vec3 tree=mix(vec3(.46,.36,.19),vec3(.065,.14,.088),topoHit.w);
            return mix(tree,sky,smoothstep(12.,113.,t)*.64);
        }
        t=1.145*t+.25;
        if(q.z>70.) break;
    }
    return sky;
}
void main(){
    vec2 p=w.xy;
    vec2 st=coord(p);
    vec4 A=texture(topo,st),B=texture(detail,st);
    vec2 patchPoint=(p-patchCenter)*patchScale;
    float lod=(1.-smoothstep(1020.,1490.,max(abs(patchPoint.x),abs(patchPoint.y))))
               *(1.-smoothstep(340.,1030.,focus))*step(1.,patchScale);
    vec4 nearField=vec4(0.);
    if(lod>0.){
        nearField=textureLod(localTopo,coord(patchPoint),0.);
        A.y=mix(A.y,nearField.y,lod);
    }
    float unit=mix(1.,1./max(1.,patchScale),lod);
    float coast=A.y;
    vec3 view=normalize(eye-w);
    vec2 d=vec2(1.27,0.);
    vec2 dh=vec2(h(p+d)-h(p-d),h(p+d.yx)-h(p-d.yx))/2.54;
    dh=mix(dh,clamp(nearField.zw*2.7,vec2(-1.8),vec2(1.8)),lod*.86);
    float grading=smoothstep(.0,19.,coast);
    vec3 n=normalize(vec3(-dh*mix(.30,1.,max(grading,lod)),1.));
    vec3 ng=n,vg,vr,vs;
    float rg,rr,rs;
    vec3 g=substrate(0.,p,view,vg,rg),stone=substrate(2.,p,view,vr,rr),ice=substrate(4.,p,view,vs,rs);
    float cliff=smoothstep(.15,.55,1.-ng.z+.049*B.y)*grading;
    float frost=smoothstep(snowLine-3.,snowLine+3.,A.x+B.y*2.-cliff*5.)*grading;
    vec3 local=mix(mix(vg,vr,cliff),vs,frost);
    vec3 fineNormal;float fineRough;
    vec3 grit=substrate(0.,p*5.7,view,fineNormal,fineRough);
    local.xy+=fineNormal.xy*lod*.77;
    g=mix(g,grit,lod*.44);
    float rough=mix(mix(rg,rr,cliff),rs,frost);
    n=normalize(n+vec3(local.xy*(.33+.25*cliff),0.));
    float nd=sat(dot(n,sun));
    float cloud=.56*r(p*.012-time*.004)+.38*r(p*.004);
    float illum=1.-.33*smoothstep(.59,.96,clouds(p+sun.xy*92.));
    float ao=1.+B.x;
    float diffuse=mix(.32,1.,1.-A.z)*nd;
    float shade=shadow(w+n*.22);
    float forest=A.w;
    float grain=B.w*.062+B.z*.052;
    float gold=smoothstep(-1.,1.3,B.y+.09*B.z);
    vec3 grass=mix(vec3(.361,.415,.315),vec3(.72,.58,.366),gold);
    grass=mix(grass,vec3(.18,.305,.236),forest*.85);
    grass=mix(grass,vec3(.66,.62,.516),sat((A.x-30.)/19.)*.8);
    grass=mix(vec3(.603,.513,.396),grass,smoothstep(1.,6.,coast));
    float contour=abs(fract(A.x*.18)-.5);
    float line=1.-smoothstep(.0,max(.017,.84*fwidth(A.x*.18)),contour);
    grass*=1.-line*.096*grading;
    float paper=r(p*.51);
    grass*=clamp(1.+grain*.60+paper*.037,.65,1.35);
    float luma=dot(g,vec3(.26,.64,.10));
    grass*=.79+.41*luma;
    grass=mix(grass,stone*vec3(1.,.959,.86),.70*cliff);
    grass=mix(grass,ice*vec3(1.,1.,1.05),frost);
    vec4 bound=texture(areas,st);
    float e=length((p-capital)*vec2(.91,1.14))+B.y*7.;
    float radius=after*300.;
    float capture=1.-smoothstep(radius-13.,radius+12.,e);
    vec3 wine=mix(vec3(.95,.595,.157),vec3(.76,.178,.085),capture);
    vec3 blue=vec3(.174,.43,.613);
    // Productive hinterlands have no hard administrative rim or conquest wave.
    vec4 activeArea=vec4(region,advance,extraRealms);
    vec4 political=activeArea*(vec4(1.)-supplyMasks);
    if(any(notEqual(wipeSign,vec4(0.)))){
        vec4 cut=smoothstep(vec4(-6.),vec4(6.),(wipeAt-p.x)*wipeSign);
        political*=mix(vec4(1.),cut,abs(wipeSign));
    }
    vec4 supply=supplyMasks*activeArea*smoothstep(vec4(0.),vec4(19.),bound);
    float grainBelt=max(max(supply.x,supply.y),max(supply.z,supply.w));
    float zone=political.x*smoothstep(-3.,14.,bound.x);
    float north=political.y*smoothstep(-3.,13.,bound.y);
    grass=mix(grass,wine*(.81+.35*gold),zone*.57);
    grass=mix(grass,blue*(.81+.39*gold),north*.68);
    grass=mix(grass,vec3(.234,.602,.442)*(.8+.34*gold),extraRealms.x*smoothstep(-3.,14.,bound.z)*.73);
    grass=mix(grass,vec3(.77,.24,.31)*(.8+.34*gold),extraRealms.y*smoothstep(-3.,14.,bound.w)*.67);
    vec4 gi=textureLod(radiance,st,.48);
    vec3 hf=normalize(view+sun);
    float spec=D(sat(dot(n,hf)),rough*rough)*nd*.034/(.35+.65*max(dot(view,n),0.));
    vec3 direct=vec3(1.48,1.10,.718)*nd*gi.a*shade*illum;
    vec3 energy=gi.rgb+direct;
    vec3 res=sqrt(max(vec3(0.),grass*grass*energy+direct*spec*.38));
    res*=vec3(1.04,1.015,.991)*clamp(ao,.83,1.14);
    res+=vec3(.023,.026,.03);
    if(any(greaterThan(hatchMasks,vec4(0.)))){
        // World-space lines stay with the land while the camera is moving.
        float phase=(p.x-p.y)/24.;
        float aa=clamp(fwidth(phase)*.55,.006,.12);
        float stroke=1.-smoothstep(.115-aa,.115+aa,abs(fract(phase)-.5));
        float mask=dot(political*hatchMasks,smoothstep(vec4(.7),vec4(4.),bound));
        res=mix(res,vec3(.95,.83,.57),.63*stroke*min(1.,mask));
    }
    float burn=fight*exp(-dot(p-capital,p-capital)/5800.)*(.92+.10*sin(time*13.8)+.065*sin(time*29.57));
    res+=vec3(.48,.169,.018)*burn;
    vec3 rim=mix(vec3(1.,.795,.364),vec3(1.,.294,.134),capture);
    float a=abs(bound.x),b=abs(bound.y);
    res=mix(res,rim,region*(1.-smoothstep(.15,1.72,a))*.89);
    res=mix(res,vec3(.476,.837,.97),advance*(1.-smoothstep(.16,1.56,b))*.93);
    res+=.22*exp(-a*.16)*rim*region+.21*exp(-b*.14)*vec3(.38,.57,.97)*advance;
    vec2 border=(1.-smoothstep(vec2(.15),vec2(1.75),abs(bound.zw)))*extraRealms;
    res=mix(res,vec3(.64,1.,.844),border.x*.92);
    res=mix(res,vec3(1.,.662,.46),border.y*.92);
    if(after>0.&&after<1.)res+=vec3(.93,.46,.16)*zone*exp(-.009*pow(e-radius,2.))*.66;
    if(coast<3.6){
        float depth=-coast;
        depth/=mix(1.,max(.14,unit),lod);
        vec2 flow=textureLod(current,st,0.).xy;
        float speed=length(flow);
        vec2 adv=p-flow*mod(time,4.)*2.4;
        vec2 adv2=p-flow*mod(time+2.,4.)*2.4;
        float slide=abs(mod(time,4.)*.5-1.);
        float rip=mix(shimmer(adv),shimmer(adv2),slide);
        rip+=lod*.42*shimmer(p*6.4+flow*time);
        vec2 gradient=vec2(0.);
        for(int i=0;i<5;i++){
            float a=float(i)*2.276+1.3;
            vec2 dir=vec2(cos(a),sin(a));
            float k=.24*exp2(.78*float(i));
            gradient+=dir*(.083-.011*float(i))*cos(dot(dir,p)*k-time*sqrt(k*9.8)+rip*.97+noise3(vec3(p*.002,float(i)*.097))*13.);
        }
        gradient+=vec2(.072*rip,.06*shimmer(p+13.));
        vec3 nw=normalize(vec3(gradient,1.));
        vec3 refl=reflected(vec3(p,.45),reflect(-view,nw));
        float fr=.047+.47*pow(1.-sat(dot(view,nw)),3.);
        vec3 sea=mix(vec3(.056,.352,.405),vec3(.017,.109,.177),smoothstep(-.4,28.,depth));
        sea=mix(sea,vec3(.013,.072,.126),smoothstep(29.,153.,depth+cloud*16.));
        sea*=.74+.28*illum+.16*rip;
        float foam=noise3(vec3(p*vec2(.007,.032)+time*vec2(.007,.028),.03*time));
        sea+=vec3(.53,.87,.94)*(.058*(foam-.5)+.195*smoothstep(.71,.95,foam)*exp(-depth*.05));
        sea=mix(sea,refl,fr+.063);
        float glint=pow(sat(dot(hf,nw)),132.);
        sea+=vec3(1.,.82,.52)*(.59*glint+.22*pow(sat(rip+.095),7.));
        float wash=sin(2.78*depth-time*1.68+3.1*rip);
        sea+=vec3(.52,.77,.78)*(.11+.094*wash)*exp(-depth*.43);
        sea+=vec3(.74,.97,1.)*speed*.29*smoothstep(.43,.88,rip);
        sea*=.83+.17*gi.a;
        vec2 delta=p-boat;
        float side=abs(dot(vec2(-heading.y,heading.x),delta));
        float along=-dot(heading,delta);
        float white=exp(-abs(side-max(2.,along*.22)-rip)*.97)*smoothstep(0.,13.,along)*(1.-smoothstep(21.,103.,along));
        sea+=vec3(.81,.914,.92)*white*(.64+rip*.30);
        sea+=vec3(.916,.727,.407)*.28*exp(-.65*abs(depth))*(1.+.26*rip);
        float edge=max(.68*fwidth(coast),unit*.72);
        res=mix(sea,res,smoothstep(-edge,edge,coast));
    }
    res+=.112*vec3(1.,.768,.421)*exp(-dot(p-capital,p-capital)/23269.)*highlight;
    float m=smoothstep(focus*.88,focus*1.68,distance(eye,w));
    float haze=m*clamp(.19+.057*cloud+.05*B.y,.08,.28);
    color=vec4(mix(res,vec3(.721,.737,.741),haze),1.);
}
#endif
