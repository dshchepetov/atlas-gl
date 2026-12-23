// The picture of a relief map: one ray per pixel and pass over a height field.
export const QUAD = `#version 300 es
layout(location=0) in vec2 a;out vec2 u;void main(){u=a;gl_Position=vec4(a*2.-1.,0,1);}`;
export const MAIN = K => `#version 300 es
${Object.entries(K).map(([k,v])=>`#define ${k} ${v}\n`).join('')}precision highp float;precision highp int;precision highp sampler2DArray;
in vec2 u;out vec4 o;
uniform sampler2D uH,uM,uN,uH1,uM1,uN1,uX,uT,uT1,uR;uniform sampler2DArray uC;
uniform vec4 uWd,uPt;                 // centre xy, size wh of the wide map and of the close patch
uniform vec3 uEye,uRx,uRy,uRz,uSunD,uSunC,uSky,uSky2;uniform float uSd,uT0,uFr;
uniform float uFine;uniform vec3 uLand,uEdge,uShal,uDeep,uRiv;
uniform vec4 uRa[4],uRc[4],uRo[4];uniform vec2 uRw[4];              // state: centre xy, reach, on; colour and metal; paleness, hatch, wipe sign, soft edge; wipe line
uniform float uWl[4],uTown,uStone;
uniform float uTx[16],uTz[16],uTb[16];uniform vec2 uTh;uniform vec4 uTc[16];
uniform vec4 uCp[CARDS+1],uCq[CARDS+1];uniform vec3 uCr,uCu;uniform float uLod;uniform vec4 uWk[4];
uniform vec4 uLb[LINES+1],uLs[LINES+1],uLc[LINES+1],uLt[LINES+1];        // line: bounds; head, tail, half width, kind; colour, alpha; length, gap from, gap to, -
float h12(vec2 p){vec3 q=fract(vec3(p.xyx)*.1031);q+=dot(q,q.yzx+33.33);return fract((q.x+q.y)*q.z);}
vec2 h22(vec2 p){vec3 q=fract(vec3(p.xyx)*vec3(.1031,.1030,.0973));q+=dot(q,q.yzx+33.33);return fract((q.xx+q.yz)*q.zy);}
float vn(vec2 p){vec2 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);return mix(mix(h12(i),h12(i+vec2(1,0)),f.x),mix(h12(i+vec2(0,1)),h12(i+vec2(1,1)),f.x),f.y);}
float fb(vec2 p){return vn(p)*.5+vn(p*2.03+7.)*.25+vn(p*4.1+3.)*.125+vn(p*8.3)*.0625;}
int gS=0;vec2 rnd(){gS++;return h22(gl_FragCoord.xy+vec2(uSd*17.13+float(gS)*31.7,uSd*5.71+float(gS)*11.3));}
vec2 uvw(vec2 p,vec4 R){vec2 q=(p-R.xy)/R.zw;return vec2(q.x+.5,.5-q.y);}
bool inside(vec2 p){vec2 q=abs(p-uWd.xy);return q.x<uWd.z*.5&&q.y<uWd.w*.5;}
// how much of the close patch counts here, soft at its border
float closeup(vec2 p){if(PATCH==0)return 0.;vec2 q=abs(p-uPt.xy)/(uPt.zw*.5);return smoothstep(1.,.90,max(q.x,q.y));}
vec4 txt(vec2 p){vec2 pq=abs(p-uPt.xy)/uPt.zw;vec4 t=PATCH==1&&max(pq.x,pq.y)<.498?textureLod(uT1,uvw(p,uPt),0.):textureLod(uT,uvw(p,uWd),0.);float s=t.r+t.b;if(s<.16)return vec4(0);int i=clamp(int(floor(t.g/s*17.+.5))-1,0,15);return vec4(uTx[i]>.004?t.r:0.,float(i),max(0.,t.b-.16)*1.19*min(uTx[i],1.),0);}
vec4 wallsAt(vec2 p){vec2 v=uvw(p,WALLP==1?uPt:uWd);if(v.x<0.||v.y<0.||v.x>1.||v.y>1.)return vec4(0);vec4 x=textureLod(uX,v,0.);int i=clamp(int(floor(x.g*12.75+.5))-1,0,3);return vec4(x.r*(x.g>.03?uWl[i]:0.),x.b*(x.g>.03?0.:1.),x.r*(x.g>.03?0.:uTown),x.g);}
float ground(vec2 p){float k=closeup(p),h=0.;if(k<1.)h=textureLod(uH,uvw(p,uWd),0.).r;if(k>0.)h=mix(h,textureLod(uH1,uvw(p,uPt),0.).r,k);return h;}
float H(vec2 p){if(!inside(p)){vec2 q=abs(p-uWd.xy)-uWd.zw*.5;float d=max(q.x,q.y);return d<uFr?2.6-smoothstep(uFr*.55,uFr,d)*.5-smoothstep(.5,.0,d)*.5:-9.;}
  float h=ground(p);
  if(WALLS==1){vec4 x=wallsAt(p);if(x.x>.01)h=max(h,0.)+x.x*3.3*uStone;h+=x.z*3.3*uStone;}
  vec4 t=txt(p);if(t.b>.01)h=mix(h,min(h,uTb[int(t.y+.5)]),smoothstep(.02,.6,t.b));if(t.r>.2)h=mix(h,max(h,uTz[int(t.y+.5)]),smoothstep(.22,.42,t.r));return h;}
vec3 nrm(vec2 p,float e){float a=H(p+vec2(e,0)),b=H(p-vec2(e,0)),c=H(p+vec2(0,e)),d=H(p-vec2(0,e));return normalize(vec3(b-a,d-c,2.*e));}
float march(vec3 o,vec3 d,float t0,float tmax,int n,float k){float t=t0,pt=t0;for(int i=0;i<n;i++){vec3 p=o+d*t;if(p.z>24.&&d.z>=0.)return -1.;float g=p.z-H(p.xy);if(g<.004+t*.00008){float a=pt,b=t;for(int j=0;j<7;j++){float m=.5*(a+b);vec3 q=o+d*m;if(q.z<H(q.xy))b=m;else a=m;}return b;}pt=t;float st=max(g*k,.018+t*.0009);
  if(WALLS==1?g<4.2*uStone+.6:(p.z<1.9&&p.z>-.2))st=min(st,(WALLS==1?max(.05,.24*uStone):.19)/max(length(d.xy),.35));else if(d.z<0.&&p.z>1.9)st=min(st,(p.z-1.88)/-d.z+.02);
  // names on high ground: slow down where the letters end, above a valley the next step could jump over one
  if(uTh.x>0.&&d.z<0.){if(p.z>uTh.x)st=min(st,(p.z-uTh.x)/-d.z+.02);else if(p.z>uTh.y)st=min(st,max(.19,(uTh.x-uTh.y)/60.)/max(length(d.xy),.35));}
  t+=st;if(t>tmax)return -1.;}return t;}
float shad(vec3 p,vec3 d,int n){float t=.03+.05*rnd().x;for(int i=0;i<n;i++){vec3 q=p+d*t;if(q.z>22.)break;float g=q.z-H(q.xy);if(g<0.)return 0.;t+=clamp(g*.6,.05,2.2)*(.8+.4*h12(gl_FragCoord.xy+float(i)*3.1+uSd));}return 1.;}
// painted plates, actors, flags and flames standing on the relief
vec4 standing(vec4 P,vec4 Q,vec2 v){
  if(Q.z<99.)return textureLod(uC,vec3(v.x,1.-v.y,Q.z),uLod);
  vec3 c=vec3(mod(P.w,256.),mod(floor(P.w/256.),256.),floor(P.w/65536.))/255.;
  if(Q.z<100.5){ // plain cloth on a pole
    float w=.055*sin(v.x*9.-uT0*5.)*v.x;if(abs(v.x-.07)<.022&&v.y<1.)return vec4(.20,.12,.07,1);float y=v.y+w;if(v.x>.08&&v.x<.92&&y>.54&&y<.94)return vec4(c*(.82+.30*sin(v.x*9.-uT0*5.+1.2)),1);return vec4(0);}
  vec2 q=vec2((v.x-.5)*2.,v.y);float n=fb(vec2(q.x*2.2+3.,q.y*2.4-uT0*1.9))+.5*fb(vec2(q.x*5.,q.y*5.-uT0*3.4));float f=1.15-abs(q.x)*(1.1+1.5*q.y)-q.y*1.05+(n-.72)*1.5*q.y;
  return f>.32?vec4(mix(vec3(1.,.28,.03),vec3(1.,.86,.42),smoothstep(.4,.95,f)),2.):vec4(0);}
float card(vec3 o,vec3 d,float tm,out vec4 c){float best=-1.;c=vec4(0);vec3 n=cross(uCr,uCu);float dn=dot(n,d);if(abs(dn)<1e-4)return best;for(int i=0;i<CARDS;i++){vec4 P=uCp[i],Q=uCq[i];if(Q.y<=.01)continue;float t=dot(n,P.xyz-o)/dn;if(t<.02||t>tm||(best>0.&&t>best))continue;vec3 q=o+d*t-P.xyz;vec2 v=vec2(dot(q,uCr)/Q.x+.5,dot(q,uCu)/Q.y);if(v.x<0.||v.x>1.||v.y<0.||v.y>1.)continue;vec4 s=standing(P,Q,v);if(s.a<.5)continue;best=t;c=s;}return best;}
vec3 env(vec3 d){vec3 c=mix(uSky2,uSky,smoothstep(-.1,.9,d.z));vec2 q=d.xy/max(d.z,.05);float w=smoothstep(1.25,1.05,abs(q.x+1.1))*smoothstep(.95,.75,abs(q.y-1.35));c+=vec3(1.,.93,.82)*2.6*w;float w2=smoothstep(.55,.4,abs(q.x-2.3))*smoothstep(1.7,1.45,abs(q.y+.2));c+=vec3(.62,.78,1.)*1.5*w2;c+=uSunC*.6*pow(max(dot(d,uSunD),0.),60.);return c;}
vec3 cosd(vec3 n){vec2 r=rnd();float a=6.2832*r.x,s=sqrt(r.y);vec3 t=normalize(cross(abs(n.x)<.7?vec3(1,0,0):vec3(0,1,0),n));return normalize(t*cos(a)*s+cross(n,t)*sin(a)*s+n*sqrt(1.-r.y));}
struct Mat{vec3 a;float m,r;vec3 n;};
// lines are pressed into the surface: progress, distance and kind of the nearest one
vec4 lines(vec2 p,out float dark){vec4 c=vec4(0);dark=0.;for(int i=0;i<LINES;i++){vec4 B=uLb[i];if(abs(p.x-B.x)>B.z||abs(p.y-B.y)>B.w)continue;vec4 S=uLs[i],L=uLt[i],K=uLc[i];if(K.a<=.01||S.x<=S.y)continue;
    float bd=1e9,bs=0.;vec2 a=texelFetch(uR,ivec2(0,i),0).xy;for(int j=1;j<96;j++){vec2 b=texelFetch(uR,ivec2(j,i),0).xy,e=b-a,q=p-a;float h=clamp(dot(q,e)/max(dot(e,e),1e-9),0.,1.),d=length(q-e*h);if(d<bd){bd=d;bs=(float(j-1)+h)/95.;}a=b;}
    float s=bs*L.x,hd=S.x*L.x,tl=S.y*L.x,w=S.z,k=S.w,cov=0.,fade=1.;if(s>hd+.02||s<tl-.02||bd>w*3.4)continue;if(s>L.y&&s<L.z)continue;
    float aa=.10*w+.02;
    if(k<.5){cov=smoothstep(w*.5+aa,w*.5-aa,bd);}                                                             // lane: solid inlay with moving light
    else if(k<1.5){float r=hd-s,head=w*3.2;float ww=r<head?w*1.55*(r/head):w*.5;cov=smoothstep(ww+aa,ww-aa,bd);} // arrow, shaft and head are one shape
    else if(k<2.5){cov=smoothstep(w*.62+aa,w*.62-aa,bd);}                                                      // front
    else if(k<3.5){float f=fract(s/(w*5.2));cov=smoothstep(w*.42+aa,w*.42-aa,bd)*step(f,.60);}                 // dashes
    else if(k<4.5){float f=(fract(s/(w*3.1))-.5)*w*3.1;cov=smoothstep(w*.55+aa,w*.55-aa,length(vec2(f,bd)));}  // beads
    else if(k<5.5){cov=smoothstep(w*.7+aa,w*.7-aa,bd);}                                                        // road
    else if(k<6.5){float f=(fract(s/(w*2.6))-.5)*w*2.6;float e=length(vec2(f*.62,bd));cov=smoothstep(aa,.0,abs(e-w*.42)-w*.17);} // chain
    else{float f=(fract(s/(w*4.6))-.5)*w*4.6;cov=smoothstep(w*.44+aa,w*.44-aa,length(vec2(f*.7,bd)));fade=smoothstep(0.,1.,(s-tl)/max(hd-tl,.01));}  // track of a mover
    if(k<3.&&k>.5||k<.5){float rim=smoothstep(w*(k>1.5?.98:.86)+aa,w*.5,bd);if(k>.5&&k<1.5){float r=hd-s,head=w*3.2;float ww=(r<head?w*1.55*(r/head):w*.5)+w*.20;rim=smoothstep(ww+aa,ww-aa,bd);}dark=max(dark,rim*K.a*.62);}
    if(k<.5){float g=fract(s*.045-uT0*.55);K.rgb*=1.+1.1*smoothstep(.10,.0,abs(g-.5));}
    cov*=K.a*fade;c=mix(c,vec4(K.rgb,1.),cov);c.a=max(c.a,cov);}
  return c;}
float state(int i,vec2 p,float sd){vec4 R=uRa[i];if(R.w<=0.)return 0.;float n=fb(p*.55+3.)+vn(p*2.7+3.)*.25;float torn=smoothstep(-.10,.10,sd-uRo[i].w*(n-.6));float d=length(p-R.xy),k=torn*smoothstep(.0,.35,R.z-d-2.2*(n-.5));if(uRo[i].z!=0.)k*=smoothstep(-.8,.8,(uRw[i].x-p.x)*uRo[i].z+1.2*(n-.5));return k*R.w;}
Mat mat(vec3 p,vec3 n){Mat M;M.n=n;M.m=0.;if(!inside(p.xy)){vec2 q=abs(p.xy-uWd.xy)-uWd.zw*.5;float d=max(q.x,q.y);if(d<uFr){float g=fb(vec2(p.x*.12,p.y*2.6)+(q.y>q.x?0.:9.)*vec2(1,0));if(q.x>q.y)g=fb(vec2(p.y*.12,p.x*2.6)+20.);M.a=mix(vec3(.10,.045,.022),vec3(.26,.125,.055),g);M.r=.28;if(d<.75){M.a=vec3(.92,.64,.26);M.m=1.;M.r=.24;}}else{M.a=vec3(.018,.014,.013)*(1.+fb(p.xy*.3));M.r=.5;}return M;}
  float k=closeup(p.xy);vec2 v=uvw(p.xy,uWd),v1=uvw(p.xy,uPt);
  float co=textureLod(uH,v,0.).g;vec4 m=textureLod(uM,v,0.),n2=textureLod(uN,v,0.);if(k>0.){co=mix(co,textureLod(uH1,v1,0.).g,k);m=mix(m,textureLod(uM1,v1,0.),k);n2=mix(n2,textureLod(uN1,v1,0.),k);}
  float rd=m.r*2.;vec4 sd=(vec4(m.g,m.b,n2.r,n2.g)*255.-128.)/127.*10.;
  float f0=1./uFine;float fine=vn(p.xy*9.*f0)*.5+vn(p.xy*21.*f0)*.5,br=fb(p.xy*.35*f0);
  vec4 X=WALLS==1?wallsAt(p.xy):vec4(0);vec4 t=txt(p.xy);
  bool sea=p.z<.0&&co<.25,cut=p.z<1.0&&co<.30&&!sea;
  // tiles of glass and stone: colour changes from piece to piece
  float tile=1.,grout=0.;vec2 cell=vec2(0);
  if(PAT==1){float z=1.35*uFine;vec2 q=p.xy/z;q+=1.5*vec2(vn(q*.13),vn(q*.13+5.));vec2 gr=vec2(textureLod(uH,uvw(p.xy+vec2(.5,0),uWd),0.).g-textureLod(uH,uvw(p.xy-vec2(.5,0),uWd),0.).g,textureLod(uH,uvw(p.xy+vec2(0,.5),uWd),0.).g-textureLod(uH,uvw(p.xy-vec2(0,.5),uWd),0.).g);
    float row=abs(co)<2.*z&&length(gr)>.6?1.:0.;if(row>.5){vec2 tn=normalize(vec2(-gr.y,gr.x)),an=(floor(p.xy/9.)+.5)*9.;q=vec2(dot(p.xy-an,tn)/z+40.+h12(an)*9.,co/z+90.);} // two rows of tiles follow every coast
    cell=floor(q);vec2 g=fract(q)-.5;float a=(h12(cell+7.)-.5)*(row>.5?.12:.35);g=mat2(cos(a),-sin(a),sin(a),cos(a))*g;float e=.5-max(abs(g.x),abs(g.y));grout=smoothstep(.10,.045,e+.03*h12(cell));tile=.72+.5*h12(cell);vec2 j=h22(cell)-.5;M.n=normalize(n+vec3(j*.34,0.));}
  if(sea){float q=clamp(-p.z/7.6/max(uFr>0.?1.:1.,.01),0.,1.);M.a=mix(uShal,uDeep,pow(q,.75))*(.92+.16*fine);M.r=.6;
    if(RESIN==0){float s=clamp(-(p.z+.1)/(PAT==5?6.2:PAT==1?2.4:PAT==3?1.3:1.7),0.,1.);M.a=mix(uShal,uDeep,pow(s,.7))*(.94+.12*fine);M.r=.5;
      if(PAT==1){M.a*=tile;M.a=mix(M.a,M.a.bgr*vec3(.5,1.,1.2),.25*step(.8,h12(cell+3.)));M.r=.20;}
      if(PAT==2){float w=sin(p.y*2.6*f0+1.6*sin(p.x*.8*f0+fb(p.xy*.2*f0)*6.));M.a*=1.-.14*smoothstep(.86,1.,w);}
      if(PAT==3){float e=-co;float w=abs(fract(sqrt(max(e,0.))*2.1/sqrt(uFine))-.5)*2.;float on=smoothstep(3.6,1.2,e*f0);M.a=mix(M.a,vec3(.10,.11,.12),.70*on*smoothstep(.72,.95,w));float h=abs(fract(p.y*1.05*f0+.02*vn(p.xy*2.))-.5)*2.;M.a=mix(M.a,vec3(.14,.17,.19),.34*smoothstep(1.5,5.,e*f0)*smoothstep(.70,.95,h));}
      if(PAT==4){float g=min(abs(fract(p.x/16.)-.5),abs(fract(p.y/16.)-.5));M.a=mix(M.a,vec3(.10,.16,.19),.5*smoothstep(.012,.004,.5-max(abs(fract(p.x/16.)-.5),abs(fract(p.y/16.)-.5))));}}
  }else{
    M.a=uLand*(.90+.14*fine)*(.92+.2*br);M.a=mix(M.a,M.a*vec3(1.12,1.10,1.06),smoothstep(3.,10.,p.z));M.r=.62;
    if(FIELD==1){vec2 wp=p.xy+7.*(vec2(vn(p.xy*.055),vn(p.xy*.055+9.))-.5)+2.*(vec2(vn(p.xy*.21),vn(p.xy*.21+4.))-.5);vec2 dc=floor(wp/vec2(41.,33.)+vec2(.5*mod(floor(wp.y/33.),2.),0.));float ds=h12(dc+3.),da=(ds-.5)*1.9;vec2 fs=vec2(4.2+4.6*h12(dc+8.),2.3+1.9*h12(dc+5.)); // parishes with their own direction and size of fields
      vec2 q=mat2(cos(da),-sin(da),sin(da),cos(da))*(p.xy+.9*vec2(vn(p.xy*.13),vn(p.xy*.13+5.)))/fs;q.x+=.41*floor(q.y)+.3*h12(vec2(floor(q.y),ds));vec2 c=floor(q),f=fract(q);float s=h12(c+dc*7.),e=min(min(f.x,1.-f.x)*fs.x,min(f.y,1.-f.y)*fs.y);
      vec3 fc=s<.38?vec3(.165,.185,.085):s<.60?vec3(.30,.245,.125):s<.82?vec3(.225,.21,.12):vec3(.215,.17,.105);float fr=.5+.5*sin((s>.5?q.x*fs.x:q.y*fs.y)*5.2);float wood=smoothstep(.50,.60,fb(p.xy*.085+40.));fc=mix(fc*(.90+.14*fr),vec3(.085,.110,.05)*(.7+.6*vn(p.xy*3.)),wood);e=mix(e,1.,wood);M.a=mix(vec3(.125,.145,.07),fc*(.9+.2*fine)*(.86+.28*br),smoothstep(.08,.34,e));}
    if(PAT==1){M.a*=tile*vec3(1.,.97,.92)+.10*(h22(cell+11.).xyx-.5);M.r=.34;}
    if(PAT==2){M.a*=.86+.30*fb(p.xy*.12)+.10*fine;}
    if(PAT==3){float sl=clamp(1.-dot(n,normalize(vec3(uSunD.xy,.9)))*1.02,0.,1.)*1.9;float h=abs(fract((p.x*.72+p.y*.69)*1.08*f0+.10*vn(p.xy*1.4))-.5)*2.;M.a=mix(M.a,vec3(.12,.095,.08),.78*smoothstep(1.02-sl,1.16-sl,h)*smoothstep(.10,.32,sl));float e=smoothstep(.20,.08,abs(co-.14)*f0);M.a=mix(M.a,vec3(.10,.08,.07),e*.8);}
    if(PAT==4){float z=(p.z-1.15)*2.1;float fw=.05+.10*length(n.xy);float c=smoothstep(fw,0.,abs(fract(z)-.5)-.0+0.)*0.+smoothstep(.10+fw,.02,abs(fract(z+.5)-.5));M.a=mix(M.a,vec3(.26,.17,.09),.42*c*smoothstep(1.25,1.5,p.z));M.a=mix(M.a,vec3(.16,.15,.12),.45*smoothstep(.012,.004,.5-max(abs(fract(p.x/16.)-.5),abs(fract(p.y/16.)-.5))));M.a*=.92+.16*fb(p.xy*1.7);}
    if(PAT==5){float s=floor((p.z-1.15)/.85+.35);M.a*=.80+.045*min(s,9.)+.03*h12(vec2(s,3.));M.a*=.97+.06*vn(p.xy*vec2(26.,5.));M.r=.8;}
    if(cut&&PAT!=3){M.a=uEdge;M.r=.5;}
    float w=0.;int at=0;for(int i=0;i<REALMS;i++){if(uRa[i].w<=0.||sd[i]<-2.5)continue;float q=state(i,p.xy,sd[i]);if(uRo[i].y>.5)q*=step(.42,fract((p.x+p.y)*.19*f0));if(q>w||q>.5){w=q;at=i;}}
    if(REALMS>0&&w>.01){vec4 C=uRc[at];float pale=uRo[at].x;Mat A=M;A.m=C.a;
      if(PAT<=1){float k=C.a;vec2 q=p.xy*1.15*f0;vec2 lf=PAT==1?cell:floor(q+.35*vec2(vn(q*.7),vn(q*.7+9.)));float s=h12(lf);vec2 j=(vec2(vn(p.xy*5.*f0),vn(p.yx*5.*f0+4.))-.5)*.16+(h22(lf)-.5)*(PAT==1?.30:.05);
        A.a=mix(C.rgb*(.80+.35*fine)*(.85+.3*br)*(PAT==1?tile:1.),C.rgb*(.86+.22*s),k);A.r=mix(.30,.235+.13*s+.10*fine,k);if(k>.5)A.n=normalize(n+vec3(j,0.));}
      else{ // washes of colour on paper keep the drawing under them
        A.m=0.;vec3 c=C.a>.5?C.rgb*vec3(.80,.66,.42):C.rgb;c=mix(c,vec3(1.),.10);A.a=PAT==5?c*1.12*(M.a/max(uLand,.05)):M.a*mix(vec3(1.),c*2.1,.80);float e=smoothstep(1.5*uFine,.1,abs(sd[at]));if(PAT!=5)A.a*=1.-.34*e*step(0.,sd[at]);A.r=.6;}
      A.a=mix(A.a,M.a,pale);A.m*=1.-pale;
      if(w>.5)M=A;else if(PAT>=2)M.a=mix(M.a,A.a,w);}
    if(PAT==1){M.a=mix(M.a,vec3(.10,.07,.055),grout*.85);M.m*=1.-grout;M.r=mix(M.r,.7,grout);}
    if(rd<.26&&co>.10&&X.w<.03){float q=smoothstep(.24,.17,rd);M.a=mix(M.a,uRiv,q);M.m*=1.-q;M.r=mix(M.r,.12,q*(PAT==0?1.:0.));}
  }
  if(sea&&PAT==1){M.a=mix(M.a,vec3(.05,.05,.06),grout*.8);M.r=mix(M.r,.7,grout);}
  if(X.x>.02){M.a=vec3(.60,.48,.33)*(.9+.2*fine);M.m=0.;M.r=.55;if(fract(p.z*1.55/uStone)<.16&&n.z<.6)M.a=vec3(.36,.11,.055);M.n=n;}
  else if(X.z>.02){float s=floor(X.y*5.1+.5);M.m=0.;M.r=.6;M.n=n;M.a=n.z>.6?(s<1.5?vec3(.50,.12,.055):s<2.5?vec3(.60,.19,.085):s<3.5?vec3(.42,.09,.045):vec3(.56,.15,.065)):vec3(.62,.52,.38);}
  if(t.b>.01&&uTc[int(t.y+.5)].r>.4){float q=.80*smoothstep(.0,.8,t.b);M.a*=1.-q;M.m*=1.-q;}
  if(t.r>.3&&p.z>min(ground(p.xy),uTb[int(t.y+.5)])+.03){int i=int(t.y+.5);M.a=uTc[i].rgb;M.m=uTc[i].a;M.r=.32;M.n=n;}
  return M;}
vec3 F0(Mat M){return mix(vec3(.04),M.a,M.m);}
float D(float nh,float r){float a=r*r;a*=a;float d=nh*nh*(a-1.)+1.;return a/(3.1416*d*d);}
vec3 ggx(vec3 N,vec3 V,float r){vec2 q=rnd();float a=r*r,ph=6.2832*q.x,ct=sqrt((1.-q.y)/(1.+(a*a-1.)*q.y)),st=sqrt(max(0.,1.-ct*ct));vec3 t=normalize(cross(abs(N.x)<.7?vec3(1,0,0):vec3(0,1,0),N));return reflect(-V,normalize(t*cos(ph)*st+cross(N,t)*sin(ph)*st+N*ct));}
vec3 cheap(vec3 p,vec3 d){vec3 n=nrm(p.xy,.12),a=vec3(.10,.05,.03);if(inside(p.xy)){vec2 v=uvw(p.xy,uWd);float co=textureLod(uH,v,0.).g;
    if(p.z<0.&&co<.25)a=mix(uShal,uDeep,clamp(-p.z/(RESIN==1?7.6:2.),0.,1.));
    else{a=p.z<1.?uEdge:uLand;if(REALMS>0){vec4 m=textureLod(uM,v,0.),n2=REALMS>2?textureLod(uN,v,0.):vec4(0);vec4 sd=(vec4(m.g,m.b,n2.r,n2.g)*255.-128.)/12.7;for(int i=0;i<REALMS;i++)if(uRa[i].w>0.&&sd[i]>0.&&length(p.xy-uRa[i].xy)<uRa[i].z&&(uRo[i].z==0.||(uRw[i].x-p.x)*uRo[i].z>0.))a=uRc[i].rgb;}}}
  float s=max(dot(n,uSunD),0.);return a*(uSunC*s*.72+uSky*.55*(.5+.5*n.z));}
vec3 paint(vec4 c){return c.a>1.5?c.rgb*c.rgb*5.:pow(c.rgb,vec3(2.2))*.7;}
vec3 trace2(vec3 p,vec3 d,float mx,int n){vec4 cc;float tc=card(p,d,mx,cc);float t=march(p,d,.05,mx,n,.62);if(tc>0.&&(t<0.||tc<t))return paint(cc);if(t<0.)return env(d);return cheap(p+d*t,d);}
bool shade(vec3 q,vec3 L){vec4 c;return CARDS>0&&card(q,L,40.,c)>0.&&c.a<1.5;}
vec3 lit(vec3 p,vec3 V,Mat M){vec3 N=M.n;if(dot(N,V)<.02)N=normalize(N+V*(.04-dot(N,V)));vec2 r=rnd();float a=6.2832*r.x,s=sqrt(r.y)*.055;vec3 tx=normalize(cross(uSunD,vec3(0,0,1))),L=normalize(uSunD+tx*cos(a)*s+cross(uSunD,tx)*sin(a)*s);vec3 q=p+N*.03;
  float nl=max(dot(N,L),0.);float sh=0.;if(nl>0.){sh=shad(q,L,40);if(sh>0.&&shade(q,L))sh=0.;}
  vec3 F=F0(M);vec3 Hh=normalize(L+V);vec3 c=(1.-M.m)*M.a*uSunC*nl*sh+F*uSunC*nl*sh*min(D(max(dot(N,Hh),0.),max(M.r,.16)),12.)*.25;
  vec3 b=cosd(N);if(M.m<.5)c+=M.a*trace2(q,b,26.,18);
  vec3 R=ggx(N,V,M.r);if(dot(R,N)>0.){vec3 fr=F+(1.-F)*pow(1.-max(dot(N,V),0.),5.)*(1.-M.r);float w=max(fr.r,max(fr.g,fr.b));if(w>.02)c+=fr*trace2(q,R,24.,16);}
  return c;}
void main(){vec3 d=normalize(uRz+uRx*(u.x*2.-1.)+uRy*(u.y*2.-1.));vec3 V=-d;float t0=max((22.-uEye.z)/min(d.z,-1e-4),0.);vec4 cc=vec4(0);float t=march(uEye,d,t0,t0+4000.,190,.60);bool sky=t<0.;if(sky)t=t0+4000.;float tc=CARDS>0?card(uEye,d,t+.6,cc):-1.;
  if(tc>0.&&tc<t+.02){if(cc.a>1.5){o=vec4(paint(cc),1);return;}vec3 p=uEye+d*tc;vec3 a=pow(cc.rgb,vec3(2.2));float sh=shad(p+V*.06,uSunD,16);o=vec4(a*(uSunC*(.22+.30*sh)+uSky*.62),1);return;}
  float tz=-uEye.z/d.z;vec3 z=uEye+d*tz;bool wet=RESIN==1&&d.z<0.&&tz<t&&inside(z.xy);
  if(!wet&&sky){o=vec4(vec3(.012,.010,.010),1);return;}
  float foam=0.;vec3 N=vec3(0,0,1);vec2 rp=vec2(0);
  if(wet){vec2 zf=z.xy/uFine;rp=vec2(vn(zf*.30+uT0*.12),vn(zf*.30+31.-uT0*.10))-.5;rp+=.5*(vec2(vn(zf*1.1-uT0*.25),vn(zf*1.1+17.+uT0*.22))-.5);}
  vec2 wq=wet?z.xy:(uEye+d*t).xy;
  for(int i=0;i<WAKES;i++){vec4 W=uWk[i];if(W.w<=0.)continue;vec2 r=wq-W.xy,dir=vec2(cos(W.z),sin(W.z));float al=-dot(r,dir),sd=abs(dot(r,vec2(-dir.y,dir.x)));if(al>-.2&&al<9.*W.w){float ed=abs(sd-al*.20-.25);float f=exp(-ed*ed*(30./(1.+al*.6)))*exp(-al*.38)*smoothstep(-.2,.5,al)*W.w*(.6+.6*vn(wq*5.));foam+=f*.55+exp(-sd*sd*9.)*exp(-al*.55)*.42*W.w*vn(wq*7.+uT0);rp+=dir*sin(al*6.-uT0*5.)*6.*f;}}
  N=normalize(vec3(rp*.016,1.));
  float s=0.;vec3 p=uEye+d*t;if(wet){vec3 T=refract(d,N,1./1.36);s=march(z,T,.01,30.,40,.6);if(s<0.)s=8.;p=z+T*s;}
  vec3 n=nrm(p.xy,wet?.10:clamp(t*.00045,.03,.14));Mat M=mat(p,n);
  float dk=0.;vec4 l=vec4(0);if(LINES>0)l=lines(wq,dk);
  if(wet){float fr=.035+.965*pow(1.-max(dot(N,V),0.),5.);vec3 rf=trace2(z+vec3(0,0,.02),reflect(d,N),40.,26);
    vec3 q=p+n*.03;float nl=max(dot(n,uSunD),0.);float sh=nl>0.?shad(q,uSunD,26):0.;if(sh>0.&&shade(q,uSunD))sh=0.;float ao=march(q,cosd(n),.05,7.,9,.7)<0.?1.:.25;
    vec3 w=M.a*(uSunC*nl*sh+uSky*1.05*ao);w*=exp(-vec3(.115,.040,.030)*s*1.25);vec3 col=mix(w,rf,fr)+foam*vec3(.85,.93,.95)*(.35+.45*uSunC.g);
    if(LINES>0){vec3 lt=uSunC*uSunD.z*shad(z+vec3(0,0,.03),uSunD,24)+uSky*.8;col*=1.-dk*.8;col=mix(col,l.rgb*lt,l.a);}
    o=vec4(col,1);return;}
  if(LINES>0&&txt(p.xy).r<.3){M.a*=1.-dk;M.a=mix(M.a,l.rgb,l.a);M.m*=(1.-dk)*(1.-l.a);M.r=mix(M.r,.34,l.a);}
  if(p.z<0.)M.a=mix(M.a,PAT==3?vec3(.12):vec3(.86,.88,.86),clamp(foam*1.5,0.,.85));
  o=vec4(lit(p,V,M),1);}`;
export const COPY = `#version 300 es
precision highp float;in vec2 u;out vec4 o;uniform sampler2D t;uniform float k;void main(){vec3 c=texture(t,u).rgb;if(!(c.r<1e6&&c.g<1e6&&c.b<1e6))c=vec3(0);o=vec4(min(c,vec3(12.))*k,1);}`;
export const BLUR = `#version 300 es
precision highp float;in vec2 u;out vec4 o;uniform sampler2D t;uniform vec2 d;uniform float th;void main(){vec3 s=vec3(0);float w=0.;for(int i=-14;i<=14;i++){float g=exp(-float(i*i)/70.);vec3 c=texture(t,u+d*float(i)).rgb;if(th>0.)c=c*smoothstep(th,th*2.4,max(c.r,max(c.g,c.b)));s+=c*g;w+=g;}o=vec4(s/w,1);}`;
export const POST = `#version 300 es
precision highp float;in vec2 u;out vec4 o;uniform sampler2D t,b;uniform float ex,sd,sat,bl;
float h(vec2 p){vec3 q=fract(vec3(p.xyx)*.1031);q+=dot(q,q.yzx+33.33);return fract((q.x+q.y)*q.z);}
vec3 aces(vec3 v){const mat3 A=mat3(.59719,.07600,.02840,.35458,.90834,.13383,.04823,.01566,.83777);const mat3 B=mat3(1.60475,-.10208,-.00327,-.53108,1.10813,-.07276,-.07367,-.00605,1.07602);v=A*v;v=(v*(v+.0245786)-.000090537)/(v*(.983729*v+.4329510)+.238081);v=clamp(B*v,0.,1.);float l=dot(v,vec3(.2126,.7152,.0722));v=max(l+(v-l)*sat,0.);return pow(v,vec3(1./2.2));}
void main(){vec3 c=texture(t,u).rgb*ex+texture(b,u).rgb*ex*bl;c=aces(c);vec2 q=(u-.5)*vec2(1.,.8);c*=1.-.34*pow(dot(q,q)*2.6,1.5);c+=(h(gl_FragCoord.xy+sd)-.5)*.012;o=vec4(clamp(c,0.,1.),1);}`;
