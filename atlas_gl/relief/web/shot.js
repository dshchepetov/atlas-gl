// What stands on the map at time t. Reads only the compiled scene, knows nothing about any one film.
export const cl=(x,a=0,b=1)=>Math.min(b,Math.max(a,x)),mix=(a,b,t)=>a+(b-a)*t;
export const ss=(a,b,t)=>{const q=cl((t-a)/Math.max(b-a,1e-6));return q*q*(3-2*q)};
const back=(a,b,t)=>{if(t<=a)return 0;const x=cl((t-a)/(b-a))-1;return 1+2.2*x*x*x+1.2*x*x},ln=(a,b,t)=>cl((t-a)/Math.max(b-a,1e-6));
// the same formula as camera() in scene.py
export function camera(K,t){let i=0;while(i<K.length-2&&t>K[i+1][0])i++;const a=K[i],b=K[Math.min(i+1,K.length-1)];if(a===b)return a.slice(1);
  const p=i?K[i-1]:a,q=i+2<K.length?K[i+2]:b,h=b[0]-a[0],u=cl((t-a[0])/h),u2=u*u,u3=u2*u;
  return[1,2,3,4,5].map(k=>{const g=k===3?Math.log:v=>v,A=g(a[k]),B=g(b[k]),d=(B-A)/h,d0=i?(A-g(p[k]))/(a[0]-p[0]):0,d1=i+2<K.length?(g(q[k])-B)/(q[0]-b[0]):0,s0=i&&d*d0>0?2*d*d0/(d+d0):0,s1=d*d1>0?2*d*d1/(d+d1):0;
    const y=(2*u3-3*u2+1)*A+(u3-2*u2+u)*h*s0+(3*u2-2*u3)*B+(u3-u2)*h*s1;return k===3?Math.exp(y):y})}
// eye and axes. Shared by the ray marcher and by the paper notes that follow a place on the map
export function view(S,t){const[x,y,span,tilt,yaw]=camera(S.camera,t),el=tilt*Math.PI/180,ya=yaw*Math.PI/180,as=S.size[0]/S.size[1],dist=span/(2*S.ty*as),se=Math.sin(el),ce=Math.cos(el),sy=Math.sin(ya),cy=Math.cos(ya);
  return{span,dist,as,ty:S.ty,eye:[x+dist*sy*se,y-dist*cy*se,1+dist*ce],f:[-sy*se,cy*se,-ce],r:[cy,sy,0],u:[-sy*ce,cy*ce,se]}}
export function project(S,t,p){const v=view(S,t),d=p.map((q,i)=>q-v.eye[i]),dot=a=>a[0]*d[0]+a[1]*d[1]+a[2]*d[2],w=Math.max(dot(v.f),1e-3);return[(1+dot(v.r)/(w*v.ty*v.as))*S.size[0]/2,(1-dot(v.u)/(w*v.ty))*S.size[1]/2]}
const gone=(S,e,t,d=.3)=>e.end>=S.seconds-.05?1:1-ss(e.end-d,e.end,t);
const shown=(S,e,t,d=.55)=>t<e.start||t>e.end&&e.end<S.seconds-.05?0:(e.start<=.02?1:back(e.start,e.start+d,t))*gone(S,e,t);
function travel(r,t){let a=ss(r.depart,r.land,t);if(r.withdraw){const[s,e,p]=r.withdraw;a*=1-(1-p)*ss(s,e,t)}return a}
const KIND={lane:0,arrow:1,front:2,dash:3,border:3,dots:4,street:5,chain:6,trail:7};
const pack=c=>{const q=c.map(v=>Math.round(cl(v)*255));return q[0]+q[1]*256+q[2]*65536};
export function state(S,t){const o={ra:[],rc:[],ro:[],rw:[],tx:[],tz:[],tb:[],tc:[],cp:[],cq:[],wk:[],wl:[0,0,0,0],lb:[],ls:[],lc:[],lt:[]};
  const slot=[0,1,2,3].map(i=>S.realms.find(r=>r.slot===i));
  for(const r of slot){if(!r||t<r.start||t>r.end&&r.end<S.seconds-.05){o.ra.push(0,0,0,0);o.rc.push(0,0,0,0);o.ro.push(0,0,0,1);o.rw.push(0,0);continue}
    let reach=r.start<=.02?1e4:Math.pow(ln(r.start,r.start+r.seconds,t),1.3)*(r.far+2),line=0,sign=0;
    if(r.wipe){const[k,a,b,w,e]=r.wipe;line=mix(w,e,ss(a,b,t));sign=k==='enter'?1:-1;reach=1e4}
    if(r.end<S.seconds-.05&&!(r.wipe&&r.wipe[0]==='leave'))reach=Math.min(reach,(1-ss(r.end-.7,r.end,t))*(r.far+2));
    const pale={control:0,alliance:.12,claim:.42,influence:.48,supply:.35}[r.meaning]||0;
    o.ra.push(...r.at,reach,1);o.rc.push(...r.paint);o.ro.push(pale,r.hatch?1:0,sign,r.meaning==='influence'||r.meaning==='supply'?2.2:.5);o.rw.push(line,0)}
  S.labels.forEach(l=>{const k=shown(S,l,t,.6);o.tx.push(cl(k));o.tz.push(mix(l.low-.25,l.z+l.rise,k)); o.tb.push(l.z);o.tc.push(...l.tone)});while(o.tx.length<16){o.tx.push(0);o.tz.push(0);o.tb.push(0);o.tc.push(0,0,0,0)}
  const high=S.labels.map((l,i)=>l.z>.4&&o.tx[i]>.004?o.tz[i]:0).filter(z=>z>0);o.th=high.length?[Math.max(...high)+.05,Math.min(...high)-1.3]:[0,0];
  const span=camera(S.camera,t)[2];
  // lines
  const heads=S.ribbons.map((r,i)=>{const a=travel(r,t);let head=r.ready?1:a,tail=0,al=ss(r.start,r.start+.18,t)*gone(S,r,t,.35),g0=0,g1=0;
    if(t<r.start||t>r.end&&r.end<S.seconds-.05)al=0;
    if(r.kind==='trail'){tail=Math.max(0,a-Math.min(.5,46/r.length));al*=.85*(1-ss(r.land,r.land+.9,t));}
    const cut=r.kind==='chain'?r.release:r.break;
    if(cut!==undefined&&t>cut){const k=r.kind==='chain'?ss(cut,r.sunk||cut+.7,t):ss(cut,cut+.68,t),half=k*(r.kind==='chain'?.62:Math.min(.16,14/r.length)),m=r.split;g0=(m-half)*r.length;g1=(m+half)*r.length}
    o.lb.push(...r.box);o.ls.push(head,tail,r.width*Math.pow(span/r.span,.7),KIND[r.kind]);o.lc.push(...r.paint.slice(0,3),al);o.lt.push(r.length,g0,g1,0);return a});
  // plates and actors
  const put=(x,y,z,w,h,layer,extra)=>{if(h>.03){o.cp.push(x,y,z,extra||0);o.cq.push(w,h,layer,1)}};
  for(const c of S.cards){let k=shown(S,c,t,c.kind==='mover'?.35:.55);if(k<=.01)continue;let x=c.x,y=c.y,z=c.z;const s=c.size*Math.pow(span/c.span,.35)*k;
    if(c.kind==='mover'){const r=S.ribbons[c.path],P=r.points,a=heads[c.path]*(P.length-1),j=Math.min(Math.floor(a),P.length-2),f=a-j,A=P[j],B=P[j+1];x=mix(A[0],B[0],f);y=mix(A[1],B[1],f);z=mix(A[2],B[2],f);
      const d=.02,run=Math.abs(travel(r,t+d)-travel(r,t-d))/(2*d)*r.length,going=cl(run/6);
      if(c.ship){z=(S.look.resin?0:z)+.02*s*Math.sin(t*2.1+c.path)-.03*s;const L=P[Math.max(0,j-2)],R=P[Math.min(P.length-1,j+3)],back=travel(r,t+d)<travel(r,t-d)?Math.PI:0;if(o.wk.length<16)o.wk.push(x,y,Math.atan2(R[1]-L[1],R[0]-L[0])+back,going*cl(s/8,.25,1.1))}
      else z+=Math.abs(Math.sin(t*7.5+c.path*1.7))*.022*s*going}
    put(x,y,z,s,s*c.k,c.image);
    if(c.flag){const f=c.flag,q=s*.62,v=S.view(t),done=f.at>=0?ss(f.at-.02,f.at+.02,t):1,dip=f.at>=0?1-.9*Math.exp(-Math.pow((t-f.at)/.16,2)):1;put(x+v.r[0]*s*.40-v.f[0]*.4,y+v.r[1]*s*.40-v.f[1]*.4,z+s*c.k*.30,q,q*1.15*dip,100,pack(done>.5?f.after:f.before))}
    if(c.fire!==undefined&&t>c.fire){const v=S.view(t),q=s*.44*back(c.fire,c.fire+.7,t);for(const[a,b,m]of[[-.20,.20,1],[.14,.12,.8],[-.02,.34,.7]])put(x+v.r[0]*s*a-v.f[0]*.35,y+v.r[1]*s*a-v.f[1]*.35,z+s*c.k*b,q*m*.72,q*m*1.25,101,0)}}
  o.n=Math.min(24,o.cp.length/4);o.cp.length=o.cq.length=o.n*4;while(o.cp.length<96){o.cp.push(0,0,0,0);o.cq.push(0,0,0,0)}while(o.wk.length<16)o.wk.push(0);
  S.walls.forEach((w,i)=>{if(i<4)o.wl[i]=w.start<=.02?1:ss(w.start,w.land,t)*gone(S,w,t)});
  while(o.lb.length<96){o.lb.push(0,0,0,0);o.ls.push(0,0,0,0);o.lc.push(0,0,0,0);o.lt.push(0,0,0,0)}
  // picture detail that fits the size on screen
  const big=S.cards.reduce((m,c)=>Math.max(m,c.size),1);o.lod=W=>Math.max(0,Math.log2(1024/Math.max(16,big/span*W))-.7);return o}
