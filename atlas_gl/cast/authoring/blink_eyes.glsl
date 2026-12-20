// Short-haired face. Coordinates are millimetres in the head's bind pose.
// Evaluate the eyelids on the actual cheek triangles, including in profile.
// The upper and lower lid share one arc on closure, masking the entire iris.
uniform vec4 catEyes, catMood;
uniform float warning;
float softInk(float d,float w){
    float aa=clamp(.54*fwidth(d),.28,1.9);
    return 1.-smoothstep(w-aa,w+aa,d);
}

vec4 catFace(vec4 base){
    if(paint.a==5. && st.x< -2. && rest.y<.203+.017*warning && warning>.05) discard;
    if(paint.a==5. && st.y<0.) {
        float gloss=smoothstep(.15,.94,dot(normalize(N),normalize(vec3(-.4,.91,.32))));
        return vec4(base.rgb+vec3(.18,.12,.10)*gloss,5.);
    }
    if(paint.a!=3. || rest.z<.210 || rest.y<.205 || rest.y>.334) return base;
    float s=sign(rest.x);
    vec2 p=vec2(abs(rest.x)*1000.,rest.y*1000.-253.);
    vec3 ink=vec3(.195,.103,.139);
    float calm=catMood.y, ask=catMood.z, tension=catMood.w;
    float a=clamp(catEyes.x+s*catEyes.y,0.,1.62);
    float wide=smoothstep(.99,1.58,a);
    float t=(p.x-52.)/39.5, u=clamp(t,-1.,1.);
    float arch=1.-u*u, arc=sqrt(arch);
    float slope=2.85+3.*tension-2.7*calm-3.5*wide+6.*min(0.,ask);
    slope+=8.7*warning;
    float corners=9.+6.*min(a,1.)-6.*wide+slope*u;
    float bow=1.35+15.*wide+calm*3.+(1.-smoothstep(.0,.85,a))*(7.4*calm+2.)-5.*warning;
    float top=corners+arch*bow;
    float depth=28.7*a*arc;
    top+=wide*(arc-arch)*14.;
    float bottom=top-depth;
    float end=abs(p.x-52.)-39.5;
    float dist=max(max(p.y-top,bottom-p.y),end);
    float lash=softInk(abs(p.y-top),2.9-.76*u*u+1.5*warning)*(1.-smoothstep(.95,1.11,abs(t)));
    float fill=softInk(dist,1.45)*(1.-smoothstep(.96,1.026,abs(t)));
    float mask=max(fill,lash);
    float core=softInk(dist,-1.80)*softInk(p.y-top,-2.36)*smoothstep(4.,8.,depth);
    // Let the lids travel over a round pupil. A narrow squint keeps the
    // pupil centre behind the slit, the specular flecks disappear first.
    float eyeX=clamp(s*catEyes.z-3.1,-19.,19.);
    float v=eyeX/39.5;
    float mid=corners+slope*(v-u)+bow*(1.-v*v)-14.35*a*sqrt(1.-v*v);
    mid+=wide*(sqrt(1.-v*v)-(1.-v*v))*14.;
    vec2 q=vec2(s*(p.x-52.-eyeX),p.y-mid-catEyes.w*smoothstep(.19,.91,a));
    vec3 honey=mix(vec3(.949,.695,.366),vec3(1.,.928,.737),smoothstep(1.,11.,top-p.y));
    honey+=vec3(0.,.019,.046)*smoothstep(.0,13.,-q.y);
    float pupil=length(q/vec2(catMood.x,1.27+.11*calm));
    vec3 dark=mix(vec3(.132,.066,.094),vec3(.31,.142,.144),smoothstep(0.,15.,-q.y));
    vec3 iris=mix(honey,dark,softInk(pupil,11.9));
    float shine=softInk(length(q-vec2(-3.9,4.6)),2.55+.48*calm);
    shine+=.50*softInk(length(q-vec2(4.5,-4.6)),1.18);
    iris=mix(iris,vec3(1.,.982,.891),shine);
    vec3 result=mix(base.rgb,mix(ink,iris,core),mask);
    // Two small tapered tufts with different heights and angles. They
    // release as the cat settles. Do not draw human eyebrows on the cat.
    float y=(p.y-36.-10.*wide-8.1*s*ask+3.*calm+18.*warning)/18.;
    float ny=clamp(y,0.,1.);
    float path=16.+ny*(8.+10.*wide+4.*calm+5.*s*ask)-2.4*sin(3.14159*ny);
    path+=(1.-ny)*max(0.,-ask)*49.;
    path+=warning*(22.*ny-3.);
    float brow=softInk(abs(p.x-path),(2.15+3.6*warning)*sin(3.14159*ny))*
               smoothstep(0.,.12,y)*(1.-smoothstep(.87,1.,y));
    result=mix(result,ink,brow*(1.-.50*calm));
    float frown=softInk(abs(p.y+34.+.014*p.x*p.x),2.5)*warning*
                smoothstep(0.,5.,p.x)*(1.-smoothstep(24.,30.,p.x));
    result=mix(result,ink,frown);
    // Keep hairs off the ink without adding an outline to the iris.
    return vec4(result,max(brow,mask)>.38?5.:base.a);
}
