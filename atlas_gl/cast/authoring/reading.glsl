// Lid edges and pupil masks live on the curved, posed head mesh.
uniform vec4 expression, intent, brows, cheeks;
uniform vec4 faceR,faceL,lowerFace;
uniform float fear;
uniform vec3 felineBase, readerBase;
uniform vec3 padded[4];
float disk(float d,float r) { return 1.-smoothstep(r-.59,r+.59,d); }
vec3 face_ink(vec3 c,vec3 p){
    vec3 ink=vec3(.204,.091,.092);
    float s=sign(p.x);
    vec2 d=vec2(p.x-s*33.,p.y-496.);
    float joy=cheeks.x, soft=cheeks.y, peek=cheeks.z, suppress=cheeks.w;
    vec4 muscle=s<0.?faceR:faceL;
    float a=clamp(muscle.x,0.,1.22);
    float r=expression.w;
    float q=abs(d.x)/18.7;
    float u=s*d.x/18.7;
    float curve=clamp(1.-u*u,0.,1.);
    float h=20.6*sqrt(curve)*a;
    float lift=muscle.y*(2.5+2.6*curve)*smoothstep(.0,.48,a);
    float center=-.8+(-3.1*(1.-a)+9.4*r+3.*joy-2.2*soft+3.*suppress)*curve;
    center+=clamp(u,-1.,1.)*(3.6*r-3.1*intent.w+1.25*suppress);
    center+=.5*lift;
    h=max(0.,h-.5*lift);
    float edge=length(vec2(max(0.,abs(d.x)-18.7),d.y-center))-h;
    // At a round corner, vertical distance alone makes a tiny dot at
    // each end of the eye. Use the local ellipse normal while it is open.
    float ry=max(1.,20.6*a-.5*lift);
    vec2 radii=vec2(18.7,ry);
    vec2 uv=vec2(d.x,d.y-center)/radii;
    float ellipse=(length(uv)-1.)*length(uv)/max(.001,length(uv/radii));
    edge=mix(edge,ellipse,smoothstep(.15,.43,a)*smoothstep(.42,.82,q));
    vec3 white=mix(vec3(.903,.786,.699),vec3(1.,.968,.873),smoothstep(.0,8.,h-d.y+center));
    vec2 pupil=d-expression.yz;
    float iris=length(pupil/vec2(.90,1.08))*(1.+.285*brows.w-.12*joy+.10*suppress);
    vec3 chestnut=mix(ink,vec3(.428,.204,.123),smoothstep(.5,8.,-pupil.y));
    white=mix(white,chestnut,disk(iris,8.7));
    white=mix(white,vec3(.1,.045,.059),disk(iris,5.75));
    float light=disk(length(pupil-vec2(-2.1,3.4)),1.96+.34*joy);
    light+=.61*disk(length(pupil-vec2(2.4,-3.3)),.89);
    white=mix(white,vec3(1.,.96,.86),light);
    white*=.89+.11*smoothstep(1.,5.,h-d.y+center);
    vec3 result=mix(c,ink,disk(edge,1.65+1.25*r));
    result=mix(result,white,disk(edge,-1.3)*disk(d.y-center-h,-1.96)*smoothstep(.045,.15,a));
    float cheek=abs(d.y+13.+.018*d.x*d.x);
    result=mix(result,ink,.68*r*disk(cheek,1.05)*(1.-smoothstep(7.,16.,abs(d.x))));
    float crease=abs(d.y+13.-4.*joy+3.*u*u);
    result=mix(result,vec3(.58,.278,.176),.62*max(soft,suppress)*disk(crease,.89)*(1.-smoothstep(.37,.84,q)));
    float browY=35.+brows.x+s*brows.y+brows.z*u-(6.+2.*intent.x)*u*u;
    browY=max(browY,center+h+7.5);
    float width=4.25*sqrt(max(0.,1.-u*u))*(1.-.24*u);
    float brow=disk(abs(d.y-browY),width)*(1.-smoothstep(.93,1.01,abs(u)));
    result=mix(result,ink,brow);
    float corner=disk(abs(d.y-2.+.47*(abs(p.x)-57.)),.93)*smoothstep(51.,56.,abs(p.x));
    result=mix(result,ink,.68*r*corner*(1.-smoothstep(60.,65.,abs(p.x))));
    return mix(c,result,1.-smoothstep(61.,65.,abs(p.x)));
}

vec3 reaction(vec3 c,vec3 p){
    p.x-=lowerFace.w;
    float smile=intent.x, open=lowerFace.x, effort=lowerFace.z;
    float width=14.+7.*abs(smile)-6.*effort-4.*brows.w-3.*cheeks.w+3.8*fear;
    float t=p.x/width;
    float corner=mix(faceR.w,faceL.w,smoothstep(-.83,.83,t));
    float mid=421.+corner*(7.6*t*t-1.)+(1.6+.22*brows.y)*t-.2*effort;
    mid+=.67*cheeks.w*sin(5.*t)+1.4*intent.w;
    float halfH=(1.68+9.2*open)*sqrt(max(.0,1.-t*t));
    float edge=abs(p.y-mid)-halfH;
    if(abs(t)>1.) edge=length(vec2(abs(p.x)-width,p.y-mid));
    vec3 mouth=vec3(.191,.065,.078);
    float inside=disk(edge,-2.);
    float tongue=disk(length((p.xy-vec2(2.,mid-halfH-1.))/vec2(1.7,1.)),6.);
    mouth=mix(mouth,vec3(.904,.396,.346),tongue*inside);
    float white=smoothstep(.35,.8,smile)*smoothstep(mid+halfH-5.,mid+halfH-3.,p.y);
    white=max(white,fear*smoothstep(mid+halfH-4.8,mid+halfH-3.4,p.y));
    mouth=mix(mouth,vec3(1.,.945,.831),inside*white);
    return mix(c,mouth,disk(edge,.43));
}

vec3 directed_color(vec3 normal){
    float id=paint.a;
    vec3 c=paint.rgb;
    if(id<27.5){
        c=character(normal);
        vec3 p=rest/.00225;
        if(id==10. && p.y>410.) c=mix(c,c*vec3(.85,.92,1.)+vec3(.028,.05,.077),fear*smoothstep(435.,535.,p.y));
        if(id==10. && p.z>42. && abs(p.x)<81. && p.y>455.){
            float raise=4.*(p.x>0.?faceL.z:faceR.z)+.9*cheeks.w;
            vec2 cheek=vec2(abs(p.x)-61.+.29*raise,p.y-471.-raise);
            float warm=length(cheek/vec2(20.,13.));
            float blush=.24*cheeks.x+.32*intent.z+.11*brows.w;
            c=mix(c,vec3(.99,.361,.246),blush*(1.-smoothstep(.14,1.08,warm)));
            float rosy=length(cheek/vec2(12.7+.23*raise,5.25+.13*raise));
            c=mix(c,vec3(.931,.49,.357),(.49+.38*intent.z+.19*cheeks.x)*(1.-smoothstep(.74,1.09,rosy)));
            if(abs(p.x)<66.) c=face_ink(c,p);
        }
        if(id==10. && st.y> -10. && p.z>19. && abs(p.x)<28. && p.y<446.) c=reaction(c,p);
        if(id==10. && st.y< -10.) c*=vec3(.87,.774,.72)+.11*(1.-smoothstep(364.,395.,p.y));
        if(id==11.){
            float nostril=length(vec2((abs(p.x)-8.)*.61,p.y-469.));
            c*=1.-(.16+.13*lowerFace.y)*(1.-smoothstep(.3,2.52,nostril));
        }
        if(id==25.) c=hands(c,p,normal);
        if(id>=12. && id<=24.) c=tailored(c,p,normal,id);
        if(id==10. && p.y<80.) c=sock(p,normal);
        if(id==10. && p.y>407. && p.z>40.)
            c*=1.-.10*exp(-pow(abs((p.y-434.)/10.),2.))*(1.-smoothstep(41.,57.,abs(p.x)));
        if(id==10.||id==11.||id==25.||(id>=14. && id<=16.)||(id>=19. && id<=22.))
            c=bounceLight(c,normal,id);
        return c*vec3(1.015,1.,.995);
    }
    vec3 n=gl_FrontFacing?normal:-normal;
    float key=dot(n,normalize(vec3(-.6,.85,.39)));
    float light=.84+.145*key+.11*smoothstep(-.32,.1,key);
    float ao=0.;
    vec2 d=P.xz-felineBase.xz;
    float h=P.y-felineBase.y;
    if(id==29. || id==32.){
        float depth=exp(-abs(h)*13.);
        ao+=depth*(.42*exp(-dot(d,d)*19.)+.36*exp(-dot(d,d)*6.));
        c+=vec3(.058,.034,.012)*smoothstep(.54,.91,n.y);
    }
    if(id==29.||id==32.){
        for(int i=0;i<4;i++){
            vec3 q=(P-padded[i])/vec3(.056,.067,.067);
            ao+=.58*exp(-dot(q,q));
        }
    }
    if(id==29. || id==28.){
        vec2 v=P.xy-readerBase.xy;
        ao+=.34*exp(-dot(v,v)*7.)*(1.-smoothstep(-.18,.18,P.z));
        float tuft=cos((P.x-.342)*26.62)+cos((P.y-.913)*27.56);
        c*=.94+.08*smoothstep(-.7,1.,tuft);
        vec3 q=P-vec3(.427,.396,.106);
        ao+=.47*exp(-dot(q,q)*17.)+.36*exp(-abs(P.y-.267)*35.-12.*abs(P.z-.22))*smoothstep(-.05,.26,P.x);
        vec2 foot=vec2(abs(P.x-.427)-.117,P.z-.211)/vec2(.122,.181);
        ao+=.55*exp(-dot(foot,foot)-42.*abs(P.y-.267));
        float stitch=sin((P.x+P.z)*734.)*sin(P.y*869.);
        c+=.017*stitch*(1.-smoothstep(.001,.0035,fwidth(P.y)));
        float beam=1.-smoothstep(.0,.28,abs(P.x+.98*P.y-.61));
        c+=vec3(.089,.070,.041)*beam;
    }
    if(id==31.||id==32.){
        float t=dot(rest,vec3(2.,21.,17.));
        float grain=sin(t+.6*sin(rest.x*7.)+sin(rest.z*12.));
        c*=.974+.029*sin(grain*13.)+.025*grain;
        ao+=.19*exp(-54.*abs(P.y-.605));
    }
    if(id==37.) return c*(1.+.04*cos(atan(P.x-1.077,P.z+.415)*36.))+vec3(.1,.13,.06);
    if(id==36.) return c*(1.015+.072*cos(P.x*10.))*(1.-gripShade(P));
    if(id==35.){
        c*=.958+.051*smoothstep(.0,.084,abs(rest.x));
        c+=.011*sin(rest.x*839.)*sin(rest.y*719.);
    }
    if(id==34. || id==35.)ao+=gripShade(P);
    if(id==28.||id==29.) c=bounceLight(c,normal,id);
    if(id==29. && st.y< -20.){
        float distanceFromPiping=abs(rest.y-st.x);
        c*=1.-.22*exp(-abs(distanceFromPiping-.0058)*522.);
        c=mix(c,vec3(.852,.798,.619),.94*(1.-smoothstep(.0021,.0046,distanceFromPiping)));
    }
    if(id==33.||id==30.) light+=.17*pow(max(0.,dot(n,eye)),4.);
    vec3 warm=vec3(.053,.021,.006)*smoothstep(.32,.89,key);
    return mix(light*c+warm,vec3(.227,.085,.061),clamp(ao,.0,.93));
}
