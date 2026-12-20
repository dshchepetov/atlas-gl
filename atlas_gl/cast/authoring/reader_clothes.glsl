// Woven surfaces use sheet coordinates from before the cloth simulation.
// Fade fine yarn before it reaches the projected pixel frequency.
float threadWave(float x){
    return cos(6.283185*x)*(1.-smoothstep(.15,.55,fwidth(x)));
}
float stripe(float x,float w){
    float d=abs(fract(x+.5)-.5);
    float aa=clamp(.53*fwidth(x),.002,.2);
    return 1.-smoothstep(w-aa,w+aa,d);
}
float stitch(vec2 p){
    float c=abs(fract(p.x)-.5);
    float u=p.y-.82*c;
    return .52*threadWave(u)+.43*threadWave(p.x)+.20*threadWave(2.*p.x-.28*u);
}
float yarn(vec3 p){
    return .045*downy(p*.54)+.038*downy(p*1.14)+.013*threadWave((p.y+.6*p.x+.35*p.z)*.66);
}
vec3 sock(vec3 p,vec3 n){
    float a=atan(abs(p.x)-47.,p.z);
    return vec3(.914,.779,.566)*(.89+.09*dot(n,eye)+.05*threadWave(a*4.77));
}
vec3 hands(vec3 base,vec3 p,vec3 n){
    // Tapered nail beds, soft knuckle blush and creases in joint space.
    vec3 paintHand=base*(.93+.09*smoothstep(.22,.91,dot(n,eye)));
    float a=abs(p.x)-119.;
    float finger=clamp(floor(2.-p.z/16.75),0.,3.);
    float x=p.z-(1.5-finger)*16.88;
    float y=p.y-vec4(146.,143.6,148.5,156.3)[int(finger)];
    float back=smoothstep(.5,3.55,a);
    float tip=1.-smoothstep(4.,18.,y);
    float rosy=.18*tip+.12*exp(-.029*(y-15.)*(y-15.));
    paintHand=mix(paintHand,vec3(.967,.53,.409),rosy*(1.-smoothstep(29.,34.,abs(p.z))));
    float nail=length(vec2(x/3.83,(y-.26)/4.21));
    float bed=(1.-smoothstep(.91,1.16,nail))*back;
    vec3 pink=mix(vec3(.995,.779,.659),vec3(.897,.536,.418),smoothstep(.67,1.16,nail));
    pink+=vec3(.055,.108,.107)*(1.-smoothstep(.6,1.24,abs(y+2.35)));
    paintHand=mix(paintHand,pink,bed*.82);
    float crease=abs(y-9.2+.084*x*x);
    float line=(1.-smoothstep(.3,.88,crease))*(1.-smoothstep(1.7,4.59,abs(x)));
    paintHand*=1.-.19*back*line;
    float joint=exp(-pow(abs((p.y-174.+.023*p.z*p.z)*.17),2.));
    paintHand+=vec3(.048,.019,.009)*joint*back;
    return paintHand;
}
vec3 tailored(vec3 old,vec3 p,vec3 norm,float id){
    vec3 n=gl_FrontFacing?norm:-norm;
    float light=dot(n,normalize(.59*eye+.78*vec3(0,1,0)-right*.61));
    float shade=.86+.149*light+.088*smoothstep(-.32,.19,light);
    float rim=(1.-smoothstep(.02,.57,abs(dot(n,eye))))*smoothstep(.05,.81,light);
    vec3 warm=vec3(.124,.087,.039)*rim;
    if(id==12. || id==13.){
        // Tapered guard hairs and darker underlayer share the same ink group.
        float lock=step(1.99,st.y);
        vec3 c=paint.rgb;
        float value=.87+.105*light+.074*smoothstep(.02,.69,light);
        float glint=pow(max(.0,dot(n,normalize(-right*.44+eye*.82+vec3(0,1,0)*.63))),6.);
        if(lock>.5){
            float along=.75+.21*sin(3.14*st.x)+.11*st.x;
            c*=along;
            c+=vec3(.124,.089,.056)*glint+vec3(.053,.028,.008)*smoothstep(.43,.88,st.x);
        }else{
            float fibre=threadWave((p.y+.22*p.z-.28*abs(p.x)+1.4*sin(p.z*.15))/3.25);
            c*=.81+.054*fibre+.085*glint;
        }
        return c*value+warm;
    }
    if(id==14. || id==15.){
        // Honey wool body with a restrained two-tone argyle panel and
        // separately ribbed cinnamon edging at the V and waistband.
        float x=atan(p.x,p.z-8.)*96.;
        float y=p.y-273.;
        float v=stitch(vec2(x*.231,y*.285));
        float w=yarn(p);
        vec3 c=vec3(.868,.635,.356);
        if(id==14.){
            vec2 arg=vec2(x/48.+y/56.,x/48.-y/56.);
            vec2 cell=floor(arg+.5);
            float tint=mod(cell.x+cell.y,2.);
            float fade=smoothstep(230.,253.,p.y)*(1.-smoothstep(311.,345.,p.y));
            vec3 accent=mix(vec3(.675,.344,.191),vec3(.286,.425,.365),mod(cell.x,2.));
            float border=min(abs(fract(arg.x)-.5),abs(fract(arg.y)-.5));
            c=mix(c,accent,.88*tint*fade*smoothstep(0.,.047,border));
            float seam=max(stripe(arg.x,.022),stripe(arg.y,.022));
            c=mix(c,vec3(1.,.876,.569),seam*fade*.79);
            float fold=exp(-abs(p.y-232.-.075*abs(x)-2.*sin(.073*x))*.18);
            c*=1.-.10*fold;
            // Folded rib, chain stitch and a soft crease on the wool side.
            float rib=1.-smoothstep(6.6,8.0,st.x);
            vec3 binding=vec3(.567,.308,.162)*(.985+.084*threadWave(st.y*.255));
            binding+=vec3(.203,.167,.089)*exp(-abs(st.x-5.7)*1.9);
            c=mix(c,binding,rib);
            c*=1.-.23*exp(-st.x*.58)-.18*exp(-abs(st.x-7.9)*.81);
        }else{
            float rib=p.y<250.?x:p.y+.70*abs(p.x);
            c=vec3(.69,.373,.196)*(.98+.097*threadWave(rib/4.5));
            c=mix(c,vec3(.965,.76,.447),.68*(1.-smoothstep(.55,1.59,abs(p.y-221.))));
        }
        return c*(shade+.093*v+w)+warm;
    }
    if(id==16. || id==19.){
        // Recessed plaid with cream overchecks. Mapping follows each sleeve.
        float checkX=stripe(st.x-.5,.156),checkY=stripe(st.y-.5,.156);
        float rule=max(stripe(st.x-.5,.035),stripe(st.y-.5,.035));
        float gold=max(stripe(st.x-.18,.018),stripe(st.y-.18,.018));
        vec3 c=vec3(.932,.862,.662);
        c=mix(c,vec3(.382,.503,.412),.29*(checkX+checkY));
        c=mix(c,vec3(.209,.331,.274),.7*rule);
        c=mix(c,vec3(.741,.369,.166),.63*gold);
        if(id==16. && abs(p.x)<29. && p.y>317. && p.y<389.){
            float placket=abs(p.x+1.5);
            c*=1.-.18*(1.-smoothstep(.42,1.71,abs(placket-6.5)));
            c+=.047*stripe(p.y*.34,.16)*(1.-smoothstep(.18,.79,abs(placket-4.9)));
        }
        // Cast shadow from the waistcoat on the inboard part of each sleeve.
        float inner=1.-smoothstep(74.,118.,abs(p.x));
        float upper=smoothstep(290.,340.,p.y);
        c*=1.-.112*inner*upper-.124*smoothstep(381.,390.,p.y);
        if(id==19.) c=mix(c,vec3(.578,.696,.553),.19);
        return c*(shade+yarn(p)+.019*threadWave((st.x+st.y)*9.))+warm;
    }
    if(id==20. || id==21.){
        float along=id==21.?atan(abs(p.x)-47.,p.z)*43.:abs(st.x)-51.;
        float w=threadWave(along/3.56);
        float join=1.-smoothstep(.6,1.72,abs(along-43.));
        float crease=exp(-abs(p.y-85.+.26*along)*.13)+.67*exp(-abs(p.y-72.-.12*along)*.17);
        vec3 c=id==21.?vec3(.414,.216,.147):vec3(.553,.312,.209);
        c*=shade+.101*w+.5*yarn(p)-.14*join-.12*crease;
        if(id==20.){
            float gather=exp(-abs(st.y-118.+.24*along)*.16)+.6*exp(-abs(st.y-126.+.34*along)*.19);
            float rise=smoothstep(119.,148.,st.y);
            float inseam=exp(-abs(st.x)*.14);
            float lap=smoothstep(147.,179.,st.y);
            float creaseline=abs(st.y-141.+.29*along+.004*along*along);
            c*=1.-.13*gather-.244*inseam*rise-.22*lap-.114*exp(-creaseline*.43);
            float knee=exp(-pow(abs((st.y-116.)*.048),2.)-pow(abs(along*.034),2.));
            c+=vec3(.081,.051,.028)*knee;
            float wrinkle=st.y-103.+.011*along*along-.16*along;
            c*=1.-.137*exp(-abs(wrinkle)*.34)*smoothstep(8.,30.,abs(along));
            c+=vec3(.046,.027,.014)*exp(-abs(wrinkle-4.)*.29)*smoothstep(11.,30.,abs(along));
            float hem=smoothstep(164.,172.,st.y);
            c*=1.-.17*hem-.24*exp(-.85*abs(st.y-166.));
            float pocket=st.y-150.-.79*(abs(st.x)-85.);
            float side=smoothstep(72.,83.,abs(st.x));
            c*=1.-.31*side*exp(-abs(pocket)*.57);
            c+=vec3(.17,.097,.046)*stripe((st.y+abs(st.x))*.16,.23)*
               side*(1.-smoothstep(.52,1.51,abs(pocket+3.)));
            float pleat=abs(st.x)-47.+.23*(st.y-131.);
            c*=1.-.129*rise*exp(-.32*abs(pleat));
            float fly=abs(st.x-6.+.031*pow(max(0.,148.-st.y),2.));
            c*=1.-.19*rise*exp(-fly*.75);
            c+=vec3(.049,.031,.013)*exp(-abs(abs(st.x)-4.)*.83)*rise;
        }else c+=vec3(.07,.046,.026)*stripe(p.y/52.-.09,.013);
        return c+warm;
    }
    if(id==22.){
        if(st.y< -3.) return paint.rgb*(.98+.11*light+2.6*yarn(p))+warm;
        // Brushed moss-green suede and a double row of inset blanket stitches.
        float x=abs(p.x)-47.;
        float cut=p.y-33.+.0022*x*x+.085*(71.-p.z);
        vec3 c=mix(vec3(.287,.437,.368),vec3(.878,.664,.406),smoothstep(-.8,1.,cut));
        c=mix(c,vec3(.913,.793,.579),1.-smoothstep(.75,1.62,abs(cut+2.35)));
        float arc=p.y-26.+.0045*x*x;
        c*=1.-.19*(1.-smoothstep(.3,1.22,abs(arc)));
        float seam=abs(p.y-17.+.0022*x*x);
        c=mix(c,vec3(.133,.263,.236),1.-smoothstep(1.,1.95,seam));
        c=mix(c,vec3(.982,.771,.435),stripe(atan(x,p.z-21.)*7.8,.29)*(1.-smoothstep(.5,1.5,seam)));
        return c*(shade+2.*yarn(p)+.049*stitch(vec2(.28*x,.31*p.y+.24*p.z)))+warm;
    }
    if(id==23.) return vec3(.331,.167,.112)*(.7+.30*shade+.14*smoothstep(3.,5.,p.y));
    if(id==24.) return vec3(.922,.596,.312)*shade;
    return old;
}
