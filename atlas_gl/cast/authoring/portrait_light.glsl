// Atlas character lighting. Normals and cast shadow anchors are world-space.
// Cloth nap is evaluated before the surface moves, with a pixel footprint.
uniform vec3 digits[10];
vec3 bounceLight(vec3 c,vec3 normal,float id){
    vec3 n=gl_FrontFacing?normal:-normal;
    float light=dot(n,normalize(vec3(-.72,.87,.32)));
    float rim=1.-clamp(abs(dot(n,eye)),0.,1.);
    float bounce=smoothstep(-.1,.82,-n.y)*(.63+.37*smoothstep(-.45,.42,n.z));
    float side=smoothstep(.04,.87,n.x);
    vec3 ambient=vec3(.101,.043,.018)*bounce+vec3(.009,.028,.026)*side;
    c=c*(.937+.06*smoothstep(-.44,.63,light))+ambient*sqrt(max(c,vec3(.0)));
    if(id==10.||id==11.||id==25.){
        vec3 p=rest/.00225;
        float thin=max(float(id==11.||id==25.),smoothstep(80.,101.,abs(p.x)));
        float transmitted=rim*rim*(.37+.63*thin)*smoothstep(-.77,.27,-light);
        c+=transmitted*vec3(.157,.038,.014);
        c+=vec3(.035,.019,.009)*smoothstep(.7,.99,light);
    }
    bool wool=id==14.||id==15.;
    bool textile=wool||id==20.||id==16.||id==21.||id==22.||id==28.||id==29.;
    if(textile){
        float softness=wool?1.:(id==16.?.34:.76);
        vec3 v=rest*vec3(710.,547.,497.);
        float frequency=max(length(dFdx(v)),length(dFdy(v)));
        float fibres=sin(4.1*v.x+v.z+sin(2.5*v.y))*sin(3.43*v.y+1.94*v.z);
        float nap=softness*(1.-smoothstep(.44,1.48,frequency))*fibres;
        float sheen=pow(rim,2.4)*smoothstep(-.48,.68,light);
        c*=1.+nap*.061;
        c+=vec3(.137,.099,.063)*sheen*softness*(1.+nap*.48);
    }
    return c;
}

float gripShade(vec3 point){
    float shadow=0.;
    for(int i=0;i<10;i++){
        vec3 d=(point-digits[i])/vec3(.032,.023,.032);
        shadow=max(shadow,.54*exp(-dot(d,d)*.78)+.13*exp(-dot(d,d)*.16));
    }
    return shadow;
}
