uniform mat4 vp,sunVP;
#ifdef VERTEX
layout(location=0) in vec3 p;
layout(location=1) in vec3 n;
layout(location=2) in vec3 paint;
out vec3 world,norm,albedo;
void main(){
 world=p;norm=n;albedo=paint;gl_Position=vp*vec4(p,1.);
}
#else
in vec3 world,norm,albedo;
uniform vec3 sun,view;
uniform float time,fire;
layout(binding=12) uniform sampler2DShadow shade;
layout(binding=8) uniform sampler3D field;
out vec4 frag;
void main(){
 vec3 n=gl_FrontFacing?norm:-norm;
 vec3 q=(sunVP*vec4(world+.0023*n,1.)).xyz*.5+.5;
 float value=0.;
 for(int i=-1;i<=1;i++)
 for(int j=-1;j<=1;j++) value+=texture(shade,q+vec3(i,j,0)*.00068)/9.;
 vec3 gold=vec3(1.,.756,.39);
 float key=value*max(dot(sun,n),0.);
 float l=texture(field,world*vec3(.87,.87,2.)).r;
 float top=smoothstep(.13,.21,world.z);
 float grain=texture(field,world*vec3(.92,.9,4.14)).x;
 float logs=.69+.31*smoothstep(.0,.13,fract(world.z*47.+grain*.33));
 vec3 base=mix(albedo,albedo*.72+vec3(.194,.172,.122),top);
 base*=mix(1.,(.86+.26*grain)*logs,top);
 if(albedo.r>1.3) base=vec3(1.76,1.12,.36);
 vec3 col=base*(.84+.28*l)*(.43+vec3(1.,.998,.841)*key*1.32+.25*max(n.z,0.)+.19*max(dot(-sun,n),0.));
 col+=gold*pow(max(0.,dot(n,normalize(sun+view))),17.)*.35;
 col+=vec3(.151,.092,.032)*pow(1.-abs(dot(view,n)),3.);
 col+=vec3(.238,.192,.118)*pow(1.-abs(dot(view,n)),2.)*top;
 col+=vec3(.22,.15,.07)*max(dot(n,normalize(vec3(.4,-.66,.35))),0.);
 float glow=exp(-6.*dot(world.xy,world.xy))+.26*(.15+l);
 col+=vec3(1.15,.269,.032)*fire*(.86+.25*sin(world.x*10.+time*14.))*glow*smoothstep(.14,.37,world.z);
 frag=vec4(col,1.);
}
#endif
