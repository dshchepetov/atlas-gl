#version 450 core
struct Frame { vec4 normal; vec4 growth; };
struct Hair { vec4 corners; vec4 bary; vec4 shape; vec4 detail; };
layout(std430,binding=4) readonly buffer Skin { vec4 point[]; };
layout(std430,binding=8) readonly buffer Groom { Hair hair[]; };
layout(std430,binding=9) readonly buffer Pose { Frame basis[]; };
uniform mat4 view;
uniform vec3 eye,right,body,head;
uniform float pixels, floorY;
out vec2 uv;
flat out vec4 pigment;
flat out vec4 fibre;
flat out vec2 flags;
void main(){
    Hair h=hair[gl_InstanceID];
    vec3 root=vec3(0.),n=vec3(0.),d=vec3(0.);
    for(int i=0;i<3;i++){
        int j=int(h.corners[i]);
        float w=h.bary[i];
        root+=point[j].xyz*w;
        n+=basis[j].normal.xyz*w;
        d+=basis[j].growth.xyz*w;
    }
    n=normalize(n);
    float facing=dot(n,eye);
    vec4 origin=view*vec4(root,1.);
    if(facing<-.28 || abs(origin.x)>1.24 || abs(origin.y)>1.18){
        gl_Position=vec4(3.,3.,1.,1.);
        return;
    }
    vec3 along=d-n*dot(n,d);
    along/=max(.19,length(along));
    vec3 across=cross(n,along);
    float lengthM=h.bary.w;
    float bend=h.shape.z;
    // The guard hair lifts away from the surface, then turns back towards
    // the local direction of growth. Width is perpendicular to the lens.
    int v=gl_VertexID;
    float t=float(v/2)/3.;
    float side=v==6?0.:((v&1)==0?-1.:1.);
    vec3 tangent=along+across*bend*(1.55*t-.22)+n*h.shape.w*(1.65-1.42*t);
    vec3 lateral=cross(tangent,eye);
    float visibility=smoothstep(.04,.5,length(lateral));
    lateral/=max(.08,length(lateral));
    float size=h.shape.x*pixels;
    float extent=max(.74,size)*(1.-.86*t);
    vec3 offset=t*lengthM*(along+across*bend*(.775*t-.22)+n*h.shape.w*(1.65-.71*t));
    vec3 p=root+offset+side*lateral*extent/pixels;
    p.y=max(floorY+.0003,p.y);
    gl_Position=view*vec4(p,1.);
    uv=vec2(side,t);
    vec3 key=normalize(.8*vec3(0,1,0)-right*.68+eye*.39);
    float lit=dot(n,key);
    float rim=(1.-smoothstep(.0,.51,abs(facing)))*smoothstep(.05,.72,lit);
    float glow=pow(max(0.,dot(n,normalize(vec3(0.,.86,0.)-right*.86-eye*.31))),2.);
    vec3 c=(h.corners.w==1.?body:head)*(.865+.14*lit+.055*smoothstep(-.19,.18,lit));
    c+=vec3(.052,.026,.008)*smoothstep(.45,1.,lit);
    c=mix(c,vec3(1.,.853,.601),.66*rim);
    pigment=vec4(c,rim);
    float clarity=smoothstep(.4,2.1,size*1.7);
    float alpha=h.detail.x*visibility*smoothstep(-.27,.1,facing);
    alpha*=mix(.38,1.,clarity)*min(1.,size/.64);
    fibre=vec4(h.shape.y,alpha,facing,h.detail.y);
    flags=vec2(h.corners.w,glow);
}
