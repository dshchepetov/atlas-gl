#ifdef VERTEX
void main(){
    vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
    gl_Position=vec4(2.*p-1.,0.,1.);
}
#else
layout(binding=0) uniform sampler2D paint;
layout(binding=1) uniform sampler2D depth;
uniform vec2 viewport;
uniform float flash;
uniform float softness;
out vec4 frag;
float grain(vec2 p){
    vec3 t=fract(vec3(p.xyx)*vec3(.1031,.1030,.0973));
    t+=dot(t,t.yzx+33.33);
    return fract((t.x+t.y)*t.z);
}
vec3 samplePaper(vec2 uv) {
    ivec2 size=textureSize(paint,0);
    ivec2 loc=clamp(ivec2(uv*vec2(size)),ivec2(0),size-1);
    vec4 m=texelFetch(paint,loc,0);
    vec3 col=m.rgb;
    float z=texelFetch(depth,loc,0).r;
    float edge=0.;
    const vec2 aspect=vec2(1080.,1920.);
    float radius=(m.a>=1. && m.a<=5.) ? 4.65 : 3.1;
    radius*=1.-softness*(m.a==8. ? .42 : .18);
    for(int i=0;i<16;i++){
        float a=float(i)*.392699;
        vec2 delta=vec2(cos(a),sin(a));
        ivec2 v=clamp(ivec2((uv+delta*radius/aspect)*vec2(size)),ivec2(0),size-1);
        vec4 b=texelFetch(paint,v,0);
        float dz=(texelFetch(depth,v,0).r-z)*4096.;
        // The digits grow out of the palm. Ink the silhouette and folded
        // overlaps, never a material seam where a finger meets its web.
        bool skin=m.a==12. || (m.a>=14. && m.a<=18.);
        bool other=b.a==12. || (b.a>=14. && b.a<=18.);
        if(skin && other){
            float occlusion=smoothstep(29.,48.,abs(dz));
            if(m.a!=b.a && m.a!=12. && b.a!=12.) occlusion=max(occlusion,.82);
            edge=max(edge,.91*occlusion);
        }else if(m.a!=b.a && min(m.a,b.a)>=0. && max(m.a,b.a)>0.){
            edge=max(edge,1.);
        }else if(m.a>0. && b.a==m.a){
            float threshold=(m.a>=3. && m.a<=5.) ? 168. : 58.;
            edge=max(edge,.86*smoothstep(threshold-10.,threshold+13.,abs(dz)));
        }
    }
    vec3 ink=mix(vec3(.184,.088,.079),vec3(.255,.119,.101),softness);
    return mix(col,ink,edge*(.97-.105*softness));
}
void main(){
    vec2 p=gl_FragCoord.xy;
    vec2 uv=p/viewport;
    vec3 c=vec3(0.);
    for(int x=0;x<2;x++) for(int y=0;y<2;y++)
        c+=samplePaper((p+vec2(x,y)*.5-.25)/viewport)*.25;
    c*=1.-.065*dot(uv-.5,uv-.5);
    c+=((grain(p)-.5)*.032+(grain(floor(p*.45))-.5)*.012)*(1.-.41*softness);
    frag=vec4(mix(c,vec3(1.,.992,.962),flash),1.);
}
#endif
