// Draw a non-directional front. Accumulate the closest distance before
// colouring, so bends, retracing and the number of segments cannot darken it.
uniform vec2 canvas;
uniform float composite, alpha, attacking;
#ifdef VERTEX
layout(location=0) in vec4 segment;
flat out vec4 ends;
out vec2 point;
void main(){
    vec2 uv=vec2(gl_VertexID & 1, (gl_VertexID >> 1) & 1);
    ends=segment;
    point=composite>0. ? uv*canvas :
        mix(min(segment.xy,segment.zw)-13.,max(segment.xy,segment.zw)+13.,uv);
    gl_Position=vec4(point*2./canvas-1.,0.,1.);
}
#else
flat in vec4 ends;
in vec2 point;
layout(binding=13) uniform sampler2D coverage;
out vec4 frag;
void main(){
    if(composite==0.){
        vec2 ab=ends.zw-ends.xy, ap=point-ends.xy;
        float s=clamp(dot(ab,ap)/max(1e-8,dot(ab,ab)),0.,1.);
        frag=vec4(max(0.,1.-length(ap-s*ab)/12.));
        return;
    }
    float d=12.*(1.-texelFetch(coverage,ivec2(gl_FragCoord.xy),0).r);
    if(d>=11.9)discard;
    vec3 col=mix(vec3(.027,.047,.085),vec3(1.,.945,.755),1.-smoothstep(6.,7.,d));
    vec3 ink=mix(vec3(.036,.235,.47),vec3(.87,.094,.018),attacking);
    col=mix(col,ink,1.-smoothstep(3.,4.,d));
    float edge=1.-smoothstep(8.2,9.3,d);
    frag=vec4(col,alpha*max(edge,.42*(1.-smoothstep(6.,11.8,d))));
}
#endif
