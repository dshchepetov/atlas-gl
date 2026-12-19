// Screen-constant width, perspective depth. The actual buildings occlude the trail.
#ifdef VERTEX
uniform mat4 vp;
uniform vec2 canvas;
layout(location=0) in vec3 point;
layout(location=1) in vec3 tangent;
layout(location=2) in vec2 sideAndDistance;
noperspective out float across;
out float distanceAlong;
void main(){
    vec4 a=vp*vec4(point,1.), b=vp*vec4(point+tangent,1.);
    vec2 dir=normalize((b.xy*a.w-a.xy*b.w)*canvas+vec2(.0000001));
    across=sideAndDistance.x;
    distanceAlong=sideAndDistance.y;
    a.xy+=vec2(-dir.y,dir.x)*across*2./canvas*a.w;
    gl_Position=a;
}
#else
noperspective in float across;
in float distanceAlong;
uniform float progress,opacity;
out vec4 color;
void main(){
    if(distanceAlong>progress)discard;
    float x=abs(across);
    float head=exp(-max(0.,progress-distanceAlong)*160.);
    // Keep an amber keyline around the light core even on sunlit stone.
    float core=1.-smoothstep(1.7,3.3,x);
    float edge=1.-smoothstep(4.0,6.6,x);
    float glow=exp(-x*.16);
    vec3 ink=mix(vec3(.32,.048,.009),vec3(3.9,.46,.016),edge);
    color=vec4(mix(ink,vec3(5.,3.1,.86),core),
               opacity*clamp(edge+.83*glow+head*.44,0.,1.));
}
#endif
