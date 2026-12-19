#ifdef VERTEX
out vec2 uv;
void main(){
 uv=vec2((gl_VertexID<<1)&2,gl_VertexID&2);gl_Position=vec4(uv*2.-1.,0.,1.);
}
#else
layout(binding=10) uniform sampler2D capture;
uniform float gain,inverse;
in vec2 uv;
out vec4 frag;
void main(){
 vec3 x=texture(capture,uv).rgb;
 frag=vec4((inverse>.5?sqrt(max(x,vec3(.0))):x*x)*gain,1.);
}
#endif
