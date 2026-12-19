#ifdef VERTEX
layout(location=0) in vec3 position;
layout(location=3) in mat4 instance;
uniform mat4 vp;
void main(){gl_Position=vp*instance*vec4(position,1.);}
#else
void main(){}
#endif
