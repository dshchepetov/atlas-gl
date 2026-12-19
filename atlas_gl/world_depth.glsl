uniform mat4 vp;
#ifdef VERTEX
layout(location=0) in vec3 position;
void main(){gl_Position=vp*vec4(position,1.);}
#else
void main(){}
#endif
