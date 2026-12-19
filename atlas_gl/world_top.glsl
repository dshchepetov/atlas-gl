// Metre grid for the same 32-ray irradiance cache as regional shots.
#ifdef VERTEX
layout(location=0) in vec3 position;
out float height;
void main(){
    gl_Position=vec4(position.xy/1536.,-position.z/9000.,1.);
    height=position.z;
}
#else
in float height;
out vec4 color;
void main(){color=vec4(height,1.,0.,0.);}
#endif
