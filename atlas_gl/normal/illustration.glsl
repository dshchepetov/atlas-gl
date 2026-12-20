#ifdef VERTEX
layout(location=0) in vec2 position;
layout(location=1) in vec2 distanceField;
layout(location=2) in vec3 tint;
layout(location=3) in float opacity;
layout(location=4) in float brush;
uniform vec3 camera;
uniform vec2 size;
uniform float painting;
out vec2 uv;
out vec3 dye;
out float strength;
flat out float tool;
void main(){
    vec2 p=position;
    if(painting>.5){
        uv=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
        gl_Position=vec4(uv*2.-1.,0.,1.);
        uv=(camera.xy+(uv-.5)*vec2(1080.,1920.)/camera.z)/size;
    }else{
        gl_Position=vec4((p-camera.xy)*camera.z/vec2(540.,960.),0.,1.);
        uv=distanceField;
    }
    dye=tint; strength=opacity; tool=brush;
}
#else
layout(binding=0) uniform sampler2D canvas;
uniform float painting;
in vec2 uv;
in vec3 dye;
in float strength;
flat in float tool;
out vec4 frag;
void main(){
    if(painting>.5){
        // The character ink pass reads background ID zero in the alpha channel.
        frag=vec4(texture(canvas,uv).rgb,painting>1.5 ? 0. : 1.);
        return;
    }
    float d=length(uv);
    float a=clamp(strength,0.,1.);
    if(tool<.5){
        // A bead of light with an opaque body and a soft optical fringe.
        float edge=max(.04,min(.38,.57*fwidth(d)));
        float core=1.-smoothstep(.75-edge,.75+edge,d);
        float body=1.-smoothstep(1.-edge,1.+edge,d);
        float rim=1.-smoothstep(1.02,1.58,d);
        float bloom=exp(-d*d*.23);
        vec3 light=mix(dye*.09,mix(dye,mix(dye,vec3(1.),.64),core),body);
        frag=a*vec4(light*rim+dye*bloom*.26,rim*.92);
    }else if(tool<1.5){
        // Screen glow and directional spill, independent of the ink contour.
        float f=a*max(0.,exp(-d*d*3.)-.0498);
        frag=vec4(dye*f,f*.38);
    }else{
        float f=a*(1.-smoothstep(.16,1.,d));
        frag=vec4(dye*f,f);
    }
}
#endif
