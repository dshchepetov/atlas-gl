#version 450 core
layout(binding=0) uniform sampler2D paint;
layout(binding=1) uniform sampler2D depths;
in vec2 uv;
flat in vec4 pigment;
flat in vec4 fibre;
flat in vec2 flags;
out vec4 outColor;
void main(){
    ivec2 at=ivec2(gl_FragCoord.xy);
    float gap=texelFetch(depths,at,0).r-gl_FragCoord.z;
    if(gap<-.000045) discard;
    vec4 base=texelFetch(paint,at,0);
    // Facial ink, eyes, inside ears and the toe lines are protected.
    if(base.a>4.5 && base.a<9.5) discard;
    float t=uv.y;
    float coverage=(1.-smoothstep(.18,1.,abs(uv.x)))*(1.-smoothstep(.71,1.,t));
    float tone=fibre.x;
    float alpha=coverage*fibre.y;
    bool same=abs(base.a-flags.x)<.49;
    if(same && gap<.0055){
        float power=.151*tone+.014*fibre.w+.052*(t-.46);
        vec3 c=base.rgb+power*vec3(1.,.93,.89);
        c+=vec3(.11,.081,.036)*flags.y*max(0.,tone+.45)*t;
        float fade=smoothstep(.205,.35,base.g);
        // Keep the base contact shadow and the line defining each cheek.
        alpha*=.48*fade*(.40+.60*smoothstep(.0,.34,fibre.z));
        outColor=vec4(c,alpha);
    }else{
        // Fine guard hairs extend beyond the drawn contour in grazing light.
        if(base.a>9.5 && base.a<27.5) discard;
        vec3 c=pigment.rgb+tone*.139+vec3(.067,.041,.018)*t;
        c*=.81+.19*smoothstep(.0,.48,t);
        float crossing=base.a>0. && base.a<4.5?.52:1.;
        outColor=vec4(c,crossing*alpha*(.42+.32*pigment.w)*smoothstep(.0,.24,t));
    }
}
