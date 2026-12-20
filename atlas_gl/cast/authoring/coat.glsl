#version 450 core
in vec2 uv;
layout(binding=0) uniform sampler2D paint;
layout(binding=1) uniform sampler2D depth;
layout(binding=2) uniform sampler2D room;
uniform vec2 size;
uniform vec2 center;
uniform vec2 cameraPan;
uniform vec2 toy;
uniform float span, radius, elevation, yaw, opacity, zoom;
uniform vec4 feet[4];
uniform float ensemble;
uniform vec2 catCenter,postCenter;
uniform vec3 shoes[2];
out vec4 color;

float pool(vec2 p) { return exp(-2.2*dot(p,p)); }
void main(){
    vec2 px = gl_FragCoord.xy;
    vec2 q = px/size;
    vec2 bg = vec2(q.x,1.-q.y);
    bg = (bg-vec2(.5,.71)+cameraPan)/zoom+vec2(.5,.71);
    vec3 plate = texture(room,bg).rgb;
    float z = texture(depth,q).r;
    vec4 self = texture(paint,q);
    vec3 ink = vec3(.175,.083,.101);
    // Orthographic ray intersection with a 10 cm toy. Use the same camera and
    // depth as the cat. Its stripe spins about the world X axis without slip.
    vec3 right=vec3(cos(yaw),0.,sin(yaw));
    vec3 eye=vec3(-sin(yaw)*cos(elevation),sin(elevation),cos(yaw)*cos(elevation));
    vec3 up=cross(eye,right);
    vec3 ball=vec3(-.05,.05,toy.x);
    vec2 delta=((px-center)/span-vec2(dot(ball,right),dot(ball,up)))/.05;
    float r=length(delta);
    if(toy.x>0. && r<1.) {
        float s=sqrt(max(0.,1.-r*r));
        if(.5-.39*(dot(eye,ball)+s*.05)<z) {
            vec3 n=delta.x*right+delta.y*up+s*eye;
            float band=dot(n,vec3(.29,.957*cos(toy.y),.957*sin(toy.y)));
            vec3 c=mix(vec3(.18,.45,.60),vec3(.96,.75,.32),1.-smoothstep(.20,.23,abs(band)));
            float key=dot(n,normalize(vec3(.0,1.,0.)-right*.54+eye*.22));
            c*=.77+.22*key+.085*smoothstep(-.13,-.09,key);
            c+=vec3(.16,.18,.13)*pow(max(0.,dot(n,normalize(eye+vec3(0.,.61,0.)-.42*right))),40.);
            c+=vec3(.25,.2,.11)*(1.-smoothstep(.05,.4,s))*max(key,0.);
            color=vec4(mix(c,ink,step(1.-.78*radius/(.05*span),r)),1.);
            return;
        }
    }
    if(z>.99998) {
        vec2 p = (px-center)/span;
        float falloff = sin(elevation);
        vec2 v = vec2(p.x,-p.y/falloff);
        vec2 plane = mat2(cos(yaw),sin(yaw),-sin(yaw),cos(yaw))*v;
        float ao = .51*pool((plane-catCenter+vec2(.0,.032))/vec2(.212,.254));
        ao += .39*pool((plane-catCenter+vec2(-.04,.035))/vec2(.32,.33));
        if(ensemble>.5){
            for(int i=0;i<2;i++){
                vec3 r=shoes[i];
                ao+=.59*pool((plane-r.xz)/vec2(.14,.178))*exp(-max(0.,r.y)*6.);
                ao+=.25*pool((plane-r.xz+vec2(-.06,.02))/vec2(.24,.22));
            }
            ao+=.72*pool((plane-postCenter)/vec2(.16));
        }
        if(toy.x>0.) ao+=.89*pool((plane-ball.xz-vec2(.01,0.))/vec2(.076,.056));
        for(int i=0;i<4;i++){
            vec4 r = feet[i];
            float height = max(0.,r.y-.018);
            ao += .64*pool((plane-r.xz)/(.058+height))*exp(-height*32.);
        }
        color = vec4(mix(plate,vec3(.195,.061,.051),min(.97,ao*opacity)),1.);
        return;
    }
    float edge=0.;
    float border=0.;
    float occlusion=0.;
    // A one-sided line follows the visible surface. Suppress edges between ink layers.
    for(int i=0;i<12;i++){
        float theta = float(i)*.5235988;
        vec2 d = vec2(cos(theta),sin(theta))*radius/size;
        float other = texture(depth,q+d).r;
        vec4 a = texture(paint,q+d*.69);
        border = max(border,step(.99998,other));
        if(self.a<4.5 && a.a<4.5) {
            float dz = texture(depth,q+d*.69).r-z;
            edge = max(edge,smoothstep(.011,.026,dz));
            if(abs(a.a-self.a)>.50)
                edge = max(edge,smoothstep(-.0008,.001,dz)*.87);
        }
        if(self.a>9.5 && self.a!=18. && self.a!=17.){
            float dz = texture(depth,q+d*.69).r-z;
            if(a.a>9.5 && a.a!=18. && a.a!=17.){
                if(abs(a.a-self.a)>.5)
                    edge=max(edge,.94*smoothstep(-.0005,.0014,dz));
                else edge=max(edge,.91*smoothstep(.017,.041,dz));
            }
            if(a.a<4.5) edge=max(edge,smoothstep(.003,.01,dz));
        }
        float h = z-texture(depth,q+d*4.4).r;
        occlusion += smoothstep(.001,.025,h)*(1.-smoothstep(.064,.15,h));
    }
    vec3 rgb=self.rgb;
    float joint = self.a>1.9 && self.a<2.5 ? smoothstep(2.,2.4,self.a) : 0.;
    if(self.a<4.5 || (self.a>9.5 && self.a!=18.)) rgb*=1.-.027*occlusion*(1.-joint);
    edge*=1.-.99*joint;
    float grain = fract(52.982*fract(dot(floor(px*.5),vec2(.06711056,.00583715))))-.5;
    color = vec4(mix(rgb,ink,max(border*.99,edge*.97))+.012*grain,1.);
}
