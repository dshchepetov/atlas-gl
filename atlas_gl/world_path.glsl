// Project a depth-tested strip. The extra rows extend beyond the endpoints
// in output pixels, so the two half-discs stay round at any viewing angle.
#ifdef VERTEX
uniform mat4 vp;
uniform vec2 canvas;
uniform float lastRow;
uniform vec3 tip, tipTangent;
layout(location=0) in vec3 point;
layout(location=1) in vec3 tangent;
noperspective out vec2 local;
noperspective out vec2 fromTip;

void main() {
    float row = float(gl_VertexID / 2 - 1);
    float side = (gl_VertexID % 2 == 0) ? -1.0 : 1.0;
    vec4 head = vp * vec4(tip, 1.);
    vec4 a = row >= lastRow ? head : vp * vec4(point, 1.);
    vec4 d = vp * vec4(row >= lastRow ? tipTangent : tangent, 0.);
    vec2 axis = (d.xy * a.w - a.xy * d.w) * canvas;
    vec2 dir = dot(axis, axis) > 1e-14 ? normalize(axis) : vec2(1., 0.);
    float extension = row < 0. ? -1. : (row > lastRow ? 1. : 0.);
    local = vec2(side, extension) * 22.;
    vec2 offset = vec2(-dir.y, dir.x) * local.x + dir * local.y;
    a.xy += offset * 2. * a.w / canvas;
    fromTip = head.w > 0. && abs(a.w) > 1e-6
        ? (a.xy / a.w - head.xy / head.w) * canvas * .5 : vec2(1e4);
    gl_Position = a;
}
#else
noperspective in vec2 local;
noperspective in vec2 fromTip;
uniform float opacity;
out vec4 color;

void main() {
    // Inside the strip local.y is zero. On the caps this becomes radial distance.
    float x = length(local);
    float r2 = dot(fromTip, fromTip);
    float focus = exp(-r2 / 105.);
    float core = 1. - smoothstep(1.7, 3.3, x - 2.1 * focus);
    float rim = 1. - smoothstep(4., 6.6, x - 3.4 * focus);
    float glow = .7 * exp(-x * .17) + .4 * exp(-r2 / 208.);
    vec3 amber = mix(vec3(.58,.095,.006), vec3(3.9,.46,.016), rim);
    vec3 light = mix(amber, vec3(5.,3.1,.86) + focus * vec3(1.,1.4,1.3), core);
    color = vec4(light, opacity * min(1., rim + glow) * (1. - smoothstep(15., 21., x)));
}
#endif
