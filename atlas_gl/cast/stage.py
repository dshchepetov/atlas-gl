"""A small Atlas GL stage for the wardrobe. One draw palette per actor."""

import ctypes
import io
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from kit import number
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import glkit as gl
from OpenGL import GL as g
from OpenGL.GL.shaders import compileProgram, compileShader

VERT = """#version 450 core
layout(location=0) in vec3 point;
layout(location=1) in vec3 normal;
layout(location=2) in vec4 joints;
layout(location=3) in vec4 weights;
layout(location=4) in vec3 tint;
layout(location=5) in vec2 uv0;
layout(location=6) in vec2 kind;
layout(std430,binding=0) readonly buffer Deltas { vec4 delta[]; };
uniform mat4 bones[64], world, camera;
uniform float morph[64];
uniform int modes;
out vec3 N,P,C,rest;
out vec2 uv;
flat out int fabric;
void main(){
    mat4 pose=mat4(0);
    for(int k=0;k<4;k++) pose+=weights[k]*bones[int(joints[k])];
    vec3 q=point;
    int offset=int(kind.y);
    if(offset>=0){
        for(int i=0;i<modes;i++) q+=morph[i]*delta[offset+i].xyz;
    }
    rest=point;
    P=(world*pose*vec4(q,1)).xyz;
    N=normalize(mat3(world*pose)*normal);
    C=tint;
    uv=uv0;
    fabric=int(kind.x);
    gl_Position=camera*vec4(P,1);
}"""
FRAG = """#version 450 core
layout(binding=1) uniform sampler2D plaid;
in vec3 N,P,C,rest;
in vec2 uv;
flat in int fabric;
out vec4 color;
void main(){
    vec3 n=normalize(N);
    if(n.z<-.15)n=-n;
    vec3 c=C;
    if(fabric==1)c*=pow(texture(plaid,uv).rgb,vec3(1.7));
    if(fabric==2){
        vec2 st=rest.xy*vec2(12.,9.);
        vec2 s=abs(fract(st)-.5);
        float a=s.x+s.y;
        c*=mix(1.,.74,smoothstep(.35,.37,a)*(1.-smoothstep(.46,.48,a)));
        c+=.07*(1.-smoothstep(.014,.036,abs(a-.5)));
    }
    if(fabric==3)c*=.95+.05*cos(630.*rest.x);
    float d=dot(n,normalize(vec3(-.6,.9,.65)));
    float rim=pow(1.-clamp(n.z,0.,1.),3.);
    vec3 light=mix(vec3(.58,.52,.62),vec3(1.15,1.08,.97),smoothstep(-.4,.75,d));
    vec3 ink=vec3(.045,.018,.034);
    vec3 shaded=c*light+vec3(.22,.15,.07)*rim*max(n.y-n.x*.7,0.);
    if(fabric==4)shaded=c*(.83+.2*light);
    shaded=mix(shaded,ink,.60*smoothstep(.80,1.,rim));
    color=vec4(pow(clamp(shaded,0.,1.),vec3(1./2.2)),fabric==5?1.:(fabric==6?3.:6.));
}"""
SCREEN = """#version 450 core
out vec2 xy;
void main(){
    vec2 p=vec2(gl_VertexID%2,gl_VertexID/2);
    xy=2.*p-1.; gl_Position=vec4(xy,0,1);
}"""
PAPER = """#version 450 core
in vec2 xy;
uniform vec3 shadow;
uniform float aspect;
out vec4 color;
void main(){
    if(shadow.z>0.){
        vec2 uv=(xy-shadow.xy)*vec2(aspect,4.)/shadow.z;
        color=vec4(.26,.13,.14,.53*exp(-2.*dot(uv,uv)));
    } else{
        vec3 paper=mix(vec3(1,.855,.657),vec3(.85,.91,.86),smoothstep(-1.,1.,xy.y));
        paper+=.078-.061*dot(xy,xy);
        color=vec4(paper,1);
    }
}"""
POST = """#version 450 core
in vec2 xy;
uniform sampler2D image;
layout(binding=1) uniform sampler2D depthTex;
out vec4 color;
void main(){
    vec2 uv=xy*.5+.5,px=1./textureSize(image,0);
    float z=texture(depthTex,uv).r;
    float dz=0.;
    for(int x=-1;x<=1;x++)for(int y=-1;y<=1;y++){
        float q=texture(depthTex,uv+vec2(x,y)*px*2.).r;
        dz=max(dz,z-q);
    }
    vec3 c=texture(image,uv).rgb;
    color=vec4(mix(c,vec3(.16,.085,.12),.88*smoothstep(.008,.028,dz)),1.);
}"""


def program(vert, frag):
    return compileProgram(
        compileShader(vert, g.GL_VERTEX_SHADER),
        compileShader(frag, g.GL_FRAGMENT_SHADER),
    )


def target(width, height):
    t = gl.Target(width, height, fmt=g.GL_RGBA16F)
    gl.bind(1, t.depth)
    g.glTexParameteri(g.GL_TEXTURE_2D, g.GL_TEXTURE_COMPARE_MODE, g.GL_NONE)
    return t


class Draw:
    def __init__(self, m):
        self.model = m
        self.vao = g.glGenVertexArrays(1)
        g.glBindVertexArray(self.vao)
        verts, indices, deltas = [], [], []
        offset = cursor = 0
        self.modes = len(m.mesh.get("weights", []))
        for pr in m.parts:
            attrs = pr["attributes"]
            p = m.get(attrs["POSITION"])
            mat = m.doc["materials"][pr["material"]]
            tint = mat["pbrMetallicRoughness"]["baseColorFactor"][:3]
            label = mat["name"]
            kind = dict(
                Check=1,
                Cuff=1,
                Vest=2,
                Pants=3,
                Honey=4,
                Gleam=4,
                White=4,
                Coat=5,
                Cheeks=6,
            ).get(label, 0)
            uv = (
                m.get(attrs["TEXCOORD_0"])
                if "TEXCOORD_0" in attrs
                else np.zeros((len(p), 2))
            )
            spans = np.full(len(p), -1)
            if self.modes and len({t["POSITION"] for t in pr["targets"]}) > 1:
                xyz = np.stack([m.get(t["POSITION"]) for t in pr["targets"]], axis=1)
                spans = cursor + np.arange(len(p)) * self.modes
                deltas.append(xyz.reshape(-1, 3))
                cursor += len(p) * self.modes
            verts.append(
                np.column_stack(
                    [
                        p,
                        m.get(attrs["NORMAL"]),
                        m.get(attrs["JOINTS_0"]),
                        m.get(attrs["WEIGHTS_0"]),
                        np.tile(tint, (len(p), 1)),
                        uv,
                        np.full(len(p), kind),
                        spans,
                    ]
                )
            )
            indices.append(offset + m.get(pr["indices"]).ravel().astype("i4"))
            offset += len(p)

        def upload(where, data):
            buf = g.glGenBuffers(1)
            g.glBindBuffer(where, buf)
            g.glBufferData(where, data.nbytes, data, g.GL_STATIC_DRAW)
            return buf

        data = np.vstack(verts).astype("f4")
        upload(g.GL_ARRAY_BUFFER, data)
        at = 0
        for i, width in enumerate([3, 3, 4, 4, 3, 2, 2]):
            g.glEnableVertexAttribArray(i)
            g.glVertexAttribPointer(
                i, width, g.GL_FLOAT, False, data.shape[1] * 4, ctypes.c_void_p(at * 4)
            )
            at += width
        faces = np.concatenate(indices).astype("u4")
        self.count = len(faces)
        self.coat = None
        if m.base == "Cat":
            from groom import Coat

            tag = np.where(data[:, 19] == 5, 1.0, np.where(data[:, 19] == 6, 3.0, 0.0))
            packed = np.column_stack([data[:, :17], tag]).astype("f4")
            self.coat = Coat(
                packed,
                faces,
                program,
                [
                    m.materials[k]["pbrMetallicRoughness"]["baseColorFactor"][:3]
                    for k in ("Coat", "Cheeks")
                ],
            )
        upload(g.GL_ELEMENT_ARRAY_BUFFER, faces)
        delta = np.vstack(deltas) if deltas else np.zeros((1, 3))
        self.buffer = upload(
            g.GL_SHADER_STORAGE_BUFFER, np.pad(delta, ((0, 0), (0, 1))).astype("f4")
        )
        image = Image.new("RGBA", (1, 1), "white")
        if "images" in m.doc:
            view = m.doc["bufferViews"][m.doc["images"][0]["bufferView"]]
            start = view.get("byteOffset", 0)
            image = Image.open(
                io.BytesIO(m.buf[start : start + view["byteLength"]])
            ).convert("RGBA")
        self.plaid = gl.tex(*image.size, g.GL_RGBA8, np.asarray(image))
        gl.bind(1, self.plaid)
        for key in [g.GL_TEXTURE_WRAP_S, g.GL_TEXTURE_WRAP_T]:
            g.glTexParameteri(g.GL_TEXTURE_2D, key, g.GL_REPEAT)

    def draw(self, prog, world, action, time):
        pose, weights = self.model.pose(action, time)
        gl.matrix(prog, "world", world)
        g.glUniformMatrix4fv(
            g.glGetUniformLocation(prog, "bones[0]"),
            len(pose),
            True,
            np.asarray(pose, "f4"),
        )
        g.glUniform1i(g.glGetUniformLocation(prog, "modes"), self.modes)
        if self.modes:
            g.glUniform1fv(
                g.glGetUniformLocation(prog, "morph[0]"),
                self.modes,
                np.asarray(weights, "f4"),
            )
        gl.bind(1, self.plaid)
        g.glBindBufferBase(g.GL_SHADER_STORAGE_BUFFER, 0, self.buffer)
        g.glBindVertexArray(self.vao)
        g.glDrawElements(g.GL_TRIANGLES, self.count, g.GL_UNSIGNED_INT, None)
        return pose


def placement(m, actor, t):
    yaw = math.radians(actor.get("yaw", 0))
    c, s = math.cos(yaw), math.sin(yaw)
    size = actor.get("size", 1.0)
    action = actor["action"]
    time = max(0.0, actor.get("offset", 0) + t * actor.get("speed", 1))
    stride = m.actions[action].get("forward_metres", 0.0)
    dist = 0.0
    if actor.get("travel"):
        duration = float(m.get(m.clips[action]["samplers"][0]["input"])[-1, 0])
        cycles = time / duration
        dist = (
            stride * size * (cycles if m.actions[action]["loop"] else min(1.0, cycles))
        )
    world = np.eye(4)
    world[:3, :3] = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) * size
    world[:3, 3] = (
        actor.get("x", 0) + s * dist,
        actor.get("y", 0),
        actor.get("z", 0) + c * dist,
    )
    return world, action, time


def render(spec, models, path, second, width=1200, fps=30):
    if path.exists():
        raise FileExistsError(path)
    if not spec.get("actors"):
        raise ValueError("Provide at least one actor to render")
    height = width * 3 // 4
    aspect = width / height
    span = number(spec.get("height", 1.82), 0.12, 40)
    center = number(spec.get("center", 0.73), -10, 10)
    dur = number(spec.get("duration", 2), 0.1, 120)
    movie = path.suffix == ".mp4"
    if movie and not shutil.which("ffmpeg"):
        raise ValueError("Video export needs FFmpeg")
    gl.W, gl.H = 2 * width, 2 * height
    win = gl.setup()
    try:
        g.glBindVertexArray(g.glGenVertexArrays(1))
        paper, prog, post = (
            program(SCREEN, PAPER),
            program(VERT, FRAG),
            program(SCREEN, POST),
        )
        scene = target(gl.W, gl.H)
        finish = target(gl.W, gl.H)
        actors = {a["profile"]: None for a in spec["actors"]}
        for key in actors:
            actors[key] = Draw(models[key])
        scale = 2 / span
        tilt = 0.115
        camera = np.array(
            [
                [scale / aspect, 0, 0, 0],
                [0, scale, -tilt * scale, -center * scale],
                [0, -tilt * 0.3, -0.3, center * tilt * 0.3],
                [0, 0, 0, 1],
            ]
        )
        g.glDisable(g.GL_CULL_FACE)

        def frame(t):
            scene.use()
            g.glClear(g.GL_DEPTH_BUFFER_BIT | g.GL_COLOR_BUFFER_BIT)
            g.glDisable(g.GL_DEPTH_TEST)
            g.glUseProgram(paper)
            gl.u(paper, "aspect", aspect)
            gl.u(paper, "shadow", 0, 0, 0)
            g.glDrawArrays(g.GL_TRIANGLE_STRIP, 0, 4)
            g.glEnable(g.GL_BLEND)
            g.glBlendFunc(g.GL_SRC_ALPHA, g.GL_ONE_MINUS_SRC_ALPHA)
            queue = []
            for actor in spec["actors"]:
                draw = actors[actor["profile"]]
                world, action, time = placement(draw.model, actor, t)
                x, y, *_ = camera @ world[:, 3]
                gl.u(paper, "shadow", x, y, 0.39 * scale * actor.get("size", 1))
                g.glDrawArrays(g.GL_TRIANGLE_STRIP, 0, 4)
                queue.append((draw, world, action, time))
            g.glDisable(g.GL_BLEND)
            g.glEnable(g.GL_DEPTH_TEST)
            g.glUseProgram(prog)
            gl.matrix(prog, "camera", camera)
            coats = []
            for draw, *args in queue:
                pose = draw.draw(prog, *args)
                if draw.coat:
                    coats.append((draw.coat, args[0], pose))
            finish.use()
            g.glDisable(g.GL_DEPTH_TEST)
            g.glUseProgram(post)
            gl.bind(0, scene.tex)
            gl.bind(1, scene.depth)
            g.glDrawArrays(g.GL_TRIANGLE_STRIP, 0, 4)
            for coat, world, pose in coats:
                coat.draw(camera, world, scale, scene, pose)
            raw = g.glReadPixels(0, 0, gl.W, gl.H, g.GL_RGB, g.GL_UNSIGNED_BYTE)
            image = Image.frombytes("RGB", (gl.W, gl.H), raw, "raw", "RGB", 0, -1)
            return image.resize((width, height), Image.Resampling.LANCZOS)

        if movie:
            cmd = [
                "ffmpeg",
                "-v",
                "error",
                "-n",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{width}x{height}",
                "-r",
                str(fps),
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "15",
                "-movflags",
                "+faststart",
                str(path),
            ]
            with subprocess.Popen(cmd, stdin=subprocess.PIPE) as pipe:
                for i in range(round(dur * fps)):
                    pipe.stdin.write(frame(i / fps).tobytes())
                pipe.stdin.close()
                if pipe.wait():
                    raise RuntimeError("Movie encode failed")
        else:
            frame(second).save(path)
    finally:
        if win:
            gl.glfw.destroy_window(win)
        gl.glfw.terminate()
