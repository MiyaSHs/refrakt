# SPDX-License-Identifier: MIT-0
"""Headless OpenGL renderer for the synthetic studio (moderngl, EGL standalone context: no window, no display).

Two passes per frame over the same geometry and the same alpha test:
  1. colour: 4x MSAA, model textures, shading `unlit` | `toon` | `lambert` (+ rim), optional inverted-hull
     outlines (back faces pushed out along the screen-space normal, drawn dark). Styled lighting (light["mode"] = 1,
     lighting.py): up to 4 directional / point / spot lights, lambert / half-lambert / banded cel ramps, Blinn or
     toon specular, hard or soft rim, hemispherical ambient, one shadow-mapped light (characters and seats cast,
     everything lit receives: self-shadowing and contact shadows on floors / plates) and screen-space AO from the
     label pass (RGB only);
  2. labels: single sample (pixel centres, like a game's depth buffer): linear view z, instance id (0 = backdrop,
     1..n characters), view-space normal. Inverse depth = 1 / z where something was drawn.
Alpha: materials with alphaMode MASK/BLEND are alpha-TESTED in both passes (cutoff = alphaCutoff or 0.5), so
depth is written exactly where colour is.
"""
import math
import os

import numpy as np

try:
    import moderngl
except ImportError:  # pragma: no cover - only the renderer needs it
    moderngl = None

VS = """
#version 330
uniform mat4 M; uniform mat4 V; uniform mat4 P;
uniform float outline; uniform vec2 res; uniform vec2 uv_scale;
in vec3 in_pos; in vec3 in_nrm; in vec2 in_uv;
out vec2 v_uv; out vec3 v_nw; out vec3 v_vp; out vec3 v_w;
void main() {
    vec4 w = M * vec4(in_pos, 1.0);
    vec3 nw = normalize(mat3(M) * in_nrm);
    vec4 vp = V * w;
    vec4 c = P * vp;
    if (outline > 0.0) {
        vec3 nv = mat3(V) * nw;
        vec2 d = nv.xy; float l = length(d);
        if (l > 1e-5) c.xy += d / l * outline * 2.0 / res * c.w;
    }
    gl_Position = c;
    v_uv = in_uv * uv_scale; v_nw = nw; v_vp = vp.xyz; v_w = w.xyz;
}
"""

FS_COMMON = """
#version 330
uniform sampler2D tex; uniform vec4 factor; uniform int alpha_test; uniform float cutoff;
uniform float outline; uniform mat4 V;
in vec2 v_uv; in vec3 v_nw; in vec3 v_vp; in vec3 v_w;
"""

FS_COLOUR = FS_COMMON + """
uniform int shading;            // 0 unlit, 1 toon, 2 lambert, 3 half-lambert
uniform vec3 L; uniform vec3 light_col; uniform vec3 amb_col; uniform vec3 shadow_col;
uniform float toon_edge; uniform float toon_soft; uniform float rim; uniform vec3 outline_col;
uniform int lit;                // 0 = ignore lighting for this object (sky)
// styled lighting (mode 1, lighting.py)
uniform int mode;
uniform vec3 eye;
uniform int n_lights;
uniform vec4 l_pos[4];          // w = 0: direction towards the light; w = 1: position
uniform vec3 l_col[4];
uniform vec4 l_spot[4];         // xyz: spot axis (light -> scene), w: cos of the outer cone (<= -1: omni)
uniform float l_range[4];       // point falloff distance (0: none)
uniform int shadow_idx;         // light with the shadow map (-1: none)
uniform sampler2DShadow smap; uniform mat4 SVP; uniform float s_bias; uniform float s_soft; uniform float s_nofs;
uniform float s_dark;
uniform vec3 sky_amb; uniform vec3 gnd_amb;
uniform int model;              // 0 lambert, 1 half-lambert, 2 cel ramp
uniform int bands; uniform float band_soft; uniform float band_floor;
uniform float spec; uniform float shin; uniform int spec_toon;
uniform vec3 rim_col; uniform float rim_pow; uniform float rim_hard;
uniform float unlit_gain;
out vec4 frag;

float shadow_at(vec3 N, vec3 Ld) {
    float ndl = clamp(dot(N, Ld), 0.0, 1.0);
    vec4 s = SVP * vec4(v_w + N * s_nofs * (1.0 - ndl), 1.0);
    if (s.w <= 0.0) return 1.0;
    vec3 p = s.xyz / s.w * 0.5 + 0.5;
    if (p.x < 0.0 || p.x > 1.0 || p.y < 0.0 || p.y > 1.0 || p.z < 0.0) return 1.0;
    float ref = min(p.z, 1.0) - s_bias * (1.0 + 2.0 * (1.0 - ndl));
    vec2 ts = s_soft / vec2(textureSize(smap, 0));
    float acc = 0.0;
    for (int i = -1; i <= 1; ++i)
        for (int j = -1; j <= 1; ++j)
            acc += texture(smap, vec3(p.xy + vec2(i, j) * ts, ref));
    return mix(1.0, acc / 9.0, s_dark);
}

float ramp(float d, float sh) {
    if (model == 0) return max(d, 0.0) * sh;
    if (model == 1) return pow(d * 0.5 + 0.5, 2.0) * sh;
    float y = clamp((d * 0.5 + 0.5) * sh, 0.0, 1.0);   // cast shadows fall into the dark band
    float f = 0.0;
    int nb = max(bands, 2);
    for (int k = 1; k < nb; ++k) {
        float t = float(k) / float(nb);
        f += smoothstep(t - band_soft, t + band_soft, y);
    }
    return mix(band_floor, 1.0, f / float(nb - 1));
}

void main() {
    vec4 t = texture(tex, v_uv) * factor;
    if (alpha_test == 1 && t.a < cutoff) discard;
    if (outline > 0.0) { frag = vec4(t.rgb * outline_col, 1.0); return; }
    vec3 N = normalize(v_nw); if (!gl_FrontFacing) N = -N;
    vec3 c = t.rgb;
    if (mode == 1) {
        if (lit == 0) { frag = vec4(c * unlit_gain, 1.0); return; }
        vec3 Vd = normalize(eye - v_w);
        vec3 diff = mix(gnd_amb, sky_amb, N.y * 0.5 + 0.5);
        vec3 sp = vec3(0.0);
        for (int i = 0; i < 4; ++i) {
            if (i >= n_lights) break;
            vec3 Ld; float att = 1.0;
            if (l_pos[i].w > 0.5) {
                vec3 dv = l_pos[i].xyz - v_w; float dist = length(dv); Ld = dv / max(dist, 1e-5);
                if (l_range[i] > 0.0) att = 1.0 / (1.0 + pow(dist / l_range[i], 2.0));
                if (l_spot[i].w > -1.0) {
                    float cs = dot(-Ld, l_spot[i].xyz);
                    att *= smoothstep(l_spot[i].w, mix(l_spot[i].w, 1.0, 0.35), cs);
                }
            } else Ld = normalize(l_pos[i].xyz);
            float sh = (i == shadow_idx) ? shadow_at(N, Ld) : 1.0;
            float d = dot(N, Ld);
            diff += l_col[i] * ramp(d, sh) * att;
            if (spec > 0.0 && d > 0.0) {
                float s = pow(max(dot(N, normalize(Ld + Vd)), 0.0), shin);
                if (spec_toon == 1) s = smoothstep(0.45, 0.55, s);
                sp += l_col[i] * s * spec * sh * att;
            }
        }
        c = t.rgb * diff + sp;
        if (rim_pow > 0.0) {
            float r = 1.0 - clamp(dot(N, Vd), 0.0, 1.0);
            r = rim_hard > 0.0 ? smoothstep(rim_hard - 0.03, rim_hard + 0.03, r) : pow(r, rim_pow);
            c += r * rim_col * (0.35 + 0.65 * t.rgb);
        }
        frag = vec4(c, 1.0);
        return;
    }
    if (lit == 1 && shading != 0) {
        float d = dot(N, normalize(L));
        vec3 s;
        if (shading == 1) s = mix(shadow_col, light_col, smoothstep(toon_edge - toon_soft, toon_edge + toon_soft, d));
        else if (shading == 2) s = amb_col + light_col * max(d, 0.0);
        else s = amb_col + light_col * pow(d * 0.5 + 0.5, 2.0);
        c *= s;
        if (rim > 0.0) {
            vec3 Nv = normalize(mat3(V) * N);
            float r = pow(1.0 - clamp(Nv.z, 0.0, 1.0), 4.0);
            c += rim * r * light_col * t.rgb;
        }
    }
    frag = vec4(c, 1.0);
}
"""

VS_SHADOW = """
#version 330
uniform mat4 M; uniform mat4 SVP; uniform vec2 uv_scale;
in vec3 in_pos; in vec3 in_nrm; in vec2 in_uv;
out vec2 v_uv;
void main() { gl_Position = SVP * (M * vec4(in_pos, 1.0)); v_uv = in_uv * uv_scale; }
"""

FS_SHADOW = """
#version 330
uniform sampler2D tex; uniform vec4 factor; uniform int alpha_test; uniform float cutoff;
in vec2 v_uv;
void main() { if (alpha_test == 1 && (texture(tex, v_uv) * factor).a < cutoff) discard; }
"""

VS_QUAD = """
#version 330
out vec2 uv;
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    uv = p;
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
"""

# Screen-space AO (normal-oriented hemisphere, Crytek / Chapman style) from the label pass: linear view z and view
# normals. Output 1 = unoccluded.
FS_AO = """
#version 330
uniform sampler2D zt; uniform sampler2D nt; uniform vec2 f; uniform float radius; uniform float bias;
uniform vec3 kern[16];
in vec2 uv; out float ao;
float hash(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
void main() {
    float z = texture(zt, uv).r;
    if (z <= 0.0) { ao = 1.0; return; }
    vec2 ndc = uv * 2.0 - 1.0;
    vec3 P = vec3(ndc.x * z / f.x, ndc.y * z / f.y, -z);
    vec3 N = normalize(texture(nt, uv).xyz * 2.0 - 1.0);
    if (dot(N, -P) < 0.0) N = -N;  // inside faces (sky dome) are labelled back-facing: face the camera
    float a = hash(gl_FragCoord.xy) * 6.2831853;
    vec3 rv = vec3(cos(a), sin(a), 0.0);
    vec3 T = rv - N * dot(rv, N);
    T = length(T) > 1e-4 ? normalize(T) : normalize(cross(N, vec3(0.0, 1.0, 0.0)));
    vec3 B = cross(N, T);
    float occ = 0.0;
    for (int i = 0; i < 16; ++i) {
        vec3 S = P + (T * kern[i].x + B * kern[i].y + N * kern[i].z) * radius;
        if (S.z >= -1e-3) continue;
        vec2 su = vec2(S.x * f.x / -S.z, S.y * f.y / -S.z) * 0.5 + 0.5;
        if (su.x < 0.0 || su.x > 1.0 || su.y < 0.0 || su.y > 1.0) continue;
        float zs = texture(zt, su).r;
        if (zs <= 0.0) continue;
        float range = smoothstep(0.0, 1.0, radius / abs(z - zs));
        occ += (zs < -S.z - bias ? 1.0 : 0.0) * range;
    }
    ao = 1.0 - occ / 16.0;
}
"""


FS_LABEL = FS_COMMON + """
uniform float iid;
layout(location = 0) out float o_z;
layout(location = 1) out float o_id;
layout(location = 2) out vec4 o_n;
void main() {
    vec4 t = texture(tex, v_uv) * factor;
    if (alpha_test == 1 && t.a < cutoff) discard;
    vec3 N = normalize(v_nw); if (!gl_FrontFacing) N = -N;
    vec3 Nv = normalize(mat3(V) * N);
    o_z = -v_vp.z;
    o_id = iid / 255.0;
    o_n = vec4(Nv * 0.5 + 0.5, 1.0);
}
"""


def perspective(fov_y_deg, aspect, near, far):
    f = 1.0 / math.tan(math.radians(fov_y_deg) / 2)
    return np.array([[f / aspect, 0, 0, 0], [0, f, 0, 0],
                     [0, 0, (far + near) / (near - far), 2 * far * near / (near - far)], [0, 0, -1, 0]], np.float32)


def look_at(eye, target, up=(0, 1, 0)):
    eye, target, up = (np.asarray(x, np.float64) for x in (eye, target, up))
    f = target - eye
    f /= np.linalg.norm(f)
    s = np.cross(f, up)
    if np.linalg.norm(s) < 1e-6:
        s = np.cross(f, (0, 0, 1))
    s /= np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3] = s, u, -f
    m[:3, 3] = -m[:3, :3] @ eye
    return m.astype(np.float32)


class Part:
    """One drawable chunk: interleaved (pos3, nrm3, uv2) float32 + texture + material flags."""

    def __init__(self, data, tex, factor=(1, 1, 1, 1), alpha_test=False, cutoff=0.5, double=False):
        self.data, self.tex, self.factor = data, tex, tuple(float(x) for x in factor)
        self.alpha_test, self.cutoff, self.double = alpha_test, cutoff, double
        self.vbo = None
        self.ibo = None
        self.vaos = {}


class Mesh:
    """A set of parts in a shared model space, plus a point sample for framing."""

    def __init__(self, parts, points, name=""):
        self.parts, self.points, self.name = parts, points, name
        lo, hi = points.min(0), points.max(0)
        self.lo, self.hi = lo, hi
        self.vram = 0


def load_gltf(path, max_tex=1024):
    """GLB/glTF/VRM -> (list of (data, PIL image or None, factor, alpha_mode, cutoff, double)), points."""
    import trimesh
    sc = trimesh.load(path, force="scene", process=False, file_type="glb" if path.lower().endswith(".vrm") else None)
    out, pts = [], []
    for node in sc.graph.nodes_geometry:
        T, gname = sc.graph[node]
        g = sc.geometry[gname]
        if not hasattr(g, "faces") or len(g.faces) == 0:
            continue
        v = np.asarray(g.vertices, np.float64)
        vw = (T[:3, :3] @ v.T).T + T[:3, 3]
        try:
            n = np.asarray(g.vertex_normals, np.float64)
        except Exception:  # noqa: BLE001
            n = np.zeros_like(v)
            n[:, 1] = 1
        nw = (np.linalg.inv(T[:3, :3]).T @ n.T).T
        nw /= np.linalg.norm(nw, axis=1, keepdims=True).clip(1e-9)
        vis = g.visual
        uv = getattr(vis, "uv", None)
        uv = np.zeros((len(v), 2)) if uv is None or len(uv) != len(v) else np.asarray(uv, np.float64)
        mat = getattr(vis, "material", None)
        img, factor, mode, cut, double = None, (1, 1, 1, 1), "OPAQUE", 0.5, False
        if mat is not None:
            img = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
            bf = getattr(mat, "baseColorFactor", None)
            if bf is not None:
                bf = np.asarray(bf, np.float64)
                factor = tuple(bf / 255.0 if bf.max() > 1.0 else bf)
            mode = (getattr(mat, "alphaMode", None) or "OPAQUE").upper()
            cut = getattr(mat, "alphaCutoff", None) or 0.5
            double = bool(getattr(mat, "doubleSided", False))
        f = np.asarray(g.faces, np.int64)
        # glTF uv origin is top-left; GL textures uploaded top row first -> flip v
        data = (np.concatenate([vw, nw, np.stack([uv[:, 0], 1.0 - uv[:, 1]], 1)], 1).astype(np.float32),
                f.reshape(-1).astype(np.uint32))
        if img is not None and max(img.size) > max_tex:
            s = max_tex / max(img.size)
            img = img.resize((max(1, int(img.size[0] * s)), max(1, int(img.size[1] * s))))
        out.append((data, img, factor, mode, cut, double))
        pts.append(vw[:: max(1, len(vw) // 3000)])
    pts = np.concatenate(pts, 0)
    if len(pts) > 6000:
        pts = pts[np.random.default_rng(0).choice(len(pts), 6000, replace=False)]
    return out, pts.astype(np.float32)


class Renderer:
    def __init__(self, w, h, samples=4):
        if moderngl is None:
            raise RuntimeError("moderngl missing (pip install moderngl)")
        self.ctx = moderngl.create_standalone_context(backend="egl")
        self.w, self.h = w, h
        ctx = self.ctx
        self.prog_c = ctx.program(vertex_shader=VS, fragment_shader=FS_COLOUR)
        self.prog_l = ctx.program(vertex_shader=VS, fragment_shader=FS_LABEL)
        self.prog_s = ctx.program(vertex_shader=VS_SHADOW, fragment_shader=FS_SHADOW)
        self.prog_ao = ctx.program(vertex_shader=VS_QUAD, fragment_shader=FS_AO)
        self.vao_quad = ctx.vertex_array(self.prog_ao, [])
        self._smap = None
        self._ao_fbo = None
        self.samples = samples
        self.white = ctx.texture((1, 1), 4, bytes([255, 255, 255, 255]))
        self._tex_cache = {}
        self.resize(w, h)

    def release(self):
        """Free the whole GL context (the NVIDIA driver keeps some freed buffer memory pooled per context)."""
        self.ctx.release()

    def resize(self, w, h):
        ctx = self.ctx
        self.w, self.h = w, h
        for k in ("fbo_ms", "fbo_rs", "fbo_l"):
            if getattr(self, k, None) is not None:
                getattr(self, k).release()
        self.fbo_ms = ctx.framebuffer(ctx.renderbuffer((w, h), 4, samples=self.samples),
                                      ctx.depth_renderbuffer((w, h), samples=self.samples))
        self.fbo_rs = ctx.framebuffer(ctx.renderbuffer((w, h), 4))
        self.fbo_l = ctx.framebuffer([ctx.texture((w, h), 1, dtype="f4"), ctx.texture((w, h), 1, dtype="f1"),
                                      ctx.texture((w, h), 4, dtype="f1")], ctx.depth_texture((w, h)))
        if getattr(self, "_ao_fbo", None) is not None:
            self._ao_fbo.release()
            self._ao_fbo = None

    # ------------------------------------------------------------------ uploads
    def texture(self, img, key=None, repeat=True):
        if img is None:
            return self.white
        if key is not None and key in self._tex_cache:
            return self._tex_cache[key]
        if not isinstance(img, np.ndarray):
            img = np.asarray(img.convert("RGBA"))
        if img.ndim == 2:
            img = np.stack([img] * 3, -1)
        t = self.ctx.texture((img.shape[1], img.shape[0]), img.shape[2], np.ascontiguousarray(img, np.uint8).tobytes(),
                             alignment=1)
        t.build_mipmaps()
        t.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        t.anisotropy = 8.0
        t.repeat_x = t.repeat_y = repeat
        if key is not None:
            self._tex_cache[key] = t
        return t

    def mesh(self, parts_raw, points, name=""):
        parts = []
        vram = 0
        seen_img = set()
        for data, img, factor, mode, cut, double in parts_raw:
            alpha = mode in ("MASK", "BLEND") and img is not None and _has_alpha(img)
            if mode in ("MASK", "BLEND") and img is None and factor[3] < 0.5:
                continue  # fully transparent untextured material
            tex = self.texture(img, key=(name, id(img)) if img is not None else None)
            p = Part(data, tex, factor, alpha, float(cut if mode == "MASK" else 0.5), double)
            if isinstance(data, tuple):  # indexed (verts (N, 8), idx uint32)
                verts, idx = data
                p.vbo = self.ctx.buffer(np.ascontiguousarray(verts, np.float32).tobytes())
                p.ibo = self.ctx.buffer(np.ascontiguousarray(idx, np.uint32).tobytes())
                vram += verts.nbytes + idx.nbytes
            else:
                p.vbo = self.ctx.buffer(data.tobytes())
                vram += data.nbytes
            if img is not None and id(img) not in seen_img:
                seen_img.add(id(img))
                vram += img.size[0] * img.size[1] * 4 * 4 // 3 + 4096
            parts.append(p)
        m = Mesh(parts, points, name)
        m.vram = vram
        return m

    def release_mesh(self, m):
        for p in m.parts:
            for v in p.vaos.values():
                v.release()
            if p.vbo is not None:
                p.vbo.release()
            if p.ibo is not None:
                p.ibo.release()
        for k in [k for k in self._tex_cache if isinstance(k, tuple) and k[0] == m.name]:
            self._tex_cache.pop(k).release()

    def _vao(self, p, prog):
        k = id(prog)
        if k not in p.vaos:
            # attributes a program does not use (the shadow pass has no normals) are skipped in the layout
            fmt, names = [], []
            for f, n in (("3f", "in_pos"), ("3f", "in_nrm"), ("2f", "in_uv")):
                if n in prog:
                    fmt.append(f)
                    names.append(n)
                else:
                    fmt.append(f[0] + "x4")
            p.vaos[k] = self.ctx.vertex_array(prog, [(p.vbo, " ".join(fmt), *names)],
                                              index_buffer=p.ibo, index_element_size=4)
        return p.vaos[k]

    # ------------------------------------------------------------------ drawing
    def _draw(self, prog, objs, V, P, outline_pass, light=None):
        ctx = self.ctx
        _set(prog, "V", V.T.tobytes())
        _set(prog, "P", P.T.tobytes())
        _set(prog, "res", (float(self.w), float(self.h)))
        for o in objs:
            ow = o.get("outline", 0.0) if outline_pass else 0.0
            if outline_pass and ow <= 0:
                continue
            _set(prog, "M", np.asarray(o["M"], np.float32).T.tobytes())
            _set(prog, "outline", float(ow))
            _set(prog, "uv_scale", tuple(o.get("uv_scale", (1.0, 1.0))))
            _set(prog, "iid", float(o.get("iid", 0)))
            _set(prog, "lit", int(o.get("lit", 1)))
            if light is not None:
                _set(prog, "outline_col", tuple(o.get("outline_col", (0.25, 0.2, 0.2))))
            for p in o["mesh"].parts:
                if outline_pass:
                    ctx.enable(moderngl.CULL_FACE)
                    ctx.front_face = "cw"  # cull front faces: draw the pushed-out back hull
                elif p.double or o.get("double", False):
                    ctx.disable(moderngl.CULL_FACE)
                else:
                    ctx.enable(moderngl.CULL_FACE)
                    ctx.front_face = "ccw"
                p.tex.use(0)
                _set(prog, "tex", 0)
                f = p.factor if o.get("tint") is None else tuple(a * b for a, b in zip(p.factor, o["tint"]))
                _set(prog, "factor", f)
                _set(prog, "alpha_test", int(p.alpha_test))
                _set(prog, "cutoff", float(p.cutoff))
                self._vao(p, prog).render(moderngl.TRIANGLES)
        ctx.front_face = "ccw"

    def render(self, objs, V, P, light, labels=True, normals=True):
        """objs: list of {"mesh", "M", "iid", "outline" px, "outline_col", "lit", "uv_scale", "tint", "double",
        "cast" (shadow caster; default: characters, iid > 0)}.
        light, legacy (mode 0): {"shading", "L", "light_col", "amb_col", "shadow_col", "toon_edge", "toon_soft", "rim"}.
        light, styled (mode 1): lighting.py (lights, shadow, ramp, specular, rim, hemispherical ambient, ao).
        -> dict rgb uint8 (H,W,3), z float32 (H,W) (0 = nothing drawn), iid uint8, normal uint8 (H,W,3);
        with styled AO also "ao" float32 (H,W) (already multiplied into rgb)."""
        ctx = self.ctx
        ctx.enable(moderngl.DEPTH_TEST)
        pc = self.prog_c
        styled = int(light.get("mode", 0)) == 1
        _set(pc, "mode", int(styled))
        if styled:
            self._set_styled(pc, light, objs)
        else:
            for k in ("L", "light_col", "amb_col", "shadow_col"):
                _set(pc, k, tuple(float(x) for x in light[k]))
            _set(pc, "shading", int(light["shading"]))
            _set(pc, "toon_edge", float(light["toon_edge"]))
            _set(pc, "toon_soft", float(light["toon_soft"]))
            _set(pc, "rim", float(light["rim"]))
        self._shadow_tex().use(1)  # the shadow sampler always sees a depth texture on its own unit
        _set(pc, "smap", 1)
        self.fbo_ms.use()
        ctx.clear(0, 0, 0, 1, depth=1.0)
        self._draw(pc, objs, V, P, False, light)
        self._draw(pc, objs, V, P, True, light)
        ctx.copy_framebuffer(self.fbo_rs, self.fbo_ms)
        rgb = np.frombuffer(self.fbo_rs.read(components=3), np.uint8).reshape(self.h, self.w, 3)[::-1]
        out = {"rgb": rgb}
        ao_p = light.get("ao") if styled else None
        if labels or ao_p:
            self.fbo_l.use()
            ctx.clear(0, 0, 0, 0, depth=1.0)
            self._draw(self.prog_l, objs, V, P, False)
            self._draw(self.prog_l, objs, V, P, True)
        if labels:
            z = np.frombuffer(self.fbo_l.read(attachment=0, components=1, dtype="f4"), np.float32)
            iid = np.frombuffer(self.fbo_l.read(attachment=1, components=1), np.uint8)
            out["z"] = z.reshape(self.h, self.w)[::-1]
            out["iid"] = iid.reshape(self.h, self.w)[::-1]
            if normals:
                nrm = np.frombuffer(self.fbo_l.read(attachment=2, components=3), np.uint8)
                out["normal"] = nrm.reshape(self.h, self.w, 3)[::-1]
        if ao_p:
            ao = self._ssao(P, ao_p)
            out["ao"] = ao
            out["rgb"] = np.clip(rgb.astype(np.float32) * ao[..., None] + 0.5, 0, 255).astype(np.uint8)
        return out

    # ------------------------------------------------------------------ styled lighting helpers
    def _set_styled(self, pc, light, objs):
        lights = light["lights"][:4]
        pos = np.zeros((4, 4), np.float32)
        col = np.zeros((4, 3), np.float32)
        spot = np.zeros((4, 4), np.float32)
        spot[:, 3] = -2.0
        rng_ = np.zeros(4, np.float32)
        for i, l in enumerate(lights):
            if l["type"] == "dir":
                pos[i] = (*l["dir"], 0.0)
            else:
                pos[i] = (*l["pos"], 1.0)
                rng_[i] = l.get("range", 0.0)
                if l.get("spot_cos") is not None:
                    spot[i] = (*l["axis"], l["spot_cos"])
            col[i] = l["col"]
        _set(pc, "n_lights", len(lights))
        for k, v in (("l_pos", pos), ("l_col", col), ("l_spot", spot), ("l_range", rng_)):
            if k in pc:
                pc[k].write(v.tobytes())
        _set(pc, "eye", tuple(float(x) for x in light["eye"]))
        _set(pc, "sky_amb", tuple(float(x) for x in light["sky_amb"]))
        _set(pc, "gnd_amb", tuple(float(x) for x in light["gnd_amb"]))
        _set(pc, "model", {"lambert": 0, "half_lambert": 1, "cel": 2}[light["model"]])
        _set(pc, "bands", int(light.get("bands", 2)))
        _set(pc, "band_soft", float(light.get("band_soft", 0.02)))
        _set(pc, "band_floor", float(light.get("band_floor", 0.0)))
        _set(pc, "spec", float(light.get("spec", 0.0)))
        _set(pc, "shin", float(light.get("shin", 32.0)))
        _set(pc, "spec_toon", int(light.get("spec_toon", 0)))
        _set(pc, "rim_col", tuple(float(x) for x in light.get("rim_col", (0, 0, 0))))
        _set(pc, "rim_pow", float(light.get("rim_pow", 0.0)))
        _set(pc, "rim_hard", float(light.get("rim_hard", 0.0)))
        _set(pc, "unlit_gain", float(light.get("unlit_gain", 1.0)))
        sh = light.get("shadow")
        if sh:
            self._shadow_pass(sh, objs)
            _set(pc, "SVP", np.asarray(sh["SVP"], np.float32).T.tobytes())
            _set(pc, "shadow_idx", int(sh["light"]))
            _set(pc, "s_bias", float(sh.get("bias", 0.0015)))
            _set(pc, "s_soft", float(sh.get("soft", 1.0)))
            _set(pc, "s_nofs", float(sh.get("normal_offset", 0.01)))
            _set(pc, "s_dark", float(sh.get("dark", 1.0)))
        else:
            _set(pc, "shadow_idx", -1)

    def _shadow_tex(self, size=2048):
        if self._smap is None:
            ctx = self.ctx
            self._smap = ctx.depth_texture((size, size))
            self._smap.compare_func = "<="
            self._smap.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self._smap.repeat_x = self._smap.repeat_y = False
            self._sfbo = ctx.framebuffer(depth_attachment=self._smap)
        return self._smap

    def _shadow_pass(self, sh, objs):
        ctx = self.ctx
        self._shadow_tex()
        self._sfbo.use()
        ctx.clear(depth=1.0)
        ctx.disable(moderngl.CULL_FACE)  # both faces cast: thin cloth / hair cards do not leak light
        ps = self.prog_s
        _set(ps, "SVP", np.asarray(sh["SVP"], np.float32).T.tobytes())
        for o in objs:
            if not o.get("cast", o.get("iid", 0) > 0):
                continue
            _set(ps, "M", np.asarray(o["M"], np.float32).T.tobytes())
            _set(ps, "uv_scale", tuple(o.get("uv_scale", (1.0, 1.0))))
            for p in o["mesh"].parts:
                p.tex.use(0)
                _set(ps, "tex", 0)
                _set(ps, "factor", p.factor)
                _set(ps, "alpha_test", int(p.alpha_test))
                _set(ps, "cutoff", float(p.cutoff))
                self._vao(p, ps).render(moderngl.TRIANGLES)

    def _ssao(self, P, ao_p):
        import cv2
        ctx = self.ctx
        w, h = self.w, self.h
        if self._ao_fbo is None:
            self._ao_tex = ctx.texture((w, h), 1, dtype="f1")
            self._ao_fbo = ctx.framebuffer([self._ao_tex])
        zt, nt = self.fbo_l.color_attachments[0], self.fbo_l.color_attachments[2]
        zt.filter = nt.filter = (moderngl.NEAREST, moderngl.NEAREST)
        zt.repeat_x = zt.repeat_y = False
        zt.use(0)
        nt.use(1)
        pa = self.prog_ao
        _set(pa, "zt", 0)
        _set(pa, "nt", 1)
        _set(pa, "f", (float(P[0, 0]), float(P[1, 1])))
        _set(pa, "radius", float(ao_p["radius"]))
        _set(pa, "bias", float(ao_p.get("bias", 0.01)))
        pa["kern"].write(_ao_kernel().tobytes())
        self._ao_fbo.use()
        ctx.disable(moderngl.DEPTH_TEST)
        self.vao_quad.render(moderngl.TRIANGLES, vertices=3)
        ctx.enable(moderngl.DEPTH_TEST)
        a = np.frombuffer(self._ao_fbo.read(components=1), np.uint8).reshape(h, w)[::-1].astype(np.float32) / 255
        a = cv2.GaussianBlur(a, (0, 0), 1.2 * h / 576)  # 16-sample pattern noise -> smooth
        return 1.0 - float(ao_p["strength"]) * (1.0 - a)


_KERN = None


def _ao_kernel(n=16):
    """Fixed hemisphere kernel (z >= 0), denser near the centre (Chapman)."""
    global _KERN
    if _KERN is None:
        g = np.random.default_rng(1234)
        v = g.standard_normal((n, 3))
        v[:, 2] = np.abs(v[:, 2]) + 0.05
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        sc = (np.arange(n) + 1) / n
        v *= ((0.1 + 0.9 * sc * sc) * g.uniform(0.6, 1.0, n))[:, None]
        _KERN = v.astype(np.float32)
    return _KERN


def _set(prog, name, value):
    if name in prog:
        if isinstance(value, bytes):
            prog[name].write(value)
        else:
            prog[name].value = value


def _has_alpha(img):
    if img.mode not in ("RGBA", "LA", "PA"):
        return False
    lo, _ = img.getchannel("A").getextrema()
    return lo < 250


# ---------------------------------------------------------------------- primitive meshes (backdrops)

def quad(w, h, uv_rep=1.0):
    """Unit quad in the XY plane facing +Z, size w x h, centred."""
    p = np.array([[-w / 2, -h / 2, 0], [w / 2, -h / 2, 0], [w / 2, h / 2, 0], [-w / 2, h / 2, 0]], np.float32)
    vh = uv_rep * h / w  # texture rows run top -> bottom (first uploaded row at v = 0)
    uv = np.array([[0, vh], [uv_rep, vh], [uv_rep, 0], [0, 0]], np.float32)
    idx = [0, 1, 2, 0, 2, 3]
    n = np.tile([0, 0, 1], (4, 1)).astype(np.float32)
    return np.concatenate([p, n, uv], 1)[idx]


def box():
    """Unit cube centred at the origin (outward faces, counter-clockwise), uv 0-1 per face."""
    out = []
    for ax in range(3):
        for sgn in (1.0, -1.0):
            n = np.zeros(3)
            n[ax] = sgn
            u = np.zeros(3)
            u[(ax + 1) % 3] = 1.0
            v = np.cross(n, u)
            c = n * 0.5
            corners = [c - u / 2 - v / 2, c + u / 2 - v / 2, c + u / 2 + v / 2, c - u / 2 + v / 2]
            uvs = [(0, 1), (1, 1), (1, 0), (0, 0)]
            for i in (0, 1, 2, 0, 2, 3):
                out.append(np.concatenate([corners[i], n, uvs[i]]))
    return np.array(out, np.float32)


def uv_sphere(r, seg=96, rings=48):
    """Inward-facing sphere with equirect UVs (u = azimuth, v = 0 at the top)."""
    th = np.linspace(0, math.pi, rings + 1)
    ph = np.linspace(0, 2 * math.pi, seg + 1)
    T, Pp = np.meshgrid(th, ph, indexing="ij")
    x, y, z = np.sin(T) * np.cos(Pp), np.cos(T), np.sin(T) * np.sin(Pp)
    pos = np.stack([x, y, z], -1) * r
    nrm = -np.stack([x, y, z], -1)
    uv = np.stack([Pp / (2 * math.pi), T / math.pi], -1)
    v = np.concatenate([pos, nrm, uv], -1).reshape(-1, 8)
    idx = []
    for i in range(rings):
        for j in range(seg):
            a, b = i * (seg + 1) + j, (i + 1) * (seg + 1) + j
            idx += [a, a + 1, b, a + 1, b + 1, b]
    return v[np.array(idx)].astype(np.float32)


def solid_mesh(r, data, img, name, double=True):
    return r.mesh([(data, img, (1, 1, 1, 1), "OPAQUE", 0.5, double)], data[:, :3].copy(), name)


def gpu_mem_mb():
    try:
        import subprocess
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        for line in out.splitlines():
            pid, mem = [x.strip() for x in line.split(",")]
            if int(pid) == os.getpid():
                return int(mem)
    except Exception:  # noqa: BLE001
        pass
    return None
