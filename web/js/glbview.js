// A small WebGL2 viewer for .glb files (binary glTF 2.0): orbit, textures, normal map, metal and roughness. No libraries.
// Drag to turn, right-drag to move, Shift+drag to move the light, wheel to zoom, double-click to reset.
// Reads plain glTF: meshes, node transforms, embedded PNG/JPEG/WebP textures and vertex colours. A rigged model shows in
// its rest pose. Compressed files (Draco, Meshopt, KTX2) can't be read and say so.
import { h, clear, append, icon, iconBtn } from "./dom.js";
import { persp, lookAt, mul, sub, cross, norm } from "./matview.js";

const VS = `#version 300 es
in vec3 aPos; in vec3 aNor; in vec4 aTan; in vec2 aUv; in vec4 aCol;
uniform mat4 uViewProj, uModel; uniform mat3 uNorMat;
out vec3 vPos; out vec3 vNor; out vec4 vTan; out vec2 vUv; out vec4 vCol;
void main() {
  vec4 w = uModel * vec4(aPos, 1.0);
  vPos = w.xyz; vNor = uNorMat * aNor; vTan = vec4(mat3(uModel) * aTan.xyz, aTan.w); vUv = aUv; vCol = aCol;
  gl_Position = uViewProj * w;
}`;

const FS = `#version 300 es
precision highp float;
in vec3 vPos; in vec3 vNor; in vec4 vTan; in vec2 vUv; in vec4 vCol;
uniform sampler2D tBase, tMR, tNormal, tAO, tEmit;
uniform vec4 uBase; uniform vec3 uEmit, uCam, uLight; uniform float uMetal, uRough, uCutoff, uNormalScale;
uniform bool uHasNormal, uHasNor, uHasTan, uLine; uniform int uMode;    // 0 textured, 1 shape only
out vec4 frag;
const float PI = 3.14159265;
vec3 sky(vec3 d) {
  float y = d.y;
  vec3 top = vec3(0.95, 0.93, 0.90), hor = vec3(0.62, 0.64, 0.67), gnd = vec3(0.24, 0.22, 0.21);
  vec3 c = y > 0.0 ? mix(hor, top, pow(y, 0.6)) : mix(hor, gnd, pow(-y, 0.4));
  return c + vec3(1.2) * smoothstep(0.92, 1.0, max(dot(d, normalize(vec3(-0.6, 0.35, 0.7))), 0.0));
}
void main() {
  if (uLine) { frag = vec4(0.82, 0.65, 0.29, 1.0); return; }
  vec4 base = texture(tBase, vUv) * uBase * vCol;
  if (base.a < uCutoff) discard;
  vec3 V = normalize(uCam - vPos);
  vec3 dx = dFdx(vPos), dy = dFdy(vPos);
  vec3 N = uHasNor ? normalize(vNor) : normalize(cross(dx, dy));
  float side = gl_FrontFacing ? 1.0 : -1.0;
  if (!uHasNor) side = dot(N, V) < 0.0 ? -1.0 : 1.0;
  vec3 mr = texture(tMR, vUv).rgb;
  float rough = clamp(mr.g * uRough, 0.05, 1.0), metal = clamp(mr.b * uMetal, 0.0, 1.0), ao = texture(tAO, vUv).r;
  if (uHasNormal) {
    vec3 n = texture(tNormal, vUv).xyz * 2.0 - 1.0; n.xy *= uNormalScale;
    vec3 T, B;
    if (uHasTan) { T = normalize(vTan.xyz - N * dot(N, vTan.xyz)); B = cross(N, T) * vTan.w; }
    else {                                                 // no tangents in the file: derive them from the UVs
      vec2 ux = dFdx(vUv), uy = dFdy(vUv);
      vec3 px = cross(dy, N), py = cross(N, dx);
      T = px * ux.x + py * uy.x; B = px * ux.y + py * uy.y;
      float m = inversesqrt(max(max(dot(T, T), dot(B, B)), 1e-20)); T *= m; B *= m;
    }
    vec3 bent = mat3(T, B, N) * n;
    if (dot(bent, bent) > 1e-8) N = normalize(bent);
  }
  N *= side;
  vec3 color = base.rgb;
  if (uMode == 1) { color = vec3(0.5); rough = 0.75; metal = 0.0; }
  float a = rough * rough;
  vec3 F0 = mix(vec3(0.04), color, metal);
  vec3 L = normalize(uLight), H = normalize(L + V);
  float nl = max(dot(N, L), 0.0), nv = max(dot(N, V), 1e-3), nh = max(dot(N, H), 0.0), vh = max(dot(V, H), 0.0);
  float d = nh * nh * (a * a - 1.0) + 1.0, D = a * a / (PI * d * d);
  float k = (rough + 1.0) * (rough + 1.0) / 8.0, G = nv / (nv * (1.0 - k) + k) * nl / (nl * (1.0 - k) + k);
  vec3 F = F0 + (1.0 - F0) * pow(1.0 - vh, 5.0);
  vec3 kd = (1.0 - F) * (1.0 - metal);
  vec3 col = (kd * color / PI + D * G * F / max(4.0 * nv * nl, 1e-3)) * vec3(3.4, 3.25, 3.05) * nl;
  vec3 R = reflect(-V, N);
  vec3 env = mix(sky(R), sky(N) * 0.8, a);
  vec3 Fv = F0 + (max(vec3(1.0 - rough), F0) - F0) * pow(1.0 - nv, 5.0);
  col += (kd * color * sky(N) * 0.62 + Fv * env * (1.0 - a * 0.5)) * ao;
  if (uMode == 0) col += texture(tEmit, vUv).rgb * uEmit;
  col = col / (col + 1.0) * 1.35;
  frag = vec4(pow(clamp(col, 0.0, 1.0), vec3(1.0 / 2.2)), uCutoff < 0.0 ? base.a : 1.0);
}`;

const SIZES = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT4: 16 };
const TYPES = { 5120: Int8Array, 5121: Uint8Array, 5122: Int16Array, 5123: Uint16Array, 5125: Uint32Array, 5126: Float32Array };
const READABLE = new Set(["KHR_mesh_quantization", "KHR_materials_unlit", "KHR_texture_transform"]);
const START = { yaw: 0.5, pitch: 0.25, dist: 2.9, pan: [0, 0], light: [0.55, 0.75, 0.6] };

export function parseGlb(buffer) {
  const view = new DataView(buffer);
  if (buffer.byteLength < 20 || view.getUint32(0, true) !== 0x46546c67) throw new Error("This isn't a .glb file.");
  if (view.getUint32(4, true) !== 2) throw new Error("This is an old kind of .glb file that the preview can't read.");
  let json = null, bin = null;
  for (let at = 12; at + 8 <= buffer.byteLength;) {
    const size = view.getUint32(at, true), kind = view.getUint32(at + 4, true);
    if (at + 8 + size > buffer.byteLength) throw new Error("This .glb file is cut short.");
    if (kind === 0x4e4f534a && !json) json = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, at + 8, size)));
    else if (kind === 0x004e4942 && !bin) bin = new Uint8Array(buffer, at + 8, size);
    at += 8 + size + (size % 4 ? 4 - size % 4 : 0);
  }
  if (!json) throw new Error("This .glb file has no scene in it.");
  const blocked = (json.extensionsRequired || []).filter((x) => !READABLE.has(x));
  if (blocked.length) throw new Error(`The preview can't read this file: it uses ${blocked.join(", ")}. Blender can open it.`);
  return { json, bin };
}

/** An accessor as a tightly packed typed array. */
function read({ json, bin }, index) {
  const a = json.accessors[index], n = SIZES[a.type], Type = TYPES[a.componentType];
  if (!n || !Type || a.sparse) throw new Error("The preview can't read this file's geometry. Blender can open it.");
  if (a.bufferView === undefined) return { data: new Type(a.count * n), n, a };
  const bv = json.bufferViews[a.bufferView];
  if (bv.buffer || !bin || json.buffers?.[0]?.uri) throw new Error("This file keeps its data in other files, which the preview can't read.");
  const start = bin.byteOffset + (bv.byteOffset || 0) + (a.byteOffset || 0), step = bv.byteStride || n * Type.BYTES_PER_ELEMENT;
  if (step === n * Type.BYTES_PER_ELEMENT && start % Type.BYTES_PER_ELEMENT === 0) return { data: new Type(bin.buffer, start, a.count * n), n, a };
  const out = new Type(a.count * n), row = n * Type.BYTES_PER_ELEMENT, bytes = new Uint8Array(out.buffer);
  for (let i = 0; i < a.count; i++) bytes.set(new Uint8Array(bin.buffer, start + i * step, row), i * row);
  return { data: out, n, a };
}

function local(node) {
  if (node.matrix) return node.matrix;
  const [x, y, z, w] = node.rotation || [0, 0, 0, 1], [sx, sy, sz] = node.scale || [1, 1, 1], t = node.translation || [0, 0, 0];
  return [(1 - 2 * (y * y + z * z)) * sx, 2 * (x * y + z * w) * sx, 2 * (x * z - y * w) * sx, 0,
    2 * (x * y - z * w) * sy, (1 - 2 * (x * x + z * z)) * sy, 2 * (y * z + x * w) * sy, 0,
    2 * (x * z + y * w) * sz, 2 * (y * z - x * w) * sz, (1 - 2 * (x * x + y * y)) * sz, 0, t[0], t[1], t[2], 1];
}

/** Inverse transpose of the upper 3x3, up to scale: right for stretched parts too. */
function normalMatrix(m) {
  const a = [m[0], m[1], m[2]], b = [m[4], m[5], m[6]], c = [m[8], m[9], m[10]];
  const s = a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2]) + a[2] * (b[0] * c[1] - b[1] * c[0]) < 0 ? -1 : 1;
  return [...cross(b, c), ...cross(c, a), ...cross(a, b)].map((v) => v * s);
}

export class GlbViewer {
  /** straight: start facing the front instead of slightly from the side. */
  constructor(canvas, { straight = false } = {}) {
    this.canvas = canvas;
    this.start = straight ? { ...START, yaw: 0, pitch: 0 } : START;
    this.state = structuredClone(this.start);
    this.mode = "textured";
    this.parts = [];
    const gl = this.gl = canvas.getContext("webgl2", { antialias: true, preserveDrawingBuffer: true });
    this.ok = !!gl;
    if (!gl) return;
    const make = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); return s; };
    const p = this.prog = gl.createProgram();
    gl.attachShader(p, make(gl.VERTEX_SHADER, VS)); gl.attachShader(p, make(gl.FRAGMENT_SHADER, FS)); gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    this.u = {};
    for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i++) {
      const name = gl.getActiveUniform(p, i).name; this.u[name] = gl.getUniformLocation(p, name);
    }
    this.white = this.pixel([255, 255, 255, 255]);
    this.bind();
    this.resize = new ResizeObserver(() => this.draw());
    this.resize.observe(canvas);
  }

  pixel(rgba) {
    const gl = this.gl, t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(rgba));
    return t;
  }

  /** Load a .glb from a URL. Resolves to {faces, vertices}; throws with a message fit to show. */
  async load(url) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(res.status === 404 ? "This file is gone." : "The file couldn't be loaded.");
    const buffer = await res.arrayBuffer();
    if (this.dead) return null;
    const glb = parseGlb(buffer), { json } = glb, gl = this.gl;
    const found = [], seen = new Set();
    const visit = (i, parent) => {
      if (seen.has(i)) return;
      seen.add(i);
      const node = json.nodes[i], m = mul(parent, local(node));
      // glTF ignores a skinned mesh's own node transform
      if (node.mesh !== undefined) for (const prim of json.meshes[node.mesh].primitives) found.push({ prim, matrix: node.skin === undefined ? m : IDENTITY });
      (node.children || []).forEach((c) => visit(c, m));
    };
    const scene = json.scenes?.[json.scene || 0];
    (scene?.nodes || (json.nodes || []).map((_, i) => i)).forEach((i) => visit(i, IDENTITY));
    const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity], textures = new Map();
    let faces = 0, vertices = 0;
    for (const { prim, matrix } of found) {
      if ((prim.mode ?? 4) !== 4 || prim.attributes.POSITION === undefined) continue;
      const pos = read(glb, prim.attributes.POSITION);
      const scale = pos.a.normalized ? 1 / { 5120: 127, 5121: 255, 5122: 32767, 5123: 65535 }[pos.a.componentType] : 1;
      for (let i = 0; i < pos.data.length; i += 3) for (let k = 0; k < 3; k++) {
        const v = (matrix[k] * pos.data[i] + matrix[4 + k] * pos.data[i + 1] + matrix[8 + k] * pos.data[i + 2]) * scale + matrix[12 + k];
        if (v < min[k]) min[k] = v;
        if (v > max[k]) max[k] = v;
      }
      const vao = gl.createVertexArray();
      gl.bindVertexArray(vao);
      const attribute = (name, loc) => {
        const at = gl.getAttribLocation(this.prog, loc);
        if (at < 0 || prim.attributes[name] === undefined) return false;
        const { data, n, a } = name === "POSITION" ? pos : read(glb, prim.attributes[name]);
        gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
        gl.enableVertexAttribArray(at); gl.vertexAttribPointer(at, n, a.componentType, !!a.normalized, 0, 0);
        return true;
      };
      attribute("POSITION", "aPos"); attribute("TEXCOORD_0", "aUv");
      const part = { vao, matrix, normalMatrix: normalMatrix(matrix), hasNormal: attribute("NORMAL", "aNor"),
        hasTangent: attribute("TANGENT", "aTan"), hasColor: attribute("COLOR_0", "aCol") };
      let index = prim.indices === undefined ? null : read(glb, prim.indices).data;
      if (!index) { index = new Uint32Array(pos.a.count); for (let i = 0; i < index.length; i++) index[i] = i; }
      else if (!(index instanceof Uint32Array)) index = new Uint32Array(index);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, part.triangles = gl.createBuffer());
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, index, gl.STATIC_DRAW);
      gl.bindVertexArray(null);
      Object.assign(part, { index, count: index.length, ...this.material(json, prim.material, textures) });
      faces += index.length / 3; vertices += pos.a.count;
      this.parts.push(part);
    }
    if (!this.parts.length || !isFinite(min[0])) throw new Error("There's no 3D mesh in this file.");
    const size = Math.max(Math.hypot(...sub(max, min)) / 2, 1e-9), s = 1.25 / size;
    this.fit = [s, 0, 0, 0, 0, s, 0, 0, 0, 0, s, 0, ...[0, 1, 2].map((k) => -s * (min[k] + max[k]) / 2), 1];
    this.draw();
    await Promise.all([...textures].map(([key, slot]) => this.texture(glb, key, slot)));
    this.loaded = !this.dead;
    this.draw();
    return { faces: Math.round(faces), vertices };
  }

  material(json, index, textures) {
    const m = json.materials?.[index] || {}, pbr = m.pbrMetallicRoughness || {};
    const slot = (info, srgb) => {
      if (!info || info.texCoord) return null;                 // a second UV set isn't read
      const key = `${info.index}|${srgb ? 1 : 0}`;
      if (!textures.has(key)) textures.set(key, { tex: null });
      return textures.get(key);
    };
    return { base: slot(pbr.baseColorTexture, true), mr: slot(pbr.metallicRoughnessTexture), normal: slot(m.normalTexture),
      ao: slot(m.occlusionTexture), emit: slot(m.emissiveTexture, true), baseFactor: pbr.baseColorFactor || [1, 1, 1, 1],
      metal: pbr.metallicFactor ?? 1, rough: pbr.roughnessFactor ?? 1, normalScale: m.normalTexture?.scale ?? 1,
      emitFactor: m.emissiveFactor || [0, 0, 0], alpha: m.alphaMode || "OPAQUE", cutoff: m.alphaCutoff ?? 0.5, twoSided: !!m.doubleSided };
  }

  async texture({ json, bin }, key, slot) {
    const [index, srgb] = key.split("|").map(Number);
    const t = json.textures?.[index] || {}, im = json.images?.[t.source ?? t.extensions?.EXT_texture_webp?.source];
    if (im?.bufferView === undefined || !bin) return;          // an outside or unknown picture: the plain colour stays
    const bv = json.bufferViews[im.bufferView], at = bv.byteOffset || 0;
    let bmp;
    try {
      bmp = await createImageBitmap(new Blob([bin.subarray(at, at + bv.byteLength)], { type: im.mimeType || "image/png" }),
        { colorSpaceConversion: "none", premultiplyAlpha: "none" });
    } catch { return; }
    if (this.dead) { bmp.close(); return; }
    const gl = this.gl, tex = gl.createTexture(), s = json.samplers?.[t.sampler] || {};
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, srgb ? gl.SRGB8_ALPHA8 : gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, bmp);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, s.wrapS || gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, s.wrapT || gl.REPEAT);
    const ext = gl.getExtension("EXT_texture_filter_anisotropic");
    if (ext) gl.texParameterf(gl.TEXTURE_2D, ext.TEXTURE_MAX_ANISOTROPY_EXT, 8);
    bmp.close();
    slot.tex = tex;
    this.draw();
  }

  /** textured, shape (plain grey) or wire (triangles) */
  setMode(mode) { this.mode = mode; this.draw(); }

  reset() { this.state = structuredClone(this.start); this.draw(); }

  bind() {
    const c = this.canvas;
    let drag = null;
    c.addEventListener("pointerdown", (e) => { drag = { x: e.clientX, y: e.clientY, kind: e.button ? "pan" : e.shiftKey ? "light" : "turn" }; c.setPointerCapture(e.pointerId); });
    c.addEventListener("pointermove", (e) => {
      if (!drag) return;
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y, s = this.state;
      drag.x = e.clientX; drag.y = e.clientY;
      if (drag.kind === "pan") {
        const k = 0.72 * s.dist / Math.max(1, c.clientHeight);
        s.pan = [s.pan[0] - dx * k, s.pan[1] + dy * k];
      } else if (drag.kind === "light") {
        const [x, y, z] = norm(s.light), yaw = Math.atan2(x, z) + dx / 200, pitch = Math.max(-1.4, Math.min(1.4, Math.asin(y) - dy / 200));
        s.light = [Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch), Math.cos(yaw) * Math.cos(pitch)];
      } else this.turn(dx / 160, dy / 160);
      this.draw();
    });
    const end = () => { drag = null; };
    c.addEventListener("pointerup", end); c.addEventListener("pointercancel", end);
    c.addEventListener("contextmenu", (e) => e.preventDefault());
    c.addEventListener("dblclick", () => this.reset());
    c.addEventListener("wheel", (e) => { e.preventDefault(); this.zoom(Math.sign(e.deltaY) * 0.1); }, { passive: false });
    c.addEventListener("keydown", (e) => {
      const step = { ArrowLeft: [-0.15, 0], ArrowRight: [0.15, 0], ArrowUp: [0, -0.15], ArrowDown: [0, 0.15] }[e.key];
      if (step) this.turn(...step);
      else if (e.key === "+" || e.key === "=") this.zoom(-0.1);
      else if (e.key === "-") this.zoom(0.1);
      else return;
      e.preventDefault(); e.stopPropagation(); this.draw();
    });
  }

  turn(yaw, pitch) { const s = this.state; s.yaw -= yaw; s.pitch = Math.max(-1.55, Math.min(1.55, s.pitch + pitch)); }
  zoom(by) { this.state.dist = Math.max(0.5, Math.min(12, this.state.dist * (1 + by))); this.draw(); }

  draw() {
    if (!this.gl || this.dead || this.frame) return;
    this.frame = requestAnimationFrame(() => { this.frame = 0; this.render(); });
  }

  /** Each edge of each triangle, made the first time the triangles are shown. */
  lines(part) {
    if (part.lines) return;
    const gl = this.gl, src = part.index, out = new Uint32Array(src.length * 2);
    for (let i = 0, o = 0; i + 2 < src.length; i += 3) for (let k = 0; k < 3; k++) { out[o++] = src[i + k]; out[o++] = src[i + (k + 1) % 3]; }
    part.lines = gl.createBuffer();
    gl.bindVertexArray(null);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, part.lines); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, out, gl.STATIC_DRAW);
  }

  render() {
    const gl = this.gl, s = this.state, c = this.canvas, u = this.u;
    if (this.dead) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(c.clientWidth * dpr)), h = Math.max(1, Math.round(c.clientHeight * dpr));
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
    gl.viewport(0, 0, w, h);
    gl.clearColor(0.105, 0.1, 0.095, 1);
    gl.depthMask(true);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    if (!this.parts.length || !this.fit) return;
    gl.enable(gl.DEPTH_TEST);
    gl.useProgram(this.prog);
    const back = [Math.sin(s.yaw) * Math.cos(s.pitch), Math.sin(s.pitch), Math.cos(s.yaw) * Math.cos(s.pitch)];
    const right = [Math.cos(s.yaw), 0, -Math.sin(s.yaw)], up = cross(back, right);
    const target = [0, 1, 2].map((k) => right[k] * s.pan[0] + up[k] * s.pan[1]);
    const cam = target.map((v, k) => v + back[k] * s.dist);
    // the light turns with the camera, so the side you look at is always lit
    const light = [0, 1, 2].map((k) => right[k] * s.light[0] + up[k] * s.light[1] + back[k] * s.light[2]);
    gl.uniformMatrix4fv(u.uViewProj, false, mul(persp(w < h ? 2 * Math.atan(0.365 * h / w) : 0.7, w / h, 0.02, 60), lookAt(cam, target, up)));
    gl.uniform3fv(u.uCam, cam); gl.uniform3fv(u.uLight, light);
    gl.uniform1i(u.uMode, this.mode === "textured" ? 0 : 1);
    ["tBase", "tMR", "tNormal", "tAO", "tEmit"].forEach((n, i) => gl.uniform1i(u[n], i));
    const see = (p) => p.alpha === "BLEND" && this.mode === "textured";
    for (const p of [...this.parts.filter((x) => !see(x)), ...this.parts.filter(see)]) {
      const blend = see(p), attr = (name, ...v) => { const l = gl.getAttribLocation(this.prog, name); if (l >= 0) gl.vertexAttrib4f(l, ...v); };
      gl.bindVertexArray(p.vao);
      if (!p.hasColor) attr("aCol", 1, 1, 1, 1);
      gl.uniformMatrix4fv(u.uModel, false, mul(this.fit, p.matrix));
      gl.uniformMatrix3fv(u.uNorMat, false, p.normalMatrix);
      gl.uniform1i(u.uHasNor, +p.hasNormal); gl.uniform1i(u.uHasTan, +p.hasTangent); gl.uniform1i(u.uHasNormal, +!!p.normal?.tex);
      gl.uniform4fv(u.uBase, p.baseFactor); gl.uniform1f(u.uMetal, p.metal); gl.uniform1f(u.uRough, p.rough);
      gl.uniform3fv(u.uEmit, p.emitFactor); gl.uniform1f(u.uNormalScale, p.normalScale);
      gl.uniform1f(u.uCutoff, blend ? -1 : p.alpha === "MASK" ? p.cutoff : 0);
      [p.base, p.mr, p.normal, p.ao, p.emit].forEach((t, i) => { gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(gl.TEXTURE_2D, t?.tex || this.white); });
      if (blend) { gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA); } else gl.disable(gl.BLEND);
      gl.depthMask(!blend);
      if (p.twoSided || this.mode !== "textured") gl.disable(gl.CULL_FACE); else gl.enable(gl.CULL_FACE);
      gl.uniform1i(u.uLine, 0);
      if (this.mode === "wire") { gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(1, 1); }
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, p.triangles);
      gl.drawElements(gl.TRIANGLES, p.count, gl.UNSIGNED_INT, 0);
      gl.disable(gl.POLYGON_OFFSET_FILL);
      if (this.mode === "wire") {
        this.lines(p);
        gl.bindVertexArray(p.vao); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, p.lines);
        gl.uniform1i(u.uLine, 1);
        gl.drawElements(gl.LINES, p.count * 2, gl.UNSIGNED_INT, 0);
      }
    }
    gl.bindVertexArray(null);
    gl.disable(gl.BLEND); gl.disable(gl.CULL_FACE);
  }

  destroy() {
    this.dead = true;
    this.resize?.disconnect();
    if (this.frame) cancelAnimationFrame(this.frame);
    this.parts = [];
    this.gl?.getExtension("WEBGL_lose_context")?.loseContext();
  }
}

const IDENTITY = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];

/** A viewer with its buttons and messages: {el, destroy}. onload gets {faces, vertices}. */
export function glbStage(url, { label = "3D model", straight = false, onload = null } = {}) {
  const canvas = h("canvas", { class: "mat-canvas glb-canvas", tabindex: "0", role: "img", "aria-label": `${label}. Drag or use the arrow keys to turn it.` });
  const note = h("div", { class: "glb-note muted" }, "Loading the model…");
  const modes = h("div", { class: "seg", role: "group", "aria-label": "Show" });
  const el = h("div", { class: "mat-stage glb-stage" }, canvas, note, h("div", { class: "mat-viewtools" }, modes),
    h("span", { class: "mat-hint faint" }, "Drag to turn · right-drag to move · wheel to zoom · Shift+drag for the light"));
  const fail = (message) => { append(clear(note), icon("triangle-alert"), h("span", {}, message)); note.classList.remove("hidden"); };
  let viewer = null;
  try { viewer = new GlbViewer(canvas, { straight }); } catch (e) { console.warn(e); }
  if (!viewer?.ok) { fail("This browser can't show 3D (WebGL 2 is off)."); return { el, viewer, destroy() {} }; }
  const buttons = [["textured", "Textured"], ["shape", "Shape"], ["wire", "Triangles"]].map(([mode, text]) =>
    h("button", { type: "button", "aria-pressed": String(mode === "textured"), onclick: (e) => {
      buttons.forEach((b) => b.setAttribute("aria-pressed", String(b === e.currentTarget))); viewer.setMode(mode); } }, text));
  append(modes, buttons);
  append(modes.parentElement, iconBtn("rotate-ccw", "Reset the view", () => viewer.reset(), "small glb-reset"));
  viewer.load(url).then((info) => { if (info) { note.classList.add("hidden"); onload?.(info); } })
    .catch((e) => { if (!viewer.dead) fail(e.message || "The preview can't read this file."); });
  return { el, viewer, destroy: () => viewer.destroy() };
}
