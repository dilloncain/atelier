// A small WebGL2 material viewer: base colour, OpenGL normal, roughness, metallic, AO and height (parallax)
// on a sphere, a rounded cube or a flat tile, lit by a sun and a soft studio sky. No libraries.
// Drag to turn the object, Shift+drag (or the right mouse button) to move the light, wheel to zoom.

const VS = `#version 300 es
in vec3 aPos; in vec3 aNor; in vec4 aTan; in vec2 aUv;
uniform mat4 uProj, uView, uModel; uniform float uTiling;
out vec3 vPos; out vec3 vNor; out vec4 vTan; out vec2 vUv;
void main() {
  vec4 w = uModel * vec4(aPos, 1.0);
  vPos = w.xyz; vNor = mat3(uModel) * aNor; vTan = vec4(mat3(uModel) * aTan.xyz, aTan.w); vUv = aUv * uTiling;
  gl_Position = uProj * uView * w;
}`;

const FS = `#version 300 es
precision highp float;
in vec3 vPos; in vec3 vNor; in vec4 vTan; in vec2 vUv;
uniform sampler2D tBase, tNormal, tRough, tAO, tHeight, tMetal;
uniform vec4 uHas;            // normal, rough, ao, height present
uniform float uHasMetal, uMetalAll, uParallax, uNormalScale, uExposure;
uniform int uChannel;         // 0 lit, 1 base, 2 normal, 3 rough, 4 ao, 5 height, 6 metal
uniform vec3 uCam, uLight;
uniform int uAnti;            // 0 off, 1 macro variation, 2 hex tiling + macro (as in the Unity shader)
out vec4 frag;
vec2 hash2(vec2 p) { return fract(sin(mat2(127.1, 269.5, 311.7, 183.3) * p) * 43758.5453); }
float vnoise(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash2(i).x, hash2(i + vec2(1, 0)).x, f.x), mix(hash2(i + vec2(0, 1)).x, hash2(i + 1.0).x, f.x), f.y); }
float fbm(vec2 p) { return vnoise(p) * 0.57 + vnoise(p * 2.03 + 17.1) * 0.29 + vnoise(p * 4.01 + 31.7) * 0.14; }
// hex tiling (Mikkelsen 2022): three turned, shifted samples blended by the triangle-grid weights
vec2 hU[3]; mat2 hR[3]; vec3 hW; vec2 hDx, hDy;
void hexSetup(vec2 uv) {
  hDx = dFdx(uv); hDy = dFdy(uv);
  vec2 st = uv * 3.4641016;
  vec2 sk = vec2(st.x - 0.57735027 * st.y, 1.15470054 * st.y);
  vec2 b = floor(sk); vec3 t = vec3(fract(sk), 0.0); t.z = 1.0 - t.x - t.y;
  float s = step(0.0, -t.z), s2 = 2.0 * s - 1.0;
  hW = vec3(-t.z * s2, s - t.y * s2, s - t.x * s2);
  vec2 v[3]; v[0] = b + vec2(s, s); v[1] = b + vec2(s, 1.0 - s); v[2] = b + vec2(1.0 - s, s);
  for (int i = 0; i < 3; i++) { vec2 h = hash2(v[i]); float a = (h.y - 0.5) * 6.2831853;
    hR[i] = mat2(cos(a), sin(a), -sin(a), cos(a)); hU[i] = hR[i] * uv + h * 7.0; }
}
vec3 hexWeights(sampler2D t) {
  vec3 l; for (int i = 0; i < 3; i++) l[i] = dot(textureGrad(t, hU[i], hR[i] * hDx, hR[i] * hDy).rgb, vec3(0.333));
  vec3 w = pow(max(hW, 1e-4) * (0.6 + 0.8 * l), vec3(6.5)); return w / (w.x + w.y + w.z);
}
vec4 hexTex(sampler2D t, vec3 w) {
  vec4 c = vec4(0); for (int i = 0; i < 3; i++) c += textureGrad(t, hU[i], hR[i] * hDx, hR[i] * hDy) * w[i]; return c;
}
vec3 hexNormal(vec3 w) {
  vec3 n = vec3(0); for (int i = 0; i < 3; i++) { vec3 m = textureGrad(tNormal, hU[i], hR[i] * hDx, hR[i] * hDy).rgb * 2.0 - 1.0;
    m.xy = transpose(hR[i]) * m.xy; n += m * w[i]; } return n;
}
const float PI = 3.14159265;
vec3 toLin(vec3 c) { return pow(c, vec3(2.2)); }
vec3 sky(vec3 d) {            // soft studio: warm top, cool ground, a bright band
  float y = d.y;
  vec3 top = vec3(0.85, 0.82, 0.78), hor = vec3(0.55, 0.58, 0.62), gnd = vec3(0.12, 0.11, 0.10);
  vec3 c = y > 0.0 ? mix(hor, top, pow(y, 0.6)) : mix(hor, gnd, pow(-y, 0.4));
  c += vec3(1.4) * smoothstep(0.92, 1.0, max(dot(d, normalize(vec3(-0.6, 0.35, 0.7))), 0.0));
  return c;
}
float D(float nh, float a) { float a2 = a * a; float d = nh * nh * (a2 - 1.0) + 1.0; return a2 / (PI * d * d); }
float G(float nv, float nl, float a) { float k = (a + 1.0) * (a + 1.0) / 8.0; return nv / (nv * (1.0 - k) + k) * nl / (nl * (1.0 - k) + k); }
void main() {
  vec3 N0 = normalize(vNor); vec3 T = normalize(vTan.xyz - N0 * dot(N0, vTan.xyz)); vec3 B = cross(N0, T) * vTan.w;
  mat3 TBN = mat3(T, B, N0);
  vec3 V = normalize(uCam - vPos);
  vec2 uv = vUv;
  if (uHas.w > 0.5 && uParallax > 0.0 && uAnti < 2) {           // steep parallax, a few layers
    vec3 vt = normalize(transpose(TBN) * V);
    float layers = mix(24.0, 8.0, abs(vt.z));
    vec2 step = vt.xy / max(vt.z, 0.2) * uParallax / layers;
    float depth = 0.0, h = 1.0 - texture(tHeight, uv).r;
    for (int i = 0; i < 32; i++) { if (float(i) >= layers || depth >= h) break; uv -= step; depth += 1.0 / layers; h = 1.0 - texture(tHeight, uv).r; }
  }
  vec3 baseS; vec3 n; float rough, ao, metal, hgt;
  if (uAnti == 2) {
    hexSetup(uv); vec3 w = hexWeights(tBase);
    baseS = hexTex(tBase, w).rgb;
    n = uHas.x > 0.5 ? hexNormal(w) : vec3(0, 0, 1);
    rough = uHas.y > 0.5 ? hexTex(tRough, w).r : 0.6;
    ao = uHas.z > 0.5 ? hexTex(tAO, w).r : 1.0;
    metal = uMetalAll > 0.5 ? 1.0 : (uHasMetal > 0.5 ? hexTex(tMetal, w).r : 0.0);
    hgt = hexTex(tHeight, w).r;
  } else {
    baseS = texture(tBase, uv).rgb;
    n = uHas.x > 0.5 ? texture(tNormal, uv).rgb * 2.0 - 1.0 : vec3(0, 0, 1);
    rough = uHas.y > 0.5 ? texture(tRough, uv).r : 0.6;
    ao = uHas.z > 0.5 ? texture(tAO, uv).r : 1.0;
    metal = uMetalAll > 0.5 ? 1.0 : (uHasMetal > 0.5 ? texture(tMetal, uv).r : 0.0);
    hgt = texture(tHeight, uv).r;
  }
  if (uAnti >= 1) {                                // macro variation: a big turned copy and soft light/dark areas
    vec3 avg = textureLod(tBase, vec2(0.5), 12.0).rgb;
    vec3 large = textureLod(tBase, mat2(0.8, 0.6, -0.6, 0.8) * vUv / 5.7 + 0.37, 6.0).rgb;
    baseS *= mix(vec3(1.0), clamp(large / max(avg, vec3(0.02)), 0.5, 1.6), 0.35);
    float mn = fbm(vUv * 0.25 + 7.7);
    baseS *= mix(1.0, 0.65 + 0.7 * mn, 0.3);
  }
  vec3 base = toLin(baseS);
  n.xy *= uNormalScale;
  vec3 N = normalize(TBN * n);
  if (uChannel == 1) { frag = vec4(baseS, 1); return; }
  if (uChannel == 2) { frag = vec4(n * 0.5 + 0.5, 1); return; }
  if (uChannel == 3) { frag = vec4(vec3(rough), 1); return; }
  if (uChannel == 4) { frag = vec4(vec3(ao), 1); return; }
  if (uChannel == 5) { frag = vec4(vec3(hgt), 1); return; }
  if (uChannel == 6) { frag = vec4(vec3(metal), 1); return; }
  float a = max(rough * rough, 0.02);
  vec3 F0 = mix(vec3(0.04), base, metal);
  vec3 L = normalize(uLight); vec3 H = normalize(L + V);
  float nl = max(dot(N, L), 0.0), nv = max(dot(N, V), 1e-3), nh = max(dot(N, H), 0.0), vh = max(dot(V, H), 0.0);
  vec3 F = F0 + (1.0 - F0) * pow(1.0 - vh, 5.0);
  vec3 spec = D(nh, a) * G(nv, nl, a) * F / max(4.0 * nv * nl, 1e-3);
  vec3 kd = (1.0 - F) * (1.0 - metal);
  vec3 sun = vec3(3.6, 3.4, 3.15);
  vec3 col = (kd * base / PI + spec) * sun * nl;
  vec3 Fv = F0 + (max(vec3(1.0 - a), F0) - F0) * pow(1.0 - nv, 5.0);
  vec3 R = reflect(-V, N);
  vec3 env = mix(sky(R), vec3(dot(sky(R), vec3(0.33))), a);      // rough surfaces see a blurred sky
  col += (kd * base * sky(N) * 0.32 + Fv * env * (1.0 - a * 0.7) * 0.8) * ao;
  col *= uExposure;
  col = col / (col + 1.0) * 1.1;                                  // gentle tone map
  frag = vec4(pow(col, vec3(1.0 / 2.2)), 1);
}`;

function sphere(seg = 96, ring = 64) {
  const P = [], N = [], T = [], U = [], I = [];
  for (let y = 0; y <= ring; y++) {
    const v = y / ring, th = v * Math.PI;
    for (let x = 0; x <= seg; x++) {
      const u = x / seg, ph = u * Math.PI * 2;
      const nx = -Math.cos(ph) * Math.sin(th), ny = Math.cos(th), nz = Math.sin(ph) * Math.sin(th);
      P.push(nx, ny, nz); N.push(nx, ny, nz);
      T.push(Math.sin(ph), 0, Math.cos(ph), 1);
      U.push(u * 2, 1 - v);                       // twice around so the texel size is about even
    }
  }
  for (let y = 0; y < ring; y++) for (let x = 0; x < seg; x++) {
    const a = y * (seg + 1) + x, b = a + seg + 1;
    I.push(a, b, a + 1, b, b + 1, a + 1);
  }
  return { P, N, T, U, I };
}

function plane(n = 1) {
  const P = [], N = [], T = [], U = [], I = [];
  for (let y = 0; y <= n; y++) for (let x = 0; x <= n; x++) {
    const u = x / n, v = y / n;
    P.push((u * 2 - 1) * 1.7, (v * 2 - 1) * 1.7, 0); N.push(0, 0, 1); T.push(1, 0, 0, 1); U.push(u, v);
  }
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
    const a = y * (n + 1) + x, b = a + n + 1;
    I.push(a, a + 1, b, b, a + 1, b + 1);
  }
  return { P, N, T, U, I };
}

function cube() {
  const faces = [ // normal, tangent, bitangent
    [[0, 0, 1], [1, 0, 0], [0, 1, 0]], [[0, 0, -1], [-1, 0, 0], [0, 1, 0]], [[1, 0, 0], [0, 0, -1], [0, 1, 0]],
    [[-1, 0, 0], [0, 0, 1], [0, 1, 0]], [[0, 1, 0], [1, 0, 0], [0, 0, -1]], [[0, -1, 0], [1, 0, 0], [0, 0, 1]]];
  const P = [], N = [], T = [], U = [], I = [];
  faces.forEach(([n, t, b], f) => {
    for (const [u, v] of [[0, 0], [1, 0], [0, 1], [1, 1]]) {
      const s = 0.8;
      P.push(s * (n[0] + (u * 2 - 1) * t[0] + (v * 2 - 1) * b[0]), s * (n[1] + (u * 2 - 1) * t[1] + (v * 2 - 1) * b[1]), s * (n[2] + (u * 2 - 1) * t[2] + (v * 2 - 1) * b[2]));
      N.push(...n); T.push(...t, 1); U.push(u, v);
    }
    const o = f * 4; I.push(o, o + 1, o + 2, o + 2, o + 1, o + 3);
  });
  return { P, N, T, U, I };
}

const SHAPES = { sphere: () => sphere(), cube: () => cube(), plane: () => plane(1) };

export function persp(fov, asp, n, f) { const t = 1 / Math.tan(fov / 2); return [t / asp, 0, 0, 0, 0, t, 0, 0, 0, 0, (f + n) / (n - f), -1, 0, 0, 2 * f * n / (n - f), 0]; }
export function lookAt(e, c, up) {
  const z = norm(sub(e, c)), x = norm(cross(up, z)), y = cross(z, x);
  return [x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, e), -dot(y, e), -dot(z, e), 1];
}
export function rotY(a) { const c = Math.cos(a), s = Math.sin(a); return [c, 0, -s, 0, 0, 1, 0, 0, s, 0, c, 0, 0, 0, 0, 1]; }
export function rotX(a) { const c = Math.cos(a), s = Math.sin(a); return [1, 0, 0, 0, 0, c, s, 0, 0, -s, c, 0, 0, 0, 0, 1]; }
export function mul(a, b) { const o = new Array(16).fill(0); for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) for (let k = 0; k < 4; k++) o[j * 4 + i] += a[k * 4 + i] * b[j * 4 + k]; return o; }
export function sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
export function dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
export function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
export function norm(a) { const l = Math.hypot(...a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; }

export class MaterialViewer {
  constructor(canvas) {
    this.canvas = canvas;
    const gl = canvas.getContext("webgl2", { antialias: true, preserveDrawingBuffer: true });
    this.gl = gl;
    this.ok = !!gl;
    this.state = { shape: "sphere", tiling: 1, channel: 0, parallax: 0.03, normalScale: 1, exposure: 1, metalAll: false,
      yaw: 0.6, pitch: 0.25, light: [-0.75, 0.62, 0.45], dist: 3.6 };
    this.tex = {};
    if (!gl) return;
    this.prog = this.program(VS, FS);
    this.setShape("sphere");
    for (const k of ["base", "normal", "rough", "ao", "height", "metal"]) this.tex[k] = this.blank(k === "normal" ? [128, 128, 255, 255] : k === "ao" ? [255, 255, 255, 255] : [128, 128, 128, 255]);
    this.has = { normal: false, rough: false, ao: false, height: false, metal: false };
    this.bind();
    this.ro = new ResizeObserver(() => this.draw());
    this.ro.observe(canvas);
    this.draw();
  }

  program(vs, fs) {
    const gl = this.gl;
    const mk = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); return s; };
    const p = gl.createProgram();
    gl.attachShader(p, mk(gl.VERTEX_SHADER, vs)); gl.attachShader(p, mk(gl.FRAGMENT_SHADER, fs)); gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    return p;
  }

  blank(rgba) {
    const gl = this.gl, t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(rgba));
    return t;
  }

  setShape(name) {
    const gl = this.gl;
    if (!gl) return;
    this.state.shape = SHAPES[name] ? name : "sphere";
    const m = SHAPES[this.state.shape]();
    if (this.vao) gl.deleteVertexArray(this.vao);
    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);
    const buf = (data, loc, size) => {
      const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(data), gl.STATIC_DRAW);
      const l = gl.getAttribLocation(this.prog, loc); gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, size, gl.FLOAT, false, 0, 0);
    };
    buf(m.P, "aPos", 3); buf(m.N, "aNor", 3); buf(m.T, "aTan", 4); buf(m.U, "aUv", 2);
    const ib = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint32Array(m.I), gl.STATIC_DRAW);
    this.count = m.I.length;
    gl.bindVertexArray(null);
    if (this.state.shape === "plane") { this.state.pitch = -0.85; this.state.yaw = 0; } else if (this.state.pitch < -0.5) { this.state.pitch = 0.25; this.state.yaw = 0.6; }
    this.draw();
  }

  /** maps: {basecolor, normal, roughness, ao, height, metallic} -> image URLs (any may be missing). */
  async load(maps) {
    if (!this.gl) return;
    const keys = { basecolor: "base", normal: "normal", roughness: "rough", ao: "ao", height: "height", metallic: "metal" };
    const jobs = Object.entries(keys).map(async ([src, key]) => {
      const url = maps[src];
      if (key !== "base") this.has[key] = !!url;
      if (!url) return;
      const im = new Image();
      im.src = url;
      try { await im.decode(); } catch { if (key !== "base") this.has[key] = false; return; }
      const gl = this.gl, t = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, im);
      gl.generateMipmap(gl.TEXTURE_2D);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
      const ext = gl.getExtension("EXT_texture_filter_anisotropic");
      if (ext) gl.texParameterf(gl.TEXTURE_2D, ext.TEXTURE_MAX_ANISOTROPY_EXT, 8);
      if (this.tex[key]) gl.deleteTexture(this.tex[key]);
      this.tex[key] = t;
    });
    await Promise.all(jobs);
    this.draw();
  }

  set(patch) { Object.assign(this.state, patch); this.draw(); }

  bind() {
    const c = this.canvas;
    let drag = null;
    c.addEventListener("pointerdown", (e) => { drag = { x: e.clientX, y: e.clientY, light: e.shiftKey || e.button === 2 }; c.setPointerCapture(e.pointerId); });
    c.addEventListener("pointermove", (e) => {
      if (!drag) return;
      const dx = (e.clientX - drag.x) / 200, dy = (e.clientY - drag.y) / 200;
      drag.x = e.clientX; drag.y = e.clientY;
      if (drag.light) {
        const [x, y, z] = this.state.light;
        const yaw = Math.atan2(x, z) + dx, pitch = Math.max(-1.2, Math.min(1.45, Math.asin(Math.max(-1, Math.min(1, y / Math.hypot(x, y, z)))) - dy));
        this.state.light = [Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch), Math.cos(yaw) * Math.cos(pitch)];
      } else {
        this.state.yaw += dx;
        this.state.pitch = Math.max(-1.4, Math.min(1.4, this.state.pitch + dy));
      }
      this.draw();
    });
    c.addEventListener("pointerup", () => { drag = null; });
    c.addEventListener("contextmenu", (e) => e.preventDefault());
    c.addEventListener("wheel", (e) => { e.preventDefault(); this.state.dist = Math.max(1.6, Math.min(8, this.state.dist * (1 + Math.sign(e.deltaY) * 0.08))); this.draw(); }, { passive: false });
  }

  draw() {
    const gl = this.gl;
    if (!gl || this.raf) return;
    this.raf = requestAnimationFrame(() => { this.raf = 0; this.render(); });
  }

  render() {
    const gl = this.gl, s = this.state, c = this.canvas;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(c.clientWidth * dpr)), h = Math.max(1, Math.round(c.clientHeight * dpr));
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
    gl.viewport(0, 0, w, h);
    gl.clearColor(0.075, 0.07, 0.065, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.useProgram(this.prog);
    const cam = [0, 0, s.dist];
    const u = (n) => gl.getUniformLocation(this.prog, n);
    gl.uniformMatrix4fv(u("uProj"), false, persp(0.7, w / h, 0.1, 50));
    gl.uniformMatrix4fv(u("uView"), false, lookAt(cam, [0, 0, 0], [0, 1, 0]));
    gl.uniformMatrix4fv(u("uModel"), false, mul(rotX(s.pitch), rotY(s.yaw)));
    gl.uniform1f(u("uTiling"), s.tiling);
    gl.uniform3fv(u("uCam"), cam);
    gl.uniform3fv(u("uLight"), s.light);
    gl.uniform4f(u("uHas"), +this.has.normal, +this.has.rough, +this.has.ao, +this.has.height);
    gl.uniform1f(u("uHasMetal"), +this.has.metal);
    gl.uniform1f(u("uMetalAll"), +s.metalAll);
    gl.uniform1f(u("uParallax"), s.parallax);
    gl.uniform1f(u("uNormalScale"), s.normalScale);
    gl.uniform1f(u("uExposure"), s.exposure);
    gl.uniform1i(u("uChannel"), s.channel);
    gl.uniform1i(u("uAnti"), s.anti || 0);
    ["base", "normal", "rough", "ao", "height", "metal"].forEach((k, i) => {
      gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(gl.TEXTURE_2D, this.tex[k]);
      gl.uniform1i(u({ base: "tBase", normal: "tNormal", rough: "tRough", ao: "tAO", height: "tHeight", metal: "tMetal" }[k]), i);
    });
    gl.bindVertexArray(this.vao);
    gl.drawElements(gl.TRIANGLES, this.count, gl.UNSIGNED_INT, 0);
    gl.bindVertexArray(null);
  }

  destroy() { this.ro?.disconnect(); const ext = this.gl?.getExtension("WEBGL_lose_context"); ext?.loseContext(); }
}
