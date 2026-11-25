// cinema.js: Vega's player for animated, captioned 3D explainers of simulations (three.js).
// A declarative script (shots, layers, callouts, captions) becomes a deterministic film:
// every frame is a pure function of the timeline time t, so ?t=12.5&paused=1 renders that exact frame.
// The timeline, the overlay (captions, title cards, callouts) and the MP4 export are StoneLab's shared
// film tools, @stonelab/render/cinema, vendored here as stonelab-cinema.js and stonelab-cinema-mp4.js
// (StoneLab: npm run build:cinema -w @stonelab/render, then copy packages/render/dist/ here).
// This file keeps what is three.js-specific: the scene, layers, post and the player UI.
// ES module, no build step; needs an import map that resolves "three" (vendored three.js r186).
// See README.md beside this file for the script format.
import * as THREE from "three";
import { Timeline, Overlay, resolveTimes, clamp, lerp, smooth, smoother, window01, mulberry32, hash01 } from "./stonelab-cinema.js";
export { clamp, lerp, smooth, smoother, window01, mulberry32, hash01 };
const fmtTime = s => { s = Math.max(0, s); const m = Math.floor(s / 60), r = Math.floor(s % 60); return `${m}:${String(r).padStart(2, "0")}`; };

/* ================================================================ shared GPU helpers for layers */
// Soft round sprites: attributes position, color (linear RGB, may exceed 1 for bloom), alpha, size (world m).
export function softPoints(n, { blending = THREE.AdditiveBlending, depthFade = [0.25, 0.6], far = 40 } = {}) {
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(3 * n), 3).setUsage(THREE.DynamicDrawUsage));
  geo.setAttribute("color", new THREE.BufferAttribute(new Float32Array(3 * n), 3).setUsage(THREE.DynamicDrawUsage));
  geo.setAttribute("alpha", new THREE.BufferAttribute(new Float32Array(n), 1).setUsage(THREE.DynamicDrawUsage));
  geo.setAttribute("size", new THREE.BufferAttribute(new Float32Array(n), 1).setUsage(THREE.DynamicDrawUsage));
  const mat = new THREE.ShaderMaterial({
    uniforms: { uOpacity: { value: 1 }, uScale: { value: 800 }, uNear: { value: new THREE.Vector2(...depthFade) }, uFar: { value: far }, uHard: { value: 0 } },
    vertexShader: `attribute vec3 color; attribute float alpha; attribute float size; uniform float uScale; uniform vec2 uNear; uniform float uFar;
      varying vec3 vC; varying float vA;
      void main() { vec4 mv = modelViewMatrix * vec4(position, 1.0); float d = -mv.z;
        vC = color; vA = alpha * smoothstep(uNear.x, uNear.y, d) * (1.0 - smoothstep(uFar * 0.6, uFar, d));
        gl_PointSize = max(1.5, size * uScale / max(d, 0.01)); if (vA < 0.002) gl_PointSize = 0.0;
        gl_Position = projectionMatrix * mv; }`,
    fragmentShader: `uniform float uOpacity; uniform float uHard; varying vec3 vC; varying float vA;
      void main() { vec2 p = gl_PointCoord * 2.0 - 1.0; float r2 = dot(p, p); if (r2 > 1.0) discard;
        float a = mix(exp(-r2 * 3.2), 1.0 - smoothstep(0.55, 1.0, r2), uHard) * vA * uOpacity;
        gl_FragColor = vec4(vC * a, a); }`,
    transparent: true, depthWrite: false, blending: blending === THREE.AdditiveBlending ? THREE.CustomBlending : blending,
  });
  if (blending === THREE.AdditiveBlending) { mat.blendSrc = THREE.OneFactor; mat.blendDst = THREE.OneFactor; mat.blendSrcAlpha = THREE.OneFactor; mat.blendDstAlpha = THREE.OneMinusSrcAlphaFactor; }
  const pts = new THREE.Points(geo, mat);
  pts.frustumCulled = false;
  pts.userData.n = n;
  const v2 = new THREE.Vector2();
  pts.onBeforeRender = (r, s, cam) => { const rt = r.getRenderTarget(), h = rt ? rt.height : r.getDrawingBufferSize(v2).y; mat.uniforms.uScale.value = h / (2 * Math.tan(cam.fov * Math.PI / 360)); };
  pts.commit = (count = n) => { for (const k of ["position", "color", "alpha", "size"]) geo.attributes[k].needsUpdate = true; geo.setDrawRange(0, count); };
  return pts;
}
// Fading line segments (trails): 2 vertices per segment, per-vertex color and alpha, additive.
export function trailSegments(nSeg) {
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(6 * nSeg), 3).setUsage(THREE.DynamicDrawUsage));
  geo.setAttribute("color", new THREE.BufferAttribute(new Float32Array(6 * nSeg), 3).setUsage(THREE.DynamicDrawUsage));
  geo.setAttribute("alpha", new THREE.BufferAttribute(new Float32Array(2 * nSeg), 1).setUsage(THREE.DynamicDrawUsage));
  const mat = new THREE.ShaderMaterial({
    uniforms: { uOpacity: { value: 1 } },
    vertexShader: `attribute vec3 color; attribute float alpha; varying vec3 vC; varying float vA;
      void main() { vC = color; vA = alpha; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
    fragmentShader: `uniform float uOpacity; varying vec3 vC; varying float vA; void main() { float a = vA * uOpacity; gl_FragColor = vec4(vC * a, a); }`,
    transparent: true, depthWrite: false, blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor,
  });
  const ls = new THREE.LineSegments(geo, mat);
  ls.frustumCulled = false;
  ls.commit = (count = nSeg) => { for (const k of ["position", "color", "alpha"]) geo.attributes[k].needsUpdate = true; geo.setDrawRange(0, 2 * count); };
  return ls;
}

/* ================================================================ post: HDR, bloom, ACES, vignette, grain */
const FS_VERT = `varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }`;
class Post {
  constructor(renderer, opts = {}) {
    this.r = renderer; this.o = { bloom: 0.9, threshold: 0.85, radius: 0.85, exposure: 1.0, vignette: 0.35, grain: 0.8, ...opts };
    this.cam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array([-1, -1, 0, 3, -1, 0, -1, 3, 0]), 3));
    geo.setAttribute("uv", new THREE.BufferAttribute(new Float32Array([0, 0, 2, 0, 0, 2]), 2));
    this.quad = new THREE.Mesh(geo); this.quad.frustumCulled = false;
    this.scene = new THREE.Scene(); this.scene.add(this.quad);
    const mk = (frag, uniforms) => new THREE.ShaderMaterial({ vertexShader: FS_VERT, fragmentShader: frag, uniforms, depthTest: false, depthWrite: false });
    this.mBright = mk(`uniform sampler2D tIn; uniform float th; uniform vec2 px; varying vec2 vUv;
      void main() { vec3 c = vec3(0.0);
        c += texture2D(tIn, vUv + px * vec2(-1.0, -1.0)).rgb; c += texture2D(tIn, vUv + px * vec2(1.0, -1.0)).rgb;
        c += texture2D(tIn, vUv + px * vec2(-1.0, 1.0)).rgb; c += texture2D(tIn, vUv + px * vec2(1.0, 1.0)).rgb; c *= 0.25;
        float l = max(c.r, max(c.g, c.b)); float k = smoothstep(th, th + 0.6, l);
        gl_FragColor = vec4(min(c * k, vec3(40.0)), 1.0); }`, { tIn: { value: null }, th: { value: 1 }, px: { value: new THREE.Vector2() } });
    this.mDown = mk(`uniform sampler2D tIn; uniform vec2 px; varying vec2 vUv;
      void main() { vec3 c = texture2D(tIn, vUv + px * vec2(-1.0, -1.0)).rgb + texture2D(tIn, vUv + px * vec2(1.0, -1.0)).rgb
        + texture2D(tIn, vUv + px * vec2(-1.0, 1.0)).rgb + texture2D(tIn, vUv + px * vec2(1.0, 1.0)).rgb; gl_FragColor = vec4(c * 0.25, 1.0); }`,
      { tIn: { value: null }, px: { value: new THREE.Vector2() } });
    this.mBlur = mk(`uniform sampler2D tIn; uniform vec2 dir; varying vec2 vUv;
      void main() { vec3 c = texture2D(tIn, vUv).rgb * 0.2270270;
        c += (texture2D(tIn, vUv + dir * 1.3846153).rgb + texture2D(tIn, vUv - dir * 1.3846153).rgb) * 0.3162162;
        c += (texture2D(tIn, vUv + dir * 3.2307692).rgb + texture2D(tIn, vUv - dir * 3.2307692).rgb) * 0.0702702;
        gl_FragColor = vec4(c, 1.0); }`, { tIn: { value: null }, dir: { value: new THREE.Vector2() } });
    this.mComp = mk(`uniform sampler2D tScene; uniform sampler2D b0; uniform sampler2D b1; uniform sampler2D b2; uniform sampler2D b3; uniform sampler2D b4;
      uniform float strength; uniform float radius; uniform float exposure; uniform float vig; uniform float grain; uniform float time; uniform vec2 res; varying vec2 vUv;
      vec3 RRTAndODTFit(vec3 v) { vec3 a = v * (v + 0.0245786) - 0.000090537; vec3 b = v * (0.983729 * v + 0.4329510) + 0.238081; return a / b; }
      vec3 aces(vec3 color) {
        const mat3 ACESInputMat = mat3(vec3(0.59719, 0.07600, 0.02840), vec3(0.35458, 0.90834, 0.13383), vec3(0.04823, 0.01566, 0.83777));
        const mat3 ACESOutputMat = mat3(vec3(1.60475, -0.10208, -0.00327), vec3(-0.53108, 1.10813, -0.07276), vec3(-0.07367, -0.00605, 1.07602));
        color *= 1.0 / 0.6; color = ACESInputMat * color; color = RRTAndODTFit(color); color = ACESOutputMat * color; return clamp(color, 0.0, 1.0); }
      vec3 srgb(vec3 c) { return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c)); }
      float hash(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
      void main() {
        vec3 c = texture2D(tScene, vUv).rgb;
        float r = radius;
        vec3 b = texture2D(b0, vUv).rgb * 1.0 + texture2D(b1, vUv).rgb * mix(1.0, 0.8, r) + texture2D(b2, vUv).rgb * mix(1.0, 0.6, r)
               + texture2D(b3, vUv).rgb * mix(1.0, 0.45, r) + texture2D(b4, vUv).rgb * mix(1.0, 0.35, r);
        c = (c + b * strength) * exposure;
        c = aces(c);
        vec2 q = (vUv - 0.5) * vec2(res.x / res.y, 1.0);
        c *= mix(1.0, smoothstep(1.25, 0.25, length(q)), vig);
        c = srgb(c);
        c += (hash(vUv * res + fract(time) * 91.7) - 0.5) * grain / 255.0;
        gl_FragColor = vec4(c, 1.0); }`,
      { tScene: { value: null }, b0: { value: null }, b1: { value: null }, b2: { value: null }, b3: { value: null }, b4: { value: null },
        strength: { value: 1 }, radius: { value: 0.8 }, exposure: { value: 1 }, vig: { value: 0.3 }, grain: { value: 1 }, time: { value: 0 }, res: { value: new THREE.Vector2(1, 1) } });
    this.w = 0; this.h = 0;
  }
  setSize(w, h) {
    if (w === this.w && h === this.h) return;
    this.w = w; this.h = h;
    this.main?.dispose(); (this.mips || []).forEach(m => { m.a.dispose(); m.b.dispose(); });
    const opt = { type: THREE.HalfFloatType, depthBuffer: false, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter };
    this.main = new THREE.WebGLRenderTarget(w, h, { type: THREE.HalfFloatType, samples: 4 });
    this.mips = [];
    let mw = w, mh = h;
    for (let i = 0; i < 5; i++) {
      mw = Math.max(1, Math.round(mw / 2)); mh = Math.max(1, Math.round(mh / 2));
      this.mips.push({ a: new THREE.WebGLRenderTarget(mw, mh, opt), b: new THREE.WebGLRenderTarget(mw, mh, opt), w: mw, h: mh });
    }
  }
  pass(mat, target) { this.quad.material = mat; this.r.setRenderTarget(target); this.r.render(this.scene, this.cam); }
  render(scene, camera, time, o = {}) {
    const O = { ...this.o, ...o }, r = this.r;
    r.setRenderTarget(this.main); r.clear(); r.render(scene, camera);
    let src = this.main.texture, sw = this.w, sh = this.h;
    this.mips.forEach((m, i) => {
      const mat = i === 0 ? this.mBright : this.mDown;
      mat.uniforms.tIn.value = src; mat.uniforms.px.value.set(0.5 / sw, 0.5 / sh);
      if (i === 0) mat.uniforms.th.value = O.threshold;
      this.pass(mat, m.a);
      this.mBlur.uniforms.tIn.value = m.a.texture; this.mBlur.uniforms.dir.value.set(1 / m.w, 0); this.pass(this.mBlur, m.b);
      this.mBlur.uniforms.tIn.value = m.b.texture; this.mBlur.uniforms.dir.value.set(0, 1 / m.h); this.pass(this.mBlur, m.a);
      src = m.a.texture; sw = m.w; sh = m.h;
    });
    const u = this.mComp.uniforms;
    u.tScene.value = this.main.texture; this.mips.forEach((m, i) => u["b" + i].value = m.a.texture);
    u.strength.value = O.bloom; u.radius.value = O.radius; u.exposure.value = O.exposure; u.vig.value = O.vignette; u.grain.value = O.grain;
    u.time.value = time; u.res.value.set(this.w, this.h);
    this.pass(this.mComp, null);
  }
}

/* ================================================================ the player */
const CSS = `
.cin { --c-bg:#0c0c0e; --c-panel:#16161a; --c-card:#1c1c21; --c-ink:#e8e8ec; --c-ink2:#8a8a94; --c-ink3:#55555e; --c-rule:#2a2a30; --c-acc:#5b9dff;
  --c-font:-apple-system,"Segoe UI",system-ui,sans-serif; --c-mono:ui-monospace,"SF Mono",Menlo,Consolas,monospace;
  position:relative; color:var(--c-ink); font:400 13px/1.4 var(--c-font); outline:none; }
.cin-stage { position:relative; width:100%; aspect-ratio:16/9; background:#070708; border-radius:10px; overflow:hidden; border:1px solid var(--c-rule); cursor:pointer; }
.cin-stage canvas { position:absolute; inset:0; width:100%; height:100%; display:block; }
.cin-load { position:absolute; inset:0; display:grid; place-items:center; color:var(--c-ink3); font:500 11px/1 var(--c-mono); letter-spacing:.08em; text-transform:uppercase; pointer-events:none; }
.cin-big { position:absolute; left:50%; top:50%; width:64px; height:64px; margin:-32px 0 0 -32px; border-radius:50%; background:rgba(12,12,14,.55); border:1px solid rgba(255,255,255,.14);
  display:grid; place-items:center; opacity:0; transition:opacity .25s; pointer-events:none; backdrop-filter:blur(4px); }
.cin-big svg { width:22px; height:22px; fill:var(--c-ink); margin-left:3px; }
.cin.paused .cin-big { opacity:1; }
.cin.rec .cin-stage::after { content:"REC"; position:absolute; top:12px; right:14px; font:600 10px/1 var(--c-mono); color:#ff8a7a; letter-spacing:.1em; }
.cin-bar { display:flex; align-items:center; gap:10px; margin-top:10px; }
.cin-bar button { background:var(--c-card); color:var(--c-ink); border:1px solid var(--c-rule); border-radius:7px; height:30px; min-width:30px; padding:0 9px; font:500 12px/1 var(--c-font); cursor:pointer; display:inline-flex; align-items:center; gap:6px; }
.cin-bar button:hover { background:#24242b; }
.cin-bar button[aria-pressed="true"] { color:var(--c-acc); border-color:color-mix(in srgb, var(--c-acc) 45%, var(--c-rule)); }
.cin-bar svg { width:13px; height:13px; fill:currentColor; }
.cin-time { font:500 11px/1 var(--c-mono); color:var(--c-ink2); min-width:76px; text-align:center; font-variant-numeric:tabular-nums; }
.cin-scrub { position:relative; flex:1; height:30px; cursor:pointer; touch-action:none; }
.cin-scrub .tr { position:absolute; left:0; right:0; top:13px; height:4px; border-radius:2px; background:var(--c-rule); }
.cin-scrub .fl { position:absolute; left:0; top:13px; height:4px; border-radius:2px; background:var(--c-acc); }
.cin-scrub .tk { position:absolute; top:9px; width:2px; height:12px; margin-left:-1px; background:var(--c-ink3); border-radius:1px; }
.cin-scrub .hd { position:absolute; top:8px; width:14px; height:14px; margin-left:-7px; border-radius:50%; background:var(--c-ink); box-shadow:0 0 0 3px rgba(91,157,255,.25); }
.cin-scrub:focus-visible { outline:1px solid var(--c-acc); outline-offset:2px; border-radius:4px; }
.cin-chaps { display:flex; flex-wrap:wrap; gap:6px; margin-top:8px; }
.cin-chaps button { background:none; border:1px solid var(--c-rule); color:var(--c-ink2); border-radius:14px; padding:5px 11px; font:500 11.5px/1 var(--c-font); cursor:pointer; }
.cin-chaps button:hover { color:var(--c-ink); }
.cin-chaps button.on { color:var(--c-ink); border-color:var(--c-ink3); background:var(--c-card); }
.cin-chaps button b { font:500 10px/1 var(--c-mono); color:var(--c-ink3); margin-right:6px; }
.cin-list { display:none; margin:10px 0 0; padding:0; list-style:none; gap:6px; }
.cin.compact .cin-list { display:grid; }
.cin-list .cap { font-size:13px; color:var(--c-ink2); } .cin-list .cap b { display:block; color:var(--c-ink); font-size:14px; font-weight:600; }
.cin-list li.co { display:flex; gap:8px; align-items:flex-start; background:var(--c-card); border-radius:6px; padding:7px 9px; font-size:12.5px; border-left:3px solid var(--c-ink3); }
.cin-list li.co i { font:600 10px/16px var(--c-mono); font-style:normal; min-width:16px; height:16px; border-radius:8px; text-align:center; color:#0c0c0e; }
.cin-list li.co small { display:block; color:var(--c-ink2); font-size:11.5px; }
.cin-kbd { margin-left:auto; color:var(--c-ink3); font:500 10.5px/1 var(--c-mono); white-space:nowrap; }
@media (max-width: 720px) { .cin-kbd, .cin-bar .lbl { display:none; } .cin-bar { gap:6px; } .cin-time { min-width:64px; } }
`;
const ICON = {
  play: `<svg viewBox="0 0 16 16"><path d="M4 2.5v11l9.5-5.5z"/></svg>`,
  pause: `<svg viewBox="0 0 16 16"><path d="M3.5 2.5h3v11h-3zM9.5 2.5h3v11h-3z"/></svg>`,
  loop: `<svg viewBox="0 0 16 16"><path d="M4 5h7V3l3 3-3 3V7H4a1 1 0 0 0-1 1v1H1V8a3 3 0 0 1 3-3zm8 6H5v2l-3-3 3-3v2h7a1 1 0 0 0 1-1V7h2v1a3 3 0 0 1-3 3z"/></svg>`,
  rec: `<svg viewBox="0 0 16 16"><circle cx="8" cy="8" r="5"/></svg>`,
  stop: `<svg viewBox="0 0 16 16"><rect x="3.5" y="3.5" width="9" height="9" rx="1.5"/></svg>`,
};

export class Cinema {
  constructor(host, script, opts = {}) {
    this.host = host; this.script = script;
    const q = new URLSearchParams(location.search);
    this.opts = { t: q.has("t") ? +q.get("t") : null, paused: q.get("paused") === "1", ...opts };
    this.t = 0; this.playing = false; this.loop = script.loop ?? true; this.ready = false;
    this.theme = { font: '-apple-system, "Segoe UI", system-ui, sans-serif', mono: 'ui-monospace, "SF Mono", Menlo, Consolas, monospace',
      ink: "#e8e8ec", ink2: "#8a8a94", ink3: "#55555e", panel: "rgba(14,14,18,0.80)", rule: "rgba(255,255,255,0.09)", ...(script.theme || {}) };
  }

  async init() {
    if (!document.getElementById("cin-css")) { const st = document.createElement("style"); st.id = "cin-css"; st.textContent = CSS; document.head.appendChild(st); }
    const H = this.host;
    H.classList.add("cin"); H.tabIndex = 0;
    H.innerHTML = `<div class="cin-stage"><canvas class="gl"></canvas><canvas class="ov"></canvas><div class="cin-load">Loading</div><div class="cin-big">${ICON.play}</div></div>
      <div class="cin-bar"><button class="pp" title="Play / pause (space)" aria-label="Play">${ICON.play}</button><span class="cin-time">0:00 / 0:00</span>
        <div class="cin-scrub" role="slider" tabindex="0" aria-label="Timeline"><div class="tr"></div><div class="fl"></div><div class="hd"></div></div>
        <button class="lp" title="Loop" aria-pressed="true">${ICON.loop}</button>
        <button class="sv" title="Render the film to a 1080p MP4, frame by frame">${ICON.rec}<span class="lbl">Save video</span></button></div>
      <div class="cin-chaps"></div><ul class="cin-list" aria-live="polite"></ul>`;
    this.el = sel => H.querySelector(sel);
    this.stage = this.el(".cin-stage"); this.cgl = this.el("canvas.gl"); this.cov = this.el("canvas.ov"); this.g2 = this.cov.getContext("2d");

    // Some GPU/driver combinations refuse particular context attributes; fall back step by step.
    const tries = [{ powerPreference: "high-performance" }, {}, { powerPreference: "low-power" }, { failIfMajorPerformanceCaveat: false, depth: true, stencil: false }];
    let r = null, lastErr = null;
    for (const extra of tries) {
      try { r = new THREE.WebGLRenderer({ canvas: this.cgl, antialias: false, alpha: false, preserveDrawingBuffer: false, ...extra }); break; }
      catch (e) { lastErr = e; console.warn("[cinema] WebGL context attempt failed", extra, e.message); }
    }
    if (!r) throw lastErr;
    this.renderer = r;
    r.setPixelRatio(1); r.autoClear = true; r.setClearColor(0x070708, 1);
    r.toneMapping = THREE.NoToneMapping; r.outputColorSpace = THREE.LinearSRGBColorSpace;
    this.post = new Post(r, this.script.post || {});
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(30, 16 / 9, 0.02, 80);
    this.ctx = { THREE, cinema: this, scene: this.scene, camera: this.camera, renderer: r, script: this.script,
      param: (n, t, d) => this.tl.param(n, t ?? this.t, d), layer: (n, t) => this.tl.layer(n, t ?? this.t), hash01, mulberry32, smooth, clamp, lerp };
    if (this.script.setup) this.ctx.data = await this.script.setup(this.ctx);
    const res = v => typeof v === "function" ? v(this.ctx) : v;
    const shots = res(this.script.shots);
    const tl = this.tl = new Timeline({ ...this.script, shots });
    // scripts read the camera as Vega's array [tx, ty, tz, az, el, dist, fov]
    this.ctx.timeline = Object.assign(Object.create(tl), { camera: t => { const c = tl.camera(t); return [...c.target, c.az, c.el, c.dist, c.fov]; } });
    this.ctx.at = (id, dt) => this.tl.at(id, dt);
    // layers: { name: fn(scene, t, dt, params) } or { name: { init(ctx), update(scene, t, dt, params) } }
    this.layers = Object.entries(this.script.layers || {}).map(([name, L]) => ({ name, fn: typeof L === "function" ? L : L.update.bind(L), def: L }));
    for (const L of this.layers) if (L.def.init) await L.def.init(this.ctx);
    // callouts and captions may be functions of ctx: they can query the timeline and the layers
    const callouts = (res(this.script.callouts) || []).map((c, i) => resolveTimes(this.tl, { ...c, n: i + 1 }));
    const captions = [...(res(this.script.captions) || []), ...this.tl.shots.filter(s => s.caption).map(s => ({ ...s.caption, t0: s.t0, t1: s.t1, shot: undefined }))]
      .map(c => resolveTimes(this.tl, c)).sort((a, b) => a.t0 - b.t0);
    const titles = this.tl.shots.filter(s => s.titleCard).map(s => ({ ...s.titleCard, t0: s.t0 + (s.titleCard.in ?? 0.6), t1: s.t0 + (s.titleCard.out ?? s.duration - 0.8) }));
    const S = this.script;
    this.overlay = new Overlay({ titles, captions, callouts, status: S.status, theme: this.theme, legend: S.legend,
      corner: S.corner && (t => this.txt(S.corner, t)), overlay: S.overlay }, this.tl, this.ctx);

    this.buildUI();
    new ResizeObserver(() => this.resize()).observe(this.stage);
    this.resize();
    this.el(".cin-load").remove();
    const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
    this.seek(this.opts.t ?? (reduce ? (this.script.posterTime ?? 0) : 0));
    this.ready = true; window.__cinemaReady = true;
    if (!this.opts.paused && !reduce) {
      let started = false;
      new IntersectionObserver(es => { if (es[0].isIntersecting && !started) { started = true; this.play(); } else if (!es[0].isIntersecting && this.playing && !this.rec) this.pause(); }, { threshold: 0.35 }).observe(this.stage);
    }
    let last = performance.now();
    const frame = now => {
      const dt = Math.min(0.1, (now - last) / 1e3); last = now;
      if (this.playing) {
        let t = this.t + dt;
        if (t >= this.tl.duration) { if (this.rec) { this.stopRecording(true); t = this.tl.duration; } else if (this.loop) t = 0; else { t = this.tl.duration; this.pause(); } }
        this.t = t; this.draw(dt);
      } else if (this.dirty) this.draw(0);
      this.dirty = false;
      requestAnimationFrame(frame);
    };
    requestAnimationFrame(frame);
    return this;
  }

  buildUI() {
    const H = this.host, D = this.tl.duration;
    this.el(".pp").onclick = () => this.toggle();
    this.stage.onclick = () => { this.toggle(); H.focus({ preventScroll: true }); };
    const lp = this.el(".lp"); lp.setAttribute("aria-pressed", this.loop); lp.onclick = () => { this.loop = !this.loop; lp.setAttribute("aria-pressed", this.loop); };
    this.el(".sv").onclick = () => this.rec ? this.stopRecording(false) : this.record();
    const sc = this.el(".cin-scrub");
    for (const c of this.tl.chapters) if (c.t0 > 0) { const k = document.createElement("div"); k.className = "tk"; k.style.left = (100 * c.t0 / D) + "%"; k.title = c.title; sc.appendChild(k); }
    const seekX = e => { const b = sc.getBoundingClientRect(); this.seek(clamp((e.clientX - b.left) / b.width, 0, 1) * D); };
    sc.onpointerdown = e => { sc.setPointerCapture(e.pointerId); this._wasPlaying = this.playing; this.pause(); seekX(e); sc.onpointermove = seekX; };
    sc.onpointerup = () => { sc.onpointermove = null; if (this._wasPlaying) this.play(); };
    const ch = this.el(".cin-chaps");
    this.tl.chapters.forEach((c, i) => {
      const b = document.createElement("button"); b.innerHTML = `<b>${String(i + 1).padStart(2, "0")}</b>${c.title}`;
      b.onclick = () => { this.seek(c.t0 + 0.01); if (!this.playing) this.play(); };
      ch.appendChild(b);
    });
    document.addEventListener("keydown", e => {
      if (e.target.closest && e.target.closest("input,textarea,select")) return;
      const inside = H.contains(document.activeElement), b = this.stage.getBoundingClientRect();
      const inView = b.top < innerHeight * 0.6 && b.bottom > innerHeight * 0.4;
      if (!inside && !(document.activeElement === document.body && inView)) return;
      const ci = this.chapterIndex(this.t);
      if (e.key === " " || e.key === "k") { e.preventDefault(); this.toggle(); }
      else if (e.key === "ArrowRight") { e.preventDefault(); this.seek(Math.min(D, this.t + (e.shiftKey ? 1 : 5))); }
      else if (e.key === "ArrowLeft") { e.preventDefault(); this.seek(Math.max(0, this.t - (e.shiftKey ? 1 : 5))); }
      else if (e.key === "ArrowDown" || e.key === "]") { e.preventDefault(); const c = this.tl.chapters[ci + 1]; if (c) this.seek(c.t0 + 0.01); }
      else if (e.key === "ArrowUp" || e.key === "[") { e.preventDefault(); const c0 = this.tl.chapters[ci]; const c = this.t - c0.t0 > 2 ? c0 : this.tl.chapters[Math.max(0, ci - 1)]; this.seek(c.t0 + 0.01); }
      else if (e.key === "l") { lp.click(); }
      else if (e.key === "Home") { this.seek(0); }
    });
  }
  chapterIndex(t) { let k = 0; this.tl.chapters.forEach((c, i) => { if (c.t0 <= t + 1e-6) k = i; }); return k; }

  resize() {
    if (this.rec) return;
    const w = this.stage.clientWidth, h = this.stage.clientHeight;
    const dpr = Math.min(window.devicePixelRatio || 1, this.script.maxPixelRatio ?? 2);
    this.setPixels(Math.max(2, Math.round(w * dpr)), Math.max(2, Math.round(h * dpr)));
    this.compact = w < (this.script.compactBelow ?? 640);
    this.host.classList.toggle("compact", this.compact);
    this.dirty = true;
  }
  setPixels(W, Hh) {
    this.renderer.setSize(W, Hh, false); this.post.setSize(W, Hh);
    this.cov.width = W; this.cov.height = Hh;
    this.camera.aspect = W / Hh; this.camera.updateProjectionMatrix();
    this.pxW = W; this.pxH = Hh;
  }

  play() { if (this.t >= this.tl.duration - 1e-3) this.t = 0; this.playing = true; this.host.classList.remove("paused"); this.el(".pp").innerHTML = ICON.pause; this.el(".pp").setAttribute("aria-label", "Pause"); }
  pause() { this.playing = false; this.host.classList.add("paused"); this.el(".pp").innerHTML = ICON.play; this.el(".pp").setAttribute("aria-label", "Play"); this.dirty = true; }
  toggle() { if (this.rec) return; this.playing ? this.pause() : this.play(); }
  seek(t) { this.t = clamp(t, 0, this.tl.duration); this.draw(0); }

  /* ------------------------------------------------ one frame */
  draw(dt) {
    const t = this.t, tl = this.tl;
    const c = tl.camera(t), cam = this.camera, v = [...c.target, c.az, c.el, c.dist, c.fov];
    const az = v[3] * Math.PI / 180, el = v[4] * Math.PI / 180;
    cam.position.set(v[0] + v[5] * Math.cos(el) * Math.sin(az), v[1] + v[5] * Math.sin(el), v[2] + v[5] * Math.cos(el) * Math.cos(az));
    cam.fov = v[6];
    const sx = tl.param("shiftX", t, 0);              // lens shift: + moves the subject right (fraction of width)
    if (Math.abs(sx) > 1e-4) cam.setViewOffset(this.pxW, this.pxH, -sx * this.pxW, 0, this.pxW, this.pxH); else cam.clearViewOffset();
    cam.updateProjectionMatrix(); cam.lookAt(v[0], v[1], v[2]); cam.updateMatrixWorld();
    this.ctx.t = t; this.ctx.camTarget = new THREE.Vector3(v[0], v[1], v[2]); this.ctx.pxH = this.pxH; this.ctx.pxW = this.pxW;
    const pScale = this.pxH / (2 * Math.tan(cam.fov * Math.PI / 360));
    this.ctx.pointScale = pScale;
    const shot = tl.shots[tl.shotIndex(t)];
    for (const L of this.layers) {
      const w = tl.layer(L.name, t);
      const params = { w, t, shot, ctx: this.ctx, get: (n, d = 0) => tl.param(n, t, d) };
      L.fn(this.scene, t, dt, params);
    }
    const P = this.script.post || {};
    this.post.render(this.scene, cam, t, { bloom: tl.param("bloom", t, P.bloom ?? 0.9), exposure: tl.param("exposure", t, P.exposure ?? 1) });
    this.drawOverlay(t);
    if (this.rec) this.recFrame();
    this.updateUI(t);
  }

  updateUI(t) {
    const D = this.tl.duration, f = 100 * t / D;
    this.el(".cin-scrub .fl").style.width = f + "%"; this.el(".cin-scrub .hd").style.left = f + "%";
    this.el(".cin-time").textContent = `${fmtTime(t)} / ${fmtTime(D)}`;
    this.el(".cin-scrub").setAttribute("aria-valuenow", t.toFixed(1));
    const ci = this.chapterIndex(t);
    this.el(".cin-chaps").querySelectorAll("button").forEach((b, i) => b.classList.toggle("on", i === ci));
    if (this.compact) {
      const cap = this.captionAt(t), cos = this.visibleCallouts;
      const key = (cap ? cap.title : "") + "|" + cos.map(c => c.n + ":" + this.txt(c.detail, t)).join(",");
      if (key !== this._listKey) {
        this._listKey = key;
        const st = this.script.status || {};
        this.el(".cin-list").innerHTML = (cap ? `<li class="cap"><b>${cap.title}</b>${this.txt(cap.line, t) || ""}</li>` : "") + cos.map(c => {
          const s = st[c.status] || {}, col = c.color || s.color || "#8a8a94";
          return `<li class="co" style="border-left-color:${col}"><i style="background:${col}">${c.n}</i><span>${this.txt(c.label, t)}${s.label ? ` <small style="display:inline;color:${col}">· ${s.label}</small>` : ""}${c.detail ? `<small>${this.txt(c.detail, t)}</small>` : ""}</span></li>`;
        }).join("");
      }
    }
  }
  txt(v, t) { return typeof v === "function" ? v(t, this.ctx) : v; }
  captionAt(t) { return this.overlay.captionAt(t); }
  get visibleCallouts() { return this.overlay.visibleCallouts; }

  /* ------------------------------------------------ overlay (2D canvas, also composited into recordings) */
  drawOverlay(t) {
    const cam = this.camera, v = new THREE.Vector3();
    this.overlay.draw(this.g2, t, { width: this.pxW, height: this.pxH, compact: this.compact && !this.rec,
      project: p => { v.set(p[0], p[1], p[2]).project(cam); return [v.x, v.y, v.z]; } });
  }

  /* ------------------------------------------------ export: canvas + overlay → 1080p MP4, frame by frame */
  // Every frame is rendered at its exact time t = i / fps however long it takes, and encoded by
  // StoneLab's Mp4Sink (WebCodecs + Mediabunny), so the file never drops or repeats a frame.
  // Browsers without WebCodecs fall back to recording the canvas in real time (WebM).
  async record() {
    let Mp4Sink = null;
    if (window.VideoEncoder) try { ({ Mp4Sink } = await import("./stonelab-cinema-mp4.js")); } catch (e) { console.warn("[cinema] MP4 export unavailable", e); }
    if (!Mp4Sink) return this.recordRealtime();
    const W = 1920, H = 1080, fps = this.script.recordFps ?? 60, frames = Math.max(1, Math.round(this.tl.duration * fps));
    let sink;
    try { sink = await Mp4Sink.open({ width: W, height: H, fps }); } catch (e) { console.warn("[cinema] MP4 export unavailable", e); return this.recordRealtime(); }
    this.recCanvas = document.createElement("canvas"); this.recCanvas.width = W; this.recCanvas.height = H;
    this.recG = this.recCanvas.getContext("2d");
    const job = this.rec = { frameExact: true, keep: true, stop() { this.keep = false; this.stopped = true; } };
    this.pause(); this.setPixels(W, H); this.compact = false; this.host.classList.remove("compact"); this.host.classList.add("rec");
    const sv = this.el(".sv"); sv.innerHTML = `${ICON.stop}<span class="lbl">Stop</span>`;
    try {
      for (let i = 0; i < frames && !job.stopped; i++) {
        this.t = i / fps; this.draw(1 / fps);           // draws into recCanvas (recFrame)
        await sink.add(this.recCanvas, i);
        const lbl = this.el(".sv .lbl"); if (lbl) lbl.textContent = `Stop · ${Math.round(100 * (i + 1) / frames)}%`;
      }
      const blob = await sink.finish();
      if (job.keep) this.download(blob, (this.script.fileName || "film") + ".mp4");
    } finally {
      this.rec = null; this.host.classList.remove("rec");
      sv.innerHTML = `${ICON.rec}<span class="lbl">Save video</span>`;
      this.resize(); this.pause();
    }
  }
  download(blob, name) {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob); a.download = name; document.body.appendChild(a); a.click();
    setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 4000);
  }
  recordRealtime() {
    if (!window.MediaRecorder) { alert("This browser cannot record video (no MediaRecorder)."); return; }
    const W = 1920, H = 1080;
    this.recCanvas = document.createElement("canvas"); this.recCanvas.width = W; this.recCanvas.height = H;
    this.recG = this.recCanvas.getContext("2d");
    const stream = this.recCanvas.captureStream(60);
    const types = ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm"];
    const mimeType = types.find(m => MediaRecorder.isTypeSupported(m)) || "";
    this.rec = new MediaRecorder(stream, { mimeType, videoBitsPerSecond: 16e6 });
    this.recChunks = [];
    this.rec.ondataavailable = e => { if (e.data.size) this.recChunks.push(e.data); };
    this.rec.onstop = () => {
      if (this._recKeep) this.download(new Blob(this.recChunks, { type: "video/webm" }), (this.script.fileName || "film") + ".webm");
      this.rec = null; this.host.classList.remove("rec");
      const sv = this.el(".sv"); sv.innerHTML = `${ICON.rec}<span class="lbl">Save video</span>`;
      this.resize(); this.pause();
    };
    this.setPixels(W, H); this.compact = false; this.host.classList.remove("compact");
    this.host.classList.add("rec");
    const sv = this.el(".sv"); sv.innerHTML = `${ICON.stop}<span class="lbl">Stop</span>`;
    this.t = 0; this.draw(0); this.rec.start(250); this.play();
  }
  recFrame() {
    const g = this.recG; g.drawImage(this.cgl, 0, 0); g.drawImage(this.cov, 0, 0);
    const sv = this.el(".sv .lbl"); if (sv) sv.textContent = `Stop · ${Math.round(100 * this.t / this.tl.duration)}%`;
  }
  stopRecording(keep) {
    if (!this.rec) return;
    if (this.rec.frameExact) { if (!keep) this.rec.stop(); return; }
    this._recKeep = keep; this.playing = false; this.rec.stop();
  }
}

export async function createCinema(host, script, opts) { const c = new Cinema(host, script, opts); await c.init(); return c; }
