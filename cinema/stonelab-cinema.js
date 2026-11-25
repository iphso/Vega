// src/cinema/timeline.ts
var clamp = (x, a, b) => Math.min(b, Math.max(a, x));
var lerp = (a, b, u) => a + (b - a) * u;
var smooth = (x) => {
  x = clamp(x, 0, 1);
  return x * x * (3 - 2 * x);
};
function evalSpec(spec, lt) {
  if (spec == null) return void 0;
  if (typeof spec === "number" || typeof spec === "boolean") return +spec;
  const keys = Array.isArray(spec) ? spec : spec.keys;
  const ease = Array.isArray(spec) || spec.ease !== "linear" ? smooth : (x) => clamp(x, 0, 1);
  if (!keys.length) return 0;
  if (lt <= keys[0][0]) return keys[0][1];
  for (let i = 0; i < keys.length - 1; i++) {
    const [a, va] = keys[i];
    const [b, vb] = keys[i + 1];
    if (lt < b) return lerp(va, vb, ease((lt - a) / Math.max(b - a, 1e-6)));
  }
  return keys[keys.length - 1][1];
}
function lastOf(spec) {
  if (typeof spec === "number" || typeof spec === "boolean") return +spec;
  const keys = Array.isArray(spec) ? spec : spec.keys;
  return keys.length ? keys[keys.length - 1][1] : 0;
}
var Timeline = class {
  fade;
  shots;
  duration;
  byId;
  chapters = [];
  camKeys;
  constructor(spec) {
    this.fade = spec.fade ?? 1.2;
    let t = 0;
    this.shots = spec.shots.map((s, index) => {
      const o = { ...s, index, t0: t, t1: t + s.duration, _p: {}, _l: s.layers ?? {} };
      t = o.t1;
      return o;
    });
    this.duration = t;
    this.byId = Object.fromEntries(this.shots.filter((s) => s.id).map((s) => [s.id, s]));
    for (const s of this.shots) if (s.chapter) this.chapters.push({ title: s.chapter, t0: s.t0, shot: s });
    let prev = { ...spec.defaults ?? {} };
    for (const s of this.shots) {
      const own = s.params ?? {};
      for (const k of /* @__PURE__ */ new Set([...Object.keys(prev), ...Object.keys(own)])) s._p[k] = k in own ? own[k] : prev[k];
      prev = {};
      for (const k in s._p) prev[k] = lastOf(s._p[k]);
    }
    this.camKeys = this.buildCamera();
  }
  /** Film time of `dt` seconds into the shot with this id. */
  at(id, dt = 0) {
    const s = this.byId[id];
    if (!s) throw new Error(`no shot ${id}`);
    return s.t0 + dt;
  }
  shotIndex(t) {
    const S = this.shots;
    if (t <= 0) return 0;
    if (t >= this.duration) return S.length - 1;
    let lo = 0;
    let hi = S.length - 1;
    while (lo < hi) {
      const m = lo + hi + 1 >> 1;
      if (S[m].t0 <= t) lo = m;
      else hi = m - 1;
    }
    return lo;
  }
  shot(t) {
    return this.shots[this.shotIndex(t)];
  }
  /** The crossfaded value of a param ("_p") or layer weight ("_l") at film time t. */
  value(kind, name, t, dflt) {
    const S = this.shots;
    const i = this.shotIndex(t);
    const s = S[i];
    const v = (sh) => evalSpec(sh[kind][name], t - sh.t0) ?? dflt;
    const F = s.fade ?? this.fade;
    const h = F / 2;
    if (i > 0 && t < s.t0 + h && !s.cut) return lerp(v(S[i - 1]), v(s), smooth((t - (s.t0 - h)) / F));
    if (i < S.length - 1 && t > s.t1 - h && !S[i + 1].cut) {
      const n = S[i + 1];
      const Fn = n.fade ?? this.fade;
      if (t > s.t1 - Fn / 2) return lerp(v(s), v(n), smooth((t - (s.t1 - Fn / 2)) / Fn));
    }
    return v(s);
  }
  param(name, t, dflt = 0) {
    return this.value("_p", name, t, dflt);
  }
  layer(name, t) {
    return this.value("_l", name, t, 0);
  }
  buildCamera() {
    const keys = [];
    for (const s of this.shots)
      for (const k of s.camera ?? []) {
        const at = k.at ?? 0;
        const tg = k.target ?? [0, 0, 0];
        let az = k.az;
        let el = k.el;
        let dist = k.dist;
        if (k.pos) {
          const d = [k.pos[0] - tg[0], k.pos[1] - tg[1], k.pos[2] - tg[2]];
          dist = Math.hypot(...d);
          el = Math.asin(d[1] / dist) * 180 / Math.PI;
          az = Math.atan2(d[0], d[2]) * 180 / Math.PI;
        }
        keys.push({ t: s.t0 + at, v: [tg[0], tg[1], tg[2], az ?? 0, el ?? 10, dist ?? 5, k.fov ?? 30], m: [], ease: !!k.ease, cut: !!k.cut || !!s.cut && at === 0 });
      }
    keys.sort((a, b) => a.t - b.t);
    for (let i = 1; i < keys.length; i++) {
      let a = keys[i].v[3];
      const p = keys[i - 1].v[3];
      while (a - p > 180) a -= 360;
      while (a - p < -180) a += 360;
      keys[i].v[3] = a;
    }
    keys.forEach((k, i) => {
      const A = keys[i - 1];
      const B = keys[i + 1];
      const end = !A || !B || k.ease || k.cut || B.cut;
      k.m = k.v.map((_, j) => end ? 0 : (B.v[j] - A.v[j]) / Math.max(B.t - A.t, 1e-6));
    });
    return keys;
  }
  camera(t) {
    const K = this.camKeys;
    const pack = (v) => ({ target: [v[0], v[1], v[2]], az: v[3], el: v[4], dist: v[5], fov: v[6] });
    if (!K.length) return pack([0, 1, 0, 0, 10, 5, 30]);
    if (t <= K[0].t) return pack(K[0].v);
    if (t >= K[K.length - 1].t) return pack(K[K.length - 1].v);
    let i = 0;
    while (i < K.length - 2 && K[i + 1].t <= t) i++;
    const a = K[i];
    const b = K[i + 1];
    if (b.cut) return pack(a.v);
    const h = b.t - a.t;
    const s = (t - a.t) / h;
    const s2 = s * s;
    const s3 = s2 * s;
    const h00 = 2 * s3 - 3 * s2 + 1;
    const h10 = s3 - 2 * s2 + s;
    const h01 = -2 * s3 + 3 * s2;
    const h11 = s3 - s2;
    return pack(a.v.map((x, j) => h00 * x + h10 * h * a.m[j] + h01 * b.v[j] + h11 * h * b.m[j]));
  }
};
function orbitOf(c) {
  const rad = Math.PI / 180;
  return { target: [...c.target], yaw: c.az * rad, pitch: c.el * rad, distance: c.dist, fovY: c.fov * rad };
}
function eyeOf(c) {
  const az = c.az * Math.PI / 180;
  const el = c.el * Math.PI / 180;
  return [c.target[0] + c.dist * Math.cos(el) * Math.sin(az), c.target[1] + c.dist * Math.sin(el), c.target[2] + c.dist * Math.cos(el) * Math.cos(az)];
}

// src/cinema/overlay.ts
var DESIGN_W = 1600;
var DESIGN_H = 900;
var clamp2 = (x, a, b) => Math.min(b, Math.max(a, x));
var lerp2 = (a, b, u) => a + (b - a) * u;
var smoother = (x) => {
  x = clamp2(x, 0, 1);
  return x * x * x * (x * (x * 6 - 15) + 10);
};
var window01 = (t, t0, t1, fin = 0.5, fout = 0.5) => Math.min(smooth((t - t0) / fin), 1 - smooth((t - (t1 - fout)) / fout));
function mulberry32(a) {
  return () => {
    a |= 0;
    a = a + 1831565813 | 0;
    let t = Math.imul(a ^ a >>> 15, 1 | a);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
    return ((t ^ t >>> 14) >>> 0) / 4294967296;
  };
}
function hash01(i, k = 0) {
  let x = Math.imul(i ^ 2654435769, 2246822507) ^ Math.imul(k + 668265263, 3266489909);
  x ^= x >>> 15;
  x = Math.imul(x, 739982445);
  x ^= x >>> 12;
  x = Math.imul(x, 695872825);
  x ^= x >>> 15;
  return (x >>> 0) / 4294967296;
}
var DEFAULT_THEME = {
  font: '-apple-system, "Segoe UI", system-ui, sans-serif',
  mono: 'ui-monospace, "SF Mono", Menlo, Consolas, monospace',
  ink: "#e8e8ec",
  ink2: "#8a8a94",
  ink3: "#55555e",
  panel: "rgba(14,14,18,0.80)",
  rule: "rgba(255,255,255,0.09)"
};
function resolveTimes(timeline, c) {
  const base = c.shot ? timeline.at(c.shot) : 0;
  const t0 = c.t0 ?? base + (c.in ?? 0);
  const t1 = c.t1 ?? (c.out != null ? base + c.out : c.shot ? timeline.byId[c.shot].t1 : timeline.duration);
  return { ...c, t0, t1 };
}
function roundRect(g, x, y, w, h, r) {
  g.beginPath();
  g.moveTo(x + r, y);
  g.arcTo(x + w, y, x + w, y + h, r);
  g.arcTo(x + w, y + h, x, y + h, r);
  g.arcTo(x, y + h, x, y, r);
  g.arcTo(x, y, x + w, y, r);
  g.closePath();
}
function wrap(g, text, maxW, maxLines) {
  const words = String(text).split(/\s+/);
  const lines = [];
  let cur = "";
  for (const w of words) {
    const t = cur ? cur + " " + w : w;
    if (g.measureText(t).width <= maxW || !cur) cur = t;
    else {
      lines.push(cur);
      cur = w;
    }
  }
  if (cur) lines.push(cur);
  if (lines.length > maxLines) {
    const l = lines.slice(0, maxLines);
    let s = l[maxLines - 1];
    while (s.length > 1 && g.measureText(s + "\u2026").width > maxW) s = s.slice(0, -1);
    l[maxLines - 1] = s.replace(/[\s,;:.–-]+$/, "") + "\u2026";
    return l;
  }
  return lines;
}
var Overlay = class {
  constructor(spec, timeline, ctx) {
    this.spec = spec;
    this.timeline = timeline;
    this.ctx = ctx;
    this.theme = { ...DEFAULT_THEME, ...spec.theme ?? {} };
  }
  theme;
  /** Callouts drawn clearly in the last frame (for a list beside a compact player). */
  visibleCallouts = [];
  txt(v, t) {
    return typeof v === "function" ? v(t, this.ctx) : v;
  }
  captionAt(t) {
    let c = null;
    for (const k of this.spec.captions) if (t >= k.t0 && t < k.t1) c = k;
    return c;
  }
  /** Clears the context and draws the overlay at film time t. */
  draw(g, t, o) {
    const W = o.width;
    const H = o.height;
    const U = W / DESIGN_W;
    const T = this.theme;
    const S = this.spec;
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.clearRect(0, 0, W, H);
    g.setTransform(U, 0, 0, U, 0, 0);
    const DH = H / U;
    const compact = o.compact;
    const font = (w, s, mono) => `${w} ${s}px ${mono ? T.mono : T.font}`;
    g.textBaseline = "alphabetic";
    if (S.corner && !compact) {
      const cA = this.timeline.param("hud", t, 1);
      if (cA > 0.01) {
        g.globalAlpha = cA;
        g.font = font(500, compact ? 20 : 12.5, true);
        g.fillStyle = T.ink3;
        g.textAlign = "left";
        const [l, r] = S.corner(t, this.ctx);
        if (l) g.fillText(l.toUpperCase(), 40, 44);
        if (r && !compact) {
          g.textAlign = "right";
          g.fillText(r.toUpperCase(), DESIGN_W - 40, 44);
        }
        g.globalAlpha = 1;
      }
    }
    for (const c of S.titles) {
      const a = window01(t, c.t0, c.t1, 1.1, 0.9);
      if (a <= 3e-3) continue;
      const y0 = DH * 0.4;
      const x0 = 96;
      const rise = (1 - smoother(clamp2((t - c.t0) / 1.4, 0, 1))) * 14;
      g.globalAlpha = a;
      g.textAlign = "left";
      if (c.kicker) {
        g.font = font(500, compact ? 22 : 14, true);
        g.fillStyle = c.kickerColor || "#5b9dff";
        g.fillText(c.kicker.toUpperCase(), x0, y0 - 66 + rise);
      }
      g.font = font(600, compact ? 84 : 64);
      g.fillStyle = T.ink;
      g.fillText(c.title, x0, y0 + rise);
      if (c.sub) {
        g.font = font(400, compact ? 32 : 22);
        g.fillStyle = "rgba(232,232,236,0.72)";
        wrap(g, c.sub, compact ? 900 : 640, 3).forEach((l, i) => g.fillText(l, x0, y0 + 44 + rise + i * (compact ? 42 : 31)));
      }
      if (c.meta) {
        g.font = font(400, compact ? 32 : 22);
        const nl = c.sub ? wrap(g, c.sub, compact ? 900 : 640, 3).length : 0;
        g.font = font(500, compact ? 20 : 12.5, true);
        g.fillStyle = T.ink3;
        g.fillText(c.meta.toUpperCase(), x0, y0 + 44 + nl * (compact ? 42 : 31) + 22 + rise);
      }
      g.globalAlpha = 1;
    }
    this.drawCallouts(g, t, DH, compact, font, o.project);
    for (const c of S.captions) {
      const a = window01(t, c.t0, c.t1, 0.7, 0.6);
      if (a <= 3e-3) continue;
      const x0 = 56;
      const rise = (1 - smoother(clamp2((t - c.t0) / 0.9, 0, 1))) * 10;
      const s = compact ? 1.7 : 1;
      g.globalAlpha = a;
      g.textAlign = "left";
      g.font = font(400, 16.5 * s);
      const lines = compact ? [] : wrap(g, this.txt(c.line, t) || "", 760, 2);
      let y = DH - 52 - (lines.length - 1) * 23 + rise;
      const grd = g.createLinearGradient(0, DH - 230, 0, DH);
      grd.addColorStop(0, "rgba(7,7,8,0)");
      grd.addColorStop(1, `rgba(7,7,8,${0.55 * a})`);
      g.globalAlpha = 1;
      g.fillStyle = grd;
      g.fillRect(0, DH - 230, DESIGN_W, 230);
      g.globalAlpha = a;
      if (lines.length) {
        g.fillStyle = "rgba(232,232,236,0.74)";
        lines.forEach((l, i) => g.fillText(l, x0, y + i * 23));
        y -= 34 * s;
      } else y += 4;
      g.font = font(600, 28 * s);
      g.fillStyle = T.ink;
      g.fillText(this.txt(c.title, t), x0, y);
      if (c.kicker && !compact) {
        g.font = font(500, 12 * s, true);
        const k = this.txt(c.kicker, t).toUpperCase();
        const ky = y - 36 * s;
        if (c.status) {
          const st = (S.status || {})[c.status] || {};
          const col = c.color || st.color || T.ink3;
          g.fillStyle = col;
          g.beginPath();
          g.arc(x0 + 4, ky - 4 * s, 4 * s, 0, 7);
          g.fill();
          g.fillStyle = col;
          g.fillText(k, x0 + 15 * s, ky);
        } else {
          g.fillStyle = c.kickerColor || T.ink2;
          g.fillText(k, x0, ky);
        }
      }
      g.globalAlpha = 1;
    }
    const la = this.timeline.param("legend", t, 0);
    if (la > 0.01 && S.legend) {
      const items = typeof S.legend === "function" ? S.legend(t, this.ctx) : S.legend;
      g.globalAlpha = la;
      g.font = font(500, compact ? 20 : 13);
      g.textAlign = "left";
      const widths = items.map((it) => g.measureText(it.label).width + (compact ? 40 : 30));
      let x = DESIGN_W - 48 - widths.reduce((a, b) => a + b, 0);
      const y = DH - 54;
      items.forEach((it, i) => {
        g.fillStyle = it.color;
        roundRect(g, x, y - (compact ? 14 : 10), compact ? 16 : 11, compact ? 16 : 11, 3);
        g.fill();
        g.fillStyle = T.ink2;
        g.fillText(it.label, x + (compact ? 24 : 17), y);
        x += widths[i];
      });
      g.globalAlpha = 1;
    }
    if (S.overlay) {
      g.save();
      S.overlay(g, t, { ctx: this.ctx, W: DESIGN_W, H: DH, compact, font, theme: T });
      g.restore();
    }
  }
  drawCallouts(g, t, DH, compact, font, project) {
    const T = this.theme;
    const st = this.spec.status || {};
    const items = [];
    for (const c of this.spec.callouts) {
      const a = window01(t, c.t0, c.t1, c.fadeIn ?? 0.7, c.fadeOut ?? 0.5);
      if (a <= 3e-3) continue;
      const p = typeof c.at === "function" ? c.at(t, this.ctx) : c.at;
      if (!p) continue;
      const q = p;
      const v = project([q.x ?? q[0], q.y ?? q[1], q.z ?? q[2]]);
      if (v[2] > 1 || v[2] < -1) continue;
      const x = (v[0] + 1) / 2 * DESIGN_W;
      const y = (1 - v[1]) / 2 * DH;
      const m = 24;
      const vis = smooth(Math.min(x - m, DESIGN_W - m - x, y - m, DH - m - y) / 40);
      if (vis <= 0) continue;
      const s = (c.status ? st[c.status] : void 0) || {};
      const col = c.color || s.color || T.ink2;
      items.push({ c, a: a * vis, x, y, col, sLabel: c.statusLabel ?? s.label });
    }
    this.visibleCallouts = items.filter((i) => i.a > 0.3).map((i) => i.c);
    if (!items.length) return;
    if (compact) {
      g.textAlign = "center";
      for (const it of items) {
        g.globalAlpha = it.a;
        g.fillStyle = it.col;
        g.beginPath();
        g.arc(it.x, it.y, 40, 0, 7);
        g.fill();
        g.strokeStyle = "rgba(7,7,8,0.85)";
        g.lineWidth = 5;
        g.stroke();
        g.fillStyle = "#0c0c0e";
        g.font = font(700, 44, true);
        g.fillText(String(it.c.n), it.x, it.y + 15);
      }
      g.globalAlpha = 1;
      return;
    }
    const PADX = 12;
    const PADY = 9;
    for (const it of items) {
      const c = it.c;
      const mini = c.style === "compact";
      it.label = this.txt(c.label, t);
      it.detail = mini ? null : this.txt(c.detail, t);
      g.font = font(600, mini ? 14.5 : 16);
      const lw = g.measureText(it.label).width;
      g.font = font(500, 11, true);
      const sw = it.sLabel && !mini ? g.measureText(it.sLabel.toUpperCase()).width : 0;
      g.font = font(400, 13.5);
      it.lines = it.detail ? wrap(g, it.detail, c.maxWidth ?? 285, c.maxLines ?? 2) : [];
      const dw = Math.max(0, ...it.lines.map((l) => g.measureText(l).width));
      it.w = Math.min(340, Math.max(lw + (mini ? 22 : 0), sw, dw) + 2 * PADX + 3);
      it.h = mini ? 32 : PADY * 2 + (sw ? 18 : 0) + 20 + it.lines.length * 18;
    }
    const top = 64;
    const bottom = DH - (this.captionAt(t) ? 178 : 40);
    const groups = { left: [], right: [] };
    for (const it of items) {
      it.side = it.c.side || (it.x > DESIGN_W * 0.5 ? "right" : "left");
      groups[it.side].push(it);
    }
    for (const [side, G] of Object.entries(groups)) {
      if (!G.length) continue;
      const gap = 56;
      if (side === "right") {
        const col = Math.max(...G.map((i) => i.x + (i.c.offset ?? gap)));
        for (const i of G) i.bx = Math.min(DESIGN_W - 32 - i.w, i.c.column ?? col);
      } else {
        const col = Math.min(...G.map((i) => i.x - (i.c.offset ?? gap)));
        for (const i of G) i.bx = Math.max(32, (i.c.column ?? col) - i.w);
      }
      G.forEach((i) => {
        i.by = i.y + (i.c.dy ?? 0) - i.h / 2;
        i.eff = i.h * smooth(i.a * 1.4);
      });
      G.sort((a, b) => a.by - b.by);
      for (let pass = 0; pass < 3; pass++) {
        for (let k = 0; k < G.length; k++) {
          const lo = k ? G[k - 1].by + G[k - 1].eff + 8 * smooth(G[k - 1].a * 1.4) : top;
          G[k].by = Math.max(G[k].by, lo);
        }
        for (let k = G.length - 1; k >= 0; k--) {
          const hi = k < G.length - 1 ? G[k + 1].by - 8 * smooth(G[k].a * 1.4) - G[k].eff : bottom - G[k].h;
          G[k].by = Math.min(G[k].by, hi);
        }
        G.forEach((i) => {
          i.by = Math.max(top, i.by);
        });
      }
    }
    for (const it of items) {
      const c = it.c;
      const mini = c.style === "compact";
      const a = it.a;
      const right = it.side === "right";
      const lineA = smooth(a * 1.6);
      const boxA = smooth((a - 0.3) / 0.7);
      const slide = (1 - boxA) * 10 * (right ? -1 : 1);
      const bx = it.bx + slide;
      const by = it.by;
      const ex = right ? bx : bx + it.w;
      const ey = by + Math.min(it.h / 2, 22);
      const elbowX = ex + (right ? -18 : 18);
      const pts = [[it.x, it.y], [elbowX, ey], [ex, ey]];
      const seg = [Math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]), Math.abs(pts[2][0] - pts[1][0])];
      const total = seg[0] + seg[1];
      let rem = total * lineA;
      g.globalAlpha = 0.75 * Math.min(1, a * 1.3);
      g.strokeStyle = it.col;
      g.lineWidth = 1.25;
      g.beginPath();
      g.moveTo(...pts[0]);
      for (let k = 0; k < 2 && rem > 0; k++) {
        const u = Math.min(1, rem / Math.max(seg[k], 1e-6));
        g.lineTo(lerp2(pts[k][0], pts[k + 1][0], u), lerp2(pts[k][1], pts[k + 1][1], u));
        rem -= seg[k];
      }
      g.stroke();
      const pulse = 0.5 + 0.5 * Math.sin(t * 3.1 + c.n);
      g.globalAlpha = Math.min(1, a * 1.5) * (0.25 + 0.2 * pulse);
      g.fillStyle = it.col;
      g.beginPath();
      g.arc(it.x, it.y, 7 + 2.5 * pulse, 0, 7);
      g.fill();
      g.globalAlpha = Math.min(1, a * 1.5);
      g.beginPath();
      g.arc(it.x, it.y, 3.4, 0, 7);
      g.fill();
      g.strokeStyle = "rgba(7,7,8,0.9)";
      g.lineWidth = 1.2;
      g.stroke();
      if (boxA <= 0.01) continue;
      g.globalAlpha = boxA;
      roundRect(g, bx, by, it.w, it.h, 6);
      g.fillStyle = T.panel;
      g.fill();
      g.strokeStyle = T.rule;
      g.lineWidth = 1;
      g.stroke();
      g.save();
      roundRect(g, bx, by, it.w, it.h, 6);
      g.clip();
      g.fillStyle = it.col;
      g.fillRect(right ? bx : bx + it.w - 3, by, 3, it.h);
      g.restore();
      g.textAlign = "left";
      const tx = bx + PADX + (right ? 3 : 0);
      if (mini) {
        g.fillStyle = it.col;
        g.beginPath();
        g.arc(tx + 4, by + 16, 4, 0, 7);
        g.fill();
        g.font = font(600, 14.5);
        g.fillStyle = T.ink;
        g.fillText(it.label, tx + 14, by + 21);
      } else {
        let y = by + PADY;
        if (it.sLabel) {
          g.font = font(500, 11, true);
          g.fillStyle = it.col;
          g.fillText(it.sLabel.toUpperCase(), tx, y + 10);
          y += 18;
        }
        g.font = font(600, 16);
        g.fillStyle = T.ink;
        g.fillText(it.label, tx, y + 15);
        y += 20;
        g.font = font(400, 13.5);
        g.fillStyle = "#a2a2ac";
        it.lines.forEach((l, k) => g.fillText(l, tx, y + 14 + k * 18));
      }
    }
    g.globalAlpha = 1;
  }
};

// src/cinema/film.ts
function frameCount(duration, fps) {
  return Math.max(1, Math.round(duration * fps));
}
function simTimeAt(timeline, t, fps) {
  let sim = 0;
  const n = Math.round(t * fps);
  for (let i = 1; i <= n; i++) sim += timeline.param("simSpeed", (i - 0.5) / fps, 1) / fps;
  return sim;
}
async function renderFilm(o) {
  const timeline = o.timeline instanceof Timeline ? o.timeline : new Timeline(o.timeline);
  const frames = frameCount(timeline.duration, o.fps);
  const started = performance.now();
  let simTime = 0;
  if (o.preroll) {
    await o.advance(o.preroll);
    simTime += o.preroll;
  }
  for (let index = 0; index < frames && !o.signal?.aborted; index++) {
    const t = index / o.fps;
    if (index > 0) {
      const dt = timeline.param("simSpeed", t - 0.5 / o.fps, 1) / o.fps;
      if (dt > 0) await o.advance(dt);
      simTime += dt;
    }
    await o.frame({ index, t, simTime, camera: timeline.camera(t), timeline });
    o.onProgress?.({ frame: index + 1, frames, simTime, elapsed: (performance.now() - started) / 1e3 });
  }
}
export {
  DEFAULT_THEME,
  DESIGN_H,
  DESIGN_W,
  Overlay,
  Timeline,
  clamp2 as clamp,
  evalSpec,
  eyeOf,
  frameCount,
  hash01,
  lerp2 as lerp,
  mulberry32,
  orbitOf,
  renderFilm,
  resolveTimes,
  simTimeAt,
  smooth,
  smoother,
  window01
};
