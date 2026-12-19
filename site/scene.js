// 3D "memory" scene. Each point is one real question from results.json:
// mint = known, red = forgotten after the update, amber = new Demo Bank fact (fictional).
import * as THREE from "./vendor/three.module.min.js";

const canvas = document.getElementById("scene");
const tip = document.getElementById("tip");
let renderer;
try { renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false }); }
catch (e) { canvas.style.display = "none"; console.warn("WebGL unavailable", e); }

const C = { known: new THREE.Color("#8ff0c4"), mint: new THREE.Color("#39e6a0"), red: new THREE.Color("#ff4f5e"), amber: new THREE.Color("#ffb547"),
  gray: new THREE.Color("#2c3632"), dust: new THREE.Color("#3b4a44") };

if (renderer) {
  renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
  renderer.setClearColor("#06080a", 1);
  const scene = new THREE.Scene();
  scene.fog = new THREE.FogExp2("#06080a", 0.06);
  const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 100);
  camera.position.set(0, 0, 7);
  const world = new THREE.Group(); scene.add(world);

  // ---- glow point material ----
  const mat = new THREE.ShaderMaterial({
    uniforms: { uPR: { value: renderer.getPixelRatio() }, uTime: { value: 0 } },
    vertexShader: `
      attribute float size; attribute float alpha; attribute vec3 color;
      varying vec3 vC; varying float vA; uniform float uPR;
      void main(){ vC=color; vA=alpha; vec4 mv=modelViewMatrix*vec4(position,1.0);
        gl_PointSize=size*uPR*(26.0/-mv.z); gl_Position=projectionMatrix*mv; }`,
    fragmentShader: `
      varying vec3 vC; varying float vA;
      void main(){ float d=length(gl_PointCoord-0.5); if(d>0.5) discard;
        float core=smoothstep(0.18,0.0,d); float glow=pow(smoothstep(0.5,0.0,d),2.0)*0.45;
        gl_FragColor=vec4(vC*(core*1.4+glow), vA*(core+glow)); }`,
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
  });

  // ---- dust ----
  {
    const n = 700, pos = new Float32Array(n * 3), col = new Float32Array(n * 3), size = new Float32Array(n), alpha = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const r = 6 + Math.random() * 14, t = Math.random() * Math.PI * 2, p = Math.acos(2 * Math.random() - 1);
      pos.set([r * Math.sin(p) * Math.cos(t), r * Math.sin(p) * Math.sin(t), r * Math.cos(p) - 4], i * 3);
      col.set([C.dust.r, C.dust.g, C.dust.b], i * 3); size[i] = 1.2 + Math.random() * 2; alpha[i] = 0.5 + Math.random() * 0.5;
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(pos, 3)); g.setAttribute("color", new THREE.BufferAttribute(col, 3));
    g.setAttribute("size", new THREE.BufferAttribute(size, 1)); g.setAttribute("alpha", new THREE.BufferAttribute(alpha, 1));
    scene.add(new THREE.Points(g, mat));
  }

  // ---- clusters ----
  let clusters = [], N_OLD = 0, N_NEW = 0, oldList = [], newList = [];
  function fib(i, n) { const y = 1 - (i / (n - 1)) * 2, r = Math.sqrt(1 - y * y), th = i * Math.PI * (3 - Math.sqrt(5)); return new THREE.Vector3(Math.cos(th) * r, y, Math.sin(th) * r); }
  function build() {
    for (const c of clusters) { world.remove(c.points); world.remove(c.lines); }
    const LL = window.LL; oldList = LL.oldKnown(); newList = LL.R.new_facts; N_OLD = oldList.length; N_NEW = newList.length;
    const n = N_OLD + N_NEW;
    const rnd = mulberry(7);
    const base = [];
    for (let i = 0; i < N_OLD; i++) base.push(fib(i, N_OLD).multiplyScalar(1.55 * (0.86 + rnd() * 0.24)));
    for (let i = 0; i < N_NEW; i++) base.push(fib(i, N_NEW).multiplyScalar(0.78 * (0.85 + rnd() * 0.3)));
    const far = base.map((_, i) => i < N_OLD ? null : new THREE.Vector3(rnd() - .5, rnd() - .5, rnd() - .5).normalize().multiplyScalar(9 + rnd() * 4));
    // edges between nearest old nodes
    const edges = [];
    for (let i = 0; i < N_OLD; i++) {
      const d = []; for (let j = 0; j < N_OLD; j++) if (j !== i) d.push([base[i].distanceToSquared(base[j]), j]);
      d.sort((a, b) => a[0] - b[0]); for (let k = 0; k < 2; k++) if (i < d[k][1]) edges.push([i, d[k][1]]);
    }
    for (let i = N_OLD; i < n; i++) { let best = 0, bd = 1e9; for (let j = 0; j < N_OLD; j++) { const dd = base[i].distanceToSquared(base[j]); if (dd < bd) { bd = dd; best = j; } } edges.push([i, best]); }
    clusters = [0, 1].map((k) => {
      const g = new THREE.BufferGeometry();
      const pos = new Float32Array(n * 3), col = new Float32Array(n * 3), size = new Float32Array(n), alpha = new Float32Array(n);
      g.setAttribute("position", new THREE.BufferAttribute(pos, 3)); g.setAttribute("color", new THREE.BufferAttribute(col, 3));
      g.setAttribute("size", new THREE.BufferAttribute(size, 1)); g.setAttribute("alpha", new THREE.BufferAttribute(alpha, 1));
      const points = new THREE.Points(g, mat); points.frustumCulled = false;
      const lg = new THREE.BufferGeometry(), lpos = new Float32Array(edges.length * 6), lcol = new Float32Array(edges.length * 6);
      lg.setAttribute("position", new THREE.BufferAttribute(lpos, 3)); lg.setAttribute("color", new THREE.BufferAttribute(lcol, 3));
      const lines = new THREE.LineSegments(lg, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.22, blending: THREE.AdditiveBlending, depthWrite: false }));
      lines.frustumCulled = false;
      world.add(points); world.add(lines);
      const cur = { pos: base.map((b, i) => (i < N_OLD ? b.clone() : far[i].clone())), col: base.map(() => C.known.clone()), size: base.map(() => 0), alpha: base.map(() => 0) };
      return { k, points, lines, edges, cur, tgt: null, center: new THREE.Vector3(), tcenter: new THREE.Vector3(), scale: 1, tscale: 1, rot: 0 };
    });
    clusters.forEach((c) => (c.base = base, c.far = far));
    applyState(state);
  }
  function mulberry(a) { return () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }

  // ---- states ----
  let hovered = null;
  let state = "intro", interactive = false, dim = 1, tdim = 1, wobble = 0;
  function finalOf(mode) { return window.LL.R.runs[window.LL.RUN][mode].final; }
  function applyState(s) {
    state = s; if (!clusters.length) return;
    const wide = innerWidth / innerHeight > 1.1, side = window.__llSide || "center";
    const off = wide ? (side === "left" ? 1.5 : side === "right" ? -1.5 : 0) : 0;
    const R = window.LL.R;
    interactive = s === "split" || s === "ordinary";
    tdim = s === "page" ? 0.28 : s === "map" ? 0.3 : 1;
    wobble = s === "wobble" ? 1 : s === "notrag" ? 0.5 : 0;
    const showNew = !["intro", "wobble", "page"].includes(s);
    for (const c of clusters) {
      const mode = c.k === 0 ? "ordinary" : "replay";
      const colored = s === "ordinary" ? c.k === 0 : (s === "split" || s === "map");
      const fin = colored || (s === "calm" && c.k === 1) ? finalOf(mode) : null;
      const visible = c.k === 0 ? s !== "calm" : ["split", "map", "calm"].includes(s);
      c.tgt = c.base.map((b, i) => {
        const isNew = i >= N_OLD;
        let col = C.known, size = 7, alpha = 0.95, p = b.clone();
        if (isNew) {
          const f = R.new_facts[i - N_OLD];
          if (!showNew) { p = c.far[i].clone(); alpha = 0; }
          col = C.amber; size = 10;
          if (fin) { const ok = fin.new[f.id].ok || R.base.new[f.id].ok; col = ok ? C.amber : C.gray; size = ok ? 8.5 : 5; }
        } else if (fin) {
          const ok = fin.old[oldList[i].id].ok;
          col = ok ? C.mint : C.red; size = ok ? 6.5 : 10;
          if (!ok) p.multiplyScalar(1.28);
        }
        if (!visible) alpha = 0;
        return { p, col, size, alpha };
      });
      if (s === "split" || s === "map") { c.tcenter.set(wide ? (c.k === 0 ? -2.1 : 2.1) : 0, wide ? 0.45 : (c.k === 0 ? 1.55 : -1.25), 0); c.tscale = wide ? 0.95 : 0.72; }
      else if (s === "calm") { c.tcenter.set(0, 0.2, 0); c.tscale = 1; }
      else { c.tcenter.set(off, wide ? 0 : (s === "intro" ? 1.2 : 0), 0); c.tscale = s === "intro" ? (wide ? 1.25 : 0.9) : 1; }
    }
    if (!interactive) hideTip();
  }
  window.addEventListener("ll-state", (e) => applyState(e.detail));
  window.addEventListener("ll-data", build);
  if (window.LL && window.LL.R) build();

  // ---- hover ----
  const ray = new THREE.Raycaster(); ray.params.Points.threshold = 0.09;
  const mouse = new THREE.Vector2(-9, -9); let mx = 0, my = 0;
  function hideTip() { tip.hidden = true; hovered = null; }
  function onMove(x, y) {
    mx = (x / innerWidth) * 2 - 1; my = -(y / innerHeight) * 2 + 1; mouse.set(mx, my);
    if (!interactive || !clusters.length) return;
    ray.setFromCamera(mouse, camera);
    let hit = null;
    for (const c of clusters) {
      if (state === "ordinary" && c.k === 1) continue;
      const h = ray.intersectObject(c.points)[0]; if (h && c.cur.alpha[h.index] > 0.3 && (!hit || h.distance < hit.distance)) hit = { ...h, c };
    }
    if (!hit) { hideTip(); return; }
    showTip(hit.c, hit.index, x, y);
  }
  function showTip(c, i, x, y) {
    const R = window.LL.R, run = R.runs[window.LL.RUN];
    let q, b, a, r, label = "";
    if (i < N_OLD) { const f = oldList[i]; q = f.q; b = R.base.old[f.id]; a = run.ordinary.final.old[f.id]; r = run.replay.final.old[f.id]; }
    else { const f = R.new_facts[i - N_OLD]; q = f.test; b = R.base.new[f.id]; a = run.ordinary.final.new[f.id]; r = run.replay.final.new[f.id]; label = "New fact (fictional Demo Bank)"; }
    const row = (n, v) => { const d = document.createElement("div"); d.className = "r"; const s1 = document.createElement("span"); s1.textContent = n; const s2 = document.createElement("span");
      s2.textContent = (v.ok ? "✓ " : "✕ ") + (v.a || ""); s2.style.color = v.ok ? "#39e6a0" : "#ff6b74"; d.append(s1, s2); return d; };
    tip.replaceChildren();
    const t = document.createElement("b"); t.textContent = q; tip.append(t);
    if (label) { const l = document.createElement("div"); l.style.color = "#ffb547"; l.style.fontSize = "11px"; l.textContent = label; tip.append(l); }
    tip.append(row("Before", b), row("Ordinary", a), row("LearnLoop", r));
    tip.hidden = false;
    const w = tip.offsetWidth, h = tip.offsetHeight;
    tip.style.left = Math.min(innerWidth - w - 10, x + 16) + "px"; tip.style.top = Math.min(innerHeight - h - 10, y + 16) + "px";
    hovered = { c, i };
  }
  window.addEventListener("pointermove", (e) => onMove(e.clientX, e.clientY), { passive: true });
  window.addEventListener("pointerdown", (e) => { if (e.pointerType !== "mouse") onMove(e.clientX, e.clientY); }, { passive: true });
  window.addEventListener("scroll", () => { if (hovered) hideTip(); }, { passive: true });

  // ---- resize + loop ----
  function resize() { const w = innerWidth, h = innerHeight; renderer.setSize(w, h, false); camera.aspect = w / h; camera.fov = w / h < 0.8 ? 62 : 45; camera.updateProjectionMatrix(); applyState(state); }
  window.addEventListener("resize", resize); resize();
  const clock = new THREE.Clock(); let t = 0;
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  function frame() {
    const dt = Math.min(0.05, clock.getDelta()); t += dt;
    const k = 1 - Math.pow(0.02, dt);   // smooth approach
    dim += (tdim - dim) * k;
    world.rotation.x += ((my * 0.18) - world.rotation.x) * 0.04;
    for (const c of clusters) {
      if (!c.tgt) continue;
      c.center.lerp(c.tcenter, k); c.scale += (c.tscale - c.scale) * k;
      if (!reduce) c.rot += dt * (state === "split" || state === "map" ? 0.12 : 0.16) + mx * dt * 0.25;
      const cs = Math.cos(c.rot), sn = Math.sin(c.rot);
      const P = c.points.geometry.attributes, pos = P.position.array, col = P.color.array, size = P.size.array, alpha = P.alpha.array;
      for (let i = 0; i < c.tgt.length; i++) {
        const tg = c.tgt[i], cp = c.cur.pos[i], cc = c.cur.col[i];
        const kk = i >= N_OLD ? k * 0.6 : k;
        cp.lerp(tg.p, kk); cc.lerp(tg.col, k);
        c.cur.size[i] += (tg.size - c.cur.size[i]) * k; c.cur.alpha[i] += (tg.alpha - c.cur.alpha[i]) * k;
        let x = cp.x, y = cp.y, z = cp.z;
        if (wobble) { const w = 0.05 * wobble; x += Math.sin(t * 2.1 + i) * w; y += Math.cos(t * 1.7 + i * 1.3) * w; }
        const rx = x * cs - z * sn, rz = x * sn + z * cs;
        pos[i * 3] = c.center.x + rx * c.scale; pos[i * 3 + 1] = c.center.y + y * c.scale; pos[i * 3 + 2] = c.center.z + rz * c.scale;
        let flick = 1; if (tg.col === C.red) flick = 0.75 + 0.25 * Math.sin(t * 5 + i);
        const hl = hovered && hovered.c === c && hovered.i === i ? 1.8 : 1;
        col[i * 3] = cc.r * flick; col[i * 3 + 1] = cc.g * flick; col[i * 3 + 2] = cc.b * flick;
        size[i] = c.cur.size[i] * hl * (0.95 + 0.05 * Math.sin(t * 3 + i)); alpha[i] = c.cur.alpha[i] * dim;
      }
      P.position.needsUpdate = P.color.needsUpdate = P.size.needsUpdate = P.alpha.needsUpdate = true;
      const L = c.lines.geometry.attributes, lp = L.position.array, lc = L.color.array;
      c.edges.forEach(([a, b], e) => {
        for (const [j, n] of [[0, a], [1, b]]) {
          lp[e * 6 + j * 3] = pos[n * 3]; lp[e * 6 + j * 3 + 1] = pos[n * 3 + 1]; lp[e * 6 + j * 3 + 2] = pos[n * 3 + 2];
          const f = Math.min(alpha[a], alpha[b]); lc[e * 6 + j * 3] = col[n * 3] * f; lc[e * 6 + j * 3 + 1] = col[n * 3 + 1] * f; lc[e * 6 + j * 3 + 2] = col[n * 3 + 2] * f;
        }
      });
      L.position.needsUpdate = L.color.needsUpdate = true;
    }
    renderer.render(scene, camera);
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}
