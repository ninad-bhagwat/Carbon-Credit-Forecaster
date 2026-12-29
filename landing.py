"""
Landing page: an interactive particle scene that introduces the project and opens the dashboard.

One swarm of particles takes three shapes, one per chapter:
  1. a CO2 molecule           (drag to spin)
  2. the real KRBN price line (move the pointer along it to read any day)
  3. the BiLSTM               (signals run forward and backward through the network)

app.py passes in the colours and prices and gets one event back, "enter".
"""

import streamlit as st

HTML = """
<div class="land">
  <canvas aria-hidden="true"></canvas>
  <div class="brand">🌿 Carbon Forecaster</div>
  <main>
    <div class="copy" aria-live="polite"><h1></h1><p class="body"></p></div>
    <button class="enter" type="button">Open the dashboard <span aria-hidden="true">→</span></button>
    <p class="hint"></p>
  </main>
  <nav aria-label="Chapters"></nav>
</div>
"""

CSS = """
.land { position:fixed; inset:0; overflow:hidden; background:var(--bg); color:var(--text);
    font-family:Inter, system-ui, 'Segoe UI', sans-serif; transition:background .4s, opacity .45s; }
.land.leaving main, .land.leaving nav, .land.leaving .brand { opacity:0; transform:translateY(-14px); }
canvas { position:absolute; inset:0; width:100%; height:100%; touch-action:pan-y; cursor:grab; }
canvas.scrub { cursor:crosshair; } canvas:active { cursor:grabbing; }
.brand, main, nav { position:absolute; left:clamp(20px, 5vw, 84px); transition:opacity .35s, transform .35s; }
.brand { top:22px; font-weight:700; font-size:1.02rem; pointer-events:none; }
main { top:50%; translate:0 -54%; width:min(37vw, 540px); pointer-events:none; }
main button { pointer-events:auto; }
.copy { min-height:15.5rem; display:flex; flex-direction:column; justify-content:flex-end; }
.copy.swap { animation:swap .6s cubic-bezier(.2,.7,.2,1); }
h1 { font-size:clamp(2.3rem, 4.6vw, 4.4rem); line-height:1.02; letter-spacing:-.035em; font-weight:800;
    margin:0 0 1.1rem; text-wrap:balance; }
.body { font-size:clamp(1rem, 1.2vw, 1.15rem); line-height:1.6; margin:0; color:var(--muted); max-width:46ch; }
.enter { margin-top:1.8rem; padding:.95rem 1.5rem; border:0; border-radius:12px; cursor:pointer;
    font:700 1.05rem Inter, system-ui, sans-serif; color:var(--on_accent); background:var(--accent);
    transition:transform .18s, box-shadow .18s; }
.enter span { display:inline-block; margin-left:.35rem; transition:transform .18s; }
.enter:hover { transform:translateY(-2px); box-shadow:0 10px 30px color-mix(in srgb, var(--accent) 38%, transparent); }
.enter:hover span { transform:translateX(5px); }
button:focus-visible { outline:3px solid var(--history); outline-offset:3px; }
.hint { font-size:.875rem; color:var(--faint); margin:1rem 0 0; min-height:1.4em; }
nav { right:clamp(20px, 5vw, 84px); bottom:26px; display:grid; grid-template-columns:repeat(3, 1fr); gap:clamp(10px, 2vw, 28px); }
nav button { font:600 .95rem Inter, system-ui, sans-serif; text-align:left; color:var(--faint); background:none; border:0;
    padding:.8rem 0 .4rem; cursor:pointer; position:relative; transition:color .2s; }
nav button::before, nav button i { content:""; position:absolute; left:0; top:0; height:3px; border-radius:3px; }
nav button::before { width:100%; background:var(--border); }
nav button i { width:100%; background:var(--accent); transform:scaleX(0); transform-origin:left; }
nav button:hover, nav button[aria-current="true"] { color:var(--text); }
@keyframes swap { from { opacity:0; transform:translateY(18px); } }
@media (max-width: 760px) {
    main { top:auto; bottom:104px; translate:none; right:20px; width:auto; }
    .copy { min-height:0; } h1 { margin-bottom:.7rem; font-size:2.2rem; }
    .enter { margin-top:1.1rem; width:100%; } .hint { margin-top:.6rem; }
    nav button { font-size:.875rem; }
    .brand { width:7.5rem; top:14px; line-height:1.15; }
}
@media (max-height: 640px) { h1 { font-size:2rem; } .copy { min-height:0; } .hint { display:none; } }
@media (prefers-reduced-motion: reduce) { * { animation:none !important; transition:none !important; } }
"""

JS = r"""
const CHAPTERS = [
    { tab: 'The gas', title: 'Carbon has a price.', hint: 'Drag the molecule to spin it. Click to scatter it.',
      body: 'Many companies that emit CO₂ must buy an allowance for every tonne. Those allowances are traded daily, much like oil or gas.' },
    { tab: 'The market', title: 'That price never sits still.', hint: 'Move along the line to read any day.',
      body: 'This is the real price of KRBN, a fund that tracks carbon allowances around the world.' },
    { tab: 'The model', title: 'Can a network see what comes next?', hint: 'Watch the signals run both ways.',
      body: 'A bidirectional LSTM reads the last 60 days forward and backward, then predicts the next 30. The dashboard shows whether that beats a simple guess.' },
];
const HOLD = 5500;                                   // ms per chapter until the visitor takes over
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
const rnd = (a, b) => a + Math.random() * (b - a);
const money = (v) => '$' + v.toFixed(2);
const day = (s, o) => new Date(s + 'T00:00:00').toLocaleDateString('en-GB', o);

function start(root) {
    const cv = root.querySelector('canvas'), g = cv.getContext('2d');
    const copy = root.querySelector('.copy'), nav = root.querySelector('nav');
    const S = { ch: 0, since: performance.now(), auto: !calm, leaving: 0, spin: .4, tilt: .35, vs: 0,
                mx: -9999, my: -9999, down: false, W: 0, H: 0, colors: {}, prices: null, enter: () => {} };
    let P = [], box = {}, line = null, last = performance.now(), stepNow = 1;

    // ---------- particles ----------
    // Each one carries its place in all three shapes, so changing chapter only changes the target.
    const ATOMS = [[-1.32, .62, 'history'], [0, .8, 'model'], [1.32, .62, 'history']];
    const ROWS = [{ y: 0, n: 7, c: 'history', label: 'Last 60 days' }, { y: 1, n: 6, c: 'model', label: 'Reads forward', dir: 1 },
                  { y: 2, n: 6, c: 'energy', label: 'Reads backward', dir: -1 }, { y: 3, n: 5, c: 'accent', label: 'Next 30 days' }];
    const node = (r, i) => [ROWS[r].n > 1 ? i / (ROWS[r].n - 1) : .5, 1 - r / 3];

    function seed() {
        const n = S.W < 760 ? 900 : 1900;
        P = Array.from({ length: n }, (_, k) => {
            const p = { x: rnd(0, S.W), y: rnd(0, S.H), vx: 0, vy: 0, s: rnd(.8, 2), k: rnd(.035, .085), drift: k % 9 === 0 };
            const a = ATOMS[[0, 1, 1, 2][k % 4]], z = rnd(-1, 1), t = rnd(0, 6.283), q = Math.sqrt(1 - z * z);
            p.mol = [a[0] + a[1] * q * Math.cos(t), a[1] * q * Math.sin(t), a[1] * z, a[2]];
            p.u = Math.random(); p.dust = k % 5 < 2; p.d = Math.random() ** 1.6; p.j = rnd(-1, 1);
            const m = k % 10;
            if (m < 4) {                             // a node
                const r = k % 4, i = Math.floor(rnd(0, ROWS[r].n)), rr = 11 * Math.sqrt(Math.random()), w = rnd(0, 6.283);
                p.net = { a: node(r, i), b: node(r, i), dx: rr * Math.cos(w), dy: rr * Math.sin(w), c: ROWS[r].c, v: 0 };
            } else if (m < 8) {                      // a signal along one of the two LSTM rows
                const r = 1 + m % 2, d = ROWS[r].dir;
                p.net = { a: node(r, d > 0 ? 0 : 5), b: node(r, d > 0 ? 5 : 0), dx: 0, dy: rnd(-1.5, 1.5), c: ROWS[r].c, v: rnd(.05, .11) };
            } else {                                 // a link between rows
                const r = Math.floor(rnd(0, 3)), i = Math.floor(rnd(0, ROWS[r].n));
                const j = Math.min(ROWS[r + 1].n - 1, Math.max(0, Math.round(i * (ROWS[r + 1].n - 1) / (ROWS[r].n - 1) + rnd(-1, 1))));
                p.net = { a: node(r, i), b: node(r + 1, j), dx: 0, dy: 0, c: 'neutral', v: rnd(.12, .3) };
            }
            return p;
        });
    }

    function layout() {
        const r = root.getBoundingClientRect(), dpr = Math.min(devicePixelRatio || 1, 2), first = !S.W;
        const small = r.width < 760, wasSmall = S.W < 760;
        S.W = r.width; S.H = r.height;
        cv.width = r.width * dpr; cv.height = r.height * dpr; g.setTransform(dpr, 0, 0, dpr, 0, 0);
        box = small ? { x: 26, y: 100, w: r.width - 52, h: Math.max(110, r.height * .3) }
                    : { x: r.width * .47, y: r.height * .2, w: r.width * .47, h: r.height * .52 };
        if (first || small !== wasSmall) seed();
        plot();
    }

    function plot() {
        if (!S.prices) { line = null; return; }
        const v = S.prices.close, lo = Math.min(...v), hi = Math.max(...v);
        line = { lo, hi, iLo: v.indexOf(lo), iHi: v.indexOf(hi), n: v.length,
                 x: (i) => box.x + box.w * i / (v.length - 1), y: (p) => box.y + box.h * .88 * (1 - (p - lo) / (hi - lo)) };
    }

    // ---------- where a particle wants to be; writes into T ----------
    const T = { x: 0, y: 0, c: '', a: 1 };
    function target(p, t) {
        if (p.drift) {                               // loose gas that keeps rising in every chapter
            p.y -= calm ? 0 : (.15 + p.s * .16) * stepNow; if (p.y < -5) { p.y = S.H + 5; p.x = rnd(0, S.W); }
            T.x = p.x + (calm ? 0 : Math.sin(t / 1900 + p.u * 60) * .5); T.y = p.y; T.c = 'neutral'; T.a = .4; return;
        }
        if (S.ch === 1 && line) {
            const f = p.u * (line.n - 1), i = Math.floor(f), c = S.prices.close, v = c[i] + ((c[i + 1] ?? c[i]) - c[i]) * (f - i);
            T.x = line.x(f); const y = line.y(v), base = box.y + box.h;
            T.y = p.dust ? y + (base - y) * p.d : y + p.j * 1.6;
            T.c = p.dust ? 'model' : 'history'; T.a = p.dust ? .5 * (1 - p.d * .75) : 1; return;
        }
        if (S.ch === 2) {
            const e = p.net, q = calm ? p.u : (p.u + t / 1000 * e.v) % 1, h = box.h * .9;
            T.x = box.x + 14 + (box.w - 28) * (e.a[0] + (e.b[0] - e.a[0]) * q) + e.dx;
            T.y = box.y + 14 + h * (e.a[1] + (e.b[1] - e.a[1]) * q) + e.dy;
            T.c = e.c; T.a = e.c === 'neutral' ? .75 : 1; return;
        }
        T.c = p.mol[3]; project(...p.mol);
    }
    function project(x0, y0, z0) {                   // molecule space -> screen, into T
        const cs = Math.cos(S.spin), sn = Math.sin(S.spin), ct = Math.cos(S.tilt), st = Math.sin(S.tilt);
        const x = x0 * cs - z0 * sn, z1 = x0 * sn + z0 * cs, y = y0 * ct - z1 * st, z = y0 * st + z1 * ct;
        const R = Math.min(box.w / 4.3, box.h / 1.9), persp = 5 / (5 - z);
        T.x = box.x + box.w / 2 + x * R * persp; T.y = box.y + box.h / 2 + y * R * persp; T.a = .28 + .72 * (z + 2) / 4;
    }

    // ---------- labels drawn over the particles ----------
    function text(s, x, y, color, align = 'left', weight = 500) {
        g.font = `${weight} 13px Inter, system-ui, sans-serif`; g.textAlign = align; g.fillStyle = color; g.fillText(s, x, y);
    }
    function overlay(age) {
        const c = S.colors; g.globalAlpha = Math.max(0, Math.min(1, (age - 700) / 500)) * (S.leaving ? 0 : 1);
        if (S.ch === 0) {
            const fade = g.globalAlpha;
            for (const [x, , role] of ATOMS) {
                project(x, 0, 0); g.globalAlpha = fade * T.a; g.font = '800 26px Inter, system-ui, sans-serif';
                g.textAlign = 'center'; g.fillStyle = c.text; g.fillText(role === 'model' ? 'C' : 'O', T.x, T.y + 9);
            }
        } else if (S.ch === 1) {
            if (!line) { text(S.failed ? 'Prices could not be downloaded' : 'Loading prices…', box.x + box.w / 2, box.y + box.h / 2, c.muted, 'center'); return; }
            const v = S.prices.close, d = S.prices.dates, my = { month: 'short', year: 'numeric' };
            g.strokeStyle = c.history; g.lineWidth = 1.4; g.beginPath();
            v.forEach((p, i) => i ? g.lineTo(line.x(i), line.y(p)) : g.moveTo(line.x(i), line.y(p))); g.stroke();
            text(day(d[0], my), box.x, box.y + box.h + 22, c.muted); text(day(d.at(-1), my), box.x + box.w, box.y + box.h + 22, c.muted, 'right');
            const near = S.mx > box.x - 20 && S.mx < box.x + box.w + 20 && S.my > box.y - 60 && S.my < box.y + box.h + 40;
            if (!near) {
                for (const [i, name, dy] of [[line.iHi, 'High', -12], [line.iLo, 'Low', 20]]) {
                    const x = line.x(i), al = x > box.x + box.w - 90 ? 'right' : x < box.x + 90 ? 'left' : 'center';
                    text(`${name} ${money(v[i])}`, x, line.y(v[i]) + dy, c.text, al, 650);
                }
                return;
            }
            const i = Math.max(0, Math.min(line.n - 1, Math.round((S.mx - box.x) / box.w * (line.n - 1)))), x = line.x(i), y = line.y(v[i]);
            g.strokeStyle = c.faint; g.lineWidth = 1; g.beginPath(); g.moveTo(x, box.y - 6); g.lineTo(x, box.y + box.h); g.stroke();
            g.fillStyle = c.bg; g.beginPath(); g.arc(x, y, 8, 0, 7); g.fill(); g.fillStyle = c.accent; g.beginPath(); g.arc(x, y, 5.5, 0, 7); g.fill();
            const w = 132, tx = Math.min(Math.max(x - w / 2, 8), S.W - w - 8), ty = Math.max(y - 78, 62);
            g.fillStyle = c.surface; g.strokeStyle = c.border; g.beginPath(); g.roundRect(tx, ty, w, 54, 10); g.fill(); g.stroke();
            text(day(d[i], { day: 'numeric', month: 'short', year: 'numeric' }), tx + 12, ty + 20, c.muted);
            g.font = '700 18px Inter, system-ui, sans-serif'; g.fillStyle = c.text; g.fillText(money(v[i]), tx + 12, ty + 42);
        } else if (S.ch === 2) {
            ROWS.forEach((r) => text(r.label, box.x, box.y + 14 + box.h * .9 * (1 - r.y / 3) - 20, c.text, 'left', 600));
        }
    }

    // ---------- main loop ----------
    function frame(now) {
        // Physics runs in 1/60 s steps, so slow and fast screens show the same motion
        const steps = Math.max(1, Math.min(30, Math.round((now - last) / 16.7))); last = now;
        if (!root.isConnected) { ro.disconnect(); return; }      // dashboard opened: stop
        const age = now - S.since; stepNow = steps;
        if (S.auto && !S.leaving) {
            nav.children[S.ch].firstElementChild.style.transform = `scaleX(${Math.min(1, age / HOLD)})`;
            if (age > HOLD) go((S.ch + 1) % 3);
        }
        if (!calm && !S.down) S.spin += (.004 + S.vs) * steps; S.vs *= .95 ** steps;
        g.globalAlpha = 1; g.clearRect(0, 0, S.W, S.H);
        const push = S.ch !== 1 && !S.down && !calm;
        for (const p of P) {
            if (S.leaving) { for (let i = 0; i < steps; i++) { p.vx *= 1.045; p.vy *= 1.045; p.x += p.vx; p.y += p.vy; } T.c = p.c || 'accent'; T.a = Math.max(0, 1 - (now - S.leaving) / 600); }
            else {
                target(p, now); p.c = T.c;
                if (calm) { p.x = T.x; p.y = T.y; }
                else for (let i = 0; i < steps; i++) {
                    p.vx = (p.vx + (T.x - p.x) * p.k) * .8; p.vy = (p.vy + (T.y - p.y) * p.k) * .8;
                    if (push) {
                        const dx = p.x - S.mx, dy = p.y - S.my, q = dx * dx + dy * dy;
                        if (q < 6400 && q > 1) { const f = (1 - Math.sqrt(q) / 80) * 3.2 / Math.sqrt(q); p.vx += dx * f; p.vy += dy * f; }
                    }
                    p.x += p.vx; p.y += p.vy;
                }
            }
            g.globalAlpha = T.a; g.fillStyle = S.colors[T.c] || '#888';
            g.beginPath(); g.arc(p.x, p.y, p.s, 0, 6.283); g.fill();
        }
        overlay(age); requestAnimationFrame(frame);
    }

    // ---------- interaction ----------
    function go(i) {
        S.ch = i; S.since = performance.now(); const c = CHAPTERS[i];
        copy.querySelector('h1').textContent = c.title; copy.querySelector('.body').textContent = c.body;
        root.querySelector('.hint').textContent = c.hint; cv.classList.toggle('scrub', i === 1);
        copy.classList.remove('swap'); void copy.offsetWidth; copy.classList.add('swap');
        [...nav.children].forEach((b, k) => { b.setAttribute('aria-current', k === i); b.firstElementChild.style.transform = `scaleX(${k === i && !S.auto ? 1 : 0})`; });
    }
    const takeOver = () => { if (S.auto) { S.auto = false; nav.children[S.ch].firstElementChild.style.transform = 'scaleX(1)'; } };
    CHAPTERS.forEach((c, i) => {
        const b = document.createElement('button'); b.type = 'button'; b.append(document.createElement('i'), c.tab);
        b.onclick = () => { S.auto = false; go(i); }; nav.append(b);
    });
    const at = (e) => { const r = cv.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
    let sx = 0, sy = 0;
    cv.onpointerdown = (e) => { [S.mx, S.my] = [sx, sy] = at(e); S.down = true; cv.setPointerCapture(e.pointerId); takeOver(); };
    cv.onpointermove = (e) => {
        const [x, y] = at(e);
        if (S.down && S.ch === 0) { S.vs = (S.mx - x) * .002; S.spin += (S.mx - x) * .008; S.tilt = Math.max(-1.3, Math.min(1.3, S.tilt - (y - S.my) * .008)); }
        S.mx = x; S.my = y; if (S.ch === 1 && x > box.x) takeOver();
    };
    cv.onpointerup = (e) => {
        S.down = false; const [x, y] = at(e);
        if (S.ch !== 1 && !calm && Math.hypot(x - sx, y - sy) < 5) for (const p of P) {
            const dx = p.x - x, dy = p.y - y, q = Math.hypot(dx, dy) + 1, f = Math.max(0, 1 - q / 420) * 46; p.vx += dx / q * f; p.vy += dy / q * f;
        }
        if (e.pointerType !== 'mouse') S.mx = S.my = -9999;
    };
    cv.onpointercancel = cv.onpointerleave = () => { S.down = false; S.mx = S.my = -9999; };
    root.querySelector('.enter').onclick = () => {
        if (S.leaving) return;
        S.leaving = performance.now(); root.classList.add('leaving');
        for (const p of P) { const dx = p.x - S.W / 2, dy = p.y - S.H / 2, q = Math.hypot(dx, dy) + 1; p.vx = dx / q * rnd(3, 11); p.vy = dy / q * rnd(3, 11); }
        setTimeout(() => S.enter(), calm ? 0 : 480);
    };
    const ro = new ResizeObserver(layout); ro.observe(root); layout(); go(0); requestAnimationFrame(frame);

    return (data, enter) => {
        S.enter = enter; S.failed = data.failed; S.colors = data.colors;
        for (const [k, v] of Object.entries(data.colors)) root.style.setProperty('--' + k, v);
        if (data.prices && !S.prices) { S.prices = data.prices; plot(); }
    };
}

// Streamlit calls this again on every script run; the running scene is reused, not restarted.
export default function ({ data, parentElement, setTriggerValue }) {
    const root = parentElement.querySelector('.land');
    root.__update ??= start(root);
    root.__update(data, () => setTriggerValue('enter', true));
}
"""

PAGE_CSS = """
<style>
.block-container { padding:0 !important; max-width:none !important; }
.stApp { overflow:hidden; }
.st-key-landing_theme { position:fixed; top:.75rem; right:4.2rem; width:172px !important; z-index:999991; }
@media (max-width: 760px) { .st-key-landing_theme { width:150px !important; right:3.8rem; } }
</style>
"""

_scene = st.components.v2.component("landing_scene", html=HTML, css=CSS, js=JS)


def render_landing(colors, prices, on_enter, failed=False):
    """Draw the landing page. prices: Series of closes, or None while they are still loading."""
    st.markdown(PAGE_CSS, unsafe_allow_html=True)
    payload = None
    if prices is not None:
        payload = {"dates": [d.strftime("%Y-%m-%d") for d in prices.index], "close": [round(float(p), 2) for p in prices]}
    keep = ("bg", "surface", "border", "text", "muted", "faint", "accent", "on_accent", "history", "model", "energy", "neutral")
    _scene(key="landing_scene", data={"colors": {k: colors[k] for k in keep}, "prices": payload, "failed": failed},
           on_enter_change=on_enter)
