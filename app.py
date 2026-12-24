import math
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, render_template_string, request

app = Flask(__name__)

with open(Path(__file__).parent / "knnregression.pkl", "rb") as f:
    model = pickle.load(f)

# name, label, min, max, step, default (ranges come from the training data)
FIELDS = [
    ("Square_Footage", "Square footage", 503, 4999, 1, 2800),
    ("Num_Bedrooms", "Bedrooms", 1, 5, 1, 3),
    ("Num_Bathrooms", "Bathrooms", 1, 3, 1, 2),
    ("Year_Built", "Year built", 1950, 2022, 1, 1987),
    ("Lot_Size", "Lot size", 0.5, 5, 0.01, 2.8),
    ("Garage_Size", "Garage size (cars)", 0, 2, 1, 1),
    ("Neighborhood_Quality", "Neighborhood quality (1-10)", 1, 10, 1, 6),
]

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>House price estimator</title>
<link href="https://fonts.googleapis.com/css2?family=Sora:wght@400;600;700&display=swap" rel="stylesheet">
<style>
  :root { --text:#eef1ff; --muted:#a9b0d6; --amber:#ffc56b; --teal:#5ee6d0; --violet:#9d8cff; }
  * { box-sizing: border-box; }
  body { margin:0; min-height:100vh; font-family:Sora,system-ui,sans-serif; color:var(--text);
         background:linear-gradient(180deg,#0d1030,#27205a 60%,#5a3566) fixed; }
  .glow { position:fixed; width:45vmax; height:45vmax; border-radius:50%; filter:blur(90px);
          opacity:.3; z-index:-2; animation:drift 16s ease-in-out infinite alternate; }
  .g1 { background:var(--violet); top:-15vmax; left:-10vmax; }
  .g2 { background:var(--teal); right:-20vmax; top:30vh; animation-delay:-8s; }
  .city { position:fixed; bottom:0; left:0; width:100%; height:38vh; z-index:-1; }
  .win { fill:var(--amber); animation:twinkle 4s ease-in-out infinite; }
  main { max-width:62rem; margin:auto; padding:3rem 1.2rem 12rem; }
  h1 { font-size:clamp(2rem,5vw,3.2rem); margin:0 0 .4rem; }
  header p { color:var(--muted); margin:0 0 2rem; }
  .layout { display:grid; grid-template-columns:1.3fr 1fr; gap:1.5rem; align-items:start; }
  .panel { background:rgba(18,20,52,.65); backdrop-filter:blur(14px); border:1px solid #ffffff22;
           border-radius:20px; padding:1.5rem; }
  .field { margin-bottom:1.1rem; }
  .row { display:flex; justify-content:space-between; align-items:center; gap:1rem; }
  input[type=number] { width:7.5rem; padding:.5rem .7rem; font:inherit; color:var(--text);
    background:linear-gradient(135deg,#9d8cff30,#5ee6d020); border:1px solid #9d8cff66;
    border-radius:10px; transition:box-shadow .3s,border-color .3s; }
  input[type=number]:focus { outline:none; border-color:var(--teal); box-shadow:0 0 22px #5ee6d088; }
  input[type=range] { width:100%; accent-color:var(--teal); margin-top:.5rem; }
  button { width:100%; padding:.9rem; font:600 1rem Sora,system-ui,sans-serif; color:#1b1335; border:0;
    border-radius:12px; cursor:pointer; background:linear-gradient(90deg,var(--amber),#ff8fa3,var(--amber));
    background-size:200%; transition:background-position .6s,transform .15s,box-shadow .3s; }
  button:hover { background-position:100%; box-shadow:0 0 28px #ffc56b77; }
  button:active { transform:scale(.97); }
  button:focus-visible { outline:3px solid var(--teal); outline-offset:3px; }
  .result { position:sticky; top:1rem; }
  output { display:block; font-size:clamp(2.2rem,5vw,3rem); font-weight:700; color:var(--amber);
           text-shadow:0 0 30px #ffc56b66; }
  output.pop { animation:pop .6s ease; }
  .muted { color:var(--muted); font-size:.9rem; }
  .error { color:#ff9c9c; }
  #chart { width:100%; height:150px; overflow:visible; }
  #line { fill:none; stroke:var(--teal); stroke-width:3; stroke-dasharray:1; }
  #line.draw { animation:draw 1.2s ease forwards; }
  ul { padding:0; list-style:none; }
  li { display:flex; justify-content:space-between; padding:.4rem 0; border-top:1px solid #ffffff1f; }
  @keyframes drift { to { transform:translate(12vw,10vh) scale(1.2); } }
  @keyframes twinkle { 50% { opacity:.25; } }
  @keyframes pop { 40% { transform:scale(1.07); } }
  @keyframes draw { from { stroke-dashoffset:1; } to { stroke-dashoffset:0; } }
  @media (max-width:760px) { .layout { grid-template-columns:1fr; } .result { position:static; } }
  @media (prefers-reduced-motion:reduce) { * { animation:none !important; transition:none !important; } }
  #sky, #fx { position:fixed; inset:0; width:100%; height:100%; pointer-events:none; }
  #sky { z-index:-1; } #fx { z-index:20; }
  #ring { position:fixed; left:0; top:0; width:34px; height:34px; margin:-17px; border-radius:50%;
          border:2px solid var(--teal); pointer-events:none; z-index:21; opacity:0;
          transition:width .2s,height .2s,margin .2s,background .2s; }
  #ring.big { width:56px; height:56px; margin:-28px; background:#5ee6d022; }
  .fun { cursor:pointer; transition:color .25s,text-shadow .25s,translate .25s; }
  .fun:hover { color:var(--teal); text-shadow:0 0 16px #5ee6d0aa; translate:0 -3px; }
  h1 span { display:inline-block; white-space:pre; transition:translate .2s,color .2s,rotate .2s; }
  h1 span:hover { translate:0 -10px; rotate:-8deg; color:var(--amber); }
  .jump { animation:jump .7s ease; }
  @keyframes jump { 30% { scale:1.15; rotate:-4deg; } 60% { scale:.95; rotate:3deg; } }
</style>
</head>
<body>
<div class="glow g1"></div><div class="glow g2"></div>
<canvas id="sky" aria-hidden="true"></canvas>
<canvas id="fx" aria-hidden="true"></canvas>
<div id="ring" aria-hidden="true"></div>
<svg class="city" viewBox="0 0 1200 300" preserveAspectRatio="xMidYMax slice" aria-hidden="true">
  <defs><g id="house"><path fill="#15122f" d="M0 300V190L70 130L140 190V300Z M150 300V150L215 95L280 150V300Z M290 300V210L345 170L400 210V300Z"/>
    <path class="win" d="M35 210h22v26H35z M190 175h20v24h-20z M330 232h22v24h-22z"/>
    <path class="win" style="animation-delay:-2s" d="M88 210h22v26H88z M228 220h20v24h-20z"/></g></defs>
  <use href="#house"/><use href="#house" x="400"/><use href="#house" x="800"/>
</svg>
<main>
  <header>
    <h1>House price estimator</h1>
    <p>Describe the home and get an estimate from the trained KNN model.</p>
  </header>
  <div class="layout">
    <form class="panel" method="post" id="form">
      {% for name, label, lo, hi, step, default in fields %}
      <div class="field">
        <div class="row">
          <label for="{{ name }}">{{ label }}</label>
          <input type="number" id="{{ name }}" name="{{ name }}" min="{{ lo }}" max="{{ hi }}"
                 step="{{ step }}" value="{{ values.get(name, default) }}" required>
        </div>
        <input type="range" data-for="{{ name }}" min="{{ lo }}" max="{{ hi }}" step="{{ step }}"
               value="{{ values.get(name, default) }}" aria-label="{{ label }} slider">
      </div>
      {% endfor %}
      <button id="btn">Estimate price</button>
    </form>
    <section class="panel result" aria-live="polite">
      <div class="muted">Estimated price</div>
      <output id="price">{{ "{:,.0f}".format(price) if price is not none else "—" }}</output>
      <div class="muted" id="sqft"></div>
      <p class="error" id="error">{{ error or "" }}</p>
      <p class="muted">Price as square footage changes, other details fixed</p>
      <svg id="chart" viewBox="0 0 300 150" preserveAspectRatio="none">
        <path id="line" pathLength="1"/><circle id="dot" r="5" fill="#ffc56b" opacity="0"/>
      </svg>
      <p class="muted">Recent estimates</p>
      <ul id="history"></ul>
    </section>
  </div>
</main>
<script>
const $ = id => document.getElementById(id);
const form = $("form"), out = $("price");
const fmt = n => Math.round(n).toLocaleString("en-US");
let shown = 0;

document.querySelectorAll("input[type=range]").forEach(r => {
  const box = $(r.dataset.for);
  r.oninput = () => box.value = r.value;
  box.oninput = () => r.value = box.value;
});

function countUp(target) {
  const from = shown, start = performance.now();
  shown = target;
  (function tick(now) {
    const t = Math.max(0, Math.min((now - start) / 900, 1));
    out.textContent = fmt(from + (target - from) * (1 - Math.pow(1 - t, 3)));
    if (t < 1) requestAnimationFrame(tick);
  })(start);
  out.classList.remove("pop"); void out.offsetWidth; out.classList.add("pop");
}

function drawChart(curve, x, price) {
  const ys = curve.map(p => p[1]).concat(price);
  const lo = Math.min(...ys), span = Math.max(...ys) - lo || 1;
  const px = v => (v - 503) / (4999 - 503) * 300;
  const py = v => 140 - (v - lo) / span * 130;
  const line = $("line");
  line.setAttribute("d", "M" + curve.map(p => px(p[0]) + " " + py(p[1])).join(" L"));
  line.classList.remove("draw"); void line.getBoundingClientRect(); line.classList.add("draw");
  $("dot").setAttribute("cx", px(x));
  $("dot").setAttribute("cy", py(price));
  $("dot").setAttribute("opacity", 1);
}

form.onsubmit = async e => {
  e.preventDefault();
  const data = Object.fromEntries(new FormData(form));
  const btn = $("btn");
  btn.disabled = true; btn.textContent = "Estimating…"; $("error").textContent = "";
  try {
    const res = await fetch("/predict", { method: "POST",
      headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) });
    const json = await res.json();
    if (!res.ok) throw new Error(json.error);
    const price = json.predicted_price, size = Number(data.Square_Footage);
    countUp(price);
    if (!still) { const b = out.getBoundingClientRect(); burst(b.left + 80, b.top + 20, 90, 7); }
    $("sqft").textContent = fmt(price / size) + " per square foot";
    const li = document.createElement("li");
    li.innerHTML = "<span></span><strong></strong>";
    li.firstChild.textContent = fmt(size) + " sq ft, " + data.Num_Bedrooms + " bed";
    li.lastChild.textContent = fmt(price);
    $("history").prepend(li);
    if ($("history").children.length > 4) $("history").lastChild.remove();
    const c = await fetch("/curve", { method: "POST",
      headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) });
    if (c.ok) drawChart((await c.json()).curve, size, price);
  } catch (err) {
    $("error").textContent = err.message || "Could not reach the server. Try again.";
  } finally {
    btn.disabled = false; btn.textContent = "Estimate price";
  }
};

const still = matchMedia("(prefers-reduced-motion:reduce)").matches;
const sky = $("sky"), fx = $("fx"), sc = sky.getContext("2d"), fc = fx.getContext("2d");
function size() { for (const c of [sky, fx]) { c.width = innerWidth; c.height = innerHeight; } }
size(); addEventListener("resize", () => { size(); if (still) scene(0); });
const rnd = (a, b) => a + Math.random() * (b - a);
const stars = Array.from({length:110}, () => [Math.random(), Math.random() * .7, rnd(.5, 1.8), rnd(0, 6)]);
const balloons = Array.from({length:5}, (_, i) => [i / 5, rnd(0, 1), rnd(9, 18), ["#ffc56b","#5ee6d0","#ff8fa3","#9d8cff"][i % 4]]);
let sparks = [], mx = -100, my = -100, rx = -100, ry = -100;

function dot(c, x, y, r, color, alpha) {
  c.globalAlpha = alpha; c.fillStyle = color;
  c.beginPath(); c.arc(x, y, r, 0, 7); c.fill(); c.globalAlpha = 1;
}
function scene(t) {
  const w = sky.width, h = sky.height;
  sc.clearRect(0, 0, w, h);
  for (const [x, y, r, o] of stars) dot(sc, x * w, y * h, r, "#fff", .5 + .4 * Math.sin(t / 700 + o));
  dot(sc, w * .85, h * .15, 34, "#ffe9b8", .9);
  for (const [x, y, r, color] of balloons) {
    const bx = (x * w + t * r / 1000) % (w + 80) - 40, by = h * (.12 + y * .45) + Math.sin(t / 900 + r) * 14;
    dot(sc, bx, by, r, color, .75);
    sc.fillStyle = "#c9a27a"; sc.fillRect(bx - 4, by + r + 8, 8, 6);
  }
  const k = (t % 5000) / 700;  // shooting star every 5 seconds
  if (k < 1) for (let i = 0; i < 14; i++) dot(sc, w * (.15 + k * .5) - i * 7, h * (.08 + k * .2) - i * 2.8, 2, "#fff", 1 - i / 14);
}
function burst(x, y, n, speed) {
  for (let i = 0; i < n; i++) sparks.push({x, y, vx:rnd(-speed, speed), vy:rnd(-speed, speed), life:1,
    color:`hsl(${rnd(0, 360)},95%,70%)`, r:rnd(2, 5)});
}
function emoji(x, y) {
  const list = ["🏡","🎉","✨","🔑","🎈","💰","🌟"];
  sparks.push({x, y, vx:rnd(-1, 1), vy:-5, life:1.4, text:list[Math.floor(rnd(0, list.length))]});
}
function loop(t) {
  scene(t);
  fc.clearRect(0, 0, fx.width, fx.height);
  sparks = sparks.filter(p => p.life > 0);
  for (const p of sparks) {
    p.x += p.vx; p.y += p.vy; p.vy += .12; p.life -= .018;
    if (p.text) { fc.globalAlpha = Math.min(p.life, 1); fc.font = "30px serif"; fc.fillText(p.text, p.x, p.y); fc.globalAlpha = 1; }
    else dot(fc, p.x, p.y, p.r, p.color, Math.min(p.life, 1));
  }
  rx += (mx - rx) * .18; ry += (my - ry) * .18;
  $("ring").style.transform = `translate(${rx}px,${ry}px)`;
  requestAnimationFrame(loop);
}

const title = document.querySelector("h1");
title.setAttribute("aria-label", title.textContent);
title.innerHTML = title.textContent.split(" ").map(word => '<b aria-hidden="true" style="white-space:nowrap">' +
  [...word].map(ch => `<span>${ch}</span>`).join("") + "</b>").join(" ");
document.querySelectorAll("header p, label, .muted, output").forEach(el => el.classList.add("fun"));

if (still) scene(0);
else {
  addEventListener("pointermove", e => {
    if (e.pointerType !== "mouse") return;
    mx = e.clientX; my = e.clientY; $("ring").style.opacity = 1;
    $("ring").classList.toggle("big", !!e.target.closest(".fun, h1, li, button, input"));
    if (Math.random() < .4) sparks.push({x:mx, y:my, vx:rnd(-.6, .6), vy:rnd(-1, 0), life:.6, r:rnd(1, 3), color:"#ffc56b"});
  });
  addEventListener("click", e => {
    const el = e.target.closest(".fun, h1, li, button");
    if (!el || !e.clientX) return;
    burst(e.clientX, e.clientY, 45, 5); emoji(e.clientX, e.clientY);
    el.classList.remove("jump"); void el.offsetWidth; el.classList.add("jump");
  });
  requestAnimationFrame(loop);
}
</script>
</body>
</html>"""


def validate(data):
    row = {}
    for name, label, lo, hi, *_ in FIELDS:
        try:
            value = float(data[name])
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"Enter a number for {label}.")
        if not math.isfinite(value) or not lo <= value <= hi:
            raise ValueError(f"{label} must be between {lo} and {hi}.")
        row[name] = value
    return row


def predict_rows(rows):
    X = pd.DataFrame(rows)[list(model.feature_names_in_)]
    return [float(p) for p in model.predict(X)]


def predict(data):
    return predict_rows([validate(data)])[0]


@app.route("/", methods=["GET", "POST"])
def home():
    price = error = None
    if request.method == "POST":  # fallback when JavaScript is off
        try:
            price = predict(request.form)
        except ValueError as e:
            error = str(e)
    return render_template_string(PAGE, fields=FIELDS, values=request.form,
                                  price=price, error=error)


@app.post("/predict")
def api():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Send a JSON object."), 400
    try:
        return jsonify(predicted_price=predict(data))
    except ValueError as e:
        return jsonify(error=str(e)), 400


@app.post("/curve")
def curve():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Send a JSON object."), 400
    try:
        row = validate(data)
    except ValueError as e:
        return jsonify(error=str(e)), 400
    sizes = [503 + i * (4999 - 503) / 39 for i in range(40)]
    prices = predict_rows([{**row, "Square_Footage": s} for s in sizes])
    return jsonify(curve=list(zip(sizes, prices)))


@app.get("/health")
def health():
    return "ok"


if __name__ == "__main__":
    app.run(debug=False)
