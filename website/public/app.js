import { coordinates, equations, renderTermKey } from "./coordinates.mjs";
import { load } from "./model.js";
const $ = (id) => document.getElementById(id);
const blue = "#235bb6",
  red = "#e07536",
  violet = "#235bb6",
  teal = "#09a393";
const colors = [violet, red, teal, "#8151a5"];
const clip = (x, min, max) => Math.max(min, Math.min(x, max));
const fmt = (v, n = 2) => Number(v).toFixed(n).replace("-", "−");
function random(seed) {
  return () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296;
}
let key = "lv",
  model,
  result,
  baseline,
  mode = "series",
  view = "simplified",
  selected = 0,
  step = 0;
let points,
  balls,
  rng,
  timer,
  drag,
  pending = false,
  busy = false,
  version = 0;
const canvas = $("canvas"),
  ctx = canvas.getContext("2d");
const labels = ["Prey", "Predators"];
const press = (node, on) => node.setAttribute("aria-pressed", on);
const status = (msg, ok = false) => {
  $("status").textContent = msg;
  $("status").classList.toggle("ready", ok);
};
function add(k, loc) {
  if (count(k) >= 112) return;
  for (let attempt = 0; attempt < 400; attempt++) {
    const x = loc?.x ?? 4.2 + Math.floor(rng() * 34) * 3.1 + (rng() - 0.5) * 0.6;
    const y = loc?.y ?? 4.2 + Math.floor(rng() * 34) * 3.1 + (rng() - 0.5) * 0.6;
    const dot = { x: Math.round(x * 4) / 4, y: Math.round(y * 4) / 4, k };
    if (points.every((p) => Math.hypot(p.x - dot.x, p.y - dot.y) > 2.48)) {
      points.push(dot);
      return;
    }
    if (loc) return;
  }
}
function count(k) {
  return points.filter((p) => p.k === k).length;
}
function reset() {
  stop();
  step = 0;
  selected = 0;
  rng = random(77);
  points = [];
  for (let i = 0; i < 84; i++) add(0);
  for (let i = 0; i < 52; i++) add(1);
  balls = [
    { x: 21, y: 84, k: 0 },
    { x: 23, y: 76.75, k: 0 },
  ];
  baseline = null;
  edit();
}
function edit() {
  version++;
  step = 0;
  stop();
  draw();
  tools();
  pending = true;
  update();
}
async function update() {
  if (!model || busy) return;
  busy = true;
  try {
    while (pending && model) {
      const v = version;
      pending = false;
      const data = await model.run(key === "lv" ? [points] : balls.map((p) => [p]));
      if (v !== version) continue;
      result = data;
      baseline ??= data;
      status("Running in your browser", true);
      inspect();
      paint();
    }
  } catch (e) {
    fail(e);
  } finally {
    busy = false;
  }
}
function fail(error) {
  console.error(error);
  status("Could not run model. Reload to retry.");
  $("legend").textContent = "Inference unavailable";
}
async function choose(k) {
  if (key === k && model) return;
  key = k;
  model = null;
  result = null;
  drag = null;
  const lv = key === "lv";
  document.body.classList.toggle("projectile", !lv);
  press($("lv"), lv);
  press($("pm"), !lv);
  $("inputTitle").textContent = lv ? "Input frame" : "Input frames";
  $("hint").textContent = lv
    ? "Tap empty space to add a dot, or a dot to remove it."
    : "Drag teal to change motion or blue to move both.";
  canvas.setAttribute(
    "aria-label",
    lv
      ? "Particle input. Use the controls below to adjust populations."
      : "Two ball positions, four frames apart. Select a frame, then use arrow keys.",
  );
  $("plane").textContent = lv ? "Phase plane" : "Flight path";
  for (const id of [
    "legend",
    "chart",
    "state",
    "formula",
    "interpretation",
    "ground",
    "bars",
    "encoding",
  ])
    $(id).replaceChildren();
  status("Loading model");
  setMode(lv ? "series" : "plane");
  reset();
  try {
    const loaded = await load(k);
    if (k !== key) return;
    model = loaded;
    update();
  } catch (e) {
    if (k === key) fail(e);
  }
}
function draw() {
  ctx.setTransform(6, 0, 0, 6, 0, 0);
  ctx.clearRect(0, 0, 112, 112);
  if (key === "lv") {
    for (const p of points) {
      ctx.beginPath();
      ctx.fillStyle = p.k ? red : blue;
      ctx.arc(p.x, p.y, 1.15, 0, Math.PI * 2);
      ctx.fill();
    }
  } else {
    ctx.strokeStyle = "#d1d2e3";
    ctx.lineWidth = 0.5;
    ctx.strokeRect(0.5, 0.5, 111, 111);
    ctx.setLineDash([1, 1]);
    ctx.beginPath();
    for (const p of balls) ctx.lineTo(p.x, p.y);
    ctx.stroke();
    ctx.setLineDash([]);
    balls.forEach((p, i) => {
      const tone = i ? violet : teal;
      ctx.fillStyle = tone;
      ctx.beginPath();
      ctx.arc(p.x, p.y, 4, 0, Math.PI * 2);
      ctx.fill();
      if (selected === i) {
        ctx.strokeStyle = tone;
        ctx.beginPath();
        ctx.arc(p.x, p.y, 5.3, 0, Math.PI * 2);
        ctx.stroke();
      }
      ctx.font = "500 4px Plex, monospace";
      ctx.textAlign = p.x < 85 ? "left" : "right";
      ctx.fillText(i ? "t" : "t − 4", p.x + (p.x < 85 ? 7 : -7), p.y + 1);
    });
  }
}
function move(i, x, y) {
  const p = balls[i],
    dx = x - p.x,
    dy = y - p.y;
  // Moving the current position translates both frames. Earlier-only edits change displacement.
  if (i === 1) {
    const X = clip(
      dx,
      7 - Math.min(...balls.map((b) => b.x)),
      105 - Math.max(...balls.map((b) => b.x)),
    );
    const Y = clip(
      dy,
      7 - Math.min(...balls.map((b) => b.y)),
      105 - Math.max(...balls.map((b) => b.y)),
    );
    for (const b of balls) {
      b.x += X;
      b.y += Y;
    }
  } else {
    p.x = clip(x, Math.max(7, balls[1].x - 3), Math.min(105, balls[1].x + 3));
    p.y = clip(y, Math.max(7, balls[1].y - 10), Math.min(105, balls[1].y + 10));
  }
  edit();
}
function tools() {
  const lv = key === "lv";
  if ($("tools").dataset.key !== key) {
    $("tools").dataset.key = key;
    $("tools").innerHTML = [0, 1]
      .map((i) => {
        const name = lv ? labels[i] : ["Earlier", "Both"][i];
        const tone = lv ? [blue, red][i] : [teal, violet][i];
        const controls = lv
          ? '<button class="adjust" aria-label="Remove ' +
            name +
            '">−</button><output></output><button class="adjust" aria-label="Add ' +
            name +
            '">+</button>'
          : ["←", "→", "↑", "↓"]
              .map(
                (sign, j) =>
                  '<button class="adjust" aria-label="Move ' +
                  name +
                  " " +
                  ["left", "right", "up", "down"][j] +
                  '">' +
                  sign +
                  "</button>",
              )
              .join("");
        return (
          '<div class="counter" style="--tone:' +
          tone +
          '"><button><i class="dot"></i>' +
          name +
          "</button>" +
          controls +
          "</div>"
        );
      })
      .join("");
    [...$("tools").children].forEach((group, i) => {
      group.firstElementChild.onclick = () => {
        selected = i;
        tools();
        draw();
      };
      group.firstElementChild.onkeydown = (e) => {
        if (lv) return;
        const j = ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].indexOf(e.key);
        if (j >= 0) {
          e.preventDefault();
          group.children[j + 1].click();
        }
      };
      group.querySelectorAll(".adjust").forEach(
        (button, j) =>
          (button.onclick = () => {
            selected = i;
            if (lv) {
              if (j) add(i);
              else if (count(i) > 20)
                points.splice(
                  points.findLastIndex((p) => p.k === i),
                  1,
                );
              edit();
            } else move(i, balls[i].x + [-0.5, 0.5, 0, 0][j], balls[i].y + [0, 0, -0.5, 0.5][j]);
          }),
      );
    });
  }
  [...$("tools").children].forEach((group, i) => {
    press(group.firstElementChild, selected === i);
    group.classList.toggle("selected", selected === i);
    if (lv) {
      group.querySelector("output").textContent = count(i);
      group.children[1].disabled = count(i) <= 20;
      group.lastElementChild.disabled = count(i) >= 112;
    }
  });
}
function locationOf(e) {
  const r = canvas.getBoundingClientRect();
  return { x: ((e.clientX - r.left) * 112) / r.width, y: ((e.clientY - r.top) * 112) / r.height };
}
function nearest(arr, loc) {
  const distances = arr.map((p) => Math.hypot(p.x - loc.x, p.y - loc.y));
  const dist = Math.min(...distances);
  return [distances.indexOf(dist), dist];
}
canvas.onclick = (e) => {
  if (key !== "lv") return;
  const loc = locationOf(e),
    [i, dist] = nearest(points, loc);
  if (dist < 2.5) {
    if (count(points[i].k) > 20) points.splice(i, 1);
  } else add(selected, { x: clip(loc.x, 4, 108), y: clip(loc.y, 4, 108) });
  edit();
};
canvas.onpointerdown = (e) => {
  if (key !== "pm") return;
  const pos = locationOf(e),
    [i, dist] = nearest(balls, pos);
  if (dist < 6) selected = i;
  canvas.setPointerCapture(e.pointerId);
  drag = { x: pos.x - balls[selected].x, y: pos.y - balls[selected].y };
  if (dist >= 6) {
    drag = { x: 0, y: 0 };
    move(selected, pos.x, pos.y);
  }
  tools();
  draw();
};
canvas.onpointermove = (e) => {
  if (!drag) return;
  const p = locationOf(e);
  move(selected, Math.round((p.x - drag.x) * 4) / 4, Math.round((p.y - drag.y) * 4) / 4);
};
canvas.onlostpointercapture =
  canvas.onpointercancel =
  canvas.onpointerup =
    () => {
      drag = null;
    };
function trajectory() {
  if (view === "raw") return result.path;
  return view === "simplified" ? result.simplified : result.visual;
}

function inspect() {
  const { z, visual } = result;
  const { labels, note } = coordinates(key, view);
  const scale = Math.max(...z.map(Math.abs), 0.001);
  $("bars").innerHTML = z
    .map(
      // One square cell per value, as in the figures: sign by color, magnitude by opacity.
      (v, i) =>
        '<i title="Channel ' +
        i +
        " · " +
        fmt(v, 4) +
        '" style="background:' +
        (v > 0 ? "#235bb6" : "#e07536") +
        ";opacity:" +
        (0.2 + (0.8 * Math.abs(v)) / scale).toFixed(3) +
        '"></i>',
    )
    .join("");
  $("encoding").textContent =
    key === "lv" ? "16 features from one RGB image." : "16 features per frame, earlier first.";
  $("state").innerHTML = trajectory()[0]
    .map(
      (v, i) => '<span style="--tone:' + colors[i] + '">' + labels[i] + " " + fmt(v, 3) + "</span>",
    )
    .join("");
  const change = visual[0].map((v, i) => fmt(v - baseline.visual[0][i], 1));
  const names = key === "lv" ? ["prey", "predators"] : ["x", "y", "dₓ", "dᵧ"];
  $("ground").textContent =
    (key === "lv" ? "Change since reset, in dots: " : "Change since reset, in pixels (approx.): ") +
    change.map((v, i) => (key === "lv" ? v + " " + names[i] : names[i] + " " + v)).join(", ");
  if (!$("formula").hasChildNodes()) {
    renderFormula();
    $("interpretation").textContent = note;
  }
}
function renderFormula() {
  const target = $("formula");
  const wrap = key === "pm" && view !== "simplified" && target.clientWidth < 520;
  if (target.hasChildNodes() && target.classList.contains("wrapped") === wrap) return;
  target.classList.toggle("wrapped", wrap);
  const tex = equations(key, model.spec, view, wrap);
  katex.render(tex, target);
  renderTermKey($("pipeline").querySelector(".term-key"), key, view);
}
new ResizeObserver(() => {
  if (result) renderFormula();
}).observe($("formula"));
const views = $("basis").querySelectorAll("button");
for (const button of views) {
  button.onclick = () => {
    view = button.dataset.view;
    for (const option of views) press(option, option === button);
    $("formula").replaceChildren();
    if (result) {
      inspect();
      paint();
    }
  };
}
const svgPath = (points) => "M" + points.map((p) => p.join(",")).join(" L");
function paint() {
  if (!result) return;
  const { visual } = result,
    plane = mode === "plane",
    flight = plane && key === "pm";
  const values = flight
    ? visual.map((v) => [balls[1].x + v[0] - visual[0][0], 112 - balls[1].y + v[1] - visual[0][1]])
    : trajectory();
  const names = flight ? ["x", "y"] : coordinates(key, view).labels;
  $("legend").innerHTML = names
    .map(
      (name, i) =>
        '<span class="key" style="--tone:' +
        (flight ? violet : colors[i]) +
        '"><i class="dot"></i>' +
        name +
        ' <span class="value">' +
        fmt(values[step][i]) +
        (flight ? " px" : "") +
        "</span></span>",
    )
    .join("");
  $("scrub").style.setProperty("--progress", (step / 29) * 100 + "%");
  $("scrub").value = step;
  $("time").textContent = "Frame " + String(step * 4).padStart(3, " ") + " / 116";
  const svg = $("chart"),
    w = svg.clientWidth,
    h = svg.clientHeight;
  if (!w || !h) return;
  const t = 17,
    b = h - 43;
  const inset = plane && !flight ? Math.max(0, (w - 58 - (b - t)) / 2) : 0;
  const l = 41 + inset,
    r = w - 17 - inset;
  const peak = Math.max(1, ...values.flat().map(Math.abs));
  const extent = Math.ceil(peak * 1.12 * 2) / 2;
  const xs = values.map((v) => v[0]),
    ys = values.map((v) => v[1]);
  const x0 = flight ? Math.min(0, ...xs) : plane ? -extent : 0,
    x1 = flight ? Math.max(112, ...xs) : plane ? extent : 116;
  const y0 = flight ? Math.min(0, ...ys) : -extent,
    y1 = flight ? Math.max(112, ...ys) : extent;
  const X = (x) => l + ((x - x0) / (x1 - x0)) * (r - l),
    Y = (y) => b - ((y - y0) / (y1 - y0)) * (b - t);
  const title = flight ? "Horizontal position (px)" : plane ? names[0] : "Frames ahead";
  svg.setAttribute(
    "aria-label",
    flight
      ? "Approximate flight path from the symbolic forecast"
      : plane
        ? names.join(" and ")
        : "Forecast of " + names.join(", ") + " over 116 frames",
  );
  let s = "";
  function label(x, y, text) {
    s += '<text x="' + x + '" y="' + y + '" text-anchor="middle">' + text + "</text>";
  }
  function line(a, b, c, d, stroke, dash = "") {
    s +=
      '<line x1="' +
      a +
      '" y1="' +
      b +
      '" x2="' +
      c +
      '" y2="' +
      d +
      '" stroke="' +
      stroke +
      '" stroke-dasharray="' +
      dash +
      '"/>';
  }
  for (let i = 0; i < 5; i++) {
    const v = y0 + ((y1 - y0) * i) / 4;
    line(
      l,
      Y(v),
      r,
      Y(v),
      i === 2 && !flight ? "#d3d4e4" : "#e7e7f0",
      i === 2 && !flight ? "" : "4 4",
    );
    label(l - 22, Y(v) + 4, fmt(v, flight ? 0 : extent >= 10 ? 1 : (v * 10) % 1 ? 2 : 1));
  }
  for (const x of plane
    ? Array.from({ length: 5 }, (_, i) => x0 + ((x1 - x0) * i) / 4)
    : [0, 20, 40, 60, 80, 100, 116]) {
    line(X(x), t, X(x), b, "#ebebf3", "4 4");
    label(X(x), b + 17, plane && !flight ? fmt(x, extent >= 10 ? 1 : 2) : Math.round(x));
  }
  label((l + r) / 2, h - 3, title);
  if (plane) label(l - 21, t - 10, flight ? "y (px)" : names[1]);
  const lines = plane
    ? [values.map((v) => [X(v[0]), Y(v[1])])]
    : values[0].map((_, j) => values.map((v, i) => [X(i * 4), Y(v[j])]));
  if (!plane) line(X(step * 4), t, X(step * 4), b, "#9f93d8", "4 3");
  lines.forEach((pts, j) => {
    const color = colors[j],
      d = svgPath(pts);
    if (!plane) {
      s +=
        '<defs><linearGradient id="tint' +
        j +
        '" x1="0" x2="0" y1="0" y2="1"><stop stop-color="' +
        color +
        '" stop-opacity=".09"/><stop offset="1" stop-color="' +
        color +
        '" stop-opacity="0"/></linearGradient></defs>';
      s +=
        '<path d="' +
        d +
        " L" +
        r +
        "," +
        b +
        " L" +
        l +
        "," +
        b +
        ' Z" fill="url(#tint' +
        j +
        ')"/>';
    }
    s +=
      '<path d="' +
      d +
      '" stroke="' +
      color +
      '" fill="none" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>';
    for (const [x, y] of pts)
      s +=
        '<circle cx="' +
        x +
        '" cy="' +
        y +
        '" fill="' +
        color +
        '" r="' +
        (plane ? 2.45 : 1.55) +
        '"/>';
    const [x, y] = pts[step];
    s +=
      '<circle cx="' +
      x +
      '" cy="' +
      y +
      '" r="9" fill="' +
      color +
      '" opacity=".14"/><circle cx="' +
      x +
      '" cy="' +
      y +
      '" r="5" stroke="white" stroke-width="2" fill="' +
      color +
      '"/>';
  });
  svg.innerHTML = s;
}
function setMode(m) {
  mode = m;
  press($("series"), m === "series");
  press($("plane"), m === "plane");
  paint();
}
function stop() {
  clearInterval(timer);
  timer = null;
  $("play").setAttribute("aria-label", "Play forecast");
  $("play").innerHTML = '<svg viewBox="0 0 24 24"><path d="M6 3L22 12 6 21Z"/></svg>';
}
$("play").onclick = () => {
  if (timer) return stop();
  if (!result) return;
  if (step === 29) step = 0;
  $("play").innerHTML = '<svg viewBox="0 0 24 24"><path d="M5 4h5v16H5zM14 4h5v16h-5z"/></svg>';
  $("play").setAttribute("aria-label", "Pause forecast");
  timer = setInterval(() => {
    step++;
    paint();
    if (step >= 29) stop();
  }, 135);
  paint();
};
$("scrub").oninput = (e) => {
  stop();
  step = +e.target.value;
  paint();
};
$("reset").onclick = reset;
for (const k of ["lv", "pm"]) $(k).onclick = () => choose(k);
for (const m of ["series", "plane"]) $(m).onclick = () => setMode(m);
new ResizeObserver(paint).observe($("chart"));
document.fonts.ready.then(() => {
  draw();
  paint();
});
choose("lv");
