// Coordinate changes act on the same trajectory, so switching views never restarts inference.
const dot = (a, b) => a.reduce((sum, v, i) => sum + v * b[i], 0);
export function rollout(key, spec, q) {
  const path = [q];
  for (let i = 0; i < spec.steps; i++) {
    q = q.map((v, j) => {
      const dv = dot(spec.matrix[j], q) + spec.bias[j];
      return v + (key === "lv" && j === 0 ? Math.sin(dv) : dv);
    });
    path.push(q);
  }
  return path;
}

export function project(q, spec, view) {
  if (view === "raw") return q;
  if (view === "simplified") {
    const { coordinate_matrix, offset } = spec.simplified;
    return coordinate_matrix.map((row, i) => dot(row, q) + offset[i]);
  }
  const centered = q.map((v, i) => v - spec.origin[i]);
  return spec.inverse.map((row) => dot(row, centered));
}

export function coordinates(key, view) {
  const lv = key === "lv";
  if (view === "raw")
    return {
      labels: ["q₀", "q₁", "q₂", "q₃"].slice(0, lv ? 2 : 4),
      symbols: ["q_0", "q_1", "q_2", "q_3"].slice(0, lv ? 2 : 4),
      note: "The learned predictive coordinates. Δ gives the change over four frames.",
    };
  if (view === "simplified")
    return lv
      ? {
          labels: ["u₀", "u₁"],
          symbols: ["u_0", "u_1"],
          note: "Near equilibrium, the opposing effects drive the cycle. Both coordinates mix the two populations. A prime denotes four frames later.",
        }
      : {
          labels: ["r₁", "v₁", "r₂", "v₂"],
          symbols: ["r_1", "v_1", "r_2", "v_2"],
          note: "Each v is the four-frame displacement of its paired r. The drift shifts v by the same amount at every step. The terms in r are weak.",
        };
  return lv
    ? {
        labels: ["B", "O"],
        symbols: ["B", "O"],
        note: "B and O are prey and predator offsets from equilibrium in dot units. The colored terms show their effects near equilibrium. Δ spans four frames.",
      }
    : {
        labels: ["x", "y", "dₓ", "dᵧ"],
        symbols: ["x", "y", "d_x", "d_y"],
        note: "Position and four-frame displacement are relative to the training mean. At that mean, the vertical acceleration is −0.491 px/step². The purple terms change the acceleration with the state.",
      };
}

// These annotations describe the two fitted systems in their respective bases.
// Each row lists input coordinates in order, followed by the intercept.
const blue = "#2057b4", orange = "#b54812", teal = "#00776c", purple = "#8245a1";
const annotations = {
  lv: {
    simplified: {
      legend: [
        [blue, "u₀ raises u₁′"],
        [orange, "u₁ lowers u₀′"],
      ],
      // The leading minus sign on the sine reverses the local effect of u₁.
      rows: [[null, orange], [blue, null]],
    },
    compact: {
      legend: [
        [orange, "Predation"],
        [blue, "Prey availability"],
        [purple, "Remaining terms"],
      ],
    },
    grounded: {
      legend: [
        [blue, "Prey promote predator growth"],
        [orange, "Predators suppress prey growth"],
      ],
      rows: [[null, orange], [blue, null]],
    },
  },
  pm: {
    simplified: {
      legend: [
        [blue, "Displacement"],
        [teal, "Persistence"],
        [orange, "Constant drift"],
      ],
      rows: [
        [null, blue],
        [null, teal, null, null, orange],
        [null, null, null, blue],
        [null, null, null, teal, orange],
      ],
    },
    compact: {
      legend: [
        [blue, "Horizontal translation"],
        [teal, "Vertical translation"],
        [orange, "Gravity-like acceleration"],
        [purple, "Remaining terms"],
      ],
    },
    grounded: {
      legend: [
        [blue, "Horizontal translation"],
        [teal, "Vertical translation"],
        [orange, "Gravity-like acceleration"],
        [purple, "State-dependent corrections"],
      ],
      rows: [
        [null, null, blue],
        [null, null, null, teal],
        [purple, purple, purple, purple],
        [purple, purple, purple, purple, orange],
      ],
    },
  },
};

export function renderTermKey(target, key, view) {
  target.replaceChildren();
  for (const [color, label] of annotations[key][view]?.legend ?? []) {
    const item = document.createElement("span");
    item.style.color = color;
    item.textContent = label;
    target.append(item);
  }
}

function coefficient(x) {
  if (x < 0.1) {
    const [mantissa, exponent] = x.toExponential(2).split("e");
    return mantissa + "\\!\\times\\!10^{" + exponent + "}";
  }
  return x.toPrecision(3);
}

function linear(row, symbols, colors, bias = 0, wrap = false) {
  let out = "";
  [...row, bias].forEach((v, i) => {
    if (v === 0) return;
    const variable = symbols[i] ?? "";
    const sign = v < 0 ? "-" : out ? "+" : "";
    const scale = variable && Math.abs(v) === 1 ? "" : coefficient(Math.abs(v));
    const value = sign + scale + (scale && variable ? "\\," : "") + variable;
    const color = colors?.[i];
    if (wrap && i === 2) out += "\\\\&\\quad{}";
    out += color ? "\\textcolor{" + color + "}{" + value + "}" : value;
  });
  return out;
}

// Split sin(θ) into θ + R. The resulting linear coefficients are the local
// effects at equilibrium, and keeping R preserves the full nonlinear update.
export function separateFeedback(form) {
  return form.matrix.map((row, i) =>
    row.map((value, j) => value + form.amplitude[i] * form.sine[j]),
  );
}

// Each epsilon collects the rest of its row in the full grounded equations.
function compactEquations(key, form) {
  const { symbols } = coordinates(key, "grounded");
  const matrix = key === "lv" ? separateFeedback(form) : form.matrix;
  const leading = key === "lv"
    ? [
        linear([matrix[0][1]], ["O"], [orange]),
        linear([matrix[1][0]], ["B"], [blue]),
      ]
    : [
        linear([matrix[0][2]], ["d_x"], [blue]),
        linear([matrix[1][3]], ["d_y"], [teal]),
        "",
        linear([], [], [orange], form.bias[3]),
      ];
  const rows = symbols.map((symbol, i) => {
    const sign = leading[i] ? "+" : "";
    return `\\Delta ${symbol} &= ${leading[i]}\\textcolor{${purple}}{${sign}\\varepsilon_{${symbol}}}`;
  });
  return "\\begin{aligned}" + rows.join("\\\\") + "\\end{aligned}";
}

export function equations(key, spec, view, wrap = false) {
  if (view === "compact") return compactEquations(key, spec.grounded);
  const { symbols } = coordinates(key, view);
  const simplified = view === "simplified";
  const form = view === "raw" ? spec : spec[view];
  const feedback = key === "lv" && view === "grounded";
  const rows = feedback ? separateFeedback(form) : simplified ? form.transition : form.matrix;
  const annotation = annotations[key][view];
  const lines = [];
  if (feedback) {
    lines.push("\\theta &= " + linear(form.sine, symbols));
    lines.push("R &= \\sin(\\theta) - \\theta");
  }
  rows.forEach((row, i) => {
    const lhs = simplified ? symbols[i] + "'" : "\\Delta " + symbols[i];
    const colors = annotation?.rows[i];
    let rhs = linear(row, symbols, colors, form.bias[i], wrap && key === "pm" && !simplified);
    if (view === "raw" && key === "lv" && i === 0) rhs = "\\sin(" + rhs + ")";
    if (form.amplitude?.[i]) {
      const a = form.amplitude[i];
      const factor = (a < 0 ? "-" : "+") + (Math.abs(a) === 1 ? "" : coefficient(Math.abs(a)));
      rhs += feedback
        ? factor + "\\,R"
        : factor + "\\sin(" + linear(form.sine, symbols, colors) + ")";
    }
    const gap = key === "pm" && simplified && i === 2 ? "[6pt]" : "";
    lines.push(gap + lhs + " &= " + rhs);
  });
  return "\\begin{aligned}" + lines.join("\\\\") + "\\end{aligned}";
}
