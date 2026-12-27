import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import katex from "katex";
import { equations, project, rollout, separateFeedback } from "./public/coordinates.mjs";

// Iterate the exported equation in its own coordinates, independently of the browser rollout.
function advance(form, state) {
  const dot = (row) => row.reduce((sum, c, i) => sum + c * state[i], 0);
  const sine = form.sine ? Math.sin(dot(form.sine)) : 0;
  return (form.transition ?? form.matrix).map(
    (row, i) =>
      (form.transition ? 0 : state[i]) +
      dot(row) +
      form.bias[i] +
      (form.amplitude?.[i] ?? 0) * sine,
  );
}

for (const key of ["lv", "pm"]) {
  const spec = JSON.parse(
    readFileSync(new URL("./public/models/" + key + ".json", import.meta.url), "utf8"),
  );
  test(key + " equations render at both widths", () => {
    for (const view of ["raw", "simplified", "grounded"]) {
      for (const wrap of [false, true])
        katex.renderToString(equations(key, spec, view, wrap), { throwOnError: true });
    }
  });
  for (const view of ["simplified", "grounded"]) {
    test(key + " " + view + " equations preserve every forecast step", () => {
      for (const offset of [0, 0.2, -1.3, 2]) {
        const initial = spec.origin.map((v, i) => v + offset * Math.cos(i * 2));
        const path = rollout(key, spec, initial);
        assert.equal(path.length, 30);
        let state = project(initial, spec, view);
        for (const [step, q] of path.entries()) {
          const projected = project(q, spec, view);
          state.forEach((v, i) =>
            assert.ok(
              Math.abs(v - projected[i]) < 1e-10,
              "Mismatch at update " + step + ", coordinate " + i,
            ),
          );
          state = advance(spec[view], state);
        }
      }
    });
  }
}

test("display coefficients use three significant figures and switch notation below 0.1", () => {
  const spec = {matrix: [[0.1, 0.02751733], [-0.2343238, 0.9710158]], bias: [0, -0.000395387]};
  const tex = equations("lv", spec, "raw");
  assert.ok(tex.includes(String.raw`0.100\,q_0`));
  assert.ok(tex.includes(String.raw`2.75\!\times\!10^{-2}\,q_1`));
  assert.ok(tex.includes(String.raw`-0.234\,q_0`));
  assert.ok(tex.includes(String.raw`+0.971\,q_1`));
  assert.ok(tex.includes(String.raw`-3.95\!\times\!10^{-4}`));
});

test("equation highlights follow the system and coordinate basis", () => {
  function highlights(key, view) {
    const spec = JSON.parse(
      readFileSync(new URL("./public/models/" + key + ".json", import.meta.url), "utf8"),
    );
    return Array.from(equations(key, spec, view).matchAll(/textcolor\{(#[0-9a-f]+)\}/g), m => m[1]);
  }
  for (const key of ["lv", "pm"]) assert.deepEqual(highlights(key, "raw"), []);
  const [inhibition, excitation] = highlights("lv", "simplified");
  assert.notEqual(inhibition, excitation);
  assert.deepEqual(highlights("lv", "grounded"), [inhibition, excitation]);
  const pm = highlights("pm", "simplified");
  assert.equal(new Set(pm).size, 3);
  assert.deepEqual(pm.slice(0, 3), pm.slice(3));
  const [displacement, persistence, drift] = pm;
  const grounded = highlights("pm", "grounded");
  const correction = grounded[2];
  assert.ok(!pm.includes(correction));
  assert.deepEqual(grounded, [displacement, persistence, ...Array(8).fill(correction), drift]);
});

test("local population effects plus the sine remainder preserve the exact equations", () => {
  const { grounded } = JSON.parse(
    readFileSync(new URL("./public/models/lv.json", import.meta.url), "utf8"),
  );
  const matrix = separateFeedback(grounded);
  assert.ok(matrix[0][1] < 0 && matrix[1][0] > 0);
  for (const [b, o] of [[0, 0], [1, 0], [0, 1], [-30, 42], [64, -21]]) {
    const theta = grounded.sine[0] * b + grounded.sine[1] * o;
    const remainder = Math.sin(theta) - theta;
    const next = advance(grounded, [b, o]);
    for (const [i, value] of [b, o].entries()) {
      const delta = matrix[i][0] * b + matrix[i][1] * o + grounded.amplitude[i] * remainder;
      assert.ok(Math.abs(value + delta - next[i]) < 1e-12);
    }
  }
});

test("compact projectile equations retain the fitted translation and vertical intercept", () => {
  const spec = JSON.parse(readFileSync(new URL("./public/models/pm.json", import.meta.url), "utf8"));
  const compact = equations("pm", spec, "compact");
  const full = equations("pm", spec, "grounded");
  katex.renderToString(compact, { throwOnError: true });
  for (const term of [String.raw`1.14\,d_x`, String.raw`1.15\,d_y`, "-0.491"]) {
    assert.ok(compact.includes(term) && full.includes(term));
  }
  for (const symbol of ["x", "y", "d_x", "d_y"]) {
    assert.ok(compact.includes("\\varepsilon_{" + symbol + "}"));
  }
});

test("compact population equations retain both local interactions and group the remainder", () => {
  const spec = JSON.parse(readFileSync(new URL("./public/models/lv.json", import.meta.url), "utf8"));
  const compact = equations("lv", spec, "compact");
  const full = equations("lv", spec, "grounded");
  katex.renderToString(compact, { throwOnError: true });
  for (const term of [String.raw`-0.269\,O`, String.raw`0.210\,B`]) {
    assert.ok(compact.includes(term) && full.includes(term));
  }
  for (const symbol of ["B", "O"]) {
    assert.ok(compact.includes("\\varepsilon_{" + symbol + "}"));
  }
  assert.ok(full.includes("\\sin") && !compact.includes("\\sin"));
});
