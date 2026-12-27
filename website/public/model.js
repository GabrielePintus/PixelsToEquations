import { project, rollout } from "./coordinates.mjs";
import * as ort from "./vendor/ort.wasm.min.mjs";
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = new URL("./vendor/", import.meta.url).href;
const cache = new Map();

async function create(key) {
  const [session, spec, sprites] = await Promise.all([
    ort.InferenceSession.create("./models/" + key + ".onnx", { executionProviders: ["wasm"] }),
    fetch("./models/" + key + ".json").then((r) => r.json()),
    fetch("./models/" + key + ".rgb")
      .then((r) => r.arrayBuffer())
      .then((buf) => new Uint8Array(buf)),
  ]);
  const visual = (q) => project(q, spec, "grounded");
  const forecast = (q) => rollout(key, spec, q);
  // Rasterize the same 4× supersampled PIL dots as the training renderer.
  // Composite the lossless RGB patches on white, in planar RGB order.
  function raster(history) {
    const plane = 112 * 112,
      data = new Float32Array(3 * plane * history.length).fill(1);
    history.forEach((frame, t) => {
      for (const { x, y, k } of frame) {
        const X = Math.round(x * 4),
          Y = Math.round(y * 4);
        const phase = 16 * k + (Y % 4) * 4 + (X % 4);
        let src = phase * 17 * 17 * 3;
        for (let j = 0; j < 17; j++)
          for (let i = 0; i < 17; i++) {
            const px = (X >> 2) + i - 8,
              py = (Y >> 2) + j - 8;
            if (px < 0 || py < 0 || px >= 112 || py >= 112) {
              src += 3;
              continue;
            }
            for (let c = 0; c < 3; c++) {
              const offset = (3 * t + c) * plane + 112 * py + px;
              data[offset] = Math.min(data[offset], sprites[src++] / 255);
            }
          }
      }
    });
    return data;
  }
  async function run(history) {
    const images = new ort.Tensor("float32", raster(history), [history.length, 3, 112, 112]);
    const { q, z } = await session.run({ images });
    const path = forecast(Array.from(q.data));
    return {
      path,
      z: Array.from(z.data),
      visual: path.map(visual),
      simplified: path.map((q) => project(q, spec, "simplified")),
    };
  }
  return { run, raster, forecast, project: visual, spec };
}
export function load(key) {
  if (!cache.has(key))
    cache.set(
      key,
      create(key).catch((err) => {
        cache.delete(key);
        throw err;
      }),
    );
  return cache.get(key);
}
