import { copyFile, mkdir, cp } from "node:fs/promises";
await mkdir("public/vendor", { recursive: true });
const assets = {
  "@fontsource-variable/source-serif-4/files": [
    "source-serif-4-latin-wght-normal.woff2",
    "source-serif-4-latin-wght-italic.woff2",
  ],
  "katex/dist": ["katex.min.css", "katex.min.js"],
  "onnxruntime-web/dist": [
    "ort.wasm.min.mjs",
    "ort-wasm-simd-threaded.wasm",
    "ort-wasm-simd-threaded.mjs",
  ],
  "@fontsource-variable/manrope/files": ["manrope-latin-wght-normal.woff2"],
  "@fontsource/ibm-plex-mono/files": ["ibm-plex-mono-latin-500-normal.woff2"],
};
for (const [dir, files] of Object.entries(assets)) {
  for (const name of files) await copyFile(`node_modules/${dir}/${name}`, `public/vendor/${name}`);
}
for (const pkg of [
  "katex",
  "@fontsource-variable/source-serif-4",
  "@fontsource-variable/manrope",
  "@fontsource/ibm-plex-mono",
]) {
  await copyFile(
    `node_modules/${pkg}/LICENSE`,
    `public/vendor/${pkg.split("/").pop()}-LICENSE.txt`,
  );
}
await cp("node_modules/katex/dist/fonts", "public/vendor/fonts", { recursive: true });
