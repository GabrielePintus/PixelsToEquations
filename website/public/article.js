import { equations, renderTermKey } from "./coordinates.mjs";

// The article and demo use the same fitted coefficients and equation renderer.
for (const key of ["lv", "pm"]) {
  const nodes = document.querySelectorAll(`.fitted[data-system="${key}"]`);
  fetch("./models/" + key + ".json")
    .then((response) => response.json())
    .then((spec) => {
      for (const node of nodes) {
        const view = node.dataset.view ?? "simplified";
        const legend = node.nextElementSibling;
        if (legend?.matches(".term-key")) renderTermKey(legend, key, view);
        katex.render(equations(key, spec, view), node, { displayMode: true });
      }
    })
    .catch((error) => {
      for (const node of nodes) node.textContent = "Equations unavailable. Reload to retry.";
      console.error(error);
    });
}

for (const node of document.querySelectorAll(".math")) {
  katex.render(node.textContent.trim(), node, { displayMode: node.classList.contains("display") });
}
const copy = document.getElementById("copy");
copy.addEventListener("click", async () => {
  const bib = document.getElementById("bib");
  try {
    await navigator.clipboard.writeText(bib.textContent);
    copy.textContent = "Copied";
  } catch {
    window.getSelection().selectAllChildren(bib);
    copy.textContent = "Selected";
  }
  setTimeout(() => (copy.textContent = "Copy"), 2000);
});

// Keep the article readable without downloading the inference runtime until needed.
const demo = document.getElementById("demo");
const observer = new IntersectionObserver(
  (entries) => {
    if (entries.some((entry) => entry.isIntersecting)) {
      observer.disconnect();
      // Keep the lazy demo on the same revision as the article and its markup.
      const demoScript = new URL("./app.js", import.meta.url);
      demoScript.search = new URL(import.meta.url).search;
      import(demoScript.href).catch((error) => {
        document.getElementById("status").textContent = "Demo unavailable. Reload to retry.";
        console.error(error);
      });
    }
  },
  { rootMargin: "800px" },
);
observer.observe(demo);
