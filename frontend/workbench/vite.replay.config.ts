import react from "@vitejs/plugin-react";
import { defineConfig, type Plugin } from "vite";

// The page that replays the saved bracket study (src/replay). It needs no server:
// the build is one `dist-replay/index.html` that opens on its own, from a disk or
// from GitHub Pages. `npm run dev:replay` serves it while working on it.

/** Puts the script and the styles into the page. */
function oneFile(): Plugin {
  return {
    name: "formamech-one-file",
    enforce: "post",
    generateBundle(_, bundle) {
      const files = Object.values(bundle);
      const page = files.find((f) => f.fileName.endsWith(".html"));
      if (!page || page.type !== "asset") throw new Error("the replay page was not built");
      let html = String(page.source);
      const put = (name: string, tag: RegExp, inline: string) => {
        if (!tag.test(html)) throw new Error(`the page does not load ${name}`);
        // A function, so that "$&" and the like in the code stay as they are.
        html = html.replace(tag, () => inline);
      };
      for (const file of files) {
        if (file === page) continue;
        const name = file.fileName.replace(/[.]/g, "\\.");
        if (file.type === "chunk") {
          // Text that would end or confuse the script element, written so that it does not.
          const code = file.code.replace(/<(?=\/script|script|!--)/gi, "\\x3C");
          put(
            file.fileName,
            new RegExp(`<script[^>]*src="[^"]*${name}"[^>]*></script>`),
            `<script type="module">${code}</script>`,
          );
        } else if (file.fileName.endsWith(".css")) {
          put(file.fileName, new RegExp(`<link[^>]*href="[^"]*${name}"[^>]*>`), `<style>${String(file.source)}</style>`);
        } else {
          throw new Error(`${file.fileName} would be left beside the page`);
        }
        delete bundle[file.fileName];
      }
      delete bundle[page.fileName];
      this.emitFile({ type: "asset", fileName: "index.html", source: html });
    },
  };
}

export default defineConfig({
  plugins: [react(), oneFile()],
  base: "./",
  build: {
    outDir: "dist-replay",
    emptyOutDir: true,
    assetsInlineLimit: 100_000_000,
    modulePreload: { polyfill: false },
    chunkSizeWarningLimit: 2500,
    rolldownOptions: { input: "replay.html", output: { codeSplitting: false } },
  },
  server: { fs: { allow: ["../.."] } },
});
