import { readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { defineConfig, type Plugin } from 'vite';
import { viteSingleFile } from 'vite-plugin-singlefile';

const isSingleFile = process.env.VITE_SINGLEFILE === '1';

/**
 * Post-process the single-file bundle after viteSingleFile writes dist-single/index.html:
 * moves the inlined <script type="module" crossorigin> out of <head> into a classic IIFE <script>
 * right before </body> for maximum compatibility in sandboxed iframes and file:// previews.
 */
function classicBodyScriptPlugin(): Plugin {
  return {
    name: 'classic-body-script',
    apply: 'build',
    closeBundle() {
      const outPath = resolve(__dirname, 'dist-single/index.html');
      const html = readFileSync(outPath, 'utf-8');
      const openIdx = html.indexOf('<script type="module"');
      if (openIdx < 0) return;
      const openEnd = html.indexOf('>', openIdx);
      const closeIdx = html.indexOf('</script>', openEnd);
      if (openEnd < 0 || closeIdx < 0) return;
      const rawCode = html.slice(openEnd + 1, closeIdx);
      if (rawCode.trim().length < 100) return;
      const stripped = html.slice(0, openIdx) + html.slice(closeIdx + '</script>'.length);
      const bodyEnd = stripped.lastIndexOf('</body>');
      if (bodyEnd < 0) return;
      const result =
        stripped.slice(0, bodyEnd)
        + `<script>\n(function(){\n${rawCode}\n})();\n</script>\n`
        + stripped.slice(bodyEnd);
      writeFileSync(outPath, result, 'utf-8');
    },
  };
}

export default defineConfig({
  base: './',
  plugins: isSingleFile ? [viteSingleFile(), classicBodyScriptPlugin()] : [],
  define: {
    __SINGLEFILE_PREVIEW__: JSON.stringify(isSingleFile),
  },
  build: {
    outDir: isSingleFile ? 'dist-single' : 'dist',
    copyPublicDir: !isSingleFile,
    target: 'es2022',
    sourcemap: false,
  },
  optimizeDeps: {
    exclude: ['occt-import-js'],
  },
});
