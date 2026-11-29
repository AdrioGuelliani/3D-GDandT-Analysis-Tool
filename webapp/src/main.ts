import './styles/tokens.css';
import './styles/main.css';
import { AppController } from './ui/AppController';

function boot(): void {
  try {
    const app = new AppController();
    if (import.meta.hot) {
      import.meta.hot.dispose(() => app.dispose());
    }
  } catch (err) {
    const msg = err instanceof Error ? err.stack || err.message : String(err);
    const wrap = document.getElementById('viewport-wrap') ?? document.body;
    const box = document.createElement('div');
    box.style.cssText =
      'padding:16px;margin:16px;border-radius:8px;background:#7f1d1d;color:#fef2f2;font-family:monospace;font-size:12px;white-space:pre-wrap;z-index:999;position:relative;';
    box.textContent = `GD&T Studio 3D Startfehler:\n${msg}`;
    wrap.appendChild(box);
  }
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', boot, { once: true });
} else {
  boot();
}
