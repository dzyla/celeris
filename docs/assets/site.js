// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Celeris website: theme switch (kept in localStorage), copy buttons on code blocks, tabs. No external requests.
(() => {
  const root = document.documentElement;
  root.classList.add('js');
  const KEY = 'celeris-site-theme';
  const get = () => { try { return localStorage.getItem(KEY); } catch (e) { return null; } };
  const set = v => { try { if (v) localStorage.setItem(KEY, v); else localStorage.removeItem(KEY); } catch (e) {} };
  const saved = get();
  if (saved === 'light' || saved === 'dark') root.dataset.theme = saved;
  const dark = () => root.dataset.theme ? root.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
  const label = b => { if (b) b.setAttribute('aria-label', dark() ? 'Switch to the light theme' : 'Switch to the dark theme'); };
  document.addEventListener('DOMContentLoaded', () => {
    const b = document.getElementById('theme');
    label(b);
    if (b) b.addEventListener('click', () => { const t = dark() ? 'light' : 'dark'; root.dataset.theme = t; set(t); label(b); });
    for (const pre of document.querySelectorAll('.code pre')) {
      const c = document.createElement('button');
      c.type = 'button'; c.className = 'copy'; c.textContent = 'Copy';
      c.addEventListener('click', async () => {
        const text = pre.innerText.replace(/\n$/, '');
        try { await navigator.clipboard.writeText(text); c.textContent = 'Copied'; }
        catch (e) { c.textContent = 'Select and copy'; }
        setTimeout(() => { c.textContent = 'Copy'; }, 1600);
      });
      pre.parentNode.appendChild(c);
    }
    for (const tabs of document.querySelectorAll('[data-tabs]')) {
      const group = tabs.dataset.tabs;
      const buttons = [...tabs.querySelectorAll('button')];
      const panels = [...document.querySelectorAll(`[data-tabpanel^="${group}:"]`)];
      const show = name => {
        for (const b of buttons) b.setAttribute('aria-selected', String(b.dataset.tab === name));
        for (const p of panels) p.hidden = p.dataset.tabpanel !== `${group}:${name}`;
      };
      buttons.forEach(b => b.addEventListener('click', () => show(b.dataset.tab)));
      show(buttons[0].dataset.tab);
    }
  });
})();
