// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Celeris website, front page: the movies (each loads only when it is near the screen, plays muted while on screen, and has a pause
// button). No external requests.
(() => {
  const reduce = matchMedia('(prefers-reduced-motion: reduce)');
  const saveData = !!(navigator.connection && navigator.connection.saveData);
  const motionOK = () => !reduce.matches && !saveData;

  // ---- movies ----
  const sources = base => ['mp4', 'webm'].map(ext => {
    const s = document.createElement('source');
    s.src = `${base}.${ext}`; s.type = `video/${ext}`;
    return s;
  });
  // One controller per <video>: native controls without script; with script a pause / play button, play only while on
  // screen, never with reduced motion or Save-Data (then the poster stays until the button is used).
  function player(video) {
    const btn = document.querySelector(`.playbtn[data-for="${video.id}"]`);
    const lbl = btn && btn.querySelector('.lbl');
    const noun = (btn && btn.dataset.noun) || 'movie';
    let userPaused = false, onScreen = false;
    video.removeAttribute('controls');
    // phones get the square cut of a movie (its captions are drawn larger), chosen once at load, and only when its
    // poster is there: until the square cut exists, phones keep the wide movie
    if (video.dataset.square && matchMedia('(max-width: 600px)').matches) {
      const base = video.dataset.square, probe = new Image();
      probe.onload = () => {
        const was = !video.paused;
        video.poster = base + '_poster.jpg';
        video.replaceChildren(...sources(base));
        video.load(); // restart source selection on the new children (errors of the removed ones are not seen)
        video.closest('.screen').classList.add('square');
        if (was) tryPlay();
      };
      probe.src = base + '_poster.jpg';
    }
    if (btn) btn.hidden = false;
    // a movie whose files are not there (yet): the screen stays, without a button that does nothing. Errors of the
    // <source> elements do not bubble, so listen in the capture phase.
    const absent = () => { if (btn) btn.hidden = true; video.closest('.screen').classList.add('missing'); };
    const missing = () => { if (video.networkState === HTMLMediaElement.NETWORK_NO_SOURCE) absent(); };
    video.addEventListener('error', missing, true);
    // the poster comes with the movie: without it (reduced motion never tries to play), say so at once
    if (video.poster) { const im = new Image(); im.onerror = absent; im.src = video.poster; }
    const sync = () => {
      if (!btn) return;
      const paused = video.paused;
      btn.dataset.state = paused ? 'paused' : 'playing';
      lbl.textContent = paused ? `Play the ${noun}` : `Pause the ${noun}`;
    };
    video.addEventListener('play', sync);
    video.addEventListener('pause', sync);
    const tryPlay = () => {
      if (!video.querySelector('source')) return;
      if (video.preload !== 'auto') video.preload = 'auto';
      const p = video.play();
      if (p && p.catch) p.catch(() => { sync(); missing(); });
    };
    if (btn) btn.addEventListener('click', () => {
      if (video.paused) { userPaused = false; tryPlay(); } else { userPaused = true; video.pause(); }
    });
    const io = new IntersectionObserver(es => {
      for (const e of es) {
        onScreen = e.isIntersecting && e.intersectionRatio >= 0.35;
        if (onScreen && motionOK() && !userPaused) tryPlay();
        else if (!onScreen && !video.paused) video.pause();
      }
    }, { threshold: 0.35 });
    io.observe(video);
    // reduced motion switched on while the page is open: stop what plays by itself
    reduce.addEventListener('change', () => { if (!motionOK() && !video.paused) video.pause(); });
    sync();
    return {
      // replace the sources (the reel); keeps the play state the reader chose
      swap(base) {
        const wasPlaying = !video.paused;
        video.pause();
        video.poster = base + '.jpg';
        video.replaceChildren(...sources(base));
        const play = (wasPlaying || (onScreen && motionOK())) && !userPaused;
        video.preload = play ? 'auto' : 'none'; // a paused reel does not download the next loop
        video.load();
        if (play) tryPlay(); else sync();
      },
    };
  }

  // ---- the reel: tabs (arrow keys move, Enter or Space plays the part) ----
  function reel(ctl) {
    const list = document.querySelector('#reel [role="tablist"]');
    const stage = document.getElementById('stage');
    if (!list || !stage) return;
    const tabs = [...list.querySelectorAll('[role="tab"]')];
    // vertical list beside the stage on wide screens, a row of chips under it on narrow ones
    const narrow = matchMedia('(max-width: 900px)');
    const orient = () => list.setAttribute('aria-orientation', narrow.matches ? 'horizontal' : 'vertical');
    orient(); narrow.addEventListener('change', orient);
    const caps = [...stage.querySelectorAll('[data-cap]')];
    const select = tab => {
      for (const t of tabs) {
        const on = t === tab;
        t.setAttribute('aria-selected', String(on));
        t.tabIndex = on ? 0 : -1;
      }
      const name = tab.dataset.loop;
      for (const c of caps) c.hidden = c.dataset.cap !== name;
      stage.setAttribute('aria-labelledby', tab.id);
      ctl.swap(tab.dataset.src || `assets/release/reel/${name}`); // data-src: a launch movie in place of a reel loop
    };
    tabs.forEach(t => t.addEventListener('click', () => { if (t.getAttribute('aria-selected') !== 'true') select(t); }));
    list.addEventListener('keydown', e => {
      const i = tabs.indexOf(document.activeElement);
      if (i < 0) return;
      const keys = narrow.matches ? { ArrowRight: i + 1, ArrowLeft: i - 1 } : { ArrowDown: i + 1, ArrowUp: i - 1 };
      const n = { ...keys, Home: 0, End: tabs.length - 1 }[e.key];
      if (n === undefined) return;
      e.preventDefault();
      const to = tabs[(n + tabs.length) % tabs.length];
      to.focus(); to.scrollIntoView({ block: 'nearest', inline: 'nearest' });
    });
  }

  document.addEventListener('DOMContentLoaded', () => {
    const players = {};
    for (const v of document.querySelectorAll('video[id]')) players[v.id] = player(v);
    if (players['reel-video']) reel(players['reel-video']);
  });
})();
