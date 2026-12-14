// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Command scripts in the Studio (docs/studio.md "Command scripts"): a text file of Studio commands,
// one per line, run line by line through the page's command line (each line logged '› line' and undone on its own;
// only Studio commands - the command line knows nothing else). Kept in the project's studio/ folder (celeris/
// studio_script.py: save script NAME -> studio/scripts/NAME.cxc), dropped on the window (.cxc, .txt: read in the
// browser), or the user's startup script (studio_startup.cxc in the Celeris folder) run when a scene gets its first model.
//   lines starting with # (and ' # ...' after a command, outside quotes) are comments; blank lines are skipped
//   wait / wait N        the movie module's (web/studiomovie.js): until the timed commands end / N frames
//   an error stops the script: '<name> line <n>: <message>'
//   run FILE | open FILE.cxc | save script NAME | save NAME.cxc | script list | show NAME | delete NAME | stop |
//   startup [show] | run | on | off | save | clear | add LINE | from NAME
//   S.parse(text, name) -> {name, lines: [{n, line}]}; S.stripComment(line); S.runScript(script, exec, opts) (pure:
//   tests/test_studio_scripts.py); S.sessionText(lines, when); S.keepInLog(line); S.register(CMD)
(function (root) {
  'use strict';
  const MAX_DEPTH = 4, MAX_LINES = 5000, MAX_BYTES = 256 * 1024;
  const SCRIPT = /\.(cxc|txt)$/i;

  // a line without its comment: '#' first, or ' # ...' (a '#' after white space with white space or nothing after it)
  // outside quotes - #1, #ff0000 and "a # b" are not comments
  function stripComment(line) {
    const s = String(line);
    if (/^\s*#/.test(s)) return '';
    let q = null;
    for (let i = 0; i < s.length; i++) {
      const c = s[i];
      if (q) { if (c === q) q = null; continue; }
      if (c === '"' || c === "'") { if (i === 0 || /\s/.test(s[i - 1])) q = c; continue; }
      if (c === '#' && i > 0 && /\s/.test(s[i - 1]) && (i + 1 === s.length || /\s/.test(s[i + 1]))) return s.slice(0, i).trimEnd();
    }
    return s;
  }
  function parse(text, name = 'script') {
    const t = String(text ?? '');
    if (t.length > MAX_BYTES) throw new Error(`${name}: a script of at most ${MAX_BYTES / 1024} kB`);
    const raw = t.replace(/\r\n?/g, '\n').split('\n');
    if (raw.length > MAX_LINES + 1) throw new Error(`${name}: a script of at most ${MAX_LINES} lines`);
    const lines = [];
    raw.forEach((l, i) => { const x = stripComment(l).trim(); if (x) lines.push({n: i + 1, line: x}); });
    return {name, lines};
  }

  // the scripts running now (names, outermost first): a script run from a script is nested - at most MAX_DEPTH deep,
  // and never one already running (a loop)
  const active = [];
  let stopAsked = 0;
  // script: parse()'s; exec(line, {name, n}) -> Promise (the command's message). Every line in turn; an error stops it
  // with the line's number. -> {name, ran, messages}
  async function runScript(script, exec, opts = {}) {
    const name = script.name;
    if (active.length >= MAX_DEPTH) throw new Error(`${name}: scripts run from scripts at most ${MAX_DEPTH} deep (${active.join(' → ')})`);
    if (opts.key && active.some(a => a.key === opts.key)) throw new Error(`${name}: already running (${active.map(a => a.name).join(' → ')} → ${name}): a script that runs itself`);
    const me = {name, key: opts.key || null, stop: stopAsked};
    active.push(me);
    const messages = [];
    try {
      for (const {n, line} of script.lines) {
        if (stopAsked !== me.stop) throw new Error(`${name} line ${n}: stopped (script stop)`);
        try { messages.push(await exec(line, {name, n})); }
        catch (e) {
          const m = String((e && e.message) || e);
          const err = new Error(`${name} line ${n}: ${m}`);
          err.scriptLine = n; err.scriptName = name; throw err;
        }
      }
    } finally { active.splice(active.indexOf(me), 1); }
    return {name, ran: script.lines.length, messages};
  }
  const running = () => active.map(a => a.name);
  function stop() { if (!active.length) return 'no script running'; const r = running(); stopAsked++; return `stopping ${r.join(' → ')} (before its next line)`; }

  // the session log as a script: the commands as run (typed, from the panels, the view's mouse lines), without the
  // lines a script ran (its run line stands for them) and the script commands themselves
  const keepInLog = line => !/^\s*(save\s+(script\b|\S+\.(cxc|txt)\b)|script\b|startup\b|run\s+startup\s*$)/i.test(String(line));
  // a command that runs a script file (run FILE, open FILE.cxc): when it ran to its end, the session's log keeps it in
  // place of the script's lines (run startup / startup run: their lines, as the startup script may change)
  const collapses = line => /^\s*(run\s+(?!startup\s*$)\S|open\s+.+\.(cxc|txt)"?\s*$)/i.test(String(line));
  // any command that runs a script (a movie records the script's lines, not this line: replayed it would run them twice)
  const runsScript = line => collapses(line) || /^\s*(run\s+startup|startup\s+run)\s*$/i.test(String(line));
  function sessionText(lines, when = '') {
    const body = lines.filter(keepInLog);
    return `# Celeris Studio command script${when ? ', saved ' + when : ''} from the session's log (${body.length} commands)\n` + body.join('\n') + '\n';
  }

  // ------------------------------------------------------------------ commands (web/studiocmd.js extend)
  // ctx (the page's; tests give their own): scriptRead(what) -> {name, path, text}; scriptExec(line, at) (one line as a
  // command - else CMD.run(line, ctx)); scriptSave(name, text) -> {path, lines}; scriptDelete(what); scripts() -> list;
  // sessionLog() -> [lines]; startup() -> {path, text, on}; startupSave({text?, on?}) -> the same
  function register(CMD) {
    if (!CMD || !CMD.extend || Object.hasOwn(CMD.COMMANDS, 'run')) return;      // (once)
    const need = (ctx, k) => { if (!ctx[k]) throw new Error('scripts need the Studio page (a project to read them from)'); return ctx[k]; };
    const execOf = ctx => (ctx.scriptExec ? (l, at) => ctx.scriptExec(l, at) : l => CMD.run(l, ctx));
    async function runFile(what, ctx) {
      const rec = await need(ctx, 'scriptRead')(what);
      const sc = parse(rec.text, rec.name || String(what));
      if (!sc.lines.length) return `${sc.name}: no commands`;
      const r = await runScript(sc, execOf(ctx), {key: rec.path || rec.name});
      return `${sc.name}: ${r.ran} command${r.ran === 1 ? '' : 's'} run`;
    }
    async function runStartup(ctx) {
      const st = await need(ctx, 'startup')();
      const sc = parse(st.text || '', 'startup');
      if (!sc.lines.length) return 'the startup script is empty (startup add LINE, startup save)';
      const r = await runScript(sc, execOf(ctx), {key: 'startup'});
      return `startup: ${r.ran} command${r.ran === 1 ? '' : 's'} run`;
    }
    const oneName = (args, cmd, usage) => { const w = args.join(' ').trim(); if (!w) throw new Error(`${cmd}: ${usage}`); return w; };
    CMD.extend('run', {usage: 'run <file> | run startup',
      help: 'Run a command script: a file of Studio commands, one a line (# starts a comment; wait waits for timed commands; an error stops it with the line\'s number) - a path in the project\'s studio/ folder (studio/scripts/demo.cxc) or a name in studio/scripts (demo); run startup runs the user\'s startup script. Only Studio commands run.',
      words: ctx => ['startup', ...((ctx && ctx.scripts && ctx.scripts()) || []).map(s => s.path)],
      run: async (args, ctx) => {
        const w = oneName(args, 'run', 'a script of the project (run studio/scripts/demo.cxc, run demo) or run startup');
        return w.toLowerCase() === 'startup' ? runStartup(ctx) : runFile(w, ctx);
      }});
    CMD.extend('open script', {of: 'open', claims: args => args.length === 1 && SCRIPT.test(String(args[0])),
      usage: 'open <script>.cxc | .txt', help: 'Run a command script (as run).', run: async (args, ctx) => runFile(args[0], ctx)});
    CMD.extend('save script', {of: 'save', claims: args => (String(args[0] || '').toLowerCase() === 'script' && args.length >= 2) || (args.length === 1 && SCRIPT.test(String(args[0]))),
      usage: 'save script <name> | save <name>.cxc',
      help: 'Save the session\'s log - the commands run so far, typed or from the panels, and the view\'s mouse moves - as a command script in the project (studio/scripts/<name>.cxc).',
      run: async (args, ctx) => {
        const name = String(args[0]).toLowerCase() === 'script' ? args.slice(1).join(' ').trim() : String(args[0]);
        const log = need(ctx, 'sessionLog')();
        if (!log.filter(keepInLog).length) throw new Error('save script: no commands run yet in this session');
        const d = await need(ctx, 'scriptSave')(name, sessionText(log, new Date().toISOString().slice(0, 16).replace('T', ' ')));
        return `saved ${d.path} (${d.lines} commands; run ${d.path} runs it)`;
      }});
    CMD.extend('script', {usage: 'script list | show <name> | delete <name> | stop',
      help: 'The command scripts of the project\'s studio/ folder: list them, show one\'s lines, delete one, or stop the scripts running (before their next line).',
      words: ['list', 'show', 'delete', 'stop'],
      run: async (args, ctx) => {
        const sub = String(args[0] || 'list').toLowerCase(), rest = args.slice(1);
        if (sub === 'stop') return stop();
        if (sub === 'list') { const L = (ctx.scripts && ctx.scripts()) || []; return L.length ? 'scripts: ' + L.map(s => s.path).join(', ') : 'no scripts in the project\'s studio/ folder (save script NAME)'; }
        const w = oneName(rest, `script ${sub}`, 'a script\'s name or path (script show demo)');
        if (sub === 'show') { const rec = await need(ctx, 'scriptRead')(w); const sc = parse(rec.text, rec.name); return `${rec.path}: ` + (sc.lines.map(l => l.line).join(' · ') || 'no commands'); }
        if (sub === 'delete') { await need(ctx, 'scriptDelete')(w); return `script ${w} deleted`; }
        throw new Error('script list | script show NAME | script delete NAME | script stop');
      }});
    CMD.extend('startup', {usage: 'startup [show] | run | on | off | save | clear | add <command> | from <script>',
      help: 'The user\'s startup script (studio_startup.cxc in the Celeris folder): run when a scene gets its first model - a default look for every structure. show its lines, run it now, turn it on or off, save the session\'s log as it, clear it, add a line, or copy a script of the project into it.',
      words: ['show', 'run', 'on', 'off', 'save', 'clear', 'add', 'from'],
      run: async (args, ctx) => {
        const sub = String(args[0] || 'show').toLowerCase(), rest = args.slice(1);
        const said = st => { const n = parse(st.text || '').lines.length; return `startup script ${st.on ? 'on' : 'off'}: ${n} command${n === 1 ? '' : 's'} (${st.path})`; };
        if (sub === 'show') { const st = await need(ctx, 'startup')(); const L = parse(st.text || '').lines; return said(st) + (L.length ? ': ' + L.map(l => l.line).join(' · ') : ''); }
        if (sub === 'run') return runStartup(ctx);
        if (sub === 'on' || sub === 'off') return said(await need(ctx, 'startupSave')({on: sub === 'on'}));
        if (sub === 'clear') return said(await need(ctx, 'startupSave')({text: ''}));
        if (sub === 'save') {
          const log = need(ctx, 'sessionLog')();
          if (!log.filter(keepInLog).length) throw new Error('startup save: no commands run yet in this session');
          return said(await need(ctx, 'startupSave')({text: sessionText(log, new Date().toISOString().slice(0, 16).replace('T', ' ')), on: true}));
        }
        if (sub === 'add') {
          // (a word that was quoted - spaces in it, or empty - is quoted again: label /A:1 text "Active site")
          const q = w => (w === '' || /\s/.test(w) ? (w.includes('"') ? `'${w}'` : `"${w}"`) : w);
          const line = rest.map(q).join(' ').trim(); if (!line) throw new Error('startup add: a command (startup add lighting soft)');
          const st = await need(ctx, 'startup')();
          const t = (st.text || '').replace(/\n*$/, '');
          return said(await need(ctx, 'startupSave')({text: (t ? t + '\n' : '# Celeris Studio startup script\n') + line + '\n', on: true}));
        }
        if (sub === 'from') {
          const rec = await need(ctx, 'scriptRead')(oneName(rest, 'startup from', 'a script of the project (startup from demo)'));
          return said(await need(ctx, 'startupSave')({text: rec.text, on: true}));
        }
        throw new Error('startup show | run | on | off | save | clear | add COMMAND | from SCRIPT');
      }});
  }

  const api = {parse, stripComment, runScript, running, stop, keepInLog, collapses, runsScript, sessionText, register, MAX_DEPTH, MAX_LINES, MAX_BYTES, SCRIPT};
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else { root.CelerisStudioScript = api; register(root.CelerisStudioCmd); }
})(typeof window !== 'undefined' ? window : globalThis);
