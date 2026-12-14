// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The nodes a cluster job may run on (lanes.py hosts), with no DOM so node runs it too (tests/test_lane_hosts.py); the
// job form's Run on and the lane editor (compute.js) draw it:
//   parse(text)                         node names from typed text ("node1 node2", "node1,node2"), each once, in order
//   same(a, b)                          the same nodes, in any order
//   listing(summary, chosen)            the lane's surveyed nodes (lanes.survey_summary node_list) by kind of node:
//                                       [{label, nodes: [{host, n_gpus, memory_gb, down, state, on}]}], chosen nodes the
//                                       survey does not list in a group of their own ("Not in the survey")
//   value(lane, hosts)                  what a job form sends: undefined when it is the lane's own choice, else the list
//                                       ([]: any node, over a lane default)
//   problems(lane, hosts)               why the scheduler cannot be asked for them (lanes.host_flags' refusals)
//   choice(pick, hosts)                 the picker's value: {hosts} ([]: Any node), or {problem: NONE_TICKED} for "Only
//                                       these nodes" with none ticked (the form refuses it: sent, [] would mean any node)
//   warnings(lane, hosts, asked)        what to know: chosen nodes on the list of nodes left out (not asked for while
//                                       another chosen node is not: lanes.asked_hosts), down, with fewer GPUs than the
//                                       job asks for
//   text(hosts)                         "any node", "node07", "node07, node08"
(function (root, factory) {
  const M = factory();
  if (typeof module === 'object' && module.exports) module.exports = M; else root.CelerisNodePick = M;
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';
  const HOST = /^[A-Za-z0-9_.-]+$/;               // lanes.HOST_RE
  function parse(v) {
    const out = [];
    (Array.isArray(v) ? v : [v]).forEach(x => String(x == null ? '' : x).split(/[\s,]+/).forEach(h => { if (h && !out.includes(h)) out.push(h); }));
    return out;
  }
  const same = (a, b) => { const x = parse(a), y = parse(b); return x.length === y.length && x.every(h => y.includes(h)); };
  const nodesOf = lane => ((lane && lane.gpu_summary) || {}).node_list || [];
  function listing(summary, chosen) {
    const on = parse(chosen), groups = [], by = {};
    ((summary || {}).node_list || []).forEach(n => {
      if (!by[n.label]) { by[n.label] = {label: n.label, nodes: []}; groups.push(by[n.label]); }
      by[n.label].nodes.push(Object.assign({}, n, {on: on.includes(n.host)}));
    });
    const known = new Set(((summary || {}).node_list || []).map(n => n.host));
    const other = on.filter(h => !known.has(h));
    if (other.length) groups.push({label: 'Not in the survey', nodes: other.map(h => ({host: h, n_gpus: null, memory_gb: null, down: false, state: '', on: true}))});
    return groups;
  }
  function value(lane, hosts) {
    const h = parse(hosts);
    return same(h, (lane || {}).hosts || []) ? undefined : h;
  }
  const slurmLike = l => (l.kind === 'slurm' || l.kind === 'custom') && /SBATCH/.test(l.template || '#SBATCH');   // (lanes._slurm_like)
  function problems(lane, hosts) {
    const h = parse(hosts), l = lane || {}, out = [];
    if (!h.length) return out;
    const bad = h.filter(x => !HOST.test(x));
    if (bad.length) out.push(`${bad[0]} is not a node name (letters, digits and - _ .)`);
    if (/\{hosts(_sp)?\}/.test(l.template || '')) return out;      // the lane's own script places them
    if (l.kind === 'pbs' && h.length > 1) out.push('PBS takes one node by name: choose one node.');
    else if (l.kind === 'custom' && !slurmLike(l)) out.push('This cluster\'s submit script does not place nodes (no {hosts} in it): run on any node, or add {hosts} to the script.');
    else if (l.kind === 'pbs' && !/^[ \t]*#PBS[ \t]+-l[ \t]+select=/m.test(l.template || '')) out.push('PBS takes a node by name only in a select line, and this cluster\'s submit script has none: give it a script of its own with #PBS -l select=1:ncpus={cpus}:ngpus={gpus} (or {hosts}), or run on any node.');
    else if (slurmLike(l) && h.length > 1) {
      const known = new Set(nodesOf(l).filter(n => n.listed).map(n => n.host));   // (the scheduler's own names only)
      const miss = h.filter(x => !known.has(x));
      if (!known.size) out.push('Several nodes on Slurm need the partition\'s node list from the scheduler: press Survey GPUs on Compute & storage, or choose one node.');
      else if (miss.length) out.push(`${miss.join(', ')} ${miss.length > 1 ? 'are' : 'is'} not in the partition's node list (the scheduler's, in the GPU survey): survey again, or choose nodes it lists.`);
    }
    return out;
  }
  const NONE_TICKED = 'Only these nodes: tick at least one node (or type its name), or choose Any node.';
  // what the picker's switch and ticks give: {hosts} ([]: any node), or {problem} for "Only these nodes" with none
  // ticked - never sent as [], which would mean any node
  const choice = (pick, hosts) => { const h = parse(hosts); return !pick ? {hosts: []} : h.length ? {hosts: h} : {problem: NONE_TICKED}; };
  function warnings(lane, hosts, asked) {
    const h = parse(hosts), l = lane || {}, out = [];
    if (!h.length) return out;
    const avoided = (l.avoid_hosts || []).map(x => x.host).filter(x => h.includes(x));
    const rest = h.filter(x => !avoided.includes(x)), them = avoided.length > 1 ? 'them' : 'it';
    if (avoided.length) out.push(`${avoided.join(', ')} ${avoided.length > 1 ? 'are' : 'is'} on this cluster's list of nodes left out (a job sat there without starting). `
      + (rest.length ? `The job does not ask for ${them}, only for ${rest.join(', ')}` : `The job asks for ${them} all the same, as no other node is chosen; should it sit there without starting again it fails`)
      + `; Use again on Compute & storage takes ${them} off the list.`);
    const nodes = nodesOf(l).filter(n => h.includes(n.host));
    const down = nodes.filter(n => n.down).map(n => n.host);
    if (down.length) out.push(`${down.join(', ')} ${down.length > 1 ? 'were' : 'was'} down or closed when the cluster was surveyed.`);
    const known = nodes.filter(n => n.n_gpus);
    if (asked > 0 && known.length === h.length && known.every(n => n.n_gpus < asked)) {
      const most = Math.max(...known.map(n => n.n_gpus));
      out.push(`No chosen node has ${asked} GPUs (the most is ${most}): the cluster would never start the job. Choose other nodes or ask for ${most} or fewer.`);
    }
    return out;
  }
  const text = hosts => { const h = parse(hosts); return h.length ? h.join(', ') : 'any node'; };
  return {parse, same, listing, value, problems, warnings, text, choice, NONE_TICKED};
});
