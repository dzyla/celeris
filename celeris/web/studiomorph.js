// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Morphs between conformations of one molecule in the Studio (docs/studio.md "Morphs"): the first model's atoms move through the conformations of the others, matched residue by residue
// (chains paired by sequence, residues by a global alignment - or by chain and number with same true), each later model
// superposed on the conformation before it by its core (the coreFraction of matched C-alphas that fit best: ChimeraX
// morph's rule), and the path between two conformations made by one of two methods:
//   linear     every atom on the straight line between its two places (Cartesian; bonds that turn shorten mid-way)
//   corkscrew  each residue's rigid motion - the least-squares fit of its backbone window (+- WINDOW residues) from one
//              conformation to the next - as a screw motion (Chasles: a turn about an axis with a shift along it, both
//              in proportion to the position), the atom's small deviation from that rigid motion added linearly, so a
//              helix or a domain that turns as a body keeps its shape and bond lengths, and endpoints are exact.
//              After ChimeraX morph's default corkscrew method (UCSF ChimeraX, Goddard et al. 2018 Protein Sci 27:14-25;
//              Pettersen et al. 2021 Protein Sci 30:70-82; rigid segments interpolated as screws after the Morph
//              Server, Krebs & Gerstein 2000 Nucleic Acids Res 28:1665-1675), here per residue window instead of found
//              rigid segments.
// Residues of the first model missing in a conformation (and residues found only in a later model) fade in and out about
// that conformation; atoms missing in a matched residue follow their residue's rigid motion.
//   M.plan(T, ranges, objects [k0, k1, ...], {method, same, core, align}) -> plan (pure: tests/test_studio_morph.py)
//   M.coords(plan, s) -> {xyz: Float64Array (the whole trace, the trace's units), alpha: Float32Array per residue
//                         (1 drawn, 0 hidden; the morphing model's and the extra residues'), hide: Uint8Array per residue}
//   M.stats(plan, frames) -> bond lengths along the path (the tests' check)
//   M.hook(engine): the scene's part (web/studioscene.js style(): spec.morph's position on the drawn atoms)
(function (root) {
  'use strict';
  const WINDOW = 2;                        // residues each side in a residue's rigid window (corkscrew)
  const BLEND = 2;                         // residues each side whose screws an atom's motion blends (corkscrew)
  const CORE = 0.5;                        // the share of matched C-alphas the superposition is fitted on (ChimeraX: 0.5)
  const METHODS = ['corkscrew', 'linear'];
  const BACKBONE = new Set(['N', 'CA', 'C', 'O', 'P', "C4'", "C1'", "O3'", "C3'"]);

  // ------------------------------------------------------------------ small linear algebra (row-major 3 x 3)
  const mulMV = (R, v) => [R[0] * v[0] + R[1] * v[1] + R[2] * v[2], R[3] * v[0] + R[4] * v[1] + R[5] * v[2], R[6] * v[0] + R[7] * v[1] + R[8] * v[2]];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const unit = a => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
  // the torsion a-b-c-d (radians, -pi..pi, IUPAC sign)
  function dihedral(a, b, c, d) {
    const b0 = sub(a, b), b1 = unit(sub(c, b)), b2 = sub(d, c);
    const v = sub(b0, b1.map(x => x * dot(b0, b1))), w = sub(b2, b1.map(x => x * dot(b2, b1)));
    return Math.atan2(dot(cross(b1, v), w), dot(v, w));
  }
  // a residue's frame from CA, N, C: e1 toward N, e3 normal to the N-CA-C plane
  function resFrame(ca, n, c) { const e1 = unit(sub(n, ca)), e3 = unit(cross(e1, sub(c, ca))); return [e1, cross(e3, e1), e3]; }
  // the atom d placed from a, b, c by its bond length l (c-d), angle th (b-c-d) and torsion ph (a-b-c-d): NeRF
  // (Parsons et al. 2005 J Comput Chem 26:1063-1068)
  function place(a, b, c, l, th, ph) {
    const bc = unit(sub(c, b)), n = unit(cross(sub(b, a), bc)), m = cross(n, bc);
    const x = -l * Math.cos(th), y = l * Math.sin(th) * Math.cos(ph), z = l * Math.sin(th) * Math.sin(ph);
    return [c[0] + x * bc[0] + y * m[0] + z * n[0], c[1] + x * bc[1] + y * m[1] + z * n[1], c[2] + x * bc[2] + y * m[2] + z * n[2]];
  }
  // the symmetric 4 x 4 matrix's eigenvector of the largest eigenvalue (Jacobi rotations)
  function topEigen4(A) {
    const a = A.map(r => r.slice()), V = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]];
    for (let sweep = 0; sweep < 50; sweep++) {
      let off = 0;
      for (let p = 0; p < 4; p++) for (let q = p + 1; q < 4; q++) off += a[p][q] * a[p][q];
      if (off < 1e-22) break;
      for (let p = 0; p < 4; p++) for (let q = p + 1; q < 4; q++) {
        if (Math.abs(a[p][q]) < 1e-300) continue;
        const th = (a[q][q] - a[p][p]) / (2 * a[p][q]), t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(th * th + 1));
        const c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (let k = 0; k < 4; k++) { const x = a[k][p], y = a[k][q]; a[k][p] = c * x - s * y; a[k][q] = s * x + c * y; }
        for (let k = 0; k < 4; k++) { const x = a[p][k], y = a[q][k]; a[p][k] = c * x - s * y; a[q][k] = s * x + c * y; }
        for (let k = 0; k < 4; k++) { const x = V[k][p], y = V[k][q]; V[k][p] = c * x - s * y; V[k][q] = s * x + c * y; }
      }
    }
    let best = 0; for (let k = 1; k < 4; k++) if (a[k][k] > a[best][best]) best = k;
    return [V[0][best], V[1][best], V[2][best], V[3][best]];
  }
  // the rotation R and shift t with R p + t closest to q (least squares, weights w; Horn's quaternion method, no
  // reflection): {R, t, rms}. Fewer than 3 points: the centroids' shift alone
  function kabsch(P, Q, w = null) {
    const n = P.length / 3;
    let W = 0; const cp = [0, 0, 0], cq = [0, 0, 0];
    for (let i = 0; i < n; i++) { const wi = w ? w[i] : 1; W += wi; for (let k = 0; k < 3; k++) { cp[k] += wi * P[3 * i + k]; cq[k] += wi * Q[3 * i + k]; } }
    if (!(W > 0)) return {R: [1, 0, 0, 0, 1, 0, 0, 0, 1], t: [0, 0, 0], rms: 0};
    for (let k = 0; k < 3; k++) { cp[k] /= W; cq[k] /= W; }
    if (n < 3) return {R: [1, 0, 0, 0, 1, 0, 0, 0, 1], t: [cq[0] - cp[0], cq[1] - cp[1], cq[2] - cp[2]], rms: 0};
    const S = [0, 0, 0, 0, 0, 0, 0, 0, 0];
    for (let i = 0; i < n; i++) {
      const wi = w ? w[i] : 1, p = [P[3 * i] - cp[0], P[3 * i + 1] - cp[1], P[3 * i + 2] - cp[2]], q = [Q[3 * i] - cq[0], Q[3 * i + 1] - cq[1], Q[3 * i + 2] - cq[2]];
      for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) S[3 * a + b] += wi * p[a] * q[b];
    }
    const [xx, xy, xz, yx, yy, yz, zx, zy, zz] = S;
    const N = [[xx + yy + zz, yz - zy, zx - xz, xy - yx], [yz - zy, xx - yy - zz, xy + yx, zx + xz],
      [zx - xz, xy + yx, -xx + yy - zz, yz + zy], [xy - yx, zx + xz, yz + zy, -xx - yy + zz]];
    const [q0, q1, q2, q3] = topEigen4(N);
    const R = [q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3, 2 * (q1 * q2 - q0 * q3), 2 * (q1 * q3 + q0 * q2),
      2 * (q1 * q2 + q0 * q3), q0 * q0 - q1 * q1 + q2 * q2 - q3 * q3, 2 * (q2 * q3 - q0 * q1),
      2 * (q1 * q3 - q0 * q2), 2 * (q2 * q3 + q0 * q1), q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3];
    const Rc = mulMV(R, cp), t = [cq[0] - Rc[0], cq[1] - Rc[1], cq[2] - Rc[2]];
    let e = 0;
    for (let i = 0; i < n; i++) { const x = mulMV(R, [P[3 * i], P[3 * i + 1], P[3 * i + 2]]); e += (w ? w[i] : 1) * ((x[0] + t[0] - Q[3 * i]) ** 2 + (x[1] + t[1] - Q[3 * i + 1]) ** 2 + (x[2] + t[2] - Q[3 * i + 2]) ** 2); }
    return {R, t, rms: Math.sqrt(e / W)};
  }
  // a rigid motion (R, t) as a screw: axis u (unit), angle th (0..pi), a point c on the axis, the shift d along it;
  // th ~ 0: a shift alone (u = 0)
  function screwOf(R, t) {
    const tr = R[0] + R[4] + R[8], th = Math.acos(Math.max(-1, Math.min(1, (tr - 1) / 2)));
    if (th < 1e-7) return {th: 0, u: [0, 0, 0], c: [0, 0, 0], d: 0, t: t.slice()};
    let u;
    if (th < Math.PI - 1e-4) {
      const s = 2 * Math.sin(th);
      u = [(R[7] - R[5]) / s, (R[2] - R[6]) / s, (R[3] - R[1]) / s];
    } else {                                    // (a half turn: the axis from R + I's largest column)
      const B = [R[0] + 1, R[1], R[2], R[3], R[4] + 1, R[5], R[6], R[7], R[8] + 1];
      const cols = [0, 1, 2].map(j => [B[j], B[3 + j], B[6 + j]]), j = [0, 1, 2].reduce((m, k) => (dot(cols[k], cols[k]) > dot(cols[m], cols[m]) ? k : m), 0);
      u = cols[j];
    }
    const l = Math.hypot(...u); u = u.map(x => x / l);
    const d = dot(t, u), tp = [t[0] - d * u[0], t[1] - d * u[1], t[2] - d * u[2]], ut = cross(u, tp), ct = 1 / Math.tan(th / 2);
    const c = [0.5 * (tp[0] + ct * ut[0]), 0.5 * (tp[1] + ct * ut[1]), 0.5 * (tp[2] + ct * ut[2])];
    return {th, u, c, d, t: t.slice()};
  }
  // the screw's rotation by a share s of its angle (Rodrigues) as a row-major matrix
  function rotAbout(u, a) {
    const c = Math.cos(a), s = Math.sin(a), C = 1 - c, [x, y, z] = u;
    return [c + x * x * C, x * y * C - z * s, x * z * C + y * s, y * x * C + z * s, c + y * y * C, y * z * C - x * s, z * x * C - y * s, z * y * C + x * s, c + z * z * C];
  }
  // the point p moved by a share s of the screw
  function screwAt(sc, s, p, out, o) {
    if (!sc.th) { out[o] = p[0] + s * sc.t[0]; out[o + 1] = p[1] + s * sc.t[1]; out[o + 2] = p[2] + s * sc.t[2]; return; }
    const R = sc.Rs || rotAbout(sc.u, s * sc.th), c = sc.c, q = [p[0] - c[0], p[1] - c[1], p[2] - c[2]], r = mulMV(R, q), k = s * sc.d;
    out[o] = r[0] + c[0] + k * sc.u[0]; out[o + 1] = r[1] + c[1] + k * sc.u[1]; out[o + 2] = r[2] + c[2] + k * sc.u[2];
  }

  // side chains kept out of each other (corkscrew): a torsion turned the shorter way can sweep a long side chain (Lys,
  // Arg) through the backbone or its neighbours. Heavy atoms past CB closer than CLASH to a heavy atom of another
  // residue are pushed apart, in proportion to sin(pi u) (nothing at the conformations themselves), and their bonds
  // to the side chain's parents put back at length, a few rounds (4AKE -> 1AKE chain A: pairs closer than 2.2 A on
  // the worst frame 16 -> see tests/test_studio_morph.py)
  const CLASH = 2.6, RELAX_ROUNDS = 6, RELAX_MAX = 60000;     // (larger models: no relaxation - its cost per frame)
  function relax(p, st, X, o0, u) {
    const e = Math.sin(Math.PI * u); if (e < 1e-3 || !st.side) return;
    const mov = p.movable, bonds = st.sideBonds, heavy = p.heavy, resOf = p.resOfLocal, h = CLASH;
    const pt = k => o0 + 3 * k;
    for (let round = 0; round < RELAX_ROUNDS; round++) {
      const grid = new Map(), key = (x, y, z) => ((x * 73856093) ^ (y * 19349663) ^ (z * 83492791)) | 0;
      for (const k of heavy) { const i = pt(k), c = key(Math.floor(X[i] / h), Math.floor(X[i + 1] / h), Math.floor(X[i + 2] / h)); let L = grid.get(c); if (!L) grid.set(c, L = []); L.push(k); }
      let moved = 0;
      for (const k of mov) {
        const i = pt(k), cx = Math.floor(X[i] / h), cy = Math.floor(X[i + 1] / h), cz = Math.floor(X[i + 2] / h);
        for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) for (let c = -1; c <= 1; c++) {
          const L = grid.get(key(cx + a, cy + b, cz + c)); if (!L) continue;
          for (const j of L) {
            if (j === k || resOf[j] === resOf[k]) continue;
            const q = pt(j), dx = X[i] - X[q], dy = X[i + 1] - X[q + 1], dz = X[i + 2] - X[q + 2], d = Math.hypot(dx, dy, dz);
            if (d >= h || d < 1e-6) continue;
            const share = p.isMovable[j] ? 0.5 : 1, f = share * e * Math.min(0.3, h - d) / d;     // (at most 0.3 A a round)
            X[i] += f * dx; X[i + 1] += f * dy; X[i + 2] += f * dz; moved++;
            if (p.isMovable[j]) { X[q] -= f * dx; X[q + 1] -= f * dy; X[q + 2] -= f * dz; }
          }
        }
      }
      project(6);
      if (!moved) break;
    }
    project(20);                                   // (the bonds last: a push never leaves a ring stretched)
    function project(sweeps) {
      for (let sweep = 0; sweep < sweeps; sweep++) for (const [a, b, l0, l1, ma, mb] of bonds) {
        const want = (1 - u) * l0 + u * l1, i = pt(a), q = pt(b), dx = X[q] - X[i], dy = X[q + 1] - X[i + 1], dz = X[q + 2] - X[i + 2], dd = Math.hypot(dx, dy, dz) || 1;
        const f = (dd - want) / dd / ((ma ? 1 : 0) + (mb ? 1 : 0));
        if (ma) { X[i] += f * dx; X[i + 1] += f * dy; X[i + 2] += f * dz; }
        if (mb) { X[q] -= f * dx; X[q + 1] -= f * dy; X[q + 2] -= f * dz; }
      }
    }
  }

  // ------------------------------------------------------------------ sequences
  // a global alignment of two residue-name lists (Needleman-Wunsch: identical +2, other -1, gap -2) -> [[i, j], ...]
  function alignSeq(a, b) {
    const n = a.length, m = b.length;
    if (!n || !m) return [];
    const W = m + 1, F = new Float64Array((n + 1) * W), D = new Uint8Array((n + 1) * W);   // D: 0 diag, 1 up, 2 left
    for (let i = 1; i <= n; i++) { F[i * W] = -2 * i; D[i * W] = 1; }
    for (let j = 1; j <= m; j++) { F[j] = -2 * j; D[j] = 2; }
    for (let i = 1; i <= n; i++) for (let j = 1; j <= m; j++) {
      const d = F[(i - 1) * W + j - 1] + (a[i - 1] === b[j - 1] ? 2 : -1), u = F[(i - 1) * W + j] - 2, l = F[i * W + j - 1] - 2;
      if (d >= u && d >= l) { F[i * W + j] = d; D[i * W + j] = 0; } else if (u >= l) { F[i * W + j] = u; D[i * W + j] = 1; } else { F[i * W + j] = l; D[i * W + j] = 2; }
    }
    const out = [];
    for (let i = n, j = m; i > 0 || j > 0;) {
      const k = D[i * W + j];
      if (i > 0 && j > 0 && k === 0) { out.push([i - 1, j - 1]); i--; j--; } else if (i > 0 && (j === 0 || k === 1)) i--; else j--;
    }
    return out.reverse();
  }

  // ------------------------------------------------------------------ the models' residues
  // per object: its chains (polymer residues in order) and other residues; a residue = its atoms by name
  function modelOf(T, rg, only = null) {
    const R = T.residues, out = {res: [], chains: new Map(), other: []};
    const atoms = new Map(), every = new Map();      // (by name: the first of a name - an alternate location's
    for (let a = rg.atom0; a < rg.atom0 + rg.n_atoms; a++) {   // twin is moved with its residue, not matched)
      const r = T.res[a]; let m = atoms.get(r);
      if (!m) { atoms.set(r, m = new Map()); every.set(r, []); }
      every.get(r).push(a);
      const nm = String((T.name && T.name[a]) || '').trim() || '#' + a;
      if (!m.has(nm)) m.set(nm, a);
    }
    for (let r = rg.res0; r < rg.res0 + rg.n_res; r++) {
      const m = atoms.get(r) || new Map(), poly = m.has('CA') || m.has("C4'") || m.has('P');
      const e = {r, chain: String(R.chain0 ? R.chain0[r] : R.chain[r]), num: R.num[r], name: String(R.name[r] || ''), atoms: m, list: every.get(r) || [], poly};
      if (only && !only.includes(e.chain)) continue;          // (morph #1/A #2/A: the other chains stay as they are)
      out.res.push(e);
      if (poly) { if (!out.chains.has(e.chain)) out.chains.set(e.chain, []); out.chains.get(e.chain).push(e); } else out.other.push(e);
    }
    return out;
  }
  // the residues of model A matched in model B: [[resA, resB], ...] and the chains paired [[a, b, identity]]
  function matchResidues(A, B, same) {
    const pairs = [], chains = [];
    if (same) {
      const key = e => e.chain + '|' + e.num, idx = new Map(B.res.map(e => [key(e), e]));
      for (const e of A.res) { const f = idx.get(key(e)); if (f && (f.name === e.name || e.poly)) pairs.push([e, f]); }
      for (const c of A.chains.keys()) if (B.chains.has(c)) chains.push([c, c, null]);
      return {pairs, chains};
    }
    // chains: each of A's with the free chain of B its alignment matches best (identity over the shorter), greedy
    const cand = [];
    for (const [ca, la] of A.chains) for (const [cb, lb] of B.chains) {
      const al = alignSeq(la.map(e => e.name), lb.map(e => e.name)), id = al.filter(([i, j]) => la[i].name === lb[j].name).length;
      cand.push({ca, cb, al, id: id / Math.max(1, Math.min(la.length, lb.length)), n: id});
    }
    cand.sort((x, y) => y.id - x.id || y.n - x.n || (x.ca === x.cb ? -1 : 0) - (y.ca === y.cb ? -1 : 0));
    const ua = new Set(), ub = new Set();
    for (const c of cand) {
      if (ua.has(c.ca) || ub.has(c.cb) || c.id < 0.2) continue;
      ua.add(c.ca); ub.add(c.cb); chains.push([c.ca, c.cb, +c.id.toFixed(4)]);
      const la = A.chains.get(c.ca), lb = B.chains.get(c.cb);
      for (const [i, j] of c.al) pairs.push([la[i], lb[j]]);
    }
    // other residues (ligands, ions): the same name in a paired chain (or the same chain id) with the same number
    const cm = new Map(chains.map(([a, b]) => [a, b]));
    const okey = e => e.name + '|' + e.num, idx = new Map();
    for (const f of B.other) idx.set(f.chain + '|' + okey(f), f);
    for (const e of A.other) { const f = idx.get((cm.get(e.chain) || e.chain) + '|' + okey(e)); if (f) pairs.push([e, f]); }
    return {pairs, chains};
  }

  // atoms whose names two depositions may give either way round (the side chain's symmetric pairs): swapped in the
  // later conformation where the swap puts them nearer their places in the one before (the residue's own frame: its
  // N, CA, C, CB fitted), so a carboxylate or a ring does not turn through itself on the way (Glu 70 of 4AKE / 1AKE)
  const SYMMETRIC = {GLU: [['OE1', 'OE2']], ASP: [['OD1', 'OD2']], PHE: [['CD1', 'CD2'], ['CE1', 'CE2']],
    TYR: [['CD1', 'CD2'], ['CE1', 'CE2']], ARG: [['NH1', 'NH2']]};
  function swapSymmetric(pairs, a0, P, Q, has) {
    for (const [e] of pairs) {
      const sw = (SYMMETRIC[e.name] || []).concat(e.atoms.has('OXT') ? [['O', 'OXT']] : []); if (!sw.length) continue;
      const frame = ['N', 'CA', 'C', 'CB'].map(n => e.atoms.get(n)).filter(a => a != null && has[a - a0]).map(a => a - a0);
      if (frame.length < 3) continue;
      const Pf = new Float64Array(3 * frame.length), Qf = new Float64Array(3 * frame.length);
      frame.forEach((a, j) => { for (let c = 0; c < 3; c++) { Pf[3 * j + c] = P[3 * a + c]; Qf[3 * j + c] = Q[3 * a + c]; } });
      const F = kabsch(Qf, Pf), at = a => { const v = mulMV(F.R, [Q[3 * a], Q[3 * a + 1], Q[3 * a + 2]]); return [v[0] + F.t[0], v[1] + F.t[1], v[2] + F.t[2]]; };
      const d2 = (a, b) => { const q = at(b); return (P[3 * a] - q[0]) ** 2 + (P[3 * a + 1] - q[1]) ** 2 + (P[3 * a + 2] - q[2]) ** 2; };
      for (const [n1, n2] of sw) {
        let x = e.atoms.get(n1), y = e.atoms.get(n2);
        if (x == null || y == null || !has[x - a0] || !has[y - a0]) continue;
        x -= a0; y -= a0;
        if (d2(x, y) + d2(y, x) < d2(x, x) + d2(y, y)) for (let c = 0; c < 3; c++) { const t = Q[3 * x + c]; Q[3 * x + c] = Q[3 * y + c]; Q[3 * y + c] = t; }
      }
    }
  }

  // ------------------------------------------------------------------ the plan
  // T: the joined trace (xyz in the trace's units - the frame's voxels, one scale on every axis), ranges: per object
  // {atom0, n_atoms, res0, n_res} (studio.py join_traces), objs: object indices (0-based) of the conformations in order
  // o.states: per conformation null or a state of a multi-model object (morph #1.1 #1.5: one object at two states);
  // o.stateXyz(k, s): that object's atoms at state s (its trace slice, the trace's units)
  function plan(T, ranges, objs, o = {}) {
    const method = o.method || 'corkscrew';
    if (!METHODS.includes(method)) throw new Error(`morph: method ${method}: ${METHODS.join(' or ')}`);
    if (!objs || objs.length < 2) throw new Error('morph: two models or more');
    for (const k of objs) if (!ranges[k]) throw new Error(`morph: #${k + 1} is not a model of the scene`);
    const sts = o.states || objs.map(() => null);
    if (new Set(objs.map((k, i) => k + '.' + (sts[i] || 0))).size !== objs.length) throw new Error('morph: each model (or state) once');
    const core = o.core == null ? CORE : +o.core, align = o.align !== false, same = !!o.same;
    const base = Float64Array.from(o.original || T.xyz);              // (the drawn coordinates as resolved)
    // conformation i's coordinates: the drawn ones, its object's atoms at its state when it names one
    const confXyz = i => {
      if (sts[i] == null) return base;
      const X = o.stateXyz ? o.stateXyz(objs[i], sts[i]) : null, rg = ranges[objs[i]];
      if (!X || X.length !== 3 * rg.n_atoms) throw new Error(`morph: #${objs[i] + 1} has no state ${sts[i]}`);
      const out = Float64Array.from(base); out.set(X, 3 * rg.atom0); return out;
    };
    const X0 = confXyz(0);
    const only = o.chains || [];
    const M = objs.map((k, i) => modelOf(T, ranges[k], only[i] && only[i].length ? only[i] : null)), A = M[0], rgA = ranges[objs[0]];
    if (!A.res.length) throw new Error(`morph: #${objs[0] + 1} has no residues${only[0] ? ' in chain ' + only[0].join(', ') : ''}`);
    const nA = rgA.n_atoms, a0 = rgA.atom0;
    // A's residues: their atoms (local indices), polymer windows
    const resA = A.res, nRes = resA.length, local = new Map(resA.map((e, i) => [e.r, i]));
    const resAtoms = resA.map(e => e.list.map(a => a - a0));
    const chainPos = new Map(); for (const [c, l] of A.chains) l.forEach((e, i) => chainPos.set(e.r, [c, i]));
    // the window of each residue (local atom indices): backbone atoms of the residues within WINDOW along its chain;
    // a residue off the chains: its own atoms
    const windows = resA.map((e, i) => {
      const cp = chainPos.get(e.r);
      if (!cp) return resAtoms[i];
      const L = A.chains.get(cp[0]), out = [];
      for (let k = Math.max(0, cp[1] - WINDOW); k <= Math.min(L.length - 1, cp[1] + WINDOW); k++)
        for (const [nm, a] of L[k].atoms) if (BACKBONE.has(nm)) out.push(a - a0);
      return out.length >= 3 ? out : resAtoms[i];
    });
    // the side chains (corkscrew): each atom past CB of a protein residue as a bond length, angle and torsion from
    // three atoms nearer the backbone (a tree from CA over the residue's bonds - the trace's, else < 1.95 A in the
    // first conformation), so a side chain that turns between rotamers turns about its bonds instead of passing
    // through itself (the torsion the shorter way round; lengths and angles in proportion)
    const bonded = new Map();
    const bondList = o.bonds || T.bonds || [];
    for (let i = 0; i + 1 < bondList.length; i += 2) {
      const a = bondList[i] - a0, b = bondList[i + 1] - a0; if (a < 0 || b < 0 || a >= nA || b >= nA) continue;
      if (!bonded.has(a)) bonded.set(a, []); if (!bonded.has(b)) bonded.set(b, []); bonded.get(a).push(b); bonded.get(b).push(a);
    }
    const trees = resA.map((e, i) => {
      const ca = e.atoms.get('CA'), cb = e.atoms.get('CB'), n = e.atoms.get('N'), c0 = e.atoms.get('C');
      if (ca == null || n == null) return null;
      // (a chain's last residue - or one before a break - has no peptide plane after it: its O and OXT turn about CA-C)
      const cp = chainPos.get(e.r), Lc = cp && A.chains.get(cp[0]), nx = Lc && Lc[cp[1] + 1], nca = nx && nx.atoms.get('CA');
      const ends = nca == null || Math.hypot(X0[3 * nca] - X0[3 * ca], X0[3 * nca + 1] - X0[3 * ca + 1], X0[3 * nca + 2] - X0[3 * ca + 2]) > 4.3;
      const pv = Lc && Lc[cp[1] - 1], pca = pv && pv.atoms.get('CA'), pc = pv && pv.atoms.get('C');
      const starts = pca == null || Math.hypot(X0[3 * pca] - X0[3 * ca], X0[3 * pca + 1] - X0[3 * ca + 1], X0[3 * pca + 2] - X0[3 * ca + 2]) > 4.3;
      const nn = nx && nx.atoms.get('N'), term = [];
      // (the ends' own backbone atoms on their C-alpha, which the chain's lengths moved: N of a first residue from the
      // next N, C of a last one from the C before)
      if (starts && !ends && c0 != null && nn != null) term.push([n - a0, ca - a0, c0 - a0, nn - a0]);
      if (ends && !starts && c0 != null && pc != null) term.push([c0 - a0, ca - a0, n - a0, pc - a0]);
      if (ends && c0 != null) for (const nm of ['O', 'OXT']) { const a = e.atoms.get(nm); if (a != null) term.push([a - a0, c0 - a0, ca - a0, n - a0]); }
      if (cb == null) return term.length ? term : null;
      // (proline's ring closes on N: its atoms kept in the residue's N, CA, C frame, which a ring's pucker barely changes)
      if (e.name === 'PRO' && c0 != null) {
        const ids = ['CB', 'CG', 'CD'].map(nm => e.atoms.get(nm));
        const ring = ids.filter(a => a != null).map(a => [a - a0, ca - a0, n - a0, c0 - a0, 'frame']);
        // (then the ring's bonds held at their lengths: CA-CB-CG-CD-N, the backbone atoms fixed)
        const chain = [ca, ...ids, n];
        if (ids.every(a => a != null)) ring.push([chain.map(a => a - a0), null, null, null, 'ring']);
        return term.concat(ring);
      }
      const mine = new Set(resAtoms[i]), L = x => mine.has(x);
      const nb = x => {
        const b = bonded.get(x); if (b && b.length) return b.filter(L);
        return resAtoms[i].filter(y => y !== x && Math.hypot(X0[3 * (a0 + x)] - X0[3 * (a0 + y)], X0[3 * (a0 + x) + 1] - X0[3 * (a0 + y) + 1], X0[3 * (a0 + x) + 2] - X0[3 * (a0 + y) + 2]) < 1.95);
      };
      const c = e.atoms.get('C');
      const parent = new Map([[cb - a0, ca - a0], [ca - a0, n - a0]]), out = term.concat(c != null ? [[cb - a0, ca - a0, n - a0, c - a0]] : []), seen = new Set([n - a0, ca - a0, cb - a0]);
      for (const [nm, a] of e.atoms) if (BACKBONE.has(nm)) seen.add(a - a0);
      const queue = [cb - a0];
      while (queue.length) {
        const x = queue.shift();
        for (const y of nb(x)) {
          if (seen.has(y)) continue; seen.add(y);
          const g = parent.get(x), h = parent.get(g);
          if (g == null || h == null) continue;
          parent.set(y, x); out.push([y, x, g, h]); queue.push(y);
        }
      }
      return out.length ? out : null;
    });
    const internal = (X, [d, c, b, a, kind]) => {
      const v = k => [X[3 * k], X[3 * k + 1], X[3 * k + 2]];
      if (kind === 'frame') { const F = resFrame(v(c), v(b), v(a)), q = sub(v(d), v(c)); return [dot(q, F[0]), dot(q, F[1]), dot(q, F[2])]; }
      if (kind === 'ring') return d.slice(1).map((k, j) => Math.hypot(...sub(v(k), v(d[j]))));
      const D = v(d), Cc = v(c), B = v(b), A0 = v(a);
      const l = Math.hypot(D[0] - Cc[0], D[1] - Cc[1], D[2] - Cc[2]);
      const u1 = [B[0] - Cc[0], B[1] - Cc[1], B[2] - Cc[2]], u2 = [D[0] - Cc[0], D[1] - Cc[1], D[2] - Cc[2]];
      const ang = Math.acos(Math.max(-1, Math.min(1, dot(u1, u2) / (Math.hypot(...u1) * Math.hypot(...u2)))));
      return [l, ang, dihedral(A0, B, Cc, D)];
    };
    const sideTrees = (P, Q) => trees.map(tr => tr && tr.map(t => ({t, p: internal(P, t), q: internal(Q, t)})));
    // the peptide planes (corkscrew): CA(i), C(i), O(i), N(i+1), H(i+1), CA(i+1) of neighbours on a chain, drawn as a
    // rigid unit on the two C-alphas (their blended motion) turned about the CA-CA line by an angle from 0 to its
    // turn between the conformations (measured against the plane carried by its residue's screw), so a peptide that
    // flips turns about that line instead of folding up (4AKE -> 1AKE chain A: Leu 45 - Gly 46 turns ~150 degrees)
    const planes = [];
    for (const [, Lc] of A.chains) for (let k = 0; k + 1 < Lc.length; k++) {
      const e1 = Lc[k], e2 = Lc[k + 1], g = (e, n) => { const a = e.atoms.get(n); return a == null ? null : a - a0; };
      const ca1 = g(e1, 'CA'), c = g(e1, 'C'), o2 = g(e1, 'O'), n = g(e2, 'N'), ca2 = g(e2, 'CA');
      if ([ca1, c, n, ca2].some(x => x == null)) continue;
      const dd = Math.hypot(X0[3 * (a0 + ca1)] - X0[3 * (a0 + ca2)], X0[3 * (a0 + ca1) + 1] - X0[3 * (a0 + ca2) + 1], X0[3 * (a0 + ca1) + 2] - X0[3 * (a0 + ca2) + 2]);
      if (dd > 4.3) continue;                        // (a chain break)
      planes.push({ca1, ca2, first: [c, o2].filter(x => x != null), second: [n, g(e2, 'H')].filter(x => x != null), res: local.get(e1.r), c});
    }
    // (neighbouring C-alphas of a chain, peptide planes or not - a C-alpha trace too: their distances held, coords)
    const caPairs = [];
    for (const [, Lc] of A.chains) for (let k = 0; k + 1 < Lc.length; k++) {
      const a = Lc[k].atoms.get('CA'), b = Lc[k + 1].atoms.get('CA');
      if (a == null || b == null) continue;
      if (Math.hypot(X0[3 * a] - X0[3 * b], X0[3 * a + 1] - X0[3 * b + 1], X0[3 * a + 2] - X0[3 * b + 2]) <= 4.3) caPairs.push([a - a0, b - a0]);
    }
    const frameOf = (X, pl) => {
      const v = k => [X[3 * k], X[3 * k + 1], X[3 * k + 2]], A1 = v(pl.ca1), A2 = v(pl.ca2), e1 = unit(sub(A2, A1)), e3 = unit(cross(e1, sub(v(pl.c), A1))), e2 = cross(e3, e1);
      return {A1, A2, e1, e2, e3};
    };
    const localOf = (X, F, k, origin) => { const d = sub([X[3 * k], X[3 * k + 1], X[3 * k + 2]], origin); return [dot(d, F.e1), dot(d, F.e2), dot(d, F.e3)]; };
    const planeStage = (P, Q, screws) => planes.map(pl => {
      const FP = frameOf(P, pl), FQ = frameOf(Q, pl), sc = screws[pl.res];
      const nr = sc.th ? mulMV(sc.R, FP.e3) : FP.e3, pr = unit(sub(nr, FQ.e1.map(x => x * dot(nr, FQ.e1))));
      const phi = Math.atan2(dot(cross(pr, FQ.e3), FQ.e1), dot(pr, FQ.e3));
      const ks = pl.first.concat(pl.second), dP = Math.hypot(...sub(FP.A2, FP.A1)), dQ = Math.hypot(...sub(FQ.A2, FQ.A1));
      return {pl, phi, n0: FP.e3, dP, dQ, lp: ks.map(k => localOf(P, FP, k, FP.A1)), lq: ks.map(k => localOf(Q, FQ, k, FQ.A1))};
    });
    // each atom's motion (corkscrew): a blend of the screws of the residues about it along the chain (triangular
    // weights over +- BLEND residues from the atom's place - N a third of a residue before its CA, C a third after),
    // each screw carrying the atom exactly from one conformation to the next, so the blend does too and bonds
    // between neighbouring residues - which take nearly the same blend - keep their lengths (4AKE -> 1AKE chain A:
    // a residue's own screw alone compressed peptide bonds to half their length mid-way)
    const SHIFT = {N: -1 / 3, C: 1 / 3, O: 0.4, OXT: 0.4, P: -0.4, "O3'": 0.4};
    const blend = resA.map((e, i) => {
      const cp = chainPos.get(e.r), out = new Map();
      for (const a of e.list) {
        const nm = String((T.name && T.name[a]) || '').trim();
        if (!cp) { out.set(a - a0, [[i, 1]]); continue; }
        const L = A.chains.get(cp[0]), x = cp[1] + (SHIFT[nm] || 0), list = [];
        let W = 0;
        for (let k = Math.max(0, Math.floor(x - BLEND)); k <= Math.min(L.length - 1, Math.ceil(x + BLEND)); k++) {
          const wk = Math.max(0, 1 - Math.abs(k - x) / (BLEND + 0.5)); if (wk <= 0) continue;
          list.push([local.get(L[k].r), wk]); W += wk;
        }
        out.set(a - a0, list.map(([j, wk]) => [j, wk / W]));
      }
      return out;
    });

    // the conformations of A's atoms (C[0] = A as drawn), what each later model matched, its extra residues
    const C = [X0.slice(3 * a0, 3 * (a0 + nA))], present = [new Uint8Array(nRes).fill(1)], extras = [], matchInfo = [];
    for (let k = 1; k < M.length; k++) {
      const B = M[k], {pairs, chains} = matchResidues(A, B, same), prev = C[k - 1], Xk = sts[k] == null && objs[k] !== objs[0] ? X0 : confXyz(k);
      const self = objs[k] === objs[0];             // (the first model at another state: the same atoms, no extras)
      const has = new Uint8Array(nA), Q = Float64Array.from(prev), pres = new Uint8Array(nRes);   // (atoms off the morph's chains: where they were)
      const matchedB = new Set();
      for (const [e, f] of pairs) {
        matchedB.add(f.r); pres[local.get(e.r)] = 1;
        for (const [nm, a] of e.atoms) { const b = f.atoms.get(nm); if (b == null) continue; has[a - a0] = 1; Q[3 * (a - a0)] = Xk[3 * b]; Q[3 * (a - a0) + 1] = Xk[3 * b + 1]; Q[3 * (a - a0) + 2] = Xk[3 * b + 2]; }
      }
      const nMatched = has.reduce((s, v) => s + v, 0);
      if (nMatched < 3) throw new Error(`morph: #${objs[k] + 1} has no residues in common with #${objs[0] + 1} (${nMatched} atoms matched)`);
      // the superposition on the conformation before: on the core of matched C-alphas (iteratively the share `core`
      // that fit best), all matched atoms when there are no C-alphas
      let S = {R: [1, 0, 0, 0, 1, 0, 0, 0, 1], t: [0, 0, 0], rms: 0}, coreRms = null;
      if (align) {
        let idx = []; for (const e of resA) { const a = e.atoms.get('CA') ?? e.atoms.get("C4'"); if (a != null && has[a - a0]) idx.push(a - a0); }
        if (idx.length < 3) idx = [...has.keys()].filter(i => has[i]);
        const pick = list => { const P = new Float64Array(3 * list.length), Qs = new Float64Array(3 * list.length);
          list.forEach((i, j) => { for (let c = 0; c < 3; c++) { P[3 * j + c] = Q[3 * i + c]; Qs[3 * j + c] = prev[3 * i + c]; } }); return [P, Qs]; };
        let use = idx;
        for (let it = 0; it < 6; it++) {
          const [P, Qs] = pick(use); S = kabsch(P, Qs);
          if (core >= 1) break;
          const dev = idx.map(i => { const x = mulMV(S.R, [Q[3 * i], Q[3 * i + 1], Q[3 * i + 2]]); return [(x[0] + S.t[0] - prev[3 * i]) ** 2 + (x[1] + S.t[1] - prev[3 * i + 1]) ** 2 + (x[2] + S.t[2] - prev[3 * i + 2]) ** 2, i]; });
          dev.sort((p, q) => p[0] - q[0]);
          const next = dev.slice(0, Math.max(3, Math.round(core * dev.length))).map(x => x[1]).sort((p, q) => p - q);
          if (next.length === use.length && next.every((v, j) => v === use[j])) break;
          use = next;
        }
        coreRms = S.rms;
      }
      const moveS = (x, y, z) => { const v = mulMV(S.R, [x, y, z]); return [v[0] + S.t[0], v[1] + S.t[1], v[2] + S.t[2]]; };
      for (let i = 0; i < nA; i++) if (has[i]) { const v = moveS(Q[3 * i], Q[3 * i + 1], Q[3 * i + 2]); Q[3 * i] = v[0]; Q[3 * i + 1] = v[1]; Q[3 * i + 2] = v[2]; }
      swapSymmetric(pairs, a0, prev, Q, has);
      // atoms with no place in this conformation: moved by their residue's rigid fit (its matched atoms), else by the
      // nearest residue along the chain that has one
      const fitOf = new Array(nRes).fill(null);
      const fitFor = i => {
        const w = windows[i].filter(a => has[a]), use = w.length >= 3 ? w : resAtoms[i].filter(a => has[a]);
        if (use.length < 1) return null;
        const P = new Float64Array(3 * use.length), Qs = new Float64Array(3 * use.length);
        use.forEach((a, j) => { for (let c = 0; c < 3; c++) { P[3 * j + c] = prev[3 * a + c]; Qs[3 * j + c] = Q[3 * a + c]; } });
        return kabsch(P, Qs);
      };
      const order = resA.map((e, i) => i);
      for (const i of order) if (resAtoms[i].some(a => !has[a])) {
        let F = fitFor(i);
        if (!F) {                                    // (the nearest residue of the chain - or of the model - with a fit)
          const cp = chainPos.get(resA[i].r), L = cp ? A.chains.get(cp[0]).map(e => local.get(e.r)) : order, at = cp ? cp[1] : i;
          for (let d = 1; d < L.length && !F; d++) for (const j of [at - d, at + d]) if (j >= 0 && j < L.length && !F) { const g = fitOf[L[j]] || fitFor(L[j]); if (g) { fitOf[L[j]] = g; F = g; } }
        }
        fitOf[i] = F;
        for (const a of resAtoms[i]) if (!has[a]) {
          const v = F ? mulMV(F.R, [prev[3 * a], prev[3 * a + 1], prev[3 * a + 2]]) : [prev[3 * a], prev[3 * a + 1], prev[3 * a + 2]];
          if (F) { v[0] += F.t[0]; v[1] += F.t[1]; v[2] += F.t[2]; }
          Q[3 * a] = v[0]; Q[3 * a + 1] = v[1]; Q[3 * a + 2] = v[2];
        }
      }
      C.push(Q); present.push(pres);
      // model k's residues: each moved with a residue of A - its partner, or for one with no partner (an extra: shown
      // about this conformation, faded elsewhere) the matched residue next to it along its chain: x(s) = fit(that
      // residue's window at conformation k -> its window at s) x. (The matched ones are hidden, but a bond the trace
      // gives between them and an extra - a ligand in contact - stays short)
      const ex = [], partner = new Map(pairs.map(([e, g]) => [g.r, local.get(e.r)]));
      for (const f of self ? [] : B.res) {
        const L = B.chains.get(f.chain) || [], at = L.indexOf(f);
        let anchor = partner.has(f.r) ? partner.get(f.r) : null;
        for (let d = 1; d < Math.max(L.length, 1) && anchor == null; d++) for (const j of [at - d, at + d]) {
          if (anchor != null || j < 0 || j >= L.length || !matchedB.has(L[j].r)) continue;
          const pa = pairs.find(([, g]) => g === L[j]); if (pa) anchor = local.get(pa[0].r);
        }
        if (anchor == null) {                          // (off the chains, or no matched neighbour: the nearest matched C-alpha)
          let best = Infinity; const p = [...f.atoms.values()][0];
          for (const [e, g] of pairs) { const ca = g.atoms.get('CA') ?? [...g.atoms.values()][0]; const dd = (Xk[3 * ca] - Xk[3 * p]) ** 2 + (Xk[3 * ca + 1] - Xk[3 * p + 1]) ** 2 + (Xk[3 * ca + 2] - Xk[3 * p + 2]) ** 2; if (dd < best) { best = dd; anchor = local.get(e.r); } }
        }
        if (anchor == null) continue;
        const w = windows[anchor];
        // the anchor's window in model k's frame after the superposition (= C[k] there)
        const atoms = f.list.slice(), home = new Float64Array(3 * atoms.length);
        atoms.forEach((a, j) => { const v = moveS(Xk[3 * a], Xk[3 * a + 1], Xk[3 * a + 2]); home[3 * j] = v[0]; home[3 * j + 1] = v[1]; home[3 * j + 2] = v[2]; });
        ex.push({r: f.r, atoms, home, anchor, window: w, k, extra: !matchedB.has(f.r)});
      }
      extras.push(ex);
      matchInfo.push({object: objs[k], chains, residues: pres.reduce((s, v) => s + v, 0), atoms: nMatched, core_rms: coreRms});
    }
    // the side chains' moving atoms (past CB, not hydrogens) and every bond among a residue's atoms that touches one
    const isH = a => { const el = T.element && T.element[a0 + a]; return el ? /^H$|^D$/i.test(String(el).trim()) : /^H/.test(String((T.name && T.name[a0 + a]) || '')); };
    const movable = [], isMov = new Uint8Array(nA);
    trees.forEach(tr => tr && tr.forEach(t => { const nm = String(T.name[a0 + t[0]]).trim(); if (!t[4] && !BACKBONE.has(nm) && nm !== 'CB' && !isH(t[0])) { movable.push(t[0]); isMov[t[0]] = 1; } }));
    const sideLinks = [], resLocal = new Int32Array(nA).fill(-1);
    resAtoms.forEach((L, i) => L.forEach(a => { resLocal[a] = i; }));
    for (const [a, list] of bonded) for (const b of list) if (a < b && resLocal[a] === resLocal[b] && (isMov[a] || isMov[b])) sideLinks.push([a, b]);
    // each stage's per-residue screws (corkscrew) and the atoms' deviations from them
    const stages = [];
    for (let k = 0; k + 1 < C.length; k++) {
      const P = C[k], Q = C[k + 1];
      if (method === 'linear') { stages.push({P, Q}); continue; }
      const screws = new Array(nRes), resid = null;
      for (let i = 0; i < nRes; i++) {
        const w = windows[i], Pw = new Float64Array(3 * w.length), Qw = new Float64Array(3 * w.length);
        w.forEach((a, j) => { for (let c = 0; c < 3; c++) { Pw[3 * j + c] = P[3 * a + c]; Qw[3 * j + c] = Q[3 * a + c]; } });
        const F = kabsch(Pw, Qw), sc = screwOf(F.R, F.t);
        sc.R = F.R; sc.T = F.t;
        screws[i] = sc;
      }
      const caLinks = caPairs.map(([a, b]) => [a, b, Math.hypot(P[3 * a] - P[3 * b], P[3 * a + 1] - P[3 * b + 1], P[3 * a + 2] - P[3 * b + 2]),
        Math.hypot(Q[3 * a] - Q[3 * b], Q[3 * a + 1] - Q[3 * b + 1], Q[3 * a + 2] - Q[3 * b + 2])]);
      const side = sideTrees(P, Q), len = (X, a, b) => Math.hypot(X[3 * a] - X[3 * b], X[3 * a + 1] - X[3 * b + 1], X[3 * a + 2] - X[3 * b + 2]);
      // (every bond of a side chain's moving atoms, a ring's closing one too: [a, b, its lengths, a moves, b moves])
      const sideBonds = sideLinks.map(([a, b]) => [a, b, len(P, a, b), len(Q, a, b), isMov[a], isMov[b]]);
      stages.push({P, Q, screws, resid, side, sideBonds, planes: planeStage(P, Q, screws), caLinks});
    }
    // (the conformations' positions along s: the stages equally long)
    const isMovable = isMov, heavy = [], resOfLocal = resLocal;
    resAtoms.forEach(L => L.forEach(a => { if (!isH(a)) heavy.push(a); }));
    const relaxOn = method === 'corkscrew' && o.relax !== false && nA <= RELAX_MAX;
    return {method, objects: objs.slice(), states: sts.slice(), nA, a0, nRes, resA: resA.map(e => e.r), resAtoms, blend, C, stages, movable, isMovable, heavy, resOfLocal, relax: relaxOn, present, extras, X0,
      matched: matchInfo, nRes0: T.residues.key.length, nAtoms: T.n_atoms, windows};
  }

  // the coordinates at s (0: the first model, 1: the last; in between, stage by stage)
  function coords(p, s) {
    s = Math.max(0, Math.min(1, +s || 0));
    const K = p.stages.length, x = s * K, k = Math.min(K - 1, Math.floor(x)), u = x - k;
    const xyz = Float64Array.from(p.X0), st = p.stages[k], {nA, a0} = p;
    if (p.method === 'linear' || u <= 0 || u >= 1) {
      const P = st.P, Q = st.Q, v = 1 - u;
      if (u >= 1) for (let i = 0; i < 3 * nA; i++) xyz[3 * a0 + i] = Q[i];
      else if (u <= 0) for (let i = 0; i < 3 * nA; i++) xyz[3 * a0 + i] = P[i];
      else for (let i = 0; i < 3 * nA; i++) xyz[3 * a0 + i] = v * P[i] + u * Q[i];
    } else {
      const P = st.P, Q = st.Q, out = xyz, o0 = 3 * a0, tmp = [0, 0, 0];
      const loc = st.screws.map(sc => (sc.th ? Object.assign({}, sc, {Rs: rotAbout(sc.u, u * sc.th)}) : sc));
      for (let i = 0; i < p.nRes; i++) {
        for (const [a, list] of p.blend[i]) {
          const pa = [P[3 * a], P[3 * a + 1], P[3 * a + 2]];
          let x0 = 0, y0 = 0, z0 = 0;
          for (const [j, w] of list) {
            const sc = loc[j]; screwAt(sc, u, pa, tmp, 0);
            const f = mulMV(sc.R, pa);                   // (the screw's whole motion of the atom: its deviation from Q added in proportion)
            x0 += w * (tmp[0] + u * (Q[3 * a] - f[0] - sc.T[0])); y0 += w * (tmp[1] + u * (Q[3 * a + 1] - f[1] - sc.T[1])); z0 += w * (tmp[2] + u * (Q[3 * a + 2] - f[2] - sc.T[2]));
          }
          out[o0 + 3 * a] = x0; out[o0 + 3 * a + 1] = y0; out[o0 + 3 * a + 2] = z0;
        }
      }
      // (the C-alphas' chain held at its lengths - each CA-CA distance in proportion between the conformations - by a
      // few rounds of projection; at the ends the lengths are already right and nothing moves)
      const CAL = st.caLinks || [];
      for (let it = 0, worst = 1; it < 80 && CAL.length && worst > 2e-3; it++) {
        worst = 0;
        for (const [i1, i2, l0, l1] of CAL) {
          const want = (1 - u) * l0 + u * l1, a = o0 + 3 * i1, b = o0 + 3 * i2;
          const dx = out[b] - out[a], dy = out[b + 1] - out[a + 1], dz = out[b + 2] - out[a + 2], d = Math.hypot(dx, dy, dz) || 1, f = 0.5 * (d - want) / d;
          worst = Math.max(worst, Math.abs(d - want) / want);
          out[a] += f * dx; out[a + 1] += f * dy; out[a + 2] += f * dz; out[b] -= f * dx; out[b + 1] -= f * dy; out[b + 2] -= f * dz;
        }
      }
      for (const {pl, phi, n0, lp, lq, dP, dQ} of st.planes || []) {
        const v = k => [out[o0 + 3 * k], out[o0 + 3 * k + 1], out[o0 + 3 * k + 2]], A1 = v(pl.ca1), A2 = v(pl.ca2), e1 = unit(sub(A2, A1));
        const sc = loc[pl.res], nr = sc.th ? mulMV(sc.Rs, n0) : n0, pr = unit(sub(nr, e1.map(x => x * dot(nr, e1))));
        const e3 = mulMV(rotAbout(e1, u * phi), pr), e2 = cross(e3, e1), ks = pl.first.concat(pl.second);
        const r = Math.hypot(...sub(A2, A1)) / ((1 - u) * dP + u * dQ);        // (what CA-CA still lacks: shared by the plane's bonds)
        ks.forEach((k, j) => {
          const c = [0, 1, 2].map(m => (1 - u) * lp[j][m] + u * lq[j][m]); c[0] *= r;
          for (let m = 0; m < 3; m++) out[o0 + 3 * k + m] = A1[m] + c[0] * e1[m] + c[1] * e2[m] + c[2] * e3[m];
        });
      }
      for (let i = 0; i < p.nRes; i++) {
        const tr = st.side && st.side[i];
        if (tr) {                                    // (the side chain from its torsions, outward from CB)
          const at = k => [out[o0 + 3 * k], out[o0 + 3 * k + 1], out[o0 + 3 * k + 2]];
          for (const {t: [d, c, b, a, kind], p: q0, q: q1} of tr) {
            if (kind === 'ring') {
              const ids = d, L = q0.map((l, j) => (1 - u) * l + u * q1[j]);
              for (let it = 0; it < 20; it++) for (let j = 0; j + 1 < ids.length; j++) {
                const A1 = o0 + 3 * ids[j], B1 = o0 + 3 * ids[j + 1], fa = j === 0 ? 0 : 1, fb = j + 1 === ids.length - 1 ? 0 : 1;
                if (!fa && !fb) continue;
                const dx = out[B1] - out[A1], dy = out[B1 + 1] - out[A1 + 1], dz = out[B1 + 2] - out[A1 + 2], dd = Math.hypot(dx, dy, dz) || 1, f = (dd - L[j]) / dd / (fa + fb);
                out[A1] += fa * f * dx; out[A1 + 1] += fa * f * dy; out[A1 + 2] += fa * f * dz; out[B1] -= fb * f * dx; out[B1 + 1] -= fb * f * dy; out[B1 + 2] -= fb * f * dz;
              }
              continue;
            }
            if (kind === 'frame') {
              const F = resFrame(at(c), at(b), at(a)), o = at(c), l = [0, 1, 2].map(m => (1 - u) * q0[m] + u * q1[m]);
              for (let m = 0; m < 3; m++) out[o0 + 3 * d + m] = o[m] + l[0] * F[0][m] + l[1] * F[1][m] + l[2] * F[2][m];
              continue;
            }
            let dp = q1[2] - q0[2]; if (dp > Math.PI) dp -= 2 * Math.PI; else if (dp < -Math.PI) dp += 2 * Math.PI;
            const v = place(at(a), at(b), at(c), q0[0] + u * (q1[0] - q0[0]), q0[1] + u * (q1[1] - q0[1]), q0[2] + u * dp);
            out[o0 + 3 * d] = v[0]; out[o0 + 3 * d + 1] = v[1]; out[o0 + 3 * d + 2] = v[2];
          }
        }
      }
      if (p.relax) relax(p, st, out, o0, u);
    }
    // fades: the first model's residues by where they are present; extra residues about their own conformation
    const alpha = new Float32Array(p.nRes0).fill(1), hide = new Uint8Array(p.nRes0);
    const pa = p.present[k], pb = p.present[k + 1];
    for (let i = 0; i < p.nRes; i++) alpha[p.resA[i]] = (1 - u) * pa[i] + u * pb[i];
    for (let m = 0; m < p.extras.length; m++) {
      const kk = m + 1, w0 = Math.max(0, 1 - Math.abs(x - kk));            // (1 at its conformation, 0 one stage away)
      for (const e of p.extras[m]) {
        if (e.extra) alpha[e.r] = w0;
        // the anchor's window: at its own conformation (home frame) and now
        const W = e.window, Ph = new Float64Array(3 * W.length), Pn = new Float64Array(3 * W.length), Ck = p.C[kk];
        W.forEach((a, j) => { for (let c = 0; c < 3; c++) { Ph[3 * j + c] = Ck[3 * a + c]; Pn[3 * j + c] = xyz[3 * (a0 + a) + c]; } });
        const F = kabsch(Ph, Pn);
        e.atoms.forEach((a, j) => { const v = mulMV(F.R, [e.home[3 * j], e.home[3 * j + 1], e.home[3 * j + 2]]); for (let c = 0; c < 3; c++) xyz[3 * a + c] = v[c] + F.t[c]; });
      }
    }
    // the later models' matched residues are the morph's: not drawn
    const mine = new Set(p.resA), ext = new Set(p.extras.flat().filter(e => e.extra).map(e => e.r));
    return {xyz, alpha, hide, mine, ext};
  }

  // bond lengths along the path (the tests'; bonds: pairs of the trace's atom indices): the largest relative change of
  // any bond of the morphing model from its length at s = 0, and the mean
  function stats(p, bonds, frames = 20) {
    const inA = a => a >= p.a0 && a < p.a0 + p.nA, B = [];
    for (let i = 0; i + 1 < bonds.length; i += 2) if (inA(bonds[i]) && inA(bonds[i + 1])) B.push([bonds[i], bonds[i + 1]]);
    const len = (X, a, b) => Math.hypot(X[3 * a] - X[3 * b], X[3 * a + 1] - X[3 * b + 1], X[3 * a + 2] - X[3 * b + 2]);
    const X0 = coords(p, 0).xyz, L0 = B.map(([a, b]) => len(X0, a, b));
    let worst = 0, sum = 0, n = 0, nan = 0;
    for (let f = 1; f < frames; f++) {
      const X = coords(p, f / frames).xyz;
      for (let i = 0; i < X.length; i++) if (!Number.isFinite(X[i])) nan++;
      B.forEach(([a, b], j) => {
        const l1 = p.C.map(C => Math.hypot(C[3 * (a - p.a0)] - C[3 * (b - p.a0)], C[3 * (a - p.a0) + 1] - C[3 * (b - p.a0) + 1], C[3 * (a - p.a0) + 2] - C[3 * (b - p.a0) + 2]));
        const ref = Math.min(...l1), hi = Math.max(...l1), l = len(X, a, b);
        // (the change beyond what the conformations themselves give that bond)
        const dev = l < ref ? (ref - l) / ref : l > hi ? (l - hi) / hi : 0;
        worst = Math.max(worst, dev); sum += dev; n++;
      });
    }
    return {bonds: B.length, worst, mean: n ? sum / n : 0, nan, l0: L0.length};
  }

  // ------------------------------------------------------------------ the scene's part (web/studioscene.js)
  // spec.morph = {models: [object indices], method, same, core, align, position 0..1, maps: [object indices] | null}
  // A plan per trace and recipe; the drawn atoms (T.xyz, which modelview draws) are put at the position, the later
  // models' matched residues hidden, the fading residues' colours mixed toward the background and hidden near 0.
  const ORIG = new WeakMap();                   // trace -> its coordinates as resolved (the morph moves T.xyz in place)
  function original(T) { let o = ORIG.get(T); if (!o) { o = Float64Array.from(T.xyz); ORIG.set(T, o); } return o; }
  function hook() {
    let cache = {key: '', plan: null, trace: null, err: ''}, placed = {trace: null, s: NaN, key: ''};
    const keyOf = m => JSON.stringify([m.models, m.chains || null, m.method || 'corkscrew', !!m.same, m.core == null ? CORE : m.core, m.align !== false, m.states || null]);
    let stateXyz = null;
    function planFor(T, ranges, m) {
      const key = keyOf(m);
      if (cache.trace === T && cache.key === key) { if (cache.err) throw new Error(cache.err); return cache.plan; }
      cache = {key, trace: T, plan: null, err: ''};
      try { cache.plan = plan(T, ranges, m.models, {method: m.method, chains: m.chains, same: m.same, core: m.core, align: m.align, original: original(T), states: m.states, stateXyz}); }
      catch (e) { cache.err = e.message; throw e; }
      return cache.plan;
    }
    return {
      // the atoms' places as drawn without the morph changed (an object shown at another state - web/studiostates.js -,
      // the server's coordinates again): X the whole trace's, or X for atoms a0 .. of one object; the plan made again
      rebase(T, X, a0 = 0) {
        const O = original(T);
        if (X.length === O.length && !a0) O.set(X); else O.set(X, 3 * a0);
        // (a morph drawn stays known - put again at its position, or its atoms back where they are now when it ends)
        cache = {key: '', plan: null, trace: null, err: ''}; placed = {trace: placed.trace, s: NaN, key: placed.key};
      },
      // a multi-model object's state's coordinates (k object, s state) -> its atoms' places, or null (studioscene)
      states(fn) { stateXyz = fn; },
      // the atoms put at the morph's position (mv.moveAtoms of every atom that moves); returns the drawn state, or
      // null with no morph (the atoms put back as resolved when a morph was undone)
      place(mv, T, ranges, m) {
        if (!m || !m.models || m.models.length < 2) {
          if (placed.trace === T && ORIG.has(T)) {     // (a morph ended: the atoms as resolved)
            const O = ORIG.get(T), idx = Int32Array.from({length: T.n_atoms}, (_, i) => i);
            mv.moveAtoms(idx, Float32Array.from(O), {ribbon: true});
          }
          placed = {trace: null, s: NaN, key: ''}; return null;
        }
        // (another recipe on the same atoms - other models, chains or method: every atom put back as resolved first,
        // so a model the last morph moved and this one leaves out is itself again)
        if (placed.trace === T && placed.key && placed.key !== keyOf(m) && ORIG.has(T)) {
          const O = ORIG.get(T); mv.moveAtoms(Int32Array.from({length: T.n_atoms}, (_, i) => i), Float32Array.from(O), {ribbon: false});
          placed = {trace: null, s: NaN, key: ''};
        }
        const p = planFor(T, ranges, m), s = Math.max(0, Math.min(1, +m.position || 0)), key = cache.key;
        const out = coords(p, s);
        if (!(placed.trace === T && placed.s === s && placed.key === key)) {
          const ids = [], vals = [];
          for (let a = p.a0; a < p.a0 + p.nA; a++) ids.push(a);
          for (const ex of p.extras.flat()) for (const a of ex.atoms) ids.push(a);
          const idx = Int32Array.from(ids), xyz = new Float32Array(3 * ids.length);
          ids.forEach((a, j) => { xyz[3 * j] = out.xyz[3 * a]; xyz[3 * j + 1] = out.xyz[3 * a + 1]; xyz[3 * j + 2] = out.xyz[3 * a + 2]; });
          mv.moveAtoms(idx, xyz, {ribbon: true});
          placed = {trace: T, s, key}; void vals;
        }
        out.plan = p; return out;
      },
      // the display (per residue: atoms' style code, 4 hidden; cartoon 0 / 1) with the morph's rules: the later models'
      // matched residues hidden, an extra residue drawn as its anchor is, a residue faded below 2 % hidden
      display(rep, st, T) {
        if (!st) return rep;
        const R = T.residues, objs = new Set(st.plan.objects.slice(1));
        objs.delete(st.plan.objects[0]);              // (the first model at another state: its own atoms move)
        const anchorOf = new Map(st.plan.extras.flat().filter(e => e.extra).map(e => [e.r, st.plan.resA[e.anchor]]));
        for (let r = 0; r < R.key.length; r++) {
          const o = R.obj[r];
          if (objs.has(o) && !st.ext.has(r)) { rep.atoms[r] = 4; rep.cart[r] = 0; continue; }
          if (st.ext.has(r)) { const a = anchorOf.get(r); rep.atoms[r] = a != null && rep.atoms[a] !== 4 ? rep.atoms[a] : 4; rep.cart[r] = a != null ? rep.cart[a] : 0; }
          if (st.alpha[r] < 0.02 && (st.mine.has(r) || st.ext.has(r))) { rep.atoms[r] = 4; rep.cart[r] = 0; }
        }
        return rep;
      },
      // colours (RGB per residue, Uint8Array) mixed toward the background by the fade; extra residues take their
      // anchor's colour (what they join)
      colours(cols, st, bg) {
        if (!st || !cols) return cols;
        const out = Uint8Array.from(cols), b = bg || [0, 0, 0];
        for (const e of st.plan.extras.flat()) { if (!e.extra) continue; const a = st.plan.resA[e.anchor]; for (let c = 0; c < 3; c++) out[3 * e.r + c] = cols[3 * a + c]; }
        for (let r = 0; r < st.alpha.length; r++) {
          const f = st.alpha[r]; if (f >= 0.999 || !(st.mine.has(r) || st.ext.has(r))) continue;
          for (let c = 0; c < 3; c++) out[3 * r + c] = Math.round(f * out[3 * r + c] + (1 - f) * b[c]);
        }
        return out;
      },
      fading: st => !!st && st.alpha.some((v, r) => v < 0.999 && (st.mine.has(r) || st.ext.has(r))),
      info: () => (cache.plan ? {method: cache.plan.method, objects: cache.plan.objects, matched: cache.plan.matched, atoms: cache.plan.nA} : cache.err ? {error: cache.err} : null),
      get error() { return cache.err; },
    };
  }

  const api = {plan, coords, stats, kabsch, screwOf, dihedral, place, alignSeq, matchResidues, modelOf, hook, METHODS, WINDOW, CORE};
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.CelerisStudioMorph = api;
})(typeof window !== 'undefined' ? window : globalThis);
