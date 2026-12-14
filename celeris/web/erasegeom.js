// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The mask editor eraser's arithmetic (web/maskedit.js), with no DOM and no GL so node runs it too
// (tests/test_mask_erase.py checks it against masking.erased_voxels):
//   axes(head, offsetXyz, apix)        Å from the map's corner of the shown voxels' centres along z, y, x: payload voxel i
//                                      is the mean of map voxels floor(i c / s) .. ceil((i + 1) c / s) - 1 of the crop
//                                      (adaptive average pooling, c = crop_size, s = shape), so it sits at (crop_start +
//                                      their mean + offset) x pixel size, in the Å frame masking.erased_voxels uses (map
//                                      voxel i at i x pixel size; on its working grid voxel j at j x its voxel size);
//                                      maskedit.cell_centres is the same
//   parse(list)                        MaskCreate erase strings -> [{out, c: [x, y, z], r}] (the side word in any case,
//                                      as masking.parse_erase; bad entries left out)
//   sphereBox(ax, xyz, r)              [z0, y0, x0, z1, y1, x1) of the voxels whose centres may lie within r of xyz
//   paint(f, shape, ax, box, xyz, r, out)   f (shape's bytes) in box: 0 where Erase inside (out: outside) would set
//                                      the map to 0, 128 elsewhere (the preview's colour field)
//   erase(bytes, shape, ax, list, z0)  a copy of bytes with every voxel an erase list zeroes at the byte z0
//   wheelRadius(r, grow, max)          the next radius of a wheel notch: x 1.08 or / 1.08, at least 1 Å a notch, 1..max
//   grab(d, rpx, w, h)                 whether a press d px from the sphere's centre takes the sphere (rpx its radius on
//                                      screen, w x h the canvas): its centre handle or rim always; anywhere inside only
//                                      while it is smaller than 40 % of the canvas - else the view turns and zooms
//   alongRay(c, cam, step)             a camera-frame point moved step (box units, > 0 away from the eye) along the ray
//                                      from the eye through it, so it stays at the same place on the screen
(function (root, factory) {
  const M = factory();
  if (typeof module === 'object' && module.exports) module.exports = M; else root.CelerisEraseGeom = M;
})(typeof self !== 'undefined' ? self : this, function () {
  const HANDLE_PX = 12, RIM_PX = 10, WHOLE_FRAC = 0.4;
  function axes(head, offsetXyz, apix) {
    const sh = head.shape, cs = head.crop_start || [0, 0, 0], cz = head.crop_size || sh, off = (offsetXyz || [0, 0, 0]).slice().reverse();
    const mid = (i, c, s) => 0.5 * (Math.floor(i * c / s) + Math.floor(((i + 1) * c + s - 1) / s) - 1);   // the cell's mean voxel
    return [0, 1, 2].map(a => Float64Array.from({length: sh[a]}, (_, i) => (cs[a] + mid(i, cz[a], sh[a]) + off[a]) * apix));
  }
  function parse(list) {
    return (list || []).map(t => { const p = String(t).replace(/,/g, ' ').trim().split(/\s+/); p[0] = (p[0] || '').toLowerCase(); return p; })
      .filter(p => (p[0] === 'inside' || p[0] === 'outside') && p.length === 5 && p.slice(1).every(v => isFinite(+v)) && +p[4] > 0)
      .map(p => ({out: p[0] === 'outside', c: p.slice(1, 4).map(Number), r: +p[4]}));
  }
  function sphereBox(ax, xyz, r) {
    const c = [xyz[2], xyz[1], xyz[0]], lo = [], hi = [];
    for (let k = 0; k < 3; k++) {
      let a = ax[k].length, b = 0;
      for (let i = 0; i < ax[k].length; i++) if (Math.abs(ax[k][i] - c[k]) <= r) { if (i < a) a = i; b = i + 1; }
      lo.push(a); hi.push(Math.max(a, b));
    }
    return lo.concat(hi);
  }
  function paint(f, shape, ax, box, xyz, r, out) {
    const r2 = r * r;
    for (let z = box[0]; z < box[3]; z++) {
      const dz = (ax[0][z] - xyz[2]) ** 2;
      for (let y = box[1]; y < box[4]; y++) {
        const dzy = dz + (ax[1][y] - xyz[1]) ** 2, row = (z * shape[1] + y) * shape[2];
        for (let x = box[2]; x < box[5]; x++) f[row + x] = ((dzy + (ax[2][x] - xyz[0]) ** 2 <= r2) !== out) ? 0 : 128;
      }
    }
    return f;
  }
  function erase(bytes, shape, ax, list, z0) {
    const out = bytes.slice();
    for (const e of parse(list)) {
      const [x, y, z] = e.c, r2 = e.r * e.r;
      const dz = Array.from(ax[0], v => (v - z) ** 2), dy = Array.from(ax[1], v => (v - y) ** 2), dx = Array.from(ax[2], v => (v - x) ** 2);
      let i = 0;
      for (let a = 0; a < shape[0]; a++) for (let b = 0; b < shape[1]; b++) {
        const ab = dz[a] + dy[b];
        for (let c = 0; c < shape[2]; c++, i++) if ((ab + dx[c] <= r2) !== e.out) out[i] = z0;
      }
    }
    return out;
  }
  function wheelRadius(r, grow, max) {
    const v = grow ? Math.max(r + 1, r * 1.08) : Math.min(r - 1, r / 1.08);
    return Math.max(1, Math.min(max, Math.round(v)));
  }
  function grab(d, rpx, w, h) {
    if (d <= HANDLE_PX || Math.abs(d - rpx) <= RIM_PX) return true;
    return d <= rpx && 2 * rpx < WHOLE_FRAC * Math.min(w, h);
  }
  function alongRay(c, cam, step) {
    const eye = [-cam.pan[0], -cam.pan[1], cam.dist], d = c.map((v, k) => v - eye[k]), L = Math.hypot(...d) || 1;
    return c.map((v, k) => v + d[k] / L * step);
  }
  return {axes, parse, sphereBox, paint, erase, wheelRadius, grab, alongRay, HANDLE_PX, RIM_PX, WHOLE_FRAC};
});
