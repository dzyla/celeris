// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The sugar codes the pages share: PDB chemical component codes (wwPDB Chemical Component Dictionary) -> the SNFG
// monosaccharide (both anomers; furanoses where the PDB names them; a few modified forms - sulfated, O-methyl - under
// their parent, as the SNFG draws them). snfg.js draws them as symbols; modelgeom.js kinds() calls them the 'sugar'
// kind (select glycans, the ligand switch). Each code checked against the CCD's name (tests/test_snfg.py lists them
// with their monosaccharides): there is no NAN (Neu5Ac is SIA / SLB), NEU is neopterin, XYL xylitol (no ring, no
// symbol). Load before modelgeom.js and snfg.js; node: require('./sugars.js').
//   CelerisSugars.CODES {code: monosaccharide}; CelerisSugars.isSugar(resName)
(function (root, factory) {
  const M = factory();
  if (typeof module === 'object' && module.exports) module.exports = M; else root.CelerisSugars = M;
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';
  const CODES = {
    GLC: 'Glc', BGC: 'Glc', Z8T: 'Glc', MAN: 'Man', BMA: 'Man', GAL: 'Gal', GLA: 'Gal', GZL: 'Gal', GUP: 'Gul', GL0: 'Gul',
    SHD: 'Alt', AFD: 'All', WOO: 'All', SDY: 'Tal', ZEE: 'Tal', ZCD: 'Ido', Z0F: 'Ido', '4N2': 'Ido',
    NAG: 'GlcNAc', NDG: 'GlcNAc', BM3: 'ManNAc', BM7: 'ManNAc', NGA: 'GalNAc', A2G: 'GalNAc',
    GCS: 'GlcN', PA1: 'GlcN', SGN: 'GlcN', '95Z': 'ManN', X6X: 'GalN', '1GN': 'GalN',
    GCU: 'GlcA', BDP: 'GlcA', GCV: 'GlcA', MAV: 'ManA', BEM: 'ManA', ADA: 'GalA', GTR: 'GalA', IDR: 'IdoA', IDS: 'IdoA',
    G6D: 'Qui', YYK: 'Qui', RAM: 'Rha', RM4: 'Rha', FUC: 'Fuc', FUL: 'Fuc', FCA: 'Fuc', FCB: 'Fuc',
    Z9W: 'QuiNAc',
    TYV: 'Tyv', ABE: 'Abe', PZU: 'Par', Z3U: 'Dig',
    ARA: 'Ara', ARB: 'Ara', AHR: 'Ara', FUB: 'Ara', BXY: 'Ara', LDY: 'Lyx', XYS: 'Xyl', XYP: 'Xyl', XYZ: 'Xyl', RIB: 'Rib', BDR: 'Rib', '0MK': 'Rib',
    KDN: 'Kdn', KDM: 'Kdn', SIA: 'Neu5Ac', SLB: 'Neu5Ac', NGC: 'Neu5Gc', NGE: 'Neu5Gc',
    KDO: 'Kdo', GMH: 'LDmanHep', MUB: 'MurNAc', AMU: 'MurNAc',
    FRU: 'Fru', BDF: 'Fru', SOE: 'Sor', PSV: 'Psi'};
  const isSugar = name => Object.prototype.hasOwnProperty.call(CODES, String(name || '').trim().toUpperCase());
  return {CODES, isSugar};
});
