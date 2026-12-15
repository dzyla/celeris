// tests/test_charts_shared.py: dash.js keyOf / besideStrip on the cases the design reviews found
const src = require('fs').readFileSync(process.argv[2], 'utf8').replace(/\r\n/g, '\n');  // (a Windows checkout: CRLF)
const grab = name => { const i = src.indexOf(`function ${name}(`); return src.slice(i, src.indexOf('\n}\n', i) + 2); };
let STRIP = [];
globalThis.window = {};
const kpisOf = () => STRIP, OWNKPIS = [];
eval(grab('keyOf') + grab('tracked') + grab('stripCells') + grab('besideStrip'));
const shownNums = eval(src.slice(src.indexOf('const shownNums = ') + 18, src.indexOf('\n', src.indexOf('const shownNums = '))).replace(/;$/, ''));
let bad = 0;
const eq = (name, got, want) => { if (JSON.stringify(got) !== JSON.stringify(want)) { bad++; console.log('BAD ' + name, JSON.stringify(got)); } };
const s = {rotation_deg: 5, shift_a: [0.9, 0, 0], score: 0.923, score_hand: 0.913, delta_median_a: 27.4, delta_abs_median_a: 27.4,
           resolution_a: 6, resolution_input_a: 3, particles_used: 8300, particles: 10000, sym: 'D7', apix: 0.5, fsc05: 3.2};
// a strip cell claims a key only for the very value it shows
eq('a signed and an absolute change of one value: neither', keyOf(s, ['delta_abs_median_a', 'delta_median_a'], s.delta_median_a), null);
eq('digits are not a value', keyOf(s, ['score', 'shift_a'], 0.9), null);
eq('a formatted value claims nothing', keyOf(s, ['score_hand'], '0.91'), null);
eq('a text value', keyOf(s, ['sym'], 'D7'), 'sym');
eq('a caption number is not the pixel size', keyOf(s, ['apix', 'fsc05'], 3.2), 'fsc05');
eq('two keys of one value: neither', keyOf({resolution_a: 3.2, resolution_interp_a: 3.2}, ['resolution_a', 'resolution_interp_a'], 3.2), null);
// a row goes only when every key it names is in the strip; a row naming none stays
STRIP = [{v: '5.0', keys: ['rotation_deg']}, {v: '0.923', keys: ['score']}, {v: '8,300', keys: ['particles_used']}, {v: '10,000', keys: ['particles']},
         {v: '6.00', keys: ['resolution_a']}, {v: 'D7', keys: ['sym']}, {v: '14.2', keys: ['resolution_unmasked_a']}, {v: '3.15 → 2.85', keys: ['resolution_input_a', 'resolution_after']}];
const j = {status: 'finished'};
const rows = [['Moved by', '5.0° · 0.9 Å', 'x', []], ['Particles', '8,300 of 10,000', 'x', ['particles_used', 'particles']],
              ['After', '6.00 Å', 'x', ['resolution_a']], ['Gain', '−3.00 Å', 'x', []], ['Symmetry', 'D7', 'x', ['sym']],
              ['Hand scores', '0.913 · 0.844', 'x', []], ['Unmasked', '14.22 Å', 'x', ['resolution_unmasked_a']],
              ['Before', '3.15 Å', 'x', ['resolution_input_a']], ['Correlation', '0.923', 'x', ['score']]];
eq('rows', besideStrip({rows, times: []}, j).rows.map(r => r[0]), ['Moved by', 'Gain', 'Hand scores', 'Unmasked']);
// an arrow cell's digits belong to their own key (3.155 -> 3.15: the strip shows 3.16 -> 3.15, the row Before 3.15 stays)
STRIP = [{v: '3.16 → 3.15', keys: ['resolution_input_a', 'resolution_a']}];
eq('arrow cell', besideStrip({rows: [['Before', '3.15 Å', 'x', ['resolution_input_a']], ['After', '3.15 Å', 'x', ['resolution_a']]], times: []}, j).rows.map(r => r[0]), ['Before']);
// a sign is part of the number shown
STRIP = [{v: '0', keys: ['b_factor']}];
eq('signed zero', besideStrip({rows: [['Sharpening B', '-0 Å²', 'x', ['b_factor']]], times: []}, j).rows.map(r => r[0]), ['Sharpening B']);
// a page whose strip is its own (tomography, movie pages): nothing is left out by the default strip
globalThis.CelerisTomo = {kpis: () => [{v: "-80", u: "Å²"}]}; globalThis.window = {CelerisTomo};
STRIP = [{v: '-80', keys: ['b_factor']}];
eq('own strip', besideStrip({rows: [['Sharpening B', '-80 Å²', 'x', ['b_factor']]], times: []}, j).rows.map(r => r[0]), ['Sharpening B']);
process.exit(bad ? 1 : 0);
