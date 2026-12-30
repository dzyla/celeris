# DeepPick's general model trained on near-complete references, or with nnPU

Question (from the earlier DeepPick scaling study): the general model's held-out AP fell as more labelled sets were
added. The likely cause is that some added references are subsets of the visible particles, and the BCE loss calls
every unlabelled particle background. Does training on near-complete references only, or with nnPU and a per-set
prior, recover or improve on the shipped model?

Code: `scripts/picking/picknet_scaling.py train` (`train_net.py pretrain`; new options `--loss pu` and
`--prior-factor SET=F`: nnPU's class prior for a set = F x its labelled pixel share, default 1.25 as `picknet.set_prior`),
`score` as in the scaling study. Same sets, case IDs, test group (ten sets, odd micrographs), scoring and seeds as
the scaling study. Record `records/data/picknet-complete.json`. This protocol was committed before
any run.

## Arms (fixed before any run)

Near-complete = CryoPPP's manually curated sets (the own-set network keeps 1.0 - 3.1 x their reference, median 1.9).
The two deposited subsets keep 3.2 x (tr08) and 6.4 x (tr10).
- **C9**: the nine near-complete training sets (tr01 - tr07, tr09, tr11), BCE, the shipped recipe;
- **C9P**: C9 with nnPU (prior factor 1.25 for every set): what nnPU does on near-complete references;
- **P11**: the eleven usable training sets (L11b's pool: C9 + tr08, tr10) with nnPU. The prior factor is 1.25 for the
  nine CryoPPP sets and the own-set network's picks per reference particle for the two subsets (tr08 3.22, tr10 6.35).
  This is the share of particles the reference misses.
Two seeds each (0, 1); 20,000 steps; widths 32 / 48 / 64 / 96 / 128. References beside: shipped, L7 (BCE, 7 near-complete
sets) and L11b (BCE, the P11 pool) of the scaling study.

## Acceptance (the scaling study's rule, unchanged)

Candidate configuration: the arm with the highest two-seed mean AP over the ten test sets (ties within .005 to the
simpler: C9, then C9P, then P11). Its seed-0 network replaces the shipped default only if (1) its mean AP beats the
shipped model's by more than that arm's seed spread, (2) no test set loses more than .02 AP, and (3) picking time grows
by no more than 20 % (the same architecture). The mean over the seven sets the shipped model has not seen in any form
(all but pk_h1, pk_h4, pk_f2) is reported beside, outside the rule.

## Results (2026-11-20; protocol 13c55c56; celeris/ as origin/main de36ddf4 + the region-map change 415e2323, which
does not touch AP)

AP per test set (odd micrographs); mean over the ten; mean over the seven the shipped model never saw in any form.
Record `records/data/picknet-complete.json`.

| network | sets / loss | h1 | h2 | h3c | h4 | f1 | f2 | t1 | t2 | t3 | t4 | mean | mean of 7 |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| shipped | 10, BCE | .755 | .695 | .273 | .630 | .282 | .159 | .164 | .233 | .142 | .202 | **.353** | .284 |
| L7 s0 / s1 (ref.) | 7 near-complete, BCE | .709 / .706 | .657 / .606 | .296 / .240 | .447 / .481 | .324 / .331 | .151 / .161 | .176 / .170 | .214 / .230 | .150 / .151 | .207 / .194 | .333 / .327 | .289 / .275 |
| **C9** s0 / s1 | 9 near-complete, BCE | .714 / .716 | .559 / .594 | .256 / .238 | .596 / .565 | .274 / .240 | .145 / .146 | .204 / .193 | .188 / .196 | .127 / .110 | .198 / .198 | .326 / .320 | .258 / .253 |
| C9P s0 / s1 | 9 near-complete, nnPU | .680 / .666 | .598 / .607 | .172 / .124 | .573 / .459 | .178 / .192 | .122 / .117 | .150 / .167 | .236 / .231 | .110 / .074 | .174 / .173 | .299 / .281 | .231 / .224 |
| P11 s0 / s1 | 11, nnPU, per-set prior | .708 / .700 | .551 / .562 | .160 / .170 | .507 / .567 | .201 / .201 | .121 / .139 | .151 / .141 | .231 / .234 | .129 / .146 | .180 / .190 | .294 / .305 | .229 / .235 |
| L11b s0 / s1 (ref.) | 11, BCE | .734 / .735 | .613 / .585 | .182 / .189 | .620 / .493 | .286 / .319 | .137 / .161 | .201 / .188 | .185 / .176 | .100 / .142 | .219 / .222 | .328 / .321 | .255 / .260 |

Arm means (spread): C9 .323 (.006), C9P .290 (.018), P11 .300 (.011).

### Decision

Candidate **C9** (seed 0): mean .326 vs the shipped model's .353 (rule 1 fails); losses over .02 on pk_h1 (-.041), pk_h2
(-.136), pk_h4 (-.034) (rule 2 fails); same network (rule 3 passes). **Not accepted**; `picknet.pt` unchanged.

### Reading

- **The incomplete-reference explanation is not supported.** C9 adds two more manually curated CryoPPP sets to L7.
  On the seven unseen sets it falls from .289 / .275 to .258 / .253, as far as L11b (.255 / .260), which added the
  deposited subsets. Adding sets lowers held-out AP under this recipe whatever the references are.
- **nnPU lowers AP further** on near-complete references (C9P -.03) and with per-set priors on the full pool (P11
  -.02 against L11b). This matches the earlier finding that nnPU loses when labels are near complete.
- What is left untested: the recipe's fixed budget. 20,000 steps of 16 crops spread over more sets gives each set
  fewer crops (sets equally weighted), so a larger pool may simply be under-trained. Steps scaled with the pool, or the
  wider network (W12), would test that. Neither was run here.

## Re-measured at 0.4.4 (349fe1330f), 2026-12-28

The arms of this record trained and scored again with the code of release 0.4.4 (349fe1330f): C9, C9P and P11 and the
references L7 and L11b, seeds 0 and 1, 20,000 steps, with the sets, recipe and scoring of the Results above
(`picknet_scaling.py train` and `score`; the training options added for the 0.4.4 network are off). Data file
`records/data/picknet-complete-044.json` (the run's record; the network shipped at this code under `shipped_044`); the
2026-11-20 data file is unchanged.

The shipped network is not the one of the Results above. Release 0.4.4 ships a general network trained with a
GE-binomial criterion and junk negatives on C9's nine CryoPPP sets (docs/training.md; design and held-out comparison
in docs/picking-benchmark.md, "General model, 0.4.4"). It is scored here by this study's route (16 - 28 px per
diameter, candidates 0.5 diameters apart), not by DeepPick's 0.4.4 general route, so its AP here differs from that
section's. It was trained on none of the ten test sets; the column "mean of 7" keeps the definition of the Results
above (the seven sets the earlier network never saw in any form). The earlier network was not scored again in this
run: its row is that of the Results above, which the rerun of 2026-12-21 at bd66951354 (still shipping it) reproduced
to the last digit.

**Conditions.** One RTX PRO 4000 Blackwell, taken when that card had no process; the other GPUs of the workstation ran
other jobs during the whole run. Training and scoring times are not under the idle protocol and are not reported;
quality numbers only. Rule 3 of the acceptance (picking time) is read, as in the decision above, from the protocol's
"(the same architecture)": every network here has the same architecture; no picking time was measured for it. The data
file's kept columns are at the 0.4.4 threshold of the general route (0.15; 0.3 in the 2026-11-20 file) and are not
comparable with that file's; AP does not depend on the threshold.

AP per test set (odd micrographs); mean over the ten; mean of 7 as above; the 2026-11-20 mean of the same network in
the last column:

| network | sets / loss | h1 | h2 | h3c | h4 | f1 | f2 | t1 | t2 | t3 | t4 | mean | mean of 7 | 2026-11-20 mean |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 0.4.4 network (shipped_044) | 9 CryoPPP, GE-binomial | .773 | .737 | .365 | .673 | .293 | .161 | .251 | .246 | .116 | .210 | **.383** | .317 | - |
| network shipped before 0.4.4 | 10, BCE | .755 | .695 | .273 | .630 | .282 | .159 | .164 | .233 | .142 | .202 | .353 | .284 | .353 |
| L7 s0 / s1 (ref.) | 7 near-complete, BCE | .686 / .715 | .593 / .648 | .250 / .291 | .483 / .425 | .254 / .287 | .155 / .162 | .182 / .174 | .203 / .205 | .147 / .150 | .196 / .205 | .315 / .326 | .261 / .280 | .333 / .327 |
| **C9** s0 / s1 | 9 near-complete, BCE | .711 / .704 | .596 / .560 | .193 / .203 | .596 / .569 | .266 / .267 | .150 / .103 | .198 / .187 | .169 / .172 | .112 / .122 | .203 / .189 | .319 / .308 | .248 / .243 | .326 / .320 |
| C9P s0 / s1 | 9 near-complete, nnPU | .669 / .655 | .541 / .609 | .100 / .142 | .494 / .510 | .173 / .165 | .117 / .142 | .161 / .147 | .206 / .242 | .090 / .087 | .147 / .170 | .270 / .287 | .203 / .223 | .299 / .281 |
| P11 s0 / s1 | 11, nnPU, per-set prior | .708 / .685 | .567 / .553 | .131 / .129 | .513 / .497 | .135 / .181 | .063 / .125 | .153 / .136 | .203 / .199 | .096 / .104 | .176 / .169 | .275 / .278 | .209 / .210 | .294 / .305 |
| L11b s0 / s1 (ref.) | 11, BCE | .721 / .726 | .611 / .657 | .272 / .179 | .544 / .595 | .298 / .294 | .151 / .165 | .197 / .198 | .219 / .197 | .124 / .119 | .208 / .213 | .335 / .334 | .276 / .265 | .328 / .321 |

Arm means (spread): C9 .314 (.012), C9P .278 (.017), P11 .276 (.003); references L7 .321 (.011), L11b .334 (.000). On
2026-11-20: C9 .323 (.006), C9P .290 (.018), P11 .300 (.011).

### Decision at 0.4.4

Candidate **C9** (seed 0: mean .319). Against the network shipped in 0.4.4 (.383): rule 1 fails; rule 2 fails (losses
over .02 on seven sets, the largest pk_h3c -.172 and pk_h2 -.141); rule 3 passes (same architecture). Against the
network shipped before 0.4.4 (.353), the reference of the decision above: rule 1 fails; rule 2 fails (pk_h1 -.044, pk_h2
-.099, pk_h3c -.080, pk_h4 -.034, pk_t2 -.064, pk_t3 -.030). **Not accepted**, as on 2026-11-20.

### Reading at 0.4.4

- **nnPU lowers AP**, as on 2026-11-20: C9P .035 below C9 (2026-11-20: .033), P11 .058 below L11b (.025).
- **More training sets.** On the seven sets the earlier network never saw, C9 (.248 / .243) stays below L7 (.261 /
  .280), as on 2026-11-20 (.258 / .253 against .289 / .275) and in the rerun of 2026-12-21. L11b (.276 / .265), below
  L7 on 2026-11-20 (.255 / .260) and in the rerun of 2026-12-21 (.261 / .255 against .278 / .272), is level with it
  here (two-seed means .270 and .270). The reading above that adding sets lowers held-out AP whatever the references
  are holds for C9 against L7 in all three runs and for L11b against L7 in two of the three.
- **Run-to-run variation.** The same arm, seed and sets gave ten-set means up to .029 apart between the rerun of
  2026-12-21 and this one (C9P seed 0: .299 and .270) and single-set AP up to .094 apart (L7 seed 0 on pk_h3c). The
  recipe's seed sets the crops drawn, not the initial weights (training/picknet/manifest.json), so every run is a new
  draw. The largest run-to-run shift of a ten-set mean (.029) is as large as several of the arm differences above.
- **The 0.4.4 network** reaches .383 in this study's scoring (mean of 7 .317), above every arm of this record and above
  the network shipped before it (.353 / .284).
