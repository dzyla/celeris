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
