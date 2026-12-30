# The wiki page standard

This file is for those who write the wiki. The wiki does not serve it (`wiki.NOT_PAGES`). The
exemplars are [ctf.md](ctf.md), a concept page, and [fsc.md](fsc.md), a concept page that several job types
report. A job page follows the same order with the job's own settings. Use the exemplars as the model; this file
states the rules behind them.

## Who the page is for

The reader is a scientist who is new to cryo-EM, or new to this step: a biochemist with a first data set, or a
student. They know algebra, complex numbers and what a Fourier transform is for. They do not know the field's jargon
and do not want to read code first. The page also serves the expert who wants to know exactly what Celeris computes.
Teach the first reader and do not mislead the second.

## The parts of a page, in this order

Concept pages use these headings. Job pages keep the five headings that tests/test_wiki.py requires (`## The
problem`, `## The model`, `## The algorithm`, `## In the code`, `## Settings`) and add the others around them.

0. **`# Title`**, then **`## In plain words`**, shown set apart at the top of the page. One or two short paragraphs
   for a reader who has never processed cryo-EM data: what goes in, what comes out, why it matters and what goes wrong
   without it. Everyday words, no symbols, no code names, at most one new term (in bold). An interactive figure and a
   short list of things to try follow it where the page has one ("Interactive figures" below). Exemplar: ctf.md.
1. **`## The problem`**. One paragraph: what goes wrong, or what is unknown, without this step,
   and what the step gives back. Name the quantity it estimates. No code names.
2. **`## The idea in simple terms`**. One or two paragraphs: an analogy or a picture in words that is accurate, not
   dumbed down. State what the simplification leaves out ("This picture ignores the noise; the next section adds
   it."). Example: the FSC page compares two half maps to two people transcribing the same faint recording; where
   they agree, the recording holds signal.
3. **`## The model`** (job pages) or the section that carries the math (concept pages). The real equations in
   mathtext. Define every symbol with its unit the first time it appears. Put the simplified form beside the exact
   one and say when the simplification holds ("for a weak phase object", "if the noise is white and equal in both
   halves"). One equation per display block.
4. **A worked example with a figure.** Numbers the reader can check: a CTF at 300 kV and 1.0 µm with its first zero
   at 14.2 Å; an FSC that crosses 0.143 at 3.50 Å. The figure comes from scripts/wiki_figures (below); the text says
   what to look at in it.
5. **`## The algorithm`**, step by step as a numbered list, each step one or two sentences. Then **`## In the
   code`**: the `{{code celeris.module.function}}` embeds, each with one sentence on what to notice. Embed short,
   central functions; a 300-line function teaches nothing. The embed shows comments and docstrings too, so the
   source of every embedded object must hold none of `wiki.EMBED_MARKERS` (job numbers, labels of internal
   checks, dates, unpublished data, paths outside the release; tests/test_wiki.py checks it). Reword the comment or docstring to
   pass, keeping its technical content; never change the code for the wiki.
6. **`## Settings`**: a table with columns Setting, Default, What it changes. The default is the dataclass default
   (check it in the code), and the row says why it is the default when the reason is known: "measured on
   EMPIAR-10204, 4,452 particles: ...". Every setting of the job type appears, or the page says where the rest are
   described.
7. **`## Reading the results`** and **`## Pitfalls`**: what a good and a bad result look like (numbers, figure
   names, warnings the job writes) and the common mistakes, each with its fix.
8. **`## References`**: `{{refs key1 key2 ...}}` with keys of `citations.REFS`. Every work the text cites is in the
   list, and the list holds nothing the text does not use. A work that is missing from `citations.REFS` is added
   there first, checked against Crossref (`https://api.crossref.org/works/<doi>`), with its entry in
   docs/references.md (tests/test_citations.py checks both).

A page should teach, not repeat. When another page owns a topic (Ewald sphere: [[reconstruct]]; local resolution:
[[masks-sharpening]]; the CTF: [[ctf]]), link to it and keep one sentence here.

## Style

- Neutral scientific style, complete sentences, present tense. The page describes the software as it is. Do not
  write "new", "added", "improved", "now", "as before", "since <date>", "jobs made before ... keep", "the earlier
  default"; the wiki does not narrate how settings of older jobs are read.
- Numbers come with their data set and conditions: "153,345 β-galactosidase particles, Refine3D at its defaults: 2.65 Å
  on each of the 30 GPU set-ups on which it ran".
  Name a public data set with its accession (EMPIAR-, EMD-, PDB ID) at its first mention on each page. Data without a
  public accession ("one of our data sets", "an unpublished set", "a test set") are not evidence on a public page:
  describe a simulation instead, or leave the number out.
- Other programs are named only for file formats, import and export, published methods (cited) and measured
  comparisons. Never "X-like", "X-style" or "as X does" without a citation.
- No internal names: no host names, user names, machine paths, project or job numbers ("job 019"), labels of
  internal checks, and no references to files outside the release, tests/ or scripts/ as evidence. Say
  what was simulated or measured instead ("on 200 simulated 300 kV micrographs of noise alone").
- Code names belong in "In the code" and in the `{{code}}` embeds, not in the explanation. A setting is written as
  `setting_name`; a job type by its displayed name the first time, with its type name if the page needs it.
- Units: Å, µm, Å², kV, mm, degrees (°). Write "Å", not "A"; "µm", not "um".
- Lab-notebook detail (per-run timings, rejected alternatives, p values, seeds) goes to a benchmark record in docs/
  or records/benchmarks/; the page keeps the conclusion and one sentence of evidence.
- Bold marks a term at its definition; *italics* a dashboard label.

## Math

Mathtext only (`$...$` inline, `$$...$$` on its own lines for display): no LaTeX environments (`aligned`, `cases`),
no `\text`; use `\mathrm{}` for words, `\leq` and `\geq` (not `\le`, `\ge`). tests/test_wiki.py fails on any formula
mathtext cannot draw. Prefer the notation of the exemplars: $s$ for spatial frequency in Å⁻¹, $k$ for a Fourier index
in cycles per box, $\Delta f$ for defocus, $F_1, F_2$ for half-map spectra.

## Figures

Syntax, on its own line:

    {{figure ctf-curve "The CTF at 300 kV, Cs 2.7 mm and amplitude contrast 0.1, at 1.0 µm and 2.5 µm defocus."}}

The figure is docs/wiki/figures/ctf-curve.svg (dark theme) with ctf-curve.light.svg (light theme); the page shows
the one that matches the reader's colour scheme. Figures are numbered "Figure 1.", "Figure 2." in page order; refer
to them in the text by number. The caption says what is plotted, with the data and conditions, in one to three
sentences; it may hold `$math$`, `code`, **bold** and [[links]], but no double quotes.

Making a figure:

- Write a function in the module of the page's group in scripts/wiki_figures (movies.py, refine.py, hetero.py,
  tomo.py, models.py), decorated `@figure("name", pages=("page",))` above `@plotstyle.themed`, and draw with colours
  from `plotstyle.T` only (no colour literals). common.py has the helpers: `new`, `save`, `rng`, a density map of a
  public model (`model_map`), shell filters and noise.
- Data: synthetic (fixed seed) or public data that ships with the repository (tests/data). Call the program's own
  functions on the CPU, so the figure shows what the code computes. Nothing private, no machine paths, no network.
- Regenerate: `python scripts/wiki_figures/make.py name` (or no name: all). `--check` compares a fresh run with the
  committed files.
- Look at every figure at 100 % in both themes before committing (make.py writes both; open the page in the
  dashboard with the browser in light and in dark mode). Judge it as a journal would: axes labelled with units, text
  legible (at least 8 pt at the saved width of 7.2 in), legends clear of the data, nothing clipped, at most three
  coloured series per axes (neutral grey for helper curves).

Budget: one file at most 120 KB (`wiki.FIG_MAX_BYTES`); a page at most 4 figures (`wiki.PAGE_MAX_FIGURES`) and
360 KB of figures in one theme (`wiki.PAGE_MAX_FIG_BYTES`). Use SVG for line plots; use PNG (make.py writes a
64-colour palette) for figures that are mostly image pixels, such as power spectra or micrographs. Most pages need
one to three figures; a figure must teach something the text cannot.

tests/test_wiki.py checks that every figure a page shows exists in both themes and within budget, that every file
in docs/wiki/figures is shown on some page, and that every figure has its generator in scripts/wiki_figures.

## Interactive figures

Syntax, on its own line:

    {{demo ctf "What is simulated, what to move, how to read a value."}}

The demo is a function of celeris/web/wikidemo.js, listed there in `demos` and in `wiki.DEMOS`. It computes every
picture in the browser from the example protein (celeris/web/wikimodel.js, PDB 5A1A, written by
scripts/wiki_figures/demo_model.py; the figure on local refinement uses wikispike.js, PDB 7A94, demo_spike.py): no library, no network request, no recorded video.

- Show what happens inside the method, not a job that runs: follow one picture through the steps (compared, scored, placed,
  inserted), then do the same with all of them. A protein that suits the topic: what moves in a figure should move in reality.
- A method with several parts gets a simple figure first (`walk` in wikidemo.js: three steps, one at a time, little noise, a
  comparison the reader makes by eye), and the detailed one under "In more depth".
- One idea per demo, one main control. The views change together, and one sentence below them says in plain words what
  the reader is looking at.
- The formulas are the program's: tests/test_wiki_demo.py compares them with the functions the page describes. A
  simplification (a noise level, a grey scale) is stated in the caption.
- The list of things to try says what the reader will see. Check each statement on the screen, with and without noise.
- Look at it in both themes and at phone width; every control works from the keyboard.
- GitHub's wiki runs no scripts and shows the caption only, so the page must make sense without the demo.

## Checklist before committing a page

- The parts above are present, in order; the job page has the five required headings.
- Every default in the text equals the dataclass default; every setting in backticks exists.
- Every statement about what the code does was checked against the code it names.
- No internal names, dates of internal events or history wording; every data set has its accession.
- Figures regenerated and looked at in both themes; references through `{{refs}}`.
- `pytest -q tests/test_wiki.py tests/test_citations.py tests/test_guides.py tests/test_jobguide.py` passes.
- The page reads well in the dashboard (`celeris-web`, then /docs/wiki/<page>).
