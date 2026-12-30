# How it works: the Celeris wiki

Every job in the dashboard is a piece of image processing with a model behind it: the microscope's optics, the noise,
the geometry of a projection, a probability for each possible pose. This wiki explains those models, the math that
follows from them and the code that runs it, so that what a job does with the data can be checked instead of its
numbers being taken on trust.

You do not need the math to start. Every page opens with a part **in plain words**, and the interactive
figures run small examples in the browser.

## Learn by trying

A route through the interactive figures, in the order in which a data set is processed. Each takes a few minutes, and
below each is a list of things to try.

1. [[overview]]: why thousands of noisy pictures are averaged.
2. [[motionctf]]: the sample moves while it is filmed; line up the frames.
3. [[ctf]]: why a picture in focus shows almost nothing, and what defocus costs.
   In [[phase-contrast]], move the phase shift and follow the first dark ring.
4. [[pick]]: slide a disc over a micrograph, and see how scores become picks.
5. [[class2d]]: turn a guess until it fits a picture, and see blurs become views of the protein.
6. [[fourier]]: take a picture apart into waves; most of what follows happens there.
7. [[projection]]: each picture is a shadow of the protein, and a slice through its waves.
8. [[reconstruct]]: how slices fit together along their common lines, and how they make a map.
9. [[initialmodel]]: how small groups of pictures shape random blobs, and what a refinement does differently.
10. [[refine3d]]: find the side from which a picture was taken, and build the map from many; further down, the search in detail and a face that appears in noise.
11. [[fsc]]: how much of the detail can be trusted.
12. [[symmetry]]: search a part of all directions, and use each picture several times.
13. [[class3d]]: decide which of two maps explains a picture, sort them all, and check whether the groups are real.
14. [[modes3d]]: find the main motion of a swinging arm from the pictures, and place each picture along it.
15. [[localrefine]]: bring the swinging arm of a virus spike into focus.
16. [[localreg]]: keep the detail where there is some, and remove the noise where there is none.
17. [[sharpen]]: bring out the fine detail without bringing out the noise.
18. [[refinemodel]]: an atomic model between the pull of the map and the rules of chemistry.

Two more are about special samples: [[helicalsymmetry]] for filaments and [[tomoreconstruct]] for cells in three
dimensions.

For single-particle processing during data collection, see [[live]].

## How the pages are built

Each job page has the same parts:

- **In plain words**: what the job does and what can go wrong, without math.
- **The problem**: what the job is for, in terms of the data.
- **The model**: what is assumed about the images (the physics and the noise), written as math.
- **The algorithm**: the steps the code takes, in order.
- **In the code**: the functions that do it. Their source is shown as it is in the installed version (open a block
  to read it), with a link to the file.
- **Settings**: what each important setting changes, and when to move it.
- **Reading the results**: what the job's numbers and figures mean, and the pitfalls.

Readers who want the math should read the concept pages first, in order: they build on each other.

## Concepts

- [[overview]]: the whole route, from movies on the detector to a map and a model, and how jobs connect (the
  [job connection page](/docs/job-connections): which jobs each input takes).
- [[fourier]]: why most of the processing happens in Fourier space; sampling, binning, filters.
- [[ctf]]: what the microscope does to the image, and how it is fitted and corrected.
- [[phase-contrast]] explains how a phase plate changes the visibility of coarse detail and the position of the rings.
- [[projection]]: each image is a projection of the 3D map; the central slice theorem.
- [[likelihood]]: how poses and classes are decided from noisy images; expectation-maximisation.
- [[fsc]]: how resolution is measured, and why half sets have to stay apart.
- [[symmetry]]: point groups, the asymmetric unit and symmetry expansion.
- [[symmetry-relaxation]]: nearly symmetric particles: symmetry relaxation, expansion with local refinement, and
  localized reconstruction, and which to use when.
- [[masks-sharpening]]: solvent masks, B-factors, sharpening and local resolution.
- [[localreg]]: how the references of a refinement are regularised region by region, from each half alone.
- [[map-to-model]]: how an atomic model is built from a map, step by step, and how each step is checked.

## Job pages

{{jobs}}

Jobs that only move files or records around (imports, exports, selections, downloads) have no page here; the user
guides explain how to use them.

## Reading these pages on GitHub

These pages are written to be read in the dashboard, which serves them at /docs/wiki (the *How it works* links beside
each job form and job page, and *How it works (wiki)* on the New job page) and shows the source code of the installed
version in place. Read on GitHub, a page name in double square brackets, `[[…]]`, refers to the file
`docs/wiki/<name>.md`, and a line `{{code …}}` names the function, class or method whose source the dashboard shows
there. The table of job pages under *Job pages* is filled in by the dashboard; on GitHub the job pages are the other
files of docs/wiki/, one per job type (for example docs/wiki/refine3d.md).
