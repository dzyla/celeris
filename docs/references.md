# References and acknowledgements

How to cite Celeris is in the [README](../README.md#citing-celeris) and in [CITATION.cff](../CITATION.cff). This page lists
the published methods, programs and data Celeris builds on.

## Citing the methods

Celeris implements published methods and follows the conventions of RELION and cryoSPARC, so that its files can be
used in both. A publication of a result should cite, along with Celeris, the methods behind the jobs that produced it.
The software lists them in four places:

- each job page in the dashboard has a **References** card with the methods of that job type and their DOI links;
- the project report (`methods.md` of the jobs marked final) ends with the references of those jobs, for the settings
  they were run with, and numbers them in the methods text;
- `celeris cite Refine3D Polish` prints them (`--bibtex` for BibTeX; without a job type, the full list);
- `cel.citations("Refine3D")` in Python, and the `citations` tool of the MCP server.

The registry is [`celeris/citations.py`](../celeris/citations.py). Every reference below was checked against Crossref
or, for those without a DOI, against the publisher's page.

## The methods, programs and data Celeris builds on


**Movies and micrographs**

- Wang L, Sigworth FJ (2009) Structure of the BK potassium channel in a lipid membrane from electron cryomicroscopy. *Nature* 461:292-295. [doi:10.1038/nature08291](https://doi.org/10.1038/nature08291)<br>
  Subtracting the membranes' own projected density from the micrograph before proteins on them are cut out (Extract membrane_subtract).
- Zheng SQ, Palovcak E, Armache JP, Verba KA, Cheng Y, Agard DA (2017) MotionCor2: anisotropic correction of beam-induced motion for improved cryo-electron microscopy. *Nature Methods* 14:331-332. [doi:10.1038/nmeth.4193](https://doi.org/10.1038/nmeth.4193)<br>
  The smooth local (patch) motion model of MotionCtf, after MotionCor2.
- Grant T, Grigorieff N (2015) Measuring the optimal exposure for single particle cryo-EM using a 2.6 Å reconstruction of rotavirus VP6. *eLife* 4:e06980. [doi:10.7554/eLife.06980](https://doi.org/10.7554/eLife.06980)<br>
  Dose weighting by the critical-exposure curve (MotionCtf, TomoMotionCtf, TomoExtract, TomoReconstruct).
- Rohou A, Grigorieff N (2015) CTFFIND4: Fast and accurate defocus estimation from electron micrographs. *Journal of Structural Biology* 192:216-221. [doi:10.1016/j.jsb.2015.08.008](https://doi.org/10.1016/j.jsb.2015.08.008)<br>
  CTF fit to the tile-averaged power spectrum and the fit-resolution estimate, as CTFFIND4.
- Danev R, Tegunov D, Baumeister W (2017) Using the Volta phase plate with defocus for cryo-EM single particle analysis. *eLife* 6:e23006. [doi:10.7554/eLife.23006](https://doi.org/10.7554/eLife.23006)<br>
  Dose-dependent phase shifts and defocus in Volta phase-plate imaging.
- Schwartz O, Axelrod JJ, Campbell SL, Turnbaugh C, Glaeser RM, Müller H (2019) Laser phase plate for transmission electron microscopy. *Nature Methods* 16:1016-1020. [doi:10.1038/s41592-019-0552-2](https://doi.org/10.1038/s41592-019-0552-2)<br>
  Electron phase shifts from a focused laser field in phase-contrast imaging.
- Mindell JA, Grigorieff N (2003) Accurate determination of local defocus and specimen tilt in electron microscopy. *Journal of Structural Biology* 142:334-347. [doi:10.1016/S1047-8477(03)00069-8](https://doi.org/10.1016/S1047-8477(03)00069-8)<br>
  Local defocus and specimen tilt from regions of a micrograph (MotionCtf's defocus plane).
- Elferich J, Kong L, Zottig X, Grigorieff N (2024) CTFFIND5 provides improved insight into quality, tilt, and thickness of TEM samples. *eLife* 13:RP97227. [doi:10.7554/eLife.97227](https://doi.org/10.7554/eLife.97227)<br>
  Sample tilt from the defocus plane, and a thickness bound from the Thon rings' first node on the tilt-corrected spectrum (sample_tilt).
- McMullan G, Vinothkumar KR, Henderson R (2015) Thon rings from amorphous ice and implications of beam-induced Brownian motion in single particle electron cryo-microscopy. *Ultramicroscopy* 158:26-32. [doi:10.1016/j.ultramic.2015.05.017](https://doi.org/10.1016/j.ultramic.2015.05.017)<br>
  The CTF of a thick specimen: Thon rings modulated by sinc(pi lambda t k^2) (sample_tilt).
- Zhang K (2016) Gctf: Real-time CTF determination and correction. *Journal of Structural Biology* 193:1-12. [doi:10.1016/j.jsb.2015.11.003](https://doi.org/10.1016/j.jsb.2015.11.003)<br>
  Local defocus refinement from regions of a micrograph, alongside CTFTILT (the defocus plane; the wiki).
- Erickson HP, Klug A (1971) Measurement and compensation of defocusing and aberrations by Fourier processing of electron micrographs. *Philosophical Transactions of the Royal Society of London. B, Biological Sciences* 261:105-118. [doi:10.1098/rstb.1971.0040](https://doi.org/10.1098/rstb.1971.0040)<br>
  The contrast transfer function of a weak phase object and its correction (the wiki page on the CTF).
- Wade RH (1992) A brief look at imaging and contrast transfer. *Ultramicroscopy* 46:145-156. [doi:10.1016/0304-3991(92)90011-8](https://doi.org/10.1016/0304-3991(92)90011-8)<br>
  An introduction to contrast transfer (the wiki page on the CTF).
- Rice WJ, Cheng A, Noble AJ, Eng ET, Kim LY, Carragher B, Potter CS (2018) Routine determination of ice thickness for cryo-EM grids. *Journal of Structural Biology* 204:38-44. [doi:10.1016/j.jsb.2018.06.007](https://doi.org/10.1016/j.jsb.2018.06.007)<br>
  Mean free paths behind the ice thickness from the recorded exposure (MotionCtf, Curate).
- Afanasyev P, Ravelli RBG, Matadeen R, De Carlo S, van Duinen G, Alewijnse B, Peters PJ, Abrahams JP, Portugal RV, Schatz M, van Heel M (2015) A posteriori correction of camera characteristics from large image data sets. *Scientific Reports* 5:10317. [doi:10.1038/srep10317](https://doi.org/10.1038/srep10317)<br>
  A detector's gain estimated from the recorded images themselves (MotionCtf gain estimate).
- Guo H, Franken E, Deng Y, Benlekbir S, Singla Lezcano G, Janssen B, Yu L, Ripstein ZA, Tan YZ, Rubinstein JL (2020) Electron-event representation data enable efficient cryoEM file storage with full preservation of spatial and temporal resolution. *IUCrJ* 7:860-869. [doi:10.1107/S205225252000929X](https://doi.org/10.1107/S205225252000929X)<br>
  The EER movie format (Import, MotionCtf).
- Lehtinen J, Munkberg J, Hasselgren J, Laine S, Karras T, Aittala M, Aila T (2018) Noise2Noise: learning image restoration without clean data. *Proceedings of the 35th International Conference on Machine Learning (PMLR 80)* 80:2965-2974. <https://proceedings.mlr.press/v80/lehtinen18a.html><br>
  Denoise: training on two noisy copies of one image (even / odd frames, half tomograms).
- Bepler T, Kelley K, Noble AJ, Berger B (2020) Topaz-Denoise: general deep denoising models for cryoEM and cryoET. *Nature Communications* 11:5208. [doi:10.1038/s41467-020-18952-1](https://doi.org/10.1038/s41467-020-18952-1)<br>
  Denoise: Noise2Noise on the even / odd frame sums of each movie.
- Chen L, Chu X, Zhang X, Sun J (2022) Simple baselines for image restoration. *Computer Vision - ECCV 2022, Lecture Notes in Computer Science* 13667, 17-33. [doi:10.1007/978-3-031-20071-7_2](https://doi.org/10.1007/978-3-031-20071-7_2)<br>
  Denoise comparison: networks of NAFNet blocks.
- Huang T, Li S, Jia X, Lu H, Liu J (2021) Neighbor2Neighbor: self-supervised denoising from single noisy images. *2021 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 14776-14785. [doi:10.1109/CVPR46437.2021.01454](https://doi.org/10.1109/CVPR46437.2021.01454)<br>
  Denoise comparison: training on single halves without pairs.
- Buchholz TO, Jordan M, Pigino G, Jug F (2019) Cryo-CARE: content-aware image restoration for cryo-transmission electron microscopy data. *2019 IEEE 16th International Symposium on Biomedical Imaging (ISBI 2019)*, 502-506. [doi:10.1109/ISBI.2019.8759519](https://doi.org/10.1109/ISBI.2019.8759519)<br>
  Denoise: Noise2Noise on the even / odd half tomograms.
- Wiener N (1949) Extrapolation, Interpolation, and Smoothing of Stationary Time Series. *The MIT Press*. [doi:10.7551/mitpress/2946.001.0001](https://doi.org/10.7551/mitpress/2946.001.0001)<br>
  Denoise: each micrograph's own Wiener estimate (signal / (signal + noise) from its power spectrum), the network's second input.

**Particle picking and template matching**

- Roseman AM (2003) Particle finding in electron micrographs using a fast local correlation algorithm. *Ultramicroscopy* 94:225-236. [doi:10.1016/S0304-3991(02)00333-9](https://doi.org/10.1016/S0304-3991(02)00333-9)<br>
  Locally normalised cross-correlation for template picking (Pick with templates, TomoPick) and subtomogram alignment (Subtomogram averaging (3D)).
- Tang G, Peng L, Baldwin PR, Mann DS, Jiang W, Rees I, Ludtke SJ (2007) EMAN2: An extensible image processing suite for electron microscopy. *Journal of Structural Biology* 157:38-46. [doi:10.1016/j.jsb.2006.05.009](https://doi.org/10.1016/j.jsb.2006.05.009)<br>
  EMAN2's interactive boxer, the model for ManualPick.
- Bepler T, Morin A, Rapp M, Brasch J, Shapiro L, Noble AJ, Berger B (2019) Positive-unlabeled convolutional neural networks for particle picking in cryo-electron micrographs. *Nature Methods* 16:1153-1160. [doi:10.1038/s41592-019-0575-8](https://doi.org/10.1038/s41592-019-0575-8)<br>
  Positive-unlabelled particle picking, as Topaz, and the generalised-expectation binomial criterion the shipped general picking model was trained with (DeepPick, FilamentNet).
- Voss NR, Yoshioka CK, Radermacher M, Potter CS, Carragher B (2009) DoG Picker and TiltPicker: Software tools to facilitate particle selection in single particle electron microscopy. *Journal of Structural Biology* 166:205-213. [doi:10.1016/j.jsb.2009.01.004](https://doi.org/10.1016/j.jsb.2009.01.004)<br>
  The difference-of-Gaussian picker, a reference-free blob picker of the kind Pick offers (Pick wiki page).
- Wagner T, Merino F, Stabrin M, Moriya T, Antoni C, Apelbaum A, Hagel P, Sitsel O, Raisch T, Prumbaum D, Quentin D, Roderer D, Tacke S, Siebolds B, Schubert E, Shaikh TR, Lill P, Gatsogiannis C, Raunser S (2019) SPHIRE-crYOLO is a fast and accurate fully automated particle picker for cryo-EM. *Communications Biology* 2:218. [doi:10.1038/s42003-019-0437-z](https://doi.org/10.1038/s42003-019-0437-z)<br>
  The trained object-detection picker crYOLO, whose .cbox / .star coordinates ImportPicks reads (Pick and DeepPick wiki pages).
- Kiryo R, Niu G, du Plessis MC, Sugiyama M (2017) Positive-Unlabeled Learning with Non-Negative Risk Estimator. *Advances in Neural Information Processing Systems* 30. <https://proceedings.neurips.cc/paper/2017/hash/7cce53cf90577442771720a370c3c723-Abstract.html><br>
  The non-negative positive-unlabelled risk FilamentNet is trained with, and DeepPick loss nnpu.
- Elkan C, Noto K (2008) Learning classifiers from only positive and unlabeled data. *Proceedings of the 14th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 213-220. [doi:10.1145/1401890.1401920](https://doi.org/10.1145/1401890.1401920)<br>
  The share of particles labelled, from held-back ones, to estimate the particles per micrograph (DeepPick loss nnpu).
- Ronneberger O, Fischer P, Brox T (2015) U-Net: Convolutional Networks for Biomedical Image Segmentation. *Medical Image Computing and Computer-Assisted Intervention - MICCAI 2015, Lecture Notes in Computer Science*, 234-241. [doi:10.1007/978-3-319-24574-4_28](https://doi.org/10.1007/978-3-319-24574-4_28)<br>
  The U-Net of FilamentNet and of the micrograph region map.
- Rickgauer JP, Grigorieff N, Denk W (2017) Single-protein detection in crowded molecular environments in cryo-EM images. *eLife* 6:e25648. [doi:10.7554/eLife.25648](https://doi.org/10.7554/eLife.25648)<br>
  High-resolution 2D template matching and its z-score (TemplateMatch).
- Lucas BA, Himes BA, Xue L, Grant T, Mahamid J, Grigorieff N (2021) Locating macromolecular assemblies in cells by 2D template matching with cisTEM. *eLife* 10:e68946. [doi:10.7554/eLife.68946](https://doi.org/10.7554/eLife.68946)<br>
  2D template matching in cisTEM: whitening, per-pixel statistics, the false-positive threshold (TemplateMatch).
- Lucas BA, Himes BA, Grigorieff N (2023) Baited reconstruction with 2D template matching for high-resolution structure determination in vitro and in vivo without template bias. *eLife* 12:RP90486. [doi:10.7554/eLife.90486](https://doi.org/10.7554/eLife.90486)<br>
  Baited reconstruction (TemplateMatch omit_sphere); Omega, the omitted region's density lost against the full template's (Reconstruct omit_composite).
- Zhang K, Cossio P, Rangan AV, Lucas BA, Grigorieff N (2025) A new statistical metric for robust target detection in cryo-EM using 2D template matching. *IUCrJ* 12:155-176. [doi:10.1107/S2052252524011771](https://doi.org/10.1107/S2052252524011771)<br>
  The 2D template-matching p-value from the joint noise distribution of the z-score and the SNR, which TemplateMatch's own combined score log_p is distinguished from (TemplateMatch wiki page).
- Zhang K, Grant T, Grigorieff N (2026) Improved cryo-EM reconstruction of sub-50 kDa complexes using 2D template matching. *eLife* 15:RP109790. [doi:10.7554/eLife.109790](https://doi.org/10.7554/eLife.109790)<br>
  A map reconstructed directly at 2D template-matching poses, picks kept by their match statistics, template bias judged by regions left out of the template (TemplateMatch and its rules; Reconstruct at TemplateMatch poses, omit_composite).
- Grant T, Rohou A, Grigorieff N (2018) cisTEM, user-friendly software for single-particle image processing. *eLife* 7:e35383. [doi:10.7554/eLife.35383](https://doi.org/10.7554/eLife.35383)<br>
  CisTEM, whose match_template TemplateMatch follows.
- Duda RO, Hart PE (1972) Use of the Hough transformation to detect lines and curves in pictures. *Communications of the ACM* 15:11-15. [doi:10.1145/361237.361242](https://doi.org/10.1145/361237.361242)<br>
  The circle accumulator that finds whole vesicles from the bilayer response (Pick membrane).
- Loy G, Zelinsky A (2003) Fast radial symmetry for detecting points of interest. *IEEE Transactions on Pattern Analysis and Machine Intelligence* 25:959-973. [doi:10.1109/TPAMI.2003.1217601](https://doi.org/10.1109/TPAMI.2003.1217601)<br>
  Every pixel votes along its gradient direction for the centres of rings (vesicle centres in Pick membrane).
- Fitzgibbon A, Pilu M, Fisher RB (1999) Direct least square fitting of ellipses. *IEEE Transactions on Pattern Analysis and Machine Intelligence* 21:476-480. [doi:10.1109/34.765658](https://doi.org/10.1109/34.765658)<br>
  The direct ellipse fit of a squeezed or elongated vesicle rim (Pick membrane).

**2D classification**

- Sigworth FJ (1998) A Maximum-Likelihood Approach to Single-Particle Image Refinement. *Journal of Structural Biology* 122:328-339. [doi:10.1006/jsbi.1998.4014](https://doi.org/10.1006/jsbi.1998.4014)<br>
  Maximum-likelihood image alignment (Class2D).
- Scheres SHW, Valle M, Nuñez R, Sorzano COS, Marabini R, Herman GT, Carazo JM (2005) Maximum-likelihood Multi-reference Refinement for Electron Microscopy Images. *Journal of Molecular Biology* 348:139-149. [doi:10.1016/j.jmb.2005.02.031](https://doi.org/10.1016/j.jmb.2005.02.031)<br>
  Maximum-likelihood multi-reference 2D classification (Class2D).
- Scheres SHW (2012) A Bayesian View on Cryo-EM Structure Determination. *Journal of Molecular Biology* 415:406-418. [doi:10.1016/j.jmb.2011.11.010](https://doi.org/10.1016/j.jmb.2011.11.010)<br>
  The regularised likelihood (Bayesian) model with a per-shell signal power: Class2D, refinement, 3D classification.
- Yang Z, Fang J, Chittuluru J, Asturias FJ, Penczek PA (2012) Iterative Stable Alignment and Clustering of 2D Transmission Electron Microscope Images. *Structure* 20:237-247. [doi:10.1016/j.str.2011.12.007](https://doi.org/10.1016/j.str.2011.12.007)<br>
  ISAC: class reproducibility from independent runs (isac, stability, optimizer).
- Kuhn HW (1955) The Hungarian method for the assignment problem. *Naval Research Logistics Quarterly* 2:83-97. [doi:10.1002/nav.3800020109](https://doi.org/10.1002/nav.3800020109)<br>
  The Hungarian assignment that matches classes and modes between runs.
- Otsu N (1979) A Threshold Selection Method from Gray-Level Histograms. *IEEE Transactions on Systems, Man, and Cybernetics* 9:62-66. [doi:10.1109/TSMC.1979.4310076](https://doi.org/10.1109/TSMC.1979.4310076)<br>
  The threshold of the automatic 2D class selection (Select, mode auto).
- Kimanius D, Dong L, Sharov G, Nakane T, Scheres SHW (2021) New tools for automated cryo-EM single-particle analysis in RELION-4.0. *Biochemical Journal* 478:4169-4185. [doi:10.1042/BCJ20210708](https://doi.org/10.1042/BCJ20210708)<br>
  RELION-4 (VDAM 2D classification): compared against in the 2D benchmarks.
- Dempster AP, Laird NM, Rubin DB (1977) Maximum Likelihood from Incomplete Data via the EM Algorithm. *Journal of the Royal Statistical Society Series B* 39:1-22. [doi:10.1111/j.2517-6161.1977.tb01600.x](https://doi.org/10.1111/j.2517-6161.1977.tb01600.x)<br>
  The expectation-maximisation algorithm and its monotone likelihood (the wiki page on maximum likelihood).
- Cappé O, Moulines E (2009) On-line expectation-maximization algorithm for latent data models. *Journal of the Royal Statistical Society Series B* 71:593-613. [doi:10.1111/j.1467-9868.2009.00698.x](https://doi.org/10.1111/j.1467-9868.2009.00698.x)<br>
  Online expectation-maximisation on random subsets of particles (Class2D); the averaging principle behind the running-map update of InitialModel's minibatch projection matching.

**3D reconstruction and refinement**

- Scheres SHW (2012) RELION: Implementation of a Bayesian approach to cryo-EM structure determination. *Journal of Structural Biology* 180:519-530. [doi:10.1016/j.jsb.2012.09.006](https://doi.org/10.1016/j.jsb.2012.09.006)<br>
  RELION: refinement scheme and conventions (Euler angles, CTF, STAR labels, symmetry frames) Celeris follows.
- Neal RM, Hinton GE (1998) A view of the EM algorithm that justifies incremental, sparse, and other variants. *Learning in Graphical Models (NATO ASI Series 89)*, 355-368. [doi:10.1007/978-94-011-5014-9_12](https://doi.org/10.1007/978-94-011-5014-9_12)<br>
  Incremental expectation-maximisation: kept sufficient statistics, one block of the data per pass (Refine3D active_set).
- Rose K (1998) Deterministic annealing for clustering, compression, classification, regression, and related optimization problems. *Proceedings of the IEEE* 86:2210-2239. [doi:10.1109/5.726788](https://doi.org/10.1109/5.726788)<br>
  Deterministic annealing: posterior weights at a temperature that falls over the iterations (Refine3D anneal_iters).
- Scheres SHW, Chen S (2012) Prevention of overfitting in cryo-EM structure determination. *Nature Methods* 9:853-854. [doi:10.1038/nmeth.2115](https://doi.org/10.1038/nmeth.2115)<br>
  Gold-standard half-set refinement.
- Penczek PA (2010) Image restoration in cryo-electron microscopy. *Methods in Enzymology* 482:35-72. [doi:10.1016/S0076-6879(10)82002-6](https://doi.org/10.1016/S0076-6879(10)82002-6)<br>
  CTF correction by phase flipping and Wiener filtering (the wiki pages on the CTF and on reconstruction).
- Zhu J, Zhang Q, Zhang H, Shi Z, Hu M, Bao C (2023) A minority of final stacks yields superior amplitude in single-particle cryo-EM. *Nature Communications* 14:7822. [doi:10.1038/s41467-023-43555-x](https://doi.org/10.1038/s41467-023-43555-x)<br>
  CryoSieve: particles ranked by their high-frequency agreement with the map, removed in rounds (Sieve).
- Grigorieff N (2007) FREALIGN: High-resolution refinement of single particle structures. *Journal of Structural Biology* 157:117-125. [doi:10.1016/j.jsb.2006.05.004](https://doi.org/10.1016/j.jsb.2006.05.004)<br>
  Particles weighted in the reconstruction by a B-factor per particle (FREALIGN from its score; particle_weights fits it against the particle's own half set).
- Kiefer J, Wolfowitz J (1956) Consistency of the Maximum Likelihood Estimator in the Presence of Infinitely Many Incidental Parameters. *The Annals of Mathematical Statistics* 27:887-906. [doi:10.1214/aoms/1177728066](https://doi.org/10.1214/aoms/1177728066)<br>
  The nonparametric maximum-likelihood prior by which particle_weights shrinks each particle's B-factor toward the population (empirical Bayes).
- Punjani A, Rubinstein JL, Fleet DJ, Brubaker MA (2017) cryoSPARC: algorithms for rapid unsupervised cryo-EM structure determination. *Nature Methods* 14:290-296. [doi:10.1038/nmeth.4169](https://doi.org/10.1038/nmeth.4169)<br>
  Stochastic ab initio reconstruction and multi-model refinement (InitialModel, HeteroRefine); the .cs / .csg file conventions.
- Galaz-Montoya JG, Hecksel CW, Baldwin PR, Wang E, Weaver SC, Schmid MF, Ludtke SJ, Chiu W (2016) Alignment algorithms and per-particle CTF correction for single particle cryo-electron tomography. *Journal of Structural Biology* 194:383-394. [doi:10.1016/j.jsb.2016.03.018](https://doi.org/10.1016/j.jsb.2016.03.018)<br>
  Hierarchical orientation search that keeps several candidates at each level, coarse to fine (Refine3D global_method beam).
- Stein CM (1981) Estimation of the mean of a multivariate normal distribution. *The Annals of Statistics* 9:1135-1151. [doi:10.1214/aos/1176345632](https://doi.org/10.1214/aos/1176345632)<br>
  Shrinkage of a noisy mean with a known noise variance (local regularisation, local_reg).
- Efron B, Morris C (1973) Stein's estimation rule and its competitors - an empirical Bayes approach. *Journal of the American Statistical Association* 68:117-130. [doi:10.1080/01621459.1973.10481350](https://doi.org/10.1080/01621459.1973.10481350)<br>
  Positive-part shrinkage as empirical Bayes: the prior variance from the data (local regularisation, local_reg).
- Efron B, Stein C (1981) The jackknife estimate of variance. *The Annals of Statistics* 9:586-596. [doi:10.1214/aos/1176345462](https://doi.org/10.1214/aos/1176345462)<br>
  Delete-one-group jackknife standard errors of each step's gain (Gains by step).
- Lee JS (1980) Digital image enhancement and noise filtering by use of local statistics. *IEEE Transactions on Pattern Analysis and Machine Intelligence* PAMI-2:165-168. [doi:10.1109/TPAMI.1980.4766994](https://doi.org/10.1109/TPAMI.1980.4766994)<br>
  Local Wiener filter from local mean and variance with a known noise level (local regularisation, local_reg).
- Burt PJ, Adelson EH (1983) The Laplacian pyramid as a compact image code. *IEEE Transactions on Communications* 31:532-540. [doi:10.1109/TCOM.1983.1095851](https://doi.org/10.1109/TCOM.1983.1095851)<br>
  Band-pass decomposition of an image by scale (local regularisation, local_reg).
- Zivanov J, Nakane T, Forsberg BO, Kimanius D, Hagen WJ, Lindahl E, Scheres SH (2018) New tools for automated high-resolution cryo-EM structure determination in RELION-3. *eLife* 7:e42166. [doi:10.7554/eLife.42166](https://doi.org/10.7554/eLife.42166)<br>
  Per-particle defocus, astigmatism, B-factor and beam-tilt refinement in RELION-3 (CtfRefine).
- Russo CJ, Henderson R (2018) Ewald sphere correction using a single side-band image processing algorithm. *Ultramicroscopy* 187:26-33. [doi:10.1016/j.ultramic.2017.11.001](https://doi.org/10.1016/j.ultramic.2017.11.001)<br>
  Ewald sphere correction: each image inserted as its two single side bands, overlap-weighted (ewald).
- DeRosier DJ (2000) Correction of high-resolution data for curvature of the Ewald sphere. *Ultramicroscopy* 81:83-98. [doi:10.1016/S0304-3991(99)00120-5](https://doi.org/10.1016/S0304-3991(99)00120-5)<br>
  The curvature criterion d = sqrt(lambda D / 1.4) for a particle of thickness D (ewald).
- Downing KH, Glaeser RM (2018) Estimating the effect of finite depth of field in single-particle cryo-EM. *Ultramicroscopy* 184:94-99. [doi:10.1016/j.ultramic.2017.08.007](https://doi.org/10.1016/j.ultramic.2017.08.007)<br>
  The 90 deg depth of field sqrt(2 lambda D): the resolution below which the Ewald correction is expected to gain (ewald).
- Wolf M, DeRosier DJ, Grigorieff N (2006) Ewald sphere correction for single-particle electron microscopy. *Ultramicroscopy* 106:376-382. [doi:10.1016/j.ultramic.2005.11.001](https://doi.org/10.1016/j.ultramic.2005.11.001)<br>
  The image of a thick particle as the two Ewald sphere caps of its 3D transform (CtfRefine ewald).
- Zivanov J, Nakane T, Scheres SHW (2020) Estimation of high-order aberrations and anisotropic magnification from cryo-EM data sets in RELION-3.1. *IUCrJ* 7:253-267. [doi:10.1107/S2052252520000081](https://doi.org/10.1107/S2052252520000081)<br>
  Higher-order aberrations and anisotropic magnification (CtfRefine optics, Polish).
- Zivanov J, Nakane T, Scheres SHW (2019) A Bayesian approach to beam-induced motion correction in cryo-EM single-particle analysis. *IUCrJ* 6:5-17. [doi:10.1107/S205225251801463X](https://doi.org/10.1107/S205225251801463X)<br>
  Bayesian polishing: per-particle motion tracks with a smoothness prior correlated between neighbours (Polish motion bayesian, TomoPolish motion, TomoRefine3D local_motion bayesian).
- Brilot AF, Chen JZ, Cheng A, Pan J, Harrison SC, Potter CS, Carragher B, Henderson R, Grigorieff N (2012) Beam-induced motion of vitrified specimen on holey carbon film. *Journal of Structural Biology* 177:630-637. [doi:10.1016/j.jsb.2012.02.003](https://doi.org/10.1016/j.jsb.2012.02.003)<br>
  Beam-induced motion of the specimen over a hole, along the beam too (Polish defocus_frames).
- Naydenova K, Jia P, Russo CJ (2020) Cryo-EM with sub-1 Å specimen movement. *Science* 370:223-226. [doi:10.1126/science.abb7927](https://doi.org/10.1126/science.abb7927)<br>
  Doming of the ice under the beam: the specimen moving along the beam during the exposure (Polish defocus_frames).
- Scheres SH (2014) Beam-induced motion correction for sub-megadalton cryo-EM particles. *eLife* 3:e03665. [doi:10.7554/eLife.03665](https://doi.org/10.7554/eLife.03665)<br>
  Per-frame B-factor weighting of particle movies (Polish).
- Grady L (2006) Random walks for image segmentation. *IEEE Trans Pattern Anal Mach Intell* 28:1768-1783. [doi:10.1109/TPAMI.2006.233](https://doi.org/10.1109/TPAMI.2006.233)<br>
  The harmonic potential between markers that divides a map at a domain's neck (MaskCreate markers).
- Bai XC, Rajendra E, Yang G, Shi Y, Scheres SH (2015) Sampling the conformational space of the catalytic subunit of human γ-secretase. *eLife* 4:e11182. [doi:10.7554/eLife.11182](https://doi.org/10.7554/eLife.11182)<br>
  Signal subtraction for focused classification and refinement (Subtract).
- Scheres SHW (2016) Processing of Structurally Heterogeneous Cryo-EM Data in RELION. *Methods in Enzymology* 579:125-157. [doi:10.1016/bs.mie.2016.04.012](https://doi.org/10.1016/bs.mie.2016.04.012)<br>
  Signal subtraction and symmetry expansion in RELION (Subtract, SymExpand).
- Ilca SL, Kotecha A, Sun X, Poranen MM, Stuart DI, Huiskonen JT (2015) Localized reconstruction of subunits from electron cryomicroscopy images of macromolecular complexes. *Nature Communications* 6:8843. [doi:10.1038/ncomms9843](https://doi.org/10.1038/ncomms9843)<br>
  Localised reconstruction: sub-particles re-centred and boxed (Subtract, SymExpand).
- Nakane T, Kimanius D, Lindahl E, Scheres SH (2018) Characterisation of molecular motions in cryo-EM single-particle data by multi-body refinement in RELION. *eLife* 7:e36861. [doi:10.7554/eLife.36861](https://doi.org/10.7554/eLife.36861)<br>
  Multi-body refinement (MultiBody).
- Tegunov D, Xue L, Dienemann C, Cramer P, Mahamid J (2021) Multi-particle cryo-EM refinement with M visualizes ribosome-antibiotic complex at 3.5 Å in cells. *Nature Methods* 18:186-193. [doi:10.1038/s41592-020-01054-7](https://doi.org/10.1038/s41592-020-01054-7)<br>
  Multi-particle refinement: a shared image warp over particles and frames (Polish warp; TomoPolish frame_motion, joint_defocus, volume_warp).
- Crowther RA, DeRosier DJ, Klug A (1970) The reconstruction of a three-dimensional structure from projections and its application to electron microscopy. *Proceedings of the Royal Society of London A* 317:319-340. [doi:10.1098/rspa.1970.0119](https://doi.org/10.1098/rspa.1970.0119)<br>
  The central section theorem and reconstruction from projections (the wiki page on projections).
- Penczek PA, Renka R, Schomberg H (2004) Gridding-based direct Fourier inversion of the three-dimensional ray transform. *Journal of the Optical Society of America A* 21:499-509. [doi:10.1364/JOSAA.21.000499](https://doi.org/10.1364/JOSAA.21.000499)<br>
  Gridding with a Kaiser-Bessel kernel as the alternative to trilinear interpolation (the wiki page on projections).
- Huber PJ (1964) Robust Estimation of a Location Parameter. *The Annals of Mathematical Statistics* 35:73-101. [doi:10.1214/aoms/1177703732](https://doi.org/10.1214/aoms/1177703732)<br>
  Huber weights of the robust per-particle defocus fit (CtfRefine).
- Punjani A, Zhang H, Fleet DJ (2020) Non-uniform refinement: adaptive regularization improves single-particle cryo-EM reconstruction. *Nature Methods* 17:1214-1221. [doi:10.1038/s41592-020-00990-8](https://doi.org/10.1038/s41592-020-00990-8)<br>
  Non-uniform refinement, the cross-validated local filtering local regularisation is compared with (the wiki page on local regularisation).
- Ramlaul K, Palmer CM, Nakane T, Aylett CHS (2020) Mitigating local over-fitting during single particle reconstruction with SIDESPLITTER. *Journal of Structural Biology* 211:107545. [doi:10.1016/j.jsb.2020.107545](https://doi.org/10.1016/j.jsb.2020.107545)<br>
  SIDESPLITTER, local signal-to-noise filtering of half maps during refinement (the wiki page on local regularisation).

**Heterogeneity**

- Tagare HD, Kucukelbir A, Sigworth FJ, Wang H, Rao M (2015) Directly reconstructing principal components of heterogeneous particles from cryo-EM images. *Journal of Structural Biology* 191:245-262. [doi:10.1016/j.jsb.2015.05.007](https://doi.org/10.1016/j.jsb.2015.05.007)<br>
  Principal components of the density reconstructed directly from the particle images.
- Dashti A, Schwander P, Langlois R, Fung R, Li W, Hosseinizadeh A, Liao HY, Pallesen J, Sharma G, Stupina VA, Simon AE, Dinman JD, Frank J, Ourmazd A (2014) Trajectories of the ribosome as a Brownian nanomachine. *Proceedings of the National Academy of Sciences* 111:17492-17497. [doi:10.1073/pnas.1419276111](https://doi.org/10.1073/pnas.1419276111)<br>
  Free energy from the populations of a cryo-EM conformational continuum, G = -kT ln p (StatePathway).
- Fischer N, Konevega AL, Wintermeyer W, Rodnina MV, Stark H (2010) Ribosome dynamics and tRNA movement by time-resolved electron cryomicroscopy. *Nature* 466:329-333. [doi:10.1038/nature09206](https://doi.org/10.1038/nature09206)<br>
  Free-energy landscape from the populations of cryo-EM states under the equilibrium-quench assumption (StatePathway).
- Bock LV, Grubmüller H (2022) Effects of cryo-EM cooling on structural ensembles. *Nature Communications* 13:1709. [doi:10.1038/s41467-022-29332-2](https://doi.org/10.1038/s41467-022-29332-2)<br>
  How far plunge cooling may shift a conformational ensemble: the limit of the equilibrium-quench assumption (StatePathway).
- Silverman BW, Jones MC, Wilson JD, Nychka DW (1990) A Smoothed EM Approach to Indirect Estimation Problems, with Particular Reference to Stereology and Emission Tomography. *Journal of the Royal Statistical Society: Series B (Methodological)* 52:271-303. [doi:10.1111/j.2517-6161.1990.tb01788.x](https://doi.org/10.1111/j.2517-6161.1990.tb01788.x)<br>
  EM deconvolution with a smoothing step (EMS; StatePathway).
- Chazal F, Guibas LJ, Oudot SY, Skraba P (2013) Persistence-Based Clustering in Riemannian Manifolds. *Journal of the ACM* 60:1-38. [doi:10.1145/2535927](https://doi.org/10.1145/2535927)<br>
  Basins of a density merged by persistence (the barrier between them; StatePathway).
- Zhong ED, Bepler T, Berger B, Davis JH (2021) CryoDRGN: reconstruction of heterogeneous cryo-EM structures using neural networks. *Nature Methods* 18:176-185. [doi:10.1038/s41592-020-01049-4](https://doi.org/10.1038/s41592-020-01049-4)<br>
  Published latent coordinates of particles, compared with Modes3D's (the Modes3D page).
- Katsevich E, Katsevich A, Singer A (2015) Covariance Matrix Estimation for the Cryo-EM Heterogeneity Problem. *SIAM Journal on Imaging Sciences* 8:126-185. [doi:10.1137/130935434](https://doi.org/10.1137/130935434)<br>
  The covariance of the density estimated from the particles' second moments (Modes3D, Class3D's start).
- Andén J, Singer A (2018) Structural Variability from Noisy Tomographic Projections. *SIAM Journal on Imaging Sciences* 11:1441-1492. [doi:10.1137/17M1153509](https://doi.org/10.1137/17M1153509)<br>
  Low-rank covariance estimation from projections, its eigenvectors as modes (Modes3D, Class3D's start).
- Gilles MA, Singer A (2025) Cryo-EM heterogeneity analysis using regularized covariance estimation and kernel regression. *Proceedings of the National Academy of Sciences* 122:e2419140122. [doi:10.1073/pnas.2419140122](https://doi.org/10.1073/pnas.2419140122)<br>
  Local (kernel) reconstruction of a particle's state from its neighbours in latent space (ModeMaps kernel maps).
- Hansen LP (1982) Large Sample Properties of Generalized Method of Moments Estimators. *Econometrica* 50:1029-1054. [doi:10.2307/1912775](https://doi.org/10.2307/1912775)<br>
  The weighted (generalised) method-of-moments refit of the covariance (Modes3D).

**Resolution and validation**

- Zhang Y, Skolnick J (2004) Scoring function for automated assessment of protein structure template quality. *Proteins* 57:702-710. [doi:10.1002/prot.20264](https://doi.org/10.1002/prot.20264)<br>
  TM-score of a superposition (pdb_align; the Studio's and Exemplar's Superpose).
- Mariani V, Biasini M, Barbato A, Schwede T (2013) lDDT: a local superposition-free score for comparing protein structures and models using distance difference tests. *Bioinformatics* 29:2722-2728. [doi:10.1093/bioinformatics/btt473](https://doi.org/10.1093/bioinformatics/btt473)<br>
  LDDT-CA per residue of a superposition (studio_align.py; the Studio's and Exemplar's Superpose).
- Rosenthal PB, Henderson R (2003) Optimal Determination of Particle Orientation, Absolute Hand, and Contrast Loss in Single-particle Electron Cryomicroscopy. *Journal of Molecular Biology* 333:721-745. [doi:10.1016/j.jmb.2003.07.013](https://doi.org/10.1016/j.jmb.2003.07.013)<br>
  The FSC 0.143 threshold, FSC weighting and B-factor sharpening (every 3D job, Sharpen).
- Westbrook JD, Shao C, Feng Z, Zhuravleva M, Velankar S, Young J (2015) The chemical component dictionary: complete descriptions of constituent molecules in experimentally determined 3D macromolecules in the Protein Data Bank. *Bioinformatics* 31:1274-1278. [doi:10.1093/bioinformatics/btu789](https://doi.org/10.1093/bioinformatics/btu789)<br>
  Ideal coordinates and chirality of ligands without a restraint dictionary (LigandReport); atoms, bonds, chirality and planes of Celeris's own amino-acid restraints (RefineModel).
- Chen S, McMullan G, Faruqi AR, Murshudov GN, Short JM, Scheres SHW, Henderson R (2013) High-resolution noise substitution to measure overfitting and validate resolution in 3D structure determination by single particle electron cryomicroscopy. *Ultramicroscopy* 135:24-35. [doi:10.1016/j.ultramic.2013.06.004](https://doi.org/10.1016/j.ultramic.2013.06.004)<br>
  High-resolution phase randomisation to correct the masked FSC.
- Tan YZ, Baldwin PR, Davis JH, Williamson JR, Potter CS, Carragher B, Lyumkis D (2017) Addressing preferred specimen orientation in single-particle cryo-EM through tilting. *Nature Methods* 14:793-796. [doi:10.1038/nmeth.4347](https://doi.org/10.1038/nmeth.4347)<br>
  Directional (conical) FSC, 3DFSC, and sphericity.
- Baldwin PR, Lyumkis D (2020) Non-uniformity of projection distributions attenuates resolution in Cryo-EM. *Progress in Biophysics and Molecular Biology* 150:160-183. [doi:10.1016/j.pbiomolbio.2019.09.002](https://doi.org/10.1016/j.pbiomolbio.2019.09.002)<br>
  The sampling compensation factor of the angular distribution.
- Henderson R, Sali A, Baker ML, Carragher B, Devkota B, Downing KH, Egelman EH, Feng Z, Frank J, Grigorieff N, et al. (2012) Outcome of the First Electron Microscopy Validation Task Force Meeting. *Structure* 20:205-214. [doi:10.1016/j.str.2011.12.014](https://doi.org/10.1016/j.str.2011.12.014)<br>
  Reporting the full FSC curve and comparing masked with unmasked FSCs (the wiki page on the FSC).
- van Heel M, Schatz M (2005) Fourier shell correlation threshold criteria. *Journal of Structural Biology* 151:250-262. [doi:10.1016/j.jsb.2005.05.009](https://doi.org/10.1016/j.jsb.2005.05.009)<br>
  Thresholds that depend on the number of voxels per shell (the wiki page on the FSC).
- Cardone G, Heymann JB, Steven AC (2013) One number does not fit all: Mapping local variations in resolution in cryo-EM reconstructions. *Journal of Structural Biology* 184:226-236. [doi:10.1016/j.jsb.2013.08.002](https://doi.org/10.1016/j.jsb.2013.08.002)<br>
  Local resolution by windowed FSC, as blocres (local_res).
- Afonine PV, Klaholz BP, Moriarty NW, Poon BK, Sobolev OV, Terwilliger TC, Adams PD, Urzhumtsev A (2018) New tools for the analysis and validation of cryo-EM maps and atomic models. *Acta Crystallographica Section D* 74:814-840. [doi:10.1107/S2059798318009324](https://doi.org/10.1107/S2059798318009324)<br>
  Map-model FSC in a model mask (phenix.mtriage) and CC_mask / CC_volume / CC_peaks (phenix.map_model_cc; ModelValidate, FitModel).
- Jiang JS, Brünger AT (1994) Protein hydration observed by X-ray diffraction. Solvation properties of penicillopepsin and neuraminidase crystal structures. *Journal of Molecular Biology* 243:100-115. [doi:10.1006/jmbi.1994.1633](https://doi.org/10.1006/jmbi.1994.1633)<br>
  The molecular mask of CC_mask: atoms' van der Waals radii widened by a probe radius, then shrunk (ModelValidate).
- Pintilie G, Zhang K, Su Z, Li S, Schmid MF, Chiu W (2020) Measurement of atom resolvability in cryo-EM maps with Q-scores. *Nature Methods* 17:328-334. [doi:10.1038/s41592-020-0731-1](https://doi.org/10.1038/s41592-020-0731-1)<br>
  Q-scores and the Q-score expected at a resolution (ModelValidate, FitModel).
- Barad BA, Echols N, Wang RYR, Cheng Y, DiMaio F, Adams PD, Fraser JS (2015) EMRinger: side chain-directed model and map validation for 3D cryo-electron microscopy. *Nature Methods* 12:943-946. [doi:10.1038/nmeth.3541](https://doi.org/10.1038/nmeth.3541)<br>
  The EMRinger score: side-chain chi1 scans of the map at the model (ModelValidate, FitModel, RefineModel).
- Prisant MG, Williams CJ, Chen VB, Richardson JS, Richardson DC (2020) New tools in MolProbity validation: CaBLAM for CryoEM backbone, UnDowser to rethink "waters," and NGL Viewer to recapture online 3D graphics. *Protein Science* 29:315-329. [doi:10.1002/pro.3786](https://doi.org/10.1002/pro.3786)<br>
  CaBLAM: carbonyl directions against the C-alpha trace for cryo-EM backbones (ModelValidate).
- Peng LM, Ren G, Dudarev SL, Whelan MJ (1996) Robust Parameterization of Elastic and Absorptive Electron Atomic Scattering Factors. *Acta Crystallographica Section A* 52:257-276. [doi:10.1107/S0108767395014371](https://doi.org/10.1107/S0108767395014371)<br>
  Five-Gaussian electron scattering factors of the model map (ModelValidate, FitModel, ModelMap).
- Goddard TD, Huang CC, Meng EC, Pettersen EF, Couch GS, Morris JH, Ferrin TE (2018) UCSF ChimeraX: Meeting modern challenges in visualization and analysis. *Protein Science* 27:14-25. [doi:10.1002/pro.3235](https://doi.org/10.1002/pro.3235)<br>
  Fitmap's local refinement: correlation about the mean in the model map's envelope (FitModel).
- Alexa M (2022) Super-Fibonacci Spirals: Fast, Low-Discrepancy Sampling of SO(3). *2022 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 8281-8290. [doi:10.1109/CVPR52688.2022.00811](https://doi.org/10.1109/CVPR52688.2022.00811)<br>
  The rotation grid of the global search (FitModel).
- Lovell SC, Davis IW, Arendall WB, de Bakker PIW, Word JM, Prisant MG, Richardson JS, Richardson DC (2003) Structure validation by Calpha geometry: phi, psi and Cbeta deviation. *Proteins* 50:437-450. [doi:10.1002/prot.10286](https://doi.org/10.1002/prot.10286)<br>
  The definition of the Ramachandran regions (favoured 98 %, allowed 99.95 % contours) and the C-beta deviation (ModelValidate, FitModel).
- Chen VB, Arendall WB, Headd JJ, Keedy DA, Immormino RM, Kapral GJ, Murray LW, Richardson JS, Richardson DC (2010) MolProbity: all-atom structure validation for macromolecular crystallography. *Acta Crystallographica Section D* 66:12-21. [doi:10.1107/S0907444909042073](https://doi.org/10.1107/S0907444909042073)<br>
  The RNA sugar-pucker test: delta against the 3' phosphate's distance from the glycosidic bond (ModelValidate, Exemplar).
- Richardson JS, Schneider B, Murray LW, Kapral GJ, Immormino RM, Headd JJ, Richardson DC, Ham D, et al. (2008) RNA backbone: consensus all-angle conformers and modular string nomenclature (an RNA Ontology Consortium contribution). *RNA* 14:465-481. [doi:10.1261/rna.657708](https://doi.org/10.1261/rna.657708)<br>
  The C3'-endo / C2'-endo delta ranges of RNA sugars (ModelValidate, Exemplar).
- Sobolev OV, Afonine PV, Moriarty NW, Hekkelman ML, Joosten RP, Perrakis A, Adams PD (2020) A global Ramachandran score identifies protein structures with unlikely stereochemistry. *Structure* 28:1249-1258. [doi:10.1016/j.str.2020.08.005](https://doi.org/10.1016/j.str.2020.08.005)<br>
  The Rama-Z score of a whole model's Ramachandran distribution (ModelValidate, with Celeris's own reference).
- Engh RA, Huber R (2006) Structure quality and target parameters. *International Tables for Crystallography* F:382-392. [doi:10.1107/97809553602060000695](https://doi.org/10.1107/97809553602060000695)<br>
  Ideal backbone bond lengths and angles (ModelValidate, FitModel).
- Bondi A (1964) van der Waals Volumes and Radii. *The Journal of Physical Chemistry* 68:441-451. [doi:10.1021/j100785a001](https://doi.org/10.1021/j100785a001)<br>
  Van der Waals radii of the clash count (ModelValidate, FitModel).
- Cordero B, Gomez V, Platero-Prats AE, Reves M, Echeverria J, Cremades E, Barragan F, Alvarez S (2008) Covalent radii revisited. *Dalton Transactions*, 2832-2838. [doi:10.1039/b801115j](https://doi.org/10.1039/b801115j)<br>
  Covalent radii: bonds of a model found by distance (ModelValidate, FitModel).
- Word JM, Lovell SC, Richardson JS, Richardson DC (1999) Asparagine and glutamine: using hydrogen atom contacts in the choice of side-chain amide orientation. *Journal of Molecular Biology* 285:1735-1747. [doi:10.1006/jmbi.1998.2401](https://doi.org/10.1006/jmbi.1998.2401)<br>
  Reduce's placement of hydrogens, as MolProbity's all-atom clashscore uses it (ModelValidate, Exemplar: modelh).
- Henderson R (2013) Avoiding the pitfalls of single particle cryo-electron microscopy: Einstein from noise. *Proceedings of the National Academy of Sciences* 110:18037-18041. [doi:10.1073/pnas.1314449110](https://doi.org/10.1073/pnas.1314449110)<br>
  Einstein from noise: references that pull noise into a structure (the wiki pages on Refine3D and 2D classification).
- Storey JD (2002) A Direct Approach to False Discovery Rates. *Journal of the Royal Statistical Society Series B* 64:479-498. [doi:10.1111/1467-9868.00346](https://doi.org/10.1111/1467-9868.00346)<br>
  The false discovery rate of the particle scores (MapScore).
- Efron B, Tibshirani R, Storey JD, Tusher V (2001) Empirical Bayes Analysis of a Microarray Experiment. *Journal of the American Statistical Association* 96:1151-1160. [doi:10.1198/016214501753382129](https://doi.org/10.1198/016214501753382129)<br>
  The local false discovery rate, the probability that a particle is real (MapScore).
- Wilson EB (1927) Probable Inference, the Law of Succession, and Statistical Inference. *Journal of the American Statistical Association* 22:209-212. [doi:10.1080/01621459.1927.10502953](https://doi.org/10.1080/01621459.1927.10502953)<br>
  Wilson score intervals of the share of real particles (MapScore).

**Atomic model refinement**

- Long F, Nicholls RA, Emsley P, Gražulis S, Merkys A, Vaitkus A, Murshudov GN (2017) AceDRG: a stereochemical description generator for ligands. *Acta Crystallographica Section D* 73:112-122. [doi:10.1107/S2059798317000067](https://doi.org/10.1107/S2059798317000067)<br>
  Restraint dictionaries of new ligands read in the monomer-library format AceDRG writes (ligandcif.py; Exemplar, RefineModel ligand_restraints).
- Riniker S, Landrum GA (2015) Better Informed Distance Geometry: Using What We Know To Improve Conformation Generation. *Journal of Chemical Information and Modeling* 55:2562-2574. [doi:10.1021/acs.jcim.5b00654](https://doi.org/10.1021/acs.jcim.5b00654)<br>
  ETKDG: the 3D conformer of a ligand made from a SMILES or a drawn molecule (RDKit; ligandcif.py restraints).
- Halgren TA (1996) Merck molecular force field. I. Basis, form, scope, parameterization, and performance of MMFF94. *Journal of Computational Chemistry* 17:490-519. [doi:10.1002/(SICI)1096-987X(199604)17:5/6<490::AID-JCC1>3.0.CO;2-P](https://doi.org/10.1002/(SICI)1096-987X(199604)17:5/6<490::AID-JCC1>3.0.CO;2-P)<br>
  MMFF94: the ligand conformer optimised before its bond lengths and angles become restraints (RDKit; ligandcif.py).
- Rappe AK, Casewit CJ, Colwell KS, Goddard WA, Skiff WM (1992) UFF, a full periodic table force field for molecular mechanics and molecular dynamics simulations. *Journal of the American Chemical Society* 114:10024-10035. [doi:10.1021/ja00051a040](https://doi.org/10.1021/ja00051a040)<br>
  UFF: the organic atoms of a metal-containing ligand (HEM) optimised where MMFF94 has no parameters (RDKit; ligandcif.py).
- Kabsch W (1976) A solution for the best rotation to relate two sets of vectors. *Acta Crystallographica Section A* 32:922-923. [doi:10.1107/S0567739476001873](https://doi.org/10.1107/S0567739476001873)<br>
  Least-squares superposition of paired C-alpha atoms (superpose.py; Exemplar Superpose, Copy from reference, NCS).
- Shrake A, Rupley JA (1973) Environment and exposure to solvent of protein atoms. Lysozyme and insulin. *Journal of Molecular Biology* 79:351-371. [doi:10.1016/0022-2836(73)90011-9](https://doi.org/10.1016/0022-2836(73)90011-9)<br>
  Solvent-accessible surface by dots: buried interface area per chain pair (StatePathway, Interfaces, ModelMorph).
- Krissinel E, Henrick K (2007) Inference of macromolecular assemblies from crystalline state. *Journal of Molecular Biology* 372:774-797. [doi:10.1016/j.jmb.2007.05.022](https://doi.org/10.1016/j.jmb.2007.05.022)<br>
  PISA: interface area, solvation energy, P-value, CSS, hydrogen bonds and salt bridges of an interface (Interfaces; ModelMorph's interfaces per frame and its hydrogen bonds and salt bridges between frames).
- Chothia C (1976) The nature of the accessible and buried surfaces in proteins. *Journal of Molecular Biology* 105:1-12. [doi:10.1016/0022-2836(76)90191-1](https://doi.org/10.1016/0022-2836(76)90191-1)<br>
  The atomic radii of the accessible surface (the NACCESS set; Interfaces).
- Chawla M, Kalra U, Petta A, Sharma S, Shaikh AR, Cavallo L, Oliva R (2025) COCOMAPS 2.0: a web server for identifying, analyzing, and visualizing atomic interactions at the interface of biomolecular complexes. *Bioinformatics* 41:btaf606. [doi:10.1093/bioinformatics/btaf606](https://doi.org/10.1093/bioinformatics/btaf606)<br>
  The interaction classes of interface contacts: pi-pi, cation-pi, CH-pi, polar and apolar contacts (Interfaces).
- Zyla DS (2026) fastPISA: local PISA interface analysis. *Software*. <https://github.com/dzyla/fastPISA><br>
  The interface analysis ported into Interfaces: its definitions and fitted constants (also ModelMorph's interfaces per frame).
- Jumper J, Evans R, Pritzel A, Green T, Figurnov M, Ronneberger O, Tunyasuvunakool K, Bates R, Žídek A, Potapenko A, et al. (2021) Highly accurate protein structure prediction with AlphaFold. *Nature* 596:583-589. [doi:10.1038/s41586-021-03819-2](https://doi.org/10.1038/s41586-021-03819-2)<br>
  AlphaFold: the predicted structures, their pLDDT and predicted aligned error (ModelFromSequence); its invariant point attention in Structor's stage-2 network.
- Oeffner RD, Croll TI, Millán C, Poon BK, Schlicksup CJ, Read RJ, Terwilliger TC (2022) Putting AlphaFold models to work with phenix.process_predicted_model and ISOLDE. *Acta Crystallographica Section D* 78:1303-1314. [doi:10.1107/S2059798322010026](https://doi.org/10.1107/S2059798322010026)<br>
  Predicted models cut into rigid domains by graph clustering of their predicted aligned error, and B factors from the pLDDT (ModelFromSequence, ModelValidate).
- Hiranuma N, Park H, Baek M, Anishchenko I, Dauparas J, Baker D (2021) Improved protein structure refinement guided by deep learning based accuracy estimation. *Nature Communications* 12:1340. [doi:10.1038/s41467-021-21511-x](https://doi.org/10.1038/s41467-021-21511-x)<br>
  The coordinate error estimated from a predicted lDDT, behind the pLDDT-to-B conversion (ModelValidate).
- Fadini A, Li M, McCoy AJ, Banjara S, Okumura H, Napier E, Fontana P, Khan AR, Jovine L, Terwilliger TC, et al. (2026) AlphaFold as a prior: experimental structure determination conditioned on a pretrained neural network. *Nature Methods* 23:785-795. [doi:10.1038/s41592-026-03047-4](https://doi.org/10.1038/s41592-026-03047-4)<br>
  The idea of refining against experimental data with a structure prediction as the prior (RefineModel prior; done here without a network: the prediction's domains, PAE and pLDDT as restraints).
- Raghu R, Levy A, Wetzstein G, Zhong ED (2025) Multiscale guidance of protein structure prediction with heterogeneous cryo-EM data. *Advances in Neural Information Processing Systems 38*, 11329-11357. [doi:10.52202/085713-0344](https://doi.org/10.52202/085713-0344)<br>
  A prediction guided by a cryo-EM map coarse to fine (RefineModel prior: rigid domains at low resolution first, the prior strongest at the coarse blur levels; RefineModel global_fit: its global term, optimal transport between the model and the map as point clouds, here on rigid domains).
- Cuturi M (2013) Sinkhorn distances: lightspeed computation of optimal transport. *Advances in Neural Information Processing Systems 26*. <https://papers.nips.cc/paper_files/paper/2013/hash/af21d0c97db2e27e13572cbf59eb343d-Abstract.html><br>
  Entropic optimal transport by Sinkhorn iterations (RefineModel global_fit: the model's residues sent onto the map's density).
- Chizat L, Peyré G, Schmitzer B, Vialard FX (2018) Scaling algorithms for unbalanced optimal transport problems. *Mathematics of Computation* 87:2563-2609. [doi:10.1090/mcom/3303](https://doi.org/10.1090/mcom/3303)<br>
  Unbalanced transport with KL-relaxed marginals (RefineModel global_fit: density the model lacks and residues the map lacks need not be matched).
- Feydy J, Séjourné T, Vialard FX, Amari S, Trouvé A, Peyré G (2019) Interpolating between optimal transport and MMD using Sinkhorn divergences. *Proceedings of Machine Learning Research (AISTATS 2019)* 89:2681-2690. <https://proceedings.mlr.press/v89/feydy19a.html><br>
  Debiased Sinkhorn divergence: the blur's pull to the centre removed with the cloud's transport onto itself (RefineModel global_fit).
- Croll TI (2018) ISOLDE: a physically realistic environment for model building into low-resolution electron-density maps. *Acta Crystallographica Section D* 74:519-530. [doi:10.1107/S2059798318002425](https://doi.org/10.1107/S2059798318002425)<br>
  Restraining a model to a reference while fitting a low-resolution map (RefineModel prior); atoms pulled during a running refinement (the tug), interactive flexible fitting and the validation markers of the model editor (modelzone, modelflex, modelmarkers).
- Emsley P, Lohkamp B, Scott WG, Cowtan K (2010) Features and development of Coot. *Acta Crystallographica Section D* 66:486-501. [doi:10.1107/S0907444910007493](https://doi.org/10.1107/S0907444910007493)<br>
  The model editor's view, mouse, keys and map colours, the Coot look and rendering mode, and its real-space refinement of a zone with rotamer, peptide-flip, rigid-body and terminal-residue fitting (the Refine model page's Edit tab and Exemplar: modelzone, modeltools, modelbuild).
- Yamashita K, Palmer CM, Burnley T, Murshudov GN (2021) Cryo-EM single-particle structure refinement and map calculation using Servalcat. *Acta Crystallographica Section D* 77:1282-1291. [doi:10.1107/S2059798321009475](https://doi.org/10.1107/S2059798321009475)<br>
  Refinement against the map's Fourier coefficients with half-map-based weighting: the alternative route to real-space refinement named on the RefineModel page.
- Croll TI, Read RJ (2021) Adaptive Cartesian and torsional restraints for interactive model rebuilding. *Acta Crystallographica Section D* 77:438-446. [doi:10.1107/S2059798321001145](https://doi.org/10.1107/S2059798321001145)<br>
  Robust distance restraints to a reference model whose pull levels off far from the target (RefineModel prior).
- Nicholls RA, Fischer M, McNicholas S, Murshudov GN (2014) Conformation-independent structural comparison of macromolecules with ProSMART. *Acta Crystallographica Section D* 70:2487-2499. [doi:10.1107/S1399004714016241](https://doi.org/10.1107/S1399004714016241)<br>
  Local interatomic distance restraints to a reference structure with a robust loss (RefineModel prior).
- Clauset A, Newman MEJ, Moore C (2004) Finding community structure in very large networks. *Physical Review E* 70:066111. [doi:10.1103/PhysRevE.70.066111](https://doi.org/10.1103/PhysRevE.70.066111)<br>
  Greedy modularity clustering of the PAE graph into domains (ModelFromSequence).
- Newman MEJ, Girvan M (2004) Finding and evaluating community structure in networks. *Physical Review E* 69:026113. [doi:10.1103/PhysRevE.69.026113](https://doi.org/10.1103/PhysRevE.69.026113)<br>
  The modularity a domain split maximises (ModelFromSequence).
- Blondel VD, Guillaume JL, Lambiotte R, Lefebvre E (2008) Fast unfolding of communities in large networks. *Journal of Statistical Mechanics: Theory and Experiment* 2008:P10008. [doi:10.1088/1742-5468/2008/10/P10008](https://doi.org/10.1088/1742-5468/2008/10/P10008)<br>
  The move gain by which domain boundaries are refined residue by residue (ModelFromSequence).
- Mallat SG, Zhang Z (1993) Matching pursuits with time-frequency dictionaries. *IEEE Transactions on Signal Processing* 41:3397-3415. [doi:10.1109/78.258082](https://doi.org/10.1109/78.258082)<br>
  Greedy placement, the best-scoring fragment first and the density it explains removed before the next (ModelFromSequence).
- Gotoh O (1982) An improved algorithm for matching biological sequences. *Journal of Molecular Biology* 162:705-708. [doi:10.1016/0022-2836(82)90398-9](https://doi.org/10.1016/0022-2836(82)90398-9)<br>
  Sequence alignment with affine gap costs: a predicted structure put on the query sequence (ModelFromSequence).
- Henikoff S, Henikoff JG (1992) Amino acid substitution matrices from protein blocks. *Proceedings of the National Academy of Sciences of the USA* 89:10915-10919. [doi:10.1073/pnas.89.22.10915](https://doi.org/10.1073/pnas.89.22.10915)<br>
  The BLOSUM62 substitution matrix of the sequence alignment (ModelFromSequence).
- Kyte J, Doolittle RF (1982) A simple method for displaying the hydropathic character of a protein. *Journal of Molecular Biology* 157:105-132. [doi:10.1016/0022-2836(82)90515-0](https://doi.org/10.1016/0022-2836(82)90515-0)<br>
  The hydropathy scale of the Studio's hydrophobicity colouring.
- Varki A, Cummings RD, Aebi M, Packer NH, Seeberger PH, Esko JD, Stanley P, Hart G, Darvill A, Kinoshita T, et al. (2015) Symbol Nomenclature for Graphical Representations of Glycans. *Glycobiology* 25:1323-1324. [doi:10.1093/glycob/cwv091](https://doi.org/10.1093/glycob/cwv091)<br>
  The shapes and colours of the Studio's glycan symbols (SNFG).
- Neelamegham S, Aoki-Kinoshita K, Bolton E, Frank M, Lisacek F, Lütteke T, O'Boyle N, Packer NH, Stanley P, Toukach P, et al. (2019) Updates to the Symbol Nomenclature for Glycans guidelines. *Glycobiology* 29:620-624. [doi:10.1093/glycob/cwz045](https://doi.org/10.1093/glycob/cwz045)<br>
  The SNFG table (2019) the Studio's glycan symbols follow.
- Thieker DF, Hadden JA, Schulten K, Woods RJ (2016) 3D implementation of the symbol nomenclature for graphical representation of glycans. *Glycobiology* 26:786-787. [doi:10.1093/glycob/cww076](https://doi.org/10.1093/glycob/cww076)<br>
  The Studio's 3D glycan symbols at the ring centres, turned with the ring (3D-SNFG).
- Labesse G, Colloc'h N, Pothier J, Mornon JP (1997) P-SEA: a new efficient assignment of secondary structure from C alpha trace of proteins. *Bioinformatics* 13:291-295. [doi:10.1093/bioinformatics/13.3.291](https://doi.org/10.1093/bioinformatics/13.3.291)<br>
  Secondary structure from the C-alpha trace: the cartoon's helices and strands (web/modelgeom.js secondary).
- Wang W, Juttler B, Zheng D, Liu Y (2008) Computation of rotation minimizing frames. *ACM Transactions on Graphics* 27:1-18. [doi:10.1145/1330511.1330513](https://doi.org/10.1145/1330511.1330513)<br>
  The modern cartoon's frames along the ribbon (double reflection; web/modelgeom.js modernSegment).
- Tien MZ, Meyer AG, Sydykova DK, Spielman SJ, Wilke CO (2013) Maximum allowed solvent accessibilites of residues in proteins. *PLoS ONE* 8:e80635. [doi:10.1371/journal.pone.0080635](https://doi.org/10.1371/journal.pone.0080635)<br>
  The residues' largest solvent-accessible areas: relative burial in the Studio's colouring (web/studiocolour.js burial).
- Shannon RD (1976) Revised effective ionic radii and systematic studies of interatomic distances in halides and chalcogenides. *Acta Crystallographica Section A* 32:751-767. [doi:10.1107/S0567739476001551](https://doi.org/10.1107/S0567739476001551)<br>
  The ionic radii the Studio draws ions with (ions size ionic; web/studiocolour.js IONIC).
- Thompson JD, Gibson TJ, Plewniak F, Jeanmougin F, Higgins DG (1997) The CLUSTAL_X windows interface: flexible strategies for multiple sequence alignment aided by quality analysis tools. *Nucleic Acids Research* 25:4876-4882. [doi:10.1093/nar/25.24.4876](https://doi.org/10.1093/nar/25.24.4876)<br>
  The residue colours of the Studio's Clustal X scheme (web/studiocolour.js CLUSTAL).
- Connolly ML (1983) Solvent-accessible surfaces of proteins and nucleic acids. *Science* 221:709-713. [doi:10.1126/science.6879170](https://doi.org/10.1126/science.6879170)<br>
  The solvent excluded (molecular) surface of a probe the Studio draws.
- Shannon CE (1948) A mathematical theory of communication. *Bell System Technical Journal* 27:379-423. [doi:10.1002/j.1538-7305.1948.tb01338.x](https://doi.org/10.1002/j.1538-7305.1948.tb01338.x)<br>
  The entropy of an alignment column (the Studio's conservation colouring).
- Henikoff S, Henikoff JG (1994) Position-based sequence weights. *Journal of Molecular Biology* 243:574-578. [doi:10.1016/0022-2836(94)90032-9](https://doi.org/10.1016/0022-2836(94)90032-9)<br>
  The sequence weights of the Studio's conservation colouring.
- Pei J, Grishin NV (2001) AL2CO: calculation of positional conservation in a protein sequence alignment. *Bioinformatics* 17:700-712. [doi:10.1093/bioinformatics/17.8.700](https://doi.org/10.1093/bioinformatics/17.8.700)<br>
  The entropy-based conservation measure with a gap cutoff, here with position-based sequence weights (the Studio's conservation colouring).
- Needleman SB, Wunsch CD (1970) A general method applicable to the search for similarities in the amino acid sequence of two proteins. *Journal of Molecular Biology* 48:443-453. [doi:10.1016/0022-2836(70)90057-4](https://doi.org/10.1016/0022-2836(70)90057-4)<br>
  The global alignment of a model chain to an alignment's first sequence (the Studio's conservation colouring).
- Afonine PV, Poon BK, Read RJ, Sobolev OV, Terwilliger TC, Urzhumtsev A, Adams PD (2018) Real-space refinement in PHENIX for cryo-EM and crystallography. *Acta Crystallographica Section D* 74:531-544. [doi:10.1107/S2059798318006551](https://doi.org/10.1107/S2059798318006551)<br>
  The atom-centred map target and whole-model weight trials of real-space refinement (RefineModel); Phenix only as a yardstick.
- Berkholz DS, Shapovalov MV, Dunbrack RL, Karplus PA (2009) Conformation dependence of backbone geometry in proteins. *Structure* 17:1316-1325. [doi:10.1016/j.str.2009.08.012](https://doi.org/10.1016/j.str.2009.08.012)<br>
  The conformation-dependent library of backbone angles and bonds (RefineModel cdl).
- Moriarty NW, Tronrud DE, Adams PD, Karplus PA (2014) Conformation-dependent backbone geometry restraints set a new standard for protein crystallographic refinement. *The FEBS Journal* 281:4061-4071. [doi:10.1111/febs.12860](https://doi.org/10.1111/febs.12860)<br>
  The CDL v1.2 table (from cctbx, BSD-style LBNL; restraint_data/SOURCES.json has its commit) and its use as refinement restraints (RefineModel cdl).
- Terwilliger TC, Read RJ, Adams PD, Brunger AT, Afonine PV, Grosse-Kunstleve RW, Hung LW (2012) Improved crystallographic models through iterated local density-guided model deformation and reciprocal-space refinement. *Acta Crystallographica Section D* 68:861-870. [doi:10.1107/S0907444912015636](https://doi.org/10.1107/S0907444912015636)<br>
  Morphing: the smooth, density-guided shift field of RefineModel's morph stage, which pulls displaced parts of a docked model into their density.
- Terwilliger TC, Adams PD, Afonine PV, Sobolev OV (2018) A fully automatic method yielding initial models from high-resolution cryo-electron microscopy maps. *Nature Methods* 15:905-908. [doi:10.1038/s41592-018-0173-1](https://doi.org/10.1038/s41592-018-0173-1)<br>
  Prior art of map-to-model building (phenix.map_to_model): residues reproduced by resolution on 476 maps (wiki page map-to-model).
- Pfab J, Phan NM, Si D (2021) DeepTracer for fast de novo cryo-EM protein structure modeling and special studies on CoV-related complexes. *Proceedings of the National Academy of Sciences* 118:e2017525118. [doi:10.1073/pnas.2017525118](https://doi.org/10.1073/pnas.2017525118)<br>
  Prior art: a voxel network predicting atoms and residue types, then chains traced from them (wiki page map-to-model).
- He J, Lin P, Chen J, Cao H, Huang SY (2022) Model building of protein complexes from intermediate-resolution cryo-EM maps with deep learning-guided automatic assembly. *Nature Communications* 13:4066. [doi:10.1038/s41467-022-31748-9](https://doi.org/10.1038/s41467-022-31748-9)<br>
  Prior art (EMBuild): predicted chain structures fitted on a main-chain probability map at 4-8 A (wiki page map-to-model).
- He J, Li T, Huang SY (2023) Improvement of cryo-EM maps by simultaneous local and non-local deep learning. *Nature Communications* 14:3217. [doi:10.1038/s41467-023-39031-1](https://doi.org/10.1038/s41467-023-39031-1)<br>
  Prior art (EMReady): automatic model building used to compare processed versions of one map (wiki page map-to-model).
- Jamali K, Käll L, Zhang R, Brown A, Kimanius D, Scheres SHW (2024) Automated model building and protein identification in cryo-EM maps. *Nature* 628:450-457. [doi:10.1038/s41586-024-07215-4](https://doi.org/10.1038/s41586-024-07215-4)<br>
  Prior art (ModelAngelo): a graph network over residue frames with sequence, HMM sequence search; the comparison of the wiki page map-to-model.
- Giri N, Cheng J (2024) De novo atomic protein structure modeling for cryoEM density maps using 3D transformer and HMM. *Nature Communications* 15:5511. [doi:10.1038/s41467-024-49647-6](https://doi.org/10.1038/s41467-024-49647-6)<br>
  Prior art (Cryo2Struct): a voxel transformer and an HMM that aligns the sequence to C-alphas (wiki page map-to-model).
- Mondal D, Kumar V, Satler T, Ramachandran R, Saltzberg D, Chemmama I, Pilla KB, Echeverria I, Webb BM, Gupta M, et al. (2025) Recognizing amino acid sidechains in a medium-resolution cryo-electron density map. *Protein Science* 34:e70217. [doi:10.1002/pro.70217](https://doi.org/10.1002/pro.70217)<br>
  Prior art (EMSequenceFinder): sequence assignment to traced fragments with a density network and a secondary-structure prior (wiki page map-to-model).
- Su B, Huang K, Peng Z, Amunts A, Yang J (2026) CryoAtom improves model building for cryo-EM. *Nature Structural & Molecular Biology* 33:351-361. [doi:10.1038/s41594-025-01713-3](https://doi.org/10.1038/s41594-025-01713-3)<br>
  Prior art (CryoAtom): a trunk adapted from AlphaFold2's architecture, with local attention and a 3D rotary position embedding (wiki page map-to-model).
- Dauparas J, Anishchenko I, Bennett N, Bai H, Ragotte RJ, Milles LF, Wicky BIM, Courbet A, de Haas RJ, Bethel N, et al. (2022) Robust deep learning-based protein sequence design using ProteinMPNN. *Science* 378:49-56. [doi:10.1126/science.add2187](https://doi.org/10.1126/science.add2187)<br>
  A network after ProteinMPNN's C-alpha-only architecture computes Structor's optional residue-type profile of the traced chains (no weights for it ship with Celeris).
- Roseman AM (2000) Docking structures of domains into maps from cryo-electron microscopy using local correlation. *Acta Crystallographica Section D* 56:1332-1340. [doi:10.1107/S0907444900010908](https://doi.org/10.1107/S0907444900010908)<br>
  Local correlation inside the model's footprint, the global docking score (FitModel).
- Tirion MM (1996) Large Amplitude Elastic Motions in Proteins from a Single-Parameter, Atomic Analysis. *Physical Review Letters* 77:1905-1908. [doi:10.1103/PhysRevLett.77.1905](https://doi.org/10.1103/PhysRevLett.77.1905)<br>
  An elastic network of springs between near atoms (ModelMorph: the model bends little where the density is weak).
- Atilgan AR, Durell SR, Jernigan RL, Demirel MC, Keskin O, Bahar I (2001) Anisotropy of Fluctuation Dynamics of Proteins with an Elastic Network Model. *Biophysical Journal* 80:505-515. [doi:10.1016/S0006-3495(01)76033-X](https://doi.org/10.1016/S0006-3495(01)76033-X)<br>
  The anisotropic network model: C-alpha springs within a distance cutoff, charged along each pair's direction (ModelMorph, StatePathway).
- Hayward S, Berendsen HJC (1998) Systematic analysis of domain motions in proteins from conformational change: new results on citrate synthase and T4 lysozyme. *Proteins* 30:144-154. [doi:10.1002/(SICI)1097-0134(19980201)30:2<144::AID-PROT4>3.0.CO;2-N](https://doi.org/10.1002/(SICI)1097-0134(19980201)30:2<144::AID-PROT4>3.0.CO;2-N)<br>
  Domains as clusters of local rotations, screw axes and hinge residues (DynDom; ModelMorph).
- Moriarty NW, Grosse-Kunstleve RW, Adams PD (2009) electronic Ligand Builder and Optimization Workbench (eLBOW): a tool for ligand coordinate and restraint generation. *Acta Crystallographica Section D* 65:1074-1080. [doi:10.1107/S0907444909029436](https://doi.org/10.1107/S0907444909029436)<br>
  How many of geostd's monomer restraints were made (geostd, BSD-style LBNL; restraint_data/SOURCES.json has its commit; RefineModel).
- Vagin AA, Steiner RA, Lebedev AA, Potterton L, McNicholas S, Long F, Murshudov GN (2004) REFMAC5 dictionary: organization of prior chemical knowledge and guidelines for its use. *Acta Crystallographica Section D* 60:2184-2195. [doi:10.1107/S0907444904023510](https://doi.org/10.1107/S0907444904023510)<br>
  The monomer-library dictionary format ligand restraints are read in (ligandcif.py; RefineModel ligand_restraints, also inherited from the model's job).
- Moriarty NW, Case DA, Liebschner D, Adams PD (2026) Validated ligand geometries for macromolecular refinement restraints and molecular-mechanics force fields. *Acta Crystallographica Section D* 82:216-226. [doi:10.1107/S2059798326000975](https://doi.org/10.1107/S2059798326000975)<br>
  The validated ligand geometries around geostd, the source of the restraints for modified residues, nucleotides, sugars and ligands (RefineModel).
- Hintze BJ, Lewis SM, Richardson JS, Richardson DC (2016) Molprobity's ultimate rotamer-library distributions for model validation. *Proteins* 84:1177-1189. [doi:10.1002/prot.25039](https://doi.org/10.1002/prot.25039)<br>
  Top8000 rotamer distributions and their contours (reference_data, CC-BY-4.0; RefineModel, ModelValidate).
- Williams CJ, Headd JJ, Moriarty NW, Prisant MG, Videau LL, Deis LN, Verma V, Keedy DA, Hintze BJ, Chen VB, et al. (2018) MolProbity: More and better reference data for improved all-atom structure validation. *Protein Science* 27:293-315. [doi:10.1002/pro.3330](https://doi.org/10.1002/pro.3330)<br>
  Top8000 Ramachandran distributions (reference_data, CC-BY-4.0; RefineModel, ModelValidate); the CaBLAM measures (ModelValidate).
- Word JM, Lovell SC, LaBean TH, Taylor HC, Zalis ME, Presley BK, Richardson JS, Richardson DC (1999) Visualizing and quantifying molecular goodness-of-fit: small-probe contact dots with explicit hydrogen atoms. *Journal of Molecular Biology* 285:1711-1733. [doi:10.1006/jmbi.1998.2400](https://doi.org/10.1006/jmbi.1998.2400)<br>
  Van der Waals radii with explicit hydrogens: the contact term and clash count of RefineModel; Probe's contact rules of the all-atom clashscore (ModelValidate, Exemplar: modelh).
- Parsons J, Holmes JB, Rojas JM, Tsai J, Strauss CEM (2005) Practical conversion from torsion space to Cartesian space for in silico protein synthesis. *Journal of Computational Chemistry* 26:1063-1068. [doi:10.1002/jcc.20237](https://doi.org/10.1002/jcc.20237)<br>
  NeRF placement of atoms from bond, angle and torsion: residues added at a chain end and sugars on a glycan (modelbuild).
- Canutescu AA, Dunbrack RL Jr (2003) Cyclic coordinate descent: A robotics algorithm for protein loop closure. *Protein Science* 12:963-972. [doi:10.1110/ps.0242703](https://doi.org/10.1110/ps.0242703)<br>
  Cyclic coordinate descent: the Edit tab's Rebuild closing a resampled stretch onto the residues either side (modelrebuild).
- Davis IW, Arendall WB, Richardson DC, Richardson JS (2006) The backrub motion: how protein backbone shrugs when a sidechain dances. *Structure* 14:265-274. [doi:10.1016/j.str.2005.10.007](https://doi.org/10.1016/j.str.2005.10.007)<br>
  The backrub move of the Refine model page's Edit tab (modeltools).
- Emsley P, Crispin M (2018) Structural analysis of glycoproteins: building N-linked glycans with Coot. *Acta Crystallographica Section D: Structural Biology* 74:256-263. [doi:10.1107/S2059798318005119](https://doi.org/10.1107/S2059798318005119)<br>
  N-linked glycan trees built sugar by sugar in the map (Next sugar / Build tree; modelbuild, glycans).

**Map post-processing**

- Terwilliger TC, Ludtke SJ, Read RJ, Adams PD, Afonine PV (2020) Improvement of cryo-EM maps by density modification. *Nature Methods* 17:923-927. [doi:10.1038/s41592-020-0914-9](https://doi.org/10.1038/s41592-020-0914-9)<br>
  Density modification of half maps, as Phenix resolve_cryo_em (DensityModify, Refine3D ref_denmod).

- Ramani S, Blu T, Unser M (2008) Monte-Carlo SURE: a black-box optimization of regularization parameters for general denoising algorithms. *IEEE Transactions on Image Processing* 17:1540-1554. [doi:10.1109/TIP.2008.2001404](https://doi.org/10.1109/TIP.2008.2001404)<br>
  Monte Carlo Stein (SURE) estimate of a modification's covariance with the signal from one half map alone (ref_denmod of Refine3D / LocalRefine / HeteroRefine / MultiBody / TomoRefine3D).
- Zhang KYJ, Main P (1990) Histogram matching as a new density modification technique for phase refinement and extension of protein molecules. *Acta Crystallographica Section A* 46:41-46. [doi:10.1107/S0108767389009311](https://doi.org/10.1107/S0108767389009311)<br>
  The density histogram of known protein structures as the prior of density modification (DensityModify prior library / auto).
- Bovy J, Hogg DW, Roweis ST (2011) Extreme deconvolution: Inferring complete distribution functions from noisy, heterogeneous and incomplete observations. *The Annals of Applied Statistics* 5:1657-1677. [doi:10.1214/10-AOAS439](https://doi.org/10.1214/10-AOAS439)<br>
  Extreme deconvolution: the density prior fitted with the noise deconvolved.
- McMullan G, Faruqi AR, Henderson R (2016) Direct Electron Detectors. *Methods in Enzymology* 579:1-17. [doi:10.1016/bs.mie.2016.05.056](https://doi.org/10.1016/bs.mie.2016.05.056)<br>
  Detector MTF, and the ideal detector's sinc limit (Sharpen mtf).
- Kucukelbir A, Sigworth FJ, Tagare HD (2014) Quantifying the local resolution of cryo-EM density maps. *Nature Methods* 11:63-65. [doi:10.1038/nmeth.2727](https://doi.org/10.1038/nmeth.2727)<br>
  ResMap, local resolution by local statistical tests (the wiki page on masks and sharpening).
- Forsberg BO, Shah PNM, Burt A (2023) A robust normalized local filter to estimate compositional heterogeneity directly from cryo-EM maps. *Nature Communications* 14:5802. [doi:10.1038/s41467-023-41478-1](https://doi.org/10.1038/s41467-023-41478-1)<br>
  OccuPy's local scale of a map and the maps amplified or attenuated by it (Map tools local_scale / amplify / attenuate, for display).
- Jakobi AJ, Wilmanns M, Sachse C (2017) Model-based local density sharpening of cryo-EM maps. *eLife* 6:e27131. [doi:10.7554/eLife.27131](https://doi.org/10.7554/eLife.27131)<br>
  LocScale, local amplitude scaling to a model map in windows (Sharpen local model; the wiki page on masks and sharpening).
- Bharadwaj A, de Bruin R, Jakobi AJ (2026) Confidence-guided cryo-EM map optimisation with LocScale-2.0. *Nature Communications* 17:8778. [doi:10.1038/s41467-026-75327-8](https://doi.org/10.1038/s41467-026-75327-8)<br>
  Model-free local amplitude scaling to a reference profile (Sharpen local model_free).
- Bharadwaj A, Jakobi AJ (2022) Electron scattering properties of biological macromolecules and their use for cryo-EM map sharpening. *Faraday Discussions* 240:168-183. [doi:10.1039/d2fd00078d](https://doi.org/10.1039/d2fd00078d)<br>
  The radial amplitude profile of proteins from electron scattering factors (Sharpen local model_free).
- Wilson AJC (1949) The probability distribution of X-ray intensities. *Acta Crystallographica* 2:318-321. [doi:10.1107/S0365110X49000813](https://doi.org/10.1107/S0365110X49000813)<br>
  Mean scattered intensity of randomly placed atoms: the generic reference falloff (Sharpen local model_free).
- Sanchez-Garcia R, Gomez-Blanco J, Cuervo A, Carazo JM, Sorzano COS, Vargas J (2021) DeepEMhancer: a deep learning solution for cryo-EM volume post-processing. *Communications Biology* 4:874. [doi:10.1038/s42003-021-02399-1](https://doi.org/10.1038/s42003-021-02399-1)<br>
  DeepEMhancer, map post-processing by a trained network (the wiki page on masks and sharpening).

**Helical reconstruction**

- Egelman EH (2000) A robust algorithm for the reconstruction of helical filaments using single-particle methods. *Ultramicroscopy* 85:225-234. [doi:10.1016/S0304-3991(00)00062-0](https://doi.org/10.1016/S0304-3991(00)00062-0)<br>
  Iterative helical real-space reconstruction: the screw imposed in real space after every solve.
- He S, Scheres SHW (2017) Helical reconstruction in RELION. *Journal of Structural Biology* 198:163-176. [doi:10.1016/j.jsb.2017.02.003](https://doi.org/10.1016/j.jsb.2017.02.003)<br>
  RELION's helical conventions, priors and symmetrisation (filament picking, helical Refine3D, HelicalSearch).
- Pothula KR, Smyrnova D, Schröder GF (2019) Clustering cryo-EM images of helical protein polymers for helical reconstructions. *Ultramicroscopy* 203:132-138. [doi:10.1016/j.ultramic.2018.12.009](https://doi.org/10.1016/j.ultramic.2018.12.009)<br>
  Filaments sorted by the distribution of their segments over the 2D classes (Class2D filament_groups).
- Klug A, Crick FHC, Wyckoff HW (1958) Diffraction by helical structures. *Acta Crystallographica* 11:199-213. [doi:10.1107/S0365110X58000517](https://doi.org/10.1107/S0365110X58000517)<br>
  Layer lines and Bessel orders of a helix (helical power spectra: predicted layer lines).
- Desfosses A, Ciuffa R, Gutsche I, Sachse C (2014) SPRING - An image processing package for single-particle based helical reconstruction from electron cryomicrographs. *Journal of Structural Biology* 185:15-26. [doi:10.1016/j.jsb.2013.11.003](https://doi.org/10.1016/j.jsb.2013.11.003)<br>
  Summed power spectra of aligned segments for indexing a helix (helical power spectra of a filament Class2D / Extract).
- DeRosier DJ, Moore PB (1970) Reconstruction of three-dimensional images from electron micrographs of structures with helical symmetry. *Journal of Molecular Biology* 52:355-369. [doi:10.1016/0022-2836(70)90036-7](https://doi.org/10.1016/0022-2836(70)90036-7)<br>
  Helical symmetry as a screw: the projection at azimuth alpha + k twist is the one at alpha moved by k rise (HelicalScan).
- Wagner T, Lusnig L, Pospich S, Stabrin M, Schönfeld F, Raunser S (2020) Two particle-picking procedures for filamentous proteins: SPHIRE-crYOLO filament mode and SPHIRE-STRIPER. *Acta Crystallographica Section D* 76:613-620. [doi:10.1107/S2059798320007342](https://doi.org/10.1107/S2059798320007342)<br>
  Filament picking by line detection and by a trained picker (named on the Filaments wiki page as an alternative).
- Yuksel C, Schaefer S, Keyser J (2011) Parameterization and applications of Catmull-Rom curves. *Computer-Aided Design* 43:747-755. [doi:10.1016/j.cad.2010.08.008](https://doi.org/10.1016/j.cad.2010.08.008)<br>
  The centripetal Catmull-Rom spline through hand-clicked filament points (FilamentPick).
- Diaz R, Rice WJ, Stokes DL (2010) Fourier-Bessel reconstruction of helical assemblies. *Methods in Enzymology* 482:131-165. [doi:10.1016/S0076-6879(10)82005-1](https://doi.org/10.1016/S0076-6879(10)82005-1)<br>
  Indexing layer lines by their Bessel orders: candidate rise / twist from 2D power spectra (helindex.py).
- Scheres SHW (2020) Amyloid structure determination in RELION-3.1. *Acta Crystallographica Section D* 76:94-101. [doi:10.1107/S2059798319016577](https://doi.org/10.1107/S2059798319016577)<br>
  Initial models of amyloids from 2D class averages spanning a crossover (AmyloidInitialModel).

**Tomography and subtomogram averaging**

- Gibson SFF (1998) Constrained elastic surface nets: generating smooth surfaces from binary segmented data. *Medical Image Computing and Computer-Assisted Intervention (MICCAI 1998), LNCS 1496*, 888-898. [doi:10.1007/BFb0056277](https://doi.org/10.1007/BFb0056277)<br>
  The surface nets that triangulate each molecule type's map in Place molecules.
- Mittring M (2007) Finding next gen: CryEngine 2. *ACM SIGGRAPH 2007 Courses*, 97-121. [doi:10.1145/1281500.1281671](https://doi.org/10.1145/1281500.1281671)<br>
  Screen-space ambient occlusion in the Place molecules scene.
- Taubin G (1995) A signal processing approach to fair surface design. *Proceedings of the 22nd annual conference on Computer graphics and interactive techniques (SIGGRAPH '95)*, 351-358. [doi:10.1145/218380.218473](https://doi.org/10.1145/218380.218473)<br>
  The smoothed membrane surfaces of a placement in the Studio (placeseg.taubin).
- McGuire M, Bavoil L (2013) Weighted blended order-independent transparency. *Journal of Computer Graphics Techniques* 2:122-141. <https://jcgt.org/published/0002/02/09/><br>
  The see-through molecules and segmentations (opacity below 100 %) in the Place molecules scene.
- Ermel U, Arghittu SM, Frangakis AS (2022) ArtiaX: an electron tomography toolbox for the interactive handling of sub-tomograms in UCSF ChimeraX. *Protein Science* 31:e4472. [doi:10.1002/pro.4472](https://doi.org/10.1002/pro.4472)<br>
  The ArtiaX particle lists (RELION star) Place molecules writes.
- Castaño-Díez D, Kudryashev M, Arheit M, Stahlberg H (2012) Dynamo: a flexible, user-friendly development tool for subtomogram averaging of cryo-EM data in high-performance computing environments. *Journal of Structural Biology* 178:139-151. [doi:10.1016/j.jsb.2011.12.017](https://doi.org/10.1016/j.jsb.2011.12.017)<br>
  Dynamo's particle tables, tomogram lists, Euler angle convention and integer crops (Import from Dynamo, Crop subtomograms).
- Castaño-Díez D, Kudryashev M, Stahlberg H (2017) Dynamo Catalogue: geometrical tools and data management for particle picking in subtomogram averaging of cryo-electron tomograms. *Journal of Structural Biology* 197:135-144. [doi:10.1016/j.jsb.2016.06.005](https://doi.org/10.1016/j.jsb.2016.06.005)<br>
  Dynamo's geometric models for picking in tomograms - points with a direction (dipoles), spheres, ellipsoids, filaments, surfaces from contours in slices - sampled into particles with orientations (Pick by hand in tomograms).
- Castaño-Díez D (2017) The Dynamo package for tomography and subtomogram averaging: components for MATLAB, GPU computing and EC2 Amazon Web Services. *Acta Crystallographica Section D: Structural Biology* 73:478-487. [doi:10.1107/S2059798317003369](https://doi.org/10.1107/S2059798317003369)<br>
  Dynamo's rounds of alignment and averaging with an adaptive band-pass from the FSC (Subtomogram averaging (3D)).
- Zivanov J, Otón J, Ke Z, von Kügelgen A, Pyle E, Qu K, Morado D, Castaño-Díez D, Zanetti G, Bharat TA, et al. (2022) A Bayesian approach to single-particle electron cryo-tomography in RELION-4.0. *eLife* 11:e83724. [doi:10.7554/eLife.83724](https://doi.org/10.7554/eLife.83724)<br>
  Pseudo-subtomograms as 2D tilt stacks, refined with per-tilt CTF and alignment, and per-particle motion over the tilt series (TomoExtract, TomoRefine3D, TomoCtfRefine, TomoPolish).
- Burt A, Toader B, Warshamanage R, von Kügelgen A, Pyle E, Zivanov J, Kimanius D, Bharat TAM, Scheres SHW (2024) An image processing pipeline for electron cryo-tomography in RELION-5. *FEBS Open Bio* 14:1788-1804. [doi:10.1002/2211-5463.13873](https://doi.org/10.1002/2211-5463.13873)<br>
  RELION-5 tilt-series geometry, STAR files and sphere picking (every tomography job).
- Zheng S, Wolff G, Greenan G, Chen Z, Faas FGA, Bárcena M, Koster AJ, Cheng Y, Agard DA (2022) AreTomo: an integrated software package for automated marker-free, motion-corrected cryo-electron tomographic alignment and reconstruction. *Journal of Structural Biology: X* 6:100068. [doi:10.1016/j.yjsbx.2022.100068](https://doi.org/10.1016/j.yjsbx.2022.100068)<br>
  TomoAlign engine progressive: AreTomo's projection matching against local slab reprojections.
- Mastronarde DN, Held SR (2017) Automated tilt series alignment and tomographic reconstruction in IMOD. *Journal of Structural Biology* 197:102-113. [doi:10.1016/j.jsb.2016.07.011](https://doi.org/10.1016/j.jsb.2016.07.011)<br>
  Fiducial / patch tilt-series alignment in IMOD, the reference TomoAlign was checked against; TomoAlign engine grouped follows its robust fitting, grouped variables and local alignments.
- Aichert A, Berger M, Wang J, Maass N, Doerfler A, Hornegger J, Maier AK (2015) Epipolar Consistency in Transmission Imaging. *IEEE Transactions on Medical Imaging* 34:2205-2219. [doi:10.1109/TMI.2015.2426417](https://doi.org/10.1109/TMI.2015.2426417)<br>
  Consistency of projection pairs without a reconstruction (TomoAlign: the common line along the tilt axis).
- Atkinson D, Hill DLG, Stoyle PNR, Summers PE, Keevil SF (1997) Automatic correction of motion artifacts in magnetic resonance images using an entropy focus criterion. *IEEE Transactions on Medical Imaging* 16:903-910. [doi:10.1109/42.650886](https://doi.org/10.1109/42.650886)<br>
  Retrospective motion correction by image sharpness (TomoAlign engine sharpness).
- Kremer JR, Mastronarde DN, McIntosh JR (1996) Computer Visualization of Three-Dimensional Image Data Using IMOD. *Journal of Structural Biology* 116:71-76. [doi:10.1006/jsbi.1996.0013](https://doi.org/10.1006/jsbi.1996.0013)<br>
  IMOD (its .xf alignment files are read).
- Mastronarde DN (2005) Automated electron microscope tomography using robust prediction of specimen movements. *Journal of Structural Biology* 152:36-51. [doi:10.1016/j.jsb.2005.07.007](https://doi.org/10.1016/j.jsb.2005.07.007)<br>
  SerialEM, whose .mdoc files TomoImport reads.
- Martinez-Sanchez A, Garcia I, Asano S, Lucic V, Fernandez JJ (2014) Robust membrane detection based on tensor voting for electron tomography. *Journal of Structural Biology* 186:49-61. [doi:10.1016/j.jsb.2014.02.015](https://doi.org/10.1016/j.jsb.2014.02.015)<br>
  Membranes as Hessian sheets refined by voting along them, then hysteresis (MembraneSegment).
- Lindeberg T (1998) Edge detection and ridge detection with automatic scale selection. *International Journal of Computer Vision* 30:117-156. [doi:10.1023/A:1008097225773](https://doi.org/10.1023/A:1008097225773)<br>
  Scale-normalised second derivatives, the best scale per voxel (MembraneSegment).
- Frangi AF, Niessen WJ, Vincken KL, Viergever MA (1998) Multiscale vessel enhancement filtering. *Medical Image Computing and Computer-Assisted Intervention (MICCAI 1998), LNCS 1496*, 130-137. [doi:10.1007/BFb0056195](https://doi.org/10.1007/BFb0056195)<br>
  Hessian eigenvalue ratios that tell sheets from tubes and blobs (MembraneSegment).
- Radermacher M (1988) Three-Dimensional reconstruction of single particles from random and nonrandom tilt series. *Journal of Electron Microscopy Technique* 9:359-394. [doi:10.1002/jemt.1060090405](https://doi.org/10.1002/jemt.1060090405)<br>
  Weighted back-projection (TomoReconstruct).
- Tegunov D, Cramer P (2019) Real-time cryo-electron microscopy data preprocessing with Warp. *Nature Methods* 16:1146-1152. [doi:10.1038/s41592-019-0580-y](https://doi.org/10.1038/s41592-019-0580-y)<br>
  Warp's deconvolution filter (TomoReconstruct ctf deconv); its CTF model on a grid in space and time, the nearest earlier per-frame defocus (Polish defocus_frames).
- Liu YT, Zhang H, Wang H, Tao CL, Bi GQ, Zhou ZH (2022) Isotropic reconstruction for electron tomography with deep learning. *Nature Communications* 13:6482. [doi:10.1038/s41467-022-33957-8](https://doi.org/10.1038/s41467-022-33957-8)<br>
  IsoNet's deconvolution filter (TomoReconstruct ctf deconv); its missing-wedge filling of rotated sub-tomograms (TomoDewedge).
- Wiedemann S, Heckel R (2024) A deep learning method for simultaneous denoising and missing wedge reconstruction in cryogenic electron tomography. *Nature Communications* 15:8255. [doi:10.1038/s41467-024-51438-y](https://doi.org/10.1038/s41467-024-51438-y)<br>
  TomoDewedge: masked Fourier loss on rotated half-tomogram pairs with an extra wedge, missing-wedge updates.
- Frangakis AS, Böhm J, Förster F, Nickell S, Nicastro D, Typke D, Hegerl R, Baumeister W (2002) Identification of macromolecular complexes in cryoelectron tomograms of phantom cells. *Proceedings of the National Academy of Sciences USA* 99:14153-14158. [doi:10.1073/pnas.172520299](https://doi.org/10.1073/pnas.172520299)<br>
  Template matching in tomograms with the missing wedge (TomoPick, template mode).
- Çiçek Ö, Abdulkadir A, Lienkamp SS, Brox T, Ronneberger O (2016) 3D U-Net: Learning Dense Volumetric Segmentation from Sparse Annotation. *Medical Image Computing and Computer-Assisted Intervention - MICCAI 2016, Lecture Notes in Computer Science*, 424-432. [doi:10.1007/978-3-319-46723-8_49](https://doi.org/10.1007/978-3-319-46723-8_49)<br>
  The 3D U-Net of the learned tomogram picker (TomoPick, learned mode).
- Zhou X, Wang D, Krähenbühl P (2019) Objects as Points. *arXiv* 1904.07850. <https://arxiv.org/abs/1904.07850><br>
  Heatmap peaks, the penalty-reduced focal loss and max-pool NMS (TomoPick, learned mode).
- Lin TY, Goyal P, Girshick R, He K, Dollár P (2017) Focal Loss for Dense Object Detection. *2017 IEEE International Conference on Computer Vision (ICCV)*, 2999-3007. [doi:10.1109/ICCV.2017.324](https://doi.org/10.1109/ICCV.2017.324)<br>
  The focal loss behind the learned tomogram picker's (TomoPick, learned mode).
- Peck A, Hutchings J, Schwartz J, Yu Y, Ermel UH, Kandel S, Kimanius D, Zhao Z, Zheng S, Artley B, et al. (2026) Lessons learned from a Kaggle challenge for particle picking in cryo-electron tomography. *Nature Methods* 23:1908-1916. [doi:10.1038/s41592-026-03198-4](https://doi.org/10.1038/s41592-026-03198-4)<br>
  The design the learned tomogram picker follows: heatmap 3D U-Net, Gaussian targets, rotation / flip augmentation.
- Peck A, Yu Y, Schwartz J, Cheng A, Ermel UH, Kandel S, Kimanius D, Montabana E, Serwas D, Siems H, et al. (2024) Annotating CryoET Volumes: A Machine Learning Challenge. *bioRxiv*. [doi:10.1101/2024.11.04.621686](https://doi.org/10.1101/2024.11.04.621686)<br>
  The CZII phantom tomograms and their annotations: training and test data of the pretrained tomogram picker (TomoPick, pretrained mode).
- Martinez-Sanchez A, Lamm L, Jasnin M, Phelippeau H (2024) Simulating the Cellular Context in Synthetic Datasets for Cryo-Electron Tomography. *IEEE Transactions on Medical Imaging* 43:3742-3754. [doi:10.1109/TMI.2024.3398401](https://doi.org/10.1109/TMI.2024.3398401)<br>
  polnet: the simulated tomograms among the pretrained tomogram picker's training data.
- Zeng GL (2012) A filtered backprojection algorithm with characteristics of the iterative Landweber algorithm. *Medical Physics* 39:603-607. [doi:10.1118/1.3673956](https://doi.org/10.1118/1.3673956)<br>
  The back-projection filter that approximates N SIRT iterations (TomoReconstruct weighting sirt_like).
- Shi J, Tomasi C (1994) Good features to track. *Proceedings of IEEE Conference on Computer Vision and Pattern Recognition CVPR-94* 593-600. [doi:10.1109/CVPR.1994.323794](https://doi.org/10.1109/CVPR.1994.323794)<br>
  The corner score that seeds the texture patches tracked through a tilt series (TomoAlign).
- Padfield D (2012) Masked Object Registration in the Fourier Domain. *IEEE Transactions on Image Processing* 21:2706-2718. [doi:10.1109/TIP.2011.2181402](https://doi.org/10.1109/TIP.2011.2181402)<br>
  The masked, overlap-normalised cross-correlation of the coarse tilt-series alignment (TomoAlign).
- Xiong Q, Morphew MK, Schwartz CL, Hoenger AH, Mastronarde DN (2009) CTF determination and correction for low dose tomographic tilt series. *Journal of Structural Biology* 168:378-387. [doi:10.1016/j.jsb.2009.08.016](https://doi.org/10.1016/j.jsb.2009.08.016)<br>
  The CTF of a tilted image: defocus varying across the tilt axis (TomoMotionCtf, TomoReconstruct).
- Bharat TAM, Russo CJ, Löwe J, Passmore LA, Scheres SHW (2015) Advances in Single-Particle Electron Cryomicroscopy Structure Determination applied to Sub-tomogram Averaging. *Structure* 23:1743-1753. [doi:10.1016/j.str.2015.06.026](https://doi.org/10.1016/j.str.2015.06.026)<br>
  The 3D CTF model of a subtomogram (SubtomoRefine ctf_model; the missing wedge as a sum of tilt CTFs).
- Chaillet ML, Roet S, Veltkamp RC, Förster F (2025) pytom-match-pick: A tophat-transform constraint for automated classification in template matching. *Journal of Structural Biology: X* 11:100125. [doi:10.1016/j.yjsbx.2025.100125](https://doi.org/10.1016/j.yjsbx.2025.100125)<br>
  Template-matching statistics: the erfc cut-off, the tophat filter, the phase-randomised template (TomoPick).

**File formats and archives**

- Cheng A, Henderson R, Mastronarde D, Ludtke SJ, Schoenmakers RHM, Short J, Marabini R, Dallakyan S, Agard D, Winn M (2015) MRC2014: Extensions to the MRC format header for electron cryo-microscopy and tomography. *Journal of Structural Biology* 192:146-150. [doi:10.1016/j.jsb.2015.04.002](https://doi.org/10.1016/j.jsb.2015.04.002)<br>
  The MRC2014 file format.
- Hall SR (1991) The STAR file: a new format for electronic data transfer and archiving. *Journal of Chemical Information and Computer Sciences* 31:326-333. [doi:10.1021/ci00002a020](https://doi.org/10.1021/ci00002a020)<br>
  The STAR file format.
- Burnley T, Palmer CM, Winn M (2017) Recent developments in the CCP-EM software suite. *Acta Crystallographica Section D* 73:469-477. [doi:10.1107/S2059798317007859](https://doi.org/10.1107/S2059798317007859)<br>
  CCP-EM, whose mrcfile library reads and writes MRC files.
- Varadi M, Anyango S, Deshpande M, Nair S, Natassia C, Yordanova G, Yuan D, Stroe O, Wood G, Laydon A, et al. (2022) AlphaFold Protein Structure Database: massively expanding the structural coverage of protein-sequence space with high-accuracy models. *Nucleic Acids Research* 50:D439-D444. [doi:10.1093/nar/gkab1061](https://doi.org/10.1093/nar/gkab1061)<br>
  The AlphaFold Protein Structure Database: predicted models and PAE matrices by sequence or accession (ModelFromSequence, the sample).
- Varadi M, Bertoni D, Magana P, Paramval U, Pidruchna I, Radhakrishnan M, Tsenkov M, Nair S, Mirdita M, Yeo J, et al. (2024) AlphaFold Protein Structure Database in 2024: providing structure coverage for over 214 million protein sequences. *Nucleic Acids Research* 52:D368-D375. [doi:10.1093/nar/gkad1011](https://doi.org/10.1093/nar/gkad1011)<br>
  The AlphaFold DB's current release and its sequence lookup (ModelFromSequence).
- The UniProt Consortium, Bateman A, Martin MJ, Orchard S, Magrane M, Adesina A, Ahmad S, Bowler-Barnett EH, Bye-A-Jee H, Carpentier D, et al. (2025) UniProt: the Universal Protein Knowledgebase in 2025. *Nucleic Acids Research* 53:D609-D617. [doi:10.1093/nar/gkae1010](https://doi.org/10.1093/nar/gkae1010)<br>
  UniProt: sequences and accessions of the sample and of predicted models (the sample, ModelFromSequence).
- Madeira F, Madhusoodanan N, Lee J, Eusebi A, Niewielska A, Tivey ARN, Lopez R, Butcher S (2024) The EMBL-EBI Job Dispatcher sequence analysis tools framework in 2024. *Nucleic Acids Research* 52:W521-W525. [doi:10.1093/nar/gkae241](https://doi.org/10.1093/nar/gkae241)<br>
  The EMBL-EBI Job Dispatcher: BLAST searches of the AlphaFold DB (ModelFromSequence, with an e-mail address).
- Camacho C, Coulouris G, Avagyan V, Ma N, Papadopoulos J, Bealer K, Madden TL (2009) BLAST+: architecture and applications. *BMC Bioinformatics* 10:421. [doi:10.1186/1471-2105-10-421](https://doi.org/10.1186/1471-2105-10-421)<br>
  BLAST+ (blastp), run by the EBI service on request (ModelFromSequence).
- Steinegger M, Söding J (2017) MMseqs2 enables sensitive protein sequence searching for the analysis of massive data sets. *Nature Biotechnology* 35:1026-1028. [doi:10.1038/nbt.3988](https://doi.org/10.1038/nbt.3988)<br>
  MMseqs2, behind the RCSB sequence search used to find similar sequences (ModelFromSequence).
- Rose Y, Duarte JM, Lowe R, Segura J, Bi C, Bhikadiya C, Chen L, Rose AS, Bittrich S, Burley SK, et al. (2021) RCSB Protein Data Bank: Architectural Advances Towards Integrated Searching and Efficient Access to Macromolecular Structure Data from the PDB Archive. *Journal of Molecular Biology* 433:166704. [doi:10.1016/j.jmb.2020.11.003](https://doi.org/10.1016/j.jmb.2020.11.003)<br>
  The RCSB search and data APIs: sequence searches and entity records (ModelFromSequence, the sample, ImportMap pdb_id).
- Burley SK, Bhikadiya C, Bi C, Bittrich S, Chao H, Chen L, Craig PA, Crichlow GV, Dalenberg K, Duarte JM, et al. (2023) RCSB Protein Data Bank (RCSB.org): delivery of experimentally-determined PDB structures alongside one million computed structure models of proteins from artificial intelligence/machine learning. *Nucleic Acids Research* 51:D488-D508. [doi:10.1093/nar/gkac1077](https://doi.org/10.1093/nar/gkac1077)<br>
  The RCSB's computed structure models searched by sequence (ModelFromSequence).
- Young JY, Westbrook JD, Feng Z, Sala R, Peisach E, Oldfield TJ, Sen S, Gutmanas A, Armstrong DR, Berrisford JM, et al. (2017) OneDep: Unified wwPDB System for Deposition, Biocuration, and Validation of Macromolecular Structures in the PDB Archive. *Structure* 25:536-545. [doi:10.1016/j.str.2017.01.004](https://doi.org/10.1016/j.str.2017.01.004)<br>
  The wwPDB OneDep system, where a deposition started through its Deposition API is finished (onedep.py).
- wwPDB Consortium, Turner J, Abbott S, Fonseca N, Pye R, Carrijo L, Duraisamy AK, Salih O, Wang Z, Kleywegt GJ, et al. (2024) EMDB—the Electron Microscopy Data Bank. *Nucleic Acids Research* 52:D456-D465. [doi:10.1093/nar/gkad1019](https://doi.org/10.1093/nar/gkad1019)<br>
  EMDB: maps fetched by their EMD code or a PDB entry (VolumeTools, ImportMap).

**Software libraries**

- Mistry J, Chuguransky S, Williams L, Qureshi M, Salazar GA, Sonnhammer ELL, Tosatto SCE, Paladin L, Raj S, Richardson LJ, et al. (2021) Pfam: The protein families database in 2021. *Nucleic Acids Research* 49:D412-D419. [doi:10.1093/nar/gkaa913](https://doi.org/10.1093/nar/gkaa913)<br>
  Pfam families' seed alignments fetched into the Studio's sequence viewer (sequence fetch).
- Paysan-Lafosse T, Blum M, Chuguransky S, Grego T, Pinto BL, Salazar GA, Bileschi ML, Bork P, Bridge A, Colwell L, et al. (2023) InterPro in 2022. *Nucleic Acids Research* 51:D418-D427. [doi:10.1093/nar/gkac993](https://doi.org/10.1093/nar/gkac993)<br>
  InterPro, the service the Pfam seed alignments are fetched from (the Studio's sequence fetch).
- Lee B, Richards FM (1971) The interpretation of protein structures: estimation of static accessibility. *Journal of Molecular Biology* 55:379-400. [doi:10.1016/0022-2836(71)90324-X](https://doi.org/10.1016/0022-2836(71)90324-X)<br>
  the accessible surface (the reference the Studio's Shrake-Rupley areas were checked against, with FreeSASA).
- Landrum G et al. (2026) RDKit: open-source cheminformatics. *Software*. <https://www.rdkit.org><br>
  SMILES / SDF / MOL2 molecules, ETKDG conformers and MMFF94 / UFF optimisation for new ligands' restraints (installed with Celeris; ligandcif.py).
- Zyla DS (2026) pdb_align: sequence-guided, sequence-free and flexible structure alignment. *Software*. <https://github.com/dzyla/pdb_align><br>
  Superposition and its metrics (RMSD, TM-score, GDT_TS, lDDT-CA, DockQ) in the Studio and Exemplar (installed with Celeris; studio_align.py).
- Pettersen EF, Goddard TD, Huang CC, Meng EC, Couch GS, Croll TI, Morris JH, Ferrin TE (2021) UCSF ChimeraX: structure visualization for researchers, educators, and developers. *Protein Science* 30:70-82. [doi:10.1002/pro.3943](https://doi.org/10.1002/pro.3943)<br>
  The command language whose syntax the Studio's command line follows for a subset of commands; its contact definition (the Studio's contacts, ModelMorph's contact changes).
- Paszke A, Gross S, Massa F, Lerer A, Bradbury J, Chanan G, Killeen T, Lin Z, Gimelshein N, Antiga L, et al. (2019) PyTorch: An Imperative Style, High-Performance Deep Learning Library. *Advances in Neural Information Processing Systems* 32. <https://proceedings.neurips.cc/paper/2019/hash/bdbca288fee7f92f2bfa9f7012727740-Abstract.html><br>
  PyTorch, on which every computation runs.
- Harris CR, Millman KJ, van der Walt SJ, Gommers R, Virtanen P, Cournapeau D, Wieser E, Taylor J, Berg S, Smith NJ, et al. (2020) Array programming with NumPy. *Nature* 585:357-362. [doi:10.1038/s41586-020-2649-2](https://doi.org/10.1038/s41586-020-2649-2)<br>
  NumPy.
- Virtanen P, Gommers R, Oliphant TE, Haberland M, Reddy T, Cournapeau D, Burovski E, Peterson P, Weckesser W, Bright J, et al. (2020) SciPy 1.0: fundamental algorithms for scientific computing in Python. *Nature Methods* 17:261-272. [doi:10.1038/s41592-019-0686-2](https://doi.org/10.1038/s41592-019-0686-2)<br>
  SciPy.
- Hunter JD (2007) Matplotlib: A 2D Graphics Environment. *Computing in Science & Engineering* 9:90-95. [doi:10.1109/MCSE.2007.55](https://doi.org/10.1109/MCSE.2007.55)<br>
  Matplotlib (figures).

**Data used in the benchmarks**

- de Teresa-Trueba I, Goetz SK, Mattausch A, Stojanovska F, Zimmerli CE, Toro-Nahuelpan M, Cheng DWC, Tollervey F, Pape C, Beck M, et al. (2023) Convolutional networks for supervised mining of molecular patterns within cellular context. *Nature Methods* 20:284-294. [doi:10.1038/s41592-022-01746-2](https://doi.org/10.1038/s41592-022-01746-2)<br>
  DeePiCt and its S. pombe lamella annotations (EMPIAR-10988), the learned tomogram picker's benchmark.
- Powell BM, Brant TS, Davis JH, Mosalaganti S (2025) Rapid structural analysis of bacterial ribosomes in situ. *Communications Biology* 8:131. [doi:10.1038/s42003-025-07586-y](https://doi.org/10.1038/s42003-025-07586-y)<br>
  EMPIAR-11983, FIB-milled E. coli lamellae: the tilt-series alignment and in-situ ribosome benchmark.
- Iudin A, Korir PK, Somasundharam S, Weyand S, Cattavitello C, Fonseca N, Salih O, Kleywegt GJ, Patwardhan A (2023) EMPIAR: the Electron Microscopy Public Image Archive. *Nucleic Acids Research* 51:D1503-D1511. [doi:10.1093/nar/gkac1062](https://doi.org/10.1093/nar/gkac1062)<br>
  EMPIAR, the source of the public benchmark datasets.
- Ermel U, Cheng A, Ni JX, Gadling J, Venkatakrishnan M, Evans K, Asuncion J, Sweet A, Pourroy J, Wang ZS, Khandwala K, Nelson B, McCarthy D, Wang EM, Agarwal R, Carragher B (2024) A data portal for providing standardized annotations for cryo-electron tomography. *Nature Methods* 21:2200-2202. [doi:10.1038/s41592-024-02477-2](https://doi.org/10.1038/s41592-024-02477-2)<br>
  The CryoET Data Portal, the source of DownloadCZPortal's tomograms, tilt series and annotations.
- Dhakal A, Gyawali R, Wang L, Cheng J (2023) A large expert-curated cryo-EM image dataset for machine learning protein particle picking. *Scientific Data* 10:392. [doi:10.1038/s41597-023-02280-2](https://doi.org/10.1038/s41597-023-02280-2)<br>
  CryoPPP, the picking benchmark (DeepPick).
- Sanchez-Garcia R, Segura J, Maluenda D, Sorzano COS, Carazo JM (2020) MicrographCleaner: A python package for cryo-EM micrograph cleaning using deep learning. *Journal of Structural Biology* 210:107498. [doi:10.1016/j.jsb.2020.107498](https://doi.org/10.1016/j.jsb.2020.107498)<br>
  Hand-drawn masks that the junk network of Pick and DeepPick learned from.
- Burendei B, Shinozaki R, Watanabe M, Terada T, Tani K, Fujiyoshi Y, Oshima A (2020) Cryo-EM structures of undocked innexin-6 hemichannels in phospholipids. *Science Advances* 6:eaax3157. [doi:10.1126/sciadv.aax3157](https://doi.org/10.1126/sciadv.aax3157)<br>
  INX-6 in nanodiscs (EMPIAR-10291), a benchmark dataset.
- Lee CH, MacKinnon R (2017) Structures of the Human HCN1 Hyperpolarization-Activated Channel. *Cell* 168:111-120.e11. [doi:10.1016/j.cell.2016.12.023](https://doi.org/10.1016/j.cell.2016.12.023)<br>
  HCN1 (EMPIAR-10081), a benchmark dataset.
- Bartesaghi A, Aguerrebere C, Falconieri V, Banerjee S, Earl LA, Zhu X, Grigorieff N, Milne JLS, Sapiro G, Wu X, et al. (2018) Atomic Resolution Cryo-EM Structure of β-Galactosidase. *Structure* 26:848-856.e3. [doi:10.1016/j.str.2018.04.004](https://doi.org/10.1016/j.str.2018.04.004)<br>
  The beta-galactosidase model 6CVM, the map-to-model benchmarks' reference.
- Campbell MG, Veesler D, Cheng A, Potter CS, Carragher B (2015) 2.8 Å resolution reconstruction of the Thermoplasma acidophilum 20S proteasome using cryo-electron microscopy. *eLife* 4:e06380. [doi:10.7554/eLife.06380](https://doi.org/10.7554/eLife.06380)<br>
  T20S proteasome (EMPIAR-10025, EMD-6287), the T20S tutorial dataset.
- Schur FKM, Obr M, Hagen WJH, Wan W, Jakobi AJ, Kirkpatrick JM, Sachse C, Kräusslich HG, Briggs JAG (2016) An atomic model of HIV-1 capsid-SP1 reveals structures regulating assembly and maturation. *Science* 353:506-508. [doi:10.1126/science.aaf9620](https://doi.org/10.1126/science.aaf9620)<br>
  HIV-1 Gag virus-like particles (EMPIAR-10164, EMD-4015, PDB 5L93), the tomography tutorial dataset.
- Chinmaya KV, Ekundayo B, Di Fabrizio M, Mohammed I, Radecke J, Stahlberg H, Kube M (2026) CryoWriter: a robotic solution for improved Cryo-EM grid preparation. *Nature Communications* 17:7015. [doi:10.1038/s41467-026-73752-3](https://doi.org/10.1038/s41467-026-73752-3)<br>
  tobacco mosaic virus micrographs (EMPIAR-13339, EMD-55006), the helical tutorial dataset.

## Acknowledgements

The benchmarks use public data from EMPIAR and CryoPPP, including EMPIAR-10204 (β-galactosidase, the RELION
tutorial data set, deposited by Kato, Terahara and Namba). Thanks go to everyone who makes their data publicly available.
