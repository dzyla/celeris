# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Citations: the published methods, programs and data Celeris builds on, and which job types rest on which.

Every reference was checked against Crossref (or, without a DOI, the publisher's page): authors, year, title, journal,
volume, pages. A job type maps to the keys of what it implements or follows (JOB_REFS) and to keys that apply only when
a setting is on (WHEN: Refine3D local_reg -> its statistics); MODULE_REFS covers code used outside jobs (the 2D CLI,
stability, ISAC). Everything else - file formats, libraries, the benchmark data - is in REFS for docs/references.md
and `citations()`.

    import celeris as cel
    cel.citations()                              # every reference: list of dicts (key, short, text, link, ...)
    cel.citations("Refine3D")                    # what a Refine3D job rests on (settings-dependent ones included)
    cel.citations("Refine3D", {"local_reg": True})    # what a Refine3D job with these settings used (report.py: methods.md)
    print(cel.citations.bibtex(cel.citations.refs_for("Polish")))
    celeris cite [TYPE] [--bibtex]               # the command line (also celeris --cite)

A new method, job type or setting that follows published work adds its reference to REFS (verified: Crossref
https://api.crossref.org/works/<doi>) and its key to JOB_REFS / WHEN / MODULE_REFS; tests/test_citations.py checks that
every registered job type is listed (an empty tuple: rests on nothing published) and every key exists.
"""
from __future__ import annotations

import dataclasses
import re
import sys
import types

GROUPS = {                          # docs/references.md order, with the heading each group gets
    "celeris": "Celeris",
    "preprocessing": "Movies and micrographs",
    "picking": "Particle picking and template matching",
    "2d": "2D classification",
    "3d": "3D reconstruction and refinement",
    "heterogeneity": "Heterogeneity",
    "validation": "Resolution and validation",
    "modelling": "Atomic model refinement",
    "maps": "Map post-processing",
    "helical": "Helical reconstruction",
    "tomography": "Tomography and subtomogram averaging",
    "formats": "File formats and archives",
    "software": "Software libraries",
    "data": "Data used in the benchmarks",
}


@dataclasses.dataclass(frozen=True)
class Ref:
    key: str
    group: str
    authors: str                    # "Family Initials, ..." (", et al." after ten)
    year: int
    title: str
    journal: str
    volume: str
    pages: str
    doi: str                        # "" when the work has none (then url)
    used_for: str                   # what Celeris takes from it, one line
    url: str = ""

    @property
    def link(self) -> str:
        return f"https://doi.org/{self.doi}" if self.doi else self.url

    @property
    def short(self) -> str:
        """'Scheres 2012a', 'Scheres & Chen 2012', 'Punjani et al. 2017' (a / b where two would read the same)."""
        names = [a.strip() for a in self.authors.split(",") if a.strip() and a.strip() != "et al."]
        fam = [n.rsplit(" ", 1)[0] if re.fullmatch(r".+ [A-Z]{1,4}", n) else n for n in names]
        y = f"{self.year}{_SUFFIX.get(self.key, '')}"
        if self.group == "celeris":
            return f"Celeris {y}"
        if not fam or "Consortium" in fam[0]:
            return f"{fam[0]} {y}" if fam else y
        if len(fam) == 1 and "et al." not in self.authors:
            return f"{fam[0]} {y}"
        if len(fam) == 2 and "et al." not in self.authors:
            return f"{fam[0]} & {fam[1]} {y}"
        return f"{fam[0]} et al. {y}"

    @property
    def text(self) -> str:
        """One line: Authors (year) Title. Journal volume:pages. doi:..."""
        where = self.journal + (f" {self.volume}" if self.volume else "") + \
            ((":" if self.volume else ", ") + self.pages if self.pages else "")
        tail = f" doi:{self.doi}" if self.doi else (f" {self.url}" if self.url else "")
        title = self.title if self.title.endswith((".", "?", "!")) else self.title + "."
        return f"{self.authors} ({self.year}) {title} {where}.{tail}".replace("..", ".")

    def as_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d.update(short=self.short, text=self.text, link=self.link, group_title=GROUPS.get(self.group, self.group))
        return d


def _r(key, group, authors, year, title, journal, volume, pages, doi, used_for, url=""):
    return Ref(key, group, authors, year, title, journal, volume, pages, doi, used_for, url)


def _version() -> str:
    """This installation's version, for its own reference (README: cite the archived version used)."""
    try:
        import celeris
        return str(celeris.__version__ or "")
    except Exception:                            # noqa: BLE001 - a reference without its version, never an error
        return ""


ZENODO_DOI = "10.5281/zenodo.25214788"   # every version of Celeris (CITATION.cff; each version's own DOI is listed there)

REFS: dict[str, Ref] = {r.key: r for r in (
    _r("celeris", "celeris", "Zyla DS", 2026, "Celeris: GPU cryo-EM processing in PyTorch",
       "Software" + (f", version {_version()}" if _version() else ""), "", "", ZENODO_DOI,
       "this software (no paper yet: cite the version used; each version's own DOI is listed at this record)",
       url="https://github.com/dzyla/celeris"),
    _r("rdkit", "software", "Landrum G et al.", 2026, "RDKit: open-source cheminformatics", "Software", "", "", "",
       "SMILES / SDF / MOL2 molecules, ETKDG conformers and MMFF94 / UFF optimisation for new ligands' restraints "
       "(installed with Celeris; ligandcif.py)", url="https://www.rdkit.org"),
    _r("pdb_align", "software", "Zyla DS", 2026, "pdb_align: sequence-guided, sequence-free and flexible structure alignment",
       "Software", "", "", "", "superposition and its metrics (RMSD, TM-score, GDT_TS, lDDT-CA, DockQ) in the Studio and "
       "Exemplar (installed with Celeris; studio_align.py)", url="https://github.com/dzyla/pdb_align"),
    _r('gibson1998', 'tomography', 'Gibson SFF', 1998,
       'Constrained elastic surface nets: generating smooth surfaces from binary segmented data',
       'Medical Image Computing and Computer-Assisted Intervention (MICCAI 1998), LNCS 1496', '', '888-898',
       '10.1007/BFb0056277', 'the surface nets that triangulate each molecule type\'s map in Place molecules'),
    _r('mittring2007', 'tomography', 'Mittring M', 2007, 'Finding next gen: CryEngine 2',
       'ACM SIGGRAPH 2007 Courses', '', '97-121', '10.1145/1281500.1281671',
       'screen-space ambient occlusion in the Place molecules scene'),
    _r('taubin1995', 'tomography', 'Taubin G', 1995, 'A signal processing approach to fair surface design',
       "Proceedings of the 22nd annual conference on Computer graphics and interactive techniques (SIGGRAPH '95)", '',
       '351-358', '10.1145/218380.218473',
       "the smoothed membrane surfaces of a placement in the Studio (placeseg.taubin)"),
    _r('mcguire2013', 'tomography', 'McGuire M, Bavoil L', 2013, 'Weighted blended order-independent transparency',
       'Journal of Computer Graphics Techniques', '2', '122-141', '',
       'the see-through molecules and segmentations (opacity below 100 %) in the Place molecules scene',
       url="https://jcgt.org/published/0002/02/09/"),
    _r('ermel2022', 'tomography', 'Ermel U, Arghittu SM, Frangakis AS', 2022,
       'ArtiaX: an electron tomography toolbox for the interactive handling of sub-tomograms in UCSF ChimeraX',
       'Protein Science', '31', 'e4472', '10.1002/pro.4472',
       'the ArtiaX particle lists (RELION star) Place molecules writes'),
    _r('castanodiez2012', 'tomography', 'Castaño-Díez D, Kudryashev M, Arheit M, Stahlberg H', 2012,
       'Dynamo: a flexible, user-friendly development tool for subtomogram averaging of cryo-EM data in '
       'high-performance computing environments', 'Journal of Structural Biology', '178', '139-151',
       '10.1016/j.jsb.2011.12.017',
       "Dynamo's particle tables, tomogram lists, Euler angle convention and integer crops (Import from Dynamo, "
       "Crop subtomograms)"),
    _r('castanodiez_catalogue2017', 'tomography', 'Castaño-Díez D, Kudryashev M, Stahlberg H', 2017,
       'Dynamo Catalogue: geometrical tools and data management for particle picking in subtomogram averaging of '
       'cryo-electron tomograms', 'Journal of Structural Biology', '197', '135-144', '10.1016/j.jsb.2016.06.005',
       "Dynamo's geometric models for picking in tomograms - points with a direction (dipoles), spheres, "
       "ellipsoids, filaments, surfaces from contours in slices - sampled into particles with orientations (Pick by "
       "hand in tomograms)"),
    _r('castanodiez2017', 'tomography', 'Castaño-Díez D', 2017,
       'The Dynamo package for tomography and subtomogram averaging: components for MATLAB, GPU computing and EC2 '
       'Amazon Web Services', 'Acta Crystallographica Section D: Structural Biology', '73', '478-487',
       '10.1107/S2059798317003369',
       "Dynamo's rounds of alignment and averaging with an adaptive band-pass from the FSC (Subtomogram averaging "
       "(3D))"),
    _r('wang_sigworth2009', 'preprocessing', 'Wang L, Sigworth FJ', 2009,
       'Structure of the BK potassium channel in a lipid membrane from electron cryomicroscopy', 'Nature', '461',
       '292-295', '10.1038/nature08291',
       'subtracting the membranes\' own projected density from the micrograph before proteins on them are cut out '
       '(Extract membrane_subtract)'),
    _r('zheng2017', 'preprocessing', 'Zheng SQ, Palovcak E, Armache JP, Verba KA, Cheng Y, Agard DA',
       2017, 'MotionCor2: anisotropic correction of beam-induced motion for improved cryo-electron microscopy',
       'Nature Methods', '14', '331-332', '10.1038/nmeth.4193',
       'the smooth local (patch) motion model of MotionCtf, after MotionCor2'),
    _r('grant_grigorieff2015', 'preprocessing', 'Grant T, Grigorieff N',
       2015, 'Measuring the optimal exposure for single particle cryo-EM using a 2.6 Å reconstruction of rotavirus VP6',
       'eLife', '4', 'e06980', '10.7554/eLife.06980',
       'dose weighting by the critical-exposure curve (MotionCtf, TomoMotionCtf, TomoExtract, TomoReconstruct)'),
    _r('rohou_grigorieff2015', 'preprocessing', 'Rohou A, Grigorieff N',
       2015, 'CTFFIND4: Fast and accurate defocus estimation from electron micrographs',
       'Journal of Structural Biology', '192', '216-221', '10.1016/j.jsb.2015.08.008',
       'CTF fit to the tile-averaged power spectrum and the fit-resolution estimate, as CTFFIND4'),
    _r('danev2017', 'preprocessing', 'Danev R, Tegunov D, Baumeister W',
       2017, 'Using the Volta phase plate with defocus for cryo-EM single particle analysis',
       'eLife', '6', 'e23006', '10.7554/eLife.23006',
       'dose-dependent phase shifts and defocus in Volta phase-plate imaging'),
    _r('schwartz2019', 'preprocessing', 'Schwartz O, Axelrod JJ, Campbell SL, Turnbaugh C, Glaeser RM, Müller H',
       2019, 'Laser phase plate for transmission electron microscopy',
       'Nature Methods', '16', '1016-1020', '10.1038/s41592-019-0552-2',
       'electron phase shifts from a focused laser field in phase-contrast imaging'),
    _r('mindell_grigorieff2003', 'preprocessing', 'Mindell JA, Grigorieff N',
       2003, 'Accurate determination of local defocus and specimen tilt in electron microscopy',
       'Journal of Structural Biology', '142', '334-347', '10.1016/S1047-8477(03)00069-8',
       "local defocus and specimen tilt from regions of a micrograph (MotionCtf's defocus plane)"),
    _r('elferich2024', 'preprocessing', 'Elferich J, Kong L, Zottig X, Grigorieff N',
       2024, 'CTFFIND5 provides improved insight into quality, tilt, and thickness of TEM samples',
       'eLife', '13', 'RP97227', '10.7554/eLife.97227',
       'sample tilt from the defocus plane, and a thickness bound from the Thon rings\' first node on the tilt-corrected spectrum (sample_tilt)'),
    _r('mcmullan2015', 'preprocessing', 'McMullan G, Vinothkumar KR, Henderson R',
       2015, 'Thon rings from amorphous ice and implications of beam-induced Brownian motion in single particle electron cryo-microscopy',
       'Ultramicroscopy', '158', '26-32', '10.1016/j.ultramic.2015.05.017',
       'the CTF of a thick specimen: Thon rings modulated by sinc(pi lambda t k^2) (sample_tilt)'),
    _r('zhang2016', 'preprocessing', 'Zhang K',
       2016, 'Gctf: Real-time CTF determination and correction',
       'Journal of Structural Biology', '193', '1-12', '10.1016/j.jsb.2015.11.003',
       'local defocus refinement from regions of a micrograph, alongside CTFTILT (the defocus plane; the wiki)'),
    _r('erickson_klug1971', 'preprocessing', 'Erickson HP, Klug A',
       1971, 'Measurement and compensation of defocusing and aberrations by Fourier processing of electron micrographs',
       'Philosophical Transactions of the Royal Society of London. B, Biological Sciences', '261', '105-118',
       '10.1098/rstb.1971.0040',
       'the contrast transfer function of a weak phase object and its correction (the wiki page on the CTF)'),
    _r('wade1992', 'preprocessing', 'Wade RH',
       1992, 'A brief look at imaging and contrast transfer',
       'Ultramicroscopy', '46', '145-156', '10.1016/0304-3991(92)90011-8',
       'an introduction to contrast transfer (the wiki page on the CTF)'),
    _r('rice2018', 'preprocessing', 'Rice WJ, Cheng A, Noble AJ, Eng ET, Kim LY, Carragher B, Potter CS',
       2018, 'Routine determination of ice thickness for cryo-EM grids',
       'Journal of Structural Biology', '204', '38-44', '10.1016/j.jsb.2018.06.007',
       'mean free paths behind the ice thickness from the recorded exposure (MotionCtf, Curate)'),
    _r('afanasyev2015', 'preprocessing', 'Afanasyev P, Ravelli RBG, Matadeen R, De Carlo S, van Duinen G, Alewijnse B, Peters PJ, Abrahams JP, Portugal RV, Schatz M, van Heel M',
       2015, 'A posteriori correction of camera characteristics from large image data sets',
       'Scientific Reports', '5', '10317', '10.1038/srep10317',
       "a detector's gain estimated from the recorded images themselves (MotionCtf gain estimate)"),
    _r('guo2020', 'preprocessing', 'Guo H, Franken E, Deng Y, Benlekbir S, Singla Lezcano G, Janssen B, Yu L, Ripstein ZA, Tan YZ, Rubinstein JL',
       2020, 'Electron-event representation data enable efficient cryoEM file storage with full preservation of spatial and temporal resolution',
       'IUCrJ', '7', '860-869', '10.1107/S205225252000929X',
       'the EER movie format (Import, MotionCtf)'),
    _r('roseman2003', 'picking', 'Roseman AM',
       2003, 'Particle finding in electron micrographs using a fast local correlation algorithm',
       'Ultramicroscopy', '94', '225-236', '10.1016/S0304-3991(02)00333-9',
       'locally normalised cross-correlation for template picking (Pick with templates, TomoPick) and subtomogram '
       'alignment (Subtomogram averaging (3D))'),
    _r('tang2007', 'picking', 'Tang G, Peng L, Baldwin PR, Mann DS, Jiang W, Rees I, Ludtke SJ',
       2007, 'EMAN2: An extensible image processing suite for electron microscopy',
       'Journal of Structural Biology', '157', '38-46', '10.1016/j.jsb.2006.05.009',
       "EMAN2's interactive boxer, the model for ManualPick"),
    _r('bepler2019', 'picking', 'Bepler T, Morin A, Rapp M, Brasch J, Shapiro L, Noble AJ, Berger B',
       2019, 'Positive-unlabeled convolutional neural networks for particle picking in cryo-electron micrographs',
       'Nature Methods', '16', '1153-1160', '10.1038/s41592-019-0575-8',
       'positive-unlabelled particle picking, as Topaz, and the generalised-expectation binomial criterion the shipped '
       'general picking model was trained with (DeepPick, FilamentNet)'),
    _r('voss2009', 'picking', 'Voss NR, Yoshioka CK, Radermacher M, Potter CS, Carragher B',
       2009, 'DoG Picker and TiltPicker: Software tools to facilitate particle selection in single particle electron microscopy',
       'Journal of Structural Biology', '166', '205-213', '10.1016/j.jsb.2009.01.004',
       'the difference-of-Gaussian picker, a reference-free blob picker of the kind Pick offers (Pick wiki page)'),
    _r('wagner2019', 'picking', 'Wagner T, Merino F, Stabrin M, Moriya T, Antoni C, Apelbaum A, Hagel P, Sitsel O, Raisch T, Prumbaum D, Quentin D, Roderer D, Tacke S, Siebolds B, Schubert E, Shaikh TR, Lill P, Gatsogiannis C, Raunser S',
       2019, 'SPHIRE-crYOLO is a fast and accurate fully automated particle picker for cryo-EM',
       'Communications Biology', '2', '218', '10.1038/s42003-019-0437-z',
       'the trained object-detection picker crYOLO, whose .cbox / .star coordinates ImportPicks reads (Pick and DeepPick wiki pages)'),
    _r('kiryo2017', 'picking', 'Kiryo R, Niu G, du Plessis MC, Sugiyama M',
       2017, 'Positive-Unlabeled Learning with Non-Negative Risk Estimator',
       'Advances in Neural Information Processing Systems', '30', '', '',
       'the non-negative positive-unlabelled risk FilamentNet is trained with, and DeepPick loss nnpu',
       url='https://proceedings.neurips.cc/paper/2017/hash/7cce53cf90577442771720a370c3c723-Abstract.html'),
    _r('elkan2008', 'picking', 'Elkan C, Noto K',
       2008, 'Learning classifiers from only positive and unlabeled data',
       'Proceedings of the 14th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining', '', '213-220',
       '10.1145/1401890.1401920',
       'the share of particles labelled, from held-back ones, to estimate the particles per micrograph (DeepPick loss nnpu)'),
    _r('lehtinen2018', 'preprocessing', 'Lehtinen J, Munkberg J, Hasselgren J, Laine S, Karras T, Aittala M, Aila T',
       2018, 'Noise2Noise: learning image restoration without clean data',
       'Proceedings of the 35th International Conference on Machine Learning (PMLR 80)', '80', '2965-2974', '',
       'Denoise: training on two noisy copies of one image (even / odd frames, half tomograms)',
       url='https://proceedings.mlr.press/v80/lehtinen18a.html'),
    _r('bepler2020', 'preprocessing', 'Bepler T, Kelley K, Noble AJ, Berger B', 2020,
       'Topaz-Denoise: general deep denoising models for cryoEM and cryoET', 'Nature Communications', '11', '5208',
       '10.1038/s41467-020-18952-1', 'Denoise: Noise2Noise on the even / odd frame sums of each movie'),
    _r('chen2022', 'preprocessing', 'Chen L, Chu X, Zhang X, Sun J', 2022, 'Simple baselines for image restoration',
       'Computer Vision - ECCV 2022, Lecture Notes in Computer Science', '13667', '17-33',
       '10.1007/978-3-031-20071-7_2', 'Denoise comparison: networks of NAFNet blocks'),
    _r('huang2021', 'preprocessing', 'Huang T, Li S, Jia X, Lu H, Liu J', 2021,
       'Neighbor2Neighbor: self-supervised denoising from single noisy images',
       '2021 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)', '', '14776-14785',
       '10.1109/CVPR46437.2021.01454', 'Denoise comparison: training on single halves without pairs'),
    _r('buchholz2019', 'preprocessing', 'Buchholz TO, Jordan M, Pigino G, Jug F', 2019,
       'Cryo-CARE: content-aware image restoration for cryo-transmission electron microscopy data',
       '2019 IEEE 16th International Symposium on Biomedical Imaging (ISBI 2019)', '', '502-506',
       '10.1109/ISBI.2019.8759519', 'Denoise: Noise2Noise on the even / odd half tomograms'),
    _r('wiener1949', 'preprocessing', 'Wiener N', 1949,
       'Extrapolation, Interpolation, and Smoothing of Stationary Time Series', 'The MIT Press', '', '',
       '10.7551/mitpress/2946.001.0001',
       "Denoise: each micrograph's own Wiener estimate (signal / (signal + noise) from its power spectrum), the "
       "network's second input"),
    _r('ronneberger2015', 'picking', 'Ronneberger O, Fischer P, Brox T',
       2015, 'U-Net: Convolutional Networks for Biomedical Image Segmentation',
       'Medical Image Computing and Computer-Assisted Intervention - MICCAI 2015, Lecture Notes in Computer Science', '', '234-241', '10.1007/978-3-319-24574-4_28',
       'the U-Net of FilamentNet and of the micrograph region map'),
    _r('rickgauer2017', 'picking', 'Rickgauer JP, Grigorieff N, Denk W',
       2017, 'Single-protein detection in crowded molecular environments in cryo-EM images',
       'eLife', '6', 'e25648', '10.7554/eLife.25648',
       'high-resolution 2D template matching and its z-score (TemplateMatch)'),
    _r('lucas2021', 'picking', 'Lucas BA, Himes BA, Xue L, Grant T, Mahamid J, Grigorieff N',
       2021, 'Locating macromolecular assemblies in cells by 2D template matching with cisTEM',
       'eLife', '10', 'e68946', '10.7554/eLife.68946',
       '2D template matching in cisTEM: whitening, per-pixel statistics, the false-positive threshold (TemplateMatch)'),
    _r('lucas2023', 'picking', 'Lucas BA, Himes BA, Grigorieff N',
       2023, 'Baited reconstruction with 2D template matching for high-resolution structure determination in vitro and in vivo without template bias',
       'eLife', '12', 'RP90486', '10.7554/eLife.90486',
       'baited reconstruction (TemplateMatch omit_sphere); Omega, the omitted region\'s density lost against the full '
       'template\'s (Reconstruct omit_composite)'),
    _r('zhang2025', 'picking', 'Zhang K, Cossio P, Rangan AV, Lucas BA, Grigorieff N',
       2025, 'A new statistical metric for robust target detection in cryo-EM using 2D template matching',
       'IUCrJ', '12', '155-176', '10.1107/S2052252524011771',
       'the 2D template-matching p-value from the joint noise distribution of the z-score and the SNR, which '
       'TemplateMatch\'s own combined score log_p is distinguished from (TemplateMatch wiki page)'),
    _r('zhang2026', 'picking', 'Zhang K, Grant T, Grigorieff N',
       2026, 'Improved cryo-EM reconstruction of sub-50 kDa complexes using 2D template matching',
       'eLife', '15', 'RP109790', '10.7554/eLife.109790',
       'a map reconstructed directly at 2D template-matching poses, picks kept by their match statistics, template '
       'bias judged by regions left out of the template (TemplateMatch and its rules; Reconstruct at TemplateMatch '
       'poses, omit_composite)'),
    _r('grant2018', 'picking', 'Grant T, Rohou A, Grigorieff N',
       2018, 'cisTEM, user-friendly software for single-particle image processing',
       'eLife', '7', 'e35383', '10.7554/eLife.35383',
       'cisTEM, whose match_template TemplateMatch follows'),
    _r('grigorieff2007', '3d', 'Grigorieff N',
       2007, 'FREALIGN: High-resolution refinement of single particle structures',
       'Journal of Structural Biology', '157', '117-125', '10.1016/j.jsb.2006.05.004',
       'particles weighted in the reconstruction by a B-factor per particle (FREALIGN from its score; particle_weights '
       'fits it against the particle\'s own half set)'),
    _r('kiefer_wolfowitz1956', '3d', 'Kiefer J, Wolfowitz J',
       1956, 'Consistency of the Maximum Likelihood Estimator in the Presence of Infinitely Many Incidental Parameters',
       'The Annals of Mathematical Statistics', '27', '887-906', '10.1214/aoms/1177728066',
       'the nonparametric maximum-likelihood prior by which particle_weights shrinks each particle\'s B-factor toward '
       'the population (empirical Bayes)'),
    _r('sigworth1998', '2d', 'Sigworth FJ',
       1998, 'A Maximum-Likelihood Approach to Single-Particle Image Refinement',
       'Journal of Structural Biology', '122', '328-339', '10.1006/jsbi.1998.4014',
       'maximum-likelihood image alignment (Class2D)'),
    _r('scheres2005', '2d', 'Scheres SHW, Valle M, Nuñez R, Sorzano COS, Marabini R, Herman GT, Carazo JM',
       2005, 'Maximum-likelihood Multi-reference Refinement for Electron Microscopy Images',
       'Journal of Molecular Biology', '348', '139-149', '10.1016/j.jmb.2005.02.031',
       'maximum-likelihood multi-reference 2D classification (Class2D)'),
    _r('scheres2012a', '2d', 'Scheres SHW',
       2012, 'A Bayesian View on Cryo-EM Structure Determination',
       'Journal of Molecular Biology', '415', '406-418', '10.1016/j.jmb.2011.11.010',
       'the regularised likelihood (Bayesian) model with a per-shell signal power: Class2D, refinement, 3D classification'),
    _r('yang2012', '2d', 'Yang Z, Fang J, Chittuluru J, Asturias FJ, Penczek PA',
       2012, 'Iterative Stable Alignment and Clustering of 2D Transmission Electron Microscope Images',
       'Structure', '20', '237-247', '10.1016/j.str.2011.12.007',
       'ISAC: class reproducibility from independent runs (isac, stability, optimizer)'),
    _r('kuhn1955', '2d', 'Kuhn HW',
       1955, 'The Hungarian method for the assignment problem',
       'Naval Research Logistics Quarterly', '2', '83-97', '10.1002/nav.3800020109',
       'the Hungarian assignment that matches classes and modes between runs'),
    _r('otsu1979', '2d', 'Otsu N',
       1979, 'A Threshold Selection Method from Gray-Level Histograms',
       'IEEE Transactions on Systems, Man, and Cybernetics', '9', '62-66', '10.1109/TSMC.1979.4310076',
       'the threshold of the automatic 2D class selection (Select, mode auto)'),
    _r('kimanius2021', '2d', 'Kimanius D, Dong L, Sharov G, Nakane T, Scheres SHW',
       2021, 'New tools for automated cryo-EM single-particle analysis in RELION-4.0',
       'Biochemical Journal', '478', '4169-4185', '10.1042/BCJ20210708',
       'RELION-4 (VDAM 2D classification): compared against in the 2D benchmarks'),
    _r('cappe_moulines2009', '2d', 'Cappé O, Moulines E',
       2009, 'On-line expectation-maximization algorithm for latent data models',
       'Journal of the Royal Statistical Society Series B', '71', '593-613', '10.1111/j.1467-9868.2009.00698.x',
       'online expectation-maximisation on random subsets of particles (Class2D); the averaging principle behind '
       'the running-map update of InitialModel\'s minibatch projection matching'),
    _r('dempster1977', '2d', 'Dempster AP, Laird NM, Rubin DB',
       1977, 'Maximum Likelihood from Incomplete Data via the EM Algorithm',
       'Journal of the Royal Statistical Society Series B', '39', '1-22', '10.1111/j.2517-6161.1977.tb01600.x',
       'the expectation-maximisation algorithm and its monotone likelihood (the wiki page on maximum likelihood)'),
    _r('scheres2012b', '3d', 'Scheres SHW',
       2012, 'RELION: Implementation of a Bayesian approach to cryo-EM structure determination',
       'Journal of Structural Biology', '180', '519-530', '10.1016/j.jsb.2012.09.006',
       'RELION: refinement scheme and conventions (Euler angles, CTF, STAR labels, symmetry frames) Celeris follows'),
    _r('ramlaul2020', '3d', 'Ramlaul K, Palmer CM, Nakane T, Aylett CHS',
       2020, 'Mitigating local over-fitting during single particle reconstruction with SIDESPLITTER',
       'Journal of Structural Biology', '211', '107545', '10.1016/j.jsb.2020.107545',
       'SIDESPLITTER, local signal-to-noise filtering of half maps during refinement (the wiki page on local regularisation)'),
    _r('punjani2020', '3d', 'Punjani A, Zhang H, Fleet DJ',
       2020, 'Non-uniform refinement: adaptive regularization improves single-particle cryo-EM reconstruction',
       'Nature Methods', '17', '1214-1221', '10.1038/s41592-020-00990-8',
       'non-uniform refinement, the cross-validated local filtering local regularisation is compared with (the wiki page on local regularisation)'),
    _r('huber1964', '3d', 'Huber PJ',
       1964, 'Robust Estimation of a Location Parameter',
       'The Annals of Mathematical Statistics', '35', '73-101', '10.1214/aoms/1177703732',
       'Huber weights of the robust per-particle defocus fit (CtfRefine)'),
    _r('penczek2004', '3d', 'Penczek PA, Renka R, Schomberg H',
       2004, 'Gridding-based direct Fourier inversion of the three-dimensional ray transform',
       'Journal of the Optical Society of America A', '21', '499-509', '10.1364/JOSAA.21.000499',
       'gridding with a Kaiser-Bessel kernel as the alternative to trilinear interpolation (the wiki page on projections)'),
    _r('crowther1970', '3d', 'Crowther RA, DeRosier DJ, Klug A',
       1970, 'The reconstruction of a three-dimensional structure from projections and its application to electron microscopy',
       'Proceedings of the Royal Society of London A', '317', '319-340', '10.1098/rspa.1970.0119',
       'the central section theorem and reconstruction from projections (the wiki page on projections)'),
    _r('rose1998', '3d', 'Rose K',
       1998, 'Deterministic annealing for clustering, compression, classification, regression, and related optimization problems',
       'Proceedings of the IEEE', '86', '2210-2239', '10.1109/5.726788',
       'deterministic annealing: posterior weights at a temperature that falls over the iterations (Refine3D anneal_iters)'),
    _r('neal_hinton1998', '3d', 'Neal RM, Hinton GE',
       1998, 'A view of the EM algorithm that justifies incremental, sparse, and other variants',
       'Learning in Graphical Models (NATO ASI Series 89)', '', '355-368', '10.1007/978-94-011-5014-9_12',
       'incremental expectation-maximisation: kept sufficient statistics, one block of the data per pass (Refine3D active_set)'),
    _r('scheres_chen2012', '3d', 'Scheres SHW, Chen S',
       2012, 'Prevention of overfitting in cryo-EM structure determination',
       'Nature Methods', '9', '853-854', '10.1038/nmeth.2115',
       'gold-standard half-set refinement'),
    _r('penczek2010', '3d', 'Penczek PA',
       2010, 'Image restoration in cryo-electron microscopy',
       'Methods in Enzymology', '482', '35-72', '10.1016/S0076-6879(10)82002-6',
       'CTF correction by phase flipping and Wiener filtering (the wiki pages on the CTF and on reconstruction)'),
    _r('zhu2023', '3d', 'Zhu J, Zhang Q, Zhang H, Shi Z, Hu M, Bao C',
       2023, 'A minority of final stacks yields superior amplitude in single-particle cryo-EM',
       'Nature Communications', '14', '7822', '10.1038/s41467-023-43555-x',
       'CryoSieve: particles ranked by their high-frequency agreement with the map, removed in rounds (Sieve)'),
    _r('punjani2017', '3d', 'Punjani A, Rubinstein JL, Fleet DJ, Brubaker MA',
       2017, 'cryoSPARC: algorithms for rapid unsupervised cryo-EM structure determination',
       'Nature Methods', '14', '290-296', '10.1038/nmeth.4169',
       'stochastic ab initio reconstruction and multi-model refinement (InitialModel, HeteroRefine); the .cs / .csg file '
       'conventions'),
    _r('galaz_montoya2016', '3d', 'Galaz-Montoya JG, Hecksel CW, Baldwin PR, Wang E, Weaver SC, Schmid MF, Ludtke SJ, Chiu W',
       2016, 'Alignment algorithms and per-particle CTF correction for single particle cryo-electron tomography',
       'Journal of Structural Biology', '194', '383-394', '10.1016/j.jsb.2016.03.018',
       'hierarchical orientation search that keeps several candidates at each level, coarse to fine (Refine3D '
       'global_method beam)'),
    _r('stein1981', '3d', 'Stein CM',
       1981, 'Estimation of the mean of a multivariate normal distribution',
       'The Annals of Statistics', '9', '1135-1151', '10.1214/aos/1176345632',
       'shrinkage of a noisy mean with a known noise variance (local regularisation, local_reg)'),
    _r('efron_morris1973', '3d', 'Efron B, Morris C',
       1973, "Stein's estimation rule and its competitors - an empirical Bayes approach",
       'Journal of the American Statistical Association', '68', '117-130', '10.1080/01621459.1973.10481350',
       'positive-part shrinkage as empirical Bayes: the prior variance from the data (local regularisation, local_reg)'),
    _r('efron_stein1981', '3d', 'Efron B, Stein C',
       1981, 'The jackknife estimate of variance',
       'The Annals of Statistics', '9', '586-596', '10.1214/aos/1176345462',
       'delete-one-group jackknife standard errors of each step\'s gain (Gains by step)'),
    _r('lee1980', '3d', 'Lee JS',
       1980, 'Digital image enhancement and noise filtering by use of local statistics',
       'IEEE Transactions on Pattern Analysis and Machine Intelligence', 'PAMI-2', '165-168',
       '10.1109/TPAMI.1980.4766994',
       'local Wiener filter from local mean and variance with a known noise level (local regularisation, local_reg)'),
    _r('burt_adelson1983', '3d', 'Burt PJ, Adelson EH',
       1983, 'The Laplacian pyramid as a compact image code',
       'IEEE Transactions on Communications', '31', '532-540', '10.1109/TCOM.1983.1095851',
       'band-pass decomposition of an image by scale (local regularisation, local_reg)'),
    _r('zivanov2018', '3d', 'Zivanov J, Nakane T, Forsberg BO, Kimanius D, Hagen WJ, Lindahl E, Scheres SH',
       2018, 'New tools for automated high-resolution cryo-EM structure determination in RELION-3',
       'eLife', '7', 'e42166', '10.7554/eLife.42166',
       'per-particle defocus, astigmatism, B-factor and beam-tilt refinement in RELION-3 (CtfRefine)'),
    _r('russo_henderson2018', '3d', 'Russo CJ, Henderson R',
       2018, 'Ewald sphere correction using a single side-band image processing algorithm',
       'Ultramicroscopy', '187', '26-33', '10.1016/j.ultramic.2017.11.001',
       'Ewald sphere correction: each image inserted as its two single side bands, overlap-weighted (ewald)'),
    _r('derosier2000', '3d', 'DeRosier DJ',
       2000, 'Correction of high-resolution data for curvature of the Ewald sphere',
       'Ultramicroscopy', '81', '83-98', '10.1016/S0304-3991(99)00120-5',
       'the curvature criterion d = sqrt(lambda D / 1.4) for a particle of thickness D (ewald)'),
    _r('downing2018', '3d', 'Downing KH, Glaeser RM',
       2018, 'Estimating the effect of finite depth of field in single-particle cryo-EM',
       'Ultramicroscopy', '184', '94-99', '10.1016/j.ultramic.2017.08.007',
       'the 90 deg depth of field sqrt(2 lambda D): the resolution below which the Ewald correction is expected to gain (ewald)'),
    _r('wolf2006', '3d', 'Wolf M, DeRosier DJ, Grigorieff N',
       2006, 'Ewald sphere correction for single-particle electron microscopy',
       'Ultramicroscopy', '106', '376-382', '10.1016/j.ultramic.2005.11.001',
       'the image of a thick particle as the two Ewald sphere caps of its 3D transform (CtfRefine ewald)'),
    _r('zivanov2020', '3d', 'Zivanov J, Nakane T, Scheres SHW',
       2020, 'Estimation of high-order aberrations and anisotropic magnification from cryo-EM data sets in RELION-3.1',
       'IUCrJ', '7', '253-267', '10.1107/S2052252520000081',
       'higher-order aberrations and anisotropic magnification (CtfRefine optics, Polish)'),
    _r('zivanov2019', '3d', 'Zivanov J, Nakane T, Scheres SHW',
       2019, 'A Bayesian approach to beam-induced motion correction in cryo-EM single-particle analysis',
       'IUCrJ', '6', '5-17', '10.1107/S205225251801463X',
       'Bayesian polishing: per-particle motion tracks with a smoothness prior correlated between neighbours (Polish motion bayesian, TomoPolish motion, TomoRefine3D local_motion bayesian)'),
    _r('scheres2014', '3d', 'Scheres SH',
       2014, 'Beam-induced motion correction for sub-megadalton cryo-EM particles',
       'eLife', '3', 'e03665', '10.7554/eLife.03665',
       'per-frame B-factor weighting of particle movies (Polish)'),
    _r('grady2006', '3d', 'Grady L',
       2006, 'Random walks for image segmentation',
       'IEEE Trans Pattern Anal Mach Intell', '28', '1768-1783', '10.1109/TPAMI.2006.233',
       'the harmonic potential between markers that divides a map at a domain\'s neck (MaskCreate markers)'),
    _r('bai2015', '3d', 'Bai XC, Rajendra E, Yang G, Shi Y, Scheres SH',
       2015, 'Sampling the conformational space of the catalytic subunit of human γ-secretase',
       'eLife', '4', 'e11182', '10.7554/eLife.11182',
       'signal subtraction for focused classification and refinement (Subtract)'),
    _r('scheres2016', '3d', 'Scheres SHW',
       2016, 'Processing of Structurally Heterogeneous Cryo-EM Data in RELION',
       'Methods in Enzymology', '579', '125-157', '10.1016/bs.mie.2016.04.012',
       'signal subtraction and symmetry expansion in RELION (Subtract, SymExpand)'),
    _r('ilca2015', '3d', 'Ilca SL, Kotecha A, Sun X, Poranen MM, Stuart DI, Huiskonen JT',
       2015, 'Localized reconstruction of subunits from electron cryomicroscopy images of macromolecular complexes',
       'Nature Communications', '6', '8843', '10.1038/ncomms9843',
       'localised reconstruction: sub-particles re-centred and boxed (Subtract, SymExpand)'),
    _r('nakane2018', '3d', 'Nakane T, Kimanius D, Lindahl E, Scheres SH',
       2018, 'Characterisation of molecular motions in cryo-EM single-particle data by multi-body refinement in RELION',
       'eLife', '7', 'e36861', '10.7554/eLife.36861',
       'multi-body refinement (MultiBody)'),
    _r('tagare2015', 'heterogeneity', 'Tagare HD, Kucukelbir A, Sigworth FJ, Wang H, Rao M',
       2015, 'Directly reconstructing principal components of heterogeneous particles from cryo-EM images',
       'Journal of Structural Biology', '191', '245-262', '10.1016/j.jsb.2015.05.007',
       'principal components of the density reconstructed directly from the particle images'),
    _r('dashti2014', 'heterogeneity', 'Dashti A, Schwander P, Langlois R, Fung R, Li W, Hosseinizadeh A, Liao HY, Pallesen J, Sharma G, Stupina VA, Simon AE, Dinman JD, Frank J, Ourmazd A',
       2014, 'Trajectories of the ribosome as a Brownian nanomachine',
       'Proceedings of the National Academy of Sciences', '111', '17492-17497', '10.1073/pnas.1419276111',
       'free energy from the populations of a cryo-EM conformational continuum, G = -kT ln p (StatePathway)'),
    _r('fischer2010', 'heterogeneity', 'Fischer N, Konevega AL, Wintermeyer W, Rodnina MV, Stark H',
       2010, 'Ribosome dynamics and tRNA movement by time-resolved electron cryomicroscopy',
       'Nature', '466', '329-333', '10.1038/nature09206',
       'free-energy landscape from the populations of cryo-EM states under the equilibrium-quench assumption (StatePathway)'),
    _r('bock_grubmuller2022', 'heterogeneity', 'Bock LV, Grubmüller H',
       2022, 'Effects of cryo-EM cooling on structural ensembles',
       'Nature Communications', '13', '1709', '10.1038/s41467-022-29332-2',
       'how far plunge cooling may shift a conformational ensemble: the limit of the equilibrium-quench assumption (StatePathway)'),
    _r('silverman1990', 'heterogeneity', 'Silverman BW, Jones MC, Wilson JD, Nychka DW',
       1990, 'A Smoothed EM Approach to Indirect Estimation Problems, with Particular Reference to Stereology and Emission Tomography',
       'Journal of the Royal Statistical Society: Series B (Methodological)', '52', '271-303',
       '10.1111/j.2517-6161.1990.tb01788.x',
       'EM deconvolution with a smoothing step (EMS; StatePathway)'),
    _r('chazal2013', 'heterogeneity', 'Chazal F, Guibas LJ, Oudot SY, Skraba P',
       2013, 'Persistence-Based Clustering in Riemannian Manifolds',
       'Journal of the ACM', '60', '1-38', '10.1145/2535927',
       'basins of a density merged by persistence (the barrier between them; StatePathway)'),
    _r('shrake_rupley1973', 'modelling', 'Shrake A, Rupley JA',
       1973, 'Environment and exposure to solvent of protein atoms. Lysozyme and insulin',
       'Journal of Molecular Biology', '79', '351-371', '10.1016/0022-2836(73)90011-9',
       'solvent-accessible surface by dots: buried interface area per chain pair (StatePathway, Interfaces, ModelMorph)'),
    _r('krissinel_henrick2007', 'modelling', 'Krissinel E, Henrick K',
       2007, 'Inference of macromolecular assemblies from crystalline state',
       'Journal of Molecular Biology', '372', '774-797', '10.1016/j.jmb.2007.05.022',
       'PISA: interface area, solvation energy, P-value, CSS, hydrogen bonds and salt bridges of an interface (Interfaces; ModelMorph\'s interfaces per frame and its hydrogen bonds and salt bridges between frames)'),
    _r('chothia1976', 'modelling', 'Chothia C',
       1976, 'The nature of the accessible and buried surfaces in proteins',
       'Journal of Molecular Biology', '105', '1-12', '10.1016/0022-2836(76)90191-1',
       'the atomic radii of the accessible surface (the NACCESS set; Interfaces)'),
    _r('chawla2025', 'modelling', 'Chawla M, Kalra U, Petta A, Sharma S, Shaikh AR, Cavallo L, Oliva R',
       2025, 'COCOMAPS 2.0: a web server for identifying, analyzing, and visualizing atomic interactions at the interface of biomolecular complexes',
       'Bioinformatics', '41', 'btaf606', '10.1093/bioinformatics/btaf606',
       'the interaction classes of interface contacts: pi-pi, cation-pi, CH-pi, polar and apolar contacts (Interfaces)'),
    _r('fastpisa', 'modelling', 'Zyla DS', 2026, 'fastPISA: local PISA interface analysis',
       'Software', '', '', '', 'the interface analysis ported into Interfaces: its definitions and fitted constants (also ModelMorph\'s interfaces per frame)',
       url="https://github.com/dzyla/fastPISA"),
    _r('zhong2021', 'heterogeneity', 'Zhong ED, Bepler T, Berger B, Davis JH',
       2021, 'CryoDRGN: reconstruction of heterogeneous cryo-EM structures using neural networks',
       'Nature Methods', '18', '176-185', '10.1038/s41592-020-01049-4',
       'published latent coordinates of particles, compared with Modes3D\'s (the Modes3D page)'),
    _r('katsevich2015', 'heterogeneity', 'Katsevich E, Katsevich A, Singer A',
       2015, 'Covariance Matrix Estimation for the Cryo-EM Heterogeneity Problem',
       'SIAM Journal on Imaging Sciences', '8', '126-185', '10.1137/130935434',
       'the covariance of the density estimated from the particles\' second moments (Modes3D, Class3D\'s start)'),
    _r('anden_singer2018', 'heterogeneity', 'Andén J, Singer A',
       2018, 'Structural Variability from Noisy Tomographic Projections',
       'SIAM Journal on Imaging Sciences', '11', '1441-1492', '10.1137/17M1153509',
       'low-rank covariance estimation from projections, its eigenvectors as modes (Modes3D, Class3D\'s start)'),
    _r('gilles_singer2025', 'heterogeneity', 'Gilles MA, Singer A',
       2025, 'Cryo-EM heterogeneity analysis using regularized covariance estimation and kernel regression',
       'Proceedings of the National Academy of Sciences', '122', 'e2419140122', '10.1073/pnas.2419140122',
       'local (kernel) reconstruction of a particle\'s state from its neighbours in latent space (ModeMaps kernel maps)'),
    _r('hansen1982', 'heterogeneity', 'Hansen LP',
       1982, 'Large Sample Properties of Generalized Method of Moments Estimators',
       'Econometrica', '50', '1029-1054', '10.2307/1912775',
       'the weighted (generalised) method-of-moments refit of the covariance (Modes3D)'),
    _r('rosenthal_henderson2003', 'validation', 'Rosenthal PB, Henderson R',
       2003, 'Optimal Determination of Particle Orientation, Absolute Hand, and Contrast Loss in Single-particle Electron Cryomicroscopy',
       'Journal of Molecular Biology', '333', '721-745', '10.1016/j.jmb.2003.07.013',
       'the FSC 0.143 threshold, FSC weighting and B-factor sharpening (every 3D job, Sharpen)'),
    _r('westbrook2015', 'validation', 'Westbrook JD, Shao C, Feng Z, Zhuravleva M, Velankar S, Young J',
       2015, 'The chemical component dictionary: complete descriptions of constituent molecules in experimentally determined 3D macromolecules in the Protein Data Bank',
       'Bioinformatics', '31', '1274-1278', '10.1093/bioinformatics/btu789',
       'ideal coordinates and chirality of ligands without a restraint dictionary (LigandReport); atoms, bonds, chirality and planes of Celeris\'s own amino-acid restraints (RefineModel)'),
    _r('chen2013', 'validation', 'Chen S, McMullan G, Faruqi AR, Murshudov GN, Short JM, Scheres SHW, Henderson R',
       2013, 'High-resolution noise substitution to measure overfitting and validate resolution in 3D structure determination by single particle electron cryomicroscopy',
       'Ultramicroscopy', '135', '24-35', '10.1016/j.ultramic.2013.06.004',
       'high-resolution phase randomisation to correct the masked FSC'),
    _r('tan2017', 'validation', 'Tan YZ, Baldwin PR, Davis JH, Williamson JR, Potter CS, Carragher B, Lyumkis D',
       2017, 'Addressing preferred specimen orientation in single-particle cryo-EM through tilting',
       'Nature Methods', '14', '793-796', '10.1038/nmeth.4347',
       'directional (conical) FSC, 3DFSC, and sphericity'),
    _r('baldwin_lyumkis2020', 'validation', 'Baldwin PR, Lyumkis D',
       2020, 'Non-uniformity of projection distributions attenuates resolution in Cryo-EM',
       'Progress in Biophysics and Molecular Biology', '150', '160-183', '10.1016/j.pbiomolbio.2019.09.002',
       'the sampling compensation factor of the angular distribution'),
    _r('henderson2012', 'validation', 'Henderson R, Sali A, Baker ML, Carragher B, Devkota B, Downing KH, Egelman EH, Feng Z, Frank J, Grigorieff N, et al.',
       2012, 'Outcome of the First Electron Microscopy Validation Task Force Meeting',
       'Structure', '20', '205-214', '10.1016/j.str.2011.12.014',
       'reporting the full FSC curve and comparing masked with unmasked FSCs (the wiki page on the FSC)'),
    _r('vanheel_schatz2005', 'validation', 'van Heel M, Schatz M',
       2005, 'Fourier shell correlation threshold criteria',
       'Journal of Structural Biology', '151', '250-262', '10.1016/j.jsb.2005.05.009',
       'thresholds that depend on the number of voxels per shell (the wiki page on the FSC)'),
    _r('cardone2013', 'validation', 'Cardone G, Heymann JB, Steven AC',
       2013, 'One number does not fit all: Mapping local variations in resolution in cryo-EM reconstructions',
       'Journal of Structural Biology', '184', '226-236', '10.1016/j.jsb.2013.08.002',
       'local resolution by windowed FSC, as blocres (local_res)'),
    _r('wilson1927', 'validation', 'Wilson EB',
       1927, 'Probable Inference, the Law of Succession, and Statistical Inference',
       'Journal of the American Statistical Association', '22', '209-212', '10.1080/01621459.1927.10502953',
       'Wilson score intervals of the share of real particles (MapScore)'),
    _r('efron2001', 'validation', 'Efron B, Tibshirani R, Storey JD, Tusher V',
       2001, 'Empirical Bayes Analysis of a Microarray Experiment',
       'Journal of the American Statistical Association', '96', '1151-1160', '10.1198/016214501753382129',
       'the local false discovery rate, the probability that a particle is real (MapScore)'),
    _r('storey2002', 'validation', 'Storey JD',
       2002, 'A Direct Approach to False Discovery Rates',
       'Journal of the Royal Statistical Society Series B', '64', '479-498', '10.1111/1467-9868.00346',
       'the false discovery rate of the particle scores (MapScore)'),
    _r('henderson2013', 'validation', 'Henderson R',
       2013, 'Avoiding the pitfalls of single particle cryo-electron microscopy: Einstein from noise',
       'Proceedings of the National Academy of Sciences', '110', '18037-18041', '10.1073/pnas.1314449110',
       'Einstein from noise: references that pull noise into a structure (the wiki pages on Refine3D and 2D classification)'),
    _r('afonine2018', 'validation', 'Afonine PV, Klaholz BP, Moriarty NW, Poon BK, Sobolev OV, Terwilliger TC, Adams PD, Urzhumtsev A',
       2018, 'New tools for the analysis and validation of cryo-EM maps and atomic models',
       'Acta Crystallographica Section D', '74', '814-840', '10.1107/S2059798318009324',
       'map-model FSC in a model mask (phenix.mtriage) and CC_mask / CC_volume / CC_peaks (phenix.map_model_cc; ModelValidate, FitModel)'),
    _r('jiang_brunger1994', 'validation', 'Jiang JS, Brünger AT',
       1994, 'Protein hydration observed by X-ray diffraction. Solvation properties of penicillopepsin and neuraminidase crystal structures',
       'Journal of Molecular Biology', '243', '100-115', '10.1006/jmbi.1994.1633',
       'the molecular mask of CC_mask: atoms\' van der Waals radii widened by a probe radius, then shrunk (ModelValidate)'),
    _r('pintilie2020', 'validation', 'Pintilie G, Zhang K, Su Z, Li S, Schmid MF, Chiu W',
       2020, 'Measurement of atom resolvability in cryo-EM maps with Q-scores',
       'Nature Methods', '17', '328-334', '10.1038/s41592-020-0731-1',
       'Q-scores and the Q-score expected at a resolution (ModelValidate, FitModel)'),
    _r('barad2015', 'validation', 'Barad BA, Echols N, Wang RYR, Cheng Y, DiMaio F, Adams PD, Fraser JS',
       2015, 'EMRinger: side chain-directed model and map validation for 3D cryo-electron microscopy',
       'Nature Methods', '12', '943-946', '10.1038/nmeth.3541',
       'the EMRinger score: side-chain chi1 scans of the map at the model (ModelValidate, FitModel, RefineModel)'),
    _r('prisant2020', 'validation', 'Prisant MG, Williams CJ, Chen VB, Richardson JS, Richardson DC',
       2020, 'New tools in MolProbity validation: CaBLAM for CryoEM backbone, UnDowser to rethink "waters," and NGL Viewer '
       'to recapture online 3D graphics', 'Protein Science', '29', '315-329', '10.1002/pro.3786',
       'CaBLAM: carbonyl directions against the C-alpha trace for cryo-EM backbones (ModelValidate)'),
    _r('bharadwaj2026', 'maps', 'Bharadwaj A, de Bruin R, Jakobi AJ',
       2026, 'Confidence-guided cryo-EM map optimisation with LocScale-2.0',
       'Nature Communications', '17', '8778', '10.1038/s41467-026-75327-8',
       'model-free local amplitude scaling to a reference profile (Sharpen local model_free)'),
    _r('bharadwaj_jakobi2022', 'maps', 'Bharadwaj A, Jakobi AJ',
       2022, 'Electron scattering properties of biological macromolecules and their use for cryo-EM map sharpening',
       'Faraday Discussions', '240', '168-183', '10.1039/d2fd00078d',
       'the radial amplitude profile of proteins from electron scattering factors (Sharpen local model_free)'),
    _r('wilson1949', 'maps', 'Wilson AJC',
       1949, 'The probability distribution of X-ray intensities',
       'Acta Crystallographica', '2', '318-321', '10.1107/S0365110X49000813',
       'mean scattered intensity of randomly placed atoms: the generic reference falloff (Sharpen local model_free)'),
    _r('peng1996', 'validation', 'Peng LM, Ren G, Dudarev SL, Whelan MJ',
       1996, 'Robust Parameterization of Elastic and Absorptive Electron Atomic Scattering Factors',
       'Acta Crystallographica Section A', '52', '257-276', '10.1107/S0108767395014371',
       'five-Gaussian electron scattering factors of the model map (ModelValidate, FitModel, ModelMap)'),
    _r('goddard2018', 'validation', 'Goddard TD, Huang CC, Meng EC, Pettersen EF, Couch GS, Morris JH, Ferrin TE',
       2018, 'UCSF ChimeraX: Meeting modern challenges in visualization and analysis',
       'Protein Science', '27', '14-25', '10.1002/pro.3235',
       "fitmap's local refinement: correlation about the mean in the model map's envelope (FitModel)"),
    _r('alexa2022', 'validation', 'Alexa M',
       2022, 'Super-Fibonacci Spirals: Fast, Low-Discrepancy Sampling of SO(3)',
       '2022 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)', '', '8281-8290',
       '10.1109/CVPR52688.2022.00811',
       'the rotation grid of the global search (FitModel)'),
    _r('jumper2021', 'modelling', 'Jumper J, Evans R, Pritzel A, Green T, Figurnov M, Ronneberger O, Tunyasuvunakool K, Bates R, Žídek A, Potapenko A, et al.',
       2021, 'Highly accurate protein structure prediction with AlphaFold',
       'Nature', '596', '583-589', '10.1038/s41586-021-03819-2',
       'AlphaFold: the predicted structures, their pLDDT and predicted aligned error (ModelFromSequence); its invariant point attention in Structor\'s stage-2 network'),
    _r('oeffner2022', 'modelling', 'Oeffner RD, Croll TI, Millán C, Poon BK, Schlicksup CJ, Read RJ, Terwilliger TC',
       2022, 'Putting AlphaFold models to work with phenix.process_predicted_model and ISOLDE',
       'Acta Crystallographica Section D', '78', '1303-1314', '10.1107/S2059798322010026',
       'predicted models cut into rigid domains by graph clustering of their predicted aligned error, and B factors from the pLDDT (ModelFromSequence, ModelValidate)'),
    _r('fadini2026', 'modelling', 'Fadini A, Li M, McCoy AJ, Banjara S, Okumura H, Napier E, Fontana P, Khan AR, Jovine L, Terwilliger TC, et al.',
       2026, 'AlphaFold as a prior: experimental structure determination conditioned on a pretrained neural network',
       'Nature Methods', '23', '785-795', '10.1038/s41592-026-03047-4',
       'the idea of refining against experimental data with a structure prediction as the prior (RefineModel prior; done here without a network: the prediction\'s domains, PAE and pLDDT as restraints)'),
    _r('raghu2025', 'modelling', 'Raghu R, Levy A, Wetzstein G, Zhong ED',
       2025, 'Multiscale guidance of protein structure prediction with heterogeneous cryo-EM data',
       'Advances in Neural Information Processing Systems 38', '', '11329-11357', '10.52202/085713-0344',
       'a prediction guided by a cryo-EM map coarse to fine (RefineModel prior: rigid domains at low resolution first, the prior strongest at the coarse blur levels; RefineModel global_fit: its global term, optimal transport between the model and the map as point clouds, here on rigid domains)'),
    _r('cuturi2013', 'modelling', 'Cuturi M',
       2013, 'Sinkhorn distances: lightspeed computation of optimal transport',
       'Advances in Neural Information Processing Systems 26', '', '', '',
       'entropic optimal transport by Sinkhorn iterations (RefineModel global_fit: the model\'s residues sent onto the map\'s density)',
       url='https://papers.nips.cc/paper_files/paper/2013/hash/af21d0c97db2e27e13572cbf59eb343d-Abstract.html'),
    _r('chizat2018', 'modelling', 'Chizat L, Peyré G, Schmitzer B, Vialard FX',
       2018, 'Scaling algorithms for unbalanced optimal transport problems',
       'Mathematics of Computation', '87', '2563-2609', '10.1090/mcom/3303',
       'unbalanced transport with KL-relaxed marginals (RefineModel global_fit: density the model lacks and residues the map lacks need not be matched)'),
    _r('feydy2019', 'modelling', 'Feydy J, Séjourné T, Vialard FX, Amari S, Trouvé A, Peyré G',
       2019, 'Interpolating between optimal transport and MMD using Sinkhorn divergences',
       'Proceedings of Machine Learning Research (AISTATS 2019)', '89', '2681-2690', '',
       'debiased Sinkhorn divergence: the blur\'s pull to the centre removed with the cloud\'s transport onto itself (RefineModel global_fit)',
       url='https://proceedings.mlr.press/v89/feydy19a.html'),
    _r('croll2018', 'modelling', 'Croll TI',
       2018, 'ISOLDE: a physically realistic environment for model building into low-resolution electron-density maps',
       'Acta Crystallographica Section D', '74', '519-530', '10.1107/S2059798318002425',
       'restraining a model to a reference while fitting a low-resolution map (RefineModel prior); atoms pulled during a running refinement (the tug), interactive flexible fitting and the validation markers of the model editor (modelzone, modelflex, modelmarkers)'),
    _r('emsley2010', 'modelling', 'Emsley P, Lohkamp B, Scott WG, Cowtan K',
       2010, 'Features and development of Coot',
       'Acta Crystallographica Section D', '66', '486-501', '10.1107/S0907444910007493',
       'the model editor\'s view, mouse, keys and map colours, the Coot look and rendering mode, and its real-space refinement of a zone with rotamer, peptide-flip, rigid-body and terminal-residue fitting (the Refine model page\'s Edit tab and Exemplar: modelzone, modeltools, modelbuild)'),
    _r('yamashita2021', 'modelling', 'Yamashita K, Palmer CM, Burnley T, Murshudov GN',
       2021, 'Cryo-EM single-particle structure refinement and map calculation using Servalcat',
       'Acta Crystallographica Section D', '77', '1282-1291', '10.1107/S2059798321009475',
       'refinement against the map\'s Fourier coefficients with half-map-based weighting: the alternative route to real-space refinement named on the RefineModel page'),
    _r('croll_read2021', 'modelling', 'Croll TI, Read RJ',
       2021, 'Adaptive Cartesian and torsional restraints for interactive model rebuilding',
       'Acta Crystallographica Section D', '77', '438-446', '10.1107/S2059798321001145',
       'robust distance restraints to a reference model whose pull levels off far from the target (RefineModel prior)'),
    _r('nicholls2014', 'modelling', 'Nicholls RA, Fischer M, McNicholas S, Murshudov GN',
       2014, 'Conformation-independent structural comparison of macromolecules with ProSMART',
       'Acta Crystallographica Section D', '70', '2487-2499', '10.1107/S1399004714016241',
       'local interatomic distance restraints to a reference structure with a robust loss (RefineModel prior)'),
    _r('hiranuma2021', 'modelling', 'Hiranuma N, Park H, Baek M, Anishchenko I, Dauparas J, Baker D',
       2021, 'Improved protein structure refinement guided by deep learning based accuracy estimation',
       'Nature Communications', '12', '1340', '10.1038/s41467-021-21511-x',
       'the coordinate error estimated from a predicted lDDT, behind the pLDDT-to-B conversion (ModelValidate)'),
    _r('clauset2004', 'modelling', 'Clauset A, Newman MEJ, Moore C',
       2004, 'Finding community structure in very large networks',
       'Physical Review E', '70', '066111', '10.1103/PhysRevE.70.066111',
       'greedy modularity clustering of the PAE graph into domains (ModelFromSequence)'),
    _r('newman_girvan2004', 'modelling', 'Newman MEJ, Girvan M',
       2004, 'Finding and evaluating community structure in networks',
       'Physical Review E', '69', '026113', '10.1103/PhysRevE.69.026113',
       'the modularity a domain split maximises (ModelFromSequence)'),
    _r('blondel2008', 'modelling', 'Blondel VD, Guillaume JL, Lambiotte R, Lefebvre E',
       2008, 'Fast unfolding of communities in large networks',
       'Journal of Statistical Mechanics: Theory and Experiment', '2008', 'P10008', '10.1088/1742-5468/2008/10/P10008',
       "the move gain by which domain boundaries are refined residue by residue (ModelFromSequence)"),
    _r('mallat_zhang1993', 'modelling', 'Mallat SG, Zhang Z',
       1993, 'Matching pursuits with time-frequency dictionaries',
       'IEEE Transactions on Signal Processing', '41', '3397-3415', '10.1109/78.258082',
       'greedy placement, the best-scoring fragment first and the density it explains removed before the next (ModelFromSequence)'),
    _r('gotoh1982', 'modelling', 'Gotoh O',
       1982, 'An improved algorithm for matching biological sequences',
       'Journal of Molecular Biology', '162', '705-708', '10.1016/0022-2836(82)90398-9',
       'sequence alignment with affine gap costs: a predicted structure put on the query sequence (ModelFromSequence)'),
    _r('henikoff1992', 'modelling', 'Henikoff S, Henikoff JG',
       1992, 'Amino acid substitution matrices from protein blocks',
       'Proceedings of the National Academy of Sciences of the USA', '89', '10915-10919', '10.1073/pnas.89.22.10915',
       'the BLOSUM62 substitution matrix of the sequence alignment (ModelFromSequence)'),
    _r('kyte_doolittle1982', 'modelling', 'Kyte J, Doolittle RF',
       1982, 'A simple method for displaying the hydropathic character of a protein',
       'Journal of Molecular Biology', '157', '105-132', '10.1016/0022-2836(82)90515-0',
       "the hydropathy scale of the Studio's hydrophobicity colouring"),
    _r('varki2015', 'modelling', 'Varki A, Cummings RD, Aebi M, Packer NH, Seeberger PH, Esko JD, Stanley P, Hart G, '
       'Darvill A, Kinoshita T, et al.',
       2015, 'Symbol Nomenclature for Graphical Representations of Glycans',
       'Glycobiology', '25', '1323-1324', '10.1093/glycob/cwv091',
       "the shapes and colours of the Studio's glycan symbols (SNFG)"),
    _r('neelamegham2019', 'modelling', 'Neelamegham S, Aoki-Kinoshita K, Bolton E, Frank M, Lisacek F, Lütteke T, '
       "O'Boyle N, Packer NH, Stanley P, Toukach P, et al.",
       2019, 'Updates to the Symbol Nomenclature for Glycans guidelines',
       'Glycobiology', '29', '620-624', '10.1093/glycob/cwz045',
       "the SNFG table (2019) the Studio's glycan symbols follow"),
    _r('thieker2016', 'modelling', 'Thieker DF, Hadden JA, Schulten K, Woods RJ',
       2016, '3D implementation of the symbol nomenclature for graphical representation of glycans',
       'Glycobiology', '26', '786-787', '10.1093/glycob/cww076',
       "the Studio's 3D glycan symbols at the ring centres, turned with the ring (3D-SNFG)"),
    _r('labesse1997', 'modelling', "Labesse G, Colloc'h N, Pothier J, Mornon JP",
       1997, 'P-SEA: a new efficient assignment of secondary structure from C alpha trace of proteins',
       'Bioinformatics', '13', '291-295', '10.1093/bioinformatics/13.3.291',
       "secondary structure from the C-alpha trace: the cartoon's helices and strands (web/modelgeom.js secondary)"),
    _r('wang2008', 'modelling', 'Wang W, Juttler B, Zheng D, Liu Y',
       2008, 'Computation of rotation minimizing frames',
       'ACM Transactions on Graphics', '27', '1-18', '10.1145/1330511.1330513',
       "the modern cartoon's frames along the ribbon (double reflection; web/modelgeom.js modernSegment)"),
    _r('tien2013', 'modelling', 'Tien MZ, Meyer AG, Sydykova DK, Spielman SJ, Wilke CO',
       2013, 'Maximum allowed solvent accessibilites of residues in proteins',
       'PLoS ONE', '8', 'e80635', '10.1371/journal.pone.0080635',
       "the residues' largest solvent-accessible areas: relative burial in the Studio's colouring (web/studiocolour.js burial)"),
    _r('shannon1976', 'modelling', 'Shannon RD',
       1976, 'Revised effective ionic radii and systematic studies of interatomic distances in halides and chalcogenides',
       'Acta Crystallographica Section A', '32', '751-767', '10.1107/S0567739476001551',
       "the ionic radii the Studio draws ions with (ions size ionic; web/studiocolour.js IONIC)"),
    _r('thompson1997', 'modelling', 'Thompson JD, Gibson TJ, Plewniak F, Jeanmougin F, Higgins DG',
       1997, 'The CLUSTAL_X windows interface: flexible strategies for multiple sequence alignment aided by quality analysis tools',
       'Nucleic Acids Research', '25', '4876-4882', '10.1093/nar/25.24.4876',
       "the residue colours of the Studio's Clustal X scheme (web/studiocolour.js CLUSTAL)"),
    _r('connolly1983', 'modelling', 'Connolly ML',
       1983, 'Solvent-accessible surfaces of proteins and nucleic acids',
       'Science', '221', '709-713', '10.1126/science.6879170',
       'the solvent excluded (molecular) surface of a probe the Studio draws'),
    _r('shannon1948', 'modelling', 'Shannon CE',
       1948, 'A mathematical theory of communication',
       'Bell System Technical Journal', '27', '379-423', '10.1002/j.1538-7305.1948.tb01338.x',
       "the entropy of an alignment column (the Studio's conservation colouring)"),
    _r('henikoff1994', 'modelling', 'Henikoff S, Henikoff JG',
       1994, 'Position-based sequence weights',
       'Journal of Molecular Biology', '243', '574-578', '10.1016/0022-2836(94)90032-9',
       "the sequence weights of the Studio's conservation colouring"),
    _r('pei_grishin2001', 'modelling', 'Pei J, Grishin NV',
       2001, 'AL2CO: calculation of positional conservation in a protein sequence alignment',
       'Bioinformatics', '17', '700-712', '10.1093/bioinformatics/17.8.700',
       "the entropy-based conservation measure with a gap cutoff, here with position-based sequence weights (the Studio's conservation colouring)"),
    _r('needleman_wunsch1970', 'modelling', 'Needleman SB, Wunsch CD',
       1970, 'A general method applicable to the search for similarities in the amino acid sequence of two proteins',
       'Journal of Molecular Biology', '48', '443-453', '10.1016/0022-2836(70)90057-4',
       "the global alignment of a model chain to an alignment's first sequence (the Studio's conservation colouring)"),
    _r('lovell2003', 'validation', 'Lovell SC, Davis IW, Arendall WB, de Bakker PIW, Word JM, Prisant MG, Richardson JS, Richardson DC',
       2003, 'Structure validation by Calpha geometry: phi, psi and Cbeta deviation',
       'Proteins', '50', '437-450', '10.1002/prot.10286',
       'the definition of the Ramachandran regions (favoured 98 %, allowed 99.95 % contours) and the C-beta deviation (ModelValidate, FitModel)'),
    _r('chen2010', 'validation', 'Chen VB, Arendall WB, Headd JJ, Keedy DA, Immormino RM, Kapral GJ, Murray LW, Richardson JS, Richardson DC',
       2010, 'MolProbity: all-atom structure validation for macromolecular crystallography',
       'Acta Crystallographica Section D', '66', '12-21', '10.1107/S0907444909042073',
       'the RNA sugar-pucker test: delta against the 3\' phosphate\'s distance from the glycosidic bond (ModelValidate, Exemplar)'),
    _r('richardson2008', 'validation', 'Richardson JS, Schneider B, Murray LW, Kapral GJ, Immormino RM, Headd JJ, Richardson DC, Ham D, et al.',
       2008, 'RNA backbone: consensus all-angle conformers and modular string nomenclature (an RNA Ontology Consortium contribution)',
       'RNA', '14', '465-481', '10.1261/rna.657708',
       'the C3\'-endo / C2\'-endo delta ranges of RNA sugars (ModelValidate, Exemplar)'),
    _r('sobolev2020', 'validation', 'Sobolev OV, Afonine PV, Moriarty NW, Hekkelman ML, Joosten RP, Perrakis A, Adams PD',
       2020, 'A global Ramachandran score identifies protein structures with unlikely stereochemistry',
       'Structure', '28', '1249-1258', '10.1016/j.str.2020.08.005',
       'the Rama-Z score of a whole model\'s Ramachandran distribution (ModelValidate, with Celeris\'s own reference)'),
    _r('engh_huber2006', 'validation', 'Engh RA, Huber R',
       2006, 'Structure quality and target parameters',
       'International Tables for Crystallography', 'F', '382-392', '10.1107/97809553602060000695',
       'ideal backbone bond lengths and angles (ModelValidate, FitModel)'),
    _r('bondi1964', 'validation', 'Bondi A',
       1964, 'van der Waals Volumes and Radii',
       'The Journal of Physical Chemistry', '68', '441-451', '10.1021/j100785a001',
       'van der Waals radii of the clash count (ModelValidate, FitModel)'),
    _r('cordero2008', 'validation', 'Cordero B, Gomez V, Platero-Prats AE, Reves M, Echeverria J, Cremades E, Barragan F, Alvarez S',
       2008, 'Covalent radii revisited',
       'Dalton Transactions', '', '2832-2838', '10.1039/b801115j',
       'covalent radii: bonds of a model found by distance (ModelValidate, FitModel)'),
    _r('afonine2018rsr', 'modelling', 'Afonine PV, Poon BK, Read RJ, Sobolev OV, Terwilliger TC, Urzhumtsev A, Adams PD',
       2018, 'Real-space refinement in PHENIX for cryo-EM and crystallography',
       'Acta Crystallographica Section D', '74', '531-544', '10.1107/S2059798318006551',
       'the atom-centred map target and whole-model weight trials of real-space refinement (RefineModel); Phenix only as a yardstick'),
    _r('berkholz2009', 'modelling', 'Berkholz DS, Shapovalov MV, Dunbrack RL, Karplus PA',
       2009, 'Conformation dependence of backbone geometry in proteins',
       'Structure', '17', '1316-1325', '10.1016/j.str.2009.08.012',
       'the conformation-dependent library of backbone angles and bonds (RefineModel cdl)'),
    _r('moriarty2014', 'modelling', 'Moriarty NW, Tronrud DE, Adams PD, Karplus PA',
       2014, 'Conformation-dependent backbone geometry restraints set a new standard for protein crystallographic refinement',
       'The FEBS Journal', '281', '4061-4071', '10.1111/febs.12860',
       'the CDL v1.2 table (from cctbx, BSD-style LBNL; restraint_data/SOURCES.json has its commit) and its use as refinement restraints (RefineModel cdl)'),
    _r('terwilliger2012morph', 'modelling', 'Terwilliger TC, Read RJ, Adams PD, Brunger AT, Afonine PV, Grosse-Kunstleve RW, Hung LW',
       2012, 'Improved crystallographic models through iterated local density-guided model deformation and reciprocal-space refinement',
       'Acta Crystallographica Section D', '68', '861-870', '10.1107/S0907444912015636',
       'morphing: the smooth, density-guided shift field of RefineModel\'s morph stage, which pulls displaced parts of a docked model into their density'),
    _r('terwilliger2018map', 'modelling', 'Terwilliger TC, Adams PD, Afonine PV, Sobolev OV',
       2018, 'A fully automatic method yielding initial models from high-resolution cryo-electron microscopy maps',
       'Nature Methods', '15', '905-908', '10.1038/s41592-018-0173-1',
       'prior art of map-to-model building (phenix.map_to_model): residues reproduced by resolution on 476 maps (wiki page map-to-model)'),
    _r('pfab2021', 'modelling', 'Pfab J, Phan NM, Si D',
       2021, 'DeepTracer for fast de novo cryo-EM protein structure modeling and special studies on CoV-related complexes',
       'Proceedings of the National Academy of Sciences', '118', 'e2017525118', '10.1073/pnas.2017525118',
       'prior art: a voxel network predicting atoms and residue types, then chains traced from them (wiki page map-to-model)'),
    _r('he2022embuild', 'modelling', 'He J, Lin P, Chen J, Cao H, Huang SY',
       2022, 'Model building of protein complexes from intermediate-resolution cryo-EM maps with deep learning-guided automatic assembly',
       'Nature Communications', '13', '4066', '10.1038/s41467-022-31748-9',
       'prior art (EMBuild): predicted chain structures fitted on a main-chain probability map at 4-8 A (wiki page map-to-model)'),
    _r('he2023emready', 'modelling', 'He J, Li T, Huang SY',
       2023, 'Improvement of cryo-EM maps by simultaneous local and non-local deep learning',
       'Nature Communications', '14', '3217', '10.1038/s41467-023-39031-1',
       'prior art (EMReady): automatic model building used to compare processed versions of one map (wiki page map-to-model)'),
    _r('jamali2024', 'modelling', 'Jamali K, Käll L, Zhang R, Brown A, Kimanius D, Scheres SHW',
       2024, 'Automated model building and protein identification in cryo-EM maps',
       'Nature', '628', '450-457', '10.1038/s41586-024-07215-4',
       'prior art (ModelAngelo): a graph network over residue frames with sequence, HMM sequence search; the comparison of the wiki page map-to-model'),
    _r('giri_cheng2024', 'modelling', 'Giri N, Cheng J',
       2024, 'De novo atomic protein structure modeling for cryoEM density maps using 3D transformer and HMM',
       'Nature Communications', '15', '5511', '10.1038/s41467-024-49647-6',
       'prior art (Cryo2Struct): a voxel transformer and an HMM that aligns the sequence to C-alphas (wiki page map-to-model)'),
    _r('mondal2025', 'modelling', 'Mondal D, Kumar V, Satler T, Ramachandran R, Saltzberg D, Chemmama I, Pilla KB, Echeverria I, Webb BM, Gupta M, et al.',
       2025, 'Recognizing amino acid sidechains in a medium-resolution cryo-electron density map',
       'Protein Science', '34', 'e70217', '10.1002/pro.70217',
       'prior art (EMSequenceFinder): sequence assignment to traced fragments with a density network and a secondary-structure prior (wiki page map-to-model)'),
    _r('su2026cryoatom', 'modelling', 'Su B, Huang K, Peng Z, Amunts A, Yang J',
       2026, 'CryoAtom improves model building for cryo-EM',
       'Nature Structural & Molecular Biology', '33', '351-361', '10.1038/s41594-025-01713-3',
       'prior art (CryoAtom): a trunk adapted from AlphaFold2\'s architecture, with local attention and a 3D rotary position embedding (wiki page map-to-model)'),
    _r('dauparas2022', 'modelling', 'Dauparas J, Anishchenko I, Bennett N, Bai H, Ragotte RJ, Milles LF, Wicky BIM, Courbet A, de Haas RJ, Bethel N, et al.',
       2022, 'Robust deep learning-based protein sequence design using ProteinMPNN',
       'Science', '378', '49-56', '10.1126/science.add2187',
       "a network after ProteinMPNN's C-alpha-only architecture computes Structor's optional residue-type profile of the traced chains (no weights for it ship with Celeris)"),
    _r('roseman2000', 'modelling', 'Roseman AM',
       2000, 'Docking structures of domains into maps from cryo-electron microscopy using local correlation',
       'Acta Crystallographica Section D', '56', '1332-1340', '10.1107/S0907444900010908',
       "local correlation inside the model's footprint, the global docking score (FitModel)"),
    _r('tirion1996', 'modelling', 'Tirion MM',
       1996, 'Large Amplitude Elastic Motions in Proteins from a Single-Parameter, Atomic Analysis',
       'Physical Review Letters', '77', '1905-1908', '10.1103/PhysRevLett.77.1905',
       'an elastic network of springs between near atoms (ModelMorph: the model bends little where the density is weak)'),
    _r('atilgan2001', 'modelling', 'Atilgan AR, Durell SR, Jernigan RL, Demirel MC, Keskin O, Bahar I',
       2001, 'Anisotropy of Fluctuation Dynamics of Proteins with an Elastic Network Model',
       'Biophysical Journal', '80', '505-515', '10.1016/S0006-3495(01)76033-X',
       'the anisotropic network model: C-alpha springs within a distance cutoff, charged along each pair\'s direction (ModelMorph, StatePathway)'),
    _r('hayward_berendsen1998', 'modelling', 'Hayward S, Berendsen HJC',
       1998, 'Systematic analysis of domain motions in proteins from conformational change: new results on citrate synthase and T4 lysozyme',
       'Proteins', '30', '144-154', '10.1002/(SICI)1097-0134(19980201)30:2<144::AID-PROT4>3.0.CO;2-N',
       'domains as clusters of local rotations, screw axes and hinge residues (DynDom; ModelMorph)'),
    _r('moriarty2009', 'modelling', 'Moriarty NW, Grosse-Kunstleve RW, Adams PD',
       2009, 'electronic Ligand Builder and Optimization Workbench (eLBOW): a tool for ligand coordinate and restraint generation',
       'Acta Crystallographica Section D', '65', '1074-1080', '10.1107/S0907444909029436',
       'how many of geostd\'s monomer restraints were made (geostd, BSD-style LBNL; restraint_data/SOURCES.json has its commit; RefineModel)'),
    _r('long2017', 'modelling', 'Long F, Nicholls RA, Emsley P, Gražulis S, Merkys A, Vaitkus A, Murshudov GN',
       2017, 'AceDRG: a stereochemical description generator for ligands',
       'Acta Crystallographica Section D', '73', '112-122', '10.1107/S2059798317000067',
       'restraint dictionaries of new ligands read in the monomer-library format AceDRG writes (ligandcif.py; Exemplar, RefineModel ligand_restraints)'),
    _r('riniker_landrum2015', 'modelling', 'Riniker S, Landrum GA',
       2015, 'Better Informed Distance Geometry: Using What We Know To Improve Conformation Generation',
       'Journal of Chemical Information and Modeling', '55', '2562-2574', '10.1021/acs.jcim.5b00654',
       'ETKDG: the 3D conformer of a ligand made from a SMILES or a drawn molecule (RDKit; ligandcif.py restraints)'),
    _r('halgren1996', 'modelling', 'Halgren TA',
       1996, 'Merck molecular force field. I. Basis, form, scope, parameterization, and performance of MMFF94',
       'Journal of Computational Chemistry', '17', '490-519', '10.1002/(SICI)1096-987X(199604)17:5/6<490::AID-JCC1>3.0.CO;2-P',
       'MMFF94: the ligand conformer optimised before its bond lengths and angles become restraints (RDKit; ligandcif.py)'),
    _r('rappe1992', 'modelling', 'Rappe AK, Casewit CJ, Colwell KS, Goddard WA, Skiff WM',
       1992, 'UFF, a full periodic table force field for molecular mechanics and molecular dynamics simulations',
       'Journal of the American Chemical Society', '114', '10024-10035', '10.1021/ja00051a040',
       'UFF: the organic atoms of a metal-containing ligand (HEM) optimised where MMFF94 has no parameters (RDKit; ligandcif.py)'),
    _r('kabsch1976', 'modelling', 'Kabsch W',
       1976, 'A solution for the best rotation to relate two sets of vectors',
       'Acta Crystallographica Section A', '32', '922-923', '10.1107/S0567739476001873',
       'least-squares superposition of paired C-alpha atoms (superpose.py; Exemplar Superpose, Copy from reference, NCS)'),
    _r('zhang_skolnick2004', 'validation', 'Zhang Y, Skolnick J',
       2004, 'Scoring function for automated assessment of protein structure template quality',
       'Proteins', '57', '702-710', '10.1002/prot.20264',
       'TM-score of a superposition (pdb_align; the Studio\'s and Exemplar\'s Superpose)'),
    _r('mariani2013', 'validation', 'Mariani V, Biasini M, Barbato A, Schwede T',
       2013, 'lDDT: a local superposition-free score for comparing protein structures and models using distance difference tests',
       'Bioinformatics', '29', '2722-2728', '10.1093/bioinformatics/btt473',
       'lDDT-CA per residue of a superposition (studio_align.py; the Studio\'s and Exemplar\'s Superpose)'),
    _r('vagin2004', 'modelling', 'Vagin AA, Steiner RA, Lebedev AA, Potterton L, McNicholas S, Long F, Murshudov GN',
       2004, 'REFMAC5 dictionary: organization of prior chemical knowledge and guidelines for its use',
       'Acta Crystallographica Section D', '60', '2184-2195', '10.1107/S0907444904023510',
       'the monomer-library dictionary format ligand restraints are read in (ligandcif.py; RefineModel ligand_restraints, also inherited from the model\'s job)'),
    _r('moriarty2026', 'modelling', 'Moriarty NW, Case DA, Liebschner D, Adams PD',
       2026, 'Validated ligand geometries for macromolecular refinement restraints and molecular-mechanics force fields',
       'Acta Crystallographica Section D', '82', '216-226', '10.1107/S2059798326000975',
       'the validated ligand geometries around geostd, the source of the restraints for modified residues, nucleotides, sugars and ligands (RefineModel)'),
    _r('hintze2016', 'modelling', 'Hintze BJ, Lewis SM, Richardson JS, Richardson DC',
       2016, 'Molprobity\'s ultimate rotamer-library distributions for model validation',
       'Proteins', '84', '1177-1189', '10.1002/prot.25039',
       'Top8000 rotamer distributions and their contours (reference_data, CC-BY-4.0; RefineModel, ModelValidate)'),
    _r('williams2018', 'modelling', 'Williams CJ, Headd JJ, Moriarty NW, Prisant MG, Videau LL, Deis LN, Verma V, Keedy DA, Hintze BJ, Chen VB, et al.',
       2018, 'MolProbity: More and better reference data for improved all-atom structure validation',
       'Protein Science', '27', '293-315', '10.1002/pro.3330',
       'Top8000 Ramachandran distributions (reference_data, CC-BY-4.0; RefineModel, ModelValidate); the CaBLAM measures (ModelValidate)'),
    _r('word1999', 'modelling', 'Word JM, Lovell SC, LaBean TH, Taylor HC, Zalis ME, Presley BK, Richardson JS, Richardson DC',
       1999, 'Visualizing and quantifying molecular goodness-of-fit: small-probe contact dots with explicit hydrogen atoms',
       'Journal of Molecular Biology', '285', '1711-1733', '10.1006/jmbi.1998.2400',
       "van der Waals radii with explicit hydrogens: the contact term and clash count of RefineModel; Probe's contact rules of the all-atom clashscore (ModelValidate, Exemplar: modelh)"),
    _r('word1999b', 'validation', 'Word JM, Lovell SC, Richardson JS, Richardson DC',
       1999, 'Asparagine and glutamine: using hydrogen atom contacts in the choice of side-chain amide orientation',
       'Journal of Molecular Biology', '285', '1735-1747', '10.1006/jmbi.1998.2401',
       "Reduce's placement of hydrogens, as MolProbity's all-atom clashscore uses it (ModelValidate, Exemplar: modelh)"),
    _r('parsons2005', 'modelling', 'Parsons J, Holmes JB, Rojas JM, Tsai J, Strauss CEM',
       2005, 'Practical conversion from torsion space to Cartesian space for in silico protein synthesis',
       'Journal of Computational Chemistry', '26', '1063-1068', '10.1002/jcc.20237',
       'NeRF placement of atoms from bond, angle and torsion: residues added at a chain end and sugars on a glycan (modelbuild)'),
    _r('canutescu2003', 'modelling', 'Canutescu AA, Dunbrack RL Jr',
       2003, 'Cyclic coordinate descent: A robotics algorithm for protein loop closure',
       'Protein Science', '12', '963-972', '10.1110/ps.0242703',
       'Cyclic coordinate descent: the Edit tab\'s Rebuild closing a resampled stretch onto the residues either side (modelrebuild)'),
    _r('davis2006', 'modelling', 'Davis IW, Arendall WB, Richardson DC, Richardson JS',
       2006, 'The backrub motion: how protein backbone shrugs when a sidechain dances',
       'Structure', '14', '265-274', '10.1016/j.str.2005.10.007',
       'the backrub move of the Refine model page\'s Edit tab (modeltools)'),
    _r('emsley_crispin2018', 'modelling', 'Emsley P, Crispin M',
       2018, 'Structural analysis of glycoproteins: building N-linked glycans with Coot',
       'Acta Crystallographica Section D: Structural Biology', '74', '256-263', '10.1107/S2059798318005119',
       'N-linked glycan trees built sugar by sugar in the map (Next sugar / Build tree; modelbuild, glycans)'),
    _r('terwilliger2020', 'maps', 'Terwilliger TC, Ludtke SJ, Read RJ, Adams PD, Afonine PV',
       2020, 'Improvement of cryo-EM maps by density modification',
       'Nature Methods', '17', '923-927', '10.1038/s41592-020-0914-9',
       'density modification of half maps, as Phenix resolve_cryo_em (DensityModify, Refine3D ref_denmod)'),
    _r('ramani2008', 'maps', 'Ramani S, Blu T, Unser M',
       2008, 'Monte-Carlo SURE: a black-box optimization of regularization parameters for general denoising algorithms',
       'IEEE Transactions on Image Processing', '17', '1540-1554', '10.1109/TIP.2008.2001404',
       'Monte Carlo Stein (SURE) estimate of a modification\'s covariance with the signal from one half map alone '
       '(ref_denmod of Refine3D / LocalRefine / HeteroRefine / MultiBody / TomoRefine3D)'),
    _r('zhang_main1990', 'maps', 'Zhang KYJ, Main P',
       1990, 'Histogram matching as a new density modification technique for phase refinement and extension of protein '
       'molecules', 'Acta Crystallographica Section A', '46', '41-46', '10.1107/S0108767389009311',
       'the density histogram of known protein structures as the prior of density modification (DensityModify prior '
       'library / auto)'),
    _r('bovy2011', 'maps', 'Bovy J, Hogg DW, Roweis ST',
       2011, 'Extreme deconvolution: Inferring complete distribution functions from noisy, heterogeneous and incomplete observations',
       'The Annals of Applied Statistics', '5', '1657-1677', '10.1214/10-AOAS439',
       'extreme deconvolution: the density prior fitted with the noise deconvolved'),
    _r('mcmullan2016', 'maps', 'McMullan G, Faruqi AR, Henderson R',
       2016, 'Direct Electron Detectors',
       'Methods in Enzymology', '579', '1-17', '10.1016/bs.mie.2016.05.056',
       "detector MTF, and the ideal detector's sinc limit (Sharpen mtf)"),
    _r('sanchezgarcia2021', 'maps', 'Sanchez-Garcia R, Gomez-Blanco J, Cuervo A, Carazo JM, Sorzano COS, Vargas J',
       2021, 'DeepEMhancer: a deep learning solution for cryo-EM volume post-processing',
       'Communications Biology', '4', '874', '10.1038/s42003-021-02399-1',
       'DeepEMhancer, map post-processing by a trained network (the wiki page on masks and sharpening)'),
    _r('forsberg2023', 'maps', 'Forsberg BO, Shah PNM, Burt A',
       2023, 'A robust normalized local filter to estimate compositional heterogeneity directly from cryo-EM maps',
       'Nature Communications', '14', '5802', '10.1038/s41467-023-41478-1',
       'OccuPy\'s local scale of a map and the maps amplified or attenuated by it (Map tools local_scale / amplify / '
       'attenuate, for display)'),
    _r('jakobi2017', 'maps', 'Jakobi AJ, Wilmanns M, Sachse C',
       2017, 'Model-based local density sharpening of cryo-EM maps',
       'eLife', '6', 'e27131', '10.7554/eLife.27131',
       'LocScale, local amplitude scaling to a model map in windows (Sharpen local model; the wiki page on masks and sharpening)'),
    _r('kucukelbir2014', 'maps', 'Kucukelbir A, Sigworth FJ, Tagare HD',
       2014, 'Quantifying the local resolution of cryo-EM density maps',
       'Nature Methods', '11', '63-65', '10.1038/nmeth.2727',
       'ResMap, local resolution by local statistical tests (the wiki page on masks and sharpening)'),
    _r('egelman2000', 'helical', 'Egelman EH',
       2000, 'A robust algorithm for the reconstruction of helical filaments using single-particle methods',
       'Ultramicroscopy', '85', '225-234', '10.1016/S0304-3991(00)00062-0',
       'iterative helical real-space reconstruction: the screw imposed in real space after every solve'),
    _r('he_scheres2017', 'helical', 'He S, Scheres SHW',
       2017, 'Helical reconstruction in RELION',
       'Journal of Structural Biology', '198', '163-176', '10.1016/j.jsb.2017.02.003',
       "RELION's helical conventions, priors and symmetrisation (filament picking, helical Refine3D, HelicalSearch)"),
    _r('pothula2019', 'helical', 'Pothula KR, Smyrnova D, Schröder GF',
       2019, 'Clustering cryo-EM images of helical protein polymers for helical reconstructions',
       'Ultramicroscopy', '203', '132-138', '10.1016/j.ultramic.2018.12.009',
       "filaments sorted by the distribution of their segments over the 2D classes (Class2D filament_groups)"),
    _r('klug1958', 'helical', 'Klug A, Crick FHC, Wyckoff HW',
       1958, 'Diffraction by helical structures',
       'Acta Crystallographica', '11', '199-213', '10.1107/S0365110X58000517',
       'layer lines and Bessel orders of a helix (helical power spectra: predicted layer lines)'),
    _r('desfosses2014', 'helical', 'Desfosses A, Ciuffa R, Gutsche I, Sachse C',
       2014, 'SPRING - An image processing package for single-particle based helical reconstruction from electron cryomicrographs',
       'Journal of Structural Biology', '185', '15-26', '10.1016/j.jsb.2013.11.003',
       'summed power spectra of aligned segments for indexing a helix (helical power spectra of a filament Class2D / Extract)'),
    _r('derosier_moore1970', 'helical', 'DeRosier DJ, Moore PB',
       1970, 'Reconstruction of three-dimensional images from electron micrographs of structures with helical symmetry',
       'Journal of Molecular Biology', '52', '355-369', '10.1016/0022-2836(70)90036-7',
       'helical symmetry as a screw: the projection at azimuth alpha + k twist is the one at alpha moved by k rise (HelicalScan)'),
    _r('wagner2020', 'helical', 'Wagner T, Lusnig L, Pospich S, Stabrin M, Schönfeld F, Raunser S',
       2020, 'Two particle-picking procedures for filamentous proteins: SPHIRE-crYOLO filament mode and SPHIRE-STRIPER',
       'Acta Crystallographica Section D', '76', '613-620', '10.1107/S2059798320007342',
       'filament picking by line detection and by a trained picker (named on the Filaments wiki page as an alternative)'),
    _r('yuksel2011', 'helical', 'Yuksel C, Schaefer S, Keyser J',
       2011, 'Parameterization and applications of Catmull-Rom curves',
       'Computer-Aided Design', '43', '747-755', '10.1016/j.cad.2010.08.008',
       'the centripetal Catmull-Rom spline through hand-clicked filament points (FilamentPick)'),
    _r('diaz2010', 'helical', 'Diaz R, Rice WJ, Stokes DL',
       2010, 'Fourier-Bessel reconstruction of helical assemblies',
       'Methods in Enzymology', '482', '131-165', '10.1016/S0076-6879(10)82005-1',
       'indexing layer lines by their Bessel orders: candidate rise / twist from 2D power spectra (helindex.py)'),
    _r('scheres2020', 'helical', 'Scheres SHW',
       2020, 'Amyloid structure determination in RELION-3.1',
       'Acta Crystallographica Section D', '76', '94-101', '10.1107/S2059798319016577',
       'initial models of amyloids from 2D class averages spanning a crossover (AmyloidInitialModel)'),
    _r('zivanov2022', 'tomography', 'Zivanov J, Otón J, Ke Z, von Kügelgen A, Pyle E, Qu K, Morado D, Castaño-Díez D, Zanetti G, Bharat TA, et al.',
       2022, 'A Bayesian approach to single-particle electron cryo-tomography in RELION-4.0',
       'eLife', '11', 'e83724', '10.7554/eLife.83724',
       'pseudo-subtomograms as 2D tilt stacks, refined with per-tilt CTF and alignment, and per-particle motion over the tilt series (TomoExtract, TomoRefine3D, TomoCtfRefine, TomoPolish)'),
    _r('burt2024', 'tomography', 'Burt A, Toader B, Warshamanage R, von Kügelgen A, Pyle E, Zivanov J, Kimanius D, Bharat TAM, Scheres SHW',
       2024, 'An image processing pipeline for electron cryo-tomography in RELION-5',
       'FEBS Open Bio', '14', '1788-1804', '10.1002/2211-5463.13873',
       'RELION-5 tilt-series geometry, STAR files and sphere picking (every tomography job)'),
    _r('zheng2022', 'tomography', 'Zheng S, Wolff G, Greenan G, Chen Z, Faas FGA, Bárcena M, Koster AJ, Cheng Y, Agard DA',
       2022, 'AreTomo: an integrated software package for automated marker-free, motion-corrected cryo-electron '
       'tomographic alignment and reconstruction',
       'Journal of Structural Biology: X', '6', '100068', '10.1016/j.yjsbx.2022.100068',
       'TomoAlign engine progressive: AreTomo\'s projection matching against local slab reprojections'),
    _r('mastronarde_held2017', 'tomography', 'Mastronarde DN, Held SR',
       2017, 'Automated tilt series alignment and tomographic reconstruction in IMOD',
       'Journal of Structural Biology', '197', '102-113', '10.1016/j.jsb.2016.07.011',
       'fiducial / patch tilt-series alignment in IMOD, the reference TomoAlign was checked against; TomoAlign engine grouped follows its robust fitting, grouped variables and local alignments'),
    _r('aichert2015', 'tomography', 'Aichert A, Berger M, Wang J, Maass N, Doerfler A, Hornegger J, Maier AK',
       2015, 'Epipolar Consistency in Transmission Imaging',
       'IEEE Transactions on Medical Imaging', '34', '2205-2219', '10.1109/TMI.2015.2426417',
       'consistency of projection pairs without a reconstruction (TomoAlign: the common line along the tilt axis)'),
    _r('atkinson1997', 'tomography', 'Atkinson D, Hill DLG, Stoyle PNR, Summers PE, Keevil SF',
       1997, 'Automatic correction of motion artifacts in magnetic resonance images using an entropy focus criterion',
       'IEEE Transactions on Medical Imaging', '16', '903-910', '10.1109/42.650886',
       'retrospective motion correction by image sharpness (TomoAlign engine sharpness)'),
    _r('kremer1996', 'tomography', 'Kremer JR, Mastronarde DN, McIntosh JR',
       1996, 'Computer Visualization of Three-Dimensional Image Data Using IMOD',
       'Journal of Structural Biology', '116', '71-76', '10.1006/jsbi.1996.0013',
       'IMOD (its .xf alignment files are read)'),
    _r('mastronarde2005', 'tomography', 'Mastronarde DN',
       2005, 'Automated electron microscope tomography using robust prediction of specimen movements',
       'Journal of Structural Biology', '152', '36-51', '10.1016/j.jsb.2005.07.007',
       'SerialEM, whose .mdoc files TomoImport reads'),
    _r('martinezsanchez2014', 'tomography', 'Martinez-Sanchez A, Garcia I, Asano S, Lucic V, Fernandez JJ',
       2014, 'Robust membrane detection based on tensor voting for electron tomography',
       'Journal of Structural Biology', '186', '49-61', '10.1016/j.jsb.2014.02.015',
       'membranes as Hessian sheets refined by voting along them, then hysteresis (MembraneSegment)'),
    _r('duda_hart1972', 'picking', 'Duda RO, Hart PE',
       1972, 'Use of the Hough transformation to detect lines and curves in pictures',
       'Communications of the ACM', '15', '11-15', '10.1145/361237.361242',
       'the circle accumulator that finds whole vesicles from the bilayer response (Pick membrane)'),
    _r('loy_zelinsky2003', 'picking', 'Loy G, Zelinsky A',
       2003, 'Fast radial symmetry for detecting points of interest',
       'IEEE Transactions on Pattern Analysis and Machine Intelligence', '25', '959-973', '10.1109/TPAMI.2003.1217601',
       'every pixel votes along its gradient direction for the centres of rings (vesicle centres in Pick membrane)'),
    _r('fitzgibbon1999', 'picking', 'Fitzgibbon A, Pilu M, Fisher RB',
       1999, 'Direct least square fitting of ellipses',
       'IEEE Transactions on Pattern Analysis and Machine Intelligence', '21', '476-480', '10.1109/34.765658',
       'the direct ellipse fit of a squeezed or elongated vesicle rim (Pick membrane)'),
    _r('lindeberg1998', 'tomography', 'Lindeberg T',
       1998, 'Edge detection and ridge detection with automatic scale selection',
       'International Journal of Computer Vision', '30', '117-156', '10.1023/A:1008097225773',
       'scale-normalised second derivatives, the best scale per voxel (MembraneSegment)'),
    _r('frangi1998', 'tomography', 'Frangi AF, Niessen WJ, Vincken KL, Viergever MA',
       1998, 'Multiscale vessel enhancement filtering',
       'Medical Image Computing and Computer-Assisted Intervention (MICCAI 1998), LNCS 1496', '', '130-137',
       '10.1007/BFb0056195',
       'Hessian eigenvalue ratios that tell sheets from tubes and blobs (MembraneSegment)'),
    _r('radermacher1988', 'tomography', 'Radermacher M',
       1988, 'Three-Dimensional reconstruction of single particles from random and nonrandom tilt series',
       'Journal of Electron Microscopy Technique', '9', '359-394', '10.1002/jemt.1060090405',
       'weighted back-projection (TomoReconstruct)'),
    _r('brilot2012', '3d', 'Brilot AF, Chen JZ, Cheng A, Pan J, Harrison SC, Potter CS, Carragher B, Henderson R, Grigorieff N',
       2012, 'Beam-induced motion of vitrified specimen on holey carbon film',
       'Journal of Structural Biology', '177', '630-637', '10.1016/j.jsb.2012.02.003',
       'beam-induced motion of the specimen over a hole, along the beam too (Polish defocus_frames)'),
    _r('naydenova2020', '3d', 'Naydenova K, Jia P, Russo CJ',
       2020, 'Cryo-EM with sub-1 Å specimen movement',
       'Science', '370', '223-226', '10.1126/science.abb7927',
       'doming of the ice under the beam: the specimen moving along the beam during the exposure (Polish '
       'defocus_frames)'),
    # (Warp's image warp is Polish warp's model too: WHEN below)
    _r('tegunov2021', '3d', 'Tegunov D, Xue L, Dienemann C, Cramer P, Mahamid J',
       2021, 'Multi-particle cryo-EM refinement with M visualizes ribosome-antibiotic complex at 3.5 Å in cells',
       'Nature Methods', '18', '186-193', '10.1038/s41592-020-01054-7',
       'multi-particle refinement: a shared image warp over particles and frames (Polish warp; TomoPolish '
       'frame_motion, joint_defocus, volume_warp)'),
    _r('tegunov_cramer2019', 'tomography', 'Tegunov D, Cramer P',
       2019, 'Real-time cryo-electron microscopy data preprocessing with Warp',
       'Nature Methods', '16', '1146-1152', '10.1038/s41592-019-0580-y',
       "Warp's deconvolution filter (TomoReconstruct ctf deconv); its CTF model on a grid in space and time, the "
       "nearest earlier per-frame defocus (Polish defocus_frames)"),
    _r('liu2022', 'tomography', 'Liu YT, Zhang H, Wang H, Tao CL, Bi GQ, Zhou ZH',
       2022, 'Isotropic reconstruction for electron tomography with deep learning',
       'Nature Communications', '13', '6482', '10.1038/s41467-022-33957-8',
       "IsoNet's deconvolution filter (TomoReconstruct ctf deconv); its missing-wedge filling of rotated sub-tomograms "
       "(TomoDewedge)"),
    _r('wiedemann2024', 'tomography', 'Wiedemann S, Heckel R',
       2024, 'A deep learning method for simultaneous denoising and missing wedge reconstruction in cryogenic electron '
       'tomography', 'Nature Communications', '15', '8255', '10.1038/s41467-024-51438-y',
       'TomoDewedge: masked Fourier loss on rotated half-tomogram pairs with an extra wedge, missing-wedge updates'),
    _r('frangakis2002', 'tomography', 'Frangakis AS, Böhm J, Förster F, Nickell S, Nicastro D, Typke D, Hegerl R, Baumeister W',
       2002, 'Identification of macromolecular complexes in cryoelectron tomograms of phantom cells',
       'Proceedings of the National Academy of Sciences USA', '99', '14153-14158', '10.1073/pnas.172520299',
       'template matching in tomograms with the missing wedge (TomoPick, template mode)'),
    _r('cicek2016', 'tomography', 'Çiçek Ö, Abdulkadir A, Lienkamp SS, Brox T, Ronneberger O',
       2016, '3D U-Net: Learning Dense Volumetric Segmentation from Sparse Annotation',
       'Medical Image Computing and Computer-Assisted Intervention - MICCAI 2016, Lecture Notes in Computer Science', '',
       '424-432', '10.1007/978-3-319-46723-8_49',
       'the 3D U-Net of the learned tomogram picker (TomoPick, learned mode)'),
    _r('zhou2019', 'tomography', 'Zhou X, Wang D, Krähenbühl P',
       2019, 'Objects as Points', 'arXiv', '1904.07850', '', '',
       'heatmap peaks, the penalty-reduced focal loss and max-pool NMS (TomoPick, learned mode)',
       url='https://arxiv.org/abs/1904.07850'),
    _r('lin2017', 'tomography', 'Lin TY, Goyal P, Girshick R, He K, Dollár P',
       2017, 'Focal Loss for Dense Object Detection',
       '2017 IEEE International Conference on Computer Vision (ICCV)', '', '2999-3007', '10.1109/ICCV.2017.324',
       'the focal loss behind the learned tomogram picker\'s (TomoPick, learned mode)'),
    _r('peck2026', 'tomography', 'Peck A, Hutchings J, Schwartz J, Yu Y, Ermel UH, Kandel S, Kimanius D, Zhao Z, Zheng S, Artley B, et al.',
       2026, 'Lessons learned from a Kaggle challenge for particle picking in cryo-electron tomography',
       'Nature Methods', '23', '1908-1916', '10.1038/s41592-026-03198-4',
       'the design the learned tomogram picker follows: heatmap 3D U-Net, Gaussian targets, rotation / flip augmentation'),
    _r('peck2024', 'data', 'Peck A, Yu Y, Schwartz J, Cheng A, Ermel UH, Kandel S, Kimanius D, Montabana E, Serwas D, Siems H, et al.',
       2024, 'Annotating CryoET Volumes: A Machine Learning Challenge', 'bioRxiv', '', '', '10.1101/2024.11.04.621686',
       'the CZII phantom tomograms and their annotations: training and test data of the pretrained tomogram picker'),
    _r('martinezsanchez2024', 'data', 'Martinez-Sanchez A, Lamm L, Jasnin M, Phelippeau H',
       2024, 'Simulating the Cellular Context in Synthetic Datasets for Cryo-Electron Tomography',
       'IEEE Transactions on Medical Imaging', '43', '3742-3754', '10.1109/TMI.2024.3398401',
       'polnet: the simulated tomograms among the pretrained tomogram picker\'s training data'),
    _r('zeng2012', 'tomography', 'Zeng GL',
       2012, 'A filtered backprojection algorithm with characteristics of the iterative Landweber algorithm',
       'Medical Physics', '39', '603-607', '10.1118/1.3673956',
       'the back-projection filter that approximates N SIRT iterations (TomoReconstruct weighting sirt_like)'),
    _r('shi_tomasi1994', 'tomography', 'Shi J, Tomasi C',
       1994, 'Good features to track',
       'Proceedings of IEEE Conference on Computer Vision and Pattern Recognition CVPR-94', '', '593-600',
       '10.1109/CVPR.1994.323794',
       'the corner score that seeds the texture patches tracked through a tilt series (TomoAlign)'),
    _r('padfield2012', 'tomography', 'Padfield D',
       2012, 'Masked Object Registration in the Fourier Domain',
       'IEEE Transactions on Image Processing', '21', '2706-2718', '10.1109/TIP.2011.2181402',
       'the masked, overlap-normalised cross-correlation of the coarse tilt-series alignment (TomoAlign)'),
    _r('xiong2009', 'tomography', 'Xiong Q, Morphew MK, Schwartz CL, Hoenger AH, Mastronarde DN',
       2009, 'CTF determination and correction for low dose tomographic tilt series',
       'Journal of Structural Biology', '168', '378-387', '10.1016/j.jsb.2009.08.016',
       'the CTF of a tilted image: defocus varying across the tilt axis (TomoMotionCtf, TomoReconstruct)'),
    _r('bharat2015', 'tomography', 'Bharat TAM, Russo CJ, Löwe J, Passmore LA, Scheres SHW',
       2015, 'Advances in Single-Particle Electron Cryomicroscopy Structure Determination applied to Sub-tomogram '
       'Averaging', 'Structure', '23', '1743-1753', '10.1016/j.str.2015.06.026',
       'the 3D CTF model of a subtomogram (SubtomoRefine ctf_model; the missing wedge as a sum of tilt CTFs)'),
    _r('chaillet2025', 'tomography', 'Chaillet ML, Roet S, Veltkamp RC, Förster F',
       2025, 'pytom-match-pick: A tophat-transform constraint for automated classification in template matching',
       'Journal of Structural Biology: X', '11', '100125', '10.1016/j.yjsbx.2025.100125',
       'template-matching statistics: the erfc cut-off, the tophat filter, the phase-randomised template (TomoPick)'),
    _r('deteresa2023', 'data', 'de Teresa-Trueba I, Goetz SK, Mattausch A, Stojanovska F, Zimmerli CE, Toro-Nahuelpan M, Cheng DWC, Tollervey F, Pape C, Beck M, et al.',
       2023, 'Convolutional networks for supervised mining of molecular patterns within cellular context',
       'Nature Methods', '20', '284-294', '10.1038/s41592-022-01746-2',
       'DeePiCt and its S. pombe lamella annotations (EMPIAR-10988), the learned tomogram picker\'s benchmark'),
    _r('powell2025', 'data', 'Powell BM, Brant TS, Davis JH, Mosalaganti S',
       2025, 'Rapid structural analysis of bacterial ribosomes in situ',
       'Communications Biology', '8', '131', '10.1038/s42003-025-07586-y',
       'EMPIAR-11983, FIB-milled E. coli lamellae: the tilt-series alignment and in-situ ribosome benchmark'),
    _r('cheng2015', 'formats', 'Cheng A, Henderson R, Mastronarde D, Ludtke SJ, Schoenmakers RHM, Short J, Marabini R, Dallakyan S, Agard D, Winn M',
       2015, 'MRC2014: Extensions to the MRC format header for electron cryo-microscopy and tomography',
       'Journal of Structural Biology', '192', '146-150', '10.1016/j.jsb.2015.04.002',
       'the MRC2014 file format'),
    _r('hall1991', 'formats', 'Hall SR',
       1991, 'The STAR file: a new format for electronic data transfer and archiving',
       'Journal of Chemical Information and Computer Sciences', '31', '326-333', '10.1021/ci00002a020',
       'the STAR file format'),
    _r('burnley2017', 'formats', 'Burnley T, Palmer CM, Winn M',
       2017, 'Recent developments in the CCP-EM software suite',
       'Acta Crystallographica Section D', '73', '469-477', '10.1107/S2059798317007859',
       'CCP-EM, whose mrcfile library reads and writes MRC files'),
    _r('varadi2022', 'formats', 'Varadi M, Anyango S, Deshpande M, Nair S, Natassia C, Yordanova G, Yuan D, Stroe O, Wood G, Laydon A, et al.',
       2022, 'AlphaFold Protein Structure Database: massively expanding the structural coverage of protein-sequence space with high-accuracy models',
       'Nucleic Acids Research', '50', 'D439-D444', '10.1093/nar/gkab1061',
       'the AlphaFold Protein Structure Database: predicted models and PAE matrices by sequence or accession (ModelFromSequence, the sample)'),
    _r('varadi2024', 'formats', 'Varadi M, Bertoni D, Magana P, Paramval U, Pidruchna I, Radhakrishnan M, Tsenkov M, Nair S, Mirdita M, Yeo J, et al.',
       2024, 'AlphaFold Protein Structure Database in 2024: providing structure coverage for over 214 million protein sequences',
       'Nucleic Acids Research', '52', 'D368-D375', '10.1093/nar/gkad1011',
       "the AlphaFold DB's current release and its sequence lookup (ModelFromSequence)"),
    _r('uniprot2025', 'formats', 'The UniProt Consortium, Bateman A, Martin MJ, Orchard S, Magrane M, Adesina A, Ahmad S, Bowler-Barnett EH, Bye-A-Jee H, Carpentier D, et al.',
       2025, 'UniProt: the Universal Protein Knowledgebase in 2025',
       'Nucleic Acids Research', '53', 'D609-D617', '10.1093/nar/gkae1010',
       'UniProt: sequences and accessions of the sample and of predicted models (the sample, ModelFromSequence)'),
    _r('madeira2024', 'formats', 'Madeira F, Madhusoodanan N, Lee J, Eusebi A, Niewielska A, Tivey ARN, Lopez R, Butcher S',
       2024, 'The EMBL-EBI Job Dispatcher sequence analysis tools framework in 2024',
       'Nucleic Acids Research', '52', 'W521-W525', '10.1093/nar/gkae241',
       'the EMBL-EBI Job Dispatcher: BLAST searches of the AlphaFold DB (ModelFromSequence, with an e-mail address)'),
    _r('camacho2009', 'formats', 'Camacho C, Coulouris G, Avagyan V, Ma N, Papadopoulos J, Bealer K, Madden TL',
       2009, 'BLAST+: architecture and applications',
       'BMC Bioinformatics', '10', '421', '10.1186/1471-2105-10-421',
       'BLAST+ (blastp), run by the EBI service on request (ModelFromSequence)'),
    _r('steinegger_soding2017', 'formats', 'Steinegger M, Söding J',
       2017, 'MMseqs2 enables sensitive protein sequence searching for the analysis of massive data sets',
       'Nature Biotechnology', '35', '1026-1028', '10.1038/nbt.3988',
       "MMseqs2, behind the RCSB sequence search used to find similar sequences (ModelFromSequence)"),
    _r('rose2021', 'formats', 'Rose Y, Duarte JM, Lowe R, Segura J, Bi C, Bhikadiya C, Chen L, Rose AS, Bittrich S, Burley SK, et al.',
       2021, 'RCSB Protein Data Bank: Architectural Advances Towards Integrated Searching and Efficient Access to Macromolecular Structure Data from the PDB Archive',
       'Journal of Molecular Biology', '433', '166704', '10.1016/j.jmb.2020.11.003',
       'the RCSB search and data APIs: sequence searches and entity records (ModelFromSequence, the sample, ImportMap pdb_id)'),
    _r('burley2023', 'formats', 'Burley SK, Bhikadiya C, Bi C, Bittrich S, Chao H, Chen L, Craig PA, Crichlow GV, Dalenberg K, Duarte JM, et al.',
       2023, 'RCSB Protein Data Bank (RCSB.org): delivery of experimentally-determined PDB structures alongside one million computed structure models of proteins from artificial intelligence/machine learning',
       'Nucleic Acids Research', '51', 'D488-D508', '10.1093/nar/gkac1077',
       "the RCSB's computed structure models searched by sequence (ModelFromSequence)"),
    _r('young2017', 'formats', 'Young JY, Westbrook JD, Feng Z, Sala R, Peisach E, Oldfield TJ, Sen S, Gutmanas A, Armstrong DR, Berrisford JM, et al.',
       2017, 'OneDep: Unified wwPDB System for Deposition, Biocuration, and Validation of Macromolecular Structures in the PDB Archive',
       'Structure', '25', '536-545', '10.1016/j.str.2017.01.004',
       'the wwPDB OneDep system, where a deposition started through its Deposition API is finished (onedep.py)'),
    _r('wwpdb2024', 'formats', 'wwPDB Consortium, Turner J, Abbott S, Fonseca N, Pye R, Carrijo L, Duraisamy AK, Salih O, Wang Z, Kleywegt GJ, et al.',
       2024, 'EMDB—the Electron Microscopy Data Bank',
       'Nucleic Acids Research', '52', 'D456-D465', '10.1093/nar/gkad1019',
       'EMDB: maps fetched by their EMD code or a PDB entry (VolumeTools, ImportMap)'),
    _r('mistry2021', 'formats', 'Mistry J, Chuguransky S, Williams L, Qureshi M, Salazar GA, Sonnhammer ELL, Tosatto SCE, Paladin L, Raj S, Richardson LJ, et al.',
       2021, 'Pfam: The protein families database in 2021',
       'Nucleic Acids Research', '49', 'D412-D419', '10.1093/nar/gkaa913',
       'Pfam families\' seed alignments fetched into the Studio\'s sequence viewer (sequence fetch)'),
    _r('paysan_lafosse2023', 'formats', 'Paysan-Lafosse T, Blum M, Chuguransky S, Grego T, Pinto BL, Salazar GA, Bileschi ML, Bork P, Bridge A, Colwell L, et al.',
       2023, 'InterPro in 2022',
       'Nucleic Acids Research', '51', 'D418-D427', '10.1093/nar/gkac993',
       'InterPro, the service the Pfam seed alignments are fetched from (the Studio\'s sequence fetch)'),
    _r('lee_richards1971', 'modelling', 'Lee B, Richards FM',
       1971, 'The interpretation of protein structures: estimation of static accessibility',
       'Journal of Molecular Biology', '55', '379-400', '10.1016/0022-2836(71)90324-X',
       'the accessible surface (the reference the Studio\'s Shrake-Rupley areas were checked against, with FreeSASA)'),
    _r('pettersen2021', 'software', 'Pettersen EF, Goddard TD, Huang CC, Meng EC, Couch GS, Croll TI, Morris JH, Ferrin TE',
       2021, 'UCSF ChimeraX: structure visualization for researchers, educators, and developers',
       'Protein Science', '30', '70-82', '10.1002/pro.3943',
       'the command language whose syntax the Studio\'s command line follows for a subset of commands; its contact definition (the Studio\'s contacts, ModelMorph\'s contact changes)'),
    _r('paszke2019', 'software', 'Paszke A, Gross S, Massa F, Lerer A, Bradbury J, Chanan G, Killeen T, Lin Z, Gimelshein N, Antiga L, et al.',
       2019, 'PyTorch: An Imperative Style, High-Performance Deep Learning Library',
       'Advances in Neural Information Processing Systems', '32', '', '',
       'PyTorch, on which every computation runs',
       url='https://proceedings.neurips.cc/paper/2019/hash/bdbca288fee7f92f2bfa9f7012727740-Abstract.html'),
    _r('harris2020', 'software', 'Harris CR, Millman KJ, van der Walt SJ, Gommers R, Virtanen P, Cournapeau D, Wieser E, Taylor J, Berg S, Smith NJ, et al.',
       2020, 'Array programming with NumPy',
       'Nature', '585', '357-362', '10.1038/s41586-020-2649-2',
       'NumPy'),
    _r('virtanen2020', 'software', 'Virtanen P, Gommers R, Oliphant TE, Haberland M, Reddy T, Cournapeau D, Burovski E, Peterson P, Weckesser W, Bright J, et al.',
       2020, 'SciPy 1.0: fundamental algorithms for scientific computing in Python',
       'Nature Methods', '17', '261-272', '10.1038/s41592-019-0686-2',
       'SciPy'),
    _r('hunter2007', 'software', 'Hunter JD',
       2007, 'Matplotlib: A 2D Graphics Environment',
       'Computing in Science & Engineering', '9', '90-95', '10.1109/MCSE.2007.55',
       'Matplotlib (figures)'),
    _r('iudin2023', 'data', 'Iudin A, Korir PK, Somasundharam S, Weyand S, Cattavitello C, Fonseca N, Salih O, Kleywegt GJ, Patwardhan A',
       2023, 'EMPIAR: the Electron Microscopy Public Image Archive',
       'Nucleic Acids Research', '51', 'D1503-D1511', '10.1093/nar/gkac1062',
       'EMPIAR, the source of the public benchmark datasets'),
    _r('ermel2024', 'data', 'Ermel U, Cheng A, Ni JX, Gadling J, Venkatakrishnan M, Evans K, Asuncion J, Sweet A, Pourroy J, '
       'Wang ZS, Khandwala K, Nelson B, McCarthy D, Wang EM, Agarwal R, Carragher B',
       2024, 'A data portal for providing standardized annotations for cryo-electron tomography',
       'Nature Methods', '21', '2200-2202', '10.1038/s41592-024-02477-2',
       'the CryoET Data Portal, the source of DownloadCZPortal\'s tomograms, tilt series and annotations'),
    _r('dhakal2023', 'data', 'Dhakal A, Gyawali R, Wang L, Cheng J',
       2023, 'A large expert-curated cryo-EM image dataset for machine learning protein particle picking',
       'Scientific Data', '10', '392', '10.1038/s41597-023-02280-2',
       'CryoPPP, the picking benchmark (DeepPick)'),
    _r('sanchezgarcia2020', 'data', 'Sanchez-Garcia R, Segura J, Maluenda D, Sorzano COS, Carazo JM',
       2020, 'MicrographCleaner: A python package for cryo-EM micrograph cleaning using deep learning',
       'Journal of Structural Biology', '210', '107498', '10.1016/j.jsb.2020.107498',
       'hand-drawn masks that the junk network of Pick and DeepPick learned from'),
    _r('burendei2020', 'data', 'Burendei B, Shinozaki R, Watanabe M, Terada T, Tani K, Fujiyoshi Y, Oshima A',
       2020, 'Cryo-EM structures of undocked innexin-6 hemichannels in phospholipids',
       'Science Advances', '6', 'eaax3157', '10.1126/sciadv.aax3157',
       'INX-6 in nanodiscs (EMPIAR-10291), a benchmark dataset'),
    _r('lee_mackinnon2017', 'data', 'Lee CH, MacKinnon R',
       2017, 'Structures of the Human HCN1 Hyperpolarization-Activated Channel',
       'Cell', '168', '111-120.e11', '10.1016/j.cell.2016.12.023',
       'HCN1 (EMPIAR-10081), a benchmark dataset'),
    _r('bartesaghi2018', 'data', 'Bartesaghi A, Aguerrebere C, Falconieri V, Banerjee S, Earl LA, Zhu X, Grigorieff N, Milne JLS, Sapiro G, Wu X, et al.',
       2018, 'Atomic Resolution Cryo-EM Structure of β-Galactosidase',
       'Structure', '26', '848-856.e3', '10.1016/j.str.2018.04.004',
       "the beta-galactosidase model 6CVM, the map-to-model benchmarks' reference"),
    _r('campbell2015', 'data', 'Campbell MG, Veesler D, Cheng A, Potter CS, Carragher B',
       2015, '2.8 Å resolution reconstruction of the Thermoplasma acidophilum 20S proteasome using cryo-electron microscopy',
       'eLife', '4', 'e06380', '10.7554/eLife.06380',
       'T20S proteasome (EMPIAR-10025, EMD-6287), the T20S tutorial dataset'),
    _r('schur2016', 'data', 'Schur FKM, Obr M, Hagen WJH, Wan W, Jakobi AJ, Kirkpatrick JM, Sachse C, Kräusslich HG, Briggs JAG',
       2016, 'An atomic model of HIV-1 capsid-SP1 reveals structures regulating assembly and maturation',
       'Science', '353', '506-508', '10.1126/science.aaf9620',
       'HIV-1 Gag virus-like particles (EMPIAR-10164, EMD-4015, PDB 5L93), the tomography tutorial dataset'),
    _r('chinmaya2026', 'data', 'Chinmaya KV, Ekundayo B, Di Fabrizio M, Mohammed I, Radecke J, Stahlberg H, Kube M',
       2026, 'CryoWriter: a robotic solution for improved Cryo-EM grid preparation',
       'Nature Communications', '17', '7015', '10.1038/s41467-026-73752-3',
       'tobacco mosaic virus micrographs (EMPIAR-13339, EMD-55006), the helical tutorial dataset'),
)}

_SUFFIX: dict[str, str] = {}        # "Scheres 2012" twice -> 2012a / 2012b, in REFS order
_seen: dict[str, list] = {}
for _r_ in REFS.values():
    _SUFFIX[_r_.key] = ""
    _seen.setdefault(_r_.short, []).append(_r_.key)
_SUFFIX = {k: (("abcdefgh"[i]) if len(ks) > 1 else "") for ks in _seen.values() for i, k in enumerate(ks)}
del _seen, _r_

# ------------------------------------------------------------------------------------------- job types -> references
_FSC = ("scheres_chen2012", "rosenthal_henderson2003", "chen2013", "tan2017")    # what every 3D refinement reports
_TOMO3D = ("zivanov2022", "burt2024") + _FSC[:3]

JOB_REFS: dict[str, tuple] = {
    # movies and micrographs
    "Import": ("cheng2015",),
    "MotionCtf": ("zheng2017", "grant_grigorieff2015", "rohou_grigorieff2015", "mindell_grigorieff2003", "rice2018"),
    "RefitCtf": ("rohou_grigorieff2015", "mindell_grigorieff2003", "rice2018"),    # (the CTF part of MotionCtf)
    "Curate": ("rice2018",),
    "Starred": (),
    "MicrographSubset": (),
    "Denoise": ("lehtinen2018", "bepler2020", "buchholz2019", "ronneberger2015", "wiener1949"),
    # picking
    "Pick": ("roseman2003", "sanchezgarcia2020"),
    "ManualPick": ("tang2007",),
    "ReviewPicks": (),
    "MergePicks": (),
    "ImportPicks": (),
    "Extract": (),
    "DeepPick": ("ronneberger2015", "bepler2019", "dhakal2023", "sanchezgarcia2020"),
    "FilamentPick": ("he_scheres2017", "yuksel2011"),
    "FilamentNet": ("ronneberger2015", "bepler2019", "kiryo2017", "he_scheres2017"),
    "TemplateMatch": ("rickgauer2017", "lucas2021", "grant2018", "zhang2026"),
    # 2D
    "Class2D": ("sigworth1998", "scheres2005", "scheres2012a"),
    "Select": (),
    # 3D
    "InitialModel": ("punjani2017", "cappe_moulines2009", "scheres2012b", "scheres_chen2012", "rosenthal_henderson2003"),
    "Refine3D": ("scheres2012a", "scheres2012b") + _FSC + ("baldwin_lyumkis2020",),
    "HeteroRefine": ("punjani2017", "scheres2012a") + _FSC,
    "LocalRefine": ("scheres2012b",) + _FSC,
    "Reconstruct": ("scheres2012b",) + _FSC,
    "ParticleCurve": ("rosenthal_henderson2003", "scheres_chen2012", "chen2013"),
    "AttributeGains": ("scheres_chen2012", "chen2013", "efron_stein1981"),
    "BestMicrographs": ("rosenthal_henderson2003", "scheres_chen2012", "chen2013"),
    "Sieve": ("zhu2023", "scheres2012b") + _FSC,
    "CtfRefine": ("zivanov2018", "zivanov2020"),
    "Polish": ("zivanov2019", "scheres2014", "zivanov2020"),
    "RefineChain": ("zivanov2019", "scheres2014", "zivanov2020"),
    "Subtract": ("bai2015", "scheres2016", "ilca2015"),
    "SymExpand": ("scheres2016", "ilca2015"),
    "SubParticles": ("ilca2015", "scheres2012b") + _FSC,
    "MultiBody": ("nakane2018", "scheres_chen2012", "rosenthal_henderson2003"),
    # heterogeneity
    "Class3D": ("scheres2012a", "scheres2012b", "katsevich2015", "anden_singer2018") + _FSC,
    "Modes3D": ("kuhn1955",),           # (the covariance fit's references: WHEN, method covariance)
    "StatePathway": ("dashti2014", "fischer2010", "bock_grubmuller2022", "bovy2011", "silverman1990", "chazal2013",
                     "atilgan2001", "hayward_berendsen1998", "shrake_rupley1973", "tirion1996"),
    "ModeMaps": (),
    # maps and validation
    "Sharpen": ("rosenthal_henderson2003", "chen2013"),
    "DensityModify": ("terwilliger2020", "zhang_main1990", "bovy2011", "rosenthal_henderson2003"),
    "MaskCreate": (),
    "MapScore": (),
    "ModelValidate": ("peng1996", "afonine2018", "jiang_brunger1994", "pintilie2020", "barad2015", "prisant2020", "williams2018", "lovell2003",
                      "engh_huber2006", "bondi1964", "cordero2008", "oeffner2022", "hiranuma2021", "sobolev2020",
                      "hintze2016", "chen2010", "richardson2008", "word1999", "word1999b"),
    "FitModel": ("goddard2018", "roseman2000", "alexa2022", "peng1996", "afonine2018", "pintilie2020", "barad2015",
                 "lovell2003", "engh_huber2006", "bondi1964", "cordero2008"),
    "ModelFromSequence": ("jumper2021", "varadi2022", "varadi2024", "uniprot2025", "steinegger_soding2017", "rose2021",
                          "burley2023", "gotoh1982", "henikoff1992", "oeffner2022", "clauset2004", "newman_girvan2004",
                          "blondel2008", "mallat_zhang1993", "goddard2018", "roseman2000", "alexa2022",
                          "terwilliger2012morph", "peng1996", "afonine2018", "pintilie2020", "barad2015", "lovell2003",
                          "engh_huber2006", "bondi1964", "cordero2008"),
    "Structor": ("ronneberger2015", "jumper2021", "kuhn1955", "gotoh1982", "dauparas2022", "afonine2018rsr", "engh_huber2006", "lovell2003",
                 "hintze2016", "peng1996", "afonine2018", "pintilie2020", "nicholls2014"),
    "RefineModel": ("afonine2018rsr", "berkholz2009", "moriarty2014", "moriarty2026", "moriarty2009", "westbrook2015", "vagin2004", "hintze2016", "williams2018", "word1999", "engh_huber2006", "lovell2003",
                    "peng1996", "afonine2018", "pintilie2020", "barad2015", "bondi1964", "cordero2008"),
    "ModelMap": ("peng1996",),
    "Projections": (),                 # central slices with the 3D jobs' projector: nothing of its own published
    "SymmetryHint": (),                # self-correlation under rotations about axes found: nothing of its own published
    "SimulateParticles": (),           # the 3D jobs' projector and CTF with Gaussian noise: nothing of its own published
    "LigandReport": ("pintilie2020", "afonine2018", "peng1996", "cardone2013", "chen2013", "westbrook2015",
                     "bondi1964", "cordero2008"),
    "LigandRestraints": ("rdkit", "riniker_landrum2015", "halgren1996", "rappe1992", "long2017", "moriarty2009", "vagin2004",
                         "westbrook2015"),
    "UnexplainedDensity": ("peng1996", "cardone2013"),
    "Interfaces": ("fastpisa", "krissinel_henrick2007", "shrake_rupley1973", "chothia1976", "chawla2025"),
    "ModelMorph": ("tirion1996", "atilgan2001", "hayward_berendsen1998", "afonine2018rsr", "peng1996",
                   "pintilie2020", "afonine2018", "krissinel_henrick2007", "shrake_rupley1973", "fastpisa", "pettersen2021"),
    "VolumeTools": (),
    "ImportMap": ("cheng2015",),
    "ImportParticles": ("hall1991", "scheres2012b", "punjani2017"),
    "ExportParticles": (),
    "ExportPicks": (),
    "ImportMicrographs": ("rohou_grigorieff2015", "mindell_grigorieff2003"),   # (CTF fit; a CTF from a file: theirs)
    "ParticleSets": (),
    "ClassAverages": (),               # (class averages recomputed from stored 2D alignments: nothing published)
    "RebalanceViews": (),              # (view bins capped: nothing published)
    "DownloadEMPIAR": ("iudin2023",),   # the archive the data come from
    "DownloadCZPortal": ("ermel2024",),   # the portal the data come from (each dataset's own papers: its citation.json)
    # helical
    "HelicalSymmetry": ("he_scheres2017", "klug1958", "diaz2010", "derosier_moore1970", "desfosses2014"),  # the three below
    "HelicalSearch": ("he_scheres2017", "klug1958", "diaz2010"),
    "HelicalIndex": ("klug1958", "diaz2010"),
    "HelicalScan": ("klug1958", "derosier_moore1970", "desfosses2014"),
    "AmyloidInitialModel": ("scheres2020", "he_scheres2017"),
    # tomography
    "TomoImport": ("mastronarde2005", "burt2024"),
    "TomoMotionCtf": ("grant_grigorieff2015", "rohou_grigorieff2015", "mindell_grigorieff2003", "burt2024",
                      "mcmullan2015", "elferich2024"),
    "TomoAlign": ("burt2024", "mastronarde_held2017", "kremer1996", "aichert2015", "atkinson1997"),
    "TomoReconstruct": ("radermacher1988", "burt2024", "grant_grigorieff2015"),
    "TomoPick": ("roseman2003", "burt2024"),
    "TomoExtract": ("zivanov2022", "burt2024", "grant_grigorieff2015"),
    "TomoReconstructParticle": _TOMO3D,
    "TomoRefine3D": _TOMO3D,
    "TomoCtfRefine": ("zivanov2022", "burt2024"),
    "TomoPolish": ("zivanov2022", "burt2024"),
    "TomoClass3D": ("scheres2012b", "zivanov2022", "burt2024"),
    "MembraneSegment": ("martinezsanchez2014", "lindeberg1998", "frangi1998"),
    "PlaceMolecules": ("gibson1998", "mittring2007", "mcguire2013", "ermel2022", "goddard2018"),
    "TomoDewedge": ("wiedemann2024", "liu2022", "lehtinen2018", "buchholz2019", "ronneberger2015"),
    "TomoImportDynamo": ("castanodiez2012",),
    "TomoCropSubvolumes": ("castanodiez2012",),
    "SubtomoRefine": ("castanodiez2012", "roseman2003", "castanodiez2017"),
    "TomoExportDynamo": ("castanodiez2012",),
    "TomoExportWarp": ("tegunov_cramer2019", "tegunov2021"),   # the programs the files are written for
    "TomoHandPick": ("castanodiez_catalogue2017", "burt2024"),
}


def _on(v) -> bool:
    """A setting that is switched on: not False / 0 / "" / "none" / "off" / an empty list."""
    if isinstance(v, str):
        return v.strip().lower() not in ("", "none", "off", "no", "false", "0")
    if isinstance(v, (list, tuple, dict, set)):
        return len(v) > 0
    return bool(v)


def _is(setting: str, *values: str):
    return lambda p: str(p.get(setting, "")).strip().lower() in values


def _num(v, default: float = 0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _set(setting: str):
    return lambda p: _on(p.get(setting))


def _imported(fmt: str):
    """TomoImport that read alignments of this program (params alignment_formats, written when it read them)."""
    return lambda p: fmt in (p.get("alignment_formats") or ())


def _nnpu(p) -> bool:
    """DeepPick trained with the nnPU loss: as set, or as its loss auto chose (loss_used, written when it ran)."""
    return str(p.get("loss_used") or p.get("loss") or "").lower() == "nnpu"


def _eer(p) -> bool:
    m = p.get("movies")
    from .movieio import is_eer
    return any(is_eer(x) for x in (m if isinstance(m, (list, tuple)) else [m] if m else []))


def _helical_2d(p) -> bool:
    """Class2D's in-plane psi prior: on, or auto on filament segments (the job's params record which)."""
    h = str(p.get("helical", "auto")).lower()
    return h == "on" or (h == "auto" and bool(p.get("helical_2d_used", False)))


_MAP_EXTRAS = (("local_res", _set("local_res"), ("cardone2013",)), ("mtf", _set("mtf"), ("mcmullan2016",)))
_HELICAL = ("helical_rise_a", _set("helical_rise_a"), ("egelman2000", "he_scheres2017"))
_EWALD = ("ewald", _set("ewald"), ("russo_henderson2018", "zivanov2018", "derosier2000", "downing2018"))

_LOCALREG = ("stein1981", "efron_morris1973", "lee1980", "burt_adelson1983")

# settings-dependent references: (setting shown as "when <setting>", params -> bool, keys)
_PWEIGHTS = ("particle_weights", _set("particle_weights"), ("grigorieff2007", "kiefer_wolfowitz1956"))
# ref_denmod: half-map density modification (Terwilliger 2020), its mixture prior deconvolved for noise (Bovy 2011), the
# modification's covariance with the signal by Monte Carlo SURE (Ramani 2008), the noise level from the global per-shell
# FSC of the gold-standard halves (Scheres 2012)
_REFDENMOD = ("terwilliger2020", "bovy2011", "ramani2008", "scheres2012b")
WHEN: dict[str, tuple] = {
    "Import": (("EER movies", _eer, ("guo2020",)),),
    "TomoImport": (("alignments from IMOD", _imported("imod"), ("kremer1996",)),
                   ("alignments from AreTomo", _imported("aretomo"), ("zheng2022",)),
                   ("alignments from Warp", _imported("warp"), ("tegunov_cramer2019",))),
    "MotionCtf": (("gain estimate", _is("gain", "estimate"), ("afanasyev2015",)),
                  ("sample_tilt", _set("sample_tilt"), ("elferich2024", "mcmullan2015"))),
    "RefitCtf": (("sample_tilt", _set("sample_tilt"), ("elferich2024", "mcmullan2015")),),
    "TomoMotionCtf": (("sample_tilt", _set("sample_tilt"), ("elferich2024", "mcmullan2015")),),
    "Pick": (("filament_width_a", _set("filament_width_a"), ("he_scheres2017",)),
             ("membrane", lambda p: str(p.get("membrane") or "off") != "off", ("duda_hart1972", "loy_zelinsky2003", "fitzgibbon1999"))),
    "Extract": (("membrane_subtract", _set("membrane_subtract"), ("wang_sigworth2009",)),),
    "DeepPick": (("loss nnpu", _nnpu, ("kiryo2017",)),
                 ("loss nnpu, particles per micrograph estimated",
                  lambda p: _nnpu(p) and not float(p.get("expected_per_micrograph") or 0), ("elkan2008",))),
    "MaskCreate": (("markers", _set("markers"), ("grady2006",)),),
    "Polish": (("warp", _set("warp"), ("tegunov_cramer2019", "tegunov2021")),
               ("defocus_frames", _set("defocus_frames"), ("brilot2012", "naydenova2020", "tegunov_cramer2019"))),
    "RefineChain": (("warp", _set("warp"), ("tegunov_cramer2019", "tegunov2021")),
                    ("ewald", lambda p: _on(p.get("ewald")) and str(p.get("ewald")).strip().lower() != "start",
                     _EWALD[2])),
    "TemplateMatch": (("omit_sphere", _set("omit_sphere"), ("lucas2023",)),
                      ("rules", _set("rules"), ("zhang2026",)),
                      ("bfactor -1", lambda p: _num(p.get("bfactor", -1.0)) < 0, ("mcmullan2015",))),
    "TomoAlign": (("engine progressive", _is("engine", "progressive"), ("zheng2022",)),
                  ("engine auto with auto_progressive",
                   lambda p: _is("engine", "auto", "")(p) and _on(p.get("auto_progressive")), ("zheng2022",))),
    "Select": (("mode auto", _is("mode", "auto"), ("otsu1979",)),),
    "Refine3D": (("local_reg", _set("local_reg"), _LOCALREG), ("ref_denmod", _set("ref_denmod"), _REFDENMOD),
                 ("global_method beam", _is("global_method", "beam", "bounded"), ("galaz_montoya2016",)),
                 ("anneal_iters", _set("anneal_iters"), ("rose1998", "punjani2017")),
                 ("active_set", _set("active_set"), ("neal_hinton1998",)),
                 _PWEIGHTS, _HELICAL, _EWALD) + _MAP_EXTRAS,
    "LocalRefine": (("local_reg", _set("local_reg"), _LOCALREG), ("ref_denmod", _set("ref_denmod"), _REFDENMOD),
                    ("subtract", _set("subtract"), ("bai2015",)), _PWEIGHTS, _EWALD) + _MAP_EXTRAS,
    "CtfRefine": (("ewald_check", _set("ewald_check"), ("russo_henderson2018", "derosier2000", "downing2018")),
                  ("ewald", _set("ewald"), ("wolf2006", "russo_henderson2018"))),
    "HeteroRefine": (_HELICAL, ("ref_denmod in the per-class refinements",
                               lambda p: _on(p.get("ref_denmod")) and float(p.get("class_refine_iters") or 0) > 0,
                               _REFDENMOD)) + _MAP_EXTRAS,
    "MultiBody": (("ref_denmod", _set("ref_denmod"), _REFDENMOD),),
    "Class3D": (("sym_expand", _set("sym_expand"), ("scheres2016",)), _HELICAL) + _MAP_EXTRAS,
    "ModeMaps": (("kind kernel", _is("kind", "kernel"), ("gilles_singer2025",)),
                 ("kind clusters with deconvolve", lambda p: _is("kind", "clusters", "")(p)
                  and _on(p.get("deconvolve", False)), ("bovy2011",))),
    "Modes3D": (("method covariance", lambda p: str(p.get("method", "covariance")).strip().lower() == "covariance",
                 ("katsevich2015", "anden_singer2018", "hansen1982")),),
    "Class2D": (("helical", _helical_2d, ("he_scheres2017",)),
                ("filament_groups", _set("filament_groups"), ("pothula2019",))),
    "Reconstruct": (("local_reg", _set("local_reg"), _LOCALREG), _EWALD, _PWEIGHTS,
                    ("poses from TemplateMatch", _is("poses_type", "templatematch"), ("lucas2023", "zhang2026")),
                    ("omit_composite", _set("omit_composite"), ("lucas2023", "zhang2026", "chen2013"))) \
        + _MAP_EXTRAS,
    "Sieve": _MAP_EXTRAS,
    "SubParticles": (("subtract", _set("subtract"), ("bai2015",)),) + _MAP_EXTRAS,
    "Sharpen": (("local model_free", _is("local", "model_free"),
                 ("bharadwaj2026", "jakobi2017", "bharadwaj_jakobi2022", "wilson1949", "peng1996", "cardone2013")),
                ("local model", _is("local", "model"), ("jakobi2017", "peng1996", "cardone2013"))) + _MAP_EXTRAS,
    "TomoReconstructParticle": (_HELICAL,),
    "TomoRefine3D": (("global_iters", _set("global_iters"), ("scheres2012b",)),
                     ("local_reg", _set("local_reg"), _LOCALREG),
                     ("ref_denmod", _set("ref_denmod"), _REFDENMOD),
                     ("wiener", _set("wiener"), ("scheres2012b",)),
                     ("local_motion bayesian", lambda p: _is("local_motion", "bayesian")(p)
                      and float(p.get("local_radius_a") or 0) > 0, ("zivanov2019",)), _HELICAL) + _MAP_EXTRAS,
    "RefineModel": (("morph", _set("morph"), ("terwilliger2012morph",)),
                    ("global_fit", _is("global_fit", "on"), ("raghu2025", "cuturi2013", "chizat2018", "feydy2019")),
                    ("prior", _set("prior"), ("fadini2026", "raghu2025", "jumper2021", "oeffner2022", "hiranuma2021",
                                              "croll2018", "croll_read2021", "nicholls2014", "clauset2004",
                                              "newman_girvan2004", "blondel2008")),
                    ("edits", _set("edits"), ("emsley2010",))),      # (a model saved from the model editor; after prior: when_of keeps the first label)
    "ModelFromSequence": (("email", _set("email"), ("madeira2024", "camacho2009")),),
    "ImportMap": (("emdb_id", _set("emdb_id"), ("wwpdb2024",)), ("pdb_id", _set("pdb_id"), ("rose2021", "wwpdb2024"))),
    "VolumeTools": (("operation fetch_emdb", _is("operation", "fetch_emdb"), ("wwpdb2024",)),
                    ("operation local_scale / amplify / attenuate", _is("operation", "local_scale", "amplify",
                                                                        "attenuate"), ("forsberg2023",))),
    "TomoReconstruct": (("ctf deconv", _is("ctf", "deconv"), ("tegunov_cramer2019", "liu2022")),
                        ("weighting sirt_like", _is("weighting", "sirt_like"), ("zeng2012",))),
    "TomoPolish": (("motion", _set("motion"), ("zivanov2019",)),
                   ("frame_motion", _set("frame_motion"), ("tegunov2021",)),
                   ("joint_defocus", _set("joint_defocus"), ("tegunov2021",)),
                   ("volume_warp", _set("volume_warp"), ("tegunov2021",))),
    "TomoPick": (("mode template", _is("mode", "template"), ("frangakis2002",)),
                 # a RELION 5 trajectory set imported with the star picks (relion_tomo_align --motion)
                 ("trajectories", lambda p: _is("mode", "star")(p) and str(p.get("trajectories", "")).strip().lower()
                  not in ("", "none"), ("zivanov2022",)),
                 ("mode learned", _is("mode", "learned"), ("cicek2016", "zhou2019", "lin2017", "kiryo2017", "peck2026")),
                 # the shipped network: the learned picker's design, trained on CryoET Data Portal annotations (the
                 # CZII phantom, polnet sets, cellular tomograms)
                 ("mode pretrained", _is("mode", "pretrained"),
                  ("cicek2016", "zhou2019", "kiryo2017", "peck2026", "ermel2024", "peck2024", "martinezsanchez2024")),
                 # a 3D U-Net trained by the non-negative PU risk on trusted filaments, traced as the filament mode
                 ("mode filament_net", _is("mode", "filament_net"), ("cicek2016", "kiryo2017")),
                 ("tm_statistics", _set("tm_statistics"), ("chaillet2025",)),
                 # blob mode's background / particle split includes Otsu's threshold (tomo_pick.blob_threshold)
                 ("blob_threshold split", lambda p: _is("mode", "blob")(p) and _is("blob_threshold", "split")(p),
                  ("otsu1979",)),
                 # the cascade's threshold is the search-size (erfc) cut-off
                 ("mode template, search cascade",
                  lambda p: _is("mode", "template")(p) and _is("search", "cascade")(p), ("chaillet2025",))),
}

# code used outside the job types (the 2D command line, the Session / MCP 2D tools)
MODULE_REFS: dict[str, tuple] = {
    "engine": JOB_REFS["Class2D"],
    "cli": JOB_REFS["Class2D"],
    "stability": ("yang2012", "kuhn1955"),
    "isac": ("yang2012", "kuhn1955"),
    "optimize": ("yang2012", "kuhn1955"),
    "deep2d": JOB_REFS["Class2D"],
    "autoselect": ("otsu1979",),
    "regions": ("ronneberger2015",),
    "abinitio": ("punjani2017", "cappe_moulines2009", "scheres2012b", "scheres_chen2012", "rosenthal_henderson2003"),
    "helical": ("egelman2000", "he_scheres2017"),
    "helspectra": ("klug1958", "desfosses2014"),
    "helindex": ("klug1958", "diaz2010", "desfosses2014"),
    "sources": ("hall1991", "cheng2015", "punjani2017"),
    "export": ("hall1991", "scheres2012b", "punjani2017"),
    "maputil": ("cheng2015", "burnley2017"),
    "modeltools": ("emsley2010", "davis2006", "hintze2016", "lovell2003", "chen2010", "richardson2008"),
    "modelzone": ("emsley2010", "croll2018"),
    "modelflex": ("croll2018",),
    "modelmarkers": ("croll2018", "emsley2010"),
    "modelh": ("word1999", "word1999b"),
    "modelbuild": ("emsley2010", "parsons2005", "lovell2003", "williams2018", "emsley_crispin2018"),
    "modelrebuild": ("canutescu2003", "parsons2005", "williams2018", "engh_huber2006"),
    "seqfind": ("varadi2022", "varadi2024", "uniprot2025", "steinegger_soding2017", "rose2021", "burley2023", "madeira2024",
                "camacho2009", "gotoh1982", "henikoff1992"),
    "fragments": ("jumper2021", "oeffner2022", "clauset2004", "newman_girvan2004", "blondel2008"),
    "glycans": ("emsley_crispin2018",),
    "ligandcif": ("long2017", "moriarty2009", "vagin2004", "rdkit", "riniker_landrum2015", "halgren1996", "rappe1992"),
    "modelsuperpose": ("pdb_align", "kabsch1976", "zhang_skolnick2004", "mariani2013"),
    "localscale": ("forsberg2023",),
    "morphcontacts": ("krissinel_henrick2007", "shrake_rupley1973", "fastpisa", "pettersen2021"),
}


def _canon(job_type: str) -> str:
    """The registered spelling of a job type ("refine3d", "Refine3D", "tomo_refine3d" -> "Refine3D" / ...)."""
    if job_type in JOB_REFS or job_type in MODULE_REFS:
        return job_type
    flat = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
    for t in list(JOB_REFS) + list(MODULE_REFS):
        if flat(t) == flat(job_type):
            return t
    raise ValueError(f"unknown job type or module {job_type!r}: one of {', '.join(sorted(JOB_REFS))}")


def keys_for(job_type: str, params: dict | None = None) -> list[str]:
    """Reference keys of one job type (or MODULE_REFS module). params None: its base references and every
    settings-dependent one; params given (a job's settings): only those its settings switch on."""
    t = _canon(job_type)
    keys = list(JOB_REFS.get(t, MODULE_REFS.get(t, ())))
    for _label, test, extra in WHEN.get(t, ()):
        if params is None or test(params):
            keys += [k for k in extra if k not in keys]
    return keys


def refs_for(job_type: str | None = None, params: dict | None = None) -> list[Ref]:
    """The references (Ref) of a job type (see keys_for), or all of them (job_type None)."""
    if job_type is None:
        return list(REFS.values())
    return [REFS[k] for k in keys_for(job_type, params)]


def for_jobs(jobs, with_celeris: bool = True) -> list[Ref]:
    """References of several jobs ((type, params) pairs - params None: every settings-dependent one too - or objects
    with .type / .params), each once, in order of first use; Celeris itself first. Unknown types are skipped (a job type
    registered without an entry here)."""
    keys = ["celeris"] if with_celeris else []
    for j in jobs:
        t, p = (j if isinstance(j, tuple) else (j.type, dict(getattr(j, "params", None) or {})))
        try:
            ks = keys_for(t, p)
        except ValueError:
            continue
        keys += [k for k in ks if k not in keys]
    return [REFS[k] for k in keys]


def when_of(job_type: str) -> dict[str, str]:
    """key -> the setting that brings it in, for a job type's settings-dependent references."""
    out = {}
    for label, _test, extra in WHEN.get(_canon(job_type), ()):
        for k in extra:
            out.setdefault(k, label)
    return out


def citations(job_type: str | None = None, params: dict | None = None) -> list[dict]:
    """References as dicts (key, group, authors, year, title, journal, volume, pages, doi, url, used_for, short, text,
    link, group_title, and for a job type `when`: the setting that brings it in, "" for its base references).
    job_type None: every reference; a job type: what it rests on (with params: what those settings used)."""
    if job_type is None:
        return [r.as_dict() for r in REFS.values()]
    when = when_of(job_type)
    base = set(JOB_REFS.get(_canon(job_type), MODULE_REFS.get(_canon(job_type), ())))
    return [dict(r.as_dict(), when="" if r.key in base else when.get(r.key, "")) for r in refs_for(job_type, params)]


def text(refs: list[Ref] | None = None, numbered: bool = True) -> str:
    """Plain text: a numbered list of refs, or (refs None) every reference grouped under the GROUPS headings."""
    if refs is not None:
        return "\n".join((f"{i}. " if numbered else "") + f"{r.text}\n   used for: {r.used_for}"
                         for i, r in enumerate(refs, 1))
    out = []
    for g, title in GROUPS.items():
        rs = [r for r in REFS.values() if r.group == g]
        if rs:
            out += ["", title] + [f"  {r.text}\n      used for: {r.used_for}" for r in rs]
    return "\n".join(out).strip()


def _bib_escape(s: str) -> str:
    return s.replace("&", r"\&").replace("%", r"\%")


def bibtex(refs: list[Ref] | None = None) -> str:
    """BibTeX entries (article; misc for the software / proceedings without a journal volume)."""
    out = []
    for r in (list(REFS.values()) if refs is None else refs):
        names = [a.strip() for a in r.authors.split(",") if a.strip()]
        names = [n for n in names if n != "et al."]
        auth = " and ".join((f"{n.rsplit(' ', 1)[0]}, {'. '.join(n.rsplit(' ', 1)[1])}."
                             if re.fullmatch(r".+ [A-Z]{1,4}", n) else "{" + n + "}") for n in names)
        if "et al." in r.authors:
            auth += " and others"
        if r.key == "celeris":
            auth = "Zyla, Dawid S."
        kind = "software" if r.group == "celeris" else ("inproceedings" if "Advances in" in r.journal or
                                                         "Lecture Notes" in r.journal else "article")
        venue = "booktitle" if kind == "inproceedings" else ("note" if kind == "software" else "journal")
        f = [f"  author = {{{_bib_escape(auth)}}}", f"  title = {{{{{_bib_escape(r.title)}}}}}",
             f"  {venue} = {{{_bib_escape(r.journal)}}}", f"  year = {{{r.year}}}"]
        if r.volume:
            f.append(f"  volume = {{{r.volume}}}")
        if r.pages:
            f.append(f"  pages = {{{r.pages.replace('-', '--')}}}")
        if r.doi:
            f.append(f"  doi = {{{r.doi}}}")
        if r.url:
            f.append(f"  url = {{{r.url}}}")
        out.append(f"@{kind}{{{r.key},\n" + ",\n".join(f) + "\n}")
    return "\n\n".join(out)


def markdown(refs: list[Ref]) -> list[str]:
    """Markdown lines of a numbered reference list (report.py's methods.md)."""
    return [f"{i}. {r.authors} ({r.year}) {r.title.rstrip('.')}. *{r.journal}*"
            + (f" {r.volume}" if r.volume else "") + (((":" if r.volume else ", ") + r.pages) if r.pages else "") + "."
            + (f" [doi:{r.doi}]({r.link})" if r.doi else (f" <{r.url}>" if r.url else ""))
            for i, r in enumerate(refs, 1)]


class _CallableModule(types.ModuleType):
    """`cel.citations(...)` is this module called: the same as citations.citations(...)."""

    def __call__(self, job_type=None, params: dict | None = None) -> list[dict]:
        """job_type: a type ("Refine3D"), the API's method or plain name ("import_movies", "Initial model"), or a
        JobResult (its type and settings)."""
        from .api import JobResult
        if isinstance(job_type, JobResult):          # (one rule with the API's: a job of a type this version does
            from .api import citations as of_job    # not have lists none)
            return of_job(job_type, params)
        if job_type is not None and not isinstance(job_type, str) and hasattr(job_type, "type"):
            job_type, params = job_type.type, (getattr(job_type, "settings", None) if params is None else params)
        try:
            return citations(job_type, params)
        except ValueError:
            from .api import _spec_of                 # method / plain names: the API's lookup (loads the registries)
            return citations(_spec_of(job_type).type, params)


sys.modules[__name__].__class__ = _CallableModule
