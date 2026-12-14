# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Structor on top of a start model (a partial model - AlphaFold DB domains docked into the map, finished by Structor
with the sequence; Structor works on top of dock and build, in Structor mode alone):
a docked or built model - Model from sequence's placed AlphaFold DB domains, a Fit model into map job, a model saved
from the editor (a Refine model job), any job holding a model, or a model file - is kept where the map supports it and
Structor builds only what it leaves out. Without a start model Structor runs exactly as before (structor.build).

    kept, info = trim(prepare(model, origin), vol, apix)      # Structor's frame (voxel 0 at 0 A)
    r = structor.build(..., start=Start(kept, seqs, copies))   # the merged, completed and refined model

Steps (structor.build with start):
  1. trim: residues whose backbone reads the map (mean z at N, CA, C, O; three-residue mean along linked pieces) under
     `trim` x the start model's median are dropped, then leftover linked pieces under PIECE_MIN residues: a misdocked
     loop is taken from the trace instead; trimmed residues the trace puts nothing in place of are put back after
     step 3 (Start._restore), so trimming never leaves a hole the start model had filled;
  2. the map is traced and threaded exactly as without a start model (structor.trace_map: the register sees whole
     fragments, also where they run through the start model's density);
  3. combine: each start chain is placed in its entity's sequence (superpose.pair_residues, identity >= MIN_IDENTITY);
     a linked run of traced residues belongs to the start chain of its entity whose residues it repeats (>= AGREE_MIN,
     or all of a shorter run, at the same sequence position within AGREE_A; runs, not traced chains, because a traced
     copy can join pieces of different subunits). The start model is kept; a traced residue is taken only at a
     sequence position its start chain lacks (a run that repeats none: a start chain of its entity lacking it), within
     reach (REACH_A per residue between + 1 A) of that chain's nearest residues on both sides, and outside the start
     model's density by modelgrow's rule (Build here: BUILT_ZONE_A of a start atom, SIDE_ZONE_A of side-chain atoms
     beyond CB, JOIN_ZONE_A of a free chain end's own atoms; a free C end's C / O / OXT not counted) - the start chain's
     id and numbering carry on; residues no start chain takes stay in their traced chain (a copy the start model
     lacks). With SWAP, a start residue more than AGREE_A from the traced residue at its position in a run that repeats
     its chain is replaced where the traced one's backbone reads the map better and it lies outside the rest of the
     start model's zone;
  4. merge: the start residues kept + the traced ones, junction peptides between them set to ideal trans geometry
     (structor_trace.peptide); then Build missing parts (fill, each chain with its entity's sequence): only the parts
     with something to build (parts_to_build: anchors within reach, unbuilt density between them), the gaps of up to
     PATH_MAX residues closed by a path of C-alphas through that density (close_gaps, no editor); longer gaps and chain
     ends by Structor on the corridor / Build here's steps only with EDITOR_PARTS;
  5. one refinement of the merged model (structor.finish with finish_options): the start residues held by reference
     restraints among their own atoms (Nicholls et al. 2014's local reference pairs, modelrestr REF_*, at weight `hold`)
     in the first refinement, at HOLD_SECOND x `hold` in the second; both with Refine model in map's defaults
     (FINISH_REFINE).
"""
from __future__ import annotations

import os
import re
import time

import numpy as np

TRIM = 0.4                  # a start residue whose backbone map (3-residue mean) is under this x the start model's median
                            # is dropped (0: keep every residue); measured: records/benchmarks/structor-start.md
PIECE_MIN = 4               # linked start pieces shorter than this after trimming are dropped too
LINK_CN_A = 2.0             # start residues i, i+1 of a chain are peptide-linked when C(i) - N(i+1) is under this
MIN_IDENTITY = 0.5          # a start chain is a copy of an entity when this share of its aligned residues is identical
AGREE_A = 3.0               # a traced residue repeats a start residue: same entity position, C-alphas within this
AGREE_MIN = 3               # a traced run belongs to the start chain it repeats at this many positions (all of a shorter run)
REACH_A = 3.8               # a residue taken into a start chain lies within this x the residues between + 1 A of its
                            # nearest residues on either side
SWAP = True                 # a start residue off its traced counterpart (> AGREE_A) is replaced where the map favours it
HOLD = 1.0                  # weight of the start residues' reference restraints in the first refinement (0: none)
HOLD_SECOND = 0.1           # ... in the second (after the side chains), x HOLD: the final refinement fits the map
FINISH_REFINE = dict(cdl=True, flips=True, final_blur=0.15, b_max=999.0)   # refine_model's arguments with a start
                            # model: Refine model in map's defaults (RefineModelSettings cdl, peptide_flips, final_blur,
                            # b_max); measured: records/benchmarks/structor-start.md
# Build missing parts (fill): only parts with unbuilt density (parts_to_build). The first design ran modelgrow's
# build_part (Structor's path, else Fill gap) on every missing part under one 600 s budget: 3.5-9x Structor's time,
# the budget reached on 6 of 9 maps for 7-24 residues (records/benchmarks/structor-start.md); per part (three of the
# maps) a gap of 1-4 residues took 30-36 s in the editor (Fill gap's live refinements, the editor's checks and saves)
PATH_MAX = 4                # gaps up to this many residues: closed by close_gaps (the density path, no editor; Build
                            # here's Fill gap range, CLOSE_LEFT). Measured on the merged models of four maps (the new
                            # residues' C-alphas against the deposited model): where both anchors lay within 1.5 A of
                            # their deposited positions the filled ones did too (0.7 - 1.4 A); gaps of 5 - 6 residues
                            # on a 3.25 A map were 5 - 13 A off in every copy; up to 10: 40 residues more on a 2.68 A
                            # map, none at a position the deposited model holds
PATH_LEVEL = 0.5            # voxels a new residue may take: this x the anchors' backbone map or above (modelgrow's
                            # CORRIDOR_LEVEL)
LINK_A = (3.3, 4.3)         # consecutive C-alphas of a path (modelgrow.LINK_A; voxel centres: the refinement settles them)
ANGLE_D = (4.6, 7.4)        # C-alpha (i - 1) to (i + 1) of a path (the virtual angle about 75 - 155 deg)
CLEAR_A = 4.0               # path C-alphas further apart in the chain at least this far apart
PATH_BEAM = 300             # paths kept per step of density_path's beam
END_REACH_A = 5.0           # a missing chain end is built when unbuilt density lies this close to its last C-alpha ...
END_MIN_A3 = 8.0            # ... of at least this volume (A^3)
PART_BUDGET_S = 60.0        # a chain end stops growing after this long (Build here's steps; a step is not cut short)
EDITOR_PARTS = False        # longer gaps (Structor on the corridor) and chain ends (Build here's steps) in the editor;
                            # off: on four maps 2.58 - 3.25 A they built 2 residues of 133 parts (the trace had already
                            # run Structor there) in 1 - 150 s, the editor engine's set-up 10 - 60 s


def _quiet(*a, **k):
    pass


# ------------------------------------------------------------------------------------------------- loading
MODEL_EXT = (".cif", ".mmcif", ".pdb", ".ent", ".cif.gz", ".mmcif.gz", ".pdb.gz", ".ent.gz")


def is_model_file(ref: str) -> bool:
    return str(ref or "").strip().lower().endswith(MODEL_EXT)


def source(project, ref) -> dict:
    """The start model a setting names: a job holding a model (its model file; mirrored = the fit placed it in the
    map's mirror image, mv.mirrored_fit) or a model file (absolute or relative to the project, as the model settings
    of the other model jobs: mv.model_source; on a cluster node a stored path - absolute, or leaving the project by
    ../ - taken through the lane's folders as Project.abs takes any recorded path). {path,
    job (id or None), mirrored, what, map (the job's map input and map_path: where its coordinates were placed, None
    for a file), flipped (the mirrored map a mirrored fit placed them in)}. ValueError when there is none."""
    from . import lanepaths
    from . import modelval as mv
    r = str(ref or "").strip()
    if not r:
        raise ValueError("no start model given")
    if is_model_file(r):
        r = os.path.normpath(os.path.expanduser(r))
        p = mv.model_source(project, project.abs(r) if hasattr(project, "abs") else lanepaths.here(r))
        return dict(path=p, job=None, mirrored=False, what=os.path.basename(p), map=None, flipped=None)
    j = project.job(int(r) if r.isdigit() else r)
    p = mv.model_file(j)
    if not p:
        raise ValueError(f"start model {r}: {j.name} holds no atomic model")
    fit = mv.mirrored_fit(project, j)
    pj = (fit or j).params or {}
    where = map_key(pj.get("map"), pj.get("map_path"), pj.get("cls"))
    return dict(path=p, job=j.id, mirrored=fit is not None, what=j.name,
                map=where if (where[0] or where[1]) else None, flipped=mv._flipped_map(fit) if fit is not None else None)


def map_key(map_in, map_path="", cls=0) -> tuple:
    """A job's map as its parameters name it: (map input, map_path, class)."""
    return (str(map_in or "").strip(), str(map_path or "").strip(), str(cls or 0).strip())


def start_hand(src: dict, target_map: tuple, target_file: str = "") -> str | None:
    """The hand a start model fixes for a target map (hand auto), or None when it fixes none: a start job placed in
    this map (its map input / map_path the target's) - mirrored when it was placed in the map's mirror image, as given
    otherwise; a mirrored fit's own mirrored map as the target - as given (its coordinates are in that map already).
    A start file, or a start job placed in another map, fixes none (read_fit then chooses by the map)."""
    if src.get("flipped") and target_file:
        try:
            if os.path.samefile(src["flipped"], target_file):
                return "as given"
        except OSError:
            pass
    if src.get("map") is None or tuple(src["map"]) != tuple(target_map):
        return None
    return "mirrored" if src.get("mirrored") else "as given"


FIT_MIN_Z = 1.0             # a start model whose median backbone reads less of the map (z over the box) is refused:
                            # it is not where this map's density is (another map, a shifted origin, a recentred box);
                            # a start chain that reads less is left out (chains_in_density: a copy placed off the map);
                            # a gap whose anchors read less is not closed (parts_to_build). Measured: 5.6 - 21 z on
                            # nine EMDB maps (records/benchmarks/structor-start.md); atoms in solvent read about 0


def read_fit(m, vol, apix: float, chains: bool = False) -> float:
    """The median backbone map value (z over the box; backbone_scores) of a model's amino-acid residues; chains: per
    chain, the best chain's (copies placed off the map do not hide the one fitted: chains_in_density leaves them out);
    NaN for none."""
    R = residue_table(m)
    sc = backbone_scores(m, vol, apix, R)
    ok = R["polymer"] & np.isfinite(sc)
    if not chains:
        return float(np.median(sc[ok])) if ok.any() else float("nan")
    meds = [float(np.median(sc[ok & (R["chain"] == ch)])) for ch in dict.fromkeys(R["chain"][ok].tolist())]
    return max(meds) if meds else float("nan")


def chains_in_density(m, vol, apix: float, log=_quiet) -> tuple:
    """(the model without the protein of its chains that read under FIT_MIN_Z, {chain: median z} of those left out): a
    chain's protein residues (amino acids without a HETATM record) scored by the mean map at whichever of N, CA, C, O
    they have (a C-alpha-only chain by its C-alphas), the chain by their median; a copy placed off the map or in another
    map's place goes whole - trimming would leave it to be put back where the trace builds nothing - and one with no
    backbone atom to read goes too. Of such a chain only the protein leaves: its other residues (waters, ligands
    sharing the chain name) stay where they read FIT_MIN_Z themselves (mean over their atoms). Chains without protein
    stay."""
    from . import modelbuild as mb
    from . import modelval as mv
    R = residue_table(m)
    n = len(R["chain"])
    het = np.asarray(m.het, bool) if getattr(m, "het", None) is not None and len(m.het) == len(m) else np.zeros(len(m), bool)
    prot = np.array([R["name"][r] in mb.AMINO and not het[R["starts"][r]] for r in range(n)], bool)
    sc = backbone_scores(m, vol, apix, R)
    out, gone, z_all = {}, np.zeros(n, bool), None
    for ch in dict.fromkeys(R["chain"].tolist()):
        mine = (R["chain"] == ch) & prot
        if not mine.any():
            continue
        v = sc[mine & np.isfinite(sc)]
        z = float(np.median(v)) if len(v) else float("nan")
        if z >= FIT_MIN_Z:
            continue
        out[str(ch)] = round(z, 3) if np.isfinite(z) else None
        gone |= mine
        log(f"[structor] start chain {ch}: " + (f"{len(v):,} residues read {z:.2f} z (median backbone), under "
                                               f"{FIT_MIN_Z:g}" if len(v) else "no backbone atom to read the map at")
            + ": its protein is left out, not in this map's density")
        z_all = _zmap(vol) if z_all is None else z_all
        X = np.asarray(m.xyz, np.float64)
        for r in np.flatnonzero((R["chain"] == ch) & ~prot):
            a, b = R["starts"][r], R["ends"][r]
            if not float(_at(z_all, apix, X[a:b]).mean()) >= FIT_MIN_Z:
                gone[r] = True
    if not gone.any():
        return m, out
    keep = np.ones(len(m), bool)
    for r in np.flatnonzero(gone):
        keep[R["starts"][r]:R["ends"][r]] = False
    return mv.subset(m, keep), out


def _model_line_parts(path):
    """Bounded binary fragments with start/end-of-line flags, without buffering an over-limit line."""
    import gzip
    from . import modelval as mv
    remaining = mv.MODEL_GZ_MAX
    first, after_cr = True, False
    with (gzip.open if path.lower().endswith(".gz") else open)(path, "rb") as f:
        while chunk := f.read(min(65536, remaining or 1)):
            remaining -= len(chunk)
            if remaining < 0:
                raise ValueError(f"{os.path.basename(path)}: more than {mv.MODEL_GZ_MAX / 1e9:.2g} GB. "
                                 "Use a smaller start model.")
            if after_cr and chunk.startswith(b"\n"):
                chunk = chunk[1:]
            after_cr = chunk.endswith(b"\r")
            lines = chunk.replace(b"\r\n", b"\n").replace(b"\r", b"\n").split(b"\n")
            for part in lines[:-1]:
                yield part, first, True
                first = True
            if lines[-1]:
                yield lines[-1], first, False
                first = False
        if not first:
            yield b"", False, True


_CIF_SCAN_PART = re.compile(rb"\s+|[^\s'\"#]+|['\"#]")


def _cif_scan_tokens(parts):
    """CIF tokens and whether they are bare. Keep at most 64 bytes per token for the atom-site scan."""
    word = quote = b""
    closing = text = comment = False
    for part, first, last in parts:
        if first:
            comment = False
            if part.startswith(b";"):
                if text:
                    yield word.removesuffix(b"\n"), False
                    word = b""
                    text, comment = False, True
                else:
                    text = True
                    part = part[1:]
        if text:
            word += part[:64 - len(word)]
            if last and len(word) < 64:
                word += b"\n"
            continue
        if comment:
            continue
        for match in _CIF_SCAN_PART.finditer(part):
            piece = match[0]
            space = piece.isspace()
            if closing:
                if space:
                    yield word, False
                    word = quote = b""
                elif len(word) < 64:
                    word += quote
                closing = False
            if quote:
                if piece == quote:
                    closing = True
                else:
                    word += piece[:64 - len(word)]
            elif space:
                if word:
                    yield word, True
                    word = b""
            elif not word and piece == b"#":
                comment = True
                break
            elif not word and piece in (b"'", b'"'):
                quote = piece
            else:
                word += piece[:64 - len(word)]
        if last and (word or quote):
            yield word, not quote
            word = quote = b""
            closing = False


def _cif_has_protein(parts, amino):
    fields = (b"group_pdb", b"auth_atom_id", b"label_atom_id", b"auth_comp_id", b"label_comp_id")
    columns, values = {}, {}
    header = False
    width = index = 0
    for token, bare in _cif_scan_tokens(parts):
        tag = token.lower() if bare else b""
        if tag == b"loop_":
            header = True
            width = index = 0
            columns.clear()
            values.clear()
        elif header and tag.startswith(b"_"):
            if tag.startswith(b"_atom_site.") and tag[11:] in fields and tag[11:] not in columns.values():
                columns[width] = tag[11:]
            width += 1
        elif tag.startswith((b"_", b"data_", b"save_")) or tag in (b"stop_", b"global_"):
            header = False
            width = 0
        elif width and columns:
            header = False
            if index in columns and token not in (b"?", b"."):
                values[columns[index]] = token
            index += 1
            if index == width:
                if (values.get(b"group_pdb") == b"ATOM"
                        and values.get(b"auth_atom_id", values.get(b"label_atom_id")) == b"CA"
                        and values.get(b"auth_comp_id", values.get(b"label_comp_id")) in amino):
                    return True
                index = 0
                values.clear()
        else:
            header = False
    return False


def has_protein(path: str) -> bool:
    """Scan for the first protein C-alpha at submission, without loading the model or buffering long lines."""
    from . import modelbuild as mb
    from . import pathmap
    path = pathmap.native(path)
    amino = {name.encode("ascii") for name in mb.AMINO}
    parts = _model_line_parts(path)
    if path.lower().removesuffix(".gz").endswith((".cif", ".mmcif")):
        return _cif_has_protein(parts, amino)
    prefix = b""
    for part, first, last in parts:
        if first:
            prefix = b""
        prefix += part[:20 - len(prefix)]
        if last and prefix.startswith(b"ATOM") and prefix[12:16].strip() == b"CA" and prefix[17:20].strip() in amino:
            return True
    return False


def protein_residues(m) -> int:
    """The polymer amino-acid residues of a model."""
    return int(residue_table(m)["polymer"].sum())


def prepare(m, origin=(0.0, 0.0, 0.0)):
    """A model as Structor works on it: hydrogens off, one conformer per residue (the highest occupancy), altlocs blank
    (the kept conformer's atoms at occupancy 1, every other atom's occupancy as given: a half-occupied ligand stays
    half), moved into Structor's frame (minus the map's origin)."""
    from dataclasses import replace
    from . import modelval as mv
    el = np.char.strip(np.asarray(m.element).astype(str)).astype(str)
    m = mv.subset(m, ~np.isin(np.char.upper(el), ("H", "D")))
    m = mv.one_conformer(m)
    alt = np.char.strip(np.asarray(m.alternate_ids()).astype(str))
    occ = np.where(alt != "", 1.0, np.asarray(m.occ, np.float64))
    return replace(m, xyz=np.asarray(m.xyz, np.float64) - np.asarray(origin, np.float64)[None],
                   altloc=np.full(len(m), "", dtype="U1"), b=np.asarray(m.b, np.float64), occ=occ)


# ------------------------------------------------------------------------------------------------- residues
def residue_table(m) -> dict:
    """Residues of a model in file order (a new residue where the chain, number with insertion code, name or HETATM
    flag changes): starts / ends (atom ranges), chain, number (int; None with an insertion code), rid (the number as
    written, insertion code included), name, amino acid (has N, CA, C), CA / N / C / O
    (NaN when absent), linked to the next (same chain, C - N < LINK_CN_A), polymer (an amino acid with N, CA and C and
    no HETATM record), key ((chain, rid, polymer): one residue's identity wherever two models are matched - a water or
    ligand numbered as a protein residue, an incomplete or HETATM residue named GLY included, is another)."""
    from . import modelbuild as mb
    ch = np.asarray(m.chain).astype(str)
    rs = np.char.strip(np.asarray(m.resseq).astype(str))
    rn = np.char.strip(np.asarray(m.resname).astype(str))
    het = np.asarray(m.het, bool) if getattr(m, "het", None) is not None and len(m.het) == len(ch) \
        else np.zeros(len(ch), bool)
    new = np.ones(len(ch), bool)
    if len(ch):
        new[1:] = (ch[1:] != ch[:-1]) | (rs[1:] != rs[:-1]) | (rn[1:] != rn[:-1]) | (het[1:] != het[:-1])
    starts = np.flatnonzero(new) if len(ch) else np.zeros(0, int)
    ends = np.r_[starts[1:], len(ch)].astype(int) if len(ch) else np.zeros(0, int)
    xyz = np.asarray(m.xyz, np.float64)
    nm = np.char.strip(np.asarray(m.name).astype(str))
    n = len(starts)
    at = {a: np.full((n, 3), np.nan) for a in ("CA", "N", "C", "O")}
    for r, (s0, s1) in enumerate(zip(starts, ends)):
        for k in range(s0, s1):
            if nm[k] in at and not np.isfinite(at[nm[k]][r]).all():
                at[nm[k]][r] = xyz[k]
    num = []
    for x in rs[starts]:
        try:
            num.append(int(x))
        except ValueError:
            num.append(None)
    aa = np.array([rn[s] in mb.AMINO and all(np.isfinite(at[a][r]).all() for a in ("N", "CA", "C"))
                   for r, s in enumerate(starts)], bool)
    poly = aa & ~het[starts]
    link = np.zeros(n, bool)
    for r in range(n - 1):
        if ch[starts[r]] == ch[starts[r + 1]] and poly[r] and poly[r + 1]:
            link[r] = float(np.linalg.norm(at["C"][r] - at["N"][r + 1])) < LINK_CN_A
    return dict(starts=starts, ends=ends, chain=ch[starts], num=num, rid=[str(x) for x in rs[starts]], name=rn[starts],
                aa=aa, link=link, polymer=poly,
                key=[(str(c), str(x), bool(a)) for c, x, a in zip(ch[starts], rs[starts], poly)], **at)


def residue_keys(m, R=None) -> list:
    """Per atom: its residue's key (residue_table's: chain, number as written, polymer amino acid or not)."""
    R = residue_table(m) if R is None else R
    out = []
    for k, a, b in zip(R["key"], R["starts"], R["ends"]):
        out += [k] * int(b - a)
    return out


def _pieces(R, keep=None) -> list:
    """Runs of linked polymer residues (indices), among keep (bool per residue) when given."""
    keep = R["polymer"] if keep is None else (keep & R["polymer"])
    out, cur = [], []
    for r in range(len(R["aa"])):
        if not keep[r]:
            if cur:
                out.append(cur)
            cur = []
            continue
        if cur and not (R["link"][cur[-1]] and cur[-1] == r - 1):
            out.append(cur)
            cur = []
        cur.append(r)
    if cur:
        out.append(cur)
    return out


# ------------------------------------------------------------------------------------------------- trimming
def backbone_scores(m, vol, apix: float, R=None) -> np.ndarray:
    """Per residue: the map (z over the box) at N, CA, C, O, their mean (trilinear; NaN for a residue without them)."""
    from scipy.ndimage import map_coordinates
    R = residue_table(m) if R is None else R
    v = np.asarray(vol, np.float32)
    z = (v - float(v.mean())) / max(float(v.std()), 1e-12)
    out = np.full(len(R["aa"]), np.nan)
    P = np.stack([R[a] for a in ("N", "CA", "C", "O")], 1)            # (n, 4, 3) x y z A
    ok = np.isfinite(P).all(2)
    pts = P[ok]
    if len(pts):
        vals = map_coordinates(z, (pts[:, ::-1] / float(apix)).T, order=1, mode="constant", cval=0.0)
        acc = np.zeros(P.shape[:2])
        acc[ok] = vals
        cnt = ok.sum(1)
        has = cnt > 0
        out[has] = acc[has].sum(1) / cnt[has]
    return out


def _smoothed(R, v) -> np.ndarray:
    """Per residue: the mean of v over it and its linked neighbours (three-residue window along linked pieces)."""
    out = np.asarray(v, np.float64).copy()
    for p in _pieces(R):
        x = np.asarray(v, np.float64)[p]
        for k in range(len(p)):
            w = x[max(0, k - 1):k + 2]
            w = w[np.isfinite(w)]
            out[p[k]] = float(w.mean()) if len(w) else np.nan
    return out


def trim(m, vol, apix: float, frac: float = TRIM, log=_quiet) -> tuple:
    """(the kept start model, info): amino-acid residues under frac x the median backbone score (three-residue mean
    along linked pieces) dropped, then linked pieces left under PIECE_MIN residues; other residues (ligands, nucleic
    acid, waters) kept as they are. info: residues, kept, trimmed (low map), trimmed_short, median, threshold, dropped
    (chain:number keys)."""
    from . import modelval as mv
    R = residue_table(m)
    sc = backbone_scores(m, vol, apix, R)
    aa = R["polymer"]
    n_aa = int(aa.sum())
    med = float(np.nanmedian(sc[aa])) if n_aa else float("nan")
    keep = np.ones(len(aa), bool)
    low = np.zeros(len(aa), bool)
    if frac > 0 and n_aa and np.isfinite(med) and med > 0:
        sm = sc.copy()
        for p in _pieces(R):
            v = sc[p]
            for k in range(len(p)):
                w = v[max(0, k - 1):k + 2]
                sm[p[k]] = float(np.nanmean(w)) if np.isfinite(w).any() else np.nan
        low = aa & ~(sm >= frac * med)
        keep &= ~low
    short = np.zeros(len(aa), bool)
    for p in _pieces(R, keep):
        if len(p) < PIECE_MIN:
            short[p] = True
    if frac > 0:
        keep &= ~short
    else:
        short[:] = False
    rows = np.concatenate([np.arange(a, b) for a, b, k in zip(R["starts"], R["ends"], keep) if k]) if keep.any() \
        else np.zeros(0, int)
    kept = mv.subset(m, rows.astype(np.int64))
    drop = [f"{R['chain'][r]}:{R['num'][r]}" for r in np.flatnonzero(~keep)]
    info = dict(residues=n_aa, kept=int((keep & aa).sum()), trimmed=int(low.sum()), trimmed_short=int((short & ~low).sum()),
                median=None if not np.isfinite(med) else round(med, 3), threshold=round(frac * med, 3) if np.isfinite(med) else None,
                trim=float(frac), dropped=drop)
    log(f"[structor] start model: {info['kept']:,} of {n_aa:,} residues kept; {info['trimmed']:,} under {frac:g} x the "
        f"median backbone map and {info['trimmed_short']:,} in pieces under {PIECE_MIN} residues left to be built again")
    return kept, info


# ------------------------------------------------------------------------------------------------- the start model
# bonds from each atom to the peptide junction (C of residue i, N of residue i + 1), by atom name; proline's CD and
# its hydrogens are bonded to its N. A pair is the junction's when the path through the C-N bond has at most 3 bonds.
_PREV_DEPTH = {"C": 0, "CA": 1, "O": 1, "OXT": 1, "N": 2, "CB": 2, "HA": 2, "HA2": 2, "HA3": 2}
_NEXT_DEPTH = {"N": 0, "CA": 1, "H": 1, "C": 2, "CB": 2, "HA": 2, "HA2": 2, "HA3": 2}
_NEXT_DEPTH_PRO = {**_NEXT_DEPTH, "CD": 1, "CG": 2, "HD2": 2, "HD3": 2}
_BACKBONE = {"N", "CA", "C", "O", "OXT", "H"}     # (backbone pairs 4 bonds apart are set by phi / psi alone: the native
                                                 # O(i) - C(i + 1) and N(i) - CA(i + 1) come within 2.6 - 2.75 A)


def _junction_pair(prev_name: str, next_name: str, next_resname: str = "") -> bool:
    """Whether an atom of residue i (prev_name) and one of residue i + 1 (next_name, of residue type next_resname) are
    at most 3 bonds apart through the peptide bond between them (bonded, 1-3 or 1-4: C-N, CA-N, O-N, C-CA, N-N through
    psi, CB-N, C-CB through phi, C-CD of a proline), or two backbone atoms 4 bonds apart (O-C, N-CA: phi / psi alone
    set them); any other pair closer than the zone is a clash (a side chain on its neighbour's)."""
    nd = (_NEXT_DEPTH_PRO if next_resname == "PRO" else _NEXT_DEPTH).get(next_name)
    pd = _PREV_DEPTH.get(prev_name)
    if pd is None or nd is None:
        return False
    bonds = pd + 1 + nd
    return bonds <= 3 or (bonds <= 4 and prev_name in _BACKBONE and next_name in _BACKBONE)


class Start:
    """The kept start model and what Structor needs from it (module docstring): each chain's place in the sequences,
    the zone traced residues stay out of, and the combination with the traced model (combine)."""

    def __init__(self, model, seqs: dict | None = None, copies: dict | None = None, info: dict | None = None,
                 log=_quiet, trimmed=None, full=None, swap: bool = SWAP):
        from . import modelgrow as mg
        self.model, self.info, self.log = model, dict(info or {}), log
        self.swap = bool(swap)                                 # (off with start_trim 0: every start residue kept)
        self.trimmed = trimmed                                 # the residues trim dropped (restored by combine where
                                                               # the trace puts nothing in their place)
        self.full = full                                       # the start model before trimming (its residues' order)
        self.seqs = dict(seqs or {})
        self.copies = dict(copies or {})
        self.R = residue_table(model)
        self.zone, self.side_zone, self.join_zone = mg.BUILT_ZONE_A, min(mg.SIDE_ZONE_A, mg.BUILT_ZONE_A), mg.JOIN_ZONE_A
        self._chains()
        self._zone()

    # ----------------------------------------------------------------------------------------- zone
    def _zone(self):
        """KD-trees of the start atoms by zone radius (module docstring, step 3)."""
        from scipy.spatial import cKDTree
        R = self.R
        X = np.asarray(self.model.xyz, np.float64)
        nm = np.char.strip(np.asarray(self.model.name).astype(str))
        nres = len(R["aa"])
        atom_res = np.repeat(np.arange(nres), R["ends"] - R["starts"]) if nres else np.zeros(0, int)
        prev_link = np.r_[False, R["link"][:-1]] if nres else np.zeros(0, bool)
        free_c = R["polymer"] & ~R["link"]                     # no peptide on the C side
        free_n = R["polymer"] & ~prev_link
        is_end = (free_c | free_n)[atom_res]
        c_end = free_c[atom_res] & np.isin(nm, ["C", "O", "OXT"])
        side = R["polymer"][atom_res] & ~np.isin(nm, ["N", "CA", "C", "O", "CB", "OXT"])
        X, is_end, side = X[~c_end], is_end[~c_end], side[~c_end]
        self._t_all = cKDTree(X[~is_end & ~side]) if (~is_end & ~side).any() else None
        self._t_side = cKDTree(X[~is_end & side]) if (~is_end & side).any() else None
        self._t_end = cKDTree(X[is_end]) if is_end.any() else None

    def free(self, P) -> np.ndarray:
        """Positions (N, 3, Structor's frame) outside the start model's zone."""
        P = np.asarray(P, np.float64).reshape(-1, 3)
        ok = np.ones(len(P), bool)
        if not len(P):
            return ok
        for t, d in ((self._t_all, self.zone), (self._t_side, self.side_zone), (self._t_end, self.join_zone)):
            if t is not None:
                ok &= t.query(P)[0] > d
        return ok

    # ----------------------------------------------------------------------------------------- sequences
    @staticmethod
    def _repeat_shifts(seq, positions):
        """Equivalent translations of the aligned letters, with the same gaps."""
        used = set(positions)
        first, last = min(used), max(used)
        if last - first + 1 == len(seq):
            return [0]
        pattern = "".join(re.escape(seq[p]) if p in used else "." for p in range(first, last + 1))
        return [match.start() - first for match in re.finditer(f"(?={pattern})", seq)]

    def _chains(self):
        """Each start chain placed in its entity's sequence: self.chains {chain: dict(entity, copy, pos {residue index:
        0-based sequence position}, offset (number - position - 1; 0 for a chain renumbered by the sequence))}."""
        from . import superpose as sp
        from .modelgeom import ONE
        R = self.R
        self.chains, self.renumbered, self._trim_pos = {}, [], {}
        self._repeats = {}
        order = list(dict.fromkeys(R["chain"].tolist()))
        by_ent = {}
        for ch in order:
            rr = np.flatnonzero((R["chain"] == ch) & R["polymer"])
            if len(rr) < 3 or not self.seqs:
                continue
            s1 = "".join(ONE.get(R["name"][r], "X") for r in rr)
            best = None
            for e, S in self.seqs.items():
                pr = sp.pair_residues(s1, S)
                if not pr:
                    continue
                same = sum(s1[i] == S[j] for i, j in pr)
                if same < MIN_IDENTITY * len(pr):
                    continue
                if best is None or same > best[0]:
                    best = (same, e, pr)
            if best is None:
                continue
            _, e, pr = best
            S = self.seqs[e]
            pos = {int(rr[i]): int(j) for i, j in pr}
            off = None                          # the residue numbers place the chain when one offset (the alignment's
            offs = [R["num"][r] - p - 1 for r, p in pos.items() if R["num"][r] is not None]    # most common) reads the
            if offs and all(R["num"][r] is not None for r in rr):                             # sequence as well
                vals, cnt = np.unique(offs, return_counts=True)
                o = int(vals[int(np.argmax(cnt))])
                byn = {int(r): R["num"][r] - o - 1 for r in rr if 0 <= R["num"][r] - o - 1 < len(S)}
                same = sum(ONE.get(R["name"][r], "X") == S[p] for r, p in byn.items())
                if len(byn) == len(rr) and same >= MIN_IDENTITY * len(rr) and \
                        same >= sum(s1[i] == S[j] for i, j in pr) - 2:     # (an alignment may put a gap elsewhere)
                    pos, off = byn, o
            renumber = off is None
            if renumber:
                if len(pos) == len(rr):                     # every residue in the sequence: numbered by it
                    self.renumbered.append(ch)
                    off = 0
                    kp, tp = self._full_place(ch, rr, S, pos)
                    pos = kp if kp is not None else pos
                    self._trim_pos.update(tp)
                else:
                    self.log(f"[structor] start chain {ch}: its numbering does not follow the sequence and some "
                             "residues are not in it; new residues are not joined to it")
                    continue
            shifts = [0]
            if renumber or off:
                trimmed_pos = [p for (c, _, _), p in self._trim_pos.items() if c == ch] if renumber else []
                shifts = self._repeat_shifts(S, [*pos.values(), *trimmed_pos])
            if not renumber and off in shifts:
                # A numbered ACDE at 1–4 or 10–13 already identifies its repeat.
                pos = {r: p + off for r, p in pos.items()}
                off = 0
            elif len(shifts) > 1:
                self._repeats[ch] = shifts
            k = len(by_ent.setdefault(e, []))
            by_ent[e].append(ch)
            self.chains[ch] = dict(entity=e, copy=k, pos=pos, offset=int(off))
        self._renumber([ch for ch in self.renumbered if ch not in self._repeats])

    def _renumber(self, chains):
        if not chains:
            return
        from dataclasses import replace
        from itertools import chain, count
        from string import ascii_uppercase
        R = self.R
        rs = np.asarray(self.model.resseq).astype(object).copy()      # (object: a fixed-width str array cuts 15 to 1)
        positions = {k: p for k, p in self._trim_pos.items() if k[0] in chains}
        for ch in chains:
            C = self.chains[ch]
            for r, p in C["pos"].items():
                rs[R["starts"][r]:R["ends"][r]] = str(p + 1)
                positions[R["key"][r]] = p
            self.log(f"[structor] start chain {ch}: renumbered by its place in the sequence ({C['entity']})")
        links, ss = self.model.links, self.model.ss
        if links or ss:
            residue_ids, atom_ids, targets = {}, {}, {}
            parts = [(self.model, R)]
            if self.trimmed is not None:
                parts.append((self.trimmed, residue_table(self.trimmed)))
            for model, table in parts:
                for key, a, b in zip(table["key"], table["starts"], table["ends"]):
                    p = positions.get(key)
                    ch, rid, _ = key
                    if p is None or rid == str(p + 1):
                        continue
                    old, new = f"{ch.strip()}:{rid}", f"{ch.strip()}:{p + 1}"
                    residue_ids[old] = new
                    # Match the atom as well as the residue ID, since a ligand can share the old ID.
                    names = {str(name).strip() for name in model.name[a:b]}
                    atom_ids.update({f"{old}:{name}": f"{new}:{name}" for name in names})
                    targets[ch, str(p + 1)] = (old, names)
            link_ends = {end for link in links or () for end in link[:2]}
            ss_ends = {end for pair in ss or () for end in pair}
            used = {(ch, rid) for _, table in parts for ch, rid, _ in table["key"]} | set(targets)
            for (ch, rid, poly), a, b in zip(R["key"], R["starts"], R["ends"]):
                target = targets.get((ch, rid))
                if poly or target is None:
                    continue
                previous, polymer_names = target
                ligand = f"{ch.strip()}:{rid}"
                names = {str(name).strip() for name in self.model.name[a:b]}
                shared = polymer_names & names
                linked = any(f"{end}:{name}" in link_ends for name in shared for end in (previous, ligand))
                disulfide = {"CB", "SG"} <= shared and bool({previous, ligand} & ss_ends)
                if not (linked or disulfide):
                    continue
                # A free cysteine at A:2 can otherwise take a bond from the polymer A:2A renumbered to A:2.
                ids = chain((rid + letter for letter in ascii_uppercase), map(str, count(-1, -1)))
                new_rid = next(x for x in ids if (ch, x) not in used)
                used.add((ch, new_rid))
                rs[a:b] = new_rid
                new = f"{ch.strip()}:{new_rid}"
                residue_ids[ligand] = new
                atom_ids.update({f"{ligand}:{name}": f"{new}:{name}" for name in names})
            if links:
                links = [[atom_ids.get(a, a), atom_ids.get(b, b), *rest] for a, b, *rest in links]
            if ss:
                ss = [(residue_ids.get(a, a), residue_ids.get(b, b)) for a, b in ss]
        self.model = replace(self.model, resseq=rs.astype(str), links=links, ss=ss)
        self.R = residue_table(self.model)

    def _place_repeats(self, traced):
        """Use C-alpha agreement with a traced copy where the sequence and numbering leave a repeat ambiguous."""
        if not self._repeats:
            return
        for ch, shifts in self._repeats.items():
            C = self.chains[ch]
            best, shift = (0, 0.0, True), 0
            for copy in traced.get(C["entity"], {}).values():
                for s in shifts:
                    d = [np.linalg.norm(self.R["CA"][r] - copy[p + s]) for r, p in C["pos"].items() if p + s in copy]
                    close = [x for x in d if x <= AGREE_A]
                    score = (len(close), -sum(close), s == 0)
                    if score > best:
                        best, shift = score, s
            if shift:
                C["pos"] = {r: p + shift for r, p in C["pos"].items()}
                if ch in self.renumbered:
                    for k in self._trim_pos:
                        if k[0] == ch:
                            self._trim_pos[k] += shift
                else:
                    C["offset"] -= shift
        pending = [ch for ch in self.renumbered if ch in self._repeats]
        self._renumber(pending)
        if pending:
            self._zone()
        self._repeats.clear()

    def _full_place(self, ch, rr, S, pos) -> tuple:
        """A chain renumbered by the sequence (its kept residues rr, their alignment pos) with trimmed residues: (the
        kept residues' positions from the alignment of the whole chain - kept and trimmed residues in the start model's
        order (self.full; without it number, insertion code) - or None where it does not place every kept residue,
        {trimmed residue's key: position}). A trimmed residue's position is the whole chain's alignment's, else counted
        from its kept neighbours before and after in the start model's order (where the positions between them match
        the residues between them, or from the one neighbour at a chain end); kept only strictly between those
        neighbours' positions (a repeat cannot shift it onto another residue's place)."""
        import re
        from . import superpose as sp
        from .modelgeom import ONE
        if self.trimmed is None or not len(self.trimmed):
            return None, {}
        R = self.R
        Rt = residue_table(self.trimmed)
        tr = [int(r) for r in np.flatnonzero((Rt["chain"] == ch) & Rt["polymer"])]
        if not tr:
            return None, {}
        if self.full is not None:
            rank = {}
            for i, k in enumerate(residue_table(self.full)["key"]):
                rank.setdefault(k, i)
            where = lambda T, r: rank.get(T["key"][r])                                      # noqa: E731
        else:
            def where(T, r):
                g = re.match(r"^(-?\d+)(.*)$", str(T["rid"][r]))
                return (int(g.group(1)), g.group(2)) if g else None
        items = [(where(R, r), 0, int(r)) for r in rr] + [(where(Rt, r), 1, r) for r in tr]
        if any(o is None for o, _, _ in items):
            return None, {}
        items.sort()
        s1 = "".join(ONE.get((R if k == 0 else Rt)["name"][r], "X") for _, k, r in items)
        at = {int(i): int(j) for i, j in sp.pair_residues(s1, S) or ()}
        kp = {r: at[i] for i, (_, k, r) in enumerate(items) if k == 0 and i in at}
        if len(kp) != len(rr) or any(b <= a for a, b in zip([kp[r] for _, k, r in items if k == 0],
                                                            [kp[r] for _, k, r in items if k == 0][1:])):
            kp = None
        use = kp if kp is not None else pos
        kept_at = [(i, use[r]) for i, (_, k, r) in enumerate(items) if k == 0]
        tp = {}
        for i, (_, k, r) in enumerate(items):
            if k != 1:
                continue
            lo = max((t for t in kept_at if t[0] < i), default=None)
            hi = min((t for t in kept_at if t[0] > i), default=None)
            if kp is not None and i in at:
                p = at[i]
            elif lo is not None and hi is not None and hi[1] - lo[1] == hi[0] - lo[0]:
                p = lo[1] + (i - lo[0])
            elif lo is not None and hi is None:
                p = lo[1] + (i - lo[0])
            elif hi is not None and lo is None:
                p = hi[1] - (hi[0] - i)
            else:
                continue
            if (lo is None or lo[1] < p) and (hi is None or p < hi[1]) and 0 <= p < len(S):
                tp[Rt["key"][r]] = int(p)
        return kp, tp

    def _drop(self, residues):
        """The start model without these residues (indices into self.R); chains' positions kept by chain / number."""
        from . import modelval as mv
        R = self.R
        gone = set(int(r) for r in residues)
        if not gone:
            return
        keep = np.ones(len(self.model), bool)
        for r in gone:
            keep[R["starts"][r]:R["ends"][r]] = False
        key = {}
        for ch, C in self.chains.items():
            for r, p in C["pos"].items():
                if r not in gone:
                    key[R["key"][r]] = (ch, p)
        self.model = mv.subset(self.model, keep)
        self.R = R2 = residue_table(self.model)
        for C in self.chains.values():
            C["pos"] = {}
        for r in range(len(R2["aa"])):
            k = key.get(R2["key"][r])
            if k is not None:
                self.chains[k[0]]["pos"][r] = k[1]
        self._zone()

    def _restore(self, taken) -> int:
        """Trimmed residues put back where the trace put nothing in their place: their key (chain, number, amino acid or
        not) free in the start model and among the traced residues taken, their atoms outside BUILT_ZONE_A of the taken
        ones (trimming then only lets the trace replace a residue, never leaves a hole the start model had filled). A
        renumbered chain's under the number of their place in the sequence (_full_place; one with no place is not put
        back). Returns the number."""
        from dataclasses import replace
        from scipy.spatial import cKDTree
        from . import modelval as mv
        from . import structor_trace as tr
        from .modelzone import cat_models
        if self.trimmed is None or not len(self.trimmed):
            return 0
        trimmed = self.trimmed
        skip = np.zeros(len(trimmed), bool)
        if self.renumbered:
            Rt0 = residue_table(trimmed)
            rs = np.asarray(trimmed.resseq).astype(object).copy()
            for r in range(len(Rt0["aa"])):
                if not Rt0["polymer"][r] or str(Rt0["chain"][r]) not in self.renumbered:
                    continue
                a, b = Rt0["starts"][r], Rt0["ends"][r]
                p = self._trim_pos.get(Rt0["key"][r])
                if p is None:
                    skip[a:b] = True
                else:
                    rs[a:b] = str(p + 1)
            trimmed = replace(trimmed, resseq=np.asarray([str(x) for x in rs], dtype=object).astype(str))
        Rt = residue_table(trimmed)
        have = set(self.R["key"])
        if taken is not None and len(taken):
            have |= set(residue_table(taken)["key"])
        tt = cKDTree(np.asarray(taken.xyz, np.float64)) if taken is not None and len(taken) else None
        if tt is not None:                                     # (a taken residue next in sequence: bonded to it, only
            Rk = residue_table(taken)                          # its C-alpha must stay outside the zone)
            k_res = np.repeat(np.arange(len(Rk["aa"])), Rk["ends"] - Rk["starts"])
            k_at = {(str(c), u): i for i, (c, u, p) in enumerate(zip(Rk["chain"], Rk["num"], Rk["polymer"]))
                    if p and u is not None}
            kx = np.asarray(taken.xyz, np.float64)
            k_nm = np.char.strip(np.asarray(taken.name).astype(str))
            k_rn = np.char.strip(np.asarray(taken.resname).astype(str))
        X = np.asarray(trimmed.xyz, np.float64)
        t_nm = np.char.strip(np.asarray(trimmed.name).astype(str))
        t_rn = np.char.strip(np.asarray(trimmed.resname).astype(str))
        keep = np.zeros(len(trimmed), bool)
        n = 0
        for r in range(len(Rt["aa"])):
            a, b = Rt["starts"][r], Rt["ends"][r]
            if skip[a] or Rt["key"][r] in have:
                continue
            if tt is not None:
                nb = set()
                if Rt["polymer"][r] and Rt["num"][r] is not None:
                    nb = {k_at[q] for q in ((str(Rt["chain"][r]), Rt["num"][r] - 1), (str(Rt["chain"][r]), Rt["num"][r] + 1))
                          if q in k_at}
                    # (bonded only at a peptide's C-alpha distance, merge's rule: else the clash rule applies)
                    ca0 = Rt["CA"][r]
                    nb = {i for i in nb if np.isfinite(ca0).all() and np.isfinite(Rk["CA"][i]).all()
                          and tr.LINK_MIN <= np.linalg.norm(Rk["CA"][i] - ca0) <= tr.LINK_MAX}
                hits = {k_res[j] for js in tt.query_ball_point(X[a:b], self.zone) for j in js}
                if hits - nb:
                    continue
                bad = False
                for i in hits & nb:                            # (every atom pair within the zone clashes but the
                    after = Rk["num"][i] == Rt["num"][r] + 1   # peptide junction's: _junction_pair)
                    s0, s1 = Rk["starts"][i], Rk["ends"][i]
                    d = np.linalg.norm(X[a:b][:, None] - kx[s0:s1][None], axis=2)
                    for p, q in zip(*np.nonzero(d <= self.zone)):
                        prev_nm, next_nm = (t_nm[a + p], k_nm[s0 + q]) if after else (k_nm[s0 + q], t_nm[a + p])
                        if not _junction_pair(prev_nm, next_nm, k_rn[s0 + q] if after else t_rn[a + p]):
                            bad = True
                            break
                    if bad:
                        break
                if bad:
                    continue
            keep[a:b] = True
            n += 1
        if not n:
            return 0
        R = self.R
        key = {}
        for ch, C in self.chains.items():
            for r, p in C["pos"].items():
                key[R["key"][r]] = (ch, p)
        for r in range(len(Rt["aa"])):
            ch = str(Rt["chain"][r])
            if keep[Rt["starts"][r]] and ch in self.chains and Rt["num"][r] is not None and Rt["polymer"][r]:
                key[Rt["key"][r]] = (ch, Rt["num"][r] - 1 - int(self.chains[ch]["offset"]))
        order = list(dict.fromkeys(np.asarray(self.model.chain).astype(str).tolist()))
        self.model = _sorted(cat_models([self.model, mv.subset(trimmed, keep)]), order)
        self.R = R2 = residue_table(self.model)
        for C in self.chains.values():
            C["pos"] = {}
        for r in range(len(R2["aa"])):
            k = key.get(R2["key"][r])
            if k is not None:
                self.chains[k[0]]["pos"][r] = k[1]
        self._zone()
        self.trimmed = None
        return n

    def offset_of(self, chain: str) -> int:
        C = self.chains.get(str(chain))
        return int(C["offset"]) if C else 0

    # ----------------------------------------------------------------------------------------- combining
    def combine(self, new, rows: list, vol=None, apix: float = 1.0) -> tuple:
        """The traced model (structor.trace_map's built, numbered by sequence position; rows its residues) on top of
        the start model (module docstring, step 3): (the traced residues taken, renamed into the start chains, their
        rows, info). With SWAP and a map, start residues replaced by traced ones leave self.model first."""
        from . import modelval as mv
        from . import structor_trace as tr
        info = dict(traced=0, taken=0, into_start_chains=0, new_chains=0, held=0, reach=0, zone=0, swapped=0, restored=0)
        if new is None or not len(new):
            self._place_repeats({})
            info["restored"] = self._restore(None)
            return new, [], info
        Rn = residue_table(new)
        n = len(Rn["aa"])
        row_of = {(str(row["chain"]), int(row["number"])): row for row in rows if row.get("number") is not None}
        ent = [str((row_of.get((str(Rn["chain"][i]), Rn["num"][i])) or {}).get("entity") or "") for i in range(n)]
        bch = [str(c) for c in Rn["chain"]]
        poly = Rn["polymer"]
        info["traced"] = int(poly.sum())
        if self._repeats:
            traced = {}
            for i in np.flatnonzero(poly):
                if ent[i] and Rn["num"][i] is not None:
                    traced.setdefault(ent[i], {}).setdefault(bch[i], {})[Rn["num"][i] - 1] = Rn["CA"][i]
            self._place_repeats(traced)

        def spos():
            return {ch: {p: r for r, p in C["pos"].items()} for ch, C in self.chains.items()}
        S = spos()
        runs, cur = [], []                                     # linked runs of the traced chains (a traced copy
        for i in range(n):                                     # can join pieces of different subunits)
            if not poly[i] or Rn["num"][i] is None:
                if cur:
                    runs.append(cur)
                cur = []
                continue
            if cur and not (bch[i] == bch[cur[-1]] and ent[i] == ent[cur[-1]] and Rn["num"][i] == Rn["num"][cur[-1]] + 1
                            and np.linalg.norm(Rn["CA"][i] - Rn["CA"][cur[-1]]) <= tr.LINK_MAX):
                runs.append(cur)
                cur = []
            cur.append(i)
        if cur:
            runs.append(cur)
        home = {}                                              # traced residue -> the start chain its run repeats
        for run in runs:
            if not ent[run[0]]:
                continue
            best = None
            for ch, C in self.chains.items():
                if C["entity"] != ent[run[0]]:
                    continue
                agree = 0
                for i in run:
                    r = S[ch].get(Rn["num"][i] - 1)
                    if r is not None and np.linalg.norm(Rn["CA"][i] - self.R["CA"][r]) <= AGREE_A:
                        agree += 1
                if agree >= min(AGREE_MIN, len(run)) and (best is None or agree > best[0]):
                    best = (agree, ch)
            if best is not None:
                for i in run:
                    home[i] = best[1]
        info["runs"] = sum(1 for run in runs if ent[run[0]])
        info["runs_matched"] = sum(1 for run in runs if run[0] in home)
        if self.swap and vol is not None and home:                  # start residues off their traced counterpart
            import copy
            sb = _smoothed(Rn, backbone_scores(new, vol, apix, Rn))
            ss_ = _smoothed(self.R, backbone_scores(self.model, vol, apix, self.R))
            cand = {}
            for i, ch in home.items():
                r = S[ch].get(Rn["num"][i] - 1)
                if r is not None and np.linalg.norm(Rn["CA"][i] - self.R["CA"][r]) > AGREE_A and sb[i] > ss_[r]:
                    cand[r] = i
            if cand:                                           # ... where the traced one lies outside the rest of it
                out = set(cand)                                # and within reach of what stays of its chain (checked
                while out:                                     # before the start residue leaves, with only the ones
                    keep = np.ones(len(self.model), bool)      # that leave: never a hole)
                    for r in out:
                        keep[self.R["starts"][r]:self.R["ends"][r]] = False
                    t = copy.copy(self)
                    t.model = mv.subset(self.model, keep)
                    t.R = residue_table(t.model)
                    t._zone()
                    ok = t.free(np.array([Rn["CA"][cand[r]] for r in sorted(out)]))
                    left = {ch: sorted(p for p, r in S[ch].items() if r not in out) for ch in S}
                    nxt = {r for r, f in zip(sorted(out), ok) if f and _within_reach(
                        left[home[cand[r]]], self.R["CA"], S[home[cand[r]]], Rn["num"][cand[r]] - 1, Rn["CA"][cand[r]])}
                    if nxt == out:
                        break
                    out = nxt
                if out:
                    info["swapped"] = len(out)
                    self._drop(out)
                    S = spos()
        PS = {ch: sorted(S[ch]) for ch in S}

        def reach(ch, p, x):
            return _within_reach(PS[ch], self.R["CA"], S[ch], p, x)

        def near(ch, p, x):                                    # distance to the chain's nearest residues in sequence
            ps = PS[ch]
            k = int(np.searchsorted(ps, p))
            d = [float(np.linalg.norm(self.R["CA"][S[ch][ps[j]]] - x)) for j in (k - 1, k) if 0 <= j < len(ps)]
            return min(d) if d else float("inf")
        free = np.zeros(n, bool)
        free[poly] = self.free(Rn["CA"][poly])
        used = set(self.R["chain"].tolist()) | set(self.chains)
        if self.trimmed is not None and len(self.trimmed):    # a chain trimmed away keeps its name (its residues may
            used |= set(np.asarray(self.trimmed.chain).astype(str).tolist())      # be put back: _restore)
        pref = {}                                              # a run that repeats no start chain: the copies of its
        for run in runs:                                       # entity that lack its positions within reach, nearest
            if not ent[run[0]] or run[0] in home:              # first (each copy tried in turn: two runs beside two
                continue                                       # copies each go to their own)
            sc_ = []
            for ch, C in self.chains.items():
                if C["entity"] != ent[run[0]]:
                    continue
                fit = [i for i in run if Rn["num"][i] - 1 not in S[ch] and reach(ch, Rn["num"][i] - 1, Rn["CA"][i])]
                if fit:
                    sc_.append((-len(fit), float(np.mean([near(ch, Rn["num"][i] - 1, Rn["CA"][i]) for i in fit])), ch))
            for i in run:
                pref[i] = [ch for _, _, ch in sorted(sc_)]
        rename, target, taken_keys = {}, {}, set()
        k_lab = [0]

        def own(bc):                                           # a traced chain kept as its own chain
            if bc not in rename:
                c = bc
                while c in used:
                    c = tr.chain_label(k_lab[0])
                    k_lab[0] += 1
                used.add(c)
                rename[bc] = c
            return rename[bc]
        for i in range(n):
            if not poly[i] or Rn["num"][i] is None:
                continue
            bc = bch[i]
            got = None
            if ent[i] and home.get(i) is not None and Rn["num"][i] - 1 in S[home[i]]:
                info["held"] += 1                              # its start chain has the residue
                continue
            if not free[i]:
                info["zone"] += 1
                continue
            if ent[i]:
                p = Rn["num"][i] - 1
                hc = home.get(i)
                if hc is not None:
                    if not reach(hc, p, Rn["CA"][i]):
                        info["reach"] += 1
                        continue
                    got = (hc, p + 1 + int(self.chains[hc]["offset"]))
                else:                                          # repeats no start chain: the nearest copy of its entity
                    for ch in pref.get(i, ()):                 # lacking the position, within reach and not taken yet
                        g = (ch, p + 1 + int(self.chains[ch]["offset"]))
                        if p not in S[ch] and g not in taken_keys and reach(ch, p, Rn["CA"][i]):
                            got = g
                            break
            if got is None:
                got = (own(bc), Rn["num"][i])
            if got in taken_keys:
                info["held"] += 1
                continue
            taken_keys.add(got)
            target[i] = got
        keep = np.zeros(len(new), bool)
        chain_new = np.asarray(new.chain).astype(object).copy()
        rs_new = np.asarray(new.resseq).astype(object).copy()
        out_rows = []
        for i, (ch, num) in target.items():
            a, b = Rn["starts"][i], Rn["ends"][i]
            keep[a:b] = True
            chain_new[a:b] = ch
            rs_new[a:b] = str(num)
            row = dict(row_of.get((bch[i], Rn["num"][i])) or dict(residue=str(Rn["name"][i]), named_by="poly-Ala",
                                                                   entity="", detector_score=None,
                                                                   type_probability=None))
            row.update(chain=str(ch), number=int(num))
            out_rows.append(row)
        from dataclasses import replace
        m = replace(new, chain=np.asarray(chain_new).astype(str), resseq=np.asarray(rs_new).astype(str))
        m = mv.subset(m, keep)
        info["restored"] = self._restore(m)
        info["taken"] = len(target)
        info["into_start_chains"] = sum(1 for ch, _ in target.values() if ch in self.chains)
        info["new_chains"] = len({ch for ch, _ in target.values() if ch not in self.chains})
        self.log(f"[structor] start model: {info['taken']:,} of {info['traced']:,} traced residues taken "
                 f"({info['into_start_chains']:,} into its chains); left out: {info['held']:,} where it has the residue, "
                 f"{info['zone']:,} in its density, {info['reach']:,} out of reach of its chain"
                 + (f"; {info['swapped']} start residues replaced where the map favours the traced ones"
                    if info["swapped"] else "")
                 + (f"; {info['restored']} trimmed residues put back where the trace has none" if info["restored"]
                    else ""))
        return m, out_rows, info

    # ----------------------------------------------------------------------------------------- rows
    def rows(self) -> list:
        R = self.R
        out = []
        for r in np.flatnonzero(R["polymer"]):
            C = self.chains.get(str(R["chain"][r]))
            out.append(dict(chain=str(R["chain"][r]), number=R["num"][r], residue=str(R["name"][r]), named_by="start model",
                            entity=C["entity"] if C and r in C["pos"] else "", detector_score=None, type_probability=None))
        return out


def _within_reach(ps, CA, pos_to_r, p, x) -> bool:
    """A residue at sequence position p and C-alpha x lies within reach of a start chain (its positions ps, sorted;
    pos_to_r position -> residue index into CA): within REACH_A per residue (+ 1 A) of the chain's residues on either
    side in sequence; True for a chain with no residues."""
    if not len(ps):
        return True
    k = int(np.searchsorted(ps, p))
    for j in (k - 1, k):
        if 0 <= j < len(ps) and np.linalg.norm(CA[pos_to_r[ps[j]]] - x) > REACH_A * abs(int(ps[j]) - p) + 1.0:
            return False
    return True


# ------------------------------------------------------------------------------------------------- merging
def _sorted(m, chain_order):
    """Atoms by chain (chain_order first, then new chains by length / name), amino acids before other residues (a water
    numbered as a protein residue never sits between two peptide-linked ones), residue number, then file order."""
    from . import modelval as mv
    ch = np.asarray(m.chain).astype(str)
    rank = {c: k for k, c in enumerate(chain_order)}
    extra = sorted({c for c in ch if c not in rank}, key=lambda c: (len(c), c))
    for c in extra:
        rank[c] = len(rank)
    rs = np.char.strip(np.asarray(m.resseq).astype(str))
    num = np.array([int("".join(c for c in x if c.isdigit() or c == "-") or 0) for x in rs], int)
    other = ~np.array([k[2] for k in residue_keys(m)], bool)
    order = np.lexsort((np.arange(len(ch)), num, other, np.array([rank[c] for c in ch])))
    return mv.subset(m, order)


def merge(start_model, new_model, log=_quiet) -> tuple:
    """(the start model's kept residues and the new ones as one model, junctions set): a new residue whose key the
    start model has (residue_keys: chain, number as written, amino acid or not - a water of that number is no clash)
    is left out; the peptide between a start residue and a new neighbour (consecutive
    numbers, C-alphas 2.8 - 4.5 A apart, not linked) gets ideal trans geometry (C, O of the first, N of the second;
    structor_trace.peptide). Returns (model, info)."""
    from . import modelval as mv
    from . import structor_trace as tr
    from .modelzone import cat_models
    have = set(residue_keys(start_model))
    if new_model is not None and len(new_model):
        nk = residue_keys(new_model)
        clash = np.array([k in have for k in nk], bool)
        if clash.any():
            log(f"[structor] {len(set(k for k, c in zip(nk, clash) if c))} new residues where the start model has one: "
                "left out")
            new_model = mv.subset(new_model, ~clash)
    parts = [start_model] + ([new_model] if new_model is not None and len(new_model) else [])
    order = list(dict.fromkeys(np.asarray(start_model.chain).astype(str).tolist()))
    m = _sorted(cat_models(parts), order)
    src = start_mask(m, start_model)                           # atom from the start model
    R = residue_table(m)
    xyz = np.asarray(m.xyz, np.float64).copy()
    nm = np.char.strip(np.asarray(m.name).astype(str))
    fixed = 0
    for r in range(len(R["aa"]) - 1):
        if not (R["polymer"][r] and R["polymer"][r + 1]) or R["chain"][r] != R["chain"][r + 1] or R["link"][r]:
            continue
        if R["num"][r] is None or R["num"][r + 1] != R["num"][r] + 1:
            continue
        a, b = R["CA"][r], R["CA"][r + 1]
        d = float(np.linalg.norm(b - a))
        if not tr.LINK_MIN <= d <= tr.LINK_MAX:
            continue
        if src[R["starts"][r]] == src[R["starts"][r + 1]]:
            continue
        cc, nn, o = tr.peptide(a, b, R["C"][r], R["N"][r + 1])
        s0, s1 = R["starts"][r], R["ends"][r]
        for k in range(s0, s1):
            if nm[k] == "C":
                xyz[k] = cc
            elif nm[k] == "O":
                xyz[k] = o
        for k in range(R["starts"][r + 1], R["ends"][r + 1]):
            if nm[k] == "N":
                xyz[k] = nn
        R["link"][r] = np.linalg.norm(cc - nn) < LINK_CN_A
        fixed += 1
    m.xyz = xyz
    # Consecutive numbers can also label the ends of two disconnected fragments.
    linked = np.repeat(R["link"], R["ends"] - R["starts"])
    keep = ~((nm == "OXT") & src & linked)
    if not keep.all():
        m = mv.subset(m, keep)
        src = src[keep]
    return m, dict(junctions=fixed, start_atoms=int(src.sum()), new_atoms=int((~src).sum()))


def start_mask(m, start_model) -> np.ndarray:
    """Per atom of m: from the start model (chain, number, residue name, HETATM flag and atom name in it: a water O
    numbered as a protein residue is not that residue's O)."""
    def keys(x):
        n = len(x)
        het = np.asarray(x.het, bool) if getattr(x, "het", None) is not None and len(x.het) == n else np.zeros(n, bool)
        f = lambda v: np.char.strip(np.asarray(v).astype(str))                                # noqa: E731
        return zip(f(x.chain), f(x.resseq), f(x.resname), het.tolist(), f(x.name))
    sk = set(keys(start_model))
    return np.array([k in sk for k in keys(m)], bool)


# ------------------------------------------------------------------------------------------------- missing parts
def missing(eng, chain: str, seq: str, offset: int = 0) -> list:
    """The parts of chain the sequence has and the model lacks, by the residue numbers (number n = sequence position
    n - offset, 1-based; modelgrow.missing_parts' alignment can put a gap's residues elsewhere when the pieces' ends
    resemble each other): gaps between two unlinked residues of the chain whose numbers leave m >= 1, and missing ends.
    Parts as modelgrow.missing_parts' ({key, kind, chain, residue, b, m, types, first, last, numbering})."""
    from . import modelbuild as mb
    from . import modelgrow as mg
    from .modelstretch import _chain_residues
    cr = [int(r) for r in _chain_residues(eng, chain)]
    L = len(seq)
    if len(cr) < 1:
        return []
    num = [mg._num(eng, r) for r in cr]
    out = []
    p0 = num[0] - offset
    if 1 < p0 <= L and not mb._bonded(eng, cr[0], -1):
        out.append(dict(key=f"{chain}:n_end", kind="n_end", chain=chain, residue=cr[0], b=None, m=p0 - 1,
                        types=seq[:p0 - 1], first=1, last=p0 - 1, numbering=True))
    for k in range(len(cr) - 1):
        a, b = cr[k], cr[k + 1]
        m = num[k + 1] - num[k] - 1
        if m < 1 or mb._bonded(eng, a, +1):
            continue
        pa = num[k] - offset
        if pa < 1 or pa + m > L:
            continue
        out.append(dict(key=f"{chain}:gap:{num[k] + 1}-{num[k + 1] - 1}", kind="gap", chain=chain, residue=a, b=b, m=m,
                        types=seq[pa:pa + m], first=pa + 1, last=pa + m, numbering=True))
    p1 = num[-1] - offset
    if 1 <= p1 < L and not mb._bonded(eng, cr[-1], +1):
        out.append(dict(key=f"{chain}:c_end", kind="c_end", chain=chain, residue=cr[-1], b=None, m=L - p1,
                        types=seq[p1:], first=p1 + 1, last=L, numbering=True))
    return out


def _zmap(vol) -> np.ndarray:
    v = np.asarray(vol, np.float32)
    return (v - float(v.mean())) / max(float(v.std()), 1e-12)


def _at(z, apix: float, P) -> np.ndarray:
    """The z-scored map at points (n, 3) A (Structor's frame; trilinear, 0 outside)."""
    from scipy.ndimage import map_coordinates
    P = np.asarray(P, np.float64).reshape(-1, 3)
    if not len(P):
        return np.zeros(0)
    return map_coordinates(z, (P[:, ::-1] / float(apix)).T, order=1, mode="constant", cval=0.0)


POINTS_CHUNK = 1 << 20      # voxels per pass of _Free.points (its memory bounded whatever the box) ...
POINTS_MAX = 1 << 21        # ... and at most this many voxels returned (the first in z, y, x order; a gap of PATH_MAX
                            # residues at 0.5 A per voxel has under 50,000)


class _Free:
    """Map voxels a new residue may take: at a level of the z-scored map or above and outside the zone (modelgrow's
    BUILT_ZONE_A) round every atom of the model but the residues excepted, and round every atom added (add: the
    residues close_gaps has built)."""

    def __init__(self, m, z, apix: float):
        from scipy.spatial import cKDTree
        self.z, self.apix = z, float(apix)
        self.R = residue_table(m)
        nres = len(self.R["aa"])
        self.atom_res = np.repeat(np.arange(nres), self.R["ends"] - self.R["starts"]) if nres else np.zeros(0, int)
        self.X = np.asarray(m.xyz, np.float64)
        self.tree = cKDTree(self.X) if len(self.X) else None
        self._added, self._added_res, self._added_names, self._t_added = [], [], [], None

    def add(self, X, names, res: int = -1):
        """Atoms (n, 3) A that now take their zone too: new residues (res -1: no gap excepts them) or atoms of residue
        res placed again (its anchor atoms moved, its O rebuilt: excepted where res is excepted, as its own atoms)."""
        from scipy.spatial import cKDTree
        X = np.asarray(X, np.float64).reshape(-1, 3)
        self._added.append(X)
        self._added_res.append(np.full(len(X), int(res)))
        self._added_names.extend(names)
        self._t_added = cKDTree(np.concatenate(self._added))

    def points(self, centre, radius: float, level: float, skip=(), ellipse=None) -> np.ndarray:
        """Voxel centres (A) within radius of centre (or in ellipse (A, B, L): |x - A| + |x - B| <= L; the box searched
        is the ellipsoid's) at >= level, outside BUILT_ZONE_A of the atoms of residues not in skip and of those added.
        Taken in passes of POINTS_CHUNK voxels."""
        sh = np.asarray(self.z.shape)
        c = np.asarray(centre, np.float64)
        half = np.full(3, float(radius))
        if ellipse is not None:                                # (the ellipsoid of revolution's bounding box)
            A, B, L = (np.asarray(ellipse[0], np.float64), np.asarray(ellipse[1], np.float64), float(ellipse[2]))
            c, d = 0.5 * (A + B), float(np.linalg.norm(B - A))
            if d > L:
                return np.zeros((0, 3))
            u = (B - A) / d if d > 0 else np.zeros(3)
            a2, b2 = (0.5 * L) ** 2, max((0.5 * L) ** 2 - (0.5 * d) ** 2, 0.0)
            half = np.sqrt(a2 * u ** 2 + b2 * (1.0 - u ** 2))
        lo = np.maximum(np.floor((c - half) / self.apix).astype(int)[::-1], 0)
        hi = np.minimum(np.ceil((c + half) / self.apix).astype(int)[::-1] + 1, sh)
        if np.any(hi <= lo):
            return np.zeros((0, 3))
        dims = tuple(int(x) for x in (hi - lo))
        total = int(np.prod(dims))
        out, n_out = [], 0
        for i0 in range(0, total, POINTS_CHUNK):
            if n_out >= POINTS_MAX:
                break
            zz, yy, xx = np.unravel_index(np.arange(i0, min(i0 + POINTS_CHUNK, total)), dims)
            zz, yy, xx = zz + lo[0], yy + lo[1], xx + lo[2]
            ok = self.z[zz, yy, xx] >= level
            G = np.stack([xx[ok], yy[ok], zz[ok]], -1) * self.apix
            if ellipse is None:
                G = G[np.linalg.norm(G - c, axis=1) <= radius]
            else:
                G = G[np.linalg.norm(G - A, axis=1) + np.linalg.norm(G - B, axis=1) <= L]
            G = self._outside(G, skip)
            out.append(G)
            n_out += len(G)
        return np.concatenate(out)[:POINTS_MAX] if out else np.zeros((0, 3))

    def _outside(self, G, skip) -> np.ndarray:
        from . import modelgrow as mg
        sk = np.asarray(list(skip), int)
        trees = [(self.tree, self.atom_res)]
        if self._t_added is not None:
            trees.append((self._t_added, np.concatenate(self._added_res)))
        for tree, owner in trees:                              # (free: every atom within the zone is a skipped one)
            if tree is None or not len(G):
                continue
            mine = np.isin(owner, sk) if len(sk) else np.zeros(len(owner), bool)
            k = int(min(mine.sum() + 1, len(owner)))
            d, i = tree.query(G, k=k, distance_upper_bound=mg.BUILT_ZONE_A)
            d, i = d.reshape(len(G), k), i.reshape(len(G), k)
            hit = np.isfinite(d)
            other = np.zeros_like(hit)
            other[hit] = ~mine[i[hit]]
            G = G[~other.any(1)]
        return G


def _bb_z(free, r: int) -> float:
    R = free.R
    P = np.stack([R[a][r] for a in ("N", "CA", "C", "O")])
    P = P[np.isfinite(P).all(1)]
    return float(_at(free.z, free.apix, P).mean()) if len(P) else float("nan")


def parts_to_build(m, z, apix: float, chain_seqs: dict) -> list:
    """The missing parts worth building in a model (Structor's frame): per chain with a sequence (chain_seqs {chain:
    (sequence, offset)}), a gap between two residues of the chain whose numbers leave m >= 1 and whose C-alphas lie
    within m + 1 links (LINK_A[1] each), both reading density (backbone map >= FIT_MIN_Z), with unbuilt density (_Free
    at PATH_LEVEL x the anchors' backbone map) between them - a gap longer than PATH_MAX residues is not searched
    (only close_gaps builds; the editor's parts with EDITOR_PARTS); a missing chain end reading density with unbuilt
    density within END_REACH_A of its last C-alpha. [{key, kind, chain, a, b
    (residue indices of the anchors / the end; b None at an end), m, types, first, last, why (None: to build, else why
    not)}]."""
    free = _Free(m, z, apix)
    R = free.R
    out = []
    for ch, (seq, off) in chain_seqs.items():
        rr = [r for r in np.flatnonzero((R["chain"] == ch) & R["polymer"]) if R["num"][r] is not None]
        if not rr:
            continue
        L = len(seq)
        num = [R["num"][r] for r in rr]

        def end_part(kind, r, mm, types, first, last):
            z0 = _bb_z(free, r)
            if not z0 >= FIT_MIN_Z:
                why = "the end reads no density"
            else:
                pts = free.points(R["CA"][r], END_REACH_A, PATH_LEVEL * z0, skip=(r,))
                why = None if len(pts) * free.apix ** 3 >= END_MIN_A3 else "no unbuilt density next to the end"
            return dict(key=f"{ch}:{kind}", kind=kind, chain=ch, a=int(r), b=None, m=int(mm), types=types, first=first,
                        last=last, why=why)
        p0 = num[0] - off
        if 1 < p0 <= L and not (rr[0] > 0 and R["link"][rr[0] - 1]):
            out.append(end_part("n_end", rr[0], p0 - 1, seq[:p0 - 1], 1, p0 - 1))
        for k in range(len(rr) - 1):
            a, b = rr[k], rr[k + 1]
            mm = num[k + 1] - num[k] - 1
            pa = num[k] - off
            if mm < 1 or R["link"][a] or pa < 1 or pa + mm > L:
                continue
            d = float(np.linalg.norm(R["CA"][b] - R["CA"][a]))
            why = None
            za, zb = _bb_z(free, a), _bb_z(free, b)
            if mm > PATH_MAX and not EDITOR_PARTS:             # (before any search: a long gap's box can be the map's)
                why = f"longer than {PATH_MAX} residues: not built on a start model"
            elif not d <= LINK_A[1] * (mm + 1):
                why = "the anchors are further apart than the gap's residues reach"
            elif not (za >= FIT_MIN_Z and zb >= FIT_MIN_Z):
                why = "an anchor reads no density"
            else:
                lvl = PATH_LEVEL * 0.5 * (za + zb)
                Lh = LINK_A[1] * (mm + 1)
                pts = free.points(0.5 * (R["CA"][a] + R["CA"][b]), 0.5 * Lh, lvl, skip=(a, b),
                                  ellipse=(R["CA"][a], R["CA"][b], Lh))
                if not len(pts):
                    why = "no unbuilt density between the anchors"
            out.append(dict(key=f"{ch}:gap:{num[k] + 1}-{num[k + 1] - 1}", kind="gap", chain=ch, a=int(a), b=int(b),
                            m=int(mm), types=seq[pa:pa + mm], first=pa + 1, last=pa + mm, why=why))
        p1 = num[-1] - off
        if 1 <= p1 < L and not R["link"][rr[-1]]:
            out.append(end_part("c_end", rr[-1], L - p1, seq[p1:], p1 + 1, L))
    return out


def density_path(free, R, a: int, b: int, mm: int, region=None):
    """C-alphas for a gap of mm residues between the residues a and b (indices into R): the path through the free
    voxels (_Free at PATH_LEVEL x the anchors' backbone map) of mm points, consecutive C-alphas (anchors included)
    LINK_A apart, C-alpha (i - 1) - (i + 1) within ANGLE_D (the virtual angle ~75 - 155 deg), others >= CLEAR_A apart,
    of the highest map summed at the C-alphas and the links' midpoints (a beam of PATH_BEAM paths). The C-alphas must
    lie in the active region when given. Returns (mm, 3) or None."""
    from scipy.spatial import cKDTree
    A, B = R["CA"][a], R["CA"][b]
    za, zb = _bb_z(free, a), _bb_z(free, b)
    if not (za >= FIT_MIN_Z and zb >= FIT_MIN_Z):             # (an anchor in no density: a flat corridor is no path)
        return None
    lvl = PATH_LEVEL * 0.5 * (za + zb)
    Lh = LINK_A[1] * (mm + 1)
    P = free.points(0.5 * (A + B), 0.5 * Lh, lvl, skip=(a, b), ellipse=(A, B, Lh))
    if region is not None:
        P = P[region.inside(P)]
    if not len(P):
        return None
    rho = _at(free.z, free.apix, P)
    tree = cKDTree(P)
    dB = np.linalg.norm(P - B, axis=1)
    prevA = R["CA"][a - 1] if a > 0 and R["link"][a - 1] else None
    nextB = R["CA"][b + 1] if b + 1 < len(R["aa"]) and R["link"][b] else None
    lo, hi = LINK_A

    def links(x):
        nb = np.asarray(tree.query_ball_point(x, hi), int)
        if not len(nb):
            return nb
        d = np.linalg.norm(P[nb] - x, axis=1)
        return nb[d >= lo]
    beams = [(0.0, [])]
    for k in range(1, mm + 1):
        nxt = []
        for sc, path in beams:
            last = P[path[-1]] if path else A
            prev = (P[path[-2]] if len(path) > 1 else A) if path else prevA
            cand = links(last)
            if not len(cand):
                continue
            ok = dB[cand] <= hi * (mm - k + 1)
            if k == mm:
                ok &= dB[cand] >= lo
            if prev is not None:
                d2 = np.linalg.norm(P[cand] - prev, axis=1)
                ok &= (d2 >= ANGLE_D[0]) & (d2 <= ANGLE_D[1])
            back = [A] + [P[i] for i in path[:-1]] if path else []
            if len(back) > 1:
                for q in back[:-1]:
                    ok &= np.linalg.norm(P[cand] - q, axis=1) >= CLEAR_A
            if k == mm:                                        # the last: its link to B, the angles at it and at B
                d2 = float(np.linalg.norm(last - B))
                if not ANGLE_D[0] <= d2 <= ANGLE_D[1]:
                    continue
                if nextB is not None:
                    d3 = np.linalg.norm(P[cand] - nextB, axis=1)
                    ok &= (d3 >= ANGLE_D[0]) & (d3 <= ANGLE_D[1])
                for q in [A] + [P[i] for i in path[:-1]]:
                    ok &= np.linalg.norm(q - B) >= CLEAR_A
            cand = cand[ok]
            if not len(cand):
                continue
            mid = _at(free.z, free.apix, 0.5 * (P[cand] + last))
            gain = rho[cand] + mid
            if k == mm:
                gain = gain + _at(free.z, free.apix, 0.5 * (P[cand] + B))
            for c, g in zip(cand, gain):
                nxt.append((sc + float(g), path + [int(c)]))
        if not nxt:
            return None
        nxt.sort(key=lambda t: -t[0])
        seen, beams = set(), []
        for t in nxt:                                          # (one path per last two points)
            key = tuple(t[1][-2:])
            if key in seen:
                continue
            seen.add(key)
            beams.append(t)
            if len(beams) >= PATH_BEAM:
                break
    return P[beams[0][1]] if beams else None


def _gap_backbone(Ca, C_a, N_b, P) -> tuple:
    """Backbone atoms (N, CA, C, O, CB) of the gap's C-alphas P between anchor C-alphas Ca = (A, B): ideal peptides
    (structor_trace.peptide) turned to guessed N / C (along the trace); the anchors' new C, O (a) and N (b)."""
    from . import structor_trace as tr
    A, B = Ca
    chainP = [A] + list(P) + [B]
    u = lambda v: v / max(np.linalg.norm(v), 1e-9)              # noqa: E731
    n = len(P)
    Nq = [P[k] + 1.46 * u(chainP[k] - P[k]) for k in range(n)]
    Cq = [P[k] + 1.52 * u(chainP[k + 2] - P[k]) for k in range(n)]
    cA, n0, oA = tr.peptide(A, P[0], C_a, Nq[0])
    N = [n0] + [None] * (n - 1)
    C, O = [None] * n, [None] * n
    for k in range(n - 1):
        C[k], N[k + 1], O[k] = tr.peptide(P[k], P[k + 1], Cq[k], Nq[k + 1])
    C[-1], nB, O[-1] = tr.peptide(P[-1], B, Cq[-1], N_b)
    res = [np.stack([N[k], P[k], C[k], O[k], tr._cb(N[k], P[k], C[k])]) for k in range(n)]
    return res, (cA, oA, nB)


def _gap_clashes(free, xyz, names, owners, peptides, inactive, original_names, proline):
    """Check the proposed atoms against each other and the current model, including earlier fills."""
    from scipy.spatial import cKDTree
    from .modelgrow import CLASH_A

    # A gap C-alpha can clear the ligand while its carbonyl O overlaps it. Exempt the bonded pairs and
    # angle neighbours of the backbone, including the new peptides and the N-CD bond of proline.
    within = {("C", "CA"), ("C", "N"), ("C", "O"), ("C", "CB"), ("CA", "N"), ("CA", "O"),
              ("CA", "CB"), ("CB", "N")}
    across = {("C", "N"), ("CA", "N"), ("O", "N"), ("C", "CA")}
    radius = np.nextafter(CLASH_A, 0)
    groups = [(free.tree, free.atom_res, original_names, inactive),
              (cKDTree(xyz), owners, names, None)]
    if free._t_added is not None:
        groups.append((free._t_added, np.concatenate(free._added_res), free._added_names, None))
    for tree, other_owners, other_names, skip in groups:
        for i, hits in enumerate(tree.query_ball_point(xyz, radius)):
            r, name = owners[i], names[i]
            for j in hits:
                if skip is not None and skip[j]:
                    continue
                s, other = other_owners[j], other_names[j]
                if r == s:
                    pair = tuple(sorted((name, other)))
                    if name == other or pair in within or (r == proline and pair in {("CD", "N"), ("CG", "N")}):
                        continue
                left, right, pair = (s, r, (other, name)) if (s, r) in peptides else (r, s, (name, other))
                if (left, right) in peptides and (pair in across or (right == proline and pair == ("C", "CD"))):
                    continue
                return True
    return False


def close_gaps(m, z, apix: float, parts: list, log=_quiet, region=None) -> tuple:
    """Short gaps (parts of kind gap, m <= PATH_MAX, why None) closed without the editor, one after the other:
    density_path's C-alphas, the backbone by _gap_backbone, residues of the sequence's types truncated at CB (the side
    chains are built with the others after the first refinement), B the anchors' median; the anchors' C / O and N set
    to the new peptides (an anchor without its O gets one). A gap's new atoms take their zone before the next gap is
    searched (two copies' gaps never claim the same density). Returns (model, {key: built residues})."""
    from dataclasses import replace
    from . import modelbuild as mb
    from . import modelval as mv
    from .modelstretch import _one_to_three
    from .modelzone import cat_models
    todo = [p for p in parts if p["kind"] == "gap" and p["why"] is None and p["m"] <= PATH_MAX]
    if not todo:
        return m, {}
    free = _Free(m, z, apix)
    R = free.R
    xyz = np.asarray(m.xyz, np.float64).copy()
    nm = np.char.strip(np.asarray(m.name).astype(str))
    drop = np.zeros(len(m), bool)
    inactive = np.isin(np.char.upper(np.char.strip(np.asarray(m.element).astype(str))), ("H", "D"))
    new, done, oxy = [], {}, []
    b_all = np.asarray(m.b, np.float64)
    occ_all = np.asarray(m.occ, np.float64)
    for p in todo:
        a, b, mm = p["a"], p["b"], p["m"]
        try:
            types = _one_to_three(p["types"])
        except ValueError:                                     # (a letter of no amino acid, X: the gap is left open)
            continue
        Pc = density_path(free, R, a, b, mm, region=region)
        if Pc is None:
            continue
        ia = {nm[k]: k for k in range(R["starts"][a], R["ends"][a])}
        ib = {nm[k]: k for k in range(R["starts"][b], R["ends"][b])}
        if "C" not in ia or "N" not in ib:
            continue
        bb, (cA, oA, nB) = _gap_backbone((R["CA"][a], R["CA"][b]), xyz[ia["C"]], xyz[ib["N"]], Pc)
        built_names = [["N", "CA", "C", "O"] + ([] if t == "GLY" else ["CB"]) for t in types]
        built = [X[:len(names)] for X, names in zip(bb, built_names)]
        chain = [a, *range(len(R["starts"]), len(R["starts"]) + mm), b]
        proposed_names = ["C", "O", *(name for names in built_names for name in names), "N"]
        owners = np.repeat(chain, [2, *(len(X) for X in built), 1])
        replaced = [ia[n] for n in ("C", "O", "OXT") if n in ia] + [ib["N"]]
        was_inactive = inactive[replaced]
        inactive[replaced] = True
        if _gap_clashes(free, np.vstack(([cA, oA], *built, [nB])), proposed_names, owners,
                        set(zip(chain, chain[1:])), inactive, nm, b if R["name"][b] == "PRO" else None):
            inactive[replaced] = was_inactive
            continue
        xyz[ia["C"]], xyz[ib["N"]] = cA, nB
        bf = float(np.median(np.r_[b_all[R["starts"][a]:R["ends"][a]], b_all[R["starts"][b]:R["ends"][b]]]))
        if "O" in ia:
            xyz[ia["O"]] = oA
        else:                                                  # (rebuilt: the anchor's carbonyl O, its occupancy
            het = bool(np.asarray(m.het)[ia["C"]]) if getattr(m, "het", None) is not None and len(m.het) == len(m) \
                else False                                     # and B its C's; placed after the anchor's atoms)
            o = mb._make(["O"], ["O"], oA[None], str(R["name"][a]), p["chain"], R["rid"][a], b_all[ia["C"]], het=het)
            o.occ = np.full(1, occ_all[ia["C"]])
            oxy.append((int(R["ends"][a]), o))
        free.add(np.stack([cA, oA]), ["C", "O"], res=a)
        free.add(nB[None], ["N"], res=b)
        if "OXT" in ia:
            drop[ia["OXT"]] = True
        for k, (names, X, t) in enumerate(zip(built_names, built, types)):
            new.append(mb._make(names, [name[0] for name in names], X, t, p["chain"], int(R["num"][a]) + 1 + k, bf))
        free.add(np.concatenate(built), proposed_names[2:-1])
        done[p["key"]] = mm
    if not new:
        return m, {}
    m2 = replace(m, xyz=xyz)
    if oxy:                                                    # (each rebuilt O inside its residue's atoms)
        oxy.sort(key=lambda t: t[0])
        m2 = cat_models([m2] + [o for _, o in oxy])
        at = list(range(len(m)))
        for j, (pos, _) in reversed(list(enumerate(oxy))):
            at.insert(pos, len(m) + j)
        m2 = mv.subset(m2, np.asarray(at, np.int64))
        drop = np.asarray([drop[i] if i < len(m) else False for i in at], bool)
    if drop.any():
        m2 = mv.subset(m2, ~drop)
    order = list(dict.fromkeys(np.asarray(m.chain).astype(str).tolist()))
    out = _sorted(cat_models([m2] + new), order)
    log(f"[structor] missing parts: {len(done)} short gaps closed through the density ({sum(done.values())} residues)")
    return out, done


def fill(m, vol, apix: float, res: float, chain_seqs: dict, W, dev, candidates=None, workdir: str = "",
         log=_quiet, region=None) -> tuple:
    """Build missing parts on the merged model, chain by chain with its entity's sequence and numbering offset
    (chain_seqs {chain: (sequence, offset)}), only where the map has something to build (parts_to_build): longer gaps
    (more than PATH_MAX residues) by Structor on the gap's density corridor (modelgrow.corridor_gap, partial: the whole
    gap, else the runs from its anchors that fit the sequence) and chain ends by Build here's steps (modelgrow
    _grow_step_and_close, within PART_BUDGET_S each), in an editor engine (modelzone.ZoneEngine, Structor's frame, the
    map at FIT_MAP_WEIGHT; Build here's detector = this job's weights W, or the candidates given - a builder that does
    not read the map); then the short gaps (those left included) by close_gaps without the editor. Returns (model,
    info {parts, to_build, built, left, seconds, per_part})."""
    from types import SimpleNamespace
    from . import gpu
    from . import modelgrow as mg
    from . import modelzone as mz
    from . import structor as so
    from . import structor_nets as sn
    t0 = time.perf_counter()
    z = _zmap(vol)
    parts = parts_to_build(m, z, apix, chain_seqs)
    n_parts = len(parts)
    want = {p["key"]: p for p in parts if p["why"] is None and (p["kind"] != "gap" or p["m"] > PATH_MAX)} \
        if EDITOR_PARTS else {}
    per = []
    if want:
        import torch
        dev_t = torch.device(dev) if not isinstance(dev, torch.device) else dev
        eng = mz.ZoneEngine(m, np.asarray(vol, np.float32), apix, (0.0, 0.0, 0.0), res, mz.FIT_MAP_WEIGHT, device=dev_t,
                            log=_quiet)
        os.makedirs(workdir, exist_ok=True)
        eng.edit_path = workdir
        st = W.settings
        needs_map = so.BUILDER_NEEDS_MAP.get(st.get("builder", "linker"), lambda w: False)(W)
        if candidates is not None and not needs_map:
            eng._grow_source = dict(weights=W.path, candidates=candidates)
        else:
            vv, sp = sn.prepare(np.asarray(vol, np.float32), (apix, apix, apix), dev)
            eng._grow_det = dict(key=mg._map_key(eng)[0], W=W, tiles=sn.Tiles(vv, W.detector, st["thr"], dev, st["halo"]),
                                 sp=np.asarray(sp, np.float64), cands=None, seconds_prepare=0.0)
        j = SimpleNamespace(data_path=workdir)
        for ch, (seq, off) in chain_seqs.items():
            tried = set()
            while True:
                todo = [p for p in missing(eng, ch, seq, off) if p["key"] in want and p["key"] not in tried]
                if not todo:
                    break
                p = todo[0]
                tried.add(p["key"])
                t1 = time.perf_counter()
                n0 = eng.nres
                how = None
                try:
                    if p["kind"] == "gap":
                        part = dict(residue=p["residue"], b=p["b"], m=p["m"], chain=ch, types=p["types"])
                        out = mg.corridor_gap(None, j, eng, part, mg.BUILT_ZONE_A, partial=True)
                        how = out.get("how") if out.get("ok") else out.get("why")
                    else:
                        r, side, left = int(p["residue"]), (-1 if p["kind"] == "n_end" else +1), int(p["m"])
                        floor, steps = None, 0
                        while left > 0 and steps < 60 and time.perf_counter() - t1 < PART_BUDGET_S:
                            out = mg._grow_step_and_close(None, j, eng, residue=r, side=side, sequence=seq, floor=floor,
                                                          limit=left)
                            steps += 1
                            floor = out.get("floor", floor)
                            left -= int(out.get("built") or 0)
                            if out.get("built"):
                                r = int(out["end"])
                            if out.get("stopped") or not out.get("built"):
                                how = out.get("stopped") or "nothing built"
                                break
                        if left > 0 and how is None:
                            how = f"budget of {PART_BUDGET_S:.0f} s spent"
                        eng.history.clear()                     # (no undo needed: the state stays small)
                except ValueError as e:
                    how = f"not built ({e})"
                per.append(dict(key=p["key"], kind=p["kind"], m=int(p["m"]), built=int(eng.nres - n0), how=str(how)[:120],
                                seconds=round(time.perf_counter() - t1, 1)))
        m = eng.edited_model(np.float64)
        if gpu.is_gpu(dev):
            try:
                del eng
                gpu.empty_cache()
            except Exception:                                  # noqa: BLE001
                pass
        parts = parts_to_build(m, z, apix, chain_seqs)
    t2 = time.perf_counter()
    m, closed = close_gaps(m, z, apix, parts, log=log, region=region)
    t_close = time.perf_counter() - t2
    for p in parts:
        if p["kind"] == "gap" and p["why"] is None and p["m"] <= PATH_MAX:
            per.append(dict(key=p["key"], kind="gap", m=int(p["m"]), built=int(closed.get(p["key"], 0)),
                            how="density path" if p["key"] in closed else "no path through the density", seconds=None))
    left = parts_to_build(m, z, apix, chain_seqs)
    built = sum(int(x["built"]) for x in per)
    info = dict(parts=n_parts, to_build=len(want) + sum(1 for p in parts if p["kind"] == "gap" and p["why"] is None
                                                         and p["m"] <= PATH_MAX),
                built=built, left=sum(1 for p in left if p["why"] is None), missing_left=len(left),
                left_parts=[{k: p[k] for k in ("key", "kind", "m", "why")} for p in left][:200], per_part=per[:400],
                seconds_close=round(t_close, 2), seconds=round(time.perf_counter() - t0, 1))
    log(f"[structor] missing parts: {info['to_build']} with density to build, {built:,} residues built, {info['left']} "
        f"left ({info['seconds']:.0f} s)")
    return m, info


# ------------------------------------------------------------------------------------------------- the refinement
def atom_keys(m) -> list:
    """Per atom: (chain, number as written, residue name, HETATM, altloc, atom name, k) - k the atom's place among the
    atoms before it with the same other fields (0 for all but repeated names)."""
    n = len(m)
    f = lambda v: np.char.strip(np.asarray(v).astype(str)) if v is not None and len(v) == n \
        else np.full(n, "")                                                                   # noqa: E731
    het = np.asarray(m.het, bool) if getattr(m, "het", None) is not None and len(m.het) == n else np.zeros(n, bool)
    seen, out = {}, []
    for k in zip(f(m.chain), f(m.resseq), f(m.resname), het.tolist(), f(m.alternate_ids()), f(m.name)):
        c = seen.get(k, 0)
        seen[k] = c + 1
        out.append(k + (c,))
    return out


def hold_terms(start_model, weight: float = HOLD):
    """refine_model's extra: reference pairs among the start residues' atoms (one chain, REF_MIN - REF_D apart in the
    start model; sigma REF_SIGMA, Geman-McClure alpha REF_ALPHA, at `weight`), matched to the topology by atom_keys
    (chain, number, residue name, HETATM flag, altloc, atom name and the atom's place among atoms sharing all of these:
    a water O never takes a carbonyl O's reference); None at weight 0."""
    if not weight or weight <= 0:
        return None
    from . import modelrestr as mr_
    ref = dict(zip(atom_keys(start_model), np.asarray(start_model.xyz, np.float64)))

    def terms(T, x0, dev):
        import torch
        from scipy.spatial import cKDTree
        m = T.model
        ch = np.asarray(m.chain).astype(str)[:T.n]
        idx, X = [], []
        for i, k in enumerate(atom_keys(m)[:T.n]):
            p = ref.get(k)
            if p is not None:
                idx.append(i)
                X.append(p)
        if len(idx) < 2:
            return None
        idx, X = np.asarray(idx, np.int64), np.asarray(X, np.float64)
        pr = cKDTree(X).query_pairs(mr_.REF_D, output_type="ndarray")
        if not len(pr):
            return None
        d0 = np.linalg.norm(X[pr[:, 0]] - X[pr[:, 1]], axis=1)
        ok = (ch[idx[pr[:, 0]]] == ch[idx[pr[:, 1]]]) & (d0 >= mr_.REF_MIN)
        pr, d0 = pr[ok], d0[ok]
        k = len(pr)
        if not k:
            return None
        t = lambda v, dt=torch.float32: torch.as_tensor(v, device=dev, dtype=dt)   # noqa: E731
        return (t(idx[pr[:, 0]], torch.long), t(idx[pr[:, 1]], torch.long), t(d0), t(np.full(k, mr_.REF_SIGMA)),
                t(np.full(k, float(weight))), t(np.full(k, mr_.REF_ALPHA)))
    return terms


def finish_options(start: Start, vol, apix: float, hold: float = HOLD) -> dict:
    """structor.finish's arguments for a start model beyond the first refinement's hold (hold_terms at `hold`): the
    second refinement (after the side chains) holds the start residues at HOLD_SECOND x hold (extra2), and both
    refinements use Refine model in map's defaults (FINISH_REFINE: CDL targets, peptide flips, the last blur level's
    0.15 x resolution, B up to 999 A^2) where Structor alone keeps refine_model's."""
    w2 = float(hold) * HOLD_SECOND
    return dict(extra2=hold_terms(start.model, w2) if w2 > 0 else None, refine_kw=dict(FINISH_REFINE))


# ------------------------------------------------------------------------------------------------- the whole step
def complete(r: dict, start: Start, vol, apix: float, res: float, W, dev, seqs: dict | None, candidates=None,
             fill_parts: bool = True, workdir: str = "", on_stage=None, log=_quiet, region=None) -> dict:
    """After structor.trace_map (as without a start model): the traced residues the start model leaves room for
    (Start.combine) merged with it, missing parts built (fill_parts, with sequences; candidates: the detector's, given in
    tests), r["built"] / rows / stats replaced by the merged model's; on_stage("built"). Returns the start step's numbers
    (also r["stats"]["start"])."""
    t0 = time.perf_counter()
    new, new_rows, cinfo = start.combine(r["built"], r["rows"], vol, apix)
    r["rows"] = new_rows
    m, minfo = merge(start.model, new, log=log)
    finfo = None
    ent_of = {ch: C["entity"] for ch, C in start.chains.items()}
    for row in r["rows"]:
        if row.get("entity") and row["chain"] not in ent_of:
            ent_of[row["chain"]] = row["entity"]
    if fill_parts and seqs:
        chain_seqs = {ch: (seqs[e], start.offset_of(ch)) for ch, e in ent_of.items() if e in seqs}
        if chain_seqs:
            m, finfo = fill(m, vol, apix, res, chain_seqs, W, dev, candidates=candidates,
                            workdir=workdir or os.path.join(os.getcwd(), "structor_fill"), log=log, region=region)
    r["built"] = m
    if on_stage is not None:
        on_stage("built", m, None)
    # rows: the start model's residues, the traced ones, the filled ones
    R = residue_table(m)
    have = {(row["chain"], int(row["number"])) for row in r["rows"]}
    srows = start.rows()
    sk = {(row["chain"], row["number"]) for row in srows}
    rows = list(srows) + [row for row in r["rows"] if (row["chain"], int(row["number"])) not in sk]
    filled = 0
    poly = R["polymer"]
    for k in np.flatnonzero(poly):
        key = (str(R["chain"][k]), R["num"][k])
        if key in sk or key in have:
            continue
        rows.append(dict(chain=key[0], number=key[1], residue=str(R["name"][k]), named_by="filled",
                         entity=ent_of.get(key[0], ""), detector_score=None, type_probability=None))
        filled += 1
    rows.sort(key=lambda x: (len(x["chain"]), x["chain"], x["number"] if x["number"] is not None else 0))
    r["rows"] = rows
    st = r["stats"]
    placed = sum(1 for row in rows if row["entity"])
    copies = {}
    for row in rows:
        if row["entity"]:
            copies.setdefault(row["entity"], set()).add(row["chain"])
    sinfo = dict(**{k: v for k, v in start.info.items() if k != "dropped"}, **cinfo,
                 residues_kept=int(start.R["polymer"].sum()), chains_continued=sorted(start.chains), renumbered=start.renumbered,
                 junctions=minfo["junctions"], filled=int(filled), fill=finfo,
                 seconds=round(time.perf_counter() - t0, 1))
    st.update(residues=int(poly.sum()), chains=len(set(R["chain"][poly].tolist())), residues_placed=placed,
              residues_guessed=sum(row["named_by"] == "network guess" for row in rows),
              copies_found={e: len(v) for e, v in copies.items()}, start=sinfo)
    st["seconds"]["start_merge_fill"] = sinfo["seconds"]
    return sinfo
