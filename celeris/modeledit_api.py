# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Exemplar's model editing from Python (the Python API's JobResult.edit(), the MCP tool model_edit): the same operations as
the editor page (modelzone._handle on a ZoneEngine), without a page. Edits are kept as the page keeps them - autosaved in
the job's model_edit folder, so the page shows them when it opens - and save() makes a new job of the edited model.

    import celeris as cel
    ed = cel.open("/data/bgal").job(51).edit()
    for p in ed.problems("rotamer"):
        ed.rotamer(p["residue"])                  # the best library rotamer in the map, refined, accepted
    print(ed.register_scan(chain="A")["verdict"])
    for b in ed.blobs()[:5]: print(b["class"], b["residues"])
    ed.check_waters(delete=True)
    new_job = ed.save("rotamers fixed")           # a Refine model job of the edited model (its name)

Residues are given as "A:123", "A123", "A 123" (chain and number) or as the editor's residue index. A tool that opens a
refinement (rotamer, pepflip, backrub, mutate, refine) runs it to its settled state and accepts it unless accept=False
(then accept() / reject()). An open editor holds the job until it closes. If its saved state changes on disk, open the
editor again.
"""
from __future__ import annotations

import os
import re
import threading
import time

import numpy as np

from .modelzone import EditClaim, EditConflict


class ModelEditor:
    def __init__(self, project, job, device=None, log=None):
        from . import modelzone as mz
        self._mz = mz
        self.project = project
        self.job = project.job(job)
        self.log = log or (lambda *a: None)
        self._lock = threading.RLock()
        self._claim = EditClaim(self.job)
        try:
            with mz.edit_snapshot(mz.edit_dir(self.job)):
                self.eng = mz.open_engine(project, self.job, device=device, log=self.log)
            self._stamp = self._state_stamp()
        except BaseException:
            self.close()
            raise

    def close(self):
        """Stop open refinement and finish cleanup before giving the job back."""
        claim = getattr(self, "_claim", None)
        if claim is None:
            return
        if os.getpid() != claim.owner:
            claim.close()
            self._claim = None
            return
        with self._lock:
            claim, self._claim = self._claim, None
            if claim is not None:
                try:
                    self._mz._end_threads(getattr(self, "eng", None))
                finally:
                    claim.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        self.close()

    # ---------------------------------------------------------------- plumbing
    def _state_stamp(self):
        p = os.path.join(self._mz.edit_dir(self.job), "state.json")
        try:
            st = os.stat(p)
            return st.st_mtime_ns, st.st_size
        except OSError:
            return None

    def op(self, name: str, /, **q) -> dict:                 # (positional: an operation may take a "name" itself)
        """Any editor operation by its name (modelzone._handle: refine, rotamers, rotamer, pepflip, relabel, difference,
        register_scan, check_waters, start_ghost, ...) with its arguments; returns its result."""
        claim = self._claim
        if claim is not None and claim.owner != os.getpid():
            raise EditConflict(f"Open an editor for {self.job.name} before editing it.")
        with self._lock:
            if self._claim is None:
                raise EditConflict(f"Open an editor for {self.job.name} before editing it.")
            with self._mz.edit_snapshot(self._mz.edit_dir(self.job)):
                if self._state_stamp() != self._stamp:
                    raise EditConflict(f"{self.job.name} changed on disk. Open the editor again.")
                try:
                    return self._mz._handle(self.project, self.job, self.eng, name, q)
                finally:
                    self._stamp = self._state_stamp()

    def residue(self, ref) -> int:
        """The editor's residue index of "A:123", "A123", "A 123" or an index."""
        if isinstance(ref, int) or type(ref).__name__.startswith(("int", "uint")):
            r = int(ref)
            if not 0 <= r < self.eng.nres:
                raise ValueError(f"no residue {r}: the model has {self.eng.nres}")
            return r
        m = re.fullmatch(r"\s*([A-Za-z0-9]{1,4}?)[\s:]*(-?\d+)([A-Za-z]?)(?::\w+)?\s*", str(ref))
        if not m:
            raise ValueError(f"a residue is 'A:123', 'A123' or an index, not {ref!r}")
        ch, num = m.group(1), m.group(2) + m.group(3)
        import numpy as np
        chains = np.asarray(self.eng.model.chain).astype(str)[self.eng.res_start]
        nums = np.asarray(self.eng.model.resseq).astype(str)[self.eng.res_start]
        hit = [r for r in range(self.eng.nres) if chains[r] == ch and nums[r].strip() == num]
        if not hit:
            raise ValueError(f"no residue {ch}:{num}")
        return hit[0]

    def _rs(self, residues):
        if residues is None:
            return None
        if isinstance(residues, (str, int)):
            residues = [residues]
        return [self.residue(r) for r in residues]

    def _settle(self, timeout: float = 300.0):
        """A live refinement run until it has settled (or timeout seconds)."""
        t0 = time.time()
        while self.eng.live is not None and getattr(self.eng.live, "phase", "settled") != "settled" and time.time() - t0 < timeout:
            time.sleep(0.05)

    def _finish(self, out: dict, accept: bool) -> dict:
        if self.eng.live is not None or self.eng.pending is not None or self.eng.build_open is not None:
            self._settle()
            if accept:
                out = dict(out, accepted=self.accept())
        return out

    # ---------------------------------------------------------------- tools
    def refine(self, residues=None, diameter_a: float = 10.0, rotamers: bool = False, accept: bool = True) -> dict:
        """The residues (a list, or one) and their surroundings refined in the map."""
        return self._finish(self.op("refine", residues=self._rs(residues) or [], diameter_a=float(diameter_a),
                                    rotamers=bool(rotamers)), accept)

    def rotamer(self, residue, which="best", accept: bool = True) -> dict:
        """The library rotamer that fits the map best (which="best") or the k-th of the scored list, refined."""
        r = self.residue(residue)
        opts = self.op("rotamers", residue=r)
        L = opts.get("options") or []
        if not L:
            raise ValueError(f"no rotamers for residue {residue}")
        k = 0 if which == "best" else int(which)
        return self._finish(self.op("rotamer", residue=r, index=L[k]["index"]), accept)

    def pepflip(self, residue, accept: bool = True) -> dict:
        return self._finish(self.op("pepflip", residue=self.residue(residue)), accept)

    def backrub(self, residue, accept: bool = True) -> dict:
        return self._finish(self.op("backrub", residue=self.residue(residue)), accept)

    def mutate(self, residue, to: str, accept: bool = True) -> dict:
        return self._finish(self.op("mutate", residue=self.residue(residue), to=str(to).upper()), accept)

    def delete(self, residues) -> dict:
        return self.op("delete_residues", residues=self._rs(residues))

    def relabel(self, residues=None, chains=None, **change) -> dict:
        """chain=, offset= / start=, occ=, b= for residues or whole chains (modelbuild.relabel)."""
        return self.op("relabel", residues=self._rs(residues), chains=chains, **change)

    def register_scan(self, residues=None, chain: str | None = None, method: str = "rotamer") -> dict:
        return self.op("register_scan", residues=self._rs(residues), chain=chain, method=method)

    def shift_register(self, residues, shift: int) -> dict:
        return self.op("shift_register", residues=self._rs(residues), shift=int(shift))

    # ---------------------------------------------------------------- building stretches (modelstretch.py)
    def copy_from(self, chain: str, lo: int, hi: int, ref_chain: str, ref: str = "", mode: str = "missing",
                  accept: bool = True) -> dict:
        """Residues lo..hi of `chain` copied from `ref_chain` of a reference model file (ref; "" = this model: a copy of
        another chain), superposed by sequence (pdb_align's iterative Kabsch), then refined."""
        return self._finish(self.op("copy_from", chain=chain, lo=int(lo), hi=int(hi), ref_chain=ref_chain, ref=ref,
                                    mode=mode), accept)

    def place_helix(self, point, n: int | None = None, kind: str = "helix", other: bool = False, accept: bool = True) -> dict:
        """An ideal poly-Ala helix (kind="strand": a strand) into the density at a point (A, the model's frame), a new
        chain; refined. search.direction_sure False: the two chain directions scored close (other=True places the
        other one)."""
        return self._finish(self.op("place_fragment", point=[float(v) for v in point], vox=False, n=n, kind=kind,
                                    other=bool(other)), accept)

    def thread(self, residues, sequence: str) -> dict:
        """Where the fragment (residues) sits in the sequence (one-letter): offsets scored by the side-chain profiles."""
        return self.op("thread", residues=self._rs(residues), sequence=sequence)

    def apply_thread(self, residues, sequence: str, offset: int, chain: str | None = None, refine: bool = True) -> dict:
        """The fragment given the sequence's types from `offset` and numbered as the sequence; refined with rotamers."""
        rr = self._rs(residues)
        out = self.op("apply_thread", residues=rr, sequence=sequence, offset=int(offset), chain=chain)
        if refine:
            out["refined"] = self.refine(rr, rotamers=True)
        return out

    def swing(self, residue=None, residues=None, hinge: int = 0, index="best", mend: str = "flex",
              accept: bool = True) -> dict:
        """A chain end out of its density turned about its anchor's C-alpha over all orientations (modelswing.py):
        residue = the segment's inner end (it runs from there to the chain's end), or residues = a range that reaches a
        chain end; hinge 1-3 also tries anchors that many residues further in; index = the candidate (0 = the best);
        mend: "flex" (a flexible fit of the segment and its hinge), "refine" or "none" (the placement alone)."""
        q = dict(index=index, hinge=int(hinge), mend=str(mend))
        if residues is not None:
            q["residues"] = self._rs(residues)
        else:
            q["residue"] = self.residue(residue)
        return self._finish(self.op("swing", **q), accept)

    def extend(self, residue, sequence: str = "", n: int | None = None, types: str = "", side: int = 0,
               follow: bool = True, with_side: bool | None = None, look: bool | None = None,
               hbond: bool | None = None) -> dict:
        """The chain grown from its end at `residue`: the next n residues of `sequence` (the chain aligned to it finds
        the end's place), or the residues `types` (one-letter, the next first). Per residue (op extend_step): Add
        residue - only near helical torsions when the end is a helix (follow) - mutated to its type, each refined and
        accepted; it stops, that residue taken back, where the map at the new backbone falls under the anchor's
        level (modelstretch.EXT_*). {built, stopped, floor, per: [{residue, type, z, kept}]}"""
        from . import modelstretch as ms
        r = self.residue(residue)
        todo = ms._one_to_three(types) if types else None
        if todo is None and not sequence:
            raise ValueError("give the sequence (the chain's, to read the next residues from) or the residues to add")
        N = len(todo) if todo is not None else int(n or 30)
        per, stopped, floor = [], None, None
        for k in range(N):
            q = dict(residue=r, side=int(side), floor=floor, follow=bool(follow), with_side=with_side, look=look, hbond=hbond)
            if todo is not None:
                q["to"] = todo[k]
            else:
                q["sequence"] = sequence
            try:
                out = self.op("extend_step", **q)
            except ValueError as e:
                stopped = str(e)
                break
            floor = out.get("floor", floor)
            per.append(dict(residue=out.get("residue"), type=out.get("type"), z=out.get("z"), kept=out.get("kept")))
            if not out.get("kept"):
                stopped = out.get("stopped")
                break
            r = int(out["residue"])
        return dict(built=sum(1 for p in per if p.get("kept")), stopped=stopped, floor=floor, per=per)

    def place_ligand(self, point=None, code: str = "", path: str = "", name: str = "", index: int = 0, chain: str | None = None,
                     link=None, smiles: str = "", accept: bool = True) -> dict:
        """Any chemical - a PDB Chemical Component Dictionary code (ATP, HEM, STI) or a file (.cif / .sdf / .mol / .pdb
        of one residue) - placed into the density near a point (A, the model's frame): conformers x rotations x shifts
        scored by the map, the best (index: the next distinct poses) refined. search.scores lists the poses. link
        ("A:195", "OG", "S"): covalently bonded to that residue atom by the molecule's atom (its leaving atoms there
        dropped; point may then be None: near the residue)."""
        lk = None if not link else [self.residue(link[0]), str(link[1]), str(link[2])]
        return self._finish(self.op("place_ligand", point=None if point is None else [float(v) for v in point], vox=False,
                                    code=code, path=path, name=name, index=int(index), chain=chain, link=lk,
                                    smiles=smiles), accept)

    def add_nucleotide(self, residue, to: str, side: int = 0, accept: bool = True) -> dict:
        """A nucleotide (A C G U / DA DC DG DT) at the 3' (side +1) or 5' (-1) end of residue's RNA / DNA chain: the helix
        form's step (A-RNA / B-DNA), fitted with its O3' - P link held, refined."""
        return self._finish(self.op("add_nucleotide", residue=self.residue(residue), to=to, side=int(side)), accept)

    def place_na(self, point, sequence: str, kind: str = "rna", duplex: bool = False, accept: bool = True) -> dict:
        """An ideal A-RNA / B-DNA strand of the sequence (duplex: with its complement) into the density near a point (A)."""
        return self._finish(self.op("place_na", point=[float(v) for v in point], vox=False, sequence=sequence, kind=kind,
                                    duplex=bool(duplex)), accept)

    def replace_residues(self, residues, code: str = "", path: str = "", accept: bool = True) -> dict:
        """One residue (a modified amino acid: SEP, TYI) or a range (a chromophore: GFP's CRO for three) replaced by a
        polymer-linking residue from the CCD (or a .cif file), fitted with its links held, refined."""
        rr = self._rs(residues)
        return self._finish(self.op("replace_residues", residues=[min(rr), max(rr)], code=code, path=path), accept)

    def torsions(self, residue) -> list:
        """The residue's torsions a hand can turn: [{name (chi1.. / a ligand's bond "C4-C5"), atoms, value (deg), moves}]."""
        return self.op("torsions", residue=self.residue(residue))["torsions"]

    def set_torsion(self, residue, name: str, angle: float, accept: bool = True) -> dict:
        """Torsion `name` of the residue set to angle (deg), its moving side turned; not refined."""
        return self._finish(self.op("torsion_set", residue=self.residue(residue), name=name, angle=float(angle)), accept)

    def move(self, residues, shift=(0.0, 0.0, 0.0), accept: bool = True) -> dict:
        """The residues moved as one body by shift (A); not refined (refine afterwards mends their edges)."""
        o = self.eng._vox(np.asarray(self.eng.origin, float))
        t = self.eng._vox(np.asarray(shift, float) + self.eng.origin)
        return self._finish(self.op("move_zone", scope="residues", residues=self._rs(residues), **{"from": o, "to": t},
                                    mode="shift"), accept)

    def split(self, residue, occupancy: float = 0.5) -> dict:
        """The residue's side chain split into conformers A (edited, the residue's occupancy x (1 - occupancy)) and B (a
        copy kept aside, x occupancy; written with the model); swap() edits B. One edit."""
        return self.op("alt_split", residue=self.residue(residue), occupancy=float(occupancy))

    def swap(self, residue) -> dict:
        """The residue's edited conformer and the one kept aside swapped (A <-> B). One edit."""
        return self.op("alt_swap", residue=self.residue(residue))

    def merge(self, residue) -> dict:
        """The residue back to one conformer: the edited one, with the whole occupancy. One edit."""
        return self.op("alt_merge", residue=self.residue(residue))

    def clashscore(self) -> dict:
        """The edited model's all-atom clashscore as MolProbity defines it (hydrogens placed as Reduce, contacts by Probe's
        rules; modelh): clashscore, clashscore_clashes, clashscore_atoms, hydrogens_placed, worst (labels, overlap)."""
        return self.op("clashscore")

    def contacts(self, point, radius_a: float = 10.0) -> dict:
        """Hydrogens, clashes and hydrogen bonds within radius_a of a point (A, the model's frame)."""
        vox = ((np.asarray(point, float) - self.eng.origin) / self.eng.apix).tolist()
        return self.op("contacts_near", centre=vox, radius=float(radius_a))

    def write_hydrogens(self) -> str:
        """The edited model with hydrogens written as data/NNN/model_edit/current_h.cif; returns its path."""
        return self.op("write_hydrogens")["path"]

    def symmetry_copies(self, chains, symmetry: str = "C1", rise: float = 0.0, twist: float = 0.0, copies: int = 0,
                        centre=None) -> dict:
        """The chains copied by the symmetry you state (Cn / Dn / T / O / I about the map box's centre, RELION's frames;
        helical: rise A, twist deg, copies each way) as new chains, one edit; copies already in place are left out.
        search.copies: the new chain IDs."""
        return self.op("symmetry_copies", chains=[chains] if isinstance(chains, str) else list(chains), symmetry=symmetry,
                       rise=float(rise), twist=float(twist), copies=int(copies),
                       **({} if centre is None else dict(centre=[float(v) for v in centre], vox=False)))

    def fill_gap(self, residue, sequence: str = "", types: str = "", follow: bool = True) -> dict:
        """The chain break next to `residue` filled from both ends (types: the missing residues, one-letter, N to C;
        else read from `sequence`), the junction rebuilt and closed when the ends meet (op fill_gap).
        {gap, built_n, built_c, remaining, closed, c_n_a, per}"""
        out = self.op("fill_gap", residue=self.residue(residue), sequence=sequence, types=types, follow=bool(follow))
        out.pop("trace", None)
        return out

    def build_here(self, residue=None, point=None, sequence: str = "", types: str = "sequence", radius: float = 18.0,
                   step: int = 5, max_residues: int = 60, zone: float = 2.75) -> dict:
        """Build here (modelgrow.py): Structor's detector and builder on a sphere of unbuilt density (radius A; density
        within `zone` A of the model's atoms is never built) at the chain end `residue` - or at `point` (A, the model's
        frame: the nearest free chain end in the sphere, else a new piece) - and the chain continued `step` residues at
        a time (each step one edit: refined with rotamers, accepted) until a stop (the map under the end's level, a
        clash, another chain end, nothing unbuilt) or max_residues. Types from `sequence` (the end's place in it), else
        the network's guesses (types="predicted") or poly-Ala ("ala"). {built, steps: [...], stopped, end}"""
        q = dict(radius=float(radius), step=int(step), sequence=sequence, types=types, zone=float(zone))
        if residue is not None:
            q["residue"] = self.residue(residue)
        elif point is not None:
            q.update(point=[float(v) for v in point], vox=False)
        else:
            raise ValueError("give a chain end (residue) or a point")
        steps, built, floor, stopped, end = [], 0, None, None, None
        while built < int(max_residues):
            out = self.op("grow_step", floor=floor, limit=int(max_residues) - built, **q)
            out.pop("trace", None)
            steps.append({k: out.get(k) for k in ("built", "residues", "types", "named_by", "z", "stopped", "meets", "scan",
                                                    "seconds", "new_chain", "threaded", "joined", "c_n_a")})
            built += int(out.get("built") or 0)
            floor = out.get("floor", floor)
            end = out.get("end", end)
            if not out.get("built") or out.get("stopped"):
                stopped = out.get("stopped") or "nothing built"
                break
            q.pop("point", None)
            q.pop("vox", None)
            q["residue"] = int(out["end"])
        return dict(built=built, steps=steps, stopped=stopped, end=end)

    def missing_parts(self, sequence: str, chain: str | None = None) -> dict:
        """The sequence's residues the model's chains lack (modelgrow.missing_parts): gaps between pieces of a chain and
        missing ends, each with its key, length and types."""
        return self.op("missing_parts", sequence=sequence, chain=chain)

    def build_missing(self, sequence: str, which="all", compare: bool = True, radius: float = 18.0, step: int = 5,
                      chain: str | None = None) -> dict:
        """Build missing parts: every part (or the one / the list of keys in `which`) built - ends by the Build here
        loop, gaps by Structor's path of the gap's length and by Fill gap's growth, the better kept (compare=False:
        Structor's alone, Fill gap only when it fails). {done: [...], left: [...]}"""
        out = self.op("build_missing", sequence=sequence, which=which, compare=bool(compare), radius=float(radius),
                      step=int(step), chain=chain)
        out.pop("trace", None)
        return out

    def blobs(self) -> list:
        """Density the model does not explain (the Unexplained density analysis of the present model), largest first."""
        return self.op("difference").get("blobs", [])

    def check_waters(self, level: float = 1.0, delete: bool = False) -> dict:
        """The waters too close to the model or without density; delete=True removes them (one edit)."""
        out = self.op("check_waters", level=float(level))
        if delete and out.get("bad"):
            out["deleted"] = self.op("delete_residues", residues=[b["residue"] for b in out["bad"]])
        return out

    def find_waters(self, level: float = 1.0, add: bool = False) -> dict:
        out = self.op("find_waters", level=float(level))
        if add and out.get("points"):
            out["added"] = self.op("add_waters", points=out["points"], vox=False)
        return out

    def problems(self, kind: str | None = None) -> list:
        """The residues with open problems (the fix queue's list; fixed ones left out): [{residue, key, q, kinds, items}],
        of one kind (rama, rotamer, clash, water, ...) or all."""
        out = []
        for e in self.op("problems").get("items") or []:
            open_ = [i for i in e.get("items", []) if i.get("status") in ("open", "new") and not i.get("minor")]
            kinds = [i["kind"] for i in open_]
            if open_ and (kind is None or kind in kinds):
                out.append(dict(residue=int(e["r"]), key=e["key"], q=e.get("q"), kinds=kinds, items=open_))
        return out

    # ---------------------------------------------------------------- history and result
    def accept(self) -> dict:
        return self.op("accept")

    def reject(self) -> dict:
        return self.op("reject")

    def undo(self) -> dict:
        return self.op("undo")

    def redo(self) -> dict:
        return self.op("redo")

    def model(self):
        """The edited model (modelval.Model)."""
        return self.eng.written_model()

    def write(self, path: str) -> str:
        """The edited model as .cif / .pdb."""
        from . import modelval as mv
        m = self.eng.written_model()
        (mv.write_pdb if str(path).lower().endswith(".pdb") else mv.write_cif)(path, m)
        return path

    def save(self, label: str = "") -> str:
        """A new job of the edited model (as the page's Save as job); its name."""
        return self.op("save", label=label)["job"]
