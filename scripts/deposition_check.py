# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Check a Celeris deposition folder (celeris/deposition.py: <project>/report/deposition) against the archives'
current dictionary and schemas, offline:

  - every *.cif (emdb_metadata*.cif, model_NNN_metadata.cif, and model files given with --model): gemmi's DDL2
    validation against the PDBx/mmCIF dictionary (types, enumerations, mandatory items, parent / child keys, unique
    keys); the items the dictionary marks required for a OneDep deposition (_pdbx_item.mandatory_code) of each
    category written, present (a value or '?')
  - fsc_*.xml: EMDB's FSC XML schema (FSC-schema/current/emdb_fsc.xsd, version 1.2)
  - empiar_deposition.json: empiar-depositor's JSON schema (Draft 7), once with its TODO placeholders as written
    (only the placeholders may fail) and once filled
  - the maps named in files.csv: MRC2014 conformance (mrcfile.validate), data mode, cubic voxels, and EMDB's rule that
    half maps (and the primary map and mask) share voxel size, dimensions, origin, start and grid; density positive

    python scripts/deposition_check.py DEPOSITION_DIR --dic mmcif_pdbx_v50.dic --fsc-xsd emdb_fsc.xsd \
        --empiar-schema empiar_deposition.schema.json [--model refined.cif] [--case case_01] [--out record.json]

The record keeps versions and results, no paths (scripts/public_record.public_arguments).
"""
from __future__ import annotations

import argparse
import csv
import datetime
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from public_record import public_arguments          # noqa: E402


def _dictionary(path):
    text = open(path, encoding="utf-8").read()
    ver = re.search(r"^_dictionary\.version\s+(\S+)", text, re.M).group(1)
    dep = {}                                           # category -> items required for a OneDep deposition
    for blk in re.split(r"\nsave_", text):
        name = blk.split("\n", 1)[0].strip()
        if name.startswith("_") and "." in name and re.search(r"_pdbx_item\.mandatory_code\s+yes", blk):
            dep.setdefault(name.split(".")[0][1:], []).append(name)
    return path, ver, dep


_DDL = {}


def _validator(dic_path):
    """One gemmi Ddl per dictionary (read_ddl takes the document over: it is read once) and its message list."""
    if dic_path not in _DDL:
        import gemmi
        msgs = []
        ddl = gemmi.cif.Ddl(logger=msgs.append, print_unknown_tags=True, use_regex=True, use_context=True,
                            use_linked_groups=True, use_mandatory=True, use_unique_keys=True)
        ddl.read_ddl(gemmi.cif.read(dic_path))
        _DDL[dic_path] = (ddl, msgs)
    return _DDL[dic_path]


def check_cif(path, dic_path, dep):
    import gemmi
    ddl, msgs = _validator(dic_path)
    msgs.clear()
    doc = gemmi.cif.read(path)
    ok = ddl.validate_cif(doc)
    msgs = [m.replace(path, os.path.basename(path)) for m in list(msgs)]
    notes = [m for m in msgs if "category indicated as" in m]            # (_pdbx_category_context: information)
    dic_notes = [m for m in msgs if m.startswith("Bad DDL2")]            # (about the dictionary itself, not the file)
    errors = [m for m in msgs if m not in notes and m not in dic_notes]
    blk = doc.sole_block()
    kinds = sorted({_kind(m) for m in errors})
    have = {t for item in blk for t in ([item.pair[0]] if item.pair is not None else
                                         list(item.loop.tags) if item.loop is not None else [])}
    cats = {t.split(".")[0][1:] for t in have}
    missing = sorted(i for c in cats for i in dep.get(c, ()) if i not in have)
    return dict(file=os.path.basename(path), ddl_ok=bool(ok), errors=errors, error_kinds=kinds, context_notes=len(notes),
                dictionary_notes=dic_notes,
                categories=len(cats), items=len(have), deposition_items_missing=missing)


def _kind(msg):
    """A message without the block name, counts and first miss: comparable between files."""
    m = re.sub(r"^\[[^]]*\]\s*", "", msg.split("\n  1st miss")[0])
    return re.sub(r"^\d+ ", "", m)


def check_fsc(path, xsd):
    from lxml import etree
    schema = etree.XMLSchema(etree.parse(xsd))
    doc = etree.parse(path)
    ok = schema.validate(doc)
    pts = doc.getroot().findall("coordinate")
    return dict(file=os.path.basename(path), valid=bool(ok), points=len(pts),
                errors=[str(e.message) for e in schema.error_log][:20])


def check_empiar(path, schema_path):
    import jsonschema
    schema = json.load(open(schema_path, encoding="utf-8"))
    d = json.load(open(path, encoding="utf-8"))
    V = jsonschema.Draft7Validator
    errs = [(".".join(map(str, e.path)), e.message[:120]) for e in V(schema, format_checker=V.FORMAT_CHECKER).iter_errors(d)]

    def fill(x, key=""):
        if isinstance(x, dict):
            return {k: fill(v, k) for k, v in x.items()}
        if isinstance(x, list):
            return [fill(v, key) for v in x]
        if isinstance(x, str) and "TODO" in x:
            return "US" if key == "country" else ("('Doe', 'J')" if x.startswith("('") else x.replace("TODO", "Filled"))
        return x
    filled = [(".".join(map(str, e.path)), e.message[:120])
              for e in V(schema, format_checker=V.FORMAT_CHECKER).iter_errors(fill(d))]
    return dict(file=os.path.basename(path), errors_as_written=errs,
                only_placeholders_fail=all("TODO" in m for _, m in errs), errors_filled=filled,
                imagesets=len(d.get("imagesets") or []))


def _hdr(path):
    import mrcfile
    import numpy as np
    with mrcfile.open(path, permissive=True) as m:
        h = m.header
        v = m.voxel_size
        d = m.data
        out = dict(mode=int(h.mode), shape=[int(h.nx), int(h.ny), int(h.nz)], nstart=[int(h.nxstart), int(h.nystart), int(h.nzstart)],
                   grid=[int(h.mx), int(h.my), int(h.mz)], voxel=[round(float(v.x), 5), round(float(v.y), 5), round(float(v.z), 5)],
                   origin=[round(float(h.origin.x), 3), round(float(h.origin.y), 3), round(float(h.origin.z), 3)],
                   axes=[int(h.mapc), int(h.mapr), int(h.maps)], ispg=int(h.ispg), nversion=int(h.nversion),
                   exttyp=bytes(h.exttyp).decode("ascii", "replace").strip("\x00 "))
        if d is not None and d.size:
            x = np.asarray(d, np.float32)
            hi, lo = float(np.percentile(x, 99.99)), float(np.percentile(x, 0.01))
            out["positive_density"] = bool(hi > -lo)
            out["range"] = [round(float(x.min()), 4), round(float(x.max()), 4)]
    return out


def check_maps(dep_dir):
    import io
    import mrcfile
    rows = list(csv.DictReader(open(os.path.join(dep_dir, "files.csv"), encoding="utf-8")))
    maps = [(r["slot"], r["path"]) for r in rows if r["repository"] == "EMDB" and r["path"].endswith((".mrc", ".map"))]
    out, geo = [], {}
    for slot, p in maps:
        buf = io.StringIO()
        valid = mrcfile.validate(p, print_file=buf)
        h = _hdr(p)
        kind = slot.split(" ")[0]
        e = dict(slot=slot, mrc2014_valid=bool(valid), problems=[x for x in buf.getvalue().splitlines()
                                                                   if x.strip() and not x.startswith(("Checking if", "File appears"))], **h)
        e["cubic_voxels"] = len(set(h["voxel"])) == 1
        e["mode_float32"] = h["mode"] == 2
        out.append(e)
        geo.setdefault(kind, []).append(h)
    ref = (geo.get("vo-map") or [None])[0]
    same = {}
    for kind, hs in geo.items():
        for h in hs:
            if ref is not None:
                same.setdefault(kind, []).append(all(h[k] == ref[k] for k in ("shape", "nstart", "grid", "voxel", "origin")))
    halves = geo.get("half-map") or []
    return dict(maps=out, same_geometry_as_primary=same,
                half_maps_identical=len(halves) == 2 and all(halves[0][k] == halves[1][k] for k in
                                                              ("shape", "nstart", "grid", "voxel", "origin")),
                half_maps_cubic=all(len(set(h["shape"])) == 1 for h in halves) if halves else None)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dir")
    ap.add_argument("--dic", required=True, help="mmcif_pdbx_v50.dic")
    ap.add_argument("--fsc-xsd", required=True, help="EMDB FSC-schema/current/emdb_fsc.xsd")
    ap.add_argument("--empiar-schema", required=True, help="empiar-depositor's empiar_deposition.schema.json")
    ap.add_argument("--model", action="append", default=[], help="a model mmCIF Celeris wrote (repeatable)")
    ap.add_argument("--reference", default="", help="a wwPDB-distributed mmCIF of an entry: the same check, so a "
                    "message the archive's own files give too (gemmi reads '.' label_seq_id of non-polymers as a missing "
                    "parent) is told from one of ours")
    ap.add_argument("--case", default=None)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    import gemmi
    import jsonschema
    import mrcfile
    from importlib.metadata import version
    ddl_doc, dver, dep = _dictionary(a.dic)
    xsd_ver = re.search(r"version:\s*([\d.]+)", open(a.fsc_xsd, encoding="utf-8").read())
    cifs = sorted(glob.glob(os.path.join(a.dir, "*.cif"))) + a.model
    rec = dict(date=datetime.date.today().isoformat(), arguments=public_arguments(a, a.case),
               versions=dict(pdbx_dictionary=dver, gemmi=gemmi.__version__, fsc_schema=xsd_ver.group(1) if xsd_ver else "?",
                             jsonschema=version("jsonschema"), mrcfile=mrcfile.__version__),
               mmcif=[check_cif(p, ddl_doc, dep) for p in cifs],
               fsc=[check_fsc(p, a.fsc_xsd) for p in sorted(glob.glob(os.path.join(a.dir, "fsc_*.xml")))],
               empiar=[check_empiar(p, a.empiar_schema) for p in glob.glob(os.path.join(a.dir, "empiar_deposition.json"))],
               maps=check_maps(a.dir) if os.path.exists(os.path.join(a.dir, "files.csv")) else None)
    if a.reference:
        ref = check_cif(a.reference, ddl_doc, dep)
        rec["reference"] = dict(file="wwPDB entry mmCIF (archive copy)", ddl_ok=ref["ddl_ok"], error_kinds=ref["error_kinds"])
        for c in rec["mmcif"]:
            c["error_kinds_not_in_reference"] = [k for k in c["error_kinds"] if k not in ref["error_kinds"]]
    for c in rec["mmcif"]:                              # model files given by path: by their kind, not their name
        if c["file"] not in {os.path.basename(p) for p in glob.glob(os.path.join(a.dir, "*.cif"))}:
            c["file"] = "model (Celeris mmCIF export)"
    txt = json.dumps(rec, indent=1)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(txt + "\n")
    print(txt)
    bad = [c for c in rec["mmcif"] if not c["ddl_ok"] or c["deposition_items_missing"] or
           c.get("error_kinds_not_in_reference", c["errors"])] + \
          [f for f in rec["fsc"] if not f["valid"]] + [e for e in rec["empiar"] if not e["only_placeholders_fail"] or e["errors_filled"]]
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
