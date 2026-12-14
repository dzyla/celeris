# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The PDBx/mmCIF dictionary's items that celeris/deposition.py writes, as tests/data/pdbx_em_items.json: for every item
of the categories it uses, whether it is a category key (_item.mandatory_code yes), required for a OneDep deposition
(_pdbx_item.mandatory_code yes), deprecated (_pdbx_item_context WWPDB_DEPRECATED), and its enumeration
(_pdbx_item_enumeration, else _item_enumeration).

    python scripts/pdbx_em_subset.py [--dic ~/.cache/celeris/mmcif_pdbx_v50.dic] [--write tests/data/pdbx_em_items.json]

The dictionary: https://mmcif.wwpdb.org/dictionaries/ascii/mmcif_pdbx_v50.dic (downloaded when --dic is missing).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.request

URL = "https://mmcif.wwpdb.org/dictionaries/ascii/mmcif_pdbx_v50.dic"
CACHE = os.path.expanduser("~/.cache/celeris/mmcif_pdbx_v50.dic")


def _values(body: str, cat: str) -> list[str]:
    """The `value` column of a loop of `cat` (_item_enumeration / _pdbx_item_enumeration), or its single value."""
    m = re.search(r"loop_\s*\n((?:\s*_" + cat + r"\.\S+\s*\n)+)(.*?)(?=\n\s*(?:loop_|_|#|save_)|\Z)", body, re.S)
    if m:
        cols = re.findall(r"_" + cat + r"\.(\S+)", m.group(1))
        toks = re.findall(r"'[^']*'|\"[^\"]*\"|\S+", m.group(2))
        if "value" in cols:
            i, n = cols.index("value"), len(cols)
            return [t.strip("'\"") for t in toks[i::n]]
    m = re.search(r"_" + cat + r"\.value\s+('[^']*'|\"[^\"]*\"|\S+)", body)
    return [m.group(1).strip("'\"")] if m else []


def parse(text: str, cats: set[str]) -> dict:
    out = {}
    for f in re.split(r"\nsave_", text):
        name = f.split("\n", 1)[0].strip()
        if not name.startswith("_") or "." not in name or name.split(".")[0][1:] not in cats:
            continue
        mand = re.search(r"_item\.mandatory_code\s+(\S+)", f)
        dep = re.search(r"_pdbx_item\.mandatory_code\s+(\S+)", f)
        out[name] = dict(key=bool(mand and mand.group(1) == "yes"), deposition=bool(dep and dep.group(1) == "yes"),
                         deprecated="WWPDB_DEPRECATED" in f,
                         enum=_values(f, "pdbx_item_enumeration") or _values(f, "item_enumeration"))
    return out


def main(argv=None) -> int:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    from celeris.deposition import MANDATORY
    ap = argparse.ArgumentParser()
    ap.add_argument("--dic", default=CACHE)
    ap.add_argument("--write", default=os.path.join(os.path.dirname(__file__), "..", "tests", "data", "pdbx_em_items.json"))
    a = ap.parse_args(argv)
    if not os.path.exists(a.dic):
        os.makedirs(os.path.dirname(a.dic), exist_ok=True)
        urllib.request.urlretrieve(URL, a.dic)
    text = open(a.dic, encoding="utf-8").read()
    ver = re.search(r"_dictionary\.version\s+(\S+)", text)
    cats = set(MANDATORY) | {"entry", "em_entity_assembly_molwt", "em_entity_assembly_naturalsource",
                             "em_entity_assembly_recombinant"}
    items = parse(text, cats)
    with open(a.write, "w", encoding="utf-8") as f:
        json.dump(dict(dictionary="mmcif_pdbx.dic", version=ver.group(1) if ver else "", source=URL,
                       categories=sorted(cats), items=items), f, indent=0, sort_keys=True)
    print(f"{len(items)} items of {len(cats)} categories (dictionary {ver.group(1) if ver else '?'}) -> {a.write}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
