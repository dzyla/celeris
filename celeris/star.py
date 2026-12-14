# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Minimal RELION STAR file reader/writer (3.0 and 3.1+ formats)."""
from __future__ import annotations


import os
import re

import numpy as np
import pandas as pd
from . import pathmap

_FORMAT = re.compile(r"(?<=.):(mrcs?|st|map|spi|stk|xmp|vol|img|hed|tiff?|eer|dm[34]|ser|star)$", re.I)


def strip_format(name) -> str:
    """A file name of a star without RELION's format suffix (frames.mrc:mrcs). Only the names of file formats: any other
    colon (a Windows drive's, one in a POSIX file name) is part of the name."""
    return _FORMAT.sub("", str(name))


def _fields(line: str) -> list[str]:
    """Whitespace-separated values; a value in quotes may hold spaces ("my file.mrc"). As in STAR / CIF, a quote opens a
    value only at its start and closes it only before whitespace or the line's end: an apostrophe inside a name
    (Kim's_data/mic.mrc) is part of it (shell rules joined everything between two such names into one value, and
    every row of the loop was left out as malformed)."""
    if '"' not in line and "'" not in line:
        return line.split()
    out, i, n = [], 0, len(line)
    while i < n:
        if line[i].isspace():
            i += 1
            continue
        q = line[i]
        if q in "\"'":
            j = line.find(q, i + 1)
            while j >= 0 and j + 1 < n and not line[j + 1].isspace():
                j = line.find(q, j + 1)
            if j >= 0:
                out.append(line[i + 1:j])
                i = j + 1
                continue
        k = i                                       # a plain value (or an unmatched quote: as written)
        while k < n and not line[k].isspace():
            k += 1
        out.append(line[i:k])
        i = k
    return out


def _numeric(df: pd.DataFrame) -> pd.DataFrame:
    for c in df.columns:
        conv = pd.to_numeric(df[c], errors="coerce")
        if conv.notna().all():
            df[c] = conv
    return df


def read_star(path: str) -> dict[str, pd.DataFrame]:
    """Return {block_name: DataFrame} for every data_ block: a loop_ block as its table, a block of key-value pairs
    (data_general of postprocess.star, model.star's data_model_general) as one row. A block holding pairs and a loop
    gives the loop, the pairs in df.attrs["pairs"]."""
    from . import pathmap
    path = pathmap.native(path)  # (recorded on WSL or Windows: pathmap)
    blocks: dict[str, pd.DataFrame] = {}
    name, cols, rows, pairs, in_loop = None, [], [], {}, False

    def flush():
        if name is None:
            return
        if cols:
            good = [r for r in rows if len(r) == len(cols)]
            df = _numeric(pd.DataFrame(good, columns=cols))
            if len(good) < len(rows):       # a row with more or fewer values than the loop has columns is left out,
                df.attrs["malformed_rows"] = len(rows) - len(good)   # not fatal (EMPIAR-10028: 1 of 105,247)
            if pairs:
                df.attrs["pairs"] = dict(pairs)
            blocks[name] = df
        elif pairs:
            df = _numeric(pd.DataFrame([pairs]))
            df.attrs["star"] = "pairs"
            blocks[name] = df

    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            # a loop's row may begin with these words too (a micrograph in the folder data_2026/, loop_A/): a block or
            # loop header is one word, a row of a loop with two or more columns has as many values as columns. Read as
            # headers, the first such row ended the table and every row of it was lost without a word
            head = line.startswith(("data_", "loop_")) and not (
                in_loop and len(cols) >= 2 and len(_fields(line)) == len(cols))
            if head and line.startswith("data_"):
                flush()
                name, cols, rows, pairs, in_loop = line[5:], [], [], {}, False
            elif head:
                in_loop, cols, rows = True, [], []
            elif line.startswith("_"):
                f = _fields(line)
                if in_loop and not rows:            # a loop's column ("_rlnImageName #1")
                    cols.append(f[0][1:])
                else:                               # "_rlnFinalResolution 3.2": a pair, not a column
                    in_loop = False
                    pairs[f[0][1:]] = f[1] if len(f) > 1 else ""
            elif in_loop:
                rows.append(_fields(line))
    flush()
    return blocks


def header_comments(path: str) -> list[str]:
    """The comment lines of a STAR file before its first data_ block, without the "#" and the version line."""
    from . import pathmap
    out = []
    with open(pathmap.native(path), encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if line.startswith("data_"):
                break
            if line.startswith("#") and not line.startswith("# version"):
                out.append(line[1:].strip())
    return out


_EMPTY = "\x01celeris-empty\x01"     # stands for an empty string in a loop until the rows are formatted


# a value beginning with these is a STAR word / comment / reserved character, and one beginning with a quote is read as
# quoted: written in quotes (unquoted, data_2026/mic.mrc in a one-column loop ended the table, _x read as a pair, #x
# as a comment)
_RESERVED = ("data_", "loop_", "save_", "stop_", "global_", "_", "#", "$", ";", "[", "]", '"', "'")


def _token(v: str) -> str:
    """v as one STAR value that read_star (_fields) gives back: as it is when it has no whitespace and no reserved start,
    else in the quote character it holds no closing for (a quote closes only before whitespace or the line's end -
    so a value may hold the other quote character, and either one not followed by whitespace, its last character
    included: the closing quote follows it). ValueError when neither quote can hold it."""
    v = str(v)
    if v and not any(ch.isspace() for ch in v) and not v.startswith(_RESERVED):
        return v
    import re
    for q in ('"', "'"):                             # (one at v's end is followed by the closing quote: it holds)
        if not re.search(re.escape(q) + r"\s", v):
            return f"{q}{v}{q}"
    raise ValueError(f"a STAR value no quote can hold (both quote characters followed by whitespace): {v!r}")


def _quote(v: str) -> str:
    """A pair's value: _token, except a value already in double quotes, written as it is (as before)."""
    v = str(v)
    return v if len(v) > 1 and v.startswith('"') and v.endswith('"') else _token(v)


def relion_stack_names(names) -> list:
    """rlnImageName values ("n@path") as RELION reads them: a stack in an MRC file named .mrc (cryoSPARC's
    extractions, read in place) gets RELION's ":mrcs" (RELION takes a .mrc file for one 3D map: "stacks of images in
    MRC-format should have extension .mrcs"); every other name as it is."""
    out = []
    for x in (str(v) for v in names):
        out.append(x + ":mrcs" if x.lower().endswith(".mrc") and "@" in x else x)
    return out


def stack_path(path: str) -> str:
    """The file of a RELION image path: RELION's ":mrcs" type suffix removed."""
    return path[:-5] if path.endswith(":mrcs") else path


def write_star(path: str, blocks: dict[str, pd.DataFrame], comments=()) -> None:
    """Blocks as loop_ tables; a one-row block read as pairs (df.attrs["star"] == "pairs") as key-value pairs. Values
    with spaces are written in double quotes. Written to a temporary name beside path, then renamed onto it: a reader
    never sees a half-written file (two exports of one job rewrite the same STAR files). comments: lines written as
    "# ..." after the version line, before the first block (header_comments reads them back). RELION skips such lines
    (its STAR reader looks for lines with "data_" and "# version " and skips lines starting with '#' inside a
    block), so a comment must contain neither of those, nor "loop_" (refused here)."""
    import threading
    comments = [str(c) for c in comments or ()]
    for c in comments:
        if "\n" in c or "data_" in c or "loop_" in c or "# version " in f"# {c}":
            raise ValueError(f"a STAR comment RELION would read as part of the file: {c!r}")
    tmp = f"{path}.tmp{os.getpid()}_{threading.get_ident()}"
    try:
        _write_star(tmp, blocks, comments)
        pathmap.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _write_star(path: str, blocks: dict, comments=()) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n# version 30001\n")
        for c in comments:
            fh.write(f"# {c}\n")
        for name, df in blocks.items():
            if df.attrs.get("star") == "pairs" and len(df) == 1:
                fh.write(f"\ndata_{name}\n\n")
                for c in df.columns:
                    v = df[c].iloc[0]
                    fh.write(f"_{c} {_quote(str(v)) if not isinstance(v, float) else f'{v:.6f}'}\n")
                continue
            fh.write(f"\ndata_{name}\n\nloop_ \n")
            for i, c in enumerate(df.columns):
                fh.write(f"_{c} #{i + 1} \n")
            out = df.copy()
            empty = False
            special: dict = {}                              # value -> placeholder, quoted by _token after to_csv
            for c in out.columns:
                if out[c].dtype != object and (isinstance(out[c].dtype, pd.CategoricalDtype)
                                               or pd.api.types.is_string_dtype(out[c])):
                    out[c] = out[c].astype(object)          # (pandas 3's "str", "string", categoricals: as object below,
                if out[c].dtype == object:                  # so a missing value is written too, never an empty field)
                    e = out[c].eq("").to_numpy(dtype=bool, na_value=False)   # an empty string: written "" (to_csv leaves
                    if e.any():                             # the field empty, which shifts every later value of the row)
                        out[c] = out[c].where(~e, _EMPTY)
                        empty = True
                    # (a reserved start, or a double quote: to_csv would double it; string values only - an object
                    # column may hold numbers)
                    m = np.fromiter((isinstance(x, str) and (x.startswith(_RESERVED) or '"' in x) for x in out[c]),
                                    bool, len(out))
                    if m.any():
                        for v in pd.unique(out[c][m]):
                            if v not in special:
                                special[v] = f"\x02{len(special)}\x02"
                        out[c] = out[c].where(~m, out[c][m].map(special))
                        empty = True
                if out[c].dtype == object and out[c].isna().any():     # numbers with gaps (None): an empty field
                    num = pd.to_numeric(out[c], errors="coerce")       # would shift every later column
                    if num.notna().sum() == out[c].notna().sum():
                        out[c] = num.astype(float)
                    else:
                        out[c] = out[c].fillna("None")
                if pd.api.types.is_float_dtype(out[c]):
                    out[c] = out[c].map("{:.6f}".format) if len(out) < 1000 else np.char.mod("%.6f", out[c].to_numpy())
            if empty:
                text = out.to_csv(sep=" ", header=False, index=False).replace(_EMPTY, '""')
                if special:                                 # (one pass: many special values in a large table)
                    import re
                    tok = [_token(v) for v in special]
                    text = re.sub("\x02(\\d+)\x02", lambda m_: tok[int(m_.group(1))], text)
                fh.write(text)
            else:
                out.to_csv(fh, sep=" ", header=False, index=False)      # (a value with spaces in double quotes)
            fh.write(" \n")
