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


# what separates the values of a line: STAR's white space (space, tab, the ASCII line and page breaks). A no-break space
# (macOS and Windows put one in copied folder names) is a character of the value: split there, the row had one value
# too many and was left out as malformed
_WS = " \t\n\r\x0b\x0c"
_VALUES = re.compile(r"[^ \t\n\r\x0b\x0c]+").findall


def _fields(line: str) -> list[str]:
    """Whitespace-separated values; a value in quotes may hold spaces ("my file.mrc"). As in STAR / CIF, a quote opens a
    value only at its start and closes it only before whitespace or the line's end: an apostrophe inside a name
    (Kim's_data/mic.mrc) is part of it (shell rules joined everything between two such names into one value, and
    every row of the loop was left out as malformed)."""
    if '"' not in line and "'" not in line:         # (str.split also splits at a no-break space and the other
        return line.split() if line.isascii() else _VALUES(line)   # Unicode spaces: part of a name in a STAR file)
    out, i, n = [], 0, len(line)
    while i < n:
        if line[i] in _WS:
            i += 1
            continue
        q = line[i]
        if q in "\"'":
            j = line.find(q, i + 1)
            while j >= 0 and j + 1 < n and line[j + 1] not in _WS:
                j = line.find(q, j + 1)
            if j >= 0:
                out.append(line[i + 1:j])
                i = j + 1
                continue
        k = i                                       # a plain value (or an unmatched quote: as written)
        while k < n and line[k] not in _WS:
            k += 1
        out.append(line[i:k])
        i = k
    return out


_NAN_WORDS = ("nan", "-nan", "+nan")       # (inf spellings parse as numbers already)


def _numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Columns of numbers as numbers. A column of names (rln...Name) stays text ("007" is not 7), and a nan / inf
    spelling among numbers (write_star writes a NaN as "nan") does not leave the whole column as strings."""
    for c in df.columns:
        if str(c).endswith("Name"):
            continue
        conv = pd.to_numeric(df[c], errors="coerce")
        bad = conv.isna()
        if bad.any() and not df[c][bad].astype(str).str.strip().str.lower().isin(_NAN_WORDS).all():
            continue
        df[c] = conv
    return df


_CHUNK = 5000                               # rows of a loop held as Python strings at a time


class _Reread(Exception):
    """A loop's column whose values have to be kept as written (key: block, loop, column)."""


def _is_text(col, conv) -> bool:
    """_numeric's rule on one column: a value that is neither a number nor a nan spelling leaves it text."""
    bad = conv.isna()
    return bool(bad.any()) and not col[bad].astype(str).str.strip().str.lower().isin(_NAN_WORDS).all()


class _Loop:
    """A loop's rows, typed _CHUNK rows at a time: a number column is kept as an array of numbers, not as a list of
    Python strings per row (which held 8x the file's size for the whole table). The result is _numeric's on the
    whole table. A column that cannot be decided chunk by chunk (a word after chunks of numbers, whole numbers
    past int64, or ones a float does not hold exactly beside decimals) is read again with its values kept as
    written and typed whole (keep: such columns)."""

    def __init__(self, key, cols, keep):
        self.key, self.cols = key, cols
        self.rows, self.seen, self.bad, self.done = [], 0, 0, 0
        self.chunked = len(set(cols)) == len(cols)      # (a column name twice: typed whole, as always)
        self.parts = [[] for _ in cols]
        # per column: "t" text, "n" numbers so far, "k" as written until the end (then typed whole)
        self.kind = ["t" if c.endswith("Name") else "k" if (*key, i) in keep else "n" for i, c in enumerate(cols)]
        self.decimal = [False] * len(cols)              # a chunk of floats so far
        self.inexact = [False] * len(cols)              # a whole number so far that as a float is another value
        self.names = [{} for _ in cols]                 # a text column's values so far, while they repeat

    def add(self, f):
        self.seen += 1
        if len(f) != len(self.cols):   # a row with more or fewer values than the loop has columns is left out,
            self.bad += 1              # not fatal (EMPIAR-10028: 1 of 105,247)
            return
        self.rows.append(f)
        if self.chunked and len(self.rows) >= _CHUNK:
            self._chunk()

    def _chunk(self):
        again = set()
        for i, vals in enumerate(zip(*self.rows)):
            if self.kind[i] == "n":
                col = np.fromiter(vals, object, len(vals))
                a = pd.to_numeric(col, errors="coerce")
                text = _is_text(pd.Series(col), pd.Series(a)) if a.dtype == np.float64 and np.isnan(a).any() else False
                odd = a.dtype not in (np.int64, np.float64)
                if not text and not odd:
                    if a.dtype == np.float64:
                        self.decimal[i] = True
                    elif not self.inexact[i]:           # (past 2^53, or "-0": 0 here, -0.0 among decimals)
                        z = np.flatnonzero(a == 0)
                        self.inexact[i] = bool(len(a) and (a.max() > 2 ** 53 or a.min() < -2 ** 53)) or any(
                            vals[j].lstrip()[:1] == "-" for j in z)
                    odd = self.decimal[i] and self.inexact[i]
                if not text and not odd:
                    self.parts[i].append(a)
                    continue
                if self.done:                           # the earlier chunks' values as written are gone
                    again.add((*self.key, i))
                    continue
                self.kind[i] = "t" if text else "k"
            d = self.names[i]
            if d is not None:                           # one string per micrograph name, not one per row
                vals = [d.setdefault(v, v) for v in vals]
                if len(d) > 0.5 * (self.done + len(vals)):
                    self.names[i] = None                # (a value per row: nothing to share)
            self.parts[i].append(np.fromiter(vals, object, len(vals)))
        if again:
            raise _Reread(again)
        self.done += len(self.rows)
        self.rows = []

    def frame(self) -> pd.DataFrame:
        if not self.done:                               # a table of one chunk: typed whole
            df = _numeric(pd.DataFrame(self.rows, columns=self.cols))
        else:
            if self.rows:
                self._chunk()
            data = {}
            for i, c in enumerate(self.cols):
                p, self.parts[i] = self.parts[i], None
                if self.kind[i] == "n" and self.decimal[i]:
                    p = [a.astype(np.float64, copy=False) for a in p]
                data[c] = np.concatenate(p)
                if self.kind[i] == "k":
                    data[c] = _numeric(pd.DataFrame({c: data[c]}))[c].to_numpy()
            df = pd.DataFrame(data, columns=self.cols, copy=False)
        if self.bad:
            df.attrs["malformed_rows"] = self.bad
        return df


def read_star(path: str) -> dict[str, pd.DataFrame]:
    """Return {block_name: DataFrame} for every data_ block: a loop_ block as its table, a block of key-value pairs
    (data_general of postprocess.star, model.star's data_model_general) as one row. A block holding pairs and a loop
    gives the loop, the pairs in df.attrs["pairs"]."""
    from . import pathmap
    path = pathmap.native(path)  # (recorded on WSL or Windows: pathmap)
    keep: set = set()
    enc = _ENCODING
    while True:
        try:
            return _read_star(path, keep, enc)
        except _Reread as e:
            keep |= e.args[0]
        except UnicodeDecodeError:                  # (a path or comment in a one-byte encoding: read as Latin-1)
            if enc == _FALLBACK:
                raise
            enc = _FALLBACK


# STAR files are read as UTF-8, a byte-order mark at the start skipped (an editor on Windows writes one: the first
# line then read "\ufeffdata_...", no block was found and the file held "no table"); a file that is not UTF-8 (an
# accented letter in a path or comment written by an older system) is read as Latin-1, where every byte is a letter
_ENCODING, _FALLBACK = "utf-8-sig", "latin-1"


def _is_row(f: list, cols: list) -> bool:
    """Whether a line of a loop that begins with "_" is a row: a file name (_aligned/mic_001.mrc - RELION writes names
    without quotes), not a tag. As many values as the loop has columns (two or more), the first one a path or an
    image in a stack, and not a column line ("_rlnImageName #2")."""
    if len(cols) < 2 or len(f) != len(cols) or f[1].startswith("#"):
        return False
    return ("/" in f[0] or "\\" in f[0] or "@" in f[0]
            or ("." in f[0] and f[0].rsplit(".", 1)[1].lower() in _EXTENSIONS))


_EXTENSIONS = ("mrc", "mrcs", "st", "map", "spi", "stk", "xmp", "vol", "img", "hed", "tif", "tiff", "eer", "dm3", "dm4",
               "ser", "star", "npy", "i8z")


def _read_star(path: str, keep: set, encoding: str = _ENCODING) -> dict[str, pd.DataFrame]:
    blocks: dict[str, pd.DataFrame] = {}
    name, cols, loop, pairs, in_loop = None, [], None, {}, False
    nblock = nloop = 0

    def flush():
        if name is None:
            return
        if cols:
            df = (loop or _Loop((nblock, nloop), cols, keep)).frame()
            if pairs:
                df.attrs["pairs"] = dict(pairs)
            blocks[name] = df
        elif pairs:
            df = _numeric(pd.DataFrame([pairs]))
            df.attrs["star"] = "pairs"
            blocks[name] = df

    with open(path, encoding=encoding) as fh:
        for raw in fh:
            line = raw.strip(_WS)
            if not line:
                continue
            if line[0] not in "#_dl":               # (most lines: a row, or a line outside every loop)
                if in_loop:
                    if loop is None:
                        loop = _Loop((nblock, nloop), cols, keep)
                    loop.add(_fields(line))
                continue
            if line[0] == "#":
                continue
            # a loop's row may begin with these words too (a micrograph in the folder data_2026/, loop_A/): a block or
            # loop header is one word, a row of a loop with two or more columns has as many values as columns. Read as
            # headers, the first such row ended the table and every row of it was lost without a word
            head = line.startswith(("data_", "loop_")) and not (
                in_loop and len(cols) >= 2 and len(_fields(line)) == len(cols))
            if head and line.startswith("data_"):
                flush()
                name, cols, loop, pairs, in_loop = line[5:], [], None, {}, False
                nblock += 1
            elif head:
                in_loop, cols, loop = True, [], None
                nloop += 1
            elif line.startswith("_"):
                f = _fields(line)
                if in_loop and _is_row(f, cols):    # a row whose first value is a file name beginning with "_": read
                    if loop is None:                # as a tag it ended the loop, and every row of the table was lost
                        loop = _Loop((nblock, nloop), cols, keep)
                    loop.add(f)
                elif in_loop and loop is None:      # a loop's column ("_rlnImageName #1")
                    cols.append(f[0][1:])
                else:                               # "_rlnFinalResolution 3.2": a pair, not a column
                    in_loop = False
                    pairs[f[0][1:]] = f[1] if len(f) > 1 else ""
            elif in_loop:
                if loop is None:
                    loop = _Loop((nblock, nloop), cols, keep)
                loop.add(_fields(line))
    flush()
    return blocks


def header_comments(path: str) -> list[str]:
    """The comment lines of a STAR file before its first data_ block, without the "#" and the version line."""
    from . import pathmap
    for enc in (_ENCODING, _FALLBACK):
        out = []
        try:
            with open(pathmap.native(path), encoding=enc) as fh:
                for raw in fh:
                    line = raw.strip()
                    if line.startswith("data_"):
                        break
                    if line.startswith("#") and not line.startswith("# version"):
                        out.append(line[1:].strip())
            break
        except UnicodeDecodeError:
            if enc == _FALLBACK:
                raise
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
    if v and not any(ch in _WS for ch in v) and not v.startswith(_RESERVED):
        return v
    for q in ('"', "'"):                             # (one at v's end is followed by the closing quote: it holds)
        if not re.search(re.escape(q) + r"[ \t\n\r\x0b\x0c]", v):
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
                elif pd.api.types.is_extension_array_dtype(out[c].dtype) and out[c].isna().any():
                    # a nullable column (Int64, boolean) with <NA>: to_csv left the field empty and the row was left
                    # out on reading; written as None among numbers / words is below ("nan" / "None")
                    if pd.api.types.is_integer_dtype(out[c].dtype):     # (as text: through float, an id past 2^53
                        ok = out[c].notna().to_numpy()                  # was written as its neighbour)
                        out[c] = pd.Series([str(int(x)) if k else "nan" for x, k in zip(out[c].to_numpy(object), ok)],
                                           index=out.index, dtype=object)
                    else:
                        out[c] = out[c].astype(object).where(
                            out[c].notna().to_numpy(), "None" if pd.api.types.is_bool_dtype(out[c].dtype) else None)
                if out[c].dtype == object:                  # so a missing value is written too, never an empty field)
                    e = out[c].eq("").to_numpy(dtype=bool, na_value=False)   # an empty string: written "" (to_csv leaves
                    if e.any():                             # the field empty, which shifts every later value of the row)
                        out[c] = out[c].where(~e, _EMPTY)
                        empty = True
                    # (a reserved start, or a double quote: to_csv would double it; string values only - an object
                    # column may hold numbers)
                    # ... or a tab / page break: to_csv quotes a value for a space only, and the reader split it)
                    m = np.fromiter((isinstance(x, str) and (x.startswith(_RESERVED) or '"' in x or "\t" in x
                                                             or "\x0b" in x or "\x0c" in x) for x in out[c]),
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
