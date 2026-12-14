# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The model editing page's trace (modelval.trace_dict + ZoneEngine.trace's per-residue numbers) sent as a change
against the last one the page got, not whole: a building edit on a ribosome (148k atoms) sent 8.3 MB of JSON for a few
hundred atoms changed.

A delta names the trace it applies to (`base`: that trace's `serial`) and gives the new one's serial; the page applies it
(web/tracedelta.js, the same rules as `apply` here) and asks for the whole trace (op "trace") when its trace is another.
Every list of the trace is changed the same way: the old list with its index values shifted (atom or residue numbers
after the edit's splice), rows [p, p + del) replaced by `ins`, then single values put in at `at` (`val`):

    lists = {name: {p, del, ins, w (values per row), sh: [from, by] or null, at, val}}   name: "xyz" or "residues.phi"
    set   = {name: value}                                                                  everything else, whole

Per-atom lists (xyz, element, res) and per-residue lists (residues.*) are spliced at the edit's atoms / residues (found
by atom and residue identity: the first and last that differ) with the moved atoms' values put in one by one; the
index lists (ca, bonds, na_atoms, na_names) by their common head and tail after the shift. `delta` checks its result
(`apply(base, d) == new`, every list) and gives None when it is not the new trace or not smaller: the whole trace then."""
from __future__ import annotations

import numpy as np

ATOM_ROWS = {"xyz": 3, "element": 1, "res": 1}            # one row per atom (res: a residue number, shifted)
INDEX_LISTS = {"ca": 1, "bonds": 2, "na_atoms": 1, "na_names": 1}   # head / tail (atom numbers shifted except na_names)
MAX_SHARE = 0.5                                           # a delta larger than this share of the whole: the whole


def _arr(v):
    """A trace list as an array: numbers as float / int, strings as str, anything with None or nested as objects."""
    if not len(v):
        return np.zeros(0, object)
    try:
        a = np.asarray(v)
    except ValueError:
        a = None
    if a is None or a.dtype == object or a.ndim != 1:
        a = np.empty(len(v), object)
        for i, x in enumerate(v):                          # (one by one: tuples and lists stay values)
            a[i] = x
    return a


def _plain(a, b) -> bool:
    """Both arrays of numbers, or both of strings (compared and joined by numpy)."""
    ka, kb = a.dtype.kind, b.dtype.kind
    return a.dtype != object and b.dtype != object and (ka == kb or (ka in "iuf" and kb in "iuf"))


def _neq(a, b) -> np.ndarray:
    """Element-wise a != b (equal-length arrays; objects compared as Python values)."""
    if a.dtype == object or b.dtype == object:
        return np.fromiter((x != y for x, y in zip(a.tolist(), b.tolist())), bool, len(a))
    if not _plain(a, b):
        return np.ones(len(a), bool)
    return a != b


def _shift(a: np.ndarray, sh) -> np.ndarray:
    if sh is None or not len(a) or not sh[1]:
        return a
    a = a.copy()
    a[a >= sh[0]] += sh[1]
    return a


def _splice(o, n) -> tuple[int, int]:
    """(p, s): the common head and tail of two identity arrays, or of two lists of them (fields; p + s <= the shorter
    length)."""
    O, N = (o, n) if isinstance(o, list) else ([o], [n])
    lo, ln = len(O[0]), len(N[0])
    m = min(lo, ln)

    def first(f):
        bad = np.zeros(f, bool)
        for x, y in zip(O, N):
            bad |= f_(x, y, f)
        d = np.flatnonzero(bad)
        return int(d[0]) if len(d) else f

    f_ = lambda x, y, f: x[:f] != y[:f]                    # noqa: E731
    p = first(m)
    k = m - p
    if not k:
        return p, 0
    f_ = lambda x, y, f: x[len(x) - f:][::-1] != y[len(y) - f:][::-1]   # noqa: E731
    return p, first(k)


def _rows(o: np.ndarray, n: np.ndarray, w: int, sh, p: int, do: int, dn: int, sparse: bool):
    """One list's change: rows [p, p + do) of the shifted old list replaced by the new list's [p, p + dn), then the values
    that still differ (sparse; None when they are not few)."""
    if not len(o):
        o = o.astype(n.dtype)
    o = _shift(o, sh)
    ins = n[p * w:(p + dn) * w]
    if _plain(o, n):
        e = np.concatenate([o[:p * w], ins, o[(p + do) * w:]])
    else:
        e = np.empty(len(o) - (do - dn) * w, object)
        e[:p * w] = o[:p * w].tolist()
        e[p * w:(p + dn) * w] = ins.tolist()
        e[(p + dn) * w:] = o[(p + do) * w:].tolist()
    if len(e) != len(n):
        return None
    at = np.flatnonzero(_neq(e, n)) if sparse else np.zeros(0, np.int64)
    if not sparse and len(np.flatnonzero(_neq(e, n))):
        return None
    return dict(p=p, ins=ins.tolist(), at=at.tolist(), val=n[at].tolist(), w=w, sh=sh, **{"del": do})


def _head_tail(o: np.ndarray, n: np.ndarray, w: int, sh):
    """An index list's change: its common head and tail rows (after the shift) kept, the middle replaced."""
    if not len(o):
        o = o.astype(n.dtype)
    o = _shift(o, sh)
    if len(o) % w or len(n) % w:
        return None
    if not len(o) and not len(n):
        return dict(p=0, ins=[], at=[], val=[], w=w, sh=sh, **{"del": 0})
    a, b = o.reshape(-1, w) if w > 1 else o, n.reshape(-1, w) if w > 1 else n
    if w > 1 and (a.dtype == object or b.dtype == object):   # (rows of objects: as tuples)
        a, b = _arr([tuple(r) for r in a.tolist()]), _arr([tuple(r) for r in b.tolist()])
    elif w > 1:                                            # (rows compared whole)
        a = np.ascontiguousarray(a).view([("", a.dtype)] * w).reshape(-1)
        b = np.ascontiguousarray(b).view([("", b.dtype)] * w).reshape(-1)
    if a.dtype != b.dtype and not _plain(a, b):
        return None
    p, s = _splice(a, b)
    do, dn = len(a) - p - s, len(b) - p - s
    return dict(p=p, ins=n[p * w:(p + dn) * w].tolist(), at=[], val=[], w=w, sh=sh, **{"del": do})


def _lists(t: dict):
    """(name, list) of every list in the trace, residues.* included; the rest (scalars, origin) apart."""
    L, S = {}, {}
    for k, v in t.items():
        if k == "residues" and isinstance(v, dict):
            for kk, vv in v.items():
                (L if isinstance(vv, list) else S)["residues." + kk] = vv
        elif isinstance(v, list) and k != "origin":
            L[k] = v
        else:
            S[k] = v
    return L, S


class Base:
    """A trace sent to the page, kept to make the next delta: its lists as arrays, its atoms' identities."""

    def __init__(self, t: dict, ids):
        self.t = t
        self.serial = t.get("serial")
        self.ids = [np.asarray(f) for f in ids] if isinstance(ids, (list, tuple)) else [np.asarray(ids)]
        L, S = _lists(t)
        self.L = {k: _arr(v) for k, v in L.items()}
        self.S = S


def delta(b: Base, new: Base) -> dict | None:
    """The change from trace b to trace new (both Base), or None (send the whole trace)."""
    if b is None or b.serial is None:
        return None
    n_o, n_n = len(b.ids[0]), len(new.ids[0])
    if n_o != len(b.L.get("res", ())) or n_n != len(new.L.get("res", ())):
        return None
    p, s = _splice(b.ids, new.ids)
    ap, ado, adn = p, n_o - p - s, n_n - p - s
    ko, kn = b.L.get("residues.key"), new.L.get("residues.key")
    if ko is None or kn is None:
        return None
    rp, rs = _splice(ko.astype(str), kn.astype(str))
    rdo, rdn = len(ko) - rp - rs, len(kn) - rp - rs
    a_sh, r_sh = [ap + ado, adn - ado], [rp + rdo, rdn - rdo]
    out, size, whole = {}, 0, {}
    for k, vn in new.L.items():
        vo = b.L.get(k)
        if vo is None:                                     # (a list the page's trace has not: whole - residues.q once the
            whole[k] = new.t["residues"][k[9:]] if k.startswith("residues.") else new.t[k]   # problems list exists)
            size += len(vn)
            continue
        if k in ATOM_ROWS:
            d = _rows(vo, vn, ATOM_ROWS[k], r_sh if k == "res" else None, ap, ado, adn, True)
        elif k in INDEX_LISTS:
            d = _head_tail(vo, vn, INDEX_LISTS[k], None if k == "na_names" else a_sh)
        elif k.startswith("residues.") and len(vo) == len(ko) and len(vn) == len(kn):
            d = _rows(vo, vn, 1, None, rp, rdo, rdn, True)
        else:
            d = _head_tail(vo, vn, 1, None)
        if d is None:
            return None
        sh = d["sh"]
        shifted = sh is not None and sh[1] and vo.dtype.kind in "iu" and bool((vo >= sh[0]).any())
        if not d["del"] and not d["ins"] and not d["at"] and not shifted:
            continue
        out[k] = d
        size += len(d["ins"]) + 2 * len(d["at"])
    total = sum(len(v) for v in new.L.values())
    if total and size > MAX_SHARE * total:
        return None
    gone = [k for k in b.L if k not in new.L]
    d = dict(base=b.serial, lists=out, set=dict(new.S, **whole), drop=gone)
    if not same(apply(b.t, d), new.t):                    # (exact: the page gets this trace or the whole one)
        return None
    return d


def apply(t: dict, d: dict) -> dict:
    """Trace t changed by delta d (a new dict; t is not changed). web/tracedelta.js is this function."""
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in t.items()}
    for name, q in d["lists"].items():
        parent, key = (out["residues"], name[9:]) if name.startswith("residues.") else (out, name)
        old = parent[key]
        w, p, do, sh = q["w"], q["p"], q["del"], q.get("sh")
        if sh is not None and sh[1]:
            f, by = sh
            old = [v + by if v >= f else v for v in old]
        new = old[:p * w] + list(q["ins"]) + old[(p + do) * w:]
        for i, v in zip(q["at"], q["val"]):
            new[i] = v
        parent[key] = new
    for name in d.get("drop", ()):
        if name.startswith("residues."):
            out["residues"].pop(name[9:], None)
        else:
            out.pop(name, None)
    for k, v in d["set"].items():
        if k.startswith("residues."):
            out["residues"][k[9:]] = v
        else:
            out[k] = v
    return out


def same(a: dict, b: dict) -> bool:
    """Two traces equal, list for list (a None where the other has None; floats compared exactly)."""
    La, Sa = _lists(a)
    Lb, Sb = _lists(b)
    if set(La) != set(Lb) or Sa != Sb:
        return False
    for k, va in La.items():
        vb = Lb[k]
        if len(va) != len(vb):
            return False
        x, y = _arr(va), _arr(vb)
        if len(x) and _neq(x, y).any():
            return False
    return True
