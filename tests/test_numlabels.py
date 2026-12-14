# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The job page's Numbers card (web/dash.js numRows): every summary key a job writes has a plain-language name in
NUMLABEL ('Name' or ['Name', 'unit'], null = not shown), never the raw key turned into words by human() ("Host peak rss
(GB)", "Polish pad"). Reads dash.js as text; no browser, no GPU.

tests/data/summary_keys.txt holds the scalar summary keys found in real projects, one per line. To refresh it, add the
keys of more projects (then name the new ones in NUMLABEL):

    python - PROJECT_ROOT [PROJECT_ROOT ...] <<'EOF'
    import glob, json, sys
    p = "tests/data/summary_keys.txt"
    keys = set(open(p).read().split())
    for root in sys.argv[1:]:
        for f in glob.glob(f"{root}/jobs/*/summary.json"):
            d = json.load(open(f))
            keys |= {k for k, v in d.items() if v is not None and not isinstance(v, (dict, list))}
    open(p, "w").write("\\n".join(sorted(keys)) + "\\n")
    EOF
"""
import re
from pathlib import Path

ROOT = Path(__file__).parents[1]
_STR = r"'(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\""
_ENTRY = re.compile(r"(%s|[A-Za-z_$][\w$]*)\s*:\s*(null|%s|\[\s*(?:%s)\s*,\s*(?:%s)\s*\])\s*,?" % (_STR, _STR, _STR, _STR))


def _unquote(s):
    return s[1:-1].replace("\\'", "'").replace('\\"', '"') if s[:1] in "'\"" else s


def _source():
    return (ROOT / "celeris/web/dash.js").read_text(encoding="utf-8")


def _numlabel():
    """NUMLABEL as {key: None | name | [name, unit]}; fails on anything in the object that is not such an entry."""
    src = _source()
    a = src.index("const NUMLABEL = {") + len("const NUMLABEL = {")
    body = re.sub(r"//[^\n]*", "", src[a:src.index("\n};", a)])
    out = {}
    for m in _ENTRY.finditer(body):
        k, v = _unquote(m.group(1)), m.group(2)
        assert k not in out, f"NUMLABEL lists {k} twice"
        out[k] = None if v == "null" else [_unquote(x) for x in re.findall(_STR, v)] if v.startswith("[") else _unquote(v)
    rest = _ENTRY.sub("", body).strip()
    assert not rest, f"NUMLABEL holds something this test cannot read: {rest[:120]!r}"
    return out


def _human(k):
    """dash.js human(k), from its own replace chain: the name a key gets without an entry."""
    src = _source()
    a = src.index("function human(k) {")
    fn = src[a:src.index("\n}", a)]
    for pat, rep in re.findall(r"\.replace\(/([^/]+)/g?, '([^']*)'\)", fn):
        k = re.sub(pat, rep, k)
    return k[:1].upper() + k[1:]


def _keys():
    return [k for k in (ROOT / "tests/data/summary_keys.txt").read_text(encoding="utf-8").split() if k]


def test_human_matches_dash_js():
    assert _human("host_peak_rss_gb") == "Host peak rss (GB)"
    assert _human("delta_median_a") == "Delta median (Å)"


def test_every_summary_key_has_a_name():
    lab = _numlabel()
    missing = [k for k in _keys() if k not in lab and not re.fullmatch(r"subset_\d+", k)]     # (numLabel: "Subset N")
    assert not missing, f"summary keys without a NUMLABEL entry (name them, or null when not shown): {missing}"


def test_names_are_plain():
    bad = []
    for k, v in _numlabel().items():
        if v is None:
            continue
        name = v[0] if isinstance(v, list) else v
        assert isinstance(name, str) and name.strip(), k
        if "_" in name:
            bad.append(f"{k}: {name!r} holds an underscore")
        elif "_" in k and name == _human(k):
            bad.append(f"{k}: {name!r} is only the key in words")
    assert not bad, "raw NUMLABEL names:\n" + "\n".join(bad)
