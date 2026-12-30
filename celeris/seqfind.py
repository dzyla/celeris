# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Structures for a sequence (the sample's "Find structures", Model from sequence): predicted models of the AlphaFold
Protein Structure Database (Jumper et al. 2021; Varadi et al. 2022, 2024) and, as alternatives, deposited PDB entries,
each with its identity to and coverage of the sequence. Network calls only on the user's click (or a job they start),
with the generic User-Agent of sample.py; answers cached in the project's models/metadata/.

    hits = find_structures(seq, uniprot="P00722", email="", cache=dir)     # [{id, kind, identity, coverage, ...}]
    paths = afdb_files("AF-P00722-F1", dir)                                 # {cif, pae, record}
    a = align(query, target)        # BLOSUM62, affine gaps, free end gaps: pairs, identity, coverage

How a sequence is matched, in order (each hit says which in `source`):
  1. exact: the AlphaFold DB's sequence lookup by the MD5 checksum of the sequence (/api/sequence/summary): models of
     identical UniProt sequences (identity 1, coverage 1);
  2. the UniProt accession the component (or its FASTA header) names: that accession's AlphaFold DB model, aligned;
  3. similar sequences: the RCSB sequence search (MMseqs2, Steinegger & Söding 2017; Rose et al. 2021) over the
     computed structure models the RCSB holds (AlphaFold DB models of model-organism proteomes and Swiss-Prot, Burley et
     al. 2023), no account needed; and, when an e-mail address is given (the EMBL-EBI Job Dispatcher requires one,
     Madeira et al. 2024), NCBI BLAST+ (Camacho et al. 2009) against the whole AlphaFold DB (database "afdb");
  4. each candidate's AlphaFold DB record (its UniProt sequence) aligned to the query here (`align`: BLOSUM62,
     Henikoff & Henikoff 1992; affine gaps by Gotoh 1982, open 11 / extend 1 as BLAST's defaults) for the identity
     (identical / aligned residues) and the coverage (aligned / query residues) every hit reports;
  5. optionally (pdb=True) deposited entries containing the sequence (RCSB sequence search over experimental
     structures), as PDB <entry>.<chain>.

Terms: AlphaFold DB predictions are released under CC-BY 4.0 (https://creativecommons.org/licenses/by/4.0/); the
models Celeris writes from them say so in their headers (LICENSE_NOTE). UniProt data are CC-BY 4.0; the EBI services'
terms of use (https://www.ebi.ac.uk/about/terms-of-use) ask for a real e-mail address and at most 30 jobs at once:
BLAST jobs are run one at a time here and polled every POLL_S seconds.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.parse

import numpy as np

from . import pathmap
from . import netssl
from . import sample as sm

AFDB_SEQUENCE = "https://alphafold.ebi.ac.uk/api/sequence/summary?id={md5}&type=md5"
AFDB_ENTRY = "https://alphafold.ebi.ac.uk/entry/{id}"
RCSB_SEARCH = "https://search.rcsb.org/rcsbsearch/v2/query"
RCSB_ENTITY = "https://data.rcsb.org/rest/v1/core/polymer_entity/{entry}/{entity}"
EBI_BLAST = "https://www.ebi.ac.uk/Tools/services/rest/ncbiblast"
POLL_S = 5.0                 # EBI Job Dispatcher status polls (its guidelines: not more often than every few seconds)
BLAST_TIMEOUT_S = 900.0
LICENSE_NOTE = ("Contains AlphaFold DB predictions (https://alphafold.ebi.ac.uk; Jumper et al. 2021, Nature 596:583; "
                "Varadi et al. 2024, Nucleic Acids Res 52:D368), licensed CC-BY 4.0 "
                "(https://creativecommons.org/licenses/by/4.0/); placed, trimmed and changed by Celeris")


def md5(seq: str) -> str:
    return hashlib.md5(sm.clean_sequence(seq).encode()).hexdigest()


# ------------------------------------------------------------------------------------------------- HTTP
def post_json(url: str, body, cache: str | None = None, timeout: float = 60.0, form: bool = False, raw: bool = False):
    """POST (JSON body, or form-encoded with form=True) to a public endpoint with the generic User-Agent; the answer
    cached by URL + body in `cache` (a second identical search reads the file). raw: the text, not JSON."""
    import urllib.request
    data = urllib.parse.urlencode(body).encode() if form else json.dumps(body).encode()
    key = hashlib.sha1(url.encode() + data).hexdigest()[:16]
    path = os.path.join(cache, key + (".txt" if raw else ".json")) if cache else None
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return f.read() if raw else json.load(f)
    hdr = {"User-Agent": sm.USER_AGENT, "Accept": "text/plain" if raw else "application/json",
           "Content-Type": "application/x-www-form-urlencoded" if form else "application/json"}
    req = urllib.request.Request(url, data=data, headers=hdr)
    with netssl.urlopen(req, timeout=timeout) as r:
        txt = r.read().decode()
    out = txt if raw else (json.loads(txt) if txt.strip() else {})
    if path:
        os.makedirs(cache, exist_ok=True)
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(txt if raw or txt.strip() else "{}")   # (an empty answer: RCSB's 204 for no hits)
        pathmap.replace(tmp, path)
    return out


def get_text(url: str, timeout: float = 60.0) -> str:
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": sm.USER_AGENT})
    with netssl.urlopen(req, timeout=timeout) as r:
        return r.read().decode()


def _gunzip(data: bytes) -> bytes:
    """A body that is gzip without Content-Encoding (AlphaFold DB's newer AF-<number> entries: .cif served gzipped)."""
    import gzip
    return gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data


def get_bytes(url: str, timeout: float = 120.0) -> bytes:
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": sm.USER_AGENT})
    with netssl.urlopen(req, timeout=timeout) as r:
        return r.read()


# ------------------------------------------------------------------------------------------------- alignment
_AA = "ARNDCQEGHILKMFPSTWYVBZX"
_B62 = """
 4 -1 -2 -2  0 -1 -1  0 -2 -1 -1 -1 -1 -2 -1  1  0 -3 -2  0 -2 -1  0
-1  5  0 -2 -3  1  0 -2  0 -3 -2  2 -1 -3 -2 -1 -1 -3 -2 -3 -1  0 -1
-2  0  6  1 -3  0  0  0  1 -3 -3  0 -2 -3 -2  1  0 -4 -2 -3  3  0 -1
-2 -2  1  6 -3  0  2 -1 -1 -3 -4 -1 -3 -3 -1  0 -1 -4 -3 -3  4  1 -1
 0 -3 -3 -3  9 -3 -4 -3 -3 -1 -1 -3 -1 -2 -3 -1 -1 -2 -2 -1 -3 -3 -2
-1  1  0  0 -3  5  2 -2  0 -3 -2  1  0 -3 -1  0 -1 -2 -1 -2  0  3 -1
-1  0  0  2 -4  2  5 -2  0 -3 -3  1 -2 -3 -1  0 -1 -3 -2 -2  1  4 -1
 0 -2  0 -1 -3 -2 -2  6 -2 -4 -4 -2 -3 -3 -2  0 -2 -2 -3 -3 -1 -2 -1
-2  0  1 -1 -3  0  0 -2  8 -3 -3 -1 -2 -1 -2 -1 -2 -2  2 -3  0  0 -1
-1 -3 -3 -3 -1 -3 -3 -4 -3  4  2 -3  1  0 -3 -2 -1 -3 -1  3 -3 -3 -1
-1 -2 -3 -4 -1 -2 -3 -4 -3  2  4 -2  2  0 -3 -2 -1 -2 -1  1 -4 -3 -1
-1  2  0 -1 -3  1  1 -2 -1 -3 -2  5 -1 -3 -1  0 -1 -3 -2 -2  0  1 -1
-1 -1 -2 -3 -1  0 -2 -3 -2  1  2 -1  5  0 -2 -1 -1 -1 -1  1 -3 -1 -1
-2 -3 -3 -3 -2 -3 -3 -3 -1  0  0 -3  0  6 -4 -2 -2  1  3 -1 -3 -3 -1
-1 -2 -2 -1 -3 -1 -1 -2 -2 -3 -3 -1 -2 -4  7 -1 -1 -4 -3 -2 -2 -1 -2
 1 -1  1  0 -1  0  0  0 -1 -2 -2  0 -1 -2 -1  4  1 -3 -2 -2  0  0  0
 0 -1  0 -1 -1 -1 -1 -2 -2 -1 -1 -1 -1 -2 -1  1  5 -2 -2  0 -1 -1  0
-3 -3 -4 -4 -2 -2 -3 -2 -2 -3 -2 -3 -1  1 -4 -3 -2 11  2 -3 -4 -3 -2
-2 -2 -2 -3 -2 -1 -2 -3  2 -1 -1 -2 -1  3 -3 -2 -2  2  7 -1 -3 -2 -1
 0 -3 -3 -3 -1 -2 -2 -3 -3  3  1 -2  1 -1 -2 -2  0 -3 -1  4 -3 -2 -1
-2 -1  3  4 -3  0  1 -1  0 -3 -4  0 -3 -3 -2  0 -1 -4 -3 -3  4  1 -1
-1  0  0  1 -3  3  4 -2  0 -3 -3  1 -1 -3 -1  0 -1 -3 -2 -2  1  4 -1
 0 -1 -1 -1 -2 -1 -1 -1 -1 -1 -1 -1 -1 -1 -2  0  0 -2 -1 -1 -1 -1 -1"""
BLOSUM62 = np.array([[int(x) for x in ln.split()] for ln in _B62.strip().splitlines()], np.float32)
GAP_OPEN, GAP_EXTEND = 11.0, 1.0


def _codes(s: str) -> np.ndarray:
    idx = {c: i for i, c in enumerate(_AA)}
    x = idx["X"]
    return np.array([idx.get(c, x) for c in s.upper()], np.int64)


def align(query: str, target: str, gap_open: float = GAP_OPEN, gap_extend: float = GAP_EXTEND) -> dict:
    """Overlap alignment of two protein sequences (BLOSUM62; a gap of length L costs open + (L - 1) extend; gaps at
    either end are free, so a fragment of one aligns into the other): {qi, ti (0-based aligned pairs), identity
    (identical / aligned pairs), coverage (aligned pairs / query length), aligned, identical, score}. Row by row in
    numpy (Gotoh's recursion; the horizontal gap from a running maximum, exact for open >= extend)."""
    q, t = sm.clean_sequence(query), sm.clean_sequence(target)
    n, m = len(q), len(t)
    if not n or not m:
        return dict(qi=np.zeros(0, int), ti=np.zeros(0, int), identity=0.0, coverage=0.0, aligned=0, identical=0,
                    score=0.0)
    o, e = float(gap_open), float(gap_extend)
    S = BLOSUM62[_codes(q)][:, _codes(t)]                  # (n, m)
    NEG = -1e9
    Hp = np.zeros(m + 1, np.float32)                      # H of the row before (free leading gaps: 0)
    Fp = np.full(m + 1, NEG, np.float32)
    ptr = np.zeros((n + 1, m + 1), np.int8)               # 0 diagonal, 1 F (q residue against a gap), 2 E (t residue)
    extF = np.zeros((n + 1, m + 1), bool)
    extE = np.zeros((n + 1, m + 1), bool)
    jj = np.arange(m + 1, dtype=np.float32)
    last_col = np.zeros(n + 1, np.float32)
    for i in range(1, n + 1):
        F = np.maximum(Hp - o, Fp - e)
        extF[i] = (Fp - e) >= (Hp - o)
        D = np.full(m + 1, NEG, np.float32)
        D[1:] = Hp[:-1] + S[i - 1]
        G = np.maximum(D, F)
        G[0] = 0.0                                        # free leading gap in t
        # E[j] = max_{k<j} G[k] - o - e (j - 1 - k)
        acc = np.maximum.accumulate(G + e * jj)
        E = np.full(m + 1, NEG, np.float32)
        E[1:] = acc[:-1] - o - e * (jj[1:] - 1)
        H = np.maximum(G, E)
        H[0] = 0.0
        p = np.where(D >= F, 0, 1).astype(np.int8)
        p = np.where(E > np.maximum(D, F), 2, p)
        p[0] = 0
        ptr[i] = p
        extE[i, 1:] = (E[:-1] - e) >= (H[:-1] - o)
        Hp, Fp = H, F
        last_col[i] = H[m]
    # the best end: the last row or the last column (free trailing gaps)
    jr = int(np.argmax(Hp))
    ic = int(np.argmax(last_col))
    i, j = (n, jr) if Hp[jr] >= last_col[ic] else (ic, m)
    score = float(max(Hp[jr], last_col[ic]))
    qi, ti, state = [], [], "H"
    while i > 0 and j > 0:
        if state == "H":
            k = ptr[i, j]
            if k == 0:
                qi.append(i - 1)
                ti.append(j - 1)
                i, j = i - 1, j - 1
                continue
            state = "F" if k == 1 else "E"
        if state == "F":
            ext = extF[i, j]
            i -= 1
            state = "F" if ext else "H"
        else:
            ext = extE[i, j]
            j -= 1
            state = "E" if ext else "H"
    qi, ti = np.array(qi[::-1], int), np.array(ti[::-1], int)
    same = int(sum(q[a] == t[b] for a, b in zip(qi, ti)))
    return dict(qi=qi, ti=ti, identity=round(same / len(qi), 4) if len(qi) else 0.0,
                coverage=round(len(qi) / n, 4), aligned=int(len(qi)), identical=same, score=score)


# ------------------------------------------------------------------------------------------------- AlphaFold DB
def af_id(x: str) -> str:
    """AF-<accession>-F<n> from an AlphaFold DB id, a UniProt accession or an RCSB computed-model id (AF_AFP00722F1);
    an isoform's model keeps its isoform (AF-P04637-2-F1, from P04637-2), and the database's ids without an accession
    (AF-0000000365840314: models added in 2025, e.g. SARS-CoV-2 spike P0DTC2) are kept as they are."""
    s = str(x or "").strip().upper()
    m = re.fullmatch(r"AF_AF([A-Z0-9]{6,10})F(\d+)(?:_\d+)?", s)
    if m:
        return f"AF-{m.group(1)}-F{m.group(2)}"
    m = re.fullmatch(r"(?:AFDB:)?AF-([A-Z0-9]{6,10}(?:-\d+)?)-F(\d+)(?:-MODEL_V\d+)?", s)
    if m:
        return f"AF-{m.group(1)}-F{m.group(2)}"
    m = re.fullmatch(r"(?:AFDB:)?AF-(\d{8,})(?:-MODEL_V\d+)?", s)
    if m:
        return f"AF-{m.group(1)}"
    m = re.fullmatch(r"([A-Z0-9]{6,10}(?:-\d+)?)", s)
    return f"AF-{m.group(1)}-F1" if m else ""


def afdb_record(x: str, get=None, cache=None) -> dict:
    """The AlphaFold DB's record of a prediction (by AF id or accession): entryId, uniprotSequence, cifUrl, paeDocUrl,
    globalMetricValue (mean pLDDT), uniprotDescription, organismScientificName, latestVersion."""
    get = get or sm.get_json
    a = af_id(x)
    if not a:
        raise ValueError(f"{x!r}: not an AlphaFold DB id or UniProt accession")
    p = a.split("-")
    acc = a if len(p) == 2 else "-".join(p[1:-1])     # the API takes an accession (isoform too) or the model's id
    try:
        d = get(sm.ALPHAFOLD_API.format(acc=acc), cache)
        rows = [r for r in (d if isinstance(d, list) else [d]) if r]
    except Exception:                                   # noqa: BLE001 - an isoform falls back to its canonical entry
        rows = []
        if not re.search(r"-\d+$", acc):
            raise
    if not rows and re.search(r"-\d+$", acc):         # most isoforms have no model: the canonical accession's
        base = re.sub(r"-\d+$", "", acc)
        rec = afdb_record(f"AF-{base}-F{p[-1][1:] or 1}" if len(p) > 2 else base, get, cache)
        return dict(rec, isoform_of=acc)
    hit = next((r for r in rows if str(r.get("entryId", r.get("modelEntityId", ""))).upper() == a), rows[0] if rows else None)
    if not hit:
        raise ValueError(f"{a}: no prediction in the AlphaFold DB")
    return hit


def _hit_af(rec: dict, query: str, source: str) -> dict:
    seq = rec.get("uniprotSequence") or rec.get("sequence") or ""
    a = align(query, seq) if seq else dict(identity=0.0, coverage=0.0, aligned=0)
    return dict(id=af_id(rec.get("entryId") or rec.get("modelEntityId") or rec.get("uniprotAccession")), kind="alphafold",
                source=source, identity=a["identity"], coverage=a["coverage"], aligned=a["aligned"], length=len(seq),
                title=str(rec.get("uniprotDescription") or ""), organism=str(rec.get("organismScientificName") or ""),
                accession=str(rec.get("uniprotAccession") or ""), plddt=rec.get("globalMetricValue"))


def afdb_exact(seq: str, get=None, cache=None) -> list:
    """AlphaFold DB models of sequences identical to seq (the database's lookup by MD5): [AF ids]."""
    get = get or sm.get_json
    try:
        d = get(AFDB_SEQUENCE.format(md5=md5(seq)), cache)
    except Exception as e:                              # noqa: BLE001 - 404: no identical sequence
        if "404" in str(e):
            return []
        raise
    out = []
    for s in (d or {}).get("structures") or []:
        x = af_id((s.get("summary") or {}).get("model_identifier", ""))
        if x and x not in out:
            out.append(x)
    return out


def rcsb_similar(seq: str, computed: bool = True, rows: int = 10, identity: float = 0.3, post=None, cache=None) -> list:
    """The RCSB sequence search (MMseqs2): polymer entities similar to seq - computed models (AF ids) or deposited
    entries ("6CVM_1"), best first."""
    post = post or post_json
    q = {"query": {"type": "terminal", "service": "sequence",
                   "parameters": {"evalue_cutoff": 1e-3, "identity_cutoff": float(identity), "sequence_type": "protein",
                                  "value": sm.clean_sequence(seq)}},
         "return_type": "polymer_entity",
         "request_options": {"results_content_type": ["computational" if computed else "experimental"],
                             "paginate": {"start": 0, "rows": int(rows)}, "scoring_strategy": "sequence"}}
    d = post(RCSB_SEARCH, q, cache)
    ids = [str(r.get("identifier", "")) for r in (d or {}).get("result_set") or []]
    return [af_id(x) for x in ids if af_id(x)] if computed else [x for x in ids if re.fullmatch(r"[0-9][A-Z0-9]{3}_\d+", x)]


def ebi_blast(seq: str, email: str, database: str = "afdb", hits: int = 10, post=None, get_txt=None, get=None,
              cache=None, sleep=time.sleep, log=print) -> list:
    """NCBI BLAST+ (blastp) at the EMBL-EBI Job Dispatcher against `database` (afdb: the AlphaFold DB; uniprotkb):
    the hits' ids (AF ids for afdb, accessions otherwise), best first. Needs the user's e-mail address (the service's
    terms); one job, polled every POLL_S s, the result cached by the query."""
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", str(email or "").strip()):
        raise ValueError("the EBI BLAST search needs your e-mail address (the EMBL-EBI terms of use): give email")
    post = post or post_json
    get_txt = get_txt or get_text
    get = get or sm.get_json
    key = hashlib.sha1(f"{database}:{hits}:{sm.clean_sequence(seq)}".encode()).hexdigest()[:16]
    path = os.path.join(cache, f"blast_{key}.json") if cache else None
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            res = json.load(f)
    else:
        jid = post(f"{EBI_BLAST}/run", dict(email=email.strip(), program="blastp", stype="protein", database=database,
                                            sequence=sm.clean_sequence(seq), alignments=hits, scores=hits,
                                            exp="1e-3"), None, form=True, raw=True).strip()
        log(f"[seqfind] EBI BLAST job {jid} ({database})")
        t0 = time.time()
        while True:
            st = get_txt(f"{EBI_BLAST}/status/{jid}").strip()
            if st == "FINISHED":
                break
            if st in ("ERROR", "FAILURE", "NOT_FOUND"):
                raise ValueError(f"EBI BLAST job {jid}: {st}")
            if time.time() - t0 > BLAST_TIMEOUT_S:
                raise TimeoutError(f"EBI BLAST job {jid} not finished after {BLAST_TIMEOUT_S:.0f} s")
            sleep(POLL_S)
        res = get(f"{EBI_BLAST}/result/{jid}/json", None)
        if path:
            os.makedirs(cache, exist_ok=True)
            from .project import put_json     # (a cache another request reads: never a part)
            put_json(path, res)
    out = []
    for h in (res or {}).get("hits") or []:
        raw = " ".join(str(h.get(k, "")) for k in ("hit_acc", "hit_id", "hit_desc"))
        x = af_id(next((t for t in re.findall(r"AF[-_][A-Z0-9-_]+", raw.upper())), "")) if "AF" in raw.upper() else ""
        x = x or (af_id(h.get("hit_acc", "")) if database == "afdb" else str(h.get("hit_acc", "")))
        if x and x not in out:
            out.append(x)
    return out


def pdb_hit(entity: str, query: str, get=None, cache=None) -> dict:
    """A deposited entity ("6CVM_1") as a hit: its first chain, aligned to the query."""
    get = get or sm.get_json
    entry, ent = entity.split("_")
    p = get(RCSB_ENTITY.format(entry=entry, entity=ent), cache)
    ci = p.get("rcsb_polymer_entity_container_identifiers") or {}
    ch = (ci.get("auth_asym_ids") or ci.get("asym_ids") or ["A"])[0]
    seq = (p.get("entity_poly") or {}).get("pdbx_seq_one_letter_code_can") or ""
    a = align(query, seq)
    org = [o.get("scientific_name") for o in p.get("rcsb_entity_source_organism") or [] if o.get("scientific_name")]
    return dict(id=f"PDB {entry}.{ch}", kind="pdb", source="RCSB sequence search (deposited)", identity=a["identity"],
                coverage=a["coverage"], aligned=a["aligned"], length=len(seq),
                title=str((p.get("rcsb_polymer_entity") or {}).get("pdbx_description") or ""),
                organism=org[0] if org else "", accession=(ci.get("uniprot_ids") or [""])[0])


def same_organism(a: str, b: str) -> bool:
    """Two organism names name the same organism: case, parenthesised parts (taxon ids, strains) and a trailing
    "strain / substr. / subsp. / var. / isolate ..." ignored ("Mus musculus (10090)" = "mus musculus"), and one name may
    extend the other ("Saccharomyces cerevisiae S288C" = "Saccharomyces cerevisiae (strain ATCC 204508 / S288c)")
    unless the extension starts with a bare number or letter ("Human immunodeficiency virus 1" is not "... 2", "Severe
    acute respiratory syndrome coronavirus" not "... coronavirus 2")."""
    def key(x):
        t = re.sub(r"\(.*?\)", " ", str(x or "")).lower()
        t = re.split(r"\b(?:strain|substr\.?|subsp\.?|var\.?|isolate)\b", t)[0]
        return t.replace(",", " ").split()
    ka, kb = key(a), key(b)
    if not ka or not kb:
        return False
    short, long_ = sorted((ka, kb), key=len)
    if long_[:len(short)] != short:
        return False
    # one name a word prefix of the other: the same unless the next word is a bare number or letter ("virus 1" / "2")
    return len(short) == len(long_) or (len(short) >= 2 and not re.fullmatch(r"\d+|[a-z]", long_[len(short)]))


def _hit_order(h: dict, named: set, organism: str) -> tuple:
    """Sort key of a hit: identity x coverage, AlphaFold DB before PDB, then at a tie (an identical sequence is often
    predicted for several species and UniProt entries): a model under its accession's own id before the database's
    newer AF-<number> entries (their files were not served for PEN-2, APH-1A and ARPC5: Q9NZ42, Q96BI3, O15511), the
    accession the component names, the component's organism, an accession not of the A0A... kind (those are, with few
    exceptions, unreviewed TrEMBL entries; Swiss-Prot's 6- and 10-character accessions both count as reviewed-style;
    a model without an accession comes last), and only then the id."""
    acc = str(h.get("accession") or "")
    return (-(h["identity"] * h["coverage"]), h["kind"] != "alphafold",
            bool(re.fullmatch(r"AF-\d{8,}", str(h["id"]).upper())), acc not in named,
            not (organism and same_organism(h.get("organism", ""), organism)),
            (2 if not acc else 1 if acc.upper().startswith("A0A") else 0), h["id"])


def find_structures(seq: str, uniprot: str = "", email: str = "", pdb: bool = False, rows: int = 8, cache=None,
                    get=None, post=None, get_txt=None, sleep=time.sleep, log=print, organism: str = "") -> dict:
    """Structures for one sequence (module docstring): {hits (best first: identity x coverage, AlphaFold DB before PDB at
    a tie, then the named accession, the organism, a reviewed-style accession: `_hit_order`), errors, steps}. Each hit:
    id, kind, source, identity, coverage, aligned, length, title, organism, accession, plddt (AlphaFold DB: the model's
    mean pLDDT). organism: the component's species (its FASTA header's), preferred among equally good hits."""
    seq = sm.clean_sequence(seq)
    if len(seq) < 10:
        raise ValueError("a protein sequence of at least 10 residues is needed to look for structures")
    if sm.guess_kind(seq) != "protein":
        raise ValueError("structures are looked for for protein sequences only")
    get = get or sm.get_json
    errors, steps, cands = [], [], {}           # AF id -> source

    def step(name, fn):
        try:
            r = fn()
            steps.append(dict(step=name, found=len(r)))
            return r
        except Exception as e:                          # noqa: BLE001 - one service down: the others still answer
            errors.append(f"{name}: {e}")
            steps.append(dict(step=name, error=str(e)[:200]))
            return []
    for x in step("AlphaFold DB, identical sequence (MD5)", lambda: afdb_exact(seq, get, cache)):
        cands.setdefault(x, "identical sequence (AlphaFold DB MD5 lookup)")
    for acc in [a for a in sm._ids(uniprot, "uniprot") if a]:
        x = af_id(acc)
        if x:
            cands.setdefault(x, f"UniProt {acc} (named by the component)")
    for x in step("RCSB sequence search, computed models", lambda: rcsb_similar(seq, True, rows, post=post, cache=cache)):
        cands.setdefault(x, "RCSB sequence search (computed models)")
    if email:
        for x in step("EBI BLAST, AlphaFold DB", lambda: ebi_blast(seq, email, "afdb", rows, post=post, get_txt=get_txt,
                                                                   get=get, cache=cache, sleep=sleep, log=log)):
            cands.setdefault(x, "EBI BLAST (AlphaFold DB)")
    hits = []
    for x, src in list(cands.items())[:3 * rows]:
        try:
            hits.append(_hit_af(afdb_record(x, get, cache), seq, src))
        except Exception as e:                          # noqa: BLE001
            errors.append(f"{x}: {e}")
    if pdb:
        for ent in step("RCSB sequence search, deposited entries", lambda: rcsb_similar(seq, False, rows, post=post,
                                                                                         cache=cache)):
            try:
                hits.append(pdb_hit(ent, seq, get, cache))
            except Exception as e:                      # noqa: BLE001
                errors.append(f"{ent}: {e}")
    named = set(sm._ids(uniprot, "uniprot"))
    seen, out = set(), []
    for h in sorted(hits, key=lambda h: _hit_order(h, named, organism)):
        if h["id"] not in seen and h["aligned"] >= 10:
            seen.add(h["id"])
            out.append(h)
    return dict(hits=out[:max(rows, 1) * 2], errors=errors, steps=steps)


def afdb_files(x: str, folder: str, get=None, fetch=None, cache=None, log=print) -> dict:
    """An AlphaFold DB prediction's model (mmCIF) and PAE (JSON) downloaded into folder once: {cif, pae, record}
    (pae None when the database has none)."""
    get = get or sm.get_json
    fetch = fetch or get_bytes
    rec = afdb_record(x, get, cache)
    a = af_id(rec.get("entryId") or rec.get("modelEntityId") or x)
    if not a:                                          # (the files are named by it: never a shared, unnamed file)
        raise ValueError(f"{x}: the AlphaFold DB record's id {rec.get('entryId')!r} is not understood")
    v = rec.get("latestVersion") or "x"
    os.makedirs(folder, exist_ok=True)
    out = dict(record=rec, cif=None, pae=None, id=a)
    for kind, url, name in (("cif", rec.get("cifUrl"), f"{a}-model_v{v}.cif"),
                            ("pae", rec.get("paeDocUrl"), f"{a}-pae_v{v}.json")):
        if not url:
            continue
        p = os.path.join(folder, name)
        if not os.path.exists(p):
            try:
                data = _gunzip(fetch(url))
            except OSError as e:
                if kind == "cif":
                    raise ValueError(f"{a}: {url}: {e}") from e
                log(f"[seqfind] {a}: no PAE ({os.path.basename(url)}: {e}): domains from the pLDDT only")
                continue
            if kind == "cif" and b"_atom_site." not in data:
                raise ValueError(f"{a}: {url} holds no atoms")
            if kind == "pae":
                try:
                    json.loads(data)
                except ValueError:
                    log(f"[seqfind] {a}: no PAE ({os.path.basename(url)} is not JSON): domains from the pLDDT only")
                    continue
            with open(p + ".part", "wb") as f:
                f.write(data)
            pathmap.replace(p + ".part", p)
            log(f"[seqfind] {a}: {os.path.basename(url)} ({len(data) / 1e6:.2f} MB)")
        out[kind] = p
    if not out["cif"]:
        raise ValueError(f"{a}: the AlphaFold DB record has no model file")
    return out


def search_component(project, which, email: str = "", pdb: bool = False, base=None, apply: bool = False,
                     log=print) -> dict:
    """find_structures for one sample component (by name, chain, UniProt id or 1-based number): its hits stored in the
    component (and the best one chosen when none was) - saved with apply, else returned for the dashboard to show.
    {sample, component, hits, errors, steps}."""
    s = sm.normalize(base) if base is not None else sm.read(project)
    c = sm.component_of(s, which)
    if c is None:
        raise ValueError("name a component (its name, chain, UniProt id or number)")
    k = next(i for i, x in enumerate(s["components"]) if x is c)     # (a name two components share: by its place)
    if not c.get("sequence"):
        raise ValueError(f"{c['name'] or 'the component'} has no sequence")
    r = find_structures(c["sequence"], c.get("uniprot", ""), email=email, pdb=pdb, cache=sm._cache_dir(project), log=log,
                        organism=c.get("organism", ""))
    c["hits"] = r["hits"][:sm.MAX_HITS]
    if r["hits"] and not c.get("structure"):
        c["structure"] = r["hits"][0]["id"]
    s = sm.normalize(s)
    if apply:
        s = sm.save(project, s)
    c = s["components"][k] if k < len(s["components"]) else c
    return dict(sample=s, component=c, hits=r["hits"], errors=r["errors"], steps=r["steps"])
