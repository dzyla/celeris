# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Runtime text names no data set (CPU, seconds).

Run-log lines, warnings, refusals and job-page notes say what was done or found and what the user can do; the
evidence for a choice (which data set, which benchmark numbers) goes in a code comment, the wiki or a record. This
test reads every module of the package with ast and fails on a string passed to a log / warning / refusal call, or
kept in a module-level NOTE / WARNING constant, that names an EMPIAR / EMDB entry or a data set of the benchmark
panel. Comments and docstrings are not strings of the program and are not read."""
import ast
import os
import re

PKG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "celeris")

# modules whose text is about public entries by design: EMPIAR download, tutorials, deposition files, references,
# the agent guidance (jobguide.WHEN records its numbers for agents), the Learn pages
EXEMPT = {"empiar.py", "tutorial.py", "learn.py", "citations.py", "deposition.py", "jobguide.py",
          "empiar_entry.py", "empiar_listing.py", "empiar_files.py", "empiar_verify.py", "empiar_fetch.py",
          "empiar_aspera.py", "empiar_lock.py"}

# calls whose string arguments a user reads at run time: log lines, progress labels, warnings and job-page notes,
# refusals and errors, Next suggestions
CALLS = {"log", "_log", "say", "print", "warn", "_warn", "warning", "note", "_note", "notes", "append", "extend",
         "stage", "Steps", "step", "_fail", "fail", "failed", "_reason", "reason", "refuse", "_refuse", "_flag",
         "ValueError", "RuntimeError", "OSError", "FileNotFoundError", "PermissionError", "TypeError", "KeyError",
         "HTTPException", "NotAvailable", "LaneError", "CatalogRefused", "DownloadError"}
CONST = re.compile(r"(NOTE|WARNING|WARNINGS|MESSAGE|REFUSAL)$")
# the forms' help: uimeta's F / B / I (a setting, a choice, an input), and the help a module's UI dict gives
HELP_CALLS = {"F", "B", "I"}
HELP_KEYS = {"help", "blurb", "doc", "needs", "typical", "note", "warning", "why", "hidden_why"}
# summary fields a job page shows: summ["note_fixed_poses"] = ..., summary["warning"] = ...
SUMMARY_KEY = re.compile(r"note|warn|message|why|check|verdict", re.I)

# data sets of the benchmark panel and our evaluation sets, as they are written in code comments
NAMES = ["MAVS", "HCN1", "CB1", "INX-6", "TMV", "T20S", "beta-gal", "beta-galactosidase", "apoferritin", "TRPV1",
         "aldolase", "HIV-1", "HIV CA", "70S", "60S", "6CVM", "6KFH", "6VXX", "TS_026", "TS_027",
         # benchmark collections and their data sets (the heterogeneity evaluation)
         "CryoBench", "IgG-1D", "IgG-RL", "Tomotwin-100", "Ribosembly", "Spike-MD"]
PATTERN = re.compile(r"\bEMPIAR-?\d{4,5}\b|\bEMD-\d{3,5}\b|(?<![\w-])(" + "|".join(re.escape(n) for n in NAMES)
                     + r")(?![\w-])", re.I)
# an example of an input's format is not a data set: the accession itself right after "e.g." / "such as" ("e.g. 11638
# or EMD-11638", "a PDB id such as 6CVM"), and placeholders ("EMPIAR-<id>")
_ID = r"(?:EMPIAR-|EMD-)?\d{3,5}\b|\d[A-Za-z0-9]{3}\b"
EXAMPLE = re.compile(r"(?:e\.g\.|such as) (?:" + _ID + r")(?: or (?:" + _ID + r"))*|EMPIAR-<id>|EMPIAR-\{\}", re.I)


def _text(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(v.value if isinstance(v, ast.Constant) else "{}" for v in node.values)
    return None


def _name(f):
    return f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""


def _strings(node):
    """Every string literal inside node (f-strings joined)."""
    t = _text(node)
    if t is not None:
        yield node.lineno, t
        return
    for c in ast.iter_child_nodes(node):
        yield from _strings(c)


def runtime_strings(path):
    tree = ast.parse(open(path, encoding="utf-8").read())
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and _name(n.func) in CALLS | HELP_CALLS:
            # a setting's `choices` are values and their labels (a picker's trained classes), not evidence
            for a in list(n.args) + [k.value for k in n.keywords if k.arg != "choices"]:
                yield from _strings(a)
        elif isinstance(n, ast.Call) and _name(n.func) == "dict":
            for k in n.keywords:
                if k.arg in HELP_KEYS:
                    yield from _strings(k.value)
        elif isinstance(n, ast.Dict):
            for k, v in zip(n.keys, n.values):
                if isinstance(k, ast.Constant) and k.value in HELP_KEYS:
                    yield from _strings(v)
        elif isinstance(n, ast.Assign):
            for t in n.targets:
                if (isinstance(t, ast.Name) and CONST.search(t.id)) or (
                        isinstance(t, ast.Subscript) and isinstance(t.slice, ast.Constant)
                        and isinstance(t.slice.value, str) and SUMMARY_KEY.search(t.slice.value)):
                    yield from _strings(n.value)
                    break


def offences(path):
    out = []
    for line, t in sorted(runtime_strings(path)):
        m = PATTERN.search(EXAMPLE.sub("", t))
        if m:
            out.append(f"{os.path.basename(path)}:{line}: {m.group(0)!r} in {t[:100]!r}")
    return out


def test_runtime_text_names_no_data_set():
    bad = []
    for dp, _, fs in os.walk(PKG):
        for f in sorted(fs):
            if f.endswith(".py") and f not in EXEMPT:
                bad += offences(os.path.join(dp, f))
    assert not bad, ("runtime text names a data set or entry - say what was done and what to do, and keep the "
                     "evidence in a code comment (jobs-framework.md 'Runtime text'):\n" + "\n".join(bad))


def test_the_check_finds_a_data_set(tmp_path):
    """The check itself: a log line with a panel data set fails, an input-format example and a comment do not."""
    p = tmp_path / "m.py"
    p.write_text('def f(log):\n'
                 '    # MAVS 2.1 A at Nyquist (a comment: evidence belongs here)\n'
                 '    log(f"[sharpen] mask {1}: MAVS 2.1 A at Nyquist")\n'
                 '    raise ValueError("EMDB id: expected digits (e.g. 11638 or EMD-11638)")\n'
                 'POCS_WARNING = ("on EMPIAR-10180 it read finer")\n'
                 'def g(summ):\n'
                 '    summ["note_fixed_poses"] = ("0.3 A at 250 particles on beta-gal")\n'
                 '    return dict(x=F("Label", "helped HCN1 at no cost"), y=dict(label="z", help="on TMV it gained"),\n'
                 '                z={"help": "CB1 +0.006"}, w=F("Fetch", "the entry (e.g. 11638 or EMD-11638)"),\n'
                 '                v=F("Model", "a PDB id such as 6CVM"))\n'
                 'def h(log):\n'
                 '    log("an entry, e.g. EMPIAR-12345. On HCN1 it gained.")\n'
                 '    log("some sets, such as on MAVS, gained")\n', encoding="utf-8")
    bad = offences(str(p))
    assert [b.split(": ")[1] for b in bad] == ["'MAVS' in '[sharpen] mask {}", "'EMPIAR-10180' in 'on EMPIAR-10180 it read finer'",
                                               "'beta-gal' in '0.3 A at 250 particles on beta-gal'",
                                               "'HCN1' in 'helped HCN1 at no cost'", "'TMV' in 'on TMV it gained'",
                                               "'CB1' in 'CB1 +0.006'",
                                               "'HCN1' in 'an entry, e.g. EMPIAR-12345. On HCN1 it gained.'",
                                               "'MAVS' in 'some sets, such as on MAVS, gained'"], bad


def test_the_check_finds_a_benchmark_in_setting_help(tmp_path):
    """A setting's help that reports a benchmark collection's scores (ModeMaps kernel help, review 0.4.4) fails; the
    same numbers in a comment above it do not."""
    p = tmp_path / "m.py"
    p.write_text('# CryoBench IgG-1D 0.358, Tomotwin-100 0.191 (a comment: evidence belongs here)\n'
                 'X = dict(kernel_method=F("Kernel estimator", "measured on CryoBench: IgG-1D 0.358"),\n'
                 '         rank_cap=F("Rank", "Tomotwin-100 0.191 with 32"))\n', encoding="utf-8")
    assert [b.split(": ")[1].split(" in ")[0] for b in offences(str(p))] == ["'CryoBench'", "'Tomotwin-100'"]


def test_settings_help_names_no_benchmark_collection():
    """A settings field's trailing comment is its help (jobspec schema: API docstrings, MCP): it names no benchmark
    collection of the heterogeneity evaluation - those numbers go in a comment block above the field, after a blank
    line (as for ModeMaps rank_cap / kernel_method). Field comments are otherwise a record by convention, so
    only these names are checked."""
    from celeris import jobs, moviejobs, tomojobs
    from celeris.jobspec import schema
    bench = re.compile(r"(?<![\w-])(CryoBench|IgG-1D|IgG-RL|Tomotwin-100|Ribosembly|Spike-MD)(?![\w-])", re.I)
    specs = {**moviejobs.movie_registry(), **tomojobs.tomo_registry(), **jobs.registry()}
    bad = [f"{t}.{f['name']}: {m.group(0)}" for t, sp in sorted(specs.items()) for f in schema(sp.settings)
           if (m := bench.search(f["help"] or ""))]
    assert not bad, bad
