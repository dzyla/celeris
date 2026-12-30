# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""An environment left incomplete by an install that stopped while uv copied files (issue 5: matplotlib's dist-info
without matplotlib, every later uv run "successful", the GPU test failing on the import and the CPU build installed
for it): install_envcheck finds it, install_into installs again only the broken packages the installer itself
installs (never a PyTorch the user chose, never extras or the user's own), the device test reports a module missing
from a broken package as an incomplete environment and never switches to the CPU build for it. CPU only, no network:
fake site-packages and runners whose uv reinstalls only what its resolution holds."""
import base64
import hashlib
import importlib
import json
import os
import shutil
import subprocess
import venv

import pytest

from celeris import install_envcheck as E
from celeris import install_flow as F
from celeris import installer
from celeris.install_build import Build

APPLE = Build("mps", None, True, "")
CU132 = Build("cuda", "cu132", True, "")
# name -> (files, Requires-Dist): a small environment shaped like the installer's
PKGS = {
    "celeris": ({}, ["torch>=2.6", "matplotlib", "six", "mcp>=2", "rdkit; extra == 'ligands'",
                     "winonly; sys_platform == 'never-a-platform'"]),
    "torch": ({"torch/__init__.py": b"t = 1\n"}, ["sympy", "nvidia-cublas; platform_system != 'never'"]),
    "sympy": ({"sympy/__init__.py": b"s = 1\n"}, ["mpmath"]),
    "mpmath": ({"mpmath/__init__.py": b"m = 1\n"}, []),
    "nvidia-cublas": ({"nvidia/cublas/__init__.py": b""}, []),
    "matplotlib": ({"matplotlib/__init__.py": b"x = 1\n", "matplotlib/pyplot.py": b"y = 2\n" * 50}, ["numpy"]),
    "numpy": ({"numpy/__init__.py": b"n = 1\n"}, []),
    "six": ({"six.py": b"s = 1\n"}, []),
    "mcp": ({"mcp/__init__.py": b"c = 1\n"}, ["mcp-types==1.0"]),
    "mcp-types": ({"mcp_types/__init__.py": b"c = 1\n"}, []),
    "rdkit": ({"rdkit/__init__.py": b"r = 1\n"}, []),         # an extra: not installed by the installer
    "pip": ({"pip/__init__.py": b"p = 1\n"}, []),             # seeded
    "certifi": ({"certifi/cacert.pem": b"A" * 40}, []),
}


def make_dist(site, name, files=None, *, metadata=True, record=True, installer_file=True, requires=None,
              version="1.0", editable=False):
    """A dist-info folder as uv leaves it and the files RECORD lists (files / requires None: PKGS[name])."""
    pf, pr = PKGS.get(name, ({}, []))
    files = pf if files is None else files
    requires = pr if requires is None else requires
    info = os.path.join(site, f"{name.replace('-', '_')}-{version}.dist-info")
    os.makedirs(info, exist_ok=True)
    rows = []
    for rel, data in files.items():
        path = os.path.join(site, *rel.split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(data)
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        rows.append(f"{rel},sha256={digest},{len(data)}")
    if metadata is True:
        with open(os.path.join(info, "METADATA"), "w", encoding="utf-8") as f:
            f.write(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
                    + "".join(f"Requires-Dist: {r}\n" for r in requires) + "\nlong description\n")
    elif isinstance(metadata, str):
        with open(os.path.join(info, "METADATA"), "w", encoding="utf-8") as f:
            f.write(metadata)
    if installer_file:
        with open(os.path.join(info, "INSTALLER"), "w", encoding="utf-8") as f:
            f.write("uv\n")
    if editable:
        with open(os.path.join(info, "direct_url.json"), "w", encoding="utf-8") as f:
            json.dump({"url": "file:///x", "dir_info": {"editable": True}}, f)
    if record:
        rows.append(f"{os.path.basename(info)}/INSTALLER,sha256=x,3")         # (as uv's and pip's RECORD do)
        rows.append(f"{os.path.basename(info)}/RECORD,,")
        with open(os.path.join(info, "RECORD"), "w", encoding="utf-8") as f:
            f.write("\n".join(rows) + "\n")
    return info


def delete_files(site, name):
    for rel in PKGS[name][0]:
        os.remove(os.path.join(site, *rel.split("/")))


def _broken(site):
    return {b["name"]: b for b in E.check([site])["broken"]}


def full_env(site, skip=()):
    for name in ("torch", "sympy", "mpmath", "nvidia-cublas", "matplotlib", "numpy", "six", "mcp", "mcp-types", "pip"):
        if name not in skip:
            make_dist(site, name)
    make_dist(site, "celeris", editable=True)


# --- what is broken -----------------------------------------------------------------------------------------------


def test_a_complete_environment_passes(tmp_path):
    site = str(tmp_path)
    full_env(site)
    r = E.check([site])
    assert r["broken"] == [] and "celeris" in r["editable"]
    assert r["ours"] == ["celeris", "matplotlib", "mcp", "mcp-types", "mpmath", "numpy", "nvidia-cublas", "six",
                         "sympy", "torch"]
    assert r["torch_side"] == ["mpmath", "nvidia-cublas", "sympy", "torch"] and r["torch_known"] is True


def test_metadata_without_the_package_files_is_broken(tmp_path):
    """The state issue 5's log shows: uv takes matplotlib as installed, `import matplotlib` fails."""
    site = str(tmp_path)
    make_dist(site, "matplotlib")
    delete_files(site, "matplotlib")
    b = _broken(site)["matplotlib"]
    assert b["why"] == "2 of its 3 files are missing (for example matplotlib/__init__.py)" and not b["unreadable"]
    assert b["tops"] == ["matplotlib"] and b["modules"] == ["matplotlib", "matplotlib.pyplot"]


@pytest.mark.parametrize("what", ["record", "installer_file"])
def test_a_missing_record_or_installer_alone_is_not_broken(tmp_path, what):
    """uv writes INSTALLER after a package's files, and RECORD lists it: neither says the package files are gone."""
    site = str(tmp_path)
    info = make_dist(site, "six", **{what: False})
    if what == "installer_file":
        assert "INSTALLER" in open(os.path.join(info, "RECORD"), encoding="utf-8").read()
    assert _broken(site) == {}


@pytest.mark.parametrize("form", ["./{info}/INSTALLER", "{site}/{info}/INSTALLER", "{info}/REQUESTED"])
def test_bookkeeping_rows_in_any_form_are_not_package_files(tmp_path, form):
    site = str(tmp_path)
    info = make_dist(site, "six", installer_file=False)
    with open(os.path.join(info, "RECORD"), "a", encoding="utf-8") as f:
        f.write(form.format(site=site, info=os.path.basename(info)) + ",,\n")
    assert _broken(site) == {}


def test_missing_modules_come_from_importable_files_also_absolute_rows(tmp_path):
    site = str(tmp_path)
    info = make_dist(site, "pkgx", {"pkgx/__init__.py": b"", "pkgx/a.py": b"", "pkgx/b.pyi": b"", "pkgx/c.txt": b""})
    with open(os.path.join(info, "RECORD"), "a", encoding="utf-8") as f:
        f.write(f"{os.path.join(site, 'pkgx', 'd.py')},,\n")                   # absolute, inside site-packages
    for rel in ("a.py", "b.pyi", "c.txt"):
        os.remove(os.path.join(site, "pkgx", rel))
    b = _broken(site)["pkgx"]
    assert b["modules"] == ["pkgx", "pkgx.a", "pkgx.d"]                      # (no pkgx.b, pkgx.c)


def test_a_link_whose_target_is_gone_is_missing(tmp_path):
    site = str(tmp_path)
    make_dist(site, "six")
    os.remove(os.path.join(site, "six.py"))
    os.symlink(os.path.join(site, "gone.py"), os.path.join(site, "six.py"))
    assert _broken(site)["six"]["modules"] == ["six"]


@pytest.mark.parametrize("top_level", [False, True])
def test_a_dist_info_without_record_whose_module_is_gone_is_broken(tmp_path, top_level):
    """An install stopped in uv: METADATA there, RECORD not yet, the module's files not placed."""
    site = str(tmp_path)
    info = make_dist(site, "sympy", record=False)
    if top_level:
        with open(os.path.join(info, "top_level.txt"), "w", encoding="utf-8") as f:
            f.write("sympy\n")
    assert _broken(site) == {}                                 # (no RECORD, module there: not broken)
    delete_files(site, "sympy")
    b = _broken(site)["sympy"]
    assert b["why"] == "its file list (RECORD) and its module sympy are missing" and b["modules"] == ["sympy"]


def test_a_record_cut_before_the_package_files_is_broken_by_top_level_txt(tmp_path):
    site = str(tmp_path)
    info = make_dist(site, "six", {})                       # RECORD: only the dist-info's own rows
    with open(os.path.join(info, "top_level.txt"), "w", encoding="utf-8") as f:
        f.write("six\n")
    assert _broken(site)["six"]["modules"] == ["six"]
    open(os.path.join(site, "six.py"), "w").close()
    assert _broken(site) == {}


def test_pytorchs_own_version_string_comes_from_its_version_file(tmp_path):
    """PyPI's wheel: metadata 2.10.0, torch.__version__ 2.10.0+cu128 (read as text, torch is not imported)."""
    site = str(tmp_path)
    full_env(site, skip=("torch",))
    make_dist(site, "torch", version="2.10.0")
    with open(os.path.join(site, "torch", "version.py"), "w", encoding="utf-8") as f:
        f.write("from typing import Optional\n__version__ = '2.10.0+cu128'\ncuda: Optional[str] = '12.8'\n")
    assert E.check([site])["versions"]["torch"] == "2.10.0+cu128"
    shutil.rmtree(os.path.join(site, "torch-2.10.0.dist-info"))             # also without its dist-info
    assert E.check([site])["versions"]["torch"] == "2.10.0+cu128"


def test_a_module_not_found_inside_another_import_error_is_named():
    try:
        try:
            importlib.import_module("zz_not_there_celeris")
        except ImportError as inner:
            raise ImportError("Unable to import required dependencies:\nzz: failed") from inner
    except ImportError as e:
        assert E._missing_module(e) == "zz_not_there_celeris"
    wrapped = ImportError("Unable to import required dependencies:\ndateutil: No module named 'dateutil'")
    assert E._missing_module(wrapped) == "dateutil"
    assert E._missing_module(ImportError("DLL load failed while importing _C")) == ""
    partial = ImportError("cannot import name 'storage' from partially initialized module 'torch' (most likely due "
                          "to a circular import) (/x/torch/__init__.py)")
    assert E._missing_module(partial) == "torch.storage"     # (owned only by a broken package's missing files)


def test_a_missing_module_of_a_package_of_ours_without_record_is_an_incomplete_environment():
    found = installer.EnvCheck(["torch"], [], ["celeris", "torch"], ["torch"], unrecorded_tops={"torch": ["torch"]},
                               cli={"error": "ModuleNotFoundError: No module named 'torch._utils'",
                                    "missing": "torch._utils"})
    assert found.cli_owner()["name"] == "torch"
    found.ours = ["celeris"]
    assert found.cli_owner() is None


def test_extras_with_spaces():
    assert E.parse_requirement("pkg[one, two] >= 1; python_version > '3'")[:2] == ("pkg", {"one", "two"})


def test_sizes_are_not_compared(tmp_path):
    """A certificate bundle edited by an IT department, a namespace __init__.py shared by two packages: healthy
    environments differ from their RECORD sizes (measured: INSTALLER, launchers, byte code, edited sources)."""
    site = str(tmp_path)
    make_dist(site, "certifi")
    with open(os.path.join(site, "certifi", "cacert.pem"), "ab") as f:
        f.write(b"our own certificate\n")
    make_dist(site, "nsa", {"ns/__init__.py": b"", "ns/a.py": b"a = 1\n"})
    make_dist(site, "nsb", {"ns/__init__.py": b"# other\n", "ns/b.py": b"b = 1\n"})
    assert _broken(site) == {}


@pytest.mark.parametrize("metadata", [False, "", "Metadata-Version: 2.1\nName: numpy\n\n", "garbage\n"])
def test_metadata_uv_cannot_read_is_broken(tmp_path, metadata):
    site = str(tmp_path)
    make_dist(site, "numpy", metadata=metadata)
    b = _broken(site)["numpy"]
    assert b["unreadable"] is True and b["why"] == "its METADATA file is missing or cannot be read"


def test_editable_installs_are_not_checked(tmp_path):
    site = str(tmp_path)
    make_dist(site, "mine", {"mine/__init__.py": b""}, editable=True)
    os.remove(os.path.join(site, "mine", "__init__.py"))
    assert _broken(site) == {}


def test_paths_outside_site_packages_are_checked(tmp_path):
    site = tmp_path / "lib" / "site-packages"
    site.mkdir(parents=True)
    info = make_dist(str(site), "six")
    with open(os.path.join(info, "RECORD"), "a", encoding="utf-8") as f:
        f.write("../../bin/six-tool,sha256=x,9\n__pycache__/six.cpython-312.pyc,,\n")
    assert _broken(str(site))["six"]["why"].startswith("1 of its 3 files are missing (for example ../../bin/six-tool)")
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "six-tool").write_text("#!python\n")
    assert _broken(str(site)) == {}


def test_apple_double_files_are_no_distributions(tmp_path):
    site = str(tmp_path)
    make_dist(site, "six")
    with open(os.path.join(site, "._six-1.0.dist-info"), "wb") as f:     # an AppleDouble file on an exFAT drive
        f.write(b"\0\5\26\7")
    assert E.check([site])["dists"] == ["six"]


def test_ours_follows_requirements_markers_and_extras(tmp_path):
    site = str(tmp_path)
    full_env(site)
    make_dist(site, "rdkit")
    make_dist(site, "uvicorn", requires=["h11", "httptools; extra == 'standard'"])
    make_dist(site, "h11")
    make_dist(site, "httptools")
    make_dist(site, "app", requires=["uvicorn[standard]"])
    by = {d["name"]: d for d in E.distributions([site])}
    ours = E.check([site])["ours"]
    assert "rdkit" not in ours and "winonly" not in ours and "pip" not in ours      # extra, marker false, seeded
    assert E.closure("app", by) == {"app", "uvicorn", "h11", "httptools"}
    assert E.closure("uvicorn", by) == {"uvicorn", "h11"}


def test_ours_from_the_apps_pyproject_before_celeris_is_installed(tmp_path):
    """A first install stopped in uv: Celeris' own dist-info (written last) is not there yet; its pyproject.toml is."""
    site = tmp_path / "site"
    site.mkdir()
    for name in ("matplotlib", "numpy", "six", "torch", "sympy", "mpmath", "nvidia-cublas", "rdkit"):
        make_dist(str(site), name)
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "celeris"\ndependencies = ["torch>=2.6", '
                                             '"matplotlib", "six"]\n[project.optional-dependencies]\n'
                                             'ligands = ["rdkit"]\n', encoding="utf-8")
    assert E.check([str(site)])["ours"] == []
    r = E.check([str(site)], pyproject=str(tmp_path / "pyproject.toml"))
    assert r["ours"] == ["celeris", "matplotlib", "mpmath", "numpy", "nvidia-cublas", "six", "sympy", "torch"]
    assert E.check([str(site)], pyproject=str(tmp_path / "missing.toml"))["ours"] == []


@pytest.mark.parametrize("mcp", ["unreadable", "not installed"])
def test_requirements_hidden_by_a_stopped_install_come_from_uvs_cache(tmp_path, mcp):
    """mcp's dist-info cannot be read or was never placed, so its requirement mcp-types (installed, broken) is not
    known to be ours from the environment; uv's unpacked wheel of mcp says it is."""
    site, cache = tmp_path / "site", tmp_path / "cache"
    site.mkdir()
    full_env(str(site), skip=("mcp", "mcp-types"))
    if mcp == "unreadable":
        make_dist(str(site), "mcp", metadata=False)
    make_dist(str(site), "mcp-types", metadata=False)
    assert "mcp-types" not in E.check([str(site)])["ours"]
    make_dist(str(cache / "archive-v0" / "4tits"), "mcp")              # uv's unpacked wheels
    make_dist(str(cache / "archive-v0" / "9xk2"), "unrelated", requires=["six"])
    r = E.check([str(site)], cache=str(cache))
    assert {"mcp", "mcp-types"} <= set(r["ours"]) and "unrelated" not in r["ours"]


def test_an_unreadable_torch_leaves_its_side_unknown(tmp_path):
    site = str(tmp_path)
    full_env(site, skip=("torch",))
    make_dist(site, "torch", metadata=False)
    r = E.check([site])
    assert r["torch_known"] is False and r["torch_side"] == ["torch"]
    assert "sympy" not in r["ours"]               # (reached only through PyTorch's requirements)


def _cached(cache, name, version, requires):
    make_dist(str(cache / "archive-v0" / f"{name}{version}"), name, {}, requires=requires, version=version)


def test_cached_requirements_of_another_version_are_not_ours(tmp_path):
    """pandas 2 requires pytz, pandas 3 only with an extra: an unreadable pandas 3 (or a pandas not installed) does not
    make a broken pytz ours (uv would not install it again; its dist-info would be lost)."""
    site, cache = tmp_path / "site", tmp_path / "cache"
    site.mkdir()
    full_env(str(site))
    make_dist(str(site), "celeris", {}, requires=["pandas"], editable=True)
    make_dist(str(site), "pytz", {"pytz/__init__.py": b""})
    os.remove(site / "pytz" / "__init__.py")
    _cached(cache, "pandas", "2.3.3", ["numpy", "pytz>=2020.1"])
    _cached(cache, "pandas", "3.1.0", ["numpy", "pytz; extra == 'all'"])
    assert "pytz" not in E.check([str(site)], cache=str(cache))["ours"]          # not installed: shared only
    make_dist(str(site), "pandas", {}, metadata=False, version="3.1.0")
    assert "pytz" not in E.check([str(site)], cache=str(cache))["ours"]          # its own version's
    make_dist(str(site), "pandas", {}, metadata=False, version="2.3.3")
    shutil.rmtree(site / "pandas-3.1.0.dist-info")
    assert "pytz" in E.check([str(site)], cache=str(cache))["ours"]


def test_a_missing_pytorch_side_comes_from_every_cached_version(tmp_path):
    """PyTorch's dist-info gone: what any cached PyTorch requires is its side (installed again from its index only)."""
    site, cache = tmp_path / "site", tmp_path / "cache"
    site.mkdir()
    full_env(str(site), skip=("torch",))
    _cached(cache, "torch", "2.14.1", ["sympy", "nvidia-cublas"])
    _cached(cache, "torch", "2.15.0", ["sympy", "nvidia-cudnn"])
    r = E.check([str(site)], cache=str(cache))
    assert r["torch_known"] is False
    assert r["torch_side"] == ["mpmath", "nvidia-cublas", "nvidia-cudnn", "sympy", "torch"]


def test_the_check_runs_in_a_real_environment(tmp_path):
    """install_envcheck.py run as the installer runs it (`<env python> -I <file>`) in a new environment; a crash in
    the import keeps the result line (it comes first)."""
    env = tmp_path / "env"
    venv.create(env, with_pip=False)
    py = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    site = subprocess.run([str(py), "-I", "-c", "import site; print(site.getsitepackages()[0])"],
                          capture_output=True, text=True, check=True).stdout.strip()
    make_dist(site, "six")
    make_dist(site, "matplotlib")
    os.remove(os.path.join(site, "matplotlib", "pyplot.py"))
    os.makedirs(os.path.join(site, "celeris"))           # celeris.cli's import ends Python
    with open(os.path.join(site, "celeris", "__init__.py"), "w") as f:
        f.write("")
    with open(os.path.join(site, "celeris", "cli.py"), "w") as f:
        f.write("import os\nos._exit(3)\n")
    out = subprocess.run([str(py), "-I", installer.ENVCHECK], capture_output=True, text=True, cwd=str(tmp_path)).stdout
    lines = [json.loads(ln) for ln in out.strip().splitlines()]
    assert list(lines[0]) == ["result"] and lines[1] == {"importing": "celeris.cli"} and len(lines) == 2
    r = lines[0]["result"]
    assert r["dists"] == ["matplotlib", "six"] and [b["name"] for b in r["broken"]] == ["matplotlib"]

    class Out:
        def output(self, cmd, step, check=True, timeout=None):
            return out
    found = installer.check_environment(str(tmp_path), Out())           # (<tmp_path>/env is this environment)
    assert found.cli is None and [b["name"] for b in found.broken] == ["matplotlib"]


# --- install_into with a fake site-packages -----------------------------------------------------------------------


def _source(tmp_path):
    src = tmp_path / "src"
    (src / "celeris").mkdir(parents=True)
    (src / "pyproject.toml").write_text('[project]\nversion = "1.2.3"\n', encoding="utf-8")
    return str(src)


def resolution(start):
    """What uv resolves from start: PKGS' requirements, transitively (the true ones, whatever the dist-infos say)."""
    seen, todo = set(), [start]
    while todo:
        name = todo.pop()
        if name in seen or name not in PKGS:
            continue
        seen.add(name)
        for req in PKGS[name][1]:
            rname, _, marker = E.parse_requirement(req)
            if E.marker_holds(marker, set()):
                todo.append(rname)
    return seen


class SiteRunner:
    """A runner over a fake environment. The check is install_envcheck on its site-packages; uv behaves as uv does:
    it stops on a dist-info it cannot read in what it resolves (naming its METADATA), `--reinstall-package` acts only
    on packages its resolution holds (the Celeris step: Celeris' requirements, the PyTorch step: PyTorch's), and a
    required package whose dist-info is gone is installed. fixes False: a uv that changes nothing. cli: celeris.cli's
    import as the check reports it."""

    def __init__(self, prefix, site, fixes=True, torch="2.15.0", cli=None, style="missing"):
        self.prefix, self.site, self.fixes, self.torch, self.cli, self.calls = prefix, site, fixes, torch, cli, []
        self.style, self.no_check = style, False
        self.seen_at_uv, self.log_path = None, os.path.join(prefix, installer.LOG)

    def _by(self):
        return {d["name"]: d for d in E.distributions([self.site])}

    def run(self, cmd, step):
        self.calls.append((step, list(cmd)))
        if "pip" in cmd and "install" in cmd:
            by = self._by()
            if self.seen_at_uv is None:
                self.seen_at_uv = set(by)
            scope = resolution("torch" if step == "Installing PyTorch" else "celeris") | {"torch"}
            again = {cmd[i + 1] for i, x in enumerate(cmd) if x == "--reinstall-package"}
            for name in sorted(scope - again):
                if name in by and by[name]["unreadable"]:
                    with open(self.log_path, "a", encoding="utf-8") as f:
                        f.write(f"error: Failed to read `{name}==1.0`\n  cause: failed to open file "
                                f"`{by[name]['dist_info']}{os.sep}METADATA`: No such file or directory\n[exit 2]\n"
                                if self.style == "missing" else
                                f"error: Failed to read metadata for: {name}==1.0\n  cause: Failed to parse "
                                f"`METADATA` file: {by[name]['dist_info']}{os.sep}METADATA\n  cause: Metadata field "
                                "Name not found\n")
                    raise installer.InstallError(f"{step} did not finish.")
            if self.fixes:
                for name in scope:
                    if name in PKGS and name != "celeris" and (name in again or name not in by):
                        make_dist(self.site, name)
        return 0

    def output(self, cmd, step, check=True, timeout=None):
        self.calls.append((step, list(cmd)))
        if installer.ENVCHECK in cmd and self.no_check:
            return ""                                        # (the check gave no answer: a timeout)
        if installer.ENVCHECK in cmd:
            lines = [json.dumps({"result": E.check([self.site])})]
            if "--no-imports" not in cmd and self.cli is not None:
                lines.append(json.dumps({"cli": self.cli}))
            return "\n".join(lines) + "\n"
        if installer._VERSION_CMD in cmd:
            return "3.12\n"
        if installer._TORCH_IMPORT in cmd:                   # "": `import torch` fails
            return self.torch + "\n"
        return (self.torch or next((d["version"] for d in E.distributions([self.site]) if d["name"] == "torch"),
                                   "")) + "\n"             # (its metadata: importlib.metadata.version)


def _env(tmp_path, record):
    prefix = str(tmp_path / "Celeris")
    py = installer.env_python(prefix)
    os.makedirs(os.path.dirname(py))
    open(py, "w").close()
    site = os.path.join(prefix, "env", "lib", "python3.12", "site-packages")
    os.makedirs(site)
    installer.write_record(prefix, record)
    return prefix, site


def _uv(r, step):
    return [c for s, c in r.calls if s == step]


def _again(cmd):
    return sorted(cmd[i + 1] for i, x in enumerate(cmd) if x == "--reinstall-package")


ISSUE5 = {"started": True, "version": "1.2.3", "complete": False}       # a first install that stopped in uv
DONE = {"source": "release", "version": "1.2.3", "complete": True, "build": {"kind": "mps", "index": None}}


def test_issue5_a_stopped_first_install_is_repaired(tmp_path):
    prefix, site = _env(tmp_path, ISSUE5)
    full_env(site, skip=("numpy",))
    delete_files(site, "matplotlib")
    make_dist(site, "numpy", metadata=False)                 # a dist-info uv cannot read
    r = SiteRunner(prefix, site)
    said = []
    installer.install_into(prefix, _source(tmp_path), APPLE, r, "uv", apple_silicon=True, report=said.append)
    edit = _uv(r, "Installing Celeris")
    # the record says the last install did not finish: every package of ours outside PyTorch's again
    assert len(edit) == 1 and _again(edit[0]) == ["matplotlib", "mcp", "mcp-types", "numpy", "six"]
    assert edit[0][:edit[0].index("--reinstall-package")] == installer.editable_command(prefix, "uv")
    assert any("installed again: matplotlib, numpy" in s for s in said)
    assert _broken(site) == {}


def test_a_complete_install_reinstalls_only_the_broken_packages(tmp_path):
    prefix, site = _env(tmp_path, DONE)
    full_env(site)
    delete_files(site, "matplotlib")
    r = SiteRunner(prefix, site)
    installer.install_into(prefix, _source(tmp_path), APPLE, r, "uv", apple_silicon=True)
    assert [_again(c) for c in _uv(r, "Installing Celeris")] == [["matplotlib"]]
    assert _uv(r, "Installing PyTorch") == []                  # PyTorch imports and is not broken: kept


def test_a_complete_healthy_install_changes_nothing(tmp_path):
    prefix, site = _env(tmp_path, DONE)
    full_env(site)
    r = SiteRunner(prefix, site, cli={})
    installer.install_into(prefix, _source(tmp_path), APPLE, r, "uv", apple_silicon=True)
    assert [c for s, c in r.calls if s.startswith("Installing")] == [installer.editable_command(prefix, "uv")]
    checks = [c for _, c in r.calls if installer.ENVCHECK in c]
    assert len(checks) == 2 and checks[0][-1] == "--no-imports" and "--no-imports" not in checks[1]
    assert checks[1][2:] == [installer.ENVCHECK, "--pyproject", os.path.join(prefix, "app", "pyproject.toml"),
                             "--cache", os.path.join(prefix, "cache")]


def test_broken_packages_outside_the_install_are_left_alone(tmp_path):
    """An extra (rdkit), the seeded pip, a package of the user's own: never reinstalled or removed (uv would not
    install them back), the install completes and names them."""
    prefix, site = _env(tmp_path, DONE)
    full_env(site)
    for name in ("rdkit", "pip"):
        make_dist(site, name)
        delete_files(site, name)
    mine = make_dist(site, "mine", {"mine.py": b""}, metadata="")      # unreadable, not ours: kept
    r = SiteRunner(prefix, site)
    said = []
    installer.install_into(prefix, _source(tmp_path), APPLE, r, "uv", apple_silicon=True, report=said.append)
    assert [_again(c) for c in _uv(r, "Installing Celeris")] == [[]] and _uv(r, "Installing PyTorch") == []
    assert os.path.isdir(mine)
    assert any("left as they are: mine, pip, rdkit" in s for s in said)


def test_torch_dependencies_come_from_its_index_transitively(tmp_path):
    prefix, site = _env(tmp_path, {**DONE, "build": {"kind": "cuda", "index": "cu132"}})
    full_env(site)
    delete_files(site, "mpmath")                    # sympy's requirement: PyTorch's side, transitively
    delete_files(site, "nvidia-cublas")
    r = SiteRunner(prefix, site, torch="2.15.0+cu132")
    installer.install_into(prefix, _source(tmp_path), CU132, r, "uv")
    torch = _uv(r, "Installing PyTorch")
    assert len(torch) == 1 and torch[0][6] == "torch==2.15.0+cu132"            # the installed build, kept
    assert "https://download.pytorch.org/whl/cu132" in torch[0]
    assert _again(torch[0]) == ["mpmath", "nvidia-cublas"]
    assert [_again(c) for c in _uv(r, "Installing Celeris")] == [[]]
    assert _broken(site) == {}


@pytest.mark.parametrize("imports", [True, False])
def test_a_pytorch_the_user_installed_is_never_replaced(tmp_path, imports):
    """torch_step keeps a PyTorch of another index ("+cu134" on a cu132 install): a broken requirement of it is
    named, never repaired with the installer's build; the install goes on to the device test (Celeris imports).
    Also when that broken requirement stops `import torch`: the version comes from PyTorch's metadata."""
    prefix, site = _env(tmp_path, {**DONE, "build": {"kind": "cuda", "index": "cu132"}})
    full_env(site, skip=("torch",))
    make_dist(site, "torch", version="2.15.0+cu134")
    delete_files(site, "nvidia-cublas")
    r = SiteRunner(prefix, site, torch="2.15.0+cu134" if imports else "", cli={})
    said = []
    installer.install_into(prefix, _source(tmp_path), CU132, r, "uv", report=said.append)
    assert _uv(r, "Installing PyTorch") == []
    assert all("nvidia-cublas" not in c and "torch" not in _again(c) for c in _uv(r, "Installing Celeris"))
    assert any("PyTorch 2.15.0+cu134 was installed by you" in s for s in said)
    assert any("stay incomplete after installing them again: nvidia-cublas" in s for s in said)


def test_uv_naming_a_user_pytorchs_unreadable_requirement_removes_nothing(tmp_path):
    """sympy (PyTorch's) cannot be read and the user's +cu134 PyTorch is kept: when uv stops on it in the Celeris
    step, it is not removed (a reinstall would come from PyPI): the install stops as before."""
    prefix, site = _env(tmp_path, {**DONE, "build": {"kind": "cuda", "index": "cu132"}})
    full_env(site, skip=("torch", "sympy"))
    make_dist(site, "torch", version="2.15.0+cu134")
    sympy = make_dist(site, "sympy", metadata=False)
    r = SiteRunner(prefix, site, torch="2.15.0+cu134")
    with pytest.raises(installer.InstallError):
        installer.install_into(prefix, _source(tmp_path), CU132, r, "uv", report=lambda s: None)
    assert os.path.isdir(sympy) and _uv(r, "Installing PyTorch") == []


def test_an_unfinished_but_healthy_environment_is_not_installed_again(tmp_path):
    """A release -> git switch marks the record unfinished before install_into: nothing broken, nothing again."""
    prefix, site = _env(tmp_path, {**DONE, "complete": False})
    full_env(site)
    r = SiteRunner(prefix, site, cli={})
    installer.install_into(prefix, _source(tmp_path), APPLE, r, "uv", apple_silicon=True)
    assert [_again(c) for c in _uv(r, "Installing Celeris")] == [[]]


def test_an_unfinished_environment_with_a_dist_info_without_record_is_installed_again(tmp_path):
    prefix, site = _env(tmp_path, {**DONE, "complete": False})
    full_env(site, skip=("six",))
    make_dist(site, "six", record=False)                     # its files cannot be checked
    r = SiteRunner(prefix, site, cli={})
    installer.install_into(prefix, _source(tmp_path), APPLE, r, "uv", apple_silicon=True)
    assert [_again(c) for c in _uv(r, "Installing Celeris")] == [["matplotlib", "mcp", "mcp-types", "numpy", "six"]]


def test_a_pytorch_without_dist_info_that_imports_is_installed_again_at_its_version(tmp_path):
    prefix, site = _env(tmp_path, DONE)
    full_env(site, skip=("torch",))
    r = SiteRunner(prefix, site, torch="2.15.0", cli={})
    installer.install_into(prefix, _source(tmp_path), APPLE, r, "uv", apple_silicon=True)
    torch = _uv(r, "Installing PyTorch")
    assert len(torch) == 1 and "torch==2.15.0" in torch[0] and _again(torch[0]) == ["torch"]


def test_the_plan_keeps_a_users_pytorch_that_does_not_import(tmp_path):
    prefix, _ = _env(tmp_path, {**DONE, "build": {"kind": "cuda", "index": "cu132"}})

    class Out:
        def output(self, cmd, step, check=True, timeout=None):
            if installer._VERSION_CMD in cmd:
                return "3.12\n"
            return "\n" if installer._TORCH_IMPORT in cmd else "2.15.0+cu134\n"
    step = installer.torch_plan(prefix, CU132, Out(), repair=False, fresh=False)
    assert step.requirement is None and "installed by you" in step.line


@pytest.mark.skipif(os.name == "nt", reason="the Windows environment needs no symbolic links")
def test_an_environment_is_not_removed_where_no_folder_can_be_made(tmp_path, monkeypatch):
    prefix, site = _env(tmp_path, DONE)
    full_env(site)
    monkeypatch.setattr(installer, "symlinks_work", lambda folder: None)
    monkeypatch.setattr(installer, "env_python_version", lambda p, r: "3.11")
    with pytest.raises(installer.InstallError) as e:
        installer.install_into(prefix, _source(tmp_path), APPLE, SiteRunner(prefix, site), "uv", apple_silicon=True)
    assert e.value.message.startswith(f"No folder can be made in {prefix}")
    assert os.path.isdir(os.path.join(site, "six-1.0.dist-info"))


def test_a_check_without_answer_never_replaces_a_users_pytorch(tmp_path):
    prefix, site = _env(tmp_path, {**DONE, "build": {"kind": "cuda", "index": "cu132"}})
    full_env(site, skip=("torch",))
    make_dist(site, "torch", version="2.15.0+cu134")
    r = SiteRunner(prefix, site, torch="")                     # `import torch` fails
    r.no_check = True
    installer.install_into(prefix, _source(tmp_path), CU132, r, "uv", report=lambda s: None)
    assert _uv(r, "Installing PyTorch") == []


def test_a_build_switch_repairs_pytorchs_requirements_from_the_new_index(tmp_path):
    """+cu132 recorded, the CPU build now: the old build is the installer's, not the user's; unreadable sympy is
    installed again by the PyTorch step of the new index."""
    prefix, site = _env(tmp_path, {**DONE, "build": {"kind": "cuda", "index": "cu132"}})
    full_env(site, skip=("torch", "sympy"))
    make_dist(site, "torch", version="2.15.0+cu132")
    make_dist(site, "sympy", metadata=False)
    r = SiteRunner(prefix, site, torch="2.15.0+cu132", cli={})
    installer.install_into(prefix, _source(tmp_path), Build("cpu", "cpu", True, ""), r, "uv", report=lambda s: None)
    torch = _uv(r, "Installing PyTorch")
    assert len(torch) == 1 and "https://download.pytorch.org/whl/cpu" in torch[0]
    assert _again(torch[0]) == ["sympy", "torch"] and _broken(site) == {}


def test_a_pytorch_requirement_without_record_or_module_is_installed_again_from_its_index(tmp_path):
    prefix, site = _env(tmp_path, {**DONE, "complete": False, "build": {"kind": "cuda", "index": "cu132"}})
    full_env(site, skip=("sympy",))
    make_dist(site, "sympy", record=False)
    delete_files(site, "sympy")
    r = SiteRunner(prefix, site, torch="2.15.0+cu132", cli={})
    installer.install_into(prefix, _source(tmp_path), CU132, r, "uv", report=lambda s: None)
    torch = _uv(r, "Installing PyTorch")
    assert len(torch) == 1 and "sympy" in _again(torch[0]) and "torch==2.15.0+cu132" in torch[0]


def test_a_package_celeris_imports_without_is_named_not_stopped_on(tmp_path):
    prefix, site = _env(tmp_path, DONE)
    full_env(site)
    delete_files(site, "six")
    r = SiteRunner(prefix, site, fixes=False, cli={})          # Celeris imports without it: named, the test decides
    said = []
    installer.install_into(prefix, _source(tmp_path), APPLE, r, "uv", apple_silicon=True, report=said.append)
    assert any("stay incomplete after installing them again: six" in s for s in said)


def test_unreadable_pytorch_requirements_are_not_installed_from_pypi(tmp_path):
    """PyTorch's dist-info gone with nvidia-cublas broken: nvidia-cublas is PyTorch's (any cached version requires
    it), so only the PyTorch step from its index installs it again, never the Celeris step."""
    prefix, site = _env(tmp_path, {**DONE, "build": {"kind": "cuda", "index": "cu132"}})
    full_env(site, skip=("torch",))
    delete_files(site, "nvidia-cublas")
    cache = tmp_path / "Celeris" / "cache"
    _cached(cache, "torch", "2.15.0", ["sympy", "nvidia-cublas"])
    found = E.check([site], cache=str(cache))
    plan = installer.repair_plan(installer.EnvCheck(found["dists"], found["broken"], found["ours"],
                                                    found["torch_side"], found["torch_known"]), CU132, "")
    assert plan.again == [] and plan.torch_again == ["nvidia-cublas"]
    assert plan.torch_requirement == installer.torch_requirement("cu132", installer.macos_version())


def test_an_unreadable_dist_info_of_ours_is_installed_again_never_removed_first(tmp_path):
    """uv reinstalls a dist-info it cannot read when asked to (measured): nothing is removed before uv runs."""
    prefix, site = _env(tmp_path, DONE)
    full_env(site, skip=("six",))
    make_dist(site, "six", metadata="Metadata-Version: 2.1\nName: six\n\n")      # no Version: uv cannot read it
    r = SiteRunner(prefix, site)
    installer.install_into(prefix, _source(tmp_path), APPLE, r, "uv", apple_silicon=True)
    assert "six" in r.seen_at_uv and _broken(site) == {}
    assert [_again(c) for c in _uv(r, "Installing Celeris")] == [["six"]]


@pytest.mark.parametrize("style", ["missing", "unparseable"])
def test_an_unreadable_dist_info_hidden_behind_another_is_removed_when_uv_names_it(tmp_path, style):
    """mcp's METADATA is gone, so its requirement mcp-types (also unreadable) is not known to be ours before uv runs;
    uv's error names it as part of what it installs: removed, the step runs again (as the stopped install on a
    Linux host left mcp and mcp-types). uv's two wordings (missing file; empty or no Name) are read."""
    prefix, site = _env(tmp_path, DONE)
    full_env(site, skip=("mcp", "mcp-types"))
    make_dist(site, "mcp", metadata=False)
    make_dist(site, "mcp-types", metadata=False if style == "missing" else "")
    r = SiteRunner(prefix, site, style=style)
    said = []
    installer.install_into(prefix, _source(tmp_path), APPLE, r, "uv", apple_silicon=True, report=said.append)
    assert len(_uv(r, "Installing Celeris")) == 2 and _broken(site) == {}
    assert any("uv cannot read the package records of mcp_types-1.0.dist-info" in s for s in said)


def test_uv_naming_a_dist_info_the_check_found_readable_stops_as_before(tmp_path):
    prefix, site = _env(tmp_path, DONE)
    full_env(site)
    r = SiteRunner(prefix, site)
    log = os.path.join(prefix, installer.LOG)

    def fail(cmd, step):
        with open(log, "a", encoding="utf-8") as f:
            f.write(f"cause: failed to open file `{os.path.join(site, 'six-1.0.dist-info')}/METADATA`\n")
        raise installer.InstallError("Installing Celeris did not finish.")
    r.run = fail
    with pytest.raises(installer.InstallError):
        installer.install_into(prefix, _source(tmp_path), APPLE, r, "uv", apple_silicon=True)
    assert os.path.isdir(os.path.join(site, "six-1.0.dist-info"))


def test_an_environment_that_stays_broken_stops_with_a_plain_message(tmp_path):
    prefix, site = _env(tmp_path, ISSUE5)
    full_env(site)
    delete_files(site, "matplotlib")
    r = SiteRunner(prefix, site, fixes=False, cli={"error": "ModuleNotFoundError: No module named 'matplotlib'",
                                                  "missing": "matplotlib"})
    with pytest.raises(installer.InstallError) as e:
        installer.install_into(prefix, _source(tmp_path), APPLE, r, "uv", apple_silicon=True)
    msg = e.value.message
    assert msg.startswith("The Python environment is incomplete: matplotlib is missing, also after installing it")
    assert f"Delete the folder {os.path.join(prefix, 'env')}" in msg
    assert msg.endswith("If you need help, send this file: " + os.path.join(prefix, installer.LOG))
    # the step itself (every package of ours again: unfinished), one repair, then the message: no loop
    assert [_again(c) for c in _uv(r, "Installing Celeris")] == [["matplotlib", "mcp", "mcp-types", "numpy", "six"],
                                                                 ["matplotlib"]]
    assert installer.read_record(prefix)["complete"] is False


def test_the_message_keeps_projects_in_the_environment(tmp_path, monkeypatch):
    prefix = str(tmp_path)
    proj = tmp_path / "env" / "my project"
    proj.mkdir(parents=True)
    (proj / "project.db").write_text("")
    advice = installer.delete_env_advice(prefix)
    assert advice.startswith(f"Move the project in it out first ({proj}), then delete the folder")
    monkeypatch.setattr(installer, "_project_folders", lambda p: (_ for _ in ()).throw(PermissionError(13, "denied")))
    advice = installer.delete_env_advice(prefix)              # not read whole: it may hold one
    assert advice.startswith(f"The folder {tmp_path / 'env'} could not be read completely: move out any project")


@pytest.mark.skipif(os.name == "nt", reason="the Windows environment needs no symbolic links")
def test_an_environment_is_not_removed_where_a_new_one_cannot_be_made(tmp_path, monkeypatch):
    """Another Python (made again) on a drive without symbolic links: refused before the old environment goes."""
    prefix, site = _env(tmp_path, DONE)
    full_env(site)
    monkeypatch.setattr(installer, "symlinks_work", lambda folder: False)
    monkeypatch.setattr(installer, "env_python_version", lambda p, r: "3.11")
    r = SiteRunner(prefix, site)
    with pytest.raises(installer.InstallError) as e:
        installer.install_into(prefix, _source(tmp_path), APPLE, r, "uv", apple_silicon=True)
    assert e.value.message.startswith(f"The drive holding {prefix} cannot store symbolic links")
    assert os.path.isdir(os.path.join(site, "six-1.0.dist-info")) and not _uv(r, "Installing Celeris")


def test_the_cpu_build_after_a_gpu_failure_does_not_reinstall_everything_again(tmp_path):
    prefix, site = _env(tmp_path, ISSUE5)
    full_env(site)
    r = SiteRunner(prefix, site)
    installer.install_into(prefix, _source(tmp_path), Build("cpu", "cpu", True, ""), r, "uv", checked=True)
    assert [_again(c) for c in _uv(r, "Installing Celeris")] == [[]]


# --- the device test ----------------------------------------------------------------------------------------------


def _found(cli, broken=True):
    b = [{"name": "matplotlib", "why": "2 of its 3 files are missing", "unreadable": False, "tops": ["matplotlib"],
          "modules": ["matplotlib", "matplotlib.pyplot"], "listed": 3, "dist_info": "/x"}] if broken else []
    return installer.EnvCheck(["matplotlib", "torch"], b, ["celeris", "matplotlib", "torch"], ["torch"], cli=cli)


def test_a_missing_module_belongs_to_the_package_whose_files_hold_it():
    """nvidia.* is a namespace shared by many packages: a missing nvidia.cudnn is not a broken nvidia-cublas's."""
    cublas = {"name": "nvidia-cublas", "why": "1 of its 9 files are missing", "unreadable": False, "listed": 9,
              "tops": ["nvidia"], "modules": ["nvidia", "nvidia.cublas", "nvidia.cublas.lib"], "dist_info": "/x"}
    stub = {"name": "matplotlib", "why": "its METADATA file is missing or cannot be read", "unreadable": True,
            "listed": 0, "tops": [], "modules": [], "dist_info": "/y"}

    def owner(missing):
        return installer.EnvCheck(["nvidia-cublas", "matplotlib"], [cublas, stub], ["nvidia-cublas", "matplotlib"],
                                  ["torch"], cli={"error": f"ModuleNotFoundError: No module named '{missing}'",
                                                  "missing": missing}).cli_owner()
    assert owner("nvidia.cudnn") is None
    assert owner("nvidia.cublas.lib") is cublas
    assert owner("matplotlib") is stub                     # (no RECORD: the module of its own name only)
    assert owner("matplotlib.missing_by_design") is None


MISSING = {"error": "ModuleNotFoundError: No module named 'matplotlib'", "missing": "matplotlib"}


class DoctorRunner:
    def __init__(self, log):
        self.calls, self.log_path = [], log

    def output(self, cmd, step, check=True, timeout=None):
        self.calls.append(list(cmd))
        return ""                                  # doctor printed a traceback, no JSON


@pytest.mark.parametrize("found, incomplete", [
    (_found(MISSING), True),
    (_found(MISSING, broken=False), False),                          # a module missing from no broken package
    (_found({"error": "ImportError: DLL load failed while importing _C", "missing": ""}), False),     # a loader
    (_found(None), False),                                           # Python stopped in the import
    (None, False)])                                                  # the check gave no answer
def test_only_a_module_of_a_broken_package_is_an_incomplete_environment(tmp_path, monkeypatch, found, incomplete):
    monkeypatch.setattr(installer, "check_environment", lambda p, r, imports=True: found)
    log = tmp_path / "install.log"
    result = F._doctor(DoctorRunner(str(log)), str(tmp_path), "mps", "mps")
    assert result["ok"] is False and bool(result.get("env_incomplete")) is incomplete
    if incomplete:
        assert result["problem"] == ("The Python environment is incomplete: matplotlib is missing. The GPU was not "
                                     "tested.")
        assert os.path.join(str(tmp_path), "env") in result["fix"]
    else:
        assert result["problem"] == "The GPU test gave no result." and result["no_result"] is True
    if found is None:
        assert "The environment check gave no answer" in log.read_text()


def test_a_test_without_result_never_claims_a_gpu_failure():
    assert "The GPU test gave no result, so Celeris will install the CPU build" in F.fallback_text(APPLE, True)
    assert "The GPU test failed, so" in F.fallback_text(APPLE)


# --- the drive ----------------------------------------------------------------------------------------------------


def test_file_system_of_a_folder_from_the_mount_table():
    mac = ("/dev/disk3s1s1 on / (apfs, sealed, local, read-only, journaled)\n"
           "/dev/disk4s1 on /Volumes/celeris (exfat, local, nodev, nosuid, noowners, noatime, fskit)\n"
           "/dev/disk5s1 on /Volumes/My Disk (msdos, local, nodev, nosuid, noowners)\n")
    m = installer.parse_mounts(mac, darwin=True)
    assert installer.filesystem("/Volumes/celeris/project/env", m, True) == "exfat"
    assert installer.filesystem("/volumes/CELERIS/project", m, True) == "exfat"      # macOS: no case
    assert installer.filesystem("/Volumes/My Disk/x", m, True) == "msdos"
    assert installer.filesystem("/Volumes/celerisX/y", m, True) == "apfs"
    linux = "/dev/sda2 / ext4 rw 0 0\n/dev/sdb1 /media/a\\040b vfat rw 0 0\n/dev/sdc1 /media/usb fuseblk rw 0 0\n"
    m = installer.parse_mounts(linux, darwin=False)
    assert installer.filesystem("/media/a b/Celeris", m, False) == "vfat"
    assert installer.filesystem("/home/x", m, False) == "ext4"
    assert installer.filesystem("/media/USB/x", m, False) == "ext4"                  # Linux: case counts
    assert installer.filesystem("/media/usb/x", m, False) in installer.COPY_FILESYSTEMS


def test_message_names_a_fat_drive(tmp_path, monkeypatch):
    monkeypatch.setattr(installer, "filesystem", lambda p, mounts=None, case_insensitive=None: "exfat")
    msg = installer.env_incomplete_text(str(tmp_path), _found(MISSING), None)
    assert "formatted as exfat" in msg and "APFS or Mac OS Extended" in msg
    monkeypatch.setattr(installer, "filesystem", lambda p, mounts=None, case_insensitive=None: "apfs")
    assert "formatted" not in installer.env_incomplete_text(str(tmp_path), _found(MISSING), None)


@pytest.mark.skipif(os.name == "nt", reason="the Windows environment needs no symbolic links")
def test_a_new_install_in_a_folder_without_symbolic_links_is_refused(tmp_path, monkeypatch):
    assert installer.symlinks_work(str(tmp_path))
    monkeypatch.setattr(installer.os, "symlink", lambda *a: (_ for _ in ()).throw(OSError(45, "not supported")))
    assert not installer.symlinks_work(str(tmp_path))
    args = F._parse(["--yes", "--prefix", str(tmp_path / "Celeris"), "--source", str(tmp_path / "src")])
    with pytest.raises(installer.InstallError) as e:
        F._ask_folder(args, F.Console(interactive=False, yes=True), str(tmp_path / "d"), None)
    assert e.value.message.startswith(f"The drive holding {tmp_path / 'Celeris'} cannot store symbolic links")
    assert os.listdir(tmp_path / "Celeris") == []              # (the test link is removed)
    # an environment already there (its Python copied, not linked) is kept: the folder is accepted
    py = installer.env_python(str(tmp_path / "Celeris"))
    os.makedirs(os.path.dirname(py))
    open(py, "w").close()
    installer.write_record(str(tmp_path / "Celeris"), DONE)
    assert F._ask_folder(args, F.Console(interactive=False, yes=True), str(tmp_path / "d"), None) == \
        str(tmp_path / "Celeris")
