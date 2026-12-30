# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Check documented release commands and requirements without running the commands."""
import re
import tomllib
from pathlib import Path

import pytest

from celeris.install_build import driver_floor

ROOT = Path(__file__).resolve().parents[1]


def _read(path):
    return (ROOT / path).read_text(encoding="utf-8")


@pytest.mark.parametrize("path", ["docs/install.md", "docs/index.html", "docs/install.html", "docs/guide-shared.md"])
def test_manual_cuda_driver_floors(path):
    text = _read(path)
    for build in ("cu132", "cu128", "cu126", "cu118"):
        for system in ("linux", "windows"):
            floor = driver_floor(build, system)
            assert re.search(rf"{build}[^\n]*\b{re.escape(floor)}\b", text, re.IGNORECASE), (build, system, floor)
    assert not re.search(r"(?:525|570)\+", text)


def test_container_driver_floors():
    cu126 = driver_floor("cu126")
    for path in ("Dockerfile", "container/Dockerfile.cu126", ".github/workflows/release.yml", "INSTALL.txt"):
        text = _read(path)
        assert cu126 in text, path
        assert not re.search(r"\b525\s*(?:[–-]|to |or newer)", text), path
    assert driver_floor("cu128") in _read("Dockerfile")


@pytest.mark.parametrize("path", ["docs/install.md", "docs/install.html", "docs/guide-shared.md"])
def test_manually_installed_torch_is_kept_by_uv_run(path):
    text = _read(path)
    assert "uv run --no-sync celeris-web" in text
    assert "uv run celeris-web" not in text


@pytest.mark.parametrize("path", ["docs/install.md", "INSTALL.txt", "docs/install.html", "docs/guide-shared.md"])
def test_release_installer_update_and_uninstall_use_original_prefix(path):
    text = " ".join(_read(path).split())
    assert re.search(r"close the dashboard before updat", text, re.IGNORECASE)
    assert re.search(r"--prefix.{0,25}with the original folder when updating or uninstalling", text)


@pytest.mark.parametrize("path", ["docs/install.md", "INSTALL.txt", "docs/install.html", "docs/guide-shared.md"])
def test_windows_installer_examples_distinguish_shells(path):
    text = _read(path)
    assert "PowerShell" in text and "Command Prompt" in text
    assert r".\install.bat --git" in text
    assert re.search(r"(?<![\\\w.])install\.bat --git", text)


@pytest.mark.parametrize("path", ["docs/install.md", "docs/install.html", "docs/guide-shared.md", "docs/intel-gpu-guide.md"])
def test_windows_activation_and_cpu_setting_distinguish_shells(path):
    text = _read(path)
    assert r".\.venv\Scripts\Activate.ps1" in text
    assert r".venv\Scripts\activate.bat" in text
    if path != "docs/intel-gpu-guide.md":
        assert '$env:CELERIS_DEVICE' in text and "set CELERIS_DEVICE=cpu" in text


def test_recorded_tutorial_command_has_output_folder():
    recorded = _read("docs/guide-tutorial.md").split("A second beta-galactosidase run", 1)[1]
    assert re.search(r"`celeris tutorial\s+betagal\s+-o\s+[^ `]+`", recorded)


def test_tutorial_names_supported_backends_and_timing_backends():
    text = _read("docs/guide-tutorial.md")
    requirements = text.split("## What you need", 1)[1].split("## Start a tutorial", 1)[0]
    assert all(backend in requirements for backend in ("CUDA", "MPS", "ROCm", "XPU"))
    assert re.search(r"Apple MPS, the M4 Pro run", text)


def test_tutorial_download_continues_after_dashboard_closes():
    text = " ".join(_read("docs/guide-tutorial.md").split())
    assert re.search(r"\*Stop\*[^.]*pauses the download", text)
    assert re.search(r"clos(?:e|ing) the dashboard[^.]*leaves the download running", text, re.IGNORECASE)


def test_exemplar_readme_names_session_directory():
    text = _read("docs/getting-started.md").split("`exemplar` opens the model editor", 1)[1].split("\n\n", 1)[0]
    assert "`./exemplar/<model>`" in text
    assert "launch directory" in text and "`--dir`" in text


def test_container_readme_names_unpinned_archive_packages():
    text = _read("docs/install.md").split("The file `Dockerfile` builds", 1)[1].split("\n\n", 1)[0]
    assert all(word in text for word in ("digest", "Ubuntu archive", "constraints-cu132.txt", "constraints-cu126.txt"))
    assert "Ubuntu packages and\nPyTorch by version" not in text


def test_cu126_container_fixed_build_is_independent_of_installer_choice():
    text = _read("container/Dockerfile.cu126").split("ARG CUDA_BASE", 1)[0]
    assert re.search(r"PyTorch 2\.14\.1[^\n]*CUDA 12\.6", text)
    assert re.search(r"installer[^\n]*\bGPU\b[^\n]*\bdriver\b", text)
    assert "the version and build the installer installs" not in text


def test_release_docs_name_only_attested_uploaded_files():
    filenames = "celeris-{version}-py3-none-any.whl celeris-{version}.tar.gz celeris-{version}-source.zip".split()
    for path, version in (("docs/install.md", "<version>"), (".github/workflows/release.yml", "X.Y.Z")):
        text = _read(path)
        assert all(name.format(version=version) in text for name in filenames), path
        assert not re.search(r"(?:tie|attestations?)[^\n]*each file|each file with a provenance attestation", text), path


def test_installer_notice_credits_current_artwork():
    text = _read("celeris/licenses/NOTICE")
    assert "celeris/web/installmap.bin " in text and "KcsA" in text
    assert "installmap.bin.gz" not in text


MIT_PROTEINMPNN = """MIT License

Copyright (c) 2022 Justas Dauparas

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE."""


def test_notice_credits_proteinmpnn_architecture_with_its_licence():
    """structor_mpnn.py reimplements ProteinMPNN's C-alpha network to load its published checkpoint format: NOTICE's
    ProteinMPNN section names the file and carries the whole MIT licence of ProteinMPNN's repository (its LICENSE)."""
    notice = _read("celeris/licenses/NOTICE")
    section = re.split(r"\n(?=\d+[a-z]?\. )", notice.split("\n2c. ProteinMPNN", 1)[1], maxsplit=1)[0]
    assert "celeris/structor_mpnn.py" in section
    body = "\n".join(line[4:] if line.startswith("    ") else line for line in section.splitlines())
    assert MIT_PROTEINMPNN in body


def test_notice_and_regions_agree_on_empiar_10028():
    """regions.pt's data list names CryoPPP 10028, but its micrographs did not load in that training run: NOTICE and
    the module's docstring both leave it out of what the weights were trained on and say it did not contribute."""
    notice = _read("celeris/licenses/NOTICE")
    entry = " ".join(notice.split("celeris/regions.pt", 1)[1].split("celeris/denoise.pt", 1)[0].split())
    assert "10028" not in entry.split("The file records", 1)[0]
    assert re.search(r"10028[^.]*did not contribute", entry)
    doc = " ".join(_read("celeris/regions.py").split('"""', 2)[1].split())
    weights = doc.split("Weights (", 1)[1]
    trained, rest = weights.split(";", 1)
    assert "10017" in trained and "10028" not in trained
    assert re.search(r"^[^.]*10028[^.]*did not contribute", rest)


def test_install_page_update_command_names_opt_in():
    text = _read("docs/install.html").split('id="update"', 1)[1]
    assert re.search(r"enable updates from scripts.{0,100}Compute &amp; storage.{0,150}celeris web update",
                     text, re.DOTALL)


def test_install_page_explains_dashboard_reuse_before_port_fallback():
    text = _read("docs/install.html")
    assert re.search(r"(?:your account|your own dashboard)[^.]*reus", text)
    assert re.search(r"another program[^.]*next free port", text)


def test_macos_dashboard_must_be_stopped_manually():
    text = _read("docs/getting-started.md").split("## Dashboard", 1)[1]
    assert re.search(r"On macOS[^.]*stop the dashboard by hand", text)


def test_passwordless_guide_names_local_account_risk():
    text = _read("docs/guide-shared.md").split("CELERIS_WEB_NO_PASSWORD=1", 1)[1].split("\n\n", 1)[0]
    assert "macOS and Windows" in text
    assert "other accounts" in text and "Use a password on shared machines" in text


def test_install_page_version_matches_package():
    """The install page names no version by hand: the Pages build fills both labels from pyproject.toml
    (tests/test_install_site.py runs that step)."""
    text = _read("docs/install.html")
    assert "alpha<!-- package-version --></span>" in text
    assert "alpha software<!-- package-version-detail -->" in text


def test_structor_manual_explains_helical_sample_override():
    manual = _read("docs/wiki/structor.md")
    setting = next(line for line in manual.splitlines() if line.startswith("| `symmetry`"))
    assert "skips the point group for a helical sample" in setting
    assert "Choose a point group explicitly" in setting


def test_citation_file_names_the_package_version():
    """CITATION.cff (GitHub's "Cite this repository") cites the version pyproject.toml builds, and README's BibTeX the
    same: a release that bumps one bumps the others."""
    import yaml
    version = tomllib.loads(_read("pyproject.toml"))["project"]["version"]
    cff = yaml.safe_load(_read("CITATION.cff"))
    assert cff["version"] == version and cff["license"] == tomllib.loads(_read("pyproject.toml"))["project"]["license"]
    bib = _read("README.md").split("### Citing Celeris", 1)[1].split("###", 1)[0]
    assert re.search(r"version\s*=\s*\{" + re.escape(version) + r"\}", bib)


def test_modelmorph_hinge_record():
    wiki = " ".join(_read("docs/wiki/modelmorph.md").split())
    guide = " ".join(_read("docs/guide-spa.md").split())
    assert "6.2° of 12.3°" in guide and "one RTX A5000" in guide
    assert "290 residues, domain 5" in wiki and "broke the model" not in wiki
    assert "7.1° of 12°" in wiki.split("Reading a series as a movie")[-1]


def test_live_release_defaults():
    notes = " ".join(_read("docs/release-notes/v0.4.2.md").lower().split())
    assert all(term in notes for term in ("gpu yielding", "off by default", "experimental", "16 gb",
                                          "jobs per gpu", "stop a stage"))
    for path in ("docs/guide-spa.md", "docs/wiki/live.md"):
        live = " ".join(_read(path).split()).split("*GPU yielding*", 1)[1][:900]
        assert all(term in live for term in ("experimental", "off by default", "retry", "retained output")), path


def test_getting_started_downloads_the_tutorial_before_the_dashboard():
    """README's Getting started started the dashboard, then `celeris tutorial` in another terminal: the tutorial
    project was not the one the running dashboard had open, and `celeris-web --project` (the tutorial's last line)
    answered that another dashboard was running. The tutorial comes first, then the dashboard on its project."""
    block = _read("README.md").split("## Getting started", 1)[1].split("```bash", 1)[1].split("```", 1)[0]
    lines = [ln.split("#")[0].strip() for ln in block.strip().splitlines()]
    tut = next(i for i, ln in enumerate(lines) if ln.startswith("celeris tutorial"))
    web = next(i for i, ln in enumerate(lines) if ln.startswith("celeris-web"))
    out = lines[tut].split("-o", 1)[1].split()[0]
    assert tut < web and f"--project {out}" in lines[web]
