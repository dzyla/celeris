# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Exemplar's editing from Python (modeledit_api.ModelEditor through JobResult.edit()): tools accepted, checks, undo,
save as a new job, and a conflict when the job is edited elsewhere. CPU, a small synthetic refinement."""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_modelrefine import _refined_job  # noqa: E402

torch.set_num_threads(2)


def test_edit_from_python(tmp_path):
    import celeris as cel
    from celeris.modeledit_api import EditConflict
    p, j, _ = _refined_job(tmp_path, 0.4)
    ed = cel.open(p.root).job(j.id).edit(device=torch.device("cpu"))
    m0 = ed.model()
    key = f"{m0.chain[0]}:{str(m0.resseq[0]).strip()}"
    assert ed.residue(key) == 0 and ed.residue(f"{m0.chain[0]}{str(m0.resseq[0]).strip()}") == 0
    probs = ed.problems()
    assert isinstance(probs, list)
    names = np.asarray(ed.eng.T.res_name).astype(str)
    r = next(i for i, n in enumerate(names) if n in ("LEU", "PHE", "LYS", "GLU", "ARG", "MET", "GLN"))
    out = ed.rotamer(r)
    assert "accepted" in out and ed.eng.live is None and ed.eng.pending is None
    ed.relabel([r], occ=0.5)
    rows = np.flatnonzero(np.asarray(ed.eng.T.atom_res) == r)
    assert np.allclose(np.asarray(ed.model().occ)[rows], 0.5)
    ed.undo()
    assert not np.allclose(np.asarray(ed.model().occ)[rows], 0.5)
    scan = ed.register_scan(chain=str(m0.chain[0]))
    assert scan["best"] == 0
    assert "bad" in ed.check_waters()
    name = ed.save("from python")
    nj = cel.open(p.root).job(name)
    assert nj.type == j.type and os.path.exists(p.job(name).path)
    st = os.path.join(p.job(j.id).data_path, "model_edit", "state.json")      # edited elsewhere (the page)
    with open(st, "a", encoding="utf-8") as f:
        f.write(" ")
    with pytest.raises(EditConflict):
        ed.problems()


def test_model_edit_mcp_tool(tmp_path):
    """MCP model_edit: steps run in order with slim results, an unknown step stops the rest, save_label makes a job."""
    import json
    from celeris import mcp_server as M
    p, j, _ = _refined_job(tmp_path, 0.4)
    M.project_open(p.root)
    out = json.loads(M.model_edit(j.name, [{"do": "problems"}, {"do": "register_scan", "chain": "B"},
                                           {"do": "check_waters"}, {"do": "relabel", "residues": [3], "occ": 0.9}],
                                  save_label="agent pass"))
    assert [x["do"] for x in out["steps"]] == ["problems", "register_scan", "check_waters", "relabel"], out
    assert "error" not in json.dumps(out["steps"]) and out.get("saved_job"), out
    bad = json.loads(M.model_edit(j.name, [{"do": "rm -rf"}, {"do": "problems"}]))
    assert len(bad["steps"]) == 1 and "unknown step" in bad["steps"][0]["error"]


def test_swing_from_python(tmp_path):
    """ModelEditor.swing (op swing): a chain end turned about its anchor, mended and accepted as one edit; undo."""
    import celeris as cel
    p, j, _ = _refined_job(tmp_path, 0.4)
    ed = cel.open(p.root).job(j.id).edit(device=torch.device("cpu"))
    m0 = ed.model()
    ch = np.asarray(m0.chain).astype(str)
    nums = [int(str(n).strip()) for n in np.asarray(m0.resseq)[ch == ch[0]]]
    r = f"{ch[0]}:{sorted(set(nums))[-5]}"                   # the segment: this residue to the chain's end
    n0 = len(ed.eng.history)
    out = ed.swing(r)
    assert out["note"]["side"] == "C" and out["note"]["candidates"] >= 1 and "accepted" in out
    assert ed.eng.live is None and len(ed.eng.history) == n0 + 1 and ed.eng.history[-1]["what"] == "swing"
    ed.undo()
    assert len(ed.eng.history) == n0


def test_python_editor_and_the_page_never_edit_at_once(tmp_path):
    import json
    from celeris import mcp_server as mcp, modelzone as mz
    from celeris.modeledit_api import EditConflict, ModelEditor
    from celeris.modelzone_api import Worker

    p, j, _ = _refined_job(tmp_path, 0.4)
    mcp.project_open(p.root)
    d = mz.edit_dir(j)
    with ModelEditor(p, j, device=torch.device("cpu")):
        denied = Worker(p.root, j.name, d)
        try:
            out = denied.opened()
            assert not out["ok"] and "being edited" in out["error"]
        finally:
            denied.close()

    page = Worker(p.root, j.name, d)
    try:
        assert page.opened()["ok"]
        with pytest.raises(EditConflict):
            ModelEditor(p, j, device=torch.device("cpu"))
        out = json.loads(mcp.model_edit(j.name, [{"do": "fill_gap", "residue": 0}]))
        assert "being edited" in out["error"]
        other_page = Worker(p.root, j.name, d)
        try:
            assert not other_page.opened()["ok"]
            assert page.call({"op": "coords"})["ok"]
        finally:
            other_page.close()
    finally:
        page.close()
    with ModelEditor(p, j, device=torch.device("cpu")):
        pass


def test_second_api_editor_cannot_load_the_same_job(tmp_path):
    from types import SimpleNamespace
    from celeris import modelzone as mz
    from celeris.modeledit_api import EditConflict, ModelEditor
    job = SimpleNamespace(name="model", data_path=str(tmp_path))
    project = SimpleNamespace(job=lambda ref: job)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(mz, "open_engine", lambda *a, **k: object())
        with ModelEditor(project, job) as first:
            with pytest.raises(EditConflict):
                ModelEditor(project, job)
            with pytest.raises(EditConflict):
                ModelEditor(project, job)
            assert first.eng is not None
        with ModelEditor(project, job):
            pass


def test_browser_detach_releases_only_the_last_attachment(tmp_path):
    from concurrent.futures import ThreadPoolExecutor, TimeoutError
    from threading import Event
    from celeris import access, modelzone as mz, modelzone_api as mza, webtasks

    p, j, _ = _refined_job(tmp_path, 0.4)
    j = p.job(j.id)
    close_rule = access.ROUTES["POST", "/api/project/modelzone/close"]
    assert close_rule.read_if({"job": j.name, "attachment": "first"})
    assert not close_rule.read_if({"job": j.name})
    routes = {r.path.rsplit("/", 1)[-1]: r.endpoint for r in mza.router(lambda: p).routes}
    try:
        def request(endpoint, attachment, **extra):
            fn = routes[endpoint]
            return getattr(fn, "__wrapped__", fn)({"job": j.name, "attachment": attachment, **extra})

        request("open", "first")
        request("open", "second")
        request("close", "first")
        with pytest.raises(mz.EditConflict):
            mz.EditClaim(j).close()
        assert request("op", "second", op="coords")["ok"]
        proceed = Event()
        body = {"job": j.name, "attachment": "second", "op": "relabel", "residues": [0], "occ": 0.5}

        def queued_write():
            assert proceed.wait(30)
            return request("op", "second", op="relabel", residues=[0], occ=0.5)

        with webtasks.unscoped("one test project"):
            task = webtasks.tasks("modelzone").start(("queued", mza._op_key({"body": body})), queued_write)
        with ThreadPoolExecutor(1) as pool:
            closing = pool.submit(request, "close", "second")
            try:
                with pytest.raises(TimeoutError):
                    closing.result(0.1)
            finally:
                proceed.set()
            closing.result(30)
        assert task.future.result()["autosaved"]
        with mz.EditClaim(j):
            pass
    finally:
        mza.close_all()


def test_python_close_joins_live_refinement_before_releasing_claim(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from celeris import modelzone as mz
    from celeris.modeledit_api import ModelEditor

    job = SimpleNamespace(name="model", data_path=str(tmp_path))
    project = SimpleNamespace(job=lambda ref: job)
    finished = []

    def finish(*, timeout):
        assert timeout is None
        with pytest.raises(mz.EditConflict):
            mz.EditClaim(job).close()
        finished.append(True)

    eng = SimpleNamespace(live=SimpleNamespace(finish=finish))
    monkeypatch.setattr(mz, "open_engine", lambda *a, **k: eng)
    with ModelEditor(project, job):
        pass
    with mz.EditClaim(job):
        assert finished and eng.live is None


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork and flock")
def test_forked_child_does_not_keep_editor_claim(tmp_path):
    from types import SimpleNamespace
    from celeris import modelzone as mz

    job = SimpleNamespace(name="model", data_path=str(tmp_path))
    claim = mz.EditClaim(job)
    read_fd, write_fd = os.pipe()
    ready_read, ready_write = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(write_fd)
        os.close(ready_read)
        os.write(ready_write, b"1")
        os.read(read_fd, 1)
        os._exit(0)
    os.close(read_fd)
    os.close(ready_write)
    try:
        assert os.read(ready_read, 1) == b"1"
        # A crashed parent closes its descriptor without explicitly unlocking the flock.
        claim.file.close()
        with mz.EditClaim(job):
            pass
    finally:
        os.close(ready_read)
        os.close(write_fd)
        os.waitpid(pid, 0)


@pytest.mark.skipif(os.name == "nt", reason="POSIX flock mounts")
@pytest.mark.parametrize("mount", ["nfs", "beegfs"])
def test_editor_opens_on_network_mounts_when_the_lock_excludes(tmp_path, monkeypatch, mount):
    """Cluster projects live on BeeGFS / NFS: the editor opens there when its claim excludes a second opener (one
    dashboard per project keeps edits to one host)."""
    from types import SimpleNamespace
    from celeris import fsinfo, modelzone as mz

    monkeypatch.setattr(fsinfo, "fs_type", lambda path: mount)
    with mz.EditClaim(SimpleNamespace(name="model", data_path=str(tmp_path))):
        pass


@pytest.mark.skipif(os.name == "nt", reason="POSIX flock mounts")
@pytest.mark.parametrize("mount", ["ignored flock"])
def test_editor_refuses_unverified_file_locks(tmp_path, monkeypatch, mount):
    import fcntl
    from types import SimpleNamespace
    from celeris import fsinfo, modelzone as mz

    job = SimpleNamespace(name="model", data_path=str(tmp_path))
    if mount == "ignored flock":
        monkeypatch.setattr(fcntl, "flock", lambda *a: None)
    else:
        # Host-local exclusion still works on these mounts when global locks are disabled.
        monkeypatch.setattr(fsinfo, "fs_type", lambda path: mount)
    with pytest.raises(OSError, match="local disk"), mz.EditClaim(job):
        pytest.fail("opened an editor on an unverified lock")
