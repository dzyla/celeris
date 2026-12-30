# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Live templates (celeris/livetemplates.py): built-in sets of nodes and pickers added to a session in one step, a
session's nodes saved as the user's own template, settings a template locks. CPU, no job runs."""
import pytest

from celeris import livebranch as B
from celeris import livesession as L
from celeris import livestream, livetemplates as T
from test_livebranch import _live_refine, _session


@pytest.fixture(autouse=True)
def _cfg(tmp_path, monkeypatch):
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))


def test_a_built_in_template_adds_its_nodes_wired_to_each_other(tmp_path):
    p, s = _session(tmp_path)
    names = {t["name"]: t for t in T.listing()}
    assert {"Default line", "Two pickers merged", "Default + local refinement"} <= set(names)
    assert names["Default + local refinement"]["nodes"] == ["MaskCreate", "LocalRefine"]
    out = T.apply(p, "Default + local refinement")
    bs = B.branches(p)
    mask, local = (bs[b] for b in out["nodes"])
    assert mask["type"] == "MaskCreate" and mask["inputs"]["map"] == {"stage": "refine"}
    assert local["inputs"]["mask"] == {"branch": mask["id"]} and local["inputs"]["particles"] == {"stage": "refine"}
    assert local["trigger"] == B.default_trigger("LocalRefine") and local["from_template"] == "Default + local refinement"
    with pytest.raises(ValueError, match="already has"):
        T.apply(p, "Default + local refinement")


def test_saved_template_keeps_stage_wires_and_locks_settings(tmp_path):
    from celeris import jobgraph
    p, s = _session(tmp_path)
    rf = _live_refine(p, s, 1, 7.0)
    dm = B.add(p, jobgraph.add_draft(p, "DensityModify", {"maps": str(rf.id)})["id"])
    fixed = p.new_job("ImportMap", {}, [], "own")
    p.set_status(p.job(fixed.id), "finished", {})
    sh = B.add(p, jobgraph.add_draft(p, "Sharpen", {"refine": str(rf.id)})["id"])
    out = T.save(p, "Our facility", "density modification on each round", locked={dm["id"]: ["solvent_fraction"]})
    t = out["template"]
    assert [n["type"] for n in t["nodes"]] == ["DensityModify", "Sharpen"]
    assert t["nodes"][0]["inputs"]["maps"] == "stage:refine"
    with pytest.raises(ValueError, match="built-in"):
        T.save(p, "Default line")
    # a second project takes it: the locked setting cannot be changed on its node
    (tmp_path / "two").mkdir()
    p2, s2 = _session(tmp_path / "two")
    made = T.apply(p2, "Our facility")["nodes"]
    b = B.branches(p2)[made[0]]
    if "solvent_fraction" in b["settings"]:
        assert b["locked"] == ["solvent_fraction"]
        with pytest.raises(ValueError, match="locked by the template"):
            B.set_settings(p2, made[0], {"solvent_fraction": 0.9 if b["settings"]["solvent_fraction"] != 0.9 else 0.8})
    assert [x["name"] for x in T.listing() if not x["built_in"]] == ["Our facility"]


def test_a_templates_picker_is_made_on_the_motion_stages_micrographs(tmp_path):
    p, s = _session(tmp_path)
    T.apply(p, "Two pickers merged")
    assert L.load(p)["stages"]["pick"]["tpl_pickers"][0]["type"] == "DeepPick"
    t = L._Tick(p, log=lambda *a: None)
    livestream.tick(t)
    t.flush()
    st = L.load(p)["stages"]["pick"]
    assert not st.get("tpl_pickers") and len(st["options"]["also"]) == 1, t.did
    j = p.job(st["options"]["also"][0])
    assert j.type == "DeepPick" and int(j.params["micrographs"]) == s["mc"].id and j.label == "second"



def test_a_templates_picker_gets_the_gate_and_waits_while_the_stage_is_stopped(tmp_path, monkeypatch):
    """Made while the pick stage runs only (stopped after the tick read live.json: the entry waits); the new picker
    gets the session's micrograph gate as the gate gives it (_gate_one, which also takes it back when the gate stops)."""
    p, s = _session(tmp_path)
    gated = []
    monkeypatch.setattr(L.control, "_gate_job", lambda project, d: "the gate")
    monkeypatch.setattr(L.control, "_gate_one", lambda project, j, mc, g: gated.append((j.type, mc.id, g)))
    T.apply(p, "Two pickers merged")
    t = L._Tick(p, log=lambda *a: None)
    L.set_stage(p, "pick", state="stopped")                  # (after the tick read live.json)
    livestream.tick(t)
    t.flush()
    st = L.load(p)["stages"]["pick"]
    deep = lambda: [g for g in gated if g[0] == "DeepPick"]  # (the stage's own picker gets it from the gate step)
    assert len(st["tpl_pickers"]) == 1 and not (st["options"] or {}).get("also") and not deep()
    L.set_stage(p, "pick", state="running")
    t = L._Tick(p, log=lambda *a: None)
    livestream.tick(t)
    t.flush()
    st = L.load(p)["stages"]["pick"]
    assert not st.get("tpl_pickers") and len(st["options"]["also"]) == 1, t.did
    assert deep() == [("DeepPick", s["mc"].id, "the gate")]

def test_extra_pickers_go_in_a_template_unless_they_hold_project_jobs(tmp_path):
    from celeris import scheduler
    p, s = _session(tmp_path)
    plain = scheduler.queue_job(p, "Pick", dict(micrographs=s["mc"].id), dict(diameter_a=150.0, figures="none"), "two")
    L.set_stage(p, "pick", options=dict(also=[plain.id]))
    out = T.save(p, "Two blob pickers")
    assert [x["type"] for x in out["template"]["pickers"]] == ["Pick"] and not out["left_out"]
    assert out["template"]["pickers"][0]["settings"]["diameter_a"] == 150.0
    with pytest.raises(ValueError, match="nothing to save"):
        L.set_stage(p, "pick", options=dict(also=[]))
        T.save(p, "Empty")



def test_template_pickers_keep_no_gate_and_each_entry_is_made_once(tmp_path):
    from celeris import scheduler
    p, s = _session(tmp_path)
    pk = scheduler.queue_job(p, "Pick", dict(micrographs=s["mc"].id), dict(diameter_a=150.0, figures="none"), "two")
    p.set_params(p.job(pk.id), curate=s["mc"].id)            # (the session's gate job, as the gate writes it)
    L.set_stage(p, "pick", options=dict(also=[pk.id]))
    out = T.save(p, "Gate-free")
    assert "curate" not in out["template"]["pickers"][0]["settings"]
    assert T._key(dict(type="Pick", key="a")) != T._key(dict(type="Pick", key="b"))
    assert T._key(dict(type="Pick")) == T._key(dict(type="Pick"))   # (an entry without a key: by its content)
