# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The installer's window (celeris/install_page.py): the real flow with the page's requests made here; no browser."""
import http.client
import json
import os
import re
import shutil
import subprocess
import threading
import time

import pytest

from celeris import install_flow as F
from celeris import install_page as P
from celeris.install_survey import GPU, System

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NODE = shutil.which("node")


class Client:
    """What install.js does: asks for the state, answers."""

    def __init__(self, url, name="one"):
        self.host, way = re.fullmatch(r"http://([^/]+)(/open/.+)", url).groups()
        self.name, self.shown = name, True
        code, _, h = self.call("GET", way)
        assert code == 303
        self.base = h["Location"]

    def other(self, name):
        """A second page at the same address (another tab, a reload)."""
        c = object.__new__(Client)
        c.__dict__.update(self.__dict__, name=name)
        return c

    def call(self, method, path, body=None, **headers):
        c = http.client.HTTPConnection(self.host, timeout=30)
        try:
            h = {"Origin": f"http://{self.host}", **headers} if method == "POST" else headers
            c.request(method, path, body=None if body is None else json.dumps(body), headers=h)
            r = c.getresponse()
            return r.status, r.read(), dict(r.getheaders())
        finally:
            c.close()

    def state(self, after=-1):
        code, data, _ = self.call("GET", f"{self.base}state?after={after}&page={self.name}")
        assert code == 200
        v = json.loads(data)
        if self.shown and v["phase"] in ("done", "failed", "stopped"):
            assert self.call("POST", self.base + "shown", {"seq": v["seq"]})[0] == 204
        return v

    def closing(self):
        return self.call("POST", self.base + "closing", {"page": self.name})[0]

    def until(self, ready, after=-1, seconds=30):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            v = self.state(after)
            after = v["seq"]
            if ready(v):
                return v
        raise AssertionError(v)

    def answer(self, v, value):
        return self.call("POST", self.base + "answer", {"id": v["ask"]["id"], "value": value})[0]


@pytest.fixture
def window(monkeypatch, tmp_path):
    """start(*argv) runs the installer in a thread with a window; returns its client."""
    home = tmp_path / "home"
    home.mkdir()
    for k in ("HOME", "USERPROFILE", "LOCALAPPDATA", "XDG_DATA_HOME"):
        monkeypatch.setenv(k, str(home))
    gpu = GPU("nvidia", "NVIDIA GeForce RTX 5080", 16.0, driver="591.44", arch="")
    state = {"system": System("linux", "Linux", "x86_64", False, None, "A processor", 16, 64.0, None, [gpu]), "free": 500.0, "rc": []}
    monkeypatch.setattr(F, "survey", lambda *a, **k: state["system"])
    monkeypatch.setattr(F, "reachable", lambda urls=None, **k: {u: "ok" for u in urls})
    monkeypatch.setattr(F, "free_disk_gb", lambda p: state["free"])
    monkeypatch.setattr(F, "_terminal_ok", lambda: False)
    monkeypatch.setattr(F, "_git_program", lambda: None)
    monkeypatch.setattr(P, "_terminal_window", lambda show: None)
    monkeypatch.setattr(P, "POLL_S", 1.0)
    clients = []
    real = P.PageConsole.__init__

    def opener(url):
        c = Client(url)
        c.state()
        clients.append(c)
        return True
    monkeypatch.setattr(P.PageConsole, "__init__", lambda self, interactive, yes, out=None: real(self, interactive, yes, out, opener))

    def start(*argv):
        t = threading.Thread(target=lambda: state["rc"].append(F.main(["--window", "--dry-run", *argv])), daemon=True)
        t.start()
        end = time.monotonic() + 60             # (the first window of a run starts cold: 20 s was short on CI's macOS)
        while not clients and time.monotonic() < end:
            time.sleep(0.02)
        state["thread"] = t
        assert clients, "the installer window did not open within 60 s"
        return clients[0]
    state["start"] = start
    return state


def _ask(c, v=None):
    n = v["ask"]["id"] if v else 0
    return c.until(lambda s: s["ask"] is not None and s["ask"]["id"] > n)        # (none between two questions)


def test_the_whole_install(window, tmp_path, monkeypatch):
    """The window from the first question to the end of a dry run into a new folder. The dry run writes its record and
    log and copies nothing: it had copied this checkout (~480 MB) into the new folder, which on a loaded network disk
    took longer than the 30 s the test waits for the end."""
    shown = tmp_path / "shown"
    monkeypatch.setenv(P.SHOWN_ENV, str(shown))
    c = window["start"]()
    v = _ask(c)
    assert v["ask"]["kind"] == "go" and {r["label"]: r["state"] for r in v["rows"]}["Memory"] == "ok"
    assert any("RTX 5080" in r["value"] for r in v["rows"])
    assert c.answer(v, "") == 200
    v = _ask(c, v)
    from celeris import terms
    assert v["ask"]["kind"] == "accept" and v["ask"]["terms"] == list(terms.SUMMARY) and v["notes"] == []
    assert c.answer(v, "") == 200
    v = _ask(c, v)
    assert v["ask"]["kind"] == "folder" and v["ask"]["folder"]
    other = tmp_path / "full"
    other.mkdir()
    (other / "mine.txt").write_text("x" * 100, encoding="utf-8")
    assert c.answer(v, str(other)) == 200
    again = _ask(c, v)                                       # refused: asked again, with the reason
    assert again["ask"]["kind"] == "folder" and "already holds other files" in " ".join(again["notes"])
    assert c.answer(v, "late") == 409                        # (an answer to the question before)
    assert c.answer(again, str(tmp_path / "new" / "Celeris")) == 200
    v = _ask(c, again)
    assert v["ask"]["ok"] == "Install" and str(tmp_path / "new") in " ".join(v["notes"]) and not any(n.endswith("...") for n in v["notes"])
    assert c.answer(v, "y") == 200
    v = c.until(lambda s: s["phase"] in ("done", "failed"))
    assert v["phase"] == "done" and v["progress"] == 1.0 and [s["state"] for s in v["steps"]] == ["done"] * 5
    window["thread"].join(20)
    assert window["rc"] == [0] and shown.exists()
    target = tmp_path / "new" / "Celeris"                    # a dry run: its record and log, no copy of the release
    assert sorted(os.listdir(target)) == ["install.json", "install.log"], sorted(os.listdir(target))
    from celeris import installer
    assert installer.read_record(str(target))["dry_run"] is True


def test_from_git_unreachable_installs_this_folder(window, tmp_path, monkeypatch):
    """The window's "From git" on a new install whose repository this computer cannot read (a private one, or none at
    the default address): the Ready to install screen says the folder's files would be installed; the dry run copies
    nothing."""
    from celeris import installer, siteconfig
    monkeypatch.setattr(F, "_git_program", lambda: "git")
    monkeypatch.setattr(installer, "default_git_url", lambda source: str(tmp_path / "private.git"))
    monkeypatch.setattr(siteconfig, "can_write_system", lambda: False)
    prefix = tmp_path / "p"
    c = window["start"]("--prefix", str(prefix))
    v = _ask(c)
    c.answer(v, "")                                          # the summary
    v = _ask(c, v)
    c.answer(v, "")                                          # the licence
    v = _ask(c, v)
    assert v["ask"]["kind"] == "choice" and "From git" in [o["label"] for o in v["ask"]["options"]]
    c.answer(v, "2")
    v = _ask(c, v)
    assert v["ask"]["title"] == "Which repository?"
    c.answer(v, "")
    v = _ask(c, v)
    assert v["ask"]["title"] == "Which branch?"
    c.answer(v, "main")
    v = _ask(c, v)
    notes = " ".join(v["notes"])
    assert v["ask"]["ok"] == "Install" and "would be installed from this folder" in notes and "could not be read" in notes
    c.answer(v, "y")
    v = c.until(lambda s: s["phase"] in ("done", "failed"))
    assert v["phase"] == "done"
    window["thread"].join(20)
    assert window["rc"] == [0] and not (prefix / "app").exists()


def test_not_accepting_installs_nothing(window, tmp_path):
    c = window["start"]("--prefix", str(tmp_path / "p"))
    v = _ask(c)
    c.answer(v, "")
    v = _ask(c, v)
    c.answer(v, "n")
    v = c.until(lambda s: s["phase"] not in ("look", "ask"))
    assert v["phase"] == "stopped" and v["title"] == "Nothing was installed"
    window["thread"].join(20)
    assert window["rc"] == [1]


def test_a_stop_names_the_reason_and_the_log(window, tmp_path):
    window["free"] = 2.0
    c = window["start"]("--prefix", str(tmp_path / "p"))
    v = None
    for _ in range(2):
        v = _ask(c, v)
        c.answer(v, "")
    v = c.until(lambda s: s["phase"] not in ("look", "ask"))
    assert v["phase"] == "failed" and "not enough free disk space" in " ".join(v["notes"]) and os.path.basename(v["log"]) == F.LOG


def test_a_closed_window_hands_over_to_the_terminal(window, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(F, "_terminal_ok", lambda: True)
    answers = iter(["", "n"])
    monkeypatch.setattr(F, "_terminal_line", lambda: next(answers))
    monkeypatch.setattr(P, "CLOSED_S", 0.2)
    c = window["start"]("--prefix", str(tmp_path / "p"))
    v = _ask(c)
    c.answer(v, "")
    _ask(c, v)
    reloaded = c.other("two")
    reloaded.state()                                         # a page loaded again: the old one's "I close" ends nothing
    assert c.closing() == 204
    time.sleep(1.5)
    assert window["thread"].is_alive() and reloaded.state()["ask"]["kind"] == "accept"
    assert reloaded.closing() == 204
    window["thread"].join(30)
    assert window["rc"] == [1]
    out = capsys.readouterr().out
    assert "window was closed" in out and "Nothing was installed." in out


def test_one_answer_per_question(window, tmp_path):
    c = window["start"]("--prefix", str(tmp_path / "p"))
    v = _ask(c)
    page = threading.Barrier(2)
    got = []

    def say(value):
        page.wait()
        got.append(c.answer(v, value))
    ts = [threading.Thread(target=say, args=(x,)) for x in ("", "n")]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert sorted(got) == [200, 409]
    v = _ask(c, v)
    assert c.call("POST", c.base + "answer", {"id": v["ask"]["id"], "value": "x" * 5000})[0] == 409     # (still open)
    assert c.answer(v, "n") == 200


def test_a_result_nobody_saw_is_not_taken_for_read(window, tmp_path, monkeypatch):
    """The window got the last state and was closed before it showed it: install.bat waits with its own text."""
    shown = tmp_path / "shown"
    monkeypatch.setenv(P.SHOWN_ENV, str(shown))
    c = window["start"]("--prefix", str(tmp_path / "p"))
    c.shown = False
    v = _ask(c)
    c.answer(v, "")
    c.answer(_ask(c, v), "n")
    c.until(lambda s: s["phase"] == "stopped")
    c.closing()
    window["thread"].join(30)
    assert window["rc"] == [1] and not shown.exists()


def test_the_address_in_the_browsers_command_line_is_this_accounts(monkeypatch):
    """Other accounts may read a command line: the address in it leads only this account's programs to the page."""
    page = P.Page()
    try:
        Client(page.url).state()                             # (asked of the system, for this very connection)
        assert page.token not in page.url and not page.lost()
        if os.name != "nt":
            uid = os.getuid()
            monkeypatch.setattr(os, "getuid", lambda: uid + 1)
        else:
            monkeypatch.setattr(P, "same_account", lambda port, to: False)
        with pytest.raises(AssertionError):
            Client(page.url)
    finally:
        page.close()


def test_no_folder_dialog_after_the_window(monkeypatch):
    page = P.Page()
    try:
        monkeypatch.setattr(P.subprocess, "Popen", lambda *a, **k: pytest.fail("a dialog was opened"))
        P.end_browse(page)
        assert P.browse("", lambda: page.over) == ""
    finally:
        page.close()


def test_a_browser_that_never_returns(monkeypatch, capsys):
    monkeypatch.setattr(P, "OPEN_S", 0.5)
    t0 = time.monotonic()
    con = P.PageConsole(True, False, opener=lambda url: time.sleep(5) or True)
    assert con.page is None and time.monotonic() - t0 < 4 and "continues here" in capsys.readouterr().out


def test_the_end_of_the_terminal_is_not_a_yes(monkeypatch):
    import io
    monkeypatch.setattr(F, "_open_terminal", lambda: io.StringIO(""))
    with pytest.raises(F.InstallError, match="No answer"):
        F.Console(True, False).ask(" Press Enter to accept ", "y")
    monkeypatch.setattr(F, "_open_terminal", lambda: io.StringIO("\n"))
    assert F.Console(True, False).ask(" Press Enter to accept ", "y") == "y"


def test_no_window_means_the_terminal(monkeypatch, capsys):
    con = P.PageConsole(True, False, opener=lambda url: False)
    monkeypatch.setattr(F, "_terminal_line", lambda: "typed\n")
    assert con.page is None and con.ask(" A folder: ", "x", kind="folder") == "typed"
    assert "continues here" in capsys.readouterr().out


def test_when_the_window_is_used(monkeypatch):
    made = []
    monkeypatch.setattr(P, "PageConsole", lambda interactive, yes: made.append(1) or F.Console(interactive, yes))
    monkeypatch.setattr(F, "_terminal_ok", lambda: False)
    for k in ("SSH_CONNECTION", "SSH_TTY", F.WINDOW_ENV):
        monkeypatch.delenv(k, raising=False)

    def used(*argv):
        made.clear()
        F._console(F._parse(list(argv)))
        return bool(made)
    assert not used() and used("--window")
    monkeypatch.setenv(F.WINDOW_ENV, "1")
    assert used() and not used("--text") and not used("--yes") and not used("--uninstall") and not used("--cluster")
    monkeypatch.setenv("SSH_CONNECTION", "1 2 3 4")
    assert not used()


def test_only_the_window_itself_is_answered(monkeypatch):
    page = P.Page()
    try:
        c = Client(page.url)
        code, html, h = c.call("GET", c.base)
        assert code == 200 and b"install.js" in html and "default-src 'none'" in h["Content-Security-Policy"]
        code, js, h = c.call("GET", c.base + "installmap.js")
        assert code == 200 and h["Content-Type"].startswith("text/javascript") and b"InstallMap" in js
        code, atoms, h = c.call("GET", c.base + "map.bin")
        assert code == 200 and h["Content-Type"] == "application/octet-stream" and len(atoms) < 40000
        assert c.call("GET", "/")[0] == 404 and c.call("GET", "/guess/state")[0] == 404
        assert c.call("GET", c.base + "../install_page.py")[0] == 404
        assert c.call("GET", c.base, Host="evil.example")[0] == 404                   # (a name pointed at 127.0.0.1)
        assert c.call("POST", c.base + "answer", {"id": 1, "value": ""}, Origin="http://evil.example")[0] == 403
        assert c.call("POST", "/guess/browse", {})[0] == 403
        assert c.call("POST", c.base + "answer", {"id": 1, "value": ""})[0] == 409    # (nothing is asked)
    finally:
        page.close()


def test_the_page_names_no_html_and_its_files_are_there():
    js = open(os.path.join(P.WEB, "install.js"), encoding="utf-8").read()
    assert "innerHTML" not in js and "insertAdjacentHTML" not in js and "eval(" not in js
    for file, _ in P.FILES.values():
        assert os.path.isfile(os.path.join(P.WEB, file)), file
    pic = open(os.path.join(P.WEB, "installmap.js"), encoding="utf-8").read()
    assert "fetch(" not in pic and "innerHTML" not in pic and len(pic.encode()) < 24000
    assert '"web/*.bin"' in open(os.path.join(ROOT, "pyproject.toml"), encoding="utf-8").read()       # (in the wheel too)


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_the_picture_turns_with_the_hand_and_stays_in_its_box():
    src = r"""
const M = require(process.argv[1]);
const apply = (R, p) => [0, 1, 2].map(i => R[3 * i] * p[0] + R[3 * i + 1] * p[1] + R[3 * i + 2] * p[2]);
// the object's point that faces the viewer (view z), and where it is in the view after a drag of dx, dy screen pixels
const facing = v => { const R = M.rotation(v.yaw, v.pitch); return [R[6], R[7], R[8]]; };
const after = (v, dx, dy) => { const p = facing(v), w = {...v}; M.drag(w, dx, dy); return apply(M.rotation(w.yaw, w.pitch), p); };
const views = [{yaw: 0, pitch: 0}, {yaw: .6, pitch: .32}, {yaw: -2, pitch: -.9}, {yaw: 3, pitch: 1.2}];
const R = M.rotation(.7, -.4), det = R[0] * (R[4] * R[8] - R[5] * R[7]) - R[1] * (R[3] * R[8] - R[5] * R[6]) + R[2] * (R[3] * R[7] - R[4] * R[6]);
const b = M.build(M.read(new Uint8Array(require("fs").readFileSync(process.argv[2]))));
process.stdout.write(JSON.stringify({
  right: views.map(v => after(v, 20, 0)), up: views.map(v => after(v, 0, -20)), det,
  edge: b.edge, reach: b.reach, lowest: M.LOWEST, atoms: b.atoms,
  inside: b.levels.map(l => l.data.reduce((s, x) => s + (x >= 1), 0) * l.vox ** 3),
}));
"""
    r = subprocess.run([NODE, "-e", src, os.path.join(P.WEB, "installmap.js"), os.path.join(P.WEB, "installmap.bin")], capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    o = json.loads(r.stdout)
    assert abs(o["det"] - 1) < 1e-9
    assert all(p[0] > 0.05 and abs(p[1]) < 0.5 * p[0] for p in o["right"])  # dragged right: the near surface goes right
    assert all(p[1] > 0.1 for p in o["up"])                                # dragged up: it goes up
    assert all(e < o["lowest"] for e in o["edge"])                         # no contour drawn touches the box
    assert all(0 < r < 30 for r in o["reach"]) and o["atoms"] > 1000
    assert max(o["inside"]) < 1.05 * min(o["inside"])                     # one contour level: the same volume at each


def test_the_picture_draws_and_stands_still():
    """In a browser (software WebGL): the map is drawn, nothing fails, and with reduced motion the picture settles."""
    pytest.importorskip("playwright.sync_api")
    Image = pytest.importorskip("PIL.Image")
    import io
    from playwright.sync_api import sync_playwright
    page = P.Page()
    try:
        page.show(phase="done", title="Celeris is installed", notes=[], steps=[], progress=1.0)
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            pg = b.new_context(viewport={"width": 1040, "height": 700}, reduced_motion="reduce").new_page()
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.on("console", lambda m: errs.append(m.text) if m.text.startswith("map:") else None)
            pg.goto(page.url)
            shots, end = [], time.monotonic() + 90
            while time.monotonic() < end and (len(shots) < 2 or shots[-1] != shots[-2]):
                time.sleep(2)
                shots.append(pg.locator("#map").screenshot())
            hidden = pg.evaluate("document.getElementById('map').hidden")
            b.close()
        assert not errs and not hidden, errs
        assert shots[-1] == shots[-2]                                       # still: the same picture twice
        px = Image.open(io.BytesIO(shots[-1])).convert("RGB")
        data = px.tobytes()
        lit = sum(1 for i in range(0, len(data), 3) if max(data[i:i + 3]) > 60)
        assert lit > 0.05 * px.width * px.height                            # (the background is #0E1014)
    finally:
        page.close()


def test_a_chosen_folder(tmp_path):
    (tmp_path / "x.txt").write_text("y" * 50, encoding="utf-8")
    assert P._install_folder(str(tmp_path)) == os.path.join(str(tmp_path), "Celeris")
    (tmp_path / "empty").mkdir()
    assert P._install_folder(str(tmp_path / "empty")) == str(tmp_path / "empty")


def test_questions_without_a_screen_of_their_own():
    assert P.question_of(" Continue? [Y/n] ", "y") == {"kind": "yesno", "title": "Continue?", "ok": "Yes", "cancel": "No"}
    assert P.question_of(" Branch [Enter = main]: ", "main")["title"] == "Branch"


def test_the_terminal_lines_in_colour():
    assert F.paint(" 1/5  Python 3.12 .......... done\n").count("\x1b[0m") == 3
    assert "\x1b[33m! not used" in F.paint("   GPU         Old card      ! not used: too old\n")
    assert re.sub(r"\x1b\[[\d;]*m", "", F.paint(" Celeris 0.4.0 installer\n")) == " Celeris 0.4.0 installer\n"
    assert F._colours_ok(type("T", (), {"isatty": lambda self: True})(), {"NO_COLOR": "1"}) is False
