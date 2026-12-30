# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The installer's window: the guided install (install_flow) shown as a page in an application window of the computer's own
browser (Edge, Chrome, Chromium, Brave; else a tab of the default browser).

PageConsole is a Console: the flow asks, says and counts its steps as in a terminal, where every line still appears, and
the page shows the same as screens. A window that cannot be opened, or is closed, hands the questions back to the terminal.

Runs before any environment exists: standard library only. The page is served on 127.0.0.1 only, below a random path; a
request must name that path and this address (no other web page can reach it). The browser's command line, which other
accounts of the computer may see, holds another address, which leads to that path for this account only. Nothing it sends is run or read as a
file name by the server except the install folder, which the flow checks as it checks a typed one."""
from __future__ import annotations

import http.server
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
import webbrowser

from .install_flow import WARN, Console

WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
FILES = {"": ("install.html", "text/html; charset=utf-8"), "install.js": ("install.js", "text/javascript; charset=utf-8"),
         "install.css": ("install.css", "text/css; charset=utf-8"), "icon.svg": ("icon.svg", "image/svg+xml"),
         "installmap.js": ("installmap.js", "text/javascript; charset=utf-8"), "map.bin": ("installmap.bin", "application/octet-stream")}
OPEN_S = 25.0                # the page must ask for its first state within this time, else the terminal is used
POLL_S = 8.0                 # one request for the state waits at most this long
LOST_S = 12.0                # no request for this long: the window is gone (a closed one says so at once)
CLOSED_S = 2.5               # after the page said it closes (a reload says so too, and asks again at once)
WINDOW = (1040, 700)
SHOWN_ENV = "CELERIS_INSTALL_SHOWN"     # a file to make once the result was read in the window (install.bat then ends
                                        # without "Press any key")
ALONE_ENV = "CELERIS_INSTALL_ALONE"     # 1: the terminal was opened for the installer alone (install.bat, double-clicked)
WEIGHT = {"git": 4, "python": 5, "torch": 60, "celeris": 20, "test": 8, "shortcuts": 3}
CSP = ("default-src 'none'; script-src 'self'; style-src 'self' https://fonts.googleapis.com; font-src "
       "https://fonts.gstatic.com; img-src 'self' data:; connect-src 'self'; base-uri 'none'; form-action 'none'; "
       "frame-ancestors 'none'")


# ------------------------------------------------------------------------------------------------- the server
class Page:
    """What the page shows (one dict, sent whole at every change) and the answers it gives."""

    def __init__(self):
        self.cond = threading.Condition()
        self.view: dict = {"seq": 0, "phase": "look", "title": "", "rows": [], "notes": [], "steps": [], "progress": 0.0, "ask": None}
        self.answer: tuple[int, str] | None = None
        self.seen = self.closing = None         # times: the last request, a page's "I close"
        self.pages: dict[str, list] = {}        # each open page (a reload is a new one): [last request, requests waiting]
        self.closed: set[str] = set()
        self.over = False                       # no folder dialog opens any more
        self.shown = 0                          # the newest state a page says it shows
        self.token, self.door = secrets.token_urlsafe(18), secrets.token_urlsafe(18)
        self.files = {}
        for name, (file, kind) in FILES.items():        # read once: the release folder may go while the window is open
            with open(os.path.join(WEB, file), "rb") as f:
                self.files[name] = (f.read(), kind)
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self.server.daemon_threads = True
        self.host = f"127.0.0.1:{self.server.server_address[1]}"
        self.url = f"http://{self.host}/open/{self.door}"
        threading.Thread(target=self.server.serve_forever, name="install-page", daemon=True).start()

    def show(self, **change) -> None:
        with self.cond:
            self.view = {**self.view, **change, "seq": self.view["seq"] + 1}
            self.cond.notify_all()

    def lost(self) -> bool:
        """No page is there (any more)."""
        now = time.monotonic()
        with self.cond:
            if self.seen is None:
                return True
            if any(waiting or now - t <= LOST_S for t, waiting in self.pages.values()):
                return False
            return self.closing is None or now - self.closing > CLOSED_S

    def wait(self, ready, timeout: float | None = None) -> bool:
        """ready() became true; False when the window is gone (or after timeout seconds)."""
        end = None if timeout is None else time.monotonic() + timeout
        with self.cond:
            while not ready():
                if (self.seen is not None and self.lost()) or (end is not None and time.monotonic() > end):
                    return False
                self.cond.wait(0.5)
        return True

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def state(self, after: int, page: str = "") -> dict:
        with self.cond:
            self.seen = time.monotonic()
            mine = [self.seen, 1] if page in self.closed else self.pages.setdefault(page, [self.seen, 0])
            mine[1] += 1
            self.cond.notify_all()
            try:
                end = time.monotonic() + POLL_S
                while self.view["seq"] <= after and (left := end - time.monotonic()) > 0:
                    self.cond.wait(left)
                return self.view
            finally:
                mine[0] = self.seen = time.monotonic()
                mine[1] -= 1

    def said(self, name: str, body: dict) -> None:
        """A page shows state seq, or closes."""
        with self.cond:
            if name == "shown" and isinstance(body.get("seq"), int):
                self.shown = max(self.shown, body["seq"])
            elif name == "closing" and isinstance(body.get("page"), str):
                self.pages.pop(body["page"], None)
                self.closed.add(body["page"])
                self.closing = time.monotonic()
            self.cond.notify_all()

    def put(self, ask: dict, notes: list) -> None:
        with self.cond:
            self.answer = None
            self.show(phase="ask", ask=ask, notes=notes)

    def take(self, body: dict) -> bool:
        """An answer to the question now shown (one to an earlier question, or a second one, is refused)."""
        with self.cond:
            q = self.view["ask"]
            if not q or self.answer is not None or body.get("id") != q["id"] or not isinstance(body.get("value"), str) or len(body["value"]) > 4000:
                return False
            self.answer = (q["id"], body["value"])
            self.cond.notify_all()
            return True

    def _handler(self):
        page = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def _send(self, code: int, data: bytes = b"", kind: str = "text/plain; charset=utf-8"):
                self.send_response(code)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Referrer-Policy", "no-referrer")
                self.send_header("Content-Security-Policy", CSP)
                self.end_headers()
                self.wfile.write(data)

            def _name(self) -> str | None:
                """The part of the address after the random path; None for any other request."""
                path = self.path.split("?")[0].split("/", 2)
                if self.headers.get("Host") != page.host or len(path) != 3 or not secrets.compare_digest(path[1].encode(), page.token.encode()):
                    return None
                return path[2]

            def do_GET(self):
                name = self._name()
                if self.headers.get("Host") == page.host and secrets.compare_digest(self.path.encode(), f"/open/{page.door}".encode()):
                    if not same_account(self.client_address[1], page.server.server_address[1]):
                        return self._send(404, b"not found")
                    self.send_response(303)
                    self.send_header("Location", f"/{page.token}/")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Referrer-Policy", "no-referrer")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                elif name == "state":
                    m = re.search(r"[?&]after=(\d{1,9})(?:&|$)", self.path)
                    who = re.search(r"[?&]page=([\w-]{1,40})(?:&|$)", self.path)
                    view = page.state(int(m.group(1)) if m else -1, who.group(1) if who else "")
                    try:
                        self._send(200, json.dumps(view).encode("utf-8"), "application/json")
                    except OSError:                  # (the window was closed while this waited)
                        self.close_connection = True
                elif name in page.files:
                    self._send(200, *page.files[name])
                else:
                    self._send(404, b"not found")

            def do_POST(self):
                name = self._name()
                try:
                    n = int(self.headers.get("Content-Length") or 0)
                except ValueError:
                    n = -1
                data = self.rfile.read(n) if 0 <= n <= 20000 else None      # (read also when refused: Windows cuts the
                if name is None or data is None or self.headers.get("Origin") != f"http://{page.host}":   # answer otherwise)
                    self.close_connection = True
                    return self._send(403, b"refused")
                try:
                    body = json.loads(data or b"{}")
                except ValueError:
                    body = None
                if not isinstance(body, dict):
                    return self._send(400, b"not understood")
                if name in ("shown", "closing"):
                    page.said(name, body)
                    return self._send(204)
                if name == "answer":
                    return self._send(200 if page.take(body) else 409, b"{}", "application/json")
                if name == "browse":
                    start = body.get("folder")
                    return self._send(200, json.dumps({"folder": browse(start if isinstance(start, str) else "", lambda: page.over)}).encode("utf-8"),
                                      "application/json")
                return self._send(404, b"not found")
        return Handler


def same_account(port: int, to: int) -> bool:
    """The program that connected from this port of 127.0.0.1 runs under our account. Windows shows no account the command
    lines of another's programs, so there it is not asked."""
    if os.name == "nt":
        return True
    if sys.platform == "darwin":                # (lsof lists the connections of our own programs)
        try:
            r = subprocess.run(["/usr/sbin/lsof", "-nP", "-a", "-u", str(os.getuid()), f"-iTCP@127.0.0.1:{port}", "-Fn"],
                               stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.SubprocessError):
            return False
        return f"n127.0.0.1:{port}->127.0.0.1:{to}" in r.stdout.splitlines()
    mine, his = f"0100007F:{port:04X}", f"0100007F:{to:04X}"
    if sys.byteorder == "big":
        mine, his = (x.replace("0100007F", "7F000001") for x in (mine, his))
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            with open(table, encoding="ascii") as f:
                for row in map(str.split, f):
                    if len(row) > 7 and row[1].endswith(mine) and row[2].endswith(his):
                        return row[7] == str(os.getuid())
        except OSError:
            pass
    return False


# ------------------------------------------------------------------------------------------------- windows and folders
_BROWSE = """
import sys, tkinter
from tkinter import filedialog
if sys.platform == "win32":
    import ctypes
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass
root = tkinter.Tk()
root.withdraw()
root.attributes("-topmost", True)
p = filedialog.askdirectory(parent=root, initialdir=sys.argv[1], title="Where to install Celeris", mustexist=False)
sys.stdout.buffer.write((p or "").encode("utf-8"))
"""
_dialog: subprocess.Popen | None = None       # the folder dialog that is open
_dialog_lock = threading.Lock()


def _install_folder(chosen: str) -> str:
    """The folder to install to when `chosen` was picked: itself when it is empty or holds Celeris, else Celeris in it."""
    from .installer import target_state
    chosen = os.path.normpath(chosen)
    return chosen if target_state(chosen) != "other" else os.path.join(chosen, "Celeris")


def browse(start: str, over=lambda: False) -> str:
    """The system's own folder dialog; "" when it was cancelled or there is none. over(): the window is gone."""
    global _dialog
    try:
        while start and not os.path.isdir(start) and os.path.dirname(start) != start:
            start = os.path.dirname(start)
        if sys.platform == "darwin":
            cmd = ["osascript", "-e", "on run a", "-e", "activate", "-e",
                   'POSIX path of (choose folder with prompt "Where to install Celeris")', "-e", "end run"]
        else:
            cmd = [sys.executable, "-I", "-c", _BROWSE, start]
        flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
        with _dialog_lock:
            _end_dialog()                       # (one left open by a page that was loaded again)
            if over():
                return ""
            p = _dialog = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, **flags)
        chosen = p.communicate()[0].decode("utf-8", "replace").rstrip("\r\n")
        return _install_folder(chosen) if p.returncode == 0 and chosen else ""
    except OSError:
        return ""


def end_browse(page: Page) -> None:
    """The window is gone: its folder dialog closes, and no other opens."""
    with _dialog_lock:
        page.over = True
        _end_dialog()


def _end_dialog() -> None:
    global _dialog
    p, _dialog = _dialog, None
    if p is not None and p.poll() is None:
        if os.name == "nt":                     # (an environment's python.exe starts the real one)
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)
        else:
            p.kill()


def browsers(env=None) -> list[str]:
    """Programs that show a page as an application window (--app), the first that is there first."""
    env = os.environ if env is None else env
    found = []
    if os.name == "nt":
        roots = [env.get(k) for k in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA")]
        tails = (r"Microsoft\Edge\Application\msedge.exe", r"Google\Chrome\Application\chrome.exe",
                 r"BraveSoftware\Brave-Browser\Application\brave.exe", r"Chromium\Application\chrome.exe")
        found = [os.path.join(r, t) for t in tails for r in roots if r]
    elif sys.platform == "darwin":
        found = [f"{base}/Applications/{a}.app/Contents/MacOS/{a}" for a in
                 ("Google Chrome", "Microsoft Edge", "Brave Browser", "Chromium") for base in ("", os.path.expanduser("~"))]
    else:
        found = [p for p in map(shutil.which, ("google-chrome", "chromium", "chromium-browser", "microsoft-edge", "brave-browser")) if p]
    return [p for p in found if os.path.isfile(p)]


def open_window(url: str) -> bool:
    """The page in an application window, else in the default browser (which keeps running: it gets the user's
    environment, without what the installer set for its own programs)."""
    env = {k: v for k, v in os.environ.items() if not re.match(r"UV(_|$)|PYTHON|VIRTUAL_ENV|CELERIS_INSTALL_", k, re.I)}
    for program in browsers():
        try:
            flags = {"creationflags": subprocess.DETACHED_PROCESS} if os.name == "nt" else {"start_new_session": True}
            subprocess.Popen([program, f"--app={url}", f"--window-size={WINDOW[0]},{WINDOW[1]}", "--no-first-run",
                              "--no-default-browser-check"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, env=env, **flags)
            return True
        except OSError:
            continue
    try:
        return webbrowser.open(url)
    except webbrowser.Error:
        return False


def _terminal_window(show: bool) -> None:
    """Windows: the terminal behind the installer's window, put down to the taskbar or brought back; only one that a
    double-click opened for it (ALONE_ENV), not a terminal someone works in."""
    if os.name != "nt" or os.environ.get(ALONE_ENV) != "1":
        return
    try:
        import ctypes
        hwnd = ctypes.windll.kernel32.GetConsoleWindow()
        if hwnd:
            ctypes.windll.user32.ShowWindow(hwnd, 9 if show else 6)     # SW_RESTORE, SW_MINIMIZE
    except (AttributeError, OSError):
        pass


# ------------------------------------------------------------------------------------------------- the console
def question_of(question: str, default: str) -> dict:
    """A question without a screen of its own, as one: [Y/n] is two buttons, anything else a text field."""
    text = " ".join(question.split())
    m = re.search(r"\s*\[([Yy])/([Nn])\]\s*$", text)
    if m:
        return {"kind": "yesno", "title": text[:m.start()], "ok": "Yes", "cancel": "No"}
    return {"kind": "text", "title": re.sub(r"\s*\[[^\]]*\]:?\s*$|:\s*$", "", text), "ok": "Continue"}


class PageConsole(Console):
    """The terminal's Console that also fills the window. Without a window (none could be opened, or it was closed) it is
    the terminal's."""

    def __init__(self, interactive: bool, yes: bool, out=None, opener=open_window):
        super().__init__(interactive, yes, out)
        self.asked = 0
        self.notes: list[str] = []
        self.steps: list[dict] = []
        self.cancelled = False
        self.page: Page | None = None
        self._terminal = interactive                 # someone can answer in the terminal; in the window always
        try:
            self.page = Page()
        except OSError:
            return
        super().say(" The installer opens in a window of its own. Leave this one open until it is finished.")
        if not self._opened(opener):
            self._drop(" The window could not be opened: the installer continues here.")
            return
        self.interactive = True
        _terminal_window(False)

    def _opened(self, opener) -> bool:
        """The page asked for its first state within OPEN_S (a default browser may return only when it is closed, so
        it is started aside)."""
        page, said = self.page, []

        def start():
            try:
                said.append(bool(opener(page.url)))
            except Exception:                        # noqa: BLE001 - no window: the terminal
                said.append(False)
            with page.cond:
                page.cond.notify_all()
        threading.Thread(target=start, name="install-window", daemon=True).start()
        page.wait(lambda: page.seen is not None or said == [False], OPEN_S)
        return page.seen is not None

    def _drop(self, why: str = "") -> None:
        page, self.page = self.page, None
        if page is None:
            return
        self.interactive = self._terminal
        end_browse(page)
        page.show(phase="gone", ask=None)            # (a page that comes back later says where to go on)
        threading.Thread(target=lambda: (time.sleep(2 * POLL_S), page.close()), daemon=True).start()
        _terminal_window(True)
        if why:
            super().say(why)

    def _show(self, **change) -> None:
        if self.page is not None and self.page.lost():
            self._drop()                             # (closed during the work: the terminal comes back and has all of it)
        if self.page is not None:
            self.page.show(**change)

    # what the flow says
    def say(self, text: str = "") -> None:
        super().say(text)
        t = text.strip()
        if not t:
            self.notes = []                          # (an empty line ends a part of the text)
        elif not set(t) <= {"─", "-"} and not t.startswith("dry run: "):
            self.notes = [*self.notes, t]
            self._show(notes=self.notes)

    def opening(self, title: str) -> None:
        super().opening(title)
        self.notes = []
        self._show(phase="look", title=title, notes=[])

    def summary(self, lines: list, ok: bool = True) -> None:
        super().summary(lines, ok)
        rows: list[dict] = []
        for ln in lines:
            label, value, mark = getattr(ln, "parts", (None, "", ""))
            if label is None:
                continue
            row = {"label": label, "value": value, "mark": mark[1:].strip(), "state": "" if not mark else "warn" if mark[0] == WARN else "ok"}
            if not label and not mark and rows:
                rows[-1]["value"] += " " + value     # a continuation line
            else:
                rows.append(row)
        self.notes = []
        self._show(rows=rows, notes=[])
        if self.page is not None and ok and not self.yes:
            good = all(r["state"] != "warn" for r in rows)
            self._page_answer({"kind": "go", "title": "This computer is ready for Celeris" if good else "What was found on this computer",
                               "ok": "Continue", "rows": True}, "")

    def plan(self, labels: list[tuple[str, str]]) -> None:
        super().plan(labels)
        self.steps = [{"key": k, "label": label, "state": "wait", "text": ""} for k, label in labels]
        self._show(phase="work", steps=self.steps, progress=0.0)

    def _step_now(self, state: str, text: str, part: float = 0.0) -> None:
        if self.current is None or self.page is None:
            return
        steps = [dict(s) for s in self.steps]
        steps[self.current].update(state=state, text=text)
        self.steps = steps
        total = sum(WEIGHT.get(s["key"], 5) for s in steps)
        done = sum(WEIGHT.get(s["key"], 5) * (1.0 if s["state"] == "done" else part if i == self.current else 0.0)
                   for i, s in enumerate(steps))
        self._show(steps=steps, progress=max(self.page.view["progress"], done / total))

    current: int | None = None

    def step(self, n: int, total: int, label: str) -> None:
        super().step(n, total, label)
        self.current = n - 1 if 0 < n <= len(self.steps) else None
        self._step_now("run", "")

    def status(self, text: str) -> None:
        super().status(text)
        m = re.match(r"(\d+) %", text)
        if m:
            self._step_now("run", text, 0.8 * min(int(m.group(1)), 100) / 100)
        else:
            self._step_now("run", text.rstrip(" ."), 0.8)

    def end(self, word: str = "done") -> None:
        super().end(word)
        bad = word in ("did not finish", "did not pass", "gave no result", "not all made")
        self._step_now("fail" if bad else "done", "" if word == "done" else word)
        self.current = None

    def live(self, text: str) -> None:
        super().live(text)
        self._show(notes=[*self.notes, text.strip()])

    # what the flow asks
    def ask(self, question: str, default: str, **ui) -> str:
        if self.yes or self.page is None:
            return super().ask(question, default)
        q = {**question_of(question, default), **ui}
        if "terms" in ui:
            self.notes = []                          # (the terms are the screen's own text)
        answer = self._page_answer(q, default)
        if answer is None:
            return super().ask(question, default)
        super().say(f"{question}{answer}")           # (the terminal's text stays complete)
        self.notes = []
        return (answer if q["kind"] == "folder" and answer.strip() else answer.strip()) or default

    def _page_answer(self, q: dict, default: str) -> str | None:
        page = self.page
        self.asked += 1
        ask = {"default": default, **q, "id": self.asked}
        page.put(ask, [n for n in self.notes if not n.endswith("...")])      # ("Checking ...": it was)
        ok = page.wait(lambda: page.answer is not None and page.answer[0] == ask["id"])
        if not ok:
            self._drop(" The installer's window was closed. Answer here to go on, or close this window too to stop.")
            return None
        answer = page.answer[1]
        self.cancelled = ask["kind"] in ("yesno", "accept") and answer == "n"
        page.show(phase="look", ask=None, notes=[], rows=[] if q.get("rows") else page.view["rows"])
        return answer

    # the end
    def finish(self, code: int, failed: bool, log: str | None = None, dry: bool = False) -> None:
        super().finish(code, failed, log, dry)
        if self.page is None:
            return
        if self.cancelled and not self.steps and not failed:
            phase, title = "stopped", "Nothing was installed"
        elif code:
            phase, title = "failed", "The installation did not finish" if self.steps else "Celeris cannot be installed yet"
        else:
            phase, title = "done", "The dry run is finished" if dry else "Celeris is installed"
        page = self.page
        page.show(phase=phase, title=title, ask=None, notes=[re.sub(r"^Done\. ", "", n) for n in self.notes], log=log or "",
                  progress=1.0 if phase == "done" else page.view["progress"])
        last, read = page.view["seq"], False
        try:
            read = page.wait(lambda: page.shown >= last, 2 * POLL_S)
            path = os.environ.get(SHOWN_ENV)
            if read and path:
                with open(path, "w", encoding="ascii") as f:
                    f.write("shown\n")
            if read:
                time.sleep(0.3)                      # (the last answer leaves this process before it ends)
        except (OSError, KeyboardInterrupt):
            pass
        finally:
            end_browse(page)
            if not read:
                _terminal_window(True)
            page.close()
