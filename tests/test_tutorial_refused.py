# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A connection refused at the TCP level (busy web servers refuse some connections) is tried REFUSED_TRIES times
within seconds, then the file's next host; a refusal by the server itself (HTTP 403) still stops the download at
once."""
import threading
import urllib.error

import pytest

from celeris import tutorial as tu


class _Prog:
    def __init__(self):
        self.n = 0

    def add(self, k):
        self.n += k

    def have(self, k):
        self.n += k


def _run(tmp_path, monkeypatch, http_error, errors=None):
    data = b"x" * 1000
    f = tu.File("a.bin", ("https://busy.example/a.bin", "ftp://ftp.example/a.bin"), len(data))
    calls = []

    def http(url, have, size, stop):
        calls.append("https")
        raise errors() if errors else http_error

    def ftp(url, have, size, stop):
        calls.append("ftp")
        return False, iter([data[have:]])
    monkeypatch.setattr(tu, "_read_http", http)
    monkeypatch.setattr(tu, "_read_ftp", ftp)
    stop = threading.Event()
    waits = []
    monkeypatch.setattr(stop, "wait", lambda t=None: waits.append(t) and False)     # no back-off sleeps in the test
    part = tmp_path / "a.bin.part"
    tu._transfer(f, str(part), 0, stop, _Prog())
    return calls, part.read_bytes(), waits


def test_refused_connection_retries_then_takes_the_next_host(tmp_path, monkeypatch):
    calls, got, waits = _run(tmp_path, monkeypatch, ConnectionRefusedError(111, "Connection refused"))
    assert got == b"x" * 1000
    assert calls.count("https") == tu.REFUSED_TRIES and calls[-1] == "ftp"
    assert sum(waits) <= 10                                    # a dead host: seconds before the next host


def test_wrapped_refused_connection_too(tmp_path, monkeypatch):
    err = urllib.error.URLError(ConnectionRefusedError(111, "Connection refused"))
    calls, got, waits = _run(tmp_path, monkeypatch, err)
    assert got == b"x" * 1000 and calls.count("https") == tu.REFUSED_TRIES and calls[-1] == "ftp"
    assert sum(waits) <= 10


def test_http_403_still_stops_at_once(tmp_path, monkeypatch):
    err = urllib.error.HTTPError("https://busy.example/a.bin", 403, "Forbidden", {}, None)
    with pytest.raises(tu.DownloadError, match="refused the download"):
        _run(tmp_path, monkeypatch, err)


def test_refusals_count_in_the_retries_and_only_in_a_row(tmp_path, monkeypatch):
    """Refusals between other failures: never more than RETRIES attempts on a host, and the short refusal limit
    counts refusals in a row only (at 2: alternating refusals never reach it)."""
    monkeypatch.setattr(tu, "REFUSED_TRIES", 2)
    seq = iter([ConnectionRefusedError(111, "refused"), TimeoutError("timed out")] * 10)
    calls, got, waits = _run(tmp_path, monkeypatch, None, lambda: next(seq))
    assert got == b"x" * 1000 and calls.count("https") == tu.RETRIES and calls[-1] == "ftp"
    assert len(waits) == tu.RETRIES - 1                             # (no wait after the host's last try)


def test_a_stop_during_the_last_refused_try_is_a_stop(tmp_path, monkeypatch):
    """Stopped while the last refused connection was being made: a stop, not a failed download."""
    f = tu.File("a.bin", ("https://busy.example/a.bin",), 1000)
    stop = threading.Event()
    n = []

    def http(url, have, size, stop_):
        n.append(1)
        if len(n) == tu.REFUSED_TRIES:
            stop.set()
        raise ConnectionRefusedError(111, "Connection refused")
    monkeypatch.setattr(tu, "_read_http", http)
    monkeypatch.setattr(stop, "wait", lambda t=None: stop.is_set())
    with pytest.raises(tu.Stopped):
        tu._transfer(f, str(tmp_path / "a.bin.part"), 0, stop, _Prog())


def test_a_stop_while_the_last_host_says_not_there_is_a_stop(tmp_path, monkeypatch):
    f = tu.File("a.bin", ("https://busy.example/a.bin",), 1000)
    stop = threading.Event()

    def http(url, have, size, stop_):
        stop.set()
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
    monkeypatch.setattr(tu, "_read_http", http)
    with pytest.raises(tu.Stopped):
        tu._transfer(f, str(tmp_path / "a.bin.part"), 0, stop, _Prog())
