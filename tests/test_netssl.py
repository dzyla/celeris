# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""netssl: a failed certificate check is tried again on the operating system's store; nothing else is retried, and
verification is never turned off (an ImportMap from a PDB id on Windows failed with CERTIFICATE_VERIFY_FAILED while the
browser reached RCSB)."""
import ssl
import urllib.error
import urllib.request

import pytest

from celeris import netssl


def _cert_error():
    return urllib.error.URLError(ssl.SSLCertVerificationError(
        1, "[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: unable to get local issuer certificate"))


@pytest.fixture(autouse=True)
def fresh():
    netssl._reset()
    yield
    netssl._reset()


class _Opener:
    def __init__(self, calls, handlers):
        self.calls, self.handlers = calls, handlers

    def open(self, req, data=None, timeout=None):
        ctx = next((h._context for h in self.handlers if isinstance(h, urllib.request.HTTPSHandler)), None)
        self.calls.append(("opener", ctx))
        return "answer"


def test_certificate_failure_is_tried_on_the_system_store_and_remembered(monkeypatch):
    calls = []
    system = ssl.create_default_context()

    def plain(req, data=None, timeout=None):
        calls.append(("plain", None))
        raise _cert_error()
    monkeypatch.setattr(urllib.request, "urlopen", plain)
    monkeypatch.setattr(urllib.request, "build_opener", lambda *h: _Opener(calls, h))
    monkeypatch.setattr(netssl, "system_context", lambda: system)
    assert netssl.urlopen("https://data.rcsb.org/rest/v1/core/entry/8UUP", timeout=5) == "answer"
    assert calls == [("plain", None), ("opener", system)]
    assert system.verify_mode == ssl.CERT_REQUIRED and system.check_hostname      # verification stays on
    calls.clear()
    netssl.urlopen("https://www.ebi.ac.uk/emdb/api/entry/map/EMD-1", timeout=5)
    assert calls == [("opener", system)]                     # the system's store first from now on


def test_other_failures_are_not_retried(monkeypatch):
    calls = []

    def offline(req, data=None, timeout=None):
        calls.append(1)
        raise urllib.error.URLError(OSError("Network is unreachable"))
    monkeypatch.setattr(urllib.request, "urlopen", offline)
    monkeypatch.setattr(netssl, "system_context", lambda: pytest.fail("no retry for a network failure"))
    with pytest.raises(urllib.error.URLError, match="unreachable"):
        netssl.urlopen("https://example.org/x", timeout=1)
    assert calls == [1]


def test_without_a_system_store_the_error_says_what_to_install(monkeypatch):
    def plain(req, data=None, timeout=None):
        raise _cert_error()
    monkeypatch.setattr(urllib.request, "urlopen", plain)
    monkeypatch.setattr(netssl, "system_context", lambda: None)
    with pytest.raises(urllib.error.URLError, match="truststore"):
        netssl.urlopen("https://example.org/x", timeout=1)
    assert netssl._SYSTEM is None


def test_opener_keeps_its_handlers(monkeypatch):
    calls, seen = [], []

    class Redirect(urllib.request.HTTPRedirectHandler):
        pass

    def build(*h):
        seen.append(h)
        o = _Opener(calls, h)
        if len(seen) == 1:                                    # the first try: Python's store fails
            def fail(req, data=None, timeout=None):
                raise _cert_error()
            o.open = fail
        return o
    system = ssl.create_default_context()
    monkeypatch.setattr(urllib.request, "build_opener", build)
    monkeypatch.setattr(netssl, "system_context", lambda: system)
    assert netssl.opener(Redirect)("https://example.org/x", timeout=1) == "answer"
    assert seen[0] == (Redirect,) and seen[1][0] is Redirect and seen[1][1]._context is system


def test_certificate_error_reads_wrapped_causes():
    assert netssl.certificate_error(_cert_error())
    try:
        try:
            raise _cert_error()
        except urllib.error.URLError as e:
            raise ValueError("PDB 8UUP: its entry record could not be read") from e
    except ValueError as v:
        assert netssl.certificate_error(v)
    assert not netssl.certificate_error(urllib.error.URLError(OSError("timed out")))
