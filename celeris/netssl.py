# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""HTTPS to public services (RCSB, EMDB, EMPIAR, UniProt, AlphaFold DB, NCBI, GitHub, OneDep, the CZ portal) with the
certificate verified against Python's own store first and, when that fails on the certificate, against the operating
system's store.

Python's store can lack an issuer the machine trusts: a security program or company proxy that re-signs HTTPS with
its own root (installed in Windows' store, not in Python's), or a root Windows has not downloaded yet (it fetches roots
on first use, and Python lists only those already there). The browser works and every fetch here failed with
CERTIFICATE_VERIFY_FAILED (an ImportMap from a PDB id on Windows). The installer already falls back the same way
(install_survey.reachable); this is the same rule for the running program. Verification is never turned off: the
second try verifies against the system's store (the truststore package), else certifi's bundle.

Once the system's store was needed in this process it is used first for every later call. Local dashboard calls
(dashboards, jobhistory, webauth) do not come here: they talk to this account's own, often self-signed, server."""

from __future__ import annotations

import ssl
import urllib.error
import urllib.request

_SYSTEM: ssl.SSLContext | None = None           # the context that worked after Python's own store failed


def system_context() -> ssl.SSLContext | None:
    """A verifying client context on the operating system's certificate store (truststore), else on certifi's bundle;
    None when neither package is importable."""
    try:
        import truststore
        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except Exception:                                # noqa: BLE001 - not installed, or an old Python
        pass
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:                                # noqa: BLE001
        return None


def certificate_error(e: BaseException) -> bool:
    """Whether e (a URLError, an SSL error, or a chain of them) is a failed certificate verification."""
    seen = set()
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        if isinstance(e, ssl.SSLCertVerificationError) or "CERTIFICATE_VERIFY_FAILED" in str(e):
            return True
        e = getattr(e, "reason", None) if isinstance(getattr(e, "reason", None), BaseException) else \
            (e.__cause__ or e.__context__)
    return False


def _open(req, timeout, handlers, ctx, data=None):
    if not handlers and ctx is None:                 # (looked up at call time: tests replace urllib.request.urlopen)
        return urllib.request.urlopen(req, timeout=timeout) if data is None else \
            urllib.request.urlopen(req, data, timeout=timeout)
    hs = list(handlers) + ([urllib.request.HTTPSHandler(context=ctx)] if ctx is not None else [])
    return urllib.request.build_opener(*hs).open(req, data, timeout=timeout)


def allowed(purpose: str = "download"):
    """Raise siteconfig.Refused (an OSError) when the administrator's policy does not allow this purpose: "download"
    (the archives and services above: policy `downloads`) or "update" (the update check: policy `updates`). This module
    is the one door of these requests, so the policy needs no check at each caller (the FTP and Aspera transfers of
    empiar.py and tutorial.py ask siteconfig themselves)."""
    from . import siteconfig
    if purpose == "update":
        if not siteconfig.may_check_updates():
            raise siteconfig.Refused("updates", siteconfig.policy("updates")["text"])
        return
    siteconfig.require("downloads")


def urlopen(req, timeout: float | None = None, handlers=(), data=None, purpose: str = "download"):
    """urllib.request.urlopen(req, timeout=timeout) - through build_opener(*handlers) when handlers are given - that
    tries the operating system's certificate store when Python's own fails on the certificate. Raises what the last
    try raised; a failure that is not a certificate's is raised at once. Refused first (allowed: siteconfig.Refused, an
    OSError) when the administrator's policy turns downloads (purpose "download") or update checks ("update") off."""
    global _SYSTEM
    allowed(purpose)
    timeout = 60.0 if timeout is None else timeout
    if _SYSTEM is not None:
        return _open(req, timeout, handlers, _SYSTEM, data)
    try:
        return _open(req, timeout, handlers, None, data)
    except (urllib.error.URLError, ssl.SSLError) as e:
        if not certificate_error(e):
            raise
        ctx = system_context()
        if ctx is None:
            raise urllib.error.URLError(
                f"{getattr(e, 'reason', e)} - Python's certificate store does not trust this connection; install "
                "the truststore package (pip install truststore) so the operating system's certificates are used") \
                from e
        r = _open(req, timeout, handlers, ctx, data)
        _SYSTEM = ctx
        return r


def opener(*handlers):
    """A callable (req, data=None, timeout=...) -> response like build_opener(*handlers).open, with the same fallback."""
    def open_(req, data=None, timeout: float | None = None):
        return urlopen(req, timeout, handlers=handlers, data=data)
    return open_


def _reset() -> None:
    """Forget the system store's context (tests)."""
    global _SYSTEM
    _SYSTEM = None
