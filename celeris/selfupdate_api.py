# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard endpoints of the update notice (selfupdate.py; web/update.js):

    GET  /api/project/update             version, the last check (no network), the notice; ?detail=1 (the dialog): what blocks or
                                         refuses it now and what will happen to the jobs
    POST /api/project/update/check       ask origin now (within selfupdate.MIN_CHECK_S of the last check: that check's answer, and
                                         check_cached true)
    POST /api/project/update/run         {confirm: true}: update and restart, on a thread; the page follows GET's progress.
                                         {confirm: true, by: "cli", reason, agent}: the same update asked for by a script or an
                                         agent (`celeris web update`, selfupdate.request_update), refused unless this dashboard's
                                         switch allows it (selfupdate.requests_setting: lanes.yaml local update_requests,
                                         CELERIS_UPDATE_REQUESTS); who asked (audit.requester() + reason) kept as requested_by
    GET  /api/project/update/boot        {boot, pid, commit, label}: which process answers (the page's cheap poll: a new boot = the
                                         dashboard restarted, so the page reloads and its scripts match the server's code)
    POST /api/project/update/restart     {confirm: true}: restart the dashboard on the code on disk, on a thread, whatever changed
                                         (Updates.begin_restart: the queue held, verify_code, drain, the guard, exec); the
                                         page follows GET's progress; also `celeris web restart`
    POST /api/project/update/setting     {check: bool}: the automatic check for this user (lanes.yaml local update_check);
                                         {auto: bool}: automatic updates (lanes.yaml local update_auto; refused when
                                         CELERIS_UPDATE_AUTO decides, and on a dashboard on the network without a password);
                                         {requests: bool}: updates asked for by scripts and agents (lanes.yaml local
                                         update_requests; the same two refusals with CELERIS_UPDATE_REQUESTS). Both are
                                         this account's (lanes.yaml): every dashboard of it on the machine; a change of
                                         either is recorded in every served project's audit trail (dashboard.update_setting).
                                         Values must be booleans (400 otherwise)

The administrator's policy (siteconfig.py, `updates:` of the machine-wide file): under "off" /check, /run and a /restart onto
new code answer 403 with the policy's words, and /setting refuses to turn on what the policy keeps off; under "notify" /check
answers, /run and a /restart onto new code are refused. Each refusal is recorded in the audit trail of every project this
dashboard serves (software.update_refused: what was asked, the level, who).

These are not about one project: webapp.which_project ties no project to them (a page of any project may ask). POSTs need the login as every
other call (webapp.add_login), and are refused from another site's page (webapp.same_site_only). Every POST also needs the header
X-Celeris-Update, which a cross-site page cannot send without a preflight this app never allows. None takes a URL or ref.
The `by: "cli"` field only tells a script's request from the page's dialog, so that the owner's switch can refuse scripts and
agents: it is a policy for the tools that say who they are, not a lock (whoever has the login may press Update in the page).
"""
from __future__ import annotations


def router(updates):
    import os

    from fastapi import APIRouter, Body, Header, HTTPException

    from . import selfupdate

    r = APIRouter(prefix="/api/project/update")

    def asked(header: str):
        if header != "1":
            raise HTTPException(400, "send this from the dashboard's page (header X-Celeris-Update)")

    def policy_refusal(what: str, text: str):
        """403 with the policy's words, recorded (software.update_refused) in every served project's trail."""
        pol = selfupdate.siteconfig.update_policy()
        if "audit" in updates.hooks:
            try:
                updates.hooks["audit"]("software.update_refused", asked=what, policy=pol["level"], by=pol["by"] or "file",
                                       reason=text[:600])
            except Exception:               # noqa: BLE001 - the refusal stands all the same
                pass
        raise HTTPException(403, text)

    def min_check_s() -> float:
        try:
            return float(os.environ.get("CELERIS_UPDATE_MIN_CHECK_S") or selfupdate.MIN_CHECK_S)
        except ValueError:
            return selfupdate.MIN_CHECK_S

    @r.get("")
    def state(detail: bool = False):
        return updates.payload(detail)

    @r.post("/check")
    def check_now(x_celeris_update: str = Header("")):
        asked(x_celeris_update)
        if not selfupdate.siteconfig.may_check_updates():
            policy_refusal("check", selfupdate.siteconfig.update_policy()["text"])
        before = updates.result
        r = updates.check_now(min_age=min_check_s())
        return dict(updates.payload(), check_cached=bool(before is not None and r is before))

    @r.post("/run")
    def run(body: dict = Body(...), x_celeris_update: str = Header("")):
        if x_celeris_update != "1" or body.get("confirm") is not True:
            raise HTTPException(400, "an update must be confirmed from the dashboard's dialog")
        if not selfupdate.siteconfig.may_apply_updates():
            policy_refusal("update" if body.get("by") is None else "update (celeris web update)", selfupdate.siteconfig.update_policy()["text"])
        by = None
        if body.get("by") is not None:              # a script or an agent (celeris web update): only when the owner allows it
            if body.get("by") != "cli":
                raise HTTPException(400, "by: only \"cli\" (celeris web update)")
            if not selfupdate.requests_setting()[0]:
                raise HTTPException(409, selfupdate.REQUESTS_OFF)
            from . import audit
            by = dict(audit.requester(), via="cli")
            reason = audit._clean(body.get("reason"), 300) if body.get("reason") else ""
            if reason:
                by["reason"] = reason
            ag = body.get("agent") if isinstance(body.get("agent"), dict) else {}
            ag = {k: audit._clean(ag[k]) for k in ("name", "model", "session", "client") if ag.get(k)}
            if ag and not by.get("agent"):          # (what the CLI's environment says it is: not verified)
                by["agent"] = dict(ag, declared=True)
        ok, why = updates.begin(by=by)
        if not ok:
            raise HTTPException(409, why)
        return updates.payload()

    @r.get("/boot")
    def boot():
        from fastapi.responses import JSONResponse
        return JSONResponse(updates.boot_payload(), headers={"Cache-Control": "no-store"})

    @r.post("/restart")
    def restart(body: dict = Body(...), x_celeris_update: str = Header("")):
        if x_celeris_update != "1" or body.get("confirm") is not True:
            raise HTTPException(400, "a restart must be confirmed (the dashboard's dialog, or celeris web restart)")
        from . import audit
        no = updates.restart_policy_refused(selfupdate.install())
        if no:
            policy_refusal("restart onto new code", no)
        ok, why = updates.begin_restart(by=audit.requester())
        if not ok:
            raise HTTPException(409, why)
        return updates.payload()

    @r.post("/setting")
    def setting(body: dict = Body(...), x_celeris_update: str = Header("")):
        asked(x_celeris_update)
        for k in ("auto", "check", "requests"):
            if k in body and not isinstance(body[k], bool):
                raise HTTPException(400, f"{k}: true or false")
        pol = selfupdate.siteconfig.update_policy()
        if (body.get("check") is True and pol["level"] == "off") or (pol["level"] != "allowed" and (body.get("auto") is True
                                                                                               or body.get("requests") is True)):
            policy_refusal("setting " + ", ".join(k for k in ("check", "auto", "requests") if body.get(k) is True), pol["text"])
        was = dict(auto=selfupdate.auto_setting()[0], requests=selfupdate.requests_setting()[0])
        if "auto" in body:                  # (every refusal before anything is saved: a 409 changes nothing)
            auto_by = selfupdate.auto_setting()[1]
            if auto_by == "container":
                raise HTTPException(409, "To update a container, pull the new Celeris image and start a container from it.")
            if auto_by == "env":
                raise HTTPException(409, "CELERIS_UPDATE_AUTO in this dashboard's environment decides automatic updates")
            if updates.network_open():
                raise HTTPException(409, "This dashboard listens on the network without a password: automatic updates are "
                                         "set in lanes.yaml or with CELERIS_UPDATE_AUTO, not from the page.")
        if "requests" in body:
            if selfupdate.requests_setting()[1] == "env":
                raise HTTPException(409, "CELERIS_UPDATE_REQUESTS in this dashboard's environment decides updates asked for by scripts")
            if updates.network_open() and body["requests"]:
                raise HTTPException(409, "This dashboard listens on the network without a password: updates asked for by scripts "
                                         "are set in lanes.yaml or with CELERIS_UPDATE_REQUESTS, not from the page.")
        locked = [k for k in ("auto", "check", "requests") if k in body and selfupdate.siteconfig.locked_local("update_" + k)]
        if locked:                          # (the administrator's locked value: a saved one would never be used)
            raise HTTPException(403, f"update_{locked[0]}: {selfupdate.siteconfig.MANAGED} The administrator's configuration "
                                     f"({selfupdate.siteconfig.path()}) sets it for every account.")
        if "auto" in body:
            selfupdate.save_auto_setting(bool(body["auto"]))
        if "requests" in body:
            selfupdate.save_requests_setting(bool(body["requests"]))
        if "check" in body:
            selfupdate.save_check_setting(bool(body["check"]))
        for k, name in (("auto", "update_auto"), ("requests", "update_requests")):
            if k in body and body[k] != was[k] and "audit" in updates.hooks:      # (every served project's trail: who, what)
                try:
                    updates.hooks["audit"]("dashboard.update_setting", setting=name, on=body[k], scope="every dashboard of this account")
                except Exception:           # noqa: BLE001 - the setting is saved all the same
                    pass
        updates.wake.set()
        return updates.payload()

    return r
