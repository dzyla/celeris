# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Who may do what in the dashboard of a project with users (users.py, docs/multi-user.md).

ROUTES is the explicit table of every route that changes something (POST / PUT / PATCH / DELETE) -> the permission it
needs: read (any user: it only computes or reads), edit, remove, manage (people, the project's login settings), sign,
dashboard (the dashboard itself and the OS account's settings: open another project, update the software, clusters,
the machine's GPU settings), public (the login). A route missing from the table is refused (fail closed);
tests/test_multiuser.py walks app.routes and fails on any changing route missing here. GET requests only read: any
user of the project may make them, except GET_RULES' routes and the catalog's own files (CATALOG_RULE: project.db and
its backups, an editor's). Rules may depend on the body (read_if: a request that only previews; a lease on
the job an interactive editor changes).

Access (an ASGI middleware) applies it to a project with users: a session of that project (cookie, or X-Celeris-User /
X-Celeris-Password for scripts) or 401; the rule's permission or 403; the edit lease of an interactive editor or 423;
then the request runs with the user as the audit trail's actor (audit.acting: login, login_id, role, auth
"project_user") and current() set. A project without users is left as it was (today's shared password and host rules).

Leases: one person edits a mask / model / pick review / curation / hand-drawn filaments / manual picks / micrograph
limits / threshold of a job at a time. The server takes the lease for the user on their first change (or the page
asks for it), renews it on every change and ping, and gives it up when the page closes or after LEASE_S without a
ping; another user's change meanwhile is refused with who holds it and since when. An owner or co-owner may take it
over (audited: lease.taken_over).

Versions: a change to a queued / waiting job (settings, inputs, lane, delete) may carry `rev`, the job's version the
page saw (job_rev: the seq of its newest edit entry in the audit trail); another user's change since is refused (409,
who and when) instead of overwriting it.
"""
from __future__ import annotations

import contextlib
import contextvars
import json
import os
import re
import threading
import time
from dataclasses import dataclass
from typing import Callable

from . import users

LEASE_S = 120.0                          # a lease not pinged for this long has ended (the page closed or the tab slept)


@dataclass(frozen=True)
class Rule:
    perm: str                            # public | read | edit | remove | manage | sign | dashboard
    lease: str | None = None             # the editor's lease kind: the job named by the body field `field`
    field: str = "job"
    read_if: Callable | None = None      # body -> True: this request only reads (any user)
    what: str = ""                       # the action, for a refusal ("delete a job")


R = Rule
_preview = lambda b: not b.get("apply")      # noqa: E731 - sample look-ups: proposals unless apply
MODEL_READ_OPS = frozenset(("info", "coords", "problems", "glycan", "glycan_nav", "trace", "atom_info", "stats", "numbers",
                            "effect", "rama", "domains", "chains", "sequence", "queue", "versions", "rotamers", "live_frame",
                            "missing_parts"))

ROUTES: dict[tuple[str, str], Rule] = {
    # ------------------------------------------------------------------ login, people, leases (users_api.py)
    ("POST", "/login"): R("public"),
    ("POST", "/logout"): R("public"),
    ("POST", "/api/project/people/add"): R("manage", what="add a user"),
    ("POST", "/api/project/people/update"): R("manage", what="change a user"),
    ("POST", "/api/project/people/password"): R("read", what="change a password"),      # own; a reset: checked inside
    ("POST", "/api/project/people/settings"): R("manage", what="change the login settings"),
    ("POST", "/api/project/people/confirm"): R("manage", what="confirm the user list"),
    ("POST", "/api/project/lease"): R("edit", what="edit"),
    # ------------------------------------------------------------------ jobs (webapp.py)
    ("POST", "/api/project/new"): R("edit", what="make a job"),
    ("POST", "/api/project/rerun"): R("edit", what="run a job again"),        # in place (to Trash): remove, inside
    ("POST", "/api/project/resume"): R("edit", what="resume a job"),
    ("POST", "/api/project/finalize"): R("edit", what="finalize a job with what it has done"),
    ("POST", "/api/project/follow"): R("edit", what="change how a job starts"),
    ("POST", "/api/project/settings"): R("edit", what="change a job's settings"),   # an ended one (to Trash): remove
    ("POST", "/api/project/inputs"): R("edit", what="change a job's inputs"),
    ("POST", "/api/project/edit"): R("edit", what="change a job's settings or inputs"),   # an ended one: remove
    ("POST", "/api/project/jobgraph/wire"): R("edit", what="change a job's inputs"),   # an ended one: remove (inside)
    ("POST", "/api/project/jobgraph/draft"): R("edit", what="make a draft job"),
    ("POST", "/api/project/jobgraph/draft/run"): R("edit", what="make a job"),
    ("POST", "/api/project/jobgraph/draft/delete"): R("edit", what="remove a draft job"),
    ("POST", "/api/project/jobgraph/draft/settings"): R("edit", what="change a draft job's settings"),
    ("POST", "/api/project/jobgraph/run_to_here"): R("edit", what="make again the jobs a job needs"),
    ("POST", "/api/project/session/template"): R("edit", what="add a Live template's nodes"),   # save: dashboard, inside
    ("POST", "/api/project/session/branch"): R("edit", what="change a Live node (trigger, settings, start / stop)"),
    ("POST", "/api/project/cancel"): R("edit", what="cancel a job"),
    ("POST", "/api/project/review"): R("edit", what="mark a flagged result as checked, or run a held job anyway"),
    ("POST", "/api/project/review/gate"): R("edit", what="turn the project's review gate on or off"),
    ("POST", "/api/project/session/graph"): R("edit", what="move the live graph's nodes"),
    ("POST", "/api/project/session/review"): R("edit", what="answer the live session's review"),
    ("POST", "/api/project/stop"): R("edit", what="stop a job"),
    ("POST", "/api/project/delete"): R("remove", what="delete a job"),
    ("POST", "/api/project/final"): R("edit", what="mark a job final"),
    ("POST", "/api/project/select"): R("edit", what="choose classes"),
    ("POST", "/api/project/filter"): R("edit", read_if=lambda b: not b.get("save"), what="make a selection"),
    ("POST", "/api/project/curate/{action}"): R("edit", lease="curate", what="curate micrographs"),
    ("POST", "/api/project/rethreshold"): R("edit", lease="threshold", what="change a threshold"),
    ("POST", "/api/project/pickthreshold"): R("edit", lease="threshold", what="change a threshold"),
    ("POST", "/api/project/membranes"): R("edit", lease="threshold", what="change membrane picking values"),
    ("POST", "/api/project/beamtiltgroups"): R("edit", what="make beam-tilt groups"),
    ("POST", "/api/project/session"): R("edit", what="change the live session"),
    ("POST", "/api/project/session/kind"): R("edit", what="change the live session's kind"),
    ("POST", "/api/project/session/pickthreshold"): R("edit", lease="threshold", what="change a threshold"),
    ("POST", "/api/project/report"): R("edit", what="write the publication report"),
    ("POST", "/api/project/upload"): R("edit", what="upload a file"),
    ("POST", "/api/project/importmap"): R("edit", what="import a map"),
    ("POST", "/api/project/prefill"): R("read"),
    ("POST", "/api/project/context"): R("read"),
    ("POST", "/api/project/resolve"): R("read"),
    ("POST", "/api/project/presets/values"): R("read"),
    ("POST", "/api/project/presets/save"): R("edit", what="save a preset"),
    ("POST", "/api/project/presets/delete"): R("edit", what="delete a preset"),
    ("POST", "/api/project/catalog/check"): R("edit", what="check the catalog"),
    ("POST", "/api/project/catalog/backup"): R("edit", what="back up the catalog"),
    ("POST", "/api/project/catalog/repair"): R("manage", what="repair the catalog"),
    # the dashboard and the OS account's own settings
    ("POST", "/api/project/open"): R("dashboard", what="open another project in this dashboard"),
    ("POST", "/api/project/close"): R("dashboard", what="close a project in this dashboard"),
    ("POST", "/api/dashboards/stop"): R("dashboard", what="stop another dashboard of this OS account"),
    ("POST", "/api/projects/forget"): R("dashboard", what="change the project list"),
    ("POST", "/api/project/queue"): R("dashboard", what="change the queue's settings"),
    ("POST", "/api/project/gpulocks"): R("dashboard", what="change this machine's GPU settings"),
    ("POST", "/api/project/lanes"): R("dashboard", what="change a cluster lane"),
    ("POST", "/api/project/lanes/delete"): R("dashboard", what="delete a cluster lane"),
    ("POST", "/api/project/lanes/avoid"): R("dashboard", what="change a cluster lane"),
    ("POST", "/api/project/lanes/preview"): R("dashboard", what="preview a cluster job"),
    ("POST", "/api/project/lanes/survey"): R("dashboard", what="survey a cluster"),
    ("POST", "/api/project/lanes/test"): R("dashboard", what="submit a cluster test job"),
    ("POST", "/api/project/lanes/approve"): R("dashboard", what="approve a cluster lane's commands"),
    ("POST", "/api/project/lanes/import"): R("dashboard", what="read cluster lanes to import"),
    ("POST", "/api/project/scratch"): R("dashboard", what="change the scratch disk"),
    ("POST", "/api/project/scratch/clear"): R("dashboard", what="clear the scratch disk"),
    ("POST", "/api/project/update/check"): R("dashboard", what="check for updates"),
    ("POST", "/api/project/update/run"): R("dashboard", what="update Celeris"),
    ("POST", "/api/project/update/restart"): R("dashboard", what="restart the dashboard"),
    ("POST", "/api/project/update/setting"): R("dashboard", what="change the update setting"),
    ("POST", "/api/tutorials/check"): R("dashboard", what="make a tutorial project"),
    ("POST", "/api/tutorials/start"): R("dashboard", what="make a tutorial project"),
    # the old single-dataset 2D endpoints (Session: GPU work in the dashboard's process). Their data set is the
    # dashboard's one slot: webapp_session2d also keeps it to the project whose user loaded it (st.owner_root)
    ("POST", "/api/recent"): R("edit", what="change the recent list"),
    ("POST", "/api/load"): R("edit", what="load particles"),
    ("POST", "/api/classify"): R("edit", what="classify"),
    ("POST", "/api/stop"): R("edit", what="stop"),
    ("POST", "/api/continue"): R("edit", what="continue"),
    ("POST", "/api/optimize"): R("edit", what="optimise"),
    ("POST", "/api/select"): R("edit", what="select"),
    ("POST", "/api/abinitio"): R("edit", what="run ab initio"),
    ("POST", "/api/export"): R("edit", what="export"),
    # ------------------------------------------------------------------ audit, checksums, records (audit_api.py)
    ("POST", "/api/project/audit/verify"): R("read"),
    ("POST", "/api/project/audit/export"): R("read"),
    ("POST", "/api/project/integrity/check"): R("edit", what="check the files"),
    ("POST", "/api/project/integrity/hash"): R("edit", what="hash files"),
    ("POST", "/api/project/records/finalise"): R("edit", what="finalise a report"),       # signing it: sign, inside
    ("POST", "/api/project/records/sign"): R("sign", what="sign a record"),
    ("POST", "/api/project/records/review"): R("edit", what="ask for a review"),
    # ------------------------------------------------------------------ pages of jobs (*_api.py)
    ("POST", "/api/project/bestmics/set"): R("edit", what="choose micrographs"),
    ("POST", "/api/project/bestmics/subset"): R("edit", what="make a subset"),
    ("POST", "/api/project/bestmics/refine"): R("edit", what="make a job"),
    ("POST", "/api/project/bestmics/curate"): R("edit", what="make a job"),
    ("POST", "/api/project/bestmics/gate"): R("edit", what="change the gate"),
    ("POST", "/api/project/bestmics/purge"): R("remove", what="move micrographs aside"),
    ("POST", "/api/project/purged/restore"): R("edit", what="put micrographs back"),
    ("POST", "/api/project/purged/empty"): R("remove", what="delete quarantined files"),
    ("POST", "/api/project/empiar/plan"): R("read"),
    ("POST", "/api/project/filamentpick/edit"): R("edit", lease="filaments", what="edit filaments"),
    ("POST", "/api/project/filamentpick/preview"): R("read"),
    ("POST", "/api/project/filamentpick/threshold"): R("edit", lease="filaments", what="edit filaments"),
    ("POST", "/api/project/filamentpick/confirm"): R("edit", lease="filaments", what="confirm filaments"),
    ("POST", "/api/project/filamentpick/reopen"): R("edit", lease="filaments", what="reopen filaments"),
    ("POST", "/api/project/helindex/choose"): R("edit", what="choose a symmetry"),
    ("POST", "/api/project/helspectra/compute"): R("edit", what="compute spectra"),
    ("POST", "/api/project/denoise/start"): R("edit", what="start denoising the micrographs"),
    ("POST", "/api/project/denoise/cpu"): R("edit", what="denoise micrographs on the CPU"),   # (CPU work, pictures written)
    ("POST", "/api/project/denoise/want"): R("read"),       # (which micrographs a page shows: the running job's order)
    ("POST", "/api/project/latent/select"): R("edit", what="make a selection"),
    ("POST", "/api/project/latent/path"): R("edit", what="make a path job"),
    ("POST", "/api/project/latent/morph"): R("edit", what="make a job"),
    ("POST", "/api/project/latent/morph/remake"): R("edit", what="make a job"),
    ("POST", "/api/project/latent/morph/states"): R("edit", what="make a job"),
    ("POST", "/api/project/learn"): R("edit", what="change the lesson"),
    ("POST", "/api/project/learn/stop"): R("edit", what="change the lesson"),
    ("POST", "/api/project/learn/resume"): R("edit", what="change the lesson"),
    ("POST", "/api/project/manualpick/picks"): R("edit", lease="manualpick", what="pick by hand"),
    ("POST", "/api/project/manualpick/threshold"): R("edit", lease="manualpick", what="pick by hand"),
    ("POST", "/api/project/manualpick/off"): R("edit", lease="manualpick", what="pick by hand"),
    ("POST", "/api/project/manualpick/putback"): R("edit", lease="manualpick", what="pick by hand"),
    ("POST", "/api/project/manualpick/settings"): R("edit", lease="manualpick", what="pick by hand"),
    ("POST", "/api/project/manualpick/train"): R("edit", lease="manualpick", what="pick by hand"),
    ("POST", "/api/project/manualpick/suggest"): R("edit", lease="manualpick", what="pick by hand"),
    ("POST", "/api/project/manualpick/run"): R("edit", lease="manualpick", what="pick by hand"),
    ("POST", "/api/project/mapscore/keep"): R("edit", what="make a selection"),
    ("POST", "/api/project/maskedit/preview"): R("read"),
    ("POST", "/api/project/maskedit/save"): R("edit", lease="mask", field="ref", what="save a mask"),
    ("POST", "/api/project/miclimits"): R("edit", lease="miclimits", what="change micrograph limits"),
    ("POST", "/api/project/miclimits/review"): R("edit", lease="miclimits", what="review micrographs"),
    ("POST", "/api/project/modelinput"): R("edit", what="score the input model"),
    ("POST", "/api/project/modelzone/open"): R("read"),
    ("POST", "/api/project/modelzone/op"): R("edit", lease="model", what="edit the model",
                                             read_if=lambda b: b.get("op") in MODEL_READ_OPS and b.get("target") is None),
    ("POST", "/api/project/modelzone/map"): R("read"),
    ("POST", "/api/project/modelzone/mapspanel"): R("edit", what="change the maps shown"),
    ("POST", "/api/project/modelstructs/compare"): R("read"),
    ("POST", "/api/project/modelstructs/add"): R("edit", what="add a model to the project"),
    ("POST", "/api/project/modelstructs/save"): R("edit", what="save an aligned copy of a model"),
    ("POST", "/api/project/modelstructs/report"): R("edit", what="score a model in a job's map"),
    ("POST", "/api/project/modelzone/sequence"): R("read"),
    ("POST", "/api/project/modelzone/export"): R("edit", lease="model", what="export the model"),
    ("POST", "/api/project/modelzone/close"): R("edit", lease="model", read_if=lambda b: bool(b.get("attachment")),
                                                what="close the model editor"),
    ("POST", "/api/project/reviewpicks/edit"): R("edit", lease="review", what="review picks"),
    ("POST", "/api/project/reviewpicks/threshold"): R("edit", lease="review", what="review picks"),
    ("POST", "/api/project/reviewpicks/confirm"): R("edit", lease="review", what="confirm picks"),
    ("POST", "/api/project/reviewpicks/reopen"): R("edit", lease="review", what="reopen picks"),
    ("POST", "/api/project/tomo/handpick/model"): R("edit", lease="handpick", what="pick by hand"),
    ("POST", "/api/project/tomo/handpick/model/delete"): R("edit", lease="handpick", what="pick by hand"),
    ("POST", "/api/project/tomo/handpick/edit"): R("edit", lease="handpick", what="pick by hand"),
    ("POST", "/api/project/tomo/handpick/threshold"): R("edit", lease="handpick", what="pick by hand"),
    ("POST", "/api/project/tomo/handpick/confirm"): R("edit", lease="handpick", what="confirm picks"),
    ("POST", "/api/project/tomo/handpick/reopen"): R("edit", lease="handpick", what="reopen picks"),
    ("POST", "/api/project/importpicks/confirm"): R("edit", what="write imported picks"),
    ("POST", "/api/project/sample"): R("edit", what="change the sample"),
    ("POST", "/api/project/sample/fetch"): R("edit", read_if=_preview, what="change the sample"),
    ("POST", "/api/project/sample/measure"): R("read"),
    ("POST", "/api/project/sample/level"): R("read"),
    ("POST", "/api/project/sample/fasta"): R("edit", read_if=_preview, what="change the sample"),
    ("POST", "/api/project/sample/structures"): R("edit", read_if=_preview, what="change the sample"),
    ("POST", "/api/project/stars"): R("edit", what="star a micrograph"),
    ("DELETE", "/api/project/stars"): R("edit", what="unstar a micrograph"),
    ("POST", "/api/project/starred/make"): R("edit", what="make a Starred job"),
    ("POST", "/api/project/starred/update"): R("edit", what="update a Starred job"),
    ("POST", "/api/project/statepath/anchor"): R("edit", what="set the pathway's direction"),
    ("POST", "/api/project/statepath/extras"): R("edit", what="compute the pathway's extras"),
    ("POST", "/api/project/particleformat"): R("edit", what="change the particle-stack format"),
    ("POST", "/api/project/storage/measure"): R("read"),
    ("POST", "/api/project/storage/purge"): R("remove", what="purge files"),
    ("POST", "/api/project/storage/caches"): R("remove", what="delete cache files"),
    ("POST", "/api/project/storage/delete"): R("remove", what="delete jobs"),
    ("POST", "/api/project/storage/clear/plan"): R("read"),
    ("POST", "/api/project/storage/clear"): R("remove", what="clear jobs' files"),
    ("POST", "/api/project/storage/restore"): R("edit", what="restore cleared files"),
    ("POST", "/api/project/storage/rerun"): R("remove", what="run a cleared job again"),
    ("POST", "/api/project/storage/trash/empty"): R("remove", what="empty the Trash"),
    ("POST", "/api/project/storage/free/plan"): R("read"),
    ("POST", "/api/project/storage/free"): R("remove", what="free micrographs"),
    ("POST", "/api/project/storage/rebuild_mics"): R("edit", what="make freed micrographs again"),
    # a claimed folder's files are the project's to purge / clear / delete; forgetting an earlier place lets the claim
    # offer that place's folders: both open files to removal, so both need remove
    ("POST", "/api/project/storage/claim"): R("remove", what="claim linked folders"),
    ("POST", "/api/project/storage/claim/forget"): R("remove", what="forget an earlier place of the project"),
    ("POST", "/api/project/tomo/rethreshold"): R("edit", what="change a threshold"),
    ("POST", "/api/project/placemol/save"): R("edit", what="save a molecule scene's view and re-make its exports"),
    ("POST", "/api/project/tomo/membranes/threshold"): R("edit", lease="threshold", what="change a threshold"),
    ("POST", "/api/project/angdist/image"): R("read"),      # (draws the counts the page sends: reads and writes nothing)
    ("POST", "/api/project/valueplot/density"): R("read"),
    ("POST", "/api/project/valueplot/points"): R("read"),
    ("POST", "/api/project/valueplot/hist1d"): R("read"),
    ("POST", "/api/project/valueplot/ends"): R("read"),
    ("POST", "/api/project/valueplot/gallery"): R("read"),
    ("POST", "/api/project/view/resolve"): R("read"),
    ("POST", "/api/project/studio/resolve"): R("read"),
    ("POST", "/api/project/studio/interfaces"): R("read"),
    ("POST", "/api/project/studio/fetch"): R("edit", what="download a PDB / EMDB entry into the project"),
    ("POST", "/api/project/studio/emdb_files"): R("read"),
    ("POST", "/api/project/studio/scene/save"): R("edit", what="save a Studio scene"),
    ("POST", "/api/project/studio/scene/delete"): R("edit", what="delete a Studio scene"),
    ("POST", "/api/project/studio/script/save"): R("edit", what="save a Studio command script (studio/scripts/)"),
    ("POST", "/api/project/studio/script/delete"): R("edit", what="delete a Studio command script"),
    # the startup script and the themes are the OS account's (its Celeris folder: one file for every project this
    # dashboard serves): with a project's edit right, an editor of one project wrote the script that the Studio page of
    # every other project and user runs at its start
    ("POST", "/api/project/studio/startup/save"): R("dashboard", what="change the account's Studio startup script"),
    ("POST", "/api/project/studio/themes/save"): R("dashboard", what="save a Studio colour theme of the account"),
    ("POST", "/api/project/studio/themes/delete"): R("dashboard", what="delete a Studio colour theme of the account"),
    ("POST", "/api/project/studio/coulombic"): R("read"),
    ("POST", "/api/project/studio/align"): R("read"),
    ("POST", "/api/project/studio/analysis"): R("read"),
    ("POST", "/api/project/studio/sequence"): R("read"),
    ("POST", "/api/project/studio/sequence/fetch"): R("edit", what="download a Pfam seed alignment into the project"),
    ("POST", "/api/project/studio/attribute/parse"): R("read"),
    ("POST", "/api/project/studio/alignment/save"): R("edit", what="save a sequence alignment for the Studio"),
    ("POST", "/api/project/studio/upload"): R("edit", what="add a model or map file to the project (uploads/)"),
    ("POST", "/api/project/studio/movie/begin"): R("edit", what="render a Studio movie into the project (studio/movies/)"),
    ("POST", "/api/project/studio/movie/frame"): R("edit", what="render a Studio movie into the project (studio/movies/)"),
    ("POST", "/api/project/studio/movie/encode"): R("edit", what="render a Studio movie into the project (studio/movies/)"),
    ("POST", "/api/project/studio/movie/cancel"): R("edit", what="render a Studio movie into the project (studio/movies/)"),
    ("POST", "/api/project/studio/mapfield"): R("read"),
    ("POST", "/api/project/studio/segment"): R("read"),
    ("POST", "/api/project/studio/segment/mask"): R("edit", what="save a Studio segmentation's regions as a mask (studio/masks/)"),
    ("POST", "/api/project/studio/maparith"): R("edit", what="make a map of two in the Studio (studio/maps/)"),
    ("POST", "/api/project/studio/mapzone"): R("edit", what="make a zone copy of a map in the Studio (studio/maps/)"),
    ("POST", "/api/project/studio/fit"): R("edit", what="fit a model into a map in the Studio"),
    ("POST", "/api/project/studio/fit/cancel"): R("edit", what="cancel a Studio fit"),
    ("POST", "/api/project/studio/fit/global"): R("edit", what="queue a Fit model job from the Studio"),
    ("POST", "/api/project/studio/fit/candidates"): R("read"),
    ("POST", "/api/project/workflows/capture"): R("read"),
    ("POST", "/api/project/workflows/plan"): R("read"),
    ("POST", "/api/project/workflows/save"): R("edit", what="save a workflow"),
    ("POST", "/api/project/workflows/delete"): R("edit", what="delete a workflow"),
    ("POST", "/api/project/workflows/apply"): R("edit", what="make a workflow's jobs"),
    ("POST", "/api/project/delete_tree"): R("remove", what="delete jobs"),
}
# reads that need more than a user of the project: the OS account's files and other projects (an editor chooses input
# files with the file browser: jobs run as that account and read what it can read anyway)
GET_RULES: dict[str, Rule] = {
    "/api/browse": R("edit", what="browse this machine's files"),
    "/api/peek": R("edit", what="read this machine's files"),
    "/api/discover": R("edit", what="browse this machine's files"),
    "/api/recent": R("edit", what="read the list of particle files recently loaded on this machine"),
    "/api/projects": R("dashboard", what="list the account's projects"),
    "/api/dashboards": R("dashboard", what="list the account's other dashboards"),
    "/api/projects/browse": R("dashboard", what="browse for projects"),
    "/api/project/lanes/sources": R("dashboard", what="list the account's projects with cluster lanes"),
    "/api/project/siteconfig": R("dashboard", what="read the dashboard account's settings"),
}
# The catalog's own files are served (webapp._in_project: /api/project/file and every route that takes a project path)
# only to a role that may edit: project.db holds every job's settings with this machine's absolute paths, the rows,
# stars and notes, in one file a script can query - more than a viewer's pages show at once, so
# read-only users are refused it. Its backups and damaged copies (catalogdb.BACKUPS) are the same, and so are the
# copies Celeris writes elsewhere (each is a full catalog a viewer could otherwise download): project.db.<anything>
# in the root (project.db.new<pid>, staged by a repair) and every SQLite file of a job's cluster/ folder (catalog.db
# written at submission, progress.db / partNN/progress.db published by the node, inbox.db). A copy under a name of
# the user's own choosing (backup-catalog --to) cannot be told by its name.
CATALOG_RULE = R("edit", what="download the project's catalog (project.db or a copy of it)")
CATALOG_FILES = ("project.db", "project.db-wal", "project.db-shm", "project.db-journal")


def catalog_file(rel: str) -> bool:
    """Whether a path relative to the project's root is the catalog or one of its copies (backups/, project.db.*,
    a job's cluster/ folder's .db files and their journals)."""
    parts = os.path.normpath(rel).replace("\\", "/").split("/")
    from .catalogdb import BACKUPS
    low = [p.lower() for p in parts]                 # (case-insensitive disks: PROJECT.DB is the same file)
    if len(parts) == 1:
        return low[0] in CATALOG_FILES or low[0].startswith("project.db.")
    if low[0] == BACKUPS:
        return True
    return low[0] == "jobs" and "cluster" in low[2:-1] and re.search(r"\.db(-wal|-shm|-journal)?$", low[-1]) is not None


def catalog_refusal(rel: str) -> str | None:
    """The refusal text for the request's user when rel is a catalog file they may not read; None: allowed (any
    project without users, or a role with CATALOG_RULE's permission)."""
    u = current_user()
    if u is None or not catalog_file(rel) or users.can(u, CATALOG_RULE.perm):
        return None
    return refusal_text(u, CATALOG_RULE.perm, CATALOG_RULE.what)


READ_METHODS = ("GET", "HEAD", "OPTIONS")
# a view-only server (webapp.create(view_only=True): render.py) refuses every change but the table's reads; these reads
# write all the same (an audit export is recorded in the trail; a user's own password) - and these GETs write files
VIEW_ONLY_REFUSED = frozenset({"/api/project/people/password", "/api/project/audit/export",
                               "/api/project/modelzone/open",      # (start the editor's worker, write its log)
                               "/api/project/modelzone/op"})
VIEW_ONLY_REFUSED_GETS = frozenset({"/api/project/jobreport", "/api/project/report/download",
                                    "/api/project/starred/images.zip", "/api/project/flow",
                                    "/api/project/projections/atlas",
                                    "/api/project/latent/volume"})   # (writes the map at z into data/NNN/latent/)
PUBLIC_PATHS = ("/login", "/logout", "/favicon.svg", "/favicon.ico", "/api/ping")    # (/api/ping: dashboards.ping)


# ---------------------------------------------------------------------------------------------- a viewer's caches
# A view-only server (render.py's viewer) writes nothing into the project: the caches a page's reads make (map views and
# snapshots, 3D payloads, micrograph and tilt previews, tomogram views, the model editor's prepared maps) go to the
# server's own folder instead (open_viewer_cache: <work dir>/viewer-cache/<pid>-<token>, removed when the viewer
# closes; one left by a process that died is removed by the next viewer of that work dir), at the same path below it,
# at most VIEWER_CACHE_GB (the oldest files go first). Each writer of such a cache names its folder through cache_path;
# outside a viewer's request cache_path changes nothing. A file there reaches the page as "@viewer/<path below it>"
# (viewer_ref), which filesend.project_file accepts in that viewer's requests only (viewer_file). Writes that take no
# folder are refused in a viewer (refuse_in_viewer: 409, "not computed yet").
VIEWER_CACHE_GB = 2.0                    # (CELERIS_VIEWER_CACHE_GB)
VIEWER_PRUNE_S = 20.0
VIEWER_REF = "@viewer/"
_viewer: contextvars.ContextVar = contextvars.ContextVar("celeris_viewer", default=None)   # its cache folder
_viewer_pruned: dict = {}
_viewer_lock = threading.Lock()


def user_cache_base() -> str:
    """This account's cache folder on disk (CELERIS_CACHE_DIR, else $XDG_CACHE_HOME or ~/.cache, celeris/): never
    the temporary folder, which is memory on some systems."""
    return os.environ.get("CELERIS_CACHE_DIR") or os.path.join(
        os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"), "celeris")


def process_tag() -> str:
    """'<host>~<pid>~': the start of the name of a folder this process owns in a folder other machines may share (a home
    on a network file system), so only this host's ended processes' folders are removed (reap_ended)."""
    import re
    import socket
    host = re.sub(r"[^A-Za-z0-9.-]", "_", socket.gethostname() or "host")[:64]
    return f"{host}~{os.getpid()}~"


def reap_ended(base: str):
    """Remove the folders in base that a process of THIS host made (process_tag) and that has ended; another host's,
    a live process's and names of any other form are left alone."""
    import shutil
    from .project import is_process_alive
    host = process_tag().split("~", 1)[0]
    try:
        names = os.listdir(base)
    except OSError:
        return
    for n in names:
        parts = n.split("~")
        if len(parts) >= 3 and parts[0] == host and parts[1].isdigit() and int(parts[1]) != os.getpid() \
                and not is_process_alive(int(parts[1])):
            shutil.rmtree(os.path.join(base, n), ignore_errors=True)


def open_viewer_cache(workdir: str) -> str:
    """A new cache folder for a view-only server working in workdir; the folders of this host's viewers whose process
    has ended are removed first (reap_ended)."""
    import secrets
    base = os.path.join(os.path.abspath(workdir), "viewer-cache")
    os.makedirs(base, exist_ok=True)
    reap_ended(base)
    d = os.path.join(base, f"{process_tag()}{secrets.token_hex(4)}")
    os.makedirs(d, mode=0o700)
    return d


def close_viewer_cache(d: str):
    import shutil
    if d:
        shutil.rmtree(d, ignore_errors=True)


def viewing() -> bool:
    """This request is a view-only server's."""
    return _viewer.get() is not None


def viewer_cache() -> str | None:
    return _viewer.get()


def cache_path(p):
    """p (a cache file or folder in the project), or for a view-only server's request the same path below that
    server's cache folder (see above)."""
    d = _viewer.get()
    if not p or d is None:
        return p
    if not d:                            # (a viewer without its folder: nothing is cached)
        refuse_in_viewer("a cache of this view")
    drive, tail = os.path.splitdrive(os.path.abspath(p))
    _prune(d)
    return os.path.join(d, drive.replace(":", "").strip("\\/"), tail.lstrip("\\/"))


def _prune(d: str):
    """The cache within VIEWER_CACHE_GB: oldest files first, looked at every VIEWER_PRUNE_S at most."""
    now = time.monotonic()
    with _viewer_lock:
        if now - _viewer_pruned.get(d, -1e9) < VIEWER_PRUNE_S:
            return
        _viewer_pruned[d] = now
    try:
        budget = float(os.environ.get("CELERIS_VIEWER_CACHE_GB") or VIEWER_CACHE_GB) * (1 << 30)
    except ValueError:
        budget = VIEWER_CACHE_GB * (1 << 30)
    files = []
    for top, _, names in os.walk(d):
        for n in names:
            f = os.path.join(top, n)
            try:
                st = os.stat(f)
            except OSError:
                continue
            files.append((st.st_mtime, st.st_size, f))
    total = sum(x[1] for x in files)
    for _, size, f in sorted(files):
        if total <= budget:
            break
        try:
            os.remove(f)
            total -= size
        except OSError:
            pass


def viewer_ref(p: str) -> str | None:
    """The page's name of a file in this viewer's cache ("@viewer/..."), None for any other file."""
    d = _viewer.get()
    if d is None or not p:
        return None
    try:
        rel = os.path.relpath(os.path.abspath(p), d)
    except ValueError:
        return None
    return None if rel.startswith("..") or os.path.isabs(rel) else VIEWER_REF + rel.replace(os.sep, "/")


def viewer_file(name: str) -> str | None:
    """The file in this viewer's cache that a page names ("@viewer/..." or its full path), None when it is no file
    there (or this is no viewer's request)."""
    d = _viewer.get()
    if d is None or not name:
        return None
    name = str(name)
    p = os.path.join(d, name[len(VIEWER_REF):]) if name.startswith(VIEWER_REF) else name
    p = os.path.realpath(os.path.join(d, p))
    rd = os.path.realpath(d)
    try:
        if os.path.commonpath([p, rd]) != rd or p == rd:
            return None
    except ValueError:
        return None
    return p if os.path.isfile(p) else None


def refuse_in_viewer(what: str):
    """In a view-only server's request: HTTPException 409 - a result that would be written into the project is not
    made there."""
    if _viewer.get() is not None:
        from fastapi import HTTPException
        raise HTTPException(409, f"{what}: not computed yet - open the project with edit rights to make it")


# ---------------------------------------------------------------------------------------------- the request's user
_current: contextvars.ContextVar = contextvars.ContextVar("celeris_user", default=None)
# what the caller of this request / call has acknowledged (a warning it was shown and confirmed): names, e.g.
# "stop_unconfirmed" - a job whose stop on a cluster could not be confirmed runs again only with it
_ack: contextvars.ContextVar = contextvars.ContextVar("celeris_ack", default=frozenset())
ACK_HEADER = "x-celeris-acknowledge"


def acknowledged(what: str) -> bool:
    return what in _ack.get()


@contextlib.contextmanager
def acknowledging(*what: str):
    """with access.acknowledging("stop_unconfirmed"): the calls inside carry that acknowledgement (the Python API's and
    MCP's acknowledge=True; a request carries it in its X-Celeris-Acknowledge header)."""
    tok = _ack.set(_ack.get() | frozenset(w for w in what if w))
    try:
        yield
    finally:
        _ack.reset(tok)


def current() -> dict | None:
    """{user, root} of the request being answered (None: a project without users, or not a dashboard request)."""
    return _current.get()


def current_user() -> dict | None:
    c = _current.get()
    return c["user"] if c else None


class Refused(Exception):
    def __init__(self, status: int, detail: str, **extra):
        super().__init__(detail)
        self.status, self.detail, self.extra = status, detail, extra


def require(perm: str, what: str = ""):
    """Inside a handler: the request's user may `perm` (a body-dependent check: a restart in place needs remove).
    Nothing to check for a project without users."""
    u = current_user()
    if u is not None and not users.can(u, perm):
        raise Refused(403, refusal_text(u, perm, what))


def refusal_text(u: dict, perm: str, what: str) -> str:
    need = dict(edit="an editor's rights", remove="the right to remove (owners give it to editors)",
                manage="an owner or co-owner", dashboard="an owner or co-owner", sign="the right to sign",
                read="a user of this project").get(perm, perm)
    return (f"{u['name']} is a {users.ROLE_NAMES.get(u['role'], u['role'])} of this project: to {what or 'do this'} "
            f"needs {need}")


# ---------------------------------------------------------------------------------------------- leases
class Leases:
    """In the dashboard's memory (one dashboard serves a project): (root, kind, job) -> {id, name, since, seen}."""

    def __init__(self):
        self._d: dict = {}
        self._lock = threading.Lock()

    def _live(self, key, now):
        h = self._d.get(key)
        if h is not None and now - h["seen"] > LEASE_S:
            self._d.pop(key, None)
            return None
        return h

    def holder(self, key) -> dict | None:
        with self._lock:
            h = self._live(key, time.time())
            return dict(h) if h else None

    def claim(self, key, u: dict) -> tuple[bool, dict | None]:
        """(True, lease) for u (taken or renewed), or (False, the other holder)."""
        now = time.time()
        with self._lock:
            h = self._live(key, now)
            if h is not None and h["id"] != u["id"]:
                return False, dict(h)
            if h is None:
                h = self._d[key] = dict(id=u["id"], name=u["name"], since=now, seen=now)
            h["seen"] = now
            return True, dict(h)

    def release(self, key, u: dict) -> bool:
        with self._lock:
            h = self._d.get(key)
            if h is not None and h["id"] == u["id"]:
                self._d.pop(key, None)
                return True
            return False

    def take_over(self, key, u: dict) -> dict | None:
        """The lease given to u whoever held it; returns the previous holder."""
        now = time.time()
        with self._lock:
            old = self._live(key, now)
            self._d[key] = dict(id=u["id"], name=u["name"], since=now, seen=now)
            return dict(old) if old and old["id"] != u["id"] else None

    def of_root(self, root: str) -> list[dict]:
        now = time.time()
        with self._lock:
            return [dict(self._live(k, now), kind=k[1], job=k[2]) for k in list(self._d) if k[0] == root
                    and self._live(k, now)]


LEASES = Leases()


def take_over(project, kind: str, job, u: dict) -> dict | None:
    """An owner / co-owner takes the editing of a job over from whoever holds it (the caller checked the right):
    recorded (lease.taken_over) when someone else held it. Returns the previous holder."""
    from . import audit
    old = LEASES.take_over(lease_key(project.root, kind, job), u)
    if old:
        audit.record(project, "lease.taken_over", int(job) if str(job).isdigit() else None, kind=kind, ref=str(job),
                     from_user=dict(id=old["id"], name=old["name"]), held_since=audit.utc(int(old["since"] * 1e6)))
    return old


def lease_key(root: str, kind: str, job) -> tuple:
    return (os.path.abspath(root), str(kind), str(job))


def hhmm(t: float) -> str:
    return time.strftime("%H:%M", time.localtime(t))


def held_text(h: dict) -> str:
    return f"being edited by {h['name']} since {hhmm(h['since'])}"


# the editor whose lease a change of a job's settings must respect (web/people.js LEASE_KIND)
TYPE_LEASE = {"ReviewPicks": "review", "TomoHandPick": "handpick", "FilamentPick": "filaments", "ManualPick": "manualpick", "Curate": "curate",
              "RefineModel": "model", "FitModel": "model", "ModelFromSequence": "model", "Structor": "model", "MotionCtf": "miclimits",
              "Pick": "threshold", "DeepPick": "threshold", "FilamentNet": "threshold", "TemplateMatch": "threshold",
              "MembraneSegment": "threshold"}


def check_lease(project, job) -> None:
    """Inside a handler that changes a job outside its editor (its settings): another user's edit lease of that job
    refuses it (423), as the editor's own routes are refused by the middleware. Nothing without project users."""
    u = current_user()
    kind = TYPE_LEASE.get(getattr(job, "type", ""))
    if u is None or kind is None:
        return
    ok, h = LEASES.claim(lease_key(project.root, kind, job.id), u)
    if not ok:
        raise Refused(423, f"{held_text(h)}: read only for you until they close it", lease=dict(h, kind=kind, job=job.name))


# ---------------------------------------------------------------------------------------------- job versions
REV_ACTIONS = ("job.made", "job.settings_changed", "job.inputs_changed", "job.lane_changed", "job.gpu_params_changed",
               "job.renamed", "job.cancelled", "job.queued", "job.waiting", "job.deleted")


def job_rev(project, job_id: int, conn=None) -> dict:
    """{rev, by, at, action}: the job's newest entry among REV_ACTIONS (seq; who and when) - the version a page saw."""
    q = ",".join("?" * len(REV_ACTIONS))
    sql = f"SELECT seq, t, actor, action FROM audit WHERE job_id=? AND action IN ({q}) ORDER BY seq DESC LIMIT 1"

    def go(c):
        return c.execute(sql, (int(job_id), *REV_ACTIONS)).fetchone()
    if conn is not None:
        r = go(conn)
    else:
        with project._db() as c:
            r = go(c)
    if r is None:
        return dict(rev=0, by="", at=0, action="")
    a = json.loads(r[2] or "{}")
    return dict(rev=int(r[0]), by=a.get("login") or a.get("user") or "", at=r[1] / 1e6, action=r[3])


def job_revs(project, ids, conn=None) -> dict[int, int]:
    """{job id: rev} of several jobs in one query."""
    ids = [int(i) for i in ids]
    if not ids:
        return {}
    qa, qi = ",".join("?" * len(REV_ACTIONS)), ",".join("?" * len(ids))
    sql = (f"SELECT job_id, MAX(seq) FROM audit WHERE action IN ({qa}) AND job_id IN ({qi}) GROUP BY job_id")

    def go(c):
        return {int(j): int(s) for j, s in c.execute(sql, (*REV_ACTIONS, *ids))}
    if conn is not None:
        return go(conn)
    with project._db() as c:
        return go(c)


def check_rev(project, job_ref, rev) -> None:
    """The page's version of the job (rev, None: not given - scripts, older pages) is still the job's; else Refused 409
    naming who changed it and when."""
    if rev in (None, ""):
        return
    j = project.job(job_ref)
    now = job_rev(project, j.id)
    if int(rev) != now["rev"]:
        raise Refused(409, f"{j.name} was changed by {now['by'] or 'someone'} at {hhmm(now['at'])} ({now['action']}) after "
                           "this page showed it: reload to see the change, then try again",
                      changed_by=now["by"], at=now["at"], rev=now["rev"], stale=True)


EDIT_LOCK = threading.RLock()            # a version check and the change it guards: one at a time in the dashboard


# ---------------------------------------------------------------------------------------------- the middleware
def _headers(scope) -> dict:
    return {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers") or []}


def _cookies(h: dict) -> dict:
    out = {}
    for part in (h.get("cookie") or "").split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = v.strip().strip('"')
    return out


def loopback(host: str | None, headers: dict | None = None) -> bool:
    """A client on this machine (not through a reverse proxy: a request carrying Forwarded / X-Forwarded-For / X-Real-IP
    came from elsewhere, whatever its address)."""
    if headers and any(k in headers for k in ("forwarded", "x-forwarded-for", "x-real-ip")):
        return False
    return (host or "") in ("127.0.0.1", "::1", "localhost") or str(host or "").startswith("127.")


_header_ok: dict = {}                    # (root, name, hmac of password) -> (time, uid): a script's header login, kept 60 s


def session_user(root: str, h: dict, now: float | None = None, client: str = "") -> tuple[dict | None, bool]:
    """(user, renew) of a request's session for root: its cookie, or X-Celeris-User + X-Celeris-Password. client: the
    address the request came from (users.authenticate counts wrong passwords per name and address)."""
    import hashlib
    import hmac
    tok = _cookies(h).get(users.cookie_name(root))
    if tok:
        u, renew, _ = users.read_token(root, tok, now)
        if u is not None:
            return u, renew
    name, pw = h.get("x-celeris-user"), h.get("x-celeris-password")
    if name and pw:
        k = (root, name, hmac.new(users.session_key(root), pw.encode(), hashlib.sha256).hexdigest())
        hit = _header_ok.get(k)
        if hit and time.time() - hit[0] < 60:
            st = users.state(root)                  # (the user from the list that was judged: users.user_of)
            u = users.user_of(st, uid=hit[1])
            if u and not u.get("disabled") and int(u.get("gen") or 1) == hit[2] and not st["missing"] and (
                    not st["mismatch"] or users._recorded_owner(st, u)):
                return u, False
        u = users.authenticate(root, name, pw, client=client)
        if u is not None:
            _header_ok[k] = (time.time(), u["id"], int(u.get("gen") or 1))
            if len(_header_ok) > 256:
                _header_ok.clear()
            return u, False
    return None, False


def flat_routes(routes, prefix: str = ""):
    """(path template, route) of every route, also inside included routers (FastAPI >= 0.13x keeps an included
    APIRouter as one _IncludedRouter entry of app.routes instead of copying its routes)."""
    for r in routes:
        sub = getattr(r, "original_router", None)
        if sub is not None:
            pre = prefix + (getattr(getattr(r, "include_context", None), "prefix", "") or "")
            yield from flat_routes(sub.routes, pre)
        else:
            yield prefix + getattr(r, "path", ""), r


class Access:
    """The ASGI middleware (see the module's docstring). ctx: root_of(scope, headers) -> the project root the request is
    about (or None), app (the FastAPI app, for its routes), project(root) -> Project, network_open (no password and
    not on localhost), view_only."""

    def __init__(self, app, ctx):
        self.app, self.ctx = app, ctx
        self._routes = None

    async def _view_only(self, scope, receive, send):
        """A view-only server (render.py's viewer): a change is refused here, centrally - only the table's read rules
        (computations, previews: read, or read_if of the body) and the login go on, never VIEW_ONLY_REFUSED (reads
        that write: an audit export is recorded, a password change); a GET that writes a report or a download into
        the project (VIEW_ONLY_REFUSED_GETS) is refused too."""
        path, method = scope["path"], scope["method"]
        if method in READ_METHODS:
            if path in VIEW_ONLY_REFUSED_GETS:
                return await self._json(send, 403, "a view-only server writes nothing into the project")
            return await self.app(scope, receive, send)
        rule = self.rule_for(scope)
        perm = rule.perm if rule is not None else None
        if rule is not None and rule.read_if is not None and perm != "read":
            raw = await _read_all(receive)
            receive = _replay(raw)
            try:
                body = json.loads(raw or b"{}") if raw else {}
            except ValueError:
                body = {}
            if isinstance(body, dict) and rule.read_if(body):
                perm = "read"
        if perm not in ("read", "public") or path in VIEW_ONLY_REFUSED:
            return await self._json(send, 403, f"{method} {path}: a view-only server changes nothing")
        return await self.app(scope, receive, send)

    def rule_for(self, scope) -> Rule | None:
        from starlette.routing import Match
        if self._routes is None:
            self._routes = list(flat_routes(self.ctx.app.routes))
        for full, rt in self._routes:
            m, _ = rt.matches(scope)
            if m == Match.FULL:
                return ROUTES.get((scope["method"], full))
        return ROUTES.get((scope["method"], scope["path"]))

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        ack = _headers(scope).get(ACK_HEADER) or ""
        if not ack:
            return await self._serve(scope, receive, send)
        with acknowledging(*[w.strip() for w in ack.split(",") if re.fullmatch(r"[a-z_]{1,40}", w.strip())]):
            return await self._serve(scope, receive, send)

    async def _serve(self, scope, receive, send):
        if _names_private(scope):
            return await self._json(send, 404, "not served: the project's .celeris folder (its user list)")
        if self.ctx.view_only:
            tok = _viewer.set(getattr(self.ctx, "viewer_cache", None) or "")   # (cache_path: this request's caches
            #                                                                    go to the viewer's own folder)
            try:
                return await self._view_only(scope, receive, send)
            finally:
                _viewer.reset(tok)
        path, method = scope["path"], scope["method"]
        if path in PUBLIC_PATHS:
            return await self.app(scope, receive, send)
        h = _headers(scope)
        root = self.ctx.root_of(scope, h)
        client = (scope.get("client") or ("", 0))[0]
        if not root or not users.has_users(root):
            if self.ctx.network_open and not loopback(client, h) and not path.startswith("/web/"):
                return await self._json(send, 403, "this dashboard serves the network without a password: only a project "
                                                   "with users (Project > People) is served to other machines")
            return await self.app(scope, receive, send)
        why = users.serve_refusal(root)
        if why:
            return await self._json(send, 403, why)
        peer = str((scope.get("client") or ("", 0))[0] or "")
        u, renew = (await _in_thread(session_user, root, h, None, peer) if h.get("x-celeris-user")
                    else session_user(root, h, client=peer))
        if u is None and h.get("x-celeris-user") and h.get("x-celeris-password"):
            await _slow()                   # (a wrong header login costs a second, one at a time: as the login form)
        if u is None:
            if method == "GET" and "text/html" in h.get("accept", "") and not path.startswith("/api"):
                q = scope.get("query_string", b"").decode("latin-1")
                from urllib.parse import quote
                return await self._redirect(send, "/login?next=" + quote(path + (f"?{q}" if q else "")))
            st = users.state(root)
            return await self._json(send, 401, "login required: this project has users" + (
                " (its user list belongs to another OS account than the one this dashboard runs as: no login until "
                "that account serves it, or `celeris handover` makes it this account's)" if st.get("foreign") else
                " (its user list was changed outside Celeris: only owners log in until one confirms it)"
                if st["mismatch"] else ""), login=True, project=root)
        g = GET_RULES.get(path) if method in READ_METHODS else None
        if g is not None and not users.can(u, g.perm):
            return await self._json(send, 403, refusal_text(u, g.perm, g.what), role=u["role"])
        if method not in READ_METHODS:
            rule = self.rule_for(scope)
            if rule is None:
                return await self._json(send, 403, f"{method} {path} is not in the dashboard's permission table "
                                                   "(access.ROUTES): refused")
            perm, body = rule.perm, None
            if rule.read_if is not None or rule.lease:
                raw = await _read_all(receive)
                receive = _replay(raw)
                try:
                    body = json.loads(raw or b"{}") if raw else {}
                except ValueError:
                    body = {}
                if not isinstance(body, dict):
                    body = {}
                if rule.read_if is not None and rule.read_if(body):
                    perm = "read"
            if perm != "public" and not users.can(u, perm):
                return await self._json(send, 403, refusal_text(u, perm, rule.what), role=u["role"])
            if rule.lease and perm != "read":
                ref = body.get(rule.field) if body else None
                if ref not in (None, ""):
                    key = lease_key(root, rule.lease, self.ctx.job_id(root, ref))
                    ok, holder = LEASES.claim(key, u)
                    if not ok:
                        return await self._json(send, 423, f"{held_text(holder)}: read only for you until they close it"
                                                f"{' (you may take it over)' if users.can(u, 'manage') else ''}",
                                                lease=dict(holder, kind=rule.lease, job=str(ref)))
        if getattr(self.ctx, "auto_open", None) is not None and \
                getattr(self.ctx, "auto_open_needed", lambda root=None, scope=None: True)(root, scope):
            # (a page naming a project with users the dashboard does not serve: now it is known who - opened once
            # claimed, on a worker thread: the claim writes a file and may wait for an open under way)
            refused = await _in_thread(self.ctx.auto_open, root, scope, u)
            if refused:
                return await self._json(send, 409, refused, project=root)
        tok = _current.set(dict(user=u, root=root))
        from . import audit
        try:
            with audit.acting(login=u["name"], login_id=u["id"], role=u["role"], auth="project_user"):
                if renew:
                    send = _with_cookie(send, users.cookie_name(root), users.make_token(root, u, issued=_issued(h, root)),
                                        secure=scope_is_https(scope, h))
                await self.app(scope, receive, send)
        finally:
            _current.reset(tok)

    @staticmethod
    async def _json(send, status: int, detail: str, **extra):
        body = json.dumps(dict(detail=detail, **extra)).encode()
        await send(dict(type="http.response.start", status=status, headers=[
            (b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]))
        await send(dict(type="http.response.body", body=body))

    @staticmethod
    async def _redirect(send, url: str):
        await send(dict(type="http.response.start", status=303, headers=[(b"location", url.encode("latin-1")),
                                                                         (b"content-length", b"0")]))
        await send(dict(type="http.response.body", body=b""))


_wrong: dict = {}                        # event loop -> its lock (a test client may run several loops)


async def _slow():
    import asyncio
    loop = asyncio.get_running_loop()
    lock = _wrong.get(loop)
    if lock is None:
        if len(_wrong) > 8:
            _wrong.clear()
        lock = _wrong[loop] = asyncio.Lock()
    async with lock:
        await asyncio.sleep(1.0)


async def _in_thread(fn, *a):
    """fn(*a) on a worker thread (a password check is ~50 ms of scrypt: not on the event loop)."""
    import anyio
    return await anyio.to_thread.run_sync(lambda: fn(*a))


def _names_private(scope) -> bool:
    """The request's path or query names the project's .celeris folder (the user list, logins, service record)."""
    from urllib.parse import unquote
    text = unquote(scope.get("path") or "") + "?" + unquote((scope.get("query_string") or b"").decode("latin-1"))
    t = text.replace("\\", "/").lower()
    return "/.celeris" in t or "=.celeris" in t or "?.celeris" in t or "&.celeris" in t or ",.celeris" in t


def _issued(h: dict, root: str) -> int | None:
    tok = _cookies(h).get(users.cookie_name(root)) or ""
    try:
        return int(tok.split(".")[2])
    except (IndexError, ValueError):
        return None


async def _read_all(receive) -> bytes:
    chunks = []
    while True:
        m = await receive()
        if m["type"] == "http.request":
            chunks.append(m.get("body", b""))
            if not m.get("more_body"):
                break
        elif m["type"] == "http.disconnect":
            break
    return b"".join(chunks)


def _replay(raw: bytes):
    sent = [False]

    async def receive():
        if not sent[0]:
            sent[0] = True
            return dict(type="http.request", body=raw, more_body=False)
        return dict(type="http.disconnect")
    return receive


def cookie_header(name: str, value: str, max_age: int | None = None, secure: bool = False) -> bytes:
    age = users.SESSION_DAYS * 86400 if max_age is None else max_age
    return (f"{name}={value}; Max-Age={age}; Path=/; HttpOnly; SameSite=Lax" + ("; Secure" if secure else "")).encode("latin-1")


def scope_is_https(scope, h: dict) -> bool:
    """Served over https (webapp_security.request_is_https, for a scope and its lower-case headers)."""
    return scope.get("scheme") == "https" or (h.get("x-forwarded-proto") or "").split(",")[0].strip().lower() == "https"


def _with_cookie(send, name: str, value: str, secure: bool = False):
    """secure: the renewed cookie keeps Secure over https, as the login set it (without it the first renewal handed
    the browser a session cookie it also sends over plain http)."""
    async def wrapped(m):
        if m["type"] == "http.response.start" and not any(
                k.lower() == b"set-cookie" and v.startswith(name.encode() + b"=") for k, v in m.get("headers") or []):
            m = dict(m, headers=list(m.get("headers") or []) + [(b"set-cookie", cookie_header(name, value, secure=secure))])
        await send(m)
    return wrapped
