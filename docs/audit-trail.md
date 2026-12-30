# Audit trail, checksums and signed records

This note describes how a Celeris project records its own history: the audit trail (an append-only, hash-chained log of
every change of record), the checksums of the files a project reads and writes, and finalised records with electronic
signatures. The dashboard guide's section "Audit trail and signed records" ([guide](guide-shared.md)) describes their
use; this page describes what is recorded, how, and the limits.

**Scope.** These functions are designed to support the data-integrity expectations of regulated laboratories (the
ALCOA+ principles: attributable, legible, contemporaneous, original, accurate, complete, consistent, enduring and
available records; electronic records and signatures in the sense of 21 CFR Part 11 and EU GMP Annex 11). Celeris is
not by itself compliant with any regulation, and no claim of compliance is made: compliance also needs the
organisation's computer-system validation, standard operating procedures, user accounts and access control, training,
backup and retention policies, and periodic review. The design aims at records that a validated process can rely on
("Part 11-ready"), not at replacing that process.

## What is recorded

Each entry has a sequence number, the time in UTC (microseconds), an action, the job concerned (or none for
project-wide actions), the actor and the details of the change.

The actor is the operating-system account of the process that made the change, the front end (dashboard, api, mcp,
cli, queue for a job's own process, cluster for events on a cluster node, integrity for the background checksum
process, python otherwise), the host and process number, and, for a dashboard request, the browser's address and the
session's login name. In a project with users of its own (docs/multi-user.md) the login is the authenticated user:
its name, its user id (login_id), its role and auth "project_user"; every job also records its requester (parameter
requested_by). Without users, the dashboard has one shared password; at the login the user may give a name, which is
kept in a cookie signed with the dashboard's key. That name is what the user typed: it identifies a person only as far
as the organisation's procedures make each person log in under their own name.

### AI agents

An entry made by an AI agent carries `agent` in its actor: the agent's name, the client (an MCP client's name and
version, or Claude Code's `AI_AGENT` value), the model, the session, Claude Code's entry point, where each value came
from (`source`), and `declared` when the agent or the user stated the values. The same fields, without the entry
point and source, go into a job's `requested_by`, so the job page reads "requested by jsmith via Claude Code (model
claude-opus-5-5, session 0b9e...)" and the job list marks the job with the agent's name (type "agent" in the list's
search to show only such jobs). Jobs and entries made before this version have no `agent`.

The values come from three places, merged in this order (a later one wins):

1. Environment variables, from a fixed list only (`audit.AGENT_ENV`); no other variable is read. `CLAUDECODE=1`
   (set by Claude Code in every command it runs, and in the MCP servers it starts) marks Claude Code, with
   `CLAUDE_CODE_ENTRYPOINT`, `CLAUDE_CODE_SESSION_ID` and `AI_AGENT`; `GEMINI_CLI=1` marks Gemini CLI (its shell
   tool sets it); `CODEX_SANDBOX` or `CODEX_SANDBOX_NETWORK_DISABLED` mark Codex (set for commands in its sandbox;
   a Codex command run with network and no sandbox carries neither). `ANTHROPIC_MODEL` and `CLAUDE_MODEL` give the
   model a client was configured with, when set. `CELERIS_AGENT`, `CELERIS_AGENT_MODEL` and `CELERIS_AGENT_SESSION`
   are set by the user or the agent (in a shell, or in the `env` of an MCP server's configuration). Values are cut to
   short plain text. Tokens, keys and sockets in the same environment (`CLAUDE_CODE_MESSAGING_TOKEN`,
   `ANTHROPIC_API_KEY`, ...) are never read; an automated test checks that none reaches the catalog or a job's
   files.
2. The MCP client's `clientInfo` from its initialize request (for example "claude-code 2.1.312"), noted at every
   tool call. Known client names are given a plain agent name (claude-code: Claude Code, codex-mcp-client: Codex,
   gemini-cli-mcp-client: Gemini CLI); others are kept as they are.
3. The MCP tool `identify(agent, model, session, note)`, which the agent calls itself; it holds for the rest of the
   server's life.

The model is never verified. MCP does not carry the model, and an environment variable says only what a client was
configured with; a stated model is what the agent or the user wrote. `declared` marks values given that way. The
agent's name from `CLAUDECODE` or an MCP client's clientInfo describes the program that ran the command, which is
reliable as far as nobody sets those variables by hand.

Agent identity is recorded for the front ends that act for whoever started them: python, api, cli and mcp. The
dashboard, the queue's job processes, cluster nodes and the background checksum process act for the project's people:
their entries carry no agent even when an agent started the dashboard (a dashboard request is a person's). The Audit
page shows an Agent column and filters entries by agents only or people only (or one agent); the CSV export has the
columns agent, agent_model, agent_client, agent_session and agent_source, the JSON export the actor as stored. The
agent fields are inside the actor JSON that each entry's hash covers, so older entries verify as before.

| Action | When | Details |
|---|---|---|
| project.created | a new project | root, name |
| audit.started | first opening of a project made before the trail | number of jobs before, the newest job number; no history before it is invented |
| job.made | any job made (form, API, MCP, workflow, Live session, a job making another) | type, name, label, inputs, every parameter (settings, preset or workflow name) |
| job.queued / waiting / running / finished / failed / cancelled | each change of a job's status | from, to; the error of a failed or stopped job; host, process, GPUs and lane when running |
| job.started | a job's process begins | host, process, the GPUs it sees (CUDA_VISIBLE_DEVICES, the queue's GPU numbers, nvidia-smi names), Celeris version, commit and branch, whether tracked files had local changes, Python and PyTorch versions, the full parameters it runs with |
| job.settings_changed | settings of a queued, waiting or stopped job changed | every changed setting as [before, after]; whether the job was run again in place |
| job.inputs_changed | inputs changed (the job is made again under a new number) | the job replaced, inputs before and after |
| job.lane_changed, job.gpu_params_changed | where a job runs, its GPU sharing | before, after |
| job.summary_changed | a finished job's summary (key numbers) written again by Celeris | the keys that changed |
| job.renamed, job.marked_final | label; publication-report mark | old and new name; note |
| job.run_cleared | a stopped or failed job run again as itself | the Trash folder its earlier files went to |
| job.deleted, job.tree_deleted | a job (or a job and every job after it) moved to Trash | status before, Trash folder, the jobs |
| data.purged, data.caches_cleared | heavy files deleted (rebuildable), dashboard caches deleted | jobs, files, bytes |
| data.quarantined / restored / quarantine_emptied | micrograph files moved aside, put back, deleted | the quarantine, counts, bytes |
| picks.threshold_changed | a picking threshold | before, after, revision, undo |
| picks.review_confirmed / reopened, filaments.confirmed | hand review of picks and filaments | counts |
| selection.made | classes kept in a Select job | source, classes kept and left out, particle counts |
| curation.confirmed / reopened | micrograph verdicts confirmed | accepted, rejected, the limits, every verdict given by hand |
| curation.limits_changed | a Live session's micrograph gate given new limits (applied at once to every micrograph) | the limit settings before and after |
| mask.saved, model.edits_saved | the mask editor's mask job; edited atomic model saved as a job | the settings; the model file and its SHA-256 |
| import.movies, import.files, import.upload | movies registered; files outside the project a job's settings name; uploads | paths, sizes, SHA-256 of an upload |
| export.files, report.exported | RELION / cryoSPARC files; job reports | format, path, SHA-256 of the report |
| software.updated | the dashboard updated itself from its git origin | commit before and after; who asked, for `celeris web update` |
| dashboard.update_setting | *Let scripts and agents update the dashboards of your account* or *Update by itself* turned on or off from the page (a setting of the OS account: every dashboard it runs) | the setting (`update_requests` / `update_auto`), on or off |
| dashboard.stopped | another dashboard of the same OS account was stopped from the page, to open its project here | its process and port |
| integrity.checked, file.mismatch | checksums verified again; a file changed or missing | counts, the files |
| file.completed_after_registration | a movie registered while it was still being written (a copy that stalled), recorded again at its first complete read | the path; size, time, SHA-256 and status at registration; size and time at completion |
| record.finalised / signed / review_requested / superseded | records and signatures (below) | manifest SHA-256, signer, meaning, authentication |
| cluster.submitted | a script submitted to a cluster lane (each part of a movie chain, each resubmission); counted for the lane's daily limit (max_submits_day) | lane, cluster job id, part, the jobs in it |
| cluster.ingested | a cluster job's results taken in | final status, cluster job id |
| catalog.repaired, catalog.rebuilt | the catalog file repaired after damage, or made again from the job folders | how, the damaged file's folder, rows filled from which backup, the chain's verification |
| project.copied, project.copy_made | a project copied with `celeris copy-project`: the first in the copy, the second in the original | the original's folder and the head of its chain as copied (the copy's entries before `project.copied` are the original's), whether the users were kept; the copy's folder |
| audit.exported, audit.verified | the trail exported; the chain verified on request | format, head, result |
| user.added / changed / disabled / enabled, user.password_reset / password_changed, users.settings_changed | a project's user list changed (docs/multi-user.md) | the user (no password), before and after; every one: list_sha256 (the new users.json's SHA-256), the one before, the roster without passwords |
| users.confirmed | an owner accepted a user list changed or removed outside Celeris | the list's SHA-256 now and the one recorded before |
| project.handover | another OS account runs the project from now on | old and new account, host, whether it was forced while the old dashboard ran, the new owner, whether the list was kept |
| lease.taken_over | an owner took over another person's editing of a job | the editor (kind), the job, from whom, since when |

Not recorded: reading (opening pages, viewing maps), the dashboard's automatic per-iteration writes of a running job
(progress, live maps, summary updates while it runs), the parameters a running job writes about itself
(its process number, internal state) other than through the entries above, files a user changes directly on disk
(detected only by the checksums), actions in other programs, and anything before a project's first opening with this
version. A change made by a process whose append fails (a full disk) is printed to that process's output; the change
itself is not rolled back.

## Storage and the hash chain

The trail is the table `audit` in the project's catalog, project.db:

    audit(seq, t, action, job_id, actor, details, ext_key, prev, hash)

seq counts from 1 without gaps; t is UTC in integer microseconds; actor and details are canonical JSON (sorted keys,
no spaces); prev is the hash of the entry before (64 zeros for the first); hash = SHA-256 of the canonical JSON of
[prev, seq, t, action, job_id, actor, details, ext_key]. An entry is written in the same SQLite transaction as the
change it records where the change is a catalog write (a job made, a status changed, a job deleted, a run cleared, a
job renamed); otherwise right after it. Writers take SQLite's write lock (BEGIN IMMEDIATE) before reading the chain's
head, so any number of processes (the dashboard, job processes, the API, the MCP server) append to one chain in a
single order. Existing projects get the tables on their first opening; nothing else in them changes.

verify() recomputes every hash and checks each prev and the sequence. An edited entry fails its own hash; a deleted
entry leaves a gap and breaks the next prev; entries swapped in place break both. A shortened chain (the newest
entries removed) and a chain rewritten from some entry on with every hash recomputed are both valid chains on their
own: they are detected by comparing with chain heads (seq, hash) kept elsewhere, the anchors. The dashboard appends
the head to audit/anchors.jsonl in the project at most every 10 minutes when it has moved, and at every export,
verification, finalised record and signature; with CELERIS_AUDIT_ANCHOR_DIR set it also writes them to that folder,
which should be on write-once (WORM) or backed-up storage outside the users' reach. Every finalised record holds the
head too. verify() reports each anchor or record head that is no longer in the chain.

A cluster node never opens the project's catalog: it works on a private copy. There its entries go to the table
`audit_node` of the copy, unchained, each with a random key; when the dashboard takes the copy in (cluster.ingest) it
appends them to the project's chain with the node's actor and time kept (ext_key = the node's key, so each is taken
once however often the copy is read).

## Checksums

The table `files` holds a row per file of record: path (relative to the project inside it, absolute outside), job,
role (input or output), kind, size, modification time, SHA-256, status (pending, done, mismatch, missing, trashed,
purged, error). Movies are registered when imported (size and time at once), files outside the project that a job's
settings name (gain references, maps, models, star files, MTF files) when the job is made, particle stacks an
imported particle set reads in place when it finishes, and every file of a finished job's folder except its own
bookkeeping (job.json, logs, live/, temporary files) when it finishes. A purge, quarantine, deletion or restart in place
updates the rows of the files it moves.

The SHA-256 values are computed by `python -m celeris.integrity hash ROOT`, which the dashboard starts when files are
pending (at most one per project, nice 19; on Linux it reads the files in the idle I/O class and writes the catalog in
best effort level 7 - an idle-class process holding the catalog's write lock waited 10-20 s per disk read on a busy
disk and other writers failed with "database is locked"). It waits while a job of the project that reads movies or
particle stacks (Import, MotionCtf, picking, Extract, CtfRefine, Polish, the tomography readers) runs on the same machine
(CELERIS_AUDIT_HASH_YIELD=off: it does not) and reads at most 100 MB/s (CELERIS_AUDIT_HASH_MBPS; 0 = no limit);
CELERIS_AUDIT_HASH=off turns it off. Each file's result is committed as soon as it is read, so an
interrupted run continues with the next pending file. A file whose size or time differs from the recorded values
before it is hashed is marked mismatch (a result still being written within 10 minutes of its job's end is taken as
it is then). check() (the Audit page, `celeris audit ROOT --check`, prj.check_files()) reads every file again and
compares; changes are entered as file.mismatch. A movie that a live session took in while it was still being written (a copy that stalled) is recorded again the first time it is read complete, with a file.completed_after_registration entry that keeps the first record; only a file that grew is recorded again this way, and when the partial file was already hashed, only one that begins with the hashed bytes.

## Finalised records and signatures

records.finalise() writes records/RNNNN_<job>/ with report.html (the job report of jobreport.py with a sign-off and
manifest block added), report.pdf when a headless Chromium is available, manifest.json and signoff.html, makes the
files read-only (mode 0444, folders 0555) and enters record.finalised with the manifest's SHA-256. The manifest lists
the jobs (the SHA-256 of their parameters and summaries), every result file with its SHA-256 (computed at that moment),
the recorded checksums of the inputs, the SHA-256 of the report files, the code version, and the audit head with the
result of a verification.

A record is never changed. Any later action on one of its jobs that is a change (a status change, settings, inputs,
threshold, a new summary, rename, deletion, purge, a quarantine of its files, a changed or missing result file found by
the hasher, a check or a later finalisation) marks it superseded in the same transaction (record.superseded); its
files stay as they were, and a new record has to be made. The record's jobs are linked to it from the moment it is
begun, so a change while the report is being written supersedes it too, and the jobs are compared once more when it
is completed. verify_record() also reports input files whose recorded checksums have since become mismatch or missing,
a summary that changed, and (as notes, since Celeris writes bookkeeping there) parameters written since. verify_record()
compares a record with its manifest and with the project: the manifest's own SHA-256 against both the catalog and
the record.finalised entry of the chain (rewriting the files and the catalog together is therefore not enough), the
report files, each signature file (made on this manifest), each result file, its audit head, and whether its status
follows from its signatures and the trail.

A signature holds the signer's name, the meaning (authored, reviewed, approved, rejected), the time (UTC), how it was
authenticated, the actor, an optional comment and the manifest's SHA-256; its own SHA-256 covers all of these. It is a
row in `signatures`, a file signatures/NNN.json in the record and a record.signed entry; signoff.html is written again
with every signature. Authentication: with a dashboard password, the password must be typed again for each signature
(dashboard_password); without one, a dashboard signature is recorded as unauthenticated (any user of the machine can
reach a dashboard that has no password), and a signature made through the Python API, the command line or the MCP
server whose name is the operating-system account the process runs as is recorded as os_account, and any other as
none; both are unauthenticated (no credential is checked: any program of the account, an MCP client included, could
sign so) and shown so on the sheet. Only a signature with the dashboard password typed again, or (in a project with users) with the signer's own
project password typed again (project_user: the signer is the logged-in user, and the author / reviewer rules are
also checked by user id), is authenticated. The review flow: an author signs (or the finaliser signs at once), a
reviewer may be asked by name (record.review_requested), a reviewer or approver must not be an author (nor may a
reviewer sign as author afterwards), approval needs a review, a rejected record cannot be approved, and the same
person cannot sign the same meaning twice; these rules are checked again under the catalog's write lock, so two
requests at the same moment cannot both pass. verify_record() also checks each signature three ways: its catalog row,
its file in the record and its audit entry must agree, and a file or an entry without a row is reported.

## Repair and rebuild of the catalog

The catalog's backups (`backups/project-*.db`, catalogdb.py) are page copies: their chain verifies as the catalog's did.
A repair of a damaged catalog (docs/project-design.md, "The catalog's file") keeps every recovered entry as it was and
fills entries lost with damaged pages from the newest intact backup by seq, with their own prev and hash; it never
recomputes a hash. Entries written after that backup and lost cannot be restored: the chain then has a gap, which
`verify()` reports, and anchors of the lost heads are reported as no longer in the chain. The repair appends
`catalog.repaired` with the verification result (ok, entries, problems, anchors not in the chain), the damaged file's
location and what was filled, then anchors the new head. A rebuild from the job folders cannot restore the trail, the
checksums, the records or the signatures: the previous catalog file and its anchor file are kept in
`backups/rebuilt-<time>/`, and the new catalog's chain begins with `audit.started` and `catalog.rebuilt`, which names
that folder.

## Limits

- Anyone who can write the project's files can rewrite project.db. The chain makes a change detectable (against the
  anchors, the records' heads and exported copies), not impossible. Keep the anchor folder and copies of the records
  on WORM or backed-up storage, export the trail regularly, and restrict write access to project folders by operating-
  system permissions.
- Without project users the dashboard has one shared password and login names are what users type. With project users
  (docs/multi-user.md) each person logs in with their own password; who did what is then as reliable as those
  passwords and as the control of the OS account that runs the dashboard and the API, which can change every file.
- Read-only file modes protect against accidents, not against the account that owns the files.
- Times are the clocks of the machines involved (cluster nodes keep their own); synchronise them (NTP).
- The trail starts at a project's first opening with this version: older history is not reconstructed.
- No regulatory validation of Celeris itself has been done; automated tests check the behaviour described here.

## Cost

An entry written with its change is one extra indexed read (the chain's head) and one insert in a transaction the
change already holds; an entry in a transaction of its own costs one commit. The dashboard's polls read nothing of the
trail. Measured on a 32-thread workstation's local NVMe disk, 400 calls each, two rounds:

- Project.new_job (job made, entry in the same transaction): 8.4-9.9 ms median without the trail, 8.6-9.4 ms with it.
- Project.set_status with a summary (status change + entry): 21.2-21.7 ms without, 22.1-23.5 ms with it.
- An entry in its own transaction (audit.record): 5.6-5.8 ms median (the commit's fsync).
- verify() of 1,201 entries: 4 ms; the job page's Audit trail tab (entries, checksum state, records of one job) 0.8 ms.
- The dashboard under load (a 2,000-movie project with 15 running jobs, 16 tabs, 60
  s, the same project made with and without the trail; p50 / p95 ms, round 1 | round 2): /api/project without the
  trail 12 / 63 | 15 / 84,
  with the trail 15 / 88 | 10 / 60; /api/project/job 48 / 101 | 51 / 98 and 53 / 107 | 49 / 167; /api/project/queue
  46 / 124 | 47 / 79 and 48 / 123 | 46 / 67; a click on a job (four calls) 32 / 50 | 38 / 50 and 35 / 64 | 33 / 45;
  the dashboard's CPU 12.1 | 12.5 % and 13.4 | 13.1 %: the differences are within the run-to-run spread.

The SHA-256 checksums are read at disk speed by the background process (one file at a time, lowest CPU and I/O
priority); reading a large project's movies takes hours and competes with jobs for the disk only at idle I/O priority.
