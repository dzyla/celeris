# Several people in one project

This page describes how several people work in one Celeris project at the same time through the dashboard of that
project: the user list, the roles, what the logins protect and what they do not, simultaneous editing, signatures, the
handover of a project to another operating-system account, and the group setup of a project folder. The design aims
at an academic laboratory without dedicated IT staff: no directory service, no single sign-on, nothing to install
beyond Celeris.

## The model

A project has an optional user list of its own. A project without users works as before: whoever can open its
dashboard works in it, under the dashboard's shared password if one is set, and the audit trail names the
operating-system (OS) account and the name typed at a password login. Adding the first user switches the logins on
for that project only. The first user is the project's owner; the owner then adds the others (a name, a password typed
twice, a role) on **Project → People**. From then on every page and every request of the dashboard needs a session of
one of the project's users, and every change is attributed to that person.

Celeris already serves a project from one dashboard at a time (a second dashboard of the same machine is refused).
Every user of the project therefore works in the same dashboard process, at the same time, each in their own browser.
The jobs they make run as the OS account that runs that dashboard, the project's *service account*, in the same way as
a facility service account serves several users; here the account is per project, usually the account of the person
who started the project. The audit trail records the person who asked for each action, and every job records its
requester (its parameter `requested_by`: name, user id, the front end and the OS account), shown on the job list and
the job page as "requested by".

The command line, the Python API and the MCP server do not log in: they run as the OS account that starts them, which
already has access to the files. Their audit entries name that account and the front end, as before.

## Roles

| Role | May |
|---|---|
| owner | everything, including the user list, the login settings and the dashboard itself |
| co-owner | the same as the owner (for example the principal investigator); there is no hidden administrator above a project's owners |
| editor (the default for an added user) | make, queue, run, stop and change jobs; interactive editing (masks, atomic models, pick review, curation, hand-drawn filaments and picks, micrograph limits, thresholds); no removal unless an owner allows it |
| viewer | read everything; change nothing |

Two flags complete the roles. *Can remove* (an owner may give it to an editor) allows the actions that remove or move
results: deleting a job or a job with the jobs made from it, moving files to the Trash, emptying the Trash, purging or
clearing files to free disk space, deleting cache files, moving micrographs to a quarantine and emptying it, and
running a stopped job again in place (its last run goes to the Trash). *Can sign* allows electronic signatures on
finalised records (owners and co-owners always may; it may be given to an editor or a viewer, for example a reviewer
who changes nothing else).

The server enforces the roles on every request. The table `access.ROUTES` lists every route of the dashboard that
changes something, with the permission it needs; a route missing from it is refused for everyone (a test walks the
dashboard's routes and fails on any changing route without an entry). Some reads also need more than a viewer's role:
the file browser of the machine (an editor's, since jobs read what the service account can read), the project's
catalog file project.db and its copies in backups/ (an editor's: it holds every job's settings, with the machine's
folder paths, in one file; a viewer sees the same settings job by job on the pages) and the list of the account's
other projects (an owner's). The pages hide or disable what a role cannot do; a refused request says which
right is missing. A disabled user keeps their entry, so that the audit trail still names that person; their sessions
end at once.

## The user list and its protection

The list is the file `.celeris/users.json` in the project, readable and writable only by the service account (mode
0600). It holds, per user, a name, a role, the two flags, whether the user is disabled, and the password as an scrypt
hash (Python's `hashlib.scrypt`, n = 2^14, r = 8, p = 1, a random 16-byte salt per user); passwords are compared in
constant time. It is kept outside the catalog (project.db) because the catalog is read by every job process, copied
into the catalog's backups and, in a group setup, readable by the laboratory group, while the password hashes belong
to the service account alone; a repair or rebuild of the catalog also leaves the list untouched.

Every change of the list is an audit entry: `user.added`, `user.changed` (role or flags), `user.disabled`,
`user.enabled`, `user.password_reset` (by an owner), `user.password_changed` (by the user), `users.settings_changed`
(session timeout), `users.confirmed`, `project.handover`. Each carries the SHA-256 of the new list file and the list's
roster without passwords (names, roles, flags and a 16-character fingerprint of each password record). When the
dashboard reads the list it compares the file's SHA-256 with the last one recorded. A difference means the file was
changed outside Celeris: the page says so, and until an owner or co-owner confirms the list (`users.confirmed`, with
the old and new SHA-256) only users who were owners or co-owners in the recorded roster, with their password record
unchanged, can log in. A list file, or a `.celeris` folder, owned by another OS account than the one the dashboard
runs as admits no login at all: the account that runs a project writes its list, and the recorded list is read
from the same folder, which that other account could write as well. Such a project is served by its own account,
or taken over with a handover (below). The owner is read from the opened list file itself (on Windows from the
security descriptor of the open file and of the folder), an owner that cannot be read counts as another account, and
the user that logs in is taken from that same reading of the list. A change of the file's owner is noticed at the
next request. On an NFS
export that stores the files of the dashboard's account under another user id (root squashing), the list is compared
with the user id that a new file of the dashboard's account receives in that folder. This rule does not protect a
project on a share that presents every file as owned by the dashboard's account (a CIFS mount with a fixed `uid=`,
an export that maps all users to one): there the file's owner tells nothing about who wrote the list, and such a share
should hold only projects of people who are trusted with the dashboard. A role or a password written into
the file by hand therefore opens nothing before an owner has looked at it. The trail is read on every check, so a list
that disappears, becomes unreadable or is emptied while the trail's last list had users does not switch the logins
off: it locks the project's dashboard until it is restored or the removal is confirmed on the command line
(`celeris users PROJECT confirm`). Only the service account changes the list (its dashboard, or its own command line);
another account that can write the project folder takes the project over with a handover instead. The project's
`.celeris` folder is never served by the dashboard, whatever the route.

These passwords guard the dashboard, not the disk. Whoever controls the service account (or the machine's
administrator) can read and change every file of the project, the list and the catalog included. Celeris makes such a
change visible (the list's SHA-256 in the audit trail, the trail's own hash chain and its anchors, docs/audit-trail.md),
not impossible. The same holds for the laboratory group in a group setup: its members can change the project's files
directly with their own accounts.

## Logging in, sessions

The login page names the project. A session is a cookie per project, signed with a key that the service account keeps
outside the project (`~/.config/celeris/session_keys/`, mode 0600, or `CELERIS_SESSION_KEYS`; a key file another
account owns or others can write is refused), so that no file of the project can give or plant it; it carries the user, the time it began and a counter that changes when the user's
password is changed or reset or the user is disabled, so such a change ends every session of that user. A session
lasts at most 30 days. Log out ends every session of that user that began before it, in every browser (the time is
kept beside the last login in `.celeris/logins.json`), and a login made afterwards starts a new one. An optional timeout (Project → People, Login settings; off by default) ends a session that has
not been used for the given number of minutes. A wrong password costs one second, and wrong attempts wait for each
other; after five wrong passwords in a row for one name from one address, each further attempt for that name from
that address waits 1, 2, 4 ... seconds (at most a minute), whatever password is sent. Attempts from another address
are not affected, so wrong passwords sent from elsewhere do not keep a user out. Scripts may send `X-Celeris-User` and `X-Celeris-Password` headers
instead of a cookie (a wrong one costs a second as well; the check runs off the dashboard's event loop).

A dashboard serves several projects at once, each browser tab showing its own (Project menu, and the list of open
projects in the top bar). Sessions belong to one project: a project with users needs its own login before the dashboard
serves it to that browser, and the login page names the project it is for. Opening or closing a project with users
needs a login to that project with the right to manage the dashboard (owners and co-owners), or the dashboard's own
password; the list of open projects shows a user only the projects that user may open. A login to a project's users
opens that project in the dashboard. Updating or restarting the dashboard, and its API description, need the
dashboard's own password (or its OS account), since they affect every project it serves. The dashboard's shared password (`--password-file`, `CELERIS_WEB_PASSWORD`) keeps working for projects without
users; for a project with users its users' logins apply, and the shared password alone does not open it. A dashboard
that serves a project with users may listen on the network without a shared password; it then serves only projects
with users to other machines. A request naming a project with users that the dashboard does not serve yet opens it only
after its user has logged in, and never a project that another dashboard serves or another OS account runs.

The first user (the owner) is added from the machine that runs the dashboard (a browser there, or through an ssh
tunnel), with the dashboard's shared password, or on the command line (`celeris users PROJECT add NAME`). Anyone else
who can reach a dashboard without a password cannot make themselves the owner of a project. There is no recovery key
and no password recovery: an owner resets a forgotten password, and a project whose owners have all left is taken over
by a handover (below). Behind a reverse proxy on the same machine every client would appear as this machine: a
request that carries Forwarded, X-Forwarded-For or X-Real-IP is therefore never taken as local.

## Working at the same time

**Edit leases.** One person at a time edits a job in an interactive editor: the mask editor, the model editor (the
Edit tab of an atomic model and the Exemplar page), the review of picks, the curation review, filaments drawn by hand,
manual picking, the micrograph panel's limits and the threshold of a picking job. The server gives the person who makes
the first change the edit lease of that job and editor, renews it with every change and with the page's ping (every
20 seconds), and ends it when the page closes or two minutes after the last ping. Meanwhile another user's page says
"Being edited by X since hh:mm", and their changes are refused (HTTP 423). An owner or co-owner may take the editing
over; this is recorded (`lease.taken_over`, with whom it was taken from), and the previous holder's next change is
refused.

**Versions.** A change to a job that has not started (its settings, inputs, lane or GPU sharing; cancelling or
deleting it) carries the version of the job the page showed: the number of the job's newest edit entry in the audit
trail. When another user changed the job since, the change is refused (HTTP 409) with who changed it and when, and the
page asks to reload instead of overwriting the other person's change. Requests without a version (scripts, the Python
API) are not checked.

The test `tests/test_multiuser.py::test_two_users_at_once_through_one_dashboard` runs a real dashboard (uvicorn, in a
process of its own) with two logged-in users who make, change and lease jobs at the same time; it checks that the
audit chain verifies, that every entry names the person who made the change, that each refused change left nothing,
and that the jobs end as the accepted changes made them. `scripts/multiuser_browser_check.py` does the same in two
browser contexts.

## Signatures

On a project with users a signature on a finalised record is made by the logged-in user, under their own name, and asks
for their own project password again (method `project_user`, authenticated). The rules that a reviewer or approver is
not an author, that the same person does not sign the same meaning twice and that an author has not reviewed are
checked by user id as well as by name. Projects without users keep the earlier methods (the dashboard's password typed
again, or the OS account for the command line and the API; docs/audit-trail.md).

## Handover

A project is handed to another OS account with

    celeris handover PROJECT [--user NAME] [--force]

(or `cel.handover(PROJECT, owner, password)` in Python), run by the account that takes the project over. That account
needs group write access to the project folder (see the group setup). The handover makes this account the project's
service account (`.celeris/service.json`): from then on the dashboard and the jobs of the project run as it, and a
dashboard started by the old account refuses to serve the project. It is refused while the old account's dashboard
still serves the project (its catalog owner record is live) unless `--force` is given; both cases are recorded. The
entry `project.handover` holds the old and the new account, the host, the time, whether it was forced and who became
the owner.

The Celeris user who becomes the owner is an existing co-owner or a new user, whose password is asked on the terminal.
When the new account can read the old list, the list is kept (former owners become co-owners). When it cannot (the old
account's file is 0600), the list is rebuilt from the audit trail's last roster with every password cleared, and the
new owner sets new passwords on Project → People. The old account's `.celeris` folder is kept beside the new one
(`.celeris.before-handover-<time>`), named in the handover's audit entry. A new session key ends every session
of the old dashboard. The data never depend on Celeris: results are ordinary files in the project folder.

## Group setup

So that the laboratory (and its principal investigator) can always read and copy a project, the project folder should
belong to the laboratory's group, with group read and write permission and the setgid bit on its folders, so that new
files and folders inherit the group:

- at creation: the New project form's group field, `cel.open(PROJECT, create=True, group="lab")`, or on an existing
  project `celeris group PROJECT lab` (the account running it must belong to the group);
- the dashboard and the job processes it starts then use the umask 002 whenever the project folder is group-writable,
  so files written by jobs stay group-readable and -writable; the shell of a user who writes into the project by hand
  should use `umask 002` too.

The user list stays readable by the service account alone (mode 0600) in a group setup, and the `.celeris` folder
carries the sticky bit (mode 3770): the group may list it, but no other account can delete or replace the service
account's files in it. Another account can still rename the whole folder (the project folder is group-writable);
the logins then lock, as for a removed list.

## The single-dataset 2D endpoints

Besides the project pages, the dashboard keeps an older interface for scripts: the routes /api/status, /api/live,
/api/result/..., /api/load, /api/classify and the others of `webapp_session2d.py`. They act on one data set of
particles held in the dashboard's memory, not on a project, and no page of the dashboard calls them. In a project with
users they follow the project's roles, and the data set is tied to the project in which it was loaded:

| Route | Viewer | Editor, owner |
|---|---|---|
| GET /api/defaults, /api/abinitio/defaults (the settings and their help) | yes | yes |
| GET /api/status, /api/live, /api/result/NAME, its class images, /api/suggest/NAME, /api/sets/NAME, /api/map/NAME/FILE | yes, for a data set loaded in this project | yes, the same |
| GET /api/browse, /api/peek, /api/discover (the machine's files), /api/recent (the particle files recently loaded on this machine) | no | yes |
| POST /api/load, /api/classify, /api/stop, /api/continue, /api/optimize, /api/select, /api/abinitio, /api/export, /api/recent | no | yes, for a data set loaded in this project (a load: any time the slot is free) |

A data set loaded by a user of one project is not shown to, or changed by, the users of another project served by the
same dashboard, nor requests without a project login; one loaded without a project login (a project without users, a
script on the service account) is not shown to a project's users. For those requests /api/status answers only whether
the slot is busy (`loaded` false, `elsewhere` says why), /api/live answers that nothing runs, and the other routes
answer 403. A load replaces the data set in memory whoever loaded it, as before; its results stay in its own work
folder and come back when the same file is loaded again. A project without users, with no project login involved,
works as before.

## Clusters

Jobs sent to a cluster lane are submitted by the dashboard, under the service account's login on the cluster: they use
that account's quota, priority and storage. Choosing a lane is an editor's right; adding or changing a cluster lane,
like the other settings of the account and of the machine (scratch disk, GPU sharing, updates), is an owner's.

## What is not covered

- Celeris does not create or manage OS accounts, and it does not separate users at the level of files: every job runs
  as the service account.
- There is no single sign-on and no directory service; passwords are per project.
- The logins protect the dashboard's HTTP interface. A temporary viewer that `celeris render` starts on 127.0.0.1 for
  its own headless browser does not ask for a login (it never serves `.celeris`).
- Browsers send a cookie to every port of a host name. On a machine where other people run web services of their own
  (a shared login node), a session cookie of this dashboard can reach them when the user visits them; serve the
  dashboard from a machine where only trusted programs listen, or through an ssh tunnel.
- The settings of the service account itself (its presets and workflows of scope user, its Studio startup script and
  colour themes, its clusters, scratch disk, GPU sharing, updates) are an owner's; project-scope presets and workflows are an editor's.
- Viewers read; some reads write files of their own (a report downloaded is written into report/ first, the model
  page's map is prepared in the job's data folder).
- No regulatory validation has been done; automated tests check the behaviour
  described here.
