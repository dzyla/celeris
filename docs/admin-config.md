# The administrator's configuration

Celeris reads one machine-wide file that an administrator writes for every account on a computer. It holds a
policy that users cannot change (updates, network use, clusters, downloads, the agent server), defaults for
Celeris's settings that each account may change for itself, and settings that no account can change. Without this
file Celeris behaves as before: each account's own settings decide.

`celeris config` prints what applies to the account that runs it and where each value comes from; Project >
Compute & storage shows the same in the dashboard, under "Administrator's configuration". A commented example of
the file is [celeris.example.yaml](celeris.example.yaml).

Network access in short: by default a running dashboard checks for a new version of Celeris at most every 6 hours
(the first check 20 s after it starts), and Celeris downloads from public archives only when a user asks for it. One
file switches both off for every account on the computer:

```yaml
# /etc/celeris/celeris.yaml (Linux; macOS and Windows paths below), owned by root, readable by all
updates: off      # no update check and no update: Celeris never contacts the update source
downloads: off    # no download from public archives (EMPIAR, PDB / EMDB, AlphaFold DB, UniProt, tutorials, ...)
```

With both keys set, what remains is the installer, connections to the dashboard itself, the cluster lanes an account
configured (`clusters: off` stops them) and two requests the user's browser makes for the dashboard pages (web fonts,
and Plotly when the `plotly` package is not installed); all are listed under [Network connections](#network-connections). Inside a container the host's file is not seen unless it is bound into
the container; the environment setting `CELERIS_UPDATES=off` (for example `apptainer run --env CELERIS_UPDATES=off ...`)
turns the update check off for that process, and it can only tighten the policy, never loosen it.

## Where the file lives

| System | File |
|---|---|
| Linux and other Unix systems | `/etc/celeris/celeris.yaml` |
| macOS | `/Library/Application Support/Celeris/celeris.yaml` |
| Windows | `C:\ProgramData\Celeris\celeris.yaml` (the common application data folder as Windows reports it) |

The location is fixed. No environment variable or user setting moves it: on Windows the folder is asked of the
operating system, not read from `%ProgramData%`, which any program may set for itself.

The file must be readable by every account and writable only by administrators. On Linux and macOS Celeris checks
this: the file and every folder on its way from `/` (links followed) must belong to root and must not be writable by
their group or by other accounts (a sticky folder of root's such as `/tmp` excepted). When the file is missing, see
"No file" below. On Windows Celeris reads the
owner and the access list of the file and of every folder on its way from the drive each time it reads the policy
(about 0.2 ms), before and after reading the file:

- every owner must be Administrators, SYSTEM or TrustedInstaller;
- on the file and its folder (`Celeris`), no other account may write, add, delete, change permissions or take
  ownership;
- on the folders further up (`C:\ProgramData`, `C:\`), no other account may delete, rename what they hold, change
  permissions or take ownership. Adding a file or folder is allowed there, as Windows allows Users in
  `C:\ProgramData`: what such an account adds is its own, and its owner is refused;
- entries that only apply to what is created inside a folder, and entries that deny access, do not count; an entry of
  a kind the check does not read makes the file unusable;
- no component of the path may be a link or junction, and the file must be on the computer's own disk (not a network
  share).

The check takes Administrators, SYSTEM and TrustedInstaller as the accounts that may change the file: an account
given the privileges to restore files or take ownership of them (user rights "Restore files and directories", "Take
ownership of files or other objects") can change it whatever its access list says, so these rights belong to
administrators only. When a folder that others could write is secured, write the file anew (the installer
writes a new file and renames it into place): a program that opened the old file for writing before keeps that access.

The installer and the command below set the folder's owner to Administrators and its access list to Administrators
and SYSTEM (full control) and Users (read).

### No file

Without the `Celeris` folder (`/etc/celeris`, `/Library/Application Support/Celeris`, `C:\ProgramData\Celeris`) there
is no administrator's configuration on the computer: every policy key has its permissive value and each account's own
settings apply, whatever the folders above it (`/etc`, `C:\ProgramData`, the drive) allow. `celeris config` then says
"no administrator's configuration on this computer". An administrator who sets a policy creates that folder.

When the folder exists but holds no `celeris.yaml`, the file counts as absent only if no other account could have
removed it: the folder must pass the checks above (Linux, macOS: root's and not writable by others; Windows:
owned by Administrators, SYSTEM or TrustedInstaller, and no other account may write, add, delete, change permissions or
take ownership). Otherwise Celeris fails closed. A link that names nothing, where the folder or the file should be,
fails closed too.

## What the file holds

```yaml
updates: off              # policy keys: only the administrator sets them
downloads: allowed
contact: "IT service desk, extension 1234"

defaults:                 # for every account; each account may change them for itself
  CELERIS_VRAM_GB: 20
  local.scratch: /scratch/celeris

locked:                   # for every account; no account can change them
  CELERIS_GPU_LOCKS: /var/lib/celeris/gpulocks
  local.update_check: false
```

The format is a small part of YAML: `key: value` lines at the left margin, two sections (`defaults:` and `locked:`)
whose lines are indented with spaces, comments after `#`, and values in quotes when they hold a `#`. Anything else
(another key, a value Celeris does not know, a key given twice, tabs) makes the file unusable, and Celeris then treats
it as described in "A file that cannot be used".

### Policy keys

A policy key not in the file takes its permissive value, the behaviour of Celeris without a file.

| Key | Values (permissive value first) | What it does |
|---|---|---|
| `updates` | `allowed`, `notify`, `off` | See "Updates" below. |
| `dashboard_network` | `allowed`, `off` | `off`: a dashboard listens on this computer only (`127.0.0.1`, `::1`, `localhost`); `celeris-web --host 0.0.0.0` stops with the reason (the model editor, `exemplar`, always listens on this computer only). Users reach it through an ssh tunnel. |
| `dashboard_password` | `optional`, `required` | `required`: `CELERIS_WEB_NO_PASSWORD` is ignored, so every dashboard asks for its password; so does the model editor's (`exemplar`), whose browser window logs in by itself. |
| `clusters` | `allowed`, `off` | `off`: no compute lane other than this computer. Cluster lanes in lanes.yaml and in projects are not read, no submit, status or cancel command runs, and lanes cannot be added; a job set to run on a cluster lane is not submitted, and the reason given is the policy's. |
| `downloads` | `allowed`, `off` | `off`: no download from public archives and services, which users otherwise start themselves (the list is in "Network connections"). Celeris refuses before any connection is opened; maps, models and data sets are then given as local files. |
| `mcp` | `allowed`, `off` | `off`: `celeris-mcp`, the server through which AI agents use Celeris, does not start. |
| `contact` | text | Shown with every refusal, for example the address of the IT service desk. |

Celeris has no telemetry: it sends no usage data anywhere, so there is no key for it. The audit trail of a project
cannot be switched off; its background checksumming can (`CELERIS_AUDIT_HASH`), and an administrator who wants it on
for every account locks that setting (`locked:` with `CELERIS_AUDIT_HASH: "on"`).

### Updates

| `updates:` | Update check | Update applied | Network contact with the update source |
|---|---|---|---|
| `allowed` (or no file) | as each account sets it (on by default, at most every 6 hours) | by the Update button, by itself when an account turned that on, or by `celeris update` / `celeris web update` | yes |
| `notify` | allowed: the dashboard says when a newer version exists | never | the check only (`git ls-remote` and `git fetch` of the checkout's origin, or GitHub's latest-release query for a release install) |
| `off` | never | never | none |

Under `off` and `notify` the following are refused, each with the administrator's reason:

- the dashboard's Update button and its automatic updates (the switches on Compute & storage are shown disabled,
  with "Updates are managed by your administrator");
- `POST /api/project/update/run` (HTTP 403), and under `off` also `POST /api/project/update/check`;
- a restart of a dashboard onto code that differs from the code it runs (the commit moved, or files of the package
  changed on disk): it would apply an update, so the administrator restarts the dashboards after an update. A restart
  on the code a dashboard already runs stays allowed;
- `celeris update` (under `notify`, `celeris update --check` only reports what is new), `celeris web update` and
  `cel.update_dashboard()`;
- updates asked for by scripts and agents, whatever `update_requests` says;
- `python celeris/_rescue.py latest`. `python celeris/_rescue.py back`, which returns the checkout to an earlier
  commit, stays allowed under every policy.

Each refusal of the dashboard routes is recorded in the audit trail of every project the dashboard serves (action
`software.update_refused`, with what was asked and the policy).

`CELERIS_UPDATES` (`off`, `notify` or `allowed`) in the environment of a Celeris process can make the update policy
stricter for that process, never looser: with `updates: notify` in the file, `CELERIS_UPDATES=off` turns checks off
and `CELERIS_UPDATES=allowed` changes nothing. A value Celeris does not know counts as `off`.

### Defaults and locked settings

Both sections take two kinds of names:

- an environment setting of Celeris, `CELERIS_` followed by capital letters, digits and underscores (for example
  `CELERIS_VRAM_GB`, `CELERIS_SCRATCH`, `CELERIS_GPU_LOCKS`, `CELERIS_CONFIG_DIR`, `CELERIS_AUDIT_HASH`); the
  user guides and `docs/scratch.md`, `docs/gpu-locks.md` and `docs/clusters.md` describe them;
- `local.<key>`, a key of the `local:` section of an account's lanes.yaml: `local.scratch`, `local.scratch_gb`,
  `local.gpu_locks`, `local.update_check`, `local.update_auto`, `local.update_requests`, `local.update_signed`, `local.default_lane`.

For one setting the order is:

1. the administrator's locked value;
2. the account's environment (`CELERIS_...` set where Celeris is started);
3. the account's own files (lanes.yaml; for the scratch disk also the project's own setting);
4. the administrator's default;
5. Celeris's built-in default.

Seven environment settings have a twin in lanes.yaml: `CELERIS_SCRATCH` (`local.scratch`), `CELERIS_SCRATCH_GB`
(`local.scratch_gb`), `CELERIS_GPU_LOCKS` (`local.gpu_locks`), `CELERIS_UPDATE_CHECK` (`local.update_check`),
`CELERIS_UPDATE_AUTO` (`local.update_auto`), `CELERIS_UPDATE_REQUESTS` (`local.update_requests`) and
`CELERIS_UPDATE_SIGNED` (`local.update_signed`). A default given
under either name applies at the lanes.yaml level, so an account's own lanes.yaml still overrides it; locked, it
applies to both. Values that hold secrets (names with PASSWORD, TOKEN, SECRET or KEY) are shown as "(set)" by
`celeris config` and in the dashboard.

A few names are not settings and are refused in the file: the process state a dashboard passes to the processes it
starts (`CELERIS_WEB_RESTART`, `CELERIS_WEB_SUPERVISOR`, `CELERIS_WEB_LISTEN_FD`, `CELERIS_GPU_HELD`,
`CELERIS_GPU_SHARE`, `CELERIS_GPU_HOLD_FDS`, `CELERIS_GPU_HOLD_DIR`, `CELERIS_OOM_ADJ`, `CELERIS_SITE_APPLIED`) and
`CELERIS_UPDATES` (the `updates` key sets that policy). `celeris config` names a setting in the file that this
version of Celeris does not read, which is how a misspelt name shows.

Not yet covered: job presets, saved workflows and project defaults have no machine-wide level; they stay per account
and per project, and the administrator's file cannot set or lock them.

### A file that cannot be used

A file that exists but cannot be read or parsed, that holds a key or value Celeris does not know, or that another
account than root (Windows: Administrators, SYSTEM, TrustedInstaller) could change, is not used, and Celeris fails closed: every policy key takes its
strictest value (`updates: off`, `dashboard_network: off`, `dashboard_password: required`, `clusters: off`,
`downloads: off`, `mcp: off`), and the `defaults:` and `locked:` sections are not applied. `celeris config`, the
Compute & storage page and every refusal give the reason. A folder in the path that cannot be looked into counts the
same way. A missing file is not an error in itself ("No file" above).

## Setting it

As root (Linux, macOS):

```bash
sudo sh -c 'mkdir -p /etc/celeris && chmod 755 /etc/celeris && printf "updates: off\n" > /etc/celeris/celeris.yaml && chmod 644 /etc/celeris/celeris.yaml'
```

On macOS the folder is `/Library/Application Support/Celeris`. On Windows, in a PowerShell run as administrator:

```powershell
$d = 'C:\ProgramData\Celeris'; New-Item -ItemType Directory -Force $d | Out-Null
icacls $d /setowner '*S-1-5-32-544'; icacls $d /reset
icacls $d /inheritance:r /grant:r '*S-1-5-32-544:(OI)(CI)F' '*S-1-5-18:(OI)(CI)F' '*S-1-5-32-545:(OI)(CI)RX'
Set-Content -Encoding ascii (Join-Path $d 'celeris.yaml') 'updates: off'
```

(`C:\ProgramData` is the usual common application data folder; the installer and `celeris config` name the one the
computer uses.)

The installer also sets the update policy. Run `sh install.sh --updates off` on Linux or macOS,
`.\install.bat --updates off` in PowerShell, or `install.bat --updates off` in Command Prompt. The policy values
are `off`, `notify` and `allowed`. Run with the rights to write the file (as root, or from an administrator's prompt), it
writes or changes the `updates:` line and keeps the rest of an existing file; in its window it also asks for the update
policy when it has those rights. Run without them, it prints the one command an administrator runs. With an update
policy other than `allowed`, the installer does not ask about automatic updates, and it updates an existing installation
from git (from its repository) only when it runs with an administrator's rights; `--release` installs the release's own
files. Under `clusters: off`, `--cluster` (the test job on a cluster's nodes) is refused.

Changes take effect without a restart for the policy keys (Celeris reads them at each use). Defaults and locked
settings are read when a Celeris process starts: a running dashboard keeps its values until it is restarted, and the
jobs it starts afterwards inherit them.

## Network connections

Celeris opens network connections in these cases. Under `updates: off` and `downloads: off` together, the only
remaining ones are those of the installer, connections to a dashboard (the user's browser, ssh tunnels), cluster
lanes the account configured (also off with `clusters: off`), and the fonts below.

| What | Host | When | Policy key |
|---|---|---|---|
| Update check | the checkout's git origin (by default `github.com`), or `api.github.com` for a release install | at most every 6 hours while a dashboard runs and the check is on (every hour with automatic updates on, `CELERIS_UPDATE_EVERY_S`); "Check now"; `celeris update` | `updates` (`off`: never) |
| Update | the checkout's git origin; PyPI and `github.com` (pdb_align's source archive, served from `codeload.github.com`) when the dependencies changed | the Update button, automatic updates, `celeris update`, `celeris web update`, `_rescue.py latest` | `updates` (only `allowed`) |
| Structures and maps | `files.rcsb.org`, `data.rcsb.org`, `search.rcsb.org`, `files.pdbj.org`, `files.wwpdb.org`, `www.ebi.ac.uk` (EMDB, PDBe, InterPro), `ftp.ebi.ac.uk`, `alphafold.ebi.ac.uk` | a PDB, EMDB or AlphaFold identifier given to ImportMap, VolumeTools, the model tools or the Studio; the ligand report and model validation (chemical component definitions, cached); the Sample page | `downloads` |
| Sequences | `rest.uniprot.org`, NCBI BLAST at `www.ebi.ac.uk` (with the e-mail address the user enters) | "Find structures" and the Sample page | `downloads` |
| EMPIAR | `www.ebi.ac.uk/empiar`, `ftp.ebi.ac.uk` (HTTPS and FTP), `fasp.ebi.ac.uk` through the user's own `ascp` | the EMPIAR page and the DownloadEMPIAR job | `downloads` |
| Tutorials | `ftp.empiar.pdbj.org`, `ftp.ebi.ac.uk` (HTTPS; T20S and TMV also FTP), `ftp.mrc-lmb.cam.ac.uk` (FTP, β-galactosidase only when neither EMPIAR copy can be reached) | `celeris tutorial`, Project > Tutorials, `cel.tutorial` | `downloads` |
| CZ cryoET data portal | `graphql.cryoetdataportal.cziscience.com`, `files.cryoetdataportal.cziscience.com` | the portal page and the DownloadCZPortal job | `downloads` |
| Model-building weights | `github.com` (the `structor-w2` release asset), which redirects to `release-assets.githubusercontent.com`; the address in `CELERIS_STRUCTOR_URL` when it is set | the Structor job and the model editor's Build here, only when the weight file shipped in the package (`celeris/structor_data/`) is missing and none is given by `CELERIS_STRUCTOR_WEIGHTS` or found in the user cache | `downloads` |
| Deposition | `deposit.wwpdb.org` | a OneDep deposition the user starts with their credentials | `downloads` |
| Cluster lanes | the hosts in the account's lane commands (ssh, scheduler commands) | jobs submitted to a cluster lane | `clusters` |
| Fonts | `fonts.googleapis.com`, `fonts.gstatic.com` | loaded by the user's browser with the dashboard and Studio pages | none |
| Plotly | `cdn.plot.ly` | by the user's browser, only when the Python package `plotly` is not installed | none (install `plotly`) |
| Installer | `download.pytorch.org`, `pypi.org`, `files.pythonhosted.org`, `astral.sh`, `github.com` (also pdb_align's source archive, served from `codeload.github.com`) | `install.sh` / `install.bat` (a reachability check, then the downloads); `--git` clones from the given repository | none: run by an administrator or user |

Nothing is contacted at import or at the start of a dashboard except the update check, which waits 20 s after the start
and runs only when the update policy and the account's setting allow it.

## Updating by hand

With `updates: off` or `notify`, the administrator updates Celeris and restarts the dashboards:

- **A git checkout** (an install with `--git`, or a clone): review the new release, then in the checkout
  `git fetch --tags origin` and `git checkout <reviewed tag>` (or `git merge --ff-only <reviewed tag>` on the branch);
  then `pip install -e .` in Celeris's environment if pyproject.toml's dependencies changed. `git log`, `git diff` and
  `git verify-tag` (when releases are signed) show what changes.
- **A release install**: download the reviewed release, unpack it and run its install file with the same `--prefix`; it
  updates the existing installation and keeps projects and settings.
- **A wheel or a container image**: install the reviewed wheel with pip, or build the image from it.

Then restart each running dashboard (stop it and start it again, or restart the service that runs it). Running jobs
finish on the code they loaded. `python celeris/_rescue.py back` returns a checkout to the commit a dashboard last ran
on, should the new version not start.

## Installing for several users

The policy binds Celeris's own settings and code paths. An account that can change Celeris's code (its own checkout
or environment) can change what that code does, so the policy holds only for an installation that users cannot write.
For a shared computer:

1. Install Celeris as root into a folder users can read but not write, for example
   `sudo sh install.sh --prefix /opt/celeris --updates off`.
2. Write `/etc/celeris/celeris.yaml` (or check the one the installer wrote) and run `celeris config` as an ordinary
   user to see what applies.
3. Users start `/opt/celeris/env/bin/celeris-web` under their own accounts; their settings and projects
   stay in their own folders.

An account that installs its own copy of Celeris from the release or from git still reads the same file for its policy
keys, but it can change that copy's code. In the same way, Python code an account runs itself (a script or notebook that
imports `celeris`) can change the settings of its own process after Celeris has applied them; the policy binds what
Celeris's programs, its dashboard and the processes they start do, not what other code in the same process does.
