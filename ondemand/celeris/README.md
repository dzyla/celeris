# Celeris as an Open OnDemand interactive app

This folder is an Open OnDemand (OOD) batch-connect app. It starts the Celeris dashboard (`celeris-web`) as a
batch job on a compute node, and the session card's button opens it in the browser through OOD's node proxy.
The dashboard's own jobs then run on that node, on the GPUs the session requested.

## Files

| File | Purpose |
| --- | --- |
| `manifest.yml` | Name, category and description shown in the OOD menu. |
| `form.yml` | The session form: Celeris command, modules, project folder, account, partition, GPUs, cores, memory, hours, terms acknowledgement. |
| `submit.yml.erb` | The scheduler request (Slurm `--gres`, `--cpus-per-task`, `--mem`). |
| `template/before.sh.erb` | Picks a free port and a session password. |
| `template/script.sh.erb` | Starts `celeris-web` below the proxy path `/rnode/<host>/<port>`. |
| `view.html.erb` | The session card's button: posts the session password to the dashboard's login. |

## Installation

1. Copy the folder to the OOD apps directory, for example `/var/www/ood/apps/sys/celeris`, or to a developer
   sandbox (`~/ondemand/dev/celeris`) to try it first.
2. Set `cluster:` in `form.yml` to the name of the cluster's file in `/etc/ood/config/clusters.d/`.
3. Allow the proxy to reach the compute nodes: the cluster's `host_regex` in `ood_portal.yml` must match the
   nodes' host names (the same setting Jupyter and RStudio apps need).
4. For a scheduler other than Slurm, write the requests in `submit.yml.erb` in its native form (comments in the
   file give the LSF and PBS equivalents).
5. Celeris itself: either each user installs it (`sh install.sh` from a release; the form's default command is
   where the installer puts `celeris-web`), or the site provides a module, in which case set the form's default
   modules (for example `celeris`) and leave the command empty, so that `celeris-web` is found on the PATH.

## How the session works

- `before.sh` chooses a free port on the node and a 16-character password; OOD stores both in the session's
  `connection.yml`.
- `script.sh` exports `CELERIS_WEB_PASSWORD` (the password) and `CELERIS_BASE_URL=/rnode/<host>/<port>`, then
  runs `celeris-web --host 0.0.0.0 --port <port> --workdir ~/.local/share/celeris/web [--project ...]`.
- OOD's `/rnode/` proxy removes the prefix before it forwards a request; the dashboard adds the prefix to the
  absolute paths in its pages, scripts, redirects and cookies (`celeris/basepath.py`). The `/node/` proxy, which
  keeps the prefix, works too.
- The button posts the password to `/rnode/<host>/<port>/login`, so the user is logged in without typing it.
  A project that has its own user accounts (Project > Users) asks for a name and password instead.
- The terms of use are acknowledged once per user, either with the form's check box (`--accept-license`) or
  at a terminal. Without an acknowledgement the dashboard does not start; the session's `output.log` says why.

## Notes for users

- Jobs running when the session ends are stopped with it. MotionCtf, Pick, Extract and TemplateMatch resume
  where they stopped when the project is opened again (the job's Resume button); other job types start again.
- Jobs can also be sent from the dashboard to the cluster's scheduler (Project > Compute & storage > Clusters),
  in which case they outlive the session; their results are read in when the project is opened again.
- The dashboard keeps its settings and the list of projects in `~/.config/celeris` and
  `~/.local/share/celeris/web`, shared by every session of the user.

## Testing

`ondemand/emulate/run.sh` in the source repository emulates a session without OOD (the basic template's
`find_port` and `create_passwd`, the rendered templates, and a proxy that strips `/rnode/<host>/<port>`), then
logs in and loads the dashboard through the proxy with `curl`.
