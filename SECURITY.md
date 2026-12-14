# Security policy

## Reporting a vulnerability

Please do not report a security vulnerability in a public GitHub issue, discussion or pull request. Report it
privately with GitHub's private vulnerability reporting: the *Security* tab of https://github.com/dzyla/celeris, then
*Report a vulnerability* (https://github.com/dzyla/celeris/security/advisories/new). The report is visible only to us
and to the reporter.

A useful report names the Celeris version (`celeris --version`) and how it was installed (release installer, git
install, wheel or container image), the part concerned (the dashboard, the MCP server, the installer, the self-update,
a job type), the steps that reproduce the problem and what an attacker could do with it. Please do not attach data
that you are not allowed to share.

The report is answered in the private advisory. A fix is published as a new release, and the advisory is
made public with the release.

## Supported versions

Security fixes are made in the newest release.

## Security-relevant defaults

- The dashboard (`celeris-web`) listens on 127.0.0.1 unless `--host` names another address, and every dashboard asks
  for a login (`CELERIS_WEB_NO_PASSWORD=1` turns the login off for tests and embedded use, on the local computer
  only). Serving on the network needs a password or a project with user accounts. The dashboard speaks plain HTTP
  unless it is given a certificate (`--ssl-certfile`, `--ssl-keyfile`), so from another computer it is reached through
  an ssh tunnel or https ([docs/guide-shared.md](docs/guide-shared.md#the-dashboard-password-and-the-network)).
- The network connections Celeris makes, and the administrator's settings that turn them off, are listed in
  [docs/admin-config.md](docs/admin-config.md#network-connections).
- Projects shared by several users, their access rules and the signed audit trail are described in
  [docs/multi-user.md](docs/multi-user.md) and [docs/audit-trail.md](docs/audit-trail.md).
