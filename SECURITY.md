# Security policy

## Reporting a vulnerability

Report security issues through a
[private GitHub security advisory](https://github.com/aleff-ferreira/dronestrata/security/advisories/new).
Do not open a public issue containing credentials, survey imagery, flight
coordinates, controller exports, or reproducible exploit details.

Include the affected version, operating system, deployment mode, expected trust
boundary, and a minimal reproduction with private mapping data removed. Reports
will be assessed against the latest `main` branch and the current release.

## Security boundary

dronestrata is a local operator console. Its default loopback binding, paired LAN
links, artifact capabilities, path sandboxing, and explicit dependency approvals
are security controls, not substitutes for host or network access control. Do
not expose the plaintext server to an untrusted network or install dependencies
from an unreviewed source.

Survey and mission data should remain outside Git. Before publishing a branch,
check that it contains no photos, coordinates, controller folders, run state,
local paths, tokens, or generated diagnostic bundles.
