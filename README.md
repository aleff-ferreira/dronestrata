# dronestrata

**Drone photos in. Defensible maps out.**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: AGPL-3.0-or-later](https://img.shields.io/badge/License-AGPL--3.0--or--later-2F855A.svg)](LICENSE)
[![Commercial license available](https://img.shields.io/badge/commercial_license-available-6B21A8)](COMMERCIAL.md)
![Runs locally](https://img.shields.io/badge/processing-local-111827)
![Cloud account not required](https://img.shields.io/badge/cloud_account-not_required-0F766E)

dronestrata is a local, browser-driven drone mapping pipeline. Point it at a
folder of geotagged photos and it guides the complete workflow: hardware
inspection, reconstruction, true orthorectification, quality review, and export.
It selects a CUDA COLMAP path when a compatible GPU is available and a hardened
MicMac path on CPU-only systems. No cloud account or photogrammetry tuning is
required.

![dronestrata flight-design workspace](drone_mission_gen_codex/docs/ui_screenshot.png)

*Public demo workspace shown with mocked browser geolocation at Golden Gate Park.*

## Start in 60 seconds

Python 3.11+ on 64-bit Linux or WSL2 is the supported zero-root installation
path.

```bash
git clone https://github.com/aleff-ferreira/dronestrata.git
cd dronestrata
./start.sh
```

`start.sh` creates or repairs a private Python environment, starts the local
server, and opens `http://127.0.0.1:8877`.

1. Drop a photo folder into **Photos** and choose **Inspect photos**.
2. Review the flight and hardware checks. Approve a local engine install only if
   the selected path needs one.
3. Choose **Build map**, follow live progress, and review the validated products.

The interface keeps advanced controls available in context, so a first run does
not depend on a separate setup manual.

For acquisition design, the opt-in evidence optimizer searches camera footprint,
GSD, relief, matchability, tier, altitude, overlap, heading, offset, guard-band,
and oblique-view alternatives; it then binds the selected flight to a
scaffold-first COLMAP reconstruction and per-level raster provenance. See the
[multiscale acquisition guide](docs/multiscale-acquisition.md).

## What you get

Every accepted run is a durable project with:

- a UTM-georeferenced RGBA orthomosaic GeoTIFF with honest no-data alpha;
- a continuous DSM GeoTIFF;
- coverage, sharpness, seam-visibility, and local-misregistration metrics;
- winner-view, seamline, overlap, displacement, and hotspot diagnostics;
- a manifest that records inputs, engine decisions, overrides, and artifacts;
- a locked quality baseline that can protect later rebuilds from silent regressions.

Consumer-drone GPS normally supports approximate global placement, not a
survey-grade absolute-accuracy claim. dronestrata reports that estimate separately
from relative camera alignment. Validated absolute accuracy requires suitable
checkpoints, ground control, RTK/PPK positions, or equivalent independent
reference evidence, and the delivered report states which evidence was actually
available.

![Forest-canopy orthomosaic produced by dronestrata](docs/figures/orthomosaic_canopy_preview.png)

*Autonomous reconstruction of 105 DJI photos over dense tropical canopy: one
continuous UTM-georeferenced mosaic plus DSM and QA bundle.*

## How it works

| Stage | Automatic behavior | Visible result |
|---|---|---|
| Inspect | Reads EXIF/GPS, checks capture geometry and estimates coverage | A plain-language readiness report |
| Route | Verifies actual CPU, RAM, GPU, CUDA linkage, and installed engines | A recommended engine with reasons and alternatives |
| Reconstruct | Runs CUDA COLMAP, hardened MicMac, or an available ODM fallback | Recoverable stages with live progress and logs |
| Orthorectify | Samples full-resolution photos through a continuous DSM | Winner-take-all color with consensus seam reselection |
| Validate | Measures coverage, sharpness, seams, and local displacement | Accepted products, diagnostics, or a specific corrective action |

The MicMac engine recovers from repetitive-vegetation orientation failures with
Martini global initialization. The COLMAP engine uses GPS-aware matching and
low-texture thresholds. The product stage avoids point splatting and multi-view
color blending: each output cell is projected into the original photos, then a
single source view is selected with bounded consensus reselection in high-risk
parallax areas.

## Operator control

Automation remains advisory wherever a valid choice exists. Engine selection,
measured QA decisions, baseline regressions, and other strong recommendations
can be explicitly overridden; the reason and outcome are recorded in the run
manifest. Missing, corrupt, unsafe-to-parse, or structurally invalid products
cannot be published as valid maps.

## Engines and platforms

| Engine | Best fit | Installation |
|---|---|---|
| **COLMAP with CUDA** | NVIDIA GPU; fastest dense reconstruction | Approved local micromamba environment. Budget about 2 GB download, 4 GB installed, and 6 GB temporary working space. |
| **MicMac** | CPU-only reconstruction and vegetation recovery | Existing `mm3d`, or a local MicMac build with dependencies repaired without root access. |
| **OpenDroneMap** | Optional fallback for an existing ODM setup | Native `odm` command or the `opendronemap/odm` Docker/Podman image. |

Managed engine installation is currently verified on Linux x86-64. Other
platforms can run only when a compatible engine and its dependencies are already
available.

## Architecture

```text
browser UI
  -> local Python API and durable project store
      -> photo inspection and hardware capability routing
      -> COLMAP / MicMac / ODM reconstruction
      -> continuous-DSM orthorectification
      -> product-contract validation and raster QA
      -> accepted artifacts, baseline, and debug bundle
```

Key modules:

- [`dronestrata/`](dronestrata/) - server, operator UI, project store, routing,
  reconstruction, orthorectification, QA, and dependency management.
- [`orthoGEN/`](orthoGEN/) - hardened MicMac CPU pipeline and orientation
  recovery.
- [Mission planner](drone_mission_gen_codex/) - embedded MapLibre flight design,
  validated DJI WPML/KMZ export, and transactional DJI Fly loading.
- [`tests/`](tests/) - pipeline, API, security, packaging, UI-contract, and
  regression coverage.

## Local API

`GET /api/project/status` reports the active project, route catalog, and hardware
profile. Core operations include `POST /api/map/start`, `GET /api/map/status`,
`GET /api/map/artifact?id=`, `POST /api/map/baseline`, and the
`GET/POST /api/dependencies/*` doctor routes. Artifact access is capability-based
and limited to the current project.

For explicit plaintext access on a trusted LAN, use:

```bash
./start.sh --host 0.0.0.0 --allow-insecure-lan
```

The server prints a paired URL. Do not expose the operator console to an
untrusted network.

## Development

```bash
.venv/bin/python -m pytest
cd drone_mission_gen_codex && ../.venv/bin/python -m pytest
```

The planner frontend has its own Vitest suite under
[`drone_mission_gen_codex/frontend/`](drone_mission_gen_codex/frontend/).

## Data and privacy

Photos, missions, controller folders, run state, diagnostics, outputs, and local
tool environments are ignored by Git. Clean installations keep managed state in
the user data directory; portable source runs can keep it inside the checkout.
Mapping data is processed locally. Online basemaps and optional geocoding contact
their selected tile or search provider, but mission and survey files are not
uploaded by default.

## Licensing

dronestrata is free software under the
[GNU AGPL-3.0-or-later](LICENSE): use, study, modify, and share it freely,
including commercially. If you offer dronestrata — modified or not — to users
over a network, the AGPL requires you to offer those users the complete
corresponding source under the same license. For proprietary embedding or
AGPL-free terms, a commercial license is available from the copyright holder:
Aleff Ferreira Francisco, <labioprot.toxin@gmail.com>. See
[COMMERCIAL.md](COMMERCIAL.md).

The dronestrata name and icon identify the official project and may not be used
to brand forks or derivatives (see [NOTICE](NOTICE)).

## Project policy

- [Contributing](CONTRIBUTING.md)
- [Security](SECURITY.md)
- [Citation metadata](CITATION.cff)
- [AGPL-3.0-or-later license](LICENSE) and [commercial licensing](COMMERCIAL.md)

dronestrata orchestrates, but does not bundle, [MicMac](https://github.com/micmacIGN/micmac),
[COLMAP](https://colmap.github.io/), [GDAL](https://gdal.org/),
[PDAL](https://pdal.io/), and optional [OpenDroneMap](https://opendronemap.org/).
