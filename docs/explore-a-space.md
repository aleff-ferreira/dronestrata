# Explore a space

A member can send photos that carry no position (a phone or a small drone walked through a room) and get a 3D space to move through in the browser. It is private to the member like a map. It is switched off until the workstation operator turns it on.

## What the member gets

- The photo positions, as soon as they are worked out, and a plain verdict: one connected space, a space with photos left outside, or separate groups that need more photos. Groups that did not connect are never joined by guesswork. Where a connection was lost, the two photos on either side are shown.
- When fitting is on: a Gaussian-splat space with a guided tour along the path of the photos, a tour video for browsers without WebGL, and two checks that the fitting never saw. One photo in eight is kept out of the fitting and compared with the space seen from the same position. One measured point in ten is kept out and compared with where the space puts its surface.
- Downloads: the report, the tour video and `scene.ply`. The PLY follows the convention of 3D Gaussian splat readers: sizes are stored as logarithms and opacity before the sigmoid.

A space is local and unscaled. It is not a survey and the page says so.

## Operator switches

The services read these from their environment. With none set, the page offers maps and inspections only.

| Variable | Read by | Meaning |
| --- | --- | --- |
| `DRONESTRATA_SCENE=1` | connector and job service | Offer "Explore a space" and accept such jobs. Set it on both units. |
| `DRONESTRATA_SCENE_TRAIN=1` | job service | Fit the space. Without it a job ends with the photo positions. |
| `DRONESTRATA_SCENE_QUALITY` | job service | `draft`, `standard` (default) or `fine`. |
| `DRONESTRATA_SCENE_SOLVE=cpu` | job service | Keep photo matching off the graphics card. |
| `DRONESTRATA_SCENE_PYTHON` | job service | The interpreter of a separate environment that holds PyTorch and gsplat. Fitting needs it. |
| `DRONESTRATA_SCENE_CUDA_HOME`, `DRONESTRATA_SCENE_EXTENSIONS`, `DRONESTRATA_SCENE_CUDA_ARCH` | job service | The CUDA kit, the folder for the built extension, and the card architecture for that environment. |
| `DRONESTRATA_COLMAP` | job service | A COLMAP binary to use in place of the managed one. |

The job service still runs one job at a time. The fitting library is gsplat (Apache-2.0).

## The camera solve

The first step works out where each photo was taken. Three solver settings make that step repeatable. They were chosen from 252 runs of the mapping step alone, on nine sets of features from six real captures (640x480 photos without lens data), so that nothing but the named setting differed between runs. The solver is not repeatable from run to run even with a fixed seed, so every run is a draw.

A run counts as good when it joined at least 95% of the most photos any run joined on that set, and its focal length is within 5% of that camera's consensus.

| Settings | Good runs |
| --- | --- |
| Eight-parameter camera model, start at 1.2 x the long edge, overlap limit of 20 photos | 15 of 27 |
| One-focal camera model only | 11 of 18 |
| No overlap limit only | 22 of 30 |
| Both | 28 of 30 |
| Both, and a start from a 26 mm equivalent lens (in use) | 30 of 30 |

Two causes were found.

1. The solver stops a model once it shares 20 photos with models found earlier (`Mapper.max_model_overlap`). The product keeps models from three photos on, so a few small false starts were enough to stop the model that would have joined the space.
2. Without lens data the solver started from a focal length half as long again as these cameras have, with a camera model free enough to settle on calibrations no lens has.

What `dronestrata/scene/posegraph.py` now asks for:

- camera model `RADIAL` (one focal length, two radial terms) from twenty photos on, `SIMPLE_RADIAL` below;
- for photos without lens data, a start from a 26 mm equivalent lens through the solver's default-focal option, so the value is refined like any other and never marked as known. Photos with lens data start from their own;
- `Mapper.max_model_overlap` set to the number of photos.

On one capture where the earlier settings had calibrated wrongly, the same photos, features, matches and fitting gave 24.8 and 25.1 dB on the photos kept aside before, and 32.2 dB after (SSIM 0.864 and 0.866 before, 0.945 after).

Limits. Six of the nine sets of features come from one recording, and none of the captures carried lens data. The branch for photos with lens data runs, but no capture was available that shows a gain or a loss for it. The check against points kept aside compares a fit with points of its own solve, so it cannot detect an error the solve and the fit share, and it is a description of a space, not a grade.

`tests/test_scene_solve_settings.py` reads the commands the solver is given.
