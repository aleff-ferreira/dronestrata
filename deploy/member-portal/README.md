# Amazonia Works member processing

Members open the DroneStrata card on the institutional homepage. Enrollment at `/dronestrata/cadastro/` uses the existing Amazonia Works login, followed by a personal DroneStrata username and password. Returning members can use `/dronestrata/entrar/` directly. The shared institutional login alone grants no access to a member's jobs or results.

The portal accepts original JPEGs. Inspection returns a JSON report. Map jobs use the installed COLMAP GPU engine and the same publication contract as the desktop application. It releases the orthomosaic and DSM only when the engine accepts the pair. Survey accuracy requires independent ground checks. A browser can resume an interrupted upload by selecting the same originals in **Meus voos**. Once queued, the job runs independently of the browser.

## Workstation

The two user units in this directory run from the DroneStrata checkout. The connector opens an authenticated outbound WebSocket on port 443. The job service runs one private subprocess at a time. Its configuration points to the existing DroneStrata Python environment and managed COLMAP tools on this workstation. The connector needs only the Python package pinned in `requirements.txt`.

The service account owns `~/.local/share/amazoniaworks-dronestrata/data`. It contains SQLite member records, scrypt password verifiers, hashed session tokens and per-job directories. File names, upload offsets, byte counts and SHA-256 fingerprints bind each job to its manifest. Every file download checks the owning session, including range requests. The edge forwards a product session token and a keyed digest for login throttling. All photo and result storage is on the workstation.

A job accepts up to 256 JPEGs, 32 MiB and 60 megapixels per image, and 4 GiB total. Each member can have one active job, with eight active reservations across the station. Before admission it checks available disk space. An unfinished upload expires after 24 hours of inactivity. Finished results expire after seven days. Raw photos and intermediate reconstructions are removed at completion. An accepted map or a finished space is kept as soon as it is ready. If the job is then stopped while it still prepares views or a further space, by a restart, the eight-hour limit, a full disk or a fault, it ends as done with what was kept. Any other interrupted job is marked as failed. Queued jobs and uploaded chunks survive a service restart.

Install the connector environment and the supplied systemd units using the service account. The units assume the paths shown below.

```sh
uv venv --python /usr/bin/python3 ~/.local/share/amazoniaworks-dronestrata/connector
uv pip install --python ~/.local/share/amazoniaworks-dronestrata/connector/bin/python -r deploy/member-portal/requirements.txt
install -m 644 deploy/member-portal/*.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now amazoniaworks-dronestrata-connect amazoniaworks-dronestrata-jobs
systemctl --user is-active amazoniaworks-dronestrata-connect amazoniaworks-dronestrata-jobs
```

Before starting the connector, set `DRONESTRATA_BRIDGE_URL=wss://amazoniaworks.com/dronestrata/_connect` and `DRONESTRATA_BRIDGE_KEY` in `~/.config/amazoniaworks-dronestrata/connector.env` with mode 0600. The key must match the relay Worker's `STATION_KEY`. The job service has its own environment. The units use the account's systemd manager with lingering enabled for this workstation.

## Website

The deployment project is `universal_cnpq/site_amazoniaworks` in the Amazonia Works workspace. Its `static/dronestrata` directory contains the member interface, and `src/dronestrata.js` validates and forwards the product requests. Both the institutional build and the independent product gateway use these sources.

The `dronestrata-relay` Worker accepts the machine connection. A named service entrypoint serves member requests. Its Durable Object holds the live socket and a bounded number of in-flight messages in memory. Uploads and downloads pass through the relay in chunks of at most 2 MiB. A disconnected workstation returns a retryable 503. Its public connector route accepts only the machine credential.

The `dronestrata-gateway` Worker mounts the product under `/dronestrata/`. It checks institutional enrollment through a private binding to the existing site. Its exact homepage route relays the original site's access checks and inserts the canonical product card when serving an older catalog. It leaves a catalog already containing that card intact. The dedicated routes allow product releases without republishing another group's in-progress assets.

Publish the relay first, then the gateway, running Wrangler from each Worker's directory. The gateway uses its own `PEER_KEY` secret for login throttling. Keep any Wrangler secrets files outside the source and assets directories. Normal institutional releases use `node build.mjs` from the site project. The source for the homepage card remains `wsl_home_aleff/amazonia_WORKS/index.html`.

## What a member sees while a job runs

A job publishes small private views as it works: the member's photos as a wall, the photo positions, the matched points, the depth of each photo as it is measured, then the map with what supports each place. Each view is one fixed file name under the job's `views` folder, numbered by generation, and is served only to the owning session, including range requests. A view that cannot be made is skipped and logged. It never changes a job's outcome. A map that needs review shows where a surface was measured, where it was filled, where there is none and why, and which photos had each place in frame. These are places to look at. They are never flight instructions.

An accepted map also publishes two views made from its two delivered files, and nothing else. `detail` is the mosaic at its own resolution, cut into small JPEG tiles in one file: the page fetches only the tiles someone is looking at, by byte range. `relief` is the DSM on the mosaic's frame, averaged to at most 1,024 cells on its longer side. The page uses it to show the land in relief, to read heights and slopes, and to measure distances, areas and profiles. Heights are counted from the lowest place on the map, are never exaggerated, and places without a height stay empty. Neither view changes the GeoTIFFs. On a mosaic of 9,320 x 8,296 pixels they take 28 MB and 1 MB.

Every project gets a card cover: one of the member's own photos, the middle of the set, reduced to 640x360 pixels with no metadata. Like the 320-pixel photo wall, it stays with the project's private views for the seven days. Raw photos are still removed at completion. The page's privacy sentence says so.

A member can stop and delete their own running project. The worker ends the job's process group and removes its files.

## Explore a space

Photos without position can become a 3D space. It is off until the operator sets `DRONESTRATA_SCENE=1` on both units. Fitting needs a separate Python environment with PyTorch and gsplat and `DRONESTRATA_SCENE_TRAIN=1` on the job service. [Explore a space](../../docs/explore-a-space.md) lists every switch and explains the camera solve.

A member may choose a film, or make one with the phone's camera on the page. The page reads it on their device and uploads only the photos it keeps, at most 240. The film and its sound never reach the workstation.

One set of photos can end as up to four separate spaces of at least 40 photos each, where nothing certain joins its parts. They are fitted one after another, so such a job takes longer, and each adds its own files and views (`scene-2.ply`, `tour-2.mp4`, view kinds that begin with `p2`).

The connector reads the list of view kinds when it starts. Restart it after an update that adds one.

Run the private-job regression checks from the DroneStrata checkout with `.venv/bin/python -m pytest tests/test_member_portal.py tests/test_member_map_views.py tests/test_member_scene.py tests/test_scene_*.py`.
