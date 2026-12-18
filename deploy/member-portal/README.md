# Amazonia Works member processing

Members open the DroneStrata card on the institutional homepage. Enrollment at `/dronestrata/cadastro/` uses the existing Amazonia Works login, followed by a personal DroneStrata username and password. Returning members can use `/dronestrata/entrar/` directly. The shared institutional login alone grants no access to a member's jobs or results.

The portal accepts original JPEGs. Inspection returns a JSON report. Map jobs use the installed COLMAP GPU engine and the same publication contract as the desktop application. It releases the orthomosaic and DSM only when the engine accepts the pair. Survey accuracy requires independent ground checks. A browser can resume an interrupted upload by selecting the same originals in **Meus voos**. Once queued, the job runs independently of the browser.

## Workstation

The two user units in this directory run from the DroneStrata checkout. The connector opens an authenticated outbound WebSocket on port 443. The job service runs one private subprocess at a time. Its configuration points to the existing DroneStrata Python environment and managed COLMAP tools on this workstation. The connector needs only the Python package pinned in `requirements.txt`.

The service account owns `~/.local/share/amazoniaworks-dronestrata/data`. It contains SQLite member records, scrypt password verifiers, hashed session tokens and per-job directories. File names, upload offsets, byte counts and SHA-256 fingerprints bind each job to its manifest. Every file download checks the owning session, including range requests. The edge forwards a product session token and a keyed digest for login throttling. All photo and result storage is on the workstation.

A job accepts up to 256 JPEGs, 32 MiB and 60 megapixels per image, and 4 GiB total. Each member can have one active job, with eight active reservations across the station. Before admission it checks available disk space. An unfinished upload expires after 24 hours of inactivity. Finished results expire after seven days. Raw photos and intermediate reconstructions are removed at completion. The worker marks interrupted running jobs as failed on restart. Queued jobs and uploaded chunks survive a service restart.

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

Run the private-job regression checks from the DroneStrata checkout with `.venv/bin/python -m pytest tests/test_member_portal.py`.
