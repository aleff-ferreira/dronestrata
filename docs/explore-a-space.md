# Explore a space

A member can film a room with a phone, or send a drone's video or photos that carry no position, and get a 3D space to move through in the browser. It is private to the member like a map. It is switched off until the workstation operator turns it on.

## Filming

The page takes an MP4 or MOV video, JPEG photos, or, on a phone, films with the camera itself. A video never leaves the device: the page reads it there, keeps the sharpest picture at even intervals (up to 240, about four per second for a minute of walking) and sends only those, as ordinary photos. Its sound is never read. While filming, the viewfinder says one thing at a time: go slower, go back a little, turn on more light.

A walk of about one minute through one space works best. Go all the way around, pass slowly through doorways, and end where you began. A line under the photos shows the pace of the walk and marks the moments that went by too fast, which is where photos stop connecting.

Even spacing is a measured choice. Spreading the photos by movement, with more in turns and fewer in calm stretches, sounds better, and on most of the stretches tested it joined fewer photos.

More photos do not mend a break either. On four stretches, twice as many photos of the same minute came apart at the same places. What is missing there is something to recognise: a blank wall filled the view, or the turn was too quick.

## What the member gets

- While the positions are being worked out: lines between photos with matching details, as the workstation found them. Pointing at a photo keeps its lines in view.
- The photo positions, as soon as they are worked out, and a plain verdict: one connected space, a space with photos left outside, or separate groups that need more photos. Groups that did not connect are never joined by guesswork. Where a connection was lost, the two photos on either side are shown.
- One space for every group of at least 40 photos, up to four. The largest comes first and can be opened while the others are still being built. Each has its own position and its own size, and the page says that how they lie against each other is not known. If one of the others fails or falls below the quality floor, the finished ones stand; the report names it. A finished space also stands when the job is stopped later on, by a restart, a full disk or the time limit.
- When fitting is on: a Gaussian-splat space with a guided tour along the path of the photos, a tour video for browsers without WebGL, and two checks that the fitting never saw. One photo in eight is kept out of the fitting and compared with the space seen from the same position. One measured point in ten is kept out and compared with where the space puts its surface. The tour opens and closes on sharp photos: a walk is lost where the camera moved too fast, so a space often begins or ends on a few blurred ones.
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

Someone who never signed in cannot be asked what the workstation offers. The member page therefore states it: `data-offer="scene"` in its
`index.html` while spaces are switched on, `data-offer="map"` while they are not. It only chooses the words of the introduction. After a sign-in
the workstation's own answer counts.

The job service still runs one job at a time. The fitting library is gsplat (Apache-2.0).

## Look-alike places

Photos of the two ends of a corridor match each other. So do two floors of a stair, and one door and the next. A solver that is shown every match joins those places, and the space comes out folded: most photos placed, a small error reported, and a shape that is metres wrong.

Two kinds of evidence tell such places apart, and the solve in `dronestrata/scene/walk.py` uses both.

**The photos.** Two photos of one place share most of the details they both show. Two photos of places that only look alike match all the same, but share hardly any. So for photos that a solve puts side by side, `alike.py` asks which part of the surface points that both should see they really both see. In stretches of the recordings below, that was 0.42 to 0.72 for one place (nine in ten; half of them more than 0.57) and 0.00 to 0.11 for places that look alike (half of them less than 0.02). Below a quarter, two photos only look alike.

**The walk.** Someone who films a place walks through it without leaps, and photos taken one after the other are neighbours.

The solve goes like this:

1. The space is first solved with every match. If at most 3% of the photos it puts side by side only look alike, and nine photos in ten hold together, that is the answer. A desk filmed from all around ends here, and so do a few photos from each corner of a room, in whatever order they were taken.
2. Otherwise the walk decides. The space is solved from photos taken shortly after one another only (five before and after). A match between distant moments is then believed only where that solve already puts the two matched surfaces about where each other are: within 12% of the way walked between them plus half the viewing distance. With those matches the space is solved again, and judged again on the better solve, up to three times.
3. Where the walk leaves more in pieces than the photos do, the look-alikes found in the solve with every match are taken out and the rest is solved again, until none is left. The more whole of the two answers is kept.

**What of a solve stands.** A solver places everything it can, also where it only guesses. Each solve is therefore taken apart wherever the photos do not prove that it holds together:

- at a leap (a step three times the usual pace on both sides of it) that the pictures themselves do not show;
- where fewer than ten surface points, each seen twice from either side, tie the two sides of a step together. Without them the solver still places both sides, at a pace that looks natural, and guesses how they lie;
- where hardly any point hands the *size* of one side over to the other. From photos alone a solver knows the shape of things and never their size. The size is handed on by points whose distance both sides can tell by themselves (`sizes.py`). Where someone turns on the spot, a hundred points can be seen from both sides of the turn and hardly one of them that way;
- and where that is so for a stretch in the middle of the walk. If a walk passes a place twice, the two passes hold each other, and every step looks well tied although what lies between them hangs loose. On a drone flight in parallel lines, six photos of one line lay up to 67 m off while every step passed.

Single photos are held to the same measure: each must see at least ten points whose distance the others know. One that shows only the far end of a corridor, as a long lens does, matches well and still fits any place along the way. Beside photos within 6 cm of where they were taken, such photos stood 1 to 15 m off. They are left out.

Pieces come together again only through photos that show one place, if their sizes agree and nothing across them only looks alike. A photo that shares little with most of those beside it is left out.

**Several lenses or sizes in one set.** Each photo is read and judged through its own lens and at its own size, so a few reduced copies among full-size photos do no harm. In eight stretches of the recordings below every third photo was reduced to 200 pixels, and in eight every third was taken through a lens twice as long: of the 42 stretches of 24 photos or more that came out, one was 0.16 m off and the others at most 0.12 m. With two lenses used in turn, fewer photos find a place (147 of 240 instead of 232 in one corridor). One lens for the whole walk is still the better way, and the page says so.

**Photos in another order.** Pictures that went through a messaging app, or were picked one by one, may arrive shuffled, and then every rule about the walk is blind. `sequence.py` notices when many photos lack a neighbour that fits from elsewhere, and strings them together by what they match best. The tour and the strip of photos follow that order too. It is close to the order of the walk and not always the same: in the shuffled recordings, nine in ten photos that end up side by side were at most two places apart in the film, and six in ten on a landing where the person stood and looked around.

Parts that nothing trustworthy joins stay apart: each that is large enough becomes a space of its own, and the page shows the last photo that joined and the next one that did not. Fewer than 24 photos, and solves no real lens could have made, go to the solver as described below.

Two hand-held recordings, a corridor and a stairwell, come with a path that another tracker measured. Each row below is one stretch of them. The error is the distance between the photo positions and that path (root mean square) after the best common scale and turn. On the left is the solver shown every match, its largest space only, in two to four runs. On the right is the solve described here, in two runs (six for two of the rows), for every space of 40 photos or more.

| Stretch (photos) | Every match shown to the solver | | Today's solve | | | |
| --- | --- | --- | --- | --- | --- | --- |
| | joined | error, over the way walked | largest space | error, over the way walked | worst error of any space | photos in spaces |
| Corridor, 0 s (240) | 220 to 221 | 4.94 to 5.02 m, 33 m | 162 | 0.09 m, 20 m | 0.09 m | 232 in 2 |
| Corridor, 60 s (240) | 195 to 197 | 6.51 to 7.08 m, 34 m | 146 | 0.06 to 0.08 m, 25 m | 0.06 to 0.09 m | 146 to 200 in 1 to 2 |
| Corridor, 120 s (240) | 101 | 0.06 to 2.13 m, 21 m | 102 to 103 | 0.04 m, 17 m | 0.05 to 0.07 m | 147 to 154 in 2 |
| Corridor, 160 s (240) | 74 | 0.07 to 0.09 m, 14 m | 85 to 90 | 0.07 m, 15 to 16 m | 0.07 m | 144 to 149 in 2 |
| Stairs, 0 s (240) | 225 | 3.30 to 5.50 m, 31 m | 114 | 0.07 to 0.08 m, 21 m | 0.10 m | 225 in 2 |
| Stairs, 60 s (240) | 101 | 1.94 to 1.95 m, 13 m | 53 | 0.07 m, 7 m | 0.08 m | 101 in 2 |
| Stairs, 150 s (240) | 87 | 1.97 m, 13 m | 61 | 0.04 m, 14 m | 0.12 to 0.21 m | 145 to 150 in 3 |
| Stairs, 240 s (240) | 99 | 1.65 m, 18 m | 43 to 44 | 0.06 m, 6 m | 0.06 m | 84 in 2 |
| Stairs, 330 s (240) | 108 to 109 | 1.63 to 1.76 m, 16 m | 66 to 67 | 0.04 to 0.10 m, 9 to 14 m | 0.10 m | 132 to 133 in 2 |
| Two rooms (160) | 137 to 138 | 9.84 to 9.87 m, 37 m | 80 | 0.09 m, 5 m | 0.09 m | 151 to 152 in 2 |
| Long corridor walk (257) | 226 | 8.00 to 11.05 m, 65 m | 83 to 126 | 0.09 to 0.10 m, 19 to 39 m | 0.09 to 0.10 m | 209 in 2 to 3 |
| One calm corridor (100) | 100 | 0.10 m, 8 m | 100 | 0.10 m, 8 m | 0.10 m | 100 in 1 |
| One calm stair (100) | 99 | 0.10 m, 8 m | 98 to 99 | 0.10 to 0.11 m, 8 m | 0.10 to 0.11 m | 98 to 99 in 1 |

What the solver called one space of 220 photos was five metres wrong. The solve described here gives two spaces that hold more photos between them, each true to within ten centimetres. The price is that they stand apart: a hard walk rarely comes out as one piece.

The same photos were also solved shuffled, and as a few seconds picked here and there: 38 runs, 43 spaces, none farther off than 0.12 m. Over all 72 runs with a measured path, 1 space of 108 was more than 0.15 m off. It is in the row "Stairs, 150 s": 40 of its 47 photos are right to 0.06 m, and the last seven, after a turn, are stretched.

These rules were settled on these same recordings, so the figures describe them and are no promise about others.

## The camera solve

The first step works out where each photo was taken. Three solver settings make that step repeatable for photos in no order, and give the walk solve its lens model and its start. They were chosen from 252 runs of the mapping step alone, on nine sets of features from six real captures (640x480 photos without lens data), so that nothing but the named setting differed between runs. The solver is not repeatable from run to run even with a fixed seed, so every run is a draw.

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
