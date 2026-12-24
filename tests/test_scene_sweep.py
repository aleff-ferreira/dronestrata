# SPDX-License-Identifier: AGPL-3.0-or-later
"""Depth measured among the photos, on a made-up room whose true depth is known.

Runs in the fitting interpreter, on the processor: skipped where that environment is not installed.
"""
import json
import subprocess

import pytest

from dronestrata.scene import pipeline

SCRIPT = r'''
import json, math, sys
sys.path.insert(0, sys.argv[1])
import torch
import torch.nn.functional as F
import sweep
torch.manual_seed(4); torch.set_num_threads(6)
W, H, f = 160, 120, 130.0
K = torch.tensor([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
def picture(n, scale):
    noise = torch.rand(1, 1, n, n); return F.interpolate(noise, size=(scale, scale), mode="bicubic", align_corners=False)[0, 0].clamp(0, 1)
textures = {"wall": picture(90, 900), "floor": picture(110, 900)}
textures["wall"][:, 640:] = 0.5                              # a stretch of wall with nothing on it
# A back wall at z = 4 and a floor at y = 1 (y down), seen from a path that moves sideways and a little forward.
def look(cx, cz):
    ys, xs = torch.meshgrid(torch.arange(H) + 0.5, torch.arange(W) + 0.5, indexing="ij")
    ray = torch.stack(((xs - W / 2) / f, (ys - H / 2) / f, torch.ones_like(xs)))
    wall = torch.full((H, W), 4.0 - cz); floor = torch.where(ray[1] > 1e-6, 1.0 / ray[1].clamp_min(1e-6), torch.full((H, W), 1e9))
    depth = torch.minimum(wall, floor); on_floor = floor < wall
    X, Y, Z = cx + ray[0] * depth, ray[1] * depth, cz + depth
    def sample(t, u, v):
        g = torch.stack((u / 4.0, v / 4.0), -1); return F.grid_sample(t[None, None], g[None], align_corners=False, padding_mode="reflection")[0, 0]
    return torch.where(on_floor, sample(textures["floor"], X, Z - 2), sample(textures["wall"], X, Y)), depth, X
paths = [(-1.2 + 0.2 * i, 0.04 * i) for i in range(13)]
images, truths, plain, views = [], [], [], []
for cx, cz in paths:
    image, depth, X = look(cx, cz); images.append(image); truths.append(depth); plain.append((X / 4.0 * 450 + 450 > 640 + 22) & (depth > 3.0))      # farther into the bare stretch than a patch reaches
    v = torch.eye(4); v[0, 3], v[2, 3] = -cx, -cz; views.append(v)
n = len(images)
engine = sweep.Sweep(images, views, [K] * n, [(W, H)] * n, [(1.0, 8.0)] * n, torch.full((n, n), 50.0), "cpu", {"edge": 160, "neighbours": 6, "planes": 96, "radius": 3, "votes": 2, "agree": 0.03})
agreed = engine.run()
seen = right = asked = invented = bare = 0
for d, t, p in zip(agreed, truths, plain):
    got = d > 0; seen += int(got.sum()); right += int(((d / t - 1).abs() < 0.05)[got].sum()); asked += int((~p).sum()); invented += int((got & p).sum()); bare += int(p.sum())
xyz, rgb = engine.points(agreed, [(i[..., None].expand(-1, -1, 3) * 255).to(torch.uint8) for i in images], 3000, torch.Generator().manual_seed(0))
off = torch.minimum((xyz[:, 2] - 4.0).abs(), (xyz[:, 1] - 1.0).abs())
nothing = engine.points([torch.zeros_like(d) for d in agreed], [(i[..., None].expand(-1, -1, 3) * 255).to(torch.uint8) for i in images], 3000, torch.Generator().manual_seed(0))
print(json.dumps({"nothing": nothing is None, "measured": seen / asked, "right": right / max(1, seen), "invented": invented / max(1, bare), "points": len(xyz), "on_a_surface": float((off < 0.12).float().mean()), "colours": list(rgb.shape)}))
'''


@pytest.fixture(scope="module")
def outcome():
    launch = pipeline.trainer_command()
    if launch is None:
        pytest.skip("the fitting interpreter is not installed here")
    command, env = launch
    env = {**env, "CUDA_VISIBLE_DEVICES": ""}
    folder = str(pipeline.Path(pipeline.__file__).parent)
    done = subprocess.run([command[0], "-I", "-B", "-c", SCRIPT, folder], env=env, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-1500:]
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_most_of_a_textured_room_is_measured_and_right(outcome):
    assert outcome["measured"] > 0.5, outcome
    assert outcome["right"] > 0.93, outcome


def test_a_bare_wall_gets_no_depth_made_up_for_it(outcome):
    assert outcome["invented"] < 0.08, outcome


def test_photos_that_agree_on_no_depth_give_no_points_instead_of_an_error(outcome):
    assert outcome["nothing"] is True


def test_surface_points_lie_on_the_surfaces_within_their_budget(outcome):
    assert 500 < outcome["points"] <= 3000 and outcome["colours"] == [outcome["points"], 3]
    assert outcome["on_a_surface"] > 0.95, outcome
