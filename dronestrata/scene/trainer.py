# SPDX-License-Identifier: AGPL-3.0-or-later
"""Fit a Gaussian-splat scene to a training bundle and measure it on withheld photos.

Runs as its own process under the splat interpreter (Python 3.10, PyTorch,
gsplat), started by :mod:`dronestrata.scene.pipeline`::

    python -I -B trainer.py WORK_DIR OUT_DIR CONFIG.json

It reads ``WORK_DIR/bundle`` and the undistorted photos, writes results under
``OUT_DIR`` and reports on standard output, one JSON object per line. It never
reads a pickle and never touches the network.

What is measured and how it is labelled:

* Photos with role ``held`` never contribute a gradient before the comparison.
  Their poses come from the joint solve, the usual protocol for view synthesis.
* ``psnr`` and ``ssim`` compare the 8-bit render with the 8-bit photo over the
  whole frame. ``psnr_matched`` first fits one affine colour transform per
  photo, which removes exposure and white-balance differences between shots.
* After the comparison a short completion pass may also use the withheld
  photos. The record says so, and keeps the earlier numbers.
* ``geometry`` compares rendered depth with solver points the bundle set aside.
  Those points start no Gaussian and anchor no depth, at any stage of the fit.
"""
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pack as scene_pack  # noqa: E402  (sibling file, loaded without the package)

from gsplat import MCMCStrategy, export_splats, rasterization  # noqa: E402

DEFAULTS = {
    "steps": 30000, "cap": 1000000, "sh_degree": 3, "seed": 0,
    "pixels_per_gaussian": 100,   # the photos hold only so much detail: fewer pixels, fewer Gaussians
    "min_cap": 150000,
    "completion_steps": 2000,     # after the comparison, with every photo
    "exposure": True,             # per-photo affine colour during fitting only
    "depth_weight": 0.01,         # pull toward solver points where they exist
    "opacity_reg": 0.01, "scale_reg": 0.01,
    # Depth measured among the fitted photos on the card (sweep.py).
    "dense_start": True,          # start from its surface points as well as the solver's own
    "dense_depth_weight": [0.2, 0.02],   # hold the rendered depth to it: at the first step and at the last
    "sweep": {"radius": 4, "votes": 3, "agree": 0.015, "neighbours": 8},
    "geometry_check": True,       # keep the bundle's withheld solver points out of the fit and compare depth with them
    "state": False,               # also write the Gaussians exactly as compared (fitted.npz), for measurement work
    "random_background": True,
    "preview_every": 200, "preview_edge": 960,
    "live_pack_at": [0.04, 0.1, 0.2, 0.35, 0.55, 0.8], "live_pack_count": 160000,
    "pack_degree": 2,
    "evidence_views": 6,
    "tour": None, "tour_size": None, "tour_width": 1920, "tour_fps": 30, "ffmpeg": None,
    "gpu_image_budget": 6 * 1024 ** 3,
}


def say(event, **fields):
    fields["event"] = event
    sys.stdout.write(json.dumps(fields, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def _window(device):
    coords = torch.arange(11, dtype=torch.float32, device=device) - 5
    g = torch.exp(-(coords ** 2) / (2 * 1.5 ** 2))
    return g / g.sum()


def ssim(a, b, window):
    """Mean structural similarity of two (1, 3, H, W) images in [0, 1], 11-tap Gaussian."""
    kernel_x = window.view(1, 1, 1, 11).repeat(3, 1, 1, 1)
    kernel_y = window.view(1, 1, 11, 1).repeat(3, 1, 1, 1)

    def blur(x):
        return F.conv2d(F.conv2d(x, kernel_x, padding=(0, 5), groups=3), kernel_y, padding=(5, 0), groups=3)

    mu_a, mu_b = blur(a), blur(b)
    var_a = blur(a * a) - mu_a * mu_a
    var_b = blur(b * b) - mu_b * mu_b
    cov = blur(a * b) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    value = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a * mu_a + mu_b * mu_b + c1) * (var_a + var_b + c2))
    return value.mean()


def psnr8(render, truth):
    """PSNR between two float images after rounding the render to 8 bits. ``truth`` is uint8."""
    a = torch.clamp(render, 0, 1).mul(255).round()
    mse = torch.mean((a - truth.float()) ** 2).item()
    return 99.0 if mse <= 0 else 10 * math.log10(255.0 ** 2 / mse)


def colour_match(render, truth):
    """Least-squares affine colour transform taking ``render`` to ``truth`` (both float, HxWx3)."""
    x = torch.cat((render.reshape(-1, 3), torch.ones_like(render.reshape(-1, 3)[:, :1])), dim=1)
    y = truth.reshape(-1, 3)
    gram = (x.T @ x).double() + 1e-6 * torch.eye(4, dtype=torch.float64, device=x.device)
    solution = torch.linalg.solve(gram, (x.T @ y).double()).float()
    return (x @ solution).reshape(render.shape)


DEPTH_TOLERANCE = 0.05   # rendered depth within this share of the measured depth agrees with it
DEPTH_CLEARLY = 0.10     # beyond this share the render is clearly nearer, or clearly farther
GEOMETRY_PROTOCOL = (
    "Solver points set aside at random (whole tracks, fixed seed) start no Gaussian and anchor no depth. "
    "At the pixel where a photo observed such a point, the rendered depth (opacity-weighted mean along the "
    "ray) is compared with the solver's depth: error = rendered / measured - 1, negative when the scene shows "
    "something nearer than the measured surface. held = withheld photos and train = fitted photos, both "
    "before the completion pass; delivered = the packaged scene in every photo. Shares are of all "
    "observations; a pixel the scene leaves mostly empty is not covered and never within tolerance. "
    "The points come from the same camera solve as the poses: this checks the fit against the solver, "
    "in the scene's own units, not against a measured length. Where the photos saw a point from nearly "
    "one direction the solver's own depth is uncertain, and agreement is lower for that reason too.")


def depth_agreement(rendered, alpha, measured, points=None):
    """How rendered depth agrees with measured depth at the same pixels. NumPy only, no device.

    ``error`` is ``rendered / measured - 1``: negative where the scene shows something nearer than
    the measured surface. ``median_error`` is over covered observations, the shares are of all.
    """
    rendered = np.asarray(rendered, np.float64).reshape(-1)
    alpha = np.asarray(alpha, np.float64).reshape(-1)
    measured = np.asarray(measured, np.float64).reshape(-1)
    total = len(measured)
    if total == 0:
        return None
    covered = (alpha >= 0.5) & np.isfinite(rendered) & (rendered > 0) & (measured > 0)
    error = rendered[covered] / measured[covered] - 1.0
    out = {"observations": int(total), "covered": round(float(covered.sum() / total), 4),
           "median_error": round(float(np.median(np.abs(error))), 4) if len(error) else None,
           "within_5pct": round(float((np.abs(error) <= DEPTH_TOLERANCE).sum() / total), 4),
           "nearer_10pct": round(float((error < -DEPTH_CLEARLY).sum() / total), 4),
           "farther_10pct": round(float((error > DEPTH_CLEARLY).sum() / total), 4)}
    if points is not None:
        out["points"] = int(len(np.unique(np.asarray(points))))
    return out


class Scene:
    """Bundle frames on the device plus the Gaussians and their optimizers."""

    def __init__(self, work, config, device):
        self.work, self.config, self.device = Path(work), config, device
        manifest = json.loads((self.work / "bundle" / "frames.json").read_text())
        arrays = np.load(self.work / "bundle" / "points.npz")
        self.frames = manifest["frames"]
        self.radius = max(float(manifest["camera_radius"]), 1e-3)
        self.scale = self.radius * 1.1
        total = sum(f["width"] * f["height"] * 3 for f in self.frames)
        self.image_device = device if total <= config["gpu_image_budget"] else torch.device("cpu")
        self.images, self.viewmats, self.intrinsics, self.anchors = [], [], [], []
        offsets, anchors = arrays["anchor_offsets"], arrays["anchors"]
        # Solver points the bundle set aside. Their observations are measured against, never fitted.
        self.check = None
        if config["geometry_check"] and "check" in arrays.files and arrays["check"].any():
            self.check = arrays["check"].astype(bool)
        anchor_point = arrays["anchor_point"].astype(np.int64) if self.check is not None else None
        self.checks, self.check_points = [], []
        for index, frame in enumerate(self.frames):
            with Image.open(self.work / frame["file"]) as image:
                pixels = np.asarray(image.convert("RGB"))
            if pixels.shape[:2] != (frame["height"], frame["width"]):
                raise SystemExit("photo %s does not match its camera" % frame["file"])
            self.images.append(torch.from_numpy(pixels.copy()).to(self.image_device))
            c2w = np.eye(4)
            c2w[:3] = np.asarray(frame["c2w"], float).reshape(3, 4)
            self.viewmats.append(torch.tensor(np.linalg.inv(c2w), dtype=torch.float32, device=device))
            self.intrinsics.append(torch.tensor([[frame["fx"], 0, frame["cx"]], [0, frame["fy"], frame["cy"]],
                                                 [0, 0, 1]], dtype=torch.float32, device=device))
            block = anchors[offsets[index]:offsets[index + 1]]
            if self.check is not None:
                rows = anchor_point[offsets[index]:offsets[index + 1]]
                aside = self.check[rows]
                self.checks.append(torch.from_numpy(block[aside].copy()).to(device))
                self.check_points.append(rows[aside])
                block = block[~aside]
            self.anchors.append(torch.from_numpy(block.copy()).to(device))
            if (index + 1) % 16 == 0 or index + 1 == len(self.frames):
                say("loading", done=index + 1, total=len(self.frames))
        self.train = [i for i, f in enumerate(self.frames) if f["role"] == "train"]
        self.held = [i for i, f in enumerate(self.frames) if f["role"] == "held"]
        pixels = sum(self.frames[i]["width"] * self.frames[i]["height"] for i in self.train)
        self.cap = int(min(config["cap"], max(config["min_cap"], pixels // config["pixels_per_gaussian"])))
        self.long_edge = float(np.median([max(f["width"], f["height"]) for f in self.frames]))
        self.window = _window(device)
        self.dense, self.surface, self.measured = [None] * len(self.frames), None, None
        try:
            self._measure_depth(arrays)
        except RuntimeError as error:             # above all, no room left on the card
            # An addition: without it the space is fitted as it always was, and the record says so.
            self.dense, self.surface, self.measured = [None] * len(self.frames), None, {"failed": type(error).__name__}
            torch.cuda.empty_cache()
            say("measured", **self.measured)
        self._initialize(arrays)

    def _measure_depth(self, arrays):
        """Depth the fitted photos show among themselves (see sweep.py), and surface points from it.

        Only fitted photos are read, and solver points kept aside for the check take no part."""
        config = self.config
        if not (config["dense_start"] or config["dense_depth_weight"]) or len(self.train) < 8:
            return
        import sweep
        started, order = time.time(), self.train
        depths = [self.anchors[i][:, 2].cpu().numpy() for i in order]
        known = np.concatenate(depths)
        if len(known) < 100:
            return
        usual = (float(np.percentile(known, 2)) * 0.6, float(np.percentile(known, 98)) * 1.6)
        ranges = [(float(np.percentile(z, 2)) * 0.6, float(np.percentile(z, 98)) * 1.6) if len(z) >= 20 else usual for z in depths]
        rows, offsets = arrays["anchor_point"].astype(np.int64), arrays["anchor_offsets"]
        seen = torch.zeros((len(order), len(arrays["xyz"])))
        for row, i in enumerate(order):
            own = rows[offsets[i]:offsets[i + 1]]
            seen[row, torch.from_numpy(own[~self.check[own]] if self.check is not None else own)] = 1
        weights = torch.tensor([0.299, 0.587, 0.114])
        gray = [(self.images[i].cpu().float() / 255.0) @ weights for i in order]
        engine = sweep.Sweep(gray, [self.viewmats[i] for i in order], [self.intrinsics[i] for i in order],
                             [(self.frames[i]["width"], self.frames[i]["height"]) for i in order], ranges, seen @ seen.T, self.device, config["sweep"])
        agreed = engine.run(lambda done, total: say("measuring", done=done, total=total) if done % 8 == 0 or done == total else None)
        if config["dense_start"]:
            self.surface = engine.points(agreed, [self.images[i] for i in order], 200_000, torch.Generator(self.device).manual_seed(config["seed"]))
        share = [float((d > 0).float().mean()) for d in agreed if d is not None]
        if config["dense_depth_weight"]:
            for i, depth in zip(order, agreed):
                if depth is None or not bool((depth > 0).any()):
                    continue
                frame, (height, width) = self.frames[i], depth.shape
                # Where the centre of each measured pixel falls in the photo as it is fitted.
                at_rows = ((torch.arange(height, device=self.device) + 0.5) * frame["height"] / height).long().clamp(max=frame["height"] - 1)
                at_columns = ((torch.arange(width, device=self.device) + 0.5) * frame["width"] / width).long().clamp(max=frame["width"] - 1)
                self.dense[i] = (at_rows, at_columns, depth.half())
        self.measured = {"seconds": round(time.time() - started, 1), "share": round(float(np.mean(share)), 4) if share else 0.0,
                         "surface_points": 0 if self.surface is None else len(self.surface[0])}
        say("measured", **self.measured)
        del engine, agreed
        torch.cuda.empty_cache()

    def _initialize(self, arrays):
        config, device = self.config, self.device
        xyz = torch.from_numpy(arrays["xyz"]).float()
        rgb = torch.from_numpy(arrays["rgb"]).float() / 255.0
        generator = torch.Generator().manual_seed(config["seed"])
        few = len(xyz) < 2000        # judged on every solver point, so setting some aside changes nothing here
        if self.check is not None:
            fitted = torch.from_numpy(~self.check)
            xyz, rgb = xyz[fitted], rgb[fitted]
        if few:
            # Too few solver points to start from: add random ones around the cameras.
            centres = torch.stack([torch.linalg.inv(v.cpu())[:3, 3] for v in self.viewmats])
            extra = centres.mean(0) + (torch.rand((20000, 3), generator=generator) - 0.5) * 6 * self.radius
            xyz = torch.cat((xyz, extra))
            rgb = torch.cat((rgb, torch.full((len(extra), 3), 0.5)))
        if self.surface is not None:
            # At most half the room goes to the measured surface: the rest is for what the fitting finds out.
            points, colours = self.surface[0].cpu(), self.surface[1].cpu()
            if len(points) > self.cap // 2:
                keep = torch.randperm(len(points), generator=generator)[:self.cap // 2]
                points, colours = points[keep], colours[keep]
            xyz, rgb = torch.cat((xyz, points)), torch.cat((rgb, colours))
        if len(xyz) > self.cap:
            keep = torch.randperm(len(xyz), generator=generator)[:self.cap]
            xyz, rgb = xyz[keep], rgb[keep]
        from scipy.spatial import cKDTree
        distance, _ = cKDTree(xyz.numpy()).query(xyz.numpy(), k=4)
        spacing = torch.from_numpy(np.sqrt((distance[:, 1:] ** 2).mean(axis=1))).float().clamp_min(1e-7)
        count = len(xyz)
        bands = (config["sh_degree"] + 1) ** 2
        quats = torch.rand((count, 4), generator=generator)
        values = {
            "means": xyz,
            "scales": torch.log(spacing * 0.1).unsqueeze(1).repeat(1, 3),
            "quats": quats,
            "opacities": torch.logit(torch.full((count,), 0.5)),
            "sh0": ((rgb - 0.5) / scene_pack.SH_C0).unsqueeze(1),
            "shN": torch.zeros((count, bands - 1, 3)),
        }
        rates = {"means": 1.6e-4 * self.scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2,
                 "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
        self.splats = torch.nn.ParameterDict({k: torch.nn.Parameter(v.to(device)) for k, v in values.items()})
        self.optimizers = {k: torch.optim.Adam([{"params": self.splats[k], "lr": rates[k], "name": k}],
                                               eps=1e-15, betas=(0.9, 0.999)) for k in values}
        self.identity = torch.cat((torch.eye(3), torch.zeros(3, 1)), dim=1).to(device)
        self.exposure = torch.nn.Parameter(self.identity.repeat(len(self.frames), 1, 1))
        self.exposure_optimizer = torch.optim.Adam([self.exposure], lr=1e-3)
        self.active = torch.tensor(self.train, dtype=torch.long, device=device)
        self.strategy = MCMCStrategy(cap_max=self.cap, noise_lr=5e5, refine_start_iter=500,
                                     refine_stop_iter=int(config["steps"] * 0.83), refine_every=100,
                                     min_opacity=0.005)
        self.strategy.check_sanity(self.splats, self.optimizers)
        self.strategy_state = self.strategy.initialize_state()
        self.decay = 0.01 ** (1.0 / max(1, config["steps"]))

    def colour_transform(self, index):
        """The affine colour of one photo relative to the scene.

        Per-photo transforms are only defined up to a shared one, so their mean over the photos
        being fitted is held at identity. The scene itself then carries the average look of the
        photos, and a view from a new position needs no correction at all.
        """
        return self.exposure[index] - self.exposure[self.active].mean(dim=0) + self.identity

    @torch.no_grad()
    def include(self, indices):
        """Fit more photos from now on without changing how any current photo is rendered."""
        self.exposure.data[self.active] -= self.exposure.data[self.active].mean(dim=0) - self.identity
        self.active = torch.tensor(sorted(set(self.active.tolist()) | set(indices)), dtype=torch.long,
                                   device=self.device)

    def render(self, viewmat, intrinsics, width, height, *, degree=None, depth=False, splats=None):
        s = self.splats if splats is None else splats
        colours = torch.cat((s["sh0"], s["shN"]), dim=1)
        degree = self.config["sh_degree"] if degree is None else degree
        degree = min(degree, int(math.isqrt(colours.shape[1])) - 1)
        colours = colours[:, :(degree + 1) ** 2]
        image, alpha, info = rasterization(
            s["means"], s["quats"], torch.exp(s["scales"]), torch.sigmoid(s["opacities"]), colours,
            viewmat[None], intrinsics[None], width, height, sh_degree=degree, packed=False,
            rasterize_mode="antialiased", render_mode="RGB+ED" if depth else "RGB",
            near_plane=0.01, far_plane=1e6)
        return image[0], alpha[0], info

    def step(self, step, index):
        config = self.config
        frame = self.frames[index]
        truth = self.images[index].to(self.device, non_blocking=True).float() / 255.0
        degree = min(step // 1000, config["sh_degree"])
        anchors = self.anchors[index]
        use_depth = config["depth_weight"] > 0 and len(anchors) > 0
        dense = self.dense[index]
        image, alpha, info = self.render(self.viewmats[index], self.intrinsics[index], frame["width"],
                                         frame["height"], degree=degree, depth=use_depth or dense is not None)
        rgb = image[..., :3]
        if config["exposure"]:
            transform = self.colour_transform(index)
            rgb = rgb @ transform[:, :3].T + transform[:, 3]
        if config["random_background"]:
            rgb = rgb + (1.0 - alpha) * torch.rand(3, device=self.device)
        l1 = (rgb - truth).abs().mean()
        similarity = ssim(rgb.permute(2, 0, 1)[None], truth.permute(2, 0, 1)[None], self.window)
        loss = 0.8 * l1 + 0.2 * (1.0 - similarity)
        if use_depth:
            columns = anchors[:, 0].long().clamp(0, frame["width"] - 1)
            rows = anchors[:, 1].long().clamp(0, frame["height"] - 1)
            rendered = image[rows, columns, 3]
            valid = rendered > 1e-6
            if valid.any():
                loss = loss + config["depth_weight"] * (1.0 / rendered[valid] - 1.0 / anchors[valid, 2]).abs().mean()
        if dense is not None:
            at_rows, at_columns, measured = dense
            shown = image[..., 3][at_rows][:, at_columns]
            valid = (measured > 0) & (shown > 1e-6)
            first, last = config["dense_depth_weight"]
            weight = first * (last / first) ** min(1.0, step / max(1, config["steps"]))
            # Relative error, limited so that a wrong match cannot pull hard. Averaged over the whole photo:
            # one with little measured depth has little say.
            error = (torch.log(shown.clamp_min(1e-6)) - torch.log(measured.float().clamp_min(1e-6))).abs().clamp_max(0.5)
            loss = loss + weight * (error * valid).sum() / valid.numel()
        loss = loss + config["opacity_reg"] * torch.sigmoid(self.splats["opacities"]).mean()
        loss = loss + config["scale_reg"] * torch.exp(self.splats["scales"]).mean()
        if config["exposure"]:
            # Large colour changes between photos are unusual: prefer explaining a difference in the scene.
            loss = loss + 1e-3 * ((transform - self.identity) ** 2).mean()
        loss.backward()
        for optimizer in self.optimizers.values():
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        self.exposure_optimizer.step()
        self.exposure_optimizer.zero_grad(set_to_none=True)
        group = self.optimizers["means"].param_groups[0]
        group["lr"] *= self.decay
        self.strategy.step_post_backward(self.splats, self.optimizers, self.strategy_state, step, info,
                                         lr=group["lr"])
        return float(l1.detach()), float(similarity.detach())

    @torch.no_grad()
    def compare(self, indices, folder=None, limit=0, splats=None):
        """Render the given frames and compare with their photos. Optionally save side-by-side evidence."""
        rows = []
        saved = 0
        stride = max(1, len(indices) // max(1, limit)) if limit else 0
        for position, index in enumerate(indices):
            frame = self.frames[index]
            truth8 = self.images[index].to(self.device)
            truth = truth8.float() / 255.0
            image, alpha, _ = self.render(self.viewmats[index], self.intrinsics[index], frame["width"], frame["height"],
                                          splats=splats)
            render = torch.clamp(image[..., :3], 0, 1)
            matched = torch.clamp(colour_match(render, truth), 0, 1)
            rows.append({"slot": frame["slot"], "psnr": round(psnr8(render, truth8), 3),
                         "psnr_matched": round(psnr8(matched, truth8), 3),
                         "ssim": round(float(ssim(render.permute(2, 0, 1)[None], truth.permute(2, 0, 1)[None], self.window)), 4),
                         "ssim_matched": round(float(ssim(matched.permute(2, 0, 1)[None], truth.permute(2, 0, 1)[None], self.window)), 4),
                         "coverage": round(float((alpha > 0.5).float().mean()), 4)})
            if folder is not None and stride and position % stride == 0 and saved < limit:
                pair = torch.cat((truth8, render.mul(255).round().to(torch.uint8)), dim=1).cpu().numpy()
                picture = Image.fromarray(pair)
                picture.thumbnail((2400, 1200), Image.LANCZOS)
                name = "held-%04d.jpg" % frame["slot"]
                picture.save(Path(folder) / name, "JPEG", quality=88)
                rows[-1]["evidence"] = name
                saved += 1
        return rows

    @torch.no_grad()
    def depth_check(self, indices, splats=None):
        """Rendered depth, coverage, measured depth and point number at every withheld observation in these photos."""
        rows = []
        for index in indices if self.check is not None else ():
            aside = self.checks[index]
            if not len(aside):
                continue
            frame = self.frames[index]
            image, alpha, _ = self.render(self.viewmats[index], self.intrinsics[index], frame["width"], frame["height"],
                                          degree=0, depth=True, splats=splats)
            columns = aside[:, 0].long().clamp(0, frame["width"] - 1)
            lines = aside[:, 1].long().clamp(0, frame["height"] - 1)
            found = torch.stack((image[lines, columns, 3], alpha[lines, columns, 0], aside[:, 2]), dim=1)
            rows.append(np.column_stack((found.double().cpu().numpy(), self.check_points[index])))
        return np.concatenate(rows) if rows else np.zeros((0, 4))

    def geometry(self, indices, splats=None):
        """Summary of :meth:`depth_check` over the given photos, or None when nothing was set aside."""
        found = self.depth_check(indices, splats)
        return depth_agreement(found[:, 0], found[:, 1], found[:, 2], found[:, 3])

    def contribution(self, indices, splats=None, floor=1.0):
        """Per splat, how much of the given photos it actually paints.

        Returns the blending weight summed over all pixels of all photos, the number of photos in
        which that sum reaches ``floor`` pixels, and the largest single-photo sum. The weight is what
        the picture is made of: opacity at the pixel times the light the splats in front let through.
        It is read as the gradient of the summed picture with respect to a per-splat grey level.
        """
        s = self.splats if splats is None else splats
        count = len(s["means"])
        total = torch.zeros(count, device=self.device)
        views = torch.zeros(count, device=self.device)
        peak = torch.zeros(count, device=self.device)
        means, quats = s["means"].detach(), s["quats"].detach()
        scales, opacities = torch.exp(s["scales"].detach()), torch.sigmoid(s["opacities"].detach())
        for index in indices:
            frame = self.frames[index]
            grey = torch.ones((count, 1), device=self.device, requires_grad=True)
            with torch.enable_grad():
                image, _, _ = rasterization(means, quats, scales, opacities, grey, self.viewmats[index][None],
                                            self.intrinsics[index][None], frame["width"], frame["height"],
                                            packed=False, rasterize_mode="antialiased", near_plane=0.01, far_plane=1e6)
                image.sum().backward()
            painted = grey.grad[:, 0]
            total += painted
            views += painted >= floor
            peak = torch.maximum(peak, painted)
        return total, views, peak

    @torch.no_grad()
    def usefulness(self, splats=None, indices=None):
        """Per-splat screen contribution and the number of training photos that saw each splat."""
        s = self.splats if splats is None else splats
        count = len(s["means"])
        weight = torch.zeros(count, device=self.device)
        seen = torch.zeros(count, device=self.device)
        opacity = torch.sigmoid(s["opacities"])
        for index in range(len(self.frames)) if indices is None else indices:
            frame = self.frames[index]
            _, _, info = self.render(self.viewmats[index], self.intrinsics[index], frame["width"], frame["height"], degree=0,
                                     splats=s)
            radii = info["radii"][0].float()
            visible = (radii > 0).all(dim=-1)
            area = (radii[:, 0] * radii[:, 1]).clamp(max=0.01 * frame["width"] * frame["height"])
            weight += visible * opacity * area / (frame["width"] * frame["height"])
            seen += visible
        return weight, seen

    def detached(self):
        return {k: v.detach() for k, v in self.splats.items()}


def summary(rows):
    if not rows:
        return None
    keys = ("psnr", "psnr_matched", "ssim", "ssim_matched", "coverage")
    out = {k: round(float(np.mean([r[k] for r in rows])), 4) for k in keys}
    out["worst_psnr_matched"] = min(r["psnr_matched"] for r in rows)
    out["photos"] = len(rows)
    return out


def tour_camera(scene, config, pose, size):
    """World-to-camera and intrinsics for one tour pose: ``{"c2w": 12 floats, "fov_y": degrees}``."""
    width, height = size
    c2w = np.eye(4)
    c2w[:3] = np.asarray(pose["c2w"], float).reshape(3, 4)
    focal = 0.5 * height / math.tan(math.radians(pose.get("fov_y", 60.0)) / 2)
    viewmat = torch.tensor(np.linalg.inv(c2w), dtype=torch.float32, device=scene.device)
    intrinsics = torch.tensor([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]],
                              dtype=torch.float32, device=scene.device)
    return viewmat, intrinsics


@torch.no_grad()
def preview(scene, config, out, tour, generation, step):
    """One still for the live view. The camera drifts along the tour as fitting proceeds."""
    edge = min(config["preview_edge"], config["tour_size"][0])
    if tour:
        size = (edge, int(round(edge * 9 / 16 / 2)) * 2)
        pose = tour[int((generation * 7) % len(tour))]
        viewmat, intrinsics = tour_camera(scene, config, pose, size)
    else:
        index = scene.train[len(scene.train) // 2]
        frame = scene.frames[index]
        factor = edge / max(frame["width"], frame["height"])
        size = (max(2, int(frame["width"] * factor)), max(2, int(frame["height"] * factor)))
        viewmat = scene.viewmats[index]
        intrinsics = scene.intrinsics[index].clone()
        intrinsics[:2] *= factor
    degree = min(step // 1000, config["sh_degree"])
    image, _, _ = scene.render(viewmat, intrinsics, size[0], size[1], degree=degree)
    pixels = torch.clamp(image[..., :3], 0, 1).mul(255).round().to(torch.uint8).cpu().numpy()
    target = out / "live" / "frame.jpg"
    temporary = target.with_name("frame.jpg.part")
    Image.fromarray(pixels).save(temporary, "JPEG", quality=84)
    temporary.replace(target)


@torch.no_grad()
def live_pack(scene, config, out):
    s = scene.detached()
    opacity = torch.sigmoid(s["opacities"])
    size = torch.exp(s["scales"]).amax(dim=1)
    score = opacity * size.clamp(max=float(size.median()) * 20)
    keep = torch.argsort(score, descending=True)[:config["live_pack_count"]]
    return scene_pack.write_live(out / "live" / "splats.bin", means=s["means"][keep].cpu().numpy(),
                                 log_scales=s["scales"][keep].cpu().numpy(), quats=s["quats"][keep].cpu().numpy(),
                                 opacities=opacity[keep].cpu().numpy(), sh0=s["sh0"][keep, 0].cpu().numpy())


def write_master(final, target):
    """The member's download, as readers of Gaussian-splat PLY files expect it: sizes as logarithms and
    opacity before the sigmoid, which the reader applies. The library's PLY writer stores what it is given
    (its other two writers apply `exp` and `sigmoid` themselves), so the values go in as they were fitted."""
    part = target.with_name(target.name + ".part")
    export_splats(final["means"], final["scales"], final["quats"], final["opacities"],
                  final["sh0"], final["shN"], format="ply", save_to=str(part))
    part.replace(target)


@torch.no_grad()
def render_tour(scene, config, out, tour, splats):
    """Encode the tour as H.264 by piping frames to ffmpeg. Returns the file record or None."""
    if not tour or not config.get("ffmpeg"):
        return None
    width, height = config["tour_size"]
    target = out / "tour.mp4"
    command = [config["ffmpeg"], "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", "%dx%d" % (width, height), "-r", str(config["tour_fps"]), "-i", "-",
               "-an", "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", "-map_metadata", "-1", str(target) + ".part.mp4"]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        for index, pose in enumerate(tour):
            viewmat, intrinsics = tour_camera(scene, config, pose, (width, height))
            image, _, _ = scene.render(viewmat, intrinsics, width, height, splats=splats)
            process.stdin.write(torch.clamp(image[..., :3], 0, 1).mul(255).round().to(torch.uint8).cpu().numpy().tobytes())
            if index % 30 == 0:
                say("tour", done=index, total=len(tour))
        process.stdin.close()
        if process.wait(timeout=600) != 0:
            return None
    finally:
        if process.poll() is None:
            process.kill()
    Path(str(target) + ".part.mp4").replace(target)
    return {"file": "tour.mp4", "bytes": target.stat().st_size, "frames": len(tour),
            "width": width, "height": height, "fps": config["tour_fps"]}


def main():
    work, out = Path(sys.argv[1]), Path(sys.argv[2])
    config = dict(DEFAULTS)
    config.update(json.loads(Path(sys.argv[3]).read_text()))
    (out / "live").mkdir(parents=True, exist_ok=True)
    (out / "evidence").mkdir(exist_ok=True)
    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])
    device = torch.device("cuda")
    started = time.monotonic()
    scene = Scene(work, config, device)
    tour = json.loads(Path(config["tour"]).read_text())["frames"] if config.get("tour") else None
    if not config.get("tour_size"):
        # A little finer than the photos themselves; a larger frame would only magnify them.
        width = int(min(config["tour_width"], max(854, 1.5 * scene.long_edge))) // 2 * 2
        config["tour_size"] = [width, int(round(width * 9 / 16 / 2)) * 2]
    say("ready", photos=len(scene.frames), training=len(scene.train), held=len(scene.held),
        gaussians=len(scene.splats["means"]), gpu=torch.cuda.get_device_name(0))

    generator = torch.Generator().manual_seed(config["seed"])
    total = config["steps"]
    marks = sorted({max(1, int(total * fraction)) for fraction in config["live_pack_at"]})
    order, generation, recent = [], 0, []
    fit_started = time.monotonic()
    for step in range(total):
        if not order:
            order = [scene.train[i] for i in torch.randperm(len(scene.train), generator=generator).tolist()]
        l1, similarity = scene.step(step, order.pop())
        recent.append(l1)
        if step % config["preview_every"] == 0 or step + 1 == total:
            generation += 1
            preview(scene, config, out, tour, generation, step)
            packed = None
            if marks and step >= marks[0]:
                marks.pop(0)
                packed = live_pack(scene, config, out)
            say("step", step=step + 1, total=total, gaussians=len(scene.splats["means"]),
                visible=int((scene.splats["opacities"].detach() > math.log(0.01 / 0.99)).sum()),
                l1=round(float(np.mean(recent[-200:])), 5), generation=generation,
                live_pack=bool(packed), seconds=round(time.monotonic() - fit_started, 1))
    fit_seconds = time.monotonic() - fit_started

    say("stage", stage="scene_compare")
    held_rows = scene.compare(scene.held, out / "evidence", config["evidence_views"])
    sample = scene.train[::max(1, len(scene.train) // 12)]
    seen_rows = scene.compare(sample)
    quality = {"schema": "dronestrata.scene-quality/v1", "protocol": {
        "held": "photos withheld from fitting, poses from the joint solve" if held_rows else None,
        "metric": "full frame, 8-bit, per-photo mean", "matched": "after one affine colour fit per photo",
        "lpips": None},
        "held": summary(held_rows), "held_photos": held_rows, "fitted_sample": summary(seen_rows),
        "steps": total, "fit_seconds": round(fit_seconds, 1)}
    quality["geometry"] = None
    if scene.check is not None:
        quality["geometry"] = {"protocol": GEOMETRY_PROTOCOL,
                               "points": {"withheld": int(scene.check.sum()), "solver": int(len(scene.check))},
                               "held": scene.geometry(scene.held), "train": scene.geometry(scene.train)}
    if config["state"]:
        np.savez(out / "fitted.npz", **{k: v.cpu().numpy() for k, v in scene.detached().items()})

    if scene.held and config["completion_steps"] > 0:
        say("stage", stage="scene_complete")
        everything = scene.train + scene.held
        scene.include(scene.held)
        scene.strategy.refine_stop_iter = 0
        for extra in range(config["completion_steps"]):
            if not order:
                order = [everything[i] for i in torch.randperm(len(everything), generator=generator).tolist()]
            scene.step(total + extra, order.pop())
            if extra % config["preview_every"] == 0:
                generation += 1
                preview(scene, config, out, tour, generation, total + extra)
                say("step", step=extra + 1, total=config["completion_steps"], phase="complete",
                    gaussians=len(scene.splats["means"]), generation=generation)
        quality["completion"] = {"steps": config["completion_steps"],
                                 "note": "the final scene also used the withheld photos after the comparison",
                                 "held_after": summary(scene.compare(scene.held))}

    say("stage", stage="scene_package")
    s = scene.detached()
    weight, seen = scene.usefulness()
    opacity = torch.sigmoid(s["opacities"])
    finite = torch.isfinite(s["means"]).all(dim=1) & torch.isfinite(s["scales"]).all(dim=1)
    keep = finite & (opacity > 0.01) & (seen > 0)
    order_index = torch.argsort(weight[keep], descending=True)
    final = {k: v[keep][order_index].contiguous() for k, v in s.items()}
    support = seen[keep][order_index].clamp(max=255).to(torch.uint8).cpu().numpy()
    write_master(final, out / "scene.ply")
    manifest = scene_pack.write_pack(out, means=final["means"].cpu().numpy(), log_scales=final["scales"].cpu().numpy(),
                                     quats=final["quats"].cpu().numpy(),
                                     opacities=torch.sigmoid(final["opacities"]).cpu().numpy(),
                                     sh0=final["sh0"][:, 0].cpu().numpy(), shN=final["shN"].cpu().numpy(),
                                     support=support, max_degree=config["pack_degree"])
    manifest["sh_degree_master"] = config["sh_degree"]
    manifest["master"] = {"file": "scene.ply", "bytes": (out / "scene.ply").stat().st_size}

    # Reload what a browser will receive and compare its pictures with the fitted scene's.
    reloaded = scene_pack.read_pack(out, manifest)
    decoded = {"means": torch.from_numpy(reloaded["means"]).to(device),
               "scales": torch.from_numpy(reloaded["log_scales"]).to(device),
               "quats": torch.from_numpy(reloaded["quats"]).to(device),
               "opacities": torch.logit(torch.from_numpy(reloaded["opacities"]).to(device).clamp(1e-4, 1 - 1e-4)),
               "sh0": torch.from_numpy(reloaded["sh0"]).to(device).unsqueeze(1),
               "shN": torch.from_numpy(reloaded["shN"]).to(device)}
    checks = []
    with torch.no_grad():
        for index in (scene.held or scene.train)[::max(1, len(scene.held or scene.train) // 6)][:6]:
            frame = scene.frames[index]
            direct, _, _ = scene.render(scene.viewmats[index], scene.intrinsics[index], frame["width"], frame["height"], splats=final)
            again, _, _ = scene.render(scene.viewmats[index], scene.intrinsics[index], frame["width"], frame["height"], splats=decoded)
            mse = torch.mean((torch.clamp(direct[..., :3], 0, 1) - torch.clamp(again[..., :3], 0, 1)) ** 2).item()
            checks.append(99.0 if mse <= 0 else round(10 * math.log10(1.0 / mse), 2))
    manifest["web_pack_agreement_db"] = {"mean": round(float(np.mean(checks)), 2), "worst": min(checks),
                                         "views": len(checks), "degree": manifest["shading_degree"]}

    movie = render_tour(scene, config, out, tour, final)
    if tour:
        size = tuple(config["tour_size"])
        viewmat, intrinsics = tour_camera(scene, config, tour[len(tour) // 3], size)
        with torch.no_grad():
            image, _, _ = scene.render(viewmat, intrinsics, size[0], size[1], splats=final)
        Image.fromarray(torch.clamp(image[..., :3], 0, 1).mul(255).round().to(torch.uint8).cpu().numpy()).save(
            out / "poster.jpg", "JPEG", quality=90)
    if quality["geometry"] is not None:
        quality["geometry"]["delivered"] = scene.geometry(range(len(scene.frames)), final)
    quality["gaussians"] = int(len(final["means"]))
    quality["cap"] = scene.cap
    quality["picture"] = {"tour_size": config["tour_size"], "photo_long_edge": scene.long_edge}
    quality["seconds"] = round(time.monotonic() - started, 1)
    quality["peak_memory_mb"] = round(torch.cuda.max_memory_allocated() / 2 ** 20)
    quality["software"] = {"torch": torch.__version__, "gsplat": __import__("gsplat").__version__,
                           "gpu": torch.cuda.get_device_name(0)}
    (out / "quality.json").write_text(json.dumps(quality, indent=1) + "\n")
    manifest["tour_movie"] = movie
    (out / "pack.json").write_text(json.dumps(manifest, indent=1) + "\n")
    say("done", gaussians=quality["gaussians"], held=quality["held"], seconds=quality["seconds"],
        agreement=manifest["web_pack_agreement_db"])


if __name__ == "__main__":
    main()
