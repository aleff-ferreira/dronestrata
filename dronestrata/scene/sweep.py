# SPDX-License-Identifier: AGPL-3.0-or-later
"""Depth measured in the photos themselves, on the graphics card, inside the fitting program.

For each photo a handful of others that saw the same place from somewhat different positions are
chosen from the solved cameras. Every pixel is then tried at a range of distances: at the right one
the small patch around it looks the same in the others. The best distance is refined, and kept only
where the other photos, measured the same way, agree. Plain surfaces have no answer and get none.

Needs PyTorch only. All depths are along the viewing axis, in the units of the solved cameras.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

SETTINGS = {
    "edge": 640,            # photos are measured at this long edge
    "neighbours": 6,        # other photos asked about each photo
    "planes": 160,          # distances tried, even in inverse depth
    "radius": 3,            # patch of 7 x 7 pixels
    "refine": 3,            # rounds of trying slightly different distances and those of the pixels around
    "score": 0.55,          # least mean likeness (correlation) of the best half of the others
    "agree": 0.02,          # relative difference another photo's own depth may have
    "votes": 2,             # other photos that must agree
}


def _box(x, radius):
    """Mean over a square patch, by two passes of a running mean."""
    size = 2 * radius + 1
    x = F.avg_pool2d(F.pad(x, (radius, radius, 0, 0), mode="replicate"), (1, size), stride=1)
    return F.avg_pool2d(F.pad(x, (0, 0, radius, radius), mode="replicate"), (size, 1), stride=1)


def _pick(centres, forwards, depth, count, seen_together):
    """For every photo, the others worth asking: a baseline of 2 to 20 degrees at its usual depth, looking the same way."""
    n = len(centres)
    baseline = torch.cdist(centres, centres)
    angle = torch.rad2deg(2 * torch.atan(baseline / (2 * depth[:, None])))
    toward = forwards @ forwards.T
    ideal = torch.exp(-((torch.log(angle.clamp_min(1e-3)) - math.log(6.0)) ** 2) / (2 * 0.65 ** 2))
    value = ideal * toward.clamp_min(0) ** 4 * torch.log1p(seen_together.float())
    value[torch.arange(n), torch.arange(n)] = -1
    return value.topk(min(count, n - 1), dim=1)


class Sweep:
    def __init__(self, images, viewmats, intrinsics, sizes, ranges, together, device, settings=None):
        """``images``: grey float tensors in 0..1 at the fitting size; ``ranges``: near and far depth per photo."""
        self.s = {**SETTINGS, **(settings or {})}
        self.device = device
        self.views, self.k, self.gray = [], [], []
        for image, viewmat, k, (width, height) in zip(images, viewmats, intrinsics, sizes):
            scale = min(1.0, self.s["edge"] / max(width, height))
            w, h = max(16, round(width * scale)), max(16, round(height * scale))
            gray = F.interpolate(image[None, None].to(device), size=(h, w), mode="area")[0, 0] if (w, h) != (width, height) else image.to(device)
            self.gray.append(gray)
            m = k.clone().to(device).double()
            m[0] *= w / width; m[1] *= h / height
            self.k.append(m); self.views.append(viewmat.to(device).double())
        self.ranges = ranges
        inverse = torch.stack([torch.linalg.inv(v) for v in self.views])
        self.c2w = inverse
        usual = torch.tensor([math.sqrt(a * b) for a, b in ranges], device=device, dtype=torch.double)
        self.values, self.others = _pick(inverse[:, :3, 3], inverse[:, :3, 2], usual, self.s["neighbours"], together.to(device))
        self.depth = [None] * len(images)

    def _likeness(self, index, depth):
        """How alike the patches are at the given depths: (planes, h, w) in, the same out; -1 where unseen."""
        ref, k = self.gray[index], self.k[index]
        h, w = ref.shape
        planes = depth.shape[0]
        ys, xs = torch.meshgrid(torch.arange(h, device=self.device, dtype=torch.float32) + 0.5,
                                torch.arange(w, device=self.device, dtype=torch.float32) + 0.5, indexing="ij")
        ray = torch.stack(((xs - k[0, 2].float()) / k[0, 0].float(), (ys - k[1, 2].float()) / k[1, 1].float(), torch.ones_like(xs)))
        r = self.s["radius"]
        mean = _box(ref[None, None], r)
        var = (_box((ref * ref)[None, None], r) - mean ** 2).clamp_min(0)
        scores = []
        for value, other in zip(self.values[index].tolist(), self.others[index].tolist()):
            if value <= 1e-4:
                continue
            move = (self.views[other] @ self.c2w[index]).float()
            turned = torch.einsum("ij,jhw->ihw", move[:3, :3], ray)                  # (3, h, w)
            point = turned[None] * depth[:, None] + move[:3, 3][None, :, None, None]  # (planes, 3, h, w)
            z = point[:, 2].clamp_min(1e-6)
            ko, target = self.k[other].float(), self.gray[other]
            u = (ko[0, 0] * point[:, 0] / z + ko[0, 2]) / target.shape[1] * 2 - 1
            v = (ko[1, 1] * point[:, 1] / z + ko[1, 2]) / target.shape[0] * 2 - 1
            warped = F.grid_sample(target[None, None].expand(planes, 1, -1, -1), torch.stack((u, v), -1), mode="bilinear",
                                   padding_mode="border", align_corners=False)
            seen = (u.abs() < 1) & (v.abs() < 1) & (point[:, 2] > 1e-6)
            m2 = _box(warped, r)
            v2 = (_box(warped * warped, r) - m2 ** 2).clamp_min(0)
            cross = _box(warped * ref, r) - m2 * mean
            # The small constant keeps patches without texture from scoring well by chance.
            ncc = (cross / torch.sqrt((var + 2e-5) * (v2 + 2e-5)))[:, 0]
            scores.append(torch.where(seen, ncc, torch.full_like(ncc, -1.0)))
        if not scores:
            return None
        stack = torch.stack(scores)
        # The best half of the others: the rest may be looking at something in between.
        best = stack.topk(max(1, (len(scores) + 1) // 2), dim=0).values
        return best.mean(0)

    @torch.no_grad()
    def photo(self, index):
        """Depth of one photo before the others are heard, with its likeness."""
        near, far = self.ranges[index]
        steps = torch.linspace(1.0 / near, 1.0 / far, self.s["planes"], device=self.device)
        h, w = self.gray[index].shape
        best = torch.full((h, w), -1.0, device=self.device)
        where = torch.zeros((h, w), device=self.device)
        before = after = None
        for block in torch.split(1.0 / steps, 16):
            score = self._likeness(index, block[:, None, None].expand(-1, h, w))
            if score is None:
                return None
            top, at = score.max(0)
            better = top > best
            best = torch.where(better, top, best); where = torch.where(better, block[at], where)
        span = abs(float(steps[1] - steps[0]))
        inverse = 1.0 / where.clamp_min(1e-6)
        for turn in range(self.s["refine"]):
            # Slightly nearer and farther, and what the pixels around found: a slanted wall is followed this way.
            reach = 0.5 * span / 2 ** turn
            offers = [inverse + reach, inverse - reach]
            gap = 4 if turn == 0 else 2
            for dy, dx in ((gap, 0), (-gap, 0), (0, gap), (0, -gap)):
                offers.append(torch.roll(inverse, (dy, dx), (0, 1)))
            offers = torch.stack(offers).clamp(1.0 / far * 0.8, 1.0 / near * 1.25)
            score = self._likeness(index, 1.0 / offers)
            top, at = score.max(0)
            better = top > best
            best = torch.where(better, top, best); inverse = torch.where(better, offers.gather(0, at[None])[0], inverse)
        depth = 1.0 / inverse
        return torch.where(best >= self.s["score"], depth, torch.zeros_like(depth))

    @torch.no_grad()
    def agreed(self, index):
        """The photo's depth where enough of the others, measured the same way, put the surface in the same place."""
        depth = self.depth[index]
        if depth is None:
            return None
        h, w = depth.shape
        k = self.k[index].float()
        ys, xs = torch.meshgrid(torch.arange(h, device=self.device, dtype=torch.float32) + 0.5,
                                torch.arange(w, device=self.device, dtype=torch.float32) + 0.5, indexing="ij")
        point = torch.stack(((xs - k[0, 2]) / k[0, 0] * depth, (ys - k[1, 2]) / k[1, 1] * depth, depth, torch.ones_like(depth)))
        votes, total = torch.zeros_like(depth), depth.clone()
        for other in self.others[index].tolist():
            if self.depth[other] is None:
                continue
            move = (self.views[other] @ self.c2w[index]).float()
            there = torch.einsum("ij,jhw->ihw", move[:3], point)
            z = there[2].clamp_min(1e-6)
            ko, target = self.k[other].float(), self.depth[other]
            u = (ko[0, 0] * there[0] / z + ko[0, 2]).long(); v = (ko[1, 1] * there[1] / z + ko[1, 2]).long()
            inside = (u >= 0) & (u < target.shape[1]) & (v >= 0) & (v < target.shape[0]) & (there[2] > 1e-6)
            seen = torch.where(inside, target[v.clamp(0, target.shape[0] - 1), u.clamp(0, target.shape[1] - 1)], torch.zeros_like(depth))
            agrees = (seen > 0) & ((seen / z - 1).abs() < self.s["agree"])
            votes += agrees; total += torch.where(agrees, depth * seen / z, torch.zeros_like(depth))
        keep = (depth > 0) & (votes >= self.s["votes"])
        return torch.where(keep, total / (votes + 1), torch.zeros_like(depth))

    def run(self, tell=lambda done, total: None):
        n = len(self.gray)
        for index in range(n):
            self.depth[index] = self.photo(index)
            tell(index + 1, n)
        out = [self.agreed(index) for index in range(n)]
        return out

    def points(self, agreed, colours, budget, generator):
        """Surface points in the world of the cameras, evenly thinned to ``budget``, with their colours."""
        xyz, rgb = [], []
        share = max(1, int(sum(int((d > 0).sum()) for d in agreed if d is not None) / max(1, 6 * budget)))
        for index, depth in enumerate(agreed):
            if depth is None:
                continue
            v, u = torch.nonzero(depth > 0, as_tuple=True)
            if share > 1:
                keep = torch.rand(len(v), generator=generator, device=self.device) < 1.0 / share
                v, u = v[keep], u[keep]
            d, k = depth[v, u], self.k[index].float()
            local = torch.stack(((u + 0.5 - k[0, 2]) / k[0, 0] * d, (v + 0.5 - k[1, 2]) / k[1, 1] * d, d, torch.ones_like(d)))
            xyz.append((self.c2w[index].float()[:3] @ local).T)
            image = colours[index]
            rows = ((v + 0.5) * image.shape[0] / depth.shape[0]).long().clamp(max=image.shape[0] - 1).to(image.device)
            columns = ((u + 0.5) * image.shape[1] / depth.shape[1]).long().clamp(max=image.shape[1] - 1).to(image.device)
            rgb.append(image[rows, columns].to(self.device).float() / 255.0)
        if not sum(map(len, xyz)):              # no two photos agreed anywhere
            return None
        xyz, rgb = torch.cat(xyz), torch.cat(rgb)
        low, high = torch.quantile(xyz[torch.randperm(len(xyz), device=self.device)[:200_000]], torch.tensor([0.01, 0.99], device=self.device), dim=0)
        size = float((high - low).norm()) / 3000 or 1e-6
        while True:
            cell = torch.floor((xyz - low) / size).long()
            key = cell[:, 0] * 73856093 ^ cell[:, 1] * 19349663 ^ cell[:, 2] * 83492791
            order = torch.argsort(key); sorted_key = key[order]
            first = order[torch.cat((torch.ones(1, dtype=torch.bool, device=self.device), sorted_key[1:] != sorted_key[:-1]))]
            if len(first) <= budget:
                return xyz[first], rgb[first]
            size *= 1.12
