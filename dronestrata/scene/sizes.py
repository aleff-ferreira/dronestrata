# SPDX-License-Identifier: AGPL-3.0-or-later
"""Whether two stretches of one solve are the same size.

From photos alone a solver knows the shape of what they show, never its size. The size of one stretch of
a walk is handed to the next by surface points whose distance both can tell by themselves, because each
saw them from places far enough apart. Where someone turns on the spot, a hundred points may be seen from
both sides of the turn and hardly one of them that way: the solver still settles on a size for what
follows, at a natural pace and with a small error, and it can be off by half.

At 234 places where this rule takes stored solves of two real walks apart, the two sides were of different
sizes (by more than 15%, mostly by more than 30%) in one case of three; where forty or more such points span
a step, in one of a hundred.

A stretch in the middle of a walk needs a look of its own. Where the walk passes a place again, its beginning
and its end agree on a size by themselves, and no step shows that what lies between them has another.

And so does every single photo. One that sees nothing whose distance is known, a long lens that shows only the
far end of a corridor for instance, fits any place along it. The solver still settles on one: beside photos
within 6 cm of where they were taken, such photos stood 1 to 15 m from it.
"""
from __future__ import annotations

import numpy as np

WIDE = 2.0              # degrees between two lines of sight that tell how far away a point is
CARRY = 10              # points whose distance both sides must know for the size to be the same
OWN = 60                # a stretch that knows the distance of fewer points has no size of its own to be wrong
FEWEST = 8              # photos below which a stretch is not taken apart any further


class Sizes:
    """The points of one solve, by which of its photos see them from far enough apart.

    ``seen_by`` are the points each photo sees, ``centres`` where it was taken; photos are known by their row.
    """

    def __init__(self, seen_by: list[np.ndarray], centres: np.ndarray, points: dict):
        self.count = len(seen_by)
        self.tracks: list[tuple[np.ndarray, np.ndarray]] = []              # photos (n, k) and which two of them see it wide (n, k, k)
        ids = np.asarray(points["ids"]).astype(np.int64)
        if not self.count or not len(ids):
            return
        order = np.argsort(ids)
        ids, xyz = ids[order], np.asarray(points["xyz"], float)[order]
        photo = np.concatenate([np.full(len(own), row) for row, own in enumerate(seen_by)]).astype(np.int64)
        point = np.concatenate(seen_by).astype(np.int64)
        known = np.isin(point, ids)
        photo, point = photo[known], np.searchsorted(ids, point[known])
        if not len(point):
            return
        order = np.lexsort((photo, point))
        photo, point = photo[order], point[order]
        ray = np.asarray(centres, float)[photo] - xyz[point]
        ray /= np.maximum(np.linalg.norm(ray, axis=1), 1e-12)[:, None]
        start = np.flatnonzero(np.r_[True, point[1:] != point[:-1]])
        length = np.diff(np.r_[start, len(point)])
        narrow = np.cos(np.radians(WIDE))
        for k in np.unique(length):                                        # tracks of one length together
            if k < 2:
                continue
            at = start[length == k][:, None] + np.arange(k)
            wide = np.einsum("nik,njk->nij", ray[at], ray[at]) <= narrow
            some = wide.any(axis=(1, 2))
            if some.any():
                self.tracks.append((photo[at][some], wide[some]))

    def _known(self, rows: list[int]) -> list[np.ndarray]:
        """Which points these photos tell the distance of by themselves."""
        among = np.zeros(self.count, bool)
        among[rows] = True
        return [(wide & among[photos][:, :, None] & among[photos][:, None, :]).any(axis=(1, 2)) for photos, wide in self.tracks]

    def held(self, rows: list[int]) -> list[int]:
        """Those of these photos that see enough points whose distance the others know. The rest could stand anywhere."""
        rows = list(rows)
        while sum(int(known.sum()) for known in self._known(rows)) >= OWN:
            among = np.zeros(self.count, bool)
            among[rows] = True
            sees = np.zeros(self.count, np.int64)
            for photos, wide in self.tracks:
                good = wide & among[photos][:, :, None] & among[photos][:, None, :]
                # Every two photos are counted twice: what is left without those of one photo is what the others know.
                others = good.sum(axis=(1, 2))[:, None] > 2 * good.sum(axis=2)
                np.add.at(sees, photos[others], 1)
            left = [row for row in rows if sees[row] >= CARRY]
            if len(left) == len(rows):
                break
            rows = left
        return rows

    def agree(self, one: list[int], other: list[int]) -> bool:
        """Whether two pieces are known to be the same size, or one of them has none of its own."""
        a, b = self._known(one), self._known(other)
        if min(sum(int(x.sum()) for x in a), sum(int(x.sum()) for x in b)) < OWN:
            return True
        return sum(int((x & y).sum()) for x, y in zip(a, b)) >= CARRY

    def steps(self, rows: list[int]) -> tuple[np.ndarray, np.ndarray]:
        """For every step along these photos: points known from both sides, and from the side that knows fewer."""
        n = len(rows)
        at = np.full(self.count, -1)
        at[rows] = np.arange(n)
        both, before, after = (np.zeros(n, np.int64) for _ in range(3))
        for photos, wide in self.tracks:
            spot = at[photos]
            among = spot >= 0
            good = wide & among[:, :, None] & among[:, None, :]
            some = good.any(axis=(1, 2))
            if not some.any():
                continue
            spot, good = spot[some], good[some]
            later, earlier = np.maximum(spot[:, :, None], spot[:, None, :]), np.minimum(spot[:, :, None], spot[:, None, :])
            first = np.where(good, later, n).min(axis=(1, 2))              # known from the photos up to this one
            last = np.where(good, earlier, -1).max(axis=(1, 2))            # and from this one on
            np.add.at(before, first, 1)
            np.add.at(after, last, 1)
            spans = first < last
            np.add.at(both, first[spans], 1)
            np.add.at(both, last[spans], -1)
        return np.cumsum(both)[:-1], np.minimum(np.cumsum(before), after.sum() - np.cumsum(after))[:-1]

    def _amid(self, rows: list[int]) -> tuple[int, int] | None:
        """A stretch in the middle of these photos, ``[first, last)``, whose size nothing hands on to the rest.

        The steps do not show it where a walk passes the same places again, for then its beginning and its
        end agree on a size without it.
        """
        n = len(rows)
        if n < 3 * FEWEST:
            return None
        at = np.full(self.count, -1)
        at[rows] = np.arange(n)
        pairs, narrow = [], np.zeros(n + 1, np.int64)
        for photos, wide in self.tracks:                                   # every two photos that see a point wide, by their place here
            spot = at[photos]
            track, i, j = np.nonzero(np.triu(wide, 1) & (spot[:, :, None] >= 0) & (spot[:, None, :] >= 0))
            if not len(track):
                continue
            low, high = np.minimum(spot[track, i], spot[track, j]), np.maximum(spot[track, i], spot[track, j])
            start = np.flatnonzero(np.r_[True, track[1:] != track[:-1]])
            pairs.append((low, high, start))
            # Points that the photos before a step know, and the few right after it: at the edge of such a stretch hardly any.
            known = np.minimum.reduceat(high, start)[np.cumsum(np.r_[True, track[1:] != track[:-1]]) - 1]
            close = np.flatnonzero((high - low < FEWEST) & (low > known))
            close = close[np.unique(track[close], return_index=True)[1]]   # one pair of each point is enough to count it
            np.add.at(narrow, np.maximum(high[close] - FEWEST + 1, known[close] + 1), 1)
            np.add.at(narrow, low[close] + 1, -1)
        best = None
        for first in np.flatnonzero(np.cumsum(narrow)[:n - FEWEST] < CARRY):
            if first == 0:
                continue
            # For stretches from here on: how many points are known inside, outside, and both, by where they end.
            inside, outside, both = (np.zeros(n + 2, np.int64) for _ in range(3))
            for low, high, start in pairs:
                since = np.minimum.reduceat(np.where(low >= first, high + 1, n + 1), start)
                until = np.where(np.minimum.reduceat(high, start) < first, n,
                                 np.maximum(np.maximum.reduceat(np.where(low < first, high, 0), start), np.maximum.reduceat(low, start)))
                inside += np.bincount(since, minlength=n + 2)
                outside -= np.bincount(until + 1, minlength=n + 2)
                holds = since <= until
                both += np.bincount(since[holds], minlength=n + 2) - np.bincount(until[holds] + 1, minlength=n + 2)
                outside[0] += len(start)
            last = np.arange(first + FEWEST, min(n - 1, n - FEWEST + first) + 1)
            both, fewer = np.cumsum(both)[last], np.minimum(np.cumsum(inside), np.cumsum(outside))[last]
            weak = (both < CARRY) & (fewer >= OWN)
            if weak.any():
                share = np.where(weak, both / np.maximum(fewer, 1), np.inf)
                end = int(last[share == share.min()][-1])
                best = min(best or (np.inf, 0, 0, 0), (float(share.min()), first - end, int(first), end))
        return best[2:] if best else None

    def split(self, rows: list[int]) -> list[list[int]]:
        """Take photos apart at the step across which the size is least known, until it is known everywhere."""
        whole, todo = [], [list(rows)]
        while todo:
            piece = todo.pop()
            if len(piece) >= FEWEST:
                both, fewer = self.steps(piece)
                weak = (both < CARRY) & (fewer >= OWN)
                if weak.any():
                    step = int(np.where(weak, both / np.maximum(fewer, 1), np.inf).argmin())
                    todo += [piece[step + 1:], piece[:step + 1]]
                    continue
                stretch = self._amid(piece)
                if stretch:
                    first, last = stretch
                    todo += [piece[:first] + piece[last:], piece[first:last]]
                    continue
            whole.append(piece)
        return sorted(whole)
