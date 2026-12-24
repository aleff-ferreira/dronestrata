# SPDX-License-Identifier: AGPL-3.0-or-later
"""In which order were these photos taken? The photos themselves can tell.

Whoever walks through a place takes photos that match the ones just before and just after better than any
other. Nearly always the photos arrive in that order. Pictures that went through a messaging app, or were
picked one by one, may not, and then every rule that looks at the steps of the walk is blind: on a corridor
whose photos were shuffled, a space bent by eight metres passed them all.

So the order is looked at first. Where many photos miss a neighbour on one side although a photo from
elsewhere in the capture fits there, the order is not the one of the walk. Then the photos are strung
together afresh: runs that arrived in order are kept, the ends of the strings are tied to the ends they
match best, and what is left over goes in beside the photo it matches best. Strings that nothing ties are
set apart by more places than the walk looks ahead, so nobody takes them for neighbours.
"""
from __future__ import annotations

import numpy as np

CLOSE = 0.5             # a neighbour matches at least this well, as a part of a photo's best match
CLEAR = 60              # verified matches that a photo from elsewhere needs to count as the missing neighbour
DISPLACED = 0.065       # share of photos missing a neighbour that fits elsewhere, from which on the order is wrong
RUNS = 0.6              # share of good neighbours from which on the photos arrived in runs, which are kept
PASSES = 8              # times every photo is looked at once more for a better place


def _strengths(pairs: dict, place: dict[int, int], least: int) -> tuple[list[int], np.ndarray]:
    """The photos in their given order, and how many verified matches every two of them have."""
    photos = sorted(place, key=place.get)
    row = {photo: i for i, photo in enumerate(photos)}
    strength = np.zeros((len(photos), len(photos)))
    for a, b, count in pairs.values():
        if a in row and b in row and count >= least:
            strength[row[a], row[b]] = strength[row[b], row[a]] = count
    return photos, strength


def displaced(strength: np.ndarray, reach: int) -> float:
    """The share of photos with no good neighbour on one side in the given order, though one fits from elsewhere."""
    count = len(strength)
    at = np.arange(count)
    ahead = at[None] - at[:, None]                                         # how many places the other photo comes later
    before = np.where((ahead < 0) & (ahead >= -reach), strength, 0).max(axis=1)
    after = np.where((ahead > 0) & (ahead <= reach), strength, 0).max(axis=1)
    elsewhere = np.where(np.abs(ahead) > reach, strength, 0).max(axis=1)
    best = np.maximum(np.maximum(before, after), elsewhere)
    fits = (elsewhere > 2 * np.minimum(before, after)) & (elsewhere >= CLOSE * best) & (elsewhere >= CLEAR)
    return float(fits[best > 0].mean()) if (best > 0).any() else 0.0


def _strings(strength: np.ndarray, least: int) -> tuple[list[list[int]], set[int]]:
    """String the photos together: runs that arrived in order stay so, then ends are tied to ends, best match first.

    Also returns the photos of those runs.
    """
    count = len(strength)
    best = strength.max(axis=1)
    wanted = np.maximum(least, CLOSE * np.minimum(best[:, None], best[None]))
    strings = {i: [i] for i in range(count)}
    where = list(range(count))

    def tie(a: int, b: int) -> None:
        one, other = where[a], where[b]
        first, second = strings[one], strings[other]
        if one == other or a not in (first[0], first[-1]) or b not in (second[0], second[-1]):
            return
        first = first if first[-1] == a else first[::-1]
        strings[one] = first + (second if second[0] == b else second[::-1])
        for photo in strings.pop(other):
            where[photo] = one

    settled: set[int] = set()
    neighbours = [i for i in range(count - 1) if strength[i, i + 1] >= wanted[i, i + 1]]
    if len(neighbours) >= RUNS * (count - 1):                              # otherwise they are neighbours by chance
        for i in neighbours:
            tie(i, i + 1)
            settled |= {i, i + 1}
    one, other = np.triu_indices(count, 1)
    good = strength[one, other] >= wanted[one, other]
    one, other = one[good], other[good]
    for k in np.argsort(-strength[one, other], kind="stable"):
        tie(int(one[k]), int(other[k]))
    return list(strings.values()), settled


def _put_in(strength: np.ndarray, strings: list[list[int]]) -> list[list[int]]:
    """Shorter strings go into longer ones, beside the photos they match best."""
    strings = sorted(strings, key=len, reverse=True)
    turn = len(strings) - 1
    while turn > 0:
        piece, best, spot = strings[turn], 0.0, None
        for number, string in enumerate(strings[:turn]):
            row = np.array(string)
            for way in (piece, piece[::-1]):
                gain = (np.r_[0, strength[row, way[0]]] + np.r_[strength[way[-1], row], 0]
                        - np.r_[0, strength[row[:-1], row[1:]], 0])
                at = int(gain.argmax())
                if gain[at] > best:
                    best, spot = float(gain[at]), (number, at, way)
        if spot is None:
            turn -= 1
            continue
        number, at, way = spot
        strings[number] = strings[number][:at] + way + strings[number][at:]
        strings.pop(turn)
        strings.sort(key=len, reverse=True)
        turn = len(strings) - 1                                            # one that found no place may find it in the longer string
    return strings


def _smooth(strength: np.ndarray, string: list[int], settled: set[int]) -> list[int]:
    """Move photos that arrived in no run to where they fit best, until none fits better elsewhere."""
    string = list(string)
    for _ in range(PASSES):
        moved = False
        for photo in [photo for photo in string if photo not in settled and len(string) > 2]:
            at = string.index(photo)
            rest = np.array(string[:at] + string[at + 1:])
            into, on = np.r_[0, strength[rest, photo]], np.r_[strength[photo, rest], 0]
            gain = into + on - np.r_[0, strength[rest[:-1], rest[1:]], 0]
            best = int(gain.argmax())
            if gain[best] > gain[at] + 1e-9:
                string = [*rest[:best].tolist(), photo, *rest[best:].tolist()]
                moved = True
        if not moved:
            break
    return string


def arrange(pairs: dict, place: dict[int, int], *, reach: int, least: int) -> dict[int, int] | None:
    """The place of every photo along the walk as the photos tell it, or ``None`` when the given order stands."""
    photos, strength = _strengths(pairs, place, least)
    if len(photos) < 2 * reach or displaced(strength, reach) < DISPLACED:
        return None
    strings, settled = _strings(strength, least)
    strings = [_smooth(strength, string, settled) for string in _put_in(strength, strings)]
    arranged, at = {}, 0
    for string in sorted(strings, key=min):
        if string[0] > string[-1]:
            string = string[::-1]
        for row in string:
            arranged[photos[row]] = at
            at += 1
        at += reach
    # Once round a table and back to the first photo looks like a wrong order too, and is told as it was given.
    return None if sorted(photos, key=arranged.get) == photos else arranged
