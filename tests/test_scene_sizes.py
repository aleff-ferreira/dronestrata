# SPDX-License-Identifier: AGPL-3.0-or-later
"""The size of one stretch of a solve is handed to the next only by points whose distance both can tell."""
import numpy as np

from dronestrata.scene import sizes, walk


def scene(centres, look, wide=1.2, seed=5):
    """Points on two walls beside a walk; each photo sees those ahead of it within ``wide`` radians of where it looks."""
    rng = np.random.default_rng(seed)
    points = np.concatenate([np.column_stack((rng.uniform(-4, 14, 3000), np.full(3000, side), rng.uniform(-1, 1, 3000))) for side in (-2.0, 2.0)])
    seen = []
    for centre, angle in zip(centres, look):
        way = points - centre
        turn = np.arctan2(way[:, 1], way[:, 0]) - angle
        turn = np.abs((turn + np.pi) % (2 * np.pi) - np.pi)
        seen.append(np.flatnonzero((turn < wide / 2) & (np.linalg.norm(way, axis=1) < 9)))
    return seen, {"ids": np.arange(len(points)), "xyz": points}


def test_a_steady_walk_hands_its_size_on():
    centres = np.column_stack((np.linspace(0, 9, 60), np.zeros(60), np.zeros(60)))
    seen, points = scene(centres, np.full(60, np.pi / 2))
    known = sizes.Sizes(seen, centres, points)
    both, fewer = known.steps(list(range(60)))
    assert both[5:-5].min() > 10 * sizes.CARRY and (both <= fewer).all()
    assert known.split(list(range(60))) == [list(range(60))]
    assert known.agree(list(range(30)), list(range(30, 60)))


def around_a_corner(width):
    """Up to a spot, a turn on it by ``width`` radians in fifteen photos, and on: many points are seen before and after each step."""
    up = np.column_stack((np.linspace(0, 4, 30), np.zeros(30), np.zeros(30)))
    spot = np.repeat(up[-1:], 15, axis=0) + np.random.default_rng(2).normal(0, 0.002, (15, 3))
    on = np.column_stack((np.linspace(4.1, 8, 30), np.zeros(30), np.zeros(30)))
    look = np.concatenate((np.full(30, -np.pi / 2), np.linspace(-np.pi / 2, -np.pi / 2 + width, 15), np.full(30, -np.pi / 2 + width)))
    return np.concatenate((up, spot, on)), look


def test_a_turn_on_the_spot_does_not_hand_the_size_on_however_many_points_span_it():
    centres, look = around_a_corner(np.pi)
    seen, points = scene(centres, look)
    assert walk.ties(seen)[5:-5].min() >= 5 * walk.HOLD                    # every step of the turn looks well tied
    known = sizes.Sizes(seen, centres, points)
    both, fewer = known.steps(list(range(75)))
    assert both[29:44].max() < sizes.CARRY and fewer[29:44].min() > sizes.OWN
    before, after = known.split(list(range(75)))
    assert before == list(range(before[-1] + 1)) and before + after == list(range(75))
    assert 28 <= before[-1] <= 45
    assert not known.agree(before, after)
    # A few photos of the turn alone have no size of their own: they may go with either side.
    assert known.agree(list(range(30, 44)), list(range(30))) and known.agree(list(range(30, 44)), list(range(45, 75)))


def test_coming_back_leaves_what_lies_between_without_a_size():
    """The same turn, but the walk later looks at the first wall again: now its beginning and its end agree, and every step looks fine."""
    centres, look = around_a_corner(np.pi)
    centres = np.concatenate((centres, np.column_stack((np.linspace(3, 1, 10), np.zeros(10), np.zeros(10)))))
    look = np.concatenate((look, np.full(10, -np.pi / 2)))
    seen, points = scene(centres, look)
    known, every = sizes.Sizes(seen, centres, points), list(range(85))
    both, _ = known.steps(every)
    assert both[29:74].min() >= sizes.CARRY
    rest, middle = known.split(every)
    assert middle == list(range(middle[0], 75)) and 28 <= middle[0] <= 45 and rest == [i for i in every if i not in middle]
    assert known.agree(list(range(30)), list(range(75, 85))) and not known.agree(middle, rest)


def test_walking_back_round_a_bend_hands_the_size_on_after_all():
    """The way back turns while it goes on, so it knows both walls."""
    centres, look = around_a_corner(np.pi)
    centres = np.concatenate((centres, np.column_stack((np.linspace(8, 0, 40), np.zeros(40), np.zeros(40)))))
    look = np.concatenate((look, np.linspace(np.pi / 2, -np.pi / 2, 40)))
    seen, points = scene(centres, look)
    known = sizes.Sizes(seen, centres, points)
    assert not known.agree(list(range(30)), list(range(45, 75))) and known.agree(list(range(30)), list(range(45, 115)))
    assert known.split(list(range(115))) == [list(range(115))]


def test_nothing_solved_and_a_handful_of_photos_are_left_alone():
    nothing = sizes.Sizes([], np.zeros((0, 3)), {"ids": np.zeros(0, int), "xyz": np.zeros((0, 3))})
    assert nothing.split([]) == [[]]
    centres, look = around_a_corner(np.pi)
    seen, points = scene(centres, look)
    known = sizes.Sizes(seen, centres, points)
    few = [27, 28, 29, 45, 46, 47]
    assert known.split(few) == [few]
    blank = sizes.Sizes([np.zeros(0, int)] * 9, np.zeros((9, 3)), points)
    assert blank.split(list(range(9))) == [list(range(9))]


def through_a_long_lens(every=4, count=60, seen_from=None):
    """A walk where every so many photos show only the far end of the corridor, 200 m on, which the others see as well."""
    centres = np.column_stack((np.linspace(0, 9, count), np.zeros(count), np.zeros(count)))
    seen, points = scene(centres, np.full(count, np.pi / 2))
    end = np.column_stack((np.full(80, 200.0), np.random.default_rng(4).uniform(-3, 3, (80, 2))))
    far = np.arange(len(end)) + len(points["ids"])
    long = [row for row in range(count) if row % every == 0]
    seen = [far if row in long else np.concatenate((own, far)) for row, own in enumerate(seen)]
    return centres, seen, {"ids": np.arange(len(points["ids"]) + len(end)), "xyz": np.concatenate((points["xyz"], end))}, long


def test_a_photo_that_sees_nothing_at_a_known_distance_is_not_held():
    """However many of its points match: they are so far away that it could stand anywhere along the walk."""
    centres, seen, points, long = through_a_long_lens()
    others = [row for row in range(60) if row not in long]
    known = sizes.Sizes(seen, centres, points)
    assert walk.ties(seen)[1:-1].min() >= 5 * walk.HOLD                    # every step is well tied, by the far end alone
    assert known.split(list(range(60))) == [list(range(60))]               # and no step shows it
    assert known.held(list(range(60))) == others and known.held(others) == others
    # Photos that know hardly any distance among them have no size to be held by: they are left to the other rules.
    assert known.held(long) == long and known.held([]) == []


def test_photos_that_only_hold_one_another_are_given_up_together():
    """What two photos alone know the distance of is no news from the others, and what is left must hold without them."""
    centres = np.column_stack((np.linspace(0, 9, 60), np.zeros(60), np.zeros(60)))
    seen, points = scene(centres, np.full(60, np.pi / 2))
    count = len(points["ids"])
    points = {"ids": np.arange(count + 200), "xyz": np.concatenate((points["xyz"], np.random.default_rng(6).uniform(20, 22, (200, 3))))}
    pair = np.array([[20.0, 21.0, 18.0], [22.0, 21.0, 18.0]])
    seen += [np.arange(count, count + 200)] * 2
    known = sizes.Sizes(seen, np.concatenate((centres, pair)), points)
    assert known.held(list(range(62))) == list(range(60))
