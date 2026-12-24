# SPDX-License-Identifier: AGPL-3.0-or-later
"""What the scene path asks of the camera solver. No solver runs here: the commands are read.

The three settings checked here were chosen from 252 mapping runs over nine feature databases of
real captures (docs/explore-a-space.md).
"""
import pytest

from dronestrata.scene import posegraph
from dronestrata.scene.capture import Capture, Photo


def capture_of(count, **lens):
    photos = [Photo(slot=i, name=f"{i}.jpg", sha256="", bytes=1, width=640, height=480, work=f"g0/{i:04d}.jpg",
                    work_width=640, work_height=480, order=i, **lens) for i in range(count)]
    return Capture(photos, [{"id": 0, "photos": count}], "name", 3200)


@pytest.fixture
def commands(monkeypatch):
    seen = []
    monkeypatch.setattr(posegraph, "_run", lambda arguments, log, **kwargs: seen.append(list(arguments)))
    return seen


def option(command, name):
    return command[command.index(name) + 1]


def quiet(*_):
    return None


def test_photos_without_lens_data_start_from_a_phone_lens_that_is_not_marked_as_known(tmp_path, commands):
    capture = capture_of(24)
    posegraph._features(capture, tmp_path, quiet, gpu=False, threads=2)
    (command,) = commands
    assert option(command, "--ImageReader.camera_model") == "RADIAL"
    # Handing the solver camera parameters marks the focal length as known. A guess must not do that.
    assert "--ImageReader.camera_params" not in command
    start = float(option(command, "--ImageReader.default_focal_length_factor")) * 640
    assert start == pytest.approx(26.0 / 43.2666 * 800.0, abs=0.01)        # 26 mm equivalent on an 800 px diagonal
    assert capture.groups[0]["focal_start_px"] == pytest.approx(480.74, abs=0.01)
    assert capture.groups[0]["camera_model"] == "RADIAL"
    assert "focal_prior_px" not in capture.groups[0]


def test_lens_data_in_every_photo_is_the_starting_focal_length(tmp_path, commands):
    capture = capture_of(24, focal_35mm=24.0)
    posegraph._features(capture, tmp_path, quiet, gpu=False, threads=2)
    (command,) = commands
    parameters = [float(value) for value in option(command, "--ImageReader.camera_params").split(",")]
    # One focal length, the picture centre, two radial terms.
    assert parameters == pytest.approx([24.0 / 43.2666 * 800.0, 320.0, 240.0, 0.0, 0.0], abs=1e-3)
    assert "--ImageReader.default_focal_length_factor" not in command
    assert capture.groups[0]["focal_prior_px"] == pytest.approx(443.76, abs=0.01)
    assert "focal_start_px" not in capture.groups[0]


def test_lens_data_in_only_some_photos_is_not_used_as_if_all_had_it(tmp_path, commands):
    capture = capture_of(24)
    capture.photos[0].focal_35mm = 24.0
    posegraph._features(capture, tmp_path, quiet, gpu=False, threads=2)
    (command,) = commands
    assert "--ImageReader.camera_params" not in command
    assert "--ImageReader.default_focal_length_factor" in command


def test_fewer_than_twenty_photos_keep_a_single_radial_term(tmp_path, commands):
    posegraph._features(capture_of(19), tmp_path, quiet, gpu=False, threads=2)
    posegraph._features(capture_of(19, focal_35mm=26.0), tmp_path, quiet, gpu=False, threads=2)
    without, with_lens = commands
    assert option(without, "--ImageReader.camera_model") == "SIMPLE_RADIAL"
    assert len(option(with_lens, "--ImageReader.camera_params").split(",")) == 4


def test_no_camera_model_with_two_focal_lengths_is_asked_for(tmp_path, commands):
    for count in (3, 19, 20, 400):
        posegraph._features(capture_of(count), tmp_path, quiet, gpu=False, threads=2)
    assert {option(command, "--ImageReader.camera_model") for command in commands} == {"SIMPLE_RADIAL", "RADIAL"}


@pytest.mark.parametrize("photos, limit", [(257, "257"), (100, "100"), (8, "20")])
def test_a_model_may_share_every_photo_with_earlier_models(tmp_path, commands, photos, limit):
    posegraph._map(tmp_path, photos, quiet, threads=2)
    (command,) = commands
    assert command[0] == "mapper"
    assert option(command, "--Mapper.max_model_overlap") == limit          # never below the solver's own twenty
    assert option(command, "--Mapper.min_model_size") == str(posegraph.MIN_GROUP)
    assert option(command, "--Mapper.multiple_models") == "1"
    assert option(command, "--Mapper.ba_refine_principal_point") == "0"
