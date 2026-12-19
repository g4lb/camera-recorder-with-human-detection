import hashlib
import io
import os
import subprocess

import cv2
import numpy as np
import pytest

import person_clips

FPS = 20


class FakeDetector:
    """Sees a person in bright frames."""

    calls = 0

    def score(self, frame):
        type(self).calls += 1
        return 0.9 if frame.mean() > 100 else 0.1


@pytest.fixture(autouse=True)
def setup(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(FakeDetector, "calls", 0)
    monkeypatch.setattr(person_clips, "PersonDetector", FakeDetector)


def make_video(path, seconds, person):
    """Write a video with a person in the given (start, end) times."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (64, 48))
    for i in range(int(seconds * FPS)):
        bright = any(start <= i / FPS < end for start, end in person)
        writer.write(np.full((48, 64, 3), 200 if bright else 0, np.uint8))
    writer.release()


def bright_frames(path):
    cap = cv2.VideoCapture(str(path))
    count = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            return count
        count += frame.mean() > 100


def clips():
    return sorted(os.listdir("clips")) if os.path.isdir("clips") else []


def test_no_people():
    make_video("a.mp4", 5, [])
    assert person_clips.main(["a.mp4"]) == 0
    assert clips() == []


def test_each_visit_gets_a_clip_with_every_person_frame():
    make_video("a.mp4", 20, [(4, 6), (12, 15)])
    assert person_clips.main(["a.mp4"]) == 0
    assert clips() == ["a_001_00-00-03.mp4", "a_002_00-00-11.mp4"]
    assert bright_frames("clips/a_001_00-00-03.mp4") == 2 * FPS
    assert bright_frames("clips/a_002_00-00-11.mp4") == 3 * FPS


def test_person_in_view_at_the_end():
    make_video("a.mp4", 10, [(7, 10)])
    assert person_clips.main(["a.mp4"]) == 0
    assert len(clips()) == 1
    assert bright_frames("clips/" + clips()[0]) == 3 * FPS


def test_close_visits_are_one_clip():
    make_video("a.mp4", 10, [(3, 4), (5, 6)])
    assert len(person_clips.find_people("a.mp4", FakeDetector())) == 1


def test_still_scene_runs_the_detector_once_and_keeps_the_person():
    make_video("a.mp4", 10, [(0, 10)])
    segments = person_clips.find_people("a.mp4", FakeDetector())
    assert FakeDetector.calls == 1
    assert len(segments) == 1
    assert segments[0][1] >= 10


def test_slow_drift_is_seen_as_a_change():
    changes = person_clips.ChangeFilter()
    results = [changes.changed(np.full((90, 160, 3), i, np.uint8)) for i in range(30)]
    assert sum(results) == 3


def test_folder_input_and_same_names():
    for folder in ("cam1", "cam2"):
        os.mkdir(folder)
        make_video(f"{folder}/day.mp4", 4, [(1, 2)])
    open("cam1/notes.txt", "w").close()
    assert person_clips.main(["cam1", "cam2"]) == 0
    assert clips() == ["day_001_00-00-00.mp4", "day_2_001_00-00-00.mp4"]


def test_bad_video_does_not_stop_the_others(capsys):
    with open("bad.mp4", "wb") as f:
        f.write(b"not a video")
    make_video("good.mp4", 4, [(1, 2)])
    assert person_clips.main(["bad.mp4", "good.mp4"]) == 1
    assert "bad.mp4: cannot read this video" in capsys.readouterr().err
    assert len(clips()) == 1


def test_failed_ffmpeg_is_an_error(monkeypatch, capsys):
    make_video("a.mp4", 4, [(1, 2)])
    failed = lambda args, **kw: subprocess.CompletedProcess(args, 1, stderr="no space")  # noqa: E731
    monkeypatch.setattr(subprocess, "run", failed)
    assert person_clips.main(["a.mp4"]) == 1
    assert "no space" in capsys.readouterr().err


def test_bundled_ffmpeg_is_used_when_none_is_installed(monkeypatch):
    monkeypatch.setattr(person_clips.shutil, "which", lambda name: None)
    assert os.path.exists(person_clips.ffmpeg_path())


@pytest.mark.parametrize("args", [["missing.mp4"], ["."], ["a.mp4", "-o", "."]])
def test_bad_input(args):
    if args[0] == "a.mp4":
        make_video("a.mp4", 1, [])
    assert person_clips.main(args) == 2


def test_damaged_download_is_not_kept(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(person_clips.urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(b"model"))
    with pytest.raises(person_clips.Error, match="damaged"):
        person_clips.model_path()
    assert not (tmp_path / "cache").exists()

    monkeypatch.setattr(person_clips, "MODEL_SHA256", hashlib.sha256(b"model").hexdigest())
    assert person_clips.model_path().read_bytes() == b"model"


@pytest.mark.skipif("PERSON_CLIPS_NETWORK" not in os.environ, reason="downloads the model")
def test_real_model_sees_nobody_in_an_empty_image(monkeypatch):
    monkeypatch.undo()
    detector = person_clips.PersonDetector()
    assert 0 <= detector.score(np.zeros((480, 640, 3), np.uint8)) < 0.4
