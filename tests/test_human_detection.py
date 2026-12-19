import os
import subprocess
import sys

import cv2
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import human_detection  # noqa: E402

FPS = 20
FRAMES = 100


class FakeNet:
    """Stands in for YOLO: reports one person in the given frames (the first frame is 1)."""

    def __init__(self, person_frames):
        self.person_frames = person_frames
        self.frame = 0

    def getUnconnectedOutLayersNames(self):
        return ('yolo',)

    def setInput(self, blob):
        self.frame += 1

    def forward(self, output_layers):
        detection = np.zeros((1, 85), np.float32)
        if self.frame in self.person_frames:
            detection[0, :4] = 0.5
            detection[0, 5] = 0.9
        return [detection]


@pytest.fixture
def detect(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    writer = cv2.VideoWriter('cam.mp4', cv2.VideoWriter_fourcc(*'mp4v'), FPS, (64, 48))
    for i in range(FRAMES):
        writer.write(np.full((48, 64, 3), i, np.uint8))
    writer.release()

    def run(person_frames):
        monkeypatch.setattr(cv2.dnn, 'readNetFromDarknet', lambda *args: FakeNet(person_frames))
        return human_detection.HumanDetection('cam.mp4').detect_human()

    return run


def frame_count(path):
    cap = cv2.VideoCapture(path)
    count = 0
    while cap.read()[0]:
        count += 1
    cap.release()
    return count


def test_no_person(detect):
    assert detect(()) == []


def test_each_visit_gets_its_own_clip(detect):
    files = detect([*range(10, 31), *range(50, 81)])
    assert len(set(files)) == 2
    assert all(frame_count(f) > 0 for f in files)


def test_person_in_view_at_the_end(detect):
    files = detect(range(60, FRAMES + 1))
    assert len(files) == 1
    assert frame_count(files[0]) >= 41


def test_person_in_the_whole_video(detect):
    files = detect(range(1, FRAMES + 1))
    assert len(files) == 1
    assert frame_count(files[0]) == FRAMES


def test_clip_shorter_than_one_second(detect):
    files = detect(range(30, 36))
    assert len(files) == 1
    assert frame_count(files[0]) >= 6


def test_failed_ffmpeg_is_not_reported_as_saved(detect, monkeypatch):
    monkeypatch.setattr(subprocess, 'run', lambda args, **kw: subprocess.CompletedProcess(args, 1))
    assert detect(range(10, 31)) == []


def test_missing_ffmpeg_stops_before_detection(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(human_detection.shutil, 'which', lambda name: None)
    with pytest.raises(SystemExit, match='ffmpeg was not found'):
        human_detection.process_videos()


def test_output_layers_with_the_real_opencv_api(tmp_path, monkeypatch):
    # The smallest Darknet network: one convolution and one YOLO layer, with zero weights
    (tmp_path / 'yolo').mkdir()
    (tmp_path / 'yolo' / 'yolov3.cfg').write_text(
        '[net]\nwidth=32\nheight=32\nchannels=3\n\n'
        '[convolutional]\nfilters=18\nsize=1\nstride=1\npad=1\nactivation=linear\n\n'
        '[yolo]\nmask=0,1,2\nanchors=1,1,2,2,3,3\nclasses=1\nnum=3\n'
    )
    weights = np.zeros(5 + 18 + 18 * 3, np.float32).tobytes()
    (tmp_path / 'yolo' / 'yolov3.weights').write_bytes(weights)
    monkeypatch.chdir(tmp_path)
    assert len(human_detection.HumanDetection('cam.mp4').output_layers) == 1
