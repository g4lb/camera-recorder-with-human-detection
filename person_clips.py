"""Give it a video, get only the clips with people."""

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np

__version__ = "0.1.0"

VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".avi", ".m4v", ".webm", ".ts"}

# YOLOX-tiny, Apache-2.0, https://github.com/Megvii-BaseDetection/YOLOX
MODEL_URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.onnx"
MODEL_SHA256 = "427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7"
MODEL_INPUT = 416
PERSON = 0


class Error(Exception):
    """A problem to show to the user without a traceback."""


def model_path():
    """Return the path of the model. Download it on the first use."""
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "person-clips"
    path = cache / "yolox_tiny.onnx"
    if path.exists():
        return path

    print("Downloading the model (20 MB, only once)...", file=sys.stderr)
    try:
        with urllib.request.urlopen(MODEL_URL, timeout=60) as response:
            data = response.read()
    except OSError as e:
        raise Error(f"could not download the model from {MODEL_URL}: {e}") from e
    if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
        raise Error("the downloaded model is damaged, try again")

    cache.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(f".{os.getpid()}.part")
    partial.write_bytes(data)
    partial.replace(path)
    return path


class PersonDetector:
    def __init__(self):
        self.net = cv2.dnn.readNetFromONNX(str(model_path()))

    def score(self, frame):
        """Return the confidence (0 to 1) of the clearest person in the frame."""
        height, width = frame.shape[:2]
        scale = MODEL_INPUT / max(height, width)
        size = (max(1, int(width * scale)), max(1, int(height * scale)))
        image = np.full((MODEL_INPUT, MODEL_INPUT, 3), 114, np.float32)
        image[: size[1], : size[0]] = cv2.resize(frame, size)
        self.net.setInput(image.transpose(2, 0, 1)[None])

        # Each row is: x, y, w, h, object score, then one score for each class
        rows = self.net.forward()[0]
        people = rows[rows[:, 5:].argmax(axis=1) == PERSON]
        return float((people[:, 4] * people[:, 5 + PERSON]).max(initial=0))


class ChangeFilter:
    """Tells if a frame differs from the last frame that differed."""

    def __init__(self):
        self.reference = None

    def changed(self, frame):
        small = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (3, 3), 0)
        if self.reference is not None:
            pixels = np.count_nonzero(cv2.absdiff(small, self.reference) > 10)
            if pixels < 6:
                return False
        self.reference = small
        return True


def sample_frames(path, samples_per_second):
    """Yield (time in seconds, frame) at the given rate."""
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise Error("cannot read this video")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        index = 0
        next_time = 0.0
        while cap.grab():
            # Phones record at a variable frame rate, so prefer the time in the file
            time = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 or index / fps
            index += 1
            if time + 1e-6 < next_time:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                continue
            next_time = time + 1 / samples_per_second
            yield time, frame
        if index == 0:
            raise Error("cannot read this video")
    finally:
        cap.release()


def find_people(path, detector, samples_per_second=2.0, padding=1.0, confidence=0.4):
    """Return a list of (start, end) times, in seconds, with a person in view."""
    segments = []
    changes = ChangeFilter()
    person = False
    for time, frame in sample_frames(path, samples_per_second):
        # An unchanged frame has the same answer as the last one
        if changes.changed(frame):
            person = detector.score(frame) >= confidence
        if not person:
            continue
        start, end = max(0.0, time - padding), time + padding
        if segments and start <= segments[-1][1]:
            segments[-1][1] = end
        else:
            segments.append([start, end])
    return [tuple(s) for s in segments]


def ffmpeg_path():
    path = shutil.which("ffmpeg")
    if path:
        return path
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def save_clip(video, start, end, output):
    """Copy a part of the video without a new encode."""
    result = subprocess.run(
        [
            ffmpeg_path(), "-y", "-nostdin", "-loglevel", "error",
            "-ss", f"{start:.3f}", "-i", str(video),
            "-t", f"{end - start:.3f}", "-c", "copy", str(output),
        ],
        stderr=subprocess.PIPE, text=True, errors="replace",
    )  # fmt: skip
    if result.returncode != 0:
        output.unlink(missing_ok=True)
        raise Error(f"ffmpeg could not write {output}: {result.stderr.strip()}")


def clock(seconds):
    seconds = int(seconds)
    return f"{seconds // 3600:02}:{seconds // 60 % 60:02}:{seconds % 60:02}"


def list_videos(inputs):
    videos = []
    for path in map(Path, inputs):
        if path.is_dir():
            videos += sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES)
        elif path.is_file():
            videos.append(path)
        else:
            raise Error(f"{path} does not exist")
    return videos


def positive(text):
    value = float(text)
    if not 0 < value < float("inf"):
        raise argparse.ArgumentTypeError("must be more than 0")
    return value


def not_negative(text):
    value = float(text)
    if not 0 <= value < float("inf"):
        raise argparse.ArgumentTypeError("must be 0 or more")
    return value


def parse_args(argv):
    parser = argparse.ArgumentParser(prog="person-clips", description=__doc__)
    parser.add_argument("input", nargs="+", help="video files, or folders with videos")
    parser.add_argument("-o", "--output", type=Path, default=Path("clips"), help="output folder (default: clips)")
    parser.add_argument("--padding", type=not_negative, default=1.0, metavar="SECONDS",
                        help="time to keep before and after each person (default: 1)")  # fmt: skip
    parser.add_argument("--samples", type=positive, default=2.0, metavar="N",
                        help="frames to check for each second of video (default: 2)")  # fmt: skip
    parser.add_argument("--confidence", type=positive, default=0.4, metavar="0-1",
                        help="lower finds more people and more false alarms (default: 0.4)")  # fmt: skip
    parser.add_argument("--version", action="version", version=__version__)
    return parser.parse_args(argv)


def run(args):
    videos = list_videos(args.input)
    if not videos:
        raise Error("no videos found")
    if any(video.parent.resolve() == args.output.resolve() for video in videos):
        raise Error("the output folder must not be the folder of the videos")

    detector = PersonDetector()
    failed = False
    used_names = set()
    for video in videos:
        # cam1/day.mp4 and cam2/day.mp4 must not write the same clips
        name, n = video.stem, 2
        while name.lower() in used_names:
            name, n = f"{video.stem}_{n}", n + 1
        used_names.add(name.lower())

        try:
            segments = find_people(video, detector, args.samples, args.padding, args.confidence)
            print(f"{video}: {len(segments)} clip{'' if len(segments) == 1 else 's'} with people")
            for number, (start, end) in enumerate(segments, 1):
                args.output.mkdir(parents=True, exist_ok=True)
                output = args.output / f"{name}_{number:03}_{clock(start).replace(':', '-')}{video.suffix}"
                save_clip(video, start, end, output)
                print(f"  {clock(start)} - {clock(end)}  {output}")
        except Error as e:
            failed = True
            print(f"{video}: {e}", file=sys.stderr)
    return 1 if failed else 0


def main(argv=None):
    try:
        return run(parse_args(argv))
    except Error as e:
        print(f"person-clips: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
