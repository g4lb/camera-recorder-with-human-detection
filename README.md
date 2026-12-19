# person-clips

Give it a video, get only the clips with people. It runs on your computer, with no server and no account.

## Install

You need Python 3.10 or newer.

```
pip install git+https://github.com/g4lb/camera-recorder-with-human-detection
```

The first run downloads the detection model (20 MB). ffmpeg is included.

## Use

```
person-clips video.mp4
person-clips recordings/ -o clips
```

The clips go to the `clips` folder. The name of each clip has its start time in the video, for example `video_001_00-01-59.mp4`.

| Option | Default | Meaning |
|---|---|---|
| `-o`, `--output` | `clips` | Output folder |
| `--padding` | `1` | Seconds to keep before and after each person |
| `--samples` | `2` | Frames to check for each second of video |
| `--confidence` | `0.4` | A lower value finds more people and more false alarms |

## How it works

1. It checks 2 frames for each second of video, and skips frames that did not change.
2. It looks for people with [YOLOX-tiny](https://github.com/Megvii-BaseDetection/YOLOX) (Apache-2.0).
3. It copies the parts with people with ffmpeg. There is no new encode, so the quality does not change.

Limits: it can miss a person who is in view for less than half a second. A clip can start a little early, because a copy starts at a video keyframe.

## Record from your camera

`camera_recorder.py` records your camera to the `records` folder until you press `q`. Then run `person-clips records`.

## Answer to the Bonus Question: Why Incorporate a Visible Clock in the Recording?

The decision to include a visible clock in the recorded videos serves a critical purpose in facilitating the development and debugging process. By having a precise time reference within the frame, it enables seamless correlation of specific events or behaviors with their corresponding timestamps. This visual cue proves invaluable in detecting timing issues, validating the accuracy of human detection, and conducting thorough analysis.

The presence of a visible clock provides essential temporal context, allowing for meticulous examination and resolution of any discrepancies or anomalies in the detected human portions. Furthermore, it enhances the overall comprehension of the video clips, streamlining the development, debugging, and analysis phases.

The strategic incorporation of a visible clock elevates the efficacy of the camera recorder application with human detection, delivering a comprehensive and precise view of the recorded events.

## Tests

```
pip install -e ".[test]"
python -m pytest
```

## License

[MIT](LICENSE)

## Demo (first version, 2023)
[![Demo Video](http://i3.ytimg.com/vi/kRqsAjyVNQQ/hqdefault.jpg)](https://youtu.be/kRqsAjyVNQQ)
