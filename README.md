# Pi Snitch

Pi Snitch reviews dashcam footage on your Mac and saves clips of traffic events for you to check. It’s designed for forward-facing cameras on roads with right-hand traffic, including Taiwan. Raspberry Pi support is planned.

**Video stays local.** Pi Snitch leaves originals untouched and never uploads footage or submits reports. Detections are estimates for human review.

## Supported detections

| Detection | What Pi Snitch looks for | Availability |
| --- | --- | --- |
| [Wrong-way driving](docs/review-guide.md#centerline-review) | An approaching vehicle on the camera car’s side of a double yellow line | Default |
| [Wrong-side travel](docs/review-guide.md#sustained-wrong-side-travel) | A vehicle traveling in your direction on the far side of the double yellow line | Default |
| [Double yellow crossing](docs/review-guide.md#partial-crossing-review) | A vehicle crossing both stripes or overlapping them before clearing the line | Default |
| [Double white line contact](docs/review-guide.md#double-white-line-wheel-review) | A tire touching a stripe or both stripes between the wheels | Optional |
| [Lane change](docs/review-guide.md#review-a-drive) | A vehicle moving into a neighboring lane, with or without signaling | Optional |
| [Turn signal use](docs/review-guide.md#turn-signal-screening) | Repeated flashes before and during a lane change | Optional |
| [Pedestrian clearance](docs/review-guide.md#pedestrian-visibility-review) | A vehicle passing close to a pedestrian on a crosswalk | Experimental |
| [Right turn from an inner lane](docs/review-guide.md#right-turn-approach-review) | Rightward movement across a possible outer lane near a turn | Experimental |

[License plate recognition](docs/review-guide.md#rear-car-review-on-macos) is available separately for newer Taiwanese car plates. It requires Tesseract.

## Quick start on macOS

Install Python 3.11 and FFmpeg with `ffprobe` and `libx264`. From the project root, run this one-time setup with an internet connection.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
mkdir -p weights data/raw
curl -fL https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt -o weights/yolo26n.pt
```

Place a recording in `data/raw/` on a local, non-synced drive. Run the default checks on the first minute.

```sh
python -m dashcam inspect --input data/raw --out data/manifest.json
python -m dashcam replay --manifest data/manifest.json --seconds 60 --overlay 0 60 --out runs/first-minute
```

Open `runs/first-minute/report.md` to review the results. Omit `--seconds 60` to process the full recording and choose a fresh output directory for each run.

See the [review guide](docs/review-guide.md) for optional detectors, offline setup checks, testing and evaluation.
