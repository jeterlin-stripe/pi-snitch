# Pi Snitch

Pi Snitch reviews dashcam footage on your Mac and saves clips of traffic events for you to check. It’s designed for forward-facing cameras on roads with right-hand traffic, including Taiwan. Raspberry Pi support is planned.

**Video stays local.** Pi Snitch leaves originals untouched and never uploads footage or submits reports. Detections are estimates for human review.

## Supported detections

`analyze` runs all checks below. The narrower `replay` command defaults to centerline checks.

| Detection | What Pi Snitch looks for | Workflow |
| --- | --- | --- |
| [Wrong-way driving](docs/review-guide.md#centerline-review) | An approaching vehicle on the camera car’s side of a double yellow line | Analyze and replay |
| [Wrong-side travel](docs/review-guide.md#sustained-wrong-side-travel) | A vehicle traveling in your direction on the far side of the double yellow line | Analyze and replay |
| [Double yellow crossing](docs/review-guide.md#partial-crossing-review) | A vehicle crossing both stripes or overlapping them before clearing the line | Analyze and replay |
| [Double white line contact](docs/review-guide.md#double-white-line-wheel-review) | A tire touching a stripe or both stripes between the wheels | Analyze |
| [Angled double yellow and white crossings](docs/review-guide.md#angled-crossings) | A stripe pair moving across a side-view vehicle box, with gaps flagged for manual review | Analyze |
| [Lane change](docs/review-guide.md#review-a-drive) | A vehicle moving into a neighboring lane, with or without signaling | Analyze |
| [Turn signal use](docs/review-guide.md#turn-signal-screening) | Repeated flashes before and during a lane change | Analyze |
| [Pedestrian visibility gap](docs/review-guide.md#pedestrian-visibility-review) | A brief loss of visibility, walking direction and whether the vehicle moves away behind the pedestrian | Analyze |
| [Pedestrian clearance](docs/review-guide.md#pedestrian-visibility-review) | A vehicle passing close to a pedestrian on a crosswalk | Analyze (experimental) |
| [Failure to yield while you wait](docs/review-guide.md#vehicles-passing-a-person-while-you-wait) | A vehicle cutting in front of a person at a crosswalk while your car stands still | Analyze (experimental, needs the optional crosswalk model) |
| [Right turn from an inner lane](docs/review-guide.md#right-turn-approach-review) | Rightward movement across a possible outer lane near a turn | Analyze (experimental) |

[License plate recognition](docs/review-guide.md#rear-car-review-on-macos) runs automatically for newer Taiwanese car plates when Tesseract is installed.

## Quick start on macOS

Install Python 3.11 and FFmpeg with `ffprobe` and `libx264`. From the project root, run this one-time setup with an internet connection.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
mkdir -p weights data/raw
curl -fL https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt -o weights/yolo26n.pt
```

Place a video in `data/raw/` on a local, non-synced drive. Run all standard checks with one command.

```sh
python -m dashcam analyze --input data/raw/example.mp4 --out runs/review
```

Open **`runs/review/report.md`** for the event timeline, plate candidates and evidence links. Use a fresh output directory for each recording. Add `--no-ocr` to skip plate recognition or `--masks` to use the optional crosswalk model.

To keep only the moments that may need a review, [`dashcam screen`](docs/review-guide.md#screening-long-drives) checks a finished recording and [`dashcam live`](docs/review-guide.md#recording-and-screening-live) records and checks at the same time. Both are experimental.

Add [`--lanes`](docs/review-guide.md#experimental-lane-preview) to preview stripe types and possible lanes without changing alerts. Lanes appear only when enough cars are visible to estimate the horizon. Pink areas mark short projections through gaps in visible paint. With the [optional driving model](docs/review-guide.md#optional-driving-model) installed, `--lanes model` follows lanes through gaps and curves and reads the color and pattern of each line. To reuse the tracks from the run above, use `python -m dashcam lanes --input data/raw/example.mp4 --analysis runs/review --out runs/lane-preview`.

Follow a [vehicle link](docs/review-guide.md#vehicle-reports) to review related events together. Each shared video is linked once on the vehicle page. Matches are estimates within one recording. The timeline explains why uncertain entries remain unassigned.

To check multiple recordings against expected events, create a [private regression manifest](docs/review-guide.md#local-regression-suite) and run `python -m dashcam regress`. The command prints a comparison table and saves a linked report under `runs/`.

With local same-vehicle labels, [check vehicle grouping](docs/review-guide.md#checking-vehicle-identity) separately using `python -m dashcam.identity_review --run runs/trial --out runs/identity-check`. Keep the original reviewed run for comparison.

See the [review guide](docs/review-guide.md) for optional detectors, offline setup checks, testing and evaluation.
