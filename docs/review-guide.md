# Dashcam review guide

[Back to Pi Snitch](../README.md)

Run commands from the repository root. Set `event.lane_changes` to `true` in `configs/baseline.yaml` before evaluating lane changes. The evaluator only scores lane changes.

## Setup

For an existing environment, use `source .venv/bin/activate`. To reproduce on Apple Silicon, install Python 3.11 and FFmpeg with libx264 and ffprobe, then run the following one-time connected setup.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
mkdir -p weights data/raw
curl -fL https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt -o weights/yolo26n.pt
shasum -a 256 weights/yolo26n.pt
```

The pinned checksum in configs/baseline.yaml is checked before loading. Use trusted weights only. Runtime disables Ultralytics network checks, sync and automatic installs. To enforce offline execution for any command below on this Mac, replace `python` with `sandbox-exec -p '(version 1)(allow default)(deny network*)' .venv/bin/python`. Keep local paths in manifests. The configuration assumes a forward-facing upright image.

```sh
python -m pytest -q
python -m tools.smoke
python -m tools.fixture
python -m dashcam replay --manifest data/synthetic.json --out runs/synthetic-check --overlay 0 2
```

The smoke test repeats a package sample image. The generated movie has no real motion. The integration tests use deterministic vehicle boxes over rendered lane lines. None measures driving accuracy. Use fresh run directories and fresh manifest names. Only test fixtures belong under data/synthetic.

The example filenames and track IDs below are placeholders. Use your own local paths and track IDs. The optional regression recordings in `data/fixtures/` are private and excluded from Git. Their tests skip when absent.

## Analyze a single recording

```sh
python -m dashcam analyze --input data/raw/example.mp4 --out runs/review
```

Choose a new output directory. The command inspects one recording and enables lane changes in its own saved config. It leaves the baseline and originals unchanged. Use `--no-ocr` to skip plate recognition. If Tesseract is missing, the report records that OCR was skipped. Videos can still show plates and people. Add `--masks` only after installing the optional segmentation packages and local weights.

Start with `report.md` or read `summary.json` for a time-ordered list and relative evidence paths. A candidate warrants review. A manual check has incomplete or ambiguous evidence. An observation such as flashing amber provides context. Events can overlap. These labels describe evidence, not legal findings or calibrated probabilities.

The baseline replay handles centerlines and lane changes. A second, higher-resolution pass shares 10 Hz tracks between pedestrians, car crossings, signals, turns and OCR. The two white-line rules share a native-frame detection pass. Signal analysis uses native frames around car crossings and for tracks with possible repeated amber in the sampled view. That sampled check is deliberately loose, so a signal report can contain zero accepted pulses. Direct rear OCR votes determine the plate candidate. Angled readings are shown separately. Only reuse `tracks.jsonl` with the original recording and matching car tools. IDs from other passes are independent.

For long drives the full workflow can be slow and generate large local reports. Use the individual workflows below for selected checks, independent labeling or evaluation.

### Experimental lane preview

Add `--lanes` to `analyze` to create `lanes/report.md` from the shared 10 Hz tracks in a second decoding pass. For an existing analysis, replay just the lane detector into a new folder.

```sh
python -m dashcam lanes --input data/raw/example.mp4 --analysis runs/review --out runs/lane-preview
```

The standalone command checks the recording hash and every track timestamp. Omitting `--analysis` shows paint only. It skips object masking, lanes and vehicle assignment. Objects can then obscure or imitate paint. Neither mode changes alerts.

Open `report.md` for the annotated `preview.mp4` and frame counts in `coverage.json`. The preview plays at ten samples per second even across gaps. Use `time_s` in `lanes.jsonl` for source time. Points are fractions of upright image width and height from the top left. Boundary IDs are local to the preview. Lane IDs combine the left and right boundary IDs. The keys in `vehicle_lanes` refer to shared track IDs.

- Lanes need a horizon. Cars of similar size look narrower in proportion to their distance below it, so pairs of cars in the same frame give an estimate for the whole recording. A pair needs a width ratio over 1.6. The estimate needs 30 pairs from at least three different combinations of tracks, with an interquartile range of at most 6% of image height. Otherwise the preview shows paint without lanes and the report says so. This assumes a fairly flat road and a fixed camera. The gray line in the preview shows the estimate, which `coverage.json` stores under `view`.
- The detector searches from 3% below the horizon (48% of image height without an estimate) to 94% at 960 × 540. It samples every second row, compensates white paint for pavement color and fits straight lines to bright runs 2–36 pixels wide. A fit needs 14 rows spanning at least 8.5% of image height. Pairing needs two distinct centers in at least 12 common rows spanning 9% of image height.
- Overlay strokes show fitted spans, including gaps. Letters describe stripes from left to right. S requires one substantial run with at least 85% coverage across 18% or more of image height. D requires two runs of at least six samples with at least 16 pixels between their endpoints and no tracked obstruction in the gap. A question mark means insufficient evidence. Shadows, worn paint and short visible sections of dashes can mislead these tests.
- A repeated fit (`confirmed`) needs matching color and stripe count within 0.30 seconds. Matching allows less than 4.5% of image width in residual horizontal displacement after estimated background motion. Sample gaps over 0.25 seconds reset tracking. Hidden boundaries are omitted from the current paint records. Repeated patterns can suggest same-direction (white) or opposing (yellow) traffic for a single dashed stripe or a pair containing a solid stripe. A single solid white line leaves the road edge unresolved. These hints cannot determine passing restrictions, turning paths or lane use.
- Blue polygons show where two repeated fits overlap and form a plausible lane. The fits must meet within 6% of image height of the horizon and be 1.3–2.5 car widths apart. The shared vertical span must reach 8% of image height. A mark between them is ignored only if it misses their meeting point by over 8% of image width, since a real divider would share it. Green dots show car, truck or bus box bottom centers inside exactly one polygon, more than 8% of its local width from either side. Other assignments are null.
- Pink polygons and a `~` label indicate a projection from the last two-sided fit. A visible side must overlap the old span by at least 4% of image height. Horizontal displacements at the visible endpoints must agree within 2.5% of image width. Their median must be within 2.5% of accumulated background motion and at most 8% of image width. A competing stripe within the span, loss of both sides or a timestamp reset cancels the projection. A missing boundary from a recent lane blocks merging across its projected position for up to 0.30 seconds. Longer gaps can still cause merged lanes.
- Projections expire 0.30 seconds after the original fit. They never refresh one another or add paint evidence. In `lanes.jsonl`, check `estimated`, `age_s` and `missing_ids` on the lane referenced by each assignment. Both IDs may remain visible when the shared span shrinks. The assignment margin doubles to 16% for projections. The `estimated` and `estimated_assignments` frame counts in `coverage.json` are included in the lane and assignment totals.

Curves, intersections, parked vehicles and incomplete markings can leave very little usable coverage. A changed lane ID alone cannot establish a maneuver.

#### Optional driving model

[openpilot](https://github.com/commaai/openpilot) publishes a driving model that estimates four lane lines around the camera car, including through gaps, curves and other vehicles. It runs locally on the CPU. Install it once with an internet connection. Runtime never downloads it and checks the pinned checksum before loading.

```sh
python -m pip install -r requirements-lanes.txt
curl -fL https://media.githubusercontent.com/media/commaai/openpilot/9fc00bcbbebb80f442c6e84a67ac8b4d1ef2b3c5/openpilot/selfdrive/modeld/models/driving_supercombo.onnx -o weights/driving_supercombo.onnx
shasum -a 256 weights/driving_supercombo.onnx
```

Expect 69,699,274 bytes and SHA-256 `586696c9557db8523c1bf47d21e6dcb6bfd7a6076eab39e550dbaa21cf80840c`. The openpilot repository uses the MIT license. It does not describe the training data, so check the terms separately before redistributing the file. This project only links to it.

Use `--lanes model` with `analyze`, or replay the lane step alone.

```sh
python -m dashcam lanes --source model --input data/raw/example.mp4 --analysis runs/review --out runs/lane-model
```

- **Aim** — The model needs to know where the camera points. The command finds the direction of travel during steady driving above about 4 m/s with under 2 degrees of yaw per second, re-aims and repeats until the result settles within 1% of the image. A pass uses up to 400 samples at 20 Hz and needs at least 40. If the recording cannot support this, the report says lane detection was off. The gray line shows the resulting horizon. The focal length is assumed to be 0.65 of image width (about 75 degrees across). Speeds and distances depend on that assumption and are not measurements.
- **Lines** — Only lines above 50% model confidence appear, and only where the model's own position spread is under 0.5 m. A lane needs two neighboring lines 2.2–4.8 m apart. The names `own lane`, `left lane` and `right lane` are relative to the camera car, so they change when it changes lanes. Vehicles are placed by the bottom center of their box, more than 8% of lane width from either line.
- **Paint** — The model does not report color or pattern. Those come from visible paint within 0.3 m of each line. Color and stripe count need five readings in the last second with 70% agreement. S requires paint on 85% of visible rows. D requires movement, paint on 25–65% of visible rows and alternation on 70% of the rows, because dashes slide toward the camera while worn paint does not. Everything else is `?`. A line without a color was inferred by the model and may have no paint at all.
- **Limits** — Confidence is not accuracy. Turning, stopping, wide lenses, unusual mounts and roads unlike the training data can all mislead the model. Nothing here changes alerts or establishes a violation.

### Screening long drives

`screen` runs one light pass and saves clips around moments that may deserve a full analysis. It is a first step toward a small in-car recorder. It decides what to keep and never what happened.

```sh
python -m dashcam screen --input data/raw/example.mp4 --out runs/screen
```

`screen.json` lists each clip with its checksum, times and reasons. Clips copy the original picture without re-encoding or audio, starting at the last keyframe before the requested time. Each trigger keeps 6 seconds before and 4 after, and overlapping intervals merge.

- **sideways** — A vehicle moved by at least its own width across the view within 3 seconds, with paint within half its width of its middle in three samples. Its width may change by at most 1.5 times in between, because passing a parked or oncoming vehicle reveals its side and looks like sideways movement. Turning of the camera car is removed using the distant background. Boxes cut off by the frame edge are skipped.
- **on a line** — Paint stayed within a quarter of the vehicle's width of its middle in at least 70% of the samples of one second.
- **near a person** — A vehicle and a person touch the road at a similar depth, within 1.5 times the person's height, in three samples within 0.55 seconds. They also have to move relative to each other by at least half the person's height per second, which leaves out most people standing at parked vehicles. A person mostly on a motorcycle counts as a rider.
- **drives past a person** — The camera car has stopped or nearly stopped. The lower edge of another vehicle was level with a person's feet, within about 3 m to the side, and is clearly beyond them within 2.5 seconds. A vehicle that passes behind somebody walking away from its path does not count.

The movement of the distant background shows whether the camera car moves. While it stands still, only **drives past a person** and **on a line** apply, and the second only to vehicles that are moving themselves. A sideways movement or a quick crossing in front of a waiting camera car is therefore not kept. The first three triggers ignore a vehicle that the camera car drives toward at over 5 m/s, which is usually parked or oncoming. Speeds and distances assume a vehicle 1.8 m wide, a person 1.7 m tall and a typical lens, so they are rough. A real violation by a parked vehicle is not kept.

The detector looks at a band of the frame from 20% to 97% of its height. Mount the camera so that the horizon is near the middle.

The ten development recordings contain 13 expected events. Six more come from ordinary drives, all vehicles that failed to yield while the camera car stood still. The table uses the NCNN detector. The last two columns come from one 11-minute city drive in which its driver saw no violation, so all of that footage is unwanted.

| Samples per second | Events | Kept, minutes 1–6 | Kept, minutes 7–11 |
| ---: | ---: | ---: | ---: |
| 10 | 19 of 19 | 21% | 33% |
| 8 | 19 of 19 | 17% | 35% |
| 7 | 17 to 19 of 19 | 20% | 35% |

At 7 samples per second the result depends on which frames are sampled. The rules were adjusted on all of this footage and on eight busier city drives, of which they keep 46%. One 45-minute city drive was only used to test the finished rules. They keep 50% of it, compared with 72% before. The event counts are optimistic, because no violation was held back.

### Recording and screening live

`live` records continuously and keeps only the clips around triggers. It uses the Raspberry Pi camera, or plays a local video at normal speed through the same path. No camera has been tested yet.

Convert the detector once during connected setup. The converted folder can be copied to another computer, which then only needs the `ncnn` package. On a Raspberry Pi, also install `libturbojpeg0`.

```sh
python -m pip install -r requirements-ncnn.txt
python -m tools.convert_ncnn
python -m dashcam live --input data/raw/example.mp4 --out runs/live --weights weights/yolo26n_ncnn_model
```

Leave out `--input` to use the camera. Ctrl-C or a normal termination signal saves the open clip before exiting. A sudden loss of power loses the clip in progress, at most about 30 seconds of video.

- Video is recorded at 1080p without audio as separate JPEG pictures, at roughly 50 to 70 Mbit/s. H.264 would take more than two of the four cores of a Raspberry Pi 5, which has no video encoder. Without libjpeg-turbo, FFmpeg writes the pictures and needs more time.
- `python -m dashcam compress runs/live` converts the saved clips to H.264 afterwards, for example at home. It checks the frame count and keeps the checksum of the original.
- Detection uses 960-pixel-wide frames. If it falls behind, it skips samples and recording continues.
- Recent segments stay in memory when `/tmp` is a memory file system, to spare the memory card.
- Clips longer than 30 seconds continue in the next file, with up to two segments repeated. Footage without triggers is deleted after about 8 seconds.
- Clips are not saved when less than 1 GB of storage remains. Existing clips are never deleted.
- Each clip has a JSON file with its checksum, time and triggers. `started_at` comes from the system clock, and `clock` says what vouches for it. `network` means that the time was synchronized since startup. `hardware` means that the clock chip kept running while the power was off, which needs the Raspberry Pi clock battery. Do not rely on the time of a clip marked `unverified`.
- `live.json` is updated every minute and reports `checked_per_second`, the work per sample in milliseconds and the highest processor temperature where available. Aim for at least 9 checked samples per second. `ended` stays `false` if the power was cut.

A Raspberry Pi 5 with 8 GB of memory and a fan checked 8.9 samples per second for eight minutes at 1080p and 30 frames per second, indoors. It reached 75°C and did not slow down. Raw frames from memory stood in for a camera. Update the bootloader first with `sudo rpi-eeprom-update -a` and restart. The version from September 2024 allowed only 6.4 samples per second.

Detections differ slightly between processors. Scored with its own detections, the Raspberry Pi caught 13 of the 13 development events at 9 and 10 samples per second, and 12 at 8.

### Starting with the Raspberry Pi

With `--drives` instead of `--out`, each start gets its own subfolder. The recorder first finishes or removes files that a power cut left incomplete. Complete clips are never deleted, so copy them elsewhere before the card is full.

`python -m tools.recorder_service` prints a systemd service for this checkout and changes nothing. Review it, then install it on the Raspberry Pi:

```sh
python -m tools.recorder_service | sudo tee /etc/systemd/system/dashcam.service
sudo systemctl daemon-reload
sudo systemctl enable --now dashcam
```

To record to an external disk, mount it with `nofail` in `/etc/fstab`, create a folder on it and list that folder first:

```sh
python -m tools.recorder_service --drives /mnt/clips/drives runs/drives
```

Folders are tried in order. A folder that is missing, full or not writable is skipped, and only the last one is created. If saving fails during a drive, the same clip and all later ones go to the next folder, in a subfolder of the same name. `storage_problems` in `live.json` says why. Keep the mount point itself writable only by root, so that nothing is saved there while the disk is missing.

The service records from the camera into the first usable folder, has no network access and restarts three seconds after any failure. A camera that delivers nothing for 15 seconds counts as a failure, and so does a recorder that stops responding for a minute. `systemctl status dashcam` shows whether it is running, and `sudo systemctl stop dashcam` saves the open clip and stops it.

On a Raspberry Pi 5 with raw frames in place of a camera, recording started about 11 seconds after Linux began to boot. It resumed after a frozen or ended camera program, a killed or hung recorder, forced restarts and real power cuts while recording, on the memory card and on a USB SSD. All clips saved by then matched their checksums. When the SSD was disconnected while recording, the next clip continued on the memory card without missing video. One recording ran for 4.7 hours at 9.8 checks per second, up to 60 °C. No camera has been tested.

### What needs a review

The report of `analyze` starts with **To review**. Repeated entries of one kind for the same vehicle within 1.5 seconds share a line. **Lane changes** follow in a list of their own, and entries with a plain explanation come under **Set aside**, with the reason. The full timeline lists everything, and nothing is deleted.

A lane change is usually legal, and this check knows neither the turn signal nor the line type. It stays under **To review** when another check flags the same vehicle within 1.5 seconds, such as a missing signal or a double line. Otherwise it goes to the list, together with amber flashes from that vehicle unless they support another finding. The list does not mean that the vehicle signaled.

- **Driving past.** The camera car moves and the vehicle comes closer at over 6 m/s, which usually means it is parked or oncoming. This applies to checks of a vehicle's place on the road. Pedestrian and wrong-side checks are never set aside.
- **Both standing still.** The vehicle and the camera car do not move during the entry, for example at a light. A vehicle that waits on a line is set aside too.
- **No line under the vehicle.** A lane change needs paint within a quarter of the vehicle's width of its middle in three samples within 0.55 seconds. The camera car may have changed lanes instead.
- **No line beside the vehicle.** A right turn cannot be judged without a lane line.
- **Signal only.** Amber flashes count as support for another finding about the same vehicle.

In `summary.json`, each such item has an `aside` reason, and `episodes` lists the grouped entries by their index in `items`. Speeds assume a vehicle 1.8 m wide and a typical lens. An entry stays under **To review** when movement cannot be measured.

`regress` accepts an expected event only if it is still up for review.

### Vehicle reports

`analyze` links each matched vehicle to a page under `vehicles/`. A label such as `V4.2` means a group starting at the second segment of shared track 4 in this recording. Labels cannot identify vehicles across recordings. In `summary.json`, each vehicle lists its recording-relative interval, report path and zero-based indices into `items`. Each item retains the detector, status and evidence. A null `vehicle_id` leaves the item unassigned. Grouping adds no alerts and does not infer that a flash belongs to a particular maneuver.

Vehicle pages group observations by evidence file in order of first appearance. One video may cover different markings, maneuvers or time windows. Each stays visible under the shared link. Repeated entries with the same file, detector and detector track, kind, time range, status and detail appear once with a count. The recording timeline retains every original entry. For each vehicle, `evidence_groups[].observations` lists the original timeline indices for each displayed observation.

Car, angled crossing and full-frame pedestrian checks use the same 10 Hz tracks. A missing sample, a time step over 0.16 s or intersection over union below 0.30 between successive boxes starts a new segment. A car, truck or bus classification can change within a segment. Motorcycle identity is outside this check.

A report can link consecutive segments of one shared track across one missed sample. The following checks must all pass.

- Three consecutive observations on each side support the motion estimate. The missed sample must have no detection for this ID, including excluded classes. The two timestamp steps must each be at most 0.16 s and total at most 0.25 s.
- The boxes before and after the gap have intersection over union (IoU) of at least 0.60. No other eligible vehicle at either endpoint or the intervening sample overlaps either endpoint by 0.30 IoU or more.
- A constant-velocity estimate of all four box coordinates, using the outer two of each set of three observations, reaches at least 0.45 IoU with the opposite endpoint in both directions. This projection only tests motion consistency. No missing box, plate vote or lamp observation is filled in.

Other passes use upright source coordinates and presentation timestamps. Replay boxes are normalized. Matching uses the nearest sample on either side of the event within 0.15 s, plus samples during the event. Native tire observations and crop boxes use pixels. The matcher interpolates only within a continuous shared segment. It requires at least two samples spanning 0.06 s. The group must cover the event and samples must reach within 0.16 s of both ends.

A detector interruption over 0.16 s and up to 0.50 s can be matched when there are two consecutive samples on each side, at least 0.60 endpoint IoU, and the same shared group provides support. The check rejects a competing shared vehicle overlapping that group by at least 0.30 IoU during the gap. The vehicle report lists gaps in source seconds.

A second track can appear briefly over an existing vehicle. The matcher discounts it as a competitor only if it has a single segment of at least three samples spanning at most 0.50 s and overlaps exactly one enclosing track by at least 0.90 IoU throughout. That longer segment must be observed before and after. The incoming box must match both at 0.60 IoU or better. This does not combine their OCR or signal histories.

At every sample after duplicate filtering the best box must have intersection over union of at least 0.60 and lead any runner-up by at least 0.15. Its identity must stay consistent. The relative center offset may drift by at most 20% of the shared box width or height on each axis from the first comparison. Competing tracks from the same pass at overlapping times remain unassigned. A single clear straddling frame still qualifies for review.

An unassigned timeline entry includes a reason. The item's `association` object in `summary.json` describes the match or the first failed check. When comparing boxes, `samples` counts the available observations. `min_iou` and `min_margin` give the lowest overlap and smallest lead evaluated up to that point, where available. `failed_at_s` identifies the source time of a failed sample. The audit also records accepted gaps in `shared_gaps_s` and `detector_gaps_s`, and counts discounted comparisons in `duplicate_samples` when applicable. These values describe geometry and do not measure confidence in a vehicle's identity.

These thresholds are exploratory. Occlusion and tracker swaps can split or misassign evidence. A vehicle page withholds the plate when a shared track splits or its recorded votes disagree. The recording report keeps the original track-level readings. Review the source before relying on any association.

### Checking vehicle identity

Keep the original reviewed run and prompted comparisons on the local machine. Each `review-*.json` under `data/labels/vehicle-identity/` records the original case folder in `run` (relative to the repository root), the recording's `source_sha256`, the question `same_vehicle`, a `same_vehicle` answer (true, false or null for unsure) and at least two `anchors`. Each anchor includes the original zero-based `item_index`, source `time_s` and upright pixel `box_xyxy_px` as left, top, right and bottom coordinates.

After running the local regression into a new folder, compare its vehicle pages with those answers.

```sh
python -m dashcam.identity_review --run runs/trial --out runs/identity-check
```

The check finds a unique event by recording digest, detector, kind and exact start and end seconds. A changed or ambiguous event, unassigned entry or missing anchor stays unresolved. The group's shared box must overlap each reviewed box by at least 0.60 IoU at its timestamp. The check compares group membership within the new recording only. An unanswered comparison is skipped. Exit code 1 indicates disagreement and 2 indicates an input or output error. Inspect unresolved counts even with exit code 0.

These prompted comparisons can overlap and may use several frames from one event. They test consistency with local review decisions. Independently labeled drives are needed to measure tracking accuracy.

## Review a drive

1. Inspect a file or directory. The default is data/raw. Inspection hashes each recording and decodes the video to check presentation timestamps and corruption. Read any error rows before proceeding.

```sh
python -m dashcam inspect --input "/local/path to recordings" --out data/manifest.json
```

2. Assign entire trips before tuning. Each file starts as a separate development drive. In the JSON, set split to dev or holdout. Keep at least one whole trip untouched if possible. For consecutive files, confirm continuity from original timestamps and the end/start images. Give them the same drive, an offset in seconds equal to the sum of prior durations, and verified_continuous set to true after the first segment. Unverified joins, differing dimensions or rotation, duplicate sources and conflicting splits are rejected. Keep gaps separate and assign the same split to all parts of that trip. With one trip, use separate continuous blocks divided by more than 15 seconds and longer than any extended clip, label findings exploratory and confirm on another trip.

3. Label continuous footage before looking at predictions. Include negative stretches and aim for 30 varied minutes when available. Note lighting, rain, bends, dense scooter traffic, merges, shadows, occlusions and missing conditions in local notes.

```sh
python -m dashcam label --manifest data/manifest.json --split dev --out data/labels
```

Space toggles play. Comma steps back up to 31 frames, period advances. Pause on the frame where the bottom center of another vehicle crosses a discernible boundary into an adjacent lane. Select 1 car, 2 motorcycle/scooter, 3 bus or 4 truck. Click inside the vehicle near its bottom center, then press L or R for the landing direction from the driver's perspective. Toggle A before marking an ambiguous merge, prolonged straddle or obscured crossing. Exclude the camera car. U removes the last label for the current video. V confirms the continuous interval through this frame, including uneventful footage. Press V at the last frame to continue. Q exits. Resume starts after the last V, so confirm completed work before quitting. Labels persist immediately. Check existing marks if replaying an unfinished interval. CSV times are file-relative and anchors use normalized upright coordinates.

4. Smoke-test the first minute per drive. Check the overlay, then process all development recordings. Freeze the config before repeating with holdout and a different output folder.

```sh
python -m dashcam replay --manifest data/manifest.json --split dev --seconds 60 --overlay 0 60 --out runs/first-minute
python -m dashcam replay --manifest data/manifest.json --split dev --config configs/baseline.yaml --out runs/dev
python -m dashcam evaluate --run runs/dev --labels data/labels
```

## Interpretation

Replay uses local YOLO26n CPU at 640 pixels with letterboxing, ByteTrack including low-score association, and a 10 Hz presentation-time grid. OpenCV estimates two straight ego-lane boundaries using median Hough fits and background optical flow. A track must establish its side for 0.4 s and settle beyond a 0.08 lane-width deadband. The trigger is interpolated between samples. Camera motion and lost geometry can produce uncertain candidates. This baseline can miss changes farther away, outside the two boundaries, on curves, in intersections, during track loss or with worn paint. Inspect overlays and tune the road ROI on dev only.

Each run contains the input manifest, config, package versions, model digest, events.jsonl, local queue.json, report.md and metrics.json. Event times and overlay ranges are drive-relative. Clean clips preserve source cadence through FFmpeg trimming and H.264 re-encoding without audio. Overlaps share media. Requested context runs from 10 seconds before crossing to 5 seconds after settlement, clipped at gaps or source limits. Debug video is sampled separately. Byte savings depend on source encoding and audio. Prefer merged duration savings when encodings differ. Partial runs omit byte savings. Peak memory is for the Python process.

Evaluation writes evaluation.json, evaluation.md and review.html. Open review.html locally for timed links to false positives and misses. Only explicitly reviewed intervals count. Clean and uncertain-inclusive scores match direction, class, time within one second and anchor inside the nearest sampled box within 210 ms. Check identity ties manually. Extra triggers count as false positives. Motorcycle counts include scooters. Coverage checks the available 10 s before and 5 s after each independent label. Undefined metrics are null. Treat fewer than 30 observable events as a pilot. The 90% clean recall target needs independent validation with the reported Wilson interval.

## ARM64 follow-up

On 64-bit Linux with Python 3.11, install python3-venv, ffmpeg, libgl1 and libglib2.0-0, create the venv and try the lock above. It was resolved on macOS. If ARM wheels differ, resolve ultralytics, torch, torchvision, lap, av, numpy, opencv-python, pyyaml and pytest in a separate venv and freeze a platform lock. Verify the same weight digest with sha256sum. On the Pi, use local copies of the same dev files, update manifest paths and run the CPU reference first.

```sh
for hz in 5 8 10; do
  sed "s/^hz: .*/hz: $hz/" configs/baseline.yaml > "data/pi-$hz.yaml"
  python -m dashcam replay --config "data/pi-$hz.yaml" --out "runs/pi-$hz"
  python -m dashcam evaluate --run "runs/pi-$hz" --labels data/labels
done
```

Pi hardware, NCNN FP16 parity, live recording, thermal behavior and recording loss remain untested. Compare identical drives and labels before selecting a backend. Run a two-hour 1080p30 capture test separately with a bounded analysis queue. Measure recording loss separately from skipped samples, targeting under 0.1% recording loss, at least 8 analyzed FPS, no throttling and zero outbound transfers.


## Double yellow markings

The baseline searches the road band for two distinct yellow stripes with a visible gap, comparable widths and consistent perspective. It highlights the strongest supported pair after three consecutive compatible samples. A missing pair resets confirmation. This runs independently of the lane-change trigger, even when the ordinary lane fit fails. It does not determine whether a vehicle crossed the lines or was driving against traffic.

Use the replay command with --overlay 0 60 to draw both stripes and a DOUBLE YELLOW label during the first minute. Each positive sample in double-yellow.jsonl includes drive time (time_s), file time (source_s), and left and right stripe endpoints in normalized upright image coordinates. The count is in metrics.json under counts.double_yellow_samples. Older configurations without double_yellow leave this feature disabled.

Tune double_yellow in configs/baseline.yaml on development drives only. Hue uses OpenCV's 0–179 scale. min_span is the minimum vertical fraction of image height. The straight-line fit can miss sharp curves, faded paint and occlusions. Similar yellow patterns can cause false positives. Confirm against independently marked intervals before drawing accuracy conclusions.

## Centerline review

The centerline rules assume an unmirrored forward-facing camera, right-hand traffic and a double yellow divider separating opposing travel. Set centerline.enabled to false for other views. Run replay with --overlay 0 60 to see the first minute. An orange outline highlights an active review candidate. Check report.md and centerline-review.json for timestamps, track IDs and the merged clean clip. These observations remain separate from events.jsonl and lane-change scoring. The queue includes clips from both detectors.

- double_yellow_crossing requires a tracked bottom center to move from beyond one stripe to beyond the other, with stable observations on both sides. No crossing is inferred outside the visible paint span.
- wrong_way compares changes in vehicle height and vertical motion against nearby background flow. The trigger can use a short extension of the stripe fit above visible paint, marked projected. A layout_uncertain flag means nearby tracks on both sides contradict the assumed traffic layout. Check camera orientation and the road before interpreting any such result.

For wrong_way, crossing_s and settled_s delimit the observation window, not an observed crossing. Times are drive-relative, source_s is file-relative. Candidates are unverified and can miss maneuvers during occlusion, track loss or missing paint. No legal determination is made.


### Partial crossing review

When the divider becomes visible under a vehicle, the initial side can be unknown. The optional partial_crossing check uses a wider vertical search and requires the box to overlap both stripes on multiple samples, then clear the paint consistently. The extended and standard stripe fits must agree in their shared region before clearance counts. A possible_double_yellow_crossing records the first overlap and later clearance. The exact crossing instant and tire positions are unknown. This review signal is weaker than a tracked change of side. It uses no plate data.

### Sustained wrong-side travel

With wrong_side.enabled, a vehicle already left of the double yellow divider can trigger review without an observed crossing. The bottom center must clear the left stripe by a safety margin for at least one second, with at least three direct measurements. The detector looks for a receding vehicle or one keeping pace while the road moves toward the camera. An approaching car on the left is normally opposing traffic. The existing approaching-on-right alert stays separate.

The orange outline starts at confirmed_s. Dashed orange lines show the estimated extension of the observed paint. In centerline-review.json, wrong_side uses crossing_s for the first supported side observation and settled_s for the last one. Neither implies an exact crossing or return time. The duration includes short tolerated gaps. Missing paint, sustained loss of motion evidence, a change of side or a lost track ends the episode. Check direct_samples, projected_samples and layout_uncertain during review. This assumes unmirrored forward-facing footage and right-hand traffic. Camera turns, grade changes, occlusion and unusual road layouts can give misleading results.

### Parked cars on the right

A nearby stationary vehicle can grow rapidly as the camera approaches. The right-side approach rule checks each step against the larger of the 75th percentile of nearby vertical flow and the median with a configurable margin. It requires consistent excess motion across the window and skips edge-clipped boxes. This can miss slow approaches or vehicles with limited background texture. Owner labels stay in data/labels and are never read during replay.

### Double white line wheel review

Run from the project root with a fresh output directory and a local video showing double white paint.

```sh
sandbox-exec -p '(version 1)(allow default)(deny network*)' .venv/bin/python -m dashcam wheel --input data/fixtures/double-white.mp4 --out runs/white-check
```

This Mac command scans every frame with local model weights. It checks each tracked car for a tire-shaped dark region near the road and fits a pair of bright stripes below it. A candidate requires estimated overlap with either stripe on three samples from the same track, wheel and stripe, at most 0.10 s apart. No maneuver is required. Left and right refer to the image.

Open report.md for intervals and wheel.json for source timestamps and pixel measurements. When candidates exist, wheel-review.mp4 shows selected frames with pauses. Compare the clean crop with the magenta tire estimate, cyan stripe centers and dashed amber projections. The gap is measured vertically in source pixels. The projection is limited to 16 pixels or 5.5% of car width, whichever is smaller.

This profile assumes double white markings. Shadows can resemble tires and bright road features can resemble paint. The detector cannot establish continuous solid paint or physical contact under an occlusion. Use the original recording for verification.

### Single-frame straddling review

Use this mode for a rear view when the evidence is both stripes between the wheels. One frame qualifies independently of tire contact, tracking history or a lane change.

```sh
sandbox-exec -p '(version 1)(allow default)(deny network*)' .venv/bin/python -m dashcam wheel --between --input data/fixtures/double-white.mp4 --out runs/straddle-check
```

The detector searches for two separated dark wheel edges within the same car. Both fitted stripes must fit inside the estimated inner wheel boundaries at road level. Pink boxes show the wheel estimates. Cyan marks visible stripe segments and amber dashes show any projection through shadow. The projection limit is 8.5% of vehicle width. Wide side views are filtered using box proportions. These heuristics can miss oblique cars or misread shadows and road symbols.

The detector checks the fitted stripe centers against the original grayscale image. On at least 75% of the visible rows, both centers must be at least 22 levels brighter on a 0–255 scale than the midpoint and both outer pavement samples. The outer samples are half the center spacing beyond each stripe. This rejects bright edges of a single broad marking. Glare, faded paint or obscured pavement can hide a real pair.

Review individual PNG files via report.md or play straddle.mp4 for paused close-ups. Each observation in straddle.json describes one car in one frame. Multiple observations can represent the same event.

### Candidate grouping and regression check

The between-wheels report groups boxes with at least 50% intersection over union and at most wheel.max_gap seconds between observations (0.10 by default). One detection is sufficient. The selected frame maximizes estimated stripe clearance from the wheels in pixels multiplied by the visible fraction of the fitted stripe length along the image height. Ties favor the earliest observation. This is a geometry heuristic. All samples remain available for review.

Run the local regression from the project root with the installed weights and FFmpeg.

```sh
sandbox-exec -p '(version 1)(allow default)(deny network*)' .venv/bin/python -m pytest -q tests/test_straddle.py
```

The full video test checks the SHA-256 of data/fixtures/double-white.mp4 and expects one candidate with 11 observations beginning at frame 149 (4.967 s). It skips if the local file is absent. Video, weights and review outputs stay outside Git.

### Pedestrian visibility review

Run from the project root on a local forward-facing recording, choosing a fresh output folder.

```sh
sandbox-exec -p '(version 1)(allow default)(deny network*)' .venv/bin/python -m dashcam.pedestrian --input data/fixtures/pedestrian.mp4 --out runs/crosswalk-test
```

At 10 Hz the reviewer looks for a person who disappears briefly and a similar person who appears nearby beside four regularly spaced bright bars. The same tracked vehicle must move across the estimated position during the gap. Check report.md and review.json. Half-speed clips show a clean road view above the marked crop. Green indicates person detections, orange a vehicle and cyan possible crossing paint. The gap has no inferred person box.

For distant pedestrians, the analyzer also checks a central crop at 1280 input size when a tracked vehicle in the middle half of the image spans 3–20% of its width. This adds CPU time and uses the existing local model. The crop covers 35–80% of image height. The check requires three person detections on each side of a 0.6–2.5 second gap. Apparent walking speed must be 0.35–1.5 person heights per second, with consistent direction at both ends.

A vehicle must move in the opposite direction by at least one person height. Its successive boxes must overlap by at least 50% intersection over union, with no missing samples or time jumps over 160 ms. The box must cover the estimated position in at least 75% of intervening samples. The arrow shows the estimated walking direction in the image while the person is visible. It does not estimate where the person is facing. Camera motion can affect this estimate.

The timeline records a visibility gap as an observation when the vehicle box is entirely behind the pedestrian in the estimated walking direction for both samples immediately after reappearance and the horizontal gap grows. Missing, overlapping or closing boxes leave the gap for manual review. The gap cannot establish clearance or a marked crossing. Any separate stripe measurements made while the pedestrian was visible remain available.

This experimental rule can miss continuously visible pedestrians, faded paint, track changes and long occlusions. Different people can be associated incorrectly. Camera motion and perspective affect apparent separation. Review the original video before interpreting the result. The tool does not measure real-world distance or establish a legal violation.

### Three-stripe proximity screening

The pedestrian command also reviews continuously visible pairs. It estimates walking direction from lateral movement relative to repeated paint. For a linked visibility gap, later movement may supply direction for an earlier visible sample. The report identifies that inference. No gap is measured while the pedestrian is hidden.

The screen uses the pedestrian box bottom midpoint and the nearest vehicle box edge in the walking direction. Both bottom positions must be near the observed crossing band. Four local paint bars give three center-to-center spacings. Their median defines one interval. A red ruler shows three intervals. The closest eligible sample is saved automatically. Under two intervals is high priority, two to under three is review, and three or more produces no proximity alert. A visibility gap alone can still be reported separately.

These image estimates depend on camera angle and bounding boxes. They cannot verify actual bumper entry, a stop, physical distance or a legal violation. Reports require human review.

### Pedestrian regression checks

```sh
sandbox-exec -p '(version 1)(allow default)(deny network*)' .venv/bin/python -m pytest -q tests/test_pedestrian.py tests/test_stripe_gap.py tests/test_pedestrian_video.py
```

The video regression uses the checksum of the local pedestrian clip and skips if it is absent. It runs the full command and checks one candidate, the 5.80 s still, the approximate 1.37 interval estimate, the visibility gap and the replay.

Synthetic tracks test both walking directions, stops, vehicles passing behind and separation of at least three stripe intervals. A box that stays at the approach edge for five samples with stable paint and vehicle coordinates is excluded from proximity alerts. This narrow filter can miss slow movement and does not establish a full stop in a moving camera view. Negative cases still need validation on labeled recordings.

### Angled and partially obscured markings

When the standard horizontal scan fails, the pedestrian reviewer samples 14 orientations around the feet, using local brightness percentiles. It masks detected objects and requires four regular bars across multiple adjacent scan lines. For angled markings the distance and ruler follow the estimated crossing axis.

Short gaps can use optical flow for up to 0.4 seconds on the same pedestrian track. The fit must agree in both directions and at least two bars must remain visible. Dashed pink segments are inferred. Only independently detected bars contribute to the walking direction. The closest estimate from directly observed or adaptive markings takes precedence over tracked estimates. Tracked measurements are always marked for review.

A zero count can indicate that the camera angle, occlusion or illumination prevented a measurement. For a full diagnostic replay, use the exact source and run folder from a completed pedestrian review.

```sh
sandbox-exec -p '(version 1)(allow default)(deny network*)' .venv/bin/python -m tools.pedestrian_review data/fixtures/pedestrian.mp4 runs/crosswalk-test --stills 5.8 6.0
```

The diagnostic replay shows track IDs. Source video and generated files stay local.

### Optional crosswalk segmentation

Run the pedestrian review first. Mask2Former can then show predicted crossing regions even if the geometry detector cannot count individual bars. It reads the same original file, checks its checksum against review.json and uses that run's person and vehicle tracks. It leaves the three-stripe results unchanged.

Install requirements-segmentation.txt in the project environment. Place config.json, preprocessor_config.json and model.safetensors from [the tested Mask2Former revision](https://huggingface.co/facebook/mask2former-swin-large-mapillary-vistas-semantic/tree/4772b6bf101d91f2534c106dc524d906aeb3c68a) under weights/mapillary. The loader verifies all three hashes. Review model licensing before distribution. Weights and recordings are excluded from Git.

Example for the completed pedestrian run, using a fresh output directory

```sh
sandbox-exec -p '(version 1)(allow default)(deny network*)' .venv/bin/python -m dashcam.crosswalk --input data/fixtures/pedestrian.mp4 --run runs/paint-pedestrian --out runs/crosswalk-mask-example --hz 2 --stills 5.8 6.1
```

Choose 1, 2, 5 or 10 Hz. The report includes separate stills for selected evidence times and requested timestamps that fall between replay samples. Use timestamps present in the 10 Hz source review. At 2 Hz short encounters may be missed.

The cyan mask uses the winning Lane Marking - Crosswalk class and excludes scores at or below 0.25 and components smaller than 24 output pixels. Scores are uncalibrated. Green and orange boxes mark track pairs whose estimated ground points are within two output cells per axis of the same component. The horizontal and vertical search limits are two person heights and one person height respectively. These are review heuristics. A shared region does not establish direction, stripe spacing, failure to stop or a traffic violation. P and V numbers are temporary track IDs.

The compact [SegFormer comparison model](https://huggingface.co/qubvel-hf/segformer-finetuned-sidewalk-10k-steps) missed the known pedestrian crossing in the initial evaluation. It is excluded from the review command.

### Crossing masks and stripe clearance

The crosswalk command now checks extra frames when the 10 Hz tracks show a plausible approach. It checks the pedestrian and vehicle against the same predicted crossing region. Walking direction is estimated from motion relative to the first stripe in units of local stripe spacing. The new check requires at least four independent paint observations, consistent direction and apparent vehicle movement relative to the paint. At most 0.35 stripe intervals of boundary uncertainty are allowed on a shared mask. The under-three threshold is unchanged. A mask alone cannot provide a distance.

Measurements based on tracked paint remain secondary when direct observations exist. Pair checks are in regions.json. Nearby pairs with insufficient evidence stay in manual review. The additional measurements are experimental. Changing perspective, mismatched stripe groups and box edges can bias the estimate. Synthetic negative tests cover apparent camera movement, stopping, passing behind and maintaining clearance. They do not establish performance on unlabeled drives.

### Vehicles passing a person while you wait

`dashcam analyze` runs this check automatically when the crosswalk model from the previous sections is installed. The coverage list in the report says so when it is not. The check covers only times when the camera car stands still for at least two seconds. An entry needs all of the following.

- The lower edge of the vehicle moves past the level of a person's feet, within 3 m to the side. Distances assume a person 1.7 m tall and are rough.
- The person is seen within half a second of that moment and is standing or walking toward the vehicle's path. A vehicle that passes behind somebody who has already crossed is left out.
- The person and the vehicle are both at a predicted crosswalk.
- A close-up of the person does not look like a rider. The tracker often misses the motorcycle under a rider.

Each entry is marked for manual review and links to a still in `waiting/`. The check does not read the traffic light, does not tell whether the driver stopped first and cannot see a crosswalk from the side. A child looks farther away than an adult, which makes the distance too large. An entry does not establish a violation.

### One report per recording

Pass completed runs for the same local input. The command checks the video digest and uses the current track and mask records. Keep the run directories in place for relative evidence links. Choose a fresh output directory each time.

```sh
sandbox-exec -p '(version 1)(allow default)(deny network*)' .venv/bin/python -m dashcam.summary --input data/fixtures/pedestrian.mp4 --pedestrian runs/paint-pedestrian --regions runs/join-pedestrian --out runs/combined-example
```

Include --lines for a centerline and lane replay, --straddle for wheel --between, or --wheel for tire overlap. Only the requested runs are summarized. A recording can have multiple signals for the same incident. report.md lists candidates separately from manual checks and summary.json contains the individual comparisons. The source crops use green for pedestrians, orange for vehicles, cyan for paint and red for a three-interval ruler.

### Rear car review on macOS

Use a unique track cache per clip. The first run generates it from the baseline weights at 10 Hz. Subsequent runs reuse the cache. Select the ByteTrack car ID for the vehicle under review. Tesseract and FFmpeg with libx264 must be available on PATH.

```sh
sandbox-exec -p '(version 1)(allow default)(deny network*)' .venv/bin/python -m tools.car_review data/raw/example-car.mp4 data/example-car-tracks.jsonl 2 runs/car-example-car
```

The reader assumes the newer [Taiwan private car format](https://zh.wikipedia.org/zh-tw/%E8%87%BA%E7%81%A3%E8%BB%8A%E8%BC%9B%E7%89%8C%E7%85%A7#%E7%8F%BE%E8%A1%8C%E4%B8%80%E8%88%AC%E8%99%9F%E7%89%8C%E6%A8%A3%E5%BC%8F%E4%B8%80%E8%A6%BD) with three letters and four digits. This checks the shape only. O and I in the suffix become 0 and 1. A candidate needs three distinct frames and a majority of frames with a formatted result. Conflicting passes abstain. Raw OCR stays in measurements.json. The lamp overlay estimates amber coverage in two fixed regions of a rear-facing car view. Review the road markings and signal visibility manually before drawing conclusions.

### Crossing and indicator review

After creating the car track cache, run the following locally with FFprobe and FFmpeg on PATH.

```sh
sandbox-exec -p '(version 1)(allow default)(deny network*)' .venv/bin/python -m tools.lane_review data/raw/example-car.mp4 data/example-car-tracks.jsonl 2 runs/car-example-car
```

Open `crossings.md` in the output directory. The detector fits bright markings below the car at 10 Hz. It follows the estimated intersection with the bottom of the box from one side to the other through the center. This estimates crossing time using the visible car box. It cannot distinguish every painted feature from a lane divider. Each clip includes up to two seconds before and one second after. Lamp color is measured on native frames with interpolated boxes. Missing boxes remain unscored. A small amber fraction alone cannot establish failure to signal.

Each event JSON stores geometry as time and a six-value fit (horizontal offset from vehicle center, dx/dy, paint width, nearest row distance, farthest row distance, supporting row count). All fit values except slope are divided by box width. Positive offset means paint to the right. Lamp rows contain time and left and right amber fractions.

### Turn signal screening

The lane review command also checks the indicator on the side of travel for the two seconds before each crossing and throughout it. Run it into a fresh output directory to compare with an earlier review. The panel shows mean intensity of the brightest 8% of pixels for luminance and red separately (0–255). The JSON field `t_left_right_amber_luma_red` contains seconds and two triples of amber fraction, bright luminance and bright red. Missing measurements are null. The `signal` field contains accepted blink centers on each side and phase summaries.

A pulse must rise and fall in amber area (2 percentage points), luminance (32 levels) or red (40 levels). Simultaneous brightening on both sides suppresses a pulse. At least three pulses with similar spacing (0.38–1.25 seconds and at most 30% variation between consecutive intervals) form a pattern. A gap over 1.25 seconds between blink centers or to the phase boundary marks partial activity. A measurement gap over 150 ms marks incomplete coverage. These are provisional screening settings. Missing pulses, synchronized braking, clipped highlights, a small car or a moving reflection can mislead the detector. Confirm signals visually. The tests use simulated lamps and do not establish accuracy on real vehicles.

### Oblique rear signal review

For a turn without a measured lane crossing, use the existing 10 Hz car track cache and a selected rear car ID. Example for the local positive sample:

```sh
sandbox-exec -p '(version 1)(allow default)(deny network*)' .venv/bin/python -m tools.signal_review data/raw/example-turn.mp4 data/example-turn-tracks.jsonl 169 runs/blink-example-turn
```

The wider search follows the densest amber patch across the car, including the center of the box in oblique views. It requires at least three similarly timed pulses near one another. The amber ellipse and timeline mark accepted pulses. Side estimation assumes a centered rear plate and requires consistent same-frame comparisons. Treat hazards, reflections, front views and offset plates as possible sources of error. Lane review also reports wide amber activity separately from the fixed lamp regions. A positive result alone cannot establish correct timing or lane choice.

### Right-turn approach review

Use the selected car's 10 Hz cache from the same recording and a new output path. Replace the example paths and ID with local values.

```sh
.venv/bin/python -m tools.right_turn_review data/raw/example.mp4 data/example-tracks.jsonl 2 runs/turn-example
```

Read `report.md` and the 10 Hz diagnostic replay together. Green shows the car. Orange marks the possible left divider of the outer lane. Cyan marks its possible right boundary. The second fit searches left of cyan for a sustained stripe that diverges toward the camera. The tool compares horizontal optical flow on the car with the upper background. It lists sustained rightward movements and assesses the first one (at least four samples above 2% of frame width per sample and 18% total), then searches the preceding five seconds of continuous tracking for narrow white paint. Projected separation uses car box widths at the bottom of the box. It is sensitive to perspective and vehicle angle.

The dashed orange segment projects the divider to the bottom of the vehicle box. The white cross marks the box center. Divide the signed horizontal distance from the divider by projected lane width to get the offset. Positive values point toward cyan. The box approximates the vehicle footprint and cannot locate individual wheels.

A trajectory review candidate requires the box to start fully left of the divider, overlap it and finish between both lines during the same movement interval. The margin is 5% of box width. At least three preceding samples and two final samples must support the starting and ending positions. Gaps over 160 ms or missing lane observations interrupt the trajectory. Never extrapolate a lane through an intersection to fill missing frames.

This is a manual review aid. Verify a visible lane divider, a usable same-direction traffic lane to its right, and the car's position at turn onset. An empty strip, crosswalk, shoulder, lateral camera motion or indicator activity cannot establish these conditions alone. Leave ambiguous cases unresolved. The tool does not classify traffic permissions or issue a violation.

## Angled crossings

The unified analyzer samples car, truck and bus tracks at 10 Hz. It fits shallow yellow pairs with vertical scans and steeper white pairs with horizontal scans. This experimental check covers lines rising toward the right of the image. A side view must exceed 1.8 times the vehicle height in width during the transition.

A candidate needs a pair moving from outside one edge of the vehicle box through its middle to beyond the other edge. Each paint sequence needs at least four samples. For white paint only, two sequences can trigger manual review when the pair enters the box and reappears near the opposite edge within three seconds. The fitted slopes must differ by less than 0.2 in horizontal pixels per vertical pixel and positions at a common height must agree within 3.5% of image width. Track gaps over 0.16 seconds break the sequence.

Open the timeline image for three annotated samples. Blue segments show the fitted stripes and the orange cross estimates their midpoint at the bottom of the green vehicle box. Matching JSON files under `oblique/` contain the measurements. No paint is drawn during gaps. Perspective, camera motion and nearby markings can mislead the estimate. Check the original recording for wheel contact.

## Local regression suite

From the repository root, create `data/regression.json` once. Keep it private with the recordings. Each case names one local video relative to the manifest. Use `shasum -a 256 data/raw/example.mp4` for the full source digest. Replace the placeholder in this fictional example.

```json
[
  {
    "name": "lane-example",
    "file": "raw/example.mp4",
    "sha256": "<64 lowercase hex digits>",
    "expected": [
      {"kind": "Double white crossing", "start": 4.0, "end": 5.0, "status": "manual"}
    ],
    "forbidden": [
      {"kind": "wrong_side", "start": 0, "end": 3.0}
    ],
    "exhaustive": ["Double white crossing"]
  }
]
```

Run the suite with `python -m dashcam regress`. The default is one analyzer at a time. Use `--jobs 2` for two concurrent processes if memory permits. Each case gets a fresh unified analysis with its own track cache and log. OCR is disabled for this event suite. Add `"masks": true` to a case only when the optional crosswalk model is installed locally.

- Use distinct lowercase names with letters, digits, hyphens or underscores. Use exact event kinds from the timeline JSON. Choose time windows independently of the current output.
- A match needs overlap in source seconds, including endpoints. Each entry can satisfy only one expectation. Optional `status` matches `candidate`, `manual` or `observation` exactly. Optional `contains` requires literal text in the event detail. A manual check can pass without confirming a violation.
- Use `forbidden` for reviewed negative windows. It takes priority over expected events. Use `exhaustive` only for kinds reviewed across the whole clip. Any unmatched entry of those kinds counts as a false positive, including duplicates. Other extra entries stay unreviewed.
- Set `expected` to an empty array for a negative case. With no negative rules either, the clip runs as unscored. Passing checks say nothing about other events or vehicle identity.

Each fresh run under `runs/` includes a manifest snapshot, `results.json`, and `report.md` linking to per-case timelines and evidence. The scorer checks vehicle report files and compares their JSON indices and evidence paths with the timeline. It cannot establish that a track belongs to the right vehicle. Exit codes are 0 for no failed checks, 1 for missed or forbidden events and 2 for errors. Check the unreviewed column even on a passing run.

```sh
python -m dashcam regress --manifest data/regression.json --out runs/trial
python -m dashcam regress --rescore runs/trial --out runs/rechecked
```

Rescoring reads the original run's summaries using the current expectations. It checks the recording digest and mask setting against the saved manifest. Use a fresh replay after changing code, models or recordings. Regression counts on development examples cannot establish accuracy. Keep independently labeled holdout drives separate.
