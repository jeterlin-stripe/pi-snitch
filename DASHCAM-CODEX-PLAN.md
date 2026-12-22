# Remote Codex handoff | Taiwan dashcam local model

## First assignment

Implement and test a local video replay pipeline on the MacBook. Use the owner's forward-facing dashcam videos to answer one question first. **Can we save nearly every observable lane change by another vehicle while sending substantially less footage to the home server?** Deliver a working baseline, review clips, tests and a reproducible evaluation. Begin implementation in this session. Do not stop after writing another plan.

The eventual recorder is a Raspberry Pi 5 without an accelerator, recording at 1080p30 and analyzing a smaller stream. Only queued clips will sync to an N200 Proxmox host over home Wi-Fi. A lane change is an observation. It may support later review for 變換車道未依規定使用方向燈 or 跨越雙白實線變換車道. Include ordinary, properly signalled lane changes as true examples of this first-stage trigger. Never label candidates as violations. Defer signal analysis, legal eligibility, OCR, red lights, networking and government submission. No cloud inference or paid APIs.

## 1. Set up and inspect inputs

- Read repository instructions, inspect Git status and preserve existing work. Use a dedicated project directory if no repository exists. Use Python 3.11 or 3.12, an isolated environment, a lockfile, pytest and FFmpeg/ffprobe. Document setup for macOS and Linux ARM64.
- Accept a file or directory via --input, defaulting to data/raw/. Use the supplied path when available. If absent, create the folder, build the pipeline and run synthetic tests. Ask only for the local path needed to run real footage. Do not search unrelated folders.
- Keep source media read-only. Ignore data/, runs/, weights/, caches and generated media in Git. Keep footage, GPS, labels, frames and reports local. Disable telemetry and automatic model downloads during replay. Separate one-time dependency and official weight acquisition from offline execution. Record package versions and weight SHA-256.
- Probe each file for codec, rotation, dimensions, frame rate, actual timestamps, duration, decode errors and gaps. Handle paths with spaces, MP4/MOV and variable frame rates. Assign stable video IDs. Group consecutive segments by drive in a manifest, checking continuity before joining. Never join unrelated trips. Flag missing context at gaps.
- Smoke-test 60 seconds from a development drive, then process the full development set. Prefer 30 minutes of varied footage if available. Use all available durations honestly.

## 2. Establish a reference implementation

Build interchangeable modules for input, detection, tracking, lane geometry, event logic, clip export and evaluation. Keep video timestamps in seconds relative to the source timeline. Use presentation timestamps for sampling and clip extraction, even during faster-than-real-time replay.

| Component | Initial implementation |
|---|---|
| Detector | Pretrained YOLO26n, local PyTorch reference on Mac, CPU by default. Optional Apple MPS after checking parity |
| Pi candidate | NCNN FP16 export, 640 input. Validate on actual ARM64 hardware before selecting it |
| Sampling | Analyze at 10 Hz, preserve native recording frames. Letterbox to model input and map boxes back to source coordinates |
| Classes | Car, motorcycle including scooters, bus and truck. Report scooter performance separately |
| Tracker | ByteTrack with persistent IDs within a continuous drive. Configure retention in sampled frames. Pass low-confidence detections through to its second association stage |
| Lane baseline | OpenCV road ROI, edges, line segments, robust left/right fits and temporal smoothing. Start with a configurable camera-specific ROI and horizon |
| Event context | Save 10 seconds before and 5 seconds after crossing. Extend through maneuver completion plus 5 seconds when necessary |

Use a single versioned configuration file. Log the effective configuration with each run. Keep detector thresholds distinct from event thresholds. First verify that the local runtime loads the requested weights and yields sensible detections. If an export fails, retain the working reference backend and report the exact failure. Avoid silently switching models.

## 3. Detect a maneuver

1. Estimate road boundaries in each sampled frame. Associate boundaries over time, accounting for camera movement. Evaluate each boundary at the tracked vehicle's bottom-center image row. Normalize lateral distances by the local lane width. Log unreliable geometry.
2. Track signed lateral distance to the same boundary. Start with a deadband of 0.08 lane widths on either side and require about 0.4 seconds of stable observations before and after crossing. Use elapsed time. Tune only on development drives.
3. Implement stable → approaching → crossing → settled. Record the crossing timestamp and left/right direction from the driver's perspective. Debounce boundary jitter and reset stale tracks after gaps. Allow a second genuine crossing by the same vehicle.
4. Compare apparent motion with lane motion and background optical flow. Specifically test ego lane changes, curves, camera shake, merges, intersections, temporary occlusion and scooters riding along a divider. If geometry collapses during a plausible maneuver, retain a separate uncertain review candidate with a reason. Do not count it as a clean detection.
5. Merge overlapping media windows while retaining separate event records for multiple vehicles. Clip against source limits and record truncated context. Preserve original segments unchanged. Keep debug overlays separate from clean clips. Verify exported clips decode and contain the crossing plus the requested context where available.

For visual debugging, overlay the track ID, bottom-center point, lane boundaries, normalized offset, state, timestamp and trigger reason. Include a switch to render only short intervals.

## 4. Validate independently on the owner's footage

**Label continuous footage before showing predictions.** A review of triggered clips alone cannot measure missed maneuvers. Provide a local player or timestamped review proxy and CSV template. Support keyboard stepping, marking crossings, undo and resume. Never use the detector's output as ground truth.

- Split by whole drive before tuning. Keep at least one untouched drive for final evaluation if possible. If only one drive exists, use separated continuous blocks with a buffer longer than the clip window, label results exploratory and request a second drive for confirmation.
- Mark an event when another visible vehicle moves from an established lane into an adjacent lane across a discernible boundary. Timestamp the bottom-center crossing. Record landing lane direction, vehicle class and an anchor point on the vehicle. Exclude the camera car. Mark prolonged straddling, disputed merges and obscured crossings ambiguous. Mark ordinary driving intervals reviewed even if no event occurs.
- Include hard negatives such as the camera car changing lanes, bends, shadows and several scooters travelling together. If available, stratify by daylight, rain, night and dense scooter traffic. Record missing conditions.
- Store labels and reviewed intervals separately. Example rows below are synthetic. Coordinates are normalized to the upright original image, with origin at top left.

```csv
video_id,crossing_s,direction,class,anchor_x,anchor_y,status,notes
demo01,42.30,left,car,0.52,0.69,observable,clear boundary
```

```csv
video_id,start_s,end_s,review_complete
demo01,0,90,true
```

Match events one-to-one within the same video or mapped drive timeline, same direction and vehicle, within ±1 second. Use the annotated anchor against the predicted track box at the label timestamp. Resolve competing matches by smallest timing error with manual review of identity ties. Never rely on matching independently generated track IDs. An extra trigger for an already matched maneuver is a duplicate false positive. Exclude ambiguous labels and their corresponding predictions from primary scoring, reporting their counts separately. Score only reviewed intervals. Unreviewed footage is unknown.

| Metric | Computation or provisional target |
|---|---|
| Clean event recall | TP / (TP + FN), target at least 90% |
| Candidate precision | TP / (TP + FP), include duplicates in FP |
| Evidence coverage | Fraction of observable events preserved with full available context, including uncertain clips. Separately count truncated clips |
| Review burden | False triggers per reviewed hour, uncertain candidates per hour, total minutes queued per hour |
| Transfer savings | 1 − unique queued clip bytes / original bytes. Report duration saved too, using merged intervals and comparable encoding |
| Runtime | Effective analyzed FPS, media seconds per wall second, p50/p95 stage latency, peak RAM and skipped samples |

Show raw counts, denominators and a 95% Wilson interval for recall. Mark undefined metrics N/A. Treat fewer than 30 observable events as a pilot. Report clean and uncertain-inclusive results separately. If no independent labels exist, export review material and throughput only. Never claim measured accuracy from unlabeled video. Freeze the config before evaluating held-out drives.

## 5. Deliver a runnable workflow

Implement these target commands or document equivalent working commands in the README. The project does not yet assume any of these commands exist.

```bash
python -m dashcam inspect --input data/raw --out data/manifest.json
python -m dashcam label --manifest data/manifest.json --out data/labels
python -m dashcam replay --manifest data/manifest.json --split dev --config configs/baseline.yaml --out runs/dev
python -m dashcam evaluate --run runs/dev --labels data/labels
python -m pytest -q
```

Each run should contain a manifest, config snapshot, model checksum, events.jsonl, metrics.json, readable report, clean clips and optional overlays. Include source ID, track ID, class, crossing time, direction, trigger reason, uncertainty, media interval and clip reference in each event. Generate a local review index linking each false positive and missed event to the relevant source interval, including misses with no exported clip. Keep the upload queue as a local manifest only.

Test with deterministic mocked detections and generated video fixtures. Cover left/right crossings, jitter, track loss, ego motion, simultaneous vehicles, repeated crossings, overlapping clips, file boundaries, variable timestamps, zero labels, duplicate matching and missing weights. Run a real offline smoke test when weights and media are present. Confirm that disabling networking does not break inference.

## 6. Pi readiness and decision

After the Mac baseline, replay the same development clips on Pi 5. Compare NCNN FP16 with the reference using identical preprocessing, labels and event logic. Benchmark 5, 8 and 10 Hz. Measure missed events and queue size at each rate. Then test live 1080p30 recording plus inference for two hours if hardware is available. Give recording priority, use a bounded latest-frame queue and log every analysis skip separately from recording loss.

Initial Pi targets are at least 8 analyzed FPS, under 0.1% recording frame loss, no thermal throttling and zero outbound transfers while driving. If CPU-bound, profile decoding, encoding, detection and tracking before recommending an accelerator. If misses cluster around faded lines or curves, improve lane geometry before changing the object detector. If the Pi is unavailable, leave a hardware test command and mark those results pending.

## Return to the owner

Summarize what ran, which files and minutes were used, which metrics are measured, and what remains unverified. Include exact reproduction commands, output paths, three representative failure timestamps if present and one recommended next experiment. Keep all private media on the owner's machine. Do not buy hardware, deploy services, train on held-out footage or submit reports.
