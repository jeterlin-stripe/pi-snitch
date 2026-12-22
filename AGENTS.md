# Working on the Taiwan dashcam project

This guide applies throughout the repository. The project helps people review possible traffic events in their own dashcam footage. A detection is a candidate for human review. Keep observations, estimates and legal conclusions separate.

## Protect recordings and contributors

- Process video, frames, audio, OCR and derived data locally on the user's machine. Never send them to hosted models, analytics, cloud storage, public issues or CI. Use local, non-synced directories. Keep originals unchanged.
- Separate connected setup from offline execution. Do not add runtime downloads, automatic installs, telemetry or network fallbacks. Keep model checksum verification and the offline settings in `dashcam/__init__.py`. If a model is missing, explain how to install it locally.
- Keep footage, labels, manifests, track caches and OCR under `data/`, generated reports and clips under `runs/`, and model files under `weights/`. A queue is a local manifest only. Never submit reports automatically.
- Use generated fixtures and fictional identifiers in public examples. Keep plates, faces, GPS, private paths, identifying filenames and source links out of patches, test output shared publicly and issue reports. Check the actual diff even when files are ignored.

## Find the right entry point

Read `README.md` for workflows and `DASHCAM-CODEX-PLAN.md` for the original design and evaluation goals. Check the live CLI and configuration before assuming a planned feature is available. Target Python 3.11 on macOS with CPU inference first. Raspberry Pi hardware is optional. Report hardware results only for devices actually tested.

| Area | Where to work |
| --- | --- |
| Main commands and defaults | `dashcam/__main__.py`, `configs/baseline.yaml` |
| Decode, timestamps, inference and tracking | `dashcam/decoder.py`, `dashcam/media.py`, `dashcam/model.py` |
| Replay and scoring | `dashcam/replay.py`, `dashcam/label.py`, `dashcam/evaluate.py` |
| Centerline and wrong-side travel | `dashcam/centerline.py`, `dashcam/yellow.py`, `dashcam/wrong_side.py` |
| Wheel position and double white lines | `dashcam/wheel.py`, `dashcam/straddle.py`, `dashcam/wheel_review.py` |
| Pedestrians and crosswalks | `dashcam/pedestrian.py`, `dashcam/crosswalk.py`, `dashcam/stripe_gap.py` |
| Plates, crossings and turn signals | `dashcam/plate.py`, `dashcam/lane_pass.py`, `dashcam/indicators.py`, `dashcam/amber.py` |

Default replay focuses on centerline events. General lane changes are opt-in via `event.lane_changes`. The lane-change evaluator scores that task only. Car OCR, crossing and signal reviews have separate entry points under `tools/`. Keep reusable detection logic in `dashcam/` and command orchestration in the relevant CLI.

## Make changes reproducible

1. Check `git status --short` first. Preserve unrelated edits and existing local results. Use a fresh output directory and a separate track cache for each recording and tracker configuration.
2. Keep source presentation timestamps in seconds. Account for rotation, variable frame rates, camera motion, occlusion and track gaps. Preserve the isolated decoder process. Keep annotated previews separate from clean evidence.
3. Document thresholds, units and assumptions. Keep model confidence separate from event thresholds. Never tune behavior by plate, title, video ID, track ID or a known event timestamp.
4. Preserve uncertainty. A parked vehicle, a nearby marking or missing lamp observations alone cannot establish a violation. Distinguish an unobservable signal from a visible lamp with no detected pattern. Keep raw OCR and normalized candidates distinguishable in local results.
5. Add a deterministic regression test for the change and a plausible false positive. Prefer generated frames, synthetic timestamps and mocked detections. Include missing evidence or interrupted tracks where relevant. Tests should run without personal recordings or a network connection.

## Run checks from the repository root

Follow the README setup for the virtual environment, pinned dependencies and FFmpeg. Install Tesseract for OCR workflows. Use optional segmentation dependencies only when needed.

```sh
.venv/bin/python -m pytest -q
.venv/bin/ruff check dashcam tools tests
git diff --check
```

For an enforced offline run on macOS where `sandbox-exec` is available, use the following command. The same prefix works for local replay and review tools.

```sh
sandbox-exec -p '(version 1)(allow default)(deny network*)' .venv/bin/python -m pytest -q
```

For detector changes, run the affected workflow locally when suitable media and weights are available. Verify timestamps, overlays, clip decoding and a negative example. Report skipped checks and their reasons. Documentation-only changes need a review of paths, commands and whitespace.

## Evaluate and share responsibly

- Label continuous intervals independently of predictions, including uneventful footage. Split by drive before tuning. Tune on development footage and freeze settings before holdout evaluation. A title is a lead, never an independent label.
- Report counts and denominators. Separate exploratory examples from measured accuracy. State which cases remain uncertain, especially when geometry is estimated or lamps are obscured.
- Update the README when commands, dependencies, defaults or outputs change. Include reproducible steps and relevant test results in a pull request. Review `git diff --cached` for private data and generated artifacts before committing.
- Check redistribution terms for dependencies, weights, datasets and examples separately. Link to upstream sources and document checksums instead of vendoring models. Leave project license selection to the maintainer. Do not claim redistribution rights without a documented basis.
