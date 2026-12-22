import csv
import json
from collections import deque
from pathlib import Path

import cv2 as cv

from .media import frames, groups, save

HEADERS = {
    "labels.csv": "video_id,crossing_s,direction,class,anchor_x,anchor_y,status,notes",
    "reviewed.csv": "video_id,start_s,end_s,review_complete",
}


def templates(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name, header in HEADERS.items():
        if not (folder / name).exists():
            (folder / name).write_text(header + "\n")


def label(args):
    folder = args.out
    templates(folder)
    drives = groups(json.loads(args.manifest.read_text()), args.split)
    cursor = folder / ("resume-" + args.split + ".json")
    saved = json.loads(cursor.read_text()) if cursor.exists() else {}
    window = "Independent review"
    cv.namedWindow(window)
    anchor = []

    def click(event, x, y, flags, param):
        if event == cv.EVENT_LBUTTONDOWN:
            anchor[:] = [x / width, y / height]

    cv.setMouseCallback(window, click)
    classes = ["car", "motorcycle", "bus", "truck"]
    cls = 0
    ambiguous = False
    for rows in drives.values():
        for r in rows:
            vid = r["video_id"]
            start = saved.get(vid, 0)
            if start >= r["duration"]:
                continue
            stream = iter(frames(Path(r["path"])))
            history = deque(maxlen=32)
            playing = False
            back = 0
            for t, image, duration in stream:
                if t + 1e-6 < start:
                    continue
                height, width = image.shape[:2]
                width, height = 1100, round(1100 * height / width)
                history.append(
                    (
                        t,
                        cv.resize(image, (width, height)),
                        duration or r["median_step"],
                    )
                )
                while True:
                    at, img, step = history[-1 - back]
                    view = img.copy()
                    status = "ambiguous" if ambiguous else "observable"
                    if anchor:
                        cv.circle(
                            view,
                            (int(anchor[0] * width), int(anchor[1] * height)),
                            6,
                            (0, 255, 255),
                            2,
                        )
                    for i, line in enumerate(
                        [
                            f"{vid} {at:.3f}s / {r['duration']:.2f}  {classes[cls]}  {status}",
                            "Space play | , . step | click vehicle then L/R | 1-4 class | A ambiguous | U undo | V reviewed | Q quit",
                        ]
                    ):
                        cv.putText(
                            view,
                            line,
                            (10, 23 + 24 * i),
                            cv.FONT_HERSHEY_SIMPLEX,
                            0.52,
                            (0, 255, 255),
                            2,
                        )
                    cv.imshow(window, view)
                    k = cv.waitKey(max(1, int(step * 1000)) if playing else 40)
                    if k < 0 and not playing:
                        continue
                    if k == ord("q"):
                        cv.destroyAllWindows()
                        return
                    if k == 32:
                        playing = not playing
                    elif k < 0 or k == ord("."):
                        anchor.clear()
                        if back:
                            back -= 1
                        elif at + step >= r["duration"] - 1e-6:
                            playing = False
                            if start >= r["duration"] - 1e-6:
                                break
                        else:
                            break
                    elif k == ord(","):
                        playing = False
                        back = min(len(history) - 1, back + 1)
                        anchor.clear()
                    elif 49 <= k <= 52:
                        cls = k - 49
                    elif k == ord("a"):
                        ambiguous = not ambiguous
                    elif k in (ord("l"), ord("r")) and anchor:
                        with (folder / "labels.csv").open("a") as file:
                            csv.writer(file).writerow(
                                [
                                    vid,
                                    at,
                                    "left" if k == 108 else "right",
                                    classes[cls],
                                    *anchor,
                                    status,
                                    "",
                                ]
                            )
                        anchor.clear()
                        ambiguous = False
                        playing = False
                    elif k == ord("u"):
                        path = folder / "labels.csv"
                        with path.open() as file:
                            data = list(csv.reader(file))
                        if data[-1][0] == vid:
                            with path.open("w") as file:
                                csv.writer(file).writerows(data[:-1])
                    elif k == ord("v") and at >= start:
                        end = min(r["duration"], at + step)
                        if end >= r["duration"] - 1e-6:
                            end = r["duration"]
                        with (folder / "reviewed.csv").open("a") as file:
                            csv.writer(file).writerow([vid, start, end, "true"])
                        saved[vid] = start = end
                        save(cursor, saved)
                        if end == r["duration"]:
                            break
    cv.destroyAllWindows()
