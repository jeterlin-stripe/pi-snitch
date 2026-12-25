---
name: clip-review
description: Build the private phone review page for dashcam clips, with tap-to-answer buttons, served from this Mac over Tailscale. Use this whenever the user should look at or judge dashcam footage, such as "let me review the clips", "send it to my phone", "same review page as last time", "is this a violation?", or checking alerts, false alarms, saved clips or detector output. Also use it whenever a decision depends on what a recording shows, because Claude does not open the footage itself.
---

# Clip review

The user watches short clips on an iPhone or iPad and taps an answer for each. The answers become labels for tuning, so a clear question matters more than a complete list.

## Privacy

AGENTS.md keeps footage on the user's machine. That is why this uses a temporary server on the Tailscale address and not an Artifact, a file sent in chat, or a public tunnel. Don't view frames, clips or screenshots of the page with real footage. To check a layout change, use generated video.

Starting the page shares footage with the user's own devices. Start it when they asked to review something. Otherwise ask first.

## Steps

1. **Choose the clips.** Pick the ones whose answers would change what you do next, and group repeated flags of one car. About ten is comfortable on a phone. If there are more, say how many you left out.

2. **Write a spec** at `runs/clip-review/<name>/spec.json`, with a new folder for each review.

   ```json
   {
     "title": "Drive check",
     "answers": ["Violation", "Nothing", "Not sure"],
     "other": "Any other violation you remember, with a rough time.",
     "save_to": "data/labels/drive-review/<name>.json",
     "items": [
       {
         "id": "a",
         "title": "1. Double white line",
         "question": "9:42 file, at 0:21. Was this car over a double white line?",
         "video": "data/drives/<drive>/<file>.MP4",
         "start": 21.5,
         "end": 21.7,
         "tracks": "runs/<analysis>/tracks.jsonl",
         "track_ids": [254]
       }
     ]
   }
   ```

   - `start` and `end` are the seconds in question. The clip adds 5 seconds before and 4 after (`before` and `after` change that).
   - `tracks` and `track_ids` draw a box around the car and add a close-up that follows it. Leave both out to show the whole view only. In `summary.json`, a vehicle's `shared_track` is its track ID.
   - `moments` is an optional list of `[start, end]` pairs for when the box turns yellow. The default is the whole span.
   - `answers` and `other` are optional. Always keep a "Not sure" choice, because a forced guess makes a bad label.
   - Ask one plain question per clip that can be answered by looking. Avoid detector terms.

3. **Cut the clips**, then start the page.

   ```sh
   .venv/bin/python .claude/skills/clip-review/scripts/review.py cut runs/clip-review/<name>
   .venv/bin/python .claude/skills/clip-review/scripts/review.py start runs/clip-review/<name>
   ```

   `start` checks that the page and a clip load, then prints the link. Only the user's iPhones, iPads and this Mac can open it. Use `--allow <tailscale-ip>` for another device. It stops by itself after 12 hours.

4. **Send the link** on its own line with a sentence on what to do. Mention that Tailscale has to be on and the Mac awake.

5. **When they are done**, read the answers and stop the page.

   ```sh
   .venv/bin/python .claude/skills/clip-review/scripts/review.py answers runs/clip-review/<name>
   .venv/bin/python .claude/skills/clip-review/scripts/review.py stop runs/clip-review/<name>
   ```

   Read the notes as well as the choices, since they often say why. Tell the user what each answer changes. Treat unanswered clips as unknown, never as "Nothing".

## If the page does not load

`server.log` in the review folder lists every request.

- **No request from the phone:** Tailscale is off on the phone, or the Mac is asleep.
- **404:** the link was cut short, or the device is not allowed. The page says which.
- **206 but no picture:** the clip reached the phone. Ask which clip and what they see.
