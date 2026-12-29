"""Offline SegFormer and Mask2Former crosswalk masks. The model does not count stripes."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np

from .model import checksum

MODEL = "qubvel-hf/segformer-finetuned-sidewalk-10k-steps"
REVISION = "8e70e320f6b0140ce2edc2fd2297cc4f374a2d25"
FILES = {
    "config.json": "6ea077f22fcb36770cbd16fdf5b5e4e17ef7fb30d806ed14773afd4256ba3082",
    "model.safetensors": "ee78eedbed73d3568ab41303945041fb4f6fcb4b301dbd07b6694f065503c72d",
    "preprocessor_config.json": "c3bb8f13015d25bb2b749bc309ef6269e3db1a08c3a1c454ce60d66579e806a1",
}
ROOT = Path("weights/sidewalk")


class Segmenter:
    def __init__(self):
        for name, sha in FILES.items():
            if not (ROOT / name).is_file() or checksum(ROOT / name) != sha:
                raise ValueError(f"Missing or changed local segmentation file {name}")
        import os

        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        from transformers import (
            SegformerForSemanticSegmentation,
            SegformerImageProcessor,
        )

        cfg = json.loads((ROOT / "preprocessor_config.json").read_text())
        cfg.pop("_valid_processor_keys", None)
        self.processor = SegformerImageProcessor.from_dict(cfg)
        self.model = SegformerForSemanticSegmentation.from_pretrained(
            ROOT, local_files_only=True, use_safetensors=True
        ).eval()
        self.label = int(self.model.config.label2id["flat-crosswalk"])

    def predict(self, frame):
        import torch

        rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        with torch.inference_mode():
            x = self.processor(images=rgb, return_tensors="pt")
            logits = self.model(**x).logits[0]
            scores = logits.softmax(dim=0)[self.label]
            return scores.cpu().numpy()


MAP_MODEL = "facebook/mask2former-swin-large-mapillary-vistas-semantic"
MAP_REVISION = "4772b6bf101d91f2534c106dc524d906aeb3c68a"
MAP_ROOT = Path("weights/mapillary")
MAP_FILES = {
    "config.json": "b40bec8d82de3b53ef967dce0496c37de520b69466f1a8d2f6c035700cbae9f3",
    "model.safetensors": "72721afb6894c0b1239b9259c428996d9ca0aecbebc4efb4a2deaae0403e2ea7",
    "preprocessor_config.json": "a76f8cc9f21f1e4152d8824338d9231d823c2426eedf06b77fa6790889206987",
}


class Mapillary:
    def __init__(self):
        for name, sha in MAP_FILES.items():
            if not (MAP_ROOT / name).is_file() or checksum(MAP_ROOT / name) != sha:
                raise ValueError(f"Missing or changed local segmentation file {name}")
        import os

        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        from transformers import Mask2FormerForUniversalSegmentation

        self.model = Mask2FormerForUniversalSegmentation.from_pretrained(
            MAP_ROOT, local_files_only=True, use_safetensors=True
        ).eval()
        cfg = json.loads((MAP_ROOT / "preprocessor_config.json").read_text())
        self.mean = np.float32(cfg["image_mean"])
        self.std = np.float32(cfg["image_std"])
        self.labels = [
            int(self.model.config.label2id[k])
            for k in ("Crosswalk - Plain", "Lane Marking - Crosswalk")
        ]
        self.walkers, self.riders = (
            [int(self.model.config.label2id[k]) for k in names]
            for names in (("Person",), ("Bicyclist", "Motorcyclist", "Other Rider"))
        )

    def scores(self, frame, height):
        import torch

        width = 32 * round(height * frame.shape[1] / frame.shape[0] / 32)
        rgb = cv.cvtColor(
            cv.resize(frame, (width, height), interpolation=cv.INTER_AREA),
            cv.COLOR_BGR2RGB,
        )
        x = (
            torch.from_numpy((rgb / np.float32(255) - self.mean) / self.std)
            .permute(2, 0, 1)
            .unsqueeze(0)
        )
        with torch.inference_mode():
            out = self.model(pixel_values=x)
            classes = out.class_queries_logits[0].softmax(-1)[:, :-1]
            masks = out.masks_queries_logits[0].sigmoid()
            return torch.einsum("qc,qhw->chw", classes, masks).numpy()

    def predict(self, frame, height=384):
        scores = self.scores(frame, height)
        winner = scores.argmax(0)
        return np.stack([np.where(winner == i, scores[i], 0) for i in self.labels])

    def on_foot(self, frame, box, height=384):
        """Return the shares of a person's box covered by a walker and by a rider.

        The model sees a close-up, because people in a full frame are small.
        """
        l, b, r, y = box
        tall, middle = y - b, (l + r) / 2
        a, c = max(int(middle - 1.6 * tall), 0), int(middle + 1.6 * tall)
        top, bottom = max(int(b - tall / 2), 0), int(y + tall / 2)
        view = frame[top:bottom, a:c]
        winner = self.scores(view, height).argmax(0)
        h, w = winner.shape
        x, z = w / view.shape[1], h / view.shape[0]
        inside = winner[
            max(round((b - top) * z), 0) : round((y - top) * z) + 1,
            max(round((l - a) * x), 0) : round((r - a) * x) + 1,
        ]
        return tuple(
            float(np.isin(inside, kinds).mean())
            for kinds in (self.walkers, self.riders)
        )
