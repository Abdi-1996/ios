"""Derive a low-VRAM API workflow from the supplied Flux2 dataset template.

The original graph encodes five camera photos at their uploaded resolution.
That can consume much more VRAM than the 4-step Klein model itself.  This
small transform preserves every model/sampler/reference connection and inserts
only native ComfyUI ``ImageScaleToTotalPixels`` nodes before the five VAE
encoders.
"""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "Flux2-dataset_api.json"
DESTINATION = ROOT / "Flux2-dataset_light_api.json"
REFERENCE_ANGLES = (
    "front",
    "three_quarter_left",
    "three_quarter_right",
    "left_profile",
    "right_profile",
)


def build_workflow(source: dict) -> dict:
    workflow = deepcopy(source)
    for index, angle in enumerate(REFERENCE_ANGLES):
        load_id = str(index + 1)
        resize_id = str(index + 10)
        encode_id = str(index + 30)
        if resize_id in workflow:
            raise ValueError(f"Source workflow already has node {resize_id}; refusing to overwrite it.")
        workflow[resize_id] = {
            "inputs": {
                "upscale_method": "lanczos",
                "megapixels": 0.35,
                "resolution_steps": 1,
                "image": [load_id, 0],
            },
            "class_type": "ImageScaleToTotalPixels",
            "_meta": {"title": f"Light reference resize — {angle}"},
        }
        try:
            workflow[encode_id]["inputs"]["pixels"] = [resize_id, 0]
            workflow[encode_id]["_meta"]["title"] = f"Encode light reference — {angle}"
        except KeyError as exc:
            raise ValueError(f"Source workflow is missing VAE encoder {encode_id}.") from exc
    workflow["63"]["inputs"]["filename_prefix"] = "IdentitySeed_Flux2Dataset_Light"
    workflow["63"]["_meta"]["title"] = "Save dataset target"
    return workflow


def main() -> None:
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    destination = build_workflow(source)
    DESTINATION.write_text(json.dumps(destination, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
