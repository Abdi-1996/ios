"""Build a low-VRAM Flux.2 API workflow for 1–10 arbitrary visual references.

The last active ReferenceLatent is chosen by the backend.  Consequently a
request with two inputs executes only reference branches 1 and 2; the eight
unused LoadImage/VAE paths are disconnected and do not need placeholder files.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
API_PATH = HERE / "IdentitySeed_Flux2Klein4B_Universal10Ref_Light_api.json"

MODEL_NAME = "flux-2-klein-base-4b-fp8.safetensors"
TEXT_ENCODER = "qwen_3_4b.safetensors"
VAE_NAME = "full_encoder_small_decoder.safetensors"
REFERENCE_COUNT = 10
DEFAULT_PROMPT = (
    "Create one photorealistic composition from the supplied visual references. "
    "Use the requested subject, product, clothing, logo or style from the correct image."
)


def node(class_type: str, inputs: dict[str, Any], title: str) -> dict[str, Any]:
    return {"class_type": class_type, "inputs": inputs, "_meta": {"title": title}}


def build_workflow() -> dict[str, dict[str, Any]]:
    workflow: dict[str, dict[str, Any]] = {}
    for index in range(1, REFERENCE_COUNT + 1):
        workflow[str(index)] = node("LoadImage", {"image": f"reference_{index}.png"}, f"Reference {index}")
        workflow[str(99 + index)] = node(
            "ImageScaleToTotalPixels",
            {
                "upscale_method": "lanczos",
                "megapixels": 0.35,
                "resolution_steps": 1,
                "image": [str(index), 0],
            },
            f"Light reference resize {index}",
        )

    workflow["20"] = node("UNETLoader", {"unet_name": MODEL_NAME, "weight_dtype": "default"}, "Flux.2 Klein 4B Base FP8")
    workflow["21"] = node("CLIPLoader", {"clip_name": TEXT_ENCODER, "type": "flux2", "device": "default"}, "Qwen 3 4B")
    workflow["22"] = node("VAELoader", {"vae_name": VAE_NAME}, "Flux.2 VAE")
    workflow["23"] = node("CLIPTextEncode", {"text": DEFAULT_PROMPT, "clip": ["21", 0]}, "Prompt")
    workflow["24"] = node("ConditioningZeroOut", {"conditioning": ["23", 0]}, "Zero negative")
    workflow["25"] = node("RandomNoise", {"noise_seed": 60606060}, "Seed")
    workflow["26"] = node("KSamplerSelect", {"sampler_name": "euler"}, "Euler sampler")
    workflow["27"] = node("Flux2Scheduler", {"steps": 20, "width": 768, "height": 1024}, "Flux.2 Base — 20 steps")
    workflow["28"] = node("EmptyFlux2LatentImage", {"width": 768, "height": 1024, "batch_size": 1}, "Output size — batch 1")

    positive: list[Any] = ["23", 0]
    negative: list[Any] = ["24", 0]
    for offset in range(REFERENCE_COUNT):
        index = offset + 1
        encode_id = str(30 + offset)
        positive_id = str(40 + offset)
        negative_id = str(50 + offset)
        workflow[encode_id] = node("VAEEncode", {"pixels": [str(100 + offset), 0], "vae": ["22", 0]}, f"Encode reference {index}")
        workflow[positive_id] = node("ReferenceLatent", {"conditioning": positive, "latent": [encode_id, 0]}, f"Positive reference {index}")
        workflow[negative_id] = node("ReferenceLatent", {"conditioning": negative, "latent": [encode_id, 0]}, f"Zero reference {index}")
        positive = [positive_id, 0]
        negative = [negative_id, 0]

    workflow["60"] = node("CFGGuider", {"model": ["20", 0], "positive": positive, "negative": negative, "cfg": 5.0}, "Guidance")
    workflow["61"] = node(
        "SamplerCustomAdvanced",
        {"noise": ["25", 0], "guider": ["60", 0], "sampler": ["26", 0], "sigmas": ["27", 0], "latent_image": ["28", 0]},
        "Generate one image",
    )
    workflow["62"] = node("VAEDecode", {"samples": ["61", 0], "vae": ["22", 0]}, "Decode")
    workflow["63"] = node("SaveImage", {"filename_prefix": "IdentitySeed_Universal10Ref", "images": ["62", 0]}, "Save image")
    return workflow


def main() -> None:
    API_PATH.write_text(json.dumps(build_workflow(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(API_PATH)


if __name__ == "__main__":
    main()
