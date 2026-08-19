#!/usr/bin/env python3
"""Build the importable and API variants of the five-reference Flux.2 workflow.

The workflow uses only current ComfyUI core nodes.  It deliberately keeps every
reference independent: each portrait is scaled, VAE-encoded and added to both
the positive and zeroed-negative conditioning chain with ``ReferenceLatent``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
UI_PATH = HERE / "IdentitySeed_Flux2Klein4B_Light.json"
API_PATH = HERE / "IdentitySeed_Flux2Klein4B_Light_api.json"

MODEL_NAME = "flux-2-klein-base-4b-fp8.safetensors"
TEXT_ENCODER = "qwen_3_4b.safetensors"
VAE_NAME = "full_encoder_small_decoder.safetensors"
DEFAULT_PROMPT = (
    "Generate one photorealistic portrait of the exact same person shown in all five "
    "reference photos. Preserve facial proportions, eye spacing, nose, lips, jawline, "
    "hairline, age, natural skin texture and small asymmetries. Use the requested pose, "
    "camera angle, clothing, lighting and scene. Do not blend identities, beautify into a "
    "generic face, make skin doll-like, or over-smooth the face."
)
REFERENCE_SLOTS = (
    ("front", "1", "front.jpg"),
    ("three_quarter_left", "2", "three_quarter_left.jpg"),
    ("three_quarter_right", "3", "three_quarter_right.jpg"),
    ("left_profile", "4", "left_profile.jpg"),
    ("right_profile", "5", "right_profile.jpg"),
)


def api_node(class_type: str, inputs: dict[str, Any], title: str) -> dict[str, Any]:
    return {"class_type": class_type, "inputs": inputs, "_meta": {"title": title}}


def build_api() -> dict[str, Any]:
    nodes: dict[str, dict[str, Any]] = {}

    for angle, node_id, filename in REFERENCE_SLOTS:
        nodes[node_id] = api_node("LoadImage", {"image": filename}, f"Reference — {angle}")

    for index, (angle, _, _) in enumerate(REFERENCE_SLOTS, start=10):
        source_id = str(index - 9)
        nodes[str(index)] = api_node(
            "ImageScaleToTotalPixels",
            {"upscale_method": "lanczos", "megapixels": 0.35, "resolution_steps": 1, "image": [source_id, 0]},
            f"Light reference resize — {angle}",
        )

    nodes["20"] = api_node(
        "UNETLoader", {"unet_name": MODEL_NAME, "weight_dtype": "default"}, "Flux.2 Klein 4B Base FP8"
    )
    nodes["21"] = api_node(
        "CLIPLoader", {"clip_name": TEXT_ENCODER, "type": "flux2", "device": "default"}, "Qwen 3 4B text encoder"
    )
    nodes["22"] = api_node("VAELoader", {"vae_name": VAE_NAME}, "Flux.2 VAE")
    nodes["23"] = api_node("CLIPTextEncode", {"text": DEFAULT_PROMPT, "clip": ["21", 0]}, "Prompt")
    nodes["24"] = api_node("ConditioningZeroOut", {"conditioning": ["23", 0]}, "Zero negative conditioning")
    nodes["25"] = api_node("RandomNoise", {"noise_seed": 60606060}, "Seed")
    nodes["26"] = api_node("KSamplerSelect", {"sampler_name": "euler"}, "Euler sampler")
    nodes["27"] = api_node("Flux2Scheduler", {"steps": 20, "width": 768, "height": 1024}, "Flux.2 Base scheduler — 20 steps")
    nodes["28"] = api_node("EmptyFlux2LatentImage", {"width": 768, "height": 1024, "batch_size": 1}, "Output size — batch 1")

    positive: list[Any] = ["23", 0]
    negative: list[Any] = ["24", 0]
    for offset, (angle, _, _) in enumerate(REFERENCE_SLOTS):
        scale_id = str(10 + offset)
        encode_id = str(30 + offset)
        pos_id = str(40 + offset)
        neg_id = str(50 + offset)
        nodes[encode_id] = api_node(
            "VAEEncode", {"pixels": [scale_id, 0], "vae": ["22", 0]}, f"Encode reference — {angle}"
        )
        nodes[pos_id] = api_node(
            "ReferenceLatent", {"conditioning": positive, "latent": [encode_id, 0]}, f"Identity conditioning + {angle}"
        )
        nodes[neg_id] = api_node(
            "ReferenceLatent", {"conditioning": negative, "latent": [encode_id, 0]}, f"Zero conditioning + {angle}"
        )
        positive = [pos_id, 0]
        negative = [neg_id, 0]

    nodes["60"] = api_node(
        "CFGGuider", {"model": ["20", 0], "positive": positive, "negative": negative, "cfg": 5.0}, "Guidance"
    )
    nodes["61"] = api_node(
        "SamplerCustomAdvanced",
        {
            "noise": ["25", 0],
            "guider": ["60", 0],
            "sampler": ["26", 0],
            "sigmas": ["27", 0],
            "latent_image": ["28", 0],
        },
        "Generate — one image",
    )
    nodes["62"] = api_node("VAEDecode", {"samples": ["61", 0], "vae": ["22", 0]}, "Decode")
    nodes["63"] = api_node(
        "SaveImage", {"filename_prefix": "IdentitySeed_Flux2Klein4B_Light", "images": ["62", 0]}, "Save image"
    )
    return nodes


def core_properties(node_type: str) -> dict[str, Any]:
    return {"cnr_id": "comfy-core", "ver": "0.8.2", "Node name for S&R": node_type}


def build_ui(api: dict[str, Any]) -> dict[str, Any]:
    ui_nodes: dict[str, dict[str, Any]] = {}
    links: list[list[Any]] = []
    link_id = 1

    def add_node(
        node_id: str,
        node_type: str,
        pos: tuple[int, int],
        inputs: list[tuple[str, str]],
        outputs: list[tuple[str, str]],
        widgets: list[Any],
        title: str | None = None,
        size: tuple[int, int] = (270, 120),
    ) -> None:
        ui_nodes[node_id] = {
            "id": int(node_id),
            "type": node_type,
            "pos": list(pos),
            "size": list(size),
            "flags": {},
            "order": len(ui_nodes),
            "mode": 0,
            "inputs": [{"name": name, "type": type_, "link": None} for name, type_ in inputs],
            "outputs": [{"name": name, "type": type_, "links": None} for name, type_ in outputs],
            "properties": core_properties(node_type),
            "widgets_values": widgets,
        }
        if title:
            ui_nodes[node_id]["title"] = title

    def connect(origin: str, origin_slot: int, target: str, target_slot: int, type_: str) -> None:
        nonlocal link_id
        links.append([link_id, int(origin), origin_slot, int(target), target_slot, type_])
        output = ui_nodes[origin]["outputs"][origin_slot]
        output["links"] = (output["links"] or []) + [link_id]
        ui_nodes[target]["inputs"][target_slot]["link"] = link_id
        link_id += 1

    reference_positions = (0, 270, 540, 810, 1080)
    for offset, (angle, node_id, filename) in enumerate(REFERENCE_SLOTS):
        add_node(node_id, "LoadImage", (-1700, reference_positions[offset]), [], [("IMAGE", "IMAGE"), ("MASK", "MASK")], [filename, "image"], f"{offset + 1}. {angle}", (300, 220))
        scale_id = str(10 + offset)
        add_node(scale_id, "ImageScaleToTotalPixels", (-1350, reference_positions[offset]), [("image", "IMAGE")], [("IMAGE", "IMAGE")], ["lanczos", 0.35, 1], f"Resize {angle}")
        encode_id = str(30 + offset)
        add_node(encode_id, "VAEEncode", (-1030, reference_positions[offset]), [("pixels", "IMAGE"), ("vae", "VAE")], [("LATENT", "LATENT")], [], f"Encode {angle}")
        connect(node_id, 0, scale_id, 0, "IMAGE")
        connect(scale_id, 0, encode_id, 0, "IMAGE")

    add_node("20", "UNETLoader", (-1010, -380), [("unet_name", "COMBO")], [("MODEL", "MODEL")], [MODEL_NAME, "default"], "Flux.2 Klein 4B Base FP8", (390, 110))
    add_node("21", "CLIPLoader", (-1010, -230), [("clip_name", "COMBO")], [("CLIP", "CLIP")], [TEXT_ENCODER, "flux2", "default"], "Qwen 3 4B", (390, 150))
    add_node("22", "VAELoader", (-1010, -40), [("vae_name", "COMBO")], [("VAE", "VAE")], [VAE_NAME], "Flux.2 VAE", (390, 110))
    add_node("23", "CLIPTextEncode", (-570, -300), [("clip", "CLIP"), ("text", "STRING")], [("CONDITIONING", "CONDITIONING")], [DEFAULT_PROMPT], "Prompt", (420, 250))
    add_node("24", "ConditioningZeroOut", (-80, -170), [("conditioning", "CONDITIONING")], [("CONDITIONING", "CONDITIONING")], [], "Zero negative")
    add_node("25", "RandomNoise", (640, -330), [("noise_seed", "INT")], [("NOISE", "NOISE")], [60606060, "randomize"], "Seed")
    add_node("26", "KSamplerSelect", (640, -180), [], [("SAMPLER", "SAMPLER")], ["euler"], "Euler")
    add_node("27", "Flux2Scheduler", (640, -30), [("width", "INT"), ("height", "INT")], [("SIGMAS", "SIGMAS")], [20, 768, 1024], "20 steps")
    add_node("28", "EmptyFlux2LatentImage", (640, 120), [("width", "INT"), ("height", "INT")], [("LATENT", "LATENT")], [768, 1024, 1], "768 × 1024 · batch 1")
    connect("21", 0, "23", 0, "CLIP")
    connect("23", 0, "24", 0, "CONDITIONING")

    previous_positive = "23"
    previous_negative = "24"
    for offset, (angle, _, _) in enumerate(REFERENCE_SLOTS):
        encode_id = str(30 + offset)
        pos_id = str(40 + offset)
        neg_id = str(50 + offset)
        y = reference_positions[offset]
        add_node(pos_id, "ReferenceLatent", (-650, y + 5), [("conditioning", "CONDITIONING"), ("latent", "LATENT")], [("CONDITIONING", "CONDITIONING")], [], f"Identity + {angle}")
        add_node(neg_id, "ReferenceLatent", (-310, y + 5), [("conditioning", "CONDITIONING"), ("latent", "LATENT")], [("CONDITIONING", "CONDITIONING")], [], f"Zero + {angle}")
        connect(previous_positive, 0, pos_id, 0, "CONDITIONING")
        connect(encode_id, 0, pos_id, 1, "LATENT")
        connect(previous_negative, 0, neg_id, 0, "CONDITIONING")
        connect(encode_id, 0, neg_id, 1, "LATENT")
        previous_positive = pos_id
        previous_negative = neg_id

    for offset in range(5):
        connect("22", 0, str(30 + offset), 1, "VAE")

    add_node("60", "CFGGuider", (980, 350), [("model", "MODEL"), ("positive", "CONDITIONING"), ("negative", "CONDITIONING")], [("GUIDER", "GUIDER")], [5.0], "Guidance")
    add_node("61", "SamplerCustomAdvanced", (1310, 350), [("noise", "NOISE"), ("guider", "GUIDER"), ("sampler", "SAMPLER"), ("sigmas", "SIGMAS"), ("latent_image", "LATENT")], [("output", "LATENT"), ("denoised_output", "LATENT")], [], "Generate one image", (310, 210))
    add_node("62", "VAEDecode", (1660, 400), [("samples", "LATENT"), ("vae", "VAE")], [("IMAGE", "IMAGE")], [], "Decode")
    add_node("63", "SaveImage", (1960, 400), [("images", "IMAGE")], [("images", "IMAGE")], ["IdentitySeed_Flux2Klein4B_Light"], "Save", (300, 110))
    connect("20", 0, "60", 0, "MODEL")
    connect(previous_positive, 0, "60", 1, "CONDITIONING")
    connect(previous_negative, 0, "60", 2, "CONDITIONING")
    connect("25", 0, "61", 0, "NOISE")
    connect("60", 0, "61", 1, "GUIDER")
    connect("26", 0, "61", 2, "SAMPLER")
    connect("27", 0, "61", 3, "SIGMAS")
    connect("28", 0, "61", 4, "LATENT")
    connect("61", 0, "62", 0, "LATENT")
    connect("22", 0, "62", 1, "VAE")
    connect("62", 0, "63", 0, "IMAGE")

    return {
        "version": 0.4,
        "revision": 0,
        "last_node_id": 63,
        "last_link_id": link_id - 1,
        "nodes": [ui_nodes[str(node_id)] for node_id in sorted(map(int, ui_nodes))],
        "links": links,
        "groups": [
            {"title": "1. Five reference face photos — all must be the same person", "bounding": [-1730, -20, 1030, 1450], "color": "#3f789e", "flags": {}},
            {"title": "2. Core model — FP8 Base", "bounding": [-1040, -410, 940, 400], "color": "#3f789e", "flags": {}},
            {"title": "3. Five-reference identity conditioning", "bounding": [-680, -20, 680, 1450], "color": "#3f789e", "flags": {}},
            {"title": "4. Base sampler — 20 steps, batch 1", "bounding": [610, -360, 1470, 790], "color": "#3f789e", "flags": {}},
        ],
        "config": {},
        "extra": {"ds": {"scale": 0.55, "offset": [1960, 410]}, "workflowRendererVersion": "LG"},
    }


def main() -> None:
    api = build_api()
    ui = build_ui(api)
    UI_PATH.write_text(json.dumps(ui, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    API_PATH.write_text(json.dumps(api, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(UI_PATH)
    print(API_PATH)


if __name__ == "__main__":
    main()
