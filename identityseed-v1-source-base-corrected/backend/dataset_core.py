"""Prompt planning for IdentitySeed face-LoRA datasets.

The generator has five reference photos, but a useful fine-tuning dataset needs
more than five near-duplicates.  This module creates a deterministic set of
portrait briefs that varies pose, light and setting while keeping the face
clearly visible.  It deliberately has no ComfyUI or FastAPI dependency so the
dataset contract stays testable.
"""

from __future__ import annotations

from dataclasses import dataclass

from identity_core import REFERENCE_ANGLES


@dataclass(frozen=True)
class DatasetPromptVariation:
    """One generated target image and its trainer-facing caption."""

    requested_angle: str
    prompt: str
    caption: str


# The first five prompts cover the exact camera views supplied by the user.
# Subsequent prompts introduce controlled lighting and scene diversity.  All
# descriptions stay in a portrait range: full-body or heavily obscured faces
# are much less useful for an identity LoRA.
_VARIATIONS: tuple[tuple[str, str, str], ...] = (
    ("front", "straight-on studio head-and-shoulders portrait, neutral expression, soft even key light, plain warm-grey background", "front-facing studio head-and-shoulders portrait, soft even light"),
    ("three_quarter_left", "three-quarter view from the left, relaxed expression, soft window daylight, clean indoor background", "three-quarter left portrait, soft window daylight"),
    ("three_quarter_right", "three-quarter view from the right, relaxed expression, soft window daylight, clean indoor background", "three-quarter right portrait, soft window daylight"),
    ("left_profile", "clear left profile portrait, neutral expression, diffuse studio light, simple background", "left profile portrait, diffuse studio light"),
    ("right_profile", "clear right profile portrait, neutral expression, diffuse studio light, simple background", "right profile portrait, diffuse studio light"),
    ("front", "front-facing close portrait beside a large window, natural skin texture, overcast daylight, shallow depth of field", "front-facing close portrait, overcast window daylight"),
    ("three_quarter_left", "three-quarter view from the left in a quiet coffee-shop interior, warm ambient light, face fully unobstructed", "three-quarter left portrait, warm indoor ambient light"),
    ("three_quarter_right", "three-quarter view from the right outdoors in open shade, natural daylight, soft neutral background", "three-quarter right portrait, outdoor open shade"),
    ("front", "front-facing editorial portrait with a subtle confident expression, cool softbox light, pale blue seamless background", "front-facing editorial portrait, cool softbox light"),
    ("left_profile", "left profile close portrait at golden hour, gentle rim light, face clearly visible, softly blurred park background", "left profile close portrait, golden-hour rim light"),
    ("right_profile", "right profile close portrait in soft cloudy daylight, natural hair and skin details, uncluttered urban background", "right profile close portrait, cloudy daylight"),
    ("three_quarter_left", "three-quarter view from the left, seated indoors near a textured wall, soft directional daylight, realistic camera photo", "three-quarter left portrait, directional daylight"),
    ("three_quarter_right", "three-quarter view from the right, gentle smile, warm evening lamp mixed with window light, face unobstructed", "three-quarter right portrait, mixed warm indoor light"),
    ("front", "front-facing close portrait after light rain, diffuse overcast light, natural complexion, no beauty retouching", "front-facing close portrait, overcast outdoor light"),
    ("front", "front-facing portrait with a calm serious expression, high-key studio light, clean white background, realistic skin texture", "front-facing high-key studio portrait"),
    ("three_quarter_left", "three-quarter view from the left, low-contrast cinematic indoor light, gentle shadow on one cheek, face fully visible", "three-quarter left portrait, low-contrast cinematic light"),
    ("three_quarter_right", "three-quarter view from the right, early morning window light, minimal natural makeup, softly blurred home interior", "three-quarter right portrait, early-morning window light"),
    ("left_profile", "left profile portrait with a relaxed smile, warm sunset light, simple outdoor background, clearly visible facial contour", "left profile portrait, warm sunset light"),
    ("right_profile", "right profile portrait in a modern studio, neutral daylight-balanced light, dark charcoal background, natural texture", "right profile portrait, neutral studio light"),
    ("front", "front-facing passport-style crop with a relaxed natural expression, flat diffuse daylight, plain light background", "front-facing passport-style crop, diffuse daylight"),
    ("three_quarter_left", "three-quarter view from the left, gentle backlight through a window, natural hair detail, face remains well exposed", "three-quarter left portrait, gentle window backlight"),
    ("three_quarter_right", "three-quarter view from the right in a shaded garden, soft green bokeh background, realistic candid camera photo", "three-quarter right portrait, shaded garden bokeh"),
    ("front", "front-facing clean beauty portrait with natural pores and small asymmetries retained, soft ring light, no filters", "front-facing natural-texture beauty portrait, soft ring light"),
    ("front", "front-facing close portrait in a neutral casual setting, direct eye contact, even indoor daylight, face sharply focused", "front-facing close portrait, even indoor daylight"),
)

_CYCLE_DETAILS = (
    ("casual understated clothing", "casual understated clothing"),
    ("simple dark top", "simple dark top"),
    ("clean neutral outfit", "clean neutral outfit"),
)


def _clean_text(value: str) -> str:
    return " ".join(value.split())


def build_dataset_variations(base_prompt: str, image_count: int) -> list[DatasetPromptVariation]:
    """Return deterministic, varied portrait targets for one identity.

    ``base_prompt`` is retained in every output so the user can steer the
    dataset toward their character's normal styling.  The rest of the prompt
    makes each target useful for face-LoRA training instead of asking for a
    generic artistic image.
    """

    cleaned = _clean_text(base_prompt)
    if not cleaned:
        raise ValueError("Dataset base prompt cannot be empty.")
    if image_count < 1:
        raise ValueError("At least one dataset image is required.")

    variations: list[DatasetPromptVariation] = []
    for index in range(image_count):
        requested_angle, scene, caption = _VARIATIONS[index % len(_VARIATIONS)]
        if requested_angle not in REFERENCE_ANGLES:  # Guard future template edits.
            raise ValueError(f"Unsupported dataset angle: {requested_angle}")
        outfit_prompt, outfit_caption = _CYCLE_DETAILS[(index // len(_VARIATIONS)) % len(_CYCLE_DETAILS)]
        prompt = (
            f"{cleaned}. Photorealistic single-person portrait, {scene}, {outfit_prompt}. "
            "Face is the central sharp subject; keep both eyes, nose, mouth, jawline and hairline visible when the pose allows. "
            "No sunglasses, face mask, hands covering the face, text, watermark, collage, exaggerated retouching, cartoon or illustration."
        )
        variations.append(
            DatasetPromptVariation(
                requested_angle=requested_angle,
                prompt=prompt,
                caption=f"{cleaned}, {caption}, {outfit_caption}",
            )
        )
    return variations
