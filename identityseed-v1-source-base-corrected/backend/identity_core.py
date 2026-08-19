"""Pure five-reference identity logic used by the IdentitySeed service.

This module intentionally knows nothing about FastAPI, ComfyUI, or a specific
image model. It makes the non-negotiable parts of the product testable: all
five views must be used, the requested view chooses the best anchor, and
candidate seeds are deterministic when the user supplies a seed.
"""

from __future__ import annotations

import secrets
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Sequence


REFERENCE_ANGLES = (
    "front",
    "three_quarter_left",
    "three_quarter_right",
    "left_profile",
    "right_profile",
)

ANGLE_LABELS = {
    "front": "front-facing",
    "three_quarter_left": "three-quarter view from the left",
    "three_quarter_right": "three-quarter view from the right",
    "left_profile": "left profile",
    "right_profile": "right profile",
}


@dataclass(frozen=True)
class Reference:
    angle: str
    comfy_name: str


def validate_reference_angles(angles: Iterable[str]) -> list[str]:
    """Ensure a reference set contains each required view exactly once."""

    result = list(angles)
    if len(result) != len(REFERENCE_ANGLES):
        raise ValueError("Exactly five reference images are required.")
    if set(result) != set(REFERENCE_ANGLES):
        raise ValueError("References must cover front, both three-quarter views, and both profiles.")
    return result


def choose_anchor(references: Iterable[Reference], requested_angle: str) -> Reference:
    """Use the matching view as an anchor, falling back to the front image."""

    items = list(references)
    if requested_angle not in ANGLE_LABELS:
        raise ValueError(f"Unsupported requested angle: {requested_angle}")
    for reference in items:
        if reference.angle == requested_angle:
            return reference
    for reference in items:
        if reference.angle == "front":
            return reference
    raise ValueError("The project does not contain a front reference.")


def build_identity_prompt(prompt: str, requested_angle: str, identity_strength: float = 0.92) -> str:
    """Build a fixed identity instruction around the user's scene request."""

    if requested_angle not in ANGLE_LABELS:
        raise ValueError(f"Unsupported requested angle: {requested_angle}")
    cleaned = " ".join(prompt.split())
    if not cleaned:
        raise ValueError("Prompt cannot be empty.")
    if not 0.1 <= identity_strength <= 1.5:
        raise ValueError("Identity strength must be between 0.1 and 1.5.")
    identity_priority = (
        "Treat reference identity as the highest priority."
        if identity_strength >= 0.85
        else "Keep the reference identity while allowing more scene stylization."
    )
    return (
        "IdentitySeed identity instruction: all five supplied reference images show the same person. "
        "Use the complete multi-angle set to preserve that exact identity, not merely the closest single image. "
        "Preserve face shape, eye spacing, eye shape, nose, lips, jawline, hairline, apparent age, "
        "natural asymmetry, and realistic skin texture. Do not substitute another person, create a doll-like "
        "face, or over-smooth the skin. The reference photos define identity only; scene, outfit, lighting, "
        "pose, and background may change. "
        f"Reference priority: {identity_priority} "
        f"Requested camera view: {ANGLE_LABELS[requested_angle]}. "
        f"Scene request: {cleaned}"
    )


def candidate_seeds(
    seed: int,
    candidate_count: int,
    *,
    random_bits: Callable[[int], int] = secrets.randbits,
) -> list[int]:
    """Return spaced seeds so four candidates do not accidentally repeat.

    A zero seed means "choose a new random base seed" in the mobile UI. A
    non-zero seed makes the sequence reproducible, which makes it possible to
    regenerate a preferred candidate later.
    """

    if candidate_count < 1:
        raise ValueError("At least one candidate is required.")
    if seed < 0 or seed >= 2**63:
        raise ValueError("Seed must be between 0 and 2^63 - 1.")
    maximum = 2**63 - 1
    base = seed or random_bits(63)
    if base == 0:
        base = 1
    # A non-trivial odd increment prevents sequential samples from landing on
    # the same local trajectory in samplers that handle nearby seeds similarly.
    return [((base + index * 104_729) % maximum) or 1 for index in range(candidate_count)]


def reference_weights(requested_angle: str) -> dict[str, float]:
    """Weights for the local face-similarity re-ranker.

    The front reference stays important in every view. The matching side gets
    a larger share so a profile render is not rejected merely because its face
    embedding differs from a frontal photo.
    """

    if requested_angle not in ANGLE_LABELS:
        raise ValueError(f"Unsupported requested angle: {requested_angle}")
    if requested_angle == "front":
        return {
            "front": 0.40,
            "three_quarter_left": 0.20,
            "three_quarter_right": 0.20,
            "left_profile": 0.10,
            "right_profile": 0.10,
        }
    if requested_angle == "three_quarter_left":
        return {
            "front": 0.30,
            "three_quarter_left": 0.32,
            "three_quarter_right": 0.10,
            "left_profile": 0.22,
            "right_profile": 0.06,
        }
    if requested_angle == "three_quarter_right":
        return {
            "front": 0.30,
            "three_quarter_left": 0.10,
            "three_quarter_right": 0.32,
            "left_profile": 0.06,
            "right_profile": 0.22,
        }
    if requested_angle == "left_profile":
        return {
            "front": 0.28,
            "three_quarter_left": 0.30,
            "three_quarter_right": 0.08,
            "left_profile": 0.30,
            "right_profile": 0.04,
        }
    return {
        "front": 0.28,
        "three_quarter_left": 0.08,
        "three_quarter_right": 0.30,
        "left_profile": 0.04,
        "right_profile": 0.30,
    }


def rank_candidate_indexes(scores: Sequence[float | None]) -> list[int]:
    """Return candidate indexes ordered by a real score, preserving fallback order.

    ``None`` means that the local face verifier was disabled or could not find
    a face. Those candidates stay after scored results and retain generation
    order rather than receiving an invented similarity value.
    """

    return sorted(
        range(len(scores)),
        key=lambda index: (
            scores[index] is not None,
            scores[index] if scores[index] is not None else -2.0,
            -index,
        ),
        reverse=True,
    )


def _binding_items(binding: Any) -> list[dict[str, Any]]:
    """Normalize a single binding or a fan-out binding for shared controls."""

    if isinstance(binding, dict):
        return [binding]
    if isinstance(binding, list) and all(isinstance(item, dict) for item in binding):
        return binding
    return []


def _set_input(workflow: dict[str, Any], binding: Any, value: Any) -> None:
    entries = _binding_items(binding)
    if not entries:
        raise ValueError("Each binding needs node_id and input.")
    for entry in entries:
        node_id = str(entry.get("node_id", "")).strip()
        input_name = entry.get("input")
        if not node_id or not isinstance(input_name, str) or not input_name.strip():
            raise ValueError("Each binding needs node_id and input.")
        try:
            node = workflow[node_id]
            inputs = node["inputs"]
        except KeyError as exc:
            raise ValueError(f"Workflow does not contain bound node {node_id}.") from exc
        inputs[input_name] = value


def _binding_is_configured(binding: Any) -> bool:
    entries = _binding_items(binding)
    if not entries:
        return False
    for entry in entries:
        node_id = str(entry.get("node_id", "")).strip()
        input_name = entry.get("input")
        if not node_id or not isinstance(input_name, str) or not input_name.strip():
            return False
        # Keep an unedited example binding from looking "ready" in the app.
        placeholder_markers = ("NODE_ID", "REPLACE", "YOUR_")
        if any(marker in node_id.upper() for marker in placeholder_markers):
            return False
    return True


def validate_bindings(bindings: dict[str, Any]) -> list[str]:
    """Return every incomplete API-workflow binding instead of failing late."""

    missing: list[str] = []
    for key in ("prompt", "width", "height", "seed"):
        if not _binding_is_configured(bindings.get(key)):
            missing.append(key)
    reference_bindings = bindings.get("references")
    if not isinstance(reference_bindings, dict):
        missing.extend(f"references.{angle}" for angle in REFERENCE_ANGLES)
    else:
        missing.extend(
            f"references.{angle}"
            for angle in REFERENCE_ANGLES
            if not _binding_is_configured(reference_bindings.get(angle))
        )
    return missing


def patch_workflow(
    workflow: dict[str, Any],
    bindings: dict[str, Any],
    *,
    prompt: str,
    width: int,
    height: int,
    seed: int,
    identity_strength: float,
    references: Iterable[Reference],
    requested_angle: str,
) -> dict[str, Any]:
    """Inject one fully-specified IdentitySeed generation into a ComfyUI API graph."""

    missing = validate_bindings(bindings)
    if missing:
        raise ValueError("Identity workflow is not fully configured: " + ", ".join(missing))

    reference_items = list(references)
    validate_reference_angles(reference.angle for reference in reference_items)
    result = deepcopy(workflow)
    by_angle = {reference.angle: reference.comfy_name for reference in reference_items}
    _set_input(result, bindings["prompt"], build_identity_prompt(prompt, requested_angle, identity_strength))
    _set_input(result, bindings["width"], width)
    _set_input(result, bindings["height"], height)
    _set_input(result, bindings["seed"], seed)
    # Native Flux.2 reference conditioning has no separate weight input. Older
    # graphs may still expose one, so retain it as an optional compatibility hook.
    if _binding_is_configured(bindings.get("identity_strength")):
        _set_input(result, bindings["identity_strength"], identity_strength)
    if _binding_is_configured(bindings.get("anchor_image")):
        _set_input(result, bindings["anchor_image"], choose_anchor(reference_items, requested_angle).comfy_name)
    for angle in REFERENCE_ANGLES:
        _set_input(result, bindings["references"][angle], by_angle[angle])
    if _binding_is_configured(bindings.get("requested_angle")):
        _set_input(result, bindings["requested_angle"], requested_angle)
    return result
