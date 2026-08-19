"""Pure logic for Flux.2 generation from one to ten arbitrary references.

Unlike the five-angle identity pipeline, this mode does not assume that every
image is a face.  A reference may be a person, an outfit, a bag, a product or
a logo.  The role written by the user is added to the prompt so the model knows
which visual element it should take from each numbered image.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Iterable


MAX_UNIVERSAL_REFERENCES = 10


@dataclass(frozen=True)
class VisualReference:
    index: int
    label: str
    comfy_name: str


def _clean_text(value: str) -> str:
    return " ".join(value.split())


def validate_visual_references(references: Iterable[VisualReference]) -> list[VisualReference]:
    items = list(references)
    if not 1 <= len(items) <= MAX_UNIVERSAL_REFERENCES:
        raise ValueError(f"Provide between 1 and {MAX_UNIVERSAL_REFERENCES} visual references.")
    indexes = [item.index for item in items]
    if indexes != list(range(1, len(items) + 1)):
        raise ValueError("Visual references must be numbered sequentially from 1.")
    if any(not _clean_text(item.label) for item in items):
        raise ValueError("Every visual reference needs a role or short description.")
    if any(not item.comfy_name for item in items):
        raise ValueError("Every visual reference needs an uploaded ComfyUI filename.")
    return items


def build_universal_reference_prompt(prompt: str, references: Iterable[VisualReference]) -> str:
    """Build a numbered, role-aware prompt for arbitrary reference assets."""

    cleaned = _clean_text(prompt)
    items = validate_visual_references(references)
    if not cleaned:
        raise ValueError("Prompt cannot be empty.")
    assignments = "; ".join(f"Reference {item.index}: {_clean_text(item.label)}" for item in items)
    return (
        "IdentitySeed multi-reference instruction: use the supplied images as distinct visual references, "
        "not as unrelated inspiration. Respect the user's requested assignment for each numbered reference. "
        "Preserve the requested visual attributes from each relevant source: a person's identity, body or outfit; "
        "a product's shape, material and colors; or a logo's recognizable graphic character. Do not blend subjects "
        "unless the request explicitly asks for it. Keep the final composition coherent, photorealistic and free of "
        "text artefacts or unintended watermarks. "
        f"Reference assignments: {assignments}. "
        f"User request: {cleaned}"
    )


def _binding_items(binding: Any) -> list[dict[str, Any]]:
    if isinstance(binding, dict):
        return [binding]
    if isinstance(binding, list) and all(isinstance(item, dict) for item in binding):
        return binding
    return []


def _binding_is_configured(binding: Any) -> bool:
    entries = _binding_items(binding)
    if not entries:
        return False
    for entry in entries:
        node_id = str(entry.get("node_id", "")).strip()
        input_name = entry.get("input")
        if not node_id or not isinstance(input_name, str) or not input_name.strip():
            return False
        if any(marker in node_id.upper() for marker in ("NODE_ID", "REPLACE", "YOUR_")):
            return False
    return True


def _set_input(workflow: dict[str, Any], binding: Any, value: Any) -> None:
    entries = _binding_items(binding)
    if not entries:
        raise ValueError("Each binding needs node_id and input.")
    for entry in entries:
        node_id = str(entry["node_id"])
        input_name = str(entry["input"])
        try:
            workflow[node_id]["inputs"][input_name] = value
        except KeyError as exc:
            raise ValueError(f"Workflow does not contain bound node {node_id}.") from exc


def _chain_is_configured(chain: Any) -> bool:
    if not isinstance(chain, dict):
        return False
    positive = chain.get("positive_nodes")
    negative = chain.get("negative_nodes")
    guider = chain.get("guider")
    if not (
        isinstance(positive, list)
        and isinstance(negative, list)
        and len(positive) == MAX_UNIVERSAL_REFERENCES
        and len(negative) == MAX_UNIVERSAL_REFERENCES
        and all(isinstance(node, str) and node.strip() for node in positive + negative)
        and isinstance(guider, dict)
    ):
        return False
    return all(isinstance(guider.get(key), str) and guider[key].strip() for key in ("node_id", "positive_input", "negative_input"))


def validate_universal_bindings(bindings: dict[str, Any]) -> list[str]:
    missing: list[str] = []
    for key in ("prompt", "width", "height", "seed"):
        if not _binding_is_configured(bindings.get(key)):
            missing.append(key)
    references = bindings.get("references")
    if not isinstance(references, dict):
        missing.extend(f"references.{index}" for index in range(1, MAX_UNIVERSAL_REFERENCES + 1))
    else:
        missing.extend(
            f"references.{index}"
            for index in range(1, MAX_UNIVERSAL_REFERENCES + 1)
            if not _binding_is_configured(references.get(str(index)))
        )
    if not _chain_is_configured(bindings.get("conditioning_chain")):
        missing.append("conditioning_chain")
    return missing


def patch_universal_workflow(
    workflow: dict[str, Any],
    bindings: dict[str, Any],
    *,
    prompt: str,
    width: int,
    height: int,
    seed: int,
    references: Iterable[VisualReference],
) -> dict[str, Any]:
    """Patch only active visual inputs and skip unused workflow branches."""

    missing = validate_universal_bindings(bindings)
    if missing:
        raise ValueError("Universal workflow is not fully configured: " + ", ".join(missing))
    items = validate_visual_references(references)
    result = deepcopy(workflow)
    _set_input(result, bindings["prompt"], build_universal_reference_prompt(prompt, items))
    _set_input(result, bindings["width"], width)
    _set_input(result, bindings["height"], height)
    _set_input(result, bindings["seed"], seed)
    for item in items:
        _set_input(result, bindings["references"][str(item.index)], item.comfy_name)

    chain = bindings["conditioning_chain"]
    guider = chain["guider"]
    active_index = len(items) - 1
    try:
        guider_inputs = result[guider["node_id"]]["inputs"]
        guider_inputs[guider["positive_input"]] = [chain["positive_nodes"][active_index], 0]
        guider_inputs[guider["negative_input"]] = [chain["negative_nodes"][active_index], 0]
    except KeyError as exc:
        raise ValueError("Universal workflow does not contain the configured guider node.") from exc
    return result
