"""Build a strict multi-reference training manifest for a future IdentitySeed adapter.

Expected dataset layout:

dataset/
  person_001/
    references/
      front.jpg
      three_quarter_left.jpg
      three_quarter_right.jpg
      left_profile.jpg
      right_profile.jpg
    targets/
      0001.jpg
      0002.jpg
    captions.json                 # optional: {"0001.jpg": "portrait ..."}

The output is JSONL. It is intentionally trainer-neutral so it can be used
after we choose a stable FLUX.2 fine-tuning implementation rather than being
locked to a made-up trainer config.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# The script is invoked from the training folder, so add the sibling backend
# package explicitly instead of requiring the caller to manipulate PYTHONPATH.
BACKEND_ROOT = Path(__file__).resolve().parents[1] / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from identity_core import REFERENCE_ANGLES


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES


def find_reference(reference_directory: Path, angle: str) -> Path | None:
    for suffix in IMAGE_SUFFIXES:
        candidate = reference_directory / f"{angle}{suffix}"
        if candidate.is_file():
            return candidate
    return None


def read_captions(person_directory: Path) -> dict[str, str]:
    path = person_directory / "captions.json"
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid captions.json: {path}") from exc
    if not isinstance(payload, dict) or not all(isinstance(key, str) and isinstance(value, str) for key, value in payload.items()):
        raise ValueError(f"captions.json must map target filenames to text: {path}")
    return payload


def build_manifest(dataset_root: Path, output_path: Path) -> tuple[int, list[str]]:
    records: list[dict[str, object]] = []
    errors: list[str] = []
    for person_directory in sorted(path for path in dataset_root.iterdir() if path.is_dir()):
        references_directory = person_directory / "references"
        targets_directory = person_directory / "targets"
        references = [find_reference(references_directory, angle) for angle in REFERENCE_ANGLES]
        missing = [angle for angle, reference in zip(REFERENCE_ANGLES, references, strict=True) if reference is None]
        if missing:
            errors.append(f"{person_directory.name}: missing references: {', '.join(missing)}")
            continue
        if not targets_directory.is_dir():
            errors.append(f"{person_directory.name}: missing targets directory")
            continue
        captions = read_captions(person_directory)
        targets = sorted(path for path in targets_directory.iterdir() if image_file(path))
        if not targets:
            errors.append(f"{person_directory.name}: no target images")
            continue
        for target in targets:
            records.append(
                {
                    "identity_id": person_directory.name,
                    "reference_images": [str(reference.relative_to(dataset_root)).replace("\\", "/") for reference in references if reference],
                    "target_image": str(target.relative_to(dataset_root)).replace("\\", "/"),
                    "prompt": captions.get(target.name, "realistic portrait of the same identity"),
                }
            )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
    return len(records), errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Build an IdentitySeed multi-reference JSONL manifest.")
    parser.add_argument("--dataset", type=Path, required=True, help="Dataset root containing one directory per identity.")
    parser.add_argument("--output", type=Path, required=True, help="JSONL path to create.")
    args = parser.parse_args()
    if not args.dataset.is_dir():
        parser.error(f"Dataset directory does not exist: {args.dataset}")
    count, errors = build_manifest(args.dataset, args.output)
    print(f"Wrote {count} training records to {args.output}")
    for error in errors:
        print(f"WARNING: {error}")
    return 0 if count else 2


if __name__ == "__main__":
    raise SystemExit(main())
