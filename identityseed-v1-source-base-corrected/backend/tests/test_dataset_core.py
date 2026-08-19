import json
import unittest
from pathlib import Path

from dataset_core import build_dataset_variations
from identity_core import REFERENCE_ANGLES, Reference, patch_workflow, validate_bindings


class DatasetCoreTests(unittest.TestCase):
    def test_first_five_variations_cover_each_reference_view(self) -> None:
        variations = build_dataset_variations("realistic everyday portrait", 8)
        self.assertEqual([item.requested_angle for item in variations[:5]], list(REFERENCE_ANGLES))

    def test_variations_keep_user_style_and_dataset_safety_constraints(self) -> None:
        variation = build_dataset_variations("natural red-haired portrait", 1)[0]
        self.assertIn("natural red-haired portrait", variation.prompt)
        self.assertIn("No sunglasses", variation.prompt)
        self.assertIn("front-facing", variation.caption)

    def test_empty_prompt_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            build_dataset_variations("   ", 8)


class DatasetWorkflowContractTests(unittest.TestCase):
    def test_supplied_flux2_dataset_graph_has_a_complete_binding_map(self) -> None:
        backend_root = Path(__file__).resolve().parents[1]
        workflow = json.loads((backend_root / "workflows" / "Flux2-dataset_api.json").read_text(encoding="utf-8"))
        bindings = json.loads((backend_root / "workflows" / "identityseed.flux2-dataset.bindings.json").read_text(encoding="utf-8"))
        self.assertEqual(validate_bindings(bindings), [])
        references = [Reference(angle=angle, comfy_name=f"uploaded-{angle}.png") for angle in REFERENCE_ANGLES]
        patched = patch_workflow(
            workflow,
            bindings,
            prompt="natural realistic portrait",
            width=768,
            height=1024,
            seed=123,
            identity_strength=0.98,
            references=references,
            requested_angle="three_quarter_left",
        )
        self.assertEqual(patched["1"]["inputs"]["image"], "uploaded-front.png")
        self.assertEqual(patched["5"]["inputs"]["image"], "uploaded-right_profile.png")
        self.assertEqual(patched["25"]["inputs"]["noise_seed"], 123)
        self.assertIn("three-quarter view from the left", patched["23"]["inputs"]["text"])

    def test_light_dataset_graph_resizes_all_five_references_before_encoding(self) -> None:
        backend_root = Path(__file__).resolve().parents[1]
        workflow = json.loads((backend_root / "workflows" / "Flux2-dataset_light_api.json").read_text(encoding="utf-8"))
        for index in range(5):
            resize = workflow[str(10 + index)]
            encode = workflow[str(30 + index)]
            self.assertEqual(resize["class_type"], "ImageScaleToTotalPixels")
            self.assertEqual(resize["inputs"]["megapixels"], 0.35)
            self.assertEqual(encode["inputs"]["pixels"], [str(10 + index), 0])


if __name__ == "__main__":
    unittest.main()
