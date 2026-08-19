import json
import unittest
from pathlib import Path

from universal_core import VisualReference, build_universal_reference_prompt, patch_universal_workflow, validate_universal_bindings


def binding(node_id: str, input_name: str = "value") -> dict[str, str]:
    return {"node_id": node_id, "input": input_name}


class UniversalCoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.workflow = {str(index): {"inputs": {"value": None}} for index in range(1, 31)}
        self.workflow["60"] = {"inputs": {"positive": None, "negative": None}}
        self.bindings = {
            "prompt": binding("20"),
            "width": binding("21"),
            "height": binding("22"),
            "seed": binding("23"),
            "references": {str(index): binding(str(index), "value") for index in range(1, 11)},
            "conditioning_chain": {
                "positive_nodes": [str(index) for index in range(40, 50)],
                "negative_nodes": [str(index) for index in range(50, 60)],
                "guider": {"node_id": "60", "positive_input": "positive", "negative_input": "negative"},
            },
        }

    def test_prompt_keeps_numbered_reference_roles(self) -> None:
        references = [
            VisualReference(index=1, label="black handbag", comfy_name="bag.png"),
            VisualReference(index=2, label="brand logo", comfy_name="logo.png"),
        ]
        prompt = build_universal_reference_prompt("put the logo from reference 2 on the bag from reference 1", references)
        self.assertIn("Reference 1: black handbag", prompt)
        self.assertIn("Reference 2: brand logo", prompt)

    def test_two_references_disconnect_unused_reference_branches(self) -> None:
        references = [
            VisualReference(index=1, label="bag", comfy_name="bag.png"),
            VisualReference(index=2, label="logo", comfy_name="logo.png"),
        ]
        result = patch_universal_workflow(
            self.workflow,
            self.bindings,
            prompt="product card",
            width=768,
            height=1024,
            seed=77,
            references=references,
        )
        self.assertEqual(result["1"]["inputs"]["value"], "bag.png")
        self.assertEqual(result["2"]["inputs"]["value"], "logo.png")
        self.assertEqual(result["60"]["inputs"]["positive"], ["41", 0])
        self.assertEqual(result["60"]["inputs"]["negative"], ["51", 0])
        self.assertIsNone(result["3"]["inputs"]["value"])

    def test_binding_requires_all_ten_reference_slots(self) -> None:
        del self.bindings["references"]["10"]
        self.assertIn("references.10", validate_universal_bindings(self.bindings))

    def test_included_ten_reference_workflow_can_run_with_two_active_inputs(self) -> None:
        backend_root = Path(__file__).resolve().parents[1]
        workflow = json.loads((backend_root / "workflows" / "IdentitySeed_Flux2Klein4B_Universal10Ref_Light_api.json").read_text(encoding="utf-8"))
        bindings = json.loads((backend_root / "workflows" / "identityseed.flux2-klein-universal10ref.bindings.json").read_text(encoding="utf-8"))
        self.assertEqual(validate_universal_bindings(bindings), [])
        result = patch_universal_workflow(
            workflow,
            bindings,
            prompt="put the logo from reference 2 on the bag from reference 1 for a product card",
            width=1024,
            height=1024,
            seed=42,
            references=[
                VisualReference(index=1, label="black handbag", comfy_name="bag.png"),
                VisualReference(index=2, label="white logo", comfy_name="logo.png"),
            ],
        )
        self.assertEqual(result["1"]["inputs"]["image"], "bag.png")
        self.assertEqual(result["2"]["inputs"]["image"], "logo.png")
        self.assertEqual(result["60"]["inputs"]["positive"], ["41", 0])
        self.assertEqual(result["60"]["inputs"]["negative"], ["51", 0])


if __name__ == "__main__":
    unittest.main()
