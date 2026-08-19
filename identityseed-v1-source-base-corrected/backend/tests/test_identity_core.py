import unittest

from identity_core import (
    REFERENCE_ANGLES,
    Reference,
    build_identity_prompt,
    candidate_seeds,
    patch_workflow,
    rank_candidate_indexes,
    reference_weights,
    validate_bindings,
    validate_reference_angles,
)


def binding(node_id: str, input_name: str = "value") -> dict[str, str]:
    return {"node_id": node_id, "input": input_name}


class IdentityCoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.references = [Reference(angle=angle, comfy_name=f"{angle}.jpg") for angle in REFERENCE_ANGLES]
        self.workflow = {str(index): {"inputs": {"value": None}} for index in range(1, 12)}
        self.bindings = {
            "prompt": binding("1"),
            "width": binding("2"),
            "height": binding("3"),
            "seed": binding("4"),
            "identity_strength": binding("5"),
            "anchor_image": binding("6"),
            "references": {angle: binding(str(7 + index)) for index, angle in enumerate(REFERENCE_ANGLES)},
        }

    def test_requires_each_reference_angle_once(self) -> None:
        self.assertEqual(validate_reference_angles(REFERENCE_ANGLES), list(REFERENCE_ANGLES))
        with self.assertRaises(ValueError):
            validate_reference_angles(["front"] * 5)

    def test_patches_all_reference_inputs_and_matching_anchor(self) -> None:
        result = patch_workflow(
            self.workflow,
            self.bindings,
            prompt="portrait in a studio",
            width=1024,
            height=1024,
            seed=42,
            identity_strength=0.92,
            references=self.references,
            requested_angle="left_profile",
        )
        self.assertEqual(result["6"]["inputs"]["value"], "left_profile.jpg")
        self.assertEqual(result["11"]["inputs"]["value"], "right_profile.jpg")
        self.assertIn("natural asymmetry", result["1"]["inputs"]["value"])
        self.assertEqual(self.workflow["6"]["inputs"]["value"], None)

    def test_identity_prompt_includes_requested_view_and_user_scene(self) -> None:
        prompt = build_identity_prompt("cinematic portrait", "three_quarter_right")
        self.assertIn("three-quarter view from the right", prompt)
        self.assertIn("cinematic portrait", prompt)

    def test_one_control_can_patch_multiple_workflow_nodes(self) -> None:
        self.bindings["width"] = [binding("2"), binding("3")]
        self.bindings["height"] = binding("4")
        result = patch_workflow(
            self.workflow,
            self.bindings,
            prompt="portrait in a studio",
            width=768,
            height=1024,
            seed=42,
            identity_strength=0.92,
            references=self.references,
            requested_angle="front",
        )
        self.assertEqual(result["2"]["inputs"]["value"], 768)
        self.assertEqual(result["3"]["inputs"]["value"], 768)

    def test_zero_seed_is_random_but_a_nonzero_seed_is_repeatable(self) -> None:
        self.assertEqual(candidate_seeds(123, 4), [123, 104852, 209581, 314310])
        self.assertEqual(candidate_seeds(0, 3, random_bits=lambda _bits: 555), [555, 105284, 210013])

    def test_re_rank_prefers_real_scores_and_keeps_unscored_order(self) -> None:
        self.assertEqual(rank_candidate_indexes([None, 0.81, 0.92, None]), [2, 1, 0, 3])
        self.assertEqual(rank_candidate_indexes([None, None, None]), [0, 1, 2])

    def test_profile_weighting_prioritizes_the_matching_side(self) -> None:
        weights = reference_weights("left_profile")
        self.assertGreater(weights["left_profile"], weights["right_profile"])
        self.assertAlmostEqual(sum(weights.values()), 1.0)

    def test_example_placeholders_do_not_count_as_ready_bindings(self) -> None:
        self.bindings["prompt"] = binding("PROMPT_NODE_ID", "text")
        missing = validate_bindings(self.bindings)
        self.assertIn("prompt", missing)


if __name__ == "__main__":
    unittest.main()
