import unittest

from specpilot.memory import estimate_kv_gib, estimate_memory


class MemoryTests(unittest.TestCase):
    def test_llama_gqa_uses_k_and_v_and_kv_heads(self):
        self.assertEqual(estimate_kv_gib(1, 512, 512), 0.125)
        self.assertEqual(estimate_kv_gib(16, 8192, 512), 17.0)

    def test_qwen_head_dim_is_explicit(self):
        llama = estimate_kv_gib(1, 512, 512)
        qwen = estimate_kv_gib(1, 512, 512, layers=36, kv_heads=8, head_dim=128)
        self.assertEqual(qwen / llama, 36 / 32)

    def test_unknown_overheads_cannot_produce_fits_claim(self):
        estimate = estimate_memory()
        self.assertEqual(estimate["capacity_status"], "unknown")
        self.assertIsNone(estimate["total_estimate_gib"])
        self.assertIn("cuda_graph", estimate["unknown_components"])
        self.assertIn("workspace", estimate["unknown_components"])
        self.assertFalse(estimate["measured"])
        self.assertFalse(estimate["allocation_verified"])

    def test_known_excess_and_complete_estimate_are_distinct(self):
        large = estimate_memory(16, 8192, 512)
        self.assertEqual(large["capacity_status"], "estimated_exceeds_capacity")
        complete = estimate_memory(draft_parameters=0, draft_kv_gib=0,
                                   cuda_graph_gib=1.0, workspace_gib=2.0)
        self.assertEqual(complete["capacity_status"], "estimated_within_capacity")
        self.assertIsNotNone(complete["total_estimate_gib"])
        self.assertFalse(complete["allocation_verified"])

    def test_invalid_inputs_fail_instead_of_nan_estimates(self):
        for invalid in (True, -1, 1.5):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                estimate_kv_gib(invalid, 512, 512)
        for invalid in (float("nan"), float("inf"), -1, True):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                estimate_memory(cuda_graph_gib=invalid)


if __name__ == "__main__":
    unittest.main()
