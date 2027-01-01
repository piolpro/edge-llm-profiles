import unittest
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from edge_llm_profiles.core import memory_requirement, recommend, score_profile, PROFILES

class ProfileTests(unittest.TestCase):
    def test_requirement_positive(self):
        req = memory_requirement(PROFILES[1], 8192)
        self.assertGreater(req["total_gib"], req["kv_gib"])

    def test_small_vram_penalizes_large(self):
        rows = recommend(8, context=8192)
        self.assertEqual(rows[0]["rank"], 1)
        self.assertLessEqual(rows[0]["requirement"]["total_gib"], 8)

    def test_score_shape(self):
        row = score_profile(PROFILES[0], 16)
        self.assertIn("rationale", row)
        self.assertTrue(row["fits_vram"])

    def test_invalid_limits(self):
        for args in [(float("nan"), None, 1), (-1, None, 1), (12, float("inf"), 1), (12, 16, -8192)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                recommend(*args)

if __name__ == "__main__":
    unittest.main()
