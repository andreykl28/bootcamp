"""Pure-Python unit tests for exact NDCG@10 evaluation metric."""

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.metrics import compute_ndcg_at_10


class TestComputeNdcgAt10(unittest.TestCase):
    def test_perfect_ranking_multi_level(self) -> None:
        ndcg, n_pos = compute_ndcg_at_10(
            search_ids=["s1", "s1", "s1"],
            item_ids=["i3", "i1", "i0"],
            targets=[3, 1, 0],
            scores=[0.9, 0.5, 0.1],
        )
        self.assertEqual(n_pos, 1)
        self.assertAlmostEqual(ndcg, 1.0, places=12)

    def test_linear_gain_not_exponential(self) -> None:
        # Rank order by score: target=1 at rank 1, target=3 at rank 2
        ndcg, n_pos = compute_ndcg_at_10(
            search_ids=["s1", "s1"],
            item_ids=["a", "b"],
            targets=[1, 3],
            scores=[10.0, 5.0],
        )
        d1 = 1.0 / math.log2(2)
        d2 = 1.0 / math.log2(3)
        expected = (1.0 * d1 + 3.0 * d2) / (3.0 * d1 + 1.0 * d2)
        self.assertEqual(n_pos, 1)
        self.assertAlmostEqual(ndcg, expected, places=12)

    def test_tie_break_lexicographic_item_id(self) -> None:
        # Equal scores -> lexicographically smaller item_id ("10" < "2" < "a") wins
        ndcg, n_pos = compute_ndcg_at_10(
            search_ids=["s1", "s1", "s1"],
            item_ids=["2", "10", "a"],
            targets=[3, 0, 1],
            scores=[0.5, 0.5, 0.5],
        )
        # Predicted order: "10"(0), "2"(3), "a"(1)
        d1, d2, d3 = 1.0 / math.log2(2), 1.0 / math.log2(3), 1.0 / math.log2(4)
        expected = (0.0 * d1 + 3.0 * d2 + 1.0 * d3) / (3.0 * d1 + 1.0 * d2)
        self.assertEqual(n_pos, 1)
        self.assertAlmostEqual(ndcg, expected, places=12)

    def test_signed_zero_tie_break(self) -> None:
        ndcg, n_pos = compute_ndcg_at_10(
            search_ids=["s1", "s1"],
            item_ids=["b", "a"],
            targets=[3, 0],
            scores=[-0.0, 0.0],
        )
        # -0.0 == 0.0, so "a" (target=0) precedes "b" (target=3)
        expected = (3.0 / math.log2(3)) / (3.0 / math.log2(2))
        self.assertEqual(n_pos, 1)
        self.assertAlmostEqual(ndcg, expected, places=12)

    def test_all_zero_searches_excluded(self) -> None:
        ndcg, n_pos = compute_ndcg_at_10(
            search_ids=["z1", "z1", "p1", "p1"],
            item_ids=["a", "b", "c", "d"],
            targets=[0, 0, 0, 1],
            scores=[0.9, 0.1, 0.8, 0.2],
        )
        expected = (1.0 / math.log2(3)) / (1.0 / math.log2(2))
        self.assertEqual(n_pos, 1)
        self.assertAlmostEqual(ndcg, expected, places=12)

        ndcg_zero, n_pos_zero = compute_ndcg_at_10(
            search_ids=["z1", "z1"],
            item_ids=["a", "b"],
            targets=[0, 0],
            scores=[1.0, 0.0],
        )
        self.assertEqual(n_pos_zero, 0)
        self.assertEqual(ndcg_zero, 0.0)

    def test_cutoff_10_truncation(self) -> None:
        # Positive item pushed to rank 11 yields 0 DCG@10
        item_ids = [f"item_{i:02d}" for i in range(12)]
        targets = [0] * 11 + [3]
        scores = [float(12 - i) for i in range(12)]
        ndcg, n_pos = compute_ndcg_at_10(["s1"] * 12, item_ids, targets, scores)
        self.assertEqual(n_pos, 1)
        self.assertEqual(ndcg, 0.0)

        # 12 positive items -> IDCG sums only top 10
        ndcg_full, n_pos_full = compute_ndcg_at_10(["s1"] * 12, item_ids, [1] * 12, scores)
        self.assertEqual(n_pos_full, 1)
        self.assertAlmostEqual(ndcg_full, 1.0, places=12)

    def test_non_contiguous_search_ids_and_singleton_search(self) -> None:
        ndcg, n_pos = compute_ndcg_at_10(
            search_ids=["s1", "s2", "s1", "s3"],
            item_ids=["a", "x", "b", "solo"],
            targets=[1, 0, 3, 1],
            scores=[0.1, 0.5, 0.9, 0.2],
        )
        self.assertEqual(n_pos, 2)
        self.assertAlmostEqual(ndcg, 1.0, places=12)

    def test_custom_cutoff(self) -> None:
        # Target=3 at rank 3 contributes when cutoff=3, excluded when cutoff=2
        ndcg3, _ = compute_ndcg_at_10(["s1"] * 3, ["a", "b", "c"], [0, 0, 3], [0.9, 0.8, 0.1], cutoff=3)
        self.assertAlmostEqual(ndcg3, (3.0 / math.log2(4)) / (3.0 / math.log2(2)), places=12)
        ndcg2, _ = compute_ndcg_at_10(["s1"] * 3, ["a", "b", "c"], [0, 0, 3], [0.9, 0.8, 0.1], cutoff=2)
        self.assertEqual(ndcg2, 0.0)

    def test_empty_and_validation_errors(self) -> None:
        self.assertEqual(compute_ndcg_at_10([], [], [], []), (0.0, 0))
        with self.assertRaises(ValueError):
            compute_ndcg_at_10(["s1"], ["a", "b"], [1], [0.5])
        with self.assertRaises(ValueError):
            compute_ndcg_at_10(["s1"], ["a"], [1], [0.5], cutoff=0)
        with self.assertRaises(ValueError):
            compute_ndcg_at_10(["s1"], ["a"], [1], [float("nan")])
        with self.assertRaises(ValueError):
            compute_ndcg_at_10(["s1"], ["a"], [1], [float("inf")])
        with self.assertRaises(ValueError):
            compute_ndcg_at_10(["s1"], ["a"], [float("nan")], [0.5])


if __name__ == "__main__":
    unittest.main()
