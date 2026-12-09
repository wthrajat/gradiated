"""CPU tests for fast_forward's settings and graph warmup classes (no torch needed)."""

import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("fast_forward", ROOT / "fast_forward.py")
fast_forward = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fast_forward)


class FlagTests(unittest.TestCase):
    def test_all_four_changes_by_default(self):
        self.assertEqual(fast_forward.parse_flags(None), {"nomask", "lastlayer", "fusedconv", "graphs"})

    def test_off_keeps_the_stock_forward(self):
        for spec in ("off", "0", ""):
            self.assertEqual(fast_forward.parse_flags(spec), frozenset())

    def test_a_subset_for_ablations(self):
        self.assertEqual(fast_forward.parse_flags("nomask, lastlayer"), {"nomask", "lastlayer"})

    def test_graphs_need_nomask(self):
        with self.assertRaises(ValueError):
            fast_forward.parse_flags("graphs")

    def test_unknown_flags_are_rejected(self):
        with self.assertRaises(ValueError):
            fast_forward.parse_flags("nomask,turbo")

    def test_cpu_keeps_the_stock_forward(self):
        self.assertIsNone(fast_forward.build(lm=None, pad_id=0, device="cpu"))


class GraphClassTests(unittest.TestCase):
    def test_every_class_within_the_budget_comes_first(self):
        runtime_shapes = [(1, 64), (1, 8192), (1, 5120)]
        shapes = fast_forward.graph_classes(runtime_shapes, max_batch=64, max_batch_tokens=8192, pad_multiple=64,
                                            long_width=4096, fill_rows_tokens=4096)
        classes = shapes[: len(shapes) - 2]  # (1, 64) is a class already; the two long widths are not
        for rows, width in classes:
            self.assertEqual(width % 64, 0)
            self.assertLessEqual(rows * width, fast_forward.GRAPH_MAX_TOKENS)
            self.assertEqual(rows & (rows - 1), 0)  # a power of two
        self.assertIn((1, 1216), classes)  # a 1,200-token prompt's padded width
        self.assertIn((4, 1216), classes)  # four of them in one pass
        self.assertEqual(shapes[-2:], [(1, 8192), (1, 5120)])
        self.assertEqual(len(shapes), len(set(shapes)))


if __name__ == "__main__":
    unittest.main()
