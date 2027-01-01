"""CPU regression checks for the independent rank-eight probe."""
from itertools import combinations
import unittest

import numpy as np

from lora_reduction import reduction, replay


class ReductionTests(unittest.TestCase):
    def test_probe_recovers_sum_order(self):
        triples = []
        for triple in combinations(range(8), 3):
            samples = []
            for outsider in triple:
                p = np.zeros(8, dtype="f4")
                i, j = (q for q in triple if q != outsider)
                p[i], p[j], p[outsider] = 2**27, -(2**27), 1
                samples.append(float(((p[0]+p[1]+p[2])+(p[3]+p[4]+p[5]))+(p[6]+p[7])))
            triples.append(samples)
        tree = reduction(triples, 8)
        self.assertEqual(tree, [[[[0, 1], 2], [[3, 4], 5]], [6, 7]])
        triples[3] = [0, 1, 1]
        with self.assertRaises(ValueError):
            reduction(triples, 8)

    def test_replay_checks_unrounded_products(self):
        inputs = dict(up=np.array([[2**27, 0, 0, -(2**27), 1, 0, 0, 0]], dtype="f4"),
                      down=np.ones((8, 1), dtype="f4"), mm=np.zeros((1, 1), dtype="f4"))
        self.assertEqual(replay(inputs, [[[[0, 1], 2], [[3, 4], 5]], [6, 7]]), 0)
        self.assertEqual(replay(inputs, [[[[[[[0, 1], 2], 3], 4], 5], 6], 7]), 1)
