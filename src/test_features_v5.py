"""Regression checks for the v5 temporal and bipartite boundaries."""

import unittest

import numpy as np
import pandas as pd

from features_v5 import _split_merge_features, _wallet_features
from reputation_v5 import soft_graph


class TemporalFeatureTests(unittest.TestCase):
    def test_split_and_merge_at_twelve_hours(self):
        steps = np.array([0, 12, 12, 5, 13, 17, 30])
        kinds = np.array(
            ["TRANSFER", "CASH_OUT", "CASH_OUT", "TRANSFER", "TRANSFER", "CASH_OUT", "CASH_OUT"]
        )
        flags = _split_merge_features(
            steps,
            kinds,
            np.array([100, 45, 50, 60, 40, 95, 95]),
            np.array([1, 2, 2, 3, 4, 5, 5]),
            np.array([2, 7, 8, 5, 5, 8, 8]),
        )
        np.testing.assert_array_equal(flags["pt_merge_out"], [0, 0, 0, 0, 0, 1, 0])
        np.testing.assert_array_equal(flags["pt_merge_in"], [0, 0, 0, 1, 1, 0, 0])
        np.testing.assert_array_equal(flags["pt_split_in"], [1, 0, 0, 0, 0, 0, 0])
        np.testing.assert_array_equal(flags["pt_split_out"], [0, 1, 1, 0, 0, 0, 0])

    def test_wallet_uses_strict_history_and_cash_in_recency(self):
        result = _wallet_features(
            np.array([0, 1, 2, 25]),
            np.array(["CASH_IN", "TRANSFER", "CASH_OUT", "CASH_OUT"]),
            np.array([100, 40, 60, 55]),
            np.array([1, 3, 1, 1]),
            np.array([7, 1, 7, 8]),
        )
        self.assertEqual(result["wal_h_since_cash_in"][-1], 25)
        self.assertEqual(result["wal_h_since_in"][-1], 24)
        self.assertEqual(result["wal_net_b24"][-1], -20)
        self.assertEqual(result["wal_deficit_b24"][-1], 75)

    def test_episode_excludes_both_endpoints(self):
        frame = pd.DataFrame(dict(type="TRANSFER", step=[0, 1, 31, 61, 62], nameOrig=1, nameDest=2))
        scores = np.array([0.4, 0.5, 0.6, 0.7, 0.8])
        before = soft_graph(frame, scores)
        np.testing.assert_allclose(before[2, :2], [1.2, 2])
        scores[1:4] = 0
        np.testing.assert_allclose(soft_graph(frame, scores)[2], before[2], atol=1e-7)

    def test_two_hops_drop_backtracking(self):
        frame = pd.DataFrame(
            dict(
                type="TRANSFER", step=[0, 0, 0, 31], nameOrig=[10, 20, 20, 10], nameDest=[40, 40, 50, 40]
            )
        )
        graph = soft_graph(frame, np.array([0.0, 0.0, 1.0, 0.0]))
        self.assertEqual(graph[3, 0], 0)
        self.assertGreater(graph[3, 5], 0)
        self.assertGreater(graph[3, 6], 0)
        single = soft_graph(frame.iloc[[0, 3]], np.array([1.0, 0.0]))
        np.testing.assert_array_equal(single[1, 5:], 0)


if __name__ == "__main__":
    unittest.main()
