from __future__ import annotations

import unittest

import pandas as pd
import torch

from sageair_intelligence.labels import BinaryLabelPolicy
from sageair_intelligence.models import build_model
from sageair_intelligence.preprocessing import add_time_features


class LabelPolicyTests(unittest.TestCase):
    def test_drop_transition_class(self) -> None:
        labels = BinaryLabelPolicy(
            mode="aqi_class", healthy_max=2, unhealthy_min=4, transition_policy="drop"
        ).transform(pd.Series([1, 2, 3, 4, 5, 6]))
        self.assertEqual(labels.iloc[0], 0)
        self.assertEqual(labels.iloc[1], 0)
        self.assertTrue(pd.isna(labels.iloc[2]))
        self.assertEqual(labels.iloc[3], 1)

    def test_time_features(self) -> None:
        frame = add_time_features(pd.DataFrame({"timestamp": ["2025-07-01 08:00:00"]}))
        self.assertEqual(int(frame.loc[0, "hour"]), 8)
        self.assertEqual(int(frame.loc[0, "timecluster"]), 1)
        self.assertEqual(int(frame.loc[0, "dayofweek"]), 1)


class ModelTests(unittest.TestCase):
    def test_fusion_forward(self) -> None:
        config = {
            "type": "fusion",
            "image_backbone": "tiny_cnn",
            "pretrained": False,
            "freeze_backbone": False,
            "tabular_hidden": 16,
            "fusion_hidden": 16,
            "dropout": 0.1,
        }
        model = build_model(5, config)
        logits = model(image=torch.randn(3, 3, 64, 64), tabular=torch.randn(3, 5))
        self.assertEqual(tuple(logits.shape), (3,))

    def test_temporal_forward(self) -> None:
        config = {
            "type": "temporal_fusion",
            "image_backbone": "tiny_cnn",
            "pretrained": False,
            "freeze_backbone": False,
            "tabular_hidden": 8,
            "lstm_hidden": 12,
            "dropout": 0.1,
        }
        model = build_model(5, config)
        logits = model(
            image=torch.randn(2, 4, 3, 64, 64),
            tabular=torch.randn(2, 4, 5),
        )
        self.assertEqual(tuple(logits.shape), (2,))


if __name__ == "__main__":
    unittest.main()
