import unittest

import torch

from src.data.dataset import get_dataloaders
from src.train import FocalLoss, build_criterion


class ImbalanceExperimentTests(unittest.TestCase):
    def test_builds_each_configured_loss(self):
        counts = torch.tensor([100, 10])
        weights = torch.tensor([0.2, 1.8])

        weighted_ce = build_criterion(
            {"type": "weighted_cross_entropy"}, weights, counts
        )
        focal = build_criterion(
            {"type": "focal", "alpha": "none"}, weights, counts
        )
        class_balanced_focal = build_criterion(
            {"type": "class_balanced_focal", "beta": 0.99}, weights, counts
        )

        self.assertIsInstance(weighted_ce, torch.nn.CrossEntropyLoss)
        self.assertIsInstance(focal, FocalLoss)
        self.assertIsNone(focal.alpha)
        self.assertIsInstance(class_balanced_focal, FocalLoss)
        self.assertGreater(class_balanced_focal.alpha[1], class_balanced_focal.alpha[0])

        logits = torch.tensor([[2.0, -1.0], [-1.0, 2.0]])
        labels = torch.tensor([0, 1])
        for criterion in (weighted_ce, focal, class_balanced_focal):
            self.assertTrue(torch.isfinite(criterion(logits, labels)))

    def test_balanced_sampler_equalizes_total_class_weights(self):
        records = [
            {"path": f"scan_{index}.nii", "label": 0}
            for index in range(8)
        ] + [
            {"path": f"scan_{index}.nii", "label": 1}
            for index in range(8, 12)
        ]
        cfg = {
            "seed": 42,
            "data": {
                "hu_min": -1000,
                "hu_max": 400,
                "val_split": 0.25,
                "test_split": 0.25,
                "num_classes": 2,
                "cache_dir": None,
            },
        }
        mode_cfg = {
            "target_shape": [16, 16, 16],
            "batch_size": 2,
            "num_workers": 0,
        }

        train_loader, _, _, _, class_counts = get_dataloaders(
            cfg, records, mode_cfg, balanced_sampling=True
        )

        sample_weights = train_loader.sampler.weights
        labels = [record["label"] for record in train_loader.dataset.records]
        class_weight_sums = [
            sample_weights[torch.tensor(labels) == label].sum().item()
            for label in range(2)
        ]
        self.assertEqual(class_counts.tolist(), [4, 2])
        self.assertAlmostEqual(class_weight_sums[0], class_weight_sums[1])


if __name__ == "__main__":
    unittest.main()
