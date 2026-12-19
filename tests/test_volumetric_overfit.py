"""Verify that the complete 3D network/loss can learn a tiny segmentation task."""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from psib.learning.unet import masked_loss
from psib.learning.unet3d import UNet3D


class VolumetricOverfitTests(unittest.TestCase):
    def test_learns_two_tiny_volumes_with_ignored_region(self):
        previous_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(2)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(81)
                target = torch.zeros(2, 8, 16, 16)
                target[0, 2:6, 3:9, 4:10] = 1
                target[1, 1:5, 8:14, 7:13] = 1
                valid = torch.ones_like(target, dtype=torch.bool)
                valid[:, :, :2] = False
                # Synthetic hypodense lesions, noise, and supplied liver channel.
                ct = 0.3 - target * 0.8 + 0.03 * torch.randn_like(target)
                inputs = torch.stack((ct, ct - 0.3, torch.ones_like(ct)), dim=1)
                model = UNet3D(width=4, pool_z=[2, 2, 2])
                optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
                initial = float(masked_loss(model(inputs), target, valid).detach())
                for _ in range(120):
                    optimizer.zero_grad(set_to_none=True)
                    loss = masked_loss(model(inputs), target, valid)
                    self.assertTrue(torch.isfinite(loss))
                    loss.backward()
                    optimizer.step()
                with torch.no_grad():
                    logits = model(inputs)
                    final = float(masked_loss(logits, target, valid))
                    prediction = (logits.sigmoid() >= 0.5) & valid
                    truth = target.bool() & valid
                    axes = (1, 2, 3)
                    dice = 2 * (prediction & truth).sum(axes) / (
                        prediction.sum(axes) + truth.sum(axes))
                self.assertLess(final, initial * 0.25)
                self.assertTrue(torch.all(dice > 0.95), dice.tolist())
        finally:
            torch.set_num_threads(previous_threads)


if __name__ == '__main__':
    unittest.main()
