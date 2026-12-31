import unittest
from importlib.util import find_spec


@unittest.skipUnless(all(find_spec(name) for name in ("torch", "torchvision", "onnx", "onnxruntime")), "仅离线模型环境")
class HotelDetectorTest(unittest.TestCase):
    def test_crown_and_sill_reconstruct_same_target_from_different_cells(self):
        import torch
        from scripts.hotel_lab.detector import DoorDetector, build_target
        from scripts.hotel_lab.evaluate import decode_output

        door = dict(portal=[200, 100, 340, 400], sill=[215, 390, 275, 400])
        for flip in (False, True):
            targets = []
            for anchor in ("sill", "crown"):
                model = DoorDetector(torch.nn.Identity(), torch.nn.Identity(), anchor)
                raw = build_target((door,), flip, anchor).unsqueeze(0)
                targets.append(torch.nonzero(raw[0, 0])[0].tolist())
                logits = raw[:, :1] * 10 - 5
                output = model.decode(torch.cat((logits, raw[:, 1:]), dim=1)).numpy()
                detections, boxes = decode_output(output)
                self.assertEqual(len(boxes), 2)
                self.assertAlmostEqual(detections[0]["point"][0], 1035 if flip else 245, delta=1)
                self.assertAlmostEqual(detections[0]["point"][1], 395, delta=1)
                self.assertAlmostEqual(detections[0]["box"][1], 100, delta=1)
            self.assertLess(targets[1][0], targets[0][0])

    def test_decode_uses_visible_threshold_even_when_portal_center_is_occluded(self):
        import torch
        from scripts.hotel_lab.detector import DoorDetector, build_target
        from scripts.hotel_lab.evaluate import decode_output

        door = dict(portal=[320, 200, 640, 400], sill=[340, 380, 420, 400])
        model = DoorDetector(torch.nn.Identity(), torch.nn.Identity())
        for flip in (False, True):
            raw = build_target((door,), flip).unsqueeze(0)
            logits = raw[:, :1] * 10 - 5
            output = model.decode(torch.cat((logits, raw[:, 1:]), dim=1)).numpy()
            detections, boxes = decode_output(output)
            self.assertEqual(len(boxes), 2)
            self.assertEqual(len(detections), 1)
            self.assertAlmostEqual(detections[0]["point"][0], 900 if flip else 380, delta=1)
            self.assertAlmostEqual(detections[0]["point"][1], 390, delta=1)
            self.assertAlmostEqual(detections[0]["box"][0], 640 if flip else 320, delta=1)

    def test_negative_frame_has_finite_gradients(self):
        import torch
        from scripts.hotel_lab.detector import build_target, compute_loss

        target = build_target((), False).unsqueeze(0)
        scores = torch.zeros_like(target, requires_grad=True)
        loss = compute_loss(scores, target)
        loss.backward()
        self.assertTrue(torch.isfinite(scores.grad).all())
        self.assertGreater(float(scores.grad[:, 0].min()), 0)

    def test_preprocessing_keeps_channels_and_averages_two_by_two_pixels(self):
        from PIL import Image
        import numpy as np
        from scripts.hotel_lab.evaluate import prepare_input

        pixels = np.array([[[0, 0, 255], [0, 20, 255]], [[1, 10, 255], [1, 10, 255]]], dtype=np.uint8)
        batch = prepare_input(Image.fromarray(pixels))
        self.assertEqual(batch.shape, (1, 3, 1, 1))
        np.testing.assert_allclose(batch.flatten() * 255, [1, 10, 255], atol=1e-5)
