import torch
import unittest
from utils.box_ops import box_iou, generalized_box_iou, encode_boxes, decode_boxes, nms
from utils.anchors import AnchorGenerator

class TestBoxOpsAndAnchors(unittest.TestCase):

    def test_box_iou(self):
        boxes1 = torch.tensor([
            [0.0, 0.0, 10.0, 10.0],
            [5.0, 5.0, 15.0, 15.0]
        ])
        boxes2 = torch.tensor([
            [0.0, 0.0, 10.0, 10.0]
        ])
        iou = box_iou(boxes1, boxes2)
        self.assertEqual(iou.shape, (2, 1))
        self.assertAlmostEqual(iou[0, 0].item(), 1.0)
        self.assertGreater(iou[1, 0].item(), 0.0)
        self.assertLess(iou[1, 0].item(), 1.0)

    def test_generalized_box_iou(self):
        boxes1 = torch.tensor([
            [0.0, 0.0, 10.0, 10.0]
        ])
        boxes2 = torch.tensor([
            [0.0, 0.0, 10.0, 10.0]
        ])
        giou = generalized_box_iou(boxes1, boxes2)
        self.assertEqual(giou.shape, (1, 1))
        self.assertAlmostEqual(giou[0, 0].item(), 1.0)

    def test_encode_decode_boxes(self):
        ex_boxes = torch.tensor([
            [10.0, 10.0, 50.0, 50.0],
            [20.0, 20.0, 60.0, 60.0]
        ])
        gt_boxes = torch.tensor([
            [12.0, 8.0, 48.0, 52.0],
            [22.0, 22.0, 58.0, 58.0]
        ])
        deltas = encode_boxes(ex_boxes, gt_boxes)
        self.assertEqual(deltas.shape, (2, 4))

        decoded = decode_boxes(deltas, ex_boxes)
        self.assertEqual(decoded.shape, gt_boxes.shape)
        # Check that decoded boxes are very close to gt_boxes
        self.assertTrue(torch.allclose(decoded, gt_boxes, atol=1e-3))

    def test_nms(self):
        boxes = torch.tensor([
            [0.0, 0.0, 10.0, 10.0],
            [1.0, 1.0, 11.0, 11.0],  # high overlap with box 0
            [50.0, 50.0, 60.0, 60.0]   # separate box
        ])
        scores = torch.tensor([0.9, 0.8, 0.95])
        keep = nms(boxes, scores, iou_threshold=0.5)
        # Box 2 and Box 0 (or 1) should be kept; box 1 suppressed
        self.assertEqual(len(keep), 2)
        self.assertIn(2, keep)

    def test_anchor_generator(self):
        generator = AnchorGenerator(
            scales=(32, 64, 128, 256),
            ratios=(1.0, 0.5, 2.0),
            strides=(8, 16, 32, 64)
        )
        # Mock feature maps: P3 (40x40), P4 (20x20), P5 (10x10), P6 (5x5)
        feature_maps = [
            torch.zeros(1, 256, 40, 40),
            torch.zeros(1, 256, 20, 20),
            torch.zeros(1, 256, 10, 10),
            torch.zeros(1, 256, 5, 5)
        ]
        anchors = generator.forward(feature_maps)
        self.assertEqual(len(anchors), 4)

        # Level 0 (40x40): 40 * 40 * 12 = 19200 anchors
        self.assertEqual(anchors[0].shape, (40 * 40 * 12, 4))
        # Level 3 (5x5): 5 * 5 * 12 = 300 anchors
        self.assertEqual(anchors[3].shape, (5 * 5 * 12, 4))

if __name__ == '__main__':
    unittest.main()
