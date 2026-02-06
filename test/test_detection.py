import numpy as np
import pytest

import apriltag


def _sort_detections(dets):
    """Sort detections by corners to match C test ordering."""
    return sorted(dets, key=lambda d: tuple(d.corners.flatten()))


def _sort_ground_truth(gt):
    return sorted(gt, key=lambda d: tuple(d["corners"].flatten()))


# Pillow and the C pjpeg decoder produce slightly different pixels from JPEG,
# so detection results may differ slightly.  We use a 0.5 px corner tolerance.
# We match each detected tag to its nearest ground truth entry by center of
# corners, so count mismatches don't cause false corner failures.
CORNER_ATOL = 0.5


def _center_of(corners):
    return corners.mean(axis=0)


def _match_detections(dets, truth):
    """Match detected tags to ground truth by nearest corner centroid.

    Returns list of (detection, ground_truth) pairs.
    """
    remaining = list(range(len(truth)))
    pairs = []
    for det in dets:
        det_center = _center_of(det.corners)
        best_idx = None
        best_dist = float("inf")
        for i in remaining:
            gt_center = _center_of(truth[i]["corners"])
            dist = np.linalg.norm(det_center - gt_center)
            if dist < best_dist:
                best_dist = dist
                best_idx = i
        if best_idx is not None and best_dist < 20.0:
            pairs.append((det, truth[best_idx]))
            remaining.remove(best_idx)
    return pairs


class TestDetectionCorrectness:
    """Validate detection results against C test ground truth."""

    def test_most_tags_detected(self, detector_tag36h11, test_image_with_truth):
        img, truth = test_image_with_truth
        dets = detector_tag36h11.detect(img)
        # At least 80% of ground truth tags should be detected
        assert len(dets) >= len(truth) * 0.8

    def test_detection_ids(self, detector_tag36h11, test_image_with_truth):
        img, truth = test_image_with_truth
        dets = detector_tag36h11.detect(img)
        pairs = _match_detections(dets, truth)
        assert len(pairs) > 0
        for det, gt in pairs:
            assert det.tag_id == gt["id"]

    def test_detection_corners(self, detector_tag36h11, test_image_with_truth):
        img, truth = test_image_with_truth
        dets = detector_tag36h11.detect(img)
        pairs = _match_detections(dets, truth)
        assert len(pairs) > 0
        for det, gt in pairs:
            np.testing.assert_allclose(det.corners, gt["corners"], atol=CORNER_ATOL)


class TestDetectionAttributes:
    """Verify types and shapes of detection attributes."""

    def test_attribute_types(self, detector_tag36h11):
        from conftest import load_grayscale, TEST_STEMS
        img = load_grayscale(TEST_STEMS[0])
        dets = detector_tag36h11.detect(img)
        assert len(dets) > 0
        det = dets[0]

        assert isinstance(det.tag_id, int)
        assert isinstance(det.family, str)
        assert det.family == "tag36h11"
        assert isinstance(det.hamming, int)
        assert isinstance(det.decision_margin, float)
        assert det.center.shape == (2,)
        assert det.corners.shape == (4, 2)
        assert det.homography.shape == (3, 3)

    def test_decision_margin_positive(self, detector_tag36h11, test_image_with_truth):
        img, truth = test_image_with_truth
        dets = detector_tag36h11.detect(img)
        for det in dets:
            assert det.decision_margin > 0


class TestDetectionEdgeCases:
    """Test edge cases and error handling."""

    def test_empty_image(self, detector_tag36h11):
        img = np.zeros((100, 100), dtype=np.uint8)
        dets = detector_tag36h11.detect(img)
        assert len(dets) == 0

    def test_non_array_raises(self, detector_tag36h11):
        with pytest.raises(TypeError):
            detector_tag36h11.detect("not an array")

    def test_wrong_ndim_raises(self, detector_tag36h11):
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        with pytest.raises(TypeError):
            detector_tag36h11.detect(img)

    def test_unknown_family_raises(self, make_detector):
        with pytest.raises(Exception):
            make_detector(family="nonexistent_family")
