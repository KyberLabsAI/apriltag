import numpy as np
import pytest

from conftest import load_grayscale, TEST_STEMS


class TestPoseEstimation:
    """Sanity tests for pose estimation."""

    @pytest.fixture
    def detection(self, detector_tag36h11):
        """Get a single detection from the first test image."""
        img = load_grayscale(TEST_STEMS[0])
        dets = detector_tag36h11.detect(img)
        assert len(dets) > 0
        return dets[0]

    def test_pose_result_shapes(self, detector_tag36h11, detection):
        pose = detector_tag36h11.estimate_tag_pose(
            detection, tagsize=0.16, fx=600, fy=600, cx=320, cy=240,
        )
        assert pose.R.shape == (3, 3)
        assert pose.t.shape == (3, 1)
        assert isinstance(pose.error, float)

    def test_rotation_orthogonal(self, detector_tag36h11, detection):
        pose = detector_tag36h11.estimate_tag_pose(
            detection, tagsize=0.16, fx=600, fy=600, cx=320, cy=240,
        )
        R = pose.R
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-6)
        np.testing.assert_allclose(np.linalg.det(R), 1.0, atol=1e-6)

    def test_translation_finite(self, detector_tag36h11, detection):
        pose = detector_tag36h11.estimate_tag_pose(
            detection, tagsize=0.16, fx=600, fy=600, cx=320, cy=240,
        )
        assert np.all(np.isfinite(pose.t))

    def test_error_nonnegative(self, detector_tag36h11, detection):
        pose = detector_tag36h11.estimate_tag_pose(
            detection, tagsize=0.16, fx=600, fy=600, cx=320, cy=240,
        )
        assert pose.error >= 0.0
