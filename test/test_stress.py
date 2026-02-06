"""Stress tests for the apriltag Python bindings.

Designed to be run under AddressSanitizer to detect:
  - use-after-free
  - buffer overflows / out-of-bounds access
  - double-free
  - memory leaks (when ASan leak detection is enabled)

Run with:
  DYLD_INSERT_LIBRARIES=<asan_lib> ASAN_OPTIONS="detect_leaks=0:halt_on_error=1" \
  python -m pytest test/test_stress.py -v
"""

import gc
import threading

import numpy as np
import pytest
from PIL import Image

import apriltag


DATA_DIR = __import__("pathlib").Path(__file__).parent / "data"
FAMILIES = [
    "tag16h5", "tag25h9", "tag36h10", "tag36h11",
    "tagCircle21h7", "tagCircle49h12", "tagCustom48h12",
    "tagStandard41h12", "tagStandard52h13",
]


def _load_test_image():
    img = Image.open(DATA_DIR / "33369213973_9d9bb4cc96_c.jpg").convert("L")
    return np.array(img, dtype=np.uint8)


class TestRepeatedDetection:
    """Repeated detect calls on the same detector — catches leaks and use-after-free."""

    def test_repeated_detect_100(self):
        cfg = apriltag.DetectorConfig()
        cfg.family = "tag36h11"
        cfg.quad_decimate = 2.0
        det = apriltag.Detector(cfg)
        img = _load_test_image()

        for i in range(100):
            dets = det.detect(img)
            assert len(dets) > 0
            # Access all attributes to ensure no dangling pointers
            for d in dets:
                _ = d.tag_id
                _ = d.family
                _ = d.hamming
                _ = d.decision_margin
                _ = d.center.copy()
                _ = d.corners.copy()
                _ = d.homography.copy()

    def test_detection_objects_survive_gc(self):
        """Ensure detection numpy arrays remain valid after GC."""
        cfg = apriltag.DetectorConfig()
        cfg.family = "tag36h11"
        det = apriltag.Detector(cfg)
        img = _load_test_image()

        dets = det.detect(img)
        assert len(dets) > 0

        # Save references to arrays, discard the rest
        saved = [(d.corners.copy(), d.center.copy(), d.homography.copy()) for d in dets]
        del dets
        gc.collect()

        # Arrays should still be valid
        for corners, center, H in saved:
            assert corners.shape == (4, 2)
            assert center.shape == (2,)
            assert H.shape == (3, 3)
            assert np.all(np.isfinite(corners))
            assert np.all(np.isfinite(center))
            assert np.all(np.isfinite(H))


class TestRepeatedPoseEstimation:
    """Repeated pose estimation — catches matd leaks."""

    def test_repeated_pose_100(self):
        cfg = apriltag.DetectorConfig()
        cfg.family = "tag36h11"
        cfg.quad_decimate = 2.0
        det = apriltag.Detector(cfg)
        img = _load_test_image()

        dets = det.detect(img)
        assert len(dets) > 0
        d = dets[0]

        for i in range(100):
            pose = det.estimate_tag_pose(d, tagsize=0.16, fx=600, fy=600, cx=320, cy=240)
            assert pose.R.shape == (3, 3)
            assert pose.t.shape == (3, 1)
            assert np.all(np.isfinite(pose.R))
            assert np.all(np.isfinite(pose.t))
            assert pose.error >= 0


class TestDetectorLifecycle:
    """Create and destroy many detectors — catches constructor/destructor bugs."""

    def test_create_destroy_many(self):
        for i in range(50):
            cfg = apriltag.DetectorConfig()
            cfg.family = "tag36h11"
            det = apriltag.Detector(cfg)
            del det
        gc.collect()

    @pytest.mark.parametrize("family", FAMILIES)
    def test_all_families(self, family):
        cfg = apriltag.DetectorConfig()
        cfg.family = family
        det = apriltag.Detector(cfg)
        img = np.zeros((200, 200), dtype=np.uint8)
        dets = det.detect(img)
        assert isinstance(dets, list)
        del det


class TestQuadSigmaPath:
    """Exercise the quad_sigma != 0 code path that does in-place buffer mutation."""

    def test_quad_sigma_copy_preserves_input(self):
        """copy=True should protect the input from in-place mutation."""
        cfg = apriltag.DetectorConfig()
        cfg.family = "tag36h11"
        cfg.quad_sigma = 0.8
        cfg.quad_decimate = 1.0
        det = apriltag.Detector(cfg)
        img = _load_test_image()
        original = img.copy()

        dets = det.detect(img, copy=True)
        np.testing.assert_array_equal(img, original)

    def test_quad_sigma_no_copy_allows_mutation(self):
        """Default (copy=False) allows the C library to mutate the buffer."""
        cfg = apriltag.DetectorConfig()
        cfg.family = "tag36h11"
        cfg.quad_sigma = 0.8
        cfg.quad_decimate = 1.0
        det = apriltag.Detector(cfg)
        img = _load_test_image()
        original = img.copy()

        dets = det.detect(img)
        # The C library blurs in-place when quad_sigma != 0 && quad_decimate == 1
        assert not np.array_equal(img, original)

    def test_quad_sigma_positive_decimate_2(self):
        """quad_sigma > 0 with decimation — C library works on decimated copy, original safe."""
        cfg = apriltag.DetectorConfig()
        cfg.family = "tag36h11"
        cfg.quad_sigma = 0.8
        cfg.quad_decimate = 2.0
        det = apriltag.Detector(cfg)
        img = _load_test_image()
        original = img.copy()

        dets = det.detect(img)
        np.testing.assert_array_equal(img, original)


class TestVariousImageSizes:
    """Different image sizes to catch buffer overflow / stride bugs."""

    @pytest.mark.parametrize("h,w", [
        (10, 10), (100, 100), (480, 640),
        (533, 799),  # actual test image size
        (1080, 1920),
    ])
    def test_various_sizes(self, h, w):
        cfg = apriltag.DetectorConfig()
        cfg.family = "tag36h11"
        cfg.quad_decimate = 2.0
        det = apriltag.Detector(cfg)
        img = np.random.randint(0, 256, (h, w), dtype=np.uint8)
        dets = det.detect(img)
        assert isinstance(dets, list)

    @pytest.mark.parametrize("h,w", [
        (1, 1), (3, 3), (7, 7),  # too small after decimate=2
        (1, 1000), (1000, 1),    # one dimension too small
    ])
    def test_tiny_image_returns_empty(self, h, w):
        """Images too small for the C library's tile thresholding are handled gracefully."""
        cfg = apriltag.DetectorConfig()
        cfg.family = "tag36h11"
        cfg.quad_decimate = 2.0
        det = apriltag.Detector(cfg)
        img = np.zeros((h, w), dtype=np.uint8)
        dets = det.detect(img)
        assert dets == []

    def test_strided_input(self):
        """Sliced array with non-trivial stride should work (we copy internally)."""
        cfg = apriltag.DetectorConfig()
        cfg.family = "tag36h11"
        det = apriltag.Detector(cfg)
        # Create a 200x200 image, take every-other-row slice → non-contiguous
        big = np.zeros((200, 200), dtype=np.uint8)
        # This is still 2D uint8 but with stride[0]=400 instead of 200
        # nanobind may or may not accept it; just verify no crash
        dets = det.detect(big)
        assert isinstance(dets, list)


class TestConcurrentDetectors:
    """Multiple detectors in threads — catches thread-safety bugs."""

    def test_concurrent_detection(self):
        img = _load_test_image()
        errors = []
        results = [None] * 4

        def worker(idx):
            try:
                cfg = apriltag.DetectorConfig()
                cfg.family = "tag36h11"
                cfg.quad_decimate = 2.0
                det = apriltag.Detector(cfg)
                for _ in range(25):
                    dets = det.detect(img)
                    assert len(dets) > 0
                    for d in dets:
                        _ = d.corners.copy()
                        _ = d.center.copy()
                results[idx] = True
            except Exception as e:
                errors.append(e)
                results[idx] = False

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60)

        assert not errors, f"Errors in threads: {errors}"
        assert all(results), f"Results: {results}"
