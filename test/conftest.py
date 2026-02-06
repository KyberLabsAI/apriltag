import pathlib
import re

import numpy as np
import pytest
from PIL import Image

import apriltag

DATA_DIR = pathlib.Path(__file__).parent / "data"

# The three test images shipped with the C test suite
TEST_STEMS = [
    "33369213973_9d9bb4cc96_c",
    "34085369442_304b6bafd9_c",
    "34139872896_defdb2f8d9_c",
]


def load_grayscale(stem: str) -> np.ndarray:
    path = DATA_DIR / f"{stem}.jpg"
    img = Image.open(path).convert("L")
    return np.array(img, dtype=np.uint8)


def parse_ground_truth(stem: str) -> list[dict]:
    path = DATA_DIR / f"{stem}.txt"
    detections = []
    pattern = re.compile(
        r"(\d+),\s*"
        r"\(([\d.]+)\s+([\d.]+)\),\s*"
        r"\(([\d.]+)\s+([\d.]+)\),\s*"
        r"\(([\d.]+)\s+([\d.]+)\),\s*"
        r"\(([\d.]+)\s+([\d.]+)\)"
    )
    for line in path.read_text().strip().splitlines():
        m = pattern.match(line.strip())
        if not m:
            continue
        g = m.groups()
        corners = np.array(
            [[float(g[1]), float(g[2])],
             [float(g[3]), float(g[4])],
             [float(g[5]), float(g[6])],
             [float(g[7]), float(g[8])]],
            dtype=np.float64,
        )
        detections.append({"id": int(g[0]), "corners": corners})
    return detections


@pytest.fixture
def make_detector():
    """Factory fixture that creates a Detector with given config overrides."""
    def _make(**kwargs):
        cfg = apriltag.DetectorConfig()
        for k, v in kwargs.items():
            setattr(cfg, k, v)
        return apriltag.Detector(cfg)
    return _make


@pytest.fixture
def detector_tag36h11(make_detector):
    """Detector matching the C test config: tag36h11, quad_decimate=1, refine_edges=False."""
    return make_detector(
        family="tag36h11",
        quad_decimate=1.0,
        refine_edges=False,
    )


@pytest.fixture(params=TEST_STEMS)
def test_image_with_truth(request):
    """Parametrised fixture yielding (grayscale_image, ground_truth_detections) for each test image."""
    stem = request.param
    return load_grayscale(stem), parse_ground_truth(stem)
