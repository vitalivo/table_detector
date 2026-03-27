import pytest
from config import DetectionConfig
from src.detector import PersonDetector, Detection


@pytest.fixture
def detector(monkeypatch):
    cfg = DetectionConfig(iou_overlap_threshold=0.3)
    monkeypatch.setattr("src.detector.PersonDetector._load_model", lambda self: None)
    return PersonDetector(cfg)


def test_overlap_fully_inside(detector):
    bbox = (10, 10, 50, 50)
    zone = (0, 0, 100, 100)
    overlap = detector._overlap(bbox, zone)
    assert overlap == pytest.approx(1.0)


def test_overlap_no_intersection(detector):
    bbox = (200, 200, 300, 300)
    zone = (0, 0, 100, 100)
    assert detector._overlap(bbox, zone) == 0.0


def test_overlap_partial(detector):
    bbox = (50, 0, 150, 100)
    zone = (0, 0, 100, 100)
    overlap = detector._overlap(bbox, zone)
    assert 0.0 < overlap < 1.0


def test_person_in_zone_true(detector):
    dets = [Detection(bbox=(10, 10, 90, 90), confidence=0.9)]
    zone = (0, 0, 100, 100)
    assert detector.is_person_in_zone(dets, zone) is True


def test_person_in_zone_false(detector):
    dets = [Detection(bbox=(200, 200, 300, 300), confidence=0.9)]
    zone = (0, 0, 100, 100)
    assert detector.is_person_in_zone(dets, zone) is False


def test_empty_detections(detector):
    assert detector.is_person_in_zone([], (0, 0, 100, 100)) is False
