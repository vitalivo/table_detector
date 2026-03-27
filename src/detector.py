from dataclasses import dataclass
from typing import List
import numpy as np

from config import DetectionConfig


@dataclass
class Detection:
    bbox: tuple
    confidence: float


class PersonDetector:
    def __init__(self, cfg: DetectionConfig):
        self._cfg = cfg
        self._model = self._load_model()

    def _load_model(self):
        from ultralytics import YOLO
        return YOLO(self._cfg.model_name)

    def detect(self, frame: np.ndarray) -> List[Detection]:
        results = self._model(
            frame,
            conf=self._cfg.confidence_threshold,
            classes=[self._cfg.person_class_id],
            verbose=False,
        )
        detections = []
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                detections.append(Detection(
                    bbox=(x1, y1, x2, y2),
                    confidence=float(box.conf[0]),
                ))
        return detections

    def is_person_in_zone(self, detections: List[Detection], zone: tuple) -> bool:
        zx, zy, zw, zh = zone
        zone_rect = (zx, zy, zx + zw, zy + zh)
        return any(
            self._overlap(d.bbox, zone_rect) > self._cfg.iou_overlap_threshold
            for d in detections
        )

    @staticmethod
    def _overlap(bbox: tuple, zone: tuple) -> float:
        ix1 = max(bbox[0], zone[0])
        iy1 = max(bbox[1], zone[1])
        ix2 = min(bbox[2], zone[2])
        iy2 = min(bbox[3], zone[3])
        if ix2 <= ix1 or iy2 <= iy1:
            return 0.0
        intersection = (ix2 - ix1) * (iy2 - iy1)
        bbox_area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
        return intersection / bbox_area if bbox_area > 0 else 0.0
