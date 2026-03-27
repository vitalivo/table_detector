import cv2
import numpy as np

from config import VisualizationConfig
from src.tracker import TableState


class FrameVisualizer:
    _LABELS = {
        TableState.EMPTY: "EMPTY",
        TableState.OCCUPIED: "OCCUPIED",
        TableState.APPROACH: "APPROACH",
    }

    def __init__(self, cfg: VisualizationConfig):
        self._cfg = cfg
        self._colors = {
            TableState.EMPTY: cfg.color_empty,
            TableState.OCCUPIED: cfg.color_occupied,
            TableState.APPROACH: cfg.color_approach,
        }

    def draw(self, frame: np.ndarray, zone: tuple, state: TableState, ts: float) -> np.ndarray:
        frame = frame.copy()
        color = self._colors[state]
        zx, zy, zw, zh = zone
        cv2.rectangle(frame, (zx, zy), (zx + zw, zy + zh), color, self._cfg.thickness)
        cv2.putText(
            frame, self._LABELS[state], (zx, zy - 10),
            cv2.FONT_HERSHEY_SIMPLEX, self._cfg.font_scale, color, self._cfg.thickness,
        )
        cv2.putText(
            frame, f"t={ts:.1f}s", (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, self._cfg.font_scale, (255, 255, 255), self._cfg.thickness,
        )
        return frame
